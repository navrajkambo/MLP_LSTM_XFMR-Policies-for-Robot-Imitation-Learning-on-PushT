"""Uncertainty estimates for the report, computed from saved episode outcomes.

Run from the repository root:  python doc/report/compute_statistics.py
Reads  doc/report/data/proposal_episodes.csv and proposal_offline_summary.csv.
Writes doc/report/data/statistics_conditions.csv, statistics_contrasts.csv,
       statistics_other.json and doc/report/statistics_table.tex.
No training or simulation is performed.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RNG_SEED = 0
N_BOOT = 10_000
CONDITIONS = ["history_k1", "history_k2", "history_k4", "history_k8", "horizon_H1", "dropout_off"]
MODELS = ["MLP", "LSTM", "Transformer"]


def wilson(successes, n, z=1.959963984540054):
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def t_interval(values):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    sd = values.std(ddof=1)
    half = stats.t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values))
    return mean, sd, mean - half, mean + half


def main():
    ep = pd.read_csv(DATA / "proposal_episodes.csv")
    ep["success"] = ep["success"].astype(float)
    assert len(ep) == 13_500

    # Seed means: average starts within checkpoint, then folds within seed.
    ckpt = ep.groupby(["condition", "model", "training_seed", "fold"], as_index=False)[
        ["success", "max_normalized_reward", "final_coverage"]].mean()
    seed = ckpt.groupby(["condition", "model", "training_seed"], as_index=False)[
        ["success", "max_normalized_reward", "final_coverage"]].mean()
    # Start means: average the 15 checkpoints for each start (used for bootstrap pairing by start).
    start = ep.groupby(["condition", "model", "episode_seed"])["success"].mean()

    rows = []
    for c in CONDITIONS:
        for m in MODELS:
            s = seed[(seed.condition == c) & (seed.model == m)].sort_values("training_seed")
            e = ep[(ep.condition == c) & (ep.model == m)]
            n_succ, n = int(e.success.sum()), len(e)
            mean, sd, lo, hi = t_interval(100 * s.success)
            wl, wh = wilson(n_succ, n)
            rmean, rsd, _, _ = t_interval(s.max_normalized_reward)
            rows.append(dict(condition=c, model=m, successes=n_succ, tests=n,
                             success_mean=mean, success_seed_sd=sd, seed_t95_low=lo, seed_t95_high=hi,
                             wilson95_low=100 * wl, wilson95_high=100 * wh,
                             dp_score_mean=rmean, dp_score_seed_sd=rsd,
                             final_coverage_mean=100 * s.final_coverage.mean()))
    cond = pd.DataFrame(rows)
    cond.to_csv(DATA / "statistics_conditions.csv", index=False)

    contrasts = [
        ("LSTM", "history_k8", "MLP", "history_k1"),
        ("LSTM", "history_k8", "LSTM", "history_k1"),
        ("LSTM", "history_k4", "LSTM", "history_k1"),
        ("LSTM", "history_k2", "LSTM", "history_k1"),
        ("LSTM", "history_k8", "LSTM", "history_k4"),
        ("LSTM", "history_k4", "LSTM", "history_k2"),
        ("MLP", "history_k2", "MLP", "history_k1"),
        ("Transformer", "history_k4", "Transformer", "history_k1"),
        ("Transformer", "history_k8", "Transformer", "history_k4"),
        ("LSTM", "history_k4", "LSTM", "horizon_H1"),
        ("LSTM", "history_k4", "LSTM", "dropout_off"),
        ("Transformer", "history_k4", "Transformer", "dropout_off"),
    ]
    rng = np.random.default_rng(RNG_SEED)
    out = []
    for ma, ca, mb, cb in contrasts:
        sa = seed[(seed.condition == ca) & (seed.model == ma)].sort_values("training_seed").success.to_numpy()
        sb = seed[(seed.condition == cb) & (seed.model == mb)].sort_values("training_seed").success.to_numpy()
        diff = 100 * (sa - sb)
        mean, sd, lo, hi = t_interval(diff)
        tstat, p = stats.ttest_rel(sa, sb) if sd > 0 else (np.nan, np.nan)
        # Bootstrap over the 50 shared starts, pairing by start.
        da = start.loc[(ca, ma)].sort_index().to_numpy()
        db = start.loc[(cb, mb)].sort_index().to_numpy()
        d = 100 * (da - db)
        idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
        boot = d[idx].mean(axis=1)
        out.append(dict(contrast=f"{ma} {ca} - {mb} {cb}", mean_pp=mean, seed_sd_pp=sd,
                        seed_t95_low=lo, seed_t95_high=hi, paired_t=tstat, paired_p=p,
                        seeds_positive=int((diff > 0).sum()),
                        start_boot95_low=np.percentile(boot, 2.5), start_boot95_high=np.percentile(boot, 97.5)))
    con = pd.DataFrame(out)
    con.to_csv(DATA / "statistics_contrasts.csv", index=False)

    off = pd.read_csv(DATA / "proposal_offline_summary.csv")
    merged = off.merge(cond, on=["condition", "model"])
    rho, rho_p = stats.spearmanr(merged.immediate_raw_mse_mean, merged.success_mean)
    rho_h8, rho_h8_p = stats.spearmanr(*merged[merged.horizon == 8][["immediate_raw_mse_mean", "success_mean"]].T.to_numpy())
    pilot_lo, pilot_hi = wilson(23, 50)
    other = dict(spearman_offline_mse_vs_success_all18=dict(rho=rho, p=rho_p, n=len(merged)),
                 spearman_offline_mse_vs_success_H8_only=dict(rho=rho_h8, p=rho_h8_p, n=int((merged.horizon == 8).sum())),
                 pilot_23_of_50_wilson95=[100 * pilot_lo, 100 * pilot_hi],
                 bootstrap=dict(resamples=N_BOOT, rng_seed=RNG_SEED, unit="50 shared starts, each averaged over 15 checkpoints"))
    (DATA / "statistics_other.json").write_text(json.dumps(other, indent=2))

    # Compact LaTeX table of the key contrasts.
    lines = [r"\begin{tabular}{lrrr}\toprule",
             r"Contrast (success, points) & Mean & 95\% CI, seeds & 95\% CI, starts\\\midrule"]
    labels = {
        "LSTM history_k8 - MLP history_k1": r"LSTM $k{=}8$ $-$ MLP $k{=}1$",
        "LSTM history_k8 - LSTM history_k1": r"LSTM $k{=}8$ $-$ LSTM $k{=}1$",
        "LSTM history_k2 - LSTM history_k1": r"LSTM $k{=}2$ $-$ LSTM $k{=}1$",
        "LSTM history_k8 - LSTM history_k4": r"LSTM $k{=}8$ $-$ LSTM $k{=}4$",
        "MLP history_k2 - MLP history_k1": r"MLP $k{=}2$ $-$ MLP $k{=}1$",
        "Transformer history_k4 - Transformer history_k1": r"Transformer $k{=}4$ $-$ $k{=}1$",
        "LSTM history_k4 - LSTM dropout_off": r"LSTM dropout 0.1 $-$ dropout 0 ($k{=}4$)",
    }
    for _, r in con.iterrows():
        if r.contrast in labels:
            lines.append(f"{labels[r.contrast]} & {r.mean_pp:+.1f} & [{r.seed_t95_low:.1f}, {r.seed_t95_high:.1f}] & "
                         f"[{r.start_boot95_low:.1f}, {r.start_boot95_high:.1f}]\\\\")
    lines.append(r"\bottomrule\end{tabular}")
    (HERE / "statistics_table.tex").write_text("\n".join(lines) + "\n")

    # Offline first-action MSE beside simulator success, one row per setting.
    names = {"history_k1": "$k=1$", "history_k2": "$k=2$", "history_k4": "$k=4$ (reference)",
             "history_k8": "$k=8$", "horizon_H1": "$H=1$ ($k=4$)", "dropout_off": "Dropout 0 ($k=4$)"}
    lines = [r"\begin{tabular}{lrrr}\toprule", r"Setting & MLP & LSTM & Transformer\\\midrule"]
    for c in CONDITIONS:
        cells = []
        for m in MODELS:
            r = off[(off.condition == c) & (off.model == m)].iloc[0]
            cells.append(f"{r.immediate_raw_mse_mean:.1f} $\\pm$ {r.immediate_raw_mse_std:.1f}")
        lines.append(f"{names[c]} & " + " & ".join(cells) + r" \\")
    lines.append(r"\bottomrule\end{tabular}")
    (HERE / "offline_mse_table.tex").write_text("\n".join(lines) + "\n")

    pd.set_option("display.width", 250)
    print(cond.round(2).to_string(index=False))
    print(con.round(3).to_string(index=False))
    print(json.dumps(other, indent=1))


if __name__ == "__main__":
    main()
