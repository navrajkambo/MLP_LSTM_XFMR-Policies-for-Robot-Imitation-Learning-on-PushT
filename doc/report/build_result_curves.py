"""Result curves for the report (Figure 3). Needs only the saved CSV summaries.

Run from the repository root:  python doc/report/build_result_curves.py
Left: simulator success versus history length; error bars are SD across the three
seed averages and dots are the individual seed averages.
Right: block-landmark RMSE from the human replay over time for k=1 and k=4,
one panel per architecture; shaded bands are +/- one SD across the three seeds.
"""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA, FIG = HERE / "data", HERE / "figures"
MODELS = ["MLP", "LSTM", "Transformer"]
PALETTE = {"MLP": "#a14c22", "LSTM": "#256c9b", "Transformer": "#4e7848"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "savefig.bbox": "tight"})


def main():
    summary = pd.read_csv(DATA / "proposal_verified_summary.csv").set_index(["condition", "model"])
    seeds = pd.read_csv(DATA / "proposal_seed_means.csv")
    drift = pd.read_csv(DATA / "compounding_verified_summary.csv")

    fig = plt.figure(figsize=(6.6, 2.15), layout="constrained")
    grid = fig.add_gridspec(1, 4, width_ratios=[1.35, 1, 1, 1])
    ax = fig.add_subplot(grid[0])
    conditions = [f"history_k{k}" for k in (1, 2, 4, 8)]
    for offset, model in zip((-0.12, 0, 0.12), MODELS):
        x = [i + offset for i in range(4)]
        ax.errorbar(x, [100 * summary.loc[(c, model), "success_mean"] for c in conditions],
                    yerr=[100 * summary.loc[(c, model), "success_std"] for c in conditions],
                    color=PALETTE[model], marker="o", ms=3.5, capsize=2, lw=1.2, label=model)
        for i, c in enumerate(conditions):
            s = seeds[(seeds.condition == c) & (seeds.model == model)]
            ax.scatter([x[i]] * len(s), 100 * s.success, s=6, color=PALETTE[model], alpha=0.45, lw=0)
    ax.set_xticks(range(4), ["1", "2", "4", "8"])
    ax.set(xlabel="History length k", ylabel="Success (%)", ylim=(0, None), title="(a) Success, H=8")
    ax.legend(fontsize=7, frameon=False, loc="upper left")

    shared = None
    for j, model in enumerate(MODELS):
        ax = fig.add_subplot(grid[j + 1], sharey=shared)
        shared = shared or ax
        for k, style in ((1, "--"), (4, "-")):
            d = drift[(drift.condition == f"history_k{k}") & (drift.model == model)].sort_values("step")
            t = d.step / 10
            ax.plot(t, d.block_keypoint_rmse_mean, ls=style, color=PALETTE[model], lw=1.3)
            ax.fill_between(t, d.block_keypoint_rmse_mean - d.block_keypoint_rmse_std,
                            d.block_keypoint_rmse_mean + d.block_keypoint_rmse_std,
                            color=PALETTE[model], alpha=0.12 if k == 1 else 0.25, lw=0)
        ax.set(xlabel="Time (s)", title=f"({'bcd'[j]}) {model}")
        if j == 0:
            ax.set_ylabel("Block RMSE from\nhuman replay")
            ax.legend([Line2D([0], [0], ls="--", color="black"), Line2D([0], [0], color="black")],
                      ["k=1", "k=4"], fontsize=7, frameon=False, loc="upper left")
        else:
            ax.tick_params(labelleft=False)
    for a in fig.axes:
        a.grid(alpha=0.2)
        a.title.set_size(8)
    fig.savefig(FIG / "report_comparison_curves.pdf")
    fig.savefig(FIG / "report_comparison_curves.png", dpi=200)
    print("Wrote figures/report_comparison_curves.pdf and .png")


if __name__ == "__main__":
    main()
