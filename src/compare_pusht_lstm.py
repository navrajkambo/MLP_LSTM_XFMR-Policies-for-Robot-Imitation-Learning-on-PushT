"""Compare frozen original/repaired LSTM checkpoints on the same 50 simulator starts.
Run: C:\\Python310\\python.exe src/compare_pusht_lstm.py
"""
import json
import os
import hashlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
from run_pusht_local import local_run_plan


def compare():
    root = Path(__file__).resolve().parents[1]
    source = root / "src/PushT_Imitation_Learning.ipynb"
    output = root / "src/pusht_keypoints_run/paired_lstm_comparison"
    output.mkdir(parents=True, exist_ok=True)
    original = root / "src/pusht_keypoints_run/LSTM_fold0_seed42_k4_H1_drop0.1.pt"
    repaired = root / "src/pusht_keypoints_run/repair_training/c697a9f8ab7d0fe5/best.pt"
    expected = {
        "original": "cd4097b5314673df47b5a1ac3a47e8cc9249ce6d3baf4af3b4eed448f7ba7ecd",
        "repaired": "d50a011ac5210a9c5e7113b6061e684c46bf82089443848071151e6618911454",
    }
    for name, path in [("original", original), ("repaired", repaired)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected[name]:
            raise RuntimeError(f"The frozen {name} checkpoint has changed: {path}")
    reference = root / "src/pusht_keypoints_run/simulator_evaluation/88ab1c56e07e9199"
    reference_protocol = json.loads((reference / "protocol.json").read_text())
    assert list(reference_protocol["checkpoint_sha256"].values()) == [expected["repaired"]]
    assert reference_protocol["episode_seeds"] == list(range(40000, 40050))
    repaired_rows = pd.read_csv(reference / "episodes.csv")
    assert len(repaired_rows) == 50 and repaired_rows.episode_seed.is_unique
    namespace = {"__name__": "pusht_paired_comparison"}
    previous = Path.cwd()
    torch.set_num_threads(1)
    try:
        os.chdir(source.parent)
        notebook = json.loads(source.read_text(encoding="utf-8"))
        for cell in local_run_plan(notebook, "evaluate"):
            if cell["id"] in ("sim-run", "sim-summary", "2224da77", "a385c849", "ef0ed796"):
                continue
            print("Loading", cell["id"], flush=True)
            exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
        namespace.update(SIM_CHECKPOINT_SOURCE="custom", SIM_CUSTOM_CHECKPOINTS=[original],
                         SIM_EPISODE_SEEDS=list(range(40000, 40050)), SIM_VIDEO_SEEDS=[],
                         SIM_RECORD_VIDEOS=False, SIM_EXECUTION_STEPS=1,
                         SIM_OUTPUT_ROOT=reference.parent)
        original_rows, original_dir = namespace["run_simulator_evaluation"]()
    finally:
        os.chdir(previous)
    protocol = json.loads((original_dir / "protocol.json").read_text())
    for key in ("implementation_version", "environment", "obs_type", "max_steps", "episode_seeds",
                "control_hz", "action_execution", "dataset_revision", "versions"):
        assert protocol[key] == reference_protocol[key], f"Protocol mismatch: {key}"
    assert list(protocol["checkpoint_sha256"].values()) == [expected["original"]]
    metrics = ["success", "max_coverage", "final_coverage", "mean_coverage", "stalled_ending", "clipped_steps"]
    paired = original_rows[["episode_seed"] + metrics].merge(
        repaired_rows[["episode_seed"] + metrics], on="episode_seed", suffixes=("_original", "_repaired"), validate="one_to_one")
    assert len(paired) == 50
    for metric in ("max_coverage", "final_coverage"):
        paired[metric + "_difference"] = paired[metric + "_repaired"] - paired[metric + "_original"]
    paired.to_csv(output / "paired_episodes.csv", index=False)
    summaries = []
    for name, rows in [("Original LSTM", original_rows), ("Repaired LSTM", repaired_rows)]:
        summaries.append(dict(policy=name, episodes=len(rows), successes=int(rows.success.sum()),
                              success_rate=float(rows.success.mean()), peak_coverage=float(rows.max_coverage.mean()),
                              final_coverage=float(rows.final_coverage.mean()), stalled_endings=int(rows.stalled_ending.sum())))
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "summary.csv", index=False)
    manifest = {"checkpoint_sha256": expected, "original_evaluation": str(original_dir),
                "repaired_evaluation": str(reference), "episode_seeds": list(range(40000, 40050)),
                "both_succeed": int((paired.success_original & paired.success_repaired).sum()),
                "only_repaired_succeeds": int((~paired.success_original & paired.success_repaired).sum()),
                "only_original_succeeds": int((paired.success_original & ~paired.success_repaired).sum()),
                "neither_succeeds": int((~paired.success_original & ~paired.success_repaired).sum()),
                "peak_improved": int((paired.max_coverage_difference > 1e-6).sum()),
                "peak_worsened": int((paired.max_coverage_difference < -1e-6).sum()),
                "peak_tied": int((paired.max_coverage_difference.abs() <= 1e-6).sum())}
    (output / "comparison.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(["Original", "Repaired"], summary.success_rate.to_numpy() * 100, color=["#8a94a6", "#267bba"])
    axes[0].set(ylabel="Successful starts (%)", ylim=(0, 100), title="Same 50 starts; fixed checkpoints")
    for i, row in summary.iterrows():
        axes[0].text(i, row.success_rate * 100 + 2, f"{row.successes}/50", ha="center")
    axes[1].scatter(paired.max_coverage_original * 100, paired.max_coverage_repaired * 100, alpha=.7)
    axes[1].plot([0,100], [0,100], linestyle="--", color="gray")
    axes[1].set(xlabel="Original peak overlap (%)", ylabel="Repaired peak overlap (%)", xlim=(0,100), ylim=(0,100),
                title="Each point is the same simulator start")
    fig.tight_layout()
    assets = root / "doc/assets"
    assets.mkdir(parents=True, exist_ok=True)
    fig.savefig(assets / "pusht_lstm_paired_comparison.png", dpi=160)
    plt.close(fig)
    print("\nPAIRED COMPARISON\n", summary.to_string(index=False), flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    print("Saved comparison:", output, flush=True)


if __name__ == "__main__":
    compare()
