"""Render simulation videos from saved PushT trajectories (no simulator or model needed).

Run from the repository root:  python doc/report/build_videos.py
Each saved step stores the pusher position and the 8 block landmarks, which are the
vertices of the T block's two rectangles. Frames are drawn from these saved values.
Faithfulness check: block/goal overlap is recomputed from the drawn polygons and
compared with the coverage the simulator recorded at every step.
Writes MP4 and GIF files to doc/videos/ and a provenance file doc/videos/videos.json.
Requires numpy, matplotlib, shapely, imageio, imageio-ffmpeg.
"""
from pathlib import Path
import hashlib
import json
import subprocess

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as PatchPolygon, Circle
from shapely.geometry import Polygon
from shapely.ops import unary_union
import imageio.v2 as imageio
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "doc" / "videos"
RUNS = "src/pusht_keypoints_run/repaired_policies"
HISTORY = f"{RUNS}/history_study/ea0cd98eab0cf4fe/simulator/ae283dd76edc2318/runs"
PROPOSAL = f"{RUNS}/proposal_experiments/2d3a372cb1906eac/simulator/003dcd80c0d8094a/runs"
# Evaluation id of each history condition (see doc/report/data/proposal_episodes.csv).
EVALUATIONS = {1: f"{HISTORY}/ae5c9735c8ca0aef", 2: f"{PROPOSAL}/acdd5a2957cbd357",
               4: f"{HISTORY}/173b5294109822af", 8: f"{PROPOSAL}/b887203255d474a6"}
CHECKPOINTS = {"MLP": "000_MLP_fold0_seed0", "LSTM": "015_LSTM_fold0_seed0",
               "Transformer": "030_Transformer_fold0_seed0"}
START = 60004  # Same start, fold and seed as the report's Figures 1 and 4.
FPS = 10  # The simulator is controlled at 10 Hz, so videos play in real time.
MP4_DPI = 160  # Grid video is about 1900 px wide; single-panel videos about 740 px.
GIF_WIDTH_GRID, GIF_WIDTH_SINGLE = 1400, 640

# Goal pose of gym-pusht (x, y, angle) and the T's local geometry (scale 30, length 4).
GOAL_POSE = (256.0, 256.0, np.pi / 4)
SCALE, LENGTH = 30.0, 4.0
LOCAL_SHAPES = [
    np.array([[-LENGTH * SCALE / 2, SCALE], [LENGTH * SCALE / 2, SCALE],
              [LENGTH * SCALE / 2, 0], [-LENGTH * SCALE / 2, 0]]),
    np.array([[-SCALE / 2, SCALE], [-SCALE / 2, LENGTH * SCALE],
              [SCALE / 2, LENGTH * SCALE], [SCALE / 2, SCALE]]),
]


def goal_shapes():
    x, y, a = GOAL_POSE
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return [s @ rot.T + np.array([x, y]) for s in LOCAL_SHAPES]


GOAL = goal_shapes()
GOAL_POLY = unary_union([Polygon(s) for s in GOAL])


def load(relative):
    path = ROOT / relative
    if path.is_file():
        raw = path.read_bytes()
    else:  # Sparse checkouts may omit trajectories; read them from git instead.
        raw = subprocess.run(["git", "show", f"HEAD:{relative}"], cwd=ROOT, check=True,
                             capture_output=True).stdout
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def block_shapes(observation):
    kp = np.asarray(observation[2:], dtype=float).reshape(8, 2)
    return [kp[:4], kp[4:]]


def coverage(observation):
    block = unary_union([Polygon(s) for s in block_shapes(observation)])
    return block.intersection(GOAL_POLY).area / GOAL_POLY.area


def check(trace, name):
    errors = [abs(coverage(r["observation"]) - r["coverage"]) for r in trace]
    worst = max(errors)
    assert worst < 1e-3, f"{name}: drawn overlap differs from recorded coverage by {worst:.4f}"
    return worst


def draw(ax, row, title):
    ax.clear()
    ax.set_xlim(0, 512)
    ax.set_ylim(512, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    for s in GOAL:
        ax.add_patch(PatchPolygon(s, closed=True, fc="#9fd49a", ec="#4e7848", lw=1.0))
    for s in block_shapes(row["observation"]):
        ax.add_patch(PatchPolygon(s, closed=True, fc="#7d8691", ec="#3c434b", lw=1.0, alpha=0.9))
    px, py = row["observation"][:2]
    ax.add_patch(Circle((px, py), 15, fc="#3b6fd6", ec="#1d3f86", lw=1.0))
    ax.plot(*row["action"], marker="x", color="#cc2b24", markersize=8, mew=2.0)
    ax.set_title(f"{title}\n{row['step'] / 10:4.1f} s   overlap {100 * row['coverage']:5.1f}%",
                 fontsize=11, fontweight="bold" if "SUCCESS" in title else "normal")


def render(panels, name, ncols, caption):
    """panels: list of (title, trace). Shorter traces hold their last frame."""
    n = max(len(t) for _, t in panels)
    nrows = int(np.ceil(len(panels) / ncols))
    side = 3.0 if ncols > 1 else 4.6  # Inches per panel; single-panel videos are larger.
    fig, axes = plt.subplots(nrows, ncols, figsize=(side * ncols, (side + 0.35) * nrows + 0.4),
                             squeeze=False, dpi=MP4_DPI)
    fig.suptitle(caption, fontsize=11)
    for ax in axes.flat[len(panels):]:
        ax.set_axis_off()
    frames = []
    for i in range(n):
        for ax, (title, trace) in zip(axes.flat, panels):
            row = trace[min(i, len(trace) - 1)]
            draw(ax, row, title + ("  SUCCESS" if i >= len(trace) - 1 and row["coverage"] > 0.95 else ""))
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    frames += [frames[-1]] * FPS * 2  # Hold the final frame for two seconds.
    # Even dimensions are required by H.264 with yuv420p.
    frames = [f[: f.shape[0] // 2 * 2, : f.shape[1] // 2 * 2] for f in frames]
    imageio.mimwrite(OUT / f"{name}.mp4", frames, fps=FPS, codec="libx264", quality=None,
                     macro_block_size=1, pixelformat="yuv420p", ffmpeg_params=["-crf", "18", "-preset", "slow"])
    # GIF: every second frame (5 fps, same real-time speed), resized with Lanczos filtering
    # so text stays sharp, and a shared palette so colours do not flicker.
    width = GIF_WIDTH_GRID if ncols > 1 else GIF_WIDTH_SINGLE
    images = []
    for f in frames[::2]:
        im = Image.fromarray(f)
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        images.append(im)
    palette = images[len(images) // 2].quantize(colors=128, method=Image.MEDIANCUT)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(OUT / f"{name}.gif", save_all=True, append_images=images[1:],
                   duration=int(2000 / FPS), loop=0, optimize=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(start=START, fold=0, training_seed=0, fps=FPS, rendering=__doc__.strip().splitlines()[0],
                note="Illustrative single start, chosen to match the report figures; not aggregate performance.",
                videos={})

    def get(model, k):
        rel = f"{EVALUATIONS[k]}/{CHECKPOINTS[model]}/episode_{START}.json"
        data, digest = load(rel)
        worst = check(data["trace"], rel)
        return data, dict(source=rel, sha256=digest, success=data["success"],
                          final_coverage=data["final_coverage"], steps=data["steps"], max_coverage_check_error=worst)

    lstm8, src8 = get("LSTM", 8)
    render([("LSTM, k=8", lstm8["trace"])], "lstm_k8_success", 1,
           "Red x: commanded pusher target. Green: goal.")
    meta["videos"]["lstm_k8_success"] = [src8]

    lstm4, src4 = get("LSTM", 4)
    render([("LSTM, k=4", lstm4["trace"])], "lstm_k4_stall", 1,
           "Stalling: the commanded target stays on the pusher.")
    meta["videos"]["lstm_k4_stall"] = [src4]

    panels, sources = [], []
    for model in CHECKPOINTS:
        for k in (1, 2, 4, 8):
            data, src = get(model, k)
            panels.append((f"{model}, k={k}", data["trace"]))
            sources.append(src)
    render(panels, "history_comparison_grid", 4,
           "Same start (fold 0, seed 0, start 60004): rows MLP / LSTM / Transformer; columns k = 1, 2, 4, 8.")
    meta["videos"]["history_comparison_grid"] = sources

    (OUT / "videos.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
