"""Run selected cells from the saved PushT notebook in the current IPython kernel."""
import json
import os
import hashlib
from pathlib import Path


SIM_IDS = {"sim-settings", "sim-helpers", "sim-run", "sim-summary"}
SHORTCUT_IDS = {"runtime-colab", "local-run-shortcut", "local-evaluate-frozen"}


def local_run_plan(notebook, mode):
    # Accept old local shortcut names without exposing another policy configuration.
    mode = {"repair": "train", "all": "train"}.get(mode, mode)
    if mode not in ("train", "evaluate"):
        raise ValueError('LOCAL_RUN_MODE must be "train" or "evaluate".')
    cells = notebook["cells"]
    first_training_section = next(i for i, c in enumerate(cells) if c.get("id") == "1e7a2722")
    selected = [c for i, c in enumerate(cells)
                if c["cell_type"] == "code"
                and c.get("id") not in SHORTCUT_IDS
                and (mode == "train" or i < first_training_section or c.get("id") in SIM_IDS)]
    required = SIM_IDS | {"runtime-local", "runtime-dependencies", "d689b0c9", "e06c901b",
                          "df5c00d3", "cf043e72", "c18de6f3", "gmm-definitions",
                          "policy-feature-representation", "6f5ad80b", "9b30b7de"}
    missing = required - {c.get("id") for c in selected}
    if missing:
        raise RuntimeError(f"Notebook structure changed; missing shortcut dependencies: {sorted(missing)}")
    return selected


def run_notebook_locally(notebook_path, mode="train", shell=None):
    """Execute saved cells in order, stopping immediately on an error or interruption.

    train: unified repaired MLP/LSTM/Transformer training, optional CV, and simulation.
    evaluate: existing frozen LSTM GMM checkpoint, no training, starts 40000..40049.
    Outputs appear under the calling shortcut cell; existing saved outputs are not rewritten.
    """
    mode = {"repair": "train", "all": "train"}.get(mode, mode)
    if shell is None:
        from IPython import get_ipython
        shell = get_ipython()
    if shell is None:
        raise RuntimeError("Run this shortcut inside the notebook's IPython kernel.")
    path = Path(notebook_path).expanduser().resolve()
    cells = local_run_plan(json.loads(path.read_text(encoding="utf-8")), mode)
    if shell.user_ns.get("_pusht_shortcut_running", False):
        raise RuntimeError("A local shortcut is already running.")
    print(f"LOCAL {mode.upper()}: {len(cells)} cells; Colab setup skipped.")
    print("Interrupt the kernel to stop. Outputs and errors appear here.")
    if mode == "evaluate":
        print("Frozen LSTM GMM checkpoint; NO training; 50 evaluation starts 40000..40049.")
    else:
        print("Train repaired MLP, LSTM and Transformer; shared settings control optional CV.")
    previous_directory = Path.cwd()
    shell.user_ns["_pusht_shortcut_running"] = True
    try:
        os.chdir(path.parent)
        for number, cell in enumerate(cells, 1):
            cell_id = cell["id"]
            source = "".join(cell["source"])
            print(f"\n[{number}/{len(cells)}] {cell_id}: {source.splitlines()[0][:90]}", flush=True)
            result = shell.run_cell(source, store_history=False)
            error = result.error_before_exec or result.error_in_exec
            if error is not None:
                raise RuntimeError(f"Local run stopped at {cell_id}; fix the error shown above, then rerun.") from error
            if mode == "evaluate" and cell_id == "sim-settings":
                frozen_path = path.parent / 'pusht_keypoints_run/repair_training/c697a9f8ab7d0fe5/best.pt'
                if not frozen_path.is_file():
                    raise FileNotFoundError(f"Missing frozen checkpoint: {frozen_path}")
                expected_sha256 = 'd50a011ac5210a9c5e7113b6061e684c46bf82089443848071151e6618911454'
                if hashlib.sha256(frozen_path.read_bytes()).hexdigest() != expected_sha256:
                    raise RuntimeError("Frozen checkpoint changed; restore the original weights before this evaluation.")
                shell.user_ns.update(
                    RUN_SIMULATION=True, RUN_REPAIR_TRAINING=False, RUN_CROSS_VALIDATION=False,
                    SIM_CHECKPOINT_SOURCE="custom", SIM_CUSTOM_CHECKPOINTS=[frozen_path],
                    SIM_EXECUTION_STEPS=1, SIM_EPISODE_SEEDS=list(range(40000, 40050)),
                    SIM_VIDEO_SEEDS=[], SIM_RECORD_VIDEOS=False,
                    SIM_OUTPUT_ROOT=path.parent / "pusht_keypoints_run/simulator_evaluation",
                )
        print("\nLocal run completed. Save the notebook to retain the displayed outputs.")
    finally:
        os.chdir(previous_directory)
        shell.user_ns.pop("_pusht_shortcut_running", None)
