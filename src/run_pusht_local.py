"""Run selected cells from the saved PushT notebook in the current IPython kernel."""
import json
import os
import hashlib
from pathlib import Path


SIM_IDS = {"sim-settings", "sim-helpers", "sim-run", "sim-summary"}
SHORTCUT_IDS = {"runtime-colab", "local-run-shortcut", "local-evaluate-frozen", "local-evaluate-cv",
                "local-compare-execution", "local-history-train", "local-history-evaluate",
                "local-proposal-plan", "local-proposal-train", "local-proposal-evaluate", "local-proposal-compounding"}


def local_run_plan(notebook, mode):
    # Accept old local shortcut names without exposing another policy configuration.
    mode = {"repair": "train", "all": "train"}.get(mode, mode)
    if mode not in ("train", "evaluate", "evaluate_cv", "history_train", "history_evaluate",
                    "proposal_plan", "proposal_train", "proposal_evaluate", "proposal_compounding"):
        raise ValueError('Unknown local workflow mode.')
    cells = notebook["cells"]
    first_training_section = next(i for i, c in enumerate(cells) if c.get("id") == "1e7a2722")
    if mode in ("history_train", "history_evaluate") or mode.startswith('proposal_'):
        common = [c for i, c in enumerate(cells) if i < first_training_section
                  and c["cell_type"] == "code" and c.get("id") not in SHORTCUT_IDS]
        lookup = {c['id']: c for c in cells}
        extras = ['cv-settings', 'cv-helpers', 'sim-settings', 'sim-helpers',
                  'history-settings', 'history-helpers']
        if mode.startswith('proposal_'):
            extras += ['proposal-settings', 'proposal-helpers',
                       {'proposal_plan':'proposal-plan', 'proposal_train':'proposal-train',
                        'proposal_evaluate':'proposal-evaluate', 'proposal_compounding':'proposal-compounding'}[mode]]
        else:
            extras += ['history-train' if mode == 'history_train' else 'history-simulate']
        if any(identifier not in lookup for identifier in extras):
            raise RuntimeError('Notebook is missing history-study cells; reload the updated notebook.')
        return common + [lookup[identifier] for identifier in extras]
    selected = [c for i, c in enumerate(cells)
                if c["cell_type"] == "code"
                and c.get("id") not in SHORTCUT_IDS
                and not c.get("id", "").startswith("history-")
                and not c.get("id", "").startswith("proposal-")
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
    evaluate_cv: frozen completed CV checkpoints, no training, starts 50000..50049.
    history_train/history_evaluate: matched model-by-history experiment, separate stages.
    proposal_plan/proposal_train/proposal_evaluate: remaining controlled ablations.
    proposal_compounding: held-out replay-referenced rollout diagnostic, no training.
    Outputs appear under the calling shortcut cell; existing saved outputs are not rewritten.
    """
    mode = {"repair": "train", "all": "train"}.get(mode, mode)
    if shell is None:
        from IPython import get_ipython
        shell = get_ipython()
    if shell is None:
        raise RuntimeError("Run this shortcut inside the notebook's IPython kernel.")
    path = Path(notebook_path).expanduser().resolve()
    cv_protocol = None
    if mode == "evaluate_cv":
        protocol_path = path.parent.parent / "doc/PushT_CV_Simulator_Protocol.json"
        cv_protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        for relative, expected in cv_protocol["checkpoint_sha256"].items():
            checkpoint = path.parent.parent / relative
            if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"A frozen CV checkpoint is missing or changed: {checkpoint}")
    cells = local_run_plan(json.loads(path.read_text(encoding="utf-8")), mode)
    if shell.user_ns.get("_pusht_shortcut_running", False):
        raise RuntimeError("A local shortcut is already running.")
    print(f"LOCAL {mode.upper()}: {len(cells)} cells; Colab setup skipped.")
    print("Interrupt the kernel to stop. Outputs and errors appear here.")
    if mode.startswith('proposal_'):
        print('Remaining proposal experiments: controlled ablations and replay-referenced drift; no videos.')
        print('Compatible completed models/results are reused; no full factorial grid is scheduled.')
    elif mode in ("history_train", "history_evaluate"):
        print("Observation-history study: MLP k=1 is the baseline; shared HISTORY settings define the grid.")
        print("Train missing conditions and reuse matching runs." if mode == "history_train" else "Evaluate saved history-study checkpoints; NO training.")
    elif mode == "evaluate_cv":
        print("45 saved CV checkpoints x 50 matched new starts = 2,250 episodes; NO training.")
        print("Completed episodes are cached. Rerun this same cell to resume after interruption.")
    elif mode == "evaluate":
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
            if mode in ("history_train", "history_evaluate") and cell_id == "history-settings":
                shell.user_ns.update(RUN_HISTORY_TRAINING=mode == "history_train",
                                     RUN_HISTORY_SIMULATION=mode == "history_evaluate",
                                     RUN_CROSS_VALIDATION=False)
            if mode.startswith('proposal_') and cell_id == 'proposal-settings':
                shell.user_ns.update(RUN_PROPOSAL_TRAINING=mode == 'proposal_train',
                                     RUN_PROPOSAL_EVALUATION=mode == 'proposal_evaluate',
                                     RUN_COMPOUNDING_ANALYSIS=mode == 'proposal_compounding',
                                     RUN_CROSS_VALIDATION=False)
            if mode == "evaluate_cv" and cell_id == "sim-settings":
                shell.user_ns.update(
                    RUN_SIMULATION=True, RUN_CROSS_VALIDATION=False,
                    SIM_CHECKPOINT_SOURCE="cv",
                    SIM_CV_EXPERIMENT_DIR=path.parent.parent / cv_protocol["cv_experiment_directory"],
                    SIM_MODELS=cv_protocol["models"], SIM_CV_FOLDS=cv_protocol["folds"],
                    SIM_CV_TRAINING_SEEDS=cv_protocol["training_seeds"],
                    SIM_EPISODE_SEEDS=cv_protocol["episode_seeds"],
                    SIM_MAX_STEPS=cv_protocol["max_steps"], SIM_EXECUTION_STEPS=cv_protocol["execution_steps"],
                    SIM_VIDEO_SEEDS=[], SIM_RECORD_VIDEOS=False,
                    SIM_OUTPUT_ROOT=path.parent / "pusht_keypoints_run/repaired_policies/cv_simulator_evaluation",
                )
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
