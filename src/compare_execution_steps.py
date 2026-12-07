"""Matched development comparison of 1/2/4-action execution, using saved LSTM weights."""
import hashlib
import json
import os
from pathlib import Path


def compare_execution_steps():
    root = Path(__file__).resolve().parents[1]
    source = root / 'src/PushT_Imitation_Learning.ipynb'
    frozen_cv = json.loads((root / 'doc/PushT_CV_Simulator_Protocol.json').read_text())
    cv = root / frozen_cv['cv_experiment_directory']
    checkpoints = [cv / f'LSTM_fold0_seed{seed}/best.pt' for seed in (0, 1, 2)]
    hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoints}
    for name, digest in hashes.items():
        if frozen_cv['checkpoint_sha256'][name] != digest:
            raise RuntimeError(f'A frozen checkpoint changed: {name}')
    protocol = {'model': 'LSTM', 'fold': 0, 'training_seeds': [0, 1, 2],
                'episode_seeds': list(range(20000, 20010)), 'execution_steps': [1, 2, 4],
                'max_steps': 300, 'checkpoint_sha256': hashes,
                'selection': 'Highest development success rate; then highest final coverage.',
                'scope': 'Development ablation only; prior final evaluation remains unchanged.'}
    protocol_path = root / 'doc/PushT_Execution_Comparison_Protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise RuntimeError('The saved execution-comparison protocol differs; use a separate experiment.')
    protocol_path.write_text(json.dumps(protocol, indent=2) + '\n', encoding='utf-8')
    output = root / 'src/pusht_keypoints_run/repaired_policies/execution_comparison'
    output.mkdir(parents=True, exist_ok=True)
    notebook = json.loads(source.read_text(encoding='utf-8'))
    namespace = {'__name__': 'pusht_execution_comparison'}
    required = ['runtime-local', 'runtime-dependencies', 'd689b0c9', 'e06c901b', '4467ab8a',
                'df5c00d3', 'cf043e72', 'c18de6f3', 'gmm-definitions',
                'policy-feature-representation', '6f5ad80b', 'sim-helpers']
    lookup = {c['id']: c for c in notebook['cells']}
    previous = Path.cwd()
    try:
        os.chdir(source.parent)
        for identifier in required:
            print('Loading', identifier, flush=True)
            exec(compile(''.join(lookup[identifier]['source']), identifier, 'exec'), namespace)
        torch, np, pd = (namespace[name] for name in ('torch', 'np', 'pd'))
        # These small recurrent models run faster with one CPU thread for dispatch/physics work.
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            checkpoint = torch.load(checkpoints[0], map_location='cpu', weights_only=True)
            revision = checkpoint['revision']
            parquet = namespace['hf_hub_download']('lerobot/pusht_keypoints',
                       'data/chunk-000/file-000.parquet', repo_type='dataset', revision=revision,
                       local_files_only=True)
            df = pd.read_parquet(parquet)
            states = np.concatenate([np.stack(df['observation.state']),
                                     np.stack(df['observation.environment_state'])], axis=1).astype(np.float32)
            namespace.update(REVISION=revision, states=states,
                             SIM_CHECKPOINT_SOURCE='custom', SIM_MODELS=['LSTM'],
                             SIM_CUSTOM_CHECKPOINTS=checkpoints, SIM_MAX_STEPS=300,
                             SIM_EPISODE_SEEDS=protocol['episode_seeds'], SIM_VIDEO_SEEDS=[],
                             SIM_RECORD_VIDEOS=False, SIM_IMPLEMENTATION_VERSION=1,
                             SIM_OUTPUT_ROOT=output / 'runs')
            print('3 checkpoints x 10 matched development starts x 3 execution lengths = 90 episodes.', flush=True)
            frames = []
            for execution in protocol['execution_steps']:
                namespace['SIM_EXECUTION_STEPS'] = execution
                print(f'\nEXECUTE {execution} ACTION(S) BEFORE REPLANNING', flush=True)
                frame, directory = namespace['run_simulator_evaluation']()
                frames.append(frame)
                pd.concat(frames, ignore_index=True).to_csv(output / 'episodes.csv', index=False)
            episodes = pd.concat(frames, ignore_index=True)
            assert len(episodes) == 90
            assert not episodes.duplicated(['execution_steps', 'training_seed', 'episode_seed']).any()
            metrics = ['success', 'max_coverage', 'final_coverage', 'mean_coverage', 'stalled_ending']
            per_seed = episodes.groupby(['execution_steps', 'training_seed'])[metrics].mean()
            per_seed.to_csv(output / 'per_seed.csv')
            summary = per_seed.groupby('execution_steps')[metrics].agg(['mean', 'std'])
            summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
            summary['successes'] = episodes.groupby('execution_steps').success.sum()
            summary['episodes'] = episodes.groupby('execution_steps').size()
            summary.to_csv(output / 'summary.csv')
            paired = episodes.pivot(index=['training_seed', 'episode_seed'], columns='execution_steps',
                                    values=['success', 'max_coverage', 'final_coverage', 'stalled_ending'])
            paired.columns = [f'{metric}_execute{execution}' for metric, execution in paired.columns]
            for execution in (2, 4):
                paired[f'peak_difference_execute{execution}_minus1'] = (
                    paired[f'max_coverage_execute{execution}'] - paired['max_coverage_execute1'])
            paired.to_csv(output / 'paired_changes.csv')
            for name in ('episodes', 'per_seed', 'summary', 'paired_changes'):
                (root / f'doc/PushT_Execution_Comparison_{name}.csv').write_bytes((output / f'{name}.csv').read_bytes())
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            figure = Figure(figsize=(9, 4))
            FigureCanvasAgg(figure)
            axes = figure.subplots(1, 2)
            for ax, metric, label in zip(axes, ['success', 'max_coverage'], ['Success rate (%)', 'Peak overlap (%)']):
                ax.bar([str(x) for x in summary.index], summary[f'{metric}_mean'] * 100,
                       yerr=summary[f'{metric}_std'].fillna(0) * 100, capsize=4, color='#267bba')
                ax.set(xlabel='Actions executed before replanning', ylabel=label, ylim=(0, 100))
            figure.tight_layout()
            figure.savefig(root / 'doc/assets/pusht_execution_comparison.png', dpi=160)
            lines = ['# Action execution comparison: 1, 2 and 4', '',
                     'Development ablation using fixed LSTM fold-0 checkpoints, training seeds 0/1/2, and the same starts 20000..20009. No retraining. H remains 8; only the number of actions executed before replanning changes.', '',
                     '| Actions per replan | Successes | Success rate | Mean peak overlap | Mean final overlap | Stalled endings |',
                     '|---|---:|---:|---:|---:|---:|']
            for execution, row in summary.iterrows():
                stalls = int(episodes.loc[episodes.execution_steps == execution, 'stalled_ending'].sum())
                lines.append(f"| {execution} | {int(row.successes)}/30 | {row.success_mean:.1%} | {row.max_coverage_mean:.1%} | {row.final_coverage_mean:.1%} | {stalls}/30 |")
            lines += ['', '## Paired successes', '']
            for execution in (2, 4):
                gained = int((paired[f'success_execute{execution}'] & ~paired['success_execute1']).sum())
                lost = int((~paired[f'success_execute{execution}'] & paired['success_execute1']).sum())
                lines.append(f'Execution length {execution}: {gained} newly successful checkpoint/start pairs and {lost} lost successes relative to execution length 1.')
            lines += ['', 'Longer execution can reduce stalls while still worsening final placement. Compare success, final overlap and paired regressions together. The main default remains one action per replan; confirm a candidate on a larger development set before changing the final comparison protocol.', '']
            lines += ['', '![Execution comparison](assets/pusht_execution_comparison.png)', '',
                      'Error bars are sample standard deviations across three training-seed averages. This small development set has been inspected before; results do not replace the frozen 2,250-episode architecture evaluation or establish a general improvement.', '',
                      'One component still predicts a whole eight-action chunk. Its relative outputs are decoded to absolute targets at planning time; executing 2/4 actions follows the first 2/4 absolute targets from that plan. Observations continue to enter the history every simulator step.', '',
                      '- [Frozen weights and protocol](PushT_Execution_Comparison_Protocol.json)',
                      '- [Summary CSV](PushT_Execution_Comparison_summary.csv)',
                      '- [Per-training-seed CSV](PushT_Execution_Comparison_per_seed.csv)',
                      '- [All 90 episodes](PushT_Execution_Comparison_episodes.csv)',
                      '- [Paired changes for each seed/start](PushT_Execution_Comparison_paired_changes.csv)',
                      '- [Reproduction script](../src/compare_execution_steps.py)',
                      '- [Method references](PushT_Original_vs_Repaired_LSTM.md#sources-and-citation-guidance)', '']
            (root / 'doc/PushT_Execution_Comparison.md').write_text('\n'.join(lines), encoding='utf-8')
            print('\nCOMPARISON COMPLETE\n' + summary.to_string(), flush=True)
            print('Report:', root / 'doc/PushT_Execution_Comparison.md', flush=True)
            return summary
        finally:
            torch.set_num_threads(previous_threads)
    finally:
        os.chdir(previous)


if __name__ == '__main__':
    compare_execution_steps()
