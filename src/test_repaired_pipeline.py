"""Small real-data integration checks; no full project training or existing outputs modified."""
import hashlib
import json
import platform
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from huggingface_hub import hf_hub_download
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((ROOT / 'src/PushT_Imitation_Learning.ipynb').read_text(encoding='utf-8'))
CELLS = {c['id']: c for c in NOTEBOOK['cells']}


def run_cell(identifier, namespace):
    exec(compile(''.join(CELLS[identifier]['source']), identifier, 'exec'), namespace)


def main():
    for c in NOTEBOOK['cells']:
        if c['cell_type'] == 'code':
            compile(''.join(c['source']), c['id'], 'exec')
    assert not {'repair-settings', 'repair-training'} & CELLS.keys()
    first_training = next(i for i, c in enumerate(NOTEBOOK['cells']) if c['id'] == 'fdb0d92f')
    assert all(next(i for i, c in enumerate(NOTEBOOK['cells']) if c['id'] == identifier) < first_training
               for identifier in ('gmm-definitions', 'policy-feature-representation', '9b30b7de', 'bf34c1a1'))
    namespace = dict(globals(), DEVICE=torch.device('cpu'), display=lambda *args: None)
    for identifier in ('58af39eb', '4467ab8a', '5fbfd2ba', '0526cfd2', '4e6c6cdb', '294bc017',
                       'df5c00d3', 'cf043e72', 'c18de6f3', 'gmm-definitions',
                       'policy-feature-representation', '6f5ad80b'):
        run_cell(identifier, namespace)
    revision = 'ace8c161a68bc025c21a5f29f85b86a9a2c5e64b'
    path = hf_hub_download('lerobot/pusht_keypoints', 'data/chunk-000/file-000.parquet',
                           repo_type='dataset', revision=revision, local_files_only=True)
    df = pd.read_parquet(path).groupby('episode_index').head(10)
    df = df[df.episode_index < 6].reset_index(drop=True)
    states = np.concatenate([np.stack(df['observation.state']), np.stack(df['observation.environment_state'])], axis=1).astype(np.float32)
    actions = np.stack(df.action).astype(np.float32)
    splits = [{'train': np.array([ep for ep in range(6) if ep not in (fold, (fold+1) % 6)]),
               'validation': np.array([(fold+1) % 6]), 'test': np.array([fold])} for fold in range(5)]
    with tempfile.TemporaryDirectory(prefix='pusht_unified_test_') as temporary:
        namespace['RUNTIME_OUTPUT_ROOT'] = Path(temporary)
        run_cell('bf34c1a1', namespace)
        namespace.update(EPOCHS=2, PATIENCE=2, BATCH_SIZE=16)
        run_cell('26627b68', namespace)
        namespace.update(df=df, states=states, actions=actions, all_splits=splits, split_ids=splits[0],
                         REVISION=revision, REPO_ID='lerobot/pusht_keypoints', split_hash='small-integration-split',
                         manifest={'small_integration_test': True})
        run_cell('bd316e9e', namespace)
        run_cell('9b30b7de', namespace)
        run_cell('cca7a1c7', namespace)
        stats = namespace['norm']
        training_mask = np.isin(df.episode_index, splits[0]['train'])
        np.testing.assert_allclose(stats['obs_mean'], namespace['policy_features'](states, 'pusher_relative_block')[training_mask].mean(0))
        before = {key: value.copy() for key, value in stats.items()}
        saved = states.copy()
        states[~training_mask] += 1e6
        after = namespace['normalization_for_split'](splits[0])
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])
        states[:] = saved
        train = namespace['datasets']['train']
        x, y, valid, ep = train[2]
        observed = x.numpy()*stats['obs_std'] + stats['obs_mean']
        t = train.samples[2][1]
        raw_obs, raw_act = namespace['episodes'][ep]
        indices = np.maximum(np.arange(t-namespace['K']+1, t+1), 0)
        reconstructed = observed[:, 2:].reshape(-1, 8, 2) + observed[:, :2, None].transpose(0, 2, 1)
        np.testing.assert_allclose(reconstructed.reshape(-1,16), raw_obs[indices, 2:], atol=5e-5)
        count = int(valid.sum())
        decoded = y.numpy()[:count]*stats['act_std'] + observed[-1,:2]
        np.testing.assert_allclose(decoded, raw_act[t:t+count], atol=5e-5)
        validation = namespace['datasets']['validation']
        torch.testing.assert_close(validation[2][0], validation[2][0], rtol=0, atol=0)
        assert int(train[-1][2].sum()) == 1

        for name in ('MLP', 'LSTM', 'Transformer'):
            model = namespace['train_policy'](name)
            assert isinstance(model, namespace['ChunkGMMPolicy'])
            checkpoint = torch.load(namespace['checkpoint_paths'][name], map_location='cpu', weights_only=True)
            assert checkpoint['config']['action_representation'] == 'pusher_relative'
            assert 'best_validation_loss' in checkpoint and 'best_validation_mse' not in checkpoint
            restored = namespace['build_policy'](name, checkpoint['config']).eval()
            restored.load_state_dict(checkpoint['model_state'])
            sample = validation[2][0].unsqueeze(0)
            torch.testing.assert_close(namespace['policy_prediction'](model, sample), namespace['policy_prediction'](restored, sample))
            metrics, curve = namespace['evaluate'](model, namespace['make_loader']('test'))
            assert np.isfinite(list(metrics.values())).all() and len(curve) == 8

        run_cell('cv-settings', namespace)
        run_cell('cv-helpers', namespace)
        namespace.update(CV_FOLDS=[0, 1], CV_SEEDS=[0], CV_MODELS=['MLP', 'LSTM', 'Transformer'])
        torch_rng = torch.get_rng_state().clone()
        numpy_rng = np.random.get_state()
        results, directory = namespace['run_cross_validation']()
        assert len(results) == 6 and all(r['training_objective'] == 'gmm_nll_per_coordinate' for r in results)
        assert torch.equal(torch_rng, torch.get_rng_state())
        np.testing.assert_array_equal(numpy_rng[1], np.random.get_state()[1])
        timestamps = {p: p.stat().st_mtime_ns for p in directory.glob('*/best.pt')}
        again, same = namespace['run_cross_validation']()
        assert same == directory and len(again) == 6
        assert all(p.stat().st_mtime_ns == stamp for p, stamp in timestamps.items())
        for fold in (0, 1):
            _, fold_stats, datasets = namespace['cv_prepare_fold'](fold)
            assert datasets['train'].augment and not datasets['test'].augment and not datasets['validation'].augment
            mask = np.isin(df.episode_index, splits[fold]['train'])
            np.testing.assert_allclose(fold_stats['obs_mean'], namespace['policy_features'](states, 'pusher_relative_block')[mask].mean(0))

        run_cell('sim-settings', namespace)
        run_cell('sim-helpers', namespace)
        namespace.update(SIM_CHECKPOINT_SOURCE='custom', SIM_CUSTOM_CHECKPOINTS=list(namespace['checkpoint_paths'].values()),
                         SIM_MAX_STEPS=5, SIM_EPISODE_SEEDS=[20000], SIM_VIDEO_SEEDS=[], SIM_RECORD_VIDEOS=False)
        frame, simulator_directory = namespace['run_simulator_evaluation']()
        assert len(frame) == 3 and set(frame.horizon) == {8}
        assert frame.policy_variant.str.contains('gmm').all()
        assert np.isfinite(frame.max_coverage).all()
        assert len(list(simulator_directory.glob('*/episode_20000.json'))) == 3
    print('PASS: all three single-run policies and two-fold CV use repaired GMM training; no leakage, coherent jitter/targets, terminal masks, save/reload, RNG restoration, CV reuse and live simulator integration.')


if __name__ == '__main__':
    main()
