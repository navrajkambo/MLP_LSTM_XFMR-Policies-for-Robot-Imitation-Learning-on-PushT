"""Small real-data tests of history isolation, cached training reuse and paired evaluation."""
import importlib.util
import tempfile
from pathlib import Path


def main():
    spec = importlib.util.spec_from_file_location('pipeline_checks', Path(__file__).with_name('test_repaired_pipeline.py'))
    checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checks)
    np, pd, torch = checks.np, checks.pd, checks.torch
    namespace = dict(vars(checks), DEVICE=torch.device('cpu'), display=lambda *args: None)
    for key in ['58af39eb', '4467ab8a', '5fbfd2ba', '0526cfd2', 'df5c00d3', 'cf043e72',
                'c18de6f3', 'gmm-definitions', 'policy-feature-representation', '6f5ad80b']:
        checks.run_cell(key, namespace)
    revision = 'ace8c161a68bc025c21a5f29f85b86a9a2c5e64b'
    path = checks.hf_hub_download('lerobot/pusht_keypoints', 'data/chunk-000/file-000.parquet',
                                  repo_type='dataset', revision=revision, local_files_only=True)
    df = pd.read_parquet(path).groupby('episode_index').head(10)
    df = df[df.episode_index < 6].reset_index(drop=True)
    states = np.concatenate([np.stack(df['observation.state']), np.stack(df['observation.environment_state'])], axis=1).astype(np.float32)
    actions = np.stack(df.action).astype(np.float32)
    split = {'train': np.array([2, 3, 4, 5]), 'validation': np.array([1]), 'test': np.array([0])}
    with tempfile.TemporaryDirectory(prefix='pusht_history_test_') as temporary:
        namespace['RUNTIME_OUTPUT_ROOT'] = Path(temporary)
        checks.run_cell('bf34c1a1', namespace)
        namespace.update(EPOCHS=2, PATIENCE=2, BATCH_SIZE=16)
        checks.run_cell('26627b68', namespace)
        namespace.update(df=df, states=states, actions=actions, split_ids=split, all_splits=[split]*5,
                         REVISION=revision, REPO_ID='lerobot/pusht_keypoints', split_hash='small-history-test',
                         manifest={'small_history_test': True})
        for key in ['bd316e9e', '9b30b7de', 'cv-settings', 'cv-helpers', 'sim-settings', 'sim-helpers',
                    'history-settings', 'history-helpers']:
            checks.run_cell(key, namespace)
        namespace.update(HISTORY_FOLDS=[0], HISTORY_SEEDS=[0], HISTORY_EPISODE_SEEDS=[20000], HISTORY_MAX_STEPS=5)
        # Prepopulate the compatible k=4 cache, just as the real completed sweep exists.
        with namespace['history_context'](CV_FOLDS=[0], CV_SEEDS=[0], CV_OUTPUT_ROOT=namespace['HISTORY_CV_ROOT']):
            _, old_directory = namespace['run_cross_validation']()
        stamps = {p: p.stat().st_mtime_ns for p in old_directory.glob('*/best.pt')}
        _, _, plan = namespace['history_study_plan']()
        assert plan.set_index('k').loc[4, 'reusable_runs'] == 3
        assert plan.set_index('k').loc[1, 'new_runs'] == 3
        original_k, original_config = namespace['K'], dict(namespace['config'])
        rng = torch.get_rng_state().clone()
        runs, offline_summary, directory = namespace['run_history_training']()
        assert len(runs) == 6 and len(offline_summary) == 6
        assert namespace['K'] == original_k and namespace['config'] == original_config
        assert torch.equal(rng, torch.get_rng_state())
        assert all(p.stat().st_mtime_ns == stamp for p, stamp in stamps.items())
        _, _, repeated_plan = namespace['history_study_plan']()
        assert repeated_plan.reusable_runs.sum() == 6 and repeated_plan.new_runs.sum() == 0
        ds = namespace['EpisodeWindows'](split['validation'], 1, 8, augment=False)
        before = ds[4][0].clone()
        episode = namespace['episodes'][1][0]
        previous = episode[3].copy()
        episode[3] += 100
        torch.testing.assert_close(before, ds[4][0], rtol=0, atol=0)
        episode[3] = previous
        for k in (1, 4, 8):
            for model in ('MLP', 'LSTM', 'Transformer'):
                policy = namespace['build_policy'](model, {**namespace['config'], 'k': k})
                assert namespace['policy_prediction'](policy, torch.zeros(2,k,18)).shape == (2,8,2)
        frame, summary, differences, sim_directory = namespace['run_history_simulation']()
        assert len(frame) == 6 and set(frame.k) == {1, 4}
        assert set(summary.index) == {(model,k) for model in ('MLP','LSTM','Transformer') for k in (1,4)}
        paired = pd.read_csv(sim_directory / 'paired_episode_differences.csv')
        zero = paired[(paired.model == 'MLP') & (paired.k == 1)]
        assert (zero.success_difference_vs_mlp_k1 == 0).all()
        assert (paired[paired.k == 1].success_difference_vs_own_k1 == 0).all()
        # An exact synthetic contrast distinguishes baseline gains from within-model gains.
        synthetic = []
        for model in ('MLP', 'LSTM', 'Transformer'):
            for k in (1, 4):
                for seed in (0, 1, 2):
                    synthetic.append(dict(model=model,k=k,fold=0,training_seed=seed,episode_seed=10,
                                          success=k==4 or model=='LSTM' and seed==0,
                                          final_coverage=.8 if k==4 else .4,max_coverage=.9 if k==4 else .5,
                                          mean_coverage=.3,stalled_ending=False))
        _, contrasted = namespace['history_simulator_tables'](pd.DataFrame(synthetic), sim_directory)
        assert np.isclose(contrasted.loc[('LSTM',4),'success_difference_vs_mlp_k1_mean'],1)
        assert np.isclose(contrasted.loc[('LSTM',4),'success_difference_vs_own_k1_mean'],2/3)
    print('PASS: k=1 history isolation; k=1/4/8 policy shapes; compatible k=4 cache reuse; state/RNG restoration; matched live evaluation; primary and within-model paired contrasts.')


if __name__ == '__main__':
    main()
