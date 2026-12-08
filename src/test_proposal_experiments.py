"""Small real-data checks of proposal dispatch, cache reuse and drift semantics."""
import importlib.util
import json
import tempfile
from pathlib import Path


def main():
    source = Path(__file__).with_name('test_repaired_pipeline.py')
    spec = importlib.util.spec_from_file_location('pipeline_checks', source)
    checks = importlib.util.module_from_spec(spec);spec.loader.exec_module(checks)
    import pusht_proposal_experiments as proposal
    import run_pusht_local as runner
    torch,np,pd = checks.torch,checks.np,checks.pd
    ns = dict(vars(checks),DEVICE=torch.device('cpu'),display=lambda *args:None)
    for key in ['58af39eb','4467ab8a','5fbfd2ba','0526cfd2','df5c00d3','cf043e72',
                'c18de6f3','gmm-definitions','policy-feature-representation','6f5ad80b']:
        checks.run_cell(key,ns)
    revision='ace8c161a68bc025c21a5f29f85b86a9a2c5e64b'
    path=checks.hf_hub_download('lerobot/pusht_keypoints','data/chunk-000/file-000.parquet',repo_type='dataset',revision=revision,local_files_only=True)
    df=pd.read_parquet(path).groupby('episode_index').head(10)
    df=df[df.episode_index<6].reset_index(drop=True)
    states=np.concatenate([np.stack(df['observation.state']),np.stack(df['observation.environment_state'])],axis=1).astype(np.float32)
    actions=np.stack(df.action).astype(np.float32)
    split={'train':np.array([2,3,4,5]),'validation':np.array([1]),'test':np.array([0])}
    for c in checks.NOTEBOOK['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
    for mode,target in [('proposal_plan','proposal-plan'),('proposal_train','proposal-train'),
                        ('proposal_evaluate','proposal-evaluate'),('proposal_compounding','proposal-compounding')]:
        ids=[c['id'] for c in runner.local_run_plan(checks.NOTEBOOK,mode)]
        assert ids[-1]==target and not {'cv-run','history-train','sim-run','fdb0d92f'}&set(ids)
    assert not any(c['id'].startswith('proposal-') for c in runner.local_run_plan(checks.NOTEBOOK,'train'))
    with tempfile.TemporaryDirectory(prefix='pusht_proposal_test_') as tmp:
        ns['RUNTIME_OUTPUT_ROOT']=Path(tmp)
        checks.run_cell('bf34c1a1',ns)
        ns.update(EPOCHS=1,PATIENCE=1,BATCH_SIZE=16)
        checks.run_cell('26627b68',ns)
        ns.update(df=df,states=states,actions=actions,split_ids=split,all_splits=[split]*5,
                  REVISION=revision,REPO_ID='lerobot/pusht_keypoints',split_hash='proposal-test',manifest={'small_test':True})
        for key in ['bd316e9e','9b30b7de','cv-settings','cv-helpers','sim-settings','sim-helpers',
                    'history-settings','history-helpers','proposal-settings']:
            checks.run_cell(key,ns)
        ns.update(PROPOSAL_FOLDS=[0],PROPOSAL_SEEDS=[0],PROPOSAL_EPISODE_SEEDS=[20000],PROPOSAL_MAX_STEPS=3,
                  DRIFT_EPISODES_PER_FOLD=1,DRIFT_MAX_STEPS=5,DRIFT_REPORT_STEPS=[1,5])
        exp=proposal.ProposalExperiments(ns)
        # Seed compatible completed current-history runs, then prove the expanded grid reuses them.
        for c in proposal.default_conditions():
            if c['condition'] in ('history_k1','history_k4'):
                with exp.context(c):ns['run_cross_validation']()
        stamps={p:p.stat().st_mtime_ns for p in Path(ns['HISTORY_CV_ROOT']).glob('*/**/best.pt')}
        _,_,plan=exp.plan()
        assert len(plan)==6 and plan.reusable_runs.sum()==6 and plan.new_runs.sum()==12
        previous=(ns['K'],ns['H'],ns['DROPOUT'],dict(ns['config']))
        rng=torch.get_rng_state().clone()
        frame,root=exp.train()
        assert len(frame)==18 and set(frame.horizon)=={1,8} and set(frame.dropout)=={0.,.1}
        assert (ns['K'],ns['H'],ns['DROPOUT'],ns['config'])==previous
        assert torch.equal(rng,torch.get_rng_state())
        assert all(p.stat().st_mtime_ns==t for p,t in stamps.items())
        assert exp.plan()[2].new_runs.sum()==0
        # Create an independently located compatible cache and require in-place reuse.
        reference=plan[plan.condition=='history_k4'].iloc[0].to_dict()
        fake_root=Path(ns['HISTORY_OUTPUT_ROOT'])/'existing-study/simulator/existing-protocol'
        with exp.simulator_context(reference,fake_root):
            cached,cached_dir=ns['run_simulator_evaluation']()
            protocol,identifier=ns['sim_protocol_for_checkpoints'](ns['sim_checkpoint_list']())
            assert identifier==cached_dir.name
        cache_stamps={p:p.stat().st_mtime_ns for p in cached_dir.glob('*/episode_*.json')}
        episodes,summary,contrasts,simroot=exp.evaluate()
        assert len(episodes)==18 and len(summary)==18
        reuse=json.loads((simroot/'evaluation_sources.json').read_text())
        assert next(r for r in reuse if r['condition']=='history_k4')['reused']
        assert all(p.stat().st_mtime_ns==t for p,t in cache_stamps.items())
        assert (contrasts.loc['history_k4'].filter(regex='vs_k4_H8_drop01_mean$')==0).all().all()
        assert (contrasts.loc['history_k1'].filter(regex='vs_own_k1_mean$')==0).all().all()
        # A changed scoring protocol must not reuse the prior cache.
        changed={**protocol,'max_steps':99}
        assert exp.existing_evaluation(changed,identifier) is None
        drift,curves,driftroot=proposal.run_compounding_analysis(ns)
        assert len(drift)==30 and len(curves)==30
        first=drift[drift.step==1]
        np.testing.assert_allclose(first.teacher_forced_action_mse,first.autonomous_action_mse,rtol=1e-5,atol=1e-4)
        assert (drift.groupby(['condition','model']).size()==5).all()
        assert set(drift.episode_index)=={0}  # only the held-out episode
        assert torch.equal(rng,torch.get_rng_state())
        drift_stamps={p:p.stat().st_mtime_ns for p in driftroot.glob('*episode*.json')}
        repeated,_,_=proposal.run_compounding_analysis(ns)
        pd.testing.assert_frame_equal(drift,repeated)
        assert all(p.stat().st_mtime_ns==t for p,t in drift_stamps.items())
        policy,checkpoint=ns['sim_load_policy'](Path(reference['cv_directory'])/'MLP_fold0_seed0/best.pt')
        # Replaying the expert commands through an oracle should have zero path/action error.
        before=ns['predict_chunk']
        cursor={'t':0}
        def oracle(history,*_):
            t=cursor['t']//2;cursor['t']+=1
            return actions[t:t+1]
        ns['predict_chunk']=oracle
        obs,act=ns['episodes'][0]
        oracle_rows=proposal.drift_case(ns,policy,checkpoint,obs,act,5)
        ns['predict_chunk']=before
        assert max(r['block_keypoint_rmse'] for r in oracle_rows)<1e-4
        assert max(r['autonomous_action_mse'] for r in oracle_rows)==0
    print('PASS: controlled H/dropout/history training, untouched compatible weights, isolated shortcuts, exact protocol reuse, paired contrasts, held-out drift, first-step equivalence, RNG restoration, resume and zero-drift expert oracle.')


if __name__=='__main__':main()
