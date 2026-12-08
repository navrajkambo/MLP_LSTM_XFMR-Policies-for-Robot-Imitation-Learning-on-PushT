"""Controlled proposal ablations and replay-referenced rollout drift.

Functions use the notebook namespace explicitly so the existing, fingerprinted
training/data/simulator implementation remains the single source of truth.
"""
from pathlib import Path
from contextlib import contextmanager
import hashlib
import itertools
import json
import random

import numpy as np
import pandas as pd
import torch


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_conditions():
    # One-factor-at-a-time comparisons, not a full k x H x dropout factorial.
    return ([dict(condition=f'history_k{k}', k=k, horizon=8, dropout=.1) for k in (1, 2, 4, 8)]
            + [dict(condition='horizon_H1', k=4, horizon=1, dropout=.1),
               dict(condition='dropout_off', k=4, horizon=8, dropout=0.)])


class ProposalExperiments:
    def __init__(self, namespace):
        self.n = namespace

    @contextmanager
    def context(self, condition):
        n = self.n
        with n['history_context'](
            K=condition['k'], H=condition['horizon'], DROPOUT=condition['dropout'],
            config={**n['config'], **{k: condition[k] for k in ('k', 'horizon', 'dropout')}},
            CV_MODELS=list(n['PROPOSAL_MODELS']), CV_FOLDS=list(n['PROPOSAL_FOLDS']),
            CV_SEEDS=list(n['PROPOSAL_SEEDS']), CV_OUTPUT_ROOT=Path(n['HISTORY_CV_ROOT'])):
            yield

    def plan(self):
        n = self.n
        conditions = n['PROPOSAL_CONDITIONS']
        if not conditions or len({c['condition'] for c in conditions}) != len(conditions):
            raise ValueError('Condition names must be unique and nonempty.')
        if len({(c['k'], c['horizon'], c['dropout']) for c in conditions}) != len(conditions):
            raise ValueError('Duplicate proposal settings.')
        assert n['PROPOSAL_MODELS'] and set(n['PROPOSAL_MODELS']) <= {'MLP', 'LSTM', 'Transformer'}
        for key in ['PROPOSAL_MODELS', 'PROPOSAL_FOLDS', 'PROPOSAL_SEEDS', 'PROPOSAL_EPISODE_SEEDS']:
            assert n[key] and len(n[key]) == len(set(n[key]))
        assert set(n['PROPOSAL_FOLDS']) <= set(range(n['N_FOLDS']))
        assert all(isinstance(s, int) and s >= 0 for s in n['PROPOSAL_SEEDS'] + n['PROPOSAL_EPISODE_SEEDS'])
        assert n['PROPOSAL_MAX_STEPS'] > 0
        rows, specs = [], {}
        for c in conditions:
            assert c['k'] in (1, 2, 4, 8) and c['horizon'] in (1, 8) and c['dropout'] in (0., .1)
            with self.context(c), torch.random.fork_rng(devices=[]):
                spec = n['cv_experiment_spec']()
            identifier = fingerprint(spec)
            root = Path(n['HISTORY_CV_ROOT']) / identifier
            scheduled = len(n['PROPOSAL_MODELS']) * len(n['PROPOSAL_FOLDS']) * len(n['PROPOSAL_SEEDS'])
            completed = 0
            for model, fold, seed in itertools.product(n['PROPOSAL_MODELS'], n['PROPOSAL_FOLDS'], n['PROPOSAL_SEEDS']):
                run = root / f'{model}_fold{fold}_seed{seed}'
                if all((run/f).is_file() for f in ('best.pt', 'history.csv', 'result.json')):
                    result = json.loads((run/'result.json').read_text())
                    assert (result['experiment_id'], result['model'], result['fold'], result['seed'],
                            result['k'], result['horizon'], result['dropout']) == (
                                identifier, model, fold, seed, c['k'], c['horizon'], c['dropout'])
                    completed += 1
            specs[c['condition']] = identifier
            rows.append({**c, 'scheduled_runs': scheduled, 'reusable_runs': completed,
                         'new_runs': scheduled-completed, 'cv_directory': str(root.resolve())})
        specification = dict(version=1, design='one-factor-at-a-time; reference k4/H8/dropout0.1',
                             conditions=conditions, models=n['PROPOSAL_MODELS'], folds=n['PROPOSAL_FOLDS'],
                             seeds=n['PROPOSAL_SEEDS'], cv_ids=specs, revision=n['REVISION'],
                             split_hash=n['split_hash'])
        root = Path(n['PROPOSAL_OUTPUT_ROOT']) / fingerprint(specification)
        return specification, root, pd.DataFrame(rows)

    def save_plan(self):
        spec, root, plan = self.plan()
        root.mkdir(parents=True, exist_ok=True)
        self.n['cv_write_json'](root/'study.json', spec)
        plan.to_csv(root/'training_plan.csv', index=False)
        print(f"Proposal grid: {plan.scheduled_runs.sum()} models; {plan.reusable_runs.sum()} reusable; {plan.new_runs.sum()} new.")
        print('Video recording disabled. Outputs:', root)
        self.n['display'](plan)
        return spec, root, plan

    def train(self):
        n = self.n
        spec, root, plan = self.save_plan()
        results, checkpoints = [], []
        for c in plan.to_dict('records'):
            with self.context(c):
                runs, directory = n['run_cross_validation']()
            assert directory.resolve() == Path(c['cv_directory']).resolve()
            for r in runs:
                path = directory/f"{r['model']}_fold{r['fold']}_seed{r['seed']}"/'best.pt'
                results.append({**r, 'condition': c['condition'], 'immediate_raw_mse': r['horizon_raw_mse'][0]})
                checkpoints.append(dict(condition=c['condition'], model=r['model'], fold=r['fold'],
                                        seed=r['seed'], path=str(path.resolve()), sha256=digest(path)))
            pd.DataFrame(results).drop(columns='horizon_raw_mse').to_csv(root/'offline_runs.csv', index=False)
        frame = pd.DataFrame(results)
        self.offline_tables(frame, root)
        n['cv_write_json'](root/'training_complete.json', dict(study=spec, checkpoints=checkpoints))
        print('Proposal training complete. Evaluation is a separate shortcut.')
        return frame, root

    @staticmethod
    def offline_tables(frame, root):
        # H=1 versus H=8 must compare the first action, not unlike chunk averages.
        metrics = ['immediate_raw_mse', 'raw_coordinate_mse', 'normalized_mse']
        means = frame.groupby(['condition', 'model', 'k', 'horizon', 'dropout', 'seed'])[metrics].mean()
        means.to_csv(root/'offline_seed_means.csv')
        summary = means.groupby(['condition', 'model', 'k', 'horizon', 'dropout'])[metrics].agg(['mean', 'std'])
        summary.columns = ['_'.join(c) for c in summary.columns]
        summary.to_csv(root/'offline_summary.csv')
        curves = [{**{k:r[k] for k in ['condition','model','fold','seed']},
                   'prediction_index': j+1, 'raw_mse': v}
                  for r in frame.to_dict('records') for j,v in enumerate(r['horizon_raw_mse'])]
        pd.DataFrame(curves).to_csv(root/'offline_prediction_index.csv', index=False)

    def simulator_context(self, c, root):
        n = self.n
        return n['history_context'](SIM_CHECKPOINT_SOURCE='cv', SIM_CV_EXPERIMENT_DIR=Path(c['cv_directory']),
            SIM_MODELS=list(n['PROPOSAL_MODELS']), SIM_CV_FOLDS=list(n['PROPOSAL_FOLDS']),
            SIM_CV_TRAINING_SEEDS=list(n['PROPOSAL_SEEDS']), SIM_EPISODE_SEEDS=list(n['PROPOSAL_EPISODE_SEEDS']),
            SIM_MAX_STEPS=n['PROPOSAL_MAX_STEPS'], SIM_EXECUTION_STEPS=1,
            SIM_RECORD_VIDEOS=False, SIM_VIDEO_SEEDS=[], SIM_OUTPUT_ROOT=root/'runs')

    def existing_evaluation(self, protocol, identifier):
        """Reuse complete compatible results in place, without copying trajectory caches."""
        n = self.n
        bases = [Path(n['HISTORY_OUTPUT_ROOT']), Path(n['PROPOSAL_OUTPUT_ROOT'])]
        candidates = []
        for base in bases:
            candidates.extend(base.glob(f'*/simulator/*/runs/{identifier}/protocol.json'))
        keys = ['model', 'fold', 'training_seed', 'episode_seed']
        expected = set(itertools.product(n['PROPOSAL_MODELS'], n['PROPOSAL_FOLDS'],
                                         n['PROPOSAL_SEEDS'], n['PROPOSAL_EPISODE_SEEDS']))
        for p in sorted(set(candidates)):
            csv = p.parent/'episodes.csv'
            if not csv.is_file():
                continue
            stored = json.loads(p.read_text())
            # Recording flags do not affect scoring. The expected protocol contains fresh weight hashes.
            ignore = {'record_videos', 'video_seeds'}
            if {k:v for k,v in stored.items() if k not in ignore} != {k:v for k,v in protocol.items() if k not in ignore}:
                continue
            frame = pd.read_csv(csv)
            if len(frame) != len(expected) or frame.duplicated(keys).any():
                continue
            if set(frame[keys].itertuples(index=False, name=None)) != expected:
                continue
            if set(frame.evaluation_id) != {identifier} or set(frame.checkpoint_path) != set(protocol['checkpoint_sha256']):
                continue
            if not np.isfinite(frame[['final_coverage','max_coverage','mean_coverage']].to_numpy()).all():
                continue
            print('Reusing completed simulator results:', p.parent)
            return frame, p.parent
        return None

    def evaluate(self):
        n = self.n
        spec, study_root, plan = self.plan()
        completion = study_root/'training_complete.json'
        if not completion.is_file():
            raise RuntimeError('Run proposal training first; it reuses matching completed models.')
        completed = json.loads(completion.read_text())
        assert completed['study'] == spec
        assert len(completed['checkpoints']) == int(plan.scheduled_runs.sum())
        for r in completed['checkpoints']:
            assert digest(r['path']) == r['sha256'], f"Changed checkpoint: {r['path']}"
        protocol = dict(study=spec, checkpoints=completed['checkpoints'],
                        starts=list(n['PROPOSAL_EPISODE_SEEDS']), max_steps=n['PROPOSAL_MAX_STEPS'],
                        execution_steps=1, versions={name:n['package_version'](name) for name in
                            ['gym-pusht','gymnasium','pymunk','torch','numpy']})
        root = study_root/'simulator'/fingerprint(protocol)
        root.mkdir(parents=True, exist_ok=True)
        n['cv_write_json'](root/'proposal_simulator_protocol.json', protocol)
        frames, sources = [], []
        for c in plan.to_dict('records'):
            with self.simulator_context(c, root):
                inner, identifier = n['sim_protocol_for_checkpoints'](n['sim_checkpoint_list']())
                cached = self.existing_evaluation(inner, identifier)
                frame, source = cached if cached is not None else n['run_simulator_evaluation']()
            assert set(frame.k) == {c['k']} and set(frame.horizon) == {c['horizon']} and set(frame.dropout) == {c['dropout']}
            frame = frame.copy()
            frame['condition'] = c['condition']
            frames.append(frame)
            sources.append(dict(condition=c['condition'], directory=str(source.resolve()),
                                reused=cached is not None, episodes_csv_sha256=digest(source/'episodes.csv')))
            pd.concat(frames, ignore_index=True).to_csv(root/'episodes.csv', index=False)
            n['cv_write_json'](root/'evaluation_sources.json', sources)
        episodes = pd.concat(frames, ignore_index=True)
        keys = ['condition','model','fold','training_seed','episode_seed']
        assert len(episodes) == int(plan.scheduled_runs.sum())*len(n['PROPOSAL_EPISODE_SEEDS'])
        assert not episodes.duplicated(keys).any()
        summary, contrasts = self.simulator_tables(episodes, root)
        self.plot_ablation(summary, root)
        n['cv_write_json'](root/'evaluation_complete.json', dict(protocol_id=root.name, episodes=len(episodes)))
        n['display'](summary); n['display'](contrasts)
        print('Proposal evaluation complete:', root)
        return episodes, summary, contrasts, root

    @staticmethod
    def simulator_tables(frame, root):
        metrics = ['success','final_coverage','max_coverage','mean_coverage','stalled_ending']
        cp = frame.groupby(['condition','model','k','horizon','dropout','fold','training_seed'])[metrics].mean()
        cp.to_csv(root/'per_checkpoint_summary.csv')
        means = cp.groupby(['condition','model','k','horizon','dropout','training_seed'])[metrics].mean()
        means.to_csv(root/'seed_means.csv')
        summary = means.groupby(['condition','model','k','horizon','dropout'])[metrics].agg(['mean','std'])
        summary.columns = ['_'.join(c) for c in summary.columns]
        summary.to_csv(root/'condition_summary.csv')
        keys = ['model','fold','training_seed','episode_seed']
        paired, cols = frame.copy(), []
        references = [('k4_H8_drop01', 'history_k4', False),
                      ('own_k1', 'history_k1', False), ('mlp_k1', 'history_k1', True)]
        for label, condition, mlp_only in references:
            reference = frame[frame.condition==condition]
            merge_keys = keys
            if mlp_only:
                reference = reference[reference.model=='MLP']
                merge_keys = keys[1:]
            if reference.empty:
                continue
            reference = reference[merge_keys+metrics].rename(columns={m:m+'_'+label for m in metrics})
            paired = paired.merge(reference,on=merge_keys,validate='many_to_one')
            assert len(paired)==len(frame), 'Incomplete paired reference grid.'
            for m in metrics:
                col = m+'_difference_vs_'+label
                paired[col] = paired[m].astype(float)-paired[m+'_'+label].astype(float)
                cols.append(col)
        if cols:
            paired.to_csv(root/'paired_episode_differences.csv',index=False)
            pm = paired.groupby(['condition','model','fold','training_seed'])[cols].mean().groupby(['condition','model','training_seed']).mean()
            pm.to_csv(root/'paired_seed_differences.csv')
            contrasts = pm.groupby(['condition','model'])[cols].agg(['mean','std'])
            contrasts.columns = ['_'.join(c) for c in contrasts.columns]
        else:
            contrasts = pd.DataFrame()
        contrasts.to_csv(root/'paired_difference_summary.csv')
        return summary, contrasts

    @staticmethod
    def plot_ablation(summary, root):
        import matplotlib.pyplot as plt
        data = summary.reset_index()
        fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout='constrained')
        for model, group in data.groupby('model', sort=False):
            for ax, metric, label in [(axes[0],'success','Success (%)'),(axes[1],'final_coverage','Final overlap (%)')]:
                ax.errorbar(group.condition,100*group[metric+'_mean'],yerr=100*group[metric+'_std'].fillna(0),marker='o',capsize=3,label=model)
                ax.set(ylabel=label);ax.tick_params(axis='x',rotation=30);ax.grid(alpha=.2)
        axes[0].legend();fig.savefig(root/'proposal_ablations.png',dpi=180);plt.close(fig)


def initialize_landmarks(env, observation):
    """Same SVD rigid-pose fit as the existing expert-replay audit; fresh physics."""
    env.reset(seed=0)
    base = env.unwrapped
    base._setup()
    local = np.asarray([[v.x,v.y] for shape in base._block_shapes for v in shape.get_vertices()])
    world = np.asarray(observation[2:]).reshape(8,2)
    u, _, vt = np.linalg.svd((local-local.mean(0)).T @ (world-world.mean(0)))
    rotation = u@vt
    if np.linalg.det(rotation)<0:
        u[:,-1]*=-1;rotation=u@vt
    base.block.angle=float(np.arctan2(rotation[0,1],rotation[0,0]))
    base.block.position=(world.mean(0)-local.mean(0)@rotation).tolist()
    base.agent.position=np.asarray(observation[:2]).tolist()
    for body in (base.agent,base.block):
        body.velocity=(0,0);body.angular_velocity=0;body.force=(0,0);body.torque=0
        base.space.reindex_shapes_for_body(body)
    actual=np.concatenate([base.get_obs()['agent_pos'],base.get_obs()['environment_state']]).astype(np.float32)
    if not np.allclose(actual,observation,atol=1e-3,rtol=0):
        raise ValueError('Could not reconstruct demonstration initial state.')
    return actual


def drift_case(n, policy, checkpoint, observations, actions, max_steps):
    """Clock-aligned teacher-forced action error and autonomous trajectory drift.

    Diagnostic rollouts deliberately continue beyond success for a fixed horizon.
    Both expert and policy start from identical reconstructed states/zero velocities.
    This is not the standard early-terminating task-success evaluation.
    """
    import gymnasium as gym
    import gym_pusht  # registers the environment
    count=min(max_steps,len(observations)-1,len(actions))
    if count<1:
        raise ValueError('Need a recorded next observation for at least one command.')
    expert=gym.make('gym_pusht/PushT-v0',obs_type='environment_state_agent_pos')
    learner=gym.make('gym_pusht/PushT-v0',obs_type='environment_state_agent_pos')
    rows=[]
    try:
        reference=[initialize_landmarks(expert,observations[0])]
        for action in actions[:count]:
            obs,*_=expert.unwrapped.step(np.asarray(action,dtype=np.float32))
            reference.append(n['sim_observation'](obs))
        history=[initialize_landmarks(learner,observations[0])]
        k=checkpoint['config']['k']
        for t in range(count):
            free=n['predict_chunk'](history[-k:],policy,checkpoint)[0]
            teacher=n['predict_chunk'](reference[max(0,t-k+1):t+1],policy,checkpoint)[0]
            free=np.clip(free,learner.action_space.low,learner.action_space.high).astype(np.float32)
            teacher=np.clip(teacher,learner.action_space.low,learner.action_space.high).astype(np.float32)
            obs,_,_,_,info=learner.unwrapped.step(free)
            current=n['sim_observation'](obs);history.append(current)
            rows.append(dict(step=t+1,seconds=(t+1)/10,
                teacher_forced_action_mse=float(np.mean((teacher-actions[t])**2)),
                autonomous_action_mse=float(np.mean((free-actions[t])**2)),
                block_keypoint_rmse=float(np.sqrt(np.mean((current[2:]-reference[t+1][2:])**2))),
                pusher_rmse=float(np.sqrt(np.mean((current[:2]-reference[t+1][:2])**2))),
                expert_replay_recorded_rmse=float(np.sqrt(np.mean((reference[t+1]-observations[t+1])**2))),
                policy_coverage=float(info['coverage'])))
    finally:
        expert.close();learner.close()
    return rows


def run_compounding_analysis(n):
    experiment=ProposalExperiments(n)
    spec,_,plan=experiment.plan()
    selected=plan[plan.condition.isin(n['DRIFT_CONDITIONS'])]
    if set(selected.condition)!=set(n['DRIFT_CONDITIONS']):
        raise ValueError('DRIFT_CONDITIONS must be selected proposal conditions.')
    assert n['DRIFT_MAX_STEPS']>=1 and n['DRIFT_EPISODES_PER_FOLD']>=1
    checkpoint_records=[]
    cases=[]
    for c in selected.to_dict('records'):
        for model,fold,seed in itertools.product(n['PROPOSAL_MODELS'],n['PROPOSAL_FOLDS'],n['PROPOSAL_SEEDS']):
            path=Path(c['cv_directory'])/f'{model}_fold{fold}_seed{seed}'/'best.pt'
            if not (path.parent/'result.json').is_file() or not path.is_file():
                raise RuntimeError(f'Missing completed model for drift analysis: {path}')
            checkpoint_records.append(dict(path=str(path.resolve()),sha256=digest(path)))
            eligible=sorted(int(ep) for ep in n['all_splits'][fold]['test'] if len(n['episodes'][int(ep)][0])>n['DRIFT_MAX_STEPS'])
            if len(eligible)<n['DRIFT_EPISODES_PER_FOLD']:
                raise ValueError(f'Fold {fold} has too few held-out episodes long enough for the drift horizon. Reduce DRIFT_MAX_STEPS or DRIFT_EPISODES_PER_FOLD.')
            # Same predeclared subset for every architecture/history/training seed.
            ids=np.random.default_rng(42000+fold).permutation(eligible)[:n['DRIFT_EPISODES_PER_FOLD']]
            cases.append((c,model,fold,seed,path,[int(e) for e in ids]))
    protocol=dict(version=1,study=spec,conditions=n['DRIFT_CONDITIONS'],checkpoints=checkpoint_records,
                  max_steps=n['DRIFT_MAX_STEPS'],episodes_per_fold=n['DRIFT_EPISODES_PER_FOLD'],
                  held_out_episode_ids={str(f):ids for _,_,f,_,_,ids in cases},
                  initialization='SVD landmark fit, zero initial velocities; identical expert/policy states',
                  reference='same-simulator expert command replay, not an optimal controller',
                  stop_rule='fixed horizon, continue after success; exclude final unrecorded next state',
                  versions={name:n['package_version'](name) for name in ['gym-pusht','gymnasium','pymunk','torch','numpy']})
    root=Path(n['PROPOSAL_OUTPUT_ROOT'])/'compounding'/fingerprint(protocol)
    root.mkdir(parents=True,exist_ok=True)
    n['cv_write_json'](root/'protocol.json',protocol)
    rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    frames=[]
    try:
        for c,model,fold,seed,path,ids in cases:
            policy,checkpoint=n['sim_load_policy'](path)
            assert int(checkpoint['config']['fold'])==fold
            assert set(ids)<=set(checkpoint['episode_ids']['test'])
            for ep in ids:
                label=f"{c['condition']}_{model}_fold{fold}_seed{seed}_episode{ep}"
                output=root/(label+'.json')
                if output.is_file():
                    record=json.loads(output.read_text())
                    assert record['protocol_id']==root.name
                else:
                    observations,actions=n['episodes'][ep]
                    rows=drift_case(n,policy,checkpoint,observations,actions,n['DRIFT_MAX_STEPS'])
                    record=dict(protocol_id=root.name,condition=c['condition'],model=model,fold=fold,training_seed=seed,episode_index=ep,trace=rows)
                    n['cv_write_json'](output,record)
                frames.append(pd.DataFrame([{**{k:v for k,v in record.items() if k!='trace'},**row} for row in record['trace']]))
                assert [r['step'] for r in record['trace']]==list(range(1,n['DRIFT_MAX_STEPS']+1)), 'Incomplete cached drift trace.'
                print('Drift completed:',label)
            del policy
        frame=pd.concat(frames,ignore_index=True)
        frame.to_csv(root/'steps.csv',index=False)
        metrics=['teacher_forced_action_mse','autonomous_action_mse','block_keypoint_rmse','pusher_rmse','expert_replay_recorded_rmse','policy_coverage']
        cp=frame.groupby(['condition','model','fold','training_seed','step'])[metrics].mean()
        seed=cp.groupby(['condition','model','training_seed','step']).mean()
        seed.to_csv(root/'seed_curves.csv')
        summary=seed.groupby(['condition','model','step'])[metrics].agg(['mean','std'])
        summary.columns=['_'.join(c) for c in summary.columns]
        summary.to_csv(root/'error_by_rollout_step.csv')
        frame[frame.step.isin(n['DRIFT_REPORT_STEPS'])].to_csv(root/'selected_horizons.csv',index=False)
        plot_compounding(summary,root)
        n['cv_write_json'](root/'analysis_complete.json',dict(protocol_id=root.name,rollouts=len(frames),steps=len(frame)))
        print('Compounding diagnostics complete:',root)
        print('Path divergence is not necessarily task failure. No quadratic growth law or causal mechanism is established.')
        return frame,summary,root
    finally:
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
        if rng[3] is not None:torch.cuda.set_rng_state_all(rng[3])


def plot_compounding(summary,root):
    import matplotlib.pyplot as plt
    data=summary.reset_index()
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for (condition,model),g in data.groupby(['condition','model']):
        x=g.step.to_numpy()/10
        axes[0].plot(x,g.block_keypoint_rmse_mean,label=f'{model} {condition}')
        axes[1].plot(x,g.autonomous_action_mse_mean-g.teacher_forced_action_mse_mean,label=f'{model} {condition}')
        axes[2].plot(x,g.expert_replay_recorded_rmse_mean,label=f'{model} {condition}')
    for ax,title,y in zip(axes,['Autonomous path vs expert replay','Autonomous minus teacher-forced action error','Replay calibration vs recorded data'],['Block keypoint RMSE','Action MSE difference','Observation RMSE']):
        ax.set(title=title,xlabel='Rollout time (s)',ylabel=y);ax.grid(alpha=.2)
    axes[0].legend(fontsize=7);axes[1].axhline(0,color='black',lw=.7)
    fig.savefig(root/'compounding_error.png',dpi=180);plt.close(fig)
