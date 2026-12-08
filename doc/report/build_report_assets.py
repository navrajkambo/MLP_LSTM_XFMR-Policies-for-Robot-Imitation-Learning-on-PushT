"""Refresh report tables/figures from completed experiments; never trains policies."""
from pathlib import Path
import hashlib
import itertools
import json
import shutil
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / 'src/pusht_keypoints_run/repaired_policies/history_study/ea0cd98eab0cf4fe'
SIM = STUDY / 'simulator/ae283dd76edc2318'
DRIFT = ROOT / 'src/pusht_keypoints_run/repaired_policies/proposal_experiments/compounding/d7a2e56033a36b0f'
DATA = HERE / 'data'
FIG = HERE / 'figures'
for folder in (DATA, FIG):
    folder.mkdir(exist_ok=True)

sources = [(STUDY / n) for n in ['offline_summary.csv', 'offline_seed_means.csv', 'offline_runs.csv', 'training_plan.csv', 'study.json']]
sources += [(SIM / n) for n in ['episodes.csv', 'model_history_summary.csv', 'fold_means_by_seed.csv', 'paired_difference_summary.csv', 'paired_seed_differences.csv', 'per_checkpoint_summary.csv', 'history_simulator_protocol.json']]
sources += [(ROOT / 'doc' / n) for n in ['PushT_LSTM_Comparison_Summary.csv', 'PushT_Execution_Comparison_summary.csv']]
drift_files = ['protocol.json', 'analysis_complete.json', 'steps.csv', 'seed_curves.csv', 'error_by_rollout_step.csv', 'selected_horizons.csv']
manifest = []
for source in sources:
    target = DATA / source.name
    shutil.copyfile(source, target)
    manifest.append({'source': str(source.relative_to(ROOT)).replace('\\', '/'),
                     'copy': 'data/' + target.name,
                     'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
for name in drift_files:
    source = DRIFT / name
    target = DATA / ('compounding_' + name)
    shutil.copyfile(source, target)
    manifest.append({'source': str(source.relative_to(ROOT)).replace('\\', '/'),
                     'copy': 'data/' + target.name, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})

episodes = pd.read_csv(DATA / 'episodes.csv')
keys = ['model', 'k', 'fold', 'training_seed', 'episode_seed']
actual = set(episodes[keys].itertuples(index=False, name=None))
expected = set(itertools.product(['MLP', 'LSTM', 'Transformer'], [1, 4], range(5), range(3), range(60000, 60050)))
assert len(episodes) == len(actual) == 4500 and actual == expected
assert set(episodes.execution_steps) == {1} and set(episodes.horizon) == {8}
offline = pd.read_csv(DATA / 'offline_summary.csv')
assert len(offline) == 6 and (offline.completed_runs == 15).all()
# Independently aggregate the episode data and verify the existing summary.
check = episodes.groupby(['model', 'k', 'training_seed', 'fold'])[['success', 'final_coverage', 'max_coverage', 'stalled_ending']].mean()
seed = check.groupby(['model', 'k', 'training_seed']).mean().reset_index()
summary = pd.read_csv(DATA / 'model_history_summary.csv').set_index(['model', 'k'])
for key, group in seed.groupby(['model', 'k']):
    for metric in ['success', 'final_coverage', 'max_coverage', 'stalled_ending']:
        assert np.isclose(group[metric].mean(), summary.loc[key, metric + '_mean'])
        assert np.isclose(group[metric].std(ddof=1), summary.loc[key, metric + '_std'])

order = [(m, k) for m in ['MLP', 'LSTM', 'Transformer'] for k in [1, 4]]
rows = []
for m, k in order:
    s = summary.loc[(m, k)]
    rows.append(f'{m} & {k} & {int(s.successes)}/750 & {100*s.success_mean:.2f} $\\pm$ {100*s.success_std:.2f} & {100*s.max_coverage_mean:.1f} & {100*s.final_coverage_mean:.1f} \\\\')
(HERE / 'results_table.tex').write_text('\\begin{tabular}{lrrrrr}\\toprule\nPolicy & $k$ & Successes & Success (\\%) & Peak (\\%) & Final (\\%)\\\\\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\n', encoding='utf-8')
rows = []
for m, k in order:
    s = offline[(offline.model == m) & (offline.k == k)].iloc[0]
    rows.append(f'{m} & {k} & {s.raw_coordinate_mse_mean:.1f} $\\pm$ {s.raw_coordinate_mse_std:.1f} & {s.immediate_raw_mse_mean:.1f} $\\pm$ {s.immediate_raw_mse_std:.1f} & {int(s.parameters):,} \\\\')
(HERE / 'offline_table.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight'})
colors = {1: '#9ba8b7', 4: '#256c9b'}
models = ['MLP', 'LSTM', 'Transformer']
x = np.arange(3)
fig, axes = plt.subplots(2, 1, figsize=(6.4, 7.0), constrained_layout=True)
for ax, metric, title, lim in [(axes[0], 'success', '(a) Strict task success', (0, 16)),
                              (axes[1], 'final_coverage', '(b) Final block-goal overlap', (0, 75))]:
    for k, offset in [(1, -.18), (4, .18)]:
        vals = [100*summary.loc[(m,k), metric+'_mean'] for m in models]
        sd = [100*summary.loc[(m,k), metric+'_std'] for m in models]
        ax.bar(x+offset, vals, .32, color=colors[k], label=f'k = {k}', yerr=sd, capsize=4, zorder=2)
        for i, m in enumerate(models):
            dots = seed[(seed.model==m)&(seed.k==k)][metric].to_numpy()*100
            ax.scatter(i+offset+np.linspace(-.055,.055,3), dots, s=22, color='#172f44', edgecolor='white', linewidth=.4, zorder=4)
            if metric == 'success':
                ax.text(i+offset, max(vals[i]+sd[i], dots.max())+.5, f'{vals[i]:.2f}%', ha='center', fontsize=9)
    ax.set_xticks(x,models); ax.set_ylim(*lim); ax.set_ylabel('Percent (%)'); ax.set_title(title, loc='left', fontweight='bold')
    ax.grid(axis='y', alpha=.2, zorder=0)
axes[0].legend(frameon=False, ncol=2)
fig.savefig(FIG/'history_outcomes.pdf'); fig.savefig(FIG/'history_outcomes.png',dpi=180); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.75), constrained_layout=True)
for ax, metric, title in [(axes[0], 'raw_coordinate_mse', 'All eight predicted actions'),
                          (axes[1], 'immediate_raw_mse', 'First predicted action')]:
    for k, offset in [(1,-.18),(4,.18)]:
        ss=offline[offline.k==k].set_index('model')
        ax.bar(x+offset,[ss.loc[m,metric+'_mean'] for m in models],.32,
               yerr=[ss.loc[m,metric+'_std'] for m in models],capsize=3,color=colors[k],label=f'k = {k}',zorder=2)
    ax.set_xticks(x, ['MLP','LSTM','Transf.']);ax.set_title(title,fontsize=10)
    ax.set_ylabel('Raw-coordinate MSE (coordinate units squared)',fontsize=8);ax.grid(axis='y',alpha=.2,zorder=0)
axes[0].legend(frameon=False,fontsize=9)
fig.savefig(FIG/'offline_errors.pdf');fig.savefig(FIG/'offline_errors.png',dpi=180);plt.close(fig)
# Independently verify the fixed-horizon diagnostic and rebuild its aggregates.
drift = pd.read_csv(DATA/'compounding_steps.csv')
protocol = json.loads((DATA/'compounding_protocol.json').read_text())
case_keys = ['condition','model','fold','training_seed','episode_index']
expected = set((c,m,f,s,ep,t) for c,m,f,s in itertools.product(
    ['history_k1','history_k4'],models,range(5),range(3))
    for ep in protocol['held_out_episode_ids'][str(f)] for t in range(1,101))
assert len(drift)==27000 and not drift.duplicated(case_keys+['step']).any()
assert set(drift[case_keys+['step']].itertuples(index=False,name=None))==expected
assert drift.episode_index.nunique()==15 and (drift.groupby(case_keys).size()==100).all()
first=drift[drift.step==1]
np.testing.assert_allclose(first.autonomous_action_mse,first.teacher_forced_action_mse,atol=1e-5)
metrics=['teacher_forced_action_mse','autonomous_action_mse','block_keypoint_rmse',
         'pusher_rmse','expert_replay_recorded_rmse','policy_coverage']
ds=drift.groupby(['condition','model','fold','training_seed','step'])[metrics].mean().groupby(
    ['condition','model','training_seed','step']).mean()
saved=pd.read_csv(DATA/'compounding_seed_curves.csv').set_index(['condition','model','training_seed','step'])
np.testing.assert_allclose(ds.sort_index(),saved[metrics].sort_index(),rtol=1e-9,atol=1e-8)
ds['action_gap']=ds.autonomous_action_mse-ds.teacher_forced_action_mse
aggregate=ds.groupby(['condition','model','step']).agg(['mean','std'])
aggregate.columns=['_'.join(c) for c in aggregate.columns]
aggregate.to_csv(DATA/'compounding_verified_summary.csv')
endpoint=aggregate.xs(100,level='step')
endpoint.to_csv(DATA/'compounding_step100_summary.csv')
rows=[]
for m,k in order:
    r=endpoint.loc[(f'history_k{k}',m)]
    rows.append(f'{m} & {k} & {r.teacher_forced_action_mse_mean:.0f} & {r.autonomous_action_mse_mean:.0f} & {r.block_keypoint_rmse_mean:.1f} $\\pm$ {r.block_keypoint_rmse_std:.1f} \\\\')
(HERE/'compounding_table.tex').write_text('\\begin{tabular}{lrrrr}\\toprule\nPolicy & $k$ & TF MSE & Free MSE & Block RMSE\\\\\\midrule\n'+'\n'.join(rows)+'\n\\bottomrule\\end{tabular}\n',encoding='utf-8')

# Consolidate existing plots so the report still uses only two figure pages.
fig,axes=plt.subplots(2,2,figsize=(6.4,6.0),layout='constrained')
for ax,metric,title,limits in [(axes[0,0],'success','(a) Strict task success',(0,16)),
                               (axes[0,1],'final_coverage','(b) Final overlap',(0,75))]:
    for k,off in [(1,-.18),(4,.18)]:
        values=[100*summary.loc[(m,k),metric+'_mean'] for m in models]
        errors=[100*summary.loc[(m,k),metric+'_std'] for m in models]
        ax.bar(x+off,values,.32,yerr=errors,capsize=3,color=colors[k],label=f'k = {k}',zorder=2)
        for i,m in enumerate(models):
            dots=seed[(seed.model==m)&(seed.k==k)][metric].to_numpy()*100
            ax.scatter(i+off+np.linspace(-.05,.05,3),dots,s=12,color='#172f44',edgecolor='white',linewidth=.3,zorder=4)
    ax.set(ylim=limits,ylabel='Percent (%)',title=title)
axes[0,0].legend(frameon=False,fontsize=8,loc='upper left')
for ax,metric,title in [(axes[1,0],'raw_coordinate_mse','(c) Eight-action chunk MSE'),
                        (axes[1,1],'immediate_raw_mse','(d) First-action MSE')]:
    for k,off in [(1,-.18),(4,.18)]:
        ss=offline[offline.k==k].set_index('model')
        ax.bar(x+off,[ss.loc[m,metric+'_mean'] for m in models],.32,
               yerr=[ss.loc[m,metric+'_std'] for m in models],capsize=3,color=colors[k],zorder=2)
    ax.set(title=title,ylabel='Coordinate units squared')
for ax in axes.flat:
    ax.set_xticks(x,['MLP','LSTM','Transf.']);ax.tick_params(labelsize=8)
    ax.set_title(ax.get_title(),fontsize=9);ax.yaxis.label.set_size(8);ax.grid(axis='y',alpha=.2,zorder=0)
fig.savefig(FIG/'history_and_offline.pdf');fig.savefig(FIG/'history_and_offline.png',dpi=180);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(6.4,2.0),layout='constrained')
palette={'MLP':'#a14c22','LSTM':'#256c9b','Transformer':'#4e7848'}
for (condition,m),g in aggregate.reset_index().groupby(['condition','model']):
    k=int(condition[-1]);style='--' if k==1 else '-'
    axes[0].plot(g.step/10,g.block_keypoint_rmse_mean,style,color=palette[m],lw=1.4,label=f'{m}, k={k}')
    axes[1].plot(g.step/10,g.action_gap_mean/1000,style,color=palette[m],lw=1.4)
axes[0].set(title='(a) Block path drift',ylabel='Keypoint RMSE')
axes[1].set(title='(b) Free minus teacher-forced error',ylabel='Action MSE gap (thousands)')
axes[1].axhline(0,color='black',lw=.5)
for ax in axes:
    ax.set_xlabel('Rollout time (s)',fontsize=8);ax.tick_params(labelsize=7)
    ax.set_title(ax.get_title(),fontsize=9);ax.yaxis.label.set_size(8);ax.grid(alpha=.2)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,fontsize=7,ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.07))
fig.savefig(FIG/'compounding_curves.pdf');fig.savefig(FIG/'compounding_curves.png',dpi=180);plt.close(fig)
calibration_max=float(drift.expert_replay_recorded_rmse.max())
(HERE/'provenance.json').write_text(json.dumps({'study_id':STUDY.name,'simulator_id':SIM.name,
 'verified_episodes':4500,'verified_checkpoints':90,'missing':0,'duplicates':0,
 'aggregation':'Mean over starts per checkpoint; folds within training seed; mean and sample SD across three seeds.',
 'compounding_protocol_id':DRIFT.name,'verified_diagnostic_cases':270,'verified_diagnostic_steps':27000,
 'distinct_diagnostic_starts':15,'maximum_replay_recording_observation_rmse':calibration_max,
 'sources':manifest},indent=2),encoding='utf-8')
print('Verified 4,500 task rollouts and 270 diagnostic cases / 27,000 steps. Tables and figures refreshed.')
print('Maximum replay-recording RMSE:',calibration_max)

# Completed proposal grid: supersedes the smaller k=1/4-only report summaries.
PROPOSAL = ROOT / 'src/pusht_keypoints_run/repaired_policies/proposal_experiments/2d3a372cb1906eac'
FULL = PROPOSAL / 'simulator/003dcd80c0d8094a'
full_names = ['episodes.csv','condition_summary.csv','seed_means.csv','per_checkpoint_summary.csv',
              'paired_seed_differences.csv','paired_difference_summary.csv','proposal_simulator_protocol.json',
              'evaluation_sources.json','evaluation_complete.json']
full_sources = [(FULL/name, 'proposal_'+name) for name in full_names]
full_sources += [(PROPOSAL/name, 'proposal_'+name) for name in
                 ['study.json','training_complete.json','offline_runs.csv','offline_summary.csv',
                  'offline_seed_means.csv','offline_prediction_index.csv']]
for source,name in full_sources:
    target=DATA/name;shutil.copyfile(source,target)
    manifest.append({'source':str(source.relative_to(ROOT)).replace('\\','/'),
                     'copy':'data/'+name,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
study=json.loads((DATA/'proposal_study.json').read_text())
conditions=[c['condition'] for c in study['conditions']]
full=pd.read_csv(DATA/'proposal_episodes.csv')
keys=['condition','model','fold','training_seed','episode_seed']
expected=set(itertools.product(conditions,models,range(5),range(3),range(60000,60050)))
assert len(full)==13500 and not full.duplicated(keys).any()
assert set(full[keys].itertuples(index=False,name=None))==expected
assert full.success.dtype==bool and set(full.execution_steps)=={1}
for c in study['conditions']:
    group=full[full.condition==c['condition']]
    for field in ['k','horizon','dropout']:assert set(group[field])=={c[field]}
metrics=['success','final_coverage','max_coverage','mean_coverage','stalled_ending']
assert np.isfinite(full[['final_coverage','max_coverage','mean_coverage']]).all().all()
assert full[['final_coverage','max_coverage','mean_coverage']].min().min()>=0
assert full[['final_coverage','max_coverage','mean_coverage']].max().max()<=1
fs=full.groupby(['condition','model','fold','training_seed'])[metrics].mean().groupby(['condition','model','training_seed']).mean()
fa=fs.groupby(['condition','model']).agg(['mean','std']);fa.columns=['_'.join(c) for c in fa.columns]
saved=pd.read_csv(DATA/'proposal_condition_summary.csv').set_index(['condition','model'])
np.testing.assert_allclose(fa.sort_index(),saved[fa.columns].sort_index(),rtol=1e-10,atol=1e-12)
fa['successes']=full.groupby(['condition','model']).success.sum()
fa['episodes']=full.groupby(['condition','model']).size()
fa.to_csv(DATA/'proposal_verified_summary.csv')
offline_full=pd.read_csv(DATA/'proposal_offline_runs.csv')
assert len(offline_full)==270 and not offline_full.duplicated(['condition','model','fold','seed']).any()
of=offline_full.groupby(['condition','model','seed'])[['immediate_raw_mse','raw_coordinate_mse','normalized_mse']].mean()
oa=of.groupby(['condition','model']).agg(['mean','std']);oa.columns=['_'.join(c) for c in oa.columns]
saved_off=pd.read_csv(DATA/'proposal_offline_summary.csv').set_index(['condition','model'])
np.testing.assert_allclose(oa.sort_index(),saved_off[oa.columns].sort_index(),rtol=1e-10,atol=1e-10)
completion=json.loads((DATA/'proposal_training_complete.json').read_text())
assert len(completion['checkpoints'])==270
for record in completion['checkpoints']:
    assert hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()==record['sha256'], 'Checkpoint hash changed.'
paired=pd.read_csv(DATA/'proposal_paired_seed_differences.csv').set_index(['condition','model','training_seed'])
for label,ref,mlp in [('k4_H8_drop01','history_k4',False),('own_k1','history_k1',False),('mlp_k1','history_k1',True)]:
    for (condition,model),group in fs.groupby(level=[0,1]):
        candidate=group.droplevel([0,1])
        reference=fs.loc[(ref,'MLP' if mlp else model)]
        for m in metrics:
            np.testing.assert_allclose(candidate[m]-reference[m],paired.loc[(condition,model),m+'_difference_vs_'+label],atol=1e-12)

names={'history_k1':'$k=1$','history_k2':'$k=2$','history_k4':'$k=4$ (reference)',
       'history_k8':'$k=8$','horizon_H1':'$H=1$ ($k=4$)','dropout_off':'Dropout 0 ($k=4$)'}
rows=[]
for c in conditions:
    cells=[f"{100*fa.loc[(c,m),'success_mean']:.2f} $\\pm$ {100*fa.loc[(c,m),'success_std']:.2f}" for m in models]
    rows.append(names[c]+' & '+' & '.join(cells)+' \\\\')
(HERE/'results_table.tex').write_text('\\begin{tabular}{lrrr}\\toprule\nSetting & MLP & LSTM & Transformer\\\\\\midrule\n'+'\n'.join(rows)+'\n\\bottomrule\\end{tabular}\n',encoding='utf-8')

fig,axes=plt.subplots(2,2,figsize=(6.4,6.0),layout='constrained')
histories=['history_k1','history_k2','history_k4','history_k8']
xx=np.arange(4)
for m in models:
    for ax,metric,title,ylabel in [(axes[0,0],'success','(a) History: task success','Success (%)'),
                                   (axes[0,1],'final_coverage','(b) History: final overlap','Overlap (%)')]:
        vals=[100*fa.loc[(c,m),metric+'_mean'] for c in histories]
        sd=[100*fa.loc[(c,m),metric+'_std'] for c in histories]
        ax.errorbar(xx,vals,yerr=sd,color=palette[m],marker='o',markersize=3,capsize=2,lw=1.3,label=m)
        ax.set(title=title,ylabel=ylabel)
    axes[1,0].errorbar(xx,[oa.loc[(c,m),'immediate_raw_mse_mean'] for c in histories],
                      yerr=[oa.loc[(c,m),'immediate_raw_mse_std'] for c in histories],
                      marker='o',markersize=3,capsize=2,lw=1.3,color=palette[m],label=m)
for ax in [axes[0,0],axes[0,1],axes[1,0]]:ax.set_xticks(xx,['1','2','4','8']);ax.set_xlabel('Observation history k',fontsize=8)
axes[0,0].set_ylim(bottom=0);axes[0,1].set_ylim(bottom=0)
axes[1,0].set(title='(c) History: first-action MSE',ylabel='Coordinate units squared',ylim=(0,None))
controls=['horizon_H1','history_k4','dropout_off']
for i,m in enumerate(models):
    axes[1,1].bar(np.arange(3)+(i-1)*.24,[100*fa.loc[(c,m),'success_mean'] for c in controls],.23,
                  yerr=[100*fa.loc[(c,m),'success_std'] for c in controls],capsize=2,color=palette[m],label=m)
axes[1,1].set_xticks(np.arange(3),['H=1','Reference','Dropout 0'])
axes[1,1].set(title='(d) Controls at k=4',ylabel='Success (%)')
axes[0,0].legend(fontsize=7,frameon=False)
for ax in axes.flat:
    ax.tick_params(labelsize=8);ax.set_title(ax.get_title(),fontsize=9);ax.yaxis.label.set_size(8);ax.grid(alpha=.2,axis='y')
fig.savefig(FIG/'proposal_results.pdf');fig.savefig(FIG/'proposal_results.png',dpi=180);plt.close(fig)
provenance=json.loads((HERE/'provenance.json').read_text())
provenance.update(core_history_study_id=STUDY.name,study_id=PROPOSAL.name,simulator_id=FULL.name,
                  verified_episodes=13500,verified_checkpoints=270,verified_conditions=18,
                  unique_simulator_starts=50,checkpoint_hashes_verified=True,sources=manifest)
(HERE/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
print('FULL GRID VERIFIED: 270 checkpoint hashes, 13,500 unique complete evaluation rows, 18 model/settings conditions; offline and paired seed summaries reproduced.')
