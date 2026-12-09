"""Render real saved PushT states for the report; no policy training or videos."""
from pathlib import Path
import hashlib
import json
import sys
import zipfile
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gymnasium as gym
import gym_pusht
from huggingface_hub import hf_hub_download

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pusht_proposal_experiments import initialize_landmarks
DATA=HERE/'data';FIG=HERE/'figures'
EVAL=ROOT/'src/pusht_keypoints_run/repaired_policies/proposal_experiments/2d3a372cb1906eac/simulator/003dcd80c0d8094a'
REVISION='ace8c161a68bc025c21a5f29f85b86a9a2c5e64b'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'savefig.bbox':'tight'})

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'));fig.savefig(FIG/(name+'.png'),dpi=200);plt.close(fig)

def load_case(row):
    sources=json.loads((EVAL/'evaluation_sources.json').read_text())
    directory=Path(next(r['directory'] for r in sources if r['condition']==row.condition))
    path=directory/row.checkpoint_id/f'episode_{row.episode_seed}.json'
    return json.loads(path.read_text()),path

env=gym.make('gym_pusht/PushT-v0',obs_type='environment_state_agent_pos',render_mode='rgb_array')
def image_for(state):
    initialize_landmarks(env,np.asarray(state,dtype=np.float32))
    return env.render(),float(env.unwrapped._get_coverage())

def panel(ax,state,title,action=None,labels=False,bounds=None):
    frame,coverage=image_for(state)
    ax.imshow(frame,extent=(0,512,512,0));ax.set_title(title,fontsize=9)
    ax.set_axis_off()
    if action is not None:
        ax.plot(*action,marker='x',color='#cc2b24',markersize=6,markeredgewidth=1.3)
    if bounds:
        lo,hi=bounds;ax.set_xlim(lo[0],hi[0]);ax.set_ylim(hi[1],lo[1])
    if labels:
        goal=np.asarray(env.unwrapped.goal_pose[:2])
        block=np.asarray(state[2:]).reshape(8,2).mean(0)
        for text,point,position in [('Pusher',state[:2],(.02,.94)),('Block',block,(.68,.09)),('Target',goal,(.67,.94))]:
            ax.annotate(text,xy=point,xytext=position,textcoords='axes fraction',fontsize=8,
                        bbox=dict(boxstyle='round,pad=.15',fc='white',ec='none',alpha=.9),
                        arrowprops=dict(arrowstyle='->',color='#25394c',lw=.8))
    return coverage

results=pd.read_csv(EVAL/'episodes.csv')
success_row=results[(results.condition=='history_k8')&(results.model=='LSTM')&results.success].sort_values(['fold','training_seed','episode_seed']).iloc[0]
stall_row=results[(results.condition=='history_k4')&(results.model=='LSTM')&results.stalled_ending&(results.final_coverage>=.2)].sort_values(['fold','training_seed','episode_seed']).iloc[0]
success,success_path=load_case(success_row);stall,stall_path=load_case(stall_row)
shutil.copyfile(success_path,DATA/'simulation_success.json');shutil.copyfile(stall_path,DATA/'simulation_stall.json')

try:
    initial,_=env.reset(seed=int(success_row.episode_seed))
    initial_state=np.concatenate([initial['agent_pos'],initial['environment_state']]).astype(np.float32)
    middle=success['trace'][len(success['trace'])//2-1];last=success['trace'][-1]
    fig,axes=plt.subplots(1,3,figsize=(6.4,1.95),layout='constrained')
    panel(axes[0],initial_state,'(a) Initial state',labels=True)
    for ax,row,label in [(axes[1],middle,'(b) During pushing'),(axes[2],last,'(c) Successful placement')]:
        cov=panel(ax,row['observation'],f"{label}\n{row['step']/10:.1f} s; {100*row['coverage']:.1f}% overlap")
        assert np.isclose(cov,row['coverage'],atol=1e-5)
    save(fig,'simulation_task')

    trace=stall['trace'];tail=trace[-50:]
    positions=np.asarray([r['observation'][:2] for r in tail]);targets=np.asarray([r['action'] for r in tail])
    motion=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).mean())
    gap=float(np.linalg.norm(positions-targets,axis=1).mean())
    assert not stall['success'] and len(trace)>=50 and motion<.1 and gap<.1
    fig,axes=plt.subplots(1,3,figsize=(6.4,1.85),layout='constrained')
    for ax,index in zip(axes,[149,249,299]):
        r=trace[index];cov=panel(ax,r['observation'],f"{r['step']/10:.0f} s; {100*r['coverage']:.1f}% overlap",action=r['action'])
        assert np.isclose(cov,r['coverage'],atol=1e-5)
    axes[-1].annotate('Requested position\nnear current position',xy=trace[-1]['action'],xytext=(.03,.13),textcoords='axes fraction',fontsize=7,
                     bbox=dict(fc='white',ec='none',alpha=.9),arrowprops=dict(arrowstyle='->',color='#cc2b24'))
    save(fig,'simulation_stall')
    fig,ax=plt.subplots(figsize=(6.4,1.25),layout='constrained')
    ax.plot([r['step']/10 for r in trace],[100*r['coverage'] for r in trace],color='#256c9b',lw=1.4)
    ax.axvspan(25,30,color='#e2b467',alpha=.25,label='Last 5 seconds')
    ax.axhline(95,color='#a45031',ls='--',lw=.8,label='Success threshold')
    ax.set(xlabel='Simulation time (s)',ylabel='Overlap (%)',xlim=(0,30),ylim=(0,100))
    ax.legend(fontsize=7,ncol=2,loc='lower right',frameon=False);ax.grid(alpha=.2)
    save(fig,'stall_overlap')
    pd.DataFrame([dict(step=r['step'],seconds=r['step']/10,coverage=r['coverage'],
                       pusher_x=r['observation'][0],pusher_y=r['observation'][1],target_x=r['action'][0],target_y=r['action'][1])
                  for r in trace]).to_csv(DATA/'stall_example_steps.csv',index=False)

    audit=ROOT/'src/pusht_expert_replay_audit/0dd21913eeb7b3bb'
    audit_rows=pd.read_csv(audit/'episode_summary.csv')
    ending=audit_rows[audit_rows.success_only_after_last_action].sort_values('episode_index').iloc[0]
    ep=int(ending.episode_index)
    parquet=hf_hub_download('lerobot/pusht_keypoints','data/chunk-000/file-000.parquet',repo_type='dataset',revision=REVISION,local_files_only=True)
    demonstration=pd.read_parquet(parquet)
    demonstration=demonstration[demonstration.episode_index==ep].sort_values('frame_index')
    observations=np.concatenate([np.stack(demonstration['observation.state']),np.stack(demonstration['observation.environment_state'])],axis=1).astype(np.float32)
    actions=np.stack(demonstration.action).astype(np.float32)
    initialize_landmarks(env,observations[0]);replay_rows=[]
    for t,a in enumerate(actions):
        obs,_,_,_,info=env.unwrapped.step(a)
        replay_rows.append(dict(action_step=t+1,coverage=float(info['coverage'])))
    after=np.concatenate([obs['agent_pos'],obs['environment_state']]).astype(np.float32)
    after_coverage=float(info['coverage'])
    assert np.isclose(after_coverage,ending.replay_final_coverage_after_last_action,atol=1e-5)
    _,before_coverage=image_for(observations[-1])
    assert np.isclose(before_coverage,ending.recorded_endpoint_coverage,atol=1e-5)
    assert before_coverage<.95 and after_coverage>.95
    all_points=np.vstack([observations[-1,2:].reshape(8,2),after[2:].reshape(8,2),observations[-1,:2],after[:2],actions[-1]])
    low=all_points.min(0)-35;high=all_points.max(0)+35
    centre=(low+high)/2;side=max(high-low);bounds=(centre-side/2,centre+side/2)
    fig,axes=plt.subplots(1,2,figsize=(6.4,2.05),layout='constrained')
    panel(axes[0],observations[-1],f'Last recorded state\n{100*before_coverage:.1f}% overlap',action=actions[-1],bounds=bounds)
    panel(axes[1],after,f'After the final recorded command\n{100*after_coverage:.1f}% overlap',bounds=bounds)
    save(fig,'simulation_ending')
    pd.DataFrame(replay_rows).to_csv(DATA/'terminal_example_replay.csv',index=False)
    pd.DataFrame([dict(frame=int(demonstration.iloc[i].frame_index),observation=json.dumps(observations[i].tolist()),action=json.dumps(actions[i].tolist()))
                  for i in range(len(observations))]).to_csv(DATA/'terminal_example_demonstration.csv',index=False)
    meta=dict(version=1,success_example=dict(condition=success_row.condition,checkpoint=success_row.checkpoint_id,
              start=int(success_row.episode_seed),source=str(success_path.relative_to(ROOT)),sha256=sha(success_path),
              steps=len(success['trace']),final_coverage=float(success_row.final_coverage)),
              stall_example=dict(condition=stall_row.condition,checkpoint=stall_row.checkpoint_id,start=int(stall_row.episode_seed),
              source=str(stall_path.relative_to(ROOT)),sha256=sha(stall_path),mean_last50_pusher_step=motion,
              mean_last50_pusher_target_distance=gap,final_coverage=float(stall_row.final_coverage)),
              terminal_example=dict(episode=ep,frames=len(observations),before_final_command_coverage=before_coverage,
              after_final_command_coverage=after_coverage,dataset='lerobot/pusht_keypoints',revision=REVISION,
              audit_source=str((audit/'episode_summary.csv').relative_to(ROOT)),audit_sha256=sha(audit/'episode_summary.csv')),
              selection='First sorted successful LSTM k8 case; first sorted stalled LSTM k4 case with final overlap >=20%; first sorted expert episode crossing 95% only after the final command.',
              rendering='Installed gym-pusht RGB renderer, reconstructed saved ordered landmarks; coverage checked against saved records. Illustrative examples, not aggregate performance estimates.')
    (DATA/'simulation_examples.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(meta,indent=2))
finally:
    env.close()

# Compact result curves for the first of the rubric's two figure pages.
full=pd.read_csv(DATA/'proposal_verified_summary.csv').set_index(['condition','model'])
drift=pd.read_csv(DATA/'compounding_verified_summary.csv')
palette={'MLP':'#a14c22','LSTM':'#256c9b','Transformer':'#4e7848'}
fig,axes=plt.subplots(1,2,figsize=(6.4,2.0),layout='constrained')
for model in ['MLP','LSTM','Transformer']:
    cs=[f'history_k{k}' for k in [1,2,4,8]]
    axes[0].errorbar(range(4),[100*full.loc[(c,model),'success_mean'] for c in cs],
        yerr=[100*full.loc[(c,model),'success_std'] for c in cs],color=palette[model],marker='o',capsize=2,lw=1.2,label=model)
    for k in [1,4]:
        d=drift[(drift.condition==f'history_k{k}')&(drift.model==model)]
        axes[1].plot(d.step/10,d.block_keypoint_rmse_mean,ls='--' if k==1 else '-',color=palette[model],lw=1.3)
axes[0].set_xticks(range(4),['1','2','4','8']);axes[0].set(xlabel='Number of observations k',ylabel='Success (%)',ylim=(0,None))
axes[0].legend(fontsize=7,frameon=False,loc='upper left');axes[1].set(xlabel='Simulation time (s)',ylabel='Difference from human replay\n(RMSE, coordinate units)')
from matplotlib.lines import Line2D
axes[1].legend([Line2D([0],[0],ls='--',color='black'),Line2D([0],[0],color='black')],['k=1','k=4'],fontsize=7,frameon=False,loc='upper left')
for ax in axes:ax.tick_params(labelsize=8);ax.xaxis.label.set_size(8);ax.yaxis.label.set_size(8);ax.grid(alpha=.2)
save(fig,'report_comparison_curves')

# Preserve the official RGB crest unchanged, including its original proportions.
archive=DATA/'ubc_crest_rgb.zip'
if archive.is_file():
    with zipfile.ZipFile(archive) as z:
        (FIG/'ubc_crest_rgb.jpg').write_bytes(z.read('ubc_crest_rgb/ubc-logo-2018-crest-blue-rgb72.jpg'))
        (DATA/'ubc_logo_rules.pdf').write_bytes(z.read('ubc_crest_rgb/ubc_logo_rules.pdf'))
    (DATA/'ubc_crest_source.json').write_text(json.dumps(dict(
        source_page='https://brand.ubc.ca/guidelines/downloads/logos-signatures-and-visual-identity-assets/',
        download='https://assets.brand.ubc.ca/downloads/ubc_crest_rgb.zip',zip_sha256=sha(archive),
        member='ubc_crest_rgb/ubc-logo-2018-crest-blue-rgb72.jpg',image_sha256=sha(FIG/'ubc_crest_rgb.jpg'),
        modifications='None; embedded original RGB JPG with aspect ratio preserved.'),indent=2),encoding='utf-8')
print('Rendered simulation, stalling and ending figures; prepared official RGB crest and compact comparison curves.')
