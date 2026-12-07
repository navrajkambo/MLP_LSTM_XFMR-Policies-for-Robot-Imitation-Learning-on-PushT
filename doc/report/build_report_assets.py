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
DATA = HERE / 'data'
FIG = HERE / 'figures'
for folder in (DATA, FIG):
    folder.mkdir(exist_ok=True)

sources = [(STUDY / n) for n in ['offline_summary.csv', 'offline_seed_means.csv', 'offline_runs.csv', 'training_plan.csv', 'study.json']]
sources += [(SIM / n) for n in ['episodes.csv', 'model_history_summary.csv', 'fold_means_by_seed.csv', 'paired_difference_summary.csv', 'paired_seed_differences.csv', 'per_checkpoint_summary.csv', 'history_simulator_protocol.json']]
sources += [(ROOT / 'doc' / n) for n in ['PushT_LSTM_Comparison_Summary.csv', 'PushT_Execution_Comparison_summary.csv']]
manifest = []
for source in sources:
    target = DATA / source.name
    shutil.copyfile(source, target)
    manifest.append({'source': str(source.relative_to(ROOT)).replace('\\', '/'),
                     'copy': 'data/' + target.name,
                     'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})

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
(HERE/'provenance.json').write_text(json.dumps({'study_id':STUDY.name,'simulator_id':SIM.name,
 'verified_episodes':4500,'verified_checkpoints':90,'missing':0,'duplicates':0,
 'aggregation':'Mean over starts per checkpoint; folds within training seed; mean and sample SD across three seeds.',
 'sources':manifest},indent=2),encoding='utf-8')
print('Verified 4,500 episodes, 90 checkpoints, six summaries. Tables and figures refreshed.')
