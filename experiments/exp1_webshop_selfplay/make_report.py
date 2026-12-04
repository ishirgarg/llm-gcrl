"""Builds report.pdf for experiment 1 from the per-run records in data/ (written by export_runs.py): figures and
generated tables go to build/ (not committed), then pdflatex compiles report.tex.

Usage: python make_report.py   (needs numpy, matplotlib and pdflatex)
"""
import glob
import gzip
import json
import os
import statistics
import subprocess

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, 'build')
LATE = 125  # the results tables average the evaluations from this iteration on (125, 130, ..., 150)

ARMS = ['reference', 'plain', 'her-g0.8-c0.5', 'her-g0.8-c1.0', 'her-g0.8-c0.25', 'her-g0.3-c0.5', 'her-all-c0.5',
        'imitation-0.1', 'skewfit-mega', 'combined']
ARM_NAMES = {'reference': 'Reference (human goals)', 'plain': 'Plain self-play',
             'her-g0.8-c0.5': r'HER $\tau=0.8$, $\lambda=0.5$', 'her-g0.8-c1.0': r'HER $\tau=0.8$, $\lambda=1$',
             'her-g0.8-c0.25': r'HER $\tau=0.8$, $\lambda=0.25$', 'her-g0.3-c0.5': r'HER $\tau=0.3$, $\lambda=0.5$',
             'her-all-c0.5': r'HER all groups, $\lambda=0.5$', 'imitation-0.1': r'Imitation $\beta=0.1$',
             'skewfit-mega': 'Skew-Fit + MEGA', 'combined': 'Combined'}
ARM_COLORS = dict(zip(ARMS, plt.get_cmap('tab10').colors))
LRS = ['4e-6', '8e-6', '1.6e-5', '3.2e-5', '6.4e-5']
LR_COLORS = dict(zip(LRS, plt.get_cmap('viridis')(np.linspace(0, 0.9, len(LRS)))))
PANELS = [  # (title, which runs); launch 1's reference and plain self-play at 8e-6 appear in (a) and (b)
    ('(a) LR sweep: reference vs plain self-play',
     lambda r: r['arm'] in ('reference', 'plain') and (r['launch'] == 1 or r['learning_rate'] == '6.4e-5')),
    ('(b) All arms, LR 8e-6 (launch 1)', lambda r: r['launch'] == 1 and r['learning_rate'] == '8e-6'),
    ('(c) All arms, LR 3.2e-5 (launch 2)', lambda r: r['launch'] == 2 and r['learning_rate'] == '3.2e-5'),
]
# Settings shared by every run (checked against each run's args.json; report.tex's hyperparameter table states them).
SHARED_ARGS = dict(seed=0, minibatches=4, explore_episodes=64, goals_per_iteration=16, max_goal_attributes=2,
                   novelty_hint=1, achievability_window=32, max_turns=20, max_turn_tokens=4096, max_page_chars=20000,
                   eval_every=5, eval_goals=200, test_goals=500, random_product_goals=200)

# Metric sources (x axis): eval = every 5 iterations; iteration = once per self-play iteration (metrics.jsonl);
# step = Tunix's per-step tensorboard scalars (one step = one iteration); update = Tunix's per-optimizer-update
# scalars (4 per iteration); sync = one per weight sync to vLLM (once per iteration); hardware = per minute.
SMOOTH = {'eval': 1, 'iteration': 5, 'step': 5, 'update': 20, 'sync': 5, 'hardware': 10}
LOG_Y = {'actor/train/is_ratio/max', 'actor/train/is_ratio/mean', 'actor/train/grad_norm'}  # heavy-tailed spikes
XLABEL = {'eval': 'iteration', 'iteration': 'iteration', 'step': 'iteration', 'update': 'optimizer update',
          'sync': 'weight sync (= iteration)', 'hardware': 'minutes since start'}
SETS = [('human', 'human dev goals'), ('random_product', 'random-product goals')]
CAPS = [('truncated', 'episodes stopped by the token budget',
         'Fraction of {} episodes stopped because the episode reached the 16,384-token budget.'),
        ('turn_limit', 'episodes ending at the turn limit',
         'Fraction of {} episodes that reached 20 turns without the agent buying (for the explorer: including '
         'forced purchases).'),
        ('response_cut', 'responses cut at the per-turn cap',
         'Fraction of {} responses (turns) cut off at the 4,096-token per-turn cap.')]

# (key, source, display name, definition)
METRICS = []
for _key, _name in SETS:
    METRICS += [
        (f'eval/{_key}_success', 'eval', f'Eval success rate, {_name}',
         f'Fraction of the 200 {_name} whose episode bought a product with reward 1.'),
        (f'eval/{_key}_score', 'eval', f'Eval mean reward, {_name}', f'Mean WebShop reward over the 200 {_name}.'),
        (f'eval/{_key}_purchase_rate', 'eval', f'Eval purchase rate, {_name}',
         f'Fraction of {_name} episodes that ended in a purchase.')]
    METRICS += [(f'eval/{_key}_{cap}', 'eval', f'Eval, {_name}: {label}', text.format(_name))
                for cap, label, text in CAPS]
METRICS += [
    ('time/eval', 'eval', 'Evaluation phase duration (s)',
     'Wall-clock seconds of the evaluation phase (at iteration 150 it also runs the 1,000 test episodes).'),
    ('explore/purchase_rate', 'iteration', 'Explorer purchase rate',
     'Fraction of the 64 explorer episodes ending in a purchase (by the agent or forced at the turn limit).'),
    ('explore/forced_purchase_rate', 'iteration', 'Explorer forced-purchase rate',
     'Fraction of explorer episodes in which the environment bought the product on the page at the turn limit.'),
    ('explore/goal_rate', 'iteration', 'Explorer goal yield',
     'Fraction of explorer episodes whose purchase gave a goal (a product with at least one visible attribute).'),
] + [(f'explore/{cap}', 'iteration', f'Explorer: {label}', text.format('explorer')) for cap, label, text in CAPS] + [
    ('explore/distinct_bins', 'iteration', 'Distinct product types among new goals',
     "Number of distinct product types (search queries) among this iteration's explorer goals."),
    ('explore/heldout_product_goals', 'iteration', 'Explorer goals for held-out products',
     'Explorer goals whose product is an evaluation product; they are discarded.'),
    ('archive/new_bins', 'iteration', 'New product types added to the archive',
     'Product types (bins) first added this iteration.'),
    ('archive/goals', 'iteration', 'Goals in the archive', 'Total goals in the archive; goals are never removed.'),
    ('archive/bins', 'iteration', 'Product types in the archive', 'Number of distinct bins in the archive.'),
    ('archive/entropy', 'iteration', 'Archive entropy over product types (nats)',
     r"$-\sum_b q_b \log q_b$ with $q_b = N_b / \sum_{b'} N_{b'}$."),
    ('time/explore', 'iteration', 'Exploration phase duration (s)', 'Wall-clock seconds of the exploration phase.'),
    ('practice/score', 'iteration', 'Practice mean reward',
     'Mean reward of the 128 practice episodes (16 goals $\\times$ 8) against their goals.'),
    ('practice/success', 'iteration', 'Practice success rate', 'Fraction of practice episodes with reward 1.'),
    ('practice/purchase_rate', 'iteration', 'Practice purchase rate',
     'Fraction of practice episodes ending in a purchase.'),
    ('practice/invalid_turn_rate', 'iteration', 'Practice invalid-turn rate',
     'Fraction of practice turns without a valid action: no tool call, several calls, or a call the page rejects.'),
    ('practice/turns', 'iteration', 'Practice turns per episode', 'Mean turns per practice episode.'),
    ('practice/retokenized', 'iteration', 'Practice episodes with re-tokenization mismatch',
     'Fraction of practice episodes whose trained tokens differ from their chat tokenized afresh '
     '(Section~\\ref{sec:agent}).'),
] + [(f'practice/{cap}', 'iteration', f'Practice: {label}', text.format('practice')) for cap, label, text in CAPS] + [
    ('time/practice', 'iteration', 'Practice phase duration (s)', 'Wall-clock seconds of the practice phase.'),
    ('learn/rows', 'iteration', 'Training sequences per iteration',
     'Episodes trained this iteration: GRPO, HER-relabeled and imitation rows.'),
    ('learn/her_groups', 'iteration', 'HER-relabeled groups per iteration', 'Practice groups relabeled by HER.'),
    ('learn/imitation', 'iteration', 'Imitated explorer demos per iteration', 'Explorer demos cloned this iteration.'),
    ('learn/her_reward', 'iteration', 'Mean reward under relabeled goals',
     'Mean reward of the relabeled buyers against their new goal (0 when nothing was relabeled).'),
    ('train/is_weight_sampled', 'iteration', 'TIS weight, sampled episodes (iteration mean)',
     r'Mean $w_t$ over trained tokens of episodes trained under their own instruction.'),
    ('train/is_clipped_sampled', 'iteration', 'TIS clipped fraction, sampled episodes',
     r'Fraction of those tokens with $\pi_{\mathrm{old}}/\mu > C$.'),
    ('train/is_weight_relabeled', 'iteration', 'TIS weight, HER-relabeled episodes (iteration mean)',
     r'Mean $w_t$ over trained tokens of relabeled episodes.'),
    ('train/is_clipped_relabeled', 'iteration', 'TIS clipped fraction, HER-relabeled episodes',
     r'Fraction of relabeled tokens with $\pi_{\mathrm{old}}/\mu > C$.'),
    ('train/rollout_logprob_gap', 'iteration', 'Trainer vs vLLM log-prob gap (nats/token)',
     r'Mean $|\log\pi_{\mathrm{old}} - \log\mu|$ over trained tokens of sampled (not relabeled) episodes.'),
    ('time/train', 'iteration', 'Training phase duration (s)',
     "Seconds from handing the iteration's batch to the trainer until the next iteration starts "
     '(log-probs, 4 updates, weight sync).'),
]
UPDATE_TAGS = [
    ('loss', 'Total loss', r'Loss of the update ($\mathcal{L}$, Eq.~\ref{eq:loss}; no KL term).'),
    ('unreduced_pg_loss', 'Policy-gradient loss, as optimized',
     r'$\mathcal{L}$ with the aggregation used for the gradient.'),
    ('reduced_pg_loss', 'Policy-gradient loss, per-sequence mean',
     'The same loss averaged per sequence first (logged only).'),
    ('pg_loss/unclipped_mean', 'Unclipped surrogate, token mean', r'Mean of $-A\,w_t\rho_t$ over trained tokens.'),
    ('pg_loss/clipped_mean', 'Clipped surrogate, token mean',
     r'Mean of $-A\,w_t\,\mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon_h)$ over trained tokens.'),
    ('pg_clipfrac', 'PPO clip fraction', 'Fraction of trained tokens where the clipped term is the larger one.'),
    ('pg_clipfrac_lower', 'Dual-clip fraction (unused)', 'Dual clipping is off; always 0.'),
    ('is_ratio/mean', r'Policy ratio $\rho$, mean',
     r'Mean of $\rho_t = \pi_\theta/\pi_{\mathrm{old}}$ over trained tokens.'),
    ('is_ratio/max', r'Policy ratio $\rho$, max', r'Maximum $\rho_t$ in the update.'),
    ('is_ratio/min', r'Policy ratio $\rho$, min', r'Minimum $\rho_t$ in the update.'),
    ('log_ratio/abs_mean', r'$|\log\rho|$, mean', r'Mean $|\log\rho_t|$ over trained tokens.'),
    ('ppo_kl', r'Approximate KL to $\pi_{\mathrm{old}}$', r'Mean of $-\log\rho_t$ over trained tokens.'),
    ('kl', 'KL to the reference model (unused)', r'Not computed ($\beta_{\mathrm{KL}} = 0$); always 0.'),
    ('kl_loss', 'KL loss term (unused)', r'Not computed ($\beta_{\mathrm{KL}} = 0$); always 0.'),
    ('entropy', 'Policy entropy (not computed)', 'Skipped to save memory (src/tunix_run.py); always 0.'),
    ('perplexity', 'Perplexity of trained tokens', r'$\exp$ of the mean negative log-likelihood of trained tokens.'),
    ('advantage/abs_mean', r'Advantage $|A|$, mean', 'Mean absolute advantage over trained tokens.'),
    ('advantage/max', 'Advantage, max', 'Maximum advantage in the update.'),
    ('advantage/min', 'Advantage, min', 'Minimum advantage in the update.'),
    ('advantage/nonzero_frac', 'Fraction of tokens with nonzero advantage', 'Over trained tokens.'),
    ('sampler_is/weight_mean', r'TIS weight $w$, mean (per update)', r'Mean $w_t$ in the update.'),
    ('sampler_is/weight_min', r'TIS weight $w$, min (per update)', r'Minimum $w_t$ in the update.'),
    ('grad_norm', 'Gradient norm (before clipping)', 'Global norm of the LoRA gradient; clipped to 1 for the step.'),
    ('learning_rate', 'Learning rate', 'AdamW learning rate of the update.'),
]
METRICS += [(f'actor/train/{tag}', 'update', name, text) for tag, name, text in UPDATE_TAGS]
METRICS += [
    ('packing/train/dummy_ratio', 'step', 'Packing: padding fraction',
     'Fraction of the tokens in packed 16,384-token rows that are padding.'),
    ('packing/train/seqs_per_pack', 'step', 'Packing: episodes per packed row', 'Mean episodes per packed row.'),
    ('perf/train/global_step_time', 'step', 'Tunix step time (s)',
     'Wall-clock seconds per Tunix step (one iteration).'),
    ('lora/update_norm', 'sync', 'LoRA update norm at weight sync',
     r'$\|\Delta\|_F$ over all adapted matrices, $\Delta = \frac{\alpha}{r} A B$ (Section~\ref{sec:lora}).'),
    ('lora/lost_fraction', 'sync', 'Fraction of the LoRA update lost to bf16 rounding',
     r'$\|\mathrm{bf16}(W + \Delta) - W - \Delta\|_F / \|\Delta\|_F$ for the weights sent to vLLM.'),
    ('hw/hbm_mean', 'hardware', 'TPU HBM in use (mean over the 4 chips)', 'Fraction of HBM in use, per-minute mean.'),
    ('hw/hbm_max', 'hardware', 'TPU HBM in use (max over the 4 chips)', 'Per-minute maximum over chips and samples.'),
    ('hw/duty', 'hardware', 'TPU duty cycle (%)', 'Per-minute mean TensorCore duty cycle over the 4 chips.'),
]
GROUPS = [('Evaluation', ('eval/', 'time/eval')),
          ('Exploration and goal archive', ('explore/', 'archive/', 'time/explore')),
          ('Practice episodes', ('practice/', 'time/practice')),
          ('Training batch', ('learn/',)),
          ('Importance weights (per iteration)', ('train/', 'time/train')),
          ('Trainer (per optimizer update)', ('actor/train/',)),
          ('Packing, step time and weight sync', ('packing/', 'perf/', 'lora/')),
          ('Hardware', ('hw/',))]
TEST_KEYS = {f'eval/test_{s}_{m}' for s in ('human', 'templated')
             for m in ('success', 'score', 'purchase_rate', 'truncated', 'turn_limit', 'response_cut')}


def load_runs():
    runs = []
    for path in sorted(glob.glob(os.path.join(HERE, 'data', '*.json.gz'))):
        with gzip.open(path, 'rt') as f:
            runs.append(json.load(f))
    for run in runs:
        mismatched = {k: run['args'][k] for k, v in SHARED_ARGS.items() if run['args'][k] != v}
        if mismatched:
            raise ValueError(f"{run['run_id']}: settings differ from SHARED_ARGS: {mismatched}")
    return runs


def series(run, key, source):
    """(x, y) arrays of one metric of one run, or None if the run did not record it."""
    if source in ('eval', 'iteration'):
        points = [(m['iteration'], m[key]) for m in run['metrics'] if key in m]
    elif source in ('step', 'update'):
        points = run['tensorboard'].get(key, [])
    elif source == 'sync':
        column = 0 if key == 'lora/update_norm' else 1
        points = [(i, sync[column]) for i, sync in enumerate(run['lora_sync'])]
    else:
        column = {'hw/hbm_mean': 1, 'hw/hbm_max': 2, 'hw/duty': 3}[key]
        points = [(row[0], row[column]) for row in run['hardware_per_minute']]
    if not points:
        return None
    x, y = (np.asarray(v, float) for v in zip(*points))
    return x, y


def smooth(y, window):
    """Trailing moving average (shorter windows at the start)."""
    if window <= 1 or len(y) < window:
        return y
    head = np.cumsum(y[:window - 1]) / np.arange(1, window)
    return np.concatenate([head, np.convolve(y, np.ones(window) / window, mode='valid')])


def style(run, panel):
    if panel == 0:
        return dict(color=LR_COLORS[run['learning_rate']], linestyle='-' if run['arm'] == 'reference' else '--')
    return dict(color=ARM_COLORS[run['arm']], linestyle='-')


def plot_metric(runs, key, source, name, filename, height=1.85):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, height), sharey=True, layout='constrained')
    for panel, (title, select) in enumerate(PANELS):
        ax, drawn = axes[panel], 0
        for run in runs:
            data = series(run, key, source) if select(run) else None
            if data is not None:
                ax.plot(data[0], smooth(data[1], SMOOTH[source]), linewidth=0.9, **style(run, panel))
                drawn += 1
        if not drawn:
            ax.text(0.5, 0.5, 'not recorded', ha='center', va='center', transform=ax.transAxes, fontsize=7,
                    color='gray')
        ax.set_title(title, fontsize=6.5)
        ax.tick_params(labelsize=6)
        ax.set_xlabel(XLABEL[source], fontsize=6.5)
        ax.grid(alpha=0.3, linewidth=0.4)
        if key in LOG_Y:
            ax.set_yscale('log')
    window = SMOOTH[source]
    note = f'   (trailing moving average over {window} points)' if window > 1 else '   (raw)'
    if key in LOG_Y:
        note += ', log scale'
    fig.suptitle(f'{name}   [{key}]{note}', fontsize=8, x=0.01, ha='left')
    fig.savefig(os.path.join(BUILD, filename), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    return filename


def legend_figure():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.35))
    handles = [plt.Line2D([], [], color=LR_COLORS[lr], label=f'LR {lr}') for lr in LRS]
    handles += [plt.Line2D([], [], color='black', linestyle='-', label='reference'),
                plt.Line2D([], [], color='black', linestyle='--', label='plain self-play')]
    axes[0].legend(handles=handles, loc='center', ncol=2, fontsize=7, frameon=False, title='Panel (a)',
                   title_fontsize=7)
    handles = [plt.Line2D([], [], color=ARM_COLORS[arm], label=ARM_NAMES[arm]) for arm in ARMS]
    axes[1].legend(handles=handles, loc='center', ncol=2, fontsize=7, frameon=False, title='Panels (b) and (c)',
                   title_fontsize=7)
    for ax in axes:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(BUILD, 'legend.pdf'))
    plt.close(fig)


def tex(text):
    """Escape LaTeX specials outside $...$ math (text may use \\ref and math)."""
    parts = text.split('$')
    for i in range(0, len(parts), 2):
        for char in '%&#_':
            parts[i] = parts[i].replace(char, '\\' + char)
    return '$'.join(parts)


def tex_key(key):
    return '\\texttt{' + key.replace('_', r'\_').replace('/', r'/\allowbreak ') + '}'


def pct(value):
    return '--' if value is None else f'{100 * value:.1f}'


def table_order(runs, launch):
    main_lr = '8e-6' if launch == 1 else '3.2e-5'
    order = {arm: i for i, arm in enumerate(ARMS)}
    return sorted((r for r in runs if r['launch'] == launch),
                  key=lambda r: (r['learning_rate'] != main_lr, float(r['learning_rate']), order[r['arm']]))


def results_table(runs, launch):
    lines = [r'\begin{tabular}{llrrrrrrr}', r'\toprule',
             r'& & \multicolumn{3}{c}{Human dev (200 goals)} & Rand.\ product & \multicolumn{3}{c}{Test (500 goals), '
             r'after training} \\',
             r'\cmidrule(lr){3-5}\cmidrule(lr){6-6}\cmidrule(lr){7-9}',
             r'Arm & LR & it.\,0 succ. & late succ. & late reward & late succ. & human succ. & human reward & '
             r'templ.\ succ. \\', r'\midrule']
    previous_lr = None
    for run in table_order(runs, launch):
        if previous_lr is not None and run['learning_rate'] != previous_lr:
            lines.append(r'\addlinespace')
        previous_lr = run['learning_rate']
        evals = [m for m in run['metrics'] if 'eval/human_success' in m]
        late, mark = [m for m in evals if m['iteration'] >= LATE], ''
        if not late:  # stopped early: its last six evaluations
            late, mark = evals[-6:], r'$^\dagger$'
        final = next((m for m in run['metrics'] if 'eval/test_human_success' in m), {})
        mean = lambda key: statistics.mean(m[key] for m in late)  # noqa: E731
        human_reward = final.get('eval/test_human_score')
        lines.append(' & '.join([
            ARM_NAMES[run['arm']] + mark, run['learning_rate'], pct(evals[0]['eval/human_success']),
            pct(mean('eval/human_success')), f"{mean('eval/human_score'):.3f}",
            pct(mean('eval/random_product_success')), pct(final.get('eval/test_human_success')),
            '--' if human_reward is None else f'{human_reward:.3f}',
            pct(final.get('eval/test_templated_success'))]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def test_table(runs):
    """Every final test metric of every run."""
    columns = ['success', 'score', 'purchase_rate', 'truncated', 'turn_limit', 'response_cut']
    head = r'succ. & reward & bought & budget & turn lim. & cut'
    lines = [r'\setlength{\tabcolsep}{2.4pt}\begin{tabular}{llrrrrrrrrrrrr}', r'\toprule',
             r'& & \multicolumn{6}{c}{Human wording} & \multicolumn{6}{c}{Template wording} \\',
             r'\cmidrule(lr){3-8}\cmidrule(lr){9-14}', f'Arm & LR & {head} & {head} \\\\', r'\midrule']
    for launch in (1, 2):
        lines.append(f'\\multicolumn{{14}}{{l}}{{\\emph{{Launch {launch}}}}} \\\\')
        for run in table_order(runs, launch):
            final = next((m for m in run['metrics'] if 'eval/test_human_success' in m), {})
            cells = []
            for wording in ('human', 'templated'):
                for column in columns:
                    value = final.get(f'eval/test_{wording}_{column}')
                    cells.append('--' if value is None else f'{value:.3f}' if column == 'score' else pct(value))
            lines.append(' & '.join([ARM_NAMES[run['arm']], run['learning_rate'], *cells]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def arms_table(runs):
    """Each arm's settings, read from its runs' args.json (an arm has the same settings in every run)."""
    settings = {}
    for run in runs:
        a = run['args']
        selfplay = a['goal_source'] == 'selfplay'
        row = ('self-play archive' if selfplay else 'human train split',
               f"{a['skew_alpha']:g}" if selfplay else '--',
               ('yes' if a['achievability'] else 'no') if selfplay else '--',
               ('all' if a['her_max_group_mean'] > 1 else f"{a['her_max_group_mean']:g}") if a['her'] else '--',
               f"{a['her_coef']:g}" if a['her'] else '--',
               f"{a['imitation_coef']:g}" if a['imitation_coef'] > 0 else '--')
        if settings.setdefault(run['arm'], row) != row:
            raise ValueError(f"arm {run['arm']} has different settings in {run['run_id']}")
    lines = [r'\begin{tabular}{lllllll}', r'\toprule',
             r'Arm & Practice goals & Skew $\alpha$ & MEGA $4p(1-p)$ & HER gate $\tau$ & HER $\lambda$ & '
             r'Imitation $\beta$ \\', r'\midrule']
    lines += [f'{ARM_NAMES[arm]} & ' + ' & '.join(settings[arm]) + r' \\' for arm in ARMS if arm in settings]
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def runs_table(runs):
    lines = [r'\begin{tabular}{lrrlrp{5.4cm}}', r'\toprule',
             r'Arm & LR & Launch & Log directory & Iters & Note \\', r'\midrule']
    order = lambda r: (r['launch'], r['log_dir'].split('/')[0], int(r['log_dir'].split('-')[-1]))  # noqa: E731
    for run in sorted(runs, key=order):
        iterations = max(m['iteration'] for m in run['metrics'] if 'practice/score' in m) + 1
        lines.append(f"{ARM_NAMES[run['arm']]} & {run['learning_rate']} & {run['launch']} & "
                     f"\\texttt{{{run['log_dir']}}} & {iterations} & \\footnotesize {tex(run['note'])} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def glossary(groups):
    lines = []
    for title, metrics in groups:
        lines += [f'\\paragraph{{{title}.}}',
                  r'\begin{description}[leftmargin=1em, itemsep=1pt, parsep=0pt, font=\normalfont\small]']
        lines += [f'\\item[{tex_key(key)}] \\textbf{{{tex(name)}.}} {tex(text)}' for key, _, name, text in metrics]
        lines.append(r'\end{description}')
    return '\n'.join(lines)


def check_coverage(runs, groups):
    """Every recorded metric has a plot."""
    assert sum(len(members) for _, members in groups) == len(METRICS), 'a metric is in no group'
    plotted = {key for key, *_ in METRICS}
    missing = {tag for run in runs for tag in run['tensorboard']} - plotted
    missing |= {key for run in runs for m in run['metrics'] for key in m} - plotted - TEST_KEYS - {'iteration'}
    if missing:
        raise ValueError(f'recorded metrics without a plot: {sorted(missing)}')


def main():
    os.makedirs(BUILD, exist_ok=True)
    runs = load_runs()
    groups = [(title, [m for m in METRICS if m[0].startswith(prefixes)]) for title, prefixes in GROUPS]
    check_coverage(runs, groups)
    legend_figure()
    for key, name in (('eval/human_success', 'Eval success rate, human dev goals'),
                      ('eval/random_product_success', 'Eval success rate, random-product goals')):
        plot_metric(runs, key, 'eval', name, f"main_{key.split('/')[1]}.pdf", height=2.2)
    plots = []
    for index, (title, members) in enumerate(groups):
        plots.append(f'\\subsection{{{title}}}')
        for number, (key, source, name, _) in enumerate(members):
            filename = plot_metric(runs, key, source, name, f'metric_{index:02d}_{number:02d}.pdf')
            plots.append(f'\\noindent\\includegraphics[width=\\textwidth]{{build/{filename}}}\\par\\medskip')
    outputs = {'glossary.tex': glossary(groups), 'plots.tex': '\n'.join(plots), 'arms.tex': arms_table(runs),
               'runs.tex': runs_table(runs), 'results_launch1.tex': results_table(runs, 1),
               'results_launch2.tex': results_table(runs, 2), 'test.tex': test_table(runs),
               'counts.tex': f'\\newcommand{{\\numruns}}{{{len(runs)}}}\\newcommand{{\\nummetrics}}{{{len(METRICS)}}}'}
    for name, text in outputs.items():
        with open(os.path.join(BUILD, name), 'w') as f:
            f.write(text + '\n')
    for _ in range(2):  # twice: the table of contents and references
        subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', '-output-directory', BUILD,
                        'report.tex'], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    os.replace(os.path.join(BUILD, 'report.pdf'), os.path.join(HERE, 'report.pdf'))
    print(f'{len(runs)} runs, {len(METRICS)} metrics -> report.pdf')


if __name__ == '__main__':
    main()
