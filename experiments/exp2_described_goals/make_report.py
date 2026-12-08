"""Builds report.pdf for experiment 2 from the per-run records in data/ (written by export_runs.py): figures and
generated tables go to build/ (not committed), then pdflatex compiles report.tex.

Usage: python make_report.py   (needs numpy, matplotlib and pdflatex)
"""
import gzip
import json
import os
import random
import statistics
import subprocess

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, 'build')
LATE = 125  # the results table averages the evaluations from this iteration on

# (run id, goal deletion, judge sees the source trajectory, color, line style)
RUNS = [('A1', 'none', 0, '#2a78d6', '-'), ('B1', 'zero_variance', 0, '#eb6834', '-'),
        ('A2', 'none', 1, '#1baf7a', '--'), ('B2', 'zero_variance', 1, '#eda100', '--')]
RUN_NAMES = {'A1': 'A1: no deletion, judge without source', 'B1': 'B1: deletion, judge without source',
             'A2': 'A2: no deletion, judge with source', 'B2': 'B2: deletion, judge with source'}
STYLE = {run: dict(color=color, linestyle=line) for run, _, _, color, line in RUNS}
# Settings shared by every run (checked against each run's args.json; report.tex's hyperparameter table states them).
SHARED_ARGS = dict(seed=0, minibatches=4, goals_per_iteration=16, judge_max_tokens=4096, max_turns=20,
                   max_turn_tokens=4096, max_page_chars=20000, eval_every=5, eval_goals=200, test_goals=500,
                   judge_model='Qwen/Qwen3-4B', judge_prompt_budget=36864,
                   judge_sampling={'temperature': 0.6, 'top_p': 0.95, 'top_k': 20})

# Metric sources (x axis): eval = every 5 iterations; iteration = once per iteration (metrics.jsonl); step = Tunix's
# per-step tensorboard scalars (one per trained iteration); update = per optimizer update (4 per trained iteration);
# sync = one per weight sync to vLLM; hardware = per minute.
SMOOTH = {'eval': 1, 'iteration': 5, 'step': 5, 'update': 20, 'sync': 5, 'hardware': 10}
LOG_Y = {'actor/train/is_ratio/max', 'actor/train/grad_norm', 'sampler_trainer/train/logp_diff_max'}
XLABEL = {'eval': 'iteration', 'iteration': 'iteration', 'step': 'trained iteration (Tunix step)',
          'update': 'optimizer update', 'sync': 'weight sync (= trained iteration)', 'hardware': 'minutes since start'}
CAPS = [('truncated', 'episodes stopped by the token budget',
         'Fraction of {} episodes stopped because the episode reached the 16,384-token budget.'),
        ('turn_limit', 'episodes ending at the turn limit',
         'Fraction of {} episodes that reached 20 turns without buying.'),
        ('response_cut', 'responses cut at the per-turn cap',
         'Fraction of {} responses (turns) cut off at the 4,096-token per-turn cap.')]

# (key, source, display name, definition)
METRICS = [
    ('eval/human_success', 'eval', 'Eval success rate, human dev goals',
     'Fraction of the 200 human dev goals whose episode bought a product with WebShop reward 1.'),
    ('eval/human_score', 'eval', 'Eval mean reward, human dev goals', 'Mean WebShop reward over the 200 goals.'),
    ('eval/human_purchase_rate', 'eval', 'Eval purchase rate, human dev goals',
     'Fraction of evaluation episodes that ended in a purchase.'),
] + [(f'eval/human_{cap}', 'eval', f'Eval, human dev goals: {label}', text.format('evaluation'))
     for cap, label, text in CAPS] + [
    ('time/eval', 'eval', 'Evaluation phase duration (s)',
     'Wall-clock seconds of the evaluation phase (after the last iteration it also runs the 500 test episodes).'),
    ('practice/success', 'iteration', 'Practice success rate (judge)',
     'Fraction of the 128 practice episodes the judge answered YES for (parse failures and cut-off judgments count '
     'as NO).'),
    ('practice/purchase_rate', 'iteration', 'Practice purchase rate',
     'Fraction of practice episodes ending in a purchase.'),
    ('practice/invalid_turn_rate', 'iteration', 'Practice invalid-turn rate',
     'Fraction of practice turns without a valid action: no tool call, several calls, or a call the page rejects.'),
    ('practice/turns', 'iteration', 'Practice turns per episode', 'Mean turns per practice episode.'),
    ('practice/retokenized', 'iteration', 'Practice episodes with re-tokenization mismatch',
     'Fraction of practice episodes whose trained tokens differ from their chat tokenized afresh '
     '(Section~\\ref{sec:agent}).'),
] + [(f'practice/{cap}', 'iteration', f'Practice: {label}', text.format('practice')) for cap, label, text in CAPS] + [
    ('time/practice', 'iteration', 'Practice phase duration (s)',
     "Wall-clock seconds from the start of the iteration's practice rollouts until every judgment and description "
     'returned.'),
    ('archive/live', 'iteration', 'Live goals in the archive',
     'Goals that can be drawn: added and not deleted (including the open goal).'),
    ('archive/added', 'iteration', 'Goals added per iteration', 'Described goals added this iteration (at most 128).'),
    ('archive/deleted', 'iteration', 'Goals deleted per iteration',
     'Goals deleted this iteration because a practice group of theirs had no reward variance (B runs only).'),
    ('archive/total_ever', 'iteration', 'Goals ever added', 'All goals in the archive, deleted ones included.'),
    ('archive/seed_draws', 'iteration', 'Draws of the open goal',
     'How many of the 16 practice goals were the open goal (all 16 at iteration 0).'),
    ('describe/parse_failure', 'iteration', 'Describer failure rate',
     'Fraction of descriptions with no non-empty \\texttt{<goal>} answer after the reasoning (cut-off outputs '
     'included).'),
    ('describe/cut_off', 'iteration', 'Describer outputs cut off',
     'Fraction of descriptions that reached the 4,096-token output cap.'),
    ('describe/too_long', 'iteration', 'Described goals too long for the policy',
     "Fraction of descriptions whose goal would make the policy's first prompt exceed 1,024 tokens (not added)."),
    ('describe/prompt_cut_rate', 'iteration', 'Describer prompts cut to fit',
     'Fraction of describer prompts that needed steps omitted to fit the 36,864-token prompt budget.'),
    ('describe/goal_chars', 'iteration', 'Length of described goals (characters)',
     'Mean number of characters of the goals added this iteration.'),
    ('describe/distinct_goals', 'iteration', 'Distinct goal texts added per iteration',
     'Number of distinct texts among the goals added this iteration (of at most 128).'),
    ('describe/time', 'iteration', 'Describer wait after the rollouts (s)',
     'Seconds between the end of the last practice rollout and the last description returning.'),
    ('judge/parse_failure', 'iteration', 'Judge failure rate',
     'Fraction of judgments with no YES/NO \\texttt{<verdict>} after the reasoning (cut-off outputs included).'),
    ('judge/cut_off', 'iteration', 'Judge outputs cut off', 'Fraction of judgments that reached the 4,096-token cap.'),
    ('judge/prompt_cut_rate', 'iteration', 'Judge prompts cut to fit',
     'Fraction of judge prompts that needed steps omitted to fit the 36,864-token prompt budget.'),
    ('judge/latency_p50', 'iteration', 'Judge call latency, median (s)',
     'Median seconds per judge call, from the first request to the answer (retries included).'),
    ('judge/latency_p90', 'iteration', 'Judge call latency, 90th percentile (s)', '90th percentile of the same.'),
    ('judge/time', 'iteration', 'Judge wait after the rollouts (s)',
     'Seconds between the end of the last practice rollout and the last judgment returning.'),
    ('learn/rows', 'iteration', 'Training rows per iteration',
     'Practice episodes trained this iteration: all 8 episodes of every group with reward variance.'),
    ('learn/groups_with_variance', 'iteration', 'Groups with reward variance', 'Of the 16 practice groups.'),
    ('learn/skipped_update', 'iteration', 'Iteration not trained',
     '1 if the iteration had fewer than 4 rows, so it was not trained and the next iteration ran in its place.'),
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
    ('sampler_is/train/weight_mean', 'step', r'TIS weight $w$, mean (per iteration)',
     r'Mean $w_t$ over the trained tokens of the iteration, computed before the first update.'),
    ('sampler_is/train/weight_max', 'step', r'TIS weight $w$, max (per iteration)', r'Maximum $w_t$ (capped at $C = 2$).'),
    ('sampler_is/train/frac_clipped_at_threshold', 'step', 'TIS clipped fraction',
     r'Fraction of trained tokens with $\pi_{\mathrm{old}}/\mu > C$.'),
    ('sampler_trainer/train/logp_diff_mean', 'step', 'Trainer vs vLLM log-prob gap, mean (nats/token)',
     r'Mean $|\log\pi_{\mathrm{old}} - \log\mu|$ over trained tokens.'),
    ('sampler_trainer/train/logp_diff_max', 'step', 'Trainer vs vLLM log-prob gap, max (nats)',
     r'Maximum $|\log\pi_{\mathrm{old}} - \log\mu|$ over trained tokens.'),
    ('sampler_trainer/train/prob_diff_mean', 'step', 'Trainer vs vLLM probability gap, mean',
     r'Mean $|\pi_{\mathrm{old}} - \mu|$ over trained tokens.'),
    ('sampler_trainer/train/prob_diff_max', 'step', 'Trainer vs vLLM probability gap, max',
     r'Maximum $|\pi_{\mathrm{old}} - \mu|$ over trained tokens.'),
    ('sampler_trainer/train/probs_pearson_corr', 'step', 'Trainer vs vLLM token probabilities, Pearson correlation',
     r'Correlation of $\pi_{\mathrm{old}}$ and $\mu$ over trained tokens.'),
    ('packing/train/dummy_ratio', 'step', 'Packing: padding fraction',
     'Fraction of the tokens in packed 16,384-token rows that are padding.'),
    ('packing/train/seqs_per_pack', 'step', 'Packing: episodes per packed row', 'Mean episodes per packed row.'),
    ('perf/train/global_step_time', 'step', 'Tunix step time (s)',
     'Wall-clock seconds per Tunix step (one trained iteration).'),
    ('lora/update_norm', 'sync', 'LoRA update norm at weight sync',
     r'$\|\Delta\|_F$ over all adapted matrices, $\Delta = \frac{\alpha}{r} A B$ (Section~\ref{sec:lora}).'),
    ('lora/lost_fraction', 'sync', 'Fraction of the LoRA update lost to bf16 rounding',
     r'$\|\mathrm{bf16}(W + \Delta) - W - \Delta\|_F / \|\Delta\|_F$ for the weights sent to vLLM.'),
    ('hw/hbm_mean', 'hardware', 'Trainer host: TPU HBM in use (mean over 4 chips)',
     'Fraction of HBM in use, per-minute mean.'),
    ('hw/hbm_max', 'hardware', 'Trainer host: TPU HBM in use (max over 4 chips)',
     'Per-minute maximum over chips and samples.'),
    ('hw/duty', 'hardware', 'Trainer host: TPU duty cycle (%)',
     'Per-minute mean TensorCore duty cycle over the 4 chips.'),
    ('hw/judge_hbm_mean', 'hardware', "Judge hosts: TPU HBM in use (mean over the run's 12 chips)",
     'Fraction of HBM in use on the 3 judge hosts, per-minute mean; mostly the KV cache vLLM reserves at start.'),
    ('hw/judge_duty', 'hardware', "Judge hosts: TPU duty cycle (%, mean over the run's 12 chips)",
     "Per-minute mean TensorCore duty cycle of the run's 3 judge hosts, until the trainer's last minute."),
]
GROUPS = [('Evaluation', ('eval/', 'time/eval')),
          ('Practice episodes', ('practice/', 'time/practice')),
          ('Goal archive', ('archive/',)),
          ('Describer and judge', ('describe/', 'judge/')),
          ('Training batch', ('learn/', 'time/train')),
          ('Trainer (per optimizer update)', ('actor/train/',)),
          ('Importance weights (per iteration)', ('sampler_is/', 'sampler_trainer/')),
          ('Packing, step time and weight sync', ('packing/', 'perf/', 'lora/')),
          ('Hardware', ('hw/',))]
TEST_KEYS = {f'eval/test_human_{m}' for m in ('success', 'score', 'purchase_rate', 'truncated', 'turn_limit',
                                             'response_cut')}


def load_runs():
    runs = []
    for run_id, deletion, sees_source, _, _ in RUNS:
        with gzip.open(os.path.join(HERE, 'data', f'{run_id}.json.gz'), 'rt') as f:
            run = json.load(f)
        mismatched = {k: run['args'][k] for k, v in SHARED_ARGS.items() if run['args'][k] != v}
        if mismatched or (run['args']['goal_deletion'], run['args']['judge_sees_source']) != (deletion, sees_source):
            raise ValueError(f'{run_id}: settings differ from SHARED_ARGS or RUNS: {mismatched}')
        runs.append(run)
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
        judge = key.startswith('hw/judge_')
        column = {'hbm_mean': 1, 'hbm_max': 2, 'duty': 3}[key.split('/')[1].removeprefix('judge_')]
        last = run['hardware_per_minute'][-1][0]  # judge hosts kept serving after the trainer ended
        points = [(row[0], row[column]) for row in run['judge_hardware_per_minute' if judge else 'hardware_per_minute']
                  if row[0] <= last]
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


def plot_metric(runs, key, source, name, filename, size=(3.55, 1.85)):
    fig, ax = plt.subplots(figsize=size, layout='constrained')
    for run in runs:
        data = series(run, key, source)
        if data is not None:
            ax.plot(data[0], smooth(data[1], SMOOTH[source]), linewidth=1.1, **STYLE[run['run_id']])
    ax.tick_params(labelsize=6)
    ax.set_xlabel(XLABEL[source], fontsize=6.5)
    ax.grid(alpha=0.3, linewidth=0.4)
    if key in LOG_Y:
        ax.set_yscale('log')
    window = SMOOTH[source]
    note = f'trailing mean of {window}' if window > 1 else 'raw'
    if key in LOG_Y:
        note += ', log scale'
    ax.set_title(f'{name}\n[{key}]  ({note})', fontsize=6.5, loc='left')
    fig.savefig(os.path.join(BUILD, filename), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    return filename


def legend_figure():
    fig = plt.figure(figsize=(7.2, 0.45))
    handles = [plt.Line2D([], [], linewidth=1.6, label=RUN_NAMES[run], **STYLE[run]) for run, *_ in RUNS]
    fig.legend(handles=handles, loc='center', ncol=2, fontsize=7.5, frameon=False)
    fig.savefig(os.path.join(BUILD, 'legend.pdf'))
    plt.close(fig)


def tex(text):
    """Escape LaTeX specials outside $...$ math (text may use \\ref and math)."""
    parts = text.split('$')
    for i in range(0, len(parts), 2):
        for char in '%&#_':
            parts[i] = parts[i].replace(char, '\\' + char)
    return '$'.join(parts)


def plain(text):
    """Arbitrary text (a described goal) as LaTeX."""
    special = {'\\': r'\textbackslash{}', '{': r'\{', '}': r'\}', '$': r'\$', '&': r'\&', '#': r'\#', '_': r'\_',
               '%': r'\%', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(special.get(char, char) for char in ' '.join(text.split()))


def tex_key(key):
    return '\\texttt{' + key.replace('_', r'\_').replace('/', r'/\allowbreak ') + '}'


def pct(value):
    return '--' if value is None else f'{100 * value:.1f}'


def final_metrics(run):
    return next(m for m in run['metrics'] if 'eval/test_human_success' in m)


def results_table(runs):
    lines = [r'\begin{tabular}{lllrrrrrrr}', r'\toprule',
             r'& & & \multicolumn{4}{c}{Human dev (200 goals)} & \multicolumn{3}{c}{Human test (500 goals), '
             r'after training} \\', r'\cmidrule(lr){4-7}\cmidrule(lr){8-10}',
             r'Run & Deletion & Judge sees source & it.\,0 succ. & peak succ. & late succ. & late reward & succ. & '
             r'reward & bought \\', r'\midrule']
    for run in runs:
        evals = [m for m in run['metrics'] if 'eval/human_success' in m]
        late = [m for m in evals if m['iteration'] >= LATE]
        final = final_metrics(run)
        lines.append(' & '.join([
            run['run_id'], 'zero variance' if run['args']['goal_deletion'] == 'zero_variance' else 'none',
            'yes' if run['args']['judge_sees_source'] else 'no', pct(evals[0]['eval/human_success']),
            pct(max(m['eval/human_success'] for m in evals)),
            pct(statistics.mean(m['eval/human_success'] for m in late)),
            f"{statistics.mean(m['eval/human_score'] for m in late):.3f}", pct(final['eval/test_human_success']),
            f"{final['eval/test_human_score']:.3f}", pct(final['eval/test_human_purchase_rate'])]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def test_table(runs):
    """Every final test metric of every run."""
    columns = ['success', 'score', 'purchase_rate', 'truncated', 'turn_limit', 'response_cut']
    lines = [r'\begin{tabular}{lrrrrrr}', r'\toprule',
             r'Run & succ. & reward & bought & budget & turn limit & cut \\', r'\midrule']
    for run in runs:
        final = final_metrics(run)
        cells = [f"{final[f'eval/test_human_{c}']:.3f}" if c == 'score' else pct(final[f'eval/test_human_{c}'])
                 for c in columns]
        lines.append(' & '.join([run['run_id'], *cells]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def archive_table(runs):
    """The final archive of each run: [id, created, attempts, successes, deleted, text] per goal."""
    lines = [r'\begin{tabular}{lrrrrrrr}', r'\toprule',
             r'Run & added & deleted & live at end & ever drawn & attempts per drawn goal & attempts judged YES & '
             r'distinct texts \\', r'\midrule']
    for run in runs:
        described = run['archive'][1:]  # after the open goal
        drawn = [g for g in described if g[2] > 0]
        lines.append(' & '.join([
            run['run_id'], f'{len(described):,}', f"{sum(g[4] is not None for g in described):,}",
            f"{sum(g[4] is None for g in run['archive']):,}", f'{len(drawn):,}',
            f'{statistics.mean(g[2] for g in drawn):.1f}', pct(sum(g[3] for g in drawn) / sum(g[2] for g in drawn)),
            f'{len({g[5] for g in described}):,}']) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def examples_table(runs):
    """Two goals per run described at iterations 0, 75 and 149, drawn with a fixed seed."""
    rng = random.Random(0)
    lines = [r'\begin{tabular}{llp{13.2cm}}', r'\toprule', r'Run & Iter. & Goal \\', r'\midrule']
    for run in runs:
        for iteration in (0, 75, 149):
            for goal in rng.sample([g for g in run['archive'] if g[1] == iteration and g[0] > 0], 2):
                lines.append(f"{run['run_id']} & {iteration} & {plain(goal[5])} \\\\")
        lines.append(r'\addlinespace')
    lines[-1:] = [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def runs_table(runs):
    lines = [r'\begin{tabular}{llllrrr}', r'\toprule',
             r'Run & Trainer log & Judge hosts & Judge URLs & Iterations & Trained & Not trained \\', r'\midrule']
    for run in runs:
        practice = [m for m in run['metrics'] if 'practice/success' in m]
        skipped = sum(m['learn/skipped_update'] for m in practice)
        lines.append(f"{run['run_id']} & \\texttt{{{run['log_dir']}}} & "
                     f"{', '.join(f'w-{w}' for w in run['judge_workers'])} & {len(run['args']['judge_urls'].split(','))}"
                     f" replicas & {len(practice)} & {len(practice) - skipped} & {skipped} \\\\")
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
                      ('eval/human_score', 'Eval mean reward, human dev goals')):
        plot_metric(runs, key, 'eval', name, f"main_{key.split('/')[1]}.pdf", size=(3.55, 2.6))
    plots = []
    for index, (title, members) in enumerate(groups):
        plots.append(f'\\needspace{{7cm}}\\subsection{{{title}}}\\includegraphics[width=0.8\\textwidth]{{build/legend.pdf}}\\par\\smallskip')
        for number, (key, source, name, _) in enumerate(members):
            filename = plot_metric(runs, key, source, name, f'metric_{index:02d}_{number:02d}.pdf')
            plots.append(f'\\includegraphics[width=0.495\\textwidth]{{build/{filename}}}' + ('\\par\\medskip'
                                                                                             if number % 2 else '\\hfill'))
        plots.append('\\par\\medskip')
    outputs = {'glossary.tex': glossary(groups), 'plots.tex': '\n'.join(plots), 'results.tex': results_table(runs),
               'test.tex': test_table(runs), 'archive.tex': archive_table(runs), 'examples.tex': examples_table(runs),
               'runs.tex': runs_table(runs),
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
