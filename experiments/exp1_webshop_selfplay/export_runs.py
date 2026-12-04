"""Collects everything recorded for experiment 1 into one gzipped JSON per run, the data/ of make_report.py. Run on a
TPU worker (NFS logs, GCS tensorboard), after sourcing scripts/vm_env.sh, with the tensorboard package importable:
  python export_runs.py   ->   /nfs/nfs3/ishirgarg/logs/exp1_export/<run id>.json.gz
"""
import collections
import csv
import glob
import gzip
import json
import os
import re
import subprocess
import tempfile

from tensorboard.backend.event_processing import event_accumulator

LOGS = '/nfs/nfs3/ishirgarg/logs'
OUT = os.path.join(LOGS, 'exp1_export')
CKPT = os.environ['CKPT_ROOT']
# (run id, launch log dir, worker, launch, arm, learning rate, note)
ARMS_B = ['reference', 'plain', 'her-g0.8-c0.5', 'her-g0.8-c1.0', 'her-g0.8-c0.25', 'her-g0.3-c0.5', 'her-all-c0.5',
          'imitation-0.1']
RUNS = []
for w, arm in enumerate(ARMS_B):
    RUNS.append((f'L1_{arm}_lr8e-6', 'ws-ag-b', w, 1, arm, '8e-6', ''))
for w, (arm, lr) in enumerate([('skewfit-mega', '8e-6'), ('combined', '8e-6'), ('reference', '4e-6'), ('plain', '4e-6'),
                               ('reference', '1.6e-5'), ('plain', '1.6e-5'), ('reference', '3.2e-5'),
                               ('plain', '3.2e-5')]):
    RUNS.append((f'L1_{arm}_lr{lr}', 'ws-ag-c', w, 1, arm, lr,
                 'restarted after the first start failed (full disk), so it ran later than the rest of launch 1'
                 if w == 2 else ''))
for w, arm in enumerate(ARMS_B):
    RUNS.append((f'L2_{arm}_lr3.2e-5', 'ws-ag2-b', w, 2, arm, '3.2e-5',
                 'stopped at iteration 106: no practice group had reward variance (RuntimeError)' if w == 1 else ''))
for w, (arm, lr) in [(0, ('skewfit-mega', '3.2e-5')), (1, ('combined', '3.2e-5')), (3, ('reference', '6.4e-5')),
                     (4, ('plain', '6.4e-5'))]:
    RUNS.append((f'L2_{arm}_lr{lr}', 'ws-ag2-c', w, 2, arm, lr, ''))

os.makedirs(OUT, exist_ok=True)
for run_id, launch_dir, w, launch, arm, lr, note in RUNS:
    run_dir = f'{LOGS}/{launch_dir}/w-{w}'
    record = dict(run_id=run_id, launch=launch, log_dir=f'{launch_dir}/w-{w}', arm=arm, learning_rate=lr, note=note,
                  args=json.load(open(f'{run_dir}/args.json')),
                  trainer_settings=open(f'{run_dir}/trainer_settings.txt').read().strip(),
                  metrics=[json.loads(line) for line in open(f'{run_dir}/metrics.jsonl')])
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['gsutil', '-q', 'cp', f'{CKPT}/tunix/{launch_dir}/w-{w}/tensorboard/*', tmp], check=True)
        scalars = collections.defaultdict(dict)
        for path in sorted(glob.glob(f'{tmp}/*')):
            acc = event_accumulator.EventAccumulator(path, size_guidance={event_accumulator.SCALARS: 0})
            acc.Reload()
            for tag in acc.Tags()['scalars']:
                if not tag.startswith('jax/'):  # JAX compile and checkpoint I/O internals
                    for event in acc.Scalars(tag):
                        scalars[tag][event.step] = event.value
        record['tensorboard'] = {tag: sorted(points.items()) for tag, points in scalars.items()}
    record['lora_sync'] = [[float(a), float(b)] for a, b in re.findall(
        r'LoRA sync update_norm=([0-9.e+-]+) lost_fraction=([0-9.e+-]+)', open(f'{LOGS}/{launch_dir}/w-{w}.log').read())]
    minutes = collections.defaultdict(list)
    with open(f'{LOGS}/{launch_dir}/hw-w-{w}.csv') as f:
        rows = list(csv.DictReader(f))
    start = float(rows[0]['time'])
    for row in rows:
        minutes[int((float(row['time']) - start) // 60)].append(
            (int(row['hbm_used_bytes']) / int(row['hbm_total_bytes']), float(row['duty_cycle_pct'])))
    record['hardware_per_minute'] = [[m, sum(h for h, _ in v) / len(v), max(h for h, _ in v), sum(d for _, d in v) / len(v)]
                                     for m, v in sorted(minutes.items())]
    with gzip.open(f'{OUT}/{run_id}.json.gz', 'wt') as f:
        json.dump(record, f)
    print(run_id, len(record['metrics']), 'iterations,', len(record['tensorboard']), 'tensorboard tags,',
          len(record['lora_sync']), 'syncs,', len(record['hardware_per_minute']), 'hw minutes', flush=True)
