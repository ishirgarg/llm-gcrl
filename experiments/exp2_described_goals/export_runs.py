"""Collects everything recorded for experiment 2 into one gzipped JSON per run, the data/ of make_report.py. Run on a
TPU worker (NFS logs, GCS tensorboard), after sourcing scripts/vm_env.sh, with the tensorboard package importable:
  python export_runs.py   ->   /nfs/nfs3/ishirgarg/logs/exp2_export/<run id>.json.gz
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
OUT = os.path.join(LOGS, 'exp2_export')
CKPT = os.environ['CKPT_ROOT']
# (run id, launch log dir, trainer worker, judge workers)
RUNS = [('A1', 'ws-dg-b', 0, (2, 3, 4)), ('B1', 'ws-dg-b', 1, (5, 6, 7)),
        ('A2', 'ws-dg-c', 0, (2, 3, 4)), ('B2', 'ws-dg-c', 1, (5, 6, 7))]


def hardware_per_minute(paths):
    """[minute, mean HBM fraction, max HBM fraction, mean duty cycle %] over every chip of the given hosts' monitors."""
    rows = [row for path in paths for row in csv.DictReader(open(path))]
    start = min(float(row['time']) for row in rows)
    minutes = collections.defaultdict(list)
    for row in rows:
        minutes[int((float(row['time']) - start) // 60)].append(
            (int(row['hbm_used_bytes']) / int(row['hbm_total_bytes']), float(row['duty_cycle_pct'])))
    return [[m, sum(h for h, _ in v) / len(v), max(h for h, _ in v), sum(d for _, d in v) / len(v)]
            for m, v in sorted(minutes.items())]


os.makedirs(OUT, exist_ok=True)
for run_id, launch_dir, w, judges in RUNS:
    run_dir = f'{LOGS}/{launch_dir}/w-{w}'
    record = dict(run_id=run_id, log_dir=f'{launch_dir}/w-{w}', judge_workers=list(judges),
                  args=json.load(open(f'{run_dir}/args.json')),
                  trainer_settings=open(f'{run_dir}/trainer_settings.txt').read().strip(),
                  metrics=[json.loads(line) for line in open(f'{run_dir}/metrics.jsonl')])
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['gsutil', '-q', 'cp', f'{CKPT}/webshop/{launch_dir}/w-{w}/tensorboard/*', tmp], check=True)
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
    record['hardware_per_minute'] = hardware_per_minute([f'{LOGS}/{launch_dir}/hw-w-{w}.csv'])
    record['judge_hardware_per_minute'] = hardware_per_minute([f'{LOGS}/{launch_dir}/hw-w-{j}.csv' for j in judges])
    # The final archive: [id, created, attempts, successes, deleted iteration or None, text] per goal.
    record['archive'] = [[g['id'], g['created'], g['attempts'], g['successes'], g['deleted'], g['text']]
                         for g in map(json.loads, open(f'{run_dir}/archive.jsonl'))]
    with gzip.open(f'{OUT}/{run_id}.json.gz', 'wt') as f:
        json.dump(record, f)
    print(run_id, len(record['metrics']), 'metric lines,', len(record['tensorboard']), 'tensorboard tags,',
          len(record['lora_sync']), 'syncs,', len(record['hardware_per_minute']), 'trainer hw minutes,',
          len(record['judge_hardware_per_minute']), 'judge hw minutes,', len(record['archive']), 'goals', flush=True)
