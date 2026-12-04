# Experiments

One folder per experiment, numbered in the order they were run: `exp<N>_<name>/` (e.g. `exp1_webshop_selfplay`,
`exp2_lr_sweep`). Each holds:

- `report.pdf`: what was run (methods, settings, runs) and the results, with every recorded training metric plotted;
- `report.tex` and `make_report.py`: the report's source; `python make_report.py` rebuilds the figures and tables
  (in `build/`, not committed) and the PDF from `data/`;
- `data/`: one gzipped JSON per run with everything the run recorded (settings, metrics, tensorboard scalars, logs);
- `export_runs.py`: how `data/` was collected from the runs' logs.

| Experiment | What |
|---|---|
| [exp1_webshop_selfplay](exp1_webshop_selfplay/report.pdf) | WebShop goal-conditioned self-play on Tunix agentic GRPO (Qwen3-1.7B, LoRA): 10 arms (reference, plain self-play, HER, imitation, Skew-Fit + MEGA, combined) at two learning rates, plus an LR sweep; 28 runs |
