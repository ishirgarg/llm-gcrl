# WebShop: unsupervised goal-reaching RL, overnight progress (25 Nov 2026)

## TL;DR

- **The TPU was unreachable**: gcloud's login expired overnight and needs `gcloud auth login` from you. So everything runs on **pallas25** (8× TITAN RTX 24 GB; I used 6 of the 7 idle cards) with a new PyTorch + vLLM stack. The algorithm code is backend-agnostic; only `tools/lora_policy.py` (the trainer) is PyTorch.
- **WebShop works end to end on the full 1.18M-product catalogue**, with human-goal evaluation on the standard splits and 4 passing tests.
- **The self-play loop works end to end**: explore, buy, build goal, archive with Skew-Fit/MEGA selection, practice, GRPO, hindsight relabeling, imitation of the explorer (asymmetric self-play's "ABC"), LoRA update, sync to vLLM. Three reviewer rounds found and fixed real bugs (listed below).
- **Three runs are going**: full self-play, plain self-play (no HER, no imitation, uniform goals), and the supervised reference (GRPO on human training goals).
- **Headline so far:**
  - The supervised reference improves modestly on human goals: success 21% → 25–26.5%.
  - Self-play improves on its own goals, but has **not yet transferred** to human goals or to uniformly random products (all within noise after 10 iterations).
  - The explorer has reached only about 25% of the catalogue's 308 product types. The learning rate also looks too low (clip fraction around 1%).
  - Details are in "Results" below.

## Where things are

| What | Where |
|---|---|
| Code | this branch: `tools/webshop_env.py`, `tools/agent_rollout.py`, `tools/goal_archive.py`, `tools/lora_policy.py`, `tools/webshop_selfplay.py`, `tools/webshop_index.py`, `tests/test_webshop_agent.py`, `scripts/gpu/*` |
| Working dir on pallas25 | `/rscratch/ishirgarg/webshop-gcrl` (`GPU_ROOT`): `env` (conda env, symlink), `WebShop` (code, data, Lucene indexes), `runs/<name>` (metrics.jsonl, log.txt, samples/, adapters/), `logs/` |
| Code copy used by runs | `/rscratch/ishirgarg/webshop-gcrl/code` (synced with rsync from this worktree) |
| Live runs | tmux sessions `sp-full` (GPUs 0,1), `sp-plain` (3,4), `human-grpo` (5,6) on pallas25 |

Commands (on pallas25, from `$GPU_ROOT/code`; `site.env` there sets `GPU_ROOT`):

```bash
bash scripts/gpu/webshop_setup.sh            # one-time: env, WebShop, data (checksummed), indexes, Qwen3-1.7B
bash scripts/gpu/webshop_selfplay.sh <run> GPUS=0,1 [VAR=value ...]   # every flag has a VAR, see the script
WEBSHOP_DIR=$GPU_ROOT/WebShop python -m pytest tests/test_webshop_agent.py
python3 $GPU_ROOT/summarize.py sp-full sp-plain human-grpo       # one line of key metrics per logged iteration
```

To stop a run cleanly, send SIGINT to its Python process (`pkill -INT -f "[w]ebshop_selfplay.py --run-dir $GPU_ROOT/runs/<run>"`). Killing only the tmux session orphans vLLM's engine process, which keeps holding the GPU.

## What was built

**Environment (`tools/webshop_env.py`).**
- One WebShop `SimServer` is shared by many browser sessions.
- Pages render as text without WebShop's instruction line, so the caller supplies any instruction. Products, options and buttons are marked, and selected options are shown.
- Actions are `search[...]` and `click[...]`. Invalid actions are no-ops.
- `goal_from_purchase` turns any purchase into a goal in WebShop's human-goal format:
  - product type, taken from the product's search query (never its title);
  - 1–2 of the product's attributes that are visible on its pages;
  - the chosen options;
  - WebShop's own price-ceiling rule.

  The purchase scores exactly 1.0 against it under WebShop's unmodified reward.

**Data.** WebShop's Google Drive links refuse automated downloads. The small files came from DJ-Research/WebShopData, and the full catalogue from the d3LLM-model/webshop_pkg bundle. The human instructions and attribute files match an independent mirror byte for byte, and setup checks md5 sums.

**Loop (`tools/webshop_selfplay.py`), one policy, Qwen3-1.7B + LoRA r32.**
1. **Explore:** 64 episodes with an "explore the store and buy something" instruction. At the 15-turn limit, the episode buys whatever is on the page, as a forced and untrained action. The instruction also lists the most-bought product types as a cheap novelty hint.
2. **Archive and select:** bin = product type. Bins are sampled with weight N^(1+α) · 4p(1−p): Skew-Fit with α = −1 is uniform over bins, and MEGA's achievability term comes from a Beta posterior on the solver's success.
3. **Practice:** 16 goals × 8 attempts at temperature 1.
4. **Learn:**
   - GRPO advantages, with each turn trained as a sample and carrying its trajectory's advantage.
   - **HER:** groups with mean < 0.8 are rescored against one goal built from a purchase a member actually made. The PPO reference for these comes from the current policy under the new goal.
   - **ABC:** imitate the explorer's trajectory, coefficient 0.1, for goals no attempt fully reached.
   - PPO-clip with dual clip, 4 minibatches.
5. **Evaluate every 5 iterations, greedy:**
   - 200 human dev goals (indices 500–700 of WebShop's fixed shuffle; train is 1500+);
   - 100 goals built from uniformly random catalogue products, measuring how much of the store the agent can reach. Their products are excluded from all training goals.

**Prompt format.** Each turn is a fresh prompt: instruction, numbered previous actions, current page, available actions. The reply is "Thought: one sentence" then "Action: ...".

## Findings during setup (worth knowing)

1. **The one-line thought is essential at 1.7B with thinking off.** With action-only replies, the explorer bought the same product 32/32 times (search "electronics", click the first item, buy). The solver scored 0, looping between search and "back to search". With one thought line, purchases were diverse (7 product types out of 32 episodes) and base solver success on self-goals was 31%.
2. **Carrying the full multi-turn history does not fit a 24 GB card.** Contexts grow to 6–10K tokens, the KV cache holds about 135K tokens, and only about 11 episodes run at once. A 200-goal eval took 25 minutes. Per-turn prompts with an action-only history fixed this; this is the verl-agent / GiGPO layout.
3. **The base model is already decent on human goals:** 31% success and 0.61 score on a 16-goal sample. The dominant failure is loops: back to search / next page, or description / previous page.
4. **Explorer diversity is low.** Holding out explorer-found products emptied the archive, because explorers keep buying the same popular items. That is why held-out self-evaluation uses uniformly random products instead, and why coverage is the number to watch.
5. **WebShop quirks:**
   - Option values stored as a name→value dict, which is WebShop's own synthetic-goal format, are scored as (name, value) tuples by its fuzzy matcher and can fail to match. Goals use the human-goal list format instead.
   - Loading the full catalogue is very slow with Python's garbage collector on; it is paused during loading.

## Bugs found by review and fixed

- **HER samples were clipped against the wrong reference.** The rollout logprobs were computed under the original goal, so PPO silently zeroed most of the relabeled signal. Two reviewers found this independently. The reference is now the current policy under the relabeled goal.
- **Memory.** A 1.2 GB fp32 copy of the vocabulary matrix was made per sample, a risk of OOM at scale. It is now cast once per micro-batch.
- **Held-out leakage.** Held-out evaluation products could become training goals through repeated explorer purchases and through hindsight relabeling.
- **Smaller fixes:**
  - bf16 non-finite steps are skipped;
  - the run fails loudly on bad splits or a reused run directory;
  - adapters are pruned by iteration;
  - the `]` parsing in actions;
  - checksums are now checked;
  - the grad-norm metric is fixed.
- **Verified:** trainer and vLLM logprobs agree to 0.001 nats per token in fp16 on Turing.

## Results (as of 08:00, about 2.5 h of training; runs still going)

![progress](webshop_progress_20261125.png)

**Evaluation** (greedy, one attempt per goal). Human dev is n = 200; random-product is n = 100. The binomial noise is about ±6 points on human success and ±9 on random-product success (95%).

| Run | Iterations | Human dev score / success | Random-product score / success |
|---|---|---|---|
| Base Qwen3-1.7B (iteration 0, same for all) | 0 | 0.544 / 21.0% | 0.556 / 31% |
| GRPO on human training goals (reference) | 25 | 0.583 / 25.0% (peak 0.593 / 26.5% at 15) | 0.596 / 38% |
| Self-play, uniform goals, no HER/imitation | 10 | 0.537 / 18.0% | 0.544 / 33% |
| Self-play, Skew-Fit/MEGA + HER + imitation | 10 | 0.565 / 20.5% | 0.535 / 30% |

**Reading it honestly:**
- **Supervised reference:** after 25 iterations, GRPO on human training goals has gained about 4 points of score and 4 points of success on human dev goals. That is a real but small gain at this learning rate (LoRA, lr 2e-5, clip fraction only around 1%).
- **Self-play has not transferred yet,** either to human goals or to random-product goals. Both self-play runs are within noise of the base model after 10 iterations, which is fewer than half the updates the reference has had.
- **But self-play does learn its own goals:**
  - Practice success, sampled at temperature 1, rose from about 0.19 to about 0.4–0.53 in the full self-play run by iterations 11–12.
  - In the transcripts, the solver now checks prices against the budget, goes back when a product is over budget, and selects options.
  - The gap between self-goal improvement and no transfer is the main finding so far.
- **Coverage is the likely bottleneck:**
  - The explorer has reached 67–83 of the catalogue's **308** product types, about 22–27%, and new types now arrive slowly (1–3 per iteration).
  - Random-product goals are uniform over the whole catalogue, so most of them are product types the agent has never practised.
  - This is the coverage problem the literature map flagged, now visible in numbers.
- **Iteration cost:** plain self-play about 9 minutes, full self-play about 13 minutes (hindsight and imitation roughly double the samples), human-goal GRPO about 5 minutes. Evaluation adds about 4.5 minutes every 5 iterations. Training on per-turn samples dominates.

## Open issues and next steps

1. **Raise the learning rate.** Clip fractions of 0.6–4% mean updates are tiny. Try LoRA lr 5e-5 to 1e-4 on both the reference and self-play before reading anything into the comparison.
2. **Coverage.**
   - Train the explorer: a novelty reward on purchased bins, with per-role advantages as in SPIRAL.
   - Replace the prompt hint with archive-driven Go-Explore restarts: start exploration from search queries for unvisited product types.
   - Track `archive/bins` out of 308 as the headline exploration metric.
3. **Goal quality.**
   - Filter opaque option values such as "a" or "i" out of goals.
   - The `query` field sometimes names the product type oddly: leggings filed under "women's socks & hosiery", or men's running shoes under "women's work & safety footwear". WebShop's type reward uses these fields, so some self-goals are confusing to read.
4. **Language gap.** Self-goals are templated, while human goals are free-form. Once self-play transfers to random-product goals, which share the template, compare that against human-goal transfer.
5. **Throughput.** Move this to the TPU stack once `gcloud auth login` is redone, or use two trainer GPUs. The algorithm code is backend-agnostic apart from `tools/lora_policy.py`.

---

# Update, 26 Nov: TPU port and ablation grid

## What happened since

- **The full self-play GPU run collapsed** after about iteration 110. From about iteration 40:
  - the gradient norm went from 1 to 32;
  - the clip fraction went from 3% to 26%;
  - invalid actions reached over 50%;
  - human-dev success fell from a 26.5% peak to 12.5%.

  **Plain self-play did not collapse.** It reached 32.5–36.5% human-dev success over iterations 125–140, against 21% at the start, without any human task in training. At equal iterations that is roughly on par with GRPO on human training goals, which ended at 40.5% after 200 iterations. All of this is a single seed, with ±6.5-point noise.
- **Two GPU ablations are running on pallas25** (`abl-imit`, `abl-her`): plain self-play plus imitation 0.1, and plain plus hindsight. Early signs: hindsight has 2–4× the gradient norm and clip fraction of imitation, so it is a collapse suspect too.
- **The loop runs on the TPUs now**, through the existing Tunix GRPO launcher. There are 16 independent runs, one per v5e host across `ishir-v5e32b` and `ishir-v5e32c`.

## How the TPU port works

It follows the pattern `tools/hindsight.py` uses.
- `tools/webshop_tunix.py` replaces `GRPOLearner._process_accumulated_batches`. Each Tunix step:
  - runs one self-play iteration with Tunix's in-process vLLM;
  - turns the per-turn samples into one `TrainExample`, with reference log-probs from the trainer's anchor policy;
  - has the packer split that example into `SP_MINIBATCHES` optimizer updates.
- Everything else is Tunix's existing machinery: model loading, LoRA, merged-weight sync to vLLM, sequence packing, and the clip-higher loss.
- WebShop runs in its own conda env behind `tools/webshop_remote.py`, a Unix socket server, because the TPU venv lacks Java, pyserini and spaCy.
- Its data (8.6 GB) lives in `gs://ishir-europe-west4/llm-gcrl/webshop/` and is staged to `/dev/shm` on each host. Local disks on slice `c` are full of model caches.
- The code is deployed to a separate NFS checkout, `$NFS_ROOT/llm-gcrl-webshop`, so the `tpu-runs` checkout and the queues are untouched.
- Launch:

  ```bash
  scripts/tpu.sh all "tmux new -d -s <run> 'bash \$NFS_ROOT/llm-gcrl-webshop/scripts/run_on_worker.sh <run> scripts/tunix/webshop.sh SP_HER_W4=1 ...'"
  ```

  Per-worker settings go in `SP_*_W<n>`. Stop with `scripts/tpu.sh stop <run>`.

**Verified on TPU:**
- 4 updates per iteration;
- vLLM receives the trained weights. The trainer-vs-vLLM log-prob gap is 0.019 nats/token on the base model, then a stable 0.04–0.06 after merged-LoRA syncs; the jump is bf16 rounding of the merged weights, and the gap does not grow. *(Corrected the same evening: over longer runs the gap does grow, and the bf16 merge drops most of each LoRA update; see the last update.)*
- About 100–230 s per iteration at full size.

**Bugs found by review and fixed before the grid:**
- the hook ran twice per step;
- `GROUP=1` and an empty reward list were rejected by Tunix;
- the log-prob micro-batch had to divide the batch;
- vLLM server mode left no in-process engine;
- Tunix's `max_steps` counts updates, so runs would have stopped at about 25%;
- the sampling temperature was not passed to the loss;
- relabeled samples could exceed the prompt cap; they are now dropped and counted;
- a possible queue hang on errors;
- flash attention needs lengths that are multiples of 256;
- TPU vLLM returns non-finite log-probs for `logprobs=0`;
- the server's JVM ignores SIGTERM;
- the environment and eval goals were seeded by the training seed. They are now fixed, so every run sees one environment.

## Learning rate on TPU (found while launching the grid)

At LR 2e-5, the GPU runs' value, the TPU human-goal GRPO reference degenerated within 10 iterations:
- the thought line collapsed into a copy of the action, e.g. `Thought: click[b07yfrj44j]`;
- the agent looped on option clicks;
- purchases fell from 95% to 35%;
- human-dev success fell from 26% to 13%.

The HER arm with a stricter gate (< 0.5) degenerated the same way: invalid actions reached 90%.

The cause is that qwix (Tunix's LoRA) initialises LoRA A with He-uniform, about 2.45x the scale of PEFT's default. So the same LR moves the weights about 2.45x further than on the GPU. The grid was restarted at **LR 8e-6**, which matches the GPU runs, with 4e-6 as a check.

Plain self-play kept at 2e-5 (run `ws-abl2-b`, w0) confirms the diagnosis. It improved to 23.5% human-dev success by iteration 20, then degenerated the same way by iteration 25: 8% human-dev success, practice score 0.03. That host now runs a third plain seed at 8e-6.

## The ablation grid (150 iterations each; runs `ws-abl3-b`, `ws-abl3-c`)

Every arm is plain self-play (no HER, no imitation, uniform goals, novelty hint on, LR 8e-6) plus the change listed:

| Host | Slice b | Slice c |
|---|---|---|
| w0 | plain, seed 2 | imitation 0.1 |
| w1 | plain, seed 0 | imitation 0.02 |
| w2 | plain, seed 1 | imitation 0.02, seed 1 |
| w3 | GRPO on human training goals (reference) | Skew-Fit α=−1 + MEGA achievability |
| w4 | HER, relabel groups with mean < 0.8 | Skew-Fit α=−1 + achievability, seed 1 |
| w5 | HER < 0.8, seed 1 | Skew-Fit α=−1 only |
| w6 | HER < 0.5 (stricter gate) | plain, LR **4e-6** |
| w7 | GRPO on human goals, LR **4e-6** | full: HER < 0.8 + imitation 0.02 + α=−1 + achievability |

Status: `python3 $NFS_ROOT/logs/ws_brief.py ws-abl3-b ws-abl3-c` on any worker prints one line per host. Per-host metrics and sample transcripts are in `$LOG_ROOT/<run>/w-N/`.

Caveats:
- **Grid size.** Only plain self-play has three seeds. Single-seed arms are within noise unless differences exceed about 10 points.
- **TPU vs GPU recipe.** The TPU loss is Tunix's Dr. GRPO clip-higher (ε 0.2/0.28) with a per-sequence token-sum loss. The GPU uses dual-clip PPO with a token mean. The TPU uses bf16 instead of fp16 and a 3072-token turn context instead of 12288. Compare arms within one stack.

# Update, 26 Nov (evening): the grid without TIS collapsed; TIS everywhere

## Result of `ws-abl3`: 14 of 16 arms degenerated (runs without TIS, now treated as invalid)

Human-dev success (%) at iteration 0, the arm's peak, and iteration 150; "collapse" is the first evaluation at or below 5% after the peak. The base model scores 20%.

| Host | Arm | Peak (iteration) | Final | Collapse |
|---|---|---|---|---|
| b/w0 | plain, seed 2 | 20 (0) | 0 | 30 |
| b/w1 | plain, seed 0 | 20 (10) | 0 | 30 |
| b/w2 | plain, seed 1 | 27 (20) | 0 | 60 |
| b/w3 | human-goal GRPO reference | 31 (30) | 0 | 70 |
| b/w4 | HER < 0.8 | 28 (30-70) | 0 | 100 |
| b/w5 | HER < 0.8, seed 1 | 25 | **24** | none |
| b/w6 | HER < 0.5 | 20 (10) | 0 | 20 |
| b/w7 | human-goal reference, LR 4e-6 | 27 (30) | 0 | 70 |
| c/w0 | imitation 0.1 | 30 (150) | **30** | dipped to 3 at 50, recovered |
| c/w1 | imitation 0.02 | 25 (30) | 7 | 90 (slow decline) |
| c/w2 | imitation 0.02, seed 1 | 16 | 0 | 50 |
| c/w3 | Skew-Fit + MEGA | 25 (20) | 0 | 40 |
| c/w4 | Skew-Fit + MEGA, seed 1 | 30 (50) | 0 | 70 |
| c/w5 | Skew-Fit only | 25 (20) | 0 | 80 |
| c/w6 | plain, LR 4e-6 | 22 (10) | 4 | slow decline |
| c/w7 | everything combined | 23 (20) | 11 (145) | slow decline |

Even the supervised reference collapsed, at both learning rates, so the arms cannot be compared with one another: the failure is in the training recipe, not in self-play.

The trainer-vs-vLLM log-prob gap on the sampled tokens (nats/token, same instruction) is the clearest signal:
- it was 0.02 on the base model for every host;
- in the one fully stable arm (b/w5) it stayed at 0.06-0.08 for all 150 iterations;
- in collapsing arms it rose before or during the collapse, e.g. b/w7 0.05 → 0.38, b/w3 → 0.42, c/w4 → 0.61, c/w6 → 0.70.

The GPU stack, which did not collapse in its human-goal and plain runs, has a gap of about 0.002.

## Diagnosis and fix

These runs had no truncated importance sampling. The PPO reference was the trainer's own pre-update log-probs, so nothing corrected for vLLM sampling from a different distribution than the trainer believes it is training. Every Countdown run on these slices used `TIS=1 TIS_CAP=2.0`. Once the gap grows, the policy gradient is computed on off-policy samples as if they were on-policy, which can feed the drift further.

Two changes, both following the Countdown recipe:
1. **TIS on every sample** (`tools/webshop_tunix.py`, and the GPU trainer `tools/lora_policy.py`). Each trained token's loss is multiplied by w = min(π_trainer / π_vLLM, 2), computed exactly as Tunix's GRPO does with `grpo_config.sampler_is=token`. The PPO ratio stays against the trainer's pre-update log-probs.
   - Hindsight samples keep their rollout log-probs, which were sampled under the original goal. Their weight is therefore min(π(y | relabeled goal) / π_vLLM(y | original goal), 2), the same correction as Countdown's `tools/hindsight.py`. Previously they had no correction at all.
   - Imitation samples get weight 1.
   - Relabeled advantages are now scaled by `--her-coef`; Countdown used 0.5.
2. **Full fine-tuning tested alongside LoRA.** The Countdown runs were all full fine-tuning. With LoRA, the trainer computes W·x + (α/r)·x·A·B, but vLLM receives the merged W + (α/r)·A·B rounded to bf16, which can drop small updates. A new diagnostic in the merged sync (`tools/tunix_run.py`) logs `lost_fraction` = ‖merged − (W + Δ)‖ / ‖Δ‖ at every sync, to measure this directly.

Warmup is now 5 updates (Countdown's), and full fine-tuning arms decay the LR by cosine to a tenth, as Countdown does.

## Calibration with TIS (`ws-tis2-b`, `ws-tis2-c`): no collapse; full fine-tuning at 1e-5 learns fastest

Eight recipes, each run on human goals (slice b, the reference) and plain self-play (slice c). Human-dev success (%) at iteration 0 and about 55-60:

| Recipe | Human goals | Plain self-play (it. ~35) | Trainer-vs-vLLM gap |
|---|---|---|---|
| LoRA, LR 8e-6, seed 0 | 20 → 33 (it. 60) | 20 → 22 | 0.04 → 0.07, rising |
| LoRA, LR 8e-6, seed 1 | 20 → 30-34 | 20 → 22 | 0.03 → 0.05, rising |
| LoRA, LR 4e-6 | 20 → 30 | 20 → 22 | 0.04 → 0.07, rising |
| Full, LR 1e-5 → 1e-6 | 18 → **37** | 18 → 22-26 | 0.015, flat |
| Full, LR 3e-6 → 3e-7 (2 seeds) | 18 → 26-28 | 18 → 24-25 | 0.017, flat |
| Full, LR 1e-6 → 1e-7 (2 seeds) | 18 → 21-23 | 18 → 18-19 | 0.018, flat |

- **TIS removes the collapse.** No arm degenerated, LoRA included, by iteration 55-62. In `ws-abl3`, 5 of its 6 human-goal and plain runs had collapsed by iteration 70, and the sixth declined to 4%.
- **The LoRA merge is the source of the drift.** The new diagnostic shows LoRA's merged bf16 sync dropping 99% of the update at the first sync, and still 74-89% after 35-60 iterations (`lost_fraction`). The LoRA gap grows as the update accumulates, while every full fine-tuning arm keeps the base model's gap.
- **The learning rate matters most for the reference.** Full fine-tuning at 1e-5 (Countdown 0.6B's LR) is the best arm and the only one on track for the GPU reference's ~40%.

**Caveats:**
- Every full fine-tuning arm scores 18% at iteration 0, and every LoRA arm 20%. The weights are the same, so the 4-goal difference is presumably vLLM numerics with a different memory split.
- Self-play results at iteration 35 are still within noise.

**Recipe from here on, the launcher default:** full fine-tuning, LR 1e-5 with cosine decay to 1e-6, warmup 5, TIS cap 2.0.

The 1e-5 reference (b/w4) and plain run (c/w4) continue to 150 iterations. So does the LoRA 8e-6 reference (b/w0), as a direct test of TIS without the merge fix. The other 13 hosts run the HER sweep below.

## The HER sweep with TIS (`ws-her-b`, `ws-her-c`, `ws-her2-b`; 150 iterations, full fine-tuning at LR 1e-5)

Every run finished all 150 iterations. None collapsed, and the trainer-vs-vLLM gap stayed at 0.012-0.022 throughout. Numbers are success rates (%), averaged over the last six evaluations (iterations 125-150) to damp single-evaluation noise. The base model scores 18% on human-dev goals and 33% on random-product goals. HER settings are written gate/coefficient: relabel groups whose mean reward is below the gate, scaling their advantages by the coefficient.

| Arm | Seeds | Human-dev | Random-product | Notes |
|---|---|---|---|---|
| Human-goal GRPO (supervised reference) | 2 | **37.5, 34.0** | 45.5, 44.5 | at LR 2e-5: 38.5 / 44.8 |
| Human-goal reference, LoRA 8e-6 + TIS | 1 | 34.5 (peak 42) | 38.7 | the no-TIS twin fell to 0 by iteration 70 |
| Plain self-play | 3 | 29.8, 29.1, 30.4 | 42.8, 47.8, 43.2 | |
| HER 0.8/0.5 | 3 | 23.8, 28.2, 26.2 | 41.7, 37.7, 37.8 | 6-9 of 16 groups relabeled per iteration |
| HER 0.8/1.0 | 1 | 22.5 | 30.2 | |
| HER 0.8/0.25 | 1 | 27.3 | 41.5 | |
| HER 0.3/0.5 (fewer groups) | 1 | 29.5 | 36.0 | 3.5 groups per iteration |
| HER all/0.5 (every group) | 1 | 28.0 | 40.8 | 11.7 groups per iteration |
| Imitation of the explorer 0.1 | 1 | 30.4 | 44.5 | |
| Skew-Fit α=−1 + MEGA achievability | 2 | 33.2, 30.5 | 41.8, 40.8 | |
| Combined (HER 0.8/0.5 + imitation + Skew-Fit/MEGA) | 1 | 31.1 | 40.7 | |

**Findings:**

1. **The TPU reference now matches the GPU.** Human-goal GRPO reaches 34-39% human-dev success; the GPU reached 40.5% at iteration 200.
2. **Plain self-play learns most of what supervision teaches, without any human goals.**
   - Human-dev success: 18 → 30% (3 seeds within 1.3 points of each other). That is about 60% of the supervised gain, 18 → 37%.
   - Random-product goals, i.e. reaching an arbitrary item in the store: 33 → 45%. This equals the supervised reference (45%).
3. **Hindsight relabeling does not help here, and more of it hurts.**
   - The HER coefficient gives a monotone trend on human-dev success: 1.0 → 22.5, 0.5 → 26.1 (mean of 3 seeds), 0.25 → 27.3, off → 29.8.
   - Random-product success drops with HER too (39 vs 45 at coefficient 0.5; 30 at coefficient 1.0).
   - The gate matters less than the coefficient.
   - The TIS weights on relabeled tokens average 0.71-0.91, so the correction is active. The relabeled data itself appears to be the problem, not off-policy noise.
   - A likely mechanism: a relabeled trajectory's search query and clicks were chosen for the original goal and reached the relabeled product by chance. Training on them under the relabeled instruction teaches query formulation that does not match the instruction. This is unverified; the next check is reading relabeled transcripts.
4. **Skew-Fit + MEGA goal selection may help slightly.**
   - Human-dev: 31.9 (2 seeds) vs 29.8 (3 seeds). Its two seeds (33.2, 30.5) are the best non-supervised runs.
   - Random-product is slightly lower: 41.3 vs 44.6.
   - The difference is within about two standard deviations of the plain seeds. It is the arm worth more seeds.
5. **Imitation of the explorer (0.1) is neutral**, and combining everything is no better than Skew-Fit + MEGA alone.

**Cross-check on GPU** (pallas25, LoRA + TIS, 200 iterations; mean of the last 7 evaluations, iterations 170-200):

| Arm | Human-dev | Random-product | Peak human-dev |
|---|---|---|---|
| Human-goal reference | 40.6 | 45.7 | 43.5 (iteration 195) |
| Plain self-play | 33.0 | 50.7 | 37.5 (iteration 125) |
| HER 0.8/0.5 | 29.3 | 39.9 | 38.0 (iteration 90), then declined |

The GPU, a different stack (PyTorch PEFT trainer, vLLM with unmerged LoRA), reproduces all three TPU findings:
- the reference reaches ~40%;
- plain self-play gets most of the supervised gain on human goals and beats it on random-product goals;
- HER ends below plain self-play on both.

**Caveats:**
- The single-seed arms are within noise of one another unless they differ by 5 points or more.
- Every arm used the same base recipe; HER might need its own learning rate or a different relabeling source, e.g. sub-goals reached along the trajectory, as in the "future" strategy.

# Update, 1 Dec: independent code review, fixes, and an fp32 LR calibration

Five rounds of independent reviewers covered six areas: environment, rollout and tokens, self-play algorithm, TPU trainer, GPU trainer, and experimental design. Each reviewer saw only the code and a neutral spec. Every finding was checked against the code or run data before being fixed. The last round surfaced only small issues, all fixed.

## Problems found that affected the results above

1. **TPU full fine-tuning trained bf16 weights in place.** Tunix copies the actor in the checkpoint's dtype unless `actor_model_config.load_dtype` is set. Gradients and Adam state were bf16 too, so most per-step updates of size ~LR rounded away.
   - Now: `scripts/tunix/train.sh` loads full fine-tuning actors (and PPO critics) in fp32, and the vLLM sync casts to bf16.
   - The extra memory needs `VLLM_HBM=0.25` on a 4-chip host; at 0.40 the train step OOMs.
2. **`GRAD_CLIP` never clipped.** Tunix's CLI passes only `optax.adamw`'s own arguments, so `max_grad_norm` was dropped.
   - Now: `tools/tunix_run.py` chains `clip_by_global_norm` when `GRAD_CLIP` is set.
   - The configs' 0.1 default is now `null`, so runs that don't set `GRAD_CLIP` keep running unclipped as before.
3. **HER taught "buy something".** In a relabeled group, members that bought nothing scored 0 against a goal built from a purchase. The GPU HER run matches this: by the end its episodes were 4.0 turns vs 6.2 for plain self-play, with lower success.
   - Now: only buyers are relabeled, and the anchor is never the goal's own product.
4. **Imitation cloned bad turns.** It copied invalid, cut-off and forced explorer turns.
   - Now: only valid, complete, sampled turns are cloned.
   - Demos come only from explorers whose buy turn was sampled.
   - A goal is imitated at most once per iteration, and only if none of its groups reached it.
5. **`parse_action` could execute an action mentioned in the thought** (0.1–0.2% of actions in the GPU transcripts).
   - Now: only a well-formed action after the last line-initial `Action:` runs.
   - Searches starting with `<` or containing `]` are invalid. This blocks WebShop's hidden `<r>/<a>/<c>/<q>` listings, which crashed on some inputs.
6. **Advantages were divided by the group std,** which blew tiny partial-credit differences up to full size.
   - Now: Dr. GRPO (reward minus the group mean), as in the Countdown recipe.
7. **The supervised reference could train on evaluated products.** WebShop splits human goals by instruction, not by product.
   - Now: no arm trains on a goal for any evaluated product (dev, test, random-product).

## Other fixes

**Evaluation:**
- **Final test split.** The run's final evaluation also runs WebShop's untouched test split (500 goals), in the human wording and rewritten in the self-play template. The pair separates phrasing from goal source.
- **Saved scores and truncation.** Per-goal scores are saved with goal ids, so arms can be compared goal by goal. Truncation is logged for explore, practice and every eval set.
- **Random-product goals:**
  - The set no longer depends on unrelated flags.
  - Products whose options a click cannot select are skipped.
  - Option values are stripped so they stay clickable.
  - "Visible" attributes must appear as whole words.
  - 200 goals instead of 100.

**Training:**
- **Archive.** MEGA's achievability estimate uses each bin's recent attempts, recorded in rollout order.
- **Temperature.** Fixed at 1, where vLLM's and the trainer's log-probs agree.
- **GPU trainer.**
  - Now uses the TPU's schedule (warmup, then cosine to LR/10); fp16-skipped steps don't advance it.
  - Runs without an attention mask or KV cache.
  - Seeds torch.
  - Its launcher defaults are now plain self-play.
- **TPU completion masks.** Built from lengths, because Qwen3 can stop on `<|endoftext|>`, which is Tunix's pad id.
- **vLLM seed.** Taken from the run's seed.
- **Shared launcher.** Single-host PPO now takes old log-probs from the trainer (it crashed before with TIS), and diagnostics files are per worker.

**Provenance and checks:**
- `args.json` records a hash of `tools/`, `scripts/` and `configs/`, and TPU runs also save `trainer_settings.txt`.
- Invalid flags are rejected before anything is written, and a used run name is refused before staging.
- `tests/test_webshop_agent.py` grew from 5 to 10 tests; all pass on the 1000-product catalogue.

## LR calibration under fp32 (`ws-lr-b`, `ws-lr-c`; 150 iterations)

Human-dev success, mean of the last six evaluations (iterations 125–150); the base model scores 20%.

| LR (→ LR/10) | Human-goal reference (seeds 0, 1) | Plain self-play (seeds 0, 1) |
|---|---|---|
| 1e-6 | 33.7 | 25.3 |
| **2e-6** | 39.3, 36.0 | **33.3, 32.3** |
| 3e-6 | 40.2, 39.5 | 20.7, 30.2 |
| 5e-6 | 35.5, 41.5 | 16.7, 35.2 |
| 1e-5 | 34.5 (swings to 0% mid-run) | 25.2 |

**Reading the table:**
- **Old default unstable.** The old 1e-5 default, chosen while bf16 discarded most updates, is unstable in fp32.
- **2e-6 is the new default.** It is the only rate stable for both arms, with about 38% for the reference and about 33% for plain self-play.
- **Old numbers beaten.** Both beat the old bf16 results (34–38% and 29–30%) and match the GPU's ~40% reference.
- **Mixed code.** These calibration runs used the code at the time of review round 1, before the later evaluation and HER fixes. The LR conclusion should carry over, but they are not final numbers.

**Consequences:**
- **Not comparable.** Every result above this update (the HER sweep, imitation and Skew-Fit arms, the references) came from the old code and the bf16, unclipped trainer. They are not comparable with runs from this version, and the HER and imitation conclusions need rerunning, since both components changed.
- **Countdown.** The fp32 actor and working `GRAD_CLIP` also apply to Countdown full fine-tuning runs launched through `train.sh`. Those runs' LR and `VLLM_HBM` settings were tuned under bf16 and need re-checking. Single-host PPO full fine-tuning of 1.7B no longer fits on 4 chips.
