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
