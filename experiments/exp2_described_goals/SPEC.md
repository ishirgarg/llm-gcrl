# Experiment 2: goal-conditioned RL with LLM-described goals (spec)

Status: implemented 4 Dec 2026 (src/described_goals.py, src/webshop_tunix.py, scripts/judge_server.sh); see Section 10
for where the implementation differs from this spec.

## 1. Question

Can an LLM agent improve on human tasks by practising goals that describe its own past outcomes, with no human tasks, no
task-specific reward and no privileged knowledge of the environment during training?

The loop is standard goal-conditioned RL: there is one goal-conditioned policy and an archive of achieved goals. Goals
are drawn from the archive and attempted, and each attempt's outcome becomes a new goal. What is new is that a goal is
a natural-language description written by an LLM, and success is judged by an LLM.

WebShop is the test environment. Its reward function and human goals are used for **evaluation only**.

## 2. Rules

1. **No privileged environment information anywhere in training except the environment itself.**
   - The describer and judge prompts never say what the environment is: no "shopping", "website", "product" or
     "buy".
   - The describer and judge never see a page in isolation; they always work on whole trajectories.
   - Goals are never derived from environment state or metadata, such as product attributes, the purchase record or
     WebShop's reward.
2. **The policy's prompt is minimal.** It may say it is an agent on a shopping website and list its tools. It must not
   say that clicking "buy now" ends the episode, or tell it to search, compare products or choose options.
3. **The describer and judge are a frozen Qwen3-4B with thinking on.** The same weights serve both roles. They are
   never trained.
4. **The describer and judge see actions and observations only, never the policy's thinking.**
5. **No explorer, imitation, hindsight relabeling of training rows, Skew-Fit/MEGA, goal filters (except variant B),
   judge validation or baselines** in this experiment.

## 3. Runs

There are 4 runs, a 2×2 design. Every run uses one seed (0) and LR 3e-5.

| Run | Goal deletion | Judge input |
|---|---|---|
| A1 | none | goal + attempt trajectory |
| B1 | delete on zero variance | goal + attempt trajectory |
| A2 | none | goal + attempt trajectory + source trajectory |
| B2 | delete on zero variance | goal + attempt trajectory + source trajectory |

**Delete on zero variance:** the first time a goal's practice group is all successes or all failures, the goal is
removed from the archive. The open seed goal (Section 4.2) is never deleted. If a goal is drawn twice in one iteration,
deletion is decided per group, and either group can trigger it.

**Source trajectory:** the trajectory whose outcome the describer turned into this goal. In runs A2 and B2 the judge
sees it as a reference that accomplished the goal. The open seed goal has no source trajectory, so its attempts are
judged without one.

## 4. Method

### 4.1 Iteration

Each iteration `i = 0..149` is one Tunix step:

```
if i % 5 == 0: evaluate (Section 4.7)
goals   = 16 draws from the live archive, uniformly with replacement
attempts = 8 episodes per goal (128 episodes), from WebShop's start page, goal text as the instruction
as each episode finishes (asynchronously, overlapping the remaining rollouts):
    judge(goal, attempt [, source])  -> reward in {0, 1}
    describe(attempt)                -> new goal (added to the archive at the end of the iteration)
rows = Dr. GRPO rows of every group with reward variance
variant B: delete goals whose group had no variance (not the seed goal)
4 optimizer updates on the rows, then weight sync
```

- **Which episodes add goals:** every practice episode adds one goal, including attempts at the seed goal, successes
  and failures. Up to 128 new goals per iteration, about 19k over a run.
- **When goals are added:** new goals are added after the iteration's draws, so they can be drawn from the next
  iteration on.
- **Evaluation episodes are never described and never add goals.**

### 4.2 Goal archive

Entry fields:

| Field | Meaning |
|---|---|
| `id` | unique integer |
| `text` | the goal instruction |
| `source_episode` | `(iteration, index)` of the episode it describes; `None` for the seed |
| `source_trajectory` | the rendered source trajectory (Section 4.4), kept for the A2/B2 judge and for dumps |
| `created` | iteration added |
| `attempts`, `successes` | running counts |
| `deleted` | iteration deleted, or `None` |

- **Seed:** at iteration 0 the archive holds one goal, the **open goal**: `There is no specific task: do whatever you
  like.` At iteration 0 all 16 draws are this goal. Its groups are expected to be all-success, so they give no
  gradient; that's fine. Its episodes matter because they are described and seed the archive.
- **Sampling:** uniform over live entries, so the open goal is one entry among many.
- **No deduplication:** identical texts are separate entries.
- **Persistence:** saved to `archive.jsonl` in the run directory each iteration. Runs are not resumable (as now), so
  this is for analysis.

### 4.3 Policy

- **Model and training:** same as exp1. Qwen3-1.7B, thinking on, native tool calls, LoRA r32/α64, Dr. GRPO, TIS cap 2,
  ε 0.2/0.28, sequence packing, 4 minibatches per iteration, AdamW, warmup 5, cosine to LR/10. LR 3e-5.
- **Episode and sampling limits:** 1,024 + 15,360-token budget, 4,096 tokens per turn, 20 turns, 20,000-character
  pages. Training rollouts at T=1 with top-k off; evaluation at T=0.6, top-p 0.95, top-k 20.
- **The instruction** is the goal text, in the same slot as a human instruction: the first user message is
  `<goal>\n\n<start page>`.
- **System prompt (draft):**
  > You are an agent on a shopping website. You act on your own: there is no user to talk to. Each turn, think, then
  > call exactly one tool.
- **Tools:**
  - `search(query)`: "Submit text to the page's search box. Only possible when the page has one."
  - `click(element)`: "Click one of the page's clickable elements, copied exactly from the page's list."
- **Episode end:** a purchase, the turn limit or the token budget. There is no forced purchase at the turn limit.
- **Environment messages that stay:** invalid-action messages and the "The page has a search box" / "Clickable
  elements" lists. They are the environment's interface, not task knowledge.
- **Environment change: strip the post-purchase score.** WebShop's done page shows `Your score (min 0.0, max 1.0)`
  computed against the server's own random session goal. `Session._parse` must remove that element, as it already
  removes the instruction line. Check whether the policy currently receives the done page at all. Either way, it must
  not reach the describer or judge.

### 4.4 Trajectory rendering for the describer and judge

A trajectory is rendered from the episode's chat with the policy's reasoning removed:

```
Initial observation:
<start page>

Step 1
Action: search(query="...")
Observation:
<page>

Step 2
Action: click(element="...")
Observation:
<page>
...
The episode ended after step N.
```

- **No instruction:** the goal the policy was given is removed from the initial observation, so the describer
  can't restate it.
- **Actions:** the tool call exactly as made. A response with no call or several calls is rendered as
  `Action: none (no valid tool call)` or `Action: several tool calls`, and the observation is the environment's
  error message.
- **Pages:** exactly the text the policy saw. That includes the clickable-element lists, minus the done page's score.
- **The last line** states only that the episode ended and after how many steps. Not why: a purchase, the turn limit
  and the budget all render the same.
- **Length:** no cut is needed in practice. The episode budget bounds a trajectory to at most about 16k tokens (pages
  plus actions, smaller without the reasoning). Two trajectories plus the prompt stay under the judge's prompt
  budget (Section 5.3).
- **Cutting if needed:** if a prompt would still exceed the budget, drop whole steps from the start of the
  trajectory, keeping the initial observation and the end, and insert `[k earlier steps omitted]`. Log the cut rate.

### 4.5 Describer

- **Input:** one rendered trajectory.
- **Output:** one goal.
- **Model:** frozen Qwen3-4B, thinking on.
- **Sampling:** the model's recommended thinking settings (T=0.6, top-p 0.95, top-k 20), one sample, at most 4,096
  generated tokens.
- **Prompt (draft):**
  > Below is a record of an agent acting in an environment: the observations it received and the actions it took.
  >
  > Write the task this agent accomplished, as an instruction that could have been given to it before it started.
  > Another agent starting from the same initial observation will be given your instruction, and its attempt will
  > be checked against it. Describe the end result the agent reached, not the steps it took to get there. Do not
  > refer to this record (for example "the item it clicked"): the instruction must make sense on its own.
  >
  > Record:
  > \<trajectory\>
  >
  > Give the instruction between `<goal>` and `</goal>`.
- **Parsing:** the text inside the last `<goal>...</goal>` after `</think>`, stripped.
- **Failure:** if no tag is found, or the output was cut off, no goal is added and `describe/parse_failure` is
  counted. No retry.

### 4.6 Judge

- **Input:** the goal, the attempt trajectory and, in A2/B2, the source trajectory.
- **Output:** a binary reward.
- **Model:** same frozen Qwen3-4B and sampling as the describer. One sample, at most 4,096 generated tokens.
- **Prompt (draft, A1/B1):**
  > Below are a task and a record of an agent's attempt at it in an environment: the observations it received and
  > the actions it took.
  >
  > Decide whether the task was accomplished by the end of the attempt. Judge only from what the record shows.
  >
  > Task: \<goal\>
  >
  > Attempt:
  > \<trajectory\>
  >
  > Answer `<verdict>YES</verdict>` or `<verdict>NO</verdict>`.
- **A2/B2 addition, before the attempt:**
  > For reference, here is a record of another attempt that accomplished this task:
  > \<source trajectory\>
- **Parsing:** the last `<verdict>` after `</think>`; YES gives 1, NO gives 0.
- **Failure:** if parsing fails or the output was cut off, the reward is 0 and `judge/parse_failure` is counted. No
  retry.

### 4.7 Evaluation

Evaluation uses WebShop's reward. This is the only place privileged information is used.

- **Every 5 iterations, and after the last:** one episode per goal on the 200 human dev goals (500–699).
- **After the last iteration:** also the 500 human test goals (0–499).
- **Sampling:** evaluation settings. The human instruction is the goal.
- **Metrics:** success (reward 1), mean reward, purchase rate, and cap hits, as in exp1.
- **Dropped:** random-product goals and templated test goals, since both use exp1's template.
- **Held-out products:** none needed. Training never uses product identities, and evaluation products can appear in
  training episodes.

## 5. Infrastructure

### 5.1 Allocation

16 hosts: 4 trainers and 12 Qwen3-4B replicas. Each run has 3 replicas on its own slice.

| Slice | w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7 |
|---|---|---|---|---|---|---|---|---|
| ishir-v5e32b | A1 trainer | B1 trainer | A1 judge | A1 judge | A1 judge | B1 judge | B1 judge | B1 judge |
| ishir-v5e32c | A2 trainer | B2 trainer | A2 judge | A2 judge | A2 judge | B2 judge | B2 judge | B2 judge |

Per iteration, each run makes 256 Qwen3-4B calls with long prompts and up to 4k-token reasoning. Three replicas per
run keeps the judge from becoming the bottleneck and keeps all chips in use. If logs show replicas idle more than
half the time, move to 2 per run and run something else on the freed hosts.

### 5.2 Qwen3-4B server (`scripts/judge_server.sh`)

```
source scripts/single_host_env.sh            # this host's 4 chips as a standalone TPU
vllm serve Qwen/Qwen3-4B --tensor-parallel-size 4 --max-model-len 40960 \
  --host 0.0.0.0 --port 8000 --seed 0 --gpu-memory-utilization 0.9 \
  --no-enable-prefix-caching --max-num-seqs 64
```

- **Prefix caching off:** tpu-inference's prefix cache drops the end of prompts that hit it (found in exp1).
- **No YaRN.** Qwen3-4B's config allows 40,960 positions natively, which is enough. tpu-inference's JAX Qwen3
  applies Llama-3-style frequency scaling whatever `rope_type` says, and skips YaRN's attention scaling. Setting
  YaRN would silently give the wrong model.
- **Startup:** the model is downloaded to each host's local HF cache on first start. The server's log reports
  readiness.
- **Addresses:** hosts reach each other by internal DNS, e.g. `t1v-n-2ce797d5-w-7.europe-west4-b.c.rail-tpus.internal`
  (10.164.0.x). Port 8000 between hosts of a slice must be checked before launch.

### 5.3 Client (in the learner)

- **Protocol:** async HTTP to the OpenAI-compatible `/v1/completions` endpoint. The prompt is built with Qwen3-4B's
  chat template, with thinking on.
- **Prompt budget:** 36,864 tokens, plus 4,096 generated, within 40,960.
- **Load balancing:** least outstanding requests across the run's replicas (`JUDGE_URLS`).
- **Errors:** a 30-minute timeout per call. Connection errors are retried 3 times on another replica. After that the
  run stops: a missing judgment must never be silently treated as a 0.
- **Startup check:** before iteration 0, the learner waits until every replica answers `/v1/models`.

### 5.4 Launch

`scripts/tpu.sh launch` runs one script on every host of a slice, so the per-worker role is chosen with the existing
`VAR_W<n>` mechanism:

- `ROLE_W<n>=train|judge`;
- for trainers, `JUDGE_URLS_W<n>=<comma-separated replica URLs>` and the run's variant flags.

The judge replicas start first. The trainers wait for them (Section 5.3).

## 6. Code changes

- **Remove from the learner:**
  - exploration and the explorer instruction;
  - template goals for training (`goal_from_purchase`, `instruction_from_goal`, random-product goals, templated test
    goals);
  - HER, imitation and the forced purchase;
  - Skew-Fit/MEGA (`src/goal_archive.py` is replaced).
- **exp1's code** remains at commit `a5f58f2` and in `experiments/exp1_webshop_selfplay/`.
- **Keep:** the Tunix integration (`src/tunix_run.py`, packing, TIS, LoRA sync), the WebShop environment and server,
  human-goal evaluation, metrics and sample dumps.
- **New:**
  - `src/described_goals.py`: archive, trajectory rendering, describer and judge prompts and parsing, async client;
  - `scripts/judge_server.sh`;
  - role selection in the launcher.
- **New flags:**
  - `--goal-deletion {none,zero_variance}`;
  - `--judge-sees-source {0,1}`;
  - `--judge-urls`;
  - `--judge-max-tokens 4096`;
  - `--judge-prompt-budget 36864`.
- **Fewer than 4 rows** (e.g. iteration 0, where every group is the open goal): skip the optimizer updates for that
  iteration and log it, instead of stopping the run (exp1's plain arm died on this).
- **Tests:**
  - trajectory rendering: no reasoning, no instruction, no score line;
  - prompt construction: no environment words in describer and judge prompts;
  - verdict and goal parsing, including cut-off and malformed outputs;
  - archive sampling and deletion, with the seed goal exempt.

## 7. Logging

Per iteration, in `metrics.jsonl`:

| Group | Metrics |
|---|---|
| `archive/` | `live`, `added`, `deleted`, `total_ever`, `seed_draws` (draws of the open goal) |
| `describe/` | `parse_failure`, `cut_off`, `goal_chars` (mean), `distinct_goals` (unique texts added), `time` |
| `judge/` | `success_rate`, `parse_failure`, `cut_off`, `prompt_cut_rate`, `latency_p50`, `latency_p90`, `time` |
| `practice/` | `success` (= judge success), `purchase_rate`, `turns`, `invalid_turn_rate`, cap hits, `retokenized` |
| `learn/` | `rows`, `groups_with_variance`, `skipped_update` |
| `train/`, `eval/` | as in exp1 |

**Sample dumps,** per iteration, for 8 episodes:
- the goal;
- the rendered trajectory;
- the judge's verdict with the end of its reasoning;
- the goal the describer wrote from the episode.

**`archive.jsonl`:** the full archive at the end of each iteration.

## 8. Settings

| Setting | Value |
|---|---|
| Policy | Qwen3-1.7B, thinking, LoRA r32 α64, LR 3e-5, cosine to 3e-6, warmup 5 |
| Iterations / updates | 150 / 600 |
| Goals per iteration × group | 16 × 8 |
| Describer / judge | frozen Qwen3-4B, thinking, T 0.6, top-p 0.95, top-k 20, ≤4,096 new tokens |
| Judge context | 40,960 positions, prompt budget 36,864 |
| Seed | 0 everywhere |
| Evaluation | 200 human dev goals every 5 iterations; 500 human test goals at the end |

## 9. Open points for review

1. **The open goal's wording,** and whether the policy will ever stop without being told how. Episodes that never
   buy end at the turn limit, and their outcomes are still described.
2. **Iteration 0 trains on nothing:** all groups are the open goal and should be all-success. Learning starts at
   iteration 1, from described goals.
3. **The describer's sampling temperature** affects how specific goals are. Use the recommended 0.6 for now.
4. **The judge in A2/B2 may compare the two trajectories literally** (same steps vs same outcome). The prompt says
   to judge the task, not the similarity, but the dumps should be checked early.
5. **Throughput** of 3 replicas per run is untested. Measure it in the first iterations.

## 10. Implementation notes

Where the code differs from the sections above:

- **Prompt budget:** no `--judge-prompt-budget` flag. The learner reads the served model's `max_model_len` from
  `/v1/models` and subtracts `--judge-max-tokens` (40,960 − 4,096 = 36,864).
- **Judge addresses:** `JUDGE_WORKERS_W<n>=2,3,4` (worker numbers of the same slice) instead of `JUDGE_URLS_W<n>`;
  the URLs are derived from the trainer's hostname. Port 8000.
- **Fewer than 4 rows:** the iteration is logged with `learn/skipped_update = 1` and the next iteration runs in its
  place, so every run still makes 600 updates; iteration numbers then run past 149 by the number of skips. Ten
  skipped iterations in a row stop the run.
- **Too-long goals:** a described goal whose policy prompt (system prompt, tools, goal, start page) would exceed the
  policy's 1,024-token prompt limit is not added, and is counted in `describe/too_long`.
- **Done page:** WebShop's whole `#stats` block is removed: the score, a constant MTurk line, and a hidden
  (`display:none`) record of the purchased product and of the server's own random goal. WebShop's text rendering
  keeps hidden elements, so without this the describer and judge would have seen product metadata.
- **TIS statistics:** Tunix's built-in TIS (same formula as exp1's) replaces exp1's custom one, so the TIS
  statistics are in TensorBoard (`sampler_is/*`, `sampler_trainer/*`) instead of `train/` in `metrics.jsonl`.
- **Metrics:** `judge/success_rate` is `practice/success`. `describe/prompt_cut_rate` and `describe/too_long` are
  added. `judge/time` and `describe/time` are the seconds the iteration waited for those calls after its last
  rollout ended.
- **Archive files:** `archive.jsonl` (every goal, without its source record, rewritten each iteration) and
  `archive_sources.jsonl.gz` (each goal's rendered source trajectory, appended once when the goal is added).

