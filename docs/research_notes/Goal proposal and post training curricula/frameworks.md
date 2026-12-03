# Prompt selection, online filtering, dynamic sampling and curricula in open-source LLM RL frameworks, with a Tunix deep dive

Scope and method:
- Every framework was shallow-cloned on 2026-11-07 into the scratch directory and read, never run.
- Unless a line says otherwise, code citations are `path:line` at the commit listed below.
- Issues, PRs, docs and blogs were read through WebFetch and WebSearch. The `gh` CLI could not reach api.github.com from the sandbox.
- This note does not repeat the algorithm-paper census in `goal_selection_curricula_census.md` (worktree `goal-conditioned-rl-survey-18547f`). That census covers the methods (SEC, DUMP, AdaRFT, KGPS, Arcus, POPO, BAPO and others) and their Countdown numbers. This note covers what the frameworks actually ship.

Commits read:

| Repo | Commit (date) | Repo | Commit (date) |
|---|---|---|---|
| google/tunix | f3cc191 (2026-11-06), v0.1.8 | NVIDIA-NeMo/RL | cc2329e (2026-11-07) |
| volcengine/verl | b17218b (2026-11-06) | huggingface/trl | 4ae4d34 (2026-11-07), 1.18.0.dev0 |
| inclusionAI/AReaL | de8ae34 (2026-11-06) | alibaba/ROLL | 7c0ded3 (2026-11-03) |
| THUDM/slime | 79aa41a (2026-11-06) | rllm-org/rllm | 4e828c8 (2026-10-08) |
| NovaSky-AI/SkyRL | d870046 (2026-11-06) | OpenPipe/ART | 023fbb2 (2026-11-07) |
| PrimeIntellect-ai/prime-rl | eed0e44 (2026-11-06) | sail-sg/oat | 8697066 (2026-01-29) |
| PrimeIntellect-ai/verifiers | 72d08a0 (2026-11-06) | NousResearch/atropos | 296a0bc (2026-07-04) |
| OpenRLHF/OpenRLHF | 2649449 (2026-11-03) | meta-pytorch/torchforge | b32f06b (2026-04-23) |
| allenai/open-instruct (extra) | 471168a (2026-11-07) | thinking-machines-lab/tinker-cookbook (extra) | 8486b8d (2026-11-06) |

The reader's setup, from the worktree configs and launcher:
- Tunix `GrpoLearner` / `PpoLearner` on Countdown with colocated vLLM (tpu-inference) rollouts: `rollout_model_config.same_mesh_as: "actor"` in `configs/tunix/grpo.yaml` and `ppo.yaml`.
- GRPO uses Dr. GRPO advantages (`advantage_estimator: "drgrpo"`, `loss_agg_mode: "sequence-mean-token-scale"`), G=8, and one update per batch.
- PPO patches Tunix to 8 rollouts per prompt (`PPO_GROUP` in `tools/tunix_run.py:24-44`). It uses gamma = lambda = 1 and a LoRA or full critic.
- Packing is always on (`PACK=1`, `scripts/tunix/train.sh:101-107`).
- The data comes from `tools/countdown.py:create_dataset`: 100k goals by default, returned as a `grain.MapDataset` (commit 5d805f2: "100k training goals (512 prompts per step)").
- The reader already monkey-patches `GRPOLearner._generate_and_compute_advantage` for overlong filtering (`tools/tunix_run.py:152-174`) and VL-norm (`:176-197`). They patch `RLLearner._process_accumulated_batches` for hindsight relabelling (`tools/hindsight.py:229-268`) and `RLEngine.generate` for a step-indexed completion-length schedule (`LEN_SCHEDULE`, `tools/tunix_run.py:208-234`).
- The worktree has no `README.md` or `RL_RECIPES.md`. I read those two files read-only in the parent checkout, `/Users/ishirgarg/Github/llm-gcrl/`. Its README describes an older POLARIS / Qwen3-4B setup, so I relied on the worktree configs.

---

## Key Question 1: Which frameworks ship which selection or curriculum features out of the box, and what is the default?

### Takeaway
Zero-variance group filtering with refill to a fixed batch (DAPO "dynamic sampling") is now standard but almost always opt-in. The exceptions:
- Atropos, TorchForge, ART's PipelineTrainer and TRL's experimental AsyncGRPO drop zero-variance groups by default.
- open-instruct's `filter_zero_std_samples` defaults to True.

Per-prompt pass-rate curricula are rare. Prime-RL is the only major framework with a built-in, checkpointed difficulty-pool sampler (`DifficultyPoolSampler`, added in v0.9.0). open-instruct's `no_resampling_pass_rate` (used at 0.875 in the Olmo 3 scripts) is the other production example. verl removed its curriculum-sampler interface in May 2026.

Tunix main has no dynamic sampling. `DAPOConfig.dynamic_sampling` is a TODO stub. It has no curriculum or pass-rate code. A zero-variance filter with refill exists only in an open PR (#3097) for the `dist_rl` orchestrator and a draft PR (#3159) for the agentic learner, neither of which is the reader's code path.

### Cited Findings

**Compact table (frameworks × features).** Legend:
- ✅ = built in; (off) = opt-in.
- "mask" = the group stays in the batch with zero weight; "refill" = replacement prompts keep the batch size fixed; "shrink" = the batch gets smaller.
- Staleness: "ver" = version rejection; "cap" = capacity or backpressure bound; "IS" = importance-sampling correction.

| Framework | Zero-var / range filter | Refill or oversample | Max rounds / stall guard | Per-prompt pass-rate tracker or curriculum | Async staleness knob | Partial rollouts | Env plumbing |
|---|---|---|---|---|---|---|---|
| **Tunix (main)** | ❌ (`DAPOConfig.dynamic_sampling` TODO); dist_rl queue has a generic `filter_fn` hook | ❌ | — | ❌ | agentic `off_policy_steps`; dist_rl `max_staleness`, `max_version_span` (cap/ver) | ❌ | agentic `BaseEnv`/agents; dist_rl orchestrator |
| Tunix PRs | #3097 open / #3016 merged to `atwigg/mlperf`: drop 0/G and G/G; #3159 draft: `group_filters=["zero_variance"]` | refill 1:1, prompt stream ×4 | #3159 `max_consecutive_filtered_groups` | #3016 logs pass rates to JSONL only | dispatch window | — | — |
| verl | ✅ (off) `algorithm.filter_groups` std==0 | refill, `max_inflight_gen_batches` | none in V1 (`max_num_gen_batches` ignored) | removed (PR #6302); custom replay-buffer hook only | `max_off_policy_threshold` 8 (ver, async modes) | ✅ async modes | agent loop |
| AReaL | ✅ (off) `should_accept_fn` / `dynamic_filter_fn` | refill (default) or shrink (`dynamic_bs=True`) | stall timeout | ❌ | `max_head_offpolicyness` η (cap, default 0) + decoupled PPO | ✅ interruptible | `RolloutWorkflow` |
| slime | ✅ (off) `--dynamic-sampling-filter-path` | `--over-sampling-batch-size` | none (fallback filter keeps rejected groups) | ❌ (`--data-source-path` hook) | none (metrics, sort) | ✅ `--partial-rollout` | custom generate / rollout fn |
| SkyRL | ✅ (off) `dynamic_sampling.type=filter/replace`; `zero_variance_filter` (mask) | refill / duplicate | `max_sample_batches` 30 | ❌ for RL (SFT only) | `max_staleness_steps` 4 (cap) | ✅ | SkyRL-Gym `BaseTextEnv` |
| Prime-RL | ✅ (default `[0,0]` advantage gate, but the gate must be configured) | `constant_trainer_batch_size=True` | — | ✅ `DifficultyPoolSampler` (easy/normal/hard pools) | `max_staleness` 8 (per-token mask) | group cancellation | verifiers v1 `Taskset`/`Env`, Environments Hub |
| OpenRLHF | ✅ (off) `--algo.dynamic_filtering_enable`, range (0,1) | refill 1:1 | dataloader exhaustion | ❌ | `async_queue_size` (cap) | ✅ (off) | agent func |
| NeMo-RL | ✅ (off) `use_dynamic_sampling` | `batch_multiplier` | `dynamic_sampling_max_gen_batches` 10 → error | ❌ (custom dataloader hook) | `max_trajectory_age_steps` 1 (ver) | in-flight updates | NeMo Gym |
| TRL GRPOTrainer | logs `frac_reward_zero_std` only | ❌ | — | ❌ (override `_get_train_sampler`) | sync | ❌ | reward funcs |
| TRL AsyncGRPO (exp.) | ✅ always drops zero-std | — | — | `filter_prompt` hook + documented pass-rate-cap example | `max_staleness` 4 | — | rollout loop |
| ROLL | ✅ (off) `query_filter_config` mean/std; `difficulty_mask` | refill, `is_use_additional_prompts` | — | ❌ (static `domain_interleave_probs`) | `async_generation_ratio` (ver) | ✅ `collect_non_finish` | GEM env managers |
| rLLM | ✅ (off) `rejection_sample.enable`, `filter_uniform_groups` | `multiplier` | — | ❌ | `staleness_threshold` (cap) | ✅ (off) | `BaseEnv`/`Workflow` |
| ART | ✅ default (PipelineTrainer); zero-adv trajectories dropped in `train()` | min/max batch | collapse detector | ❌ | `max_steps_off_policy` 4 (ver + wait) | ❌ | `Trajectory`/RULER |
| Oat | logs only (skip code commented out) | ❌ | — | ❌ (active exploration is for preferences) | one step off | ❌ | GEM |
| Atropos | ✅ default `ensure_scores_are_not_same=True` | implicit via workers | — | env-level example (`infinimath`) | `max_batches_offpolicy` 3 (cap) | ❌ | `BaseEnv` microservices |
| TorchForge | ✅ always, std < 1e-3, hard-coded | ❌ | — | ❌ | `max_policy_age` (ver) | ❌ | none in core |
| open-instruct (Olmo 3) | ✅ `filter_zero_std_samples` default True | `active_sampling` (off; on in Olmo 3) | needs `async_steps>1` | ✅ `no_resampling_pass_rate` (0.875 in Olmo 3) | `async_steps` 8 | inflight updates | env configs |
| tinker-cookbook | ✅ (off) `remove_constant_reward_groups` | sync: shrink; async: refill | — | ❌ | `max_steps_off_policy` | — | `EnvGroupBuilder` |

**Per-framework details.** Each entry covers: what is selected, the signal, results, pitfalls, maturity, and fit for Tunix GRPO/PPO with vLLM on Countdown.

*verl* (b17218b)
- **Where the filter lives now.** DAPO dynamic sampling has moved into the default "V1" trainer's replay buffer (`verl/trainer/ppo/v1/replay_buffer.py`; wired in `verl/trainer/ppo/v1/trainer_base.py:140-213`).
  - Config: `algorithm.filter_groups.{enable: False, metric: reward, max_num_gen_batches: 0, max_inflight_gen_batches: 1}` (`verl/trainer/config/ppo_trainer.yaml:84-99`).
- **Signal.** A finished group is evicted when `len(values) > 1 and np.std(values) == 0.0` (`replay_buffer.py:312`). The metric is the pre-KL reward, or a `reward_extra_info` key.
- **Refill.** The buffer adds refill credit per eviction and dispatches up to `max_inflight_gen_batches * train_batch_size`. Surplus groups are discarded and logged as `training/filter_groups/discarded_surplus_samples` (`replay_buffer.py:422-511`).
- **No round cap.** `max_num_gen_batches` is ignored with a warning (`trainer_base.py:205-212`; checked locally). From the code, a run whose groups all become constant would keep sampling; I found no guard. This is an inference.
- **Older recipe behaviour.** The verl-recipe `dapo/dapo_ray_trainer.py` raised "Generated too many. Please check your data" once the cap was hit. Users hit this error ([#953](https://github.com/volcengine/verl/issues/953), [#1427](https://github.com/volcengine/verl/issues/1427)). [#876](https://github.com/volcengine/verl/issues/876) reports that DAPO ran about 1/3 as many steps as GRPO, because `total_training_steps` was derived from `gen_batch_size`, and that the paper filters all-0/all-1 while verl uses std == 0.
- **Curriculum sampler removed.** `AbstractSampler` / `AbstractCurriculumSampler` with `update(batch)` and `data.sampler.class_path` were deleted in breaking PR [#6302](https://github.com/verl-project/verl/pull/6302), merged 2026-05-09. In v0.6.0 the loader asserted `dataloader_num_workers == 0` "to prevent data caching" ([v0.6.0 main_ppo.py](https://raw.githubusercontent.com/volcengine/verl/v0.6.0/verl/trainer/main_ppo.py)).
  - Now: `create_rl_sampler` returns only Random or Sequential (`verl/trainer/ppo/utils.py:140-169`).
  - The replacement hook, `trainer.v1.sampler.custom_sampler.{path,name}` (`ppo_trainer.yaml:292-318`), selects among already-generated trajectories. A custom buffer loses the built-in `filter_groups` (`trainer_base.py:164-166`).
- **Dynamic batch size is not prompt selection.** `use_dynamic_bsz` and `ppo_max_token_len_per_gpu` only repack micro-batches by token count (`verl/utils/seqlen_balancing.py:348`; `docs/perf/perf_tuning.rst:140-155`).
- **Recipes.** The PRIME recipe has online accuracy filtering: `filter_accuracy: True`, bounds 0.2 / 0.8, `oversample_factor: 4.0` ([prime_trainer.yaml](https://raw.githubusercontent.com/verl-project/verl-recipe/main/prime/config/prime_trainer.yaml)). There is no curriculum recipe.
- **Defaults.** No filtering; shuffled RandomSampler.
- **Maturity.** DAPO is used in the published DAPO recipe.
- **Fit.** It is a design reference only, since verl is PyTorch/GPU. The V1 credit-based refill is the cleanest model to copy.

*AReaL* (de8ae34)
- **Filter.** `should_accept_fn(traj) -> bool` runs after `arun_episode` (`areal/infra/workflow_executor.py:1418-1443`). At trainer level it is `PPOTrainer.train(..., dynamic_filter_fn=...)` (`areal/trainer/rl_trainer.py:852,954`). The documented example is `0 < rewards.mean() < 1` (`docs/en/algorithms/grpo_series.md:319-337`).
- **Batch size.** `dynamic_bs=False` by default (`areal/api/cli_args.py:4407`; checked), so generation continues until `batch_size` trajectories are accepted. `True` returns a shrunken batch.
- **Staleness.** `max_head_offpolicyness` η defaults to 0, i.e. sync. The capacity formula is in `areal/infra/staleness_manager.py:79-111`. Rejected rollouts do not consume the staleness budget (`:150-166`).
- **Published results.** In the AReaL paper, staleness up to η≈8 with the decoupled loss stays near synchronous (1.5B AIME24: 42.0 sync vs 42.2 at η=4 and 41.0 at η=8). Without the decoupled loss the drop is large ([arXiv 2505.24298](https://arxiv.org/html/2505.24298v4)). The η=4 row without the decoupled loss (23.3) came through a fetch tool and looks like an outlier, so verify it against the PDF.
- **Pitfalls.**
  - `prepare_batch` caches the dataloader and filter on first call (`workflow_executor.py:1667-1676`), so a curriculum cannot be swapped in later.
  - `rollout/reward` includes filtered trajectories, while `ppo/actor/task_reward` does not (`docs/en/best_practices/algo_perf.md:57`).
  - The maintainer calls the effect of variable batch size "an open question" ([AReaL #450](https://github.com/inclusionAI/AReaL/issues/450)).
- **No curriculum.**

*slime* (79aa41a)
- **Filter.** `--dynamic-sampling-filter-path` with `check_reward_nonzero_std` (std > 1e-6), or `check_reward_nonzero_std_with_fallback`, which keeps rejected groups instead of starting another round (`slime/rollout/filter_hub/dynamic_sampling_filters.py:9-22`; checked).
- **Oversampling and batch size.** `--over-sampling-batch-size` sets the refill size. The loop ends at exactly `rollout_batch_size` groups (`slime/rollout/sglang_rollout.py:492-614`). Surplus finished groups are dropped; per the code comment they are not returned to the buffer.
- **Partial rollouts.** `--partial-rollout` puts aborted partially generated groups back in the buffer (`:442-489`). The prefix can be loss-masked with `--mask-offpolicy-in-partial-rollout`.
- **Other hooks.** `--custom-generate-function-path`, `--rollout-function-path`, `--buffer-filter-path` and `--data-source-path` (`slime/utils/arguments.py:377-732`).
- **Staleness.** There is no hard cap, only metrics and staleness sorting (`docs/en/advanced/rollout-scheduling.md:74-80`).
- **Metrics.** `rollout/raw_reward_before_filters` and `rollout/dynamic_filter/drop_<reason>`.
- **Results.** APRIL (partial rollouts, upstreamed into slime) reports +22.5% average rollout throughput and +2.1% average accuracy ([arXiv 2509.18521](https://arxiv.org/abs/2509.18521)).
- **Bugs.** A resumed partial rollout reused the full `max_new_tokens` budget and overflowed the context ([#2260](https://github.com/THUDM/slime/issues/2260), fixed). Fully-async bugs are open in [#2402](https://github.com/THUDM/slime/issues/2402) and [#2399](https://github.com/THUDM/slime/issues/2399).

*SkyRL* (d870046)
- **Dynamic sampling.** `trainer.algorithm.dynamic_sampling.{type: None|"filter"|"replace", max_sample_batches: 30, min_replace_ratio: 0.3}` (`skyrl/train/config/config.py:963-973`; checked).
  - `filter` (DAPO) accumulates until the batch is full and raises `RuntimeError` at the cap (`skyrl/train/trainer.py:1692-1752`).
  - `replace` (POLARIS/WebSailor) overwrites zero-variance groups with copies of good groups. The batch then contains duplicates (`skyrl/train/utils/trainer_utils.py:440,608`).
- **Loss masking.** `zero_variance_filter` (default False) loss-masks zero-variance groups without resampling (`config.py:1150-1157`).
- **Fully async.** `max_staleness_steps=4` is a capacity bound that holds on average (`fully_async_trainer.py:118-185`). `sample_full_batch` requires `zero_variance_filter` and makes epoch length an upper bound (`docs/content/docs/tutorials/fully_async.mdx:93-124`).
- **Curriculum.** None for RL. The dataloader is hard-coded `shuffle=True` (`trainer_utils.py:925-960`). SFT has a curriculum sampler example (`examples/train/sft/curriculum_sampler.py`).
- **Env API.** SkyRL-Gym `BaseTextEnv.step/init` (`skyrl-gym/skyrl_gym/envs/base_text_env.py:17-85`).
- **Release-note conflict.** The v0.3.0 notes say dynamic sampling was added to fully async and that the default `max_staleness_steps` changed to 0, but the code still says 4 ([release](https://github.com/NovaSky-AI/SkyRL/releases/tag/skyrl-v0.3.0)).
- **Fit.** The README's SkyRL JAX/Tinker backend is a different code path; I did not check whether it has these knobs.

*Prime-RL* (eed0e44)
- **Legacy knobs gone.** `easy_threshold`, `hard_threshold`, `online_difficulty_filtering`, `Buffer` and `max_async_level` no longer exist. Per the release notes, v0.6.0 removed the "legacy difficulty buffer" and v0.9.0 added curricula ([releases](https://github.com/PrimeIntellect-ai/prime-rl/releases)).
- **Curriculum.** One per environment source (`orchestrator.train.source[].curriculum`, `packages/prime-rl-configs/src/prime_rl/configs/orchestrator.py:226-252`). `Curriculum` (`src/prime_rl/orchestrator/curriculum/base.py`) pairs a `TaskSampler` with `AdmissionGate`s. Every finished group calls `sampler.observe(group)`.
- **`DifficultyPoolSampler`** (`samplers/pool.py:19-107`).
  - Keeps per-task last-group mean reward (overwrite, no EMA).
  - Default pools are `hard` ≤ 0.25 (weight 0.2), `normal` ≤ 0.75 (1.0) and `easy` ≤ 1.0 (0.2), seed 42 (`orchestrator.py:176-181`; checked).
  - Unseen tasks get weight 1. Sampling is with replacement. State is checkpointed.
- **Gate and batch size.** `AdvRangeGate` (`gates/adv.py:16-39`) rejects a group whose advantages all lie in `[0,0]`. `constant_trainer_batch_size=True` collects replacements (`docs/algorithms.md:511-515`). Scoring happens before admission, so rejected groups still cost compute.
- **Staleness.** `max_staleness=8` is a per-token mask (`orchestrator.py:568`; `docs/training.md:162-176`).
- **Environments.** Loaded from verifiers v1: `vf.load_taskset(...).select(...)` (`src/prime_rl/orchestrator/envs.py:106`) and `load_environment` (`env/worker.py:14,100`).
- **Published use.** INTELLECT-3 used easy/normal/hard pools by solve rate, stopped re-sampling pass-rate-1 prompts from the easy pool, and set `max_off_policy_steps=8` ([arXiv 2512.16144](https://arxiv.org/html/2512.16144v1)).
- **Fit.** This is the closest ready-made design for (b) below. Its weakness is the last-observation pass rate with no decay or uncertainty.

*verifiers* (72d08a0)
- **API rewritten as `verifiers.v1`.** `MultiTurnEnv`, `SingleTurnEnv` and `Rubric` no longer exist.
- **Building blocks.**
  - `Taskset.load()` can be an infinite generator (`verifiers/v1/taskset.py:49`).
  - `Task` uses `@vf.reward` / `@vf.metric` (`task.py:156,257`).
  - `Env` / `SingleAgentEnv`.
  - `SelectConfig` handles include/exclude, shuffle, skip and limit (`configs/select.py:91`).
- **No difficulty or curriculum utilities.**

*OpenRLHF* (2649449)
- **Filter.** `--algo.dynamic_filtering_enable` (default False) with `--algo.dynamic_filtering_range` (0,1) (`openrlhf/cli/train_ppo_ray.py:600-605,746-756`).
  - A group is kept only if `min_r < mean < max_r` on raw scores. Filtered prompts are refilled 1:1 from the dataloader.
  - The loop ends at dataloader exhaustion, so the last batch can be short (`openrlhf/trainer/ppo_utils/samples_generator.py:140-193`).
- **Metric.** `dynamic_filtering_pass_rate`.
- **Async.** `--train.async_enable` / `async_queue_size` / `partial_rollout_enable`, all off by default.
- **No curriculum.** The docs warn that the effective batch can shrink, so keep oversampling headroom ([OpenRLHF docs](https://openrlhf.readthedocs.io/en/latest/agent_training.html)).

*NeMo-RL* (cc2329e)
- **Config.** `use_dynamic_sampling=False`, `dynamic_sampling_max_gen_batches=10`, `batch_multiplier=1.0`, `overlong_filtering=False` (`nemo_rl/algorithms/grpo.py:403-412`; checked).
- **Implementation.** `dynamic_sampling()` (`:2188-2332`) accumulates groups whose rewards are not all equal and raises `ValueError` at the cap. It logs `dynamic_sampling_num_gen_batches`, `..._num_discarded_valid_samples`, and both `total_reward` and `filtered_reward` ([NeMo DAPO guide](https://docs.nvidia.com/nemo/rl/0.7.0/guides/dapo.html)).
- **Async.** `async_grpo_train` (`:5277`) never calls `dynamic_sampling()`. I infer it is unsupported in async; I found no guard.
- **Curriculum.** Only through a custom dataloader with `set_records` (`nemo_rl/data/dataloader.py:50-95`).

*TRL* (4ae4d34)
- **GRPOTrainer.** No zero-std filter; it logs `frac_reward_zero_std` (`trl/trainer/grpo_trainer.py:2960`).
  - The sampler is `RepeatSampler(mini_repeat_count=num_generations, ...)` from `_get_train_sampler` (`:1354-1390`). A curriculum must override it and keep the repeat structure.
  - Reward functions receive `trainer_state`, which the docs suggest for curricula (`docs/source/grpo_trainer.md:426`).
- **Experimental AsyncGRPO.** Always drops zero-std groups (`trl/experimental/async_grpo/async_rollout_worker.py:1398-1402`; checked). It has a `filter_prompt` hook and a documented pass-rate-cap curriculum example (`docs/source/async_grpo_trainer.md:177-219`). Rejected prompts count as consumed. `max_staleness=4`.

*ROLL* (7c0ded3)
- **Query filter.** `rewards.<domain>.query_filter_config` with `mean_filter` / `std_filter`; the default is `no_filter` (`roll/distributed/scheduler/user_defined_rollout_loop.py:29-52`; `roll/pipeline/rlvr/rlvr_config.py:20-29`).
- **Refill.** `ReplayBuffer` aborts rejected prompts, fetches new ones and keeps the batch exact. `is_use_additional_prompts=False` and `max_additional_running_prompts=16` (`roll/distributed/scheduler/generate_scheduler.py:156-443,717-721`).
- **Masking.** `difficulty_mask` (default False, bounds 0/1) masks without resampling (`roll/utils/functionals.py:833,912-947`).
- **Dead or inert config.** `dataset_filter` with `min_difficulty` / `max_difficulty` is not wired in. `response_filter` always returns True.
- **Mixing and async.** Domain mixing is static (`domain_interleave_probs`). Async drops prompts older than `async_generation_ratio` steps.
- **Metric caveat.** `query_filter_count` is not reported on the async path (a TODO in the code).

*rLLM* (4e828c8)
- **Rejection sampling.** `rejection_sample.{enable: False, multiplier: 1, min_partial_solve_tasks: 1, filter_uniform_groups: false}` (`rllm/trainer/config/rllm/base.yaml:123-128`).
  - The verl workflow trainer drops all-solved and none-solved tasks and keeps generating until it has `train_batch_size` partially solved tasks (`rllm/trainer/verl/agent_workflow_trainer.py:220-288`).
  - The async buffer drops uniform groups and returns quota to the coordinator (`rllm/trainer/buffer.py:234-239`; `sync_coordinator.py:69-74`).
- **No curriculum code.** The DeepScaleR length schedule (8K for steps 0-1040, 16K for 1040-1520, 24K from 1520) is a recipe-level practice ([DeepScaleR model card](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview)). DeepCoder extended 16K→32K at step 180 ([Together blog](https://www.together.ai/blog/deepcoder)).

*ART* (023fbb2)
- **Zero-variance handling.** `PipelineTrainer` discards zero-variance groups at dequeue and stops with "MODEL COLLAPSE DETECTED" once 100 × `min_batch_size` have piled up (`src/art/pipeline_trainer/trainer.py:219,1535-1540,1787-1818`). Plain `train()` drops zero-advantage trajectories (`src/art/preprocessing/tokenize.py:751-779`).
- **Staleness.** `max_steps_off_policy=4`, enforced by worker wait plus drop at dequeue (`trainer.py:220-221,852-865,1774-1785`).
- **No curriculum.**

*Oat* (8697066)
- **No filter.** It logs `all_zero_rewards_count` / `all_one_rewards_count`; the skip code is commented out (`oat/algorithms/ppo.py:495-506,666-670`).
- **Dr. GRPO origin.** `critic_type="drgrpo"` is the default (`oat/args.py:112`).
- **Active exploration.** `exp_method` is for preference learning, not prompt selection.

*Atropos* (296a0bc)
- **Filter on by default.** `ensure_scores_are_not_same=True` drops groups whose scores are all equal (`atroposlib/envs/base.py:161,888-892`). Example envs also return `None` from `score`, or add a length penalty to give all-correct groups variance (`environments/gsm8k_server.py:327-355`).
- **Staleness.** `max_batches_offpolicy=3` is worker backpressure (`base.py:138,1078-1086`). The API queue stores no policy version (`atroposlib/api/server.py:196-234`).
- **Curriculum.** Env-level example only: `MathCurriculum` advances at 0.8 success after at least 5 evaluations (`environments/infinimath/curriculum.py:153-165,261`).

*TorchForge* (b32f06b)
- **Filter always on.** Groups with `torch.std(rewards) < 1e-3` are dropped, with no config key (`apps/grpo/main.py:234-245`).
- **Replay buffer.** `max_policy_age` / `max_resample_count` eviction (`src/forge/actors/replay_buffer.py:28-61`), set to `off_by_n: 1` in `apps/grpo/qwen3_1_7b.yaml:10,90-93`.

*open-instruct / Olmo 3* (471168a). This one was not on the list, but it is the clearest published recipe.
- **Defaults.** `active_sampling: bool = False`, `filter_zero_std_samples: bool = True`, `no_resampling_pass_rate: float | None = None` (`open_instruct/data_loader.py:420-422`).
- **Two mechanisms.**
  - `no_resampling_pass_rate`: once a prompt's group pass rate is at or above the threshold, `iter_dataloader.exclude_index` removes it from future epochs (`:813-814,245-251`).
  - Zero-std groups are filtered (`:817`). With `active_sampling` they are refilled. This requires `async_steps > 1`, or "a single filtered prompt will cause the trainer to stall" (`:510-518`).
- **Usage.** The Olmo 3 scripts use `--active_sampling --no_resampling_pass_rate 0.875` (`scripts/train/olmo3/7b_rlzero_math.sh:42-45`; also `7b_instruct_rl.sh:85`, `7b_instruct_hybrid_rl.sh:99`; `32b_think_rl.sh:74`).
- **Paper framing.** The Olmo 3 report has sections titled "Offline difficulty filtering" (§4.4.2) and "Active sampling" (§4.4.3), and an RL-Zero finding titled "Active sampling stabilizes training" ([arXiv 2512.13961](https://arxiv.org/html/2512.13961)). I could not read the body text of those sections.

*tinker-cookbook* (8486b8d). Thinking Machines' recipe library, which the reader's SkyRL/Tinker path uses.
- **Option.** `remove_constant_reward_groups: bool = False` (`tinker_cookbook/rl/train.py:564`).
- **Sync mode.** Groups are filtered after collection with no refill, so the batch shrinks. If every group is uniform, one group is kept "so downstream code ... does not break" (`tinker_cookbook/rl/data_processing.py:305-330`; `train.py:2383-2390`).
- **Async mode.** Each step trains `groups_per_batch` groups that survive filtering, so steps no longer map 1:1 to dataset batches (`train.py:420-460`).
- **Docs.** Default False, "Filter zero-signal groups", with small groups giving "every problem ... gradient signal even if most rollouts fail" ([Tinker RL hyperparameters](https://tinker-docs.thinkingmachines.ai/tutorials/advanced/rl-hyperparams/)).

### Inferences
- The field has converged on "filter after scoring, refill to a fixed batch". Pass-rate-driven selection before rollout is still uncommon in frameworks: only Prime-RL pools, open-instruct exclusion, and examples in TRL and Atropos. Papers favour it for cost (GRESO, census entries), so it is the main gap.
- Two framework designs translate most directly to Tunix's synchronous, colocated learner:
  - verl V1's credit-based refill: one replacement per evicted group, a bounded in-flight count, and the surplus discarded.
  - Prime-RL's pool sampler with an `observe(group)` hook.
- Masking zero-variance groups (SkyRL `zero_variance_filter`, ROLL `difficulty_mask`, Tinker sync mode) is a cheap ablation that saves no rollouts. Under Tunix's `sequence-mean-token-scale` it does change the step size (see KQ4).

### Gaps
- I did not verify GitHub issues for ROLL, TRL curriculum samplers, NeMo async plus dynamic sampling, or Atropos; none were found. github.com fetches were sometimes blocked for subagents.
- The verl-recipe submodule was empty in the clone. Only the `dapo` and `prime` recipe files were fetched from the web.
- The old Prime-RL `Buffer` semantics (pre-v0.6.0) were not checked from code.
- The default staleness of SkyRL's JAX/Tinker backend was not checked.

---

## Key Question 2: Known pitfalls (effective batch size, oversampling cost, async staleness, metric distortion)

### Takeaway
Six pitfalls recur across frameworks:
1. Generation can loop without bound, or crash, when most groups are constant.
2. Step and epoch accounting drifts.
3. Variable batch size changes the effective step size.
4. Filtered survivors in async buffers are older than average.
5. Logged train reward is biased by the filter.
6. Resume loses filtered or surplus prompt state.

Most frameworks address some of these through a round cap, separate raw and kept reward metrics, and a fixed batch via refill. None addresses all of them.

### Cited Findings
- **Unbounded or crashing generation.**
  - verl V1 ignores `max_num_gen_batches` (`verl/trainer/ppo/v1/trainer_base.py:205-212`). The older recipe raised "Generated too many" and users hit it repeatedly ([#953](https://github.com/volcengine/verl/issues/953), [#1427](https://github.com/volcengine/verl/issues/1427)).
  - NeMo-RL raises at `dynamic_sampling_max_gen_batches=10` (`nemo_rl/algorithms/grpo.py:2188-2332`). SkyRL raises at `max_sample_batches=30` (`skyrl/train/trainer.py:1692-1752`).
  - ART stops on "MODEL COLLAPSE DETECTED" (`src/art/pipeline_trainer/trainer.py:1787-1818`). Tunix draft PR #3159 adds `max_consecutive_filtered_groups` → `DynamicSamplingStalledError` ([PR #3159](https://github.com/google/tunix/pull/3159)).
  - open-instruct asserts `async_steps > 1` so that one filtered prompt cannot stall the trainer (`open_instruct/data_loader.py:510-515`).
- **Step and epoch accounting.**
  - verl DAPO originally ran about 1/3 of GRPO's steps because steps were derived from `gen_batch_size`, and save/val frequencies were skipped during backfill ([#876](https://github.com/volcengine/verl/issues/876)).
  - SkyRL `sample_full_batch` makes steps per epoch an upper bound (`docs/content/docs/tutorials/fully_async.mdx:93-100`). Tinker async steps no longer map 1:1 to dataset batches (`tinker_cookbook/rl/train.py:435-440`).
  - On resume, Tunix PR #3159 fast-forwards by whole batches and ignores prompts consumed by dropped groups ([PR #3159](https://github.com/google/tunix/pull/3159)).
  - OpenRLHF's `_sample_buffer` of extra accepted groups is not checkpointed (`openrlhf/trainer/ppo_utils/samples_generator.py:96-138`; `ppo_trainer.py:553-557`). This comes from reading the code.
- **Variable batch size.**
  - AReaL's maintainer says the effect of variable-size batches "remains an open question" ([AReaL #450](https://github.com/inclusionAI/AReaL/issues/450)).
  - The OpenRLHF docs warn that the effective batch shrinks when many groups are filtered ([docs](https://openrlhf.readthedocs.io/en/latest/agent_training.html)).
  - Online Difficulty Filtering keeps the batch fixed with parallel replacement sampling ([arXiv 2504.03380](https://arxiv.org/html/2504.03380v2)).
  - Tinker sync mode shrinks the batch, down to a single group (`tinker_cookbook/rl/data_processing.py:305-330`).
- **Oversampling cost.**
  - AI21 found that DAPO generation fell up to 16× behind an optimal sampler, with under 15% of generations reaching the gradient. Hard subsets dominated batches and caused over-refusal. Their fix "snoozes" easy prompts for N epochs (default 5) ([AI21 blog](https://www.ai21.com/blog/dynamic-data-snoozing/)).
  - Post-rollout filtering "leads to substantial additional rollout cost". GRESO predicts and skips uninformative prompts before rollout, with up to 2× less rollout overhead ([arXiv 2506.02177](https://arxiv.org/html/2506.02177v1)); I saw only a search excerpt.
  - Prime-RL scores groups before admission, so rejected groups still cost compute (`prime-rl docs/algorithms.md:511`).
  - Surplus finished groups are discarded by verl V1 (`training/filter_groups/discarded_surplus_samples`) and slime (`sglang_rollout.py:492-614`).
- **Interaction with async staleness.**
  - HF's survey of 16 libraries: "the samples that survive filtering are systematically older than the average rollout in the buffer". Batch-level admission control (SkyRL `max_staleness_steps`, Atropos `max_batches_offpolicy`) can miss version spread within a batch, so per-sample version tags are "not optional in this regime" ([HF blog, 2026-03-10](https://huggingface.co/blog/async-rl-training-landscape)).
  - AReaL excludes rejected rollouts from the staleness budget (`areal/infra/staleness_manager.py:150-166`).
  - Tinker never discards completed groups for staleness and trains the oldest first (`tinker_cookbook/rl/train.py:420-432`).
  - open-instruct: dropping stale results without replenishing "would steadily drain the in-flight prompt pool and eventually hang" (`open_instruct/data_loader.py:1040-1043`).
  - NeMo's async GRPO path has no dynamic sampling (`grpo.py:5277`). verl's experimental `fully_async_policy` rollouter has no `filter_groups`, and [#3539](https://github.com/volcengine/verl/issues/3539) asks why.
- **Metric distortion.**
  - Separate raw and kept rewards are logged by NeMo (`total_reward` vs `filtered_reward`), slime (`rollout/raw_reward_before_filters`), AReaL (`rollout/reward` vs `ppo/actor/task_reward`, `docs/en/best_practices/algo_perf.md:57`) and Tunix PR #3016/#3097 (`rewards/mean` vs `rewards/kept_mean`, plus `rollout/filtered_all_correct_groups` / `filtered_all_wrong_groups`) ([PR #3016](https://github.com/google/tunix/pull/3016)).
  - verl computes training metrics on the filtered batch.
  - A slime PR reported that the pass-rate metric assumed fixed-size groups and broke under dynamic sampling (PR #2064, seen only via a mirror, so unconfirmed).
  - SkyRL `replace` puts duplicate groups in the batch (`trainer_utils.py:608`).
- **Distribution shift and bias.**
  - Filtering easy prompts "changes the distribution of training examples". DPPO argues pruning biases gradient estimates and adds importance-sampling corrections. LSPO notes these strategies "primarily aim at training efficiency rather than improving the final policy" ([LSPO, arXiv 2510.01459](https://arxiv.org/html/2510.01459v1)). These came through search excerpts of the respective papers.
- **Partial rollouts.**
  - Masking the off-policy prefix "does not restore a fully on-policy trajectory distribution" (`slime docs/en/advanced/rollout-scheduling.md:43`).
  - Resumed partial rollouts overflowed the context budget ([slime #2260](https://github.com/THUDM/slime/issues/2260)).
- **Pitfalls found in the Tunix PRs.**
  - #3159 is rejected when `compute_logps_micro_batch_size > 1` without packing, and drops trailing partial micro-batches ([PR #3159](https://github.com/google/tunix/pull/3159)).
  - In #3097, a review bot flagged an unlocked `_pass_rate_buffer`, appended from a background thread and flushed from the main thread ([PR #3097](https://github.com/google/tunix/pull/3097)).

### Inferences
- For a synchronous, colocated learner like the reader's Tunix runs, the staleness pitfalls mostly vanish. What remains: wasted generation rounds, the batch-shape invariants (packing, gradient accumulation), resume determinism, and logging raw and kept reward separately.
- The step-size effect of filtering depends on the loss denominator. With a per-sequence-count denominator, as in Tunix's `sequence-mean-token-scale`, leaving zero-advantage rows in the batch shrinks every update in proportion to the dead fraction. Dropping and refilling restores full-size steps. So DAPO's speedup is partly an implicit learning-rate increase, and that should be controlled in ablations.

### Gaps
- No framework or paper reports a controlled comparison of shrink, mask and refill under identical rollout budgets. AReaL calls this open.
- I found no Countdown-specific report of these pitfalls.

---

## Key Question 3: What do engineering blogs and docs recommend?

### Takeaway
The blogs and docs mostly agree on four practices:
- Drop constant-reward groups, but cap or monitor the cost.
- Keep the batch fixed by refilling.
- Log rewards both before and after filtering.
- Under async, tag every sample with its policy version.

Two production recipes go further and stop resampling prompts that are already mastered: Olmo 3 / open-instruct at 0.875, and INTELLECT-3's easy pool. Length curricula, like DeepScaleR's 8K→16K→24K, are a recipe-level practice, not a framework feature. I found no Interconnects post on this specific topic.

### Cited Findings
- **Thinking Machines / Tinker.** Constant-reward groups give "no gradient signal". `remove_constant_reward_groups` is off by default. Small groups (2-4) give "every problem ... gradient signal even if most rollouts fail"; large groups (8-16) give better estimates at more compute ([Tinker docs](https://tinker-docs.thinkingmachines.ai/tutorials/advanced/rl-hyperparams/)).
- **Hugging Face, "Keep the Tokens Flowing" (2026-03-10).**
  - Taxonomy of staleness strategies: version rejection, depth bounding and IS correction.
  - Tunix is classed as depth-bounded ("bounded queue plus sync per step"), with no partial rollouts.
  - Filtering makes survivors systematically older, so per-sample version tagging "is not optional".
  - The survey does not discuss curricula or prompt selection ([HF blog](https://huggingface.co/blog/async-rl-training-landscape)).
- **Prime Intellect.** INTELLECT-3 uses easy/normal/hard pools by solve rate, stops re-sampling pass-rate-1 prompts in the easy pool, and sets `max_off_policy_steps=8`. It reports instability from trainer-inference mismatch and GSPO collapsing at async-8 ([arXiv 2512.16144](https://arxiv.org/html/2512.16144v1)). The prime-rl docs prefer `constant_trainer_batch_size=True` (`docs/algorithms.md:513-515`).
- **AI2 / Olmo 3.** The scripts use active sampling plus `no_resampling_pass_rate 0.875` (`scripts/train/olmo3/7b_rlzero_math.sh:42-45`). The report has a finding titled "Active sampling stabilizes training" ([arXiv 2512.13961](https://arxiv.org/html/2512.13961)), whose text I could not read. A secondary summary claims active sampling is about 3× more efficient than DAPO oversampling ([summary](https://books-1k9.pages.dev/en/olmo-3/olmorl-grpo)). That figure is unverified.
- **AI21.** "Dynamic data snoozing": skip prompts that were easy recently for N epochs instead of oversampling ([AI21 blog](https://www.ai21.com/blog/dynamic-data-snoozing/)).
- **verl docs.** `docs/algo/dapo.md:69-101` still describes the old `max_num_gen_batches` semantics, so the docs have drifted from V1 code (`trainer_base.py:205-212`). The perf docs describe `use_dynamic_bsz` as token balancing (`docs/perf/perf_tuning.rst:140-155`).
- **NeMo-RL DAPO guide.** It documents `use_dynamic_sampling`, `batch_multiplier`, the max-gen-batches error, and logging both `total_reward` and `filtered_reward` ([guide](https://docs.nvidia.com/nemo/rl/0.7.0/guides/dapo.html)).
- **Anyscale / SkyRL.** I found no Anyscale blog on curricula. SkyRL v0.3.0 notes say fully async drops zero-variance groups and keeps sampling until the mini-batch is full ([release](https://github.com/NovaSky-AI/SkyRL/releases/tag/skyrl-v0.3.0)). The Anyscale docs list DAPO dynamic sampling among SkyRL features ([Anyscale docs](https://docs.anyscale.com/llm/fine-tuning/comparison)).
- **Agentica.** DeepScaleR lengthened context at fixed steps: 8K for steps 0-1040, 16K for 1040-1520, 24K after ([model card](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview)). DeepCoder went 16K→32K at step 180 and used "one-off pipelining" ([Together blog](https://www.together.ai/blog/deepcoder)).
- **AReaL docs.** Typical η is 2-8, and sync is "typically 2x slower" (`docs/en/algorithms/async.md:7-10,52-56`).
- **TorchForge blog.** It argues some off-policyness is needed and supports "any degree of asynchrony"; nothing on filtering ([PyTorch blog](https://pytorch.org/blog/introducing-torchforge/)).
- **Interconnects (Lambert).** Searches found no post on dynamic sampling or curricula. Treat this as a gap, not as an absent opinion.

### Inferences
- The blogs recommend filtering as an efficiency default, not as a quality improvement. That matches LSPO's framing in KQ2.
- For Countdown, the open-instruct and INTELLECT-3 practice of retiring mastered prompts fits well, because new goals are free to generate (`tools/countdown.py:sample_goal`). There is no finite-pool exhaustion cost.

### Gaps
- I could not read the body of Olmo 3 §4.4.3, so the 3× claim is unverified.
- I found no Interconnects or Thinking Machines essay specifically on curricula.
- Several blog items (AI21, GRESO, LSPO, DPPO) came through search excerpts or a subagent's fetch, not my own full read.

---

## Key Question 4: Tunix internals. How GRPO and PPO consume prompts, how vLLM is wired, where hooks fit, and what exists already

### Takeaway
On the reader's path (`GrpoLearner` / `PpoLearner` via `tunix/cli/{grpo,ppo}_main.py`), prompts are a plain batched grain iterator with no sampler hook.

Each mini-batch is pulled synchronously when rollout is colocated. It is repeated G times, generated and scored in `_generate_and_compute_advantage`, then split back into fixed-size micro-batches. Two things depend on exact row counts: packing (`sequences_per_update`) and gradient accumulation.

Two monkey-patch points serve every planned feature, and the reader already patches both:
- `RLLearner._process_accumulated_batches`, for filtering with refill at a fixed shape.
- `RLLearner._compute_rewards`, for pass-rate tracking.

A third point, replacing `train_ds` in `RLLearner.train`, serves the sampler. Nothing like this exists on Tunix main. `DAPOConfig.dynamic_sampling` is a TODO, and the only zero-variance filters are in PR #3097 (dist_rl, open) and draft PR #3159 (agentic learner).

### Cited Findings
Paths are relative to the Tunix repo at f3cc191.

**Data path**
- `grpo_main._run` → `data_lib.post_init_dataset(...)` → `GrpoLearner(...).train(dataset)` (`tunix/cli/grpo_main.py:104-142`; PPO: `tunix/cli/ppo_main.py:59-95`).
- `post_init_dataset` (`tunix/cli/utils/data.py:168-261`) applies a prompt-length filter and slices `dataset[:num_batches*batch_size]`. It calls `len(dataset)`, so `create_dataset` must return a sized `grain.MapDataset`. It then applies `.repeat(num_epochs).to_iter_dataset().batch(batch_size)`. There is no shuffle and no sampler argument.
- `RLLearner.train` (`tunix/rl/rl_learner.py:564-686`) calls `iter(train_ds)` and peeks at the first batch for `full_batch_size`. It re-batches to `iterator_batch_size` (`_create_micro_batch_iterator`, `:522-562`). Batches only need to be dicts of equal-length lists or arrays with a `"prompts"` key; extra keys such as Countdown's `numbers` and `target` flow to the reward function.
- Per mini-batch, `_run_all_micro_batch_steps` submits `_prepare_data` to a 1-worker `ThreadPoolExecutor` (`:167`, `:760-769`) with `proceed_num_steps = iterator_steps_per_mini_batch`.
- `_prepare_data` (`:295-520`):
  - On resume it fast-forwards with `next(iterator)` until `_iter_steps == _last_iter_step` (`:418-428`).
  - It repeats each prompt with `np.repeat(x, sample_repeat)`, where `sample_repeat = _num_generations()`: G for GRPO, hard-coded 1 for PPO (`ppo/ppo_learner.py:466-467`, which the reader patches).
  - It accumulates up to `service_target_batch_size = lcm(rollout_micro, logps_micro)` (`:614-617`) and calls `_process_accumulated_batches`.
- `_process_accumulated_batches` (`:253-293`) merges, calls `_generate_and_compute_advantage(merged, mode)` once, and slices the result back by `micro_batch_sizes`. Its output must have exactly `sum(micro_batch_sizes)` rows.
- `can_enable_async_rollout = not is_colocated(ACTOR, ROLLOUT)` (`:164-166`). The reader's configs colocate, so each next batch is drawn after the previous update. A sampler or tracker sees at most one step of lag.

**Shape invariants**
- With packing on, `rl_utils.pack_sequences(..., sequences_per_update=mini_batch_size * num_generations, ...)` (`rl_learner.py:777-805`; `rl/utils.py:490-600`) raises "pack_sequences reached an update boundary with an empty mini-batch" and similar errors on boundary mismatches.
- Without packing, `gradient_accumulation_steps` counts micro-steps (`rl_learner.py:578-586`; `sft/peft_trainer.py:348-403`). So a filter that changes the row count moves update boundaries.

**GRPO**
- `GRPOLearner._generate_and_compute_advantage` (`tunix/rl/grpo/grpo_learner.py:154-400`):
  1. `rl_engine.generate(prompts, micro_batch_size=rollout_micro*G)`.
  2. Pads completions to `max_tokens_to_generate`.
  3. Computes ref and old logps.
  4. Calls `self._compute_rewards(prompts, completions, mode, **extra_keys)` (`:313-318`).
  5. Calls the registry advantage estimator (`:319-325`).
  6. Logs `rewards/score/{mean,max,min}` (`:327-335`) and returns a `TrainExample`.
- `drgrpo` advantages (`tunix/rl/advantages.py:208-242`) are reward minus the group mean. They already accept a `valid_mask`; groups with fewer than `MIN_VALID_TRAJECTORIES_FOR_ADVANTAGE` valid rows get 0. A constant-reward group therefore has all-zero advantages, which identifies dead groups exactly with binary rewards.

**Loss denominators**
- `sequence-mean-token-scale` divides the summed per-sequence losses by the count of sequences with any completion token (`tunix/rl/common.py:1599-1608`). The packed variant requires an explicit `norm` (`:1692-1704`; the launcher sets `PACK_NORM`).
- So zeroing `completion_mask` on a dead group removes it from both numerator and denominator. Zeroing only `advantages` keeps it in the denominator and dilutes the step.
- The `PpoConfig`/base default `loss_agg_mode` is `sequence-mean-token-mean` (`tunix/rl/algorithm_config.py:307`).

**PPO**
- `PPOLearner._generate_and_compute_advantage` (`tunix/rl/ppo/ppo_learner.py:180-440`):
  - critic `rl_engine.get_values` (`:261`);
  - rewards via `_compute_rewards` when there is no reward model (`:274-290`);
  - KL folded into the reward when `beta ≠ 0` (`:302-312`);
  - GAE through the jitted `compute_gae_advantages` (`tunix/rl/algo_core.py:36-100`), returning advantages and `returns`.
- The training loop calls `update_actor` and then `update_critic` on the same `TrainExample` (`rl_learner.py:845-856`). The critic value loss, `ppo_value_loss_fn` (`algo_core.py:305+`), uses `returns`, `completion_mask` and `clip_range_value`. Any row masking through `completion_mask` therefore also removes rows from critic training.

**RLCluster, rollout config and vLLM**
- `RLCluster = RLEngine` (`tunix/rl/rl_cluster.py:1459`).
- `RLEngine` provides `generate` (`:923`), `get_rollout_config(mode)` (`:1428`, read every step, which is what the reader's `LEN_SCHEDULE` patch relies on), `sync_weights` (`:1364`), `update_actor` / `update_critic` (`:871`/`:916`) and `buffer_metrics` (`:761`).
- vLLM: `tunix/rl/rollout/vllm_rollout.py:VllmRollout` wraps `tunix/generate/vllm_sampler.py:VllmSampler`, which has `update_params` (`:325`), `release_for_training` (`:294`) and `reset_prefix_cache` (`:266`).
- Prompts are left-padded to `rollout_config.max_prompt_length` when set (`tunix/generate/utils.py:2381-2410`). Prompt widths are therefore fixed across generate calls (the reader uses `MAX_PROMPT=768`), so TrainExamples from different calls can be spliced row-wise.

**What exists already**
- `DAPOConfig.dynamic_sampling: bool = True  # TODO(sizhi): Add dynamic sampling.` (`tunix/rl/grpo/dapo_learner.py:66`). `DAPOLearner` implements only overlong reward shaping (`:109-160`).
- Agentic path:
  - `GroupQueueManager(filter_fn, on_group_filtered)` exists (`tunix/rl/agentic/queue_manager/group_queue_manager.py:37-170`), but `RolloutOrchestrator` builds it without a filter (`tunix/rl/agentic/pipeline/rollout_orchestrator.py:253-256`).
  - `AgenticRLConfig` has `off_policy_steps`, `filter_statuses` and `overlong_filter` (`agentic_rl_learner.py:83-101`).
  - `_filter_outdated_offpolicy_examples` exists, but its call is commented out with "TODO(tsbao): Re-enable this once off-policy filtering is needed." (`:921-928,1304`).
- dist_rl: `TrajectoryQueueManager.create(max_staleness, max_version_span, filter_fn, on_group_filtered)` (`tunix/dist_rl/queue_manager/trajectory_queue_manager.py:186-272`). `rl_program` wires only the staleness filter (`tunix/dist_rl/orchestrator/rl_program.py:572-598`). `analyze_trajectories.py` counts `zero_variance_groups` offline (`tunix/dist_rl/examples/common/analyze_trajectories.py:359-448`).
- A grep for curricul / pass_rate / difficulty in `tunix/` finds nothing relevant.

**PRs**

| PR | State | What it does |
|---|---|---|
| [#3016](https://github.com/google/tunix/pull/3016) | Merged 2026-10-31 into branch `atwigg/mlperf`, not main | DAPO dynamic sampling in `critique_stage`: drops 0/G and G/G groups, scales the prompt iterator ×4, advances the dispatch window by the dropped count. Adds `--dynamic_sampling`, `--max_dispatch_ahead_batches`, `--pass_rate_log_path`, `rewards/kept_mean` and filtered-group counts. Also caps the TIS log-ratio at log 5 in `algo_core.py`. |
| [#3097](https://github.com/google/tunix/pull/3097) | Open, targets main | The same work rebased onto `tunix/dist_rl/` |
| [#3159](https://github.com/google/tunix/pull/3159) | Draft, 2026-11-04 | Agentic learner: `group_filters=["zero_variance","drop_failed"]`, `max_in_flight_groups`, `max_consecutive_filtered_groups`, `DynamicSampler` in `tunix/rl/agentic/prompt_feed.py`, opt-in through `_SUPPORTS_GROUP_FILTERS`. Filtered groups are refilled one-for-one via `DispatchWindow.on_group_filtered`. |
| [#3162](https://github.com/google/tunix/pull/3162) | Draft | Submission-order mini-batches |

I found no Tunix issue or PR about curricula or pass-rate samplers ([issue search](https://github.com/google/tunix/issues?q=curriculum+OR+sampler+OR+%22pass+rate%22+OR+difficulty)).

### Inferences
- None of the open or draft Tunix work touches `GrpoLearner` or `PpoLearner`, which the reader uses. Waiting for upstream will not help this code path soon. The reader should patch locally in `tools/tunix_run.py`, as they already do.
- With binary Countdown rewards and Dr. GRPO, a group is dead exactly when all its advantages are zero. The filter therefore needs no reward plumbing; it can read `example.advantages`.
- Multi-host: every JAX process runs the same Python control flow. The filter decision is identical across hosts only if rewards are identical on each host, and the reader's `tunix_multihost_vllm` gathers rollouts across hosts (`tools/tunix_multihost_vllm.py:249-272`). The refill RNG must also be seeded identically; `random.Random(str)` is deterministic, as `tools/countdown.py:189` relies on. If this breaks, hosts would issue different numbers of `generate` calls and deadlock.

### Gaps
- I did not trace whether `pack_sequences` handles rows whose `completion_mask` is entirely zero. The packed loss path counts active segments (`n_act`), but I did not test it. Verify with a unit test before relying on the mask-only variant under `PACK=1`.
- I did not check PR #3097's diff line by line; it is described from the PR pages.

---

## Key Question 5: A concrete Tunix implementation sketch for (a) dropping zero-variance groups with oversampling, (b) a pass-rate tracker with a frontier sampler, and (c) a staged difficulty or length curriculum, plus the risks to the PPO critic

### Takeaway
Everything can live in one new module, `tools/curriculum.py`, installed from `tools/tunix_run.py` behind environment flags. It follows the reader's existing monkey-patch pattern and needs no Tunix fork.
- **(a)** Wrap `RLLearner._process_accumulated_batches`. Oversample once, splice informative groups into dead slots, and keep the row count fixed.
- **(b)** Wrap `RLLearner._compute_rewards` to update a per-goal Beta tracker. Replace `train_ds` in `RLLearner.train` with a sampler that weights goals by P(group is informative).
- **(c)** Reuse the same sampler with stage-specific Countdown generators, and the existing `LEN_SCHEDULE` mechanism keyed to stages.

For PPO, do not drop zero-variance groups: they carry nonzero GAE advantages and clean critic targets. Curricula create value-function shocks at stage changes, which need a critic warm-up.

### Cited Findings (anchors this design relies on)
- Patch points and their invariants are listed in KQ4: `rl_learner.py:253-293`, `:200`, `:564`, `:418-428`; `grpo_learner.py:154-400`; `ppo_learner.py:180-440`; `utils.py:490-600`; `common.py:1599-1608`; `tunix/generate/utils.py:2381-2410`.
- The reader's precedents:
  - `OVERLONG_FILTER` edits advantages in `_generate_and_compute_advantage` (`tools/tunix_run.py:152-174`).
  - `hindsight.process_hindsight` changes `micro_batch_sizes` in `_process_accumulated_batches` (`tools/hindsight.py:259-268`).
  - `LEN_SCHEDULE` sets `get_rollout_config(TRAIN).max_tokens_to_generate` per step (`tools/tunix_run.py:208-234`).
  - The packing constant `PACK_NORM = MAX_TOKENS` (`scripts/tunix/train.sh:106`).
- Countdown knobs: `COUNTDOWN_NUMBERS`, `COUNTDOWN_TARGETS`, `COUNTDOWN_MAX_SOLUTIONS` (`tools/countdown.py:20-42,162-185`). `sample_goal(rng, targets, max_sol)` and `Goal.encode()` give the key `"numbers|target"` (`:50-55,167-190`).
- External design precedents:
  - verl V1 refill credit and surplus discard (`replay_buffer.py:422-511`).
  - Prime-RL `DifficultyPoolSampler.observe` with checkpointed state (`samplers/pool.py:19-107`).
  - open-instruct `no_resampling_pass_rate=0.875` (`data_loader.py:813-814`).
  - Reasoning Gym's advance-at-70%-over-20-steps rule (cited in the census, [arXiv 2505.24760](https://arxiv.org/abs/2505.24760)).
  - DeepScaleR's length stages ([model card](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview)).
  - TRL AsyncGRPO's pass-rate-cap example (`docs/source/async_grpo_trainer.md:177-219`).

### Inferences (the implementation sketch; my design, not tested)

**(a) Drop zero-variance groups with oversampling (GRPO; flag `DS=1`)**
1. **Where.** In `tools/curriculum.py:install_dynamic_sampling()`, wrap `rl_learner.RLLearner._process_accumulated_batches`. Act only when `isinstance(self, GRPOLearner) and mode == TRAIN`.
   - Install it after `hindsight.install()`, or refuse `DS=1` together with `HER=1` at first. HER multiplies row counts and adds relabelled groups whose zero advantages are intended.
2. **Oversample in a single round.** Before calling the original, append `K` extra prompts to `merged`. Draw them from a refill source:
   - (b)'s sampler, or
   - `countdown.sample_goal(random.Random(f"ds-{global_step}-{round}"))` for fresh goals.
   Build the extras exactly as `_prepare_data` does: a dict of lists with `prompts`, `numbers` and `target`, `np.repeat(..., G)`, plus `trajectory_ids` from `self._compute_trajectory_ids(...)`.
   - Choose `K` from a running estimate of the dead fraction p̂ (EMA of the previous steps): `K = ceil(B·p̂/(1-p̂))`, rounded up to a multiple of `rollout_micro_batch_size`. This keeps the `generate` / logps micro-batch shapes on a small set and limits recompiles.
   - With colocated vLLM all `(B+K)·G` sequences are generated concurrently, so one bigger round is cheaper than sequential refill rounds.
3. **Call the original once** on the enlarged batch to get one `TrainExample` with `(B+K)·G` rows.
4. **Classify groups.** `adv = np.asarray(ex.advantages).reshape(-1, G[, T])` and `alive = np.abs(adv).max(axis=1(,2)) > 0`, using the advantage-based test from KQ4.
5. **Select exactly B groups.** Take alive groups first, original prompts first and then extras in index order (deterministic on every host). If fewer than B are alive, fill with dead groups.
   - Optional second round, capped at `DS_MAX_ROUNDS` (default 1). Never loop without a bound: verl's V1 has no cap and NeMo/SkyRL raise.
   - Gather rows with `jax.tree.map(lambda x: x[idx] if getattr(x, 'ndim', 0) >= 1 else x, ex)`, following the `get_batch_slice` pattern in `tunix/rl/utils.py:150-172`.
6. **Mask the dead filler groups.** Set their `completion_mask` rows to 0, not just their advantages. Under `sequence-mean-token-scale` they then leave the denominator and do not dilute the step (`common.py:1599-1608`).
   - Under `PACK=1`, first unit-test that zero-mask rows pack cleanly (gap in KQ4). If they do not, zero only the advantages and accept the dilution.
7. **Return the slices** by the original `micro_batch_sizes`. The row count is unchanged, so packing (`sequences_per_update`), gradient accumulation, LR schedule and step counting are untouched.
8. **Metrics** via `self.rl_engine.buffer_metrics`:
   - `ds/dead_frac_raw` (fraction of all generated groups);
   - `ds/all_correct_frac` and `ds/all_wrong_frac`;
   - `ds/oversample_K`;
   - `ds/filler_dead_groups`;
   - `rewards/kept_mean` (mean over selected rows).
   - Keep Tunix's `rewards/score/mean` as the raw value. Note that it now averages over B+K groups, so it is not comparable to runs without DS.
   - Discarded alive surplus groups are wasted compute; log `ds/discarded_alive`.
9. **Determinism and resume.** Draw extras from a step-seeded RNG, not from the training iterator. The data iterator's fast-forward on resume (`rl_learner.py:418-428`) then stays correct, avoiding the bug noted for Tunix #3159.
10. **Ablation control.** Add a `DS_MASK_ONLY=1` mode that only masks dead groups, without oversampling. It separates the implicit step-size effect from the extra-signal effect (KQ2 inference).

**(b) Per-prompt pass-rate tracker with a frontier sampler (GRPO and PPO; flag `CURRICULUM=frontier`)**
1. **Tracker.** `PassRateTracker` in `tools/curriculum.py`.
   - Keyed by `f"{numbers}|{target}"`. Stores discounted Beta counts `(a, b)`, starting from a prior `(1, 1)` or `(α0, β0)` fitted to the base model's eval accuracy, plus `last_step` and `n_visits`.
   - Update rule: `a ← λ^{Δt}·a + successes`, `b ← λ^{Δt}·b + failures`, with Δt in steps since the last visit and λ ≈ 0.9. The policy drifts, so old counts must decay. Prime-RL overwrites with the latest group mean, and the census's KGPS/Arcus use Kalman trackers.
2. **Update hook.** Wrap `RLLearner._compute_rewards` (`rl_learner.py:200`), which both GRPO (`grpo_learner.py:313`) and PPO (`ppo_learner.py:284`) call.
   - In TRAIN mode, reshape the returned rewards to `[-1, G]`; rows are grouped contiguously by `np.repeat`. Read `numbers` and `target` from kwargs and update per group.
   - This also sees DS extras and HER relabelled goals. Tag the source so relabelled goals do not pollute the tracker; HER adds rows after generation via `_augment`, so update before HER or filter by a flag.
3. **Sampler.** Patch `RLLearner.train(self, train_ds, ...)` to replace `train_ds` with `FrontierBatches(pool, tracker, batch_size, seed)`. Its `__iter__` yields `{"prompts": [...], "numbers": [...], "target": [...]}` of length `batch_size`.
   - This bypasses `post_init_dataset`'s sized `MapDataset`. Keep `num_batches` / `max_steps` for termination.
   - Selection weight for G rollouts with binary reward: `w(p) = 1 − p^G − (1−p)^G`, the probability that a group is informative. Use Thompson sampling, p ~ Beta(a, b), so uncertain goals get explored.
   - Mix in ε ≈ 0.1 fresh or unseen goals, and forbid repeats within the last R steps (snoozing, [AI21](https://www.ai21.com/blog/dynamic-data-snoozing/)).
   - Retire goals once p̂ ≥ 0.875 after at least 2 visits (open-instruct). Retire 0/G-twice goals into a "hard" reservoir sampled at a small weight (Prime-RL's hard pool at weight 0.2).
   - Grow the pool with fresh `sample_goal` draws each step, so Countdown never runs out.
4. **Staleness.** Rollout is colocated, so a batch is drawn after the previous update and tracker lag is at most one step (KQ4). For future non-colocated runs, add the queue depth to Δt.
5. **Pre-rollout selection** cuts the dead fraction and so reduces how much (a) has to oversample. Run (a) and (b) together, with (a) as the safety net.
6. **Checkpoint.** At `save_interval_steps`, process 0 writes `$LOG_ROOT/$RUN_NAME/curriculum.json` with tracker counts, pool, RNG state and step; every host reads it on resume.
   - Because Tunix fast-forwards the iterator by calling `next()` `_last_iter_step` times (`rl_learner.py:418-428`), make `FrontierBatches` return cheap placeholder batches for the first `_last_iter_step` calls after a restore, without consuming RNG.
7. **Evaluation.** Training reward is now near 1 − (dead fraction) by construction and is not a progress signal. Track the fixed held-out sets (`tools/rl_eval.py`). Also log tracker stats: pool size, unseen fraction, mean p̂ of selected goals, predicted vs realized informative fraction, and a histogram of p̂.
8. **PPO variant.** Weight by p̂(1−p̂), the Bernoulli return variance, rather than the G-specific `w`. A learned baseline gives a signal even at p = 0 or 1 when V is wrong (census KQ1 inference). Optionally add |R − V(prompt)| from the critic's first-token value as a cheap "surprise" term. That couples the sampler to critic error; see the risks below.

**(c) Staged difficulty or length curriculum (flag `CURRICULUM=stages`)**
1. **Stages.** Each stage is a tuple of Countdown generator settings: `(numbers=(3,3), targets=(10,100), max_sol=None) → (3,4) → (4,4) → (4,4, max_sol=8) → (5,5)`.
   - Refactor `countdown.sample_goal` to take the number count as an argument, since `number_counts()` currently reads the environment (`tools/countdown.py:34-37`). The target range and `max_sol` are already arguments.
2. **Advance rule.** Advance when the rolling mean train reward on current-stage goals is at least 0.7 over the last 20 steps (Reasoning Gym), or at fixed step counts for reproducibility.
   - Keep 20-30% of each batch from earlier stages to blunt the reward drop and forgetting that Reasoning Gym reports at each step up (census).
   - Within a stage, (b)'s sampler can still choose goals.
3. **Length curriculum.** Drive the existing `LEN_SCHEDULE` patch of `RLEngine.generate` from stage transitions instead of fixed step counts, e.g. caps of 1024 → 2048 → 4096 in DeepScaleR style.
   - Keep `MAX_TOKENS` and `PACK_NORM` at the largest cap (the launcher already does) so the Dr. GRPO loss constant is the same across stages.
   - Expect one recompile per cap. Turn on `OVERLONG_FILTER=1` during short-cap stages so truncations are not punished as failures (`tools/tunix_run.py:152-174`).
4. **Metrics and resume.** Log `curriculum/stage`, per-stage reward, and the old-stage replay share. Persist the stage in `curriculum.json`.

**Risks to the PPO critic.** The design reasoning is my inference, built on the code facts in KQ4.
1. **Filtering removes critic data and real actor signal.** In PPO with gamma = lambda = 1, the advantage at each token is R − V(s_t) (`algo_core.py:36-100`; reader config `gae_lambda: 1.0`). An all-correct group therefore has advantage 1 − V ≠ 0 unless the critic is perfect. Dropping or masking it via `completion_mask` also removes clean value targets, because `update_critic` reuses the same `TrainExample` and mask (`rl_learner.py:845-856`).
   - Do not apply (a) to PPO. If wanted, zero only the actor `advantages` and keep `completion_mask` and `returns` so the critic still trains.
2. **Value shock at stage or length changes.** The critic learned V for stage-k prompts and caps. At a transition, harder prompts get overestimated values, so almost every token gets a negative advantage. The actor is then pushed down broadly until the critic catches up. The PPO value clip (`clip_range_value: 0.2`) slows that catch-up.
   - A longer cap changes the meaning of V(s_t), since success within cap is more likely, so the values become underestimates.
   - Mitigations: a critic-only warm-up of N steps after each transition (skip `update_actor` or set its LR to 0); mixing in old-stage prompts; a temporarily higher critic LR or looser value clip; and logging value explained-variance and mean(R − V) per stage.
3. **Selection feedback loop.** If (b) uses V as a difficulty prior (census item 8), critic errors decide which prompts are seen, and prompts V wrongly calls "mastered" stop being sampled and are never corrected. Keep ε-exploration, and periodically refresh a uniform audit batch scored by the tracker, not by V.
4. **Non-stationary input distribution.** A frontier sampler concentrates training on p ≈ 0.5 prompts, so V regresses toward the middle, which is what lets GRPO and PPO learn there. As the tracker shifts the mix, V lags. Running PPO_GROUP=8 helps because returns per prompt are averaged over 8 samples.
5. **LoRA critic capacity.** With `MODE=lora`, the critic is a LoRA adapter plus a score head. Its capacity to fit the shifting stage distributions is limited. Expect slower recovery after transitions than with a full critic. This is untested.

### Gaps
- None of this has been run.
- The unit tests that matter most before a TPU run: zero-mask rows under `PACK=1`; the recompile count for variable K; multi-host determinism of the DS selection, with identical `generate` call counts on every host; and the resume path through the iterator fast-forward.
- I found no published PPO-with-curriculum study on Countdown that quantifies critic shock. The census notes SEC and AdaRFT report PPO numbers but not this effect.
