# Off-Policy Data Reuse and Experience Replay in RL for LLMs

Verification tags used below. Untagged items were read in the paper's arXiv HTML or the repo file, through a summarizing fetch tool, so numbers that exist only in figures were not seen. **[abstract]** means only the abstract was read. **[snippet]** means only a search-result excerpt was read, so check it before relying on it.

## Does the evidence support the intuition that we should learn from ALL past experience, and that goal conditioning increases reuse further?

### Takeaway
Half right. Strictly on-policy sampling is now demonstrably suboptimal when generation is expensive, but "all experience" is not supported: controlled sweeps show replay value falling and then going negative as data ages, unless the data is used in a different way (as demonstrations, as a prompt source, or under strong variance control). Goal relabeling raises reuse per rollout (more labels per trajectory), not the usable age of a rollout, and in policy-gradient form it adds a second off-policy gap.

### Cited Findings
**Evidence for**
- The strongest multi-seed study (4 to 10 seeds) concludes strictly on-policy sampling is suboptimal when generation is costly, with up to 40% compute savings to a given accuracy (Qwen2.5-7B on MATH) and more stable training — [Arnal et al., 2604.08706](https://arxiv.org/abs/2604.08706).
- At 256 steps of staleness, M2PO roughly matches or beats on-policy GRPO on six models (e.g. Qwen3-Base-4B 51.3% vs 50.7%), and the authors conclude stale data can be as informative as on-policy data, with the bottleneck being how algorithms use it — [Zheng et al., 2510.01161](https://arxiv.org/abs/2510.01161).
- VCPO stayed stable at 128 steps off-policy on Qwen2.5-7B — [Huang et al., 2602.17616](https://arxiv.org/abs/2602.17616).
- Offline reuse can beat online RL on the same data: ReST reached 77.8 average reward with 16M samples reused over four Improve steps, against 71.6 for online RL with 24M samples (IWSLT 2014 translation) — [Gulcehre et al., 2308.08998](https://arxiv.org/abs/2308.08998).

**Evidence against**
- Age sweep at Qwen3-1.7B (avg / pass, GRPO baseline 15.75 / 27.64): age cap 1 gives 16.49 / 29.59, cap 10 gives 16.58 / 32.35, cap 30 gives 16.01 / 27.34, cap 60 gives 15.28 / 26.66. The longest cap falls below no replay — [2606.04560](https://arxiv.org/abs/2606.04560).
- Recency-only replay scored below on-policy GRPO on math (Mean@32 0.3117 vs 0.3356), although it beat on-policy on Agentic Search (0.3548 vs 0.3196) — [Headroom-Drift, 2609.03941](https://arxiv.org/abs/2609.03941).
- Standard prioritized replay without age decay underperformed on-policy on most of eight tasks (NQ Search EM 0.336 vs 0.508, AIME 0.168 vs 0.205) — [FreshPER, 2604.16918](https://arxiv.org/abs/2604.16918).
- Heavier reuse degrades performance eventually: replay at (W,T) = (4,4) in [2604.08706](https://arxiv.org/abs/2604.08706), and a 75% experience ratio falls below the on-policy baseline in [ExGRPO, 2510.02245](https://arxiv.org/abs/2510.02245).
- A 400,000+ GPU-hour study found the off-policy algorithm mainly changes compute efficiency, not asymptotic performance — [ScaleRL, 2510.13786](https://arxiv.org/abs/2510.13786) [abstract]. Arnal et al. report that buffers sometimes raise peak accuracy, so this is not fully settled.

### Inferences
- A better form of the intuition: reuse is valuable, its value decays with policy divergence, and the optimal window is finite and depends on the generation-to-training cost ratio. Theory in Arnal et al. says the same thing, with large μ favoring buffers and small μ favoring on-policy.
- The two camps measure different things. M2PO's 256-step result is staleness with each sample used once. Replay studies reuse samples repeatedly, which also reduces local diversity. A result for one does not carry over to the other.
- Old successes appear to survive longer than old rollouts in general. RLEP uses an age-free pool of verified successes, and AsymRE and positive-bias buffers also favor them. That points to imitation-style use rather than policy-gradient use for very old data, though no study I found tests this head to head.

### Gaps
- No study trains on literally all past rollouts across a full run with fair baselines. The nearest are the largest buffer settings (N = 20736) in Arnal et al., whose numeric results were in figures I could not read.
- Many replay and staleness papers use one seed or give no variance (2606.04560, 2604.16918, 2609.03941 for some runs, 2603.21177, 2607.18722, and RLEP gives no variance). Prompt Replay cites about 2% variance for GRPO variants, which exceeds many reported gains.

## Which methods reuse old rollouts, and how much reuse do current pipelines actually do?

### Takeaway
Default production pipelines use each rollout once, and a sizable 2025 to 2026 replay literature now exists for GRPO. Mainstream async systems tolerate stale data but do not replay it. Published replay methods mostly keep windows of about 3 to 10 steps with reuse factors of about 2 to 6 (FreshPER's long half-life and Arnal et al.'s largest buffers are exceptions). Gains over GRPO are mostly about 0 to 10 points (RePO's +18.4 at 1.5B is the outlier), often on a single seed.

### Cited Findings
**Default reuse in pipelines**
- DeepSeek-R1: each rollout of 8,192 outputs is split into 16 mini-batches and trained for a single inner epoch — [2501.12948](https://arxiv.org/abs/2501.12948).
- INTELLECT-2: 4,096 samples per rollout step, then 8 optimizer steps at batch 512 — [2505.07291](https://arxiv.org/abs/2505.07291). Qwen's stabilization study uses N = 2, 4, 8 mini-batch updates per rollout and notes later mini-batches are staler — [2512.01374](https://arxiv.org/abs/2512.01374).
- Tunix: `GRPOConfig.num_iterations` and `PPOConfig.num_iterations` both default to 1; the PPO docstring calls it optimization epochs per batch of rollouts — [algorithm_config.py](https://github.com/google/tunix/blob/main/tunix/rl/algorithm_config.py). The GRPO learner errors if `num_iterations > 1` without old log-probs — [grpo_learner.py](https://github.com/google/tunix/blob/main/tunix/rl/grpo/grpo_learner.py). The PPO learner generates new completions per call — [ppo_learner.py](https://github.com/google/tunix/blob/main/tunix/rl/ppo/ppo_learner.py).
- Survey of 16 open libraries (March 2026) on staleness handling: version rejection (PipelineRL `max_lag`, NeMo-RL, TorchForge), depth bounding (SkyRL `max_staleness_steps`, Atropos, open-instruct `async_steps` default 1 and 8 in production, Tunix bounded queue, verifiers-rl depth 1), IS correction (verl, SLIME, MILES, OAT, ROLL), hybrid (PRIME-RL, AReaL) — [Hugging Face blog](https://huggingface.co/blog/async-rl-training-landscape).
- Tinker Cookbook `AsyncConfig.max_steps_off_policy` limits how far sampling may run ahead; completed groups are never dropped for staleness, oldest first, with `stable_reinforce` as the default async loss and docs warning `importance_sampling` can be unstable on stale data — [tinker_cookbook/rl/train.py](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/rl/train.py).
- ScaleRL classes Qwen3 and ProRL as PPO-off-policy-k and Magistral as PipelineRL-k, and uses PipelineRL with 8 steps off-policy — [2510.13786](https://arxiv.org/abs/2510.13786).

**Trajectory replay methods with results**

| Method | Reuse design | Correction | Result | Source |
|---|---|---|---|---|
| Arnal et al. | Buffer N up to 20736; replay ratio about 2.2 at (6,2), 5.6 at (5,3), 17.6 at (4,4) | GRPO clip with birth-time log-probs and advantages; not corrected in expectation | Up to 40% compute savings; pass@k improves, entropy preserved | [2604.08706](https://arxiv.org/abs/2604.08706) |
| Rollout-level PER | Age cap 10, r = 0.5, keeps all fresh, priority on abs(advantage) | Clip only, frozen advantages | avg +0.38 / +0.83 / +4.35 at 0.6B / 1.7B / 4B; pass +10.06 at 4B; one seed | [2606.04560](https://arxiv.org/abs/2606.04560) |
| Headroom-Drift | Group replay gated by drift, ages 1 to 7, 44% from 3+ steps back | Drift gate on mean squared log-ratio | Mean@32 0.3533 vs GRPO 0.3356; lead over naive replay on search 0.0029, within noise | [2609.03941](https://arxiv.org/abs/2609.03941) |
| FreshPER | exp(-age/τ), τ = 500, half-life about 347 steps, K = 2 extra updates | IS off by default | +46% NQ Search, +133% VLM FrozenLake, +367% Sokoban; one seed | [2604.16918](https://arxiv.org/abs/2604.16918) |
| BAPO | 3-step high-quality buffer plus re-rolled difficult prompts | Stored ratios, clip, KL | Math 56.01 vs GRPO 51.58 vs DAPO 54.20 at 1.5B; 733k rollouts vs DAPO 1921k; ties DAPO at 7B | [2602.20722](https://arxiv.org/abs/2602.20722) |
| ExGRPO | 50% experience, 1 of 8 replayed per question, lowest-entropy selection | Theory is exact IS; practice is biased shaping w/(w+0.1) | Average +3.5 ID, +7.6 OOD; Qwen2.5-Math-7B 45.3 to 48.3 | [2510.02245](https://arxiv.org/abs/2510.02245) |
| RePO | 8 on-policy plus 8 off-policy | Not read | +18.4 at Qwen2.5-Math-1.5B, +4.1 at Qwen3-1.7B; +15% cost, +48% effective steps | [2506.09340](https://arxiv.org/abs/2506.09340) [abstract] |
| RLEP | 16 fresh + 2 verified successes per question; pool from a prior 400-step run | Standard token ratio only | AIME-2024 38.2 to 39.9, peak by step 135 vs 380; AMC 77.0 to 82.2 | [2507.07451](https://arxiv.org/abs/2507.07451) |
| AR3PO | Reuses past correct responses when all fresh are wrong | Recomputed advantages | Comparable to DAPO with up to 4.2x fewer responses | [2509.25808](https://arxiv.org/abs/2509.25808) [abstract] |
| EFRame | Filter plus replay of rare useful trajectories | Not read | +37.9% relative on Geometry3K | [2506.22200](https://arxiv.org/abs/2506.22200) [abstract] |
| LoRR | Repeated training per batch with periodic resets, for preference optimization | Not read | No numbers in abstract | [2508.06412](https://arxiv.org/abs/2508.06412) [abstract] |

**Reuse that avoids stale trajectories in the update**
- Prompt Replay stores prompts only and regenerates completions on the current policy, so it stays on-policy. About 30% more training steps on Qwen3-8B, but accuracy converges to baseline, and in two runs the baseline ends about 2 points higher — [2603.21177](https://arxiv.org/abs/2603.21177).
- DyJR replaces direct replay gradients with a JS regularizer against recent trajectories, arguing direct replay concentrates the policy; results reported better than RLEP and ExGRPO with no numbers in the abstract — [2603.16157](https://arxiv.org/abs/2603.16157) [abstract]. Fatemi's prioritization is problem-level with no results in the abstract — [2601.02648](https://arxiv.org/abs/2601.02648) [abstract].

**V-trace**
- I found no paper applying V-trace or IMPALA-style correction to LLM RL; search returned only classic sources, where V-trace was the only tested variant that consistently benefited from replay — [IMPALA, 1802.01561](https://arxiv.org/abs/1802.01561) [snippet].

### Inferences
- Separate three notions. Mini-batch splitting (R1, INTELLECT-2) creates staleness with reuse factor 1. Epochs (`num_iterations`, PPO) and buffers create genuine reuse. Prompt reuse creates none. Papers often blur these.
- The window a method keeps seems to depend on the update form. Clipped GRPO on math favors about 10 steps, while FreshPER's half-life of 347 steps is far longer, but with low replay share and agentic tasks. These are not directly comparable and should not be averaged.
- FreshPER's largest relative gains are on metrics where the baseline can be near zero or negative, so the percentages overstate the effect.

### Gaps
- No LLM replay study compares critic-based PPO. 2606.04560 lists this as out of scope. This matters for the reader's Tunix PPO runs.
- I found no native replay buffer in the three Tunix files read. I did not audit the whole repo or the current state of the async path; the Hugging Face table reflects March 2026.
- PipelineRL is listed as no-IS (`max_lag` only) by the Hugging Face survey, while its paper says importance-weighted REINFORCE clamped at 5 — [2509.19128](https://arxiv.org/abs/2509.19128). Not resolved; the repo config was not read.

## How does importance weighting behave for long token sequences?

### Takeaway
Exact sequence-level weights are unusable at LLM lengths, so every practical method is a biased surrogate: token-level ratios that drop the prefix correction, or sequence-level weights that are heavily truncated. Current best practice is control by ESS or log-ratio second moment rather than by faithful correction, and several reuse results work better without any IS.

### Cited Findings
**Product of ratios**
- For 1,000 tokens with per-token ratios in [0.99, 1.01], the product spans about 0.00004 to 22,026 — [Li blog](http://zoeyli.com/blog/Off-Policy-Corrections-LLM-RL/) (worst-case arithmetic, not a measurement).
- Measured case: exact hindsight products on vision-language-action rollouts had median 1.9e-12 with 16.6% underflowing to zero, while the local one-step ratio had median 0.94 — [LfH, 2607.09042](https://arxiv.org/abs/2607.09042).
- Stale rollouts give heavy-tailed weights, and falling ESS precedes KL and gradient spikes and then reward collapse; the distribution broadens with model size — [VCPO, 2602.17616](https://arxiv.org/abs/2602.17616).
- On 0.5B GSM8K at learning rate 1e-7, tails moved only mildly: median per-step max ratio 1.28 at lag 0 to 1.38 at lag 50 to 199, and forward KL 3.15e-4 to 3.56e-4 at lag 8 to 19 — [Stanford CS224R report](https://cs224r.stanford.edu/projects/pdfs/Henry%20Bosch%20Shurui%20Liu%20submission_416282587/cs224r_proposal__1_.pdf) (student work).

**Per-token vs per-sequence**
- The token objective is a first-order approximation to the sequence objective, valid only when training-inference mismatch and staleness are small — [Qwen, 2512.01374](https://arxiv.org/abs/2512.01374).
- Classical trust-region error bounds grow as O(T²), and are vacuous at long horizons; tighter bounds reach O(T^{3/2}) and O(T), all depend on maximum token divergence, which PPO clipping cannot control. TRM masks whole violating sequences — [2512.23075](https://arxiv.org/abs/2512.23075) [abstract].
- Sequence-level GSPO collapsed at high off-policyness: on INTELLECT-3's async-8 testbed against CISPO — [2512.16144](https://arxiv.org/abs/2512.16144), and at lag 8 in [SAT, 2607.18722](https://arxiv.org/abs/2607.18722). One blog calls GSPO's geometric mean a heuristic of unclear bias — [Li blog](http://zoeyli.com/blog/Off-Policy-Corrections-LLM-RL/).
- verl exposes both: token thresholds typically 1.5 to 5, sequence 2 to 10, default 2.0, with health warnings at ESS below 0.3 and `chi2_token` above 1 — [verl docs](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html).

**Truncation and masking in use**
- VCPO uses sequence TIS with c = 8. Sequence TIS alone still collapsed at k = 10 on MATH and k = 12 on GSM8K — [2602.17616](https://arxiv.org/abs/2602.17616).
- INTELLECT-3 masks tokens outside [0.5, 5] and rollouts with any ratio below 1e-5 — [2512.16144](https://arxiv.org/abs/2512.16144). AReaL's decoupled loss caps IS at 5.0 — [Hugging Face blog](https://huggingface.co/blog/async-rl-training-landscape).
- PipelineRL's original post-exponential clamp can overflow, causing NaNs and bad weight broadcasts; clamp the log-ratio before exponentiating — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Henry%20Bosch%20Shurui%20Liu%20submission_416282587/cs224r_proposal__1_.pdf).

**Trust region and variance control**
- At s = 256, GRPO clips 1.22% of tokens vs 0.05% at s = 0 (Qwen2.5-32B). Removing the clip first outperforms clipping and sometimes matches on-policy, then collapses. M2PO masks the largest log-ratio contributions until the batch second moment is under 0.04 — [2510.01161](https://arxiv.org/abs/2510.01161).
- VCPO scales the step by the square root of the off/on ESS ratio and uses a critic-free off-policy optimal baseline, at about 19% step-time cost. KL-in-reward and lower learning rates did not fix collapse or cost accuracy, and M2PO was unstable on GSM8K at k = 10 and 12 — [2602.17616](https://arxiv.org/abs/2602.17616).
- SIS applies token-level rejection, keeping accepted tokens at weight 1: Qwen3-8B GRPO 49.05 to 52.59, Qwen3-30B 51.29 to 57.66. The same table shows no-IS 47.26 and no-clip 48.13 vs GRPO 49.05 — [2607.04728](https://arxiv.org/abs/2607.04728).
- SAT shrinks the clip interval on high-mismatch tokens; at lag 1 / lag 8 on AIME24, 35.83 / 34.79 vs GRPO 31.25 / 30.17, one seed — [2607.18722](https://arxiv.org/abs/2607.18722).
- Missing training-side old logits merge the mismatch and staleness terms of the ratio, which makes clip and mask thresholds interact badly — [2605.12070](https://arxiv.org/abs/2605.12070) [abstract].
- MPO family: ReST tested BVMPO, with a learned value function and KL regularization. BC gave the best reward model scores, while BVMPO had high human preference scores — [2308.08998](https://arxiv.org/abs/2308.08998). V-MPO itself needs a learned state-value function and no IS — [1909.12238](https://arxiv.org/abs/1909.12238) [abstract].

**Reuse without IS**
- Arnal et al.'s AsymRE omits IS and reports substantial gains over the basic buffer, needing larger-scale validation — [2604.08706](https://arxiv.org/abs/2604.08706). FreshPER disables IS by default — [2604.16918](https://arxiv.org/abs/2604.16918). ExGRPO reports removing its correction hurts, but less than other ablations — [2510.02245](https://arxiv.org/abs/2510.02245).

### Inferences
- The IS question for LLMs is not which correction is unbiased; none usable is. The real choice is which bias to accept, with ESS, chi-squared, or mean squared log-ratio as the safety signal.
- Short-horizon tasks are materially safer. Log-ratio deviation grows with length (2607.04728), so short-output tasks such as Countdown can tolerate more staleness than 32k-token math. VCPO's Countdown result at k = 10 (below) is consistent but does not isolate length.

### Gaps
- No measurement found of ESS against rollout age or token length across models. FreshPER derives ESS decay as a bound and assumes KL grows linearly with age without measuring it; SIS plots D with no values in the text.
- TRPO proper does not appear to have been run on LLMs in anything I found. TRM is the nearest.

## What is the observed staleness tolerance?

### Takeaway
With plain clipped GRPO, about 2 to 8 policy versions is the commonly used and measured safe range, with collapse reported from about 8 to 12 on medium settings. Variance-control methods extend it to 128 to 256 at mostly equal accuracy. Version counts are a weak proxy: tolerance depends on learning rate, model size, and task.

### Cited Findings
- AReaL (accuracy AIME24, oracle 42.0; without / with decoupling): η = 1: 41.8 / 42.1; 2: 40.0 / 41.8; 4: 23.3 / 42.2; 8: 35.7 / 41.0; 16: 35.8 / 38.7; ∞: 34.0 / 36.9. Default η = 8 for math, 4 for coding — [2505.24298](https://arxiv.org/abs/2505.24298). The η = 4 dip is non-monotonic across all four benchmarks, so it may be a noisy run.
- INTELLECT-2: at 1.5B, up to 4 steps of delay matched synchronous reward. The 32B run used 2 steps and did not evaluate further — [2505.07291](https://arxiv.org/abs/2505.07291).
- INTELLECT-3: `max_off_policy_steps` = 8, with rollouts beyond it discarded. Step time about 1,500 s with in-flight updates and over 2x without — [2512.16144](https://arxiv.org/abs/2512.16144). prime-rl defaults to 8, and Prime Intellect's glossary recommends about 4 to 8 — [Prime Intellect glossary](https://primeintellect.ai/rl-glossary/async-rl).
- ScaleRL's sweep found k = 8 optimal for PipelineRL, with PPO-off-policy and PipelineRL reaching similar asymptotes — [2510.13786](https://arxiv.org/abs/2510.13786).
- M2PO: GRPO s = 0 to s = 256: Qwen3-Base-4B 50.7 to 40.1, Qwen2.5-Math-7B 49.3 to 45.7, Qwen2.5-32B 51.6 to 47.0. M2PO at s = 256: 51.3, 48.8, 52.6 — [2510.01161](https://arxiv.org/abs/2510.01161).
- VCPO on accuracy and GPU hours: Countdown sync 38.4% at 143.2 h vs k = 10 41.9% at 89.6 h; MATH-500 72.0% at 134.4 h vs k = 10 71.6% at 92.8 h; AIME 2025 26.7% at 420.2 h vs k = 2 27.8% at 168.9 h — [2602.17616](https://arxiv.org/abs/2602.17616).
- SAT: GRPO and GSPO collapsed at lag 8 on Qwen3-30B-A3B, where sampled mismatch spikes exceed 0.03 — [2607.18722](https://arxiv.org/abs/2607.18722).
- SIS: accuracy falls for all methods as mini-batch updates per rollout go through N = 4, 8, 16, with SIS above baselines at each level — [2607.04728](https://arxiv.org/abs/2607.04728) (figure only).
- PipelineRL: ESS similar to conventional G = 8, some tokens lag more than 50k samples, conventional G = 64 diverges, and about 2x faster learning than G = 32 on 128 H100s — [2509.19128](https://arxiv.org/abs/2509.19128).
- Small-scale: `max_lag` 1, 8, 64, 256 on 0.5B GSM8K showed final success 0.475 to 0.486, no collapse, with authors warning this does not extrapolate — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Henry%20Bosch%20Shurui%20Liu%20submission_416282587/cs224r_proposal__1_.pdf).

**Actual lag and its control**
- Measured mean staleness on Qwen3-8B GRPO was about 1.35 to 3.6 versions across queue settings, predicted within fractions of a step. Doubling batch size halves pre-queue staleness; q = 1 vs q = 2 cuts total staleness by 35% with nearly identical step time. Authors note relation to reward is task-dependent and not established — [Applied Compute, 2026-07-03](https://www.appliedcompute.com/research/staleness-in-fully-async-rl).
- PACE splits generation from waiting staleness. It reports +18.7% six-benchmark accuracy over unfiltered async at equal wall-clock and matches sync with 47.1% less GPU time — [2609.36830](https://deeplearn.org/arxiv/833976/where-does-staleness-accumulate) [abstract via aggregator].
- Age does not determine compatibility: the drift gate rejects some of the youngest groups — [2609.03941](https://arxiv.org/abs/2609.03941). Tight lag bounds drop the hardest long rollouts — [Prime Intellect glossary](https://primeintellect.ai/rl-glossary/async-rl).

### Inferences
- Report tolerance in divergence units, not versions. The student study's near-zero degradation at lag 256 used learning rate 1e-7, and Arnal et al. use similar small rates (about 7e-8 to 3e-7), while Prompt Replay uses 1e-6. A version means very different policy movement in each.
- PipelineRL's 50k-sample lag is about 12 to 49 versions if batch size is 1024 to 4096 (my arithmetic; the paper does not specify which batch).
- Sync-vs-async comparisons at equal steps can show async winning (VCPO Countdown), plausibly from stabilization or noise. One seed is not enough to claim staleness helps.

### Gaps
- No controlled curve of degradation vs staleness across lengths, learning rates, and models using one method. VCPO per-staleness baselines are in figures only.
- Lab reports are only partly covered: Kimi and MiniMax technical reports were not read, and the portion of DeepSeek-R1 read gave no staleness measurement. Absence here is not evidence that these labs have no such data.

## What share of compute goes to generation vs training, and how does that change the economics of reuse?

### Takeaway
Generation typically takes about 70 to 80% of GPUs or more, which is the main economic argument for reuse: Arnal et al. give a cost ratio μ of 4 to 10. But compute savings are smaller than the per-update price cut, because replayed samples are worth less than fresh ones, and the case weakens if generation is not the bottleneck.

### Cited Findings
- Inference may exceed 80% of post-training GPU hours; μ (one rollout vs one forward-backward) is about 4 to 10, with medians 5.28 at Qwen2.5-7B and 6.84 at Qwen3-0.6B — [2604.08706](https://arxiv.org/abs/2604.08706).
- Cost per update drops to γ = (1+W/T)/(1+μ): 1.29 at (7,1), 0.65 at (6,2), 0.43 at (5,3), 0.32 at (4,4), 0.18 at (1,7) for Qwen2.5-7B. The theoretical optimum W/T about 5 is not best on small GPU counts, where ratios closer to 1 work better — [2604.08706](https://arxiv.org/abs/2604.08706).
- Device splits: INTELLECT-3 16 trainer and 44 inference nodes, stated to give best throughput — [2512.16144](https://arxiv.org/abs/2512.16144). AReaL about 75% inference, 25% training — [2505.24298](https://arxiv.org/abs/2505.24298). INTELLECT-2 about 1:4 training to inference — [2505.07291](https://arxiv.org/abs/2505.07291). Counterexample: PipelineRL uses 48 generation and 80 training GPUs — [2509.19128](https://arxiv.org/abs/2509.19128).
- One-GPU estimates for a 512-rollout step: 7B about 3 min at 2K tokens, 45 min at 32K; 32B about 14 min at 2K, 3.7 h at 32K — [Hugging Face blog](https://huggingface.co/blog/async-rl-training-landscape) (estimates, not measurements).
- Qwen's 30B MoE runs cost 5 to 6 GPU-hours per gradient step — [2512.01374](https://arxiv.org/abs/2512.01374).
- Reuse overheads: RLEP under 5 s per step — [2507.07451](https://arxiv.org/abs/2507.07451). RePO +15% — [2506.09340](https://arxiv.org/abs/2506.09340). SPEAR 10 to 25% theoretical and +5% or +26% training time on Qwen2.5 and Qwen3 — [2509.22601](https://arxiv.org/abs/2509.22601). BAPO 1d22h vs GRPO 1d16h on math — [2602.20722](https://arxiv.org/abs/2602.20722).
- Prompt Replay's savings disappeared on Polaris once doubled rollout GPUs removed the rollout bottleneck — [2603.21177](https://arxiv.org/abs/2603.21177).
- RLEP requires a prior 400-step run to build its pool — [2507.07451](https://arxiv.org/abs/2507.07451).

### Inferences
- Back-of-envelope from Arnal et al.: at (5,3), cost per update is 0.43 of baseline, yet headline savings are 40%, which implies about 1.4x as many updates to reach the same accuracy (0.60/0.43). A replay-heavy update was worth about 70% of a fresh one in that setup. The paper does not state this and it assumes the headline uses the same configuration.
- Length should not change μ much, as both generation and backward scale with tokens. Arnal et al.'s μ is actually higher at the 0.6B model than at 7B. Do not assume short tasks or small models shrink μ; measure it.
- Reuse savings compete with async, which also recovers idle GPU time. Arnal et al. report wall-time gains from fewer stalls, and PipelineRL gets 2x without buffers. Savings may not add up.

### Gaps
- No lab tech report gives a measured generation vs training GPU-hour share at frontier scale. INTELLECT-3 explicitly gives only node ratios and step times. INTELLECT-2's extraction also listed a training-to-inference FLOPs ratio of about 4.5x, whose direction looks inconsistent with its 1:4 ratio; not resolved.
- The Hugging Face claim that GPUs sit idle 60% of the time appears only in its TL;DR, without a measurement.

## Which methods allow reuse without a critic?

### Takeaway
Many do, and critic-free is the norm in LLM RL, using group means as baselines or filtering on reward. Filtering works as a baseline but tends to fall short of GRPO, and naive self-imitation collapses entropy and can fail to improve the policy. Classic AWR and SIL need a value function; I found no direct AWR, RWR, or MARWIL evaluation on verifiable-reward LLM RL.

### Cited Findings
**Self-imitation and elite filtering**
- Classic SIL is an off-policy actor-critic, so it requires a critic — [1806.05635](https://arxiv.org/abs/1806.05635) [abstract].
- SPEAR swaps this for group-based advantages: keeps positive-advantage trajectories, recalibrates by the median of recent group baselines, and ramps replay weight on a curriculum. Plain SIL pushed entropy to near zero and stagnated on AIME 2025. Results: up to +16.1% ALFWorld and +20.7% WebShop over GRPO; destabilized AIME24 at Qwen2.5-32B when it reinforced many-tool-call trajectories — [2509.22601](https://arxiv.org/abs/2509.22601).
- RAFT (positive-only, rejection-sampling): Qwen2.5-Math-7B average 52.3 vs PPO 52.5, GRPO 56.3, Reinforce-Rej 56.4; Llama-3.2-3B 25.9, 26.9, 28.4, 28.5. GRPO's edge is attributed largely to discarding all-wrong prompts — [2504.11343](https://arxiv.org/abs/2504.11343).
- ExGRPO warns of a snowball effect, with lucky hits from wrong reasoning contaminating the buffer — [2510.02245](https://arxiv.org/abs/2510.02245). RLEP found adding failed trajectories gave no measurable gain — [2507.07451](https://arxiv.org/abs/2507.07451).
- Positive-bias buffers keep older correct rollouts alongside fresh ones. AsymRE uses a shifted group-mean baseline without IS. Both improved on the basic buffer — [2604.08706](https://arxiv.org/abs/2604.08706).
- ExGRPO's selection matters: random selection gives marginal gains and highest-entropy selection hurts — [2510.02245](https://arxiv.org/abs/2510.02245).

**Supervised learning from past rollouts**
- ReST ("Reinforced Self-Training", name verified, DeepMind): Grow generates samples, Improve filters on reward with rising thresholds and fine-tunes, so the cost of one generation is amortized over several Improve steps. BC beat other losses on reward model scores; percentile gains flatten beyond the 90th percentile; online RL showed BLEU falling, suggesting reward hacking — [2308.08998](https://arxiv.org/abs/2308.08998).
- Llama 2 used rejection sampling fine-tuning and distilled from large to small models — [2307.09288](https://arxiv.org/abs/2307.09288) [snippet]. BOND applies iterated best-of-N distillation — [2407.14622](https://arxiv.org/abs/2407.14622) [snippet].
- Step Rejection FT masks only bad steps instead of whole failures, using a critic LLM: SWE-bench Verified +3.7% vs RFT's +2.4%, final 32.2% — [2605.10674](https://arxiv.org/abs/2605.10674) [abstract].

**Weighted regression**
- RWR weights by return, and AWR by advantage from a learned value function, incorporating off-policy data — [AWR, 1910.00177](https://arxiv.org/abs/1910.00177) [snippet].
- MARWIL has a policy improvement bound under mild conditions and does not need the behavior policy — [Wang et al., NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/4aec1b3435c52abbdf8334ea0e7141e0-Abstract.html) [snippet].
- Closest LLM analogues: DAR, using advantage from reward minus a Monte Carlo baseline — [2504.14177](https://arxiv.org/abs/2504.14177) [snippet]. QRPO, offline with precomputed completions and quantile rewards, reported best at 8B against DPO, REBEL, and SimPO on chat and coding — [2507.08068](https://arxiv.org/abs/2507.08068) [snippet].

**Theory warnings**
- Outcome-conditioned imitation does not necessarily improve the policy; a small change restores a guarantee under assumptions — [Eysenbach et al., 2206.03378](https://arxiv.org/abs/2206.03378) [abstract].

### Inferences
- Binary reward makes the group mean a nearly free critic for on-policy rollouts. For a replayed rollout the same mean is stale, which is why methods freeze it (2606.04560), recompute it (AR3PO), or recalibrate it (SPEAR). This choice is under-studied.
- ReST and RFT sidestep the staleness and IS problems entirely, since their loss does not reference a behavior probability, at the cost of no explicit use of negatives and possible entropy collapse. For long-lived buffers this is the most credible form of "learn from everything good."

### Gaps
- No head-to-head of AWR, RWR, MARWIL against GRPO on verifiable rewards found. The primary IDA source and Deep Cogito's IDA claim were not verified; a search returned only a bibliographic mention and a derivative pipeline (SAGE-32B, [2601.04237](https://arxiv.org/abs/2601.04237) [snippet]).
- SIL's lower-bound claim was not in the abstract and so is unconfirmed here.

## How does hindsight or goal relabeling increase reuse, and when is it valid without correction?

### Takeaway
Relabeling is theoretically off-policy with respect to the goal, even with the current parameters. It is valid without correction for Q-learning in deterministic environments and in the supervised GCSL family with caveats, but not for policy gradients. There the exact correction is a product of ratios that vanishes in practice, so the working LLM-scale methods use biased local ratios or supervised losses. Evidence for sample-efficiency gains is real (2x to 5x) but comes from agents and robotics, and I found no relabeling study on verifiable-reward reasoning.

### Cited Findings
**Theory**
- HER works with an arbitrary off-policy algorithm — [1707.01495](https://arxiv.org/abs/1707.01495) [abstract].
- Hindsight Policy Gradients: the gradient is expressible using trajectories for original goal g' via a product of p(a_k | s_k, g, θ) / p(a_k | s_k, g', θ) up to the previous action, assuming r(s, g) is known for all goal and state pairs. The per-decision estimator is unbiased but was unstable in preliminary experiments, likely from variance. The weighted version is consistent, not unbiased, and the experimental HPG subsamples active goals and is generally inconsistent. The main drawback named is computation scaling with active goals, and strong optimal substructure can keep ratios from vanishing. Results cover sparse-reward environments such as bit flipping, four rooms, Ms. Pac-man, and FetchPush, and dense rewards are untested — [Rauber et al., 1711.06006](https://arxiv.org/abs/1711.06006).
- HER is biased in general and can converge to low-return policies by overestimating chancy outcomes, with bias attributed to HPG as well; in a deterministic multi-goal environment where all targets are reachable from any start, HER is an unbiased Q-learning method — [2106.08863](https://arxiv.org/abs/2106.08863) [snippet]. USHER corrects with importance sampling, matching HER in deterministic settings — [2207.01115](https://arxiv.org/abs/2207.01115) [snippet].
- GCSL trains supervised on relabeled trajectories with no value function and no expert demos, optimizing a bound on the RL objective — [1912.06088](https://arxiv.org/abs/1912.06088) [abstract]. Contrast with [2206.03378](https://arxiv.org/abs/2206.03378) above.
- HTRPO extends TRPO with hindsight and a quadratic KL approximation to reduce variance, reported above TRPO and HPG — [1907.12439](https://arxiv.org/abs/1907.12439) [abstract].

**LLM and language-conditioned evidence**
- LfH with GRPO on vision-language-action models: relabeled rollouts are stated to be off-policy, exact HPG rejected due to vanishing products, and a one-step ratio used, stated to be biased with low variance. Unclipped full HPG and a self-normalized variant underperformed GRPO. Matches GRPO with about 5x fewer rollouts on LIBERO-PRO; on a real Franka 56% vs 22% at 160 rollouts. Group members share one hindsight instruction so advantages stay comparable, and permuting hindsight instructions across groups took one task from 94% to 0% — [2607.09042](https://arxiv.org/abs/2607.09042).
- Off-Context GRPO corrects guided rollouts back to the unguided prompt with the ratio π(y_t | x) / π_old(y_t | g(x)), described as HER's mirror image. Uncorrected guided training collapses. Variance scales with guidance prefix length rather than full rollout. Qwen2.5-7B Pass@1 31.7 vs GRPO 27.8 — [2607.19313](https://arxiv.org/abs/2607.19313).
- HSL relabels with an LLM and does supervised training, with no importance weights, using irrelevant-action masking and reweighting. ALFWorld unseen 78.36 to 97.76 for SFT; WebShop 63.81 to 66.97; relabel accuracy 180 of 200. Relabeling only failures is consistently worse — [2607.04235](https://arxiv.org/abs/2607.04235).
- AgentHER: +7.6 to 11.4% over success-only SFT, 2x sample efficiency, label noise 5.9% to 2.9% — [2603.21357](https://arxiv.org/abs/2603.21357) [abstract].
- HIR: alternate sampling with relabeling and supervised learning, reported comparable to or above SFT on 12 BigBench tasks, with no RL pipeline — [2302.05206](https://arxiv.org/abs/2302.05206) [snippet].

### Inferences
- Hindsight policy gradients at fixed θ are off-policy in the goal argument only. Using a stale rollout adds off-policy-ness in θ, and the two ratios multiply. Replay and relabeling therefore compound variance when used together in PG form.
- Reuse gain comes from labels per rollout, not longer usable age. Nothing reviewed shows relabeling lengthens the staleness window.
- The reader's Countdown setup meets some favorable conditions: r(s, g) is cheap and verifiable (Rauber's assumption), token-append transitions are deterministic so HER's stochastic bias does not bite (though not every target is reachable from any prefix, so the 2106.08863 condition is only partly met), and the goal space is enumerable.
- Key risk specific to LLMs: reasoning text usually names the target, so tokens tied to the original goal should have very low probability under g'. LfH's local median ratio of 0.94 comes from robot actions sharing skills across instructions and may well not transfer. Cheap test: rescore relabeled rollouts under g' and report per-token and cumulative log-ratio distributions before choosing a correction.
- With no ratio or clip, relabeled GRPO is effectively advantage-weighted goal-conditioned imitation, not a policy gradient. That is not necessarily bad (GCSL, HSL) but should be analyzed under the [2206.03378](https://arxiv.org/abs/2206.03378) caveat.
- Group structure is a design constraint: advantages need a shared relabeled goal, per LfH. If each rollout hits a different number, a shared g' group may hold one success and many failures.

### Gaps
- I found no paper on hindsight relabeling with GRPO or PPO for verifiable-reward reasoning such as math or Countdown. LfH (robots), OC-GRPO (hints, not relabeling), and HSL or AgentHER (supervised agents) are nearest, so this looks like open ground, subject to search limits.
- 2106.08863's claim that Rauber's estimators share HER's bias was read in a snippet only. It sits in some tension with Rauber's unbiasedness theorem for the unweighted estimator, and could refer to the variants used in practice. Not resolved.

## What do off-policy policy gradient theory and practice imply here?

### Takeaway
The deadly triad mostly does not apply to critic-free GRPO, which has no bootstrapping. The operative problems are distribution mismatch over token prefixes and exploding ratios. Standard remedies that use stationary distributions offer little, since prefix trees make those ratios equal to the path product. Practice has converged on small windows and divergence gates, which theory explains as bias growing with drift.

### Cited Findings
- The deadly triad is function approximation, bootstrapping, and off-policy learning; divergence is possible with all three, yet several algorithms combine them successfully — [van Hasselt et al., 1812.02648](https://arxiv.org/abs/1812.02648) [abstract].
- Earlier off-policy policy gradients such as OffPAC and DPG can converge to the wrong solution; emphatic weightings give a true off-policy gradient theorem — [Imani et al., 1811.09013](https://arxiv.org/abs/1811.09013) [abstract].
- Trajectory IS variance blows up over long horizons, and estimating stationary-distribution ratios avoids it in the infinite-horizon setting — [Liu et al., 1810.12429](https://arxiv.org/abs/1810.12429) [abstract].
- Token-level LLM surrogates are first-order approximations neglecting higher-order terms — [2512.01374](https://arxiv.org/abs/2512.01374). LfH's local ratio explicitly ignores how the change affects earlier steps — [2607.09042](https://arxiv.org/abs/2607.09042).
- Arnal et al. model bias as κ times parameter distance and variance as growing with staleness, with variance term V = σ̄²(N/R)(1/B + 1/N + ρ/R) and a closed-form optimal staleness horizon and replay ratio. Their constants are not measured directly — [2604.08706](https://arxiv.org/abs/2604.08706).
- Tunix PPO is actor-critic with `gamma` and `gae_lambda` — [ppo_learner.py](https://github.com/google/tunix/blob/main/tunix/rl/ppo/ppo_learner.py).

### Inferences
- Critic-free GRPO lacks bootstrapping, so one leg of the triad is absent. The reader's Tunix PPO with GAE (λ < 1) does bootstrap, so replay there is exposed to the triad in a way GRPO replay results do not cover. This asymmetry is a reason not to transfer GRPO replay results to PPO.
- An LLM rollout is a path in a prefix tree where each prefix has a unique path. The stationary ratio of a prefix then equals the product of per-token ratios along it, so marginalized IS gives no variance relief, and emphatic-style corrections reduce to a similar product. This is my derivation, not from a cited source.
- Hence token-level clipping drops the prefix distribution correction: it trains on prefixes the current policy may no longer visit. That is the LLM form of distribution mismatch. It stays small only while the policy has moved little, matching observed window limits. Group-level or sequence-level gates (TRM, Headroom-Drift's Drift, M2PO) are practical responses.
- Practical checklist for the reader, in priority order: log ESS, mean squared log-ratio, and clip fraction by age; start with `num_iterations` = 1 plus a fresh-anchored buffer capped near 10 steps with r about 0.5 (2606.04560); gate by drift rather than age; clamp log-ratios before exponentiating; run at least 4 seeds. These are suggestions drawn from cited results, not a tested recipe for Tunix.

### Gaps
- No paper validates κ, σ, ρ for the Arnal model empirically, or tests emphatic or Retrace-type corrections for LLMs.
- Evidence on whether off-policy data regularizes against overfitting is only a hypothesis in Arnal et al.
