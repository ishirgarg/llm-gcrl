# Curricula over response length, context length, thinking budget and turn budget in RL post-training of LLMs (through 7 November 2026)

## Scope, read depth, and coverage limits

### Takeaway
I found about 120 relevant methods, recipes and analyses. Almost none of them were in the earlier census: only FastCuRL, SPELL and GoLongRL were, and they appear below as "(in census)" one-liners. Nearly every number is the authors' own, from a single run, without seeds. The few head-to-head tests of short-then-long against always-long disagree, and the disagreement tracks the starting model's natural response length.

### Cited Findings
**Scope**
- In scope: anything that schedules, conditions on, or adapts one of these during RL:
  - the maximum generation length
  - the input context length
  - a thinking budget or budget token in the prompt
  - the strength of a length penalty
  - the turn, tool-call or horizon budget of an agent
- Also in scope: the truncation mechanics that make those schedules work or fail.
- Out of scope: agentic task curricula, which belong to another researcher. I cover only the horizon and length part of agent papers.
- The earlier census ([goal_selection_curricula_census.md](../../../goal-conditioned-rl-survey-18547f/research_notes/Goal%20conditioned%20RL%20for%20LLMs%20expanded/goal_selection_curricula_census.md)) has only one length curriculum, FastCuRL. Its Key Questions 1 and 7 contain no length material. It does record Countdown token caps in Key Question 6: budgets of 1024 for n of 3 or 4, 2048 for n=5 and 4096 for n=6 in [Skill composition, 2512.01775](https://arxiv.org/abs/2512.01775), and a 192-token cap that worked in [ClosedLoopGaussian, 2610.39056](https://arxiv.org/abs/2610.39056). I do not repeat those here.

**Read-depth tags**
- **[Raw]**: I grepped and read the relevant passages of the paper's own extracted PDF text with pdftotext. This applies to DeepSeek-R1 v2, MAI-Thinking-1 and Nemotron 3 Ultra.
- **[Sec]**: sections of the arXiv HTML, read through the fetch tool's summarizer, either by me or by one of three helper agents I ran in parallel. Figure-only numbers are not captured. A helper read most of the [Sec] papers in the turn-budget, budget-conditioned and truncation groups, and I spot-checked several (e3, Elastic Horizon, BudgetMix, the open-instruct PR).
- **[Abs]**: arXiv abstract page only.
- **[Blog]**: a blog post, model card, or GitHub README or PR.
- **[2nd]**: secondary. A search-engine summary or third-party write-up only. These are the weakest numbers.

**Coverage limits**
- The arXiv export API returned HTTP 429 on every attempt (three tries with 30 s and 60 s backoff), so I stopped the job. There was no API sweep. Discovery used about 15 web searches by me and about 80 by each helper, plus citation leads.
- I did not use Semantic Scholar.
- The DeepScaleR Notion post rendered as an empty page. Its schedule is taken from the [Hugging Face card](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview) and [GitHub README](https://github.com/agentica-project/rllm/tree/deepscaler).
- The newest items are BudgetMix ([2611.06483](https://arxiv.org/abs/2611.06483), 4 November 2026) and the open-instruct PR ([#2125](https://github.com/allenai/open-instruct/pull/2125), merged 30 October 2026). Work from the last week is likely missed.

### Inferences
- Recall is good for named recipes, budget-conditioned methods and agent horizon schedules. It is weaker for 2026 compression-reward preprints, which number in the dozens. I list them at abstract level without trying to be complete.

### Gaps
- No full-text search over arXiv. Papers that schedule max length only in an appendix hyperparameter table, as DeepSeek-R1 does, are surely missed.

## Census table

### Takeaway
I group methods by what they schedule:
- **A.** Staged maximum response length in recipes. Mostly short to long.
- **B.** Budget-shrinking and budget-conditioned training. Mostly long to short, or a sampled budget.
- **C.** Adaptive length-penalty strength.
- **D.** Truncation mechanics and analyses.
- **E.** Input context length.
- **F.** Turn and horizon budgets.

Abbreviations:
- "n.r." means not reported, or not found at my read depth.
- "Repl." means independent reuse or replication found.
- "Fit" is a short note for the reader's setup: Tunix GRPO or PPO with vLLM, Countdown, and Qwen3-0.6B with hybrid thinking and a token cap.

### Cited Findings
**A. Staged maximum-length schedules in training recipes**

| Method | What is scheduled | Schedule and signal | Base → headline | Seeds | Reported pitfall | Repl. | Fit | Read |
|---|---|---|---|---|---|---|---|---|
| [DeepScaleR](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview) | Max response length | 8K → 16K at step 1040 → 24K at step 1520. Fixed steps, "as the model improves" | R1-Distill-Qwen-1.5B: AIME24 28.8 → 43.1; per-stage 22.9→33 (8K), 33→43 (16K) | n.r. | Card is internally inconsistent: 24K stage listed as "38%→43%". About 42% clipped in the 8K stage per FastCuRL | Reused by FastCuRL, DeepCoder, TACLer | Cheap. The 8K stage ran on 8 GPUs vs 32 later. Directly mimicable with `LEN_SCHEDULE` | Blog |
| FastCuRL, 2503.17287 (in census) | Adds fields | Stages 8K/16K/24K/16K/16K, paired with prompt-length data split ([2503.17287](https://arxiv.org/abs/2503.17287)) | Matches DeepScaleR's 43.1 in about 860 vs 1,750 steps | n.r. | Entropy collapses fast at 4–12K, stable at 16K+; 24K and 32K second stages worse than 16K; a "50.5% longer" claim is inconsistent | — | — | Sec |
| [AceReason-Nemotron, 2505.16400](https://arxiv.org/abs/2505.16400) | Max response length | 8K → 16K → 24K → 32K, math then code | R1-Distill-7B AIME24 55.5 → 65.9, AIME25 39.0 → 52.5 (math RL) | n.r. | 8K stage dips at first, then 16K "quickly catches up"; starting at 24K gives "minimal gains" and much longer training | Echoed by 1.1 | Supports a short start for distilled small models | Sec |
| [AceReason 1.1, 2506.13284](https://arxiv.org/abs/2506.13284) | Max length; overlong filtering per stage | 8K → … → 32K | Qwen2.5-Math-7B with SFT. Skipping 8K: 51.8 vs 56.7. About 30% truncated at 8K start; AIME25 dips 48.4 → 44.6, then recovers | n.r. | Overlong filtering helps at 8K, less at 16K, is neutral at 24K, and hurts at 32K (AIME24 73.0 vs 72.4, LCB 48.7 vs 45.7 at 64K eval) | — | Overlong filtering should be stage-dependent | Sec |
| [Skywork-OR1, 2505.22312](https://arxiv.org/abs/2505.22312) | Max length; truncated-response mask | 8K → 16K (7B); Math-7B 8K/16K/32K | 8K→16K vs fixed 16K on R1-Distill-7B: both about 60 AIME24, staging saves about 100 h. Stage I at 8K cut length 12.5K → 5.4K at equal AIME24 | n.r. | About 40% truncated at 8K start. Masking truncated samples raised truncation steadily ("reward hacking"), so it was rejected | — | Penalizing truncation at a short cap is fine and improves token efficiency | Sec |
| [POLARIS](https://hkunlp.github.io/blog/2025/Polaris/) | Max length, temperature per stage, YaRN at inference | Qwen3-4B: training up to 52K; temperature 1.4 → 1.45 → 1.5. R1-Distill-7B: temperature 0.7 → 1.0 → 1.1 | Qwen3-4B AIME24/25 73.8/65.6 → 81.2/79.4 | n.r. | Qwen3-4B started at 24K: "drastic performance drop", "irreversible", even with under 15% clipping. 40K from scratch rose steadily | Counter-evidence to short-first | Qwen3 thinking mode is long-CoT. Do not start far below its natural length | Blog |
| [DeepCoder-14B](https://together.ai/blog/deepcoder) | Max length; overlong filtering | 16K → 32K; evaluated at 64K | LCB 60.6 at 64K. The base distill stays at 53.0 from 32K to 64K | n.r. | Attributes extrapolation past the training cap to overlong filtering | — | — | 2nd |
| [MiniMax-M1, 2506.13585](https://arxiv.org/abs/2506.13585) | Max thinking length | 40K → 48K → 56K → 64K → 72K → 80K. Advance when perplexity converges and the 99th-percentile output length nears the cap | M1-40k vs M1-80k: AIME24 83.3 vs 86.0; MRCR-128k 76.1 vs 73.4 (worse) | n.r. | "Pattern collapse": tails of sequences turn garbled. Negative samples grow faster and hit the cap first, giving large late negative gradients | — | The p99 trigger is the closest published thing to a truncation-triggered schedule | Sec |
| [DeepSeek-R1-Zero, 2501.12948](https://arxiv.org/abs/2501.12948) | Max length | 32,768 before step 8.2k, then 65,536 (10,400 steps) | "Both the performance and response length … exhibit a significant jump at the 8.2k step" | n.r. | Notes that PPO's per-token KL as dense reward "may implicitly penalize the length" | — | The reader's PPO has β=0, so this does not apply | Raw |
| [ProRL, 2505.24864](https://arxiv.org/abs/2505.24864) | Max length | 8k for most of training, 16k for about the last 200 steps | R1-Distill-1.5B; marginal AIME gain from 16k | n.r. | Length spike with repeated answers and no EOS when instruction data was added; reference and optimizer resets | — | — | Sec |
| [Magistral, 2506.10910](https://arxiv.org/abs/2506.10910) | Non-penalized length window, batch size | 16k → 24k → 32k, raised "because generation length does not stop growing". Batch 8k → 4k → 2k | n.r. at my depth | n.r. | No numeric trigger. Soft penalty to −0.1 | — | — | Sec |
| [rStar2-Agent, 2508.20722](https://arxiv.org/abs/2508.20722) | Max length | 8K → 12K → 12K | Qwen3-14B-Base | n.r. | Overlong filtering "yields no benefits" and increased the overlong share. n-gram repetition detection hurt | — | — | Sec |
| [GLM-4.5, 2508.06471](https://arxiv.org/abs/2508.06471) | Max length (rejected staging) | Single stage at 64K | Numbers only in a figure | n.r. | Short stages made the model "unlearn" long outputs: "irreversible" drop. SFT was already at 64K | Agrees with POLARIS | Key counterexample | Sec |
| [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf) (2026) | Max length and length-penalty weight, coupled | 8k → 16k → 32k → 64k → 128k, powers of two "as training progresses". Penalty w_len=0.25 up to 64k, removed at 128k; LR 1e-6 → 9e-7 at long lengths | 35B-active MoE; AIME25 97.0 (final) | n.r. | Longer rollouts are more off-policy in asynchronous RL, hence the lower LR. Ablation claim only ("significantly reduce inference cost") | — | A penalty normalized by ℓ_max weakens automatically as the cap grows | Raw |
| [Nemotron 3 Ultra](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf) (June 2026) | Max length; turns for the SWE teacher | RLVR 48K → 64K; distillation (MOPD) 192K; SWE RL 192K and 200 turns | n.r. at my depth | n.r. | Masks loss on trajectories that hit the turn limit or a timeout. Budget control comes from SFT on randomly truncated traces with `</think>` masked | — | — | Raw |
| [TACLer, 2601.21711](https://arxiv.org/abs/2601.21711) | Hybrid think / no-think, 8K throughout | Three stages at 8K | R1-Distill-1.5B: thinking accuracy +11.2%, length −42.7%, compute down more than 50% | n.r. | Cites DeepScaleR at more than 40% and FastCuRL at about 35% truncation in stage 1 | — | Hybrid-mode schedule close to the reader's | Sec |
| [Demystifying long CoT, 2502.03373](https://arxiv.org/abs/2502.03373) | Context cap (ablation), cosine length reward | 4K vs 8K vs 16K | Llama-3.1-8B, Qwen2.5-Math-7B: 8K beat 4K and 16K at equal samples (figure only) | At least 4 eval seeds | With a +1 reward, length grew to 16K and accuracy fell; Llama hacked length by repetition, fixed with an n-gram penalty | — | — | Sec |
| [ScaleRL, 2510.13786](https://arxiv.org/abs/2510.13786) | Thinking budget by interruption | 12,288 thinking + 2,048 answer; forced `</think>` at a random point between 10k and 12k | About 14k → 32k cap: slower early, higher fitted asymptote | n.r. | 10–15% truncation "typically destabilized training" | — | The truncation-rate alarm threshold to copy | Sec |
| [Phi-4-reasoning-plus, 2504.21318](https://arxiv.org/abs/2504.21318) | Fixed cap 31,744; length-aware reward | Correct: penalty above 25,600. Wrong: shorter than 3,702 penalized more | AIME25 63.1 → 78.0 in 90 steps | 50 eval runs | Wrong answers grow faster; reward plateaus as clipping rises | — | — | Sec |
| [Qwen3, 2505.09388](https://arxiv.org/abs/2505.09388) | Thinking budget (inference) | Budget behavior "emerges naturally" from thinking-mode fusion: a stop-thinking instruction is inserted at the budget | 235B: 170 RL steps, AIME24 70.1 → 85.1 | n.r. | 0.6B and 1.7B are built by strong-to-weak distillation, not RL; on-policy distillation is about 1/10 the GPU hours (1,800 vs 17,920 on 8B) | — | Qwen3-0.6B was never RL-trained with a budget by Qwen | Sec |
| [Kimi k1.5, 2501.12599](https://arxiv.org/abs/2501.12599) | Length penalty (warm-up), long2short | Penalty off first, then constant. Long2short RL also cuts max rollout length; partial rollouts carry unfinished traces across iterations | Short model AIME 60.8 at about 3,272 tokens | n.r. | Penalty from the start "slows training" | Penalty form reused by many C rows | Penalty warm-up is cheap | Sec |
| [Kimi K2.5 "Toggle", 2602.02276](https://arxiv.org/abs/2602.02276) | Budget on and off, alternating | Every m iterations: phase 0 has a per-problem budget (ρ-th percentile of correct lengths, applied only when problem accuracy is above λ); phase 1 has no penalty | Output tokens −25 to 30%, "negligible" accuracy change (K2 Thinking) | n.r. | "Length-overfitting": rigid-budget models fail to use more compute | — | Cheap to add; m, ρ and λ not disclosed | Sec |

**B. Budget-shrinking schedules and budget-conditioned RL**

| Method | What is scheduled | Schedule and signal | Base → headline | Seeds | Reported pitfall | Repl. | Fit | Read |
|---|---|---|---|---|---|---|---|---|
| [e3, 2506.09026](https://arxiv.org/abs/2506.09026) | Training budget coupled to difficulty | Easy problems at 8k, then medium and hard at 16k. Choose the smallest B such that doubling gives at most κ=1.2× gain. Countdown: 3–4 numbers at 256 tokens, then 7 numbers at 1024 | Qwen3-1.7B AIME25 35.5 → 43.8 at 32k eval. Countdown: coupled beats budget-only and no curriculum (figure only) | n.r. | 4k: no extrapolation gains; 16k static harder to optimize than 8k extrapolated; large budgets on easy problems overfit to over-exploration | — | Most directly relevant: Countdown and Qwen3-1.7B | Sec |
| [ThinkPrune, 2504.01296](https://arxiv.org/abs/2504.01296) | Hard cap in prompt, clipped → 0 | Iterative 4k → 3k → 2k; each round restarts from the shortest checkpoint within 10% of accuracy | DeepScaleR-1.5B average 65.7/5,914 tokens; iterative 63.2/3,370; one-shot 2k 61.7/3,429 | n.r. | Iterative did not beat one-shot at QwQ-32B | Baseline in LACONIC, BudgetThinker | Cheap. Shrinking direction only | Sec |
| [Train Long, Think Short, 2508.08940](https://arxiv.org/abs/2508.08940) | Budget in reward | B(t)=max(1, B0·γ^⌊t/T⌋), 256 → 87 tokens over 600 steps; triangular length reward | Qwen2.5-7B GSM8K 86.2 vs fixed-87 82.7; MATH500 43.4 vs 38.8 | n.r. | Decay interval 300 collapses MATH500 to 9.8% | — | Short contexts like Countdown non-thinking | Sec |
| [BudgetThinker, 2508.17196](https://arxiv.org/abs/2508.17196) | Budget control tokens | SFT, then GRPO at 6000 → 4000 → 3000 → 2000, then mixed budgets | R1-Distill 1.5B/7B: +4.2% vs original, +5.7% vs ThinkPrune; no AIME gain | n.r. | Large-budget accuracy dips during small-budget stages | — | Needs control-token SFT | Sec |
| [CuRLTraC, 2511.02690](https://arxiv.org/abs/2511.02690) | Self-paced budget | Each step, binary-search the smallest budget at or above the target where recent reward is at least 0.5 | Qwen2.5-Math-1.5B SVAMP 74% vs 61% (direct target) at 3–5 tokens | 3 runs, 95% CI | n.r. | — | One of few with CIs | Sec |
| [BACR, 2604.19780](https://arxiv.org/abs/2604.19780) | Per-difficulty budget distribution | Truncated normal in [256, 4096] whose mean moves with pass rate | Qwen2.5-7B MATH@512: 52.7 vs AnytimeReasoner 48.6 vs GRPO 44.2 | n.r. | Headline numbers do not match the tables; method name inconsistent | — | Treat with caution | Sec |
| [HMPO, 2606.01934](https://arxiv.org/abs/2606.01934) | Per-group budget = median correct length | Self-tightening | Qwen3.5-9B to 122B: 19–46% compression, accuracy loss ≤0.68 pp; fixed 12K stalls at 12.4% | n.r. | Additive variant hacked | — | — | Sec |
| [L1 / LCPO, 2503.04697](https://arxiv.org/abs/2503.04697) | Target length in prompt | Sampled U(100, 4000); Exact then Max variants | DeepScaleR-1.5B beats S1 by 20–25 points at 512/1024 tokens; about 3% mean length error | 16 eval seeds | Additive reward collapses; SFT cannot learn control | INTELLECT-2 partial (failed at 32B) | Needs a target-length token in the prompt | Sec |
| [Elastic Reasoning, 2505.05315](https://arxiv.org/abs/2505.05315) | Separate think and answer budgets | Thinking truncated at 1K during rollouts, answer 1K | E1-Math-1.5B AIME24 35.0 vs L1-Max 27.1 under budget; 200 vs 700+ steps | n.r. | A second round at t=3K did not help | — | Truncate-then-answer matches the reader's `HER_SOURCE=trajectory` cut | Sec |
| [AnytimeReasoner, 2505.13438](https://arxiv.org/abs/2505.13438) | Sampled budgets with a summary at each cut | Budgets from {2k, 4k, 6k, 8k} | R1-Distill-1.5B anytime 46.0 vs 43.0 | n.r. | Length-penalty shaping unstable; 7B high-variance | Baseline in BACR | Dense reward from truncation points | Sec |
| [HBPO, 2507.15844](https://arxiv.org/abs/2507.15844) | 4 budget subgroups in prompt | {512, 1024, 2048, 2560}, 4K context | R1-Distill-1.5B tokens 7,921 → 3,120, accuracy 56.3 → 59.4 | n.r. | Cosine-only reward collapses length early | — | — | Sec |
| [LAPO, 2507.15758](https://arxiv.org/abs/2507.15758) | Target length after `<think>` | Stage 1: percentile-band reward; stage 2: median target in prompt | 1.5B: −40.9% tokens, +2.3 | n.r. | β reported as both 0.7 and 0.8 | — | — | Sec |
| [SelfBudgeter, 2505.11274](https://arxiv.org/abs/2505.11274) | Model predicts own budget | Tolerance α decays linearly 6.0 → 0.1 | 1.5B GSM8K 73.1 → 84.1 at 43% length | 3 seeds | Fixed loose α hacked; fixed tight α collapses | — | Decay schedule is the point | Sec |
| [SABER, 2508.10026](https://arxiv.org/abs/2508.10026) | Budget tiers 128/4096/16384 | Tier from base-model length | 1.5B FastThink: −72.7% length, +3.0 | n.r. | Downgrading all samples at once unstable | — | — | Sec |
| [INTELLECT-2, 2505.07291](https://arxiv.org/abs/2505.07291) | L1-style target in prompt | {1k–4k} or {2k–10k} | QwQ-32B: length control "never learned" in the run | n.r. | Penalty fell much more slowly than in 1.5B/7B ablations | Replication of L1 (negative at 32B) | — | Sec |
| [IBPO, 2501.17974](https://arxiv.org/abs/2501.17974) | Fraction of long responses | ILP constraint q+ ∈ {25, 50, 75%} | Llama-3.1-8B MATH500 +4.14 at 2.16× compute | n.r. | n.r. | — | — | Sec |
| [Draft-Thinking, 2603.00578](https://arxiv.org/abs/2603.00578) | Growing budget across 2 RL stages | Relaxed budgets with harder data | MATH500 tokens 5,668 → 986 at 90.6 vs 93.0 | n.r. | n.r. | — | — | Abs |
| [BARD, 2511.01470](https://arxiv.org/abs/2511.01470); [ThinkDial, 2508.18773](https://arxiv.org/abs/2508.18773) | Budget-conditioned SFT+RL; 3 effort modes | — | ThinkDial: −50% tokens at under 10% loss | n.r. | n.r. | — | — | Abs |
| [Budget guidance, 2506.13752](https://arxiv.org/abs/2506.13752) | Not RL: predictor-steered decoding | — | Up to +26% MATH500 under tight budgets | n.r. | — | — | Inference-only baseline | Sec |
| [Seed-OSS-36B](https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct) | Budget in multiples of 512, periodic budget-reflection tags | "Extensively trained on these intervals"; method not disclosed | Harder tasks improve with budget; IFEval fluctuates | n.r. | — | — | — | Blog |
| [Nemotron Nano 2, 2508.14444](https://arxiv.org/abs/2508.14444) | Budget control via SFT | About 5% of SFT data has truncated reasoning traces | n.r. | n.r. | — | Same idea in Nemotron 3 Ultra | SFT alternative to RL budget training | 2nd |

**C. Adaptive or gated length-penalty strength** (long to short. Included because the penalty coefficient is the scheduled quantity.)

| Method | Schedule and signal | Base → headline | Seeds | Reported pitfall | Read |
|---|---|---|---|---|---|
| [Short-RL, 2505.12284](https://arxiv.org/abs/2505.12284) | Penalty only on correct answers, only when batch accuracy is at least running-max − 0.05, with a slack band of 200 tokens | Qwen2.5-7B Logic-RL: −40% length, +14 points; DeepScaleR-1.5B −33% | n.r. | An always-on Kimi penalty collapses early | Sec |
| [A-DLP, 2505.18298](https://arxiv.org/abs/2505.18298) | λ ← max(0, λ + η(acc − acc_ref)), acc_ref 0.62 | DeepScaleR-1.5B: −50% tokens, accuracy −0.04 or less | n.r. | Static λ collapses around step 100 | Sec |
| [GRPO-λ, 2505.18086](https://arxiv.org/abs/2505.18086) | Penalty only on the top 20% of groups by correctness | Qwen3-8B +1.48, −47.3% length | n.r. | Fixed-penalty baseline: −89.9% length, −13.42 accuracy | Sec |
| [LACONIC, 2602.14468](https://arxiv.org/abs/2602.14468) | Dual ascent on λ toward budget B=2000 | DeepScaleR-1.5B 50.28 at 2,462 tokens vs 51.06 at 5,176 | n.r. | Linear cost can give outputs under 10 tokens | Sec |
| [LASER-D, 2505.15612](https://arxiv.org/abs/2505.15612) | Target per difficulty bucket, re-estimated every 20 steps | 1.5B +6.1 AIME24, −63% tokens | n.r. | Over 45% truncation early at a 4K limit, −9.7 AIME | Sec |
| [ALP, 2506.05256](https://arxiv.org/abs/2506.05256) | Penalty scaled by online solve rate | DeepScaleR-1.5B about −50% tokens | n.r. | Abstract and equation disagree on the direction of scaling | Sec |
| [HAPO, 2505.11225](https://arxiv.org/abs/2505.11225) | Per-problem minimum correct length so far (only decreases) | 1.5B −33 to 59% length, −2 to 5% accuracy | n.r. | n.r. | Sec |
| [ConciseR, 2505.21178](https://arxiv.org/abs/2505.21178) | Stage 2 length bonus only when all G rollouts are correct | Qwen2.5-Math-7B −20 to 23% length | n.r. | Within-group "shorter wins" led to guessing and empty think tags | Sec |
| [TLDR, 2505.07961](https://arxiv.org/abs/2505.07961) | Penalty after a correctness-only warm-up | Qwen2.5-Math-1.5B MATH500 23.4 → 71.4 at about 496 tokens | n.r. | Over 60% of 1.5B failures are repetition | Sec |
| [Arora & Zanette, 2502.04463](https://arxiv.org/abs/2502.04463) | Fixed α ∈ {0.05…0.4} on z-scored length | 7B MATH500 −36% tokens for −2.2 | 3 seeds | GRPO-style normalization causes α-independent length drops; 1.5B noisier | Sec |
| [Concise reasoning, 2504.05185](https://arxiv.org/abs/2504.05185) | Second RL phase on 8 solvable problems | 1.5B MATH500 4,842 → 1,965 tokens (84.2 → 81.0) | n.r. | Length growth is driven by negative rewards on unsolvable problems | Sec |
| [DLER, 2510.15110](https://arxiv.org/abs/2510.15110) | Truncation at 4k as the penalty, plus batch-wise normalization, clip-high 0.28, dynamic sampling | 7B 7,747 → 2,405 tokens, AIME24 55.62 vs 55.40; 1.5B −77% | n.r. | Early on, about half of prompts had all 16 rollouts truncated; entropy collapse; per-prompt normalization biased under truncation | Sec |
| [ShorterBetter, 2504.21370](https://arxiv.org/abs/2504.21370) | Target = shortest correct sample | 1.5B −77.6% length | n.r. | Shortest-of-any target collapsed | Sec |
| [The Art of Efficient Reasoning, 2602.20945](https://arxiv.org/abs/2602.20945) | Truncation reward 1[correct]·1[L ≤ L_T]; rollout cap = target | Qwen3-0.6B AIME25 Mean@8 13.33 → 24.58, length 14.9k → 8.9k (L_R=L_T=8k); Qwen3-1.7B 35.00 → 38.75 (10k) | n.r. | Hard-only prompts: "catastrophic failure"; masking incorrect: entropy "explodes after 400 steps"; staleness 16: entropy surge | Sec |
| [Optimal Reasoning Length, 2602.09591](https://arxiv.org/abs/2602.09591) | Penalty sweeps (RLOO-LP, ALP, DRPO) | Qwen3-1.7B: no penalty beats the unconstrained token-average baseline; Qwen3-4B-Base 24.7% at 6.6K vs 19.5% above 12K | n.r. | Accuracy non-monotonic in length | Sec |
| [AdaptThink, 2505.13417](https://arxiv.org/abs/2505.13417) | Think / no-think choice, δ=0.05 | 1.5B −53% length, +2.4 | n.r. | n.r. | Sec |
| Abstract-only compression and mode papers | [DIET 2505.19217](https://arxiv.org/abs/2505.19217), [DDCA 2602.02099](https://arxiv.org/abs/2602.02099), [SmartThinker 2603.08000](https://arxiv.org/abs/2603.08000), [ACOER 2606.22716](https://arxiv.org/abs/2606.22716), [GR³ 2603.10535](https://arxiv.org/abs/2603.10535), [DRPO 2510.04474](https://arxiv.org/abs/2510.04474), [Frugal 2511.01937](https://arxiv.org/abs/2511.01937), [Thinkless 2505.13379](https://arxiv.org/abs/2505.13379), [AutoThink 2505.10832](https://arxiv.org/abs/2505.10832), [S-GRPO 2505.07686](https://arxiv.org/abs/2505.07686), [LC-R1 2506.14755](https://arxiv.org/abs/2506.14755), [GFPO 2508.09726](https://arxiv.org/abs/2508.09726), [SWAP 2603.00296](https://arxiv.org/abs/2603.00296), [Stable Adaptive Thinking 2602.22556](https://arxiv.org/abs/2602.22556) (Qwen2.5-1.5B/7B: +3.7/+3.6, −40.6%/−43.9% tokens) | n.r. | Thinkless: vanilla GRPO on hybrid control tokens collapses modes early | Abs |

**D. Truncation mechanics and analyses** (these decide whether a length schedule works)

| Method | Finding | Base | Read |
|---|---|---|---|
| [DAPO, 2503.14476](https://arxiv.org/abs/2503.14476) | Overlong filtering AIME24 30 → 36; soft punishment over the last 4,096 of 20,480 tokens 38 → 41; sample-averaged loss gives "unhealthy" entropy and length growth | Qwen2.5-32B | Sec |
| [Dr. GRPO, 2503.20783](https://arxiv.org/abs/2503.20783) | Per-response length normalization shrinks the per-token penalty on long wrong answers, so wrong answers lengthen. 3,000-token cap | Qwen2.5-1.5B, Math-1.5B/7B | Sec |
| [GSPO, 2507.18071](https://arxiv.org/abs/2507.18071); [LUSPO, 2602.05261](https://arxiv.org/abs/2602.05261) | GRPO instability grows with length; LUSPO claims GSPO's sequence normalization causes length collapse | Qwen3-30B-A3B; n.r. | Sec; Abs |
| [JustRL, 2512.16649](https://arxiv.org/abs/2512.16649) | Adding DAPO's overlong penalty: AIME24 plateau 55 → 50, entropy 1.2–1.4 → 0.5–0.6 | R1-Distill-1.5B, 16K | Sec |
| [Tricks or Traps, 2508.08221](https://arxiv.org/abs/2508.08221) | Overlong filtering helps at 8k, much less at 20k; weak models keep writing after a correct answer, and truncated text can still score 1 | Qwen3-8B | Sec |
| [T-PPO, 2506.15050](https://arxiv.org/abs/2506.15050) | 24k max with 8k window per step; extended GAE on unfinished responses; up to 2.5× efficiency, AIME24 61.88 | Qwen2.5-32B | Sec |
| [VAPO, 2504.05118](https://arxiv.org/abs/2504.05118) | Length-adaptive λ = 1 − 1/(0.05·l); removing it 60 → 45 AIME24 | Qwen2.5-32B | Sec |
| [Surrogate signals, 2505.19439](https://arxiv.org/abs/2505.19439) | A linear length reward reached 52.9% truncation by step 54 | n.r. | Sec |
| [open-instruct PR #2125](https://github.com/allenai/open-instruct/pull/2125) (merged 30 Oct 2026) | A judge rewarded 241 of 242 truncated responses; fixed with `reward_zero_truncated=true` | — | Blog |
| [verl PR #8523](https://github.com/verl-project/verl/pull/8523) (open, per a helper) | Passes a `truncated` flag to `compute_score`, because truncated text can contain a correct-looking answer | — | Blog (not checked by me) |
| [SimpleRL-Zoo, 2503.18892](https://arxiv.org/abs/2503.18892) | Qwen2.5-0.5B 12.1 → 20.9, 1.5B 18.5 → 36.1; longer is not more reflective at small scale; clip ratio under 5% except Mistral | 0.5B–32B | Sec |
| [Open-RS, 2503.16219](https://arxiv.org/abs/2503.16219) | 4,096 or 3,584 cap truncates hard problems; degradation after 150–200 steps; cosine reward stabilizes length at a cost in peak accuracy | R1-Distill-1.5B | Sec |
| [Memory-R1, 2504.02273](https://arxiv.org/abs/2504.02273) | At 200/300-token caps: cosine reward causes "lengthening collapse", R1 reward "shortening collapse" to about 10 tokens | Qwen2.5-0.5B-Instruct | Sec |
| [Learnability gap, 2502.12143](https://arxiv.org/abs/2502.12143) | Models of 3B or less do not consistently benefit from long CoT | ≤3B | Abs |
| [Thinking Leakage, 2610.14270](https://arxiv.org/abs/2610.14270) | NO-THINK GRPO gains on Qwen3-1.7B/4B/8B mostly reactivate THINK mode. Responses grow "longer and more reflective", approaching but not exceeding THINK accuracy | Qwen3-1.7B–8B | Abs |

**E. Input context length (long-context RL)**

| Method | Schedule | Base → headline | Seeds | Pitfall | Read |
|---|---|---|---|---|---|
| [QwenLong-L1, 2505.17667](https://arxiv.org/abs/2505.17667) | Input 20K → 60K, output 10K; warm-up SFT; zero-accuracy items carried forward | R1-Distill-32B DAPO 70.7 vs 65.6 base (7 DocQA sets) | n.r. | Single-stage RL shows entropy collapse and KL spikes; ablation numbers only in a figure | Sec |
| [QwenLong-L1.5, 2512.12967](https://arxiv.org/abs/2512.12967) | Rollout settings 20K/12K, 60K/20K, 120K/50K (input/output) across stages; memory-agent expert merged in | Qwen3-30B-A3B-Thinking 61.92 → 71.82; naive GRPO 67.24; stage 1 69.59, stage 2 70.46, stage 3 71.59 | n.r. | Over-clipping collapses entropy around steps 30–40; response length grows with input length | Sec |
| [LongR, 2602.05758](https://arxiv.org/abs/2602.05758) | 16K for 100 steps → 32K for 100 steps, output 4K | Qwen3-8B LongBench v2: SFT 26.64 → 32.41 → 36.23 | 3 seeds, SD about 1.04 | No no-curriculum baseline | Sec |
| [LoongRL, 2510.19363](https://arxiv.org/abs/2510.19363) | No length schedule: fixed about 16K, generalizes to 128K; difficulty stages | Qwen2.5-14B LongBench multi-hop 53.1 → 74.2 | n.r. | n.r. | Sec |
| [MemAgent, 2507.02259](https://arxiv.org/abs/2507.02259) | Fixed 8K window; document length 28–32K → 60K | 14B RULER-HQA 83.59 at 56K, 71.09 at 3.5M | n.r. | Evaluation built with the training pipeline; abstract says under 5% vs under 10% loss | Sec |
| [SoLoPO, 2505.11166](https://arxiv.org/abs/2505.11166); [LongPO, 2502.13922](https://arxiv.org/abs/2502.13922) | Preference optimization, not RL. LongPO 128K → 256K → 512K | LongPO ∞Bench 39.27 → 41.21 | n.r. | — | Sec |
| [Beyond Reward Engineering, 2606.18831](https://arxiv.org/abs/2606.18831) | Fixed 64K cap | Gains +8.6 at 0–64K down to +2.1 above 512K | n.r. | Gains shrink with length | Sec |
| [MemReread, 2605.10268](https://arxiv.org/abs/2605.10268) | No schedule; about 40K training | Qwen3-1.7B 2Wiki average 30.3 vs MemAgent 25.8 | n.r. | — | Sec |
| SPELL, 2509.23863 (in census) | Adds fields: 16K input cap in training. The abstract's "gradually increasing document length" has no stated values ([2509.23863](https://arxiv.org/abs/2509.23863)) | — | — | — | Sec |
| GoLongRL, 2605.19577 (in census) | Adds fields: no length curriculum mentioned. A 160K training length appears only in a search snippet ([2605.19577](https://arxiv.org/abs/2605.19577)) | — | — | — | Abs |
| [BCR II, 2610.22887](https://arxiv.org/abs/2610.22887) | Packs 3 problems in an 8k window vs 32k single-problem GRPO | Tokens per step −82.1% (4B), −79.1% (8B) | n.r. | Shortening the window can erase the correctness signal | Abs |
| [Context-Aware RL, 2606.17053](https://arxiv.org/abs/2606.17053) | Cap sweep | Qwen3-VL-8B: 4096 beat 2048 and 8192 | n.r. | — | Sec |
| [SortedRL, 2603.23414](https://arxiv.org/abs/2603.23414); [Progressive Thought Encoding, 2602.16839](https://arxiv.org/abs/2602.16839) | Systems: short-first rollout ordering; fixed-size cache | SortedRL: over 50% fewer bubbles | n.r. | — | Abs |

**F. Turn, tool-call and horizon budgets (length aspect only)**

| Method | Schedule and signal | Base → headline | Seeds | Pitfall | Read |
|---|---|---|---|---|---|
| [TTI, 2506.07976](https://arxiv.org/abs/2506.07976) | Horizon 10 → 30, multiplicative better than additive (WebArena 32.25 vs 29.50) | Gemma 3 12B WebVoyager 64.8 vs fixed-10 59.1 vs fixed-30 45.2 | n.r. | Short horizons stop early; long ones wander | Sec |
| [AgentGym-RL ScalingInter-RL, 2509.08755](https://arxiv.org/abs/2509.08755) | Max rounds 10 → 20 → 30, every 100 steps (README config) | Qwen2.5-7B; WebArena 26.00 (secondary) | n.r. | Fixed large budget collapses, fixed small plateaus (qualitative) | Abs + Blog |
| [Elastic Horizon, 2609.07247](https://arxiv.org/abs/2609.07247) | Closed loop: target = p90 of successful lengths + 10, EMA 0.1, K0=15, bounds 5–50, can shrink | 7B AppWorld 39.47 Mean@8; best over fixed 15/50, TTI, ScalingInter; up to 25% fewer tokens | 3 seeds (7B) | Fixed K=50 unstable on BFCL | Sec |
| [WebExplorer, 2509.06501](https://arxiv.org/abs/2509.06501) | 64K/50 calls → 96K/75 → 128K/100; switch points n.r. | Qwen3-8B BrowseComp-en 7.9 → 15.7 | n.r. | — | Sec |
| [Nebius SWE agent, 2508.03501](https://arxiv.org/abs/2508.03501) | 65K/40 turns → 131K/80 when performance plateaus at about 32% | Qwen2.5-72B SWE-bench Verified 20.46 → 35.74 → 39.04 | n.r. | Dropping overlong trajectories never penalizes loops | Sec |
| [SimpleTIR, 2509.02479](https://arxiv.org/abs/2509.02479) | 5 → 10 turns and 16K → 24K, when length plateaus | Qwen2.5-7B AIME24 50.5 | n.r. | 10 turns did not clearly help | Sec |
| [AnySearch, 2609.00813](https://arxiv.org/abs/2609.00813) | Search budget anneals 5 → 1 over 100 steps, then adaptive sampling | Qwen3-4B; either phase alone worse | n.r. | — | Sec |
| [BudgetMix, 2611.06483](https://arxiv.org/abs/2611.06483) | Turn budget varied in training (a helper's reading: uniform 10–100% of max) | Qwen3-4B/8B about +4–5 points (helper's reading); RL's edge shrinks under tight budgets | n.r. | — | Abs (+ helper Sec) |
| [Long-horizon study, 2605.02572](https://arxiv.org/abs/2605.02572) | Short then long on Rush Hour; macro actions shorten the horizon | Qwen3-1.7B; numbers n.r. | n.r. | Long horizons collapse catastrophically | Sec |
| [ASTER, 2602.01204](https://arxiv.org/abs/2602.01204) | Response 18K → 32K (appendix: 16,384 → 30,720); 50 tool calls | Qwen3-1.7B/4B-Thinking; trained with 10 calls: 77.7 vs 83.0 at 256 calls | n.r. | "Interaction collapse" | Sec |
| [Tool-agent horizon study, 2603.21972](https://arxiv.org/abs/2603.21972) | Staged reward curriculum; 60 calls, 30K | TravelPlanner 34.9 / 49.9 at 1.5B/3B; no help at 7B | n.r. | — | Sec |
| [Tongyi DeepResearch, 2510.24701](https://arxiv.org/abs/2510.24701) | RL context ablation 32K/48K/64K | 64K highest reward; under 32K, length shrank | n.r. | — | Sec |
| Fixed-limit agents | [ASearcher 2508.07976](https://arxiv.org/abs/2508.07976) (32 or 128 turns), [DeepDive 2509.10446](https://arxiv.org/abs/2509.10446) (51.2K; 75/128 at eval), [MiroThinker 2511.11793](https://arxiv.org/abs/2511.11793) (256K, 600 turns), [WebSailor 2507.02592](https://arxiv.org/abs/2507.02592), [RAGEN 2504.20073](https://arxiv.org/abs/2504.20073) (0.5B, 5 turns; "Echo Trap"), [DeepSWE blog](https://www.together.ai/blog/deepswe) (masks context, step and timeout hits), [Kimi-Researcher blog](https://moonshotai.github.io/Kimi-Researcher/) (γ-decay favors shorter trajectories), [SkyRL-Agent 2511.16108](https://arxiv.org/abs/2511.16108) | — | n.r. | Context overflow (WebSailor); over-search (DeepDive) | Sec / Blog |
| [ContextBudget, 2604.01664](https://arxiv.org/abs/2604.01664); [h1, 2510.07312](https://arxiv.org/abs/2510.07312) | Shrinking agent context budget; horizon curriculum over problem depth | h1 up to 2.06× | n.r. | — | Abs |

### Inferences
- Two families point in opposite directions:
  - Staged maximum length and turn budgets grow short to long.
  - Budget curricula and penalty schedules shrink long to short.
  - Kimi K2.5's Toggle, MAI-Thinking-1's coupled cap and penalty, and e3's coupled difficulty and budget are the only methods I found that combine both directions.
- Truncation handling is part of the schedule, not a separate choice:
  - Whether overlong filtering helps depends on the stage's cap (AceReason 1.1, Tricks or Traps).
  - Masking at a short cap can drive truncation up (Skywork, rStar2-Agent).

### Gaps
- I found no published method that raises the cap when the truncation rate crosses a threshold. MiniMax-M1's 99th-percentile trigger and SimpleTIR's and Nebius's plateau triggers are the closest.
- ScaleRL treats more than 10% truncation as a warning sign, not as a trigger.

## Key Question 1: What is scheduled, on what schedule, and why

### Takeaway
Five quantities are scheduled:
- The maximum response length: short to long, in fixed-step stages, or triggered by length percentiles or plateaus.
- A budget stated in the prompt or reward: shrinking, sampled, or self-paced.
- The length-penalty coefficient: warmed up, gated on accuracy, or dual-ascent.
- The input context length: short to long.
- The agent horizon: short to long, or closed-loop.

The stated reasons are compute (short rollouts are cheap while the model is weak), stability (avoid the truncation and repetition regime), and token efficiency.

### Cited Findings
**Short-to-long maximum length: schedules and triggers**
- Fixed step counts:
  - DeepScaleR 8K→16K→24K at steps 1040 and 1520 — [HF card](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview), [README](https://github.com/agentica-project/rllm/tree/deepscaler).
  - R1-Zero 32,768→65,536 at step 8.2k of 10,400 — [DeepSeek-R1](https://arxiv.org/abs/2501.12948).
  - ProRL raises 8k→16k for about the last 200 steps — [ProRL](https://arxiv.org/abs/2505.24864).
  - LongR moves 16K→32K after 100 steps each — [LongR](https://arxiv.org/abs/2602.05758).
  - AgentGym-RL raises rounds every 100 steps — [AgentGym-RL](https://arxiv.org/abs/2509.08755).
- Triggered by length statistics or plateaus:
  - MiniMax-M1 advances when perplexity converges and "the 99th percentile of the output lengths is approaching the current context window limit" — [MiniMax-M1](https://arxiv.org/abs/2506.13585).
  - SimpleTIR advances when response length plateaus — [SimpleTIR](https://arxiv.org/abs/2509.02479).
  - Nebius advances when the score plateaus at about 32% — [Nebius](https://arxiv.org/abs/2508.03501).
  - Magistral raised the window because "generation length does not stop growing" — [Magistral](https://arxiv.org/abs/2506.10910).
- Powers of two "as training progresses", 8k to 128k — [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf).
- Rationale given:
  - Compute and cost — [DeepScaleR card](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview).
  - "Long reasoning traces are rarely required" in the low-performance regime — [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf).
  - Over-length responses are mostly wrong or repetitive, as FastCuRL and others report of DeepScaleR — [FastCuRL](https://arxiv.org/abs/2503.17287).
  - Token efficiency — [Skywork-OR1](https://arxiv.org/abs/2505.22312).

**Coupled schedules**
- e3 couples the budget to difficulty: train on easy problems at 8k, then medium and hard at 16k. It picks the smallest budget whose doubling gains at most 1.2×. On Countdown it moves from 3–4 numbers at 256 tokens to 7 numbers at 1024 — [e3](https://arxiv.org/abs/2506.09026).
- MAI-Thinking-1's length penalty is R_len = ρ_q·|y|/ℓ_max, after [ALP](https://arxiv.org/abs/2506.05256). It keeps w_len=0.25 up to 64k, so the effective penalty weakens as ℓ_max grows, and removes it at 128k. It also lowers LR from 1e-6 to 9e-7 at longer lengths, because long rollouts become more off-policy in asynchronous RL — [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf).
- POLARIS raises sampling temperature at each length stage (Qwen3-4B 1.4→1.45→1.5) to counter falling entropy — [POLARIS](https://hkunlp.github.io/blog/2025/Polaris/).
- Magistral halves the batch as length grows (8k→4k→2k) to fit the KV cache — [Magistral](https://arxiv.org/abs/2506.10910).

**Long-to-short budgets and penalties**
- Fixed decay:
  - ThinkPrune 4k→3k→2k — [ThinkPrune](https://arxiv.org/abs/2504.01296).
  - Exponential decay 256→87 — [Train Long, Think Short](https://arxiv.org/abs/2508.08940).
  - BudgetThinker 6000→2000, then a mixed phase — [BudgetThinker](https://arxiv.org/abs/2508.17196).
  - SelfBudgeter decays its tolerance 6.0→0.1 — [SelfBudgeter](https://arxiv.org/abs/2505.11274).
- Self-paced or feedback-controlled:
  - CuRLTraC keeps reward at 0.5 or above — [CuRLTraC](https://arxiv.org/abs/2511.02690).
  - A-DLP moves λ with accuracy — [A-DLP](https://arxiv.org/abs/2505.18298).
  - LACONIC uses dual ascent toward a budget — [LACONIC](https://arxiv.org/abs/2602.14468).
  - Short-RL gates the penalty on stable accuracy — [Short-RL](https://arxiv.org/abs/2505.12284).
  - HMPO uses the median correct length — [HMPO](https://arxiv.org/abs/2606.01934).
  - LASER-D re-estimates every 20 steps — [LASER](https://arxiv.org/abs/2505.15612).
- Warm-up: Kimi k1.5 turns the penalty on only after an unpenalized phase, because applying it early slows training — [Kimi k1.5](https://arxiv.org/abs/2501.12599). TLDR does the same — [2505.07961](https://arxiv.org/abs/2505.07961).
- Alternating: Kimi K2.5's Toggle switches every m iterations between a budget phase and a free phase, to avoid "length-overfitting" — [Kimi K2.5](https://arxiv.org/abs/2602.02276).

**Sampled or conditioned budgets** (no schedule; the budget is an input)
- L1 samples targets from U(100, 4000) — [L1](https://arxiv.org/abs/2503.04697).
- HBPO uses 4 budget subgroups — [HBPO](https://arxiv.org/abs/2507.15844).
- AnytimeReasoner samples budgets in {2k…8k} — [AnytimeReasoner](https://arxiv.org/abs/2505.13438).
- Elastic Reasoning trains with a fixed truncated think budget that generalizes to other budgets — [Elastic Reasoning](https://arxiv.org/abs/2505.05315).
- BudgetMix varies agent turn budgets — [BudgetMix](https://arxiv.org/abs/2611.06483).
- Qwen3's thinking budget is not trained. It "emerges naturally" from thinking-mode fusion — [Qwen3](https://arxiv.org/abs/2505.09388).
- Nemotron Nano 2 and 3 Ultra get budget control from SFT on truncated traces — [Nemotron 3 Ultra](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf), [Nano 2](https://arxiv.org/abs/2508.14444).

**Input context and agent horizon**
- QwenLong-L1 uses 20K→60K input with zero-accuracy items carried forward; progressive scaling is said to stabilize KL — [QwenLong-L1](https://arxiv.org/abs/2505.17667).
- QwenLong-L1.5 goes up to 120K input / 50K output — [QwenLong-L1.5](https://arxiv.org/abs/2512.12967).
- TTI raises the horizon 10→30. Short horizons cut episodes too early; long ones wander and make credit noisy — [TTI](https://arxiv.org/abs/2506.07976).
- Elastic Horizon tracks the 90th percentile of successful lengths, and its target can shrink — [Elastic Horizon](https://arxiv.org/abs/2609.07247).

### Inferences
- The best-justified triggers use quantities the reader already logs:
  - the truncation fraction (`overlong/frac_truncated` in `tools/tunix_run.py`)
  - a length percentile (MiniMax)
  - a reward or length plateau
- A rule such as "double the cap when truncation exceeds about 10% for N steps, or when p99 length passes 90% of the cap" combines ScaleRL's warning level with MiniMax's trigger. No paper tests that exact rule.

### Gaps
- MAI-Thinking-1, WebExplorer and DeepScaleR do not state step-level switch points or ablation numbers for their stages.
- The DeepScaleR repository ships 2K and 4K ablation scripts, but I found no published results for them — [README](https://github.com/agentica-project/rllm/tree/deepscaler).

## Key Question 2: Results, compute savings, and short-then-long vs always-long

### Takeaway
Short-first wins, or ties at lower cost, in every controlled comparison on R1-Distill-1.5B or 7B and on small or non-thinking models. Always-long wins on models that already produce long CoT at the target length (Qwen3-4B in POLARIS, GLM-4.5 after 64K SFT). No comparison reports more than one seed, except CuRLTraC (3 runs) and Elastic Horizon (3 seeds).

### Cited Findings
**Short-first better, or equal at lower cost**
- AceReason: starting at 8K beats starting at 16K or 24K. Starting at 24K gives "minimal gains" and much longer training — [AceReason](https://arxiv.org/abs/2505.16400).
- AceReason 1.1: skipping the 8K stage gives 51.8 vs 56.7 — [AceReason 1.1](https://arxiv.org/abs/2506.13284).
- Skywork-OR1: 8K→16K matches fixed 16K at about 60 AIME24 and saves about 100 training hours — [Skywork-OR1](https://arxiv.org/abs/2505.22312).
- FastCuRL reaches DeepScaleR's 43.1 in about 860 steps vs about 1,750 — [FastCuRL](https://arxiv.org/abs/2503.17287).
- DeepScaleR's 8K stage ran on 8 A100s, the later stages on 32 — [DeepScaleR card](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview).
- Demystifying: an 8K context beat 4K and 16K at equal samples (figure only) — [2502.03373](https://arxiv.org/abs/2502.03373).
- e3: training at 8k and extrapolating beat training at 16k; 4k gave no extrapolation (figures) — [e3](https://arxiv.org/abs/2506.09026).
- ThinkPrune: iterative beat one-shot at 1.5B (63.2 vs 61.7 average at about equal length) but not at QwQ-32B — [ThinkPrune](https://arxiv.org/abs/2504.01296).
- Train Long, Think Short: decaying budget beat fixed final budget on GSM8K (86.2 vs 82.7) and MATH500 (43.4 vs 38.8) — [2508.08940](https://arxiv.org/abs/2508.08940).
- CuRLTraC: SVAMP 74% vs 61% when training directly at the target budget — [CuRLTraC](https://arxiv.org/abs/2511.02690).
- TTI: WebVoyager 64.8 vs 59.1 (fixed 10) vs 45.2 (fixed 30) — [TTI](https://arxiv.org/abs/2506.07976).
- Elastic Horizon beats fixed 15/50, TTI and ScalingInter-RL with 3 seeds — [Elastic Horizon](https://arxiv.org/abs/2609.07247).
- MAI-Thinking-1 claims its 8k-start schedule "significantly reduce[d] inference cost". No number is given — [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf).

**Always-long better**
- POLARIS on Qwen3-4B: a 24K start caused a "drastic performance drop" that was "irreversible", even with under 15% clipping. A 40K start rose steadily — [POLARIS](https://hkunlp.github.io/blog/2025/Polaris/).
- GLM-4.5 chose single-stage 64K because short stages made the model "unlearn" long outputs. Numbers are in a figure only — [GLM-4.5](https://arxiv.org/abs/2508.06471).
- Tongyi DeepResearch: 64K reached the highest reward among 32/48/64K, and under 32K response length shrank — [Tongyi DR](https://arxiv.org/abs/2510.24701).
- ScaleRL: a 32k cap progressed more slowly early but reached a higher fitted asymptote than about 14k — [ScaleRL](https://arxiv.org/abs/2510.13786).

**Effects of length at stage changes**
- R1-Zero: performance and length "jump" at the 8.2k-step switch — [DeepSeek-R1](https://arxiv.org/abs/2501.12948).
- MiniMax M1-80k vs M1-40k: AIME24 86.0 vs 83.3, but OpenAI-MRCR 128k 73.4 vs 76.1 and TAU-retail 63.5 vs 67.8 — [MiniMax-M1](https://arxiv.org/abs/2506.13585).

**Compression results** (long to short)
- Typical 1.5B results are −33% to −77% tokens at accuracy within about 2 points:
  - [DLER](https://arxiv.org/abs/2510.15110) −77%.
  - [ShorterBetter](https://arxiv.org/abs/2504.21370) −77.6%.
  - [HBPO](https://arxiv.org/abs/2507.15844) −60.6% with +3.1.
  - [A-DLP](https://arxiv.org/abs/2505.18298) more than −50%.
- Kimi K2.5's Toggle cuts 25–30% at "negligible" cost — [Kimi K2.5](https://arxiv.org/abs/2602.02276).

### Inferences
- The split follows one variable: how long the starting policy's correct answers are, relative to the short cap.
  - R1-Distill-1.5B writes very long wrong answers. A short cap prunes waste: DeepScaleR's 8K stage was about 42% clipped, yet still helped.
  - Qwen3-4B thinking and GLM-4.5 after 64K SFT need long traces even for correct answers. A short cap then punishes correct reasoning and trains it away.
- That is my reading of the evidence. No paper varies the starting length directly.

### Gaps
- No multi-seed, compute-matched short-then-long vs always-long comparison exists for maximum response length.
- Several key ablations are figure-only, so I could not extract the numbers: AceReason, e3, GLM-4.5, QwenLong-L1.

## Key Question 3: Pitfalls

### Takeaway
The recurring failures are:
- negative-reward truncation that shrinks reasoning or causes garbled tails (with masking as the opposite failure);
- length explosion with repetition;
- entropy collapse at short caps or under length penalties;
- reward hacking of length rewards;
- verifiers that score truncated text as correct;
- normalization biases that couple length to advantage.

### Cited Findings
**Truncation as a negative reward vs masking**
- Penalize truncation (masking backfires):
  - Masking truncated samples at 8K raised the truncation share steadily ("reward hacking"). The authors kept the penalty — [Skywork-OR1](https://arxiv.org/abs/2505.22312).
  - Overlong filtering "yields no benefits" and increased the overlong share — [rStar2-Agent](https://arxiv.org/abs/2508.20722).
- Mask, at least at short caps:
  - Overlong filtering raised AIME24 from 30 to 36 — [DAPO](https://arxiv.org/abs/2503.14476).
  - It helps at 8K, is neutral at 24K, and hurts at 32K — [AceReason 1.1](https://arxiv.org/abs/2506.13284). It helps at 8k and much less at 20k — [Tricks or Traps](https://arxiv.org/abs/2508.08221).
  - The overlong penalty cut JustRL's plateau from 55 to 50 and collapsed entropy from 1.2–1.4 to 0.5–0.6 — [JustRL](https://arxiv.org/abs/2512.16649).
- MiniMax-M1: negative samples hit the cap first, and the resulting large late-sequence negative gradients caused "pattern collapse". Fixes: stop when 3,000 consecutive tokens each have probability above 0.99, mix sample-level and token-level normalization, and lower the clip thresholds — [MiniMax-M1](https://arxiv.org/abs/2506.13585).
- Early in DLER, about half of prompts had all 16 rollouts truncated. The fix was batch-wise normalization plus dynamic sampling — [DLER](https://arxiv.org/abs/2510.15110). LASER saw over 45% truncation at a 4K limit and −9.7 AIME — [LASER](https://arxiv.org/abs/2505.15612).
- Truncated text can still score as correct:
  - A judge rewarded 241 of 242 truncated responses — [open-instruct #2125](https://github.com/allenai/open-instruct/pull/2125).
  - Weak models keep writing after a correct answer until truncation — [Tricks or Traps](https://arxiv.org/abs/2508.08221).

**Length explosion and repetition**
- With a +1 reward, length rose to the 16K limit and accuracy fell; Llama repeated text to hack length — [Demystifying](https://arxiv.org/abs/2502.03373).
- ProRL saw a length spike with no EOS — [ProRL](https://arxiv.org/abs/2505.24864).
- Over 60% of 1.5B failures are repetition — [TLDR](https://arxiv.org/abs/2505.07961).
- Wrong answers grow faster than right ones — [Phi-4-reasoning](https://arxiv.org/abs/2504.21318). Length growth comes from negative rewards on unsolvable problems — [Concise reasoning](https://arxiv.org/abs/2504.05185).
- A linear length reward reached 52.9% truncation by step 54 — [2505.19439](https://arxiv.org/abs/2505.19439).
- Agents: loops are never penalized when overlong trajectories are dropped — [Nebius](https://arxiv.org/abs/2508.03501), [DeepSWE](https://www.together.ai/blog/deepswe). Nemotron 3 Ultra masks turn-limit hits — [Nemotron 3 Ultra](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf).

**Entropy collapse around caps and stages**
- Fast entropy collapse in single-stage runs at 4–12K, stable at 16K+; DeepScaleR's entropy collapsed at 24K — [FastCuRL](https://arxiv.org/abs/2503.17287).
- Single-stage long-context RL collapses entropy — [QwenLong-L1](https://arxiv.org/abs/2505.17667). Over-clipping collapses it around steps 30–40 — [QwenLong-L1.5](https://arxiv.org/abs/2512.12967).
- POLARIS raises temperature by 0.05 per stage when entropy dips. Its collapse zone for Qwen3-4B starts around T=1.55 — [POLARIS](https://hkunlp.github.io/blog/2025/Polaris/).
- Irreversible drops after a short stage — [POLARIS](https://hkunlp.github.io/blog/2025/Polaris/), [GLM-4.5](https://arxiv.org/abs/2508.06471).
- Masking incorrect rollouts makes entropy "explode after 400 steps"; staleness 16 causes an entropy surge — [2602.20945](https://arxiv.org/abs/2602.20945).

**Length-reward hacking and collapse under penalties**
- Collapse under static or additive penalties:
  - −89.9% length, −13.42 accuracy — [GRPO-λ](https://arxiv.org/abs/2505.18086).
  - Collapse around step 100 — [A-DLP](https://arxiv.org/abs/2505.18298).
  - L1's additive reward collapses — [L1](https://arxiv.org/abs/2503.04697).
  - Outputs under 10 tokens — [LACONIC](https://arxiv.org/abs/2602.14468).
  - Shortening collapse at 0.5B — [Memory-R1](https://arxiv.org/abs/2504.02273).
- Hacked tolerances and rewards:
  - A fixed loose α gets hacked — [SelfBudgeter](https://arxiv.org/abs/2505.11274).
  - An additive variant is hacked — [HMPO](https://arxiv.org/abs/2606.01934).
  - Guessing and empty think tags — [ConciseR](https://arxiv.org/abs/2505.21178).
- Training only on hard prompts under a length reward is a "catastrophic failure" — [2602.20945](https://arxiv.org/abs/2602.20945).

**Interaction with GRPO normalization**
- Per-response length normalization favors long wrong answers — [Dr. GRPO](https://arxiv.org/abs/2503.20783).
- GRPO-style std normalization makes length drops independent of α — [Arora & Zanette](https://arxiv.org/abs/2502.04463).
- Per-prompt normalization is biased under truncation — [DLER](https://arxiv.org/abs/2510.15110).
- Sample-averaged loss lets gibberish in long samples go unpunished — [DAPO](https://arxiv.org/abs/2503.14476).
- Sequence-level normalization causes length collapse — [LUSPO](https://arxiv.org/abs/2602.05261).
- GRPO and the token-level loss produce the negative-sample imbalance — [MiniMax-M1](https://arxiv.org/abs/2506.13585).
- PPO's per-token KL reward "may implicitly penalize the length" — [DeepSeek-R1](https://arxiv.org/abs/2501.12948).
- For PPO, length-adaptive GAE λ mattered: removing it took AIME24 from 60 to 45 — [VAPO](https://arxiv.org/abs/2504.05118).

**Stage boundaries and off-policy effects**
- Longer stages raise off-policiness in asynchronous RL, so LR was lowered — [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf).
- Large-budget accuracy dips during small-budget stages — [BudgetThinker](https://arxiv.org/abs/2508.17196).
- A short-length warm-up stage dips at first — [AceReason](https://arxiv.org/abs/2505.16400), [AceReason 1.1](https://arxiv.org/abs/2506.13284).

### Inferences
- The masking-vs-penalty conflict resolves by regime, which is my synthesis. At a cap well below the policy's natural length, masking removes the only pressure against running long, and truncation creeps up. Near or above the natural length, the penalty mostly hits correct-but-long reasoning, and masking or filtering is safer.
- The reader's own code comment records the second failure on Countdown under Dr. GRPO: truncated failures "steadily shorte[n] the reasoning until the policy answers before it has found a solution" (`tools/tunix_run.py`, `OVERLONG_FILTER`).

### Gaps
- No paper measures entropy specifically at the step where the cap changes. POLARIS and FastCuRL describe it qualitatively.

## Key Question 4: Replication status

### Takeaway
No length schedule has been independently replicated under controlled conditions. Schedules are reused as defaults (DeepScaleR's 8K start) and contradicted by other labs on other base models. The best-replicated finding is the conditional effect of overlong filtering, which six groups measured with consistent direction by cap.

### Cited Findings
- DeepScaleR's short start was reused in FastCuRL, DeepCoder (16K→32K), AceReason and TACLer — [FastCuRL](https://arxiv.org/abs/2503.17287), [DeepCoder](https://together.ai/blog/deepcoder), [AceReason](https://arxiv.org/abs/2505.16400), [TACLer](https://arxiv.org/abs/2601.21711).
- POLARIS on Qwen3-4B and GLM-4.5 contradict it — [POLARIS](https://hkunlp.github.io/blog/2025/Polaris/), [GLM-4.5](https://arxiv.org/abs/2508.06471). DeepScaleR's own per-stage numbers are inconsistent on its card — [DeepScaleR card](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview).
- L1 was reproduced at 1.5B and 7B by INTELLECT-2, but length control was "never learned" at QwQ-32B — [INTELLECT-2](https://arxiv.org/abs/2505.07291). L1 is a common baseline: in Elastic Reasoning, ALP, LACONIC and DLER — [Elastic](https://arxiv.org/abs/2505.05315), [LACONIC](https://arxiv.org/abs/2602.14468).
- ThinkPrune's iterative advantage did not replicate at 32B in its own paper — [ThinkPrune](https://arxiv.org/abs/2504.01296).
- Overlong filtering effects in the same direction by cap:
  - [DAPO](https://arxiv.org/abs/2503.14476): helps.
  - [AceReason 1.1](https://arxiv.org/abs/2506.13284) and [Tricks or Traps](https://arxiv.org/abs/2508.08221): help at short caps, fade at long caps.
  - [Skywork](https://arxiv.org/abs/2505.22312), [rStar2](https://arxiv.org/abs/2508.20722) and [JustRL](https://arxiv.org/abs/2512.16649): no gain or worse.
- Turn schedules: Elastic Horizon reimplements TTI and ScalingInter-RL as baselines and beats both — [Elastic Horizon](https://arxiv.org/abs/2609.07247).
- Internal inconsistencies to watch:
  - BACR's headline numbers do not match its tables — [BACR](https://arxiv.org/abs/2604.19780).
  - ALP's abstract and equation disagree — [ALP](https://arxiv.org/abs/2506.05256).
  - MemAgent's abstract says under 5% in one version and under 10% in another — [MemAgent](https://arxiv.org/abs/2507.02259).
  - FastCuRL's "50.5% longer" claim is inconsistent — [FastCuRL](https://arxiv.org/abs/2503.17287).
- Seeds: L1 used 16 eval seeds; Arora & Zanette, SelfBudgeter, CuRLTraC, LongR and Elastic Horizon used 3 seeds or runs; Demystifying used at least 4 eval seeds. Every other paper I read reports a single run.

### Inferences
- Treat stage-length gains of a few AIME points as within run-to-run noise. The earlier census found a four-seed SD of 11 to 22 points on Countdown for curricula ([ClosedLoopGaussian](https://arxiv.org/abs/2610.39056)). No length paper reports a comparable spread.

### Gaps
- I found no reproduction of MiniMax-M1's p99 trigger, Kimi's Toggle or MAI's coupled penalty by any outside group.

## Key Question 5: Small models (under 2B) and fit for Tunix GRPO/PPO on Countdown with Qwen3-0.6B

### Takeaway
Results at small scale exist mostly for R1-Distill-1.5B, plus a handful on Qwen3-0.6B and 1.7B:
- Qwen3-0.6B gains a lot from RL at a fixed 8k cap that equals the target length (AIME25 13.33 → 24.58).
- Qwen3-1.7B extrapolates best from 8k training.
- On Countdown, e3 found a short-to-long budget paired with harder problems (256 → 1024 tokens) beat budget-only and no curriculum.
- Short caps applied to thinking-mode Qwen3 can cause irreversible damage at 4B.
- NO-THINK RL gains on Qwen3 at 1.7B and above largely reactivate THINK mode.

### Cited Findings
**Small-model evidence**
- Qwen3-0.6B, L_R=L_T=8k with N=24 on easy prompts: AIME25 Mean@8 13.33 → 24.58, length 14.9k → 8.9k. Qwen3-1.7B at 10k: 35.00 → 38.75, 17.7k → 11.2k. Single run — [2602.20945](https://arxiv.org/abs/2602.20945).
- Qwen3-1.7B: 8k training extrapolates best; 4k gives no gains from 8k to 32k; 16k is harder to optimize. AIME25 35.5 → 43.8 — [e3](https://arxiv.org/abs/2506.09026).
- Countdown with Llama3.2-3B: stage 1 trains 3–4-number problems at 256 tokens; stage 2 trains 7-number problems at 1024. Training budgets of 512 to 2048 were tested, and 2048 only "marginally improves" over 1024 — [e3](https://arxiv.org/abs/2506.09026).
- Qwen3-1.7B: length penalties do not beat the unpenalized token-averaged baseline — [2602.09591](https://arxiv.org/abs/2602.09591).
- NO-THINK GRPO on Qwen3-1.7B/4B/8B: gains are mainly "thinking leakage", and responses grow longer — [Thinking Leakage](https://arxiv.org/abs/2610.14270).
- Qwen's own 0.6B and 1.7B were made by distillation, not RL. Their thinking budget is an untrained emergent behavior — [Qwen3](https://arxiv.org/abs/2505.09388).
- At 0.5B, small caps (200/300 tokens) produce both lengthening and shortening collapse, depending on the reward — [Memory-R1](https://arxiv.org/abs/2504.02273). In SimpleRL-Zoo, Qwen2.5-0.5B learned with clip ratio under 5%, and longer did not mean more reflection — [SimpleRL-Zoo](https://arxiv.org/abs/2503.18892).
- At 1.5B, a 4K cap truncates hard problems, and degradation starts after 150–200 steps — [Open-RS](https://arxiv.org/abs/2503.16219). Models of 3B or less do not consistently benefit from long CoT — [2502.12143](https://arxiv.org/abs/2502.12143).
- Agents at 1.7B: long horizons collapse catastrophically, and moderate horizons transfer to longer ones — [2605.02572](https://arxiv.org/abs/2605.02572). A staged reward curriculum helps at 1.5B and 3B but not at 7B — [2603.21972](https://arxiv.org/abs/2603.21972).
- Hybrid mode: vanilla GRPO on think/no-think control tokens collapses to one mode early — [Thinkless](https://arxiv.org/abs/2505.13379). TACLer trains hybrid modes at 8K on R1-Distill-1.5B — [TACLer](https://arxiv.org/abs/2601.21711).

**Reader's setup, from the repository at commit 45e5ad6**
- GRPO uses Dr. GRPO advantages with `loss_agg_mode: "sequence-mean-token-scale"`: per-sequence token sums divided by a constant, the maximum generation length (`configs/tunix/grpo.yaml`).
- With PACK=1, that constant is `PACK_NORM`, the completion cap set at launch (`tools/tunix_run.py`).
- `LEN_SCHEDULE` already changes `max_tokens_to_generate` per step, currently "for profiling" (`scripts/tunix/train.sh`, `tools/tunix_run.py`).
- `OVERLONG_FILTER=1` zeroes advantages of rollouts without EOS and logs `overlong/frac_truncated`.
- PPO runs with β=0 and γ=λ=1 (`configs/tunix/ppo.yaml`).

### Inferences
These are my recommendations, not tested results.
- **Non-thinking Countdown.** Answers are short. Censused runs used 192 to 4096 tokens, and e3 used 256 then 1024. A cheap first experiment: start at 256–512 for 3–4 numbers, then 1024 with harder numbers, using the e3 doubling rule (keep doubling while the gain exceeds 1.2×). `LEN_SCHEDULE` plus a difficulty change would implement it.
- **Thinking mode (`COUNTDOWN_THINKING=1`).**
  - Qwen3-0.6B's natural thinking length is long: about 14.9k tokens on AIME25 per 2602.20945, likely less on Countdown.
  - POLARIS and GLM-4.5 suggest not starting far below the policy's natural correct-answer length. Measure the length distribution of correct untrained rollouts first, and start the cap at or above its upper percentiles.
  - 2602.20945's success at 8k for 0.6B used cap equal to target on easy prompts. That argues for a moderate fixed cap over an aggressive short start.
- **Keep the loss normalizer fixed across stages.** Under "sequence-mean-token-scale", the per-token gradient scales as 1/cap. If a stage change also changes the normalizer, gradient magnitude jumps by the cap ratio, for example halving at 4k→8k.
  - With PACK=1 the normalizer is fixed at launch, which is safe: `LEN_SCHEDULE` sets MAX_TOKENS to the largest cap.
  - In unpacked runs the row width changes per cap, so this effect could appear.
  - MAI's ℓ_max-normalized penalty shows the same coupling, in that case on purpose.
- **Truncation policy by stage.** Literature suggests a penalty (no filter) at caps well below natural length, and `OVERLONG_FILTER=1` near or above it (AceReason 1.1, Skywork, Tricks or Traps). The reader's own Countdown observation supports filtering in the thinking regime.
  - Log `frac_truncated` and treat more than 10% as an alarm (ScaleRL).
  - MiniMax's p99-length trigger is a natural rule for when to double.
- **Verifier on truncated thinking.** Make sure a Countdown `<answer>` or an expression that appears inside an unfinished `<think>` cannot earn reward (open-instruct #2125, Tricks or Traps).
- **PPO.** The KL-length coupling noted in R1 does not apply at β=0. VAPO suggests λ=1 is the safe choice for long sequences. Under a learned critic, truncated rollouts are a value-target problem rather than an advantage-normalization one. No paper tests length curricula with PPO at small scale.
- **Hybrid mode.** If both modes are trained, NO-THINK gains may be thinking leakage that lengthens responses (2610.14270), so log length per mode. Decoupling the mode token's advantage (Thinkless) avoids early mode collapse.
- **Cost.** Short early caps cut rollout time roughly in proportion to truncated tokens. They also let `PACK_BUDGET` hold more sequences. Savings reported elsewhere are about 100 h on 7B (Skywork) and 8 vs 32 GPUs (DeepScaleR stage 1).

### Gaps
- There is no published length or budget curriculum on Qwen3-0.6B, on hybrid thinking at under 2B, or on Countdown in thinking mode.
- There is no small-model PPO length-schedule study.
- e3's Countdown numbers and its Appendix D study were not recoverable from the text I read.
