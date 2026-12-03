# Offline data filtering, difficulty scheduling, static curricula, and domain-mixture scheduling for RL post-training of LLMs (through 7 November 2026)

## Scope, read depth, and coverage limits

### Takeaway
These notes add 50-odd methods and analyses that the earlier census lacked. Methods already in that census appear only as "(in census)" one-liners, and only where I found a new field. Most numbers are the authors' own, from single runs, and unreplicated.

### Cited Findings
**Scope**
- In scope: methods that decide, before training or between stages, which prompts, difficulty bands, or domains to use and in what order. Also analyses of whether such ordering helps.
- Out of scope, covered by other researchers: online per-batch prompt selection; hint and partial-solution curricula; length and context curricula; whole open-weight technical reports. A few online papers appear only as boundary cases, or for one finding about static filters (LILO, Fade, Learning-Zone Energy).
- Methods already in the census at `goal_selection_curricula_census.md` are not re-described. These include E2H, AdaRFT, Light-R1, SEC, DUMP, TAC, Rethinking E2H, Step Harder, ClosedLoopGaussian, Bauer et al., Online Difficulty Filtering, and MoPPS.

**Read-depth tags used below**
- **[FT]**: full text. I read the arXiv HTML (or the blog) through the fetch tool's summarizer, which pulls sections and tables. Where the page was truncated, "partial" says so. Figure-only results are not captured.
- **[Abs]**: arXiv abstract page only.
- **[Sec]**: secondary. Search-engine summary, dataset card, or third-party page only. These are the weakest numbers.

**Coverage limits**
- The arXiv export API returned HTTP 429 or timed out on all five attempts, with exponential backoff from 15 s to 240 s. So there was no API sweep. Discovery used 25 web searches plus citation leads, and papers were then read through arxiv.org/abs and /html pages.
- I did not use Semantic Scholar.
- The DeepScaleR Notion post returned an empty page. Its curation is taken from the Hugging Face dataset card.
- [Fade, 2611.03625](https://arxiv.org/html/2611.03625) and [GIST, 2611.06395](https://arxiv.org/abs/2611.06395) are dated 4 November 2026. Very recent work beyond these is likely missed.

### Inferences
- Recall is good for named recipes and multi-domain studies, and weaker for 2026 data-selection preprints that use unusual vocabulary.

### Gaps
- No Semantic Scholar citation sweep. Follow-ups that cite LIMR, 1-shot RLVR, or Polaris may be missed.

## Census table (methods new to this census)

### Takeaway
Signals fall into six families:
- Base-model pass rate at k samples (most common; k from 5 to 128).
- Model confidence or uncertainty from a single pass.
- Training-trajectory statistics: LIMR's reward curve, 1-shot's accuracy variance, Aperture's probe run.
- Gradient influence or alignment: CROPI, LearnAlign, DEPO.
- LLM- or human-rated difficulty: Kimi grade labels, DeepMath GPT-4o ratings.
- Domain-level transfer measurements: Omni-Thinker backward transfer, MoDoMoDo surrogate.

### Cited Findings
**A. Pass-rate filtering recipes and difficulty-band studies**

| Method | What is selected | Signal; samples per problem | Band kept | Headline result | Seeds | Read |
|---|---|---|---|---|---|---|
| [Kimi k1.5, 2501.12599](https://arxiv.org/html/2501.12599) | Prompts; then curriculum and prioritized sampling | SFT-model pass rate, 10 samples at high temperature; no-CoT guess within 8 tries marks a prompt hackable | Drops hackable, multiple-choice, true/false, and proof prompts; samples ∝ (1 − s_i) | Curriculum "significantly enhances" (figure only) | Not stated | FT, partial |
| [Polaris, blog](https://hkunlp.github.io/blog/2025/Polaris/) | Prompts; removes some between phases | Policy pass rate, 8 rollouts at T=0.6 | Drop 8/8; aim for a mirrored-J histogram; drop acc > 0.9 after each phase | Qwen3-4B AIME24/25: 73.8/65.6 → 81.2/79.4 | Not stated | FT |
| [Skywork-OR1, 2505.22312](https://arxiv.org/html/2505.22312) | Prompts, per model; removes some between stages | Pass rate of each target model, 16 (math) or 8 (code) at T=1.0, 32K | 0 < p < 1; at each new stage drop prompts at p=1 in the previous stage | 32B AIME24/25 82.2/73.3; filtering not ablated numerically | Not stated | FT, partial |
| [INTELLECT-2, 2505.07291](https://arxiv.org/html/2505.07291) | Prompts | Pass@8 of R1-Distill-7B | 1 to 4 of 8, i.e. [0.125, 0.5] | Reward "barely improved" unfiltered vs "significantly" filtered (figure only) | Not stated | FT, partial |
| [AceReason-Nemotron, 2505.16400](https://arxiv.org/html/2505.16400) | Math prompts by band; math then code stages | 7B pass rate over 16; R1 over 8 to remove unsolvable | Hard set: solved ≤ 6/16 | 7B AIME24/25: full 63.3/51.1, easy 64.4/50.8, medium 65.3/51.9, hard 65.9/52.5 | Not stated | FT |
| [Difficulty-aware staged RL, 2504.00829](https://arxiv.org/html/2504.00829v1) | Difficulty levels from a model ladder; stages | Pass rates of R1-Distill 1.5B, 7B, 32B, and R1 | L1: 0 < p_1.5B < 1 trained best; L3 (32B fails) slowed convergence | 1.5B AIME24 42.3, MATH500 89.5 | Not stated | FT |
| [Hard Examples, 2508.14094](https://arxiv.org/html/2508.14094v4) | 10% of pool by difficulty | Base pass rate, K=5 (GSM8K) or 10 (BBH), T=1 | Hardest 10% | GSM8K Qwen3-14B: hard +39.42 vs easy +8.26, random +34.87 | None | FT |
| [NebulaExp-8B, 2606.26671](https://arxiv.org/html/2606.26671) | Pass-rate band ablation | SFT-model pass rate, 5 rollouts (2 for code) | Compares bands | All 59.89; (0,1) 60.24; [0.5,1) 59.44; (0,0.5) 60.74; easy→hard 60.41 | Not stated | FT, partial |
| [sGPO, 2606.08854](https://arxiv.org/html/2606.08854v1) | Band, group size, and E2H phases from one profile | N=8 profile at the initial policy | 0 < p ≤ 0.75, plus 10% of p=0 prompts | 2.5 to 3.1x less compute vs DAPO; no E2H: AIME24 31.0 → 29.6; re-profiling → about 25 | Not stated | FT |
| [SimpleRL-Zoo, 2503.18892](https://arxiv.org/html/2503.18892) | Difficulty tier per base model | Human level (GSM8K, MATH levels) | Easy for Llama-3.1-8B, Mistral-7B, DeepSeek-Math-7B; hard for most Qwen | Mismatch causes collapse (weak models) or shrinking length (Qwen) | Not stated | FT |
| [Motif-2-12.7B, 2512.11463](https://arxiv.org/pdf/2512.11463) | Prompts | Precomputed Qwen-30B rate, then own rate, n=5 | (0, 0.8] | Not captured | Not captured | Sec |
| [AM-Thinking-v1, 2505.08311](https://arxiv.org/pdf/2505.08311) | Prompts | SFT-model pass rate | Strictly 0 < p < 1 | Not captured | Not captured | Sec |
| [Big-Math, 2502.17387](https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified) | Dataset with metadata | `llama8b_solve_rate` over 64 rollouts | Drops problems unsolved by 8 Llama-405B and 64 Llama-8B rollouts | 251K problems | n/a | Sec (dataset card) |
| [DeepMath-103K, 2504.11456](https://arxiv.org/html/2504.11456v2) | Dataset with metadata | GPT-4o difficulty rating, AoPS scale, mean of 6 queries | Levels 3 to 10; 95K at 5 to 10 | n/a | n/a | Sec |

**B. Data selection by learning dynamics, influence, or uncertainty**

| Method | What is selected | Signal | Data kept | Headline result | Seeds | Read |
|---|---|---|---|---|---|---|
| [LIMR, 2502.11886](https://arxiv.org/html/2502.11886) | Subset of MATH (8,523) | Per-sample reward curve vs mean curve (LIM score > 0.6); needs a full training run | 1,389 (16%) | Qwen2.5-Math-7B PPO avg: full 57.0, LIMR 58.1, random 49.4 | Not stated | FT |
| [1-shot RLVR, 2504.20571](https://arxiv.org/html/2504.20571) | One or a few examples | Historical variance of training accuracy over a 500-step run on 1,209 examples | 1 | Qwen2.5-Math-1.5B MATH500: 36.0 → 73.6 (equals 1.2K set) | No error bars | FT, partial |
| [LILO, 2502.12272](https://arxiv.org/abs/2502.12272) | Prompts with high success variance | p(1 − p) | Prioritized | "Consistently boosts" across PPO and VinePPO | Not captured | Abs (online-leaning) |
| [UFO-RL, 2505.12457](https://arxiv.org/html/2505.12457v1) | 10% "mid-confidence" | Mean token log-prob of one greedy answer; score 1 − (s − μ)² | 10% | Qwen2.5-3B (GSM8K-trained) MATH500: full 66.20, random 65.84, UFO 67.40; 11 to 16x less training time | Random subset averaged over 5 | FT |
| [LearnAlign, 2506.11480](https://arxiv.org/abs/2506.11480) | Learnable, representative subset | Gradient alignment weighted by success rate | Up to 1,000 fewer points | GSM8K 77.5 vs 77.0 full | Not captured | Abs |
| [DEPO (data), 2509.01321](https://arxiv.org/abs/2509.01321) | Offline subset, then online explorability filter | Diversity + influence + difficulty | 20% | 1.85x (AIME24), 1.66x (AIME25) faster than full GRPO | Not captured | Abs |
| [CROPI, 2510.26491](https://arxiv.org/html/2510.26491v2) | Top 10% per phase, rescored each phase | Off-policy influence from base-model rollouts, sparse random projection | 10% per phase | 1.5B: 2.66x step speedup, 2.16x including selection | Not stated | FT |
| [Uncertainty consistency, 2601.22595](https://arxiv.org/abs/2601.22595) | Queries (active learning) | Point-biserial correlation of subjective vs objective uncertainty | 30% | Reaches full-data performance | Not captured | Abs |
| [SHIFT, 2605.28631](https://arxiv.org/abs/2605.28631) | Tiny subsets, label-free | Hidden-state shift over one greedy rollout, plus weighted CoreSet | Ultra-low budget (a search snippet said 2%) | Beats training-free baselines; no number in abstract | Not captured | Abs (ICML 2026) |
| [SPaRFT, 2508.05015](https://arxiv.org/html/2508.05015v1) | About 100 examples from clusters; bandit over clusters | Embedding + pass rate over 128 samples from Qwen2.5-Math-7B | ≤100 | Qwen3-0.6B MATH500 78.0 ± 1.3 vs 75.9 next best | 3 seeds, std | FT |
| [Aperture, 2610.25325](https://arxiv.org/html/2610.25325) | Static prompt weights | Probe GRPO run (512 prompts, 6 epochs); split probability × drop in all-wrong rate | Weighted, mixed with uniform | Qwen3-1.7B math 0.377 → 0.395; live groups 45.8% → 60.7% | 3 seeds | FT, partial |
| [ThinkLite-VL, 2504.07934](https://arxiv.org/abs/2504.07934) | Hard but solvable VLM samples | MCTS iterations needed to solve | 11K of 70K (7B) | 7B +7% average over 8 benchmarks | Not captured | Abs |
| [EasyRL, 2604.18639](https://arxiv.org/abs/2604.18639) | Easy labeled data first, then pseudo-labeled harder data | Uncertainty and consistency | 10% of easy labels | Beats baselines; no number in abstract | Not captured | Abs |
| [DE-Venus, 2609.03324](https://arxiv.org/abs/2609.03324) | Framework with 7 selection and supervision methods | Label-free signals | 10% of labels or 13% of data | 63 to 75% fewer convergence steps in business settings | Not captured | Abs |
| [GIST, 2611.06395](https://arxiv.org/abs/2611.06395) | Responses and tokens in offline RLVR | Gibbs-target KL gap | 66.6% fewer tokens | Beats 7 baselines on Qwen3-0.6B GSM8K | Not captured | Abs |
| [ZPD Detector, 2601.10986](https://www.arxiv.org/abs/2601.10986) | Samples matched to IRT ability | IRT ability-difficulty match | n/a | General LLM data selection, not shown to be RL | Not captured | Sec |

**C. Domain mixing and domain ordering**

| Method | What is chosen | Signal | Headline result | Seeds | Read |
|---|---|---|---|---|---|
| [MoDoMoDo, 2505.24871](https://arxiv.org/html/2505.24871v2) | Mixture weights over 5 VLM datasets | Quadratic surrogate fit on 11 seed mixtures | Qwen2-VL-2B out-of-domain: uniform 0.461, best 0.510 | 1 seed (4242) | FT |
| [Guru, 2506.14965](https://arxiv.org/html/2506.14965) | 92K, 6 domains, filtered by difficulty | Weak (Qwen2.5-7B-Instruct) and strong (Qwen3-30B MoE) pass rates over 16 | Guru-7B 43.29, -32B 54.24 (17-benchmark average) | Not stated | FT, partial |
| [Can One Domain Help Others, 2507.17512](https://arxiv.org/html/2507.17512v1) | Math, code, puzzle combinations | Ablation | Base + Countdown: math avg 22.48 → 52.38, code avg 67.46 → 29.59 | Single runs | FT |
| [Omni-Thinker, 2507.14783](https://arxiv.org/html/2507.14783) | Domain order | Backward-transfer matrix; Linear Ordering Problem | Curriculum vs joint (Qwen2.5-7B-Instruct): math 60.4 vs 54.8, coding 35.4 vs 32.1 | Std given, seeds not | FT |
| [Nemotron-Cascade, 2512.13607](https://arxiv.org/html/2512.13607v1) | Sequential domains: RLHF → IF → math → code → SWE | Design principle, general to specialized | 14B LCB v5 77.5; "rarely degrade" earlier domains | Not stated | FT, partial |
| [Nemotron-Cascade 2, 2603.19220](https://arxiv.org/abs/2603.19220) | Cascade plus multi-domain on-policy distillation | Best intermediate teacher per domain | Recovers regressions (no number in abstract) | n/a | Abs |
| [Local perturbation theory, 2606.02398](https://arxiv.org/html/2606.02398v1) | Sequential order with a final refresh | Theory: shared conflict subspace | Math 66.49 → 57.66 after QA and CW; Re-Math 66.04; average 66.39 vs JT 65.62 | Not stated | FT, partial |
| [Modular Gradient Surgery, 2602.02301](https://arxiv.org/html/2602.02301) | Sequential vs mixed vs per-module surgery | Gradient conflict | Qwen total: mixing 40.4, MGS 44.9; Math→Chat ends 9.6 below Chat-only on Chat | Single runs | FT, partial |
| [Fusion paradigms, 2608.27409](https://arxiv.org/html/2608.27409v1) | Merge vs Mix RL vs multi-teacher distillation | Domain proportions | 8B: experts 53.75, Mix RL 54.58, Merge 53.69, MOPD 53.19 | Not stated | FT |
| [To Mix or To Merge, 2602.12566](https://arxiv.org/abs/2602.12566) | Mixed vs merged | n/a | "Small mutual interferences"; reasoning domains synergize | n/a | Abs (COLM 2026) |
| [CARE-RL, 2606.00609](https://arxiv.org/html/2606.00609v1) | IF→Math→Chat vs IF→Chat→Math, plus projection | Capability protection | Total average 47.9 (Qwen2.5-7B), 50.7 (Qwen3-4B) | n/a | Sec |
| [CGPO, ICLR 2026](https://iclr.cc/virtual/2026/poster/10009536) | Serial per-domain updates in random order with curvature | Cross-domain curvature | 3B: joint 49.04, FAMO 49.01, CGPO 50.42 | n/a | Sec |
| [Apriel-Reasoner, 2604.02007](https://arxiv.org/abs/2604.02007) | Adaptive sampler holding target domain ratios under async RL | Rollout-length skew | 30 to 50% shorter traces | n/a | Sec |
| [AES/HDC, 2608.03571](https://arxiv.org/abs/2608.03571) | Environment set and two-level difficulty curriculum, multimodal agents | Ability-aware diversity | No number in abstract | n/a | Abs |
| [Math transfer study, 2507.00432](https://arxiv.org/abs/2507.00432) | Math-only RL vs SFT on Qwen3-14B | Transfer analysis | RL generalizes across domains; SFT drifts | n/a | Abs |

**D. Analyses and negative or mixed results on ordering**

| Study | Finding | Read |
|---|---|---|
| [Reasoning Depth study, 2605.26934](https://arxiv.org/html/2605.26934v1) | Fixed 220K-task budget, 107M model: uniform > 3-block E2H > many-block E2H | FT, partial |
| [Logic-RL, 2502.14768](https://arxiv.org/html/2502.14768) | K&K 3 to 7 people: curriculum "slightly higher" mid-training, negligible early; necessity "not conclusively supported" | FT, section |
| [NebulaExp-8B, 2606.26671](https://arxiv.org/html/2606.26671) | Easy→hard 60.41 < hard-only 60.74 | FT, partial |
| [sGPO, 2606.08854](https://arxiv.org/html/2606.08854v1) | E2H phases +1.4 on AIME24; refreshed profile hurts | FT |
| [Curriculum as Transport, 2609.09099](https://arxiv.org/abs/2609.09099) | Synthetic suite, 12 tasks: E2H helps hard levels "beyond what matched exposure explains"; context-dependent. Not shown to be LLM RL | Abs |
| [Interplay of pre-, mid-training and RL, 2512.07783](https://arxiv.org/abs/2512.07783) | RL gains come only at the edge of competence; +42% pass@128 reported in summaries | Sec |
| [Spurious Rewards, 2506.10947](https://arxiv.org/abs/2506.10947) | Qwen2.5-Math-7B gains +21.4 MATH500 with random rewards (vs +29.1 true); not Llama3 or OLMo2 | Abs |
| [Fade, 2611.03625](https://arxiv.org/html/2611.03625) | Absolute pass rate decorrelates in about 100 GRPO steps; relative order holds for hundreds | FT, partial |

**E. "(in census)" entries with new fields only**
- **AdaRFT (in census)**: independently re-run as a baseline by SPaRFT on Qwen3-0.6B over 3 seeds. GSM8K 78.9 ± 0.3 vs SPaRFT 79.5 ± 0.6; AIME25 14.4 ± 3.9 vs 18.9 ± 5.1. SPaRFT also reports AdaRFT and the base model score zero on AIME for its sub-1B models — [SPaRFT](https://arxiv.org/html/2508.05015v1).
- **Rethinking E2H (in census)**: independently corroborated by [Reasoning Depth study](https://arxiv.org/html/2605.26934v1) (uniform beats E2H) and [Logic-RL](https://arxiv.org/html/2502.14768) (marginal).
- **Online Difficulty Filtering (in census)**: now published at EACL 2026 — [ACL Anthology](https://aclanthology.org/2026.eacl-long.30.pdf) [Sec].
- **SEC (in census)**: listed as COLM 2026 — [Microsoft Research](https://www.microsoft.com/en-us/research/publication/self-evolving-curriculum-for-llm-reasoning/) [Sec]. **Actor-Curator (in census)**: ICLR 2026 — [ICLR](https://iclr.cc/virtual/2026/10013428) [Sec].
- **SEC, AdaRFT, ordered curricula (in census)**: a NeurIPS 2026 listing proposes a bucket-level teacher (TSCL-style), with no results yet — [Learning to Teach](https://neurips.cc/virtual/2026/180787) [Sec].

### Inferences
- The table shows a split. Filtering recipes from model builders (Kimi, Polaris, Skywork, INTELLECT-2, AceReason) rarely report seeds or numeric filtering ablations. The more careful ablations come from smaller academic studies (NebulaExp, Hard Examples, UFO-RL, Aperture, sGPO), which mostly report one seed too. Only SPaRFT and Aperture report 3-seed variance.

### Gaps
- I could not see Kimi's curriculum ablation or Polaris's difficulty-distribution ablation as numbers; both exist only as figures.

## Method details

### Takeaway
Each entry gives: proposal, signal, results, seeds, pitfalls, replication, and fit for GRPO or PPO on Tunix with vLLM on Countdown. "Fit" notes are my judgment unless cited.

### Cited Findings
**A. Pass-rate filtering recipes**

**Kimi k1.5 curriculum and prioritized sampling** [FT, partial] — [2501.12599](https://arxiv.org/html/2501.12599)
- Proposal:
  - Rate prompt difficulty by the SFT model's pass rate on 10 samples at "relatively high" temperature.
  - Exclude multiple-choice, true/false, and proof prompts.
  - Drop general-QA prompts the model guesses without chain of thought within N=8 attempts.
  - Train with a curriculum from easy to hard, using grade and difficulty labels, and prioritized sampling proportional to (1 − s_i), where s_i is the tracked success rate.
- The curriculum ablation warms up on the full mixed set, then trains only on hard questions. It is said to "significantly enhance" performance (Figure 9; no numbers in text).
- Seeds: not stated. Replication: none found.
- Fit: the no-CoT hackability check has a direct Countdown analog. Drop targets reachable by a trivial expression, such as the sum of all numbers. Prioritizing by (1 − s) also up-weights all-fail prompts, which give GRPO zero signal. PPO's critic can still extract some signal from them.

**Polaris** [FT] — [blog](https://hkunlp.github.io/blog/2025/Polaris/), [dataset card](https://huggingface.co/datasets/POLARIS-Project/Polaris-Dataset-53K)
- Proposal: measure the policy's own pass rate with 8 rollouts at T=0.6.
  - For R1-Distill-7B, remove 8/8 problems: 40K DeepScaleR → 26K. Add 27K from AReaL-boba, for 53K.
  - Aim for a "mirrored-J" histogram (mass near 0/8) "with a slight bias toward challenging problems."
  - After each training phase, remove samples with accuracy > 0.9.
  - The dataset card stores `difficulty` as k/8 fractions from 1/8 to 7/8, estimated by R1-Distill-7B.
- Ablation, in a figure only: full 40K is too easy (reward > 0.7 quickly); removing 8/8 helps; aggressive filtering (drop > 4/8, leaving 19K) "hinders training."
- Results:
  - POLARIS-4B (from Qwen3-4B): AIME24 81.2, AIME25 79.4, vs base 73.8, 65.6.
  - POLARIS-7B: 72.6, 52.6.
- Seeds: not stated.
- Pitfalls:
  - Over-filtering to hard only hurts.
  - Using the initial filtered set throughout is "suboptimal" because the histogram shifts from mirrored J to J during training.
- Fit: the cheapest recipe to copy. One k=8 vLLM pass, a histogram check, and per-phase removal of solved prompts.

**Skywork-OR1** [FT, partial] — [2505.22312](https://arxiv.org/html/2505.22312), [data card](https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data)
- Proposal: model-aware difficulty, with N=16 rollouts for math and 8 for code at T=1.0 and 32K tokens.
  - Drop 0/N and N/N for each target model separately.
  - At the start of each stage, drop prompts the actor solved at rate 1 in the previous stage.
- Removed fractions:
  - 7B: 21.4% (math) or 28% (code) at 0/N; 32.4% or 24% at N/N; leaving 46.2% or 48%.
  - 32B: 42.0% (math) at N/N; leaving 37.3% (math) or 37.6% (code).
- Quality filtering: two LLM judges each voted 16 times, and a problem needed ≥9 valid votes. This removed about 1K to 2K math problems. Some flawed problems still passed difficulty estimation.
- The data card stores `model_difficulty` from 0 to 16 for R1-Distill 1.5B, 7B, and 32B. Users exclude 0 and 16 for their model.
- Results: 32B AIME24 82.2, AIME25 73.3; 7B 70.2, 54.6.
- Ablations: a DeepScaleR mixture "degraded sharply after 300 training steps." No numeric filter-threshold ablation. Seeds: not stated.
- Pitfalls:
  - Entropy-loss sensitivity "to both the training data and the coefficient."
  - The card warns that an early release had incorrect difficulty fields; use commit b48ac2ee or later.
- Fit: per-model difficulty columns show that a filter is tied to the model that computed it.

**INTELLECT-2** [FT, partial; tech report cited for its filter only] — [2505.07291](https://arxiv.org/html/2505.07291)
- Proposal: keep problems where R1-Distill-7B pass@8 is 1 to 4 out of 8, i.e. a [0.125, 0.5] band.
- Result: GRPO on DeepScaleR math "barely improved" without the filter and "improved significantly" with it (figure only). Seeds: not stated.
- Fit: the band is hard-leaning. For Countdown at 0.6B, it may leave little data at large n.

**AceReason-Nemotron (math-then-code staging plus difficulty bands)** [FT] — [2505.16400](https://arxiv.org/html/2505.16400)
- Proposal: math-only RL first, then code-only RL, then a final math pass.
  - Math data (about 49K): R1 gets 8 attempts, and only problems with a correct majority answer are kept. Problems needing fewer than 2K R1 tokens are removed.
  - Code data (8,520): drop problems R1 fails 8 of 8 times.
  - Hard math set (about 2.2K): drop prompts the 7B solves more than 6 of 16 times.
- Results, R1-Distill-7B at AIME24/25 avg@64:
  - Start 62.2/50.2; full 49K 63.3/51.1; easy 10K 64.4/50.8; medium 4.6K 65.3/51.9; hard 2.2K 65.9/52.5.
  - Math-only RL raises LiveCodeBench v5 by +6.8 (7B) and +5.8 (14B).
  - Code-only RL moves AIME by at most ±1.0.
- Seeds: none. Pitfall: multiple updates per batch caused entropy collapse around step 100.
- Fit: the hard-only subset beat the full set at 4.5% of its size. That supports aggressive offline filtering for strong distilled models, not necessarily for a 0.6B base.

**Difficulty-aware staged RL** [FT] — [2504.00829](https://arxiv.org/html/2504.00829v1)
- Proposal: difficulty levels from a model ladder: R1-Distill 1.5B, 7B, 32B, and R1.
  - L1: 0 < p_1.5B < 1.
  - L2: 1.5B fails while the 7B succeeds partially or fully.
  - L3: 32B fails.
- Results:
  - L1 trained best; L3 "failed repeatedly, slowing convergence."
  - Staged L2 then L3 (16K → 24K) reached AIME24 42.3 and MATH500 89.5 at 1.5B.
  - Math and code mixed at about 2.1:1 gave +7.8 AIME24 and +3.5 LCB over base, but with no single-domain control.
- Seeds: none. Note: the paper itself calls the study "preliminary."
- Fit: a ladder needs several models. Countdown's exhaustive solver is a cheaper policy-independent axis (see the census Q6).

**Hard Examples Are All You Need** [FT] — [2508.14094](https://arxiv.org/html/2508.14094v4)
- Proposal: under a fixed annotation budget of 10% of the pool, choose by base-model success: easy, medium (IQR), hard, or random.
- Signal: K=5 (GSM8K) or 10 (BBH Tracking Shuffled Objects) samples at T=1, computed once.
- Results, absolute gain:
  - GSM8K Qwen3-4B: easy 3.49, medium 26.69, hard 34.19, random 29.49.
  - GSM8K Qwen3-14B: 8.26, 24.34, 39.42, 34.87.
  - Shuffled Objects Qwen3-4B: hard 13.60, random −1.60.
  - AIME25-I (15 questions) pass@8: hard 40.0 vs base 33.3.
- Seeds: none.
- Pitfalls:
  - The "47%" headline does not appear in Table 1, whose maximum is 39.42.
  - The base-wrong subset can be tiny: 17 examples for Phi-4.
  - AIME has 15 items.
- Fit: random selection is close to hard on GSM8K (29 to 36 vs 34 to 39). The large gaps are against easy. "Avoid easy" is the robust conclusion here, more than "pick hardest."

**NebulaExp-8B band ablation** [FT, partial; cited for the ablation only] — [2606.26671](https://arxiv.org/html/2606.26671)
- Setup: 10K samples, 4 epochs, pass rate from 5 rollouts (2 for code).
- Results: all 59.89; drop extremes (0,1) 60.24; easy [0.5,1) 59.44; hard (0,0.5) 60.74; curriculum easy→hard 60.41.
- The authors attribute curriculum's shortfall to the small 8B scale. Seeds: not stated.
- Fit: all differences are under 1.3 points, likely within single-seed noise.

**sGPO** [FT] — [2606.08854](https://arxiv.org/html/2606.08854v1)
- Proposal: one N=8 profile at the initial policy, costing about 1 GPU-hour or 7% of baseline compute.
  - Drop p > 0.75. Exclude p=0 except a 10% subsample mixed into every phase.
  - Group size G ≈ 1/p in buckets 2, 4, and 8. Phases run easy to hard by bucket.
  - Models: Qwen2.5-Math-1.5B and 7B; Qwen3-4B-Instruct for science.
- Results:
  - 7B: 8.9 EF vs 22.3 for DAPO (2.5x).
  - Removing E2H ordering: AIME24 31.0 → 29.6 at equal FLOPs.
  - Re-profiling after epoch 1 → about 25%; stale reuse → about 32%. The authors say re-profiling concentrates training on hard, low-signal prompts.
- Seeds: not stated. Limitation: estimates go stale; periodic re-profiling is left as future work.
- Fit: very good. A single vLLM pass, per-bucket group sizes, and phased order are all static choices Tunix can take as config. Variable G per prompt needs Tunix support for non-uniform group sizes, which I have not checked.

**SimpleRL-Zoo difficulty matching** [FT] — [2503.18892](https://arxiv.org/html/2503.18892)
- Tiers of about 8K each: Easy (GSM8K + MATH L1), Medium (MATH L1 to 4), Hard (MATH L3 to 5).
- Mismatch effects:
  - Mistral-7B on Hard "rarely earned positive reward," and length grew without accuracy ("training collapse").
  - Qwen2.5-7B on Easy lost accuracy and response length.
- Quote: data "must align closely with the base model's intrinsic exploration capabilities, otherwise zero RL will fail."
- Fit: this is the clearest evidence that filters and bands are base-model-specific.

**Big-Math and DeepMath-103K metadata** — [Big-Math card](https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified) [Sec], [DeepMath-103K](https://arxiv.org/html/2504.11456v2) [Sec]
- Big-Math ships `llama8b_solve_rate` from 64 rollouts. It removed problems unsolved by 8 Llama-405B and 64 Llama-8B rollouts, with exemptions for HARP, Omni-MATH, MATH, and GSM8K.
- DeepMath's difficulty is a GPT-4o rating, not a pass rate.
- The DeepScaleR-Preview card describes no difficulty filter. Its fields are problem, solution, and answer — [card](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset) [Sec]. Polaris and Skywork both later found it too easy for 7B models.

**B. Data selection by learning dynamics, influence, uncertainty**

**LIMR** [FT] — [2502.11886](https://arxiv.org/html/2502.11886)
- Proposal: run RL on the full pool and record each sample's per-epoch reward.
  - Score s_i = 1 − Σ_k(r_i^k − r̄^k)² / Σ_k(1 − r̄^k)², keeping s > 0.6.
  - Samples whose learning curve tracks the average curve are kept.
- Results, Qwen2.5-Math-7B with PPO (OpenRLHF), AIME24/MATH500/AMC23/avg:
  - Full 8,523: 32.5/76.6/61.9/57.0.
  - LIMR 1,389: 32.5/78.0/63.8/58.1.
  - Random 1,389: 25.8/66.0/56.3/49.4.
- Seeds: none. Cost: needs a full training run first (not quantified).
- Pitfalls:
  - Single model and dataset; θ not swept.
  - Internal count inconsistencies (1,189 vs 1,138 for LINEAR).
  - Qwen2.5-Math is the family where [random rewards yield +21.4 on MATH500](https://arxiv.org/abs/2506.10947), so subset effects may partly reflect format elicitation.
- Replication: used as a baseline by DEPO, which reports beating LIMR (search summary, not verified) — [DEPO review](https://liner.com/review/towards-high-data-efficiency-in-reinforcement-learning-with-verifiable-reward) [Sec].
- Fit: poor value for Countdown. It needs a full run to choose data that a generator can regenerate cheaply.

**1-shot RLVR** [FT, partial] — [2504.20571](https://arxiv.org/html/2504.20571)
- Proposal: train Qwen2.5-Math-1.5B on DSR-sub (1,209) for 500 steps, rank examples by variance of historical training accuracy, and train on the top example alone (π₁).
- Results:
  - MATH500 36.0 → 73.6, equal to DSR-sub's 73.6. 6-benchmark average 35.7 vs 35.9.
  - Qwen2.5-Math-7B: π₁ 40.2 vs full 42.8.
  - Llama-3.2-3B-Instruct: 19.0 vs 19.8.
  - R1-Distill-1.5B: 46.3 vs 48.6.
  - PPO: π₁ 33.8 vs 35.4.
  - Test accuracy keeps rising after training accuracy saturates ("post-saturation generalization"). Overfitting appears around steps 1400 to 1800.
  - Entropy loss adds about 2.3.
- Seeds: no error bars; many gaps are 1 to 2 points.
- Pitfalls:
  - Checkpoints chosen by best benchmark score (test-set selection).
  - Format correction alone gives 65.0 on MATH500, so π₁'s gain above format is 8.6.
  - The selection score is "not necessarily optimal"; many single examples work.
  - Too-hard (π₁₂₀₈) and mislabeled (π₁₂₀₇) examples do not work.
- Replication: SPaRFT includes π₁ and π₂ as single-seed baselines on Qwen3-0.6B (numbers not captured) — [SPaRFT](https://arxiv.org/html/2508.05015v1). I found no published non-Qwen replication failure. The [Spurious Rewards](https://arxiv.org/abs/2506.10947) Qwen-specificity caveat applies.
- Fit: for Countdown, the lesson is that a few mid-variance problems can carry training at small scale. But the effect has been shown mainly on Qwen2.5-Math, whose behavior is atypical.

**LILO, learnability sampling** [Abs; online-leaning, boundary] — [2502.12272](https://arxiv.org/abs/2502.12272)
- Proposal: prioritize questions with high success variance p(1 − p), since many questions are solved by all or none of the attempts under PPO and VinePPO.
- Result: "consistently boosts training performance across multiple algorithms and datasets." No numbers in the abstract.
- Notable for the reader: one of few selection papers on PPO-family algorithms. Its static use is a p(1 − p) weight from a pre-pass.

**UFO-RL** [FT] — [2505.12457](https://arxiv.org/html/2505.12457v1)
- Proposal: one greedy answer per prompt. Confidence s = exp(mean token log-prob); keep the top 10% by 1 − (s − μ)². This is "mid-confidence" as a ZPD proxy.
- Results:
  - Up to 185x faster than 16-sample accuracy estimation.
  - 11 to 16x less RL time than full data.
  - GSM8K-trained Qwen2.5-0.5B: GSM8K full 52.66, random 41.96, UFO 46.27, so UFO is below full here.
  - Qwen2.5-7B: 91.88, 90.93, 92.03.
  - DAPO-17K-trained Llama-3.1-8B MATH500: 45.80, 49.40, 52.40.
  - Not uniform: MMLU drops for DAPO-trained Llama.
- Seeds: random subset averaged over 5 runs; others single.
- Fit: very cheap with vLLM (one greedy decode per prompt). But mean log-prob is a confidence proxy, not a correctness rate. On Countdown, where correctness is checkable for free, k-sample pass rates are almost as cheap and more direct.

**LearnAlign** [Abs] — [2506.11480](https://arxiv.org/abs/2506.11480)
- Gradient-alignment selection with success-rate-based learnability, to avoid length bias in gradient norms.
- Result: GSM8K 77.5 vs 77.0 full with up to 1,000 fewer points; also DAPO-MATH-17K.
- Fit: needs per-example gradients, which is heavy on Tunix/JAX unless projected.

**DEPO, data-efficient policy optimization** [Abs] — [2509.01321](https://arxiv.org/abs/2509.01321)
- Proposal: offline subset by diversity + influence + difficulty, plus an online "explorability" filter and replay.
- Result: 20% of data, 1.85x (AIME24) and 1.66x (AIME25) faster than full GRPO.
- Not to be confused with the census's DEPO [2602.06375](https://arxiv.org/abs/2602.06375).

**CROPI** [FT] — [2510.26491](https://arxiv.org/html/2510.26491v2)
- Proposal: an off-policy influence score per prompt, from K pre-sampled base-policy trajectories.
  - GRPO-style gradient, sparse random projection (TRAK), cosine to validation gradients, Reciprocal Rank Fusion.
  - Each phase rescores the full pool and keeps the top 10% for E=200 steps (100 for 1.5B-R1).
- Results:
  - 1.5B targeted average 70.26 vs full GRPO 69.42 at 1K steps; 2.66x step speedup; 2.16x including selection.
  - Random phase-wise 10%: 67.29 vs CROPI 69.49.
  - Selection takes 1.2 to 3.4 h per phase vs 5.2 to 13.7 h of training (8×H100).
- Seeds: not stated. Pitfalls: all-pass and all-fail prompts get zero gradient; float16 gradient noise; math only, ≤7B, <1K steps.
- Drift evidence it reports: offline vs online pass rate of top prompts diverge (0.75 → 0.53 vs 0.75 → 0.87), per a search summary — [CROPI](https://arxiv.org/html/2510.26491) [Sec for this number].
- Fit: per-prompt gradient features in JAX are feasible but are new engineering. Gains of about 1 point accuracy and 2x speed may not justify it on Countdown.

**Uncertainty-consistency query selection** [Abs] — [2601.22595](https://arxiv.org/abs/2601.22595)
- Finding: classic active-learning strategies do not beat random selection in RLVR.
- Proposal: a point-biserial correlation between subjective uncertainty and correctness (offline), plus an advantage-based online variant.
- Result: full-data performance with 30% of the data.

**SHIFT** [Abs, ICML 2026] — [2605.28631](https://arxiv.org/abs/2605.28631)
- Label-free, training-free selection. Score is the hidden-state shift between start and end of one deterministic rollout, plus quality-weighted farthest-first CoreSet.
- Tested on math and medical QA at ultra-low budgets. No numbers in the abstract.

**SPaRFT** [FT] — [2508.05015](https://arxiv.org/html/2508.05015v1)
- Proposal:
  - Embed with Qwen3-Embedding-0.6B (PCA 50) plus difficulty d = 100(1 − successes/128) from Qwen2.5-Math-7B.
  - K-means into 6 to 10 clusters; keep 10 per cluster by farthest-point sampling, ≤100 examples total.
  - Thompson sampling over clusters, favoring harder clusters. GRPO, B=8.
- Results, Qwen3-0.6B, 3 seeds:
  - GSM8K 79.5 ± 0.6 (AdaRFT 78.9 ± 0.3).
  - MATH500 78.0 ± 1.3 (next 75.9 ± 1.5).
  - AIME25 18.9 ± 5.1 (AdaRFT 14.4 ± 3.9).
  - Overhead: 15h37m vs 15h23m.
- Pitfalls: sensitive to cluster count and PCA dimension; difficulty is computed by a 7B, not the trained model; AIME variance is high.
- Fit: the closest scale match to the reader (Qwen3-0.6B). The bandit part is online, but the clustering and reduction is a static pre-pass.

**Aperture probe prior** [FT, partial] — [2610.25325](https://arxiv.org/html/2610.25325)
- Proposal: a short probe GRPO run (512 prompts, 6 epochs).
  - 4 rollouts each under the base and probe models, Jeffreys-smoothed.
  - Score = P(group of 8 splits at probe p) × drop in all-wrong probability. Powered (α=0.5) and mixed with uniform (λ=0.75); static over 8 epochs.
- Results, 3 seeds:
  - Math Qwen3-1.7B 0.377 → 0.395; 4B 0.481 → 0.497.
  - Logic 1.7B 0.171 → 0.185.
  - Live-group rate 45.8% → 60.7%.
  - Probe overhead 14.7 to 18.5% of main-run rollouts.
- Pitfalls:
  - The prior is recipe-specific: math to logic transfer keeps 0.176 vs 0.185; 1.7B to 4B keeps 0.490 vs 0.497.
  - No gain on already-solved slices.
  - Prompts whose pass rate falls get zero weight.
- Fit: good. A static weight vector is easy to feed a Tunix sampler, and the probe reuses the same pipeline.

**ThinkLite-VL** [Abs] — [2504.07934](https://arxiv.org/abs/2504.07934)
- Difficulty = MCTS iterations needed for the VLM to solve. Keep hard but solvable: 11K of 70K for 7B, 7.5K for 72B.
- Result: 7B average +7% over 8 benchmarks; MathVista 75.1.

**EasyRL** [Abs] — [2604.18639](https://arxiv.org/abs/2604.18639)
- Easy labeled warm-up, then pseudo-labels on harder unlabeled data by consistency or reflection, in a difficulty-progressive loop.
- 10% of the easy labeled data "consistently outperforms" baselines.

**DE-Venus** [Abs] — [2609.03324](https://arxiv.org/abs/2609.03324)
- A verl framework bundling seven selection and supervision methods. 10% labels or 13% data; 63 to 75% fewer convergence steps in business settings.

**GIST** [Abs] — [2611.06395](https://arxiv.org/abs/2611.06395)
- Offline RLVR on a fixed response pool. Selects responses (correct sampled on-policy, incorrect near the mode) and tokens, from a Gibbs-target KL analysis.
- Beats 7 baselines on Qwen3-0.6B GSM8K with 66.6% fewer supervised tokens. This is response-level selection, adjacent to scope.

**C. Domain mixing and ordering**

**MoDoMoDo** [FT] — [2505.24871](https://arxiv.org/html/2505.24871v2)
- Proposal: choose weights w over 5 VLM RLVR datasets. Fit a quadratic surrogate L̂(w) = a + bᵀw + wᵀCw to 11 seed runs (5 single, 5 leave-one-out, 1 uniform), then CMA-ES.
- Model and setup: Qwen2-VL-2B-Instruct, GRPO, 2,000 steps.
- Results: out-of-domain score base 0.306, uniform 0.461, best predicted mixture 0.510.
- Seeds: 1 (4242).
- Pitfalls:
  - "More data does not guarantee better results."
  - Leave-one-out often helps.
  - A linear surrogate fits poorly.
  - Mixture counts are inconsistent across text and tables.
- Fit: each surrogate point is a full RL run. For Countdown, the analog is weights over operand counts n, which is a 3 to 5 dimensional simplex. About 10 short runs could fit a quadratic.

**Guru** [FT, partial] — [2506.14965](https://arxiv.org/html/2506.14965)
- Proposal: 92K across Math, Code, Science, Logic, Simulation, Tabular. Pass rates over 16 samples from a weak model (Qwen2.5-7B-Instruct) and a strong Qwen3-30B MoE model.
  - Drop weak ≥ 15/16; drop strong = 0; drop weak > strong (suspected label errors).
  - Math also drops small-gap items when strong ≥ 0.75. Science drops gap < 0.5.
  - Removal rates: Math −54.0%, Science −88.6%, Code −23.6%.
  - The fetch summary named the strong model "A8B"; the real Qwen3-30B MoE is A3B, so check.
- Findings:
  - Math, Code, and Science gain from cross-domain RL. Logic, Simulation, and Tabular need in-domain data.
  - Uniform mixing matches or beats single-domain training.
- Filtering vs transfer, Qwen2.5-7B-Base, 200 math-only steps (as I read the summary, comparing difficulty-filtered with unfiltered math data):
  - In-domain up: MATH500 75.8 → 78.6, AIME24 15.8 → 21.7.
  - Cross-domain down: HumanEval 82.3 → 73.1; HiTab 56.5 → 53.5.
  - The authors note "easier-task transfer can be harmed by aggressive difficulty filtering."
- Results: Guru-7B 43.29, Guru-32B 54.24 (17-benchmark average). Seeds: none.
- Fit: the two-model filter (weak too easy, strong never) also catches mislabeled items. For Countdown, the verifier is exact and labels cannot be wrong, so the label-noise part is unneeded.

**Can One Domain Help Others?** [FT] — [2507.17512](https://arxiv.org/html/2507.17512v1)
- Setup: Qwen2.5-7B Base and Instruct, GRPO in veRL. Domains:
  - Math: DeepScaleR 10K and Countdown 10K, subsampled from 490K.
  - Code: CodeR1-12k.
  - Puzzle: K&K 5.4K, Logic Puzzle Baron 2.4K.
- Results:
  - Base + Countdown: math average 22.48 → 52.38 (Countdown itself 1.05 → 76.61), but code average 67.46 → 29.59.
  - Instruct + Countdown: code 72.87 → 70.54 (much milder).
  - Puzzle (K&K) on Base: MATH500 → 68.40, AIME24 → 20.00.
  - Math + Puzzle cuts code by 22.56.
  - Puzzle + Code is the best dual mix (50.89 overall). Triple-domain is the highest overall (56.57) but below Puzzle + Code on puzzle.
  - Curriculum on K&K 3 to 8 people: mixed 94.29, curriculum up to 97.29 or 99.71 (labels unclear). Resetting reference and optimizer every 175 steps reached 97.43 at 6 people.
- Seeds: single runs.
- Pitfalls:
  - Template mismatch: KK 31.29 under the base template vs 94.29 under the R1 template.
  - Partial rewards hurt.
  - Code RL can break formatting on non-code tasks.
- Fit: directly relevant. Countdown-only RL on a base model can wreck code ability, so the reader should watch off-task regressions. The Instruct variant suffered much less.

**Omni-Thinker** [FT] — [2507.14783](https://arxiv.org/html/2507.14783)
- Proposal: measure the backward-transfer matrix BWT_ij on log accuracy, predict terminal accuracy for each order, and solve a Linear Ordering Problem (exact, greedy, or forgettability heuristic).
- Chosen order: Code → Math → QA → Writing; predicted worst: Writing → QA → Math → Code.
- Results, Qwen2.5-7B-Instruct, Multi-Task GRPO (math / QA / coding / writing):
  - Joint (uniform mixed): 54.8 / 48.8 / 32.1 / 83.0.
  - Curriculum: 60.4 / 52.2 / 35.4 / 84.2.
  - Merge: 54.8 / 49.8 / 34.4 / 67.5.
- Seeds: Table 3 shows about ±0.3 std, with the seed count unstated.
- Pitfalls:
  - Constant-BWT assumption; predictions can exceed 1.
  - The ranking depends on which BWT source is used (validation BWT ranked poorly).
- Replication: the [Local perturbation paper](https://arxiv.org/html/2606.02398v1) re-ran the Omni-Thinker order on Qwen3-4B-Thinking. It found selective forgetting of Math (66.49 → 57.66), fixed by a short Math refresh. Its sequential final (64.25) was below joint training (65.62).

**Nemotron-Cascade, and Cascade 2** [FT partial; Abs] — [2512.13607](https://arxiv.org/html/2512.13607v1), [2603.19220](https://arxiv.org/abs/2603.19220)
- Order: RLHF → IF-RL → Math → Code → SWE, from general to specialized. RLHF first reduces verbosity.
- Including math prompts in RLHF cost 2% on AIME25.
- Claim: later stages "rarely degrade" earlier ones. No ordering ablation in the visible text.
- Cascade 2 recovers regressions by on-policy distillation from the best intermediate teacher per domain. Its report says the optimal order is "not a universal constant," per a search summary — [Cascade 2 PDF](https://arxiv.org/pdf/2603.19220) [Sec].
- Seeds: not stated.

**Local perturbation theory for cross-domain interference** [FT, partial] — [2606.02398](https://arxiv.org/html/2606.02398v1)
- Setup: Qwen3-4B-Thinking-2507, 5,120 examples per domain, order Code → Math → QA → CW.
- Results:
  - Math 66.49 → 59.90 after QA → 57.66 after CW.
  - Re-Math refresh → 66.04 (average 66.39 vs JT 65.62, CGPO 65.30, sequential 64.25).
- Theory: harm is second-order and concentrated in a shared low-dimensional conflict subspace, even when full gradients are near-orthogonal.
- Seeds: not stated. Math validation is AIME25 (30 problems).

**Modular Gradient Surgery** [FT, partial] — [2602.02301](https://arxiv.org/html/2602.02301)
- Setup: Qwen2.5-7B and Llama-3.1-8B; math, chat, and IF.
- Results:
  - Sequential: forgetting is asymmetric. Math → Chat ends 9.6 below Chat-only on Chat; Chat → Math ends 1.3 below Math-only on Math.
  - The authors suggest training higher-entropy domains first.
  - Mixed: math rises with math share, but even 90% math trails math-only.
  - Totals on Qwen: naive mixing 40.4, global surgery 44.2, MGS 44.9.
- Seeds: single runs.
- Confound: the reference policy is reset between sequential stages but fixed in mixed training.

**Fusion paradigms** [FT] — [2608.27409](https://arxiv.org/html/2608.27409v1)
- Setup: Qwen3-4B-Instruct-2507 and Qwen3-8B; 5 domains, 87,699 mixed examples. Mix proportions: 25% math, 22% science, 22% code, 19% IF, 12% agent.
- Results (8B):
  - Experts 53.75, Mix RL 54.58, Merge 53.69, MOPD 53.19.
  - Mix RL progress per domain "tracks how many prompts from that domain it sees."
  - Math, science, and code reinforce each other. IF and agent are near-orthogonal.
  - Mix RL beats the math expert on AIME with 25.8K vs 38.4K math prompts.
- Seeds: not stated.

**CARE-RL, CGPO, Apriel-Reasoner, AES/HDC, Math transfer study** — summarized in table C. All are [Sec] or [Abs]. CGPO is an optimizer, not a schedule. Its comparison against curriculum baselines at 3B is reported only in secondary pages — [CGPO](https://iclr.cc/virtual/2026/poster/10009536).
- Apriel notes that easier domains finish rollouts sooner and skew the realized mixture in async RL, so it holds target ratios explicitly — [Apriel-Reasoner](https://arxiv.org/abs/2604.02007) [Sec].

### Inferences
- For the reader's Countdown setup, the static choices with the best evidence-to-cost ratio are:
  1. One k=8 pre-pass that drops p=1 (and optionally keeps a slice of p=0), as in Polaris, Skywork, and sGPO.
  2. A difficulty histogram check toward slightly-hard-biased (Polaris).
  3. Per-phase removal of solved prompts (Polaris, Skywork).
- Influence- and gradient-based selection (CROPI, LearnAlign, LIMR) costs a full or partial training run or per-example gradients. Countdown, being generated, can replace selection with generation, which makes these much less attractive there.

### Gaps
- I did not find a Countdown-specific offline pass-rate filtering ablation beyond those already in the census (SEC, E2H, Frontier, ClosedLoopGaussian).

## Key Question 1: What is filtered or ordered, by what signal, which pass-rate band, and how many samples

### Takeaway
Most recipes filter at the problem level by the pass rate of the model about to be trained (or a close relative), using 5 to 16 samples. They drop at least p=1, usually p=0 too, and sometimes cap at 0.5, 0.75, or 0.8. The exact band matters less than removing the extremes, and the evidence for any specific interior band is single-seed and within about 1 point.

### Cited Findings
**Bands and sample counts in use**

| Source | Model computing p | Samples | Kept |
|---|---|---|---|
| [Polaris](https://hkunlp.github.io/blog/2025/Polaris/) | Policy itself | 8 | Drop 8/8 (≤ 7/8); later drop > 0.9 |
| [Skywork-OR1](https://arxiv.org/html/2505.22312) | Each target model | 16 math, 8 code | 0 < p < 1 |
| [INTELLECT-2](https://arxiv.org/html/2505.07291) | Policy | 8 | 1/8 to 4/8 |
| [AceReason hard set](https://arxiv.org/html/2505.16400) | Policy 7B | 16 | ≤ 6/16 |
| [sGPO](https://arxiv.org/html/2606.08854v1) | Policy | 8 | 0 < p ≤ 0.75, plus 10% of p=0 |
| [Motif-2](https://arxiv.org/pdf/2512.11463) [Sec] | Policy, after a Qwen-30B prefilter | 5 | (0, 0.8] |
| [AM-Thinking-v1](https://arxiv.org/pdf/2505.08311) [Sec] | SFT model | Not captured | 0 < p < 1 |
| [NebulaExp-8B](https://arxiv.org/html/2606.26671) | SFT model | 5 (2 code) | Ablated bands |
| [Guru](https://arxiv.org/html/2506.14965) | Weak + strong pair | 16 | Weak < 15/16, strong > 0, weak ≤ strong |
| [Kimi k1.5](https://arxiv.org/html/2501.12599) | SFT model | 10 | Prioritized ∝ (1 − s) |
| [Hard Examples](https://arxiv.org/html/2508.14094v4) | Base | 5 or 10 | Hardest 10% |
| [SPaRFT](https://arxiv.org/html/2508.05015v1) | Qwen2.5-Math-7B (not the 0.6B policy) | 128 | Cluster feature, not a band |
| [Big-Math](https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified) | Llama-3.1-8B | 64 | Metadata only |

- I found no source using the band p in [0.125, 0.875] that the assignment gives as an example. The nearest are INTELLECT-2 [0.125, 0.5], sGPO (0, 0.75], and Motif-2 (0, 0.8].

**Other signals**
- Training-trajectory statistics: LIMR reward-curve alignment — [LIMR](https://arxiv.org/html/2502.11886). Variance of historical accuracy — [1-shot RLVR](https://arxiv.org/html/2504.20571). Probe-run split probability — [Aperture](https://arxiv.org/html/2610.25325).
- Single-pass confidence: mean token log-prob near the pool mean — [UFO-RL](https://arxiv.org/html/2505.12457v1). Hidden-state shift — [SHIFT](https://arxiv.org/abs/2605.28631). Uncertainty-correctness consistency — [2601.22595](https://arxiv.org/abs/2601.22595).
- Influence or gradient: [CROPI](https://arxiv.org/html/2510.26491v2), [LearnAlign](https://arxiv.org/abs/2506.11480), [DEPO](https://arxiv.org/abs/2509.01321).
- Search effort: MCTS iterations — [ThinkLite-VL](https://arxiv.org/abs/2504.07934).
- Rated or human difficulty: GPT-4o AoPS rating — [DeepMath](https://arxiv.org/html/2504.11456v2); MATH levels — [SimpleRL-Zoo](https://arxiv.org/html/2503.18892); grade labels — [Kimi](https://arxiv.org/html/2501.12599).
- Hackability: answer guessable without chain of thought within 8 tries — [Kimi](https://arxiv.org/html/2501.12599).
- Response-token length: AceReason drops math items needing under 2K R1 tokens — [AceReason](https://arxiv.org/html/2505.16400).

**What is ordered**
- Problems by band: Kimi easy to hard then hard only; sGPO by group-size bucket; Difficulty-aware staged L2 then L3; NebulaExp easy then hard.
- Domains: Omni-Thinker by backward transfer; Nemotron-Cascade general to specialized; AceReason math, then code, then math.
- Mixture weights over domains: [MoDoMoDo](https://arxiv.org/html/2505.24871v2) surrogate; [Fusion paradigms](https://arxiv.org/html/2608.27409v1) fixed proportions; [Apriel](https://arxiv.org/abs/2604.02007) ratio-preserving sampler.

**Evidence on which band**
- NebulaExp-8B: hard (0, 0.5) 60.74 > extremes-removed 60.24 > all 59.89 > easy [0.5, 1) 59.44 — [NebulaExp-8B](https://arxiv.org/html/2606.26671).
- AceReason 7B: hard ≤ 6/16 (2.2K) beat medium, easy, and full on AIME24/25 — [AceReason](https://arxiv.org/html/2505.16400).
- Polaris: drop only 8/8 helped; aggressive drop of > 4/8 hurt — [Polaris](https://hkunlp.github.io/blog/2025/Polaris/). This conflicts in direction with AceReason and NebulaExp, which favor hard-only subsets. The models and pool sizes differ: Polaris's 19K aggressive set vs AceReason's 2.2K.
- Difficulty-aware staged RL: L1 (0 < p_1.5B < 1) beat sets the 1.5B model fails — [2504.00829](https://arxiv.org/html/2504.00829v1).
- Hard Examples: hardest 10% beat easy by 26 to 31 points on GSM8K, and random by 2 to 5 — [Hard Examples](https://arxiv.org/html/2508.14094v4).

### Inferences
- Taken together: drop p=1 (wasted compute under GRPO), and keep at most a small slice of p=0. Beyond that, a hard-leaning band helps strong distilled models (AceReason, NebulaExp) but can starve weaker or base models (SimpleRL-Zoo, Polaris aggressive filtering, Difficulty-aware L3).
- On Countdown with Qwen3-0.6B, the reader's model is closer to the "weak base" case. So a wide band such as (0, 0.75] or (0, 0.875], with a slice of p=0, is the safer starting point. This is an inference, not a tested result.
- With k=8, p is quantized at 1/8 and a true p=0.05 problem reads as 0 about 66% of the time (0.95⁸ ≈ 0.66). Keeping a random 10% of p=0 (sGPO) partly hedges this.

### Gaps
- No paper sweeps k, the samples per problem, against downstream accuracy. Whether 5, 8, 16, or 128 samples matters is untested.
- No band study on PPO. LIMR and 1-shot used PPO only as a check; Kimi's algorithm is its own variant.

## Key Question 2: Results — does ordering matter or only the final mixture, and static vs refreshed filters

### Takeaway
Final mixture and band matter more than order. Controlled studies find easy-to-hard ordering roughly ties or loses to uniform mixing, apart from small gains in one schedule (sGPO +1.4) and synthetic hard-level gains. For domains, order changes which domain is forgotten, and a short refresh or joint mixing undoes most of it. Refreshing a filter between epochs helped when it removed solved prompts (Polaris, Skywork), but hurt in sGPO when it re-concentrated training on hard prompts.

### Cited Findings
**Ordering vs mixture, by difficulty**
- With a fixed 220K-task budget on a 107M model: uniform > 3-block E2H > 6-block E2H, on both axes and both deductive and abductive tasks. The authors attribute this to per-transition forgetting — [Reasoning Depth](https://arxiv.org/html/2605.26934v1).
- K&K curriculum vs mixed: slightly higher mid-training, negligible early, necessity "not conclusively supported" — [Logic-RL](https://arxiv.org/html/2502.14768).
- Easy→hard 60.41 vs hard-only 60.74 vs extremes-removed 60.24 — [NebulaExp-8B](https://arxiv.org/html/2606.26671).
- Removing E2H phases cost 1.4 on AIME24 (31.0 → 29.6) at equal FLOPs — [sGPO](https://arxiv.org/html/2606.08854v1).
- On a synthetic suite, E2H helps hard-level performance "beyond what matched exposure explains," but effects are context-dependent — [Curriculum as Transport](https://arxiv.org/abs/2609.09099) [Abs; not shown to be LLM RL].
- K&K 3 to 8 people: mixed 94.29 vs curriculum up to 97.29 to 99.71, labels unclear — [Can One Domain](https://arxiv.org/html/2507.17512v1).
- Kimi reports curriculum gains in a figure only — [Kimi k1.5](https://arxiv.org/html/2501.12599).
- Supervised-learning background: randomly ordered data matched curricula once dataset size was controlled. Curricula helped under tight budgets or noisy data — [When Do Curricula Work?](https://arxiv.org/pdf/2012.03107) [Sec].

**Ordering vs mixture, by domain**
- Curriculum beat joint mixing by 3 to 6 points per domain on Qwen2.5-7B-Instruct — [Omni-Thinker](https://arxiv.org/html/2507.14783).
- But the same order on Qwen3-4B-Thinking ended at 64.25 vs joint 65.62, with math forgotten. A math refresh reached 66.39 — [Local perturbation](https://arxiv.org/html/2606.02398v1).
- Sequential order changes what is lost: Math→Chat loses 9.6 on Chat, Chat→Math loses 1.3 on Math. Neither beats module-level mixing — [MGS](https://arxiv.org/html/2602.02301).
- Mix RL matched or beat per-domain experts at 8B (54.58 vs 53.75). Per-domain progress tracks per-domain prompt count — [Fusion paradigms](https://arxiv.org/html/2608.27409v1).
- Math-only RL then code-only RL: math stage +6.8 LCB, code stage ±1 on AIME — [AceReason](https://arxiv.org/html/2505.16400).
- Mixtures: the best surrogate-picked mixture beat uniform by about 0.05 on out-of-domain score — [MoDoMoDo](https://arxiv.org/html/2505.24871v2).

**Static vs refreshed filters**
- Refreshing by dropping solved prompts after each phase is endorsed; "using the initial dataset throughout is suboptimal" — [Polaris](https://hkunlp.github.io/blog/2025/Polaris/). Skywork drops p=1 prompts at each stage — [Skywork-OR1](https://arxiv.org/html/2505.22312). Neither gives numbers for refresh vs static.
- Re-profiling after epoch 1 lowered AIME24 to about 25, vs about 32 with stale reuse — [sGPO](https://arxiv.org/html/2606.08854v1).
- CROPI rescores the whole pool each phase. Phase-wise random 10% gives 67.29, CROPI 69.49, full 68.04 at step 500 — [CROPI](https://arxiv.org/html/2510.26491v2).
- A static prior over 8 epochs gives gains with 3-seed spreads smaller than the gap — [Aperture](https://arxiv.org/html/2610.25325).
- Absolute pass rates decorrelate within about 100 GRPO steps, while relative ordering within a skill stays correlated for hundreds of steps — [Fade](https://arxiv.org/html/2611.03625).

### Inferences
- Pass-rate drift (Fade) plus sGPO's result suggest two different refreshes. Removing solved prompts is safe. Re-banding by a new absolute threshold re-centers on low-signal hard prompts. A static ranking stays usable longer than static thresholds.
- For the reader, keep the generator-defined difficulty order (operand count n) fixed. Re-estimate only to drop solved prompts or regenerate them. This follows from the papers above, not from a direct Countdown test.
- For domain staging the reader currently has one domain, so domain-order results matter only when adding tasks. Then mixed training plus watching off-task metrics is the safer default (Fusion paradigms, Local perturbation).

### Gaps
- No paper isolates "same final mixture, different order" for difficulty with multiple seeds in LLM RLVR. Reasoning Depth comes closest but reports figures without variance.
- No numeric refresh vs static ablation from Polaris or Skywork.

## Key Question 3: Pitfalls

### Takeaway
The recurring pitfalls are:
- Base-model-specific filters and bands.
- Over-filtering to hard-only for weak models.
- Stale absolute thresholds.
- Cross-domain regressions and forgetting under sequential stages.
- Qwen2.5-Math artifacts that inflate tiny-subset results.
- Mislabeled or hackable items surviving pass-rate filters.

### Cited Findings
**Model-specificity**
- The same tier gives collapse for weak models and shrinking reasoning length for Qwen — [SimpleRL-Zoo](https://arxiv.org/html/2503.18892).
- Removal fractions differ by model: 32.4% of math is N/N for 7B vs 42.0% for 32B — [Skywork-OR1](https://arxiv.org/html/2505.22312). Per-model columns are stored in the [data card](https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data).
- A prior transfers only partly across regimes: math to logic 0.176 vs 0.185; 1.7B to 4B 0.490 vs 0.497 — [Aperture](https://arxiv.org/html/2610.25325).
- A 7B model computes difficulty for a 0.6B policy, flagged as a limitation — [SPaRFT](https://arxiv.org/html/2508.05015v1).
- The distribution shape flips between 1.5B (mirrored J) and 7B (J) on the same data — [Polaris](https://hkunlp.github.io/blog/2025/Polaris/).

**Over-filtering and starvation**
- Aggressive filtering (drop > 4/8, 19K left) "hinders training" — [Polaris](https://hkunlp.github.io/blog/2025/Polaris/).
- Data the 32B fails slowed convergence — [Difficulty-aware staged RL](https://arxiv.org/html/2504.00829v1).
- Filtering math by difficulty lowered HumanEval 82.3 → 73.1 while raising AIME24 15.8 → 21.7. The authors note easier-task transfer suffers — [Guru](https://arxiv.org/html/2506.14965).
- Too-hard single examples (π₁₂₀₈) fail — [1-shot RLVR](https://arxiv.org/html/2504.20571).

**Staleness**
- Absolute pass rates decorrelate in about 100 steps — [Fade](https://arxiv.org/html/2611.03625).
- Re-profiling can hurt (≈25 vs ≈32) — [sGPO](https://arxiv.org/html/2606.08854v1).
- Offline and online pass rates of top prompts diverge, 0.53 vs 0.87 — [CROPI](https://arxiv.org/html/2510.26491) [Sec for numbers].

**Forgetting and domain interference**
- Countdown-only RL on Qwen2.5-7B-Base cut code average 67.46 → 29.59 — [Can One Domain](https://arxiv.org/html/2507.17512v1).
- Math + Puzzle cut code by 22.56; LPB-only cut Countdown 24.35 → 2.47 for Instruct — [Can One Domain](https://arxiv.org/html/2507.17512v1).
- Selective forgetting of math after QA and CW, 66.49 → 57.66 — [Local perturbation](https://arxiv.org/html/2606.02398v1).
- Rigidity: an earlier domain constrains later learning; entropy carries over between stages — [MGS](https://arxiv.org/html/2602.02301).
- Including math prompts in RLHF cost 2% on AIME25 — [Nemotron-Cascade](https://arxiv.org/html/2512.13607v1).
- Easier domains finish rollouts sooner and skew realized mixtures in async RL — [Apriel-Reasoner](https://arxiv.org/abs/2604.02007) [Sec].
- IF and agent show little positive transfer from a mixture — [Fusion paradigms](https://arxiv.org/html/2608.27409v1).

**Evaluation and attribution artifacts**
- Random rewards give +21.4 on MATH500 for Qwen2.5-Math-7B (true reward +29.1), and fail on Llama3 and OLMo2 — [Spurious Rewards](https://arxiv.org/abs/2506.10947). LIMR and 1-shot RLVR both use Qwen2.5-Math as their main model.
- Checkpoint selection on test benchmarks; format reward alone reaches 65.0 MATH500 — [1-shot RLVR](https://arxiv.org/html/2504.20571).
- AIME sets of 15 or 30 problems shift about 6.7 or 3.3 points per question — [Hard Examples](https://arxiv.org/html/2508.14094v4), [Local perturbation](https://arxiv.org/html/2606.02398v1).
- Template mismatch: K&K 31.29 vs 94.29 — [Can One Domain](https://arxiv.org/html/2507.17512v1).

**Data errors that pass filters**
- Flawed problems survived difficulty estimation; an early data release had wrong difficulty fields — [Skywork-OR1](https://arxiv.org/html/2505.22312), [card](https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data).
- Weak > strong is used as a label-error flag — [Guru](https://arxiv.org/html/2506.14965).
- Guessable prompts (8 no-CoT tries) are removed — [Kimi](https://arxiv.org/html/2501.12599).

### Inferences
- For Countdown, label errors are impossible with an exact checker. The main filter risks are distributional:
  - Pass-rate filtering at fixed n removes easy additive patterns preferentially, compounding the generator bias noted in the census Q6.
  - Countdown-only RL may damage unrelated skills (code), which matters only if the reader evaluates them.
- A 0.6B Qwen3 model is outside the Qwen2.5-Math spurious-reward family. Still, any tiny-subset gain should be checked against a random-subset control with several seeds.

### Gaps
- No study measures cross-model reuse of a pass-rate filter directly (compute on model A, train model B), apart from Aperture's partial transfer test.

## Key Question 4: Replication status and cost and fit for Tunix

### Takeaway
Almost nothing here is independently replicated with seeds. The partial exceptions:
- AdaRFT re-run as a baseline (SPaRFT, 3 seeds).
- The Omni-Thinker order re-run on another model (Local perturbation), with a less favorable result.
- Rethinking-E2H-style negatives echoed by two other studies.
- LIMR beaten as a baseline by DEPO (secondary).

The cheapest methods with any evidence are k-sample pass-rate pre-passes (Polaris, Skywork, sGPO) and a static probe prior (Aperture).

### Cited Findings
**Replication**
- AdaRFT re-run: 78.9 ± 0.3 GSM8K on Qwen3-0.6B, below SPaRFT — [SPaRFT](https://arxiv.org/html/2508.05015v1).
- 1-shot π₁ and π₂ re-run as single-seed baselines on Qwen3-0.6B, numbers not captured — [SPaRFT](https://arxiv.org/html/2508.05015v1). No published non-Qwen failure found; a search summary noted model dependence — [emergentmind topic](https://www.emergentmind.com/topics/1-shot-rlvr) [Sec].
- LIMR beaten by DEPO, alongside LearnAlign — [DEPO review](https://liner.com/review/towards-high-data-efficiency-in-reinforcement-learning-with-verifiable-reward) [Sec].
- Omni-Thinker order re-run: sequential 64.25 vs joint 65.62 on Qwen3-4B-Thinking — [Local perturbation](https://arxiv.org/html/2606.02398v1).
- Negative E2H findings appear in three independent setups — [Rethinking E2H](https://arxiv.org/abs/2603.27226) (in census), [Reasoning Depth](https://arxiv.org/html/2605.26934v1), [Logic-RL](https://arxiv.org/html/2502.14768). sGPO and Curriculum as Transport report small positive effects.
- Polaris and Skywork were not replicated as recipes in anything I found. Both report DeepScaleR's 40K set as too easy for 7B distilled models — [Polaris](https://hkunlp.github.io/blog/2025/Polaris/), [Skywork-OR1](https://arxiv.org/html/2505.22312). That is consistent across two groups.
- Seeds:
  - 3 seeds: SPaRFT, Aperture.
  - 5 runs for the random-subset baseline: UFO-RL.
  - 1 seed: MoDoMoDo.
  - None reported: Kimi, Polaris, Skywork, INTELLECT-2, AceReason, Hard Examples, LIMR, 1-shot, CROPI, sGPO, NebulaExp, Guru, Can One Domain, MGS, Fusion paradigms, Local perturbation.

**Cost**
- sGPO profiling: about 1 GPU-hour, ≈7% of baseline — [sGPO](https://arxiv.org/html/2606.08854v1).
- Aperture probe: 14.7 to 18.5% of main-run rollouts — [Aperture](https://arxiv.org/html/2610.25325).
- UFO-RL: 1 greedy decode per prompt, up to 185x cheaper than 16 samples — [UFO-RL](https://arxiv.org/html/2505.12457v1).
- CROPI: 1.2 to 3.4 h per phase vs 5.2 to 13.7 h of training — [CROPI](https://arxiv.org/html/2510.26491v2).
- LIMR: needs a full training run on the pool — [LIMR](https://arxiv.org/html/2502.11886).
- MoDoMoDo: one full RL run per surrogate point, 11 seed runs — [MoDoMoDo](https://arxiv.org/html/2505.24871v2).

### Inferences
**Fit for GRPO or PPO on Tunix with vLLM on Countdown (my judgment)**
- **Cheapest and best supported: a k-sample pre-pass.** Generate Countdown goals, sample k=8 per goal with vLLM at training temperature, drop p=1, keep 10% of p=0, and log the histogram per operand count n.
  - On the reader's 100K-goal pool this is 800K short decodes with no backward pass. That is roughly the rollout volume of one training epoch at group size 8; the reader's actual group size would set the true ratio.
  - Because Countdown regenerates freely, drop-and-regenerate replaces Polaris-style shrinkage, so over-filtering does not shrink the pool.
- **Static ordering:** a phase order by n or by pass-rate bucket costs nothing (sGPO-style). Expect at most about 1 point, and the evidence includes ties and losses. Uniform mixing over n is a strong default (Reasoning Depth).
- **Group-size by difficulty (sGPO):** needs per-prompt G in the Tunix GRPO learner. Worth checking whether Tunix supports ragged groups.
- **Probe prior (Aperture):** a 512-goal, 6-epoch probe through the same Tunix pipeline, then a static weight vector. Best fit among learned static methods. Aperture reports the gains are recipe-specific, so recompute the probe when changing model or token cap.
- **PPO:** the zero-variance argument behind dropping p=0 and p=1 is GRPO-specific. With a critic, all-fail prompts still yield gradients, though noisy. Few papers here used PPO: LIMR (PPO), 1-shot's PPO check (33.8 vs 35.4), and LILO (PPO and VinePPO). The p=0 slice should probably be larger under PPO. This is an inference, untested.
- **Not recommended for Countdown:**
  - LIMR (needs a full run).
  - CROPI and LearnAlign (per-example gradients in JAX).
  - MoDoMoDo-style surrogates over many domains (many full runs).
  - The exception for MoDoMoDo is a small simplex over n, where about 10 short runs could fit a quadratic.

### Gaps
- No seeded, independent replication of Polaris, Skywork-OR1 filtering, LIMR, 1-shot RLVR, or Hard Examples was found.
- No paper evaluates any offline filter on PPO vs GRPO with the same data.
- A document titled "Curriculum Is Three Claims, Not One" surfaced in search, claiming random ordering does not reliably lose to difficulty order in RLVR. I could not verify its authorship or venue, so it is excluded — [lifeofresearch](https://lifeofresearch.com/articles/51/files/51/curriculum-three-claims-rlvr.pdf) [Sec, unverified].
