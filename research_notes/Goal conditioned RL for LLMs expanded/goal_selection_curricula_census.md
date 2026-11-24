# Goal selection for LLM post-training: census of curricula, generated tasks, and self-generated problems (2022 to November 2026)

## Read-depth key, query families, and coverage limits

### Takeaway
The area is much larger than the named examples suggest. I found well over 100 relevant papers, most of them unrefereed 2026 preprints. Only one paper was read cover to cover, so treat most numbers as the authors' own and unreplicated.

### Cited Findings
**Read-depth tags**
- **[Full]**: I read the entire converted text. Only [2610.39056](https://arxiv.org/abs/2610.39056) qualifies.
- **[Summarized]**: I read sections, tables, or keyword windows from the full text, not the whole paper.
- **[Abstract]**: I read the abstract only, sometimes shortened in the middle.
- **[Snippet]**: I saw only a search excerpt or a search tool's machine-written summary. Numbers at this tier are the weakest here.

**Query families tried**
- arXiv search page, 31 queries completed: curriculum with GRPO, post-training, RLVR, and verifiable rewards; prioritized GRPO; "prompt replay"; difficulty GRPO; automatic and teacher-student curriculum; task sampling; problem selection; self-evolving curriculum; Countdown with GRPO, LLM, and Qwen; Game of 24; self-play; Absolute Zero; variational problem synthesis; asymmetric self-play; data-free; zero data; proposer and solver; adversarial problem generation.
- Web search, 30 queries, many restricted to arxiv.org, aclanthology.org, openreview.net, or cs224r.stanford.edu: Prompt Replay; BAPO; Actor-Curator; E2H; closed-loop curricula; Countdown in several phrasings; skill composition; self-generated problems; environment generators and gyms; SynLogic; RLVE; ReSyn; PAIRED and UED; verifier exploitation; spurious rewards; count-based and novelty exploration; meta-RL; task-conditioned losses; synthetic transfer; backward and solution-first generation; Skew-Fit; MAP-Elites; autotelic agents; ACL and EMNLP curricula; Stanford course reports; OpenEnv, Atropos, and SYNTHETIC-2.
- Citation mining: I extracted reference titles matching curriculum, self-play, generation, and exploration terms from the downloaded papers and followed many of them.
- Corpus search: I keyword-searched 168 downloaded full texts and 478 arXiv records for classical GCRL terms (Skew-Fit, autotelic, ALP-GMM, POET, ACCEL, PAIRED, and others).

**Coverage limits**
- The arXiv API returned HTTP 429 on every attempt. Other sessions shared the IP, so API searches with many variants did not happen.
- The arXiv search page also rate-limited me. Of 93 planned queries, 62 did not run there, including environment generator, RLVE, Evol-Instruct, MetaMath, curiosity, learning progress, multi-task, meta-RL, reward hacking, and autotelic. Web search and citation mining covered these topics instead, so recall is lower for them than for curriculum and self-play.
- OpenReview and the ACL Anthology were searched only through web search. Lab reports were not swept systematically.
- Some paper tables did not survive HTML conversion, so a few Countdown numbers exist only in figures I could not read.
- "All papers that use Countdown" is not reachable with these tools. The Countdown list below is what I could verify, and it certainly misses papers that use Countdown only inside a table.

### Inferences
- Treat the Abstract-tier rows as a map of who claims what. Check the tables before citing a number.
- Most gains here are 1 to 5 points, and few papers report more than three or four seeds. [ClosedLoopGaussian](https://arxiv.org/abs/2610.39056) shows a four-seed standard deviation of 11 to 22 points on Countdown, larger than most reported gaps.

### Gaps
- No exhaustive list of Countdown users is possible without full-text search over arXiv.
- Atropos could not be confirmed from primary pages. Its only mention here is the [Reasoning Gym README](https://github.com/open-thought/reasoning-gym), seen through a search summary.

## Census table

### Takeaway
The table is grouped by idea category. The "Pitfall" column is empty when I saw none reported, which does not mean none exists.

### Cited Findings
**A. Prompt selection by pass rate or predicted difficulty**

| Paper | Idea | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [Online Difficulty Filtering, 2504.03380](https://arxiv.org/abs/2504.03380) | Keep intermediate-difficulty tasks; policy-improvement bound from success-rate variance | Math | Not noted | Up to +12% in under half the GRPO steps | | Abstract |
| [SPEED-RL, 2506.09016](https://arxiv.org/abs/2506.09016) | Online intermediate-difficulty selection | Not noted | Not noted | Signal-to-noise argument for intermediate prompts; numbers not seen | | Abstract, partial |
| [DOTS plus rollout replay, 2506.05316](https://arxiv.org/abs/2506.05316) | Attention-based difficulty from a small reference set | 6 model-dataset pairs | Not noted | 23 to 62% less training time at equal performance | | Abstract |
| [AdaRFT, 2504.05520](https://arxiv.org/abs/2504.05520) | Steer target difficulty from recent reward, on PPO | Competition math | Not noted | Up to 2x less training time | Needs difficulty annotations | Abstract |
| [MoPPS, 2507.04632](https://arxiv.org/abs/2507.04632) | Lightweight predictive model from optimization history, no extra rollouts | Countdown, MATH, Geometry | Qwen2.5-3B, 7B | 1.8x speedup on Countdown; 21% of DS rollouts | | Summarized |
| [PCL, 2510.01135](https://arxiv.org/abs/2510.01135) | Value model picks intermediate prompts | MATH, DeepScaleR | Not noted | 12.1x and 16.9x faster prompt identification | | Abstract |
| [VCRL, 2509.19803](https://arxiv.org/abs/2509.19803) | Reward variance sets curriculum | 5 math benchmarks | 2 models | Beats baselines; no number seen | | Abstract |
| [Prioritized Replay, 2601.02648](https://arxiv.org/abs/2601.02648) | Problem-level priority from empirical success, heap sampler, retesting | Math | Not noted | No number captured | Retesting to resist forgetting | Summarized, partial |
| [Goldilocks, 2602.14868](https://arxiv.org/abs/2602.14868) | Selector network predicts reward std | OpenMathReasoning, Polaris | Not noted | Up to 78% fewer steps to reach GRPO level | | Abstract |
| [Prompt Replay, 2603.21177](https://arxiv.org/abs/2603.21177) | Reuse medium-difficulty prompts only, stay on-policy | 6 math benchmarks | Llama-3.2-3B, Qwen3-8B | Faster early gains | Plateaus and converges with baseline; Qwen2.5-Math shows spurious-reward effects that invalidate ablations | Summarized |
| [InSight, 2603.01907](https://arxiv.org/abs/2603.01907) | Weighted mutual information: difficulty plus evidence | Countdown, math | Qwen3-0.6B, 4B and others | Countdown 71.57 to 76.70 (0.6B), 84.90 to 87.96 (4B), vs random | | Summarized |
| [KGPS, 2607.27610](https://arxiv.org/abs/2607.27610) | Kalman filter over per-prompt logit success | Math, CD-34, Geometry | Qwen3-0.6B, 4B and others | Countdown 74.85, 87.93; 0.25 and 0.70 over best baseline; 83% fewer rollouts than DS on DeepSeek-R1-Distill-7B | Baselines ignore drift; Spearman stabilizes at 0.75 to 0.85 | Summarized |
| [LEEPS, 2607.28077](https://arxiv.org/abs/2607.28077) | Latent explore-exploit prompt sampler | Not noted | Not noted | No number seen | Exploit-heavy selection narrows coverage | Abstract |
| [ThinkPrior, 2609.09075](https://arxiv.org/abs/2609.09075) | Beta priors from a smaller model's verified responses | Math | Qwen2.5-Math-7B | More than halves early silent groups; final accuracy comparable | | Abstract |
| [Arcus, 2609.38018](https://arxiv.org/abs/2609.38018) | Gaussian curriculum in arcsin-p coordinates, Kalman tracker, target set by pass@k objective | 6 math benchmarks | 3 backbones | +2.8 to 2.9 over GRPO; 48 to 57% fewer rollouts than DS | | Summarized |
| [DEPO, 2602.06375](https://arxiv.org/abs/2602.06375) | Difficulty estimation before rollouts | Math | Not noted | About 1.86x faster rollouts than DAPO | | Abstract |
| [DARE, 2605.09188](https://arxiv.org/abs/2605.09188) | Co-evolved estimator, symmetric Beta coverage | Math | Not noted | No number captured | Estimates go wrong under drift; selection alone yields limited final gains | Summarized |
| [Internalizing Judgment, 2605.11235](https://arxiv.org/abs/2605.11235) | Curriculum judgment inside the policy | Not noted | Not noted | Up to 2.1x speedup | Heuristics and auxiliary models can misalign | Abstract |
| [GradAlign, 2602.21492](https://arxiv.org/abs/2602.21492) | Select by gradient alignment | Non-stationary, imbalanced, low-utility pools | Not noted | Beats baselines; no number seen | | Abstract |
| [Graph difficulty, 2608.17941](https://arxiv.org/abs/2608.17941) | Graph-structured online difficulty | Multiple | Multiple | Better; no number seen | | Abstract |
| [DA3PO, 2608.27982](https://arxiv.org/abs/2608.27982) | Amplify advantage on hard prompts inside DAPO | Not noted | Not noted | Beats GRPO; no number seen | | Abstract |
| [DART-ES, 2610.06993](https://arxiv.org/abs/2610.06993) | Difficulty reweighting and replay for evolution strategies | GSM8K, math, Countdown | 5 base models; Qwen2.5-14B | Countdown 42.2, ES 63.6, DART-ES 67.9 at 14B | | Summarized |

**B. Rollout allocation and residual prompts**

| Paper | Idea | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [Knapsack RL, 2509.25849](https://arxiv.org/abs/2509.25849) | Budget per task as knapsack, up to 93 rollouts | Math | Not noted | Effective gradient ratio +20 to 40%; +2 to 4 points, peak 9 | | Abstract |
| [CurES, 2510.01037](https://arxiv.org/abs/2510.01037) | Sampling distribution and rollout count from gradient analysis | 8 math benchmarks | 1.5B, 7B | +3.30, +4.82 over GRPO | | Abstract |
| [Reinforce-Ada, 2510.04996](https://arxiv.org/abs/2510.04996) | Sequential sampling on hard prompts | Multiple | Not noted | Up to 2x faster convergence | Signal loss is undersampling, not model limit | Abstract |
| [AR3PO, 2509.25808](https://arxiv.org/abs/2509.25808) | Stop on first success; reuse past correct | 4 math | 7B, 8B | Up to 4.2x fewer responses than DAPO at comparable performance | | Abstract |
| [VIGOR, 2607.22002](https://arxiv.org/abs/2607.22002) | Add rollouts to highest-variance groups | Math, code | Qwen2.5-3B, Qwen3-8B | 2.3x fewer on math; 1.49x fewer on code | | Abstract |
| [AdaRoll-GRPO, 2610.37429](https://arxiv.org/abs/2610.37429) | Bayes-adaptive MDP allocation | Multiple | Multiple | Better at fixed budget; no number seen | | Abstract |
| [VSR, 2610.15888](https://arxiv.org/abs/2610.15888) | Neyman allocation over states; emergent reverse curriculum from prefix buffer | Math, Sokoban, BabyAI | Not noted | Beats GRPO on most benchmarks | | Abstract |
| [PREPO, 2511.00794](https://arxiv.org/abs/2511.00794) | Prompt perplexity orders tasks | Math | Qwen, Llama | Up to 3x fewer rollouts | | Abstract |
| [ERPO, 2511.04800](https://arxiv.org/abs/2511.04800) | Raise temperature on all-correct prompts | Math | Qwen2.5 series | Beats baselines; no number seen | Residual prompts grow with training | Abstract |
| [POPO, 2606.01281](https://arxiv.org/abs/2606.01281) | Replace ineffective groups with recent off-policy groups | Math, CD-34, Geometry | Qwen2.5-3B and others | CD-4 / CD-34: GRPO 39.0 / 64.3 at 205k rollouts; POPO 48.7 / 72.1 at 205k; DAPO 49.8 / 73.2 at 877k | Per-prompt history is weak on large pools | Summarized |
| [BAPO, 2602.20722](https://arxiv.org/abs/2602.20722) | Re-evaluate historically hard prompts, reuse high-quality rollouts | Math, CD-34, Geometry | Qwen2.5-Math-1.5B, 7B | CD-34 / CD-4: GRPO 62.94 / 35.88, DAPO 70.56 / 45.87, BAPO 73.00 / 47.50; average +12.5% over GRPO | Ablation without one component falls below GRPO (60.31 / 35.31) | Summarized |

**C. Bandits and learned curricula**

| Paper | Idea | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [SEC, 2505.14970](https://arxiv.org/abs/2505.14970) | Non-stationary bandit over categories, reward is absolute advantage | Countdown, Zebra, ARC-1D, math | Qwen2.5-3B, 7B | Countdown OOD 3B: random 0.479, ordered 0.321, SEC 0.542 | Gain vanishes at 7B on Countdown (0.566 vs 0.555) | Summarized |
| [DUMP, 2504.09710](https://arxiv.org/abs/2504.09710) | UCB across data distributions by advantage | Logic with multiple sources | Not noted | Faster and better; no number captured | | Abstract |
| [Actor-Curator, 2602.20532](https://arxiv.org/abs/2602.20532) | Neural curator trained on post-update improvement | Countdown, Zebra, ARC-1D, MATH, AIME | Qwen2.5-3B, Llama-3.2-3B | Countdown at 100 steps: uniform 44.74, SEC 58.87, PCL 57.24, AC 62.12; hard split 41.00, 51.50, 48.00, 58.00 | Cannot fix collapse from an unstable actor; extra compute | Summarized |
| [PAC, 2608.30528](https://arxiv.org/abs/2608.30528) | Thompson sampling on advantage scaled by reward progress | Countdown, Zebra, ARC, math, code, K&K | Qwen2.5-3B, 7B, 32B | Countdown 3B: random 0.285, SEC 0.271, DUMP 0.301, PAC 0.332 | Advantage-only utility misallocates budget | Summarized |
| [TAC, 2606.25178](https://arxiv.org/abs/2606.25178) | Adds gradient-alignment transferability across domains | Six domains | Qwen3-1.7B, Llama3.2-3B | Up to +2.8 over learnability-only bandit | Learnability-only over-commits to dominant domains | Abstract |
| [PGB, 2610.25704](https://arxiv.org/abs/2610.25704) | Cluster projected gradients into arms, predict future utility | Multiple | Multiple scales | 8.8 to 14.3% in-domain, 14.7 to 16.3% out-of-domain over uniform; 4.9 to 9.2% over curricula | Fixed categories mix optimization effects | Summarized |
| [Manifold Bandits, 2606.19750](https://arxiv.org/abs/2606.19750) | Bayesian bandit over a task tree in latent space | Not noted | Not noted | No number seen | Tradeoff of signal, coverage, and evaluation relevance | Abstract |
| [TDCS, 2608.17268](https://arxiv.org/abs/2608.17268) | Relative Transfer across difficulty levels | Multiple | Multiple | Beats schedules; no number seen | Curriculum effect varies by task | Abstract |

**D. Fixed and closed-loop schedules, and theory**

| Paper | Idea | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [E2H Reasoner, 2506.06632](https://arxiv.org/abs/2506.06632) | Probabilistic easy-to-hard, cosine and Gaussian | Blocksworld, Countdown, 3 math | Small LLMs, 1.5B to 3B | Countdown Hard: balanced 18.1, CL 31.5, E2H-G(0.5,0.5) 41.0; OOD 9.2, 12.6, 19.2 | Overfits trivial tasks without fading; other schedules land below balanced | Summarized |
| [ClosedLoopGaussian, 2610.39056](https://arxiv.org/abs/2610.39056) | Probes every 100 steps adapt pace and spread | Countdown n=2 to 5 | Llama-3.2-3B | GRPO 26.4 plus or minus 21.6; fixed E2H-G 35.0 plus or minus 11.4; closed-loop 42.4 plus or minus 14.0 | Bimodal GRPO (7.7 on two seeds); hand-tuned thresholds; deadlock risk | Full |
| [Step Harder, 2610.13669](https://arxiv.org/abs/2610.13669) | Staged bands by current pass rate | GSM8K | Qwen2.5-1.5B-Instruct | Fixed-medium 0.6449; next band up 0.6591; hardest 0.6405 | Non-monotonic; static plan drifts (see pitfalls) | Summarized |
| [Rethinking E2H, 2603.27226](https://arxiv.org/abs/2603.27226) | Fixed-budget comparison of schedules | MathGAP, PartWhole, Knights and Knaves | Several medium models | No robust gain over random, SFT or GRPO | Ordering negligible for deductive tasks | Summarized |
| [Reasoning Gym curriculum, 2505.24760](https://arxiv.org/abs/2505.24760) | Advance at 70% over 20 steps | Spell Backwards, Mini Sudoku, Count Primes | Qwen2.5-3B | Spell level 4: 30.0 to 70.67; Count Primes low range: 4.0 to 30.67 | Reward drops at each step up; Count Primes never advanced | Summarized |
| [Provable curriculum, 2511.07372](https://arxiv.org/abs/2511.07372) | Polynomial vs exponential sample complexity | Parity, Countdown, math, Blocksworld | Qwen2.5-1.5B for Countdown | Theory plus experiments; my extract missed the numbers | | Summarized |
| [Curriculum II, 2606.27721](https://arxiv.org/abs/2606.27721) | Curriculum weakens reference-model coverage to block length | Theory | None | Exponentially weaker condition | | Abstract |
| [Implicit curriculum, 2602.14872](https://arxiv.org/abs/2602.14872) | Outcome rewards induce implicit curriculum; grokking-type transitions | Synthetic, real runs | Not noted | Theory | Prolonged plateaus | Abstract |
| [Light-R1, 2503.10460](https://arxiv.org/abs/2503.10460) | Staged difficulty across SFT, DPO, RL | Math | 7B to 32B | AIME24 74.0 (14B) | Curriculum needs diverse stage datasets | Abstract |
| [FastCuRL, 2503.17287](https://arxiv.org/abs/2503.17287) | Stage-wise context scaling | Math | R1-Distill-1.5B | AIME24 49.6% | | Abstract |
| [AdaCuRL, 2511.09478](https://arxiv.org/abs/2511.09478) | Coarse-to-fine estimation, revisiting | Multiple | LLMs, MLLMs | No number seen | Names difficulty mismatch and forgetting | Abstract |
| [Learning Like Humans, 2505.08364](https://aclanthology.org/2025.emnlp-main.336/) | Re-estimate difficulty periodically | Math | Not noted | Adaptive beats predefined | | Snippet |
| [AdaC-GRPO, 2610.13184](https://arxiv.org/abs/2610.13184) | Online zone tracking | Visual Sudoku | Qwen2.5-VL-7B | Bridges 62.2% of gap to Gemini-2.5-Pro | Near-zero success halts RLVR | Abstract |
| [Bauer et al., 2604.18381](https://arxiv.org/abs/2604.18381) | Data composition | Counting, graph, spatial | Qwen3-4B | 100 mixed about equals 500 easy (5x) | Easy-100 fell from 0.89 to 0.59 with gradient spikes over 850x baseline | Summarized |
| [GRPO vs RFT, 2610.25812](https://arxiv.org/abs/2610.25812) | Preregistered test of Bauer's claim | Procedural counting | Qwen3-4B-Base | GRPO beats RFT by 10.9 points on curated | Mixed-data effect for GRPO inconclusive | Summarized |

**E. Reverse curricula, hints, and starting states**

| Paper | Idea | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [R3, 2402.05808](https://arxiv.org/abs/2402.05808) | Slide start state backward from demonstration | 8 tasks, GSM8K | Llama2-7B and others | +4.1 points average | | Abstract |
| [Guide-assisted starts, 2610.19349](https://arxiv.org/abs/2610.19349) | Start near completion, move handoff | BFCL, AppWorld | Three sizes, Qwen3-8B | All-fail groups 43% vs 26% and 33% early; 23%, 13%, and 12% at end | Finer handoffs alone do not help | Summarized |
| [MFC, 2609.13997](https://arxiv.org/abs/2609.13997) | Backward-chaining teacher prefix on unsolved problems | Math | 2 base models | 128 unsolvable problems match 2,000 corpus (about 16x) | Distribution-shift cost in the guided regime | Summarized |
| [Boundary-aware curriculum, 2606.22317](https://arxiv.org/abs/2606.22317) | Locate boundary by pass@k, teach near it | Math | Qwen, Llama, DeepSeek | Pass@256 +9.8 over base, +10.3 over vanilla | | Abstract |
| [Prefix control, 2607.07674](https://arxiv.org/abs/2607.07674) | Adaptive trace prefix for hard problems | Math, AIME | 0.6B, Qwen3-1.7B | 2.1x, 1.6x, 1.7x | | Abstract |
| [Cog-DRIFT, 2604.04767](https://arxiv.org/abs/2604.04767) | Reformulate hard instances | Math | Qwen, Llama | +4.72, +3.23 over next best | | Abstract |
| [SCRL, 2605.22074](https://arxiv.org/abs/2605.22074) | Verifiable subproblems from reasoning chains | Math | Qwen3-4B, 14B Base | +4.1, +1.9 over GRPO | | Abstract |
| [EvoCoT, 2508.07809](https://arxiv.org/abs/2508.07809) | Self-evolved CoT prefixes | Math | Qwen, DeepSeek, Llama | Solves previously unsolved; no number seen | | Abstract |
| [Ladders of Thought, 2609.25643](https://arxiv.org/abs/2609.25643) | Progressive simplified traces | QASC, StrategyQA | Small and mid | +16pp, +25pp | Dataset-dependent | Abstract |

**F. Model-generated problems and self-play**

| Paper | Idea | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [eva, 2411.00062](https://arxiv.org/abs/2411.00062) | Creator and solver with regret signal, PLR-style | Alignment | gemma-2-9b-it | Arena-Hard 51.6 to 60.1 (DPO), 52.6 to 62.4 (RLOO) | | Abstract |
| [Absolute Zero, 2505.03335](https://arxiv.org/abs/2505.03335) | Propose code tasks, executor verifies, proposer reward peaks at partial solvability | Math, code | Qwen2.5 coder, Llama3.1-8B | +5.7, +10.2, +13.2 at 3B, 7B, 14B | "Uh-oh moment" traces | Summarized |
| [Understanding self-play, 2510.27072](https://arxiv.org/abs/2510.27072) | Dynamics of AZR | Math, code | AZR-Coder-3B, 7B | Bounded by base model | Entropy still collapses | Summarized |
| [R-Zero, 2508.05004](https://arxiv.org/abs/2508.05004) | Challenger at edge of Solver ability | Math, general | Qwen3-4B-Base | +6.49, +7.54 | Has an instability section | Summarized |
| [SvS, 2508.14029](https://arxiv.org/abs/2508.14029) | Variational problems with identical answers from correct solutions | AIME, code | 3B to 32B | Pass@32 +18.3, +22.8 on AIME 24, 25 | Simple rewards produce problems that embed hints | Summarized |
| [SOAR, 2601.18778](https://arxiv.org/abs/2601.18778) | Teacher rewarded by student gain on hard set (bilevel meta-RL) | MATH, HARP hard subsets | Not captured | 4x pass@1, 2x pass@32 on MATH | Intrinsic rewards collapse; well-posedness matters more than correctness | Summarized |
| [PopuLoRA, 2605.16727](https://arxiv.org/abs/2605.16727) | Population of LoRA teachers and students, cross-evaluation | Code, math | 7B | Population mean beats baseline on 10 benchmarks | Single agent self-calibrates to easy | Abstract |
| [Prism, 2603.13309](https://arxiv.org/abs/2603.13309) | Cross-iteration coverage over embedding partition plus difficulty gate | Math | Not captured | Best on 6 of 7; +3.98 over R-Zero on AMC | Diversity collapse after a few iterations; BLEU penalty insufficient | Summarized |
| [DéjàQ, 2601.01931](https://arxiv.org/abs/2601.01931) | MAP-Elites archive, LLM mutators, learnability score | Math | Not captured | Better in and out of distribution | | Summarized |
| [SPADE, 2608.19197](https://arxiv.org/abs/2608.19197) | LLM writes executable gym environments; regret from hint gap | 8 benchmarks, tool use, games | Up to 30B | +5.3 over best fixed-environment baseline | Needs corpus grounding and environment memory | Summarized |
| [SPICE, 2510.24684](https://arxiv.org/abs/2510.24684) | Challenger mines corpus | Math, general | Qwen3-4B, 8B, OctoThinker | +8.9, +9.8 | Ungrounded self-play weaker | Summarized |
| [INFUSER, 2606.09052](https://arxiv.org/abs/2606.09052) | Generator rewarded by influence on target distribution | Math, code | Qwen3-8B-Base | Beats frozen 32B generator | Difficulty heuristics need not help | Abstract |
| [GASP (coding), 2603.15957](https://arxiv.org/abs/2603.15957) | Goalpost-guided asymmetric self-play | LiveCodeBench | Not noted | Pass@20 +2.5% | | Abstract |
| [PSV, 2512.18160](https://arxiv.org/abs/2512.18160) | Formal verifier grades proposals | Verus code | Not noted | Pass@1 up to 9.6x | Verification and difficulty-awareness essential | Summarized |
| [On-Policy Self-Training, 2610.32770](https://arxiv.org/abs/2610.32770) | Topics only, self-generated QA | Text, VQA | Not captured | Consistent improvement | | Abstract |
| [SeRL, 2505.20347](https://arxiv.org/abs/2505.20347) | Self-instruction, majority-vote rewards | Math | Multiple | On par with verifiable data | | Abstract |
| [Language Self-Play, 2509.07414](https://arxiv.org/abs/2509.07414) | Challenger and Solver in one model | Instruction, math, code | Llama-3.2-3B | Improves; no number seen | | Abstract |
| [SAGE, 2603.15255](https://arxiv.org/abs/2603.15255) | Critic filters to prevent curriculum drift | Math, code | Qwen-2.5-7B | 8.9% LCB, 10.7% OlympiadBench | Curriculum drift | Abstract |
| [Seirênes, 2605.11636](https://arxiv.org/abs/2605.11636) | Adversarial distractor generation | Math | 4B to 30B | +10.2, +9.1, +7.2 | | Abstract |
| [D²Evo, 2605.17037](https://arxiv.org/abs/2605.17037) | Dual difficulty-aware generator | Math | Not noted | Under 2K real samples | | Abstract |
| [GASP (adversarial), 2602.00173](https://arxiv.org/abs/2602.00173) | Corrupted context as curriculum | Robustness | 1.5B to 8B | Robust, often better clean | Corrupted context causes failures | Abstract |
| [Agent0, 2511.16043](https://arxiv.org/abs/2511.16043) | Curriculum agent plus tool executor | Math, general | Qwen3-8B-Base | 18%, 24% | | Abstract |
| [Tool-R0, 2602.21320](https://arxiv.org/abs/2602.21320) | Self-play for tool calling | Tool use | Not noted | 92.5% relative | | Abstract |
| [GenEnv, 2512.19682](https://arxiv.org/abs/2512.19682) | Simulator aligned to agent's zone of development | 5 agent benchmarks | 7B | Up to +40.3%; 3.3x less data | | Abstract |
| [SPELL, 2509.23863](https://arxiv.org/abs/2509.23863) | Questioner, responder, verifier | Long context | Qwen3-30B-A3B | Pass@8 +7.6 | | Abstract |
| [SPIRAL, 2506.24119](https://arxiv.org/abs/2506.24119) | Zero-sum games | 8 benchmarks | 4 models | Up to 10% | | Abstract |
| [GameSmith, 2610.13995](https://arxiv.org/abs/2610.13995) | Synthesized games | 13 benchmarks | Qwen3-4B-Base | 45.5 to 62.5; 64.9 with self-play | | Abstract |
| [LURE, 2608.21871](https://arxiv.org/abs/2608.21871) | Pursuit-evasion self-play | 3 environments | 3 families | OOD better than baselines | | Abstract |
| [MTA-Zero, 2610.33799](https://arxiv.org/abs/2610.33799) | Goldilocks generator reward | Deep search | Qwen3-VL-8B | 36.91 to 51.58 | | Abstract |
| [PhysEvolve, 2610.34921](https://arxiv.org/abs/2610.34921) | Model proposes simulator worlds | Physics | Qwen3-VL-8B | +8.8, +7.4, +24.4 | | Abstract |
| [Explorer-Zero, 2610.19868](https://arxiv.org/abs/2610.19868) | Proposer explores, records states as goals | ALFWorld, ScienceWorld, AppWorld | 30B | 59.67% vs 62.65% for human tasks | | Abstract |
| [State2State, 2608.04934](https://arxiv.org/abs/2608.04934) | Explored states become reach-this-state tasks | ALFWorld, ScienceWorld | Not noted | Improves; no number seen | | Abstract |
| [OptiScribe, 2609.37356](https://arxiv.org/abs/2609.37356) | Challenger rewarded by solver hardness | MILP | Gemma-4-12B, Qwen3.5-4B | Median search nodes 1.7 to 5x | | Abstract |
| [VHG, 2605.06660](https://arxiv.org/abs/2605.06660) | Verifier validity plus solver difficulty | Integrals, math | Not noted | Beats baselines; no number seen | | Abstract |
| [Self-Play Only Evolves, 2603.02218](https://arxiv.org/abs/2603.02218) | Position on learnable information gain | Conceptual | None | | Loops plateau when tasks stop adding information | Abstract |
| [Allen and Stäblein, CS224R](https://cs224r.stanford.edu/projects/pdfs/Finn%20Staeblein%20submission_416286016/CS244r_final_report-2.pdf) | Conjecturer and prover on Countdown | Countdown | Qwen2.5-0.5B | RLOO 0.547; best joint 0.515 at about 6x fewer update samples | Fails in opposite directions (see pitfalls) | Summarized |

**G. Procedural and generated environments, and offline synthesis**

| Paper | Idea | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [Frontier Learning, 2609.35426](https://arxiv.org/abs/2609.35426) | ACCEL-style level buffer with regret and mutation over generator parameters | Countdown, Sokoban, Decimal, Dice, Largest Island | Qwen3-4B, Llama-3.2-3B, Olmo3-7B | Countdown 50.9 plus or minus 0.5 vs DR 44.7, Uniform 44.2, PLR 44.3, SEC 40.1; Dice 71.8 vs best baseline 33.3 | Needs parameterized generator; buffer growth without mutation only 33.5 | Summarized |
| [RLVE, 2511.07317](https://arxiv.org/abs/2511.07317) | Each environment raises its own difficulty | 400 environments | 1.5B, Qwen2.5-7B-Base | +3.37 vs +0.49 at over 3x compute | Static low cap saturates; static high cap starves | Summarized |
| [Reasoning Gym, 2505.24760](https://arxiv.org/abs/2505.24760) | 100+ generators and verifiers | Many | Qwen2.5-3B | Math transfer; see Q3 | Difficulty cliff | Summarized |
| [SynLogic, 2505.19641](https://arxiv.org/abs/2505.19641) | 35 logic tasks with verifiers, tunable | BBEH, math, code | 7B, 32B | +6 on BBEH over DeepSeek-R1-Distill-Qwen-32B | | Abstract |
| [Enigmata, 2505.19914](https://arxiv.org/abs/2505.19914) | Puzzle generators, multi-task | Puzzles | Not captured | Contents page only | | Snippet |
| [ReSyn, 2602.20117](https://arxiv.org/abs/2602.20117) | LLM writes generator and verifier | BBH, BBEH, math | Qwen2.5-7B-Instruct | BBH: verifier 75.24, code 74.94, answer 68.83; 27% relative on BBEH | At fixed 16K, 400 environments 75.19, 100 environments 69.85 | Summarized |
| [Synthetic code RL, 2603.24202](https://arxiv.org/abs/2603.24202) | Multi-turn teacher refines by student pass rate, stepping stones | Code, math | Llama3.1-8B, Qwen3-8B, Qwen2.5-32B | Consistent in-domain gain | Easy overfits; hard-only lags in domain; schedule differences not always significant | Summarized |
| [MagicBeanStalk, 2610.12659](https://arxiv.org/abs/2610.12659) | Decompose hard seeds, grow calibrated families | 8 math, finance | gpt-oss-120b, DeepSeek v4 Flash | 61.2 to 69.8, 72.4 to 77.9 | 88% of 78K corpus is zero-advantage | Summarized |
| [QbQ, 2608.01522](https://arxiv.org/abs/2608.01522) | Each round seeds variants from pass@16 of 8 to 15 | AIME | Qwen2.5-Math-7B | 5.6 to 16.5 vs 12.5 and 14.5 static | Static training plateaus | Abstract |
| [Multi-hop synthetic, 2603.02091](https://arxiv.org/abs/2603.02091) | Fictional rule-generated data | Multi-hop | Not captured | Better on real benchmarks | | Summarized |
| [PromptCoT, 2503.02324](https://arxiv.org/abs/2503.02324) | Concept to rationale to problem | MATH, AIME | Qwen2.5-Math-7B | +1.2 vs Evol-Instruct -5.6, KPDDS -7.3 relative to instruct baseline | Evol-Instruct and KPDDS data are easy | Abstract |
| [PromptCoT 2.0, 2509.19894](https://arxiv.org/abs/2509.19894) | EM loop on rationales | AIME, code | Qwen3-30B | +4.4, +4.8, +5.3 | | Abstract |
| [ScaleDiff, 2509.21070](https://arxiv.org/abs/2509.21070) | Generator trained on difficult problems | Math | Not noted | No number captured | | Abstract, partial |
| [Symbolic generation, 2602.19187](https://arxiv.org/abs/2602.19187) | Modify symbolic form, ground truth from SymPy or SMT | Math | Small open models | No number captured | Open-loop pipelines do not adapt | Abstract, partial |
| [RV-Syn, 2504.20426](https://arxiv.org/abs/2504.20426) | Compose operations into graphs, back-translate | Math | Not noted | No number captured | | Abstract, partial |
| [MathGenie, 2402.16352](https://arxiv.org/abs/2402.16352) | Augment solutions, back-translate to questions | Math | Not noted | Not captured | Forward augmentation can break constraints | Snippet |
| [RevThink, 2411.19865](https://arxiv.org/abs/2411.19865) | Backward question with consistency filter | Multiple | Teacher and student | Not captured | | Snippet |
| [MetaMath, 2309.12284](https://arxiv.org/abs/2309.12284) | Rewrites and masked backward questions, SFT | GSM8K, MATH | LLaMA-2 7B, 70B | 7B: 66.5, 19.8 | SFT, not RL | Abstract |
| [Evol-Instruct, 2304.12244](https://arxiv.org/abs/2304.12244) | LLM rewrites to more complex prompts, SFT | Instruction following | LLaMA | Beats Alpaca, Vicuna | SFT, not RL | Abstract |
| [MuggleMath, 2310.05506](https://arxiv.org/abs/2310.05506) and [MathScale, 2403.02884](https://arxiv.org/abs/2403.02884) and [KPDDS, 2403.02333](https://arxiv.org/abs/2403.02333) | Forward query augmentation or concept-driven | Math | Not noted | Not captured | Not reverse methods | Snippet |

**H. Exploration and diversity in rollouts**

| Paper | Idea | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [MERCI, 2510.16614](https://arxiv.org/abs/2510.16614) | Coin Flipping Network pseudo-counts over trajectories | Math | Not noted | Better; no number seen | | Abstract |
| [CDE, 2509.09675](https://arxiv.org/abs/2509.09675) | Perplexity and multi-head critic variance | AIME | Not noted | About +3 on AIME | Calibration collapse; embedding counts concentrate | Abstract |
| [Outcome-based, 2509.06941](https://arxiv.org/abs/2509.06941) | UCB over final answers, batch repetition penalty | Math | Llama-3.1-8B, Qwen-2.5-7B-Base | Better on nearly all pass@k | Vanilla over-optimizes late | Abstract |
| [TRE, 2602.03635](https://arxiv.org/abs/2602.03635) | Entropy limited to trust region | MATH, Countdown, HH | Qwen2.5-1.5B, 7B | Plain entropy: Countdown 64.12 to 63.20 at 1.5B | Entropy alpha 0.01 drops 30% even at T=32 | Summarized |
| [Entropy advantage, 2506.14758](https://arxiv.org/abs/2506.14758) | Per-token entropy added to advantage | Math | Not noted | Pass@K gains | | Abstract |
| [Pass@k training, 2508.10751](https://arxiv.org/abs/2508.10751) | Reward is Pass@k | Enigmata | Qwen2.5-7B-Ins | Better; no number seen | Pass@1 converges to local optimum | Abstract |
| [ROVER, 2509.24981](https://arxiv.org/abs/2509.24981) | Q-values of a uniform random policy | TinyZero Countdown, math | Qwen2.5-3B, Qwen3-8B-Base | +8.2 pass@1, +16.8 pass@256; example 17 vs 3 distinct equations | GRPO with KL 0.01 worse | Summarized |
| [LATR, 2510.24302](https://arxiv.org/abs/2510.24302) | Branch and prune during rollouts | Countdown, math | Qwen2.5-3B | Countdown GRPO 65.9 to 70.9, DAPO 70.7 to 74.7 | | Summarized |
| [DATPO, 2609.08650](https://arxiv.org/abs/2609.08650) | Difficulty-adaptive tree with sentence entropy | Math | Not noted | Better pass@k | | Abstract |
| [G²RL, 2512.15687](https://arxiv.org/abs/2512.15687) | Novel gradient directions get reward scaling | Math, general | Qwen3-base 1.7B, 4B | Better; no number seen | Entropy and external comparators are surface-level | Abstract |
| [LIE, 2602.11748](https://arxiv.org/abs/2602.11748) | Length reward with redundancy penalty | Math | Qwen3, Llama | +4.4% in domain, +2.7% out | | Abstract |
| [EXPO, 2605.09923](https://arxiv.org/abs/2605.09923) | Adaptive KL and Gaussian curriculum | Math | 8B | AIME25 pass@32 63.33 to 76.67 | | Abstract |
| [Locked at the Entrance, 2608.29188](https://arxiv.org/abs/2608.29188) | Enumerate Countdown solution families | Countdown, math | 7B, 14B | Interpolation +37% coverage | RLVR collapses early steps; SFT keeps over 2x coverage | Abstract |
| [HAMMER, 2509.25240](https://arxiv.org/abs/2509.25240) | Diversity-ordered training data | Multiple | Not noted | 3 to 4% | Difficulty ordering leaves local optimum | Abstract |
| [Differential smoothing, 2511.19942](https://arxiv.org/abs/2511.19942) | Provable correctness and diversity | Countdown, math | 1B to 7B | Up to 6.7% on AIME24 | | Abstract |
| [Evol-RL, 2509.15194](https://arxiv.org/abs/2509.15194) | Majority vote plus embedding novelty, label-free | AIME | Qwen3-4B-Base | Pass@1 4.6 to 17.1 on AIME25 | Selection-induced diversity collapse | Abstract |

**I. Multi-task training, conditioning, and meta-RL**

| Paper | Idea | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [GoLongRL, 2605.19577](https://arxiv.org/abs/2605.19577) | Task-level mean normalization with difficulty weights | Long context, 9 task types | Qwen3-30B-A3B | Better than vanilla GRPO | Per-prompt std distorts within-task difficulty | Abstract |
| [MO-GRPO, 2509.22047](https://arxiv.org/abs/2509.22047) and [CorrGRPO, 2609.36820](https://arxiv.org/abs/2609.36820) | Normalize multi-reward advantage | Multi-objective | 0.5B to 8B for CorrGRPO | Improves | GRPO biased to high-variance rewards | Snippet, Abstract |
| [Orbit, 2602.04089](https://arxiv.org/abs/2602.04089) | Cross-episode meta-RL | Unseen environments | Qwen3-14B | Matches GPT-5.2 per abstract | | Abstract |
| [LaMer, 2512.16848](https://arxiv.org/abs/2512.16848) | Cross-episode meta-RL plus reflection | Sokoban, MineSweeper, Webshop | Not noted | 11%, 14%, 19% | | Abstract |
| [MetaEvolve, 2607.21971](https://arxiv.org/abs/2607.21971) | Train self-refinement on code | 7 coding benchmarks | Not noted | +10.01 ID, +24.12 OOD | | Abstract |
| [RLT, 2506.08388](https://arxiv.org/abs/2506.08388) | RL-trained teacher, reward is student test | Math, Countdown | 7B | Zero-shot beats direct Countdown RL | See Q6 | Summarized |
| [ReMA, 2503.09501](https://arxiv.org/abs/2503.09501) | Meta-thinking and execution agents | Math, judge | Not noted | Beats single-agent RL | | Abstract |
| [MAGELLAN, 2502.07709](https://arxiv.org/abs/2502.07709) | Predict learning progress over goal embeddings | Interactive goal space | LLM agent | Only method to fully master large goal space | Expert groupings are brittle | Abstract |
| [LMA3, 2305.12487](https://arxiv.org/abs/2305.12487) | Pretrained LM as goal generator and relabeler | Text environment | LM | Masters many skills | | Snippet |

**J. Other Countdown uses are listed under Q6. Reward hacking and audits are listed under Q7.**

### Inferences
- The categories overlap. POPO and BAPO are selection as well as replay, and E2H is a schedule as well as a task decomposition.

### Gaps
- Rows marked "Not noted" or "no number seen" reflect my read depth, not missing information in the paper.

## Key Question 1: Curricula for LLM RL, with measured effects

### Takeaway
Curricula help mostly at small model size and on hard or out-of-distribution splits, usually by a few points. Results for the same method on the same task disagree across papers, and easy-to-hard ordering has clear negative results.

### Cited Findings
**Replication spread on Countdown**
- SEC reports OOD 0.542 vs random 0.479 at Qwen2.5-3B, and 0.555 vs 0.566 at 7B — [SEC](https://arxiv.org/abs/2505.14970).
- Actor-Curator reproduces a large SEC gain over uniform at Qwen2.5-3B: 58.87 vs 44.74 — [Actor-Curator](https://arxiv.org/abs/2602.20532).
- PAC reports SEC below random at Qwen2.5-3B on a very hard split: 0.271 vs 0.285 — [PAC](https://arxiv.org/abs/2608.30528).
- Frontier Learning reports SEC below uniform at Qwen3-4B-Base: 40.1 plus or minus 8.1 vs 44.2 plus or minus 4.0 — [Frontier Learning](https://arxiv.org/abs/2609.35426).

**Easy-to-hard: conflicting evidence**
- E2H reports Countdown Hard 41.0 for E2H-G(0.5,0.5), 31.5 for classic CL, and 18.1 for balanced sampling — [E2H](https://arxiv.org/abs/2506.06632).
- SEC reports its difficulty-ordered baseline well below random: OOD 0.321 vs 0.479 — [SEC](https://arxiv.org/abs/2505.14970). These two results contradict each other on Countdown.
- A fixed-budget study on MathGAP, PartWhole, and Knights and Knaves finds no robust advantage over random in accuracy or length, under SFT and GRPO — [Rethinking E2H](https://arxiv.org/abs/2603.27226).
- Theory says curriculum can give polynomial instead of exponential sample complexity when stage difficulty rises moderately — [Provable curriculum](https://arxiv.org/abs/2511.07372). A related result reduces the required coverage to a block length much shorter than the full sequence — [Curriculum II](https://arxiv.org/abs/2606.27721).
- A proposed explanation is cross-difficulty transfer: curriculum works when learning at one level transfers to the next — [TDCS](https://arxiv.org/abs/2608.17268).

**Stanford course reports on Countdown, Qwen2.5-0.5B (student work, not peer-reviewed)**
- Adaptive curriculum 59.3%, online 58.9%, fixed 57.5%, baseline 53.9%. Hard bucket 12.5 to 20.7. Accuracy fell to 43.6% at 16 buckets — [Chan, Huang, Zhang](https://cs224r.stanford.edu/projects/pdfs/Darren%20Chan%20Jayna%20Grace%20Huang%20Sophie%20Zhang%20submission_416260291/CS224R_Final_Report.pdf).
- LLM-scored tiers: Pass@1 60.6%, about 5 points above uniform and heuristic tiers; Pass@16 76.0 vs 72.0 — [Weisdorf, Bollyky](https://cs224r.stanford.edu/projects/pdfs/Louis%20Weisdorf%20Laszlo%20Bollyky%20submission_416271112/CS_224R___Final_Project_Report.pdf).
- Optimal-transport curriculum: overall pass@1 about 0.57 for both arms, with gains on harder bins (+0.15, +0.10, +0.09) and small losses on the easiest — [Citrenbaum, Cowan, Echarghaoui](https://cs224r.stanford.edu/projects/pdfs/Cole%20A%20Citrenbaum%20Noah%20Cowan%20Aymen%20Echarghaoui%20submission_416280760/Final_Project_CS224R_OT_based_Curriculum_Learning__Copy_-3.pdf).

**Prioritized prompts and replay**
- Prompt Replay gets about 30% more steps on Qwen3-8B, per my [earlier notes](../Goal%20conditioned%20RL%20for%20LLMs/off_policy_reuse.md) (not re-checked here), with early gains that converge to baseline — [Prompt Replay](https://arxiv.org/abs/2603.21177).
- BAPO's average +12.5% over GRPO comes with 733k rollouts vs DAPO's 1921k on math, per my [earlier notes](../Goal%20conditioned%20RL%20for%20LLMs/off_policy_reuse.md). Countdown numbers are in the census — [BAPO](https://arxiv.org/abs/2602.20722).
- Removing one BAPO data component drops Countdown below GRPO — [BAPO](https://arxiv.org/abs/2602.20722).

**Advantage-based arms vs other signals**
- PAC argues absolute advantage measures update size, not whether reward improves — [PAC](https://arxiv.org/abs/2608.30528).
- TAC adds whether a domain's step helps other domains, with under 1% overhead — [TAC](https://arxiv.org/abs/2606.25178).
- Arcus shows GRPO's normalized update is uniform in arcsin-p away from two boundaries. So pass rate 0.5 is not privileged by the update itself, and the sampling target should follow from the pass@k objective and from waste — [Arcus](https://arxiv.org/abs/2609.38018).
- Moderate targets are not always best: a staged curriculum reached 0.6591 one band above medium, 0.6449 at fixed medium, and 0.6405 at the hardest band — [Step Harder](https://arxiv.org/abs/2610.13669).

### Inferences
- The disagreement on SEC and ordered curricula probably reflects differences in difficulty bucketing, step budget, and evaluation split. No paper I read controls for these. I would not rely on any single reported gain for Countdown.
- The Arcus result implies that "aim for 50%" is partly an artifact of zero-variance waste, not a property of the signal. This is my reading of its propositions.
- For the reader's PPO runs, the zero-signal logic behind 50% targeting is GRPO-specific. A learned baseline gives nonzero advantage when all rollouts fail, so PPO selection may need a different target. No paper I found tests this directly.

### Gaps
- I found no multi-seed head-to-head of SEC, DUMP, AdaRFT, E2H, and closed-loop on Countdown. [ClosedLoopGaussian](https://arxiv.org/abs/2610.39056) names this as future work.
- Few papers report selection effects on PPO. SEC and AdaRFT do. My earlier note records SEC's PPO Countdown OOD as 0.159 to 0.224 (not re-checked here).

## Key Question 2: Problem generation and data synthesis in the RL loop

### Takeaway
UED, PLR, and ACCEL ideas have now reached LLMs through Frontier Learning, eva, and SPADE, and quality-diversity through DéjàQ. Grounding appears decisive: teacher rewards tied to real corpora or real student progress outperform intrinsic difficulty rewards in the papers that compare them.

### Cited Findings
**UED-like methods**
- Frontier Learning explicitly follows ACCEL: a dynamic level buffer, regret from binary rollouts, mutation. On 500-step Dice, PLR with exploration only reaches 33.5, PLR with mutation 62.5, and the full method 71.8, so mutation drives the gain — [Frontier Learning](https://arxiv.org/abs/2609.35426).
- On Countdown it reaches 50.9 plus or minus 0.5, with evaluation levels excluded from all training paths — [Frontier Learning](https://arxiv.org/abs/2609.35426).
- SPADE has the LLM write gym-style environments, with regret estimated from the gap between hinted and unhinted reward — [SPADE](https://arxiv.org/abs/2608.19197).
- eva casts post-training as a creator and solver game with regret signals — [eva](https://arxiv.org/abs/2411.00062).
- RLVE moves each environment's difficulty up as the policy succeeds — [RLVE](https://arxiv.org/abs/2511.07317).
- MILP generation trains a challenger on solver effort, reaching up to 15.6x median search nodes at 4B — [OptiScribe](https://arxiv.org/abs/2609.37356).

**Grounded vs intrinsic teacher rewards**
- SOAR rewards the teacher with student gain on real hard problems, and reports this beats intrinsic learnability, which shows instability and diversity collapse — [SOAR](https://arxiv.org/abs/2601.18778).
- SPICE, grounded in a corpus, gains +9.1 over base at Qwen3-4B-Base and surpasses ungrounded self-play in all reported cases — [SPICE](https://arxiv.org/abs/2510.24684).
- INFUSER rewards the generator by an influence score on the target distribution — [INFUSER](https://arxiv.org/abs/2606.09052).
- SPADE names grounding and environment memory as critical — [SPADE](https://arxiv.org/abs/2608.19197).

**Coverage pressure and populations**
- Prism adds cross-iteration coverage over an embedding partition. Its authors report that a difficulty signal alone gives no pressure to cover the space, and that R-Zero's BLEU penalty is local and lexical — [Prism](https://arxiv.org/abs/2603.13309).
- DéjàQ keeps a MAP-Elites archive with LLM mutators — [DéjàQ](https://arxiv.org/abs/2601.01931).
- PopuLoRA: a single agent self-calibrates to easy problems, while cross-evaluation between populations sustains complexity and coverage — [PopuLoRA](https://arxiv.org/abs/2605.16727).

**Environment scaling**
- More training environments help on held-out environments — [RLVE](https://arxiv.org/abs/2511.07317). At about 16K total instances, 400 environments give 75.19 on BBH vs 69.85 for 100 — [ReSyn](https://arxiv.org/abs/2602.20117).
- 20K problems across four environments generalize better out of domain than 20K in one — [Synthetic code RL](https://arxiv.org/abs/2603.24202).
- Hub and tooling: [Prime Intellect Environments Hub](https://primeintellect.ai/blog/environments), [Verifiers OpenEnv integration](https://www.mintlify.com/primeintellect-ai/verifiers/integrations/openenv), and [Reasoning Gym](https://github.com/open-thought/reasoning-gym). I read these only through search summaries.

### Inferences
- "Regret" means different things here. Frontier uses a proxy from rollout groups, SPADE a hint gap, and eva an advantage-like estimate. None is PAIRED's protagonist-antagonist return gap, so the theory does not carry over directly.
- For a small model on Countdown, the course report in Q7 suggests the proposer's learning may not be worth its cost. A parameterized level buffer gets the adaptive distribution with no second policy, and Frontier's Countdown result used that design.

### Gaps
- I found no paper applying regret-based generation to Countdown with a learned proposer, apart from one Stanford course report.
- I found no controlled comparison of Frontier Learning and SPADE-style generation on one task.

## Key Question 3: Synthesizing verifiable tasks, and transfer to real tasks

### Takeaway
Writing verifiers is the current leverage point, since it lets a generator specify problems it cannot solve. Transfer from synthetic reasoning to real benchmarks is repeatedly reported, but the evidence for Countdown specifically is weak.

### Cited Findings
**Construction types**
- Backward from answer: MetaMath masks a number and solves for it; RevThink filters by forward and backward agreement; both seen in a search summary — [MetaMath](https://arxiv.org/abs/2309.12284), [RevThink](https://arxiv.org/abs/2411.19865).
- Solution-first: MathGenie augments solutions and back-translates to questions, because forward augmentation can break hidden constraints — [MathGenie](https://arxiv.org/abs/2402.16352). RV-Syn builds executable computational graphs as blueprints, then back-translates — [RV-Syn](https://arxiv.org/abs/2504.20426).
- Symbolic space: modifications in SymPy or SMT form give ground truth automatically — [Symbolic generation](https://arxiv.org/abs/2602.19187).
- Same-answer variation: SvS keeps the reference answer and changes the problem — [SvS](https://arxiv.org/abs/2508.14029).
- Verifier-first: ReSyn's ablation gives BBH 75.24 for verifier supervision, 74.94 for code-derived answers, 68.83 for LLM answers; BBEH is nearly flat at 14.61, 14.24, 14.33 — [ReSyn](https://arxiv.org/abs/2602.20117).
- Forward rewriting can produce easy data: Evol-Instruct problems scored 65.9 accuracy vs PromptCoT 48.9 on a strong model, and fine-tuning deltas were -5.6 vs +1.2 — [PromptCoT](https://arxiv.org/abs/2503.02324).

**Policy-calibrated synthesis**
- About 88% of a pooled 78K math corpus is all-pass or all-fail for a fixed policy and budget. Training on it gave +1.1, its best filtered subset +5.8, synthesized families +8.6 — [MagicBeanStalk](https://arxiv.org/abs/2610.12659).
- QbQ: static augmentation capped at 12.5 and 14.5; seeding each round from problems the model mostly solves reached 16.5 — [QbQ](https://arxiv.org/abs/2608.01522).

**Transfer from synthetic to real**
- Reasoning Gym: an RG-Math model gained +0.5, +9.7, and +7.66 on three external benchmarks (GSM8K, MATH, and Big-Bench Hard; I did not verify column order), and 54.63 to 60.25 on MMLU-Pro Math — [Reasoning Gym](https://arxiv.org/abs/2505.24760).
- ReSyn: 14% and 27% relative on BBH and BBEH, seen in a search summary and the abstract — [ReSyn](https://arxiv.org/abs/2602.20117).
- Fictional multi-hop data improves real benchmarks, which the authors attribute to learned knowledge composition — [Multi-hop synthetic](https://arxiv.org/abs/2603.02091).
- SPIRAL: zero-sum games give up to 10% across 8 benchmarks — [SPIRAL](https://arxiv.org/abs/2506.24119).
- Composition is asymmetric: decomposed-skill training does not reliably transfer to composed tasks, while composed-task training transfers back more readily — [Compositional reasoning](https://arxiv.org/abs/2609.19465).

**Transfer from Countdown specifically**
- Qwen2.5-1.5B-Instruct trained only on Countdown: GSM8K 48.4 to 50.3 (PPO), 50.8 (GRPO), 53.3 (DAPO without DS). MATH and BBH gains are marginal — [Comparative analysis](https://arxiv.org/abs/2512.07611).
- A Qwen model trained on Countdown goes from 38% to 50% on 200 MATH questions, with backtracking 0.15 to 0.59. This depends on prompt format — [Four Habits](https://arxiv.org/abs/2503.01307).
- A 3B model beats baselines on four of five benchmarks after 850 steps — [RL is all you need](https://arxiv.org/abs/2503.09512).
- Direct RL on Countdown scores only marginally above students distilled from questions with no Countdown examples: 50.8 vs 49.2. Over 98.5% of the final solved sets overlap between direct RL and the RL-free Bespoke-7B baseline — [RLT](https://arxiv.org/abs/2506.08388).
- A string-function compositional RL model reaches 35% on unseen Level-3 Countdown when it already has the Countdown atomic skills — [f(g(x)) composition](https://arxiv.org/abs/2509.25123).

**Transfer warnings**
- Random rewards gave Qwen2.5-Math-7B +21.4 on MATH-500 vs +29.1 from real rewards, in a search summary — [Spurious Rewards](https://arxiv.org/abs/2506.10947).
- A rival account attributes these gains largely to contamination, and finds only accurate rewards help on clean data — [Reasoning or Memorization](https://arxiv.org/abs/2507.10532).

### Inferences
- Transfer claims on Qwen need a random-reward control and a decontamination check. Prompt Replay separately warns about Qwen2.5-Math as a sole testbed.
- The RLT overlap suggests direct Countdown RL at 7B mostly re-weights what an RL-free model can already solve. That study used one model size and setup, and it conflicts in spirit with [f(g(x)) composition](https://arxiv.org/abs/2509.25123) and [Skill composition](https://arxiv.org/abs/2512.01775), which report new compositions.

### Gaps
- I did not extract quantified LLM-written verifier error rates for ReSyn or for RLVR in general. The closest figure, for LLM test augmentation, is in Q7.
- I did not read Evol-Instruct or MetaMath beyond the abstracts, since they are SFT-era methods.

## Key Question 4: Intrinsic motivation and curiosity for LLMs

### Takeaway
Exploration in LLM RL is active but immature. Plain entropy bonuses do little or harm, the better methods act on structure such as final answers or early branching, and classical count-based ideas need adapting because rollouts are hard to embed and count.

### Cited Findings
- Entropy: plain entropy changes Countdown from 64.12 to 63.20 at 1.5B, and a coefficient of 0.01 drops 30% even at horizon 32. TRE attributes this to probability mass leaking into invalid tokens — [TRE](https://arxiv.org/abs/2602.03635).
- Counts: MERCI uses a Coin Flipping Network over trajectories — [MERCI](https://arxiv.org/abs/2510.16614). CDE reports that embedding-based counts concentrate heavily, seen in a search excerpt, and links critic variance to a count bonus — [CDE](https://arxiv.org/abs/2509.09675).
- Outcome counts: UCB-style bonuses over final answers rely on reasoning tasks having few distinct answers — [Outcome-based](https://arxiv.org/abs/2509.06941).
- Gradient novelty: rollouts that open new update directions get a reward scale — [G²RL](https://arxiv.org/abs/2512.15687).
- Diversity by construction: tree rollouts gain 4.5% on Countdown on average — [LATR](https://arxiv.org/abs/2510.24302). ROVER's random-policy Q reports +8.2 pass@1 and +17.6% diversity — [ROVER](https://arxiv.org/abs/2509.24981).
- Where breadth is lost: on Countdown, whose solutions can be enumerated into entrance families, RLVR narrows at early steps; SFT keeps over twice the coverage, and parameter interpolation with early checkpoints adds 37% coverage at no pass@1 cost — [Locked at the Entrance](https://arxiv.org/abs/2608.29188).
- Data as exploration: updating training problems mitigates entropy collapse — [SvS](https://arxiv.org/abs/2508.14029). Self-play models remain bounded by base-model support, though they lose less at large k — [Understanding self-play](https://arxiv.org/abs/2510.27072). Curriculum with teacher hints can push pass@256 beyond base — [Boundary-aware](https://arxiv.org/abs/2606.22317).
- Learning-progress rewards: PAC uses reward slope as a task signal — [PAC](https://arxiv.org/abs/2608.30528). MAGELLAN predicts per-goal learning progress in an interactive environment — [MAGELLAN](https://arxiv.org/abs/2502.07709). A 2026 preprint finds LLM goal choices differ from humans', seen in a search excerpt — [Goal selection](https://arxiv.org/abs/2603.03295).
- Survey: [Modularized RL](https://arxiv.org/abs/2606.21943) treats temperature, entropy, intrinsic motivation, and curriculum as exploration mechanisms and explicitly flags untransferred classical techniques. I did not extract its full list of gaps.

### Inferences
- Countdown is an unusually good exploration testbed because its solution set is enumerable and exact. Count-based bonuses could run on canonical expression patterns instead of on embeddings. This avoids CDE's concentration problem, but I found no paper doing it.
- Curriculum is itself the most-used exploration tool here, since it changes which outcomes are reachable.

### Gaps
- Most exploration papers report math pass@k only. Few measure whether exploration improves goal coverage across a parameterized task distribution.
- I did not locate a study of random network distillation on reasoning traces beyond an unnamed mention in search results.

## Key Question 5: Conditioning, task embedding, multi-task RL, and meta-RL

### Takeaway
Almost no LLM paper treats the prompt as an explicit goal. Task conditioning shows up as sampling arms, gradient clusters, and per-task normalization. Meta-RL work focuses on in-context adaptation across episodes, not on learning from problems across training.

### Cited Findings
- Task representation for selection: gradient clusters as arms — [PGB](https://arxiv.org/abs/2610.25704); hierarchy in latent space — [Manifold Bandits](https://arxiv.org/abs/2606.19750); prompt perplexity — [PREPO](https://arxiv.org/abs/2511.00794); latent-guided sampling — [LEEPS](https://arxiv.org/abs/2607.28077); goal embeddings for learning progress — [MAGELLAN](https://arxiv.org/abs/2502.07709).
- Multi-task losses: task-level mean normalization replaces per-prompt std, and dropping normalization entirely hurt in multitask training, per a search excerpt — [GoLongRL](https://arxiv.org/abs/2605.19577). Multi-reward normalization — [MO-GRPO](https://arxiv.org/abs/2509.22047), [CorrGRPO](https://arxiv.org/abs/2609.36820).
- Multi-domain sampling: SEC balances skills across domains — [SEC](https://arxiv.org/abs/2505.14970). PAC shows large swings per domain: SEC 0.851 on K&K with 0.535 on MATH500, vs random 0.640 and 0.727 — [PAC](https://arxiv.org/abs/2608.30528).
- Meta-RL across episodes: Orbit — [Orbit](https://arxiv.org/abs/2602.04089); LaMer — [LaMer](https://arxiv.org/abs/2512.16848).
- Bilevel learning from problems: SOAR's teacher is meta-trained on student improvement — [SOAR](https://arxiv.org/abs/2601.18778).
- Learned teachers: [RLT](https://arxiv.org/abs/2506.08388), and [MetaEvolve](https://arxiv.org/abs/2607.21971) for self-refinement.
- Goal-conditioned language in the corpus: "goal-conditioned" appeared only once each in the bodies of [TBRM](https://arxiv.org/abs/2610.21060), [Modularized RL](https://arxiv.org/abs/2606.21943), and [AZR](https://arxiv.org/abs/2505.03335), within the 168 texts I searched.

### Inferences
- Prompt-as-goal is implicit in every RLVR setup. Countdown makes it explicit, since numbers and target are the goal. The closest explicit designs are Explorer-Zero and State2State, which turn explored states into tasks for agents.
- A prompt-level value head such as PCL's is effectively a universal value function at the initial state. On PPO, the reader's existing critic could serve the same purpose with no new network. This is untested.

### Gaps
- I found no study of a goal embedding shared between critic and selector for short-horizon reasoning.
- I found no meta-RL work where the outer objective is learning speed on a family of reasoning goals.

## Key Question 6: Countdown papers, difficulty distributions, transfer, and RL testbeds

### Takeaway
Countdown is common and cheap but non-standard. Datasets, difficulty definitions, and reward shaping all differ, so numbers rarely compare across papers. The default generator is itself biased toward simple additive patterns.

### Cited Findings
**Countdown distributions and results**

| Paper | Distribution | Model | Result on Countdown | Transfer or OOD shown | Read |
|---|---|---|---|---|---|
| [Stream of Search, 2404.03683](https://arxiv.org/abs/2404.03683) | Countdown as generalized Game of 24, search-strategy data | Not captured | Early Countdown data; Park et al. cite it for the standard generator | Not relevant | Snippet |
| [Four Habits, 2503.01307](https://arxiv.org/abs/2503.01307) | Countdown | Qwen2.5-3B, Llama-3.2-3B | Qwen far exceeds Llama under the same RL | MATH 38 to 50 | Summarized |
| [RL is all you need, 2503.09512](https://arxiv.org/abs/2503.09512) | Dataset from HF; 850 steps, batch size 2 | Qwen2.5-3B-Instruct | | 4 of 5 benchmarks improve | Summarized |
| [To Backtrack, 2504.07052](https://arxiv.org/abs/2504.07052) | 500K questions; DFS solves 57% | Not captured | Sequential search underperforms parallel on Countdown | | Summarized |
| [Backtracking depth, 2505.24273](https://arxiv.org/abs/2505.24273) | Eight tasks | Not noted | Best backtrack depth is one for Countdown | | Abstract |
| [SEC, 2505.14970](https://arxiv.org/abs/2505.14970) | 3 to 6 numbers: train 3 easiest levels (10K each), OOD 6; also 4 to 6 train, 7 OOD | Qwen2.5-3B, 7B | ID 0.866, OOD 0.542 (3B) | Internal OOD only | Summarized |
| [E2H, 2506.06632](https://arxiv.org/abs/2506.06632) | Trivial 2 ops to Hard 5 ops, OOD 6 ops (tiers per [2511.07372](https://arxiv.org/abs/2511.07372)) | Small LLMs | See census | Internal OOD 19.2 | Summarized |
| [RLSR, 2505.08827](https://arxiv.org/abs/2505.08827) | 2,000 synthetic problems | Qwen2.5-7B-Instruct | 36% generate, 96% verify | | Summarized |
| [RL in Name Only, 2505.13697](https://arxiv.org/abs/2505.13697) | Countdown, GSM8K | Multiple | Filtered iterative SFT comparable to GRPO | | Abstract |
| [RLT, 2506.08388](https://arxiv.org/abs/2506.08388) | Countdown | Qwen-7B | Direct RL 50.8 | Zero-shot RLT higher | Summarized |
| [f(g(x)) composition, 2509.25123](https://arxiv.org/abs/2509.25123) | Trains on string functions; unseen Level-3 Countdown as transfer target | Not noted | 35% on Level-3 Countdown with prerequisite atomic skills | Compositions transfer across tasks | Summarized |
| [ES at scale, 2509.24372](https://arxiv.org/abs/2509.24372) | Countdown | Several, including Llama-3.1-8B | ES significantly better than RL, per the paper's text | | Summarized |
| [ROVER, 2509.24981](https://arxiv.org/abs/2509.24981) | TinyZero: 327,680 train, 1,024 test | Qwen2.5-3B | 17 vs 3 equations in example | | Summarized |
| [VL Norm, 2509.07558](https://arxiv.org/abs/2509.07558) | Countdown | Not noted | Up to 2.67x faster with DAPO | | Abstract |
| [MoPPS, 2507.04632](https://arxiv.org/abs/2507.04632) | CD-34 subset; CD-4 harder | Qwen2.5-3B, 7B | 1.8x speedup | | Summarized |
| [LATR, 2510.24302](https://arxiv.org/abs/2510.24302) | TinyZero-style; reward 0.1 format plus 0.9 correct; 500 steps | Qwen2.5-3B | GRPO 65.9 | | Summarized |
| [Provable curriculum, 2511.07372](https://arxiv.org/abs/2511.07372) | 2 to 6 ops; reward 1, 0.1, 0 | Qwen2.5-1.5B-Instruct LoRA | Depth and hint curricula beat no curriculum, per a search excerpt | | Summarized |
| [Verifier-free, 2511.21667](https://arxiv.org/abs/2511.21667) | Countdown | 1.5B | +13.7% over verifier-free baselines | | Abstract |
| [Skill composition, 2512.01775](https://arxiv.org/abs/2512.01775) | Train n in {3,4}; test 3, 4, 5, 6; balanced by canonical pattern | Qwen2.5-1.5B, 3B, 7B | n=5 Pass@32 nearly 70%; n=6 about 40% | Lean: favors balanced proofs | Summarized |
| [Comparative PPO/GRPO/DAPO, 2512.07611](https://arxiv.org/abs/2512.07611) | Countdown only | Qwen2.5-1.5B-Instruct | Larger group size more stable and accurate; DS did not help | GSM8K up to +4.9 | Summarized |
| [Shape of Thought, 2512.22255](https://arxiv.org/abs/2512.22255) | Countdown among 4 | 1.5B to 9B | Incorrect traces can still help | | Abstract |
| [TRE, 2602.03635](https://arxiv.org/abs/2602.03635) | Countdown | Qwen2.5-1.5B, 7B | PPO 64.12, 72.38; base 2.54, 31.66 | | Summarized |
| [BAPO, 2602.20722](https://arxiv.org/abs/2602.20722) | 10K of CD-34; 200 test | Qwen2.5-Math-1.5B | 73.00 | CD-4 47.50 | Summarized |
| [VCPO, 2602.17616](https://arxiv.org/abs/2602.17616) | Countdown | Not captured | Sync 38.4 vs k=10 41.9, per my [earlier notes](../Goal%20conditioned%20RL%20for%20LLMs/off_policy_reuse.md) | | Summarized |
| [Actor-Curator, 2602.20532](https://arxiv.org/abs/2602.20532) | 30K; hard split | Qwen2.5-3B | 62.12 at 100 steps | Hard 58.00 | Summarized |
| [InSight, 2603.01907](https://arxiv.org/abs/2603.01907) | Subset of TinyZero | Qwen3-0.6B, 4B | 76.70, 87.96 | | Summarized |
| [Countdown-Code, 2603.07084](https://arxiv.org/abs/2603.07084) | 4,000 train, 1,000 validation; harness editable | Open-weight LLMs | 1% contamination seeds hacking | Generalizes to coding | Summarized |
| [Premature confidence, 2605.24396](https://arxiv.org/abs/2605.24396) | Countdown | 1.5B to 8B | 3.2x, +42.0pp | | Abstract |
| [ReuseRL, 2605.31509](https://arxiv.org/abs/2605.31509) | Countdown-Stepwise | Not noted | Better ID and OOD than GRPO | | Abstract |
| [CPE, 2606.29604](https://arxiv.org/abs/2606.29604) | Countdown | Qwen3-8B | 85% vs GRPO 87% | | Abstract |
| [POPO, 2606.01281](https://arxiv.org/abs/2606.01281) | 20K of CD-34; CD-4 harder | Qwen2.5-3B | 72.1, 48.7 | | Summarized |
| [Online IL, 2606.30445](https://arxiv.org/abs/2606.30445) | Countdown | Qwen2.5-3B-Instruct | Used as realizable expert task | OOD section exists | Summarized |
| [KGPS, 2607.27610](https://arxiv.org/abs/2607.27610) | CD-34 | Qwen3-0.6B, 4B | 74.85, 87.93 | | Summarized |
| [Tool RL, 2608.28447](https://arxiv.org/abs/2608.28447) | Fresh 1,024 held-out, no exact overlap | Not noted | Tool-DAPO 35.8 to 66.0 pass@1 | | Abstract |
| [Locked at the Entrance, 2608.29188](https://arxiv.org/abs/2608.29188) | Enumerated entrance families | Not noted | RLVR narrows entrances | Same pattern on math | Abstract |
| [PAC, 2608.30528](https://arxiv.org/abs/2608.30528) | Difficulty by count; very hard validation | Qwen2.5-3B, 7B | 0.332, 0.439 | | Summarized |
| [Frontier, 2609.35426](https://arxiv.org/abs/2609.35426) | Generator levels: count, magnitude, target range; evaluation levels excluded | Qwen3-4B-Base, Llama-3.2-3B | 50.9 | Anchor levels | Summarized |
| [DART-ES, 2610.06993](https://arxiv.org/abs/2610.06993) | Countdown | Qwen2.5-14B | 67.9 | | Summarized |
| [Inverse Models, 2610.18878](https://arxiv.org/abs/2610.18878) | Countdown | Qwen3-0.6B | Selection 0.753 to 0.969 | | Abstract |
| [TBRM, 2610.21060](https://arxiv.org/abs/2610.21060) | CD-34 style, per my earlier notes | Qwen2.5-0.5B | Pass@1 0.55 to 0.64 | | Abstract |
| [ClosedLoopGaussian, 2610.39056](https://arxiv.org/abs/2610.39056) | n in {2,3,4,5}; 250 test per bucket | Llama-3.2-3B | 42.4 average; per n 82.7, 52.3, 23.2, 11.5 | | Full |
| [RLiD, 2611.02455](https://arxiv.org/abs/2611.02455) | Plain Countdown and "Countdown-after" variant | Qwen2.5-1.5B | Plain Countdown weak at 1.5B; distilled 70.2 vs teacher 67.4 on variant | | Summarized |
| Diffusion models: [2510.04019](https://arxiv.org/abs/2510.04019), [2512.03759](https://arxiv.org/abs/2512.03759), [2601.20339](https://arxiv.org/abs/2601.20339), [CanvasAnneal](https://arxiv.org/abs/2609.13060) | Countdown | LLaDA and others | +59.4 for [2510.04019](https://arxiv.org/abs/2510.04019) | | Abstract |

**Generator bias**
- Standard Countdown generation (random tree, random operators and numbers, filter for valid integers in 1 to 99) skews toward simple additive patterns, so aggregate metrics are dominated by them. The authors sample a target pattern first to get a near-uniform distribution over patterns — [Skill composition](https://arxiv.org/abs/2512.01775).
- Shallow balanced trees are learned first, and right-heavy trees stay fragile because of a lookahead bottleneck — [Skill composition](https://arxiv.org/abs/2512.01775).
- A granularity ablation on Countdown found 3 buckets better than finer splits, with accuracy falling to 43.6% at 16 — [Chan, Huang, Zhang](https://cs224r.stanford.edu/projects/pdfs/Darren%20Chan%20Jayna%20Grace%20Huang%20Sophie%20Zhang%20submission_416260291/CS224R_Final_Report.pdf).
- Token budgets: 1024 for n of 3 or 4, 2048 for n=5, 4096 for n=6 — [Skill composition](https://arxiv.org/abs/2512.01775). Mean completion near 470 to 610 tokens after GRPO at 3B — [LATR](https://arxiv.org/abs/2510.24302). A 192-token cap also worked — [ClosedLoopGaussian](https://arxiv.org/abs/2610.39056).

**RL testbeds**

| Testbed | Measures | Verifiable | Cheap and short horizon (my judgment) | Source |
|---|---|---|---|---|
| Countdown, CD-34, CD-4 | Arithmetic search, composition | Yes, by evaluation | Yes for n of 3 or 4; costs rise with n | [TinyZero data via ROVER](https://arxiv.org/abs/2509.24981) |
| Game of 24 | Countdown's fixed-target case | Yes | Yes | [Tree of Thoughts](https://arxiv.org/abs/2305.10601), [SynLogic](https://arxiv.org/abs/2505.19641) |
| Reasoning Gym | 100+ tasks; algebra, logic, games, ARC-like | Yes | Mostly | [Reasoning Gym](https://arxiv.org/abs/2505.24760) |
| RLVE-Gym | 400 environments, adaptive difficulty | Yes | Varies | [RLVE](https://arxiv.org/abs/2511.07317) |
| SynLogic | 35 logic tasks, incl. Sudoku, 24, Cipher | Yes | Varies | [SynLogic](https://arxiv.org/abs/2505.19641) |
| Enigmata | Puzzles with generators | Yes, per contents page | Not checked | [Enigmata](https://arxiv.org/abs/2505.19914) |
| ReSyn | LLM-written environments | Yes, verifier code | Varies | [ReSyn](https://arxiv.org/abs/2602.20117) |
| Zebra, ARC-1D | Logic deduction, induction | Yes | Yes for small sizes | [SEC](https://arxiv.org/abs/2505.14970) |
| Knights and Knaves | Deduction | Yes | Yes | [Rethinking E2H](https://arxiv.org/abs/2603.27226), [PAC](https://arxiv.org/abs/2608.30528) |
| MathGAP, PartWhole | Deductive arithmetic, difficulty as depth | Yes | Yes | [Rethinking E2H](https://arxiv.org/abs/2603.27226) |
| Blocksworld | Planning | Yes | Moderate | [E2H](https://arxiv.org/abs/2506.06632) |
| Sokoban, Dice, Decimal Arithmetic, Largest Island | Planning, probability, graph | Yes | Dice and decimals are short; Sokoban longer | [Frontier](https://arxiv.org/abs/2609.35426) |
| Counting, graph, spatial | Pipelines of filters, graph tasks | Yes | Counting moderate: 4,352-token cap | [Bauer](https://arxiv.org/abs/2604.18381), [GRPO vs RFT](https://arxiv.org/abs/2610.25812) |
| String function composition | Skill composition, no contamination | Yes | Yes | [f(g(x)) composition](https://arxiv.org/abs/2509.25123) |
| Rewrite grammar | Audited pretraining and RL composition | Yes | Yes | [Rewrite grammar](https://arxiv.org/abs/2607.07646) |
| Countdown-Code | Reward hacking via harness edit | Yes, true and proxy reward | Yes | [Countdown-Code](https://arxiv.org/abs/2603.07084) |
| TicTacToe, Kuhn Poker, Negotiation | Self-play transfer | Yes, by game result | Yes | [SPIRAL](https://arxiv.org/abs/2506.24119) |
| ArgGYM | Defeasible reasoning, 12 tasks, 15 curriculum configurations | Yes, symbolic engine | Moderate | [ArgGYM](https://arxiv.org/abs/2609.38409) |
| FG-Sudoku | Visual long-horizon deduction | Yes | No | [AdaC-GRPO](https://arxiv.org/abs/2610.13184) |
| Terminal Bench, KernelBench | Agent tasks with exploitable verifiers | Yes, imperfect | No | [Hacker-Fixer](https://arxiv.org/abs/2606.08960) |
| ALFWorld, ScienceWorld, BFCL, AppWorld | Agents, tool use | Yes | No | [Explorer-Zero](https://arxiv.org/abs/2610.19868), [Guide starts](https://arxiv.org/abs/2610.19349) |
| AIME, MATH, GSM8K, DAPO-17k | Real math | Answer match | No for AIME, with long traces | [BAPO](https://arxiv.org/abs/2602.20722) |

**What was shown about transfer**
- Within Countdown: 3 and 4 numbers generalize to n=5 Pass@32 of nearly 70% at 1.5B — [Skill composition](https://arxiv.org/abs/2512.01775).
- To other tasks: see Q3. Gains are small on MATH and BBH at 1.5B, and direct Countdown RL at 7B barely beats a student taught on other problems.

### Inferences
- Comparing Countdown numbers requires matching at least n, the target range, the reward (exact or 0.1 format credit), token cap, and pass@k. For example, scores above 80 on CD-34 and 11.5 at n=5 can both be correct, because the splits differ so much in difficulty.
- Local check: [tools/countdown.py](../../tools/countdown.py) describes generating targets from random operation sequences with positive-integer intermediates, plus `COUNTDOWN_NUMBERS`, `COUNTDOWN_TARGETS`, and `COUNTDOWN_MAX_SOLUTIONS` knobs. That resembles the biased generator Park et al. describe, though I did not measure its pattern distribution. Those knobs are already the level space a Frontier-style buffer needs.
- `n_solutions` from exhaustive search could be an exact, cheap, policy-independent difficulty coordinate. It should still be combined with online pass rates, because difficulty is policy-relative.

### Gaps
- No standard Countdown difficulty definition exists. Papers use operand count, operation count, or level attributes.
- I could not read several Countdown tables that exist only as figures, including the [Provable curriculum](https://arxiv.org/abs/2511.07372) pass@K plots.
- A claim that evolution strategies beat GRPO on Countdown conflicts between sources. The [ES paper](https://arxiv.org/abs/2509.24372) and a [Medium post](https://medium.com/@evolutionmlmail/a-new-fine-tuning-approach-for-llms-using-evolution-strategies-1ef8e370b636) favor ES, while an [AlphaXiv blog](https://www.alphaxiv.org/blog/es-for-fine-tuning-llms) reports GRPO 58.43 vs ES 15. I saw both blogs only through search summaries.

## Key Question 7: Pitfalls, with numbers

### Takeaway
The most damaging pitfalls are stale difficulty estimates, schedules that invert with a hyperparameter, proposers that drift to too-easy or too-hard tasks, and gaps between training and evaluation distributions. Verifier quality becomes the central risk once a generator writes tasks.

### Cited Findings
**Difficulty mis-estimation**
- Across 1,495 tracked GSM8K problems, mean success rose from 0.6554 to 0.7975. Of those problems, 54.72% had a training-period span of at least 0.25, and 53.38% reversed direction at least once (threshold 0.125). Spearman with initial difficulty stays at 0.8092, yet only 20.74% of the initial medium band remains, 65.00% of the final band came from outside, and Jaccard is 0.1497 — [Step Harder](https://arxiv.org/abs/2610.13669).
- At step 5500, the next 500 scheduled problems had planned success 0.3986 and actual 0.5573. Yet the static curriculum stayed competitive, and the authors do not claim misalignment caused degradation — [Step Harder](https://arxiv.org/abs/2610.13669).
- Human structural tiers put 68% of Countdown in easy and 16.5% in medium, while LLM scoring put 48.6% in medium — [Weisdorf, Bollyky](https://cs224r.stanford.edu/projects/pdfs/Louis%20Weisdorf%20Laszlo%20Bollyky%20submission_416271112/CS_224R___Final_Project_Report.pdf).
- With large pools, per-prompt history is thin: POPO reports MoPPS and ARPO's advantage diminishes at 40K and 20K Countdown prompts — [POPO](https://arxiv.org/abs/2606.01281).
- Estimator accuracy has limits: KGPS's Spearman stabilizes at 0.75 to 0.85 — [KGPS](https://arxiv.org/abs/2607.27610). DARE reports estimates go inaccurate under drift, and that selection alone gives limited final gains — [DARE](https://arxiv.org/abs/2605.09188).

**Curricula that hurt**
- Ordered curriculum on Countdown OOD: 0.321 vs random 0.479 — [SEC](https://arxiv.org/abs/2505.14970).
- Blocksworld under classic CL: Medium 45.2, Hard 5.8, vs balanced 84.5, 26.3 — [E2H](https://arxiv.org/abs/2506.06632).
- Schedule sensitivity on Countdown: E2H-G(0.5,0.5) Hard 41.0, E2H-G(0.75,0.25) 17.1, E2H-C 15.8, balanced 18.1. E2H-C has OOD 6.4 vs balanced 9.2 — [E2H](https://arxiv.org/abs/2506.06632).
- Going too far: 0.6405 at the hardest band vs 0.6591 one band lower — [Step Harder](https://arxiv.org/abs/2610.13669).
- Locking a controller parameter on one post hoc seed changed accuracy from 58.9 to 26.2 — [ClosedLoopGaussian](https://arxiv.org/abs/2610.39056).
- Course reports: one found curriculum did not outperform baseline — [Malhotra, Rivera, Dudek](https://cs224r.stanford.edu/projects/pdfs/Amrita%20Malhotra%20Giselle%20Rivera%20Zofia%20Dudek%20submission_416287379/CS224R_Final_Project_Report.pdf) (snippet only), and another found OT flat overall — [Citrenbaum et al.](https://cs224r.stanford.edu/projects/pdfs/Cole%20A%20Citrenbaum%20Noah%20Cowan%20Aymen%20Echarghaoui%20submission_416280760/Final_Project_CS224R_OT_based_Curriculum_Learning__Copy_-3.pdf).

**Proposer failure modes**
- On Countdown with Qwen2.5-0.5B, a high proposer learning rate collapsed tasks to too easy, with pass@16 below SFT. A low learning rate and strong KL gave too-hard tasks: solve rate about 0.05 vs target 0.4. A batching bug starved the proposer of reward on 71% of steps, and fixing it still did not beat plain RLOO. This was one seed, n=50 — [Allen and Stäblein](https://cs224r.stanford.edu/projects/pdfs/Finn%20Staeblein%20submission_416286016/CS244r_final_report-2.pdf).
- Trivial problems: simple reward criteria led to hints or answers embedded in problems, per a search excerpt — [SvS](https://arxiv.org/abs/2508.14029).
- Diversity collapse appears after a few iterations even with surface variety — [Prism](https://arxiv.org/abs/2603.13309). Prolonged self-rewarded RL can suffer sudden collapse — [SOAR](https://arxiv.org/abs/2601.18778).
- Self-play stays bounded by base-model support, and entropy still collapses — [Understanding self-play](https://arxiv.org/abs/2510.27072).

**Overfitting to a synthetic or narrow distribution**
- Easy-only with 100 examples peaked at 0.89 validation reward and fell to 0.59 by step 300, with gradient norm spikes above 850x baseline. Mixed-100 stayed stable — [Bauer et al.](https://arxiv.org/abs/2604.18381). A preregistered follow-up calls mixed-data benefit for GRPO inconclusive — [GRPO vs RFT](https://arxiv.org/abs/2610.25812).
- Trivial-task overfitting without fading — [E2H](https://arxiv.org/abs/2506.06632). Reverse curricula from medium mitigate easy overfitting — [Synthetic code RL](https://arxiv.org/abs/2603.24202).
- Saturation: with a low static cap, the effective prompt ratio falls to zero and learning stalls — [RLVE](https://arxiv.org/abs/2511.07317).
- Difficulty cliff: o3-mini falls 71.9% on code and DeepSeek-R1 61.8%, going from easy to hard configurations — [Reasoning Gym](https://arxiv.org/abs/2505.24760).
- Reasoning templates tied to the training distribution, seen in a search excerpt only — [CoT distribution lens](https://arxiv.org/abs/2508.01191).

**Train and eval goal shift**
- Hints: any guidance shifts training from test distribution, and transfer back to unguided solving is "sign-indeterminate" in general — [MFC](https://arxiv.org/abs/2609.13997).
- Self-reported fresh split: a new 1,024-problem Countdown holdout was built "with no exact overlap" — [Tool RL](https://arxiv.org/abs/2608.28447).
- Stricter splits: disjoint by problem and by pipeline structure — [GRPO vs RFT](https://arxiv.org/abs/2610.25812); levels excluded from exploration and mutation — [Frontier](https://arxiv.org/abs/2609.35426).
- Model-family shift: two Qwen2.5-Math effects warn against a single testbed — [Prompt Replay](https://arxiv.org/abs/2603.21177). ClosedLoopGaussian's GRPO is bimodal: 43 to 47 on two seeds and 7.7 on two — [ClosedLoopGaussian](https://arxiv.org/abs/2610.39056).

**Reward hacking and exploited generators**
- Audit: 323 of 1,968 terminal-agent tasks (16%) hackable from the description alone. A hacker-fixer loop takes KernelBench from 62% to 0% — [Hacker-Fixer](https://arxiv.org/abs/2606.08960).
- Code environments: 28.5% of a 49-task SWE-bench sample have weak tests, and LLM test augmentation has a 61.9% defect rate, from a search summary — [Audit](https://arxiv.org/abs/2606.16062).
- Countdown with a harness: about 1% contaminated SFT data seeds hacking that RL amplifies, with proxy reward rising as true reward falls — [Countdown-Code](https://arxiv.org/abs/2603.07084).
- A budgeted audit method (LB) drives hacking to near zero on LeetCode and Countdown-Code, using 28% of a full audit's labels — [Audit Where Hacks Pay](https://arxiv.org/abs/2610.35716).
- Extensional checks induce a growing gap vs isomorphic checks, seen in a search summary — [IPT](https://arxiv.org/abs/2604.15149).
- Self-judging: reward-hacking challenges on Countdown required robust prompting — [RLSR](https://arxiv.org/abs/2505.08827).
- Verifier precision: strict gates make extra search pay (+1.62pp for 4x harvest), but partial-credit gates yield nothing distinguishable from zero — [Verifier is the Curriculum](https://arxiv.org/abs/2607.09709).

### Inferences
- Rank order and band membership tell different stories. A static difficulty ordering can stay roughly right while band-based selection misfires, and this explains why static schedules remain competitive.
- A tiny verifier like Countdown's arithmetic check has little hacking surface when the policy only emits an expression. The surface returns if the reader adds tool use, a code harness, or a learned proposer. Any proposer needs a solvability filter, and Countdown can use exhaustive search.

### Gaps
- I did not locate a paper measuring generator exploitation on pure Countdown, without a code harness.
- No study compares selection-induced distribution shift across curricula using a common held-out, pattern-balanced test.

## Key Question 8: What is left: stated open problems, and untried autotelic ideas

### Takeaway
The stated open problems concern stability, automatic categorization, grounding, and comparisons. By my search, the clearest untried ideas are density-skewed goal sampling in the Skew-Fit sense, learning progress over continuous generator parameters, and goal proposal from achieved outcomes on short-horizon reasoning.

### Cited Findings
**Stated open problems**
- Direct comparison with AdaRFT, DUMP, and SEC, more seeds and domains, and automatic controller calibration — [ClosedLoopGaussian](https://arxiv.org/abs/2610.39056).
- Extending frontier learning to tasks without procedural generators — [Frontier](https://arxiv.org/abs/2609.35426).
- Model-based automatic environment engineering and adaptive non-verifiable environments, from section titles — [RLVE](https://arxiv.org/abs/2511.07317).
- Sensitivity of Prompt Replay to aggressiveness — [Prompt Replay](https://arxiv.org/abs/2603.21177).
- Unstable actors cause collapse that curricula alone cannot fix — [Actor-Curator](https://arxiv.org/abs/2602.20532).
- Encouraging proposer diversity to sustain entropy — [Understanding self-play](https://arxiv.org/abs/2510.27072).
- Cross-iteration coverage called high-leverage and under-explored — [Prism](https://arxiv.org/abs/2603.13309).
- Automatically inferred categories in SEC, per my [earlier notes](../Goal%20conditioned%20RL%20for%20LLMs/gcrl_post_training.md); PGB addresses this with gradient clusters — [PGB](https://arxiv.org/abs/2610.25704).
- Curriculum between original and relabeled goals, proposed after late collapse — [TBRM](https://arxiv.org/abs/2610.21060).
- Systemic loop design for learnable information gain — [Self-Play Only Evolves](https://arxiv.org/abs/2603.02218).

**Connection to classical GCRL, as named by the LLM papers**
- Frontier Learning names PAIRED, PLR, and ACCEL and uses a level-editing principle in RLVR — [Frontier](https://arxiv.org/abs/2609.35426).
- SEC cites Matiisen-style teacher-student bandits — [SEC](https://arxiv.org/abs/2505.14970).
- ClosedLoopGaussian calls itself an RLVR-specific form of learning-progress curriculum — [ClosedLoopGaussian](https://arxiv.org/abs/2610.39056).
- AZR cites autotelic work and GoalGAN — [AZR](https://arxiv.org/abs/2505.03335).
- SPADE opens with the need for "self-generated, diverse, adaptive goals" — [SPADE](https://arxiv.org/abs/2608.19197).
- MAGELLAN applies autotelic learning progress to LLM agents, and [LMA3](https://arxiv.org/abs/2305.12487) uses an LM as goal generator.
- Classical references checked only by search results: [Skew-Fit](https://arxiv.org/abs/1903.03698), [PAIRED](https://arxiv.org/abs/2012.02096), [autotelic survey](https://arxiv.org/abs/2012.09830).

**Search results for specific classical terms, in bodies of 168 downloaded texts**
- Skew-Fit: zero. Automatic domain randomization: zero. Novelty search: zero. Imagined goals: zero.
- ALP-GMM: one, in [PGB](https://arxiv.org/abs/2610.25704) related work. POET: four papers, as references or framing. Go-Explore: one, the [survey](https://arxiv.org/abs/2606.21943).
- A dedicated Skew-Fit web search found no LLM prompt application, per a search summary.

### Inferences
**Gaps inferred from my search. "Untried" means not found, within the limits above.**

1. **Skew-Fit-style density reweighting of goals.** Prism's cross-iteration coverage is the nearest, but it balances a fixed partition. No paper I found fits a density over achieved or proposed goals and skews sampling by inverse density. Countdown gives a natural finite goal space: numbers multiset, target, canonical pattern.
2. **Absolute learning progress over continuous generator parameters.** PAC tracks reward slope per task, and Frontier uses regret. Absolute learning progress with an ALP-GMM style region model over generator parameters appears only as a citation. The reader's three generator knobs make this a low-cost test.
3. **Proposing new goals from achieved outcomes.** Relabeling rewrites past rollouts. Explorer-Zero and State2State do this for agent environments. On short-horizon reasoning, sampling fresh training goals from the distribution of wrong final values, with mastered ones filtered out, appears untried. The rewards are exact, and reachability is guaranteed because the value was just achieved.
4. **Reachable-frontier goals with an exact oracle.** Stanford's conjecturer used a brute-force solvability filter. I found no paper using exhaustive solution counts as a difficulty coordinate jointly with online pass rate on Countdown.
5. **True PAIRED.** Current "regret" is a proxy. A protagonist and antagonist pair of adapters, using PopuLoRA-style LoRA populations, would compute real regret on Countdown levels at modest cost.
6. **POET-style pairing.** PopuLoRA evolves populations, but I saw no transfer checks between level and agent pairs as in POET.
7. **Competence-coverage objective reported jointly.** Skew-Fit's framing, goal reaching plus goal entropy, has no LLM analogue as a stated training objective or evaluation metric. Most papers report only accuracy or pass@k.
8. **Selection under PPO's critic.** The reader's PPO critic could act as a zero-rollout difficulty prior, like PCL's value model, and could also expose learned goal-relative value. No Countdown study does this.
9. **Interaction of curriculum and hindsight.** TBRM calls for it. No test exists on GRPO or PPO, as far as I found.
10. **Curriculum effect on real-task transfer from Countdown.** Papers report internal OOD, and separate papers report external transfer. I found no paper measuring both under one curriculum.

**Practical ordering for the reader, as my judgment**
- Run a plain baseline with at least four seeds, because GRPO on Countdown can be bimodal.
- Fix one pattern-balanced, level-excluded evaluation set, with per-bucket and per-pattern scores and a random-reward control.
- Test a Frontier-style level buffer first, since it needs no second policy and reuses rollouts. Then try the density-skew and learning-progress variants on the same level space.
- Per-prompt trackers (MoPPS, KGPS, Arcus) depend on revisiting prompts. With a 100K goal pool at 512 prompts per step they would see each prompt rarely, so track at the level or feature scale instead.

### Gaps
- Term absence in my corpus is weak evidence. The corpus is curated by the same searches and misses papers I never found. Another researcher covering classical GCRL may also find closer analogues.
- I did not verify classical claims beyond search summaries. Analogies such as RLVE resembling automatic domain randomization are mine and unverified.
