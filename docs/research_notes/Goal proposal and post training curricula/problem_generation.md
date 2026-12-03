# Problem and question generation for RLVR without a closed self-play loop: procedural generators and LLM-driven synthesis (census to 7 November 2026)

## Census table, read-depth key, and scope

### Takeaway
This census adds about 70 methods and audits that the earlier census lacked, plus 9 "(in census)" lines with new fields. Procedural generators give exact verification and an explicit difficulty knob. LLM synthesis gives breadth, but reported answer-error rates run from about 6% to 13% after filtering. Only a few papers test whether a knob tracks solver pass rate. Saturn reports R² of only about 0.5 for its best difficulty formula.

### Cited Findings

**Read-depth key**
- **[S]**: I downloaded the arXiv HTML full text and read targeted passages and tables, found by keyword windows. No paper was read cover to cover.
- **[A]**: abstract only, from the arXiv HTML or abs page.
- **[2nd]**: a search-engine summary, or a page read through a summarizing fetch tool. These are the weakest numbers here.
- **[Code]**: I read the source file through a fetch tool.

**Scope rules applied**
- Excluded as out of scope (other researchers cover them): the trained policy proposing its own problems (AZR, R-Zero, SvS, SPICE, LADDER's self-generated variants), agentic and tool environments (TaskCraft, SPADE, EnvScaler), and hint or partial-solution curricula (QuestA, Cog-DRIFT).
- Borderline items are kept but flagged: "Learning to Pose" trains a separate generator against a solver over several co-training rounds, and SwS synthesizes from the policy's own failures.

**Abbreviations**
- P = procedural generator. L = LLM-generated problems. C = conversion of a corpus into tasks. V = variants or mutations of seed problems. T = test-case synthesis for code. M = meta-study or audit. RFT = rejection fine-tuning.
- "Seeds" means training seeds unless marked "decoding", which means repeated sampling at evaluation only.

**Census table (new methods first, then "(in census)" additions)**

| # | Method | Type | What is generated, and the signal used | Difficulty knob | Verification | Headline (base model, benchmark, numbers) | Seeds and variance | Reported pitfall | Release and license | Countdown fit (Tunix GRPO/PPO, vLLM) | Read |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [Saturn, 2505.16368](https://arxiv.org/abs/2505.16368) | P | Random SAT instances; curriculum advances when validation pass@1 exceeds ε | Variables n, clauses k, literals per clause l; fitted difficulty formula | SAT check | R1-Distill-Qwen 1.5B and 7B: SAT pass@3 +14.0 and +28.1; math and code +4.9 and +1.8 | None found | Best formula R² vs pass@3 only about 0.5 | Saturn-2.6k data and code released | Best template for fitting a Countdown difficulty formula to pass rate | S (R²), 2nd (gains) |
| 2 | [Logic-RL, 2502.14768](https://arxiv.org/abs/2502.14768) | P | Knights and Knaves puzzles, 3 to 7 people, under 5K samples | People 2 to 8; Boolean operator combinations 1 to 4 | Unique answer by construction | Qwen2.5-7B-Instruct-1M: AIME +125%, AMC +38% (relative) | None found | Reward hacking under early reward design; fixed with a strict format reward | Code public | Shows format-reward hardening is needed even for exact checkers | S |
| 3 | [K&K memorization, 2410.23123](https://arxiv.org/abs/2410.23123) | P | The K&K generator Logic-RL uses, with perturbation tests | People count, perturbations | Programmatic | Fine-tuned models memorize but also generalize | None found | Near-perfect training accuracy, fragile to small variations | Generator public | Perturbed-instance tests port directly to Countdown | A |
| 4 | [ZebraLogic, 2502.01100](https://arxiv.org/abs/2502.01100) | P | 1,000 logic-grid CSP puzzles | Search-space size; Z3 conflict count | Unique solution, Z3 | Most models struggle beyond 4x5 grids or more than 20 Z3 conflicts | None found | Larger models and more test-time compute do not remove the decline | CC BY 4.0 paper; data public | Solver effort as a knob; Countdown analog is DFS nodes expanded | S |
| 5 | [InternBootcamp, 2508.08636](https://arxiv.org/abs/2508.08636) | P | 1000+ task environments written by an agent workflow plus manual validation | Per-task configuration file | Per-task verifier | More training tasks improve both performance and efficiency ("task scaling") | None found | 8-task RL collapsed after 300 steps (entropy collapse) | Open source | Mixing Countdown with other generators may stabilize small-pool runs | S |
| 6 | [Loong, 2509.03059](https://arxiv.org/abs/2509.03059) | P+L | LLM writes the question plus code; executed code gives the answer | Seeds from MATH levels 4 to 5, etc. | Code execution, then GPT-4.1-mini judge for agreement | Logic domain: FewShot 92.6% pass; Self-Instruct 44.8% judge-rejected; Evol-Instruct 55.0% non-executable | None found | Evol-style prompting breaks executability | CAMEL-AI; open | Low; Countdown needs no LLM answers | S |
| 7 | [Enigmata, 2505.19914](https://arxiv.org/abs/2505.19914) (in census, snippet only) | P | 36 puzzle tasks in 7 categories with generators and rule verifiers | Task variables, e.g. grid size, blank cells; levels set by model pass@k | Rule verifier, manually validated | Qwen2.5-32B-Enigmata: ARC-AGI 32.8%, ARC-AGI-2 0.6% | None found | Math data in both RFT and RL confounds transfer claims | Paper CC BY-NC-SA 4.0 | Pass@k-calibrated levels are directly usable | S |
| 8 | [AutoLogi, 2502.16906](https://arxiv.org/abs/2502.16906) | P+L | Open-ended logic puzzles synthesized with program verifiers | Controllable levels | Program verifier | 8 LLMs score 35 to 73% vs 21 to 37% on the multiple-choice source | None found | Multiple choice inflates scores through guessing | CC BY-SA 4.0 paper | Low | A |
| 9 | [LogicPuzzleRL, 2506.04821](https://arxiv.org/abs/2506.04821) | P | 7 custom puzzles; curriculum raises difficulty past accuracy thresholds | Clue count, required techniques | Unique-solution generator | Math average 44.51 to 48.17 (all games); Nonogram alone 46.82 | None found | Generators not audited, per a third-party review | CC BY 4.0 paper | Shows threshold curriculum on puzzle families | S, 2nd (review) |
| 10 | [Reasoning Core, 2509.18083](https://arxiv.org/abs/2509.18083) and [v2, 2603.02208](https://arxiv.org/abs/2603.02208) | P | PDDL, first-order logic, CFG, Bayesian networks, equation systems | One continuous knob per generator | External solvers | Pretraining mix helps; GPT-5 challenged zero-shot; RL validation deferred | None found | No RL evidence yet | MIT; HF and environments hub | Single continuous knob is a design pattern for Countdown | A, 2nd |
| 11 | [NP-Engine, 2510.16476](https://arxiv.org/abs/2510.16476) | P | 10 NP-hard tasks, generator plus heuristic solver for near-optimal ground truth | Hierarchical levels | Rule verifier, solution quality ratio | Qwen2.5-7B-Instruct zero-RL with curriculum beats GPT-4o on NP-Bench; more task diversity improves OOD | None found | Ground truth is approximate | CC BY-SA 4.0 paper | Subset Sum is a Countdown cousin | A, S |
| 12 | [SCALER, 2601.04809](https://arxiv.org/abs/2601.04809) | P from real problems | Converts real programming problems into environments with unbounded instances; adaptive difficulty and environment curation | Instance parameters, e.g. array length | Generated and verified test cases | Qwen3-1.7B-Base average 40.18 vs DeepMath-103K 39.07, MATH-7.5k 38.89, RLVE 37.80; 4B: 54.25 vs 51.08, 52.04, 53.52 | 3 training seeds at 1.7B: 40.14 ± 0.32 | One environment plateaus once its templates are mastered | CC BY 4.0 paper | Supports mixing Countdown with other environments | S |
| 13 | [GSM-∞, 2502.05252](https://arxiv.org/abs/2502.05252) | P | Grade-school problems from computational graphs with noise nodes | Operation count; distractor nodes; context length | By construction | Sigmoid decay of accuracy with operation count | None found | Exponential inference compute buys only linear gains | CC BY 4.0 paper | Distractor numbers as a Countdown knob | A, S |
| 14 | [G1 / Erdős, 2505.18499](https://arxiv.org/abs/2505.18499) | P | 50 graph tasks, 100k train and 5k test, from real graphs | Task levels | Programmatic | Fine-tuned 3B beats Qwen2.5-72B-Instruct on graph reasoning | None found | | CC BY 4.0 paper | Low | A |
| 15 | [Illusion of Thinking, 2506.06941](https://arxiv.org/abs/2506.06941) | P | Hanoi, River Crossing, and other puzzles with compositional complexity N | N | Simulator | Accuracy collapses past a complexity threshold | None found | Hanoi N=5 (31 moves) near perfect, yet River Crossing N=3 fails (11 moves). Some instances unsolvable (rebuttal) | | Solution length is not comparable across families | S, 2nd (rebuttal) |
| 16 | [4OPS, 2603.25356](https://arxiv.org/abs/2603.25356) | P | 3.4M integer-arithmetic instances (multiset plus target) labelled by an exact DP solver | Minimum operations; size of the minimal input subset | Exact solver | About 87% solvable with subsets allowed; surface features predict solvability (~90%) but not easy instances (~73% difficulty accuracy) | n/a | No LLM pass-rate validation in my reading | CC BY 4.0 paper | Most directly useful: exact structural difficulty for Countdown | S |
| 17 | [(N,K)-Puzzle, 2403.07191](https://arxiv.org/abs/2403.07191) | P | Generalized 24 game: reach K with N integers | N in {3,4}; K in {13,18,24,27,34} | Exact | PPO, DPO, IPO comparison; held-out (3,18) and (4,27) chosen as medium difficulty | None found | | CC0 | Target value as an OOD axis | S |
| 18 | [Final Countdown, 1502.05450](https://arxiv.org/abs/1502.05450) | P (classical) | Exhaustive solution counts for 6-number Countdown | Solution count | Exact | 7% of problems have 1 solution, 6.72% have 2, maximum 232 | n/a | "Identical vs different" solutions is ill-defined | arXiv | Solution-count knob needs canonicalization | S |
| 19 | [Game of 24 via ToT, 2305.10601](https://arxiv.org/abs/2305.10601) | Human-ranked | 1,362 4nums.com games sorted by human solve time | Human solve time | Exact | GPT-4 ToT 74% on games 901 to 1,000 | | | | A human-difficulty prior for 4-number Countdown at target 24 | 2nd |
| 20 | [ScaleQuest, 2410.18693](https://arxiv.org/abs/2410.18693) | L | 7B question generators trained with QFT, then QPO preference optimization; 1M problems | Difficulty sampling filter | Solvability filter, reward-model responses | Beats open datasets in and out of domain (SFT) | None found | | CC BY 4.0 paper | Low | A |
| 21 | [SAND-Math, 2507.20527](https://arxiv.org/abs/2507.20527) | L | Problems from scratch, then "Difficulty Hiking" | LLM-rated difficulty, averaged over 3 judge runs | Solution consistency; decontamination judge | Qwen2.5-32B SFT: 500 SAND 69.10 vs 500 openr1_math 70.27 (real slightly better); hiking 5.02 to 5.98 difficulty, AIME25 46.38 to 49.23 | Judge averaged over 3 runs | SFT, not RL | amd/SAND-MATH on HF | Low | S, A |
| 22 | [MathSmith, 2508.05592](https://arxiv.org/abs/2508.05592) | L, RL-trained generator | Qwen3-8B generator, SFT on 8K GPT-4o samples, then GRPO on structure + complexity + consistency rewards | 9 difficulty strategies; reward from solver trace length | Answer consistency | 9.8 to 18.1% relative on hard benchmarks | None found | Trace length is a proxy for difficulty | Code on GitHub; AAAI | Trace length is a cheap difficulty proxy | S, 2nd |
| 23 | [QueST, 2510.17715](https://arxiv.org/abs/2510.17715) | L, RFT generator | Concept-graph random walks; generator RFT on the hardest of 8 candidates | Majority-vote agreement rate | Majority vote | Qwen3-8B-base on 100K QueST problems beats Qwen3-8B on LCB | None found | | 2nd | Majority-vote agreement as a label-free difficulty signal | S, 2nd |
| 24 | [CoT-Self-Instruct, 2507.23751](https://arxiv.org/abs/2507.23751) | L | Generator reasons with CoT about seeds, writes problem plus target; Answer-Consistency filter | Implicit, via seeds | Target must match majority vote of K solves | Qwen3-4B-Base GRPO: 10K CoT-SI 58.7 vs OpenMathReasoning 10K 47.5; s1k (893) 44.6 | "pass@1 averaged over 16 seeds" (decoding likely) | Unfiltered Self-Instruct 42.7 | Meta FAIR | Filter idea is irrelevant for an exact checker | S |
| 25 | [Synthetic Data RL, 2505.17063](https://arxiv.org/abs/2505.17063) | L | QA from a task definition plus retrieved documents; difficulty adapted to model solvability | Average pass rate selects questions | LLM-generated answers | Qwen2.5-7B: GSM8K +29.2, MATH +8.7, GPQA +13.1; "nearly matches RL with full human data" | Average over three runs | Overstated, per a review: LogiQA 53.4 vs 58.1 full-human; no overlap check | Code public | Pass-rate selection mirrors existing tools | A, 2nd (review) |
| 26 | [Learning to Pose Problems, 2511.09907](https://arxiv.org/abs/2511.09907) | L, RL-trained generator (borderline loop) | Generator with problem-design CoT; seed-conditioned reward from solver answer consistency | Simplify below 0.3, keep 0.3 to 0.7, harden above 0.7 | Majority-vote pseudo-labels | Qwen3-4B and 8B-Base: +2.69 and +3.39 over seed-only after 1 and 3 rounds, on 10 benchmarks | None found | | CC BY-NC-SA; code | Seed-relative difficulty edits work as level mutations | S, 2nd |
| 27 | [SwS, 2506.08989](https://arxiv.org/abs/2506.08989) | L (borderline) | Extracts concepts from consistently failed problems, synthesizes new ones | Failure-driven | Not captured | +10.0 and +7.7 average on 7B and 32B over 8 benchmarks; beats human-curated sets | None found | All-pass and all-fail problems excluded as uninformative | Code on GitHub | Failure-concept targeting maps to Countdown patterns | S |
| 28 | [SHARP, 2505.14147](https://arxiv.org/abs/2505.14147) | L | Graduate and Olympiad STEM problems from an LRM under self-alignment principles | Principle-specified | LRM infers and verifies | Beats baselines on GPQA (no number captured) | None found | | CC BY-SA 4.0 paper | Low | A |
| 29 | [MathFusion, 2503.16212](https://arxiv.org/abs/2503.16212) | V | Sequential, parallel, and conditional fusion of two problems | Composition | Not captured | Gains on DeepSeekMath-7B, Mistral-7B, Llama3-8B (SFT) | None found | SFT only | | Sequential fusion is like chaining two Countdown subgoals | A |
| 30 | [MathForge / MQR, 2601.20614](https://arxiv.org/abs/2601.20614) | V | Multi-Aspect Question Reformulation makes questions harder; plus DGPO | Reformulation aspects | Original answers kept | MQR average 41.04 (+3.43); MathForge 42.17 (+4.56); base model not confirmed | None found | GRPO under-updates hard questions | | Low | S, A |
| 31 | [ReverseMath, 2605.27709](https://arxiv.org/abs/2605.27709) | V | Mask a number, make the old answer a condition, ask for the masked value | | Answer known by construction; verifier filter | RL augmentation improves several benchmarks (no number captured) | None found | Models output the original answer on reversed items (memorization) | | Inverse Countdown: give target, ask for a missing operand | A |
| 32 | [SynthRL, 2506.02096](https://arxiv.org/abs/2506.02096) | V (visual) | Harder variants of seed questions with the same answer | Monte Carlo pass rate | Correctness and difficulty "guarantee" stage | 3,380 new from 8,072 seeds; +1.9 MathVerse, +2.0 WeMath, +1.3 DynaMath | None found | | CC BY 4.0 paper | Low | A, S |
| 33 | [Hypothesis-driven hard problems, 2604.04386](https://arxiv.org/abs/2604.04386) | L (eval) | Generate problems at hypothesized weak skills | Hypothesis accuracy | Not captured | Llama-3.3-70B 45% vs 77% on MATH | None found | Benchmark tool, not training | | Low | A |
| 34 | [CHASE, 2502.14678](https://arxiv.org/abs/2502.14678) | L (eval) | Bottom-up hard problems from verifiable sub-steps | Composition depth | LLM verifiers per sub-task | SOTA LLMs at 40 to 60% | n/a | Manual audit of 100 per benchmark: 6 QA, 3 code, 7 math errors | Code and HF data | Low | S |
| 35 | [VeriGeo, 2606.14176](https://arxiv.org/abs/2606.14176) | L+symbolic | Geometry problem plus diagram from concept and difficulty constraints | User-specified difficulty | Numeric, analytic, and proof checks | Not captured | None found | Rewriting is flexible but weakly verifiable | | Low | A |
| 36 | [Webscale-RL, 2510.06499](https://arxiv.org/abs/2510.06499) | C | Pretraining documents to QA pairs with personas; 1.2M pairs | None | LLM multi-stage verifier; lm-eval decontamination | Qwen2.5-3B GRPO average 52.1 vs continual pretraining 48.3 vs Qwen2.5-7B 58.2; "100x fewer tokens" | None found | Hallucinated QA; leakage controls needed | ICLR 2026; data public | Low | S |
| 37 | [Golden Goose, 2601.22975](https://arxiv.org/abs/2601.22975) | C | Mask key reasoning steps in text, LLM writes distractors (multiple choice) | None | Correct option is the human text | Revives a saturated model: +2.27 vs -0.79; STEM +3.48 vs +0.13; cyber +4.44 in 100 steps | None found | Provenance artifact (see audit #50) | GooseReason-0.7M; ICML 2026 | Low | S, A |
| 38 | [Nemotron-CrossThink, 2504.13941](https://arxiv.org/abs/2504.13941) | C | Web and open QA templated to multiple choice or short answers, filtered for verifiability | Answer-space templates | Verifiable-answer filter | MATH-500 +30.1%, AMC23 +27.5%, MMLU-Pro +12.8%, GPQA-D +11.3% | None found | | 287.4K released (2nd) | Low | A |
| 39 | [NaturalReasoning, 2502.13124](https://arxiv.org/abs/2502.13124) | C | 2.8M questions back-translated from pretraining corpora, with reference answers | | Reference answers; reward models | Effective for distillation and self-training | None found | | CC BY 4.0 paper; HF | Low | A |
| 40 | [General-Reasoner, 2505.14652](https://arxiv.org/abs/2505.14652) | C | Web-crawled verifiable questions across disciplines plus a generative verifier | | Model verifier | Not captured | None found | | | Low | A |
| 41 | [SYNTHETIC-1](https://primeintellect.ai/blog/synthetic-1-release) and [SYNTHETIC-2](https://primeintellect.ai/blog/synthetic-2-release) | P+L+curated | Tasks and verifiers (GENESYS) plus R1 traces; SYNTHETIC-2 adds Reasoning Gym and LLM-generated tasks | Pass rates of Qwen3-32B, Qwen3-4B, R1-0528-Qwen3-8B stored per task | Unit tests, rule checks, LLM judges | No training results in the SYNTHETIC-2 post | n/a | "Difficulty filtering ... crucial for RL" | HF; license not on the blog | Multi-model pass-rate labels are cheap to copy | 2nd |
| 42 | [KodCode, 2503.02951](https://arxiv.org/abs/2503.02951) | T+L | Question, solution, and test triplets; self-verification; more attempts on hard items | Retry count | Execution | Not captured | None found | | CC BY-NC-ND paper | Low | A |
| 43 | [AceCoder, 2502.01718](https://arxiv.org/abs/2502.01718) | T | Tests from existing code; reward model from pass rates | | Execution | Best-of-32: +10 Llama-3.1-8B-Ins, +5 Qwen2.5-Coder-7B-Ins | None found | | | Low | A |
| 44 | [HardTests, 2505.24098](https://arxiv.org/abs/2505.24098) | T | 47k problems with LLM-synthesized tests | | Execution | Precision +11.3pp, recall +17.5pp vs existing tests; up to +40 precision on harder problems | None found | Weak tests pass disguised wrong code | | Not needed: Countdown has an exact checker | A |
| 45 | [rStar-Coder, 2505.21297](https://arxiv.org/abs/2505.21297) | T+L | 418K problems; inputs in three steps; outputs by mutual verification | cf_rating | Discard if fewer than 60% of solutions agree (40% if rating above 1600) | Qwen results (not captured) | None found | Hallucinated outputs | | Low | A, S |
| 46 | [X-Coder, 2601.06953](https://arxiv.org/abs/2601.06953) | L+T | Fully synthetic tasks, solutions, and tests; dual verification | | Majority-voted test outputs | X-Coder-14B LCB v5 67.5%, v6 63.4% | ± from avg@8 decoding | Audit of 150: 90.0% well-defined; 12.7% wrong golden solution; voting false positives 5.27% | GitHub | Low | S |
| 47 | [EvolveCoder, 2603.12698](https://arxiv.org/abs/2603.12698) | T | Adversarial test evolution from candidate solutions | Tests tightened | Execution | Pass@1 falls 43.80 to 31.22 under evolved tests; Qwen3-4B +4.2 average | None found | Static tests too weak | EvolveCoder-22k | Low | A |
| 48 | [ADR, 2605.31058](https://arxiv.org/abs/2605.31058) | L+T | Decompose seed code tasks into atoms and recombine; generator tuned to a target pass rate | Target pass rate | Sandbox execution | Qwen2.5-Coder-7B-Ins LCB average: ADR 25.76 vs TACO-real 23.23 vs KodCode 23.16 | None found | Validity only 32 to 43% per iteration | CC BY 4.0; GitHub | Recombination is like composing Countdown sub-expressions | S |
| 49 | [RobustTests, 2608.24135](https://arxiv.org/abs/2608.24135) | T | Tests from near-correct faulty code; dense pass-rate reward | | Execution | Qwen3-32B +3% LCB | None found | Weak tests cause reward hacking | CC BY-SA 4.0 paper | Low | A |
| 50 | [Causal audit of GooseReason, 2610.00202](https://arxiv.org/abs/2610.00202) | M | Do surface artifacts of synthetic distractors get exploited? | | | Surface classifier AUROC 0.562 overall, 0.416 on code; exploitation gap 0.021 vs control 0.027 | Fixed budget | A detectable artifact went unexploited | | Template for auditing any generator | A |
| 51 | [Checking the Checkers, 2610.17824](https://arxiv.org/abs/2610.17824) | M | Survey of 58 verifier-noise studies | | | MATH-500 rule checker: 10.4% FN, 0 FP; LLM verifier: 33.6% FP, 16.2% FN | n/a | Error structure matters more than rate | | Countdown checker has near-zero noise if parsing is strict | S |
| 52 | [Fuzzing RLVR verifiers, 2606.01066](https://arxiv.org/abs/2606.01066) | M | Adversarial completions against verifiers | | | math-verify accepts "partial_answer" cases | "Seeded runs" | Policy can learn verifier bugs | CC BY 4.0 paper | Fuzz the Countdown parser once | A |
| 53 | [Climb Carves Wisdom, 2505.22653](https://arxiv.org/abs/2505.22653) | M | Flip a share of rewards | | | Qwen2.5-7B with 40% flipped rewards: math 5% to 72% vs 75% noiseless | None found | | CC BY-NC-ND paper | Tolerance bound for noisy generators | A |
| 54 | [Unlearnable, or Unmeasured?, 2609.40115](https://arxiv.org/abs/2609.40115) | M | Reliability of pass-rate difficulty labels | Pass-rate thresholds | | "Unlearnable" prompts improve at about 1/3 the learnable rate; labels poorly reproducible | Five seeds (2nd) | 74 vs 228 "unlearnable" depending on aggregation (2nd) | CC BY-SA 4.0 paper | Calibrate Countdown labels with enough samples | A, 2nd |
| 55 | [Trading Human Curation, 2606.03800](https://arxiv.org/abs/2606.03800) | M | Gate-filtered augmentations of a small hand-authored base | | Gates | 319 augmented beat 97 human by about 0.96pp, wins on 8 of 10; ρcost 1.4x to 11.5x | Single training seed | Directional only | CC BY-NC-ND paper | Agentic, but the trade-rate method is general | S, 2nd |
| 56 | [Can One Domain Help Others, 2507.17512](https://arxiv.org/abs/2507.17512) | M | Math, code, and puzzle RLVR mixes | | | Puzzle and math data support each other; template mismatch hurts | None found | Code mixed effects on base models | | Countdown plus puzzles plausibly safe to mix | S |
| 57 | [Puzzle-to-math vocabulary, 2605.29190](https://arxiv.org/abs/2605.29190) | M | 7B post-trained only on CSP puzzles | | | OlymMATH-Hard pass@32: SFT +7pp, GSPO +6pp, novelty bonus +7pp; 16.0 to 36.0 end to end (2nd) | None found | RL suppresses hypothesize and backtrack primitives | | Watch backtracking on Countdown too | A, 2nd |
| 58 | [PuzzleCraft, 2512.14944](https://arxiv.org/abs/2512.14944) | P (VLM) | PatchFit, Rotation, Jigsaw | Difficulty plus solution-space dispersion | Built in | Consistent VLM gains (no number captured) | None found | Collapsed rollout groups; reasoning-answer inconsistency | | Dispersion-aware weighting is portable | A |
| 59 | [EvoSyn, 2510.17928](https://arxiv.org/abs/2510.17928) | L+M | Evolves filtering strategies against a human-verified seed set | | Consistency with human checks | Gains on LCB and AgentBench-OS (no number captured) | None found | Trivial verification artifacts | CC BY 4.0 | Low | A |
| 60 | [KOR-Bench, 2410.06526](https://arxiv.org/abs/2410.06526) | Benchmark | Rule-driven Operation, Logic, Cipher, Puzzle, Counterfactual questions | Fixed | Answer match | o1-preview 72.88% | n/a | Fixed set, not a generator | CC BY 4.0 paper | Eval only | A |
| (in census) | [Reasoning Gym, 2505.24760](https://arxiv.org/abs/2505.24760) | P | Adds: Countdown config and curriculum (below); Apache-2.0; reused inside SYNTHETIC-2 | numbers 3 to 15, target 100 to 10,000, value 1 to 300 | Graded score 0.01, 0.05, 1.0 | — | — | — | [Repo](https://github.com/open-thought/reasoning-gym) | Partial credit differs from TinyZero's | Code |
| (in census) | [SynLogic, 2505.19641](https://arxiv.org/abs/2505.19641) | P | Adds: repo under MIT | — | — | — | — | — | [Repo](https://github.com/MiniMax-AI/SynLogic) | — | 2nd |
| (in census) | [RLVE, 2511.07317](https://arxiv.org/abs/2511.07317) | P | Adds: independent reuse as a baseline; trails SCALER at 1.7B (37.80 vs 40.18) and 4B (53.52 vs 54.25) | — | — | — | Baselines single-seed | — | — | — | S, via SCALER |
| (in census) | [Evol-Instruct, 2304.12244](https://arxiv.org/abs/2304.12244) | V | Adds: Loong measured 55.0% non-executable code from Evol-Instruct in Logic | — | — | — | — | Executability loss | — | — | S, via Loong |
| (in census) | [ScaleDiff, 2509.21070](https://arxiv.org/abs/2509.21070) | L | Adds: DiffGen-8B generator; Qwen2.5-Math-7B-Ins SFT +11.3%, average 65.9; SFT not RL | Adaptive-thinking difficulty probe | — | — | ± from avg@10 decoding | — | — | — | A, S |
| (in census) | [VHG, 2605.06660](https://arxiv.org/abs/2605.06660) | L | Adds: 400,000 candidates to 20,670 judge-accepted pairs (reported 44.9% acceptance, which does not match these counts) | — | — | — | — | — | — | — | 2nd |
| (in census) | [MagicBeanStalk, 2610.12659](https://arxiv.org/abs/2610.12659) | V | Nothing new beyond the census | — | — | — | — | — | — | — | — |
| (in census) | [To Backtrack, 2504.07052](https://arxiv.org/abs/2504.07052) | P | Adds: full 4-number Countdown search tree is 1,152 nodes, depth 3 | — | — | — | — | Multiple valid solutions break majority-path checks | — | Node count as solver effort | 2nd |
| (in census) | [Skill composition, 2512.01775](https://arxiv.org/abs/2512.01775) | P | No new field; it remains the best Countdown pattern-balancing reference | — | — | — | — | — | — | — | — |

### Inferences
- Procedural generators can only tie difficulty to measured pass rate where a paper fits it. Saturn, ZebraLogic, GSM-∞ and Enigmata did. Most others ship a knob without a validation curve.
- Most LLM-synthesis papers report SFT, not RL: SAND-Math, ScaleQuest, MathFusion, and ScaleDiff. The RL-specific ones are CoT-Self-Instruct, Synthetic Data RL, Learning to Pose, SwS, MathForge, Webscale-RL, Golden Goose, SCALER, and the code-test papers.

### Gaps
- No specific "Evol-Instruct for RL" paper was found. The evidence is indirect (Loong's executability numbers, and PromptCoT in the census).
- KOR-Bench is a fixed benchmark. I found no KOR-style generator used for RL training.
- PersonaHub ([2406.20094](https://arxiv.org/abs/2406.20094)) was downloaded, but I did not extract its findings.

## Method details by family (fields not fitting the table)

### Takeaway
There are four families: procedural generators (with exact checkers), LLM problem writers (with consistency filters), corpus-to-task converters (with LLM verifiers), and code-test synthesizers (with execution). They differ mainly in verification strength and in where difficulty comes from.

### Cited Findings
**Procedural**
- Saturn derives a difficulty estimate from SAT parameters and advances the curriculum when validation pass@1 exceeds a threshold. An appendix compares formulas by R² against pass@3 across four models. The best combines "solution sparsity and structural complexity", and R² for Saturn-7B is "about 0.5" because easy problems are already above 90% accuracy — [Saturn](https://arxiv.org/abs/2505.16368) [S].
- Logic-RL scales Knights and Knaves by people (2 to 8) and Boolean operator combinations (1 to 4). It trains on 3 to 7 people with under 5,000 samples, and reports reward hacking until it added a stringent format reward — [Logic-RL](https://arxiv.org/abs/2502.14768) [S].
- InternBootcamp's environments were built "through an automated agent workflow supplemented by manual validation protocols". A threshold separated "overly simplified and semantically wrong bootcamps" on manual inspection. Training data was deduplicated against Bootcamp-Eval — [InternBootcamp](https://arxiv.org/abs/2508.08636) [S].
- In InternBootcamp, multitask training "enables learning on tasks unsolvable in isolation". The 8-task setting collapsed after 300 steps from degenerate all-correct or all-wrong groups — [InternBootcamp](https://arxiv.org/abs/2508.08636) [S].
- Enigmata extracts 50 instances per level (Easy, Medium, Hard) and defines levels with model pass@k. Some tasks use manually collected data, not generators. Training is RFT then multi-task RL on Qwen2.5-32B, with AIME problems in the mix — [Enigmata](https://arxiv.org/abs/2505.19914) [S].
- NP-Engine pairs each of 10 NP-hard tasks with a controllable generator, a rule verifier, and a heuristic solver that supplies approximate optimal answers — [NP-Engine](https://arxiv.org/abs/2510.16476) [A].
- SCALER converts real coding problems into environments by extracting meta information and generating and verifying test cases. It adjusts instance difficulty and curates the active environment set to keep diversity — [SCALER](https://arxiv.org/abs/2601.04809) [S].

**LLM problem writers**
- CoT-Self-Instruct's Answer-Consistency filter drops a synthetic item if the majority vote of K solves disagrees with the target written at generation time. It beat Self-Consistency filtering, 57.2 vs 55.1 average — [CoT-Self-Instruct](https://arxiv.org/abs/2507.23751) [S].
- QueST defines difficulty as "the average majority voting rate" of solutions. It generates 8 candidates per prompt, keeps the hardest for rejection fine-tuning of the generator, and fine-tunes it iteratively — [QueST](https://arxiv.org/abs/2510.17715) [S]. GPT-4o's LCB-v5 generation result rose from 34.9 to 37.5 with the difficulty-aware graph, and RFT moved a Qwen2.5-14B-Instruct generator from 36.1 to 37.9 — [QueST](https://arxiv.org/abs/2510.17715) [2nd].
- MathSmith samples concept-explanation pairs from PlanetMath to avoid contamination. It applies 9 difficulty strategies as soft constraints, then GRPO-trains a Qwen3-8B generator. The rewards are structure, complexity (solver trace length), and answer consistency — [MathSmith](https://arxiv.org/abs/2508.05592) [S], [2nd].
- Learning to Pose recovers problem-design CoT from later sub-questions of human multi-part problems. It initializes the generator with these traces and rewards it with a seed-conditioned solver-consistency signal — [Learning to Pose](https://arxiv.org/abs/2511.09907) [A]. The thresholds, simplify below 0.3 and harden above 0.7, come from a search excerpt — [Learning to Pose](https://arxiv.org/abs/2511.09907) [2nd].
- SAND-Math rates difficulty with an LLM judge averaged over 3 runs, and filters by a solver model's performance — [SAND-Math](https://arxiv.org/abs/2507.20527) [S].

**Corpus to task**
- Webscale-RL uses heuristic and LLM filtering, persona assignment, LLM QA generation, and LLM verification for correctness and leakage, then lm-eval-harness decontamination. RL is on Qwen2.5-3B: SFT warmup, then 150K samples with GRPO — [Webscale-RL](https://arxiv.org/abs/2510.06499) [S].
- Golden Goose has an LLM mask key reasoning steps and generate distractors, so every correct option is human text and every distractor is synthetic — [Golden Goose](https://arxiv.org/abs/2601.22975) [A], [audit](https://arxiv.org/abs/2610.00202) [A].
- SYNTHETIC-2 stores per-task pass rates from three models for difficulty filtering. The SFT split keeps R1-0528 responses with reward 1, or above 0.7 for non-binary tasks — [SYNTHETIC-2 blog](https://primeintellect.ai/blog/synthetic-2-release) [2nd]. SYNTHETIC-1 had 1.4M tasks and verifiers, including LLM judges for open-ended tasks, built on the GENESYS library — [SYNTHETIC-1](https://primeintellect.ai/blog/synthetic-1-release) [2nd].

**Code tests**
- rStar-Coder discards a problem if under 60% of solutions agree on outputs, lowered to 40% for problems with cf_rating above 1600 — [rStar-Coder](https://arxiv.org/abs/2505.21297) [S].
- ADR generates a reference solution and a test generator for each synthesized problem and runs both in a sandbox. 160 valid samples had solutions passing 90.62% of ground-truth tests — [ADR](https://arxiv.org/abs/2605.31058) [S].

### Inferences
- Label-free difficulty signals are converging on agreement statistics: QueST's majority-vote rate, Learning to Pose's consistency score, and CoT-Self-Instruct's answer consistency. These substitute for pass rate when no checker exists. Countdown has an exact checker, so plain pass rate is strictly better.

### Gaps
- I did not extract base models for MathForge, LogicPuzzleRL, or InternBootcamp's main runs.

## Key Question 1: Which knobs control difficulty, and do they match solver pass rate?

### Takeaway
Many knobs exist: operand or variable count, solver effort, operation count, solution sparsity, distractors, human solve time, LLM-rated difficulty, and model pass@k. Only a few papers show the knob tracks pass rate. ZebraLogic, GSM-∞ and Saturn show it qualitatively or as an R², and Saturn's R² near 0.5 says a hand formula explains about half the variance.

### Cited Findings
**Knob vs pass-rate evidence**
- SAT: candidate formulas reach R² of about 0.5 at best against pass@3. One candidate, a log solution-probability expression in n, k, l, scored 0.507, 0.537, 0.132, and 0.000 across four models. A formula in k/n and log₂(l) averaged 0.496. Combining solution sparsity with structure works best — [Saturn](https://arxiv.org/abs/2505.16368) [S].
- Logic grids: accuracy falls sharply with search-space size and Z3 conflict count ("curse of complexity"). Models struggle beyond 4x5 grids or more than 20 conflicts — [ZebraLogic](https://arxiv.org/abs/2502.01100) [S].
- Arithmetic word problems: accuracy shows "sigmoid or exponential decay" in the number of operations — [GSM-∞](https://arxiv.org/abs/2502.05252) [S].
- Across puzzle families, solution length is not a shared difficulty scale. A model is near perfect on Tower of Hanoi N=5 (31 moves) yet fails River Crossing N=3 (11 moves) — [Illusion of Thinking](https://arxiv.org/abs/2506.06941) [S].
- LLM-rated difficulty: Difficulty Hiking raised judge-rated difficulty from 5.02 to 5.98 and AIME25 from 46.38 to 49.23 (SFT) — [SAND-Math](https://arxiv.org/abs/2507.20527) [A].
- Hypothesis accuracy "positively correlates with the difficulty of the generated problems" — [Hypothesis-driven](https://arxiv.org/abs/2604.04386) [A].
- Model-calibrated levels: Enigmata defines easy, medium, and hard by model pass@k — [Enigmata](https://arxiv.org/abs/2505.19914) [S], [2nd]. SYNTHETIC-2 stores pass rates from three models — [SYNTHETIC-2](https://primeintellect.ai/blog/synthetic-2-release) [2nd].

**Reliability of pass-rate labels themselves**
- Difficulty labels from a limited number of samples are "much less reproducible than expected". Pooling across seeds can change which prompts are selected — [Unlearnable or Unmeasured](https://arxiv.org/abs/2609.40115) [A].
- With Qwen2.5-0.5B, 1,023 MATH prompts and 5 seeds, the same candidates gave 74 or 228 "unlearnable" prompts depending on aggregation — [Unlearnable or Unmeasured](https://arxiv.org/abs/2609.40115) [2nd].

**Arithmetic-puzzle and Countdown-specific knobs**
- 4OPS: exact DP labels for 3.4M instances. Difficulty is the minimum operations to reach the target (easy 0 to 2, medium 3 to 4, hard 5). The number of inputs used in a minimal construction is "a minimal sufficient statistic for difficulty under this labeling" — [4OPS](https://arxiv.org/abs/2603.25356) [S].
- In 4OPS, bag- and target-level surface features predict solvability at about 90% with logistic regression, but difficulty classification reaches only about 73% and "consistently" misses easy cases. Easy instances depend on solution-space structure, not surface statistics — [4OPS](https://arxiv.org/abs/2603.25356) [S].
- Solution counts: in 6-number Countdown, 7% of problems have exactly 1 solution and 6.72% have 2, with a maximum of 232. There is "no clear boundary between identical and different solutions" — [Final Countdown](https://arxiv.org/abs/1502.05450) [S].
- Target value as an axis: the (N,K)-Puzzle sweeps K in {13, 18, 24, 27, 34} at N in {3, 4} and holds out medium-difficulty (N,K) pairs for OOD — [(N,K)-Puzzle](https://arxiv.org/abs/2403.07191) [S].
- Human solve time: 1,362 Game of 24 instances are ranked by human solve time, and games 901 to 1,000 are the standard hard test — [Tree of Thoughts](https://arxiv.org/abs/2305.10601) [2nd].
- Reasoning Gym's Countdown curriculum has three range attributes: numbers (levels 3, 6, 9, 12, 15), target (100, 500, 1,000, 5,000, 10,000), and value (1, 100, 200, 300). Defaults are 4 to 6 numbers, values 1 to 100, targets 100 to 999. The target comes from a random expression using all numbers, so it is solvable by construction — [Reasoning Gym countdown.py](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/games/countdown.py) [Code].
- Search-tree size: a 4-number Countdown has a full search tree of 1,152 nodes and depth 3, and grows exponentially with numbers — [To Backtrack](https://arxiv.org/abs/2504.07052) [2nd]. LLM-First Search evaluates Countdown at levels 3, 5, and 7 — [LFS](https://arxiv.org/abs/2506.05213) [A].
- Distractors: GSM-∞ adds unnecessary nodes and edges as noise — [GSM-∞](https://arxiv.org/abs/2502.05252) [A]. 4OPS's subset-allowed rule is the arithmetic analog — [4OPS](https://arxiv.org/abs/2603.25356) [S].
- Generator-side difficulty for LLM writers:
  - solver trace length — [MathSmith](https://arxiv.org/abs/2508.05592) [S];
  - majority-vote rate — [QueST](https://arxiv.org/abs/2510.17715) [S];
  - solver-consistency bands — [Learning to Pose](https://arxiv.org/abs/2511.09907) [2nd];
  - a target pass rate for the test generator — [ADR](https://arxiv.org/abs/2605.31058) [2nd];
  - Monte Carlo pass rate — [SynthRL](https://arxiv.org/abs/2506.02096) [2nd].

### Inferences
**Countdown knobs better than "number of operands", ranked by my judgment**
1. **Minimal-witness size and minimum operations** from an exact solver, as in 4OPS. To use it with the reader's "use all numbers" rule, allow subsets or add distractor numbers. Then minimal-witness size becomes a knob separate from the shown operand count. It is cheap: an exact DP over 4 to 6 numbers runs in milliseconds per instance.
2. **Solution sparsity**: the number of canonical solutions, for which the reader's generator already has a `COUNTDOWN_MAX_SOLUTIONS` knob per the earlier census. Saturn's best formula used solution sparsity. Count solutions after canonicalizing commutativity and associativity, because "different solutions" is otherwise ill-defined, per Final Countdown.
3. **Solver effort**: the number of DFS nodes expanded before the first solution under a fixed move order. This is ZebraLogic's Z3-conflict idea, and it separates instances with the same operand count.
4. **Target magnitude and value range**, as in Reasoning Gym and (N,K). These are probably weak alone. 4OPS found surface target statistics do not identify easy instances.
5. **Tree shape and pattern balance**, as in Skill composition (in census).

Then fit Saturn-style: regress the policy's pass@k on (n, witness size, solution count, DFS nodes, target magnitude) from one probe pass, and use the fitted score as the knob. Report R². Saturn's 0.5 is the bar to beat.

- Policy-calibrated labels still need enough samples per bucket. Unlearnable or Unmeasured shows per-prompt labels from few samples are unstable, so calibrate at the level or bucket scale, not per prompt.

### Gaps
- No paper validates 4OPS-style structural difficulty against LLM pass rates. I found no LLM evaluation in 4OPS.
- No paper reports solution count or DFS effort versus pass rate on Countdown for an LLM.
- Reasoning Core's continuous knob has, per a search summary, only two zero-shot points (levels 0 and 5) and no RL validation — [Reasoning Core](https://arxiv.org/abs/2603.02208) [2nd].

## Key Question 2: How is correctness verified, and what answer-noise rates are reported?

### Takeaway
Procedural tasks verify by construction or with an external solver, and essentially no noise is reported. LLM-written problems use agreement filters or LLM verifiers. The audited residual error after such filters is about 3% to 13%: CHASE 3 to 7 per 100, X-Coder 12.7% wrong golden solutions. Verifier error, not problem error, is the larger measured source of reward noise.

### Cited Findings
**Verification types**
- Construction or external solver: Reasoning Gym Countdown builds the target from an expression — [Reasoning Gym code](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/games/countdown.py) [Code]. Reasoning Core pairs each task with an external solver — [Reasoning Core](https://arxiv.org/abs/2603.02208) [A]. NP-Engine uses a heuristic solver, so its ground truth is approximate — [NP-Engine](https://arxiv.org/abs/2510.16476) [A].
- Executed reference code with an LLM judge for agreement — [Loong](https://arxiv.org/abs/2509.03059) [S].
- Agreement filters: Answer-Consistency against the majority of K solves — [CoT-Self-Instruct](https://arxiv.org/abs/2507.23751) [S]. Majority-voted test outputs — [X-Coder](https://arxiv.org/abs/2601.06953) [S]. Mutual verification at 60% or 40% — [rStar-Coder](https://arxiv.org/abs/2505.21297) [S].
- LLM multi-stage verifier — [Webscale-RL](https://arxiv.org/abs/2510.06499) [S]. Per-sub-task LLM verifiers — [CHASE](https://arxiv.org/abs/2502.14678) [S].
- Answer known by construction through inversion — [ReverseMath](https://arxiv.org/abs/2605.27709) [A]. Answer preserved while the problem changes — [SynthRL](https://arxiv.org/abs/2506.02096) [A].

**Reported noise and error rates**
- CHASE manual audit, 100 examples per benchmark: 6 errors in QA, 3 in code, 7 in math. Some errors were missed by both generator and verifier — [CHASE](https://arxiv.org/abs/2502.14678) [S].
- X-Coder human audit of 150 synthetic tasks: 90.0% well-defined, 87.3% correct golden solution, 87.3% correct voted labels. 94% of label errors came from one failure mode, function-signature tasks without I/O specification — [X-Coder](https://arxiv.org/abs/2601.06953) [S].
- X-Coder voting with 8 solutions on TACO-verified: 5.27% false positives. Labeling accuracy was 94.39%, 94.73%, and 95.13% at n = 4, 8, 16 — [X-Coder](https://arxiv.org/abs/2601.06953) [S].
- X-Coder solvability proxy: GPT-5-High's best solution passes under 20% of tests on 3.07% of tasks. The figure is 13.12% for R1-0528 — [X-Coder](https://arxiv.org/abs/2601.06953) [S].
- Loong, by prompting style, in the Logic domain: FewShot 92.6% pass, Self-Instruct 44.8% judge-rejected, Evol-Instruct 55.0% non-executable. In Physics: FewShot 93.9%, Self-Instruct 82.0% — [Loong](https://arxiv.org/abs/2509.03059) [S].
- ADR synthetic code: validity 32.0 to 43.0 across three evolution iterations; solutions pass 90.62% of ground-truth tests on 160 valid samples — [ADR](https://arxiv.org/abs/2605.31058) [S].
- EvolveCoder: adversarially evolved tests drop pass@1 from 43.80 to 31.22, so the original tests accepted many wrong programs — [EvolveCoder](https://arxiv.org/abs/2603.12698) [A].
- HardTests vs existing tests: +11.3pp precision, +17.5pp recall, up to +40 precision on harder problems — [HardTests](https://arxiv.org/abs/2505.24098) [A].
- Verifiers on MATH-500: a rule checker had 10.4% false negatives and no false positives; an LLM verifier had 33.6% false positives and 16.2% false negatives. Four checker configurations accepted between 53.8% and 95.2% of certified-equivalent rewrites — [Checking the Checkers](https://arxiv.org/abs/2610.17824) [S].
- Tolerance: with 40% of rewards flipped, Qwen2.5-7B still went from 5% to 72% on math vs 75% noiseless — [Climb Carves Wisdom](https://arxiv.org/abs/2505.22653) [A]. Random errors mostly slow learning, while exploitable false positives can cause plateaus or collapse — [Checking the Checkers](https://arxiv.org/abs/2610.17824) [A].
- CHASE notes that most intermediate generations are discarded by verification, which "significantly reduces the yield" and raises cost — [CHASE](https://arxiv.org/abs/2502.14678) [S]. VHG's funnel was 400,000 candidates to 20,670 accepted pairs — [VHG](https://arxiv.org/abs/2605.06660) [2nd].

### Inferences
- For Countdown, problem noise is zero when the target comes from an expression or an exact solver. The residual risk is parser and verifier bugs: a lenient parser, accepting unused numbers, or float tolerance on division. Fuzzing the checker once, as in [Fuzzing RLVR verifiers](https://arxiv.org/abs/2606.01066), is cheap insurance.
- Synthetic answer noise of about 10% is within the range RL tolerates in the reward-flip study. But noise that is correlated and exploitable is the dangerous kind, and an i.i.d. flip study does not measure that.

### Gaps
- I found no answer-error audit for ScaleQuest, SAND-Math, MathSmith, QueST, Webscale-RL or Golden Goose.
- I found no manually audited answer-error rate for any LLM-generated math RL set beyond CHASE's 100-item samples.

## Key Question 3: Does training on synthetic problems transfer, and how does it compare with human-curated data at equal size?

### Takeaway
Transfer to real benchmarks is reported repeatedly, usually by a few points. Puzzle-to-math transfer comes from Logic-RL, LogicPuzzleRL, Enigmata, and a puzzle-only 7B study. Few comparisons hold size fixed; the four with matched or near-matched sizes are mixed: CoT-Self-Instruct and ADR favor synthetic, SAND-Math favors real, and Trading is roughly a tie. All are single-run or decoding-seed-only.

### Cited Findings
**Equal or near-equal size comparisons**
- RL on Qwen3-4B-Base with 10,000 problems each: CoT-Self-Instruct with Answer-Consistency averaged 58.7 vs OpenMathReasoning questions with gold labels 47.5, over MATH500, AIME24, AMC23, and GPQA-D. s1k (893 problems) scored 44.6 — [CoT-Self-Instruct](https://arxiv.org/abs/2507.23751) [S].
- SFT on Qwen2.5-32B with 500 problems each: SAND-Math 69.10 vs openr1_math 70.27, so real is slightly better. LIMO (817) reached 71.50 — [SAND-Math](https://arxiv.org/abs/2507.20527) [S].
- Code RL on Qwen2.5-Coder-7B-Instruct, LCB average: ADR synthetic 25.76, TACO real 23.23, KodCode synthetic 23.16. On Llama-3.1-8B-Instruct: ADR 19.92, TACO 12.23. I did not confirm the arms are size-matched — [ADR](https://arxiv.org/abs/2605.31058) [S].
- Agentic RLVR: 319 gate-filtered augmented tasks from 10 human seeds beat 97 human tasks by about 0.96pp aggregate, winning 8 of 10 benchmarks. This is one training seed, which the authors call "directional" — [Trading Human Curation](https://arxiv.org/abs/2606.03800) [S], [2nd].
- Procedural environments vs curated math, RL at Qwen3-1.7B-Base: SCALER 40.18 vs DeepMath-103K 39.07, MATH-7.5k 38.89. At 4B: 54.25 vs 51.08 and 52.04. SCALER's 3-seed std is 0.32, but the baselines are single runs — [SCALER](https://arxiv.org/abs/2601.04809) [S].
- Synthetic Data RL "nearly matches RL with full human data" on Qwen2.5-7B. Adding 100 human demonstrations helps GSM8K by only 0.4pp — [Synthetic Data RL](https://arxiv.org/abs/2505.17063) [A]. A third-party review reports shortfalls on LogiQA (53.4 vs 58.1) and MedNLI (85.1 vs 88.5) and no overlap measurement — [Pith review](https://pith.science/paper/2505.17063) [2nd].
- SwS reports surpassing "counterparts trained on carefully curated human-labeled problem sets" — [SwS](https://arxiv.org/abs/2506.08989) [S].

**Transfer from procedural puzzles to math**
- Knights and Knaves: under 5,000 puzzles take a 7B model to +125% AIME and +38% AMC (relative) — [Logic-RL](https://arxiv.org/abs/2502.14768) [S].
- Seven logic games: math average 44.51 to 48.17. Single games range from +0.85% (Sudoku) to +5.19% (Nonogram) relative — [LogicPuzzleRL](https://arxiv.org/abs/2506.04821) [S].
- Constraint-satisfaction puzzles only, no math in post-training, 7B model: pass@32 on OlymMATH-Hard gained +7pp from SFT, +6pp from GSPO, and +7pp more with a novelty bonus — [Puzzle-to-math vocabulary](https://arxiv.org/abs/2605.29190) [A]. The end-to-end 16.0 to 36.0 figure is from a secondary summary — [Lacuna summary](https://lacuna.tiptreesystems.com/work/when-rl-suppresses-its-own-vocabulary-recovering-reasoning-diversity-in-puzzle/wrk_3cca73699b2e59d65a149b8f9e57bb4e) [2nd].
- Puzzle and math data "provide mutual support" under GRPO on Qwen2.5-7B. Code has mixed effects. Template mismatch between training and evaluation "can significantly degrade performance" — [Can One Domain Help Others](https://arxiv.org/abs/2507.17512) [S].
- More tasks help: InternBootcamp reports gains from task scaling over two orders of magnitude — [InternBootcamp](https://arxiv.org/abs/2508.08636) [S]. NP-Engine says more task diversity improves OOD — [NP-Engine](https://arxiv.org/abs/2510.16476) [A].

**Corpus-converted data**
- Webscale-RL on Qwen2.5-3B averages 52.1 vs 48.3 for continual pretraining and 48.7 for the best refinement baseline (GDR). Qwen2.5-7B base is 58.2 — [Webscale-RL](https://arxiv.org/abs/2510.06499) [S].
- GooseReason revives a model saturated on prior RLVR data: +2.27 vs -0.79 with continued old data — [Golden Goose](https://arxiv.org/abs/2601.22975) [S].
- Nemotron-CrossThink: MATH-500 +30.1%, AMC23 +27.5%, MMLU-Pro +12.8%, GPQA-D +11.3% over base — [Nemotron-CrossThink](https://arxiv.org/abs/2504.13941) [A].

### Inferences
- The strongest equal-size RL evidence, CoT-Self-Instruct, uses a Qwen3 model for both generator and student. It compares against human questions with a different style. The ~11-point gap may partly be the generator matching the student's distribution, and no paper separates that.
- Puzzle-to-math transfer is plausible, but no paper here runs a random-reward or format-only control. The census already warns that Qwen math gains can appear without real rewards. Treat the Qwen puzzle-transfer numbers as upper bounds.
- For Countdown, external transfer evidence remains weak (census Q3). The generator literature gives no reason to expect much more.

### Gaps
- No multi-seed, size-matched, decontaminated RL comparison of synthetic vs human math data was found.
- No paper found compares a procedural generator with LLM-written problems at equal size on the same RL recipe, apart from SCALER vs curated sets.

## Key Question 4: Pitfalls — answer errors, unsolvable problems, low diversity, contamination, shortcuts, checker hacking

### Takeaway
The documented pitfalls are unsolvable or ill-posed instances, prompting styles that destroy executability, provenance artifacts, test sets that accept wrong code, unstable difficulty labels, and few-task entropy collapse. Contamination is controlled mostly by n-gram decontamination, which misses paraphrases.

### Cited Findings
**Unsolvable or ill-posed instances**
- River Crossing with boat capacity 3 is impossible for N of 6 or more, yet was scored as model failure — [Illusion of the Illusion](https://arxiv.org/abs/2506.09250) [2nd]. A replication found models solve large solvable instances once the impossible ones are removed — [Rethinking the Illusion](https://arxiv.org/abs/2507.01231) [2nd].
- 10% of X-Coder's synthetic tasks were not well-defined. Very low pass rates even for GPT-5-High flag likely unsolvable or mislabeled tasks — [X-Coder](https://arxiv.org/abs/2601.06953) [S].
- In 4OPS with subsets allowed, about 13% of random instances are unsolvable — [4OPS](https://arxiv.org/abs/2603.25356) [S].

**Generation style destroys validity**
- Evol-Instruct produced 55.0% non-executable code in Logic, and Self-Instruct had 44.8% judge rejections — [Loong](https://arxiv.org/abs/2509.03059) [S].
- ADR validity was 32 to 43% per iteration — [ADR](https://arxiv.org/abs/2605.31058) [S].

**Diversity and collapse**
- 8-task RL collapsed after 300 steps; more tasks avoided all-correct and all-wrong groups — [InternBootcamp](https://arxiv.org/abs/2508.08636) [S].
- A single environment "shares a limited set of templates and failure modes", so learning plateaus — [SCALER](https://arxiv.org/abs/2601.04809) [S].
- RL on puzzles suppresses exploratory primitives such as hypothesize and backtrack — [Puzzle-to-math vocabulary](https://arxiv.org/abs/2605.29190) [A].
- Reward-statistics curricula can collapse rollouts; a solution-space dispersion signal mitigates this — [PuzzleCraft](https://arxiv.org/abs/2512.14944) [A].

**Shortcuts and artifacts**
- Early reward design in Logic-RL produced reward hacking, and a strict format reward was needed — [Logic-RL](https://arxiv.org/abs/2502.14768) [S].
- Synthetic distractors versus human gold text form a detectable provenance artifact (AUROC 0.562). In code, distractors are single-operator mutations (AUROC 0.416). Yet under a fixed budget the policy did not exploit it: gap 0.021 vs 0.027 control — [Causal audit](https://arxiv.org/abs/2610.00202) [A].
- Memorization: K&K fine-tuning reaches near-perfect training accuracy but fails on slight variations — [K&K memorization](https://arxiv.org/abs/2410.23123) [A]. Reversed problems make models output the original answer — [ReverseMath](https://arxiv.org/abs/2605.27709) [A].

**Checker hacking**
- Weak test suites cause false positives that lead to reward hacking — [RobustTests](https://arxiv.org/abs/2608.24135) [A].
- Buggy math and JSON verifiers accept incorrect completions; math-verify accepts "partial_answer" cases relative to a stricter contract — [Fuzzing RLVR verifiers](https://arxiv.org/abs/2606.01066) [A].
- LLM verifiers over-accept (33.6% false positives on MATH-500) — [Checking the Checkers](https://arxiv.org/abs/2610.17824) [S].

**Contamination**
- Webscale-RL decontaminates with lm-eval-harness — [Webscale-RL](https://arxiv.org/abs/2510.06499) [S]. InternBootcamp deduplicates against its own evaluation set — [InternBootcamp](https://arxiv.org/abs/2508.08636) [S]. MathSmith samples PlanetMath concepts to avoid seed contamination — [MathSmith](https://arxiv.org/abs/2508.05592) [2nd].
- N-gram filters miss paraphrased items, and LLM-generated data can contain rephrased test items — [LMSYS decontaminator](https://lmsys.org/blog/2023-11-14-llm-decontaminator) [2nd]. A hierarchical detection study builds paraphrase and reasoning-pattern contamination scenarios — [2511.17602](https://arxiv.org/abs/2511.17602) [2nd].

**Mislabelled difficulty**
- "Unlearnable" sets are poorly reproducible, and part of the gradient evidence is a sampling artifact — [Unlearnable or Unmeasured](https://arxiv.org/abs/2609.40115) [A].

### Inferences
- On Countdown the realistic pitfalls are pattern imbalance (census), easy-instance misclassification by surface features (4OPS), and few-family collapse. Answer noise is not one of them.
- Mixing in a few other procedural families is the cheapest guard against collapse, given InternBootcamp, SCALER, and NP-Engine.

### Gaps
- No paper measured shortcut solutions specific to arithmetic puzzles without a code harness. The census Q7 records the same gap.

## Key Question 5: Replication status, released datasets and generators, licenses

### Takeaway
Most generators and datasets are released, but independent replication is rare. The visible replications are RLVE reused as a baseline by SCALER, and Reasoning Gym reused inside SYNTHETIC-2. Licenses vary, and several datasets carry non-commercial terms.

### Cited Findings
**Code and data licenses**
- Reasoning Gym: Apache-2.0 — [repo](https://github.com/open-thought/reasoning-gym) [2nd].
- SynLogic: MIT — [repo](https://github.com/MiniMax-AI/SynLogic) [2nd].
- Reasoning Core: MIT — [Reasoning Core](https://arxiv.org/abs/2603.02208) [A].
- SAND-Math dataset on HF as amd/SAND-MATH — [SAND-Math](https://arxiv.org/abs/2507.20527) [2nd].
- X-Coder data and models released — [X-Coder](https://arxiv.org/abs/2601.06953) [A]. ADR code and data released — [ADR](https://arxiv.org/abs/2605.31058) [2nd]. CHASE code and data released — [CHASE](https://arxiv.org/abs/2502.14678) [A].
- SYNTHETIC-2's blog states no license — [SYNTHETIC-2](https://primeintellect.ai/blog/synthetic-2-release) [2nd].

**Paper licenses on arXiv** (not dataset licenses)
- CC BY-NC-SA 4.0: Enigmata ([2505.19914](https://arxiv.org/abs/2505.19914)), Learning to Pose ([2511.09907](https://arxiv.org/abs/2511.09907)), TaskCraft ([2506.10055](https://arxiv.org/abs/2506.10055)).
- CC BY-NC-ND: KodCode ([2503.02951](https://arxiv.org/abs/2503.02951)), Trading ([2606.03800](https://arxiv.org/abs/2606.03800)), Climb Carves Wisdom ([2505.22653](https://arxiv.org/abs/2505.22653)).
- CC0: (N,K)-Puzzle ([2403.07191](https://arxiv.org/abs/2403.07191)).

**Replication and reuse**
- RLVE reused as a baseline: 37.80 vs SCALER 40.18 at 1.7B — [SCALER](https://arxiv.org/abs/2601.04809) [S].
- Reasoning Gym tasks feed SYNTHETIC-2 — [SYNTHETIC-2](https://primeintellect.ai/blog/synthetic-2-release) [2nd].
- The Illusion of Thinking puzzle results were partly overturned by solvability checks in two follow-ups — [2506.09250](https://arxiv.org/abs/2506.09250), [2507.01231](https://arxiv.org/abs/2507.01231) [2nd].
- The unlearnability claim was re-analyzed with 5 seeds — [2609.40115](https://arxiv.org/abs/2609.40115) [A].
- Synthetic Data RL was critiqued by a third-party review — [Pith](https://pith.science/paper/2505.17063) [2nd].

**Seeds**
- Only SCALER reports multiple training seeds: 3 at 1.7B, average std 0.32 — [SCALER](https://arxiv.org/abs/2601.04809) [S]. Trading reports a single training seed — [Trading](https://arxiv.org/abs/2606.03800) [S].
- Others report decoding-only variance: CoT-Self-Instruct over 16 seeds, X-Coder avg@8 ±, ScaleDiff avg@10 ± — [CoT-SI](https://arxiv.org/abs/2507.23751), [X-Coder](https://arxiv.org/abs/2601.06953), [ScaleDiff](https://arxiv.org/abs/2509.21070) [S]. Synthetic Data RL averages over three runs — [Synthetic Data RL](https://arxiv.org/abs/2505.17063) [S].
- My keyword scan found no seed or variance reporting in InternBootcamp, Loong, Saturn, Logic-RL, Enigmata, LogicPuzzleRL, NP-Engine, Webscale-RL, QueST, Golden Goose, EvolveCoder, or ReverseMath (31 full texts scanned).

### Inferences
- The census showed GRPO on Countdown can be bimodal across seeds. Against that, single-seed gains of 1 to 3 points in this literature cannot be called reliable.

### Gaps
- Dataset-card licenses on HF were not checked for most datasets. The licenses above are paper or repo licenses.

## Key Question 6: Cost and fit for GRPO or PPO on Tunix with vLLM on Countdown

### Takeaway
For Countdown, the high-value imports are structural difficulty labels from an exact solver (4OPS, solution counts, DFS effort), a Saturn-style fit of those labels to pass rate, and mixing in a few other procedural families. LLM-based synthesis adds generator inference cost and noise that Countdown does not need.

### Cited Findings
- An exact DP solver labels solvability and minimum-operation difficulty for millions of instances — [4OPS](https://arxiv.org/abs/2603.25356) [S].
- A threshold-advance curriculum on a fitted difficulty works with GRPO — [Saturn](https://arxiv.org/abs/2505.16368) [S].
- Pass@k-defined levels — [Enigmata](https://arxiv.org/abs/2505.19914) [S]. Multi-model pass-rate labels — [SYNTHETIC-2](https://primeintellect.ai/blog/synthetic-2-release) [2nd].
- Reasoning Gym's Countdown gives partial credit of 0.05 for a wrong value with correct numbers, and 0.01 for an unparseable answer — [RG code](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/games/countdown.py) [Code]. Strict gates beat partial credit in the census (Verifier is the Curriculum).
- Multi-environment mixing stabilizes training and avoids template plateaus — [InternBootcamp](https://arxiv.org/abs/2508.08636) [S], [SCALER](https://arxiv.org/abs/2601.04809) [S].
- RL-trained generators need a second model trained with GRPO and many solver rollouts per candidate — [MathSmith](https://arxiv.org/abs/2508.05592), [Learning to Pose](https://arxiv.org/abs/2511.09907) [S].

### Inferences
**Per-method fit (my judgment)**
- **High fit, near-zero cost**:
  - 4OPS-style labels: precompute once on CPU and store as fields on each goal in the 100K pool.
  - Solution count and DFS-node effort.
  - Saturn's threshold-advance controller over a fitted score.
  - Enigmata-style pass@k bucket calibration from one vLLM probe pass of 8 to 16 samples per instance.
  - Inverse Countdown variants (ReverseMath idea): give the numbers and target with one number hidden; the answer stays exact.
- **Medium fit**:
  - Mixing Countdown with Reasoning Gym or SynLogic tasks: needs a multi-task reward router, and per-task advantage normalization per the census (GoLongRL).
  - Distractor numbers (GSM-∞, 4OPS subset rule): changes the task semantics, so keep a separate evaluation split.
- **Low fit**:
  - LLM problem writers (CoT-Self-Instruct, QueST, MathSmith, Learning to Pose, SwS).
  - Corpus converters (Webscale-RL, Golden Goose).
  - Code-test synthesis.
  - All need a second LLM in the loop and verify worse than Countdown's checker. Their difficulty signals (majority-vote rate, trace length) are proxies for the pass rate Countdown gets exactly.
- **PPO-specific**: structural labels give a zero-rollout difficulty prior that could initialize the critic's value or a selector. Untested; the census flags the same idea.

### Gaps
- No paper reports cost-per-useful-problem for procedural vs LLM generation on the same task.
