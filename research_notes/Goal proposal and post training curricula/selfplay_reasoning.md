# Proposer–solver self-play and self-generated tasks for LLM reasoning and code (Absolute-Zero-style methods), census through 7 November 2026

## Census table, read depth, and coverage

### Takeaway
I found about 75 methods in scope that the earlier census lacks, plus fill-in fields for 17 methods it already has. Most are unrefereed 2026 preprints. Only a minority report more than one training seed. The strongest controlled evidence (frozen-proposer ablations, a frozen-generator method, and a data-gating study) says the trained proposer adds only a few points, and that what enters the training pool matters more than how the proposer is rewarded.

### Cited Findings
**Read-depth tags**
- **S (summarized)**: I downloaded the arXiv HTML full text and read the method, setup, results tables, ablations, and limitations by keyword search. I did not read every paragraph.
- **A (abstract)**: I read the Semantic Scholar or arXiv abstract only.
- **2 (secondary)**: Search-engine summary, GitHub issue thread, blog, or course report.
- "(in census)" marks a method already in `goal_selection_curricula_census.md`. For those, the rows give only fields the census lacks.

**How I searched**
- arXiv API: 27 of 55 planned field queries ran (self-play, proposer, challenger, questioner, "zero data", conjecturer, co-evolution, self-questioning, problem synthesis, and others). The rest got HTTP 429 even with exponential backoff, so I stopped them.
- Semantic Scholar: all citing papers of [AZR](https://arxiv.org/abs/2505.03335) (415) and [R-Zero](https://arxiv.org/abs/2508.05004) (277), filtered by keyword. Then two batch abstract fetches covering about 90 papers.
- Full text: arXiv HTML for 40 papers, fetched one at a time with a 5 s gap.
- GitHub issues for the AZR, R-Zero, CURE, STP, and Agent0 repositories. 16 web searches. One LessWrong reproduction. Three Stanford CS224R course reports on Countdown.

**Census table.** Columns: P = what is proposed. Signal = proposer reward or selection rule. Label = how correctness is set without human labels. W = weights, where 1 means one shared model with role prompts, 2 means separate proposer and solver, F means the proposer is frozen, and T means it is trained. Seed = human data used. Result = base model, benchmark, and number. Var = seed or variance reporting ("–" means not seen). Fit = cost and fit for GRPO or PPO on Tunix with vLLM on Countdown: H is high, M medium, L low (my judgment, see Q6).

**A. Code and program self-play (execution-grounded)**

| Method | P | Signal | Label | W | Seed | Result | Var | Pitfall | Code / replication | Fit | Read |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AZR (in census) [2505.03335](https://arxiv.org/abs/2505.03335) | (program, input, output) triples | 1 − solve rate, 0 at 0 or 1 | Python executor | 1, T | One identity-function triple | Llama3.1-8B total 16.0 → 19.2, vs 20.5 for SimpleRL on human data | – | Saturates around 400 steps; late diversity loss; code turns the 0 reward into −0.5 | Third-party run below paper; see Q5 | H | S + 2 |
| CompassPlay [2609.32228](https://arxiv.org/abs/2609.32228) | AZR tasks, Lean conjectures | Solver-gradient alignment with a reference set | Executor, Lean | 1, T | Small external reference set (code); none for Lean | Qwen2.5-Coder-7B: +1.5 code, +2.7 OOD math over AZR's reward; Lean coverage with 40% fewer GPU-hours | 3 seeds, ±1 s.d. | Equal difficulty ≠ equal training value | – | M | S |
| Survive or Collapse [2605.22217](https://arxiv.org/abs/2605.22217) | Output-prediction tasks; DSL twin | Grounded vs intrinsic, gate on or off | Executor vs self-consistency | 1, T | None | Gate on: learns; gate off: collapses to near 0 under every reward | – | Self-consistency attractor; "Grounded Proposer Paradox" | github.com/SophiaPx/survive-or-collapse | H (diagnostic) | S |
| False belief [2611.06965](https://arxiv.org/abs/2611.06965) | Output-prediction tasks with keys | Pass band 1–7 of 8 | Generator's own code vs teacher code | 1, T | Planted misbeliefs | Self-executed key: truth rate ≤ 0.03; teacher key: 0.23–0.58 | 2–4 runs | Executing your own code inherits your misreading | – | H (diagnostic) | A |
| CURE [2506.03136](https://arxiv.org/abs/2506.03136) | Unit tests (and code) for given problems | Theoretically derived tester reward from the execution table | Execution plus some ground-truth tests; no ground-truth code | 1, T | 4.5K coding problems | ReasonFlux-Coder-7B/14B: +5.3 code, +9.0 Best-of-N | – | – | Gen-Verse/CURE, 169 stars | M | S |
| Sol-Ver [2502.14948](https://arxiv.org/abs/2502.14948) | Code and tests | Self-verification | Self-generated tests | 1, T (iterative) | Not seen | Llama3.1-8B: +19.63% code, +17.49% test (relative) | – | Error accumulation from naive self-training | – | M | A |
| UTRL [2508.21107](https://arxiv.org/abs/2508.21107) | Unit tests | Discrimination: tests that fail the coder | Code generator's outputs | 2, T | Programming instructions | Qwen3-4B tests beat GPT-4.1's | – | – | – | L | A |
| Code-A1 [2603.15611](https://arxiv.org/abs/2603.15611) | White-box adversarial tests | Defects exposed, plus validity | Execution | 2, T | Problems | Qwen2.5-Coder: matches training on human tests | – | Single-model self-collusion → trivial tests | – | L | A |
| ZeroCoder [2604.07864](https://arxiv.org/abs/2604.07864) | Tests | Consensus pass matrix | Consensus subset | 2, T | 0, or 10 labels (DyB4) | Qwen2.5-Coder-7B-Ins +14.5%; +21.6% with 10 labels | – | "Selector drift" | – | L | A |
| CoSPlay [2605.23491](https://arxiv.org/abs/2605.23491) | Tests at test time (no training) | Bidirectional pass counts | Output consensus | 1, F | None | Qwen2.5-7B-Ins BoN 22.1 → 33.2 | – | Spurious code–test coupling | – | n/a | A |
| SSR [2512.18552](https://arxiv.org/abs/2512.18552) | Bug patch plus weakened test patch in real repos | Consistency checks plus solver outcome | Tests | 1, T | Repos only | CWM-sft: SWE-bench Verified +10.4, Pro +7.8; beats human-data baseline | – | Naive injection gives trivial bugs; authors from Meta (COI disclosed) | ICML 2026 | L | S |
| Anchored Self-Play [2607.03523](https://arxiv.org/abs/2607.03523) | Bugs to fix | Fixer failure, plus embedding similarity to a reference set | Unit tests | 1, T | Small reference set | +7.0 pp fix rate over plain self-play | – | Plain self-play drifts to unrealistic bugs and degrades on human bugs | – | M | A |
| PROPEL [2606.18284](https://arxiv.org/abs/2606.18284) | Math, code, SWE tasks | Activation probe predicts solve rate | – | Generator T, solver F | One-time labeled corpus | Frontier share 10.1 → 20.0% (3B), 5.3 → 12.6% (7B) | – | Solver-in-loop generator training is intractable for SWE | – | M | A |
| TTSP [2611.07367](https://arxiv.org/abs/2611.07367) | Test-time tasks | Asymmetric self-play | No verifier | 1, T | Target problem | LCB v6 subset: +35 mean@8 with no verifier | – | Fails at near-zero coverage | – | L | A |
| QueST [2510.17715](https://arxiv.org/abs/2510.17715) | Hard coding problems | Difficulty from self-consistency (rejection fine-tuning) | Majority vote for RLVR | Generator T (not online) | Seed concepts | Qwen3-8B-base SFT on 100K beats Qwen3-8B on LCB | – | – | – | L (offline) | A |

**B. Math and general reasoning: challenger–solver with pseudo-labels (R-Zero family)**

| Method | P | Signal | Label | W | Seed | Result | Var | Pitfall | Code / replication | Fit | Read |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R-Zero (in census) [2508.05004](https://arxiv.org/abs/2508.05004) | Questions | 1 − 2·\|p̂ − 0.5\| minus BLEU repetition | Majority of 10; keep 3–7 of 10 | 2, T | None | Base challenger → iteration 1: +3.7 (4B), +1.52 (8B) | Greedy single eval (mean@32 on AIME/AMC) | Label accuracy 79 → 63%; degrades after 1 (0.6B) to 3 (4B) iterations | Eval-script bug acknowledged; see Q5 | M | S + 2 |
| SQLM [2508.03682](https://arxiv.org/abs/2508.03682) | Questions or unit tests from a topic prompt | 1 if not all and not none agree (or pass) | Majority vote; tests for code | 1, T | One topic prompt | Qwen2.5-3B-Ins mult 0.791 → 0.948; lin. eq. 0.440 → 0.600; Codeforces 0.320 → 0.391 | 3 runs ± s.d. | Frozen proposer nearly as good (Q3); needs prompt tuning | – | H | S |
| PasoDoble [2511.11881](https://arxiv.org/abs/2511.11881) | QA pairs from pretraining text | Inverse solver accuracy, if pass rate > 0.2 and diverse | Proposer's own answer, gated | 2, T (online or alternating) | MegaMath corpus plus cold-start SFT | Qwen3-4B-Base +16 avg (4-shot base); 1.7B: 38.27 vs 36.05 with frozen proposer | – | 0.5B −2; saturates after a few hundred steps; no GPQA gain | Project page | M | S |
| MAE [2510.23595](https://arxiv.org/abs/2510.23595) | Questions | Judge quality plus solver difficulty | Same-model LLM judge | 1, T | Small seed set | Qwen2.5-3B-Ins overall 55.33 → 58.51 (AZR 57.72) | – | Judge-based reward hackable | EMNLP 2026 | L | S |
| OpenSIR [2511.00602](https://arxiv.org/abs/2511.00602) | Math problems | Consistency-and-length difficulty plus embedding novelty | Self-consistency | 1, T | One seed ("1+1") | Llama-3.2-3B-Ins +3.99, Llama-3.1-8B-Ins +3.27 math; beats GRPO on 7K labels | 3 seeds | AZR and R-Zero give ≤ +1.59 or negative on these models | – | H | S |
| R-Few [2512.02472](https://arxiv.org/abs/2512.02472) | Questions grounded on human examples | Mid-uncertainty | Majority vote plus human labels | 2, T | 1–5% of WebInstruct | Qwen3-8B-Base +3.0 math over R-Zero | – | Concept drift, diversity collapse without anchors | – | M | S |
| Learning to Pose [2511.09907](https://arxiv.org/abs/2511.09907) | Problem with design CoT | Seed-relative solver answer consistency | Majority vote | Generator T, solver T in rounds | Human multi-part questions | +2.69 / +3.39 over seed-only (1 / 3 rounds), 10 benchmarks | – | – | WalkerWorldPeace/Reasoning-Synthesis | M | A + 2 |
| Socratic-Zero [2509.24726](https://arxiv.org/abs/2509.24726) | Problems refined from solver failures | Teacher crafts from failures | Frozen Qwen3-235B teacher verifies | Teacher F; solver DPO; 32B generator WSFT | 100 seed questions | Qwen3-8B 56.1% avg, +15.4 over static augmentation | – | Teacher model; not data- or teacher-free | Frostlinx/Socratic-Zero | L | S |
| R-Diverse [2602.13103](https://arxiv.org/abs/2602.13103) | Questions | R-Zero plus memory penalty plus code-skill diversity | Majority vote | 2, T | None | Qwen3-4B-Base math 42.58 → 52.59 (+3.52 over R-Zero) | – | "Diversity illusion" | Gengsheng-Li/R-Diverse | M | S |
| Vocabulary dropout [2604.03472](https://arxiv.org/abs/2604.03472) | Questions | R-Zero with random logit masks on proposer | Majority vote | 2, T | None | +4.4 at Qwen3-8B | – | Proposer narrows to a reward-satisfying distribution | – | H (cheap add-on) | S |
| R-Quest [2610.04299](https://arxiv.org/abs/2610.04299) | Questions | Validity (solver can answer INVALID) plus frozen-base novelty | Majority vote | 2, T | GPT-annotated validity data | +17.32 over R-Zero at round 10 | – | Invalid questions grow; filter enriches them | – | M | S |
| DEO [2609.34279](https://arxiv.org/abs/2609.34279) | Questions mutated by frozen LLM | Exponential-tilt Metropolis selection by solver | Majority vote | Proposer F, solver T | None | AVG7 vs R-Zero: 28.30 vs 25.94 (Octo-3B), 47.57 vs 45.93 (4B), 53.60 vs 52.88 (8B), at 52–61% less time | – | – | – | H | S |
| DiagEvo [2609.00768](https://arxiv.org/abs/2609.00768) | Questions aimed at diagnosed error causes | Error-cause memory, double-confidence filter | Majority vote | 2, T | None | Qwen3-8B 72.3% math (+4.5 over R-Zero) | – | Plateau without guidance | – | M | A |
| Multi-solver disagreement [2608.30035](https://arxiv.org/abs/2608.30035) | Questions | Entropy over an ensemble's plurality answers | Majority vote | 2, T | None | Qwen3-4B +1.34 competition math | – | Single-solver uncertainty reward goes to 0 | – | M | A |
| J-Zero [2608.26582](https://arxiv.org/abs/2608.26582) | Tasks | Difficulty; judge trained on known-order pairs | Judge | 1 or 3 roles, T | None | +4.2 verifiable, +8.0 unverifiable; improves 10+ iterations | – | Baselines degrade after 2 iterations | – | L | A |
| ATRI [2609.36535](https://arxiv.org/abs/2609.36535) | Questions | Learnable information gain, early halt | Self | 2, T | None | No number | – | Improve, plateau, then decline | – | M | A |
| CPMöbius [2602.02979](https://arxiv.org/abs/2602.02979) | Instructions | Change in player performance | Self | 2, T | None | Qwen2.5-Math-7B-Ins +4.9 overall, +5.4 OOD (R-Zero +4.2 below) | – | – | thunlp/CPMobius | M | A |
| AERO [2602.03084](https://arxiv.org/abs/2602.03084) | Questions | Entropy-based ZPD | Counterfactual correction | 1, T | None | Qwen3-4B-Base +4.57; 8B +5.10 | – | "Curriculum collapse" | mira-ai-lab/AERO | M | A |
| DARC [2601.13761](https://arxiv.org/abs/2601.13761) | Questions at a requested difficulty | Difficulty-conditioned | Teacher with document access | 2, T (decoupled) | External corpora | +10.9 avg, 9 benchmarks, 3 backbones | – | Non-stationary questioner objective | RUCBM/DARC | L | A |
| WIST [2603.22352](https://arxiv.org/abs/2603.22352) | Questions from web domain tree | Learnability posterior per node | Verifiable | T | Open web | Qwen3-4B-Base +9.8; OctoThinker-8B +9.7 | – | Endogenous self-play drifts | lfy-123/WIST | L | A |
| TTCS [2601.22628](https://arxiv.org/abs/2601.22628) | Variants of test questions | Solver capability | Self-consistency | 2, T | Test questions | No number in abstract | – | Hard test questions give bad pseudo-labels | XMUDeepLIT/TTCS | M | A |
| SynCo [2610.11345](https://arxiv.org/abs/2610.11345) | Tasks | Quality, reliability, teachability | Reasoner rollouts | 2, T | Not seen | Beats synthetic-data baselines; no number | – | – | – | M | A |
| ALIVE [2602.05472](https://arxiv.org/abs/2602.05472) | Problems from raw corpora | Adversarial plus verbal judge | Self | 1, T | Corpora | No number | – | – | – | L | A |
| G-Zero [2605.09959](https://arxiv.org/abs/2605.09959) | Queries plus hints | Hint-δ predictive shift | None (DPO) | 2, T | None | Theory plus experiments; no number | – | Judge-reward hacking avoided by design | – | L | A |

**C. Formal math, theorem proving, and other exact domains**

| Method | P | Signal | Label | W | Seed | Result | Var | Pitfall | Code / replication | Fit | Read |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Minimo [2407.00695](https://arxiv.org/abs/2407.00695) | Conjectures in type theory | Hard but provable | Proof search | 1, T, random init | Axioms only | 3 domains bootstrap | – | Without hindsight, collapses to easy conjectures (secondary) | NeurIPS 2024 | M | A + 2 |
| STP [2502.00212](https://arxiv.org/abs/2502.00212) | Conjectures from a seed theorem | Barely provable plus elegance filter | Lean / Isabelle | 1, T (expert iteration) | LeanWorkbook statements | LeanWorkbook 28.5% vs 13.2% EI; miniF2F 65.0% pass@3200 | – | Artificially complex conjectures (per SGS, theory paper) | kfdong/STP | M | S |
| Theory of STP [2606.01861](https://arxiv.org/abs/2606.01861) | – | Random-walk conjecturer; diversity measure | – | – | – | Exponential growth if theorem graph well connected | – | Names artificially complex conjectures | – | – | A |
| SGS [2604.20209](https://arxiv.org/abs/2604.20209) | Lean subproblems | Guide scores relevance to unsolved targets, plus cleanliness | Lean | 1 (3 roles), T | Unsolved target theorems | DeepSeek-Prover-V2-7B after 200 rounds beats 671B pass@4 | – | Conjecturer hacks reward, collapses to artificially complex problems | – | M | S |
| PSV (in census) [2512.18160](https://arxiv.org/abs/2512.18160) | – | – | – | – | – | Beaten by ANCORA by 15.8 pp | – | – | – | – | – |
| ANCORA [2604.27644](https://arxiv.org/abs/2604.27644) | Verus specifications | Two-level group-relative; UCB curriculum DAG | Verus verifier | 1, T | Dafny2Verus seeds | Pass@1 26.6 → 81.5 (test-time training) | – | Proposer collapse without stabilizers | – | M | A |
| LADDER [2503.00735](https://arxiv.org/abs/2503.00735) | Easier variants of hard integrals | Variant tree | Numerical integration | 1, T | Hard problems | Llama 3.2 3B 1 → 82%; R1-Distill-7B 73% Integration Bee, 90% with test-time RL | – | About 8% of variants unsolvable (secondary) | – | H (closest analogue) | A + 2 |
| OPT-Zero [2609.34205](https://arxiv.org/abs/2609.34205) | Optimization problems with formulation and code | Harder valid problems | External optimization solver | 1, T | None | Matches data-dependent state of the art | – | – | – | M | A |
| SQL-Zero [2609.04697](https://arxiv.org/abs/2609.04697) | SQL pairs | Hard but solvable, template repetition penalty | Database execution | 2 roles from one base, T | Databases only | BIRD dev +6.6 (3B), +7.3 (7B); above matched human-gold control | Exact paired test does not resolve margin | 7B transfer only at iteration 1 | – | H | A |
| EoG [2610.35598](https://arxiv.org/abs/2610.35598) | KG multi-hop questions | Solver score variance | Symbolic FOL execution | 1, T | KG | Beats prompting and agent baselines | – | – | Szy5/EoG | M | A |
| CoEvo [2609.26094](https://arxiv.org/abs/2609.26094) | Causal scenarios | Harder scenarios inside oracle | Rule oracle | 1, T | Oracle | Path correctness 82.1 vs 71.4 | – | Outcome-only rewards exploit shortcuts | – | M | A |
| STRETCH [2609.18642](https://arxiv.org/abs/2609.18642) | Negotiation and OR challenges | Stretch-zone difficulty | Task-specific | 1, T | – | Beats prompting baselines | – | – | – | M | A |
| Self-Play Pretraining [2609.30063](https://arxiv.org/abs/2609.30063) | UTM programs producing bytes | Learner frontier | Cross-entropy | 2, T, random init | None | Zero-shot natural-data loss scales with compute | – | – | – | L | A |
| LongZero [2610.30132](https://arxiv.org/abs/2610.30132) | Multi-hop long-context tasks | Self-written | Structured evidence | 1, T | None | Beats corpus-synthesized RL; no number | – | – | – | L | A |

**D. Seed-list and adjacent methods that do not propose problems in an RL loop, or that rely on a teacher (kept for completeness)**

| Method | What it really does | Result | Scope note | Read |
|---|---|---|---|---|
| SwS [2506.08989](https://arxiv.org/abs/2506.08989) | Problems the policy fails during RL → concepts → new problems; Llama-3.3-70B writes problems, QwQ-32B or Skywork-OR1-Math-7B labels answers | +10.0 (7B), +7.7 (32B) avg over 8 benchmarks | Weakness selection is self-driven; synthesis uses teachers. A self-evolving variant on Qwen2.5-14B-Instruct is in its §4.2 | S |
| Genius [2504.08672](https://arxiv.org/abs/2504.08672) | Self-training on 25K unlabeled queries with foresight re-sampling | >7% avg | Does not propose problems | A |
| SPC [2504.19162](https://arxiv.org/abs/2504.19162) | "Sneaky generator" writes wrong steps, critic detects them | ProcessBench 70.8 → 77.7 | Proposes errors, not tasks; trains a critic | A |
| SPARQ [2506.06499](https://arxiv.org/abs/2506.06499) | One model generates 20M problems from 7.5K seeds, filtered by solve rate and skill diversity | Up to +24% relative (SFT) | Offline, no loop | A |
| ExIt [2509.04575](https://arxiv.org/abs/2509.04575) | Partial self-improvement histories become new task instances | Policies self-improve past training depth | Autocurriculum over self-iteration starts | A |
| Agentic Proposing [2602.03279](https://arxiv.org/abs/2602.03279) | RL-trained 4B proposer composes skills | 30B solver 91.6% AIME25 from 11K trajectories | Offline proposer | A |
| Mid-training on self-generated data [2605.08472](https://arxiv.org/abs/2605.08472) | Self-generated multi-approach solutions before RL | Consistent gains | Solutions, not problems | A |
| Self-Challenging [2506.01716](https://arxiv.org/abs/2506.01716) | Code-as-Task tool-use tasks | Over 2x on M3ToolEval and TauBench, Llama-3.1-8B-Ins | Agentic; out of scope | A |
| LSP (in census) [2509.07414](https://arxiv.org/abs/2509.07414) | Challenger and solver, reward model scored, AlpacaEval | Recovers most of RL's gain | Alignment-style; out of scope | S |

**E. Search agents and multimodal: borderline, listed only for pitfall data**
- Search: SSP [2510.18821](https://arxiv.org/abs/2510.18821), Dr. Zero [2601.07055](https://arxiv.org/abs/2601.07055), π-Play [2604.14054](https://arxiv.org/abs/2604.14054), SearchMaster [2608.01822](https://arxiv.org/abs/2608.01822), Dr. Free [2609.33565](https://arxiv.org/abs/2609.33565), False Frontiers / CrossFit [2609.39102](https://arxiv.org/abs/2609.39102), AceSearcher [2509.24193](https://arxiv.org/abs/2509.24193). All read at abstract depth.
- Vision-language: VisPlay [2511.15661](https://arxiv.org/abs/2511.15661), V-Zero [2601.10094](https://arxiv.org/abs/2601.10094) (+1.7 visual math, +2.6 vision-centric on Qwen2.5-VL-7B), MM-Zero [2603.09206](https://arxiv.org/abs/2603.09206), Active-Zero [2602.11241](https://arxiv.org/abs/2602.11241) (+5.7% reasoning), SPARK [2605.05546](https://arxiv.org/abs/2605.05546). All read at abstract depth.

**F. Fill-ins for methods already in the census (one line each)**
- AZR: one identity-function seed triple ([AZR](https://arxiv.org/abs/2505.03335)). On Llama3.1-8B, AZR 19.2 is below SimpleRL on human data at 20.5 ([AZR](https://arxiv.org/abs/2505.03335)). The author says gains "appear to saturate after ~400 steps", runs stopped at 500 because programs grew slow, and a diversity reward (App. D.4) gave no large gain ([issue #1](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner/issues/1)). Replication status is in Q5.
- R-Zero: separate challenger and solver models, chosen to avoid reward hacking and inspired by GANs ([issue #4](https://github.com/Chengsong-Huang/R-Zero/issues/4)). 8,000 candidate questions per iteration, m = 10 solver samples, and 5 challenger plus 15 solver steps per iteration ([R-Zero](https://arxiv.org/abs/2508.05004); [issue #15](https://github.com/Chengsong-Huang/R-Zero/issues/15)). Ablations on Qwen3-4B-Base: full 49.07 math / 31.15 general; without repetition penalty 45.76 / 28.73; without filtering 47.35 / 26.69 ([R-Zero](https://arxiv.org/abs/2508.05004)).
- SeRL: without the dual-end difficulty filter, Llama-3.2-3B-Instruct hacks the majority vote by boxing "0" after deriving the right answer ([SeRL](https://arxiv.org/abs/2505.20347)).
- LSP: Llama-3.2-3B-Instruct with a Skywork reward model, evaluated on AlpacaEval, so it is alignment-style and out of scope here ([LSP](https://arxiv.org/abs/2509.07414)).
- SPICE: code release and abstract confirm one model in two roles mining a corpus ([SPICE](https://arxiv.org/abs/2510.24684)). DiagEvo reports +3.5 overall over SPICE on Qwen3-8B ([DiagEvo](https://arxiv.org/abs/2609.00768)).
- Agent0: repository has 1,287 stars. A reproduction-questions issue exists for the Agent0-VL extension ([issue #38](https://github.com/aiming-lab/Agent0/issues/38)).
- Understanding self-play: run only on Qwen2.5-Coder 3B and 7B because of compute (search summary of [2510.27072](https://arxiv.org/abs/2510.27072)).
- Allen and Stäblein (CS224R): a second Countdown course report and a third conjecturer report are summarized in Q3 and Q6.

### Inferences
- The field split in 2026 into two camps. One fixes R-Zero's degradation with diversity or validity terms (R-Diverse, vocabulary dropout, R-Quest, DiagEvo). The other removes or freezes the trained proposer (DEO, PROPEL, CompassPlay's reference set). For a reader on Countdown, the second camp is cheaper and its evidence is about as strong.
- Many "zero data" methods carry hidden supervision: a 235B teacher (Socratic-Zero), a 70B generator (SwS), GPT-annotated validity data (R-Quest), corpora (PasoDoble, SPICE, DARC, WIST), or some ground-truth tests (CURE). Compare methods by what they actually use, not by their names.

### Gaps
- The arXiv API rate limit cut my query set in half. Recall is lower for code and test co-evolution and for formal-math conjecturing than for the R-Zero family.
- I did not read ICLR 2026 or NeurIPS 2026 OpenReview reviews. No reviewer critiques are included.
- Abstract-tier rows lack seeds and pitfalls because abstracts rarely state them. A "–" means I did not see a value, not that the paper lacks one.

## Key Question 1: What is proposed, how the proposer is rewarded, and how correctness is set without labels

### Takeaway
Nearly all methods use a learnability-shaped proposer reward: maximal near 50% solve rate and zero at 0% or 100%. They add a diversity term and differ mainly in the source of the answer key. An executor or formal checker is the only key that stays reliable as tasks get harder. Majority-vote keys degrade measurably within a few iterations.

### Cited Findings
**Proposer reward shapes**
- AZR: r = 1 − p̄ when 0 < p̄ < 1, else 0. The released code assigns −0.5 instead of 0 at both boundaries ([issue #37](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner/issues/37)), so the trained reward actively penalizes trivial and impossible tasks.
- R-Zero: 1 − 2|p̂ − 0.5|, minus a BLEU-cluster repetition penalty, with m = 10 solver samples ([R-Zero](https://arxiv.org/abs/2508.05004)).
- SQLM: binary, 1 unless all N answers agree (too easy) or none do (too hard). For code, 1 if some but not all tests pass ([SQLM](https://arxiv.org/abs/2508.03682)).
- PasoDoble: rises as solver accuracy falls, but is clipped to 0 when the pass rate is at or below τ_low = 0.2, to block invalid questions with wrong keys. Adds a diversity reward with weight 0.2 ([PasoDoble](https://arxiv.org/abs/2511.11881)).
- MAE: an LLM-judge quality score plus a difficulty reward that rises when the judged solver fails ([MAE](https://arxiv.org/abs/2510.23595)).
- OpenSIR: difficulty from answer consistency and solution length, plus embedding-distance novelty against the problem pool ([OpenSIR](https://arxiv.org/abs/2511.00602)).
- Alternatives to solve-rate rewards:
  - Gradient alignment with reference tasks, a first-order learning-progress proxy ([CompassPlay](https://arxiv.org/abs/2609.32228)).
  - Ensemble disagreement entropy ([Multi-solver](https://arxiv.org/abs/2608.30035)).
  - Change in player performance ([CPMöbius](https://arxiv.org/abs/2602.02979)).
  - Hint-induced predictive shift ([G-Zero](https://arxiv.org/abs/2605.09959)).
  - Teacher-forced evidence-necessity likelihood, which cut proposer training time by over 7x ([Dr. Free](https://arxiv.org/abs/2609.33565)).
  - A probe predicting solve rate from activations ([PROPEL](https://arxiv.org/abs/2606.18284)).
  - Relevance to unsolved targets, scored by a Guide role ([SGS](https://arxiv.org/abs/2604.20209)).
- "Barely provable" selection plus elegance filters for conjectures ([STP](https://arxiv.org/abs/2502.00212)). "Hard but provable" ([Minimo](https://arxiv.org/abs/2407.00695)).

**Correctness without labels**
- Execution: AZR triples ([AZR](https://arxiv.org/abs/2505.03335)), SQL execution ([SQL-Zero](https://arxiv.org/abs/2609.04697)), optimization solvers ([OPT-Zero](https://arxiv.org/abs/2609.34205)), Lean or Verus ([STP](https://arxiv.org/abs/2502.00212), [ANCORA](https://arxiv.org/abs/2604.27644)), numerical integration ([LADDER](https://arxiv.org/abs/2503.00735)), KG logic queries ([EoG](https://arxiv.org/abs/2610.35598)).
- Majority vote over solver samples: R-Zero, SQLM, R-Diverse, TTCS, DEO. Majority vote with a gate: R-Zero keeps questions where 3 to 7 of 10 answers match the pseudo-label ([R-Zero](https://arxiv.org/abs/2508.05004)).
- The proposer's own answer key, admitted only if the solver's pass rate exceeds 0.2. After filtering, keys checked by GPT-5 Mini matched 72.98% to 90.17% of the time, depending on pass rate ([PasoDoble](https://arxiv.org/abs/2511.11881)).
- Same-model judge ([MAE](https://arxiv.org/abs/2510.23595)). A frozen 235B teacher ([Socratic-Zero](https://arxiv.org/abs/2509.24726)). A document-augmented teacher distilling to a document-free student ([DARC](https://arxiv.org/abs/2601.13761)).
- Execution is not automatically ground truth. When the generator executes its own implementation, the key encodes the generator's misreading of the specification. Training on it never raised the truth rate above 0.03. A key from a model without the planted error raised it to 0.23–0.58 ([False belief](https://arxiv.org/abs/2611.06965)).

### Inferences
- Countdown is the clean case: correctness is exact arithmetic, and a target's solvability can be checked by exhaustive search. So the key-quality failures documented for majority vote (Q4) do not need to arise. AZR, SQL-Zero, and LADDER are the closest structural analogues.
- AZR's −0.5 boundary reward is a design choice not in the paper. Anyone reimplementing from the paper equations gets a different proposer gradient on trivial tasks.

### Gaps
- No paper compares learnability, gradient-alignment, disagreement, and learning-progress rewards on one task with matched compute. CompassPlay compares only against AZR's reward.

## Key Question 2: Shared or separate weights, frozen or trained proposer, and seed data

### Takeaway
Shared weights with role prompts (AZR, SQLM, SPICE, OpenSIR, SSR) and separate models (R-Zero, PasoDoble, the R-Zero follow-ups) both work. The one direct comparison favors separate models by about 3 points. Seed data ranges from a single trivial example to small human anchor sets, and grounding in corpora or anchors consistently helps.

### Cited Findings
**Shared vs separate**
- PasoDoble on Qwen3-1.7B, online: dual-play beat single-model self-play by an average of 3% across benchmarks ([PasoDoble](https://arxiv.org/abs/2511.11881)).
- R-Zero chose separate models to avoid reward hacking, and never tried one model ([issue #4](https://github.com/Chengsong-Huang/R-Zero/issues/4)).
- Code-A1 argues that one model writing code and tests colludes, producing trivial tests, so it separates the two roles ([Code-A1](https://arxiv.org/abs/2603.15611)).
- Survive or Collapse uses one model with two templates, "following common practice in AZR-style frameworks" ([Survive or Collapse](https://arxiv.org/abs/2605.22217)).

**Frozen vs trained proposer (ablations)**
- SQLM, proposer update frequency on Qwen2.5-3B-Instruct, 3 runs:
  - Never updated: 0.934 multiplication, 0.563 linear equations, 0.343 Codeforces.
  - Every 5 steps: 0.948, 0.600, 0.391.
  - Every step: 0.937, 0.556, 0.375.
  - Every 10 steps: 0.951, 0.546, 0.324.
  - Source: [SQLM](https://arxiv.org/abs/2508.03682).
- PasoDoble, Qwen3-1.7B average: 38.27 trained vs 36.05 frozen, with a "consistent performance drop" across models when frozen ([PasoDoble](https://arxiv.org/abs/2511.11881)).
- R-Zero: moving from an untrained base challenger to iteration 1 gave +3.7 at 4B and +1.52 at 8B. That comparison mixes in one extra round of solver training ([R-Zero](https://arxiv.org/abs/2508.05004)).
- DEO, with no challenger training (frozen generator plus solver-scored Metropolis selection), matched or beat R-Zero at iteration 3: 28.30 vs 25.94 (OctoThinker-3B), 47.57 vs 45.93 (Qwen3-4B), 53.60 vs 52.88 (Qwen3-8B). Wall-clock was 12.6, 14.6, and 20.6 h against R-Zero's 29.4, 30.5, and 52.1 h ([DEO](https://arxiv.org/abs/2609.34279)).
- DEO with a Claude Haiku 4.5 generator improved further ([DEO](https://arxiv.org/abs/2609.34279)).
- Injection-only and repair-only variants were both significantly worse than full self-play (secondary summary of [SSR](https://arxiv.org/abs/2512.18552)). Repair-only means training only on previously proposed bugs ([SSR](https://arxiv.org/abs/2512.18552)).
- Countdown course report (Qwen2.5-0.5B lineage, 50-problem test, 100 steps): a non-trained UCB mutation proposer was best. It matched RLOO pass@1 at 46% and raised pass@16 from 74% to 78%. Variants with a trained factorized REINFORCE proposer and a learned p_solve gate reached only 70–72% pass@16, below RLOO ([Shen, Fang, Jin](https://cs224r.stanford.edu/projects/pdfs/Jiaming%20Shen%20Jiaxin%20Fang%20Jenny%20Jin%20submission_416281900/CS224R_final_report.pdf)).

**Seed data**
- AZR: one identity-function triple ([AZR](https://arxiv.org/abs/2505.03335)).
- OpenSIR: one trivial seed, "What is 1+1?". Three different seeds converge to overlapping problem distributions ([OpenSIR](https://arxiv.org/abs/2511.00602)).
- SQLM: one topic prompt ([SQLM](https://arxiv.org/abs/2508.03682)).
- Socratic-Zero: 100 seed questions plus a 235B teacher ([Socratic-Zero](https://arxiv.org/abs/2509.24726)).
- R-Few: 1–5% of WebInstruct as in-context anchors. With k = 0 anchors it reduces to R-Zero ([R-Few](https://arxiv.org/abs/2512.02472)).
- PasoDoble: the MegaMath-Pro-Max corpus plus a cold-start SFT stage. 40–50% of its questions are copied directly from the corpus, and only 4–10% come from the model's internal knowledge alone ([PasoDoble](https://arxiv.org/abs/2511.11881)).
- Anchored Self-Play: a small reference bug set ([ASP](https://arxiv.org/abs/2607.03523)). CompassPlay: a small external reference set for code ([CompassPlay](https://arxiv.org/abs/2609.32228)). ZeroCoder: 10 labels for its Bayesian selector ([ZeroCoder](https://arxiv.org/abs/2604.07864)).
- PasoDoble's corpus grounding hurt at 0.5B and 0.6B but helped from 1.5B up ([PasoDoble](https://arxiv.org/abs/2511.11881)).

### Inferences
- The trained-proposer margin in the three cleanest ablations (SQLM, PasoDoble, DEO) is 0 to 4 points, and DEO's frozen variant used less than half the compute. I read this as weak evidence that the trained proposer is not the main source of gains at small scale. This is my synthesis, not a claim any single paper makes.
- For the reader's 100k-goal Countdown pool, a frozen or procedural proposer with solver-scored selection is the obvious first baseline. A separate RL-trained proposer is a second-stage experiment.

### Gaps
- No ablation holds total FLOPs equal between a trained-proposer arm and a frozen-proposer arm that gets the saved compute as extra solver steps. DEO's comparison is wall-clock and at iteration 3 only.

## Key Question 3: Headline results, and whether self-play beats a frozen proposer or human data at equal compute

### Takeaway
Typical gains over the base model are +3 to +16 points on math averages, mostly on Qwen3-Base or Qwen2.5 models. Claims of beating human-data RL exist (OpenSIR, SSR, SQL-Zero, R-Few) but are rarely compute-matched or multi-seed. Independent re-runs of AZR and R-Zero on non-Qwen or post-trained models show small or negative gains.

### Cited Findings
**Against human data**
- OpenSIR from one seed beat GRPO trained on more than 7K labeled examples:
  - Llama-3.2-3B-Instruct: +3.99 vs GRPO_gsm8k +2.69 and GRPO_math +1.89.
  - Llama-3.1-8B-Instruct: +3.27 vs +1.91 and +1.40.
  - Source: [OpenSIR](https://arxiv.org/abs/2511.00602).
- SSR beat a human-data baseline with the same hyperparameters and environment images over the whole training trajectory ([SSR](https://arxiv.org/abs/2512.18552)).
- SQL-Zero scored above a matched human-gold control, but "an exact paired test does not resolve that margin" ([SQL-Zero](https://arxiv.org/abs/2609.04697)).
- R-Few matches General-Reasoner, which uses 20x more human data ([R-Few](https://arxiv.org/abs/2512.02472)).
- MAE beat SFT on its own seed set: ID 65.07 vs 63.28, OOD 43.18 vs 37.41. SFT itself fell below base, 53.87 vs 55.33 ([MAE](https://arxiv.org/abs/2510.23595)).
- AZR on Llama3.1-8B: 19.2, below SimpleRL on human data at 20.5 ([AZR](https://arxiv.org/abs/2505.03335)).
- R-Zero followed by SFT on math12k beat SFT alone by +2.35 at 4B ([R-Zero](https://arxiv.org/abs/2508.05004)).

**Other headline results not covered above**
- LADDER: Llama 3.2 3B from 1% to 82% on undergraduate integrals ([LADDER](https://arxiv.org/abs/2503.00735)).
- STP: proves 28.5% of LeanWorkbook vs 13.2% for expert iteration, using 51.3B generated tokens ([STP](https://arxiv.org/abs/2502.00212)).
- SGS: a 7B prover after 200 rounds exceeds DeepSeek-Prover-V2-671B pass@4 ([SGS](https://arxiv.org/abs/2604.20209)).
- ANCORA: Dafny2Verus pass@1 from 26.6% to 81.5% ([ANCORA](https://arxiv.org/abs/2604.27644)).
- PasoDoble: +11.42 and +12.75 (Qwen3-1.7B-Base, online and offline) and +15.96 / +15.10 (Qwen3-4B-Base) over 4-shot base scores ([PasoDoble](https://arxiv.org/abs/2511.11881)). The authors note the 0-shot base is "much lower", so part of the gain is format, learned in cold-start SFT ([PasoDoble](https://arxiv.org/abs/2511.11881)).
- Socratic-Zero: 56.1% average on 7 math benchmarks (Qwen3-8B), using 8×H20 for training plus 16×MI308X for teacher inference ([Socratic-Zero](https://arxiv.org/abs/2509.24726)).

**Independent re-runs of AZR and R-Zero by other groups**
- On Llama instruction models, AZR and R-Zero gave at most +1.59 (3B) and +0.89 (8B) average math. On reasoning models (DeepSeek-R1-Distill-Llama-8B, Qwen3-8B), self-play baselines deteriorated in three of four cases ([OpenSIR](https://arxiv.org/abs/2511.00602)).
- MAE re-ran AZR on Qwen2.5-3B-Instruct: overall 57.72 vs base 55.33 ([MAE](https://arxiv.org/abs/2510.23595)).
- R-Zero's gain on OctoThinker-3B, a Llama-lineage model, was smaller: 26.64 to about 29.3 (secondary summary of [R-Zero](https://arxiv.org/abs/2508.05004)).

**Countdown-specific evidence (course reports, not peer-reviewed)**
- UCB mutation proposer: pass@1 46% (same as RLOO), pass@16 78% vs 74%. Single test set of 50 problems × 16 samples. I saw no seed count ([Shen, Fang, Jin](https://cs224r.stanford.edu/projects/pdfs/Jiaming%20Shen%20Jiaxin%20Fang%20Jenny%20Jin%20submission_416281900/CS224R_final_report.pdf)).
- Conjecturer pool on Qwen2.5-0.5B-Instruct with an SFT prover, 100 rounds:
  - Valid-conjecture rate rose from about 0.30 to about 0.55.
  - Prover pass rate on self-generated problems rose from about 0.15 to about 0.50, a non-held-out metric.
  - The conjecturer reward "effectively rewards valid JSON format rather than … the difficulty frontier".
  - Source: [Dandeboyina](https://cs224r.stanford.edu/projects/pdfs/Deepika%20Dandeboyina%20submission_416242735/Final_project_report.pdf).
- The census already holds Allen and Stäblein's failed conjecturer–prover run on Countdown.

### Inferences
- "Beats human data" claims mostly compare against small labeled sets (7K GSM8K or MATH examples, seed-set SFT) or against SFT that itself hurts. None I read matches GPU-hours between self-play and RL on a large human pool.
- On Countdown, the only two proposer-trained runs I know of (Allen and Stäblein; Shen et al.'s trained variants) did not beat plain RL. The only gain came from a non-trained mutation proposer, and only at pass@16.

### Gaps
- No multi-seed, compute-matched comparison of self-play against a fixed human dataset exists in this set.
- I could not verify per-benchmark seeds for most headline numbers.

## Key Question 4: Reported pitfalls

### Takeaway
The documented failure sequence is consistent across groups. Gains peak within 1 to 3 iterations, or a few hundred steps. Then the proposer's questions become invalid, repetitive, or artificially complex, and the majority-vote keys rot. A strict admission gate on what enters the training pool is the one lever shown to prevent collapse under every reward tested.

### Cited Findings
**Peak then degrade**
- R-Zero: Qwen3-0.6B peaks at iteration 1 (step 15). The 4B model rises for three iterations, then drops sharply at step 60. "The larger the model, the later the onset" ([R-Zero](https://arxiv.org/abs/2508.05004)).
- R-Diverse: R-Zero "typically plateaus or degrades after three iterations" ([R-Diverse](https://arxiv.org/abs/2602.13103)). J-Zero: baselines degrade after 2 iterations ([J-Zero](https://arxiv.org/abs/2608.26582)).
- PasoDoble: training "still saturates after a few hundred update steps". 0.5B models lose about 1.5% ([PasoDoble](https://arxiv.org/abs/2511.11881)).
- AZR: gains appear to saturate around 400 steps. The 3B model plateaus while 7B and 14B keep improving ([issue #1](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner/issues/1); [AZR](https://arxiv.org/abs/2505.03335)).
- ATRI names the pattern "self-evolution degeneration: performance improves, plateaus, then declines" ([ATRI](https://arxiv.org/abs/2609.36535)).

**Pseudo-label noise and invalid questions**
- R-Zero's own audit: pseudo-label accuracy fell from 79.0% to 63.0% by iteration 3 ([R-Zero](https://arxiv.org/abs/2508.05004)). A third party measured 30–40% on reproduction ([issue #20](https://github.com/Chengsong-Huang/R-Zero/issues/20)).
- Valid-question rate across R-Zero rounds fell from 76.5% to 39.5%. Among questions passing R-Zero's 0.3–0.8 consistency filter it was 27.64% in round 5, so the filter enriches invalid questions ([R-Quest](https://arxiv.org/abs/2610.04299)).
- Repairing 507 invalid questions in a 1,273-question set raised the final 7-benchmark average from 46.54 to 49.91 ([R-Quest](https://arxiv.org/abs/2610.04299)).
- "Consensus trap": maximizing self-consistency collapses diversity and confidently reinforces systematic errors ([CoVerRL](https://arxiv.org/abs/2603.17775)).
- In search self-play, "co-cheating" between proposer and solver produced false-agreement mass of 6.1% (4B) and 8.8% (9B). Cross-fitting cut it to 3.0% and 3.7% ([False Frontiers](https://arxiv.org/abs/2609.39102)).

**Proposer collapse and reward hacking**
- Without the gate, every reward variant collapses. Self-consistency solvers reach an attractor where the intrinsic-grounded gap saturates at about 1.0 within about 200 steps. A grounded proposer paired with a self-consistency solver collapses faster ([Survive or Collapse](https://arxiv.org/abs/2605.22217)).
- The conjecturer "learns to hack its reward, collapsing to artificially complex problems" ([SGS](https://arxiv.org/abs/2604.20209)). The same issue motivates the STP theory paper ([2606.01861](https://arxiv.org/abs/2606.01861)).
- Without R-Zero's repetition penalty, the challenger generated very similar questions, which the author attributes to reward hacking ([issue #8](https://github.com/Chengsong-Huang/R-Zero/issues/8)).
- The proposer "converges to a narrow distribution of problems that satisfy the reward function" ([Vocabulary dropout](https://arxiv.org/abs/2604.03472)).
- BLEU clustering splits the largest repeated question type into 22 clusters, weakening the penalty ([R-Quest](https://arxiv.org/abs/2610.04299)). "Diversity illusion": diversity is enforced within a batch, so the proposer cycles across iterations ([R-Diverse](https://arxiv.org/abs/2602.13103)).
- Self-play drifts toward "difficult but unrealistic bugs", improving on synthetic bugs but degrading on human ones ([ASP](https://arxiv.org/abs/2607.03523)).
- Single-solver uncertainty rewards go to zero as the solver grows confident, starving the challenger ([Multi-solver](https://arxiv.org/abs/2608.30035)).
- A strict pass band can block correction: a band of 1–7 of 8 admits almost no corrective task while a false belief is held ([False belief](https://arxiv.org/abs/2611.06965)).
- Countdown course report: hard admission bands (p̂ in [0.2, 0.6]) shrank the candidate pool and discarded frontier tasks when the predictor was imperfect ([Shen, Fang, Jin](https://cs224r.stanford.edu/projects/pdfs/Jiaming%20Shen%20Jiaxin%20Fang%20Jenny%20Jin%20submission_416281900/CS224R_final_report.pdf)).

**Dependence on Qwen base models**
- PasoDoble, SQLM's main runs, R-Zero, R-Diverse, vocabulary dropout, and AERO all use Qwen. Exceptions: SQLM's Llama Codeforces runs (0.211 → 0.243 at 3B, 0.231 → 0.382 at 8B) ([SQLM](https://arxiv.org/abs/2508.03682)), OpenSIR on Llama, and OctoThinker rows in R-Zero, DEO, R-Quest, and WIST.
- Random rewards raise Qwen2.5-Math-7B on MATH-500 by 21.4 points vs 29.1 for ground truth, but often fail on Llama3 and OLMo2 (secondary summary of [Spurious Rewards](https://arxiv.org/abs/2506.10947)). This is why PasoDoble ran a random-reward control. Fully random rewards drove its solver to near zero ([PasoDoble](https://arxiv.org/abs/2511.11881)).
- PasoDoble had to evaluate its base models 4-shot because 0-shot scores were far below the Qwen report ([PasoDoble](https://arxiv.org/abs/2511.11881)). R-Zero's base GSM8K of 87.79 equals the Qwen3 report's 4-shot number, and a user asked whether it was re-measured ([issue #30](https://github.com/Chengsong-Huang/R-Zero/issues/30)).

**Mitigations with numbers**
- Strict gating ([Survive or Collapse](https://arxiv.org/abs/2605.22217)).
- Validity plus novelty: +17.32 over R-Zero at round 10 ([R-Quest](https://arxiv.org/abs/2610.04299)).
- Memory and skill-aware diversity ([R-Diverse](https://arxiv.org/abs/2602.13103)). Vocabulary dropout, +4.4 at 8B ([VD](https://arxiv.org/abs/2604.03472)).
- Human anchors ([R-Few](https://arxiv.org/abs/2512.02472)). Reference anchoring, +7.0 pp ([ASP](https://arxiv.org/abs/2607.03523)).
- Guide role ([SGS](https://arxiv.org/abs/2604.20209)). Information-gain halting ([ATRI](https://arxiv.org/abs/2609.36535)).

### Inferences
- The R-Quest result (consistency filtering enriches invalid questions) and the Survive or Collapse result (the gate is the binding constraint) point the same way. The reader should invest in an exact solvability gate, which Countdown allows, before any proposer reward engineering.
- Small models degrade first: R-Zero at 0.6B peaks after one iteration, and PasoDoble is negative at 0.5B. The reader's Qwen3-0.6B runs are in the riskiest regime for trained-proposer self-play.

### Gaps
- No paper measures proposer collapse on pure Countdown with an exact gate. Countdown's procedural task space may make collapse less likely, but I found no test.

## Key Question 5: Replication status

### Takeaway
Code is released for most 2025–2026 methods. But only AZR and R-Zero have visible third-party reproduction attempts. Both show gaps from paper numbers that trace partly to evaluation scripts and checkpoint selection. I found no peer-reviewed failed replication, only critiques embedded in follow-up papers.

### Cited Findings
**AZR**
- A user training Qwen2.5-Coder-3B with the official code got smaller gains than reported. The released HF checkpoint does reproduce 26.5 on math with the AZR template ([issue #27](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner/issues/27)).
- The authors said they used a step-100 checkpoint for the 3B model because "smaller models may tend to overfit on the coding task". After suggested hyperparameter changes the user's run "still is worse than hf checkpoints" ([issue #27](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner/issues/27)).
- An open issue reports that the code's proposer reward differs from the paper's Eq. 4 ([issue #37](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner/issues/37)).
- An ARENA capstone reimplemented AZR on a 3B model with a narrowed task (prime inversion congruences). Held-out accuracy rose about 10 points over 200 epochs, and proposer reward stayed negative until about step 180. No comparison to paper numbers ([LessWrong](https://www.lesswrong.com/posts/HcKpxEHX5b4JcRbPz/reproducing-absolute-zero)).
- Repository: 1,926 stars, 299 forks, last push 24 Aug 2025 (GitHub API, queried today).

**R-Zero**
- The GPT re-check evaluation script swaps the model response and the ground truth. The author replied that "there were some issues with the evaluation back then", and another user found that trends hold but exact numbers are hard to reproduce ([issue #31](https://github.com/Chengsong-Huang/R-Zero/issues/31)).
- Without the GPT-4o re-check, reproduced base scores are much lower than the paper's, e.g. MATH 58.0 vs 68 and Minerva 19.49 vs 38.24 ([issue #19](https://github.com/Chengsong-Huang/R-Zero/issues/19)).
- Released scripts used global batch 16, while the paper says 128. The author called this a likely wrong script ([issue #15](https://github.com/Chengsong-Huang/R-Zero/issues/15)).
- Evaluation is greedy for most sets and mean@32 for AIME and AMC, with no multi-seed training runs ([issue #9](https://github.com/Chengsong-Huang/R-Zero/issues/9)).
- The paper is at ICLR 2026 per its poster listing ([search result](https://iclr.cc/virtual/2026/poster/10011147)).

**Others**
- CURE repository: 169 stars. STP: 123 stars, last push March 2025. Agent0: 1,287 stars, with an open reproduction-questions issue for Agent0-VL ([issue #38](https://github.com/aiming-lab/Agent0/issues/38)).
- I found no reproduction reports for SQLM, PasoDoble, MAE, or OpenSIR.
- Critiques embedded in later papers:
  - Self-play bounded by the base model, with entropy collapse ([2510.27072](https://arxiv.org/abs/2510.27072), in census).
  - AZR and R-Zero near zero on Llama and post-trained models ([OpenSIR](https://arxiv.org/abs/2511.00602)).
  - R-Zero's invalid-question growth ([R-Quest](https://arxiv.org/abs/2610.04299)).
  - R-Zero matched by a frozen generator at half the time ([DEO](https://arxiv.org/abs/2609.34279)).
  - Collapse is a data-gate problem, not a reward problem ([Survive or Collapse](https://arxiv.org/abs/2605.22217)).
  - Self-executed keys preserve false beliefs ([False belief](https://arxiv.org/abs/2611.06965)).

### Inferences
- Treat R-Zero's absolute numbers as unreliable and its trends as plausible. Its benchmark gains partly reflect an LLM-rechecked evaluation that base models also benefit from.
- The most useful replications are the indirect ones (OpenSIR's, MAE's, and DEO's re-runs of AZR and R-Zero), and they show smaller gains than the originals.

### Gaps
- I did not search X/Twitter threads or OpenReview discussions. Failed replications posted only there would be missed.

## Key Question 6: Cost and fit for GRPO or PPO on Tunix with vLLM on Countdown

### Takeaway
The cheapest high-value design for the reader is AZR- or SQLM-style single-weight role prompting with an exact solvability gate. Even cheaper is DEO- or UCB-style frozen proposal with solver-scored selection. Two-model R-Zero-style loops double memory and rollout engines and degrade fastest at the reader's small model sizes.

### Cited Findings
**Cost drivers stated in papers**
- R-Zero scores each question with 10 solver samples from 8,000 candidates per iteration ([R-Zero](https://arxiv.org/abs/2508.05004)). PasoDoble uses 6 proposer and 6 solver generations per question ([PasoDoble](https://arxiv.org/abs/2511.11881)).
- Measuring difficulty "demands repeated solver rollouts for every candidate" ([Dr. Free](https://arxiv.org/abs/2609.33565)). Solver-in-the-loop generator training is intractable when rollouts are slow ([PROPEL](https://arxiv.org/abs/2606.18284)).
- DEO cut wall-clock by 52–61% by not training the challenger ([DEO](https://arxiv.org/abs/2609.34279)).
- AZR training slowed as proposed programs got harder to execute. The authors also suspect a memory leak ([issue #1](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner/issues/1)). Paper-scale AZR used 4 A800s for about 60 h at 7B, per the reproducer ([LessWrong](https://www.lesswrong.com/posts/HcKpxEHX5b4JcRbPz/reproducing-absolute-zero)).
- AZR and MAE use Task-Relative REINFORCE++, with separate baselines per role ([MAE](https://arxiv.org/abs/2510.23595)). This is the published way to mix proposer and solver samples in one policy update.
- SQLM's best proposer update interval was every 5 solver steps ([SQLM](https://arxiv.org/abs/2508.03682)). PasoDoble's offline mode alternates proposer and solver blocks for stability ([PasoDoble](https://arxiv.org/abs/2511.11881)).

**Per-method fit (my judgment, using the Fit column)**
- **H**:
  - AZR-style executor gating maps directly onto Countdown: the proposer emits numbers and a target, and an exhaustive solver checks reachability.
  - SQLM's binary not-all-not-none reward is a one-line reward on Countdown, with exact answers instead of majority vote.
  - OpenSIR's novelty reward needs an embedding model; on Countdown, canonical-pattern hashing would replace it.
  - DEO and UCB-mutation need no proposer RL.
  - Vocabulary dropout is a sampling-time mask.
  - LADDER's variant tree matches the "easier variants of a hard target" structure.
  - SQL-Zero is the closest exact-execution two-role recipe.
- **M**: two-model loops (R-Zero family, PasoDoble, CPMöbius) need a second policy. On Tunix that means either two models in memory or LoRA role adapters, and a vLLM engine per policy or weight swaps.
- **L**: methods needing LLM judges (MAE, J-Zero), large teachers (Socratic-Zero, SwS, DARC), corpora (WIST, SPICE), or agentic environments (SSR).

### Inferences
- **Single-policy role mixing.** Tunix GRPO with one policy can host proposer and solver prompts in the same batch, if advantages are normalized per role as in TRR++. The proposer then needs a group of proposals per prompt for GRPO, or a learned baseline under PPO. My expectation: PPO's critic sees the proposer prompt as a near-constant state, so a per-role baseline or GRPO grouping is safer. Untested in any paper I found.
- **Rollout cost.** Proposer reward costs m solver rollouts per proposal. On Countdown at 0.6B to 4B with short answers and vLLM, m = 8 over a few thousand proposals per refresh is small next to the reader's 512 prompts × group size per step. The exhaustive-solver gate is effectively free.
- **Thinking mode.** One R-Zero user found that thinking mode filled max_tokens and made more than half of proposals unparseable ([issue #27, R-Zero](https://github.com/Chengsong-Huang/R-Zero/issues/27)). This matters for the reader's COUNTDOWN_THINKING runs on hybrid models: give the proposer non-thinking prompts or a larger token cap.
- **Order of experiments.** (1) Frozen or procedural proposer with an exact gate and solver-scored selection, as in DEO or UCB mutation. (2) Add SQLM's binary reward to train a role-prompted proposer in the same policy. (3) Only then try separate models. Run at least four seeds throughout, given the bimodality the census reports on Countdown.

### Gaps
- No published Tunix or JAX implementation of proposer–solver self-play exists that I found. All open implementations here are on verl or EasyR1 (AZR, R-Zero, SQLM, R-Diverse), or on CWM-RL for SSR.
- No paper reports self-play on PPO. All methods here use GRPO, REINFORCE++, RLOO, DPO, or expert iteration.
