# Deep reading notes, batch b16

Verification and audit papers, then the agentic-task synthesis line. Sixteen of the seventeen texts were read in full. LongCat-Flash-Thinking (2509.18883) had no text in the directory and is marked UNREAD.

### ReverseMath: Answer Inversion for Scalable and Verifiable Mathematical Problem Generation (2605.27709, May 2026, LMU Munich/MCML and Saarland)
Weight: minor

The method masks one number in a solved problem, states the old answer as a given, and has Gemini-3-Flash rewrite the text so the masked number becomes the target. A second LLM pass must return that number (checked with Math-Verify) and report no leak or ambiguity. It builds on MetaMath-style reversal. In GRPO, 1,000 GSM8K problems plus 1,000 reversals are compared with the same problems duplicated, on four small models: reversal wins 17 of 24 cells, mostly by under two points, with no repeat runs reported and checkpoints picked on the evaluation benchmark itself. CORRECTION: the survey's "memorization" reading is stronger than the data. Answers equal the original in only 0.2 to 5.7% of cases, the authors call the evidence suggestive, and reversed AIME is often easier than the original.

### Puzzle-to-math vocabulary: When RL Suppresses Its Own Vocabulary: Recovering Reasoning Diversity in Puzzle-to-Math Transfer (2605.29190, May 2026, Fin AI Research and Salk)
Weight: supporting

Prior puzzle-transfer claims either mixed math into training or measured only pass@1, so the authors post-train OLMo3-7B-Instruct-SFT on four Simon Tatham puzzle families alone and score hard math at pass@32. SFT on verified DeepSeek Reasoner traces comes first, because the base model has too little puzzle competence to give reward variance. GSPO follows, with exact-board plus partial-completeness reward. A nine-class span classifier (distilled from LLM judges, 0.80 macro-F1) tracks reasoning primitives. On OlymMATH-Hard the sequence is 16.0 base, 23.0 SFT, 29.0 vanilla GSPO, 36.0 with a bonus. Vanilla RL doubles compute-check chain depth but cuts hypothesize by 70% and backtrack by 80%. The bonus z-scores the mean of the 100 highest token surprisals under the frozen SFT model, among correct rollouts of a prompt only, at weight 0.1. Compute is matched between the two RL branches.

No training-seed replication is reported, and the test set is 100 problems. The 7-point gain nets 16 novelty-only against 9 vanilla-only problems, which by my arithmetic is a paired test at p of about 0.2. Recovery motifs appear in 3 of 24 solved traces, so the mechanism rests on small counts. Entropy alternatives were only screened in a smaller setup, where a loss-level entropy bonus tied at 28%. The authors concede one model, one RL family, and a diagnostic rather than causal lens. No production use.

### Fuzzing RLVR verifiers: Before the Model Learns the Bug: Fuzzing RLVR Verifiers (2606.01066, May 2026, independent, J. Ray)
Weight: minor

This paper pairs intentionally buggy math, JSON and toy-code verifiers with stricter versions, feeds them templated adversarial completions over 10 seeds, and logs disagreements. Buggy false-positive rates are 0.56 to 0.87, and template search or a tabular bandit reaches high reward with low strict correctness. No neural model is trained, and the bugs are injected, so this shows that exploitable regions exist rather than that policies find them. On real validators, math-verify accepts 10 of 10 partial-answer cases relative to the author's stricter contract, and a stricter SymPy replay removes them only by accepting a narrower language.

### VeriGeo: Controllable Geometry Question Generation with Numerical and Analytical Verification (2606.14176, June 2026, CAS Institute of Automation and Zhongguancun Academy)
Weight: minor

An Author agent writes a geometry problem from a sampled concept and difficulty blueprint, then an executable action script that draws it. Checks run in three stages: numeric assertions during execution, SymPy realizability, and an LLM consistency judge, with one repair round on failure. Across five backbones an average of 29% of attempts pass directly and 26% are repaired. Difficulty control is judged only by an LLM. Downstream use is SFT alone on 8.7K examples, compared against published numbers for other systems rather than a matched run. RL is left as future work.

### QbQ: Question Begets Question: Self-Evolving Curriculum for Reinforcement Fine-Tuning on Competition Mathematics (2608.01522, August 2026, Chicago and UCSD)
Weight: supporting

The problem is a static-data plateau on a task far beyond the model: Qwen2.5-Math-7B on AIME, with 5.6% pass@1. The authors share the capability-boundary idea of adaptive curricula and position themselves against mistake-driven synthesis such as SwS and CogDRIFT. Each of 20 rounds has GPT-5-mini rewrite problems using five human-designed structural operators, three variants per seed, each required to have a new answer. Answers come from the teacher, and no independent answer check is described, although the conclusion calls them verified. Seeds are problems the checkpoint solves 8 to 15 times of 16, but the 300 problems trained on are the variants whose solve count is closest to 8, so training targets the 50% point, not "mostly right" problems. After 150 GRPO steps, variants still in the band seed the next round.

The strongest comparison holds the 6,000 problems, initialization and 3,000 updates fixed and changes only order: 16.46 curriculum against 14.44 shuffled. Seeding from the 1-to-7 band gives 11.35 and mixed gives 11.91, near the 11.53 of plain GRPO on real problems. The harder arm reaches 14.17 at midpoint and then loses the gain.

Each arm is one training run; the three "seeds" are re-evaluations of a fixed checkpoint on 60 test problems, so the reported spread omits training variance. The claim of no teacher reasoning excludes the initial SFT on 963 teacher solutions. The 0 to 5.3% rise on 499 "never solved" problems has no control arm and was selected on 0 of 16, so some of it is regression to the mean (my reading). CORRECTION: the survey's 12.5 for static augmentation comes from the abstract; the paper's table and introduction give 12.05 ± 0.34. No production use.

### RobustTests: Robust Code RL via Faulty-Code-Driven Test case Synthesis and Dense Reward Shaping (2608.24135, August 2026, Zhejiang and Ant Group)
Weight: supporting

Sparse test suites reward wrong code, and invalid synthetic tests punish right code. Extending the generator-validator line of CodeContests+, the method has Kimi-k2 write subtly wrong programs, keeps those passing some but not all existing tests, deduplicates by failure vector, and prompts for inputs that break them. Inputs must pass an LLM-written validator, outputs come from running the reference solution, each test must expose at least one faulty program, and clustering on pass/fail vectors picks about 40 per problem. Reward is 1.1 for all tests passed, -0.1 for none, otherwise 0.1 times the pass fraction. Training problems are filtered to pass@10 between 0.2 and 0.9, about 3.3K.

With Qwen3-32B under GRPO at an equal test budget, LiveCodeBench reaches 68.39. Synthesis and selection are each worth roughly 1.5 points; on the same tests, dense over sparse adds only 0.55. No seeds are reported. Manual inspection finds about 10% of accepted tests are still invalid, which is the honest motivation for partial credit. The method needs reference solutions. CORRECTION: the "+3%" is against CodeContests+ and weaker baselines; against the best baseline, CodeContests-O at 66.21, the gain is 2.18 points. No production use stated.

### Unlearnable, or Unmeasured?: On the Reliability of Difficulty Labels in RLVR (2609.40115, September 2026, University of Dhaka)
Weight: supporting

This is a reanalysis of the "unlearnable prompts" claim (2605.16787), on Qwen2.5-0.5B with 1,023 MATH prompts and five training seeds. Published unlearnable prompts do improve, at +0.042 per 100 steps against +0.112 for learnable, so roughly one third, not zero. The set is the weak point. From the same 292 sub-threshold candidates, the published intersect-across-seeds rule gives 74 prompts, single seeds give 145 to 150, a union-style exclusion gives 228. Repeated intersection drifts toward p=0, and the never-rewarded exclusion then removes exactly those; 116 of 218 excluded prompts are solved in a later 128-sample evaluation.

Resampling one fixed checkpoint reproduces about 81% of cross-seed disagreement at N=32. A binomial model with a nonparametric pass-rate distribution predicts agreement (0.63 at 8 rollouts, 0.73 at 16, 0.90 needing 242), and two predictions frozen in advance held. At equal cost one deep evaluation beats four shallow ones. Matching correct-rollout counts cuts the gradient-similarity ratio from 2.33 to 1.54, though matching keeps only 28 of 71 hard prompts. Exposure starvation and normalization are ruled out in simple forms; the cause stays open.

The authors concede 17 of 47 configuration constants differ from the original, including a 1,024-token rather than 5,120-token cap in training, and that a training experiment comparing two set definitions is underpowered: under one point of difference, not equivalence. The survey's figures match the text.

### Causal audit of GooseReason: When a Data Artifact Isn't a Shortcut: Causal Auditing of Synthetic RLVR Corpora (2610.00202, September 2026, independent, E. Xin)
Weight: minor

In GooseReason-0.7M the correct option is human text and distractors are generated. Five surface statistics separate them at AUROC 0.562 overall. Ten hand-checked code items were all one-token mutations of the gold answer. Two policies are then trained on original and paraphrase-matched data, with exploitation gaps of 0.021 and 0.027. CORRECTION: this null is much weaker than the survey row implies. It is one seed per arm, 60 GRPO steps on Qwen3-1.7B, thinking disabled, 16-token completions, and accuracy of 0.28 to 0.30 on four-option items (chance 0.25; 0.21 to 0.23 on paraphrased items). A policy that has learned almost nothing cannot show a shortcut.

### Magnet: Multi-turn Tool-use Data Synthesis and Distillation via Graph Translation (2503.07826, March 2025, Google and UCLA)
Weight: supporting

Random API sampling cannot yield coherent multi-turn tasks, so Magnet first builds a dependency graph: an LLM judges which of 30 same-category neighbors consume a function's outputs, over 5,011 functions, and random walks give function-signature paths. Three node operations then target named failures: Insert for nested or long-dependency calls, Merge for several calls in one turn, Split for missing tools or parameters. Back-and-forth translation turns each path into queries and executable reference calls. Gemini-1.5-pro then writes trajectories with those calls as hints, and misleading hints drawn from the SFT model's own errors produce rejected trajectories for multi-turn DPO. Keyword rules filter failed calls.

This is goal generation with difficulty set structurally rather than by model feedback. The ablation is clean: multi-turn BFCL goes 12.75 from the initial graph, 20.63 with Merge, 29.25 with Insert, 33.38 with Split. Removing reference hints loses 14.5, and hint-driven negatives add only about 0.5 over random rejected samples. A weaker teacher costs only a few points once hints are present: self-teaching reaches 27.12. One real trade-off appears: more irrelevance data lowers multi-turn success.

No seeds. The pool includes BFCL's own function implementations with renamed signatures; the authors report 0.3% exact path overlap, and removing the general pool drops the multi-turn score to 20.5. CORRECTION: the survey lists scale as not reported; it is 34,000 SFT trajectories and 4,556 DPO pairs.

### APIGen-MT: Agentic PIpeline for Multi-Turn Data Generation via Simulated Agent-Human Interplay (2504.03601, April 2025, Salesforce AI Research)
Weight: supporting

Generating a whole multi-turn conversation in one shot fails because one bad step ruins it, so this work separates the goal from the conversation. Phase 1 proposes a blueprint: user intent, ground-truth write actions, expected outputs, sampled from an API dependency graph, policies, domain data and personas. It is checked by format and execution in the environment, by domain policies compiled to unit tests, and by an LLM committee, with feedback-driven retries that raise the yield from 28% to 70%. Reverse task recombination concatenates validated tasks, rechecks policy, and writes one combined instruction, which composes difficulty from verified parts. Phase 2 lets a simulated user reveal the intent to GPT-4o, keeping only runs that match the ground-truth end state and outputs (67%). Failures are discarded.

Training is behavior cloning, mixed with other agentic datasets, so the APIGen-MT share of the effect is not isolated. No training-seed variation is reported. Tasks are generated on the same APIs and policies as the τ-bench domains used for evaluation, with no contamination analysis. CORRECTION: the survey's "1B to 70B beats GPT-4o" holds only partly. On τ-bench only the 32B and 70B beat GPT-4o, and Claude 3.5 Sonnet (new) and o1 remain ahead; on BFCL overall the 3B and 1B fall below it, competitive only on the multi-turn subset. Weights and 5K trajectories are open.

### Tool-N1: Nemotron-Research-Tool-N1: Exploring Tool-Using Language Models with Reinforced Reasoning (2505.00024, May 2025, NVIDIA, Penn State, Washington)
Weight: supporting

No tasks are generated. The contribution is showing that existing synthetic single-turn tool-call data (xLAM, ToolACE) can drive R1-style GRPO. Reward is 1 only if think and tool-call tags are present and the parsed call matches the reference as a dictionary, so argument order is free, and the model invents its own reasoning. Binary reward beats partial credit for format or function name, 84.82 against 83.74 and 82.58, which the authors attribute to less reward hacking. Removing the format requirement costs about 3 points.

The recipe comparison on 5,518 DeepSeek-R1 trajectories is 83.24 for pure RL and 83.17 for SFT-then-RL at equal data, a 0.07-point gap with no seeds, so it supports "not better" and nothing stronger. The win over GPT-4o is narrow (84.82 against 83.97 for 7B) and is single-turn only; multi-turn is excluded. Reward checks one reference answer, so valid alternative call sequences score zero. Gains are small at 0.5B and 1.5B.

### τ²-bench generator: τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment (2506.07982, June 2025, Sierra and Toronto)
Weight: supporting

Extending τ-bench, both agent and simulated user hold tools over shared state. The part relevant to task proposal is a compositional generator. Each atomic subtask is three function lists: initialization that breaks the state, solution calls that fix it, assertions on the final state. Subtasks in mutually exclusive groups combine into composites, and each composite is checked mechanically: it must be unsolved until all solution functions run and solved afterwards. Fifteen groups give 2,285 tasks, subsampled to 114. Difficulty is the number of subtasks, and pass^1 does fall with it, reaching near zero beyond seven actions.

This is an evaluation, not training, run on four closed models with four trials per task and no training at all. Moving from no-user to dual control costs 18 to 25 points. Environment-constrained user simulation cuts annotated errors to 16% from 40 to 47%, on 50 to 100 conversations. Domain authoring remains manual, as the authors say. It became a standard agentic evaluation, used by MUA-RL, LongCat-Flash and Toucan.

### TaskCraft: Automated Generation of Agentic Tasks (2506.10055, June 2025, OPPO)
Weight: minor

Atomic tasks are built from a document's tool input and a fact in its content, and kept only if a tool-using agent answers and a bare LLM does not. Depth extension replaces the tool input with a new sub-question; width extension merges tasks. Extensions are verified only linguistically, by LLM superset and leakage checks, so harder tasks are never re-executed. Only SFT uses the generated data (3,202 tasks); RL runs on Search-R1's own data. Gains from SFT before RL shrink to 0.6 points on the instruct model. The paper says both 36K and 32K tasks.

### MUA-RL: Multi-turn User-interacting Agent Reinforcement Learning for Agentic Tool Use (2508.18669, August 2025, Meituan, CAS Institute of Automation, Peking)
Weight: supporting

Earlier tool RL used fixed queries, so MUA-RL puts a GPT-4o simulated user inside GRPO rollouts together with real database execution, up to 30 turns, with reward 1 only on task completion. Tool and user tokens are masked from the loss. About 2,000 synthetic cold-start trajectories (LLM-simulated tools or real MCP servers) come first. Nothing is generated during RL: the training goals are 165 existing τ-bench tasks, with the benchmark's dialogue requirement removed from the reward because it impeded learning. Curves show rollout turns rising to about 21 to 23 while response length stays flat.

The ablation shows the stages interact: for 32B, cold-start only gives TAU2 retail 58.2, RL only 61.6, both 67.3, and on BFCL multi-turn RL alone adds nothing (19.3 against 19.6 base) while cold-start reaches 26.0 and both 28.4. Cold-start hurts telecom (24.8 to 19.3) and RL recovers it. No seeds; each test is repeated four times.

CORRECTION: the survey's headline TAU2 retail and airline scores are not clean held-out numbers. The paper trains on 115 retail and 50 airline TAU1 tasks and reports TAU1 and TAU2 in those same domains without discussing overlap. The fairer evidence is telecom (28.3 against 24.8 base for 32B), BFCL and ACEBench (82.5 against 72.5 base, 76.6 cold-start). Scale, listed as not reported, is 165 RL tasks. Weights and framework were announced as open.

### LongCat-Flash: LongCat-Flash Technical Report (2509.01322, September 2025, Meituan)
Weight: supporting

This is a production 560B open-weight recipe in which the task-generation section is unusually concrete. The report names problem scarcity as the bottleneck across post-training domains. For agentic tasks a multi-agent pipeline sets difficulty on three axes. Tool complexity comes from random-walk subgraphs of a graph of 80,000 mock tools (40 domains, 1,600 applications), following Kimi-K2, with node count as the knob. Reasoning complexity is set by constraints, reasoning points and chain length. User complexity is set by simulated style, willingness and disclosure. A RubricAgent writes checklists scored by sliding window over the trajectory, and validator and deduplicator agents filter. Elsewhere: persona self-instruct math with multi-model agreement and a generative reward model, tens of thousands of Docker images for software tasks, pass@k difficulty balancing for logic, and reverse generation of instruction queries from answers known to satisfy constraints.

No ablation isolates any of this, and synthetic tasks are never compared with alternatives. The strongest agentic number, VitaBench 24.3, is a proprietary benchmark built by the same team on the same three complexity axes. τ²-bench telecom 73.68 is a less entangled result. CORRECTION: the survey lists check and difficulty as not reported; both are described as above. "Domain-parallel RL" does not appear in this report, which only says "conventional multi-stage post-training" and gives no RL details; that phrase comes from the Thinking paper.

### LongCat-Flash-Thinking: Introducing LongCat-Flash-Thinking: A Technical Report (2509.18883, September 2025, Meituan)
Weight: UNREAD

UNREAD. No full text exists in the batch directory. One fetch of the arXiv abstract page succeeded and gave only the abstract, which claims long chain-of-thought cold-start, domain-parallel training with later fusion of expert models, and a 64.5% token reduction on AIME-25 in agentic mode. The detailed claims in the earlier survey's filter table (line 1389) could not be checked.

### Toucan: Synthesizing 1.5M Tool-Agentic Data from Real-World MCP Environments (2510.01179, October 2025, University of Washington and MIT-IBM)
Weight: supporting

Earlier open sets simulated tools or were small, so Toucan grounds tasks in live MCP servers: about 2,800 crawled, 495 kept after removing those requiring credentials or returning errors. Five open models write tasks needing 1 to 3 tools, from single-server, multi-server and featured-server prompts. Kimi-K2 rates each on six axes including difficulty and verifiability. Three teachers (GPT-OSS-120B, Kimi-K2, Qwen3-32B) produce trajectories through two agent frameworks with real execution. Rule checks confirm required tools were used in order, and a judge scores completeness. Extensions add unanswerable tasks by shuffling server metadata, persona rewrites, and multi-turn splits.

Training is SFT on a filtered 119.3K subset, not 1.5M, so the headline scale is not what was tested. Correctness of the final answer is judged by an LLM rather than verified, and difficulty is an LLM rating, not a measured solve rate. Evidence is mixed: BFCL gains are real (32B from 61.73 to 70.45) but the win over GPT-4.5-Preview is 0.13 points; on τ²-bench telecom the 7B falls from 16.70 to 10.50 and the 32B slightly falls. In the extension ablation, the core single-turn data lowers τ-bench retail from 44.46 to 36.95 before later stages recover it. No seeds. Data and pipeline are open.

## How these papers relate

The agentic line runs from structure to execution. Magnet (March 2025) made tasks from function-dependency graphs with node operations as difficulty knobs. APIGen-MT (April) split verifiable blueprints from simulated conversation and composed validated tasks. τ²-bench (June) gave the cleanest compositional form, init, solve and assert functions that prove correctness by running. TaskCraft (June) extended tasks in depth and width but checked them linguistically. Toucan (October) moved to real tool servers at the cost of LLM-judged correctness. Scale rose while verification, in several cases, got weaker. LongCat-Flash (September) shows the production version: tool graphs, three difficulty axes, rubrics.

Tool-N1 (May) moved from SFT to RL on existing data, and MUA-RL (August) put simulated users inside rollouts, while still drawing goals from a fixed task list. Neither closes the loop that math has begun to close.

The 2026 math and audit papers turn to whether labels and rewards can be trusted. RobustTests hardens the reward by targeting near-correct code; Ray fuzzes verifiers before training; the GooseReason audit asks whether artifacts are exploited but trains too little to say. The reanalysis of unlearnability shows that difficulty labels from few rollouts are unstable, and QbQ makes the most direct curriculum claim: same problems, order matters, and the 50% band beats harder seeds, though on single training runs. The puzzle study shows RL can narrow reasoning even as scores rise.

Collectively: goal validity must be proven by execution where possible, difficulty should be measured on the current model with enough samples, and curricula aim near the middle of solve probability. Unsettled are whether curriculum effects survive training-seed replication, whether synthetic agentic goals beat existing lists under RL, and why slow prompts stay slow.
