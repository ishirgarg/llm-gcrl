# Deep reading notes, batch b14

All sixteen papers were read from the extracted text. None is UNREAD. Cards run oldest to newest. Figures that exist only as images were not available in the extracted text, and the cards say so where it matters. "Seeds not stated" means I found no statement of the number of independent training runs in the text.

### RevThink: Reverse Thinking Makes LLMs Stronger Reasoners (2411.19865, Nov 2024, UNC Chapel Hill and Google)
Weight: supporting

Prior backward-reasoning work verified answers at test time and stayed mostly in math. RevThink asks whether a student can be trained to reason backward, in less structured domains, by distilling from a teacher. It builds on symbolic knowledge distillation and dual learning. Gemini-1.5-Pro writes forward reasoning, a backward question conditioned on the original question and gold answer, and backward reasoning. A sample survives only if forward reasoning reaches the gold answer and the teacher judges the backward pair consistent, so the verifier for the new question is partly an LLM. Mistral-7B and Gemma-7B then minimize a joint loss over question to reasoning, question to backward question, and backward question to backward reasoning; only forward reasoning runs at test time.

Averaged over eight datasets, Mistral moves from 50.55 to 63.23 zero-shot against 56.08 for plain distillation, so the headline 13.53% is absolute points. Answer Augmentation, the strongest augmentation baseline, is competitive on math, and adding it to RevThink helps further. Gains concentrate on invertible subjects and medium-hard items, with none significant in number theory, which marks the method's limit. MATH stays at 15.28 for Mistral. Compute was not equalized (slightly more training tokens than AnsAug). Seeds not stated, greedy evaluation. No production use is claimed.

### AceCoder: AceCoder: Acing Coder RL via Automated Test-Case Synthesis (2502.01718, Feb 2025, Waterloo, HKUST, Netmind)
Weight: supporting

The problem is that code RL lacks a cheap verifier at scale. AceCoder takes 124K existing question and code pairs (Evol-Instruct, OSS-Instruct, Stack Python), has GPT-4o-mini rewrite each question and imagine about 18 tests, then keeps only tests that a Qwen2.5-Coder-32B solution passes and drops questions with fewer than five tests. The result is 87K questions and 1.38M tests, with 3 of 200 hand-checked tests invalid. Pass rates over sampled programs form preference pairs (winner above 0.8 and at least 0.4 ahead, loser above 0) for a Bradley-Terry reward model. RL uses Reinforce++ with binary all-pass reward on the hardest quarter of questions.

The method generates a checker for existing questions rather than proposing goals. The strongest result is reward-model reranking at test time. RL itself is modest: +0.7 average from Qwen2.5-Coder-7B-Instruct and +2.0 from Qwen2.5-7B-Instruct. The +25 on HumanEval-plus starts from a base model never tuned to follow instructions, and rule-based reward beat the reward model there (52.3 vs 49.1 average). The authors concede RL gains are "less pronounced" and that passing tests does not guarantee correctness. Seeds not stated. No data-source or equal-compute comparison exists for the RL.

CORRECTION: the survey's "+10 and +5 best-of-32" comes from the abstract. The paper's Table 3 gives +9.0 and +4.4 as the best-case gains with the 32B reward model, and these are selection gains at inference, not training gains.

### NaturalReasoning: NaturalReasoning: Reasoning in the Wild with 2.8M Challenging Questions (2502.13124, Feb 2025, Meta and NYU)
Weight: supporting

The motivation is that open reasoning data is concentrated in math and code with short answers. Building on instruction backtranslation, an LLM scores DCLM and FineMath documents on complexity and reasoning, and for those with full marks composes a new self-contained question plus, where derivable, a reference answer (82% of questions). Llama-3.3-70B also writes a response. Min-hash deduplication and 13-gram decontamination follow. Nothing is executed, and difficulty is estimated through response length.

The strongest evidence is an equal-data scaling comparison on Llama3.1-8B base, same epochs and learning rate: at 1.5M examples it passes the Instruct model, which OpenMath2 and WebInstruct do not at 2.8M, though OpenMath2 stays best on MATH itself. Against DeepSeek-R1 distillation a random 1K matches curated LIMO and s1K. Against OpenThoughts it wins science but loses MATH-500 heavily (69.0 vs 82.2). Self-training gains are small: 40.81 to 43.67 at best, and DPO with two reward choices falls below baseline. Reference-answer filtering moves the average by about 0.2. A preliminary GRPO run (50 steps) gains on MATH and GPQA and loses slightly on MMLU-Pro. Seeds not stated; checkpoints averaged. Nemotron-CrossThink in this batch trains on it, so at least one open RL recipe used it.

CORRECTION: "effective for self-training" overstates a gain of at most 2.9 points, and the reference answers are tested only in an appendix, not the main experiments.

### AutoLogi: AutoLogi: Automated Generation of Logic Puzzles for Evaluating Reasoning Abilities of LLMs (2502.16906, Feb 2025, Qwen Team and Fudan)
Weight: minor

Primarily a benchmark. LLMs rewrite LSAT and LogiQA items as open-ended puzzles, write a verifier program and a traversal program that check each other (the paper says this corrects 23% of erroneous data), and add or remove constraints to set difficulty. The verifier disagrees with human votes on 3 of 90 cases against 17 for an LLM judge. Used as training data (5,064 English, 1,675 Chinese items, eight rejection-sampling rounds), DPO lifts Qwen2.5-72B by 6.13 on LiveBench; strong-to-weak RFT changes the 7B by -0.60 there. Five evaluation trials.

CORRECTION: AutoLogi's scores are higher than the multiple-choice source for most models (GPT-4o 72.6 vs 37.4), so the 35 to 73 against 21 to 37 comparison shows a wider spread across different tasks and does not itself demonstrate guessing inflation.

### PromptCoT: PromptCoT: Synthesizing Olympiad-level Problems for Mathematical Reasoning in LLMs (2503.02324, Mar 2025, HKU and Ant Group)
Weight: core

The argument is that existing synthesis (direct prompting, corpus mining, Evol-Instruct-style evolution) yields problems too easy for strong models to learn from, because Olympiad problems are scarce and the proposer assigns them little probability. PromptCoT's idea is to apply chain of thought to the proposer. From 6,365 AoPS problems an LLM extracts five concepts each and writes a rationale explaining how a designer would reach that problem from those concepts. A variational argument says the best rationale is both likely given the concepts and makes the problem likely, which in practice means two instructions marked important in the prompt. Llama-3.1-8B is fine-tuned on 19,095 concept, rationale, problem triples, then improved by rejection sampling in which two LLM raters must both give "perfect". New problems come from sampled concept sets, and a stronger teacher writes solutions used for distillation.

Three things stand out. The proposer is itself a trained model, not a prompt. Difficulty is measured from outside, with Qwen2.5-Math-72B scoring 48.9% on PromptCoT problems against 60.9 to 73.2% for the others and 30.0% on AIME. And the ablation is informative: removing the rationale costs most, while removing rejection sampling costs least, which the authors read as difficulty mattering more than rater-defined quality.

The cleanest comparison uses the same teacher and problem counts for Evol-Instruct and KPDDS, reimplemented with Llama-3.1-70B: Qwen2.5-Math-7B reaches 80.8 micro accuracy against 74.0 and 72.3, the only dataset beating the Instruct baseline (79.6). With DeepSeek-R1-Distill-7B as teacher, AIME 2024 rises from 43.3 to 60.0. Caveats: AIME has 30 problems, so one problem is 3.3 points; NuminaMath and OpenMathInstruct use their published sets rather than matched generation; seeds are not stated; and no step checks that a generated problem is well posed or that its solution is correct, only raters and an unverified teacher. Difficulty is not adapted to the learner. Training is SFT only, so the problems never meet a reward loop here. The "first" claims are the authors' own. No production use is claimed.

### KodCode: KodCode: A Diverse, Challenging, and Verifiable Synthetic Dataset for Coding (2503.02951, Mar 2025, UW, Microsoft, UT Austin)
Weight: supporting

KodCode answers a selection bias in self-verifying generation: if failures are discarded, only easy problems survive. It builds questions from 12 sources (prefill sampling, LeetCode and Codeforces seeds, algorithm snippets, library docs). GPT-4o writes solution and tests, kept only if tests pass with 100% branch coverage. Crucially, it regenerates both solution and tests up to ten times instead of discarding, and the pass rate across attempts becomes the difficulty label. A style converter adds 168K reformatted variants, for 447K triplets. R1 responses filtered by tests give the SFT data.

Self-verification agrees with human tests on 97.5% of MBPP and 99.5% of LiveCodeBench survivors, though only 49.9% of LiveCodeBench items survive the procedure at all. The equal-size ablation is the useful result: 10K hard items beat 10K random on BigCodeBench-Instruct Hard (31.8 vs 27.7) and LiveCodeBench Hard (6.3 vs 4.8), and lose only on BigCodeBench-Complete Full (60.4 vs 61.1). GRPO on 10K random items (256 steps, binary all-pass reward) raises the average by 1.67 and 2.67, and LiveCodeBench Medium and Hard fall for Qwen2.5-Coder. The authors concede weakness on hard competition problems. Seeds not stated. The survey lists no result; these are the relevant ones.

### MathFusion: MathFusion: Enhancing Mathematical Problem-solving of LLM through Instruction Fusion (2503.16212, Mar 2025, Renmin, Shanghai AI Lab and others)
Weight: supporting

Earlier augmentation edits one problem at a time; MathFusion combines two, in the spirit of mixup and Mosaic-IT. Each GSM8K or MATH problem is paired with its nearest embedding neighbor, and GPT-4o-mini writes a sequential (one answer feeds the other), parallel (shared structure) or conditional (compare answers) fusion plus a solution, which nothing verifies.

The headline 18.0 points is against training on the 15K originals. The fairer comparison is at 60K examples against subsampled MetaMath, MMIQC, RefAug and DART-Math, where it leads on average but not on every benchmark; several larger-data baselines are copied from the DART-Math paper. Rewriting solutions with the same teacher gains only 2.9, and literal concatenation (Mosaic-IT) does worse than the originals, so the logical link matters. Sequential and parallel beat conditional. Fused solutions are lower in perplexity yet harder conditional on the problem. The authors flag undetected errors in fused problems. Seeds not stated, though a paired t-test reports p<0.05 on Llama3-8B. SFT only, as the survey says.

### Nemotron-CrossThink: Nemotron-CrossThink: Scaling Self-Learning beyond Math Reasoning (2504.13941, Apr 2025, NVIDIA, CMU, Boston University)
Weight: supporting

RL with exact-match reward has been confined to math because other domains lack short checkable answers. CrossThink pools web-derived and open datasets (NaturalReasoning, MMLU, NuminaMath, its own), forces them into multiple-choice or answers of at most ten words, drops items that fail those checks, and runs GRPO directly on Qwen2.5 base models. Its own multiple-choice data takes answers from majority vote over R1 traces, so the "verifiable" label can itself be a model consensus.

The best blend is 2:1 general to math. The numbers that matter are not the abstract's: +30.1 on MATH-500 is relative to an untuned base model, while the blend beats math-only by 1.61 points on average and Open-Reasoner-Zero by about 5, with math-only still slightly better on math. NuminaMath alone gives +8.3 while its own QA data gives about +1, and general data alone trails on non-math tasks, the paper's most surprising result. Short answers beat long ones by 1.20. Removing items a 7B model answers correctly, then training 32B, adds 2.15. Weighting sources by average score backfires. Correct answers use 28% fewer tokens. Three evaluation runs; training seeds not stated.

CORRECTION: the survey's gains are measured against the untuned base and should not be read as the value of multi-domain data, which the paper puts at 1.61 points over math-only.

### ATLAS: Beyond Fixed Tasks: Unsupervised Environment Design for Task-Level Pairs (2511.12706, Nov 2025, Imperial and Google DeepMind)
Weight: supporting

Unsupervised environment design had curated levels for one fixed task, while task-conditioned policies relied on random sampling that assumes most pairs are solvable. ATLAS extends robust PLR and ACCEL to pairs of a reward machine (a finite-state task) and a Minigrid level. A regret estimate (MaxMC) decides what enters the replay buffer; mutations edit the level, edit the machine, or, as a hindsight edit, turn a partial rollout into an easier or continuation problem. A GNN encodes the machine.

With independent sampling only 2.7% of pairs are solvable and domain randomization solves almost nothing, while the buffer approaches 100% solvable on its own. ACCEL-0, starting from one room and one transition, reaches strong performance through mutation alone. The decisive ablation: when tasks are sampled conditional on the level (83.4% solvable), randomization matches the curricula at about 91.6%. Task and level edits together beat either alone; one-edit mutation sequences lose about 40%; hindsight edits barely appear. Five seeds on a fixed budget of about 4.2 billion steps. The authors note regret estimates may reflect success rate, and hypothesize irreducible floors.

CORRECTION: "beats random sampling" holds only when solvable pairs are scarce. The benefit is largely a solvability filter.

### Adaptive environment generation: Towards Adaptive Environment Generation for Training Embodied Agents (2602.06366, Feb 2026, SMART and Singapore Management University)
Weight: minor

GPT-4.1-mini reads a top-down image of a pre-trained SPOC navigator's trajectory, lists concerns and abstract suggestions, and a second call moves one ProcTHOR object at a time, with collision-aware adjustment. No agent is trained and no baseline is compared; the only result is an example layout. The authors say evaluation remains future work and note LLM spatial errors.

CORRECTION: the survey's limitation about open-loop generation yielding trivial environments is this paper's motivation, not something it measures.

### LLM goal selection: Language Model Goal Selection Differs from Humans' in a Self-Directed Learning Task (2603.03295, Mar 2026, UC Berkeley and Amazon AGI Lab)
Weight: supporting

OMNI-style systems assume LLMs have absorbed human judgments of what is worth pursuing. This paper tests that with a cognitive-science task: choose one of six potions per trial, learn its hidden recipe, then face a surprise test, compared with 175 humans and 50 runs per model. The models are not trained; they learn in context. Humans progress broadly and vary. GPT-5 and Qwen3-32B are superhuman while choosing but drop at test, which the authors call reward hacking. Claude Sonnet 4.5 performs poorly throughout. Gemini 2.5 Pro is the exception, near-perfect at test and human-like on several goal measures but with low diversity. Every model sits farther from its nearest human than humans do from each other, and most favor easy goals, repeats and the first-listed option, even with chain of thought or persona prompts. Results hold across renamed variants, a second paradigm, and a computer-use run. It is a small controlled task, as the authors concede, and matching humans need not be the right target for a learner.

CORRECTION: "5 models exploit one solution" flattens the result. The exploit pattern fits some models; Claude fails differently, Centaur repeats goals less than humans do, and Gemini is near human.

### COvolve: COvolve: Adversarial Co-Evolution of LLM-Generated Policies and Environments via Two-Player Zero-Sum Game (2603.28386, Mar 2026, Orebro University)
Weight: supporting

COvolve adapts policy-space response oracles to environment design. GPT-5.2 mutates a Python policy for the latest environment and keeps the best of K candidates; every policy is scored on every environment; a Nash mixture over policies is solved; and GPT-5.2 mutates the environment, keeping the candidate hardest for that mixture. Policies are programs, not trained networks, and environment feasibility comes from hand-written helper functions, the main stated limitation.

The motivating claim is that a latest-only policy forgets. Within the archive the mixture holds up better when the equilibrium is non-trivial. But on unseen benchmarks the latest-only policy ties at 1.00 on all three MiniGrid tasks and trails only on CARLA Town02 (0.62 vs 0.71), though the authors note these benchmarks are simpler than the evolved levels. The uniform mixture is what collapses. Direct synthesis for the hardest environment fails, the best argument for curriculum here. Standard PPO, SAC and QR-DQN fail on the same tasks, but these are different learner classes. One run is shown per domain, two seeds in all.

CORRECTION: the survey's claim that the Nash mixture avoids forgetting holds within the archive, but the benefit does not carry over to the MiniGrid generalization tests. Separately, the survey's venue (GECCO 2026) does not appear in the extracted text, so I could not confirm it.

### SimWorld Studio: SimWorld Studio: Automatic Environment Generation with Evolving Coding Agent for Embodied Agent Learning (2605.09423, May 2026, UC San Diego and NYU)
Weight: minor

A coding agent writes UE5 scenes, using verifier feedback and adding reusable tools; custom tools and self-evolved skills give most of the scene-quality gain (0.16 to 0.45, then +0.21). The co-evolution study is small: eight hand-defined levels, advancing when rolling success passes a threshold, 500 episodes. The learner is Qwen3.5-9B accumulating prompt rules, not updating weights. Test success is 90, against 72 at fixed level 3 and 50 untrained.

CORRECTION: the +18 measures prompt-rule learning on a hand-built ladder, against one fixed-difficulty baseline. Seeds not stated; the random-difficulty condition appears in the main text but not in the appendix baseline list, and its number is not given in the text.

### Interestingness theory: Interestingness as an Inductive Heuristic for Future Compression Progress (2605.14831, May 2026, IDSIA and KAUST)
Weight: supporting

Herrmann and Schmidhuber argue that novelty, information gain, learning progress and compression progress are all post hoc, while a system must decide where to spend effort before learning. They define interestingness as a prediction of future compression progress and study it with complexity-versus-runtime profiles. Under standard priors, the expected remaining progress falls exponentially with the time since the last progress. The recency of the last drop matters much more than its size or the number of drops, which contrasts directly with learning-progress methods that use the magnitude of recent gains. The Algorithmic prior expects quadratically more progress than the Length prior.

The proofs live in a Busy Beaver regime, physically unreachable, as the authors say; enumeration over 2-Tag systems, Rule 110 and Brainfuck reproduces the trend. No neural learner is tested. They also argue LLMs, as used in OMNI, emulate what a human would want and have no access to their own compression frontier, and they note that structured domains may behave differently from these priors.

### Information-theoretic open-endedness: An Information-Theoretic Definition for Open-Ended Learning (2606.08369, Jun 2026, Stanford)
Weight: supporting

Novelty and learnability, the current definitions, do not say whether capability improves. Xu, Zhu and Van Roy define the bit-equivalent of a reward level as the minimum information about the environment needed to attain it; an environment is open-ended if some agent grows this linearly in time. Finite-armed, finite-dimensional linear, standard Gaussian-process and i.i.d. infinite-armed bandits all fail, even those with unlimited information gain. An infinite-dimensional "insatiable" linear bandit qualifies.

Thompson sampling fails there because it explores too broadly, and fixed truncation caps information. An agent pursuing a growing sequence of learning targets succeeds, a formal cousin of curricula. The authors call this a sanity check, note the target sequence is supplied by hand, may be fragile, and that the definition covers bandits only. No experiment on learned models.

### VIP: Open-ended Multi-agent Autocurricula via Visual Inspection of Policies with Multi-modal LLMs (2607.08193, Jul 2026, Sapienza and Sony AI)
Weight: supporting

Scalar scores can miss progress: a team that loses narrowly after a good opening reads as failure. VIP feeds an episode video, the win rate and the task history to VideoLLaMA2-7B, asks for the next task, and snaps the reply to a valid task by sentence similarity. It runs MAPPO for 10^7 steps per task on 16 tasks in SMAC, then fine-tunes for 10^7 on test maps, with equal budgets and five seeds.

On held-out maps, VIP reaches 0.84 and 0.76 where the text-only ablation gets 0.00 and 0.21, the paper's best evidence. On 10m_vs_11m it ties random and text-only (0.53, 0.49, 0.51). PLR scores near zero. The authors attribute this to the poverty of scalar scores, and its curricula are repetitive and erratic, but on my reading a 16-slot curriculum is far from the regime PLR was built for, so it is a weak baseline. Grid-searched MAPPO from scratch wins two of three maps with about 100 times more steps. The text-only ablation does worse when it picks numbers-disadvantage maps it cannot handle.

The survey's "beats scalar scores" is accurate; the tie with random on one held-out map and a 5.6% rate of hallucinated task names belong beside it. No production use is claimed.

## How these papers relate

The batch has two strands that barely cite each other. In LLM post-training, RevThink (late 2024) still treats new questions as a distillation aid. In early 2025 the field turned to where hard, checkable problems come from. NaturalReasoning mines pretraining corpora; AceCoder attaches synthesized tests to existing code; KodCode responds to the bias of discarding failures by retrying them and using the retries as a difficulty label; PromptCoT trains the proposer itself; MathFusion composes seeds; CrossThink, which consumes NaturalReasoning, carries verifiable rewards into non-math domains. Collectively they learned that difficulty is worth more than volume, that a cheap model can define "hard," and that answer format decides whether a reward is usable. Their effect sizes are usually much smaller against matched baselines than against untuned ones, and RL gains are modest beside SFT or reranking gains. None adapts difficulty to the learner during training.

The second strand comes from environment design. ATLAS (2025) shows regret curricula act mainly as a solvability filter. In 2026 LLMs enter as designers: COvolve with game-theoretic retention, SimWorld with mastery-gated levels, VIP with video judgment, and the unevaluated closed loop of Yeo et al. Meanwhile the premise is questioned. Molinaro et al. find LLM goal choice unlike humans', and Herrmann and Schmidhuber argue LLMs lack insight into their own learning frontier and predict that recency beats magnitude as a progress signal, while Xu et al. give open-endedness a formal definition. Unsettled: whether adaptive proposal beats a well-filtered static pool for LLM training, whether LLM judgment of interestingness helps a learner, and whether those theoretical signals survive contact with real networks.
