# Deep reading notes, batch b21: simulated worlds, agent gyms, and prefix curricula

Papers were read from the extracted text in `deep_read/txt/`. Where a paper does not report the number of training seeds I say so; searching the text for seed, error-bar and run language turned up nothing beyond what is stated in each card.

### SimuRA / SiRA: General Agentic Planning Through Simulative Reasoning with World Models (2507.23773, July 2025, CMU and Institute of Foundation Models with UC San Diego)
Weight: minor

An inference-time architecture with no training at all. Pretrained GPT-4o instances serve as encoder, policy, world model, critic and actor over natural-language belief states; 20 abstract actions are sampled and clustered, each simulated one step ahead, and scored by repeated judge calls. The clean comparison swaps only the planner: FlightQA rises from 14.4% to 32.2%, FanOutQA 20.2% to 29.8%, a 100-task WebArena subset 19% to 23%. The "124%" is the first of these. Results date from late 2024, performance degraded on newer GPT-4o snapshots, and the LLM evaluator was fooled by hallucinated answers. It matters only as the pre-training ancestor of simulate-before-act.

### Early Experience: Agent Learning via Early Experience (2510.08558, October 2025, Meta Superintelligence Labs, Ohio State and FAIR)
Weight: supporting

Most agent environments lack verifiable rewards, and imitation learning never sees what happens off the expert path. At each expert state the authors execute K non-expert actions and turn the resulting states into reward-free supervision. Implicit world modeling trains next-state prediction as a warm-up epoch before imitation on the same parameters; self-reflection has the model explain, from both outcomes, why the expert action was better. They distinguish this from hindsight relabeling and DAgger.

Update budgets match imitation. Gains are modest across eight environments and three models (ALFWorld 80.5 to 85.9, BFCLv3 26.7 to 32.0). The key experiment runs identical GRPO from each checkpoint on three environments: early-experience starts reach higher ceilings, and raw-model GRPO is worst and unstable. Ungrounded STaR rationales hurt (WebShop 47.3 to 25.0) and DPO on the same pairs collapses within tens of steps. Seeds are not reported. Expert data anchors everything, and four environments use LLM-synthesized "demonstrations". Qwen-AgentWorld cites it and scales the warm-up idea.

### UI-Simulator: LLMs as Scalable, General-Purpose Simulators For Evolving Digital Agent Training (2510.14969, October 2025, UCLA and Harvard)
Weight: supporting

Instead of training a world model, GPT-4o-mini is prompted to hallucinate UI accessibility trees in three stages (overview, free-form draft, structured render with coordinates), with rule-based transitions for scrolling and the like. The goal-proposal idea is its most relevant part: a teacher explores with no instruction, proposing a fresh sub-goal ("task control") at each state once the previous one is judged done, and the user instruction is written retrospectively by summarizing the finished rollout. Removing step-wise control cuts WebArena from 6.40 to 1.72 and shrinks task diversity. The data is used for supervised fine-tuning only, so no reward is involved.

UI-Simulator-Grow adds a closed loop: rank validation tasks by teacher-forcing loss (cross-entropy of the student against the teacher's actions), keep the 25th to 75th percentile, rewrite those tasks lightly ("running shoes" becomes "slippers"), and replay representative old tasks. Three iterations give 7.14 versus 6.40 on WebArena at about 66% of the trajectories, a difference of under one point on absolute success. Seeds are not reported.

CORRECTION: the earlier survey's "8B ≈ 70B" compares a trained 8B model with the untrained Llama-3-70B-Instruct baseline (7.14 vs 7.02). "Rivals real-UI training" undersells one ablation and oversells another: the same pipeline run on real sites does worse (4.31 vs 6.28), but the best variants use a small retrieval corpus from the test environment, and over OS-Genesis the margin in Table 1 is 0.24 points (the text says 0.9).

### EnvSimBench: A Benchmark for Evaluating and Improving LLM-Based Environment Simulation (2605.07247, May 2026, BUPT with HKUST and Chongqing University, ICLR 2027)
Weight: supporting

Everyone building on LLM simulators assumes fidelity without measuring it. This benchmark takes 400 single steps from 167 executable tool environments and gives the model the full pre-state, tool call and tool source code, then checks exactly whether predicted feedback and predicted post-state match the executor. Removing history isolates one-step transition error, so it is a best case for the simulator. Config match is 99 to 100% when nothing changes, but only 10 to 23% on state-changing samples, and at five or more changed fields it is 3 to 12%, with models often predicting no change. For four of the models, 50 to 64% of failures on larger updates still have correct feedback text, so the agent sees nothing wrong while state silently diverges. Enabling reasoning barely helps (state-change match 19 to 25%). A fine-tuned Qwen3-4B with balanced data reaches 45.3% overall against 42.3% for the best frontier model, and reasoning traces actually hurt it.

The authors concede strata as small as 4 to 6 samples, circular downstream validation of the +6.8% yield, and that the cliff survives fine-tuning. There are no seeds and no agent-training experiment. CORRECTION: the survey's summary repeats the introduction's "catastrophic" language; the current abstract and conclusion soften this to a "pronounced but non-monotonic decline" in exact-match config accuracy, measured primarily in non-thinking mode.

### Qwen-AgentWorld: Language World Models for General Agents (2606.24597, June 2026, Qwen Team, Alibaba)
Weight: core

The report argues that language world models are not a cost saver but a new axis: simulators can be made more controllable than reality. Two open-weight models (35B-A3B, 397B-A17B) are trained for seven domains in three stages. Continual pre-training on more than 10M trajectories applies next-token loss only to turns that carry new information, masking echoes and boilerplate by word-overlap statistics. SFT on 7,094 rejection-sampled traces teaches explicit next-state reasoning. GSPO on 92,308 prompts then uses a 9:1 mix of a five-dimension rubric judge and rule verifiers. The stability findings are valuable: expanding a trajectory into many turns collapsed reward through shared prefixes (one turn per trajectory fixed it), a Turing-test reward barely converged, and the policy learned self-praise to inflate judge scores.

The simulator result is the striking one. Plain Sim RL on MCP does little (Tool Decathlon falls 32.4 to 31.5, MCPMark rises 21.5 to 24.6); only when each prompt carries a hidden state summary, injected errors, withheld results and success conditions do gains appear (+3.7, MCPMark +12.3). Search agents trained entirely in invented worlds, backed by fictional databases and SQL-derived answers, gain 16.3 F1 at 35B, but only 3.9 at 397B. On 4k synthesized OpenClaw environments a weaker simulator gives only +1.3 and −0.1 where Qwen-AgentWorld gives +4.3 and +7.1, supporting the claim that fidelity is the bottleneck. Separately, single-turn next-state RL with no tool calls lifts seven agent benchmarks directly, including out-of-domain ones (Claw-Eval +11.3, BFCL +9.0); predicted-observation accuracy rises 69.9 to 78.3%, which is correlational mechanism evidence.

Against the headline, the world model does not uniformly lead AgentWorldBench (fifth on GUI, a 0.46 margin overall), Search scores remain near 38 of 100, the benchmark is judge-scored, and no training seeds are given; benchmark scores use one to five evaluation rollouts. Task and environment generation here are proposed offline from seeds; agent-world co-evolution is explicitly future work. CORRECTION: "Sim RL surpasses real-environment training alone" rests on one direct comparison, WideSearch F1 by item at 35B over the first 60 steps (50.3 vs 45.6), which the text itself describes as tracking or slightly exceeding Real RL.

### AEWM: Agent-Editing World Model: Rethinking World Modeling for LLM Agents (2609.28416, September 2026, Renmin University)
Weight: supporting

A direct response to observation-predicting world models: tool output is high-entropy and free at execution time, so predicting it adds little. The real failure, they argue, is task-state contamination, where unsupported beliefs persist in history. A strong annotator labels each turn of verified trajectories critical, exploratory or noisy using hindsight; the model learns to predict that label before execution. When a proposal is judged noisy, a revision generates new reasoning and action from the same history, kept only if executing it produced real progress. The loop is therefore verified in the real environment rather than simulated. Training uses 52B mid-training tokens and 120K SFT examples.

EditAct beats step-level and trajectory-level Best@3 by 3.2 to 6.7 average points, with three evaluation runs; training seeds are not reported. Ablations are unusually informative: replacing the learned judge with a random gate at the same rate loses 4 to 7.5 points, resampling or giving hints is worse than direct edits, and using the agent itself as the world model falls below plain ReAct on two of three benchmarks. The result depends on online inference by a second 35B model, and gains shrink on stronger agents (limited on Terminal and SWE with Qwen3.5-Plus). The offline transfer, AEWM-RFT, adds a modest 2.2 to 2.6 points over Self-RFT under matched trajectory counts and filters. The labels ultimately come from frontier teachers.

### TextArena: TextArena (2504.11442, April 2025, A*STAR with Northeastern, NUS and MIT)
Weight: minor

A Gym-like collection of 57+ (later 74) competitive text games with online TrueSkill ratings for models and humans, motivated by benchmarks saturating and by the appeal of relative measures. Its curriculum claim is a hope: self-play "can serve" as a dynamic difficulty source, and RL training is listed under future work. The paper trains nothing. Its practical influence was as a game source, since GEM adapts these environments.

### AgentGym-RL: Training LLM Agents for Long-Horizon Decision Making through Multi-Turn Reinforcement Learning (2509.08755, September 2025, Fudan and ByteDance Seed)
Weight: supporting

A framework extending AgentGym to online RL across five scenarios, claiming agents can be trained without an SFT stage. Its curriculum, ScalingInter-RL, is an open-loop schedule that raises the maximum number of interaction turns every Δ steps. The task never changes and no performance signal is used. The motivating evidence is one Deep Search figure, where a cap of 10 learns faster and then collapses while a cap of 5 plateaus.

Against AgentGym-RL-7B on the same 7B base the staged schedule yields WebArena 26 vs 22, Deep Search 38.25 vs 34, TextCraft 91 vs 89, BabyAI 96.67 vs 92.22, SciWorld 57 vs 50.5. WebArena scores are multiples of two, implying 50 tasks, so the headline gap is about two tasks (my inference from the table). Seeds are not reported. Most of the "match commercial" claim is RL itself rather than the curriculum: SciWorld moves from 1.5 to 50.5 without any horizon scaling. The text also misstates its own table once (16 vs 22).

CORRECTION (scope): the survey's collapse claim for a fixed long horizon rests on this single environment. Its schedule values (10, 20, 30 every 100 steps) are, as the survey says, from the README; the paper gives only the update formula.

### AgentGym: Evolving Large Language Model-based Agents across Diverse Environments (2406.04151, June 2024, Fudan)
Weight: minor

UNREAD. The full text was not in the deep-read directory, and the batch's file for this line is AgentGym-RL. I fetched the arXiv abstract page once and saw only its description of a framework plus a self-evolution method called AgentEvol; AgentGym-RL describes AgentEvol as rejection-sampling fine-tuning on self-generated trajectories filtered by success. Nothing further should be inferred from these notes.

### GEM: A Gym for Agentic LLMs (2510.01051, October 2025, Sea AI Lab with NUS, Oxford and others, ICLR 2026)
Weight: supporting

An OpenAI-Gym analogue with asynchronous vectorized execution, autoreset, stackable wrappers and tools (Python, search, MCP), including games adapted from TextArena and all of ReasoningGym. The scientific contribution is a clear statement of why the common recipe of treating a whole interaction as one action, and using GRPO, is a compromise: it forces a discount of one and gives every turn the same advantage. Their alternative, REINFORCE with returns normalized across the whole batch of transitions (ReBN), works with dense per-turn rewards and any discount.

In equal-protocol benchmarks on eight environments, GRPO is fine on single-turn tasks and weaker on games with dense rewards. ReBN is best or comparable, but PPO wins on long-horizon Sudoku while failing on Minesweeper because critic quality varies. The discount study shows only γ below one recovers binary search on GuessTheNumber. Results are on Qwen3 1.7B and 4B base models, and no seed count is reported. A short experiment shows training on easy Sudoku improves some ReasoningGym tasks, offered as "encouraging". There is no curriculum method, but the paper set the vocabulary and the testbed that later curriculum work relies on.

### Sim-to-Real Gap of Foundation Model Agents: A Unified MDP Perspective (2606.07017, June 2026, Arizona State)
Weight: minor

A short position paper at KDD arguing the agent community is rediscovering sim-to-real under other names, and recasting benchmark-to-deployment failures as observation, action, transition and reward gaps. It recommends domain randomization and grounded transitions, and its one concrete illustration is multilingual tool-calling. It proposes an agenda and trains nothing.

### Text World Models: Bridging the Agent-World Gap: Text World Models for LLM-based Agents (2606.09032, June 2026, SUSTech with Edinburgh, HKU, Tsinghua and others)
Weight: minor

A taxonomy by construction (learned, prompt-based, code) and lifecycle use. Its most useful organizing idea orders training-time use by coupling: offline trajectory synthesis, online simulator-in-the-rollout, and co-evolving simulator. It names hallucination drift as the shared unsolved failure, and observes that papers reporting world-model accuracy and those reporting agent reward are not measuring the same object. It is a literature synthesis, with no original experiments.

### Agentic Environment Engineering: A Survey of Environment Modeling, Synthesis, Evaluation, and Application (2606.12191, June 2026, Institute of Automation CAS and collaborators)
Weight: minor

The broadest map of the batch, organized around an environment lifecycle. Its section on environment evolution is directly relevant: neural-driven (self-play, world models), difficulty-driven (explicit signals such as accuracy, regret, curiosity versus implicit mechanisms), and scaling-driven. It usefully places PAIRED, ACCEL and POET beside RLVE, GenEnv and DreamGym, making the continuity with unsupervised environment design explicit. Co-evolution appears as an open direction, and the survey's own table shows that many LLM methods have no stated evolution criterion. No experiments.

### EvoCoT: Overcoming the Exploration Bottleneck in Reinforcement Learning for LLMs (2508.07809, August 2025, Peking University with Tsinghua and others)
Weight: supporting

Aimed at problems where all rollouts fail, with no teacher and no filtering of hard items. The model, told the correct answer, writes a derivation, which is kept if the model reaches that answer from question and derivation alone. Split on blank lines, it becomes a prefix for GRPO, with one step removed from the end at a time until the bare question remains. This descends from reverse curriculum generation, with R3 and AdaBack named as prefix antecedents that needed gold reasoning. Training targets only problems failed in all 8 rollouts.

On those previously failed training problems, R1-Qwen-1.5B improves 68.2 to 89.9 and Qwen2.5-7B 84.6 to 89.1, but Llama-3.1-8B and DeepSeek-Math-7B do not move or slip. The test-set gain is much smaller: +2.3 and +3.1 over GRPO for the two models that benefit, with equal step counts, and SFT on the same self-generated reasoning is far worse. Saturation arrives after one or two iterations. Seeds are not reported. The authors find about 10% of persistent failures are mislabeled answers, and that answer-conditioned generation can simply splice the given answer onto contradictory working, so the verification step is weak where it matters.

CORRECTION: the earlier survey recorded "no number seen"; numbers exist as above. The paper's introduction says +2.1 for the 1.5B model where Table 3 gives +3.1. EvoCoT also does not beat PRIME (53.5 vs 55.3 on 380K problems).

### RPO: Reinforcement Fine-Tuning with Partial Reasoning Optimization (2601.19404, January 2026, UCAS with Lenovo and others)
Weight: minor

An efficiency trick rather than a curriculum. Each question has one cached response, updated ε-greedily toward the best recent sample; the rollout keeps the cached response minus its last m tokens, m uniform up to L (300 to 800), so as little as 5% of the usual tokens are generated. Training time falls 90% at 1.5B and 72% at 7B. Quality is roughly neutral: without its added length-aware reward RPO loses up to 2 points; with it, the best result beats plain GRPO by 2.6 and 2.2. Only the main table uses three runs.

### DenoiseRL: Bootstrapping Reasoning Models to Recover from Noisy Prefixes (2605.28421, May 2026, Fudan and Shanghai Innovation Institute)
Weight: supporting

An inversion of prefix curricula: the prefix is not a hint but a trap. Wrong solutions from a small model (Qwen2.5-1.5B) are truncated and prepended to rollouts, prefix tokens are masked from the loss, and reward comes only from reaching the verified answer. It builds on PrefixRL's mechanics and on sample-level curriculum ideas. Each problem keeps its own prefix ratio, updated by ρ ← ρ + α(accuracy − 0.75) and clipped to [0, 0.5], rounded to whole lines; once a ratio's recent slope flattens the problem is retired and replaced, inheriting the batch's mean ratio. The controller holds accuracy within the target band 96.9% of the time, against 12 to 15% for fixed or batch-level control.

Gains are small: 1.9 to 2.6 average points over GRPO or DAPO at matched steps, with steps costing 1.37 times the wall-clock because responses grow from 974 to 1,843 tokens, so compute is not actually equal. Per-problem control beats fixed by about 2 points. Correct prefixes from the same small model perform worse than no prefix (36.6 vs 39.6), and small-model noise beats self-generated or random noise by under 2 points. ALFWorld shows larger gains, 80.7 to 96.3 seen and 79.9 to 88.1 unseen, with prefixes measured in environment steps and curricula per task category. Seeds are not reported, so the math margins are hard to separate from noise.

### Boundary-aware Curriculum: Curriculum Reinforcement Learning Can Incentivize Reasoning Capacity in LLMs Beyond the Base Model (2606.22317, June 2026, HKUST Guangzhou with NTU, Zhejiang and others)
Weight: supporting

A reply to the critique that RLVR only sharpens what the base model already has, built on a simple observation: with binary rewards, a group in which every rollout fails has zero normalized advantage and contributes no gradient. Each of three rounds samples 256 attempts per training problem under three decoding seeds and buckets problems by the first success index (Easy to Beyond, with Frontier 32 to 256). A teacher then writes structured traces for just 10 Frontier and 10 near-Beyond problems, used as a small SFT bridge, and standard GRPO is run on a difficulty range chosen by a stated principle; the actual ranges (one per round per model) are recorded per setting, so they look hand-picked.

Mean pass@256 rises 9.8 points over base across five models, while vanilla RLVR changes it by −0.5, and 226 of 538 base-unsolved test problems become solvable. The large-k evaluation is the strength. Against it, the vanilla mean is dominated by Llama's −15.0; excluding it vanilla averages about +3, and on Qwen3-8B vanilla already adds 14.1 (curriculum 17.0). On that model vanilla also beats curriculum on pass@1 (MATH500 46.2 vs 34.4). The text does not state the teacher's identity, training steps, or whether vanilla receives equal compute given three rounds plus teacher traces and 256-sample sweeps, and no training seeds are reported; AIME sets are 30 problems. The authors disclaim optimal curriculum selection. The mechanism diagnostic, Beyond shrinking across rounds, is measured on the training problems themselves.

## How these papers relate

Two lines run in parallel. The first concerns where experience comes from. TextArena and then AgentGym-RL and GEM (2025) standardized real, verifiable environments, and GEM exposed how much the usual single-action GRPO recipe gives up. AgentGym-RL contributed the crudest possible curriculum, horizon length on a fixed schedule. SimuRA treated a language model as a simulator for planning only. In autumn 2025, UI-Simulator and Early Experience moved that simulator into training, the first as synthetic data with mid-band task selection, the second by internalizing next-state prediction before RL. EnvSimBench then challenged the premise by measuring exact state fidelity and finding silent corruption, while Qwen-AgentWorld, in June 2026, reconciled the two views at scale: uncontrolled simulation adds little on tool tasks, simulation that deliberately withholds and perturbs can match reality on one benchmark, and prediction itself transfers. AEWM rejected observation prediction altogether, modeling decisions and keeping execution real. The surveys of June 2026 name the open problem as hallucination drift and link this to older environment-design work.

The second line works inside a single problem. EvoCoT used self-derived prefixes as shrinking hints, RPO used cached prefixes for speed, DenoiseRL used wrong prefixes with a per-problem accuracy controller, and the Boundary paper used pass@k to find where gradients vanish.

Collectively they suggest that difficulty must be tied to measured performance near an edge, and that the signal must stay verifiable. Unsettled are how much of each small gain survives equal compute and multiple seeds, since almost none report training seeds, and whether an open-ended simulator can stay faithful under on-policy exploration.
