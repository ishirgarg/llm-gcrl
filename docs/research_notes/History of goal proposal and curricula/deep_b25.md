# Deep reading notes, batch b25: agent post-training recipes (search, GUI, tool use, skills)

All sixteen papers in the batch were read from their extracted full text. Cards run chronologically. "Seeds" always means training seeds; most of these papers report repeated evaluation runs and say nothing about repeated training runs.

### R1-Searcher: Incentivizing the Search Capability in LLMs via Reinforcement Learning (2503.05592, March 2025, Renmin University and DataCanvas)
Weight: supporting

The authors want search behaviour learned by outcome-based RL alone, with no supervised cold start, building on Reinforce++ and the DeepSeek-R1 style of training. The two stages differ in both reward and data. Stage 1 uses only 350 medium questions, and its reward is 0.5 for making at least one retrieval plus 0.5 for correct format, with no answer term at all. Stage 2 uses about 8,100 medium and hard questions and rewards answer F1, with a −2 penalty for bad format. Difficulty is a pre-training label: how many rollouts Qwen2.5-7B-Instruct needs before it answers correctly (under 10 easy, 10 to 20 medium, over 20 hard). Easy questions are never used. Retrieved documents are masked from the loss. Replacing hard questions with medium ones under the same configuration lowers average cover-exact-match from 60.8 to 58.8 and shortens retrieval behaviour, which is the paper's one direct test of difficulty. Stage 1's necessity rests on an anecdote: Llama without it bypasses retrieval entirely. GRPO and Reinforce++ come out level. No seeds are reported, and the authors say they have "only employed simple data mixing" and name better curricula as future work.

CORRECTION: the survey's row lists no ablation; the paper does ablate training difficulty, and its "two-stage" design is a stage in data as well as in reward.

### Tool-Star: Empowering LLM-Brained Multi-Tool Reasoner via Reinforcement Learning (2505.16410, May 2025, Renmin University, BAAI, Kuaishou)
Weight: minor

"Difficulty-aware classification" is a one-time split on three samples per question, using whether direct reasoning and tool reasoning each succeed. About 54K questions that are solved directly or helped by tools go to supervised cold start; 10K that both modes fail go to GRPO. Ablations remove cold start (−7 to −12 points) or RL (−4 to −9), but never the split itself, so the curriculum claim is untested. Results average three trials.

### WebDancer: Towards Autonomous Information Seeking Agency (2505.22648, May 2025, Tongyi Lab)
Weight: supporting

Prompted by benchmarks whose questions need only two or three searches, WebDancer builds difficulty into the data. E2HQA starts from a SimpleQA-style question, picks an entity, searches for facts about it, and has GPT-4o rewrite the entity as an indirect description; repeating this n times deepens the question while preserving the answer. CrawlQA generates questions from recursively crawled sites. From 100K questions, rejection sampling (up to five attempts) with GPT-4o and QwQ plus a three-stage filter leaves 7,678 short-thought and 6,550 long-thought trajectories for supervised training. Questions without a surviving trajectory go to RL with DAPO, whose dynamic sampling discards prompts with accuracy 0 or 1; the reward is 0.9 LLM-judged answer plus 0.1 format. QwQ-32B reaches 51.5 on GAIA against 37.8 for untrained ReAct, but the RL step adds little on Pass@1 for this reasoning model, more for instruction models. RL without the supervised stage reaches only 5 per cent Pass@3. The filtered 6,550 trajectories beat the unfiltered 17,764. No experiment varies the rewrite depth n, difficulty never adapts to the learner, and no seeds are reported. MiroThinker's corpus later ingests WebDancer's questions.

### EXIF: Automated Skill Discovery for Language Agents through Exploration and Iterative Feedback (2506.04287, June 2025, KAIST)
Weight: supporting

Proposal-first task generation, the authors argue, invents infeasible tasks and ignores what the learner needs. So an explorer (Alice, GPT-4o or the learner's own model) acts with no goal beyond a persona or "survive", then labels each trajectory with an instruction after the fact; the learner (Bob) is supervised on those pairs. Alice then reads two successes and four failures from Bob's validation runs (or 20 Crafter rollouts) and writes natural-language feedback that conditions the next round of exploration. There is no RL anywhere. They place this after asymmetric self-play and LLM-defined curricula. On WebShop with Qwen2.5-7B and 1,000 trajectories each, feedback-guided EXIF reaches reward 52.6 against 42.1 for exploration without feedback and 38.6 for proposal-first. The text reports 85 and 70 per cent valid tasks for exploration-first against under 30 for proposal-first. Compute is equal for Qwen but not for Llama, where the baselines use 250 and 500 trajectories against 1,000. WebShop success stays low (12.4 and 7 per cent). Error bars are across evaluations, not training seeds. A same-model Alice nearly matches GPT-4o on WebShop.

CORRECTION: the survey says "ALFWorld-type environments"; the benchmarks are WebShop and Crafter.

### SPEAR: Self-imitation with Progressive Exploration for Agentic Reinforcement Learning (2509.22601, September 2025, Tencent Youtu)
Weight: supporting

Here the curriculum schedules loss terms rather than tasks. A tool-call intrinsic reward decays from 1 to 0 over 200 steps, while a self-imitation term warms up from 0 to 1 over 200 steps, both by cosine. The motivation is two observed failures: without tool reward, the agent abandons code after early errors, and with constant tool reward, turn counts inflate and accuracy falls. Self-imitation replays positive-advantage trajectories, recomputing advantage as reward minus the median of a FIFO of group baselines, and clips high-covariance tokens to slow entropy collapse. It extends classical self-imitation learning. On Qwen2.5-1.5B, GRPO goes from 72.8 to 88.9 on ALFWorld, but the authors' own stronger baseline Dr.BoT, which already filters low-variance groups RAGEN-style, leaves only +1.4 at 7B. Ablations undercut the two-part story in places: at 7B on ALFWorld, self-imitation alone (90.6) beats the full recipe (85.2), and on AIME24 self-imitation alone slightly hurts. The authors concede the schedule is prior-based and may not suit all tasks. No seeds are reported. Code and checkpoints are public.

### MiroThinker: Pushing the Performance Boundaries of Open-Source Research Agents (2511.11793, November 2025, MiroMind)
Weight: minor

A three-stage recipe (supervised, DPO, GRPO) on synthetic multi-hop questions built by following hyperlinks and obfuscating facts. There is no curriculum; RL lifts the 30B model 8 to 10 points and deepens interaction. The 600 tool calls and 256K context are evaluation limits, and a recency filter that hides old tool outputs makes them feasible. Trajectory curation removes environment-failure successes and trivially wrong failures. Weights are open; authors concede redundant tool calls.

### MAI-UI: Real-World Centric Foundation GUI Agents (2512.22047, December 2025, Tongyi Lab)
Weight: supporting

This is a production-shaped mobile-agent recipe on Qwen3-VL: supervised training from a self-evolving corpus, then online GRPO over up to 512 Android containers. Corpus generation expands seed tasks by changing parameters (L1) or core objects (L2), and an LLM judge keeps the correct prefix of failed trajectories. The RL task distribution is an explicit automatic curriculum: tasks are binned by the current policy's pass@K into frontier (0 to 25 per cent), exploration, near-mastery and exploitation (75 to 100), and sampling shifts from easy to hard as success rises, although the mixture proportions are not published. Rewards combine a verifier or an LLM judge (83 per cent agreement with humans) with a repetition penalty, and groups with no success are topped up from a replay buffer of the last eight successes per task. On the 8B model, plain GRPO adds 1.8 points to supervised 64.7, while the enhanced recipe adds 6.0; curriculum, penalty and replay are only tested together, so the curriculum's share is unknown. Raising the training budget from 15 to 50 steps gives +4.3, and from 32 to 512 environments +5.2, the latter a compute difference. No seeds are reported.

CORRECTION: the survey's shared row describes this paper as self-evolving trajectory production; it also has a pass@K-stratified online curriculum, the most concrete one in the GUI group.

### EvoCUA: Evolving Computer Use Agents via Learning from Scalable Synthetic Experience (2601.15876, January 2026, Meituan and collaborators)
Weight: supporting

EvoCUA replaces static imitation with synthetic tasks whose reward is executable. A vision-language "task architect" samples role, capability and resources from a taxonomy, then writes an instruction together with validator code; both are run in a sandbox, and errors are fed back until they pass. A reference agent, a reward model and manual spot checks filter false positives, and three decontamination passes remove benchmark overlap. The objective is written as a task distribution conditioned on the current policy, but the implemented adaptation is dynamic compute budgeting: each task receives the smallest rollout budget meeting a pass@k threshold, so solved tasks are pruned and boundary tasks get more samples, with extra synthesis for weak domains. Training is rejection fine-tuning with step-level denoising, then step-level DPO at the first functionally equivalent state where a failure diverges from a reference. Cumulative ablation on 32B gives +4.84 for the action space, +2.62 cold start, +3.13 rejection sampling, +3.21 DPO and +1.90 for a second cycle; synthesis and budgeting are not ablated. The headline 56.7 at 50 steps compares against OpenCUA-72B's 45.0 at 100. Online RL is only preliminary, and the "on-policy imperative" is stated as a hypothesis. No seeds are reported. Weights are public.

### AReaL-SEA: From Self-Evolving Synthetic Data to Verifiable-Reward RL (2601.22607, January 2026, Tsinghua and Eigen AI)
Weight: supporting

Multi-turn dialogue agents need tasks, private user information, and a checkable end state. A meta-planner writes many synthesis and evaluation plan pairs; each stream synthesizes tasks, verifies them, rolls them out with a simulated user, verifies the trajectory, and blames failures on the task or on the execution. A reflection agent then rewrites both plans. Adaptation is therefore to the generator's own failures, not to the learner. Executable per-instance checkers give binary rewards for GRPO. On Airline supervised training with Qwen3-30B, the full system gives 56.0 pass^1, against 52.0 for human-engineered data, 50.0 without validators, 44.0 without self-evolution, and 42.5 with four plans rather than 64. Two RL findings matter: fine-tuning the user simulator separates 95.6 from a degraded 75.6 on Telecom, and removing all-pass and all-fail tasks moves pass^1 from 65.0 to 70.5 and pass^4 from 40 to 52. Doubling batch size from 256 to 512 also helps. No seeds are reported. Code and data are public.

CORRECTION: the paper's system is AReaL-SEA, built on an early version of EigenData. The filtering ablation was run on Qwen3-30B-A3B-2507, not on the 235B model that gives the 73.0 headline.

### UI-Voyager: A Self-Evolving GUI Agent Learning via Failed Experience (2603.24533, March 2026, Tencent Hunyuan)
Weight: minor

Rejection fine-tuning on perturbed task templates, retraining each round on new tasks, takes Qwen3-VL-4B to 73.2; GRPO and PPO from the base need about 175 steps to match one round. Fork-point self-distillation then finds states shared by successful and failed peers by image similarity and trains the successful action into the failed context, reaching 81.0 where GRPO and PPO plateau at 76. Training uses randomized variants of the benchmark's own templates, baselines come from other papers, and the "64 seeds" are evaluation runs.

### SKILL0: In-Context Agentic Reinforcement Learning for Skill Internalization (2604.02268, April 2026, Zhejiang University and Meituan)
Weight: supporting

Skills retrieved at inference cost tokens and leave the model unchanged, so SKILL0 gives them during training rollouts and removes them by the end. The curriculum is scaffold withdrawal: a skill budget decays linearly over three stages ([6,3,0] on ALFWorld). Every ten steps each skill file is scored on its matched validation subtask, with and without it; files with no benefit are dropped, and the rest ranked by gain. Ablations are informative. Keeping all skills collapses by 12.3 points when skills are removed at test, random selection reaches only 62.9 against 87.9, and no filtering reaches 78.9. Helpfulness rises and then falls toward zero, as hoped. Gains over plain text GRPO are smaller than the headline, and at 7B the method ties skill-augmented SkillRL (89.8 and 89.9). The helpfulness evaluations are extra rollouts not counted in training steps, and the initial skill bank is inherited from SkillRL. No seeds are reported.

CORRECTION: the survey's "+9.7 ALFWorld, +10.1 WebShop over RL baseline" is against AgentOCR, a rendered-image RL baseline, at 3B. Against text GRPO the ALFWorld gain is +8.0.

### RAGEN-2: Reasoning Collapse in Agentic RL (2604.06268, April 2026, Northwestern and collaborators)
Weight: core

Practitioners watch entropy to judge reasoning health, but entropy only measures diversity within one input. RAGEN-2 decomposes marginal entropy into conditional entropy and mutual information between input and reasoning, and names the failure in which reasoning stays varied but stops depending on the input "template collapse". It builds on the group's RAGEN testbed and its defaults. An in-batch proxy cross-scores every reasoning trace against every prompt, using quantities already computed in training. Across sweeps of regularizers and filters, the best MI proxy has Spearman +0.39 with final performance, and entropy measures −0.11 to −0.14.

The explanation is signal-to-noise: task gradient norm is bounded by the square root of within-prompt reward variance, while KL and entropy gradients stay flat across variance buckets, so low-variance prompts yield updates dominated by input-agnostic regularization. The intervention keeps, by cumulative variance mass, the prompts with highest variance before each update. With rollouts fixed at 128, filtering is compute-neutral in generation and cuts step time by 26 to 41 per cent. Note that "top-p 0.9" can retain only about 3.2 of 8 prompts.

The strongest evidence is causal rather than correlational: training only on the highest-variance quartile of prompts gives 21.1 on Sokoban, against 10.7 and 11.0 for the two lowest. Prompt-level filtering (23.6) beats trajectory-level filtering (16.8) and no filter (12.9). In the appendix, filtering on variance beats filtering on reward sum, entropy, or length. The paper also marks its own boundary: when variance is homogeneous across prompts (Std/Mean 0.33 on FrozenLake), filtering costs five points, and at 80 to 100 per cent environmental noise the advantage disappears. Authors concede it needs per-task tuning and may narrow exploration. Seeds are not stated.

Gains are largest on Sokoban and, in the vision-language runs, FrozenLake, and near zero on already-saturated Countdown. The filter's mechanism is DAPO's all-or-nothing filter generalized to a continuous knob, as the authors say.

CORRECTION: the survey summarizes the ablation as "consistently improves". Table 4 has negative cells (FrozenLake GRPO −3.0, Sokoban Dr. GRPO −0.4, others), although every row's average improves. The "monotonic" quartile claim is not strictly true of performance (Q3 10.7, Q4 11.0). Numeric filtering results in the extracted text cover Sokoban, FrozenLake, MetaMathQA and Countdown only; no web, search or code filter result is tabulated, despite the abstract and the survey's "web, code".

### KG-path SSP: Knowledge-Graph Paths as Intermediate Supervision for Self-Evolving Search Agents (2605.05702, May 2026, Xiaohongshu)
Weight: supporting

Search Self-Play's proposer starts from an isolated answer entity, and only 8.3 per cent of its early questions pass SSP's own validity check; its solver gets only a binary reward. This paper reuses one artifact for both problems. An LLM walks Wikidata from a seed to produce a target path and distractor branches, giving the proposer relational context. The path's intermediate entities become waypoints: a wrong but well-formed solver trajectory earns partial credit of 0.3 times its group-normalized coverage in the thinking text, while correct answers always get full reward. The proposer's reward stays SSP's. Under matched seeds, epochs and rollout budget, all configurations improve on SSP on average, from 44.9 to 49.4 on Qwen2.5-7B-Base but only 0.6 to 0.8 on search-specialized agents. A control swaps in the KG's answer entities without the rest and scores slightly below SSP, ruling out an easier answer distribution. Coverage correlates only weakly with correctness (Spearman 0.16). On Qwen3-8B the incremental gains are 0.3 from KG context and 0.9 from waypoints, with standard deviation 0.1 to 0.2 across repeated runs of unstated count. The literal "curriculum", sorting subgraphs largest first, adds 0.2 to 0.3 and is kept as a default.

### SkillRise: Agentic Reinforcement Learning for Cross-Task Skill Evolution (2607.26784, July 2026, Zhejiang University, NUS, Meituan and others)
Weight: minor

One policy solves related tasks in sequence and rewrites a skill document between them; curation is rewarded by discounted later-task outcomes, solving by the current one. With equal plays per update, it leads GiGPO by 2.3 to 8.5 points. No seeds. The no-curation variant keeps the ordering, so nothing tests the ordering itself.

CORRECTION: the survey's "not stated" signal is static environment metadata, such as attribute count in WebShop, not learner performance.

### SESA: Self-Evolving Search Agents that Pose, Solve, and Remember (2607.29468, July 2026, UCAS, Peking University and collaborators)
Weight: minor

SESA adds a solver-only skill bank to SSP: failures near the frontier are distilled by an external model into deduplicated skills that later rollouts retrieve. The proposer is rewarded by 4p(1−p) of solver success, with a penalty at 0 and 1. Over SSP it adds 1.2 to 3.2 points; on two Qwen3 models, 1.8 to 2.2 of that survives without memory at test. Removing frontier shaping costs 2.2 on one model. No seeds; distillation compute is uncounted.

CORRECTION: the survey's shared row gives SSP reward as the signal; SESA replaces SSP's 1−success proposer reward with this bell-shaped one.

### RMSWeb: Reflection, Failure-Mode Mining, and Salvage-DS for Web Agent Reinforcement Learning (2608.00335, July 2026, Microsoft and Southeast University)
Weight: supporting

After strong supervised training, most states are routine and group-relative updates can be misleading. RMSWeb mines same-task success and failure pairs for the last state-aligned divergence supported by an LLM-assigned failure mode, reducing over 150K steps to 4.5K critical states. Training is offline: sampled actions are scored against the verified action on a 1.0, 0.7, 0.3, 0 scale. A group enters GRPO only if it has reward spread and at least one competent action; rejected groups receive supervised loss on the action tokens alone, teaching hard states and anchoring mastered ones. On the 8B model the full recipe beats running RL on the full corpus by 2.0, 5.7 and 4.8 points, and beats DAPO on the same mined data by 1.5, 3.8 and 3.0. Logs show competence rejections falling from 31 to 21 per cent while spread rejections rise from 32 to 44, so the fixed set moves from hard to mastered. Reflection during data collection shortens solved tasks by 13 to 20 per cent but leaves accuracy unchanged on two of three benchmarks. The authors concede the offline proxy cannot credit valid alternatives. RL seeds are not stated; scores are three evaluation runs on the live web.

CORRECTION: the survey's "+2.4 to 7.7 over SFT" merges two ranges; the paper gives 2.4 to 7.0 at 8B and 1.2 to 7.7 at 32B.

## How these papers relate

In spring 2025, R1-Searcher and Tool-Star treated difficulty as a label computed once from pre-training rollouts, and WebDancer built it into data through iterative obfuscation. EXIF, also 2025, moved the question to validity: derive tasks from what actually happened, then steer exploration with the learner's failures. SPEAR showed that a schedule need not concern tasks at all.

From late 2025 the lessons split into two lines. GUI and dialogue recipes (MAI-UI, EvoCUA, AReaL-SEA) made executable or verifier-backed tasks the norm and used pass@k to allocate rollouts. RAGEN-2 then supplied a mechanism for why low-variance prompts are harmful, turning DAPO's all-or-nothing filter into a graded one. RMSWeb, starting from DAPO and without citing RAGEN-2, argued separately that rejected groups should still teach rather than be discarded. UI-Voyager took EvoCUA's fork points between successful and failed peers and replaced its external model with image similarity. The self-play line continued from SSP: KG-path SSP repaired proposer validity and sparse solver reward, SESA reshaped the proposer toward intermediate success. SKILL0 and SkillRise made context, not tasks, the thing scheduled or evolved.

Collectively, the group learned that verifiable or grounded tasks, supervised warm starts and removal of uninformative groups matter more reliably than ordering. Where explicit ordering is isolated, as in KG-path's sorting, the effect is tiny; where it is bundled, as in MAI-UI and SkillRise, it is unmeasured. Unsettled are whether adaptive task distributions beat good filtering at equal compute, whether results survive multiple training seeds, which almost no paper reports, and whether offline proxies can stand in for online rewards.
