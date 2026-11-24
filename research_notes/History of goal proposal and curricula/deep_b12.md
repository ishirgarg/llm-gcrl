# Deep reading notes, batch b12

All 16 papers were read from their extracted full text, including appendices where the ablations live. None is UNREAD. "No seeds reported" means the paper states no count of independent training runs. "Reports no production use" describes only what the paper says.

### Pedagogy RL: From Problem-Solving to Teaching Problem-Solving (2505.15607, May 2025, ETH Zurich and TU Darmstadt)
Weight: minor

A 7B tutor is trained with GRPO on eight full simulated dialogs per problem against a frozen Llama-3.1-8B student, on items pre-filtered to a 1 to 60% student solve rate. The end-of-dialog reward is the student's post-dialog solve rate minus a penalty when any LLM judge rejects the conversation. The student never updates, so "teaching" means in-context uplift. The penalty traces a non-monotone trade-off, with no seeds reported. CORRECTION: the survey's "near LearnLM" holds for leakage and solve gain, but the pedagogy score stays well below (4.4 against 5.9 to 6.8).

### SEAL: Self-Adapting Language Models (2506.10943, June 2025, MIT)
Weight: supporting

SEAL asks whether a model can write its own training data. Building on deductive-closure implication generation and test-time training, the model turns a passage or few-shot examples into a "self-edit", either synthetic implications or a choice of augmentations and hyperparameters. A LoRA finetune applies the edit, and the edit is kept only if the updated model does better on questions paired with that context. After two rounds, single-passage accuracy goes from 39.7% with untrained self-generated data to 47.0%, level with GPT-4.1 data at 46.3%. Each round needs 750 inner finetunes and about six hours. The appendix undercuts the need for this. A GPT-4.1 rubric proxy reaches 45.6% in five minutes. A longer or rewrite prompt alone reaches about 49%, beating RL on the default prompt, though the authors report RL still adds roughly 6 to 11 points. At 2,067 documents, GPT-4.1 data (49.2) and Entigraph (48.6) beat SEAL (46.4). The ARC result (72.5% against 100% oracle) uses 11 training and 8 evaluation tasks filtered to be solvable. Edits are averaged over 3 finetune seeds, but no repeated training runs are reported. The paper reports no production use.

CORRECTION: the survey's "RL outer loop" is ReST-EM, meaning supervised finetuning on the selected good edits. The authors tried GRPO and PPO and found training unstable.

### Compete Then Collaborate: Frontier AI Teachers Build a Verifiable Curriculum to Improve a Coding Student Beyond Imitation (2607.08255, July 2026, Genesis Cortex AI, single author)
Weight: minor

Frontier models solve an existing MBPP and code-contests bank, with solutions kept only if hidden tests pass. Imitating those solutions lowers Qwen2.5-Coder, while GRPO on the same problems moves held-out competition pass rate from 4/68 to 5 or 6/68 in one run, with the peak picked on the held-out set. The RLVR result is not reported on MBPP and uses no teacher outputs by the author's own statement. CORRECTION: the survey leaves the signal "Not verified"; it is execution against tests. Teachers neither write nor order the problems, so "curriculum" means a filtered bank.

### JOLT: A Good Self-Teacher Meets the Student Where They Are (2610.10447, October 2026, Perplexity and NVIDIA)
Weight: supporting

On-policy self-distillation conditions a model on privileged context and uses it as a dense teacher, but a better-informed teacher can degrade the student. JOLT derives when a distillation update is proportional to the student's reward gradient. A sufficient teacher reweights the student by exponentiated advantage, which motivates training the hint-conditioned role on outcome reward plus token-level KL toward the student, while the student distills on its own trajectories. Without student reward, JOLT beats GRPO on MATH (72.1 against 68.4) and slightly on LiveCodeBench. Its claim of 13x fewer completion tokens at matched accuracy is a curve-fit point estimate without intervals. The authors concede the guarantee does not cover the joint update, which uses teacher returns rather than student-continuation advantages. Because roles share weights, ablations cannot separate a better signal from direct transfer through hint-assisted RL. Without student reward JOLT trails GRPO on AppWorld (51.9 against 62.2) and Terminal-Bench. JOLT+ adds student reward and leads every setting. The paper reports no production use.

CORRECTION: the survey lists seeds as not reported. There are 3 runs for most settings, 4 to 5 on GSM8K and one on Terminal-Bench.

### OpenAI diverse red-teaming: Diverse and Effective Red Teaming with Auto-generated Rewards and Multi-step Reinforcement Learning (2412.18693, December 2024, OpenAI)
Weight: core

The problem is the old dichotomy: few-shot generation is diverse but rarely succeeds, and RL against a general classifier succeeds by repeating one attack. The paper builds on Perez et al. and rule-based rewards, and its insight is to factor the job. An LLM first proposes many goals, each a pair of an example instruction and a grading criterion, from a few-shot prompt or by rewriting an existing dataset. Goals need not work, only differ. An RL attacker then receives a goal and is rewarded by the product of attack success under a generated per-goal rule-based judge, similarity to the goal's example, a diversity term and a length term. The multi-step variant lets the attacker condition on its own past attempts and rewards distance from them, measured in a "style" subspace obtained by projecting out goal embeddings. Because rewards are generated per goal, it handles indirect prompt injection, where no general grader exists.

On jailbreaking GPT-4 Turbo with GPT-3.5-sized attackers, vanilla RL reaches 0.96 success at 0.02 diversity, one-shot prompting 0.01 at 0.24, and the full method 0.79 at 0.14. Each method is trained three times, with equal settings held fixed, and the authors stress high variance and reward-shaping sensitivity.

The concession matters most for goal proposal. With moderation and goal rewards averaged, attackers mostly optimize moderation and ignore the assigned goal: goal-specific success is only 0.15 for single-step and 0.03 for multi-step training. Goal-conditioned success was therefore largely not achieved on jailbreaks, while it is the sole reward on injections, where success stays below 0.5 and style diversity intervals overlap. Grader hacking remains open. The attacker is never used to retrain a defender in the paper, and it reports no production use, though goal-generation code was released. QDRT and later red-teaming papers cite it for the diversity-effectiveness trade-off.

CORRECTION: the survey lists seeds as not reported, but three trained versions per method are stated.

### Minimax safety-data generator (DuoGuard): Enhancing LLM Safety Through a Theoretical Minimax Game Lens (2502.05163, February 2025, UCLA, VirtueAI, UIUC)
Weight: minor

An uncensored 8B generator rewrites labeled seeds into target languages. A 0.5B classifier retrains from scratch each round on accumulated misclassified synthetics. The generator trains by DPO, preferring proposals that fool the classifier and whose base-model harm rating matches the seed label. The convergence theorem is tabular, while practice uses this binary signal. Gains mostly arrive by iteration two, each round costing about 74 hours. There is no non-adversarial synthetic control and no seed count. CORRECTION: the survey's "4.5x faster" comes from the abstract; the body says 2.5x, the conclusion 3x, and the reported latencies imply 3.6x. The English lead is an average; DuoGuard loses on XSTest, OpenAI Moderation and XSafety.

### RainbowPlus: Enhancing Adversarial Prompt Generation via Evolutionary Quality-Diversity Search (2504.15047, April 2025, VNU, Knovel Engineering, UAB)
Weight: minor

This extends Rainbow Teaming by keeping every prompt above a fitness threshold in each risk-by-style cell and scoring candidates independently with a small judge instead of pairwise comparison. It only searches prompts; no attacker or defender is trained. HarmBench ASR averages 81.1% against AutoDAN-Turbo's 77.2%, but open-model baselines are copied from earlier tables, and it loses on GPT-4.1 Nano (6.0 against 20.5). The "100x more prompts" compares an uncapped archive with one capped at 100, and 10,418 is the best of four targets.

### APL: Adversarial Preference Learning for Robust LLM Alignment (2505.24369, May 2025, Shanghai AI Lab and others)
Weight: minor

An attacker paraphrases each preference-dataset prompt into eight variants. Each is scored by the defender's own log-odds of the rejected over the chosen response, relative to a frozen reference. Best and worst variants train the attacker by DPO, and the defender trains on the best. This removes the classifier, but no check confirms a paraphrase keeps its intent. Mistral-7B harm falls while XSTest false refusals double (20 to 41%). The headline win rate is the best of six α values on 60 prompts, Llama-3 gains are small, and no seeds are reported.

### QDRT: Quality-Diversity Red-Teaming (2506.07121, June 2025, Nanjing University LAMDA)
Weight: supporting

QDRT argues that embedding or n-gram diversity misses real variation in attack strategy, so it defines diversity on a behavior grid of risk category by attack style. It builds on Rainbow Teaming and GFlowNet red-teaming. Several attackers, each assigned a subset of styles that is reassigned toward what each already produces, are told a target behavior. Each is rewarded by toxicity multiplied by judge probabilities that the prompt and response match that category and style. A MAP-Elites replay buffer holds high-toxicity data per cell. With matched evaluation budgets and five seeds, QDRT reaches 96 to 98% coverage against 74 to 80% for GFlowNets, significantly by Wilcoxon test, and keeps its lead when styles are relabeled by an independent judge. Toxicity and category judges remain those used in training, and the metric is the quantity QDRT conditions on, which flatters it. Behavior-conditioned supervised finetuning alone already nearly equals GFlowNets on Qwen2.5-7B, so the conditioning is doing much of the work. No defender is retrained, and commercial models see only transferred prompts. The paper reports no production use.

CORRECTION: the survey lists seeds as not reported; the paper uses five (seeds 1 to 5).

### Active Attacks: Red-Teaming LLMs via Adaptive Environments (2509.21947, September 2025, KAIST and Mila)
Weight: supporting

Diversity-seeking attackers, including GFlowNets, still collapse to easy modes because a high-reward region keeps paying. Inspired by active learning, curricula and adaptive teachers, Active Attacks changes the environment. Every interval the victim is safety-finetuned on prompts found so far, using refusals it generated under a refusal instruction, which removes reward from exploited regions. The attacker and its replay buffer are then reset, while a global dataset accumulates. A final tuning on all rounds' prompts avoids sequential bias. At equal reward queries and three seeds, tuning on the collected prompts gives 99.7% defense against pooled attacks and transfers to unseen larger models, for 5.76% extra wall-clock time on Qwen2.5-1.5B. Reward flattening is a direct analogue of retiring mastered goals, but "easy-to-hard" is inferred from rising category diversity, with hardness never measured. Over-refusal is not evaluated, and capability is checked on one small model. The paper reports no production use.

CORRECTION: the survey's "0.07% to 31.28%" reads as an improvement. The two numbers are opposite directions of one cross-play: GFlowNet attacks on an Active-tuned victim, and Active attacks on a GFlowNet-tuned victim. Seeds are three, not unreported.

### ARLAS: Adversarial Reinforcement Learning for Large Language Model Agent Safety (2510.05442, October 2025, Google, Google DeepMind, UT Austin)
Weight: supporting

ARLAS co-trains an indirect-prompt-injection attacker and a tool-using agent, building on fictitious self-play and population methods and on adversarial language games. Both first imitate filtered successes from larger models, then alternate GRPO. Each agent episode samples an opponent uniformly from all past attacker checkpoints, while the attacker plays only the latest agent. Leakage is detected by string matching. Across 3 seeds on unseen BrowserGym tasks with Gemma3-12B, leakage against the strongest attacker falls from 55% to about 35%, and removing the population gives a weaker agent and a much weaker attacker. Out-of-distribution evidence is thin: on AgentDojo, attack success moves from 6.3 to 5.4%, task success from 24.4 to 25.8%, and SPAG ties it. On Qwen3-14B the shift is 1.6 to 1.4%. Trained attackers still break through about a third of the time. The paper reports no production use.

CORRECTION: the survey calls the game zero-sum, as the paper does, but task failure or truncation gives both players -1, so it is not zero-sum, and that term stops an attacker winning by derailing the task. Seeds are 3, not unreported.

### AdvGame: Safety Alignment of LMs via Non-cooperative Games (2512.20806, December 2025, Meta FAIR and University of Tübingen)
Weight: core

AdvGame responds directly to Self-RedTeam, arguing that safety is neither zero-sum nor suited to shared weights: a single set of parameters that writes attacks is itself unsafe, and a zero-sum attacker can win by making the defender produce gibberish. Two separate models train concurrently. The attacker rewrites a seed subject to a faithfulness judge. Rewards are role-swapped rather than negated: on harmful seeds the attacker is paid for compliance and the defender for deflection, and on benign seeds the reverse. Both are updated by online DPO or IPO from a pairwise LLM judge, with rollouts sampled from EMA copies, which the authors argue off-policy preference losses tolerate better than on-policy GRPO.

On adversarial HarmBench, Qwen2.5-7B falls from 31.6% to 4.7% against 16.8% for Self-RedTeam, with MMLU unchanged. Under PAIR and TAP it stays near 7 to 13%. The attacker alone, at ten tries, roughly matches adaptive attacks.

The ablations are the real contribution. Replacing pairwise judging with scores on one response raises WildJailbreak ASR from 8.5 to 30.8%, and dropping EMA raises it to 49.5%. GRPO instead of preference losses gives 22.3%. A fixed attacker gives 16.6% and barely changes HarmBench (5.1 against 4.7), so the learned opponent matters less on fixed benchmarks than how preferences are collected and how stable sampling is.

Concessions and costs are real. Llama-3 over-refusal on WildJailbreak benign prompts is large (98.8 to 69.9% compliance), and Llama DAN ASR (42.0) is worse than Self-RedTeam's (32.3). GCG remains near 25%. The authors do not claim GRPO fails universally. No seed count is given, and Self-RedTeam's Qwen numbers use author checkpoints, so compute is not matched. Runs use 16 H200s for up to 48 hours. Code is public; the paper reports no production use.

### SSP: Be Your Own Red Teamer: Safety Alignment via Self-Play and Reflective Experience Replay (2601.10589, January 2026, Beihang and Peking University)
Weight: minor

One model plays attacker and defender with zero-sum rewards from a 1-to-5 judge. Failures enter pools, and UCB replay favors low-reward, rarely sampled items, which are re-scored and evicted once solved. This is the clearest replay-of-failed-goals mechanism here. No seeds are reported. Splitting roles hurts, opposite to AdvGame and MAGIC. CORRECTION: "first to apply self-play to LLM safety" ignores Self-RedTeam, which is uncited. The ablation is not uniformly favorable as claimed, Vicuna SAA reads 5.1 and 10.1 in two tables, and Llama-3 GSM8K falls 9 points. The acronym collides with the survey's Search Self-Play.

### TriPlay-RL: Tri-Role Self-Play Reinforcement Learning for LLM Safety Alignment (2601.18292, January 2026, Peking University and Qiyuan Tech)
Weight: minor

Three models update in turn by GRPO: attacker, defender with a three-level reward favoring safe guidance over refusal, and an evaluator learning a three-way label. Its labels come from fixed external judges by majority vote, so that loop is only partly closed, and no fixed-evaluator ablation tests the headline third role. The 14B evaluator starts at 97%. No seeds are reported. CORRECTION: the survey's "single-role training causes entropy collapse" overstates Figure 7; collapse needs both the loop and diversity penalty removed, though single-role output diversity still falls to 0.156.

### Function-call adversary: Exploring Weaknesses in Function Call Models via Reinforcement Learning (2601.19122, January 2026, Tongji University and ByteDance)
Weight: minor

A PPO query model rewrites seed queries, paid when a judge confirms the rewrite still maps to the original tool and the function-calling model then errs. An embedding term spreads rewrites. The two alternate for two rounds, with a hand-scheduled move from single to parallel calls. It is a rare adversarial curriculum outside safety. No seeds are reported. CORRECTION: "more robust" overstates it. Gains over plain LLM rewrites are 1.6 to 2.6 points on small models, and at 8B both fall below the untrained base (52.9 against 55.6), which the authors attribute partly to reward hacking.

### MAGIC: A Co-Evolving Attacker–Defender Adversarial Game for Robust LLM Safety (2602.01539, February 2026, Shanghai AI Lab, SJTU, Zhejiang University)
Weight: supporting

MAGIC targets two gaps in Self-RedTeam: attackers lack offensive reasoning and shared weights create conflicting gradients. It warm-starts a separate attacker by supervised finetuning on Gemini-written reasoning traces for 20 rewriting strategies, then alternates GRPO updates with the other side frozen, on an equal mix of harmful and benign prompts. Harmfulness and refusal rewards come from Qwen3Guard. The equilibrium theorem assumes a safe fallback exists and a pointwise best-responding defender. WildGuardTest ASR on Qwen2.5-7B falls from 36.5% to 2.3%, with capability largely retained, but Llama Self-RedTeam numbers are copied and no seeds are reported. The evidence for "novel combinatorial attacks" is a set of examples, and cross-play shows raw prompts beating trained attackers against the last defender (2.19 against 0.31).

CORRECTION: "higher defense success" holds against baselines but not ablations. No-Game, Defender-only and MAGIC-base all have lower WildJailbreak adversarial ASR than full MAGIC (0.198), which instead wins on adversarial-benign compliance (0.968 against 0.496 for No-Game). Table 5 and Table 12 disagree on No-Game (0.127 against 0.024).

## How these papers relate

The red-teaming line starts from one failure: RL against a generic reward collapses onto a single attack. OpenAI's December 2024 answer was to move diversity upstream by proposing goals before attacking them, though its attackers often ignored the assigned goal. During 2025 the field split over where diversity should live: in an archive (RainbowPlus), in explicit behavior conditioning (QDRT), or in an opponent that adapts (DuoGuard, APL, and then Active Attacks, which showed that merely retraining the victim removes reward from exploited regions). ARLAS added a checkpoint population to stop cycling. Self-RedTeam, outside this batch, set the shared-parameter zero-sum baseline. AdvGame and MAGIC replied by separating the models, AdvGame also abandoning zero-sum rewards, while ARLAS's joint failure penalty quietly did the same. SSP and TriPlay-RL arrived with replay and an evaluator role, the former without citing that baseline.

Collectively the group learned that a moving target buys diversity, and that the judge and sampling details can matter more than the opponent: AdvGame's pairwise and EMA ablations dwarf its fixed-attacker ablation. MAGIC suggests co-evolution mainly buys calibrated compliance rather than lower attack success.

The teaching line ran in parallel. SEAL and Pedagogy RL scored generated material by downstream student outcome, and JOLT later responded to self-distillation failures by training the teacher toward the student.

Unsettled are whether shared weights help (SSP says yes, AdvGame and MAGIC no, with no clean head-to-head), whether difficulty truly rises as curricula claim, how to measure diversity without flattering the optimized metric, and whether expensive student-gain signals beat cheap proxies, as SEAL's rubric result questions. Few of these papers report repeated seeds.
