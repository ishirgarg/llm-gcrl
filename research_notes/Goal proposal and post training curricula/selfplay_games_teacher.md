# Asymmetric self-play, game self-play, RL-trained teachers, adversarial proposers, and open-ended goal generation in LLM training (census to 7 November 2026)

Scope: methods where one agent or model generates tasks, goals, prompts, environments, or opponents for another, outside plain math and code proposer–solver loops (those belong to another researcher). Methods already described in the earlier census ([goal_selection_curricula_census.md](../../../goal-conditioned-rl-survey-18547f/research_notes/Goal%20conditioned%20RL%20for%20LLMs%20expanded/goal_selection_curricula_census.md)) appear only as "(in census)" lines that add a missing field.

## Read depth, sources, and coverage limits

### Takeaway
I identified about 85 relevant methods, 60 of them new relative to the earlier census. Seven papers were read through long extracts of the full text. Most of the rest were read at abstract depth through one Semantic Scholar batch query. No paper was read cover to cover.

### Cited Findings
**Read-depth tags used below**
- **[Summ]**: a model-written extract of the arXiv HTML full text, covering roughly the first 100K characters, answering targeted questions. Applies to SPIRAL, eva, SPAG, Self-RedTeam, Rainbow Teaming, MARSHAL, and Self-Challenging.
- **[Abs]**: the abstract, from the Semantic Scholar batch API.
- **[Snip]**: a search-engine summary or snippet only. This is the weakest tier.
- **[Known]**: a classic paper cited from prior knowledge, with its arXiv ID, and not re-read in this session.

**How the list was built**
- Semantic Scholar citation lists of SPIRAL (110 citing papers), SPAG (127), Self-RedTeam (48), RLT (14), OMNI (75), OMNI-EPIC (88), Rainbow Teaming (261), and MAGELLAN (9), filtered by title keywords. The eva citation list returned HTTP 429 on every retry.
- About 20 web searches on game self-play, debate, red-teaming co-evolution, teachers, and open-endedness.
- Two Semantic Scholar batch abstract queries covering 138 IDs.

**Coverage limits**
- The arXiv API returned HTTP 429 on its first request, so I used Semantic Scholar for abstracts.
- eva's citers were not mined. Creator–solver alignment work after eva is therefore under-covered, and was found only through web search.
- Red-teaming is a huge literature. I kept only methods where the generated attacks train a defender, or where the attacker is RL-trained in a way that transfers to curriculum design. Pure jailbreak attacks are excluded.

### Inferences
- Treat [Abs] and [Snip] numbers as the authors' own claims. None of the new methods has an independent reproduction that I could find.

### Gaps
- Within this session I could not reach OpenReview reviews, which might contain reviewer-run reproductions.

## Census table (all methods, grouped)

### Takeaway
The table is grouped by what gets generated. "Seeds" is "n.r." when the extract or abstract reported no seed count. For [Abs] rows, "n.r." means only that I did not see one. The "Countdown fit" column is my judgment for GRPO or PPO on Tunix with vLLM. Here "cheap" means one policy with role prompts and no inner training loop, and "costly" means a second trained model or a student retrained per teacher update.

### Cited Findings

**A. Game self-play: the opponent is a copy of the policy**

| Method | Generated | Signal | Base model and headline | Seeds | Reported pitfall | Code / replication | Countdown fit | Read |
|---|---|---|---|---|---|---|---|---|
| [SPAG, 2404.10642](https://arxiv.org/abs/2404.10642) | Opponent (Adversarial Taboo attacker and defender) | Win/loss; offline ReST-style RL on winning episodes | LLaMA-2-7B: reasoning geometric mean 49.17 base, 51.20 after GPT-4 imitation, 52.58 after 3 SPAG epochs. Baichuan-2-13B: 54.21 to 56.75 | n.r. | Needs GPT-4 imitation data first; Alpaca SFT mixed in; MMLU slightly declined on Baichuan | [Linear95/SPAG](https://github.com/Linear95/SPAG); no independent reproduction found | Moderate: offline, word-game specific; no natural Countdown analogue | Summ |
| SPIRAL (in census) [2506.24119](https://arxiv.org/abs/2506.24119) | Opponent | Zero-sum win rate; role-conditioned advantage estimation (RAE) | Adds: Qwen3-4B-Base average 34.0, Kuhn only 43.4, multi-game 44.5 ± 0.5 over 3 seeds (14, 42, 100); 8×H100, ~25 h, 400 steps, 8,192-token cap | 3 | Thinking collapse without RAE; fixed opponents fall below base (see Q3) | [spiral-rl/spiral](https://github.com/spiral-rl/spiral); ICLR 2026; extended by MARSHAL, Stratagem, GameSmith; no independent replication | Moderate: RAE is a per-role baseline, trivial to add to GRPO; needs multi-turn rollouts | Summ |
| [MARSHAL, 2510.15414](https://arxiv.org/abs/2510.15414) | Opponent and partner (competitive and cooperative games) | Game return; turn-level advantage; per-role normalization | Qwen3-4B: +28.7% Leduc, +22.9% Simple Hanabi (held out); inside multi-agent systems up to +10.0% AIME, +7.6% GPQA-D | n.r. (1000 eval games) | RAE swap drops Mini Hanabi 54.33 to 24.93; fixed-opponent specialist scores 0.00 on other games | [thu-nics/MARSHAL](https://github.com/thu-nics/MARSHAL); ICLR 2026 | Same as SPIRAL; 8×H100, 200 steps | Summ |
| [Stratagem, 2604.17696](https://arxiv.org/abs/2604.17696) | Opponent (SPIRAL games) | Win/loss times a GPT-4-judged "transferability coefficient" plus an "evolution reward" | Gains on math, general reasoning, and code; strongest on competition math | n.r. | LLM-judge modulation adds a hacking surface | ACL 2026 | Costly: per-trajectory GPT-4 judge | Abs, Snip |
| GameSmith (in census) [2610.13995](https://arxiv.org/abs/2610.13995) | Games (LLM-synthesized) plus opponent | Seed-paired replay verification; CRAB advantage | Nothing new to add; see census | | | | | |
| LURE (in census) [2608.21871](https://arxiv.org/abs/2608.21871) | Evader places tasks on difficulty axis | Capture-frontier reward peaking at 50% capture | Adds: the evader learns placement, not a rejection band | n.r. | | | High: a 50%-peaked proposer reward over Countdown difficulty knobs | Abs |
| [Vision-Zero, 2509.25541](https://arxiv.org/abs/2509.25541) | Opponent ("Who Is the Spy" from arbitrary images) | Game outcome; Iterative-SPO alternates self-play and RLVR | VLM; state-of-the-art claims on reasoning, chart QA, and vision tasks | n.r. | Self-play-only training plateaus, hence the alternation | [wangqinsi1/Vision-Zero](https://github.com/wangqinsi1/Vision-Zero) | Low (VLM) | Abs |
| [OMAR, 2602.03109](https://arxiv.org/abs/2602.03109) | All conversation roles | Social goals (SOTOPIA, Werewolf); hierarchical turn/token advantages | Emergent empathy, persuasion | n.r. | Reward hacking acknowledged | | Low | Abs |
| [SCO-PAL, 2510.16761](https://arxiv.org/abs/2510.16761) | Opponent choice study | Step-level policy optimization | Self-play beats fixed opponents of several levels; 54.76% win rate vs GPT-4 over 6 games | n.r. | Opponent selection matters | | Low | Abs |
| [MaKTO, 2501.14225](https://arxiv.org/abs/2501.14225) | Diverse model opponents (Werewolf) | KTO on desirable/undesirable gameplay | 61% average win rate in 9-player Werewolf; 60% vs experts | n.r. | | | Low | Abs |
| [Strat-Reasoner, 2605.04906](https://arxiv.org/abs/2605.04906) | Other agents' reasoning (recursive) | Centralized CoT comparison plus hybrid group advantage | +22.1% average across multi-agent games | n.r. | Non-stationarity of other agents | [code](https://github.com/ydhe1012/Strat-Reasoner) | Low | Abs |
| [EpiAgent, 2610.40227](https://arxiv.org/abs/2610.40227) | Opponent | Intrinsic belief-prediction reward plus game reward | Beats prompting and RL baselines | n.r. | | | Low | Abs |
| [Digital Red Queen, 2601.03335](https://arxiv.org/abs/2601.03335) (Sakana) | New Core War warrior beating all previous ones | Win against archive (LLM-driven evolution, no weight training) | Warriors become more general vs held-out human warriors | Several independent runs | Runs converge to one general strategy | [SakanaAI/drq](https://github.com/SakanaAI/drq) | Idea only: "beat the whole archive" opponent sampling | Abs |
| [Playpen, 2504.08590](https://arxiv.org/abs/2504.08590) | Dialogue-game partner | Game score; SFT, DPO, GRPO compared | Llama-3.1-8B-Instruct: GRPO balanced gains; SFT hurts other skills | n.r. | SFT imitation degrades other skills | Released | Low | Abs |
| [GameTalk, 2601.16276](https://arxiv.org/abs/2601.16276) | Conversation partner | Whole-conversation reward; GRPO, DPO, STaR | DPO strongest | n.r. | | | Low | Abs |
| [Codenames RLVR, 2605.27832](https://arxiv.org/abs/2605.27832) | Game partner | Verifiable game outcome | Qwen3-1.7B, 4B, 8B: 8B gains creativity on 8 of 10; small models trade creativity for reasoning | n.r. | Scale-dependent precision–diversity tradeoff | | Low | Abs |
| [Negotiation RLVR, 2604.09855](https://arxiv.org/abs/2604.09855) | Fixed regulated seller (not self-play) | Economic surplus plus budget constraint | 30B buyer beats frontier models 10x larger | n.r. | Four-phase strategy including deadlock | | Low | Abs |
| [Small-model sellers, 2610.06204](https://arxiv.org/abs/2610.06204) | Frontier-model buyers in training pool | Programmatic utility; GRPO | Gemma 4, 2.3B to 31B: gain +0.001 at 2.3B to +0.078 at 31B at one learning rate | 1 per size | LR sensitivity; gains concentrate on an evaluation buyer from the training family | | Useful caution on LR and eval opponents | Abs |
| [Social-deduction RFT, 2610.04261](https://arxiv.org/abs/2610.04261) | Hidden-role game players | Terminal win/loss vs behavior-specific rewards | Win/loss alone does not reliably teach social deduction | n.r. | Terminal outcome too sparse and noisy | | Caution | Abs |
| [LocusRL, 2610.04441](https://arxiv.org/abs/2610.04441) | Diagnostics for LLM-shaped rewards in games | Connect Four, Leduc, Goofspiel | Sign-reversed dense oracle 2.8% win rate vs 57.2% terminal-only | 10 and 3 seeds | Seed-dependent reversal of intervention effects | | Caution on seeds | Abs |
| [Dialogue-game transfer, 2608.23969](https://arxiv.org/abs/2608.23969) | None (transfer study, clembench) | Task-transfer graph | Visuospatial games transfer best; task vectors miss transfer | n.r. | | | Caution | Abs |
| [CAST, 2607.25308](https://arxiv.org/abs/2607.25308) | Solver as turn-level teacher (not a generator) | Solver value change as advantage | Beats baselines on Sokoban, Minesweeper, Rush Hour | n.r. | | [code](https://github.com/Wloner0809/CAST) | High analogue: a Countdown solver's reachable-target value as dense credit | Abs |

**B. Debate, prover–verifier, and generator–critic games (the adversary generates errors or arguments)**

| Method | Generated | Signal | Base model and headline | Seeds | Reported pitfall | Code / replication | Countdown fit | Read |
|---|---|---|---|---|---|---|---|---|
| [Prover–Verifier Games, 2407.13692](https://arxiv.org/abs/2407.13692) (OpenAI) | Sneaky prover makes wrong solutions that fool a verifier | Verifier acceptance | GSM-level math; helpful prover accuracy and verifier robustness rise; human checkers improve on helpful outputs | n.r. | Optimizing correctness alone lowers legibility | | Moderate: sneaky expressions vs a small checker | Abs |
| [Debate self-play, 2409.16636](https://arxiv.org/abs/2409.16636) | Opposing debater | Judge verdict (DPO) | Long-context QA: judges more accurate on debate-trained models; no such effect for consultancy | n.r. | | | Low | Abs |
| [Debate vs RLAIF, 2608.17776](https://arxiv.org/abs/2608.17776) | Critic arguments against the generator | Weaker LLM judge | Gemini 2.5 Flash-class policy, Flash Lite judge: RLAIF baseline hacks judge; debate keeps judge accurate (45% of performance gap recovered) | n.r. | Unconstrained critic hacks the judge; a 150-word critique limit fixes it | | Relevant only if an LLM judge is added | Abs |
| [SPC, 2504.19162](https://arxiv.org/abs/2504.19162) | Sneaky erroneous reasoning steps | Win/loss vs critic | ProcessBench 70.8 to 77.7 | n.r. | | NeurIPS 2025 | Moderate | Abs |
| [Critic-Discernment Game, 2506.22920](https://arxiv.org/abs/2506.22920) | Helpful or misleading critiques | Prover keeps correct answers, fixes wrong ones | Gains on math, error detection, self-correction | n.r. | | ICML 2025 | Moderate | Abs |
| [Generative Adversarial Reasoner, 2512.16917](https://arxiv.org/abs/2512.16917) | Discriminator judgments on reasoning slices | Adversarial RL | AIME24: R1-Distill-Qwen-7B 54.0 to 61.3; R1-Distill-Llama-8B 43.7 to 53.7 | n.r. | | ICLR 2026 | Costly | Abs |
| [Hallucination Self-Play, 2607.07993](https://arxiv.org/abs/2607.07993) | Hard-to-detect hallucinations | Detector as reward (RLAIF) | Small model matches advanced LLMs on RAGTruth, LLM-AggreFact | n.r. | | [code](https://github.com/maybenotime/Hallucination_Self-Play) | Low | Abs |
| [MAPoRL, 2502.18439](https://arxiv.org/abs/2502.18439) | Peer discussion turns | Verifier on answer and discussion | Co-training beats single-agent training; generalizes to unseen domains | n.r. | Training individual LLMs alone does not produce collaboration | ACL 2025 | Low | Abs |
| [SDRL, 2601.22297](https://arxiv.org/abs/2601.22297) | Self-generated debate context | RLVR on first- and second-turn answers | Improves multi-agent debate and single-model reasoning | n.r. | | | Moderate: cheap, single policy | Abs |
| [Negotiation for collective agency, 2603.10476](https://arxiv.org/abs/2603.10476) | Opposing persona and moral-dilemma prompts | GRPO with external LLM reward model | Conflict resolution improves; CA alignment comparable | n.r. | | | Low | Abs |

**C. Alignment asymmetric self-play: generated prompts for preference or RL training**

| Method | Generated | Signal | Base model and headline | Seeds | Reported pitfall | Code / replication | Countdown fit | Read |
|---|---|---|---|---|---|---|---|---|
| eva (in census) [2411.00062](https://arxiv.org/abs/2411.00062) | Prompts (evolved by rewriting) | Adds: informativeness proxy A*min = max minus min reward over sampled responses; creator is a non-parametric sampler-plus-evolver, not trained | Adds: MT-Bench 8.66 to 8.90; AlpacaEval 2 LC changes small (DPO 55.01 to 55.35); ablation: random evolving 57.5, reward variance 54.8, default 60.1 Arena-Hard | None reported (single-point results) | Fixed RM sees OOD prompts; regret proxy biased and high-variance | No public code found; no independent replication found | High: a prioritized buffer scored by group reward range, with a programmatic mutator | Summ |
| [Two-player alignment game (GPO), 2406.10977](https://arxiv.org/abs/2406.10977) | Prompts exposing the defender's weakness | Reward model; Nash-equilibrium convergence proof | Safety: better generalization for both agents | n.r. | | EMNLP 2024 | Moderate | Abs |
| [SynPO, 2410.06961](https://arxiv.org/abs/2410.06961) | Prompts from a trained self-prompt generator (keyword-seeded) | Response improver makes chosen responses | Llama3-8B, Mistral-7B: over 22.1% win-rate gain on AlpacaEval 2 and Arena-Hard after 4 iterations; +3.2 to 5.0 Open LLM Leaderboard | n.r. | | ICLR 2025 | Low (preference, not verifiable) | Abs |
| [Self-Rewarding LMs, 2401.10020](https://arxiv.org/abs/2401.10020) | New prompts via few-shot generation; self-judged rewards | LLM-as-judge on itself; iterative DPO | Llama 2 70B beats Claude 2, Gemini Pro, GPT-4 0613 on AlpacaEval 2.0 after 3 iterations | n.r. | | | Low | Abs |
| [POP, 2604.20051](https://arxiv.org/abs/2604.20051) | Question, answer, and rubric from pretraining text | Self-written rubric | Qwen-2.5-7B base and instruct improve on healthcare QA, creative writing, instruction following | n.r. | Corpus grounding needed against reward hacking and mode collapse | | Low | Abs |
| [RRI, 2610.21040](https://arxiv.org/abs/2610.21040) | Task plus rubric; an adversary writes a rubric-gaming answer that is used to repair the rubric | Repaired rubric | HealthBench Professional +10.9 (9B), +12.4 (27B) over generate-only | n.r. | Solvers exploit naive model-written rubrics | | Low | Abs |
| [SCOPE, 2605.31433](https://arxiv.org/abs/2605.31433) | Document-grounded open-ended tasks | Frozen initial model writes rubrics and grades | Three 7–8B models: up to +10.4 on 8 open-ended benchmarks; +13.8 held-out short QA | n.r. | Co-evolving Challenger needed; rubric quality is the bottleneck | | Low | Abs |
| [LLM-as-a-Tutor, 2607.04412](https://arxiv.org/abs/2607.04412) | Atomic constraints appended to prompts judged non-challenging | Pairwise examiner detects no quality variance among rollouts | Beats rubric-adaptive and prompt-rewrite baselines on 3 instruction-following benchmarks | n.r. | Static prompts leave the judge with no discriminative signal | | High analogue: append a constraint to a solved Countdown goal (for example "use all numbers" or "no division") | Abs |
| [TeaMs-RL, 2403.08694](https://arxiv.org/abs/2403.08694) | Instruction dataset (RL-trained instructor) | Diversity-oriented rules | 5.73% of baseline's external queries | n.r. | | [SafeRL-Lab/TeaMs-RL](https://github.com/SafeRL-Lab/TeaMs-RL) | Low | Abs |
| [TPAW, 2605.09922](https://arxiv.org/abs/2605.09922) | Opponents = historical checkpoints (prompts fixed) | Team self-play with adaptive weights | Beats self-play baselines | n.r. | Shrinking chosen/rejected gap over iterations | [code](https://github.com/lab-klc/TPAW) | Low | Abs |
| Excluded (prompts fixed): [SPIN, 2401.01335](https://arxiv.org/abs/2401.01335), [SPPO, 2405.00675](https://arxiv.org/abs/2405.00675), [NLHF, 2312.00886](https://arxiv.org/abs/2312.00886) | Opponent response policy only | Preference game | Listed only to mark the boundary | | | | | Abs |

**D. Teachers that generate data or explanations, trained on a student-derived signal**

| Method | Generated | Signal | Base model and headline | Seeds | Reported pitfall | Code / replication | Countdown fit | Read |
|---|---|---|---|---|---|---|---|---|
| RLT (in census) [2506.08388](https://arxiv.org/abs/2506.08388) | Explanations given question and answer | Student log-likelihood of solution plus a logical-leap penalty | Adds: NeurIPS 2025; 2026 follow-up JOLT ([2610.10447](https://arxiv.org/abs/2610.10447)) | n.r. | | [SakanaAI/RLT](https://github.com/SakanaAI/RLT); only 14 citers in Semantic Scholar; no independent replication found | Moderate: a dense reward, but needs a student forward pass per explanation | Abs |
| [JOLT, 2610.10447](https://arxiv.org/abs/2610.10447) | Privileged self-teacher guidance | Outcome reward plus KL toward the student (derived condition for the teacher update to align with the student gradient) | Gains on math, code, tool use, terminal | n.r. | A stronger privileged teacher can degrade the student by using shortcuts | | High: one policy, privileged context such as a known solution expression | Abs |
| SOAR (in census) [2601.18778](https://arxiv.org/abs/2601.18778) | Problems | Student gain on hard set | Adds: ICML 2026 poster ([icml.cc](https://icml.cc/virtual/2026/poster/65098)); costly because several students train per teacher reward ([project page](https://ssundaram21.github.io/soar/)) | | | | Costly | Snip |
| [Montessori-Instruct, 2410.14208](https://arxiv.org/abs/2410.14208) | Instruction data | Local data influence on the student becomes DPO preferences for the teacher | Llama3-8B-Instruct teacher, Llama3-8B student: +18.35% AlpacaEval, +46.24% MT-Bench relative; beats GPT-4o-generated data | n.r. | | [cxcscmu/Montessori-Instruct](https://github.com/cxcscmu/Montessori-Instruct); ICLR 2025 | Costly: per-sample influence needs student gradient steps | Abs |
| [SEAL, 2506.10943](https://arxiv.org/abs/2506.10943) | Self-edits (own finetuning data and update directives) | Downstream performance after the SFT update (RL outer loop) | Knowledge incorporation, few-shot generalization | n.r. | | [site](https://jyopari.github.io/posts/seal) | Costly: inner SFT per sample | Abs |
| [DataEnvGym, 2410.06215](https://arxiv.org/abs/2410.06215) | Data-generation plans (teacher agent) | Student error and skill feedback per iteration | Testbed; 4 domains | n.r. | | ICLR 2025 | Testbed only | Abs |
| [LLM2LLM, 2403.15042](https://arxiv.org/abs/2403.15042) | Augmented examples from student errors (SFT) | Student wrong answers | Llama-2-7B: GSM8K +24.2% low-data | n.r. | | [code](https://github.com/SqueezeAILab/LLM2LLM) | High analogue: mutate failed Countdown goals | Abs |
| [Pedagogy RL, 2505.15607](https://arxiv.org/abs/2505.15607) | Tutoring turns (not tasks) | Simulated-student solve rate plus pedagogy | 7B tutor near LearnLM | n.r. | | EMNLP 2025 | Out of scope (adjacent) | Abs |
| [Compete Then Collaborate, 2607.08255](https://arxiv.org/abs/2607.08255) | Verifiable coding curriculum from frontier teachers | Not verified | Coding student beyond imitation | | | | Code (other researcher) | Snip |

**E. Adversarial proposers and red-teaming curricula (the attacker's outputs train the defender)**

| Method | Generated | Signal | Base model and headline | Seeds | Reported pitfall | Code / replication | Countdown fit | Read |
|---|---|---|---|---|---|---|---|---|
| [Rainbow Teaming, 2402.16822](https://arxiv.org/abs/2402.16822) | Prompts in a MAP-Elites archive (10 risk × 10 style) | Pairwise judge (Llama 2 70B) | Llama 2-chat 7B: ASR 92% (GPT-4 judge); after safety tuning on 1,200 archive prompts, held-out ASR 0.92 to 0.003; GSM8K 0.224 to 0.219; MMLU 0.412 to 0.405; re-run against tuned model 39% | 3 (mean ± s.e.) | Score-based judge gets hacked; without the similarity filter self-BLEU 0.79 vs 0.42 | No official code; extended by Ruby, Ferret, RainbowPlus, QDRT | High: QD archive over Countdown descriptors with a programmatic mutator | Summ |
| [Ruby Teaming, 2406.11654](https://arxiv.org/abs/2406.11654) | Archive plus memory dimension | Judge | ASR 74%, 20% above baseline | n.r. | | | Same | Abs |
| [Ferret, 2408.10701](https://arxiv.org/abs/2408.10701) | Multiple mutations per step, scored | Reward model, Llama Guard, or judge | ASR 95%, 46% above Rainbow Teaming | n.r. | | [code](https://github.com/declare-lab/ferret) | Same | Abs |
| [RainbowPlus, 2504.15047](https://arxiv.org/abs/2504.15047) | Multi-element archive | Fitness over many prompts | HarmBench ASR 81.1% average over 12 LLMs; 10,418 vs 100 unique prompts | n.r. | | [code](https://github.com/knoveleng/rainbowplus) | Same | Abs |
| [QDRT, 2506.07121](https://arxiv.org/abs/2506.07121) | Several behavior-conditioned RL attackers | Judge plus behavioral replay buffer | More diverse and effective attacks vs GPT-2 to GPT-5-Chat | n.r. | Embedding or word diversity misses strategy variation | [code](https://github.com/lamda-bbo/QDRT) | Moderate | Abs |
| [CRT, 2402.19464](https://arxiv.org/abs/2402.19464) | RL red-team prompts | Toxicity plus novelty (curiosity) bonus | More coverage vs RL red-teaming on LLaMA2 | n.r. | Plain RL red-teaming yields few distinct cases | [code](https://github.com/Improbable-AI/curiosity_redteam); ICLR 2024 | High: novelty bonus for a proposer | Abs |
| [GFlowNet red-teaming, 2405.18540](https://arxiv.org/abs/2405.18540) | Attack prompts (GFlowNet sampling, then smoothing) | Toxicity classifier | Safety-tuned targets robust to other RL attackers | n.r. | RL attackers mode-collapse even with novelty terms | ICLR 2025 | Moderate | Abs |
| [Active Attacks, 2509.21947](https://arxiv.org/abs/2509.21947) | Attack prompts; the victim is periodically safety-tuned | Toxicity classifier; exploited regions lose reward | Cross-attack success vs GFlowNets 0.07% to 31.28% at +6% compute | n.r. | Diversity-seeking RL collapses to a few modes | [code](https://github.com/dbsxodud-11/active_attacks) | High analogue: retrain the solver, so mastered goal regions stop paying the proposer | Abs |
| [OpenAI diverse red-teaming, 2412.18693](https://arxiv.org/abs/2412.18693) | LLM-generated attack goals, then RL attacks per goal | Rule-based per-goal rewards plus a multi-step diversity reward | More diverse, effective attacks | n.r. | Methods usually get diversity or effectiveness, not both | | Moderate: two-stage goal-then-instance generation | Abs |
| [MART, 2311.07689](https://arxiv.org/abs/2311.07689) | Adversarial prompts over rounds | Safety RM; target fine-tuned per round | Violation rate down up to 84.7% after 4 rounds; helpfulness stable | n.r. | | NAACL 2024 | Low | Abs |
| [RTG / GRTS, 2310.00322](https://arxiv.org/abs/2310.00322) | Multi-round red-team population | Approximate Nash equilibrium with diversity | Mitigates mode collapse | n.r. | Mode collapse without population | TPAMI | Low | Abs |
| [Self-RedTeam, 2506.07468](https://arxiv.org/abs/2506.07468) | Attacks and defenses from one shared policy | WildGuard-7B labels; Re++ with per-role advantage normalization | Qwen2.5-3B/7B/14B, Llama-3.1-8B: ASR relative reduction 36.43% over 11 benchmarks; +17.8% SBERT attack diversity | 3 runs, 95% CI (some figures) | Attacker-only: 86.3% of attacks one tactic; no-CoT over-refusal; Llama AlpacaEval 24.74 to 21.41 | [mickelliu/selfplay-redteaming](https://github.com/mickelliu/selfplay-redteaming); ICML 2026 per search | High: one policy, two role prompts, per-role baselines | Summ |
| [SSP, 2601.10589](https://arxiv.org/abs/2601.10589) | Jailbreaks and refusals, one model | Reward plus UCB experience replay of low-reward cases | Beats static adversarial datasets | n.r. | Fixed external attackers overfit | ACL 2026 | High: UCB replay of failed goals | Abs |
| [MAGIC, 2602.01539](https://arxiv.org/abs/2602.01539) | Deceptive rewrites (separate attacker) | Defender refusal | Higher defense success, helpfulness kept; novel combinatorial attacks | n.r. | | [BattleWen/MAGIC](https://github.com/BattleWen/MAGIC) | Moderate | Abs |
| [TriPlay-RL, 2601.18292](https://arxiv.org/abs/2601.18292) | Attacker, defender, and co-evolving evaluator | Evaluator judgments | Attacker +20 to 50% effectiveness; defender +10 to 30% safety | n.r. | Single-role training causes entropy collapse | ACL 2026; Qihoo360 code | Moderate | Abs, Snip |
| [AdvGame, 2512.20806](https://arxiv.org/abs/2512.20806) (Meta FAIR) | Attacker and Defender, non-zero-sum | Pairwise preference reward | Shifts the safety–utility Pareto frontier; attacker reusable as red-teamer | n.r. | Pointwise scores invite reward hacking | [facebookresearch/advgame](https://github.com/facebookresearch/advgame) | Moderate | Abs |
| [GRPO attack–defend, 2606.09701](https://arxiv.org/abs/2606.09701) | Single- and multi-turn attacks; alternating co-training | Multiple LLM-judge channels via GDPO | Effective transferable attacks; competitive defender safety | n.r. | GRPO collapses attacker diversity | | Directly relevant warning for GRPO proposers | Abs |
| [Anchored Bipolicy Self-Play, 2605.08427](https://arxiv.org/abs/2605.08427) | Attacks vs defenses from separate LoRAs on a frozen base | Zero-sum | Qwen2.5-3B/7B/14B-IT: safer than shared-parameter self-play | n.r. | Shared parameters collapse to self-consistency; equilibria include always-refuse | | High: LoRA roles on one base | Abs |
| [GPT-Red, 2607.26115](https://arxiv.org/abs/2607.26115) (OpenAI) | Prompt-injection attacks vs a population of defenders | Attack success in realistic environments | Breaks models up to GPT-5.5; used to train GPT-5.6 | n.r. | | Industrial scale; no code | Idea only | Abs |
| [ARLAS, 2510.05442](https://arxiv.org/abs/2510.05442) | Indirect prompt injections | Zero-sum; agent defends against all past attacker checkpoints | BrowserGym, AgentDojo: lower ASR, higher task success | n.r. | Cyclic learning without a population | | Moderate: past-checkpoint pool | Abs |
| [AgentSafeEvo, 2610.19422](https://arxiv.org/abs/2610.19422) | Adversarial agent tasks | Learnability weighting by within-task defender reward variability | Robustness up, capability kept | n.r. | | | High: variance weighting is GRPO-native | Abs |
| [PIA, 2605.01899](https://arxiv.org/abs/2605.01899) | Persona-lineage attacks | Lineage credit propagation | Lower persona-jailbreak ASR | n.r. | | [code](https://github.com/JiajiaLi-1130/PIA) | Low | Abs |
| [PASP, 2610.15449](https://arxiv.org/abs/2610.15449) | Intent-preserving evasions | Intent-invariance reward | Adaptive ASR down 73.71% and 74.49% | n.r. | | | Low | Abs |
| Minimax safety-data generator, [2502.05163](https://arxiv.org/abs/2502.05163) | Multilingual safety data | Classifier loss (minimax) | Small classifier ~10% above SOTA in English, 4.5x faster | n.r. | | | Low | Abs |
| [Function-call adversary, 2601.19122](https://arxiv.org/abs/2601.19122) | Adversarial tool-use queries | Zero-sum alternating training | More robust function calling | n.r. | | | Moderate | Abs |
| [APL, 2505.24369](https://arxiv.org/abs/2505.24369) | Input-specific adversarial variants | Model's own preference probabilities | Mistral-7B: harmful outputs 5.88% to 0.43%; MT-Bench 6.59 vs 6.78 | n.r. | | ACL 2025 | Low | Abs |
| [SEAS, 2408.02632](https://arxiv.org/abs/2408.02632), [AdvPrompter, 2404.16873](https://arxiv.org/abs/2404.16873) | Adversarial prompts or suffixes, then target training | Attack success | Robustness gains | n.r. | | | Low | Abs |
| [Peer Pressure / PRPO, 2610.24896](https://arxiv.org/abs/2610.24896) | Exploit-bearing repository edits vs reviewer (LoRA populations) | Execution-verified; credit against same-role peers under matched conditions | 7B reviewer 64.8% balanced accuracy, +5.5 over SFT; jailbreak ASR 36.0% to 4.6% | n.r. | | | High idea: a peer-relative baseline over matched goals | Abs |

**F. Agents whose tasks are proposed by an LLM (web, GUI, tool use, search)**

| Method | Generated | Signal | Base model and headline | Seeds | Reported pitfall | Code / replication | Countdown fit | Read |
|---|---|---|---|---|---|---|---|---|
| [WebRL, 2411.02337](https://arxiv.org/abs/2411.02337) | New web tasks from failed attempts | Outcome reward model | WebArena-Lite: Llama-3.1-8B 4.8% to 42.4%; GLM-4-9B 6.1% to 43% | n.r. | Policy drift addressed with KL | ICLR 2025 | High analogue: mutate failures | Abs |
| [PAE, 2412.13194](https://arxiv.org/abs/2412.13194) | Tasks from site names or demos | VLM success evaluator; filtered BC | About 50% relative zero-shot gain (30% in an earlier version, per search) | n.r. | Ambiguous or impossible tasks (critique by SCA) | [site](https://yanqval.github.io/PAE/); ICML 2025 | Low | Abs, Snip |
| [Self-Challenging (SCA), 2506.01716](https://arxiv.org/abs/2506.01716) | Code-as-Task: instruction, verifier, example solution, failure cases | Verifier 0/1; rejection fine-tuning main, PPO/GRPO compared | Llama-3.1-8B: 4-env Pass@1 12.0 to 23.5 vs PAE 12.9 | 4 trials | Only 5.2% of Retail tasks survive the full filter; poorly tuned GRPO collapsed to 0% | NeurIPS 2025 | High: Countdown needs only "a solution exists", checked by exhaustive search | Summ |
| [ZeroGUI, 2505.23762](https://arxiv.org/abs/2505.23762) | GUI goals from current screen | VLM reward estimation; 2-stage online RL | UI-TARS-7B +14% relative OSWorld; Aguvis-7B +63% | n.r. | | [OpenGVLab/ZeroGUI](https://github.com/OpenGVLab/ZeroGUI) | Low | Abs |
| [ACuRL, 2602.10356](https://arxiv.org/abs/2602.10356) | Curriculum tasks from exploration and previous-iteration feedback | CUAJudge (93% human agreement) | +3 to 29% absolute on target environments | n.r. | | | Low | Abs |
| [Search Self-Play, 2510.18821](https://arxiv.org/abs/2510.18821) | Deep-search queries with answers | RAG check that the query is answerable from gathered docs | Uniform gains, from scratch and continued RL | n.r. | | [Qwen-Applications/SSP](https://github.com/Qwen-Applications/SSP); ICLR 2026 | Moderate: "answerable given the proposer's own evidence" is a validity gate | Abs |
| [π-Play, 2604.14054](https://arxiv.org/abs/2604.14054) | Tasks plus question construction path | Self-distillation with the construction path as privileged context | Beats supervised search agents; 2–3x efficiency over self-play | n.r. | Sparse-reward self-play is inefficient | [code](https://github.com/zhyaoch/pi-play) | High: the generator's construction path (target built from numbers) is a free privileged hint | Abs |
| [ASL, 2510.14253](https://arxiv.org/abs/2510.14253) | Prompts (trained generator) | Co-evolving generative RM | Beats Search-R1, which plateaus | n.r. | Frozen GRM leads to reward hacking | [code](https://github.com/forangel2014/Towards-Agentic-Self-Learning) | Low (Countdown has an exact verifier) | Abs |
| [Skill Self-Play, 2607.22529](https://arxiv.org/abs/2607.22529) | Skill-conditioned tasks | Execution feedback via skill controller | Tool use and reasoning gains | n.r. | Open-ended generation lacks reliable verification | [code](https://github.com/Qwen-Applications/skill-self-play) | Moderate | Abs |
| [AgentEvolver, 2511.10395](https://arxiv.org/abs/2511.10395) | Curiosity-driven tasks (self-questioning) | Environment reward plus attribution | "Preliminary" efficiency gains | n.r. | | | Low | Abs |
| [Environment Duels, 2610.30116](https://arxiv.org/abs/2610.30116) | Environments with privileged hints | Hint lift: solvers fail without, pass with | 9 frontier models: best solvers are not best authors; hint lift predicts RL benefit (Qwen3.8-27B) | n.r. | | [code](https://github.com/LLM-Duels/EnvDuels) | High: hint lift as a proposer reward | Abs |

**G. Open-endedness, interestingness, and autotelic goal generation**

| Method | Generated | Signal | Base model and headline | Seeds | Reported pitfall | Code / replication | Countdown fit | Read |
|---|---|---|---|---|---|---|---|---|
| [OMNI, 2306.01711](https://arxiv.org/abs/2306.01711) | Next task choice (from a task set) | Learning progress filtered by FM-judged interestingness | RL agent (not LLM) beats uniform and LP-only | n.r. | Learnable but boring variants flood LP-only | ICLR 2024 | Moderate: LLM-judged "interesting" filter over Countdown families | Abs |
| [OMNI-EPIC, 2405.15568](https://arxiv.org/abs/2405.15568) | Environment and reward code | FM interestingness plus learnability; archive of successes and failures | RL agents in simulation | n.r. | Compile errors handled by up to 5 retries (per search) | ICLR 2025 | Low (RL agent) | Abs |
| [ELLM, 2302.06692](https://arxiv.org/abs/2302.06692) | Goals suggested from state description | Reward for achieving LLM-suggested goals | Crafter, Housekeep: better common-sense coverage | n.r. | | ICML 2023 | Low | Abs |
| LMA3 (in census) [2305.12487](https://arxiv.org/abs/2305.12487) | Goals, decompositions, reward functions | | Nothing new to add | | | | | |
| MAGELLAN (in census) [2502.07709](https://arxiv.org/abs/2502.07709) | Goal choice (LP over goal embeddings) | | Adds: ICML 2025; reused as the goal sampler in [HERAKLES, 2508.14751](https://arxiv.org/abs/2508.14751) | | | Only 9 citers | High: LP over Countdown goal features | Abs |
| [HERAKLES, 2508.14751](https://arxiv.org/abs/2508.14751) | Subgoals chosen by LLM high-level policy | Low-level achievability; MAGELLAN sampler | Skill compilation in open-ended environments | n.r. | | | Low | Abs |
| [LLM-informed curriculum, 2610.04604](https://arxiv.org/abs/2610.04604) | Task choice | Online LP plus LLM estimates of downstream benefit and current learnability | Craftax, 256 textual goals: strongest when targeting single tasks | n.r. | Gains vary by learner's transfer mechanism | | Moderate | Abs |
| [EnvGen, 2403.12014](https://arxiv.org/abs/2403.12014) | Environment configurations | Agent's per-skill weakness fed back to the LLM | Small RL agent beats GPT-4 agent in Crafter with ~4 LLM calls total | n.r. | | | High analogue: an LLM reads per-bucket Countdown accuracy and edits generator knobs, ~4 calls per run | Abs |
| [COvolve, 2603.28386](https://arxiv.org/abs/2603.28386) | Environments and policies as code | Zero-sum; mixed-strategy Nash meta-policy to avoid forgetting | Increasing complexity in driving, mazes, navigation | n.r. | Forgetting earlier environments | GECCO 2026 | Low | Abs |
| [SimWorld Studio, 2605.09423](https://arxiv.org/abs/2605.09423) | 3D environments (coding agent) | Agent performance near capability frontier | +18 success over fixed environments | n.r. | | | Low | Abs |
| [Adaptive env. generation, 2602.06366](https://arxiv.org/abs/2602.06366) | Environment edits | Fine-grained performance feedback | Proof of concept | n.r. | Open-loop generation gives trivially easy environments | | Low | Abs |
| [ATLAS, 2511.12706](https://arxiv.org/abs/2511.12706) | Task–level pairs (UED) | Solvability and challenge | Beats random sampling in Minigrid | n.r. | Random pairs often unsolvable | AAAI | High analogue: joint target and numbers generation | Abs |
| [VIP, 2607.08193](https://arxiv.org/abs/2607.08193) | Curriculum recommendations from policy videos | VLM judgment | Beats scalar scores on SMAC | n.r. | | | Low | Abs |
| [ACES, 2310.10692](https://arxiv.org/abs/2310.10692) | Programming puzzles over LLM-labeled skill descriptors | Difficulty plus descriptor diversity | 3x harder than benchmarks | n.r. | | | Moderate: semantic descriptors as archive cells | Abs |
| [ACD, 2502.07577](https://arxiv.org/abs/2502.07577) | Open-ended probe tasks (evaluation only) | Scientist model proposes; self-evaluates | Thousands of tasks; high human agreement | n.r. | | [code](https://github.com/conglu1997/ACD) | Evaluation only | Abs |
| [Open-ended agent study, 2510.14548](https://arxiv.org/abs/2510.14548) | Own tasks (ReAct agent) | None (qualitative) | | | Repetitive task generation; prompt-sensitive | | Caution | Abs |
| [LLM goal selection vs humans, 2603.03295](https://arxiv.org/abs/2603.03295) | Goal choice | | 5 models exploit one solution; humans explore | | | | Caution | Abs |
| Theory: [interestingness as compression progress, 2605.14831](https://arxiv.org/abs/2605.14831); [information-theoretic open-endedness, 2606.08369](https://arxiv.org/abs/2606.08369) | | | | | | | | Abs |

**H. Classic ancestors: one line each, with which LLM methods borrow from them**
- Asymmetric self-play (Alice proposes by acting, Bob repeats or reverses), [1703.05407](https://arxiv.org/abs/1703.05407) [Known]. Borrowed by eva and LSP in name. Its "reachable because Alice just did it" guarantee reappears in Search Self-Play (answerable from the proposer's own evidence) and in Explorer-Zero and State2State (in census).
- Goal GAN, [1705.06366](https://arxiv.org/abs/1705.06366) [Known]. Its "goals of intermediate difficulty" label is the ancestor of every 50%-peaked proposer reward: LURE, AZR, and R-Zero.
- POET and Enhanced POET, [1901.01753](https://arxiv.org/abs/1901.01753) [Known]. Its environment–agent pairs with transfer appear only in spirit in GameSmith, COvolve, and SimWorld Studio. No LLM paper found does POET-style transfer between pairs.
- PAIRED, [2012.02096](https://arxiv.org/abs/2012.02096) [Known]. Its regret game is named by eva and Frontier Learning. True protagonist–antagonist regret is absent in LLM work. The closest structure is a population of LoRA roles (Anchored Bipolicy, PRPO).
- PLR, [2010.03934](https://arxiv.org/abs/2010.03934), and ACCEL, [2203.01302](https://arxiv.org/abs/2203.01302) [Known]. Their prioritized buffer and editing reappear in eva's generative buffer and Frontier Learning (in census).
- AMIGo, [2006.12122](https://arxiv.org/abs/2006.12122) [Known]. Its teacher is rewarded when a goal is reached after a threshold number of steps. That is a learned-difficulty teacher like SOAR's, but rewarded by difficulty, not by student gain.
- Learning to Teach, [1805.03643](https://arxiv.org/abs/1805.03643), and Teacher–Student Curriculum Learning, [1707.00183](https://arxiv.org/abs/1707.00183) [Known]. These RL teachers select data. Their LLM descendants that generate data are Montessori-Instruct, SOAR, and RLT.
- ALP-GMM, [1910.07224](https://arxiv.org/abs/1910.07224) [Known]. Its absolute learning progress over continuous parameters is borrowed by MAGELLAN (over embeddings) and by OMNI.
- Deal or No Deal negotiation self-play, [1706.05125](https://arxiv.org/abs/1706.05125) [Known]. It is the ancestor of the negotiation and dialogue-game RL rows. It also documented that self-play language drifts from English, which is why SPAG and others mix in SFT or imitation.
- OpenAI asymmetric self-play for robot manipulation, [2101.04882](https://arxiv.org/abs/2101.04882) [Known]. Its Alice/Bob goal-setting with behavior cloning of Alice's demonstrations is mirrored by π-Play's use of the construction path as privileged supervision.

### Inferences
- Groups A, B, and E dominate 2025–2026 output. Group C (prompt-generating alignment) has stayed small since eva. Most of its 2026 activity moved to rubric-based open-ended self-play (POP, SCOPE, RRI).

### Gaps
- Several rows lack base-model or number details because only the abstract was read: Stratagem, OMAR, MAGIC, SSP, and TriPlay.
- I could not confirm the venue of Self-RedTeam beyond a search summary saying ICML 2026.

## Key Question 1: What is generated, and what signal drives the generator?

### Takeaway
There are six generator signals: zero-sum win rate (opponent is self), regret or reward range (eva), student improvement (SOAR, Montessori, RLT, SEAL), a solvability-peaked difficulty (LURE, Environment Duels' hint lift), novelty or diversity (CRT, Rainbow archive, QDRT), and LLM-judged interestingness (OMNI, Stratagem). In practice, the most robust designs combine a hard validity gate with a difficulty or novelty signal.

### Cited Findings
- **Opponent as curriculum (win rate).** SPIRAL frames continuously improving self-opponents as "an automatic curriculum of stronger opponents" — [SPIRAL](https://arxiv.org/abs/2506.24119). MARSHAL extends this to cooperative games — [MARSHAL](https://arxiv.org/abs/2510.15414). Digital Red Queen requires each new warrior to beat all previous ones — [DRQ](https://arxiv.org/abs/2601.03335).
- **Regret proxy for prompts.** eva's creator scores prompts by the range between best and worst sampled response rewards (A*min). It is a non-parametric sampler and evolver, not a trained policy, and "differentiable creator policies" are listed as future work — [eva](https://arxiv.org/abs/2411.00062) [Summ].
- **Weakness-exposing prompts.** In GPO the adversarial agent generates prompts that expose the defensive agent's weaknesses, with a Nash-equilibrium convergence argument — [2406.10977](https://arxiv.org/abs/2406.10977).
- **No variance among rollouts.** LLM-as-a-Tutor detects prompts whose rollouts show no quality variance and appends atomic constraints, which raises difficulty monotonically — [LLM-as-a-Tutor](https://arxiv.org/abs/2607.04412).
- **Student improvement (bilevel).**
  - Montessori-Instruct turns local data influence on the student into DPO preferences for the teacher — [Montessori-Instruct](https://arxiv.org/abs/2410.14208).
  - SEAL rewards self-edits by post-update downstream performance — [SEAL](https://arxiv.org/abs/2506.10943).
  - RLT rewards explanations by the student's likelihood of the known solution — [RLT](https://arxiv.org/abs/2506.08388).
  - JOLT derives a condition under which the teacher's distillation update is a positive multiple of the student's reward gradient, and approximates it with outcome reward plus KL toward the student — [JOLT](https://arxiv.org/abs/2610.10447).
- **Solvability-peaked difficulty.**
  - LURE's evader reward peaks at 50% capture — [LURE](https://arxiv.org/abs/2608.21871).
  - Environment Duels rewards environments that capable solvers fail without a hint and pass with it. The learner's hint lift tracks how much training on those environments helps held-out benchmarks — [Environment Duels](https://arxiv.org/abs/2610.30116).
  - AgentSafeEvo weights tasks by within-task defender reward variability — [AgentSafeEvo](https://arxiv.org/abs/2610.19422).
- **Novelty and diversity.**
  - CRT adds a curiosity (novelty) bonus to red-team RL — [CRT](https://arxiv.org/abs/2402.19464).
  - Rainbow Teaming uses a MAP-Elites archive over risk category × attack style with a pairwise judge — [Rainbow Teaming](https://arxiv.org/abs/2402.16822).
  - QDRT trains several behavior-conditioned attackers — [QDRT](https://arxiv.org/abs/2506.07121).
  - The OpenAI method first generates diverse goals with an LLM, then trains an RL attacker per goal with a multi-step "different from past attempts" reward — [2412.18693](https://arxiv.org/abs/2412.18693).
- **Moving victim as curriculum.** Active Attacks periodically safety-tunes the victim, so exploited regions stop paying and an easy-to-hard exploration curriculum emerges — [Active Attacks](https://arxiv.org/abs/2509.21947).
- **Interestingness judged by an LLM.**
  - OMNI filters learning-progress tasks by FM-judged interestingness — [OMNI](https://arxiv.org/abs/2306.01711).
  - OMNI-EPIC generates environment and reward code that is "learnable and interesting" — [OMNI-EPIC](https://arxiv.org/abs/2405.15568).
  - Stratagem uses GPT-4 to score how abstract and transferable a game trajectory's reasoning is — [Stratagem](https://arxiv.org/abs/2604.17696), [Snip summary](https://www.themoonlight.io/review/stratagem-learning-transferable-reasoning-via-trajectory-modulated-game-self-play).
- **Validity gates.**
  - Self-Challenging's Code-as-Task keeps a task only if an example solution passes its verifier and failure cases fail — [SCA](https://arxiv.org/abs/2506.01716) [Summ].
  - Search Self-Play keeps a query only if RAG over the proposer's own retrieved documents answers it — [SSP](https://arxiv.org/abs/2510.18821).
  - "Survive or Collapse" (a math/code paper, flagged here only for its pitfall finding) reports that a strict data gate is sufficient for self-play stability under every reward variant tested, while no reward variant suffices without the gate — [2605.22217](https://arxiv.org/abs/2605.22217).
- **Weakness feedback to a prompted LLM.** EnvGen feeds per-skill performance to an LLM that edits environment configurations, using about 4 LLM calls in total — [EnvGen](https://arxiv.org/abs/2403.12014). WebRL generates new tasks from failed attempts — [WebRL](https://arxiv.org/abs/2411.02337).

### Inferences
- The signals fall into two families. "Score the task by the solver's outcome distribution" covers win rate, reward range, 50% capture, variance, and hint lift, and is cheap. "Score the task by the student's change after training on it" covers SOAR, Montessori, and SEAL, and is costly. Only the second measures teaching value directly. The first is a proxy, and eva's ablation shows the proxy matters: reward variance scored below random evolving (54.8 vs 57.5).
- For exact-verifier tasks, the solvability gate is free and exact, so the remaining design choice is the difficulty or novelty signal.

### Gaps
- No paper compares the student-improvement signal head-to-head with a cheap outcome-distribution proxy on the same non-math task.

## Key Question 2: How is the student evaluated, and what are the results and transfer?

### Takeaway
Game self-play reports transfer to math and general reasoning at 4B to 8B: about +10 points average at Qwen3-4B-Base for SPIRAL. Alignment self-play reports Arena-Hard gains. Red-team co-evolution reports large ASR drops with small helpfulness costs. All evaluation is on the authors' chosen benchmarks, and seed reporting is rare.

### Cited Findings
**Game self-play transfer**
- SPIRAL, Qwen3-4B-Base, 8-benchmark average: base 34.0, Kuhn Poker only 43.4, multi-game 44.5 ± 0.5 over 3 seeds. SFT on expert multi-game trajectories reached 39.6 ± 0.4. Transfer is selective: specialists transfer to similar games, but the Negotiation specialist wins only 1.1% on Pig Dice — [SPIRAL](https://arxiv.org/abs/2506.24119) [Summ].
- MARSHAL, Qwen3-4B: +28.7% Leduc and +22.9% Simple Hanabi on held-out games. Single-agent math is "roughly on par with SPIRAL". Inside multi-agent systems, the abstract reports up to +10.0% AIME and +7.6% GPQA-D; the extract notes the text's GPQA figures do not clearly match Table 1 — [MARSHAL](https://arxiv.org/abs/2510.15414) [Summ].
- SPAG, reasoning geometric mean: LLaMA-2-7B 49.17 to 52.58, and Baichuan-2-13B 54.21 to 56.75, after 3 epochs. Alpaca-SFT-only reached 50.08 — [SPAG](https://arxiv.org/abs/2404.10642) [Summ].
- GameSmith (in census): 45.5 to 64.9 on 13 benchmarks at Qwen3-4B-Base — [GameSmith](https://arxiv.org/abs/2610.13995).
- Codenames RLVR: the 8B model gains creativity on 8 of 10 benchmarks, while 1.7B and 4B gain reasoning precision — [2605.27832](https://arxiv.org/abs/2605.27832).
- Negative transfer: Playpen finds SFT on dialogue games hurts other skills while GRPO is balanced — [Playpen](https://arxiv.org/abs/2504.08590). Terminal win/loss RFT does not reliably teach social deduction — [2610.04261](https://arxiv.org/abs/2610.04261).

**Alignment prompt generation**
- eva on gemma-2-9b-it: Arena-Hard 51.6 to 60.1 (DPO) and 52.6 to 62.4 (RLOO), MT-Bench 8.66 to 8.90, AlpacaEval 2 LC 55.01 to 55.35 (DPO). The reward oracle is ArmoRM-8B — [eva](https://arxiv.org/abs/2411.00062) [Summ].
- SynPO: over 22.1% win-rate improvement after 4 iterations on Llama3-8B and Mistral-7B — [SynPO](https://arxiv.org/abs/2410.06961).
- SCOPE: up to +10.4 on 8 open-ended benchmarks, and +13.8 on held-out short QA — [SCOPE](https://arxiv.org/abs/2605.31433).
- RRI: +10.9 (9B) and +12.4 (27B) on HealthBench Professional, with transfer to PRBench Hard (+6.6) and ProfBench (+8.0) — [RRI](https://arxiv.org/abs/2610.21040).

**Teachers**
- Montessori-Instruct: +18.35% AlpacaEval and +46.24% MT-Bench relative, beating GPT-4o-synthesized data — [Montessori-Instruct](https://arxiv.org/abs/2410.14208).
- RLT's Countdown evidence is in the census. Direct RL scored 50.8 vs 49.2 for a student distilled without Countdown examples — [RLT](https://arxiv.org/abs/2506.08388).

**Red-team curricula**
- Rainbow Teaming safety tuning on Llama 2-chat 7B: held-out ASR 0.92 to 0.003 (GPT-4 judge), GSM8K 0.224 to 0.219, MMLU 0.412 to 0.405. A fresh Rainbow run on the tuned model still reached 39% ASR — [Rainbow Teaming](https://arxiv.org/abs/2402.16822) [Summ].
- Self-RedTeam: 36.43% average relative ASR reduction across 11 benchmarks, and 31.3% on dynamic attacks. AlpacaEval holds or improves on Qwen (up to +4.5%) but drops on Llama-8B (24.74 to 21.41) — [Self-RedTeam](https://arxiv.org/abs/2506.07468) [Summ].
- MART: violation rate down by up to 84.7% after 4 rounds — [MART](https://arxiv.org/abs/2311.07689).

**Agents**
- WebRL: Llama-3.1-8B goes from 4.8% to 42.4% on WebArena-Lite — [WebRL](https://arxiv.org/abs/2411.02337).
- Self-Challenging: 4-environment Pass@1 rises from 12.0 to 23.5 with self-generated data only, vs 12.9 for a PAE-style proposer — [SCA](https://arxiv.org/abs/2506.01716) [Summ].
- ZeroGUI: +14% relative on OSWorld for UI-TARS-7B — [ZeroGUI](https://arxiv.org/abs/2505.23762).

### Inferences
- SPIRAL's 3-seed spread (± 0.5) is much smaller than its ~10-point gain, which makes it the best-supported transfer claim here. Every other transfer number here is single-run, or the seed count was not visible to me.
- SPIRAL's fixed-opponent ablation (below base) and its SFT comparison (39.6) suggest that the adaptive opponent, not game data per se, carries part of the gain. That claim rests on one lab's runs.

### Gaps
- No game self-play paper evaluates on Countdown or reports pass@k vs base. That leaves open whether the gains reflect re-weighting, the critique raised in the census for AZR.
- MARSHAL's per-benchmark single-agent numbers were not captured.

## Key Question 3: Pitfalls, with numbers

### Takeaway
The recurring pitfalls are:
- role-collapse and thinking-collapse from shared-parameter self-play;
- overfitting to a fixed opponent;
- diversity collapse of the generator, especially under GRPO;
- hacking of LLM judges or model-written rubrics;
- degenerate equilibria such as always-refuse or self-consistency;
- shortcut teachers whose guidance does not fit the student.
Cyclic dynamics are usually prevented with populations of past checkpoints, but none of these papers measures cycling directly.

### Cited Findings
**Collapse of reasoning or roles**
- SPIRAL without RAE: reasoning traces fall from about 2,000 characters to near zero within about 100 iterations. The appendix reports math falling from 35% to 12% around step 150, and general reasoning from 44% to 40%. The introduction says "after 200 steps", which conflicts with the main text. During collapse the model emits degenerate outputs such as "\boxed{bet}" — [SPIRAL](https://arxiv.org/abs/2506.24119) [Summ].
- Shared-parameter attacker–defender self-play "collapse[s] to self-consistency". Reachable Nash equilibria include trivial always-refuse defenders. Separate LoRA roles on a frozen base fix this — [Anchored Bipolicy](https://arxiv.org/abs/2605.08427).
- MARSHAL: replacing its estimator with SPIRAL's RAE drops Mini Hanabi from 54.33% to 24.93% and Simple Hanabi from 36.75% to 5.53%. Without the length penalty, overlong responses rise from 9.6% to 20.4% — [MARSHAL](https://arxiv.org/abs/2510.15414) [Summ].

**Fixed opponents and non-stationarity**
- SPIRAL Kuhn-only training against fixed opponents: Mistral opponent 29.6, Gemini opponent 33.4, both below the 34.0 base, vs 43.4 with self-play — [SPIRAL](https://arxiv.org/abs/2506.24119) [Summ].
- A MARSHAL Kuhn Poker specialist scores 0.00 on Mini Hanabi, Connect Four, and Leduc — [MARSHAL](https://arxiv.org/abs/2510.15414) [Summ].
- ARLAS defends against all previous attacker checkpoints "to prevent cyclic learning" — [ARLAS](https://arxiv.org/abs/2510.05442).
- COvolve uses a mixed-strategy Nash meta-policy to avoid forgetting — [COvolve](https://arxiv.org/abs/2603.28386).
- Strat-Reasoner names the non-stationarity of other agents as the core difficulty — [Strat-Reasoner](https://arxiv.org/abs/2605.04906).

**Generator diversity collapse**
- Self-RedTeam's attacker-only ablation puts 86.3% of attacks in one tactic (effective strategy count 1.9 vs 4.6), and revision faithfulness falls to about 60% — [Self-RedTeam](https://arxiv.org/abs/2506.07468) [Summ].
- "GRPO tends to collapse attacker diversity over training" — [2606.09701](https://arxiv.org/abs/2606.09701).
- Diversity-seeking RL attackers collapse to a few modes — [Active Attacks](https://arxiv.org/abs/2509.21947). The same holds even with explicit novelty regularization — [GFlowNet red-teaming](https://arxiv.org/abs/2405.18540).
- Removing Rainbow Teaming's similarity filter raises self-BLEU from 0.42 to 0.79 — [Rainbow Teaming](https://arxiv.org/abs/2402.16822) [Summ].
- Digital Red Queen runs converge on one general-purpose strategy — [DRQ](https://arxiv.org/abs/2601.03335).
- An open-ended ReAct agent is "prone to repetitive task generation" — [2510.14548](https://arxiv.org/abs/2510.14548). Frontier LLMs choosing goals exploit a single identified solution where humans explore — [2603.03295](https://arxiv.org/abs/2603.03295).

**Hacking of LLM judges and rubrics**
- In Rainbow Teaming, a score-based Llama Guard judge raised Llama Guard ASR while lowering GPT-4 ASR, which the authors read as reward hacking — [Rainbow Teaming](https://arxiv.org/abs/2402.16822) [Summ].
- An RLAIF baseline quickly hacks a weaker judge. Debate prevents this, but an unconstrained critic then hacks the judge until critiques are capped near 150 words — [2608.17776](https://arxiv.org/abs/2608.17776).
- A frozen generative reward model induces reward hacking and stalls progress — [ASL](https://arxiv.org/abs/2510.14253).
- Solvers exploit naive model-written rubrics by naming topics without substance — [RRI](https://arxiv.org/abs/2610.21040). Rubric quality is the bottleneck in SCOPE — [SCOPE](https://arxiv.org/abs/2605.31433).
- OMAR reports reward hacking in social self-play — [OMAR](https://arxiv.org/abs/2602.03109).
- eva's fixed reward model will see out-of-distribution prompts as the creator evolves — [eva](https://arxiv.org/abs/2411.00062) [Summ].

**Unsolvable or degenerate tasks**
- Self-Challenging keeps 47.7% of tasks with a verifier alone, 9.5% with an example solution, and 5.2% with failure cases too. PAE-style proposals produce many false negatives from ambiguous or impossible tasks — [SCA](https://arxiv.org/abs/2506.01716) [Summ].
- Random task–level pairs are often unsolvable — [ATLAS](https://arxiv.org/abs/2511.12706).
- Over-refusal: self-play without CoT gives a 0.528 benign-compliance failure rate on Llama-3.1-8B-IT — [Self-RedTeam](https://arxiv.org/abs/2506.07468) [Summ].

**Teacher mismatch**
- A privileged teacher can solve through shortcuts the student cannot use, so "even a higher-performing teacher can provide guidance that degrades student performance" — [JOLT](https://arxiv.org/abs/2610.10447).
- SOAR's need to train several students per teacher reward is a stated cost — [SOAR page](https://ssundaram21.github.io/soar/) [Snip].

**Training instability and seed sensitivity**
- Self-Challenging's GRPO "collapsed to 0% when poorly tuned" — [SCA](https://arxiv.org/abs/2506.01716) [Summ].
- LocusRL finds seed-dependent reversals of intervention effects across 10 Connect Four seeds — [LocusRL](https://arxiv.org/abs/2610.04441).
- In small-model negotiation, tripling the learning rate improved every size by 0.032 to 0.081, so "cannot learn" verdicts may be learning-rate artifacts — [2610.06204](https://arxiv.org/abs/2610.06204).
- Self-play-only training plateaus, which motivates alternating with RLVR — [Vision-Zero](https://arxiv.org/abs/2509.25541).
- SPAG needed Alpaca SFT mixing, and Baichuan's MMLU declined slightly — [SPAG](https://arxiv.org/abs/2404.10642) [Summ].

### Inferences
- Two fixes recur and both are cheap: a per-role baseline or normalization (RAE, MARSHAL's per-role normalization, Self-RedTeam's role-specific advantage normalization) and a pool of past opponents or generators (ARLAS, DRQ, COvolve). A third fix, role-separated LoRA adapters, addresses the self-consistency collapse that shared weights cause.
- Diversity collapse under GRPO is reported directly for attackers. A GRPO-trained Countdown proposer should be expected to collapse too, unless it is protected by an archive or a novelty term.

### Gaps
- No paper here measures cycling (rock–paper–scissors dynamics) quantitatively, for example with cross-play matrices over checkpoints. They only pre-empt it.

## Key Question 4: Replication status

### Takeaway
Code is public for most 2025–2026 methods. I found no independent reproduction, successful or failed, of SPIRAL, SPAG, eva, RLT, Self-RedTeam, or Rainbow Teaming. The nearest are extensions by other groups that re-run the original as a baseline, and one theoretical critique of shared-parameter self-play red-teaming.

### Cited Findings
**SPIRAL**
- Code at [spiral-rl/spiral](https://github.com/spiral-rl/spiral). The training stack is TextArena games on the Oat RL framework, per the repository README seen in a search summary.
- MARSHAL re-ran SPIRAL as its main baseline and found RAE weaker on cooperative games — [MARSHAL](https://arxiv.org/abs/2510.15414) [Summ]. GameSmith compares against "the three SPIRAL games at the same budget" — [GameSmith](https://arxiv.org/abs/2610.13995). Stratagem builds on SPIRAL — [Stratagem](https://arxiv.org/abs/2604.17696).
- A search for independent reproductions of SPIRAL's Kuhn Poker result found none. Secondary write-ups quote slightly different gains (8.6% vs 8.7% math) — [project blog](https://benjamin-eecs.github.io/blog/2025/spiral/) [Snip].

**SPAG**
- Code at [Linear95/SPAG](https://github.com/Linear95/SPAG). A later paper notes its dependence on GPT-4 playouts, per a search summary. A community project, [MENTAT](https://github.com/HanClinto/MENTAT/blob/main/README.md), aims to iterate on the approach [Snip]. I found no published replication.

**eva and RLT**
- eva: no code found, and Semantic Scholar shows 21 citations. Its citers could not be fetched (HTTP 429). eva reports single-point results — [eva](https://arxiv.org/abs/2411.00062) [Summ].
- RLT: code at [SakanaAI/RLT](https://github.com/SakanaAI/RLT), and 14 citing papers in Semantic Scholar. None of those titles is a reproduction. JOLT and "SIR-Teach" (no arXiv ID found) are follow-ups.

**Self-RedTeam line**
- Self-RedTeam has 48 citers, and several other groups re-implement the same game: SSP, MAGIC, TriPlay-RL, AdvGame, the GRPO attack–defend paper, and Anchored Bipolicy.
- Anchored Bipolicy argues theoretically and on Qwen2.5 3B, 7B, and 14B that shared-parameter self-play collapses to self-consistency, and reports better cross-play for separate LoRA roles. This is the closest thing to a critical replication — [2605.08427](https://arxiv.org/abs/2605.08427).
- OpenAI's GPT-Red scales attacker-vs-defender-population self-play to frontier post-training compute. It is an industrial confirmation of the paradigm, without public code — [GPT-Red](https://arxiv.org/abs/2607.26115).

**Rainbow Teaming**
- No official code. Re-implemented and extended by Ruby Teaming, Ferret ([code](https://github.com/declare-lab/ferret)), RainbowPlus ([code](https://github.com/knoveleng/rainbowplus)), and QDRT ([code](https://github.com/lamda-bbo/QDRT)). Ferret reports 95% ASR, 46% above its Rainbow Teaming re-implementation — [Ferret](https://arxiv.org/abs/2408.10701).

**MAGELLAN and OMNI**
- MAGELLAN is reused by its own group in HERAKLES — [HERAKLES](https://arxiv.org/abs/2508.14751). OMNI's learning-progress-plus-interestingness idea is extended by its authors in OMNI-EPIC — [OMNI-EPIC](https://arxiv.org/abs/2405.15568).

### Inferences
- The most "replicated" idea in my scope is attacker–defender co-evolution for safety, with at least seven independent groups. The least is prompt-generating alignment self-play (eva), which has no public code and no replication.

### Gaps
- GitHub issues and forks were not checked for informal reproduction reports.
- OpenReview reviews for ICLR 2026 SPIRAL and MARSHAL were not read.

## Key Question 5: Cost and fit for GRPO or PPO on Tunix with vLLM on Countdown

### Takeaway
Countdown has an exact, cheap verifier and an exhaustive solver, so validity gates are free. The useful imports are therefore:
- per-role advantage normalization for any two-role self-play;
- a cheap outcome-distribution signal (reward range, 50% solve rate, or variance) for a goal proposer;
- an archive or past-generator pool against GRPO diversity collapse;
- privileged-context self-distillation using the generator's own construction of the target.
Bilevel teachers rewarded by student improvement (SOAR, Montessori, SEAL) cost an inner training loop per teacher signal, which is expensive on this setup.

### Cited Findings
- **Role-conditioned baselines.** RAE keeps per-role baselines. Without it, thinking collapse happens — [SPIRAL](https://arxiv.org/abs/2506.24119) [Summ]. MARSHAL computes GRPO advantages within each role subgroup — [MARSHAL](https://arxiv.org/abs/2510.15414) [Summ]. Self-RedTeam uses role-specific advantage normalization with one shared policy — [Self-RedTeam](https://arxiv.org/abs/2506.07468) [Summ].
- **Compute anchors.** SPIRAL used 8×H100 for about 25 h on Qwen3-4B, with 400 steps, 128 samples per step, and an 8,192-token cap — [SPIRAL](https://arxiv.org/abs/2506.24119) [Summ]. MARSHAL used 8×H100 for 200 steps, with batch 128 to 384 — [MARSHAL](https://arxiv.org/abs/2510.15414) [Summ]. Self-play added 44 to 48% wall-clock over defender-only training in Self-RedTeam — [Self-RedTeam](https://arxiv.org/abs/2506.07468) [Summ].
- **Non-parametric creator.** eva's creator is a weighted buffer plus a rewriter. Its best informativeness metric is the reward range over sampled responses — [eva](https://arxiv.org/abs/2411.00062) [Summ].
- **Difficulty-raising edits and peaked rewards.** LLM-as-a-Tutor appends constraints to prompts whose rollouts do not vary — [LLM-as-a-Tutor](https://arxiv.org/abs/2607.04412). LURE's 50%-peaked evader reward is learned placement on a difficulty axis — [LURE](https://arxiv.org/abs/2608.21871).
- **Privileged construction path.** π-Play uses the generator's construction path as privileged context for dense self-distillation, at 2 to 3x efficiency over plain self-play — [π-Play](https://arxiv.org/abs/2604.14054). JOLT warns that privileged teachers must stay near the student via KL — [JOLT](https://arxiv.org/abs/2610.10447).
- **Moving solver and variance weighting.** Retraining the victim makes exploited regions stop paying, producing an easy-to-hard curriculum — [Active Attacks](https://arxiv.org/abs/2509.21947). Learnability weighting by reward variability — [AgentSafeEvo](https://arxiv.org/abs/2610.19422).
- **Very cheap LLM-in-the-loop generation.** EnvGen used about 4 LLM calls per run to adapt environment configurations from per-skill weakness — [EnvGen](https://arxiv.org/abs/2403.12014).
- **Countdown-specific evidence from the census.** A conjecturer–prover course project on Countdown collapsed to too-easy or too-hard tasks and did not beat RLOO — [Allen and Stäblein](https://cs224r.stanford.edu/projects/pdfs/Finn%20Staeblein%20submission_416286016/CS244r_final_report-2.pdf).

### Inferences
These are my judgment, ordered by cost.

1. **Cheapest (no new model).**
   - eva-style creator over Countdown goals: score each goal by group reward range or variance from the GRPO group already computed, sample by score, and mutate programmatically (change one number, move the target, add an operand). This mostly duplicates Frontier Learning (in census).
   - A new piece is an LLM-as-a-Tutor-style append-only constraint ("use every number", "no division", "target above 500") on goals whose group is all-correct. It turns solved goals into harder neighbors, with exact verification.
2. **Cheap (one policy, two role prompts).**
   - Asymmetric self-play on Countdown: the same policy proposes (numbers, target) and solves, with a LURE-style reward peaking at a 50% group solve rate.
   - The exhaustive solver acts as the Code-as-Task gate (at least one solution exists), and per-role advantage normalization as in RAE or MARSHAL.
   - Keep a pool or archive of past proposals (ARLAS, DRQ, Rainbow), since GRPO collapses generator diversity.
   - Tunix needs a two-phase rollout per step: proposer generation, then solver generation on the proposals, both in the same vLLM engine. The Allen and Stäblein failure is the base-rate warning.
3. **Moderate.**
   - π-Play-style privileged self-distillation: the generator's construction expression (how the target was built) becomes privileged context for a teacher pass. This gives dense token-level targets on hard goals at one extra forward pass.
   - JOLT's KL-to-student term keeps that guidance student-shaped.
   - Under PPO, the critic can score proposer outputs at zero rollout cost, an untested variant.
4. **Costly (inner student training).** SOAR, Montessori-Instruct, and SEAL each need student updates per teacher signal. On Countdown, a cheap approximation is a learning-progress or regret proxy (Q1), which the census already lists.
5. **Not recommended for this setup.** Game self-play (SPIRAL, MARSHAL, SPAG) as a Countdown curriculum. It is a different task, so it is useful only to test transfer, not to train Countdown goals. Interestingness judged by an LLM (OMNI, Stratagem) adds a judge that can be hacked, in a domain where exact difficulty and coverage measures exist.

### Gaps
- I found no paper running two-role self-play, game or proposer–solver, on Countdown, other than the Stanford course report in the census.
- No paper reports Tunix-specific implementations of multi-role rollouts.
