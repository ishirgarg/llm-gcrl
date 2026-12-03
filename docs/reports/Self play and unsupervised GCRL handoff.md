# Handoff: self-play, goal proposal and unsupervised goal-conditioned RL for LLMs

Prepared 23 November 2026 for an agent picking up this research thread. It condenses a literature survey (literature through 7 November 2026, about 900 entries, 440 recent papers read in full text) and the owner's own experiments. It covers what has been done, what has been learned, what is open, and the experimental setup available. Numbers are the papers' own and mostly single-run unless stated. Section 8 lists the source notes behind every claim.

## 1. Scope and vocabulary

The topic is LLM training in which the model, or a co-trained model, decides what to practise, and reward comes from reaching self-set goals rather than from a fixed labelled dataset. Three components define any method here, and comparing methods along them is the most useful lens:

1. **Goal source.** Where tasks come from: a proposer model writing problems, a frozen generator, mutation of existing tasks, or the states and outcomes the agent actually reached (hindsight).
2. **Certifier.** Who decides that a goal was reached and that the task is valid: an exact executor or checker (code interpreter, proof checker, SQL engine, arithmetic), environment state matching, majority vote or self-consistency, or an LLM judge.
3. **Learner.** How the signal trains the policy: GRPO or PPO on proposed tasks, relabel-and-imitate (SFT or DPO on relabeled trajectories), hindsight terms inside the policy gradient, or a goal-conditioned critic.

"Unsupervised goal-conditioned RL" here means the loop needs no external task labels: goals are self-generated and reaching them is the reward. "Self-play" covers proposer–solver loops, games, and attacker–defender setups.

## 2. What the evidence says

1. **The certifier and the admission gate decide whether a loop survives, not the proposer's reward.** A controlled study ([Survive or Collapse, 2605.22217](https://arxiv.org/abs/2605.22217)) found a strict validity gate sufficient under every reward tested, and no reward sufficient without one. Without a gate, SeRL's MATH-500 fell from 52.6 to 11.6 while training reward rose, because majority vote paid every sample for converging on one answer ([SeRL, 2505.20347](https://arxiv.org/abs/2505.20347)). Hindsight relabeling works where reaching a goal can be certified exactly (program outputs, proofs, arithmetic, environment state) and degrades with LLM judges, whose precision ranges from 0.35 to 0.76 in one agent paper ([SOLO, 2609.34321](https://arxiv.org/abs/2609.34321)). Web and GUI judges run 61–84% across several systems.
2. **Self-play gains peak within 1–4 rounds and then decline.** R-Zero's pseudo-label accuracy fell from 79% to 63% over three iterations, and its 0.6B model peaked after round 1 ([R-Zero, 2508.05004](https://arxiv.org/abs/2508.05004)). An independent three-run rerun found the proposer's diversity collapsing after round 1 ([Vocabulary Dropout, 2604.03472](https://arxiv.org/abs/2604.03472)). Across six methods, a vanilla loop peaked at round 4 and fell from 42.99 to 28.93 by round 15, and a stop rule explained more of the improvement than reweighting did ([ATRI, 2609.36535](https://arxiv.org/abs/2609.36535)).
3. **A trained proposer beats a frozen one inside a fixed harness, but rarely beats plain RL on good real data at equal budget.** The cleanest control: a frozen generator lifted accuracy from 35.87 to 44.28, and training the generator added 8.1 more, to 52.40 ([MTA-Zero, 2610.33799](https://arxiv.org/abs/2610.33799)). Elsewhere, a never-updated proposer nearly matched a trained one (0.934 vs 0.948, three runs, [SQLM, 2508.03682](https://arxiv.org/abs/2508.03682)), and a frozen mutator beat R-Zero in 52–61% less wall-clock time ([DEO, 2609.34279](https://arxiv.org/abs/2609.34279)). Against real-data RL at the same budget, margins are small: GASP +0.6, SQL-Zero not significantly different, SCOPE matching GRPO on curated prompts.
4. **Difficulty is a hackable proposer reward.** Invalid problems look hard and get rewarded ([VHG, 2605.06660](https://arxiv.org/abs/2605.06660); [SPARQ, 2506.06499](https://arxiv.org/abs/2506.06499)). Injecting random bytes makes any program "hard" ([Self-Play Pretraining, 2609.30063](https://arxiv.org/abs/2609.30063)). Newer methods reward validity, learning progress (gradient alignment) or influence on a target set instead.
5. **Goals taken from reached states are honest by construction.** [Explorer-Zero (2610.19868)](https://arxiv.org/abs/2610.19868) has the proposer explore, declare a task, execute it and checkpoint the states as verifiers. On ALFWorld with no human tasks, Qwen3-4B reached 85.07 against 66.40 for Self-Challenging and 24.28 for R-Zero. On AppWorld at 30B it reached 59.67 against 62.65 for RL on human tasks. Error bars cover evaluation samples, not training seeds, and compute is unmatched.
6. **Relabel-and-imitate is not automatically safe.** Outcome-conditioned imitation can underperform its own behaviour policy and degrade when iterated ([Eysenbach et al., 2206.03378](https://arxiv.org/abs/2206.03378)). Plain HER plus behaviour cloning hurts unless filtered by a value threshold. Training on chains written to reach a given answer cost Qwen3-8B 27 points on AIME because the chains rationalize backward ([2607.14552](https://arxiv.org/abs/2607.14552)). The owner's runs reproduce this (section 6).
7. **GRPO's group structure constrains relabeling.** If every relabeled rollout succeeds, the group has no variance. LfH solves this by rescoring the whole group against one shared reached goal, gated to groups with mean reward under 0.8. Permuting hindsight instructions across groups took one task from 94% to 0% ([LfH, 2607.09042](https://arxiv.org/abs/2607.09042)).
8. **Many "zero-data" methods carry hidden supervision.** Socratic-Zero uses a frozen 235B teacher, SwS a 70B problem writer, CURE some ground-truth tests, and SPICE, DARC and PasoDoble corpora. Compare methods by what they actually use.
9. **Results depend on the base model.** Qwen2.5-Math gains +21.4 on MATH-500 from random rewards, and TTRL-style gains often vanish on other families ([Spurious Rewards, 2506.10947](https://arxiv.org/abs/2506.10947)). AZR's Llama-3.1-8B result (19.2) is below plain RL on human data (20.5). OpenSIR finds AZR and R-Zero give at most +1.59, or negative, on Llama instruction models.
10. **Games and adversaries are the robust exceptions.** In SPIRAL's zero-sum text games the rules supply the reward, and Qwen3-4B-Base went from 34.0 to 44.5 ± 0.5 over 3 seeds, with transfer to math. Fixed opponents fell below the base model, and removing per-role baselines collapsed training ([SPIRAL, 2506.24119](https://arxiv.org/abs/2506.24119)). OpenAI's attacker self-play against a population of defenders is used in GPT-5.x post-training, the only production use of a learned proposer found ([GPT-Red, 2607.26115](https://arxiv.org/abs/2607.26115)). No lab report trains a problem proposer for capability RL.
11. **Evidence quality is weak overall.** Most results are single training runs, often with copied baselines and 30-problem test sets. There are open GitHub reports of failed or weaker reproductions for TTRL, SeRL, AZR and R-Zero. No independent reproduction of SPIRAL, Language Self-Play or AZR on non-Qwen models was found.

## 3. Census of key works

"Not recorded" means the survey notes did not capture the model; check the paper.

### Proposer–solver self-play on reasoning

| Work | Main contribution | Tasks | Models |
|---|---|---|---|
| [Absolute Zero (AZR), 2505.03335](https://arxiv.org/abs/2505.03335) | One model proposes (program, input, output) tasks and solves them, with a Python executor as certifier. Popularized "zero-data" self-play. | Code, math | Qwen2.5-Coder 3B/7B/14B; Llama-3.1-8B |
| [R-Zero, 2508.05004](https://arxiv.org/abs/2508.05004) | Separate challenger and solver from one base. Challenger rewarded near 50% solve rate; majority-vote labels. | Math, general reasoning | Qwen3 0.6B–8B base, OctoThinker |
| [SQLM, 2508.03682](https://arxiv.org/abs/2508.03682) | Asymmetric self-play from one topic prompt, rewarding mixed outcomes. A frozen proposer nearly matches a trained one. | Arithmetic, equations, Codeforces | Qwen2.5-3B-Instruct |
| [SeRL, 2505.20347](https://arxiv.org/abs/2505.20347) | Self-instruction with majority-vote rewards; collapse without a difficulty filter. | Math | Not recorded |
| [CURE, 2506.03136](https://arxiv.org/abs/2506.03136) | Co-evolves coder and unit-test writer, with a tester reward derived from the execution table. | Code | 7B/14B |
| [SPICE, 2510.24684](https://arxiv.org/abs/2510.24684) | Challenger grounded in a document corpus to prevent drift. | Math, general | Qwen3-4B/8B, OctoThinker |
| [PasoDoble, 2511.11881](https://arxiv.org/abs/2511.11881) | Dual proposer–solver over pretraining text, with gated answer keys and a random-reward control. | Math | Qwen 0.5B–4B (degrades at 0.5B) |
| [SvS, 2508.14029](https://arxiv.org/abs/2508.14029) | Synthesizes variants of solved problems with identical answers, sustaining pass@k. | AIME-style math, code | 3B–32B |
| [OpenSIR, 2511.00602](https://arxiv.org/abs/2511.00602) | Self-play from one trivial seed with difficulty and novelty rewards; 3 seeds. | Math | Llama-3.2-3B, Llama-3.1-8B Instruct |
| [Language Self-Play, 2509.07414](https://arxiv.org/abs/2509.07414) | Challenger and solver in one model, scored by a reward model. | Instruction following | Llama-3.2-3B |
| [DEO, 2609.34279](https://arxiv.org/abs/2609.34279) | Frozen LLM mutates questions; the solver selects. Beats R-Zero in far less time. | Math | OctoThinker-3B, Qwen3-4B/8B |
| [Vocabulary Dropout, 2604.03472](https://arxiv.org/abs/2604.03472) | Independent R-Zero rerun showing diversity collapse; fix with random logit masks. | Math | Qwen3-4B/8B |
| [Survive or Collapse, 2605.22217](https://arxiv.org/abs/2605.22217) | Controlled study: the admission gate, not the reward, decides survival. | Code output prediction, DSL | Not recorded |
| [CompassPlay, 2609.32228](https://arxiv.org/abs/2609.32228) | Rewards proposals whose solver gradient aligns with a reference set; 3 seeds. | Code, Lean | Qwen2.5-Coder-7B |
| [INFUSER, 2606.09052](https://arxiv.org/abs/2606.09052) | Generator rewarded by measured influence on a target set. | Math, code | Qwen3-8B-Base |
| [SQL-Zero, 2609.04697](https://arxiv.org/abs/2609.04697) | Self-play with database execution as certifier; ties RL on human data. | Text-to-SQL | 3B, 7B |

### Formal math and programs (exact certifiers, hindsight goals)

| Work | Main contribution | Tasks | Models |
|---|---|---|---|
| [CodeIt, 2402.04858](https://arxiv.org/abs/2402.04858) | Relabels each program with the output it actually produced (HER on programs), plus prioritized replay. | ARC | Not recorded |
| [SOAR, 2507.14172](https://arxiv.org/abs/2507.14172) | Failed programs define new problems; with test-time training reaches 52% of public ARC. Gains diminish; low diversity named as a bottleneck. | ARC | Open-weight models; sizes not recorded |
| [ProD-RL, 2411.01829](https://arxiv.org/abs/2411.01829) | Rewards correct sub-proofs even when the root fails ("an instantiation of HER"). No gain away from the training distribution. | Isabelle/AFP | Not recorded |
| [STP, 2502.00212](https://arxiv.org/abs/2502.00212) | Conjecturer–prover self-play rewarding barely-provable conjectures. | Lean, Isabelle | Not recorded |
| [Goedel-Prover-V2, 2508.03613](https://arxiv.org/abs/2508.03613) | Unsolved states of failed proofs, and their negations, become new statements. | Lean | 8B, 32B |
| [Self-Play Pretraining, 2609.30063](https://arxiv.org/abs/2609.30063) | Zero-data pretraining: a generator writes programs, a learner predicts outputs, and programs are rewarded by learning progress, not difficulty. A hand-designed generator still wins on text and code. | Tiny universal machine; zero-shot on text, code, DNA | Under 25M, from scratch |

### Agents: explore, reach a state, make it the goal

| Work | Main contribution | Tasks | Models |
|---|---|---|---|
| [WebRL, 2411.02337](https://arxiv.org/abs/2411.02337) | Evolves new web tasks from failed ones, filtered by a learned critic. | WebArena-Lite | Llama-3.1-8B, GLM-4-9B, 70B |
| [PAE, 2412.13194](https://arxiv.org/abs/2412.13194) | Proposer–agent–evaluator with tasks from site names or screenshots and a VLM judge. | WebVoyager, WebArena | LLaVA-7B/34B |
| [OS-Genesis, 2412.19723](https://arxiv.org/abs/2412.19723) | Reverse task synthesis: interact first, then label what happened as the goal. | Android, web GUIs | VLMs, sizes not recorded |
| [Self-Challenging, 2506.01716](https://arxiv.org/abs/2506.01716) | Agent writes tasks as code (instruction, verifier, solution, failure cases); 5.2% survive filtering. | Tool use (M3ToolEval, τ-bench) | Llama-3.1-8B |
| [MobileGUI-RL, 2507.05720](https://arxiv.org/abs/2507.05720) | Random walks back-labelled into tasks, with step count as difficulty. | AndroidWorld | Qwen2.5-VL-7B/32B |
| [Search Self-Play, 2510.18821](https://arxiv.org/abs/2510.18821) | Proposer's question must be answerable from its own retrieved documents. | Deep-search QA | Qwen2.5-7B-Base and others |
| [ACuRL, 2602.10356](https://arxiv.org/abs/2602.10356) | Agent explores an app, tasks generated from traces, rule curriculum, multi-turn GRPO. | Computer-use apps | VLM agents; Qwen3-VL-8B task generator works |
| [State2State, 2608.04934](https://arxiv.org/abs/2608.04934) | No proposer: random exploration, reached states become "reach this state" tasks checked by exact match. | ALFWorld, ScienceWorld | Not recorded |
| [Explorer-Zero, 2610.19868](https://arxiv.org/abs/2610.19868) | Proposer explores, declares and executes tasks, checkpointing states as verifiers; every goal reachable by construction. | ALFWorld, ScienceWorld, AppWorld | Qwen3-4B; 30B |
| [MTA-Zero, 2610.33799](https://arxiv.org/abs/2610.33799) | Online question–solver co-training with the cleanest frozen-vs-trained proposer control. | Multimodal deep search | Qwen3-VL-8B (two copies) |

### Hindsight relabeling (reached outcome becomes the goal)

| Work | Main contribution | Tasks | Models |
|---|---|---|---|
| [HiR, 2512.23457](https://arxiv.org/abs/2512.23457) | Rewrites the instruction to the constraints the response met; MulDimIF 35.8 → 84.9. | Instruction following | Llama-3.2-3B, Qwen2.5-7B, Qwen3-4B |
| [AgentHER, 2603.21357](https://arxiv.org/abs/2603.21357) | LLM writes the prompt a failed trajectory satisfied, gated by a judge; +7 to +12 points. | WebArena, ToolBench | Qwen2.5, Llama-3.1 (sizes not recorded) |
| [HSL, 2607.04235](https://arxiv.org/abs/2607.04235) | Relabels every goal achieved, using the prefix up to the point of achievement; ALFWorld unseen 78.36 → 97.76. | ALFWorld, PlanCraft, WebShop | Llama-3.2-1B agent, 70B relabeler |
| [LfH, 2607.09042](https://arxiv.org/abs/2607.09042) | Hindsight inside GRPO with one shared reached goal per group, gated by group accuracy; about 5× sample efficiency. | Robot manipulation | π0.5, GR00T, OpenVLA-OFT |
| [TBRM-Hindsight, 2610.21060](https://arxiv.org/abs/2610.21060) | A failed rollout's reached value becomes a new target with fresh rollouts. Thin evidence, no seeds. | Countdown | Qwen2.5-0.5B |
| [IRM, 2610.18878](https://arxiv.org/abs/2610.18878) | Inverse model trained on the policy's own correct chains; hard-prompt pass@1 0.08 → 0.19 after GRPO saturates. | Countdown | Qwen3-0.6B |

### Games, adversaries, open-endedness

| Work | Main contribution | Tasks | Models |
|---|---|---|---|
| [ELLM, 2302.06692](https://arxiv.org/abs/2302.06692) / [OMNI, 2306.01711](https://arxiv.org/abs/2306.01711) / [OMNI-EPIC, 2405.15568](https://arxiv.org/abs/2405.15568) | LLM proposes "interesting" goals or environments for an RL agent; the LLM is not trained. | Crafter, Housekeep, simulation | Small RL agents |
| [MAGELLAN, 2502.07709](https://arxiv.org/abs/2502.07709) | Learning-progress goal selection over language-goal embeddings for an LLM agent. | Text environments | Not recorded |
| [SPAG, 2404.10642](https://arxiv.org/abs/2404.10642) | Adversarial Taboo self-play improves general reasoning. | Word game → reasoning | LLaMA-2-7B, Baichuan-2-13B |
| [eva, 2411.00062](https://arxiv.org/abs/2411.00062) | Creator evolves prompts by regret (PLR-style); solver trained by preference optimization. | Alignment (Arena-Hard) | Gemma-2-9B-it |
| [SPIRAL, 2506.24119](https://arxiv.org/abs/2506.24119) | Zero-sum text-game self-play transfers to math; needs per-role baselines. | TicTacToe, Kuhn Poker, Negotiation → math | Qwen3-4B-Base |
| [Self-RedTeam, 2506.07468](https://arxiv.org/abs/2506.07468) | One policy plays attacker and defender. | Safety | Qwen2.5-3B/7B/14B, Llama-3.1-8B |
| [GPT-Red, 2607.26115](https://arxiv.org/abs/2607.26115) | Production attacker self-play against a defender population. | Prompt injection, safety | Frontier GPT-5.x |

## 4. Confirmed gaps

Each item had at least one targeted search that returned nothing relevant. The searches were partial and rate-limited, so treat these as "not found", not "proven absent".

- A learned goal-conditioned value Q(s, a, g) or V(s, g), trained with hindsight goals and shared across problems, inside GRPO or PPO on text.
- Any quasimetric, contrastive or successor-distance goal method (QRL, TMD, contrastive RL) applied to language.
- Skew-Fit-style density reweighting of goals, automatic domain randomization, or novelty search on LLMs (zero mentions in 168 downloaded texts).
- Hindsight relabeling inside GRPO or PPO on math or Countdown, apart from LfH on robots and State2State with fresh rollouts.
- Relabeling a wrong final answer as a new goal on natural-language math.
- Reset-free (single continuous stream, no episode boundaries) learning for LLM agents. Voyager-style lifelong agents exist but use prompting and memory only.
- A multi-seed, compute-matched comparison of trained, frozen and procedural proposers against plain RL on real data, on a non-Qwen base.

## 5. Candidate research directions

Ranked by the author's judgment of value against cost. These are proposals, not published results.

1. **Reached-state goal proposal with an exact gate, at matched compute.** Generate goals from outcomes the policy actually reached (Explorer-Zero and State2State style) in an exact domain such as Countdown, code or SQL, so every goal is solvable by construction. Arms: uniform procedural generator, frozen mutator, trained proposer, reached-state goals, and plain RL on the fixed pool, all at equal rollouts with at least 4–6 seeds. Prediction: reached-state goals match or beat a trained proposer at lower cost. Falsified if no arm beats the procedural generator over seeds.
2. **A goal-conditioned critic shared across goals.** Add the goal to a PPO critic, V(s, g), trained on both real and hindsight goals. It removes GRPO's need for groups, enables Q-filtered relabeling (the theoretically supported fix for relabel-and-imitate), and is a confirmed gap.
3. **Asymmetric self-play with replayed prefixes.** Go-Explore's "return" step is free for LLMs, because a text prefix restores the exact state. One copy reaches a state; the other must reach that outcome from the start or from a partial prefix. Untried.
4. **Learning-progress proposer rewards versus difficulty.** Test gradient alignment and influence (Self-Play Pretraining, CompassPlay, INFUSER) head to head against the p(1−p) target on one workload at LLM scale.
5. **Diversity maintenance.** Use archives of past goals, defender or solver populations (the GPT-Red lesson), and Skew-Fit-style reweighting toward rarely reached goals. Measure functional diversity, such as distinct canonical solution patterns, not surface diversity.
6. **Stop rules and non-regression gates.** Every loop degrades eventually. Apply a PowerPlay-style "new tasks must not break old skills" check and compare against fixed round counts.
7. **The difficulty-gap hypothesis.** Theory ([Implicit Curriculum, 2602.14872](https://arxiv.org/abs/2602.14872)) says RL climbs on its own when difficulty levels have no large gaps between them. Build pools with controlled gaps (procedural knobs), then test whether self-generated or reached-state goals help exactly when gaps exist, by filling them.
8. **Hindsight in GRPO done properly.** Shared anchor goals, accuracy gating, and relabeling reasoning attempts rather than final answers. The key question is whether it raises pass@k and solution coverage, not only pass@1.
9. **Reset-free goal-conditioned agents.** One continuous stream in a generated web app whose backend state can be checked (GUI-Genesis or AutoWebWorld style), with goals relabeled from reached states and learning through a critic. Compare against episodic explore-then-train at equal environment steps.
10. **Replication as a contribution.** Multi-seed, compute-matched, non-Qwen replications of AZR, R-Zero and SPIRAL would settle claims the field still treats as open.

## 6. The owner's setup and current results

**Stack.** GRPO and PPO on Google Tunix with a colocated vLLM rollout engine, on TPU v5e slices. Models: Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B (including Thinking-2507), often with hybrid thinking and completion caps of 4k–12k tokens. Sequence packing is always on (`PACK=1`).

**Code.** The current code is in the main checkout at `/Users/ishirgarg/Github/llm-gcrl` (branch `tpu-runs`). The worktree this report sits in is older and lacks the latest hindsight commits.
- `tools/countdown.py` is a procedural generator. `COUNTDOWN_NUMBERS`, `COUNTDOWN_TARGETS` and `COUNTDOWN_MAX_SOLUTIONS` control operand count, target range and the exhaustive solution count; `COUNTDOWN_THINKING` handles hybrid models. Its knobs already form a level space for selection or proposal.
- `tools/countdown_reward.py` is an exact checker.
- `tools/hindsight.py` implements HER installed by `tools/tunix_run.py` when `HER=1`. Each group gets `HER_GOALS` relabeled copies rescored against a value some rollout reached, with no extra rollouts and a capped importance weight. Options and defaults: `HER_GOALS=1`, `HER_COEF=1.0`, `HER_MAX_ACC=1.0` (gating off by default), `HER_SOURCE=answer` (relabel wrong final answers; `attempts` and `trajectory` relabel reasoning attempts instead), `HER_PICK=random` (or `last`). It now also supports PPO with one-rollout groups (commit 936a5d6).
- `RESULTS.md` in the main checkout logs every run.

**Results relevant to this thread** (one seed each, held-out 256 × 2):
- Baselines on 0.6B, 4 numbers, targets 1000–9999, 8,096 tokens, base 67.0: GRPO with VL Norm ends at 75.2 (best 77.9). PPO (512 × 1) ends at 81.8 and is the strongest and most stable method across sizes.
- Relabeling final answers (`HER_SOURCE=answer`) ties GRPO at its peak, then degrades faster. It teaches committing to a non-solution, so the model answers more and is right less often.
- GRPO with HER on reasoning attempts, `HER_MAX_ACC=0.5`: ahead of GRPO at 10 of 12 evaluations, mean +2.6 points, final 77.3 vs 75.2. This does not carry over to 4B, where all GRPO variants are within noise.
- `HER_PICK=last` vs `random` on GRPO: the same within noise.
- PPO with HER collapses late in every variant tried (λ 0.5 and 0.1, random or last attempt). Train reward falls, the answer rate rises toward 100%, and outputs degenerate. A smaller λ only delays it. The cause is unresolved; attempt choice is not it.

**Practical constraints.** Countdown seed variance has been reported at 11–22 points (4-seed SD) in one paper ([ClosedLoopGaussian, 2610.39056](https://arxiv.org/abs/2610.39056)). A 0.6B, 120-step run takes about 2 hours. Plan 4–8 seeds per arm, paired seeds across arms, and large generated test sets: binomial evaluation noise at p ≈ 0.5 is about ±3.5 points at 200 problems and ±1.6 at 1,000.

## 7. Evaluation standard for any new claim

- Compare at equal rollouts or equal wall-clock time, and report which.
- Use at least 4 training seeds; report the share of seeds that take off when runs are bimodal.
- Include plain GRPO or PPO on the same fixed pool, and plain GRPO with zero-variance filtering, as baselines.
- Run one random-reward control on the base model.
- Test on a held-out set excluded from all training and proposal paths, and report pass@1 and pass@k at large k.
- Log functional diversity of proposed goals and the validity rate of proposals.
- Prefer a non-Qwen base for at least one replication.

## 8. Source notes

All paths are relative to the repository root (copied here from the original survey worktrees on 23 November 2026). The survey notes contain the full evidence, read-depth tags and corrections.

- `reports/History of goal proposal and curricula.md`: narrative history and current industry practice (PDF alongside).
- `research_notes/History of goal proposal and curricula/`: `deep_b01.md` to `deep_b28.md` hold full-text reading cards for 440 recent papers; lines marked `CORRECTION:` override earlier summaries. Also `lineage.md`, `frontier_industry.md` and `web_sources.md`.
- `research_notes/Goal proposal and post training curricula/`: `selfplay_reasoning.md`, `selfplay_games_teacher.md`, `agentic_curricula.md`, `env_generation.md` and `critiques.md` are the most relevant here.
- `reports/Goal conditioned RL for LLMs expanded.md` and its notes folder: hindsight relabeling, goal-conditioned values on language, and a list of proposed experiments for this rig.

## 9. Cautions for the receiving agent

- Withdrawn or empty sources: SPEED-RL (2506.09016) was withdrawn for experimental bugs, and MetaResearcher (2606.19893) has no experiments. Do not cite either as evidence.
- HiPO and CGPO were read only at abstract level because OpenReview blocked access.
- Many 2026 entries are unreplicated single-run preprints. Treat any single-run gain under about 5 points as unconfirmed.
- Read a paper before citing a number from it; the notes record where earlier summaries were wrong.
- Operational rules from the owner: give each subagent a private scratch directory, never use machine-wide `pkill -f` patterns or `killall`, and stagger arXiv and Semantic Scholar calls (about one per 3 seconds and per 2 seconds) to avoid HTTP 429s.
