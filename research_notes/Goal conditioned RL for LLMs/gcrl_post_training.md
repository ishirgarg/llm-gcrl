# Goal-conditioned RL and hindsight relabeling for LLM post-training (as of 2026-11-04)

Verification tags on each paper: **[R]** I read the relevant passages of the paper's text myself. **[S]** Full text was processed by a fetch summarizer, and I did not check the numbers against the paper. **[A]** Abstract only (arXiv page or API). **[L]** Listing one-liner or search snippet only. Treat [A] and [L] as leads, not findings. "Absent" under [A] means absent from the abstract, not from the paper.

## What exactly does arXiv 2505.18098 do?

### Takeaway
PNLC (Hong, Dragan, Levine; NeurIPS 2025) is not post-training in the weights sense and does not rewrite prompts. It trains a small goal-conditioned IQL critic offline on embeddings, with future states sampled from the same trajectory as goals, then uses that critic at inference to make a frozen GPT-4 refine its thoughts.

### Cited Findings
All from [the paper](https://arxiv.org/abs/2505.18098) [R, all 18 pages of v2, 3 Dec 2025].

**Formulation**
- The MDP state is the interaction history. The action is composite, a thought plus an environment action, following ReAct. The critic evaluates only the thought.
- Training tuples are (s, a^tht, s', g), where g is "a random future state in the trajectory". This is HER's "future" sampling applied to a critic. No prompt is rewritten, and I did not see the word "relabeling" in the paper.
- The goal-conditioned IQL losses are L_Q = E[(r(s,g) + γV̂(s',g) − Q(s,a^tht,g))²] and L_V = E[L₂^τ(Q̂(s,a^tht,g) − V(s,g))], where r(s,g) is a binary indicator of whether s is the goal state. The authors read the converged Q̂ as the likelihood of reaching g.
- States and goals are first summarized by an LLM, then embedded. Embeddings come from "GPT-3". The Q-function is an MLP with 2 hidden layers (64×64 on WebShop, 128×128 on Avalon and Persuasion).
- Other settings: τ=0.8, γ=0.99, batch 32, 50 updates × 100 iterations, AdamW, learning rate 1e-4 to 8e-4.

**Inference procedure**
- An LLM proposes n=4 hypothetical future goals, 2 positive and 2 negative, given the state and proposed thought.
- The critic scores each goal. The goal texts and scores form a "natural language value" (for example, "0.58: Donor remains unconvinced").
- GPT-4 revises its thought once (m=2 total iterations). No tree search is used.

**Data**
- WebShop: 12k instructions with 100 held out, suboptimal GPT-3.5 trajectories.
- Avalon: 2.5k simulated games, baseline Merlin win rate 21.4%.
- Persuasion: 2.5k GPT-3.5 dialogues, mean donation $0.21.

**Results (mean over 100 test runs; no confidence intervals in the table)**

| Method | WebShop score | WebShop SR | Avalon win | Persuasion $ |
|---|---|---|---|---|
| ArCHer, online (GPT-2) | 62.3 | 32 | 19 | 0.36 |
| ArCHer, offline (GPT-2) | 57.3 | 28 | 18 | 0.31 |
| ReAct (GPT-4) | 55.1 | 27 | 21 | 0.54 |
| LATS n=30 | 74.9 | 44 | 38 | 0.78 |
| Agent Q n=30 (Mixtral-7B) | 77.1 | 48 | n/a | n/a |
| Strategist n=30 | n/a | n/a | 42 | n/a |
| GDP-Zero n=30 | n/a | n/a | n/a | 0.74 |
| **PNLC** | **78.2** | **48** | **47** | **0.87** |

- Decision time: 5s vs 46s for Agent Q on WebShop, 6s vs 62s for Strategist on Avalon.
- Ablations: without goals (scalar Q) 55.4 / 27 / 25 / 0.53. Without refinement 55.6 / 30 / 28 / 0.61. ReAct+Replan (GPT-4 scores its own goals, no learned critic) 59.1 / 32 / 22 / 0.62. The authors report that frontier LLM self-scores are uncalibrated and overly optimistic.

**Limitations the authors state**
- Value functions are task-specific.
- The method relies on LLM "intuition" about future states, which is risky out of domain (they name medical diagnosis).
- The quality and diversity of offline data needed is uninvestigated.
- Model heterogeneity across baselines is a limitation of their experiments: GPT-4, Mixtral-7B and GPT-2 are compared.

### Inferences
- The headline "beats RL fine-tuning" is mostly a GPT-4 vs GPT-2 comparison, as the authors partly concede. It says little about whether goal conditioning improves RL fine-tuning on the same model.
- The strongest evidence for goal conditioning is the ablation: on these tasks, removing goals returned performance to ReAct level. That supports goals as a useful medium for a critic to talk to an LLM. It does not show that goal-conditioned policies train better.
- PNLC trains on real future-state summaries but queries on LLM-generated hypothetical goals. I saw no evaluation of this shift, and the binary r(s,g) on continuous embeddings is underspecified in the paper.
- For a Tunix GRPO/PPO setup on Countdown, PNLC transfers as a critic design at most. A trained-weights method is a different category.

### Gaps
- The paper reports no critic calibration metric, so the accuracy of Q̂ itself is unknown.
- I did not inspect any released code. The paper links only a [project site](https://jxihong.github.io/pnlc_website/).

## Which papers cite it or do similar things?

### Takeaway
I could not get a full citation list, and I found no paper that extends PNLC's critic. The closely related work is a separate, fast-growing line of relabeling methods, which mostly does not build on PNLC. In 2026, "hindsight" splits into two different families: goal relabeling, and fixed-goal hindsight credit or distillation.

### Cited Findings

**Citation evidence (incomplete)**
- Semantic Scholar returned HTTP 429 on every attempt, so no listing was obtained.
- OpenAlex counts 1 citing work: "On the Generalization Gap in LLM Planning: Tests and Verifier-Reward RL" ([DOI](https://doi.org/10.1109/aim65483.2026.11657905)) [L, unread]. This is certainly an undercount, because the next two papers also cite PNLC.
- [GCSL-bey](https://arxiv.org/abs/2605.16345) lists PNLC as related but not compared [S].
- [The agentic RL survey](https://arxiv.org/pdf/2509.02547) describes PNLC as a language-based value critic that guides reasoning without updating LLM parameters [L].
- Google Scholar was not tried.

**A. Goal or instruction relabeling that trains weights (most recent first)**

| Paper | Goal and relabel rule | Algorithm | Task, model | Key numbers |
|---|---|---|---|---|
| [TBRM-RLOO-Hindsight, 2610.21060](https://arxiv.org/abs/2610.21060), Oct 2026, single author [R method; S table] | Failed rollout's actual value becomes the new target | Trajectory Bellman residual with leave-one-out groups, no IS correction | **Countdown** 3to4 dataset, Qwen2.5-0.5B | P@1 0.64, P@16 0.74 (200 steps). TBRM-RLOO without hindsight: P@1 0.46, P@16 0.84 (150 steps) |
| [LfH, 2607.09042](https://arxiv.org/abs/2607.09042), Jul 2026 [R ratio; S rest] | VLM names what one failed anchor did; all K rollouts rescored on it (0, 0.5, 1) | GRPO + λ·hindsight GRPO, only on groups with mean reward < 0.8 | Robot VLAs (π0.5, GR00T, OpenVLA-OFT); Qwen3-VL relabeler | About 5× sample efficiency. Keeps 70–80% of groups vs 20–40%. Real robot 56% vs 22% at 160 rollouts |
| [HSL, 2607.04235](https://proceedings.iclr.cc/paper_files/paper/2026/file/efcf4c92de26fdd19b64ce553636d422-Paper-Conference.pdf), ICLR 2026 [R limitations; S rest] | Auxiliary LLM lists all goals achieved; each pairs with the prefix up to first achievement | SFT or DPO, action masking, reweighting | ALFWorld, PlanCraft, WebShop; Llama-3.2-1B agent, Llama-3.3-70B relabeler | ALFWorld unseen: SFT 78.36 → 97.76. WebShop: DPO 69.54 → 70.52. Relabel precision 180/200 |
| [GCSL-bey, 2605.16345](https://arxiv.org/abs/2605.16345), May 2026 [S] | Each sample is a positive for every quality threshold it exceeds | Offline supervised, no RL | Toxicity, code (Mercury), recommendation; Qwen3-4B | Code pass rate: SFT 0.723 → 0.777. DPO 0.675 |
| [AgentHER, 2603.21357](https://arxiv.org/abs/2603.21357), Mar 2026 [S] | LLM writes a new user prompt the trajectory satisfies; independent judge gates it | SFT, DPO | WebArena, ToolBench; Qwen2.5, Llama-3.1, GPT-4o | +7.1 to +11.7 pp over SFT on successes. Precision 94.1–97.7% on 200 pairs |
| [HiR, 2512.23457](https://arxiv.org/abs/2512.23457), Dec 2025 [R objective; S rest] | Drop unmet constraints from the instruction | REINFORCE++ with PPO clipping | Instruction following; Llama-3.2-3B, Qwen2.5-7B, Qwen3-4B | Llama MulDimIF 35.8 → 84.9. IFEval 71.2 → 83.6 |
| [SAC-GLAM, 2410.12481](https://arxiv.org/abs/2410.12481), Oct 2024 [S] | HER "future" strategy on natural-language goals, 50% of batch | Discrete SAC, MLP critic on decoder | Playground-Text (8,470 tasks); Flan-T5-base | More sample efficient than PPO; no exact success numbers in text |
| [CodeIt, 2402.04858](https://arxiv.org/abs/2402.04858), ICML 2024 [A] | Program's actual output replaces target output | Prioritized replay and supervised training | ARC as programming by examples | 15% of ARC evaluation tasks |
| [Open-ended relabeling, 2506.20061](https://arxiv.org/abs/2506.20061), Jun 2025 [A] | LLM writes instructions for subtasks completed in failures | RL policy (the LLM is the relabeler, not the trained policy) | Craftax | No numbers in abstract |

Pre-2024 lineage:
- [HIR, 2302.05206](https://arxiv.org/abs/2302.05206) [R sections; not to be confused with HiR]: two-phase relabel-then-supervise on 12 BigBench tasks with FLAN-T5-large. It includes sub-output relabeling at intermediate timesteps and a contrastive instruction loss. It beat the best baseline by 41.2% and 29.2% on Tracking Shuffled Objects (5) and (7).
- [Aygün et al., 2112.10664](https://arxiv.org/abs/2112.10664) [R intro]: clauses reached become hindsight goals; equal or better than E on 16 of 20 TPTP domains, shorter proofs in about 98% of cases. The learner is a clause-scoring network, not an LLM.
- [L, unread]: [LLaMA Rider, 2310.08922](https://arxiv.org/abs/2310.08922), [Augmenting Autotelic Agents, 2305.12487](https://arxiv.org/abs/2305.12487), [Chain of Hindsight, 2305.16554](https://arxiv.org/abs/2305.16554), [Context-Aware Language Modeling, 2204.10198](https://arxiv.org/abs/2204.10198), [Pre-Trained LMs for Decision-Making, 2202.01771](https://arxiv.org/abs/2202.01771).

**B. Context-side guidance, the mirror image of relabeling**
- [OC-GRPO, 2607.19313](https://arxiv.org/abs/2607.19313) (Meta, Columbia; v2 Aug 2026) [R]:
  - The authors call HER and OC-GRPO mirror images: HER changes the goal post hoc, while OC-GRPO changes the prompt beforehand and corrects back to the original goal.
  - Per-token ratio: π_θ(y_t | x, y_<t) / π_old(y_t | g(x), y_<t).
  - Setup: 595 MATH problems with pass@64 = 0, Qwen2.5-7B, 3 seeds.
  - Average P@1 across AIME, Gaokao2023 and OmniMath: GRPO 27.8, POPE* 30.3, BREAD* 29.5, OC-GRPO-Fixed 31.7. P@16 moves far less (49.6 → 51.4).
  - Guided baselines fall below GRPO at smaller scale: BREAD* −3.4% at 3B, PrefixRL* −7.2% at 1.5B (single-seed tables).

**C. Fixed-goal hindsight: credit and distillation, not goal relabeling**
These keep the goal fixed and use hindsight to decide which tokens or turns get credit. All are 2026 preprints.
- [HP-RLVR, 2610.20497](https://arxiv.org/abs/2610.20497) [A]: one rollout per prompt, token credit from the JS divergence between causal and hindsight views. Trains 1.21×, 1.46× and 2.30× faster than GRPO on math, code and ALFWorld with 1/8 the rollouts, at comparable accuracy. GRPO had zero gradient norm in 43–49% of ALFWorld records.
- [TriGRPO, 2611.02706](https://arxiv.org/abs/2611.02706) [A]: tree branching at matched decision states, no numbers in abstract.
- [TreeHCA, 2610.12828](https://arxiv.org/abs/2610.12828) [A]: tree of revisited histories with inverse-hindsight importance correction, seven QA benchmarks.
- [GraphHCA, 2609.35084](https://arxiv.org/abs/2609.35084) [A]: closed-form state-wise success potential for deterministic terminal-goal tasks, up to +24.6 points over GRPO on ALFWorld.
- [SCOPE, 2610.38391](https://arxiv.org/abs/2610.38391) [A]: ALFWorld unseen 89.6%, 23.2 points above GRPO.
- [TrajEvolve, 2610.28060](https://arxiv.org/abs/2610.28060) [A]: refines weak steps, with credit from counterfactual necessity labels.
- [UniOPSD, 2609.34810](https://arxiv.org/abs/2609.34810) [A].
- [TRIAL, 2608.07371](https://arxiv.org/abs/2608.07371) [R abstract, limitations]: WebShop Qwen3-1.7B success 56.4% → 75.2%.
- [HindSearch, 2608.01597](https://arxiv.org/abs/2608.01597) [R intro]: a judge with the gold answer writes a critique of each failure, 39.4% average EM, and removing gold access erases most of the gain.
- [SERL, 2605.19447](https://arxiv.org/abs/2605.19447) [A]: ALFWorld 90.0%, WebShop 80.1%.
- [HSAD, 2610.13000](https://arxiv.org/abs/2610.13000) [A]: trains an advisor, executor frozen.
- [FLARE, 2609.23808](https://arxiv.org/abs/2609.23808) [A]: coding agents, step-level generative reward model. Its abstract mentions no relabeling.

**D. Replay and goal sampling without relabeling**
- [Arnal et al., 2604.08706](https://arxiv.org/abs/2604.08706) [A], [ICML 2026](https://proceedings.mlr.press/v306/arnal26a.html) [L]: replay buffers reduce inference compute without hurting performance and preserve entropy.
- [RLEP, 2507.07451](https://arxiv.org/abs/2507.07451) [L].
- ExGRPO: known only through [OC-GRPO's description](https://arxiv.org/abs/2607.19313) of a correctness-organized buffer. I did not locate it.
- [SEC, 2505.14970](https://arxiv.org/abs/2505.14970) [S]: non-stationary bandit over problem categories, rewarded by batch mean |advantage|. Countdown OOD, Qwen2.5-3B, GRPO: 0.479 → 0.542. PPO on Countdown OOD: 0.159 → 0.224. Gains are smaller or absent at 7B. The expected |A| of 2√(p(1−p)) peaks at 50% success.

**Named candidates checked**

| Candidate | Finding | Tag |
|---|---|---|
| [DeepSeek-Prover-V1.5, 2408.08152](https://arxiv.org/abs/2408.08152) | Does not relabel. In the ICLR version, the only non-reference "hindsight" mention describes Aygün et al. in related work. Uses RMaxTS intrinsic reward. miniF2F 63.5%, ProofNet 25.3% | [R, text search] |
| [Seed-Prover 1.5, 2512.17260](https://arxiv.org/abs/2512.17260) | No "hindsight" or relabeling reported. VAPO with Lean reward +1/−1; proving conditioned on a summary of failed attempts; lemmas cached and reused. PutnamBench 87.9% | [S] |
| [Seed-Prover, 2507.23726](https://arxiv.org/abs/2507.23726) | Lemma-based whole proofs, RL via Lean feedback. Hindsight absent from abstract. 78.1% of formalized past IMO problems | [A] |
| [Aristotle, 2510.01346](https://arxiv.org/abs/2510.01346) | Informal system generates and formalizes lemmas. RL and hindsight absent from abstract | [A] |
| [Goedel-Prover-V2, 2508.03613](https://arxiv.org/abs/2508.03613) | Scaffolded synthetic problems and compiler-guided self-correction. Relabeling not confirmed either way. miniF2F 88.1% pass@32 (90.4% with self-correction). PutnamBench figures differ across sources | [L] |
| [Self-Supervised Theorem Discovery, 2606.28747](https://arxiv.org/abs/2606.28747) (ICML 2026 AI4Math workshop) | **Real hindsight in proving, but in a Hilbert system with a small policy, not an LLM or Lean.** Reached theorems become goals; GCSL cross-entropy; 21K theorems; 30% of 30 human benchmarks; lemmas raise GPT-5-high from about 23% to about 30% (read from a figure) | [R] |
| [SelfGoal, 2406.04784](https://arxiv.org/abs/2406.04784) | Subgoal tree built during interaction. Training absent from abstract, so it reads as an inference-time method | [A] |
| [ReGenesis, 2410.02108](https://arxiv.org/abs/2410.02108) | Self-synthesized reasoning paths as post-training data. Replay, RL and relabeling are all absent from the abstract, so the "replay" framing is unsupported by what I read. OOD +6.1% vs −4.6% for prior methods | [A] |
| Decision-Transformer-style conditioning | Closest is GCSL-bey's quantized thresholds, which cites DT. HIR mentions "ranks about 75%" instructions as a possibility. I found no return-to-go token method for LLM post-training | [S]/[R] |
| [ECHO, 2510.10304](https://arxiv.org/abs/2510.10304) | Hindsight trajectory rewriting, but into prompt memory, not weights. Up to 80% over baselines on XMiniGrid and PeopleJoinQA | [A] |

### Inferences
- 2610.21060 is the paper closest to the reader's project. Its evidence is weak (see the next section), so the Countdown question is open rather than settled.
- Search terms matter. Family C dominates recent "hindsight" results but does not address goal conditioning.

### Gaps
- No complete citing list for 2505.18098. Retrying the Semantic Scholar API or using Google Scholar would close this.
- Family C and most of the prover row were not read in full, so some may contain relabeling components the abstracts omit.
- I listed but did not open [HSEARCH-R1](https://openalex.org/W7224420138), which surfaced only as a title in OpenAlex.

## How is a "goal" represented for LLMs, and what are the equivalents of state and goal-reaching?

### Takeaway
Nearly every method represents the goal as text inside the prompt, and the state as the prompt plus the token or turn prefix. What really differs is the goal-reaching test, and that test decides how reliable relabeling can be.

### Cited Findings

| Goal representation | Example | State | Goal-reaching test |
|---|---|---|---|
| Target value in prompt | [TBRM on Countdown](https://arxiv.org/abs/2610.21060), [CodeIt](https://arxiv.org/abs/2402.04858) | Prompt + token prefix | Deterministic evaluation |
| Formula or clause | [Ota et al.](https://arxiv.org/abs/2606.28747), [Aygün et al.](https://arxiv.org/abs/2112.10664) | Proof stack or clause set | Proof checker |
| Subset of constraints | [HiR](https://arxiv.org/abs/2512.23457) | Prompt + prefix | Rule verifier, or LLM judge for soft constraints |
| Natural-language instruction | [HSL](https://arxiv.org/abs/2607.04235), [AgentHER](https://arxiv.org/abs/2603.21357), [LfH](https://arxiv.org/abs/2607.09042), [SAC-GLAM](https://arxiv.org/abs/2410.12481) | Interaction history | LLM or VLM judge, or environment |
| Quality threshold (token or sentence) | [GCSL-bey](https://arxiv.org/abs/2605.16345) | Prompt + prefix | Scalar feedback ≥ threshold |
| Future-state embedding | [PNLC](https://arxiv.org/abs/2505.18098) | Summarized history embedding | Binary indicator on the sampled future state |
| Future token representation | [Nath et al.](https://arxiv.org/abs/2407.13887) | Token representation | Cosine similarity to a goal-state representation |
| Verified downstream checkpoint | [TRI](https://arxiv.org/abs/2606.05030) [A] | Prefix + suffix (infilling) | Lean 4 or Python verifier |
| Executor goal from a planner blueprint | [HiMAC](https://arxiv.org/abs/2603.00977) [A] | Interaction history | Environment; details absent from abstract |

- [TBRM](https://arxiv.org/abs/2610.21060) states that autoregressive state transitions are deterministic, with the state being the token prefix [R].
- Nath et al. use one goal representation in training (future tokens) and another at inference (the mean representation of goal-state completions from training data), and name this as a limitation [R].

### Inferences
- Countdown has the cheapest reaching test in this table, an exact deterministic check. This removes the judge-noise problem that dominates the AgentHER, HSL and LfH limitations.
- An LLM prompt is the observation as well as the goal. The goal therefore changes the input to every token's conditional, unlike the concatenated goal vector in classic HER. This is why the ratios in the next section depart from 1.

### Gaps
- I found no study comparing goal encodings on one task, other than GCSL-bey's token vs natural-language contrast.

## For which task domains does relabeling work, and what is known about bias and distribution shift?

### Takeaway
Relabeling has the most support where the achieved outcome is mechanically checkable or the goal space is diverse, and the least for short-horizon, narrow-goal tasks and for error-dominated failures. Direct evidence on bias is thin. The one Countdown paper reports late collapse that its author attributes to overfitting relabeled goals.

### Cited Findings

**Where it helps and where it does not**
- HSL's gains are largest on ALFWorld and smallest on WebShop. The authors say gains are smaller for short-horizon tasks with narrow goal spaces [S, R](https://arxiv.org/abs/2607.04235).
- AgentHER gains vary by failure type: Incomplete +11.2 pp, Constraint_Violation +9.8 pp, Tool_Error +2.1 pp. Crashed or empty trajectories are unusable [S](https://arxiv.org/abs/2603.21357).
- LfH depends on failure diversity, since repetitive policies give little to relabel [S](https://arxiv.org/abs/2607.09042).
- I found no paper relabeling natural-language math problems with wrong answers. On math, the published approach is the opposite direction, [prefix guidance with correction](https://arxiv.org/abs/2607.19313) [R].

**Which goals to relabel**
- HSL's RelabelFailure ablation, which relabels only the final goal of failed trajectories, is consistently and substantially worse than relabeling all achieved goals on ALFWorld [S](https://arxiv.org/abs/2607.04235).
- [Aygün et al.](https://arxiv.org/abs/2112.10664) also use all intermediate clauses as goals rather than one final state [R]. [HIR](https://arxiv.org/abs/2302.05206) relabels at intermediate timesteps, and its ablation favors sub-output sampling [R].
- LfH: a mean-reward threshold of 0.8 beat 0.1 and 0.5, and beat relabeling all groups or a random 70% [S](https://arxiv.org/abs/2607.09042).
- AgentHER: removing the confidence filter costs −4.1 pp; random prompt assignment costs −6.0 pp [S](https://arxiv.org/abs/2603.21357).
- HiR: selected replay usually beats random replay, but not always (FollowBench on Qwen2.5-7B: 66.2 random vs 65.1) [S](https://arxiv.org/abs/2512.23457).
- GCSL-bey: filtering to thresholds above the training mean raises beyond score from 0.658 to 0.714 [S](https://arxiv.org/abs/2605.16345).

**Off-policy treatment differs across papers**
- [LfH eq. 7](https://arxiv.org/abs/2607.09042) uses r̃ = π_θ(a | o, g′) / π_old(a | o, g), citing hindsight policy gradients, and also clips the hindsight loss because it can become very large early on [R].
- [HiR](https://arxiv.org/abs/2512.23457) uses the same form, π_θ(y_t | q′, y_<t) / π_old(y_t | q, y_<t), inside a clipped surrogate. It does not analyze the mismatch, according to the summarizer's reading [R formula; S analysis].
- [OC-GRPO](https://arxiv.org/abs/2607.19313) has the same form in the opposite direction, claims unbiasedness for the original objective, and claims variance scales with the guidance prefix length, so "use the shortest guidance that breaks the cliff" [R claims; I did not check the proof].
- [SAC-GLAM](https://arxiv.org/abs/2410.12481) has no IS correction and limits staleness with a small buffer and 3-step returns [S]. HSL and AgentHER use supervised losses, so they need no ratio.

**Bias and shift evidence**
- [TBRM](https://arxiv.org/abs/2610.21060) reports late-stage mode collapse, "likely driven by the policy overfitting to synthetic, relabeled target goals", and proposes curriculum scheduling [R]. Going from TBRM-RLOO (150 steps) to the hindsight variant (200 steps), P@1 rises from 0.46 to 0.64 while P@16 falls from 0.84 to 0.74 [S]. These are different step counts, and no step-matched ablation is given.
- [HSL](https://arxiv.org/abs/2607.04235): the relabeled goal mix is skewed. "Put" is overrepresented, "examine" is under 5% and has the lowest success (54.85%). Reweighting does not fully match the original distribution [S, R]. Its bound (Theorem 1) includes occupancy coverage and hindsight-expert optimality terms [S].
- [SAC-GLAM](https://arxiv.org/abs/2410.12481): relabeling makes buffers positive-dominated, and its fix assumes knowledge of the goal distribution [S].
- [GCSL-bey](https://arxiv.org/abs/2605.16345): gains shrink or reverse when inference goals lie too far beyond the training range [S].
- [AgentHER](https://arxiv.org/abs/2603.21357): coverage rises (14 vs 11 of 18 clusters, entropy 1.83 → 2.47 nats), acceptance falls with iteration (73.2 → 68.0%), and unbiasedness assumes a perfect judge [S]. WebArena training and evaluation share the same 812 task environments, which the authors flag [S].
- [OC-GRPO](https://arxiv.org/abs/2607.19313): uncorrected guided training relies on "back-generalization", which appears capacity-dependent. The authors give a toy case where the objectives prefer opposite policies [R].

**Caveats on the Countdown paper**
- [TBRM](https://arxiv.org/abs/2610.21060) has one author, no peer-review venue listed, and no "seed" anywhere in the extracted text [R]. It also has internal inconsistencies, such as β of 0.01–0.02 in one section and 0.001 in another [S].
- Its prose says relabeling converts a failure into a successful demonstration, but Algorithm 1 line 29 generates G new rollouts for relabeled prompts [R].
- In Algorithm 1, global_step increments only in the standard-batch phase, not the relabel phase (lines 26 and 32–33) [R].

### Inferences
These are my reasoning from the sources, not reported results.

**Reading the Countdown evidence**
- As written, TBRM's Algorithm 1 is goal sampling from achieved outcomes, not trajectory reuse. Both the zero-signal problem and the off-policy question look different from HER. The prose and the algorithm conflict, so its code would be needed to settle this.
- If global_step really excludes relabel updates, "200 steps" undercounts gradient steps for the hindsight run, which weakens the comparison further.
- The P@1 up, P@16 down pattern is what diversity loss would look like, but one unseeded table cannot establish that.

**Design implications for GRPO or PPO on Countdown**
1. **Group structure is the first constraint.** GRPO's gradient comes from within-group variance ([OC-GRPO](https://arxiv.org/abs/2607.19313) explains this). If each failed rollout is relabeled to its own reached value, every rollout succeeds at its own goal and nothing shares a baseline, so the relative advantage is zero or undefined. Three published ways around this:
   - Use one shared anchor goal and rescore the whole group, as LfH does. On Countdown this is exact and free: pick one reached value and score all K rollouts against it.
   - Sample fresh rollouts on the relabeled prompt, as TBRM's algorithm does. This is on-policy but costs inference.
   - Use a supervised or RLOO-style loss with no group variance requirement.
2. **Prefer the anchor option as a first experiment.** It reuses existing rollouts, needs no judge, and has a published GRPO objective (LfH's L_GRPO + λ·min(L_H-GRPO, c)).
3. **Log the ratio.** Conditioning on a different target changes every token's conditional, so r̃ may start far from 1 and saturate the PPO clip, which could silently change the effective loss. Report the clip fraction for hindsight terms separately. Note that a per-token ratio does not correct for the rollout prefix having been sampled under another goal, so I would not assume the hindsight estimator is unbiased.
4. **Relabel selectively.** Gate relabeling on low group success, as LfH does (0.8 threshold). Relabeling everything was worse there.
5. **Filter the goal distribution.** Reject malformed derivations and targets outside the natural target range, and check whether reached values skew small or trivial. Compare relabeled and natural target histograms directly. TBRM reports no such filter beyond "valid" in prose.
6. **Consider intermediates.** HSL, Aygün and HIR all favor many achieved goals over a single final one. Countdown equations produce intermediate values, though using a prefix as a solution changes which numbers are consumed, so the rewritten prompt must remain a well-posed instance.
7. **Evaluate on natural targets only and report P@1 and P@16 together.** Add a step-matched no-relabel arm and multiple seeds, the comparison the TBRM paper lacks. Count gradient updates, not loop steps.
8. **Schedule the relabel fraction.** TBRM's collapse and SAC-GLAM's positive-dominated buffers both suggest decaying λ or the relabel share. This is untested on Countdown. [SEC](https://arxiv.org/abs/2505.14970) offers a compatible signal, since |A| peaks near 50% success.

**Unnatural relabels**
- Relabeling looks safest where a reached outcome defines a valid new problem instance: arithmetic targets, program outputs, proved formulas, dropped constraints. It looks weakest where the outcome does not define a problem. A wrong math answer gives no natural question to attach it to, and I found no paper attempting this.
- Triviality is a distinct risk. In HiR and in Countdown, replay success is guaranteed by construction, so the signal must come from comparison inside a group or from the difficulty of the instance, not from the label itself.

### Gaps
- No step-matched, multi-seed test of hindsight on Countdown exists in what I found, and none on GRPO or PPO specifically. TBRM uses a Bellman residual loss.
- No paper directly measures the relabeled vs natural target distribution on an arithmetic task.
- No study isolates how much a target token change moves the ratios in practice.
- I found no hindsight relabeling for agentic coding using test cases as goals. Searches returned [FLARE](https://arxiv.org/abs/2609.23808), which uses a reward model, and GCSL-bey's Mercury code task, which uses quality thresholds.

## Do any approaches use goal-conditioned value functions or contrastive RL, or multi-goal or subgoal decomposition?

### Takeaway
Yes, but rarely in training the policy's weights. Goal-conditioned critics and contrastive representations exist as auxiliary modules. Hierarchical work is more common, though usually with no learned goal-conditioned value, and I found no contrastive RL objective applied to LLM policy training.

### Cited Findings

**Goal-conditioned value**
- [PNLC](https://arxiv.org/abs/2505.18098): goal-conditioned IQL on embeddings, used only at inference [R].
- [Nath et al.](https://arxiv.org/abs/2407.13887) (NeurIPS 2024) [R portions]:
  - The closest contrastive work. A reward model is trained contrastively, with positive goals sampled from future tokens of preferred responses and negatives from dispreferred ones. Q-values are cosine similarities between representations and goal states.
  - AUROC gains up to 0.09 on MATH and GSM8k. Filters up to 55% of generated tokens on math.
  - Steering a Llama 3 model improves helpfulness by 9.6%, correctness 12.2%, coherence 16.5%, complexity 21.6% over SFT.
  - The authors state that feeding the Q-value signal into policy RL is future work. So it was not done there.
- [SAC-GLAM](https://arxiv.org/abs/2410.12481): goal-conditioned scalar Q in an actor-critic setting, on one text environment [S].
- [GraphHCA](https://arxiv.org/abs/2609.35084): a tabular-style state success potential from pooled rollouts for deterministic terminal-goal tasks [A].

**Language-valued critics**
- [NLAC, 2512.04601](https://arxiv.org/abs/2512.04601) (Hong, Liu, Ling, Chen, Levine; [NeurIPS 2026 listing](https://neurips.cc/virtual/2026/poster/150763)) [L, primary not read]: a generative text critic with a language-space Bellman backup and a refinement policy, off-policy without policy gradients. Secondary sources list MATH500-Hard, 20 Questions and τ-Bench. Scalar results not verified. This looks like the training-side successor to PNLC, but I did not confirm the relationship.
- [NLRL, 2411.14251](https://arxiv.org/abs/2411.14251) [L]: language value functions, reported on Maze and Tic-Tac-Toe per snippets.

**Multi-goal and hierarchical**
- [HSL](https://arxiv.org/abs/2607.04235) relabels all goals in a trajectory, and [HIR](https://arxiv.org/abs/2302.05206) relabels at sub-output level [S, R].
- [HiMAC, 2603.00977](https://arxiv.org/abs/2603.00977) [A]: planner blueprint plus goal-conditioned executor, critic-free group RL at two levels, ALFWorld, WebShop, Sokoban. No numbers in the abstract.
- [TRI, 2606.05030](https://arxiv.org/abs/2606.05030) (ECML PKDD 2026) [A]: "goal-conditioned bridging" infills between a verified prefix and a downstream milestone, SFT then preference optimization with a formal verifier. 31.2% fewer tokens per problem.
- [Seed-Prover 1.5](https://arxiv.org/abs/2512.17260) [S] and [Aristotle](https://arxiv.org/abs/2510.01346) [A]: lemma or sketch decomposition, not goal-conditioned RL as described.
- [Ota et al.](https://arxiv.org/abs/2606.28747) [R]: a lemma library grows the action space across generations, 38 actions after 6 generations. This is the closest hindsight-plus-hierarchy example, outside LLMs.
- [SelfGoal](https://arxiv.org/abs/2406.04784) [A]: inference-time subgoal trees.
- [The Agentic RL survey](https://arxiv.org/pdf/2509.02547) [L, unread beyond a snippet].

### Inferences
- A clear gap: goal-conditioned Q(s, a, g) trained on rollouts and used as a baseline or advantage for LLM GRPO or PPO. I found no paper doing this. The pieces exist: Nath's token-level goal-similarity Q, GraphHCA's success potential, and HER-style sampling in PNLC.
- Countdown is a good testbed for this because reached values are exact, so the positive-pair labels would be noise-free. This is a proposal, not a finding.

### Gaps
- My search for contrastive RL on LLMs returned only non-LLM work such as [Eysenbach et al.](https://proceedings.neurips.cc/paper_files/paper/2022/file/e7663e974c4ee7a2b475a4775201ce1f-Paper-Conference.pdf) and Nath et al. Absence here reflects a small number of queries, not a proof of absence.

## What open problems do the authors themselves state?

### Takeaway
Authors repeatedly name relabeler reliability, goal-distribution mismatch, curriculum between relabeled and real goals, and generalizing beyond predefined goal spaces. None states a solved answer on the correct off-policy treatment for LLM policy gradients.

### Cited Findings
- **Relabeler quality.**
  - HSL: joint learning of relabeler and agent, and a finer notion of action relevance than binary, possibly by training the relabeler in a role akin to a reward or value function [R](https://arxiv.org/abs/2607.04235).
  - AgentHER: tighten unbiasedness under a noisy judge, and learn the goal synthesis step [S](https://arxiv.org/abs/2603.21357).
  - LfH: better filtering, uncertainty estimates, lightweight human verification [S](https://arxiv.org/abs/2607.09042).
- **Goal space and value.** HSL: relabeling without a predefined goal space, plus scoring and safeguarding unintended goals that may be low-value or malicious [R](https://arxiv.org/abs/2607.04235).
- **Exploration and diversity.**
  - HSL: more diverse exploration, and removing the need for ground-truth demonstrations [R](https://arxiv.org/abs/2607.04235).
  - PNLC: the quality and diversity of offline data required [R](https://arxiv.org/abs/2505.18098).
  - LfH: repetitive policies limit relabeling [S](https://arxiv.org/abs/2607.09042).
- **Curriculum and collapse.** TBRM: dynamic curriculum scheduling between original and relabeled data to reduce late-stage mode collapse, a learnable β, a Mixture-of-Experts design, and evaluation on GSM8K and MATH [R, S](https://arxiv.org/abs/2610.21060).
- **Online and multimodal extension.** AgentHER: online relabeling and multimodal trajectories, plus a clean held-out split [S](https://arxiv.org/abs/2603.21357). HSL: open-ended and multimodal settings [R](https://arxiv.org/abs/2607.04235). GCSL-bey: online collection and multi-aspect feedback [S](https://arxiv.org/abs/2605.16345).
- **Value-function generality.** PNLC: moving from task-specific critics to general reasoning [R](https://arxiv.org/abs/2505.18098). Nath et al.: better inference-time goal states, separating Q-value from reward signals, and using Q-values in policy RL [R](https://arxiv.org/abs/2407.13887).
- **Privileged context.** OC-GRPO: extend correction to agentic settings, where tool results or oracle subgoals are available at training time only [R](https://arxiv.org/abs/2607.19313).
- **Curriculum categories.** SEC: effectiveness with automatically inferred categories is unexplored [S](https://arxiv.org/abs/2505.14970).
- **Scope.** Ota et al.: other axiom systems, first-order logic, set theory [R](https://arxiv.org/abs/2606.28747). TRIAL: less structured interaction beyond serializable post-action evidence [R](https://arxiv.org/abs/2608.07371).

### Inferences
- The open problems most relevant to the reader, in my judgment, are the off-policy treatment of relabeled data under clipped per-token ratios, and how to schedule relabeled goals against real ones. Neither is solved in these sources, and Countdown's exact verifier makes both testable without judge noise.

### Gaps
- Open-problem statements for the [A] and [L] papers were not collected, because I did not read their full texts.
