# Census of goal relabeling, hindsight and goal-conditioned training for LLM weights (as of 2026-11-05)

**Read depth tags.** No paper was read cover to cover in this pass, so read [Full] narrowly.
- **[Full]**: I retrieved the full text and read the method, result or limitation passages directly.
- **[Full, scan]**: I retrieved the full text and ran term searches, reading only the hits. Absence means the terms did not appear in the body text.
- **[Summarized]**: the text went through a fetch summarizer, and I did not check its numbers.
- **[Abstract]**: arXiv or index abstract only, and sometimes only its first 500 to 800 characters.
- **[Snippet]**: title or listing only. Treat as a lead, not a finding.
- **"earlier"**: carried from `gcrl_post_training.md` without re-reading (its R, S, A, L map to Full, Summarized, Abstract, Snippet).

**This is not exhaustive.** Search was cut short by rate limits and a shared search budget. See the final section before treating any absence as real.

**Scores are the authors' own.** Most are 2026 preprints with few seeds and no independent replication.

## Citation map: who cites the eight anchor papers?

### Takeaway
Semantic Scholar worked this time and returned the first real forward-citation lists. PNLC has 11 citing entries against OpenAlex's 1, and no abstract I read extends its critic. The relabeling line now cites itself: HSL and AgentHER are the hubs, and this citation walk found most of the new relabeling papers below. 2610.21060 and GCSL-bey have no indexed citers.

### Cited Findings
Counts come from the [Semantic Scholar citations API](https://api.semanticscholar.org/graph/v1/paper/ARXIV:2505.18098/citations) and the [OpenAlex](https://api.openalex.org/works) `cites:` filter, both queried on 2026-11-05. The citing lists are full listings, but I read only some of the citing papers, as tagged below.

| Anchor | S2 | OpenAlex | Citing papers on S2 (arXiv ID) |
|---|---|---|---|
| [PNLC, 2505.18098](https://arxiv.org/abs/2505.18098) | 11 | 1 | NLAC 2512.04601; POPE 2601.18779 (listed twice); Reuse your FLOPs 2601.18795; Generalization Gap in LLM Planning 2601.14456; MiRA 2603.19685; GCSL-bey 2605.16345; RECIPE 2605.19976; BOOST 2605.24743; Modularized RL survey 2606.21943; Radiotherapy agent 2607.14870 |
| [2610.21060](https://arxiv.org/abs/2610.21060) | 0 | 0 | None. It is only weeks old |
| [HiR, 2512.23457](https://arxiv.org/abs/2512.23457) | 9 | 0 | Reward-specific token credit 2610.21439; Pointwise rubric rewards 2610.18766; ScopeIF 2609.32189; MOPD-Router 2609.30837; CC-OPD 2609.27421; CIPO 2605.14539; Memory survey 2605.06716; Rubrics to Tokens 2604.02795; FMBench 2602.06384 |
| [LfH, 2607.09042](https://arxiv.org/abs/2607.09042) | 1 | 0 | Achieve What You Imagined 2609.33832 |
| [HSL, 2607.04235](https://arxiv.org/abs/2607.04235) | 7 | 0 | HSAD 2610.13000; Task-Progress Distillation 2610.10332; EVOKE 2609.38334; AgentBrew 2609.05837; ProgRouter 2608.25992; Phi-Nav 2607.01754; AgentHER 2603.21357 |
| [AgentHER, 2603.21357](https://arxiv.org/abs/2603.21357) | 13 | 1 | NIOCIS 2610.25985; SOLO 2609.34321; AgentBrew 2609.05837; MemeMind 2608.09316; Agent Memory Distillation 2608.07169; State2State 2608.04934; HindSearch 2608.01597; Cognitive-architecture review 2607.23942; OC-GRPO 2607.19313; Speculate with Memory 2607.12236; Grounded Scaling 2606.22495; AdaRubric 2603.21362 (listed twice) |
| [GCSL-bey, 2605.16345](https://arxiv.org/abs/2605.16345) | 0 | 0 | None |
| [SAC-GLAM, 2410.12481](https://arxiv.org/abs/2410.12481) | 7 | 3 | TheoryCoder-2 2602.00929; COVR 2601.06122; SGRL 2509.22008; Alchemist 2503.01066; MAGELLAN 2502.07709; LLM overview (Access, no arXiv ID); SELU (no arXiv ID) |

- OpenAlex adds two works not on S2:
  - a [noise-aware advantage reweighting paper](https://doi.org/10.1007/s12293-026-00532-3) citing AgentHER;
  - a [TechRxiv agentic RL survey](https://doi.org/10.36227/techrxiv.176972131.13438500/v1) citing SAC-GLAM.
- I also pulled lists for papers outside the eight:
  - [HIR 2302.05206](https://arxiv.org/abs/2302.05206): 84 on S2, 13 on OpenAlex.
  - [CodeIt 2402.04858](https://arxiv.org/abs/2402.04858): 35 on S2, 6 on OpenAlex.
  - [OC-GRPO 2607.19313](https://arxiv.org/abs/2607.19313): 11.
  - [Open-Ended Instruction Relabeling 2506.20061](https://arxiv.org/abs/2506.20061): 3.
  - [Nath et al. 2407.13887](https://arxiv.org/abs/2407.13887): 2.
- PNLC's citers that I read at abstract level use it as related work and do not extend the critic:
  - [Generalization Gap](https://arxiv.org/abs/2601.14456) studies PDDL plans with a verifier reward.
  - [MiRA](https://arxiv.org/abs/2603.19685) uses milestone rewards and takes Gemma3-12B from 6.4% to 43.0% on WebArena-Lite.
  - [BOOST](https://arxiv.org/abs/2605.24743) reweights synthetic trajectories.
  - The [survey](https://arxiv.org/abs/2606.21943) maps the field.
  - POPE, Reuse your FLOPs, RECIPE and the radiotherapy agent are [Snippet] here, so I cannot rule out a critic extension in those four. NLAC is covered in the earlier notes as a likely training-side successor, with that relationship still unconfirmed.
- S2 lists "Learning More from Less: Reinforcement Learning from Hindsight" as a separate citer of 2506.20061 with no arXiv ID. A web result gives that as the [PDF title of 2607.09042](https://arxiv.org/pdf/2607.09042), so it is probably LfH, not a new paper. I did not open the PDF to confirm [Snippet].

### Inferences
- Zero citers for 2610.21060 and GCSL-bey reflects recency and index lag more than disinterest. GCSL-bey is itself listed as citing PNLC, so it is indexed.
- HSL and AgentHER are the practical entry points for following this line forward.

### Gaps
- Google Scholar was not tried. Its counts would probably be higher than S2's for recent preprints.
- Citation indexes lag new preprints, so the lists are a lower bound.

## All goal-relabeling work, by idea category

### Takeaway
The goal-relabeling line is much larger than the earlier notes showed, with more than 30 new or newly read relabeling or relabeling-adjacent papers here. The biggest correction is that **HER-style reuse is established in LLM provers**: Aristotle states it outright, ProD-RL calls its method an instance of HER, and Goedel-Prover-V2 and HunyuanProver do the same thing without using the word. Program synthesis has the closest analog to Countdown (CodeIt, SOAR), and preference data has a clean two-sided form (BPS). Still missing: **no paper applies HER to GRPO or PPO on natural-language math or Countdown**.

### Cited Findings

**Census table: goal relabeling.** "Earlier" rows are included for completeness and not re-read.

| Paper | Idea category | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| **G1. Reached value or program output becomes the goal (exact check)** | | | | | | |
| [TBRM-RLOO-Hindsight, 2610.21060](https://arxiv.org/abs/2610.21060) | Reached value as target, fresh rollouts per Alg. 1 | Countdown 3to4 | Qwen2.5-0.5B | P@1 0.64, P@16 0.74 at 200 steps; no hindsight 0.46, 0.84 at 150 | Late mode collapse attributed to overfitting relabeled goals; no matched ablation | Full and Summarized, earlier |
| [CodeIt, 2402.04858](https://arxiv.org/abs/2402.04858) | Realized output replaces target output, prioritized replay | ARC | Pretrained LLM (name not checked) | 15% of ARC evaluation tasks | Relies on hand-designed DSL, interpreter, initial ground-truth programs | Full |
| [SOAR, 2507.14172](https://arxiv.org/abs/2507.14172) | Failed Python programs retroactively define new problems | ARC-AGI | Open-weight LLMs (names not checked) | 52% of public test set, with test-time training | 6,000 attempts per task per iteration; gains diminish; low solution diversity named as a likely bottleneck | Full |
| **G2. Proof states, sub-trees or lemmas become goals** (details in the prover section) | | | | | | |
| [ProD-RL, 2411.01829](https://arxiv.org/abs/2411.01829) | HER, with hindsight trajectories as correct proof sub-trees | AFP-derived theorems | Name not checked | Pass 40.8 → 45.5%; OOD 36.5 → 39.5% | Worse than SFT without lemmas on miniF2F; proposes no meaningful lemmas there | Full |
| [Aristotle, 2510.01346](https://arxiv.org/abs/2510.01346) | Proofs of non-root states rendered as root states, "similar to" HER | Lean, IMO | Over 200B (earlier report) | IMO 2025 5 of 6 (earlier report); no ablation isolating HER | Filters by nontriviality | Full |
| [Goedel-Prover-V2, 2508.03613](https://arxiv.org/abs/2508.03613) | `extract_goal` on failed attempts yields new statements, plus their negations | Lean | 8B and larger | 84.6% pass@32 on miniF2F at 8B | Extracted goals may be unprovable; LLM filter discards some valid statements | Full |
| [HunyuanProver, 2412.20735](https://arxiv.org/abs/2412.20735) | Last state of an unfinished trajectory becomes a new statement | Lean | Name not checked | miniF2F-test 68.4 vs 65.9% | No ablation seen | Full |
| [LeanNavigator, 2503.04772](https://arxiv.org/abs/2503.04772) | States with a path to "proof finished" become theorems (no RL) | Lean, Mathlib4 | Not checked | 4.7M theorems; beats ReProver (margin not checked) | None read | Full |
| [Aygün et al., 2112.10664](https://arxiv.org/abs/2112.10664) | Reached clauses as goals | TPTP | Not an LLM | ≥ E on 16 of 20 domains | Not an LLM | Full, earlier |
| [Ota et al., 2606.28747](https://arxiv.org/abs/2606.28747) | Reached theorems as goals, GCSL | Hilbert system | Small policy, not an LLM | 21K theorems | Not an LLM | Full, earlier |
| **G3. Prompt rewritten to match what the response satisfied** | | | | | | |
| [HiR, 2512.23457](https://arxiv.org/abs/2512.23457) | Drop unmet constraints | Instruction following | Llama-3.2-3B, Qwen2.5-7B, Qwen3-4B | MulDimIF 35.8 → 84.9 | Selected replay not always better than random | Full and Summarized, earlier |
| [BPS, 2610.04328](https://arxiv.org/abs/2610.04328) | Same response rejected under original prompt, chosen under synthesized achieved prompt | Instruction following, tool use (DPO) | Qwen3-4B-Instruct | Achieved-side ranking 6.8 → 62.3% | Shuffled prompts weaken IFBench; mechanical constraint reversal drops IFBench below Base; teacher cost | Full |
| [CRAB, 2410.24175](https://arxiv.org/abs/2410.24175) | Back-translate constraints the response already meets, plus a reverse-training loss | Complex instructions | Llama3-70B back-translator | Improves multiple backbones (numbers not checked) | None read. Note the reverse loss runs for 70% of training | Full |
| [MAPL, 2505.12845](https://arxiv.org/abs/2505.12845) | Varied prompts for a fixed response, with preference relations | Multi-instruction | Not checked | Abstract gives no numbers | None read | Abstract |
| [AlchemistCoder, 2405.19265](https://arxiv.org/abs/2405.19265) | LLM writes a prompt describing the response's traits, "hindsight relabeling" | Code | 6.7B, 7B | Leads same-size models (authors' claim) | Direct mixing of sources is worse; depends on GPT-4 for 5% of data | Full |
| [GCSL-bey, 2605.16345](https://arxiv.org/abs/2605.16345) | Sample is a positive for every threshold it exceeds | Toxicity, code, recommendation | Qwen3-4B | Code pass 0.723 → 0.777 | Gains reverse when goals go too far beyond training range | Summarized, earlier |
| **G4. LLM writes a natural-language goal for an agent trajectory** | | | | | | |
| [HSL, 2607.04235](https://arxiv.org/abs/2607.04235) | All achieved goals, prefix to first achievement | ALFWorld, PlanCraft, WebShop | Llama-3.2-1B | ALFWorld unseen 78.36 → 97.76 | Goal skew ("examine" under 5%); small gains on narrow goals | Full and Summarized, earlier |
| [AgentHER, 2603.21357](https://arxiv.org/abs/2603.21357) | New user prompt plus independent judge | WebArena, ToolBench | Qwen2.5, Llama-3.1, GPT-4o | About +7 to +12 points | Train and eval share 812 environments; acceptance falls with iteration | Summarized, earlier |
| [AgentBrew, 2609.05837](https://arxiv.org/abs/2609.05837) | Retrospective task inference plus PMI per-action credit, offline | GitHub, Notion, PostgreSQL via MCP | Qwen3-32B, transfer to 14B | +8.7 Acc, +9.7 Score; Notion inferred 14.2/70.1 vs original 7.1/65.6 | Three apps only; inference may degrade on long or chaotic trajectories; PMI is a proxy | Full |
| [SOLO, 2609.34321](https://arxiv.org/abs/2609.34321) | Proposer and verifier relabel a failed prefix with its completed subtask; top-K self-distillation | GUI streams at test time | Qwen3-VL-8B, UI-TARS-7B | VisualWebArena 14.8 → 20.9; without relabeling 17.0 | Judge precision 0.35 to 0.76; attack surface; streams recur by construction | Full |
| [OS-Genesis, ACL 2025](https://doi.org/10.18653/v1/2025.acl-long.277) | "Reverse task synthesis" per its title (mechanism not read) | GUI | VLM (not checked) | Not read | Not read | Abstract, partial |
| [LLaMA-Rider, 2310.08922](https://arxiv.org/abs/2310.08922) | Sub-task relabeling of partial successes, then SFT | Minecraft | Not checked | Improved performance (numbers not read) | None read | Full |
| [SAC-GLAM, 2410.12481](https://arxiv.org/abs/2410.12481) | HER "future" on language goals | Playground-Text | Flan-T5-base | More sample efficient than PPO | Positive-dominated buffers | Summarized, earlier |
| [HIR, 2302.05206](https://arxiv.org/abs/2302.05206) | Relabel then supervise | BigBench | FLAN-T5-large | +41.2%, +29.2% on two tasks | None noted earlier | Full, earlier |
| **G5. Reached environment state becomes a task, with fresh rollouts** | | | | | | |
| [State2State, 2608.04934](https://arxiv.org/abs/2608.04934) | Reached observation as target; exact match; 3 replays for reproducibility; GRPO | ALFWorld, ScienceWorld | Qwen3-4B, 8B | Improves most settings and downstream RL (table not parsed) | 4B on ScienceWorld degrades from sparse exact state-reaching | Full |
| [EVOKE, 2609.38334](https://arxiv.org/abs/2609.38334) | Same state, same candidate actions, ranked under alternative goals | ALFWorld, WebShop, search QA | Qwen2.5-3B, 7B, Qwen3-1.7B | Best average on every benchmark and backbone (authors) | Not extracted | Full |
| **G6. Robot, VLA and vision-language** | | | | | | |
| [LfH, 2607.09042](https://arxiv.org/abs/2607.09042) | VLM names what a failed anchor did; group rescored | Robot VLAs | π0.5, GR00T, OpenVLA-OFT | About 5× sample efficiency | Permuted instructions took one task from 94% to 0%; needs failure diversity | Full and Summarized, earlier |
| [CounterAlign, 2608.21740](https://arxiv.org/abs/2608.21740) | Experts paired with mismatched instructions as negatives | VLA offline RL | Not read | Not read | Not read | Abstract |
| [IPR, 2312.16204](https://arxiv.org/abs/2312.16204) | Relabel prompts of unmatched image-text pairs from classifier feedback | Text-to-image | SDv2, SDXL (not an LLM) | Up to +15.22% on VISOR | None read | Full |
| **G7. LLM is only the relabeler, and the policy is not an LLM** | | | | | | |
| [Phi-Nav, 2607.01754](https://arxiv.org/abs/2607.01754) | VLM speaker writes a path-level instruction | R2R-CE, RxR-CE | CMA, ETPNav | SR +1.98 and +5.37 on R2R-CE, +1.04 on RxR-CE | Instructions imperfect; smaller gains on long trajectories | Full |
| [Open-Ended Relabeling, 2506.20061](https://arxiv.org/abs/2506.20061) | LLM names subtasks done in failures | Craftax | RL policy | Better efficiency (numbers not read) | Inherits LLM bias; small buffer forgets rare tasks | Full |
| [SPRINT, 2306.11886](https://arxiv.org/abs/2306.11886) | LLAMA-13B merges consecutive instructions; cross-trajectory chaining | Household, robot kitchen | Offline RL policy | Faster downstream learning | Split points left open | Full |
| [Augmenting Autotelic Agents, 2305.12487](https://arxiv.org/abs/2305.12487) | LM re-describes trajectories as achieved goals | Not checked | RL policy | Not read | Not read | Full |
| [Better Goals, Better Policies](https://doi.org/10.65109/enpn5664) | LLM rules pick informative HER goals | Offline GCRL | Non-LLM | No numbers in abstract | HER's uniform future states are often uninformative | Abstract |
| [ETHER, 2307.15494](https://arxiv.org/abs/2307.15494), [HIGhER, 1910.09451](https://arxiv.org/abs/1910.09451), [ACTRCE, 1902.04546](https://arxiv.org/abs/1902.04546) | HER on language goals (ETHER learns relabeler and predicate) | Instruction following | Pre-LLM agents | Not read | ETHER: HER assumes a relabeling function and predicate, which break down for language | Abstract |
| **G8. Output-to-prompt inversion of human or corpus data (no failure involved)** | | | | | | |
| [Self-Alignment, 2308.06259](https://arxiv.org/abs/2308.06259) | Instruction backtranslation with self-curation | General | Not read | Not read | Not read | Abstract |
| [Back-and-Forth, 2408.04614](https://arxiv.org/abs/2408.04614), [Kun, 2401.06477](https://arxiv.org/abs/2401.06477), [LongForm, 2304.08460](https://arxiv.org/abs/2304.08460), [MURI](https://doi.org/10.1162/tacl.a.18) | Reverse instructions; MURI spans 200 languages, 2M pairs | General, multilingual | Various | Not read | Not read | Abstract |
| [InverseCoder, 2407.05700](https://arxiv.org/abs/2407.05700) | Code to instruction, with self-evaluation | Code | WizardCoder variants | Pass@1: NL→code 62.4 and 70.2; code→NL→GPT-4 code 74.3 and 79.0 | May be worse on models weak at code-to-NL | Full |
| [Question Generation from SQL, 1808.06304](https://arxiv.org/abs/1808.06304) | SQL to question for parser training | WikiSQL | Pre-LLM | State of the art with 30% of supervised data | Not read | Abstract |
| [Magicoder, 2312.02120](https://arxiv.org/abs/2312.02120) | Generate instructions from open-source code seeds | Code | Up to 7B | Not read | Not read | Abstract |
| **G9. Math inversion** (details in the math section) | | | | | | |
| [ReverseMath, 2605.27709](https://arxiv.org/abs/2605.27709) | Mask a number; rewrite so it becomes the answer, with the old answer as a condition | GSM8K RL augmentation | Qwen2.5-3B, Llama, Mistral | Best in 14 of 24 cells | Generations can be ambiguous or leak the value; needs a verifier | Full |
| [RevThink, 2411.19865](https://arxiv.org/abs/2411.19865) | Teacher writes backward question and reasoning; student multitask | StrategyQA, GSM8K, ANLI | Not checked | No-verification drop: 70.97 → 68.63, 60.88 → 59.75, 48.58 → 47.63 | Verification needed | Full |
| [Inverse Reasoning Models, 2610.18878](https://arxiv.org/abs/2610.18878) | Inverse model generates CoT given the answer, with a forward-consistency filter | **Countdown**, GSM8K | Qwen3-0.6B | Hard-prompt pass@1 0.08 → 0.19 on Countdown | An inverse model that repeats the answer would inflate its metric | Full |

**The other prompt-swap mechanism.** [Recontextualization, 2512.19027](https://arxiv.org/abs/2512.19027) generates under a misbehavior-discouraging prompt and trains under a permissive one. Its goal is reducing specification gaming, not goal reaching. Same-prompt training increases gaming, and it fails when training prompts are irrelevant or discourage the exploit [Full]. It shows that a prompt mismatch between generation and training changes what is learned, which is the same lever relabeling pulls.

**Requested program-synthesis checks.**
- A title and abstract filter over the query results surfaced only CodeIt and SOAR as program-synthesis hindsight on LLMs.
- [REPL, 1906.04604](https://arxiv.org/abs/1906.04604) trains a policy and value function with an interpreter, and [DreamCoder, 2006.08381](https://arxiv.org/abs/2006.08381) uses wake-sleep. Goal relabeling is absent from the abstract portions I read, so neither is confirmed either way [Abstract].
- No paper titled "Hindsight for program synthesis" surfaced.
- [ExeDec, 2307.13883](https://arxiv.org/abs/2307.13883) uses execution subgoals for compositional generalization, not relabeling [Abstract].

**Requested SQL, code and tool checks.**
- SQL: I found no achieved-result relabeling. [SERL-SQL, 2608.00485](https://arxiv.org/abs/2608.00485) is selective hindsight distillation with execution feedback under a fixed goal [Full, scan], and SQL-to-question work is G8.
- Tests as goals: still none found. [LeTI, 2305.10314](https://arxiv.org/abs/2305.10314) uses execution feedback text and a reward token under the same instruction [Abstract].
- Tools: AgentBrew, AgentHER and BPS cover this.

### Inferences
- The categories differ mainly in **who proves the goal was reached**. G1 and G2 use exact checkers, G3 mixes rule checks and teachers, and G4, G6 and G7 use LLM judges. This extends the earlier notes' main claim and fits the pattern that papers with exact checkers report few judge problems, though no paper compares them directly.
- **Rollout reuse is a separate axis from goal source, and it is the axis that matters for your GRPO setup.**
  - Reuse a rollout under a new goal: CodeIt, SOAR, HSL, AgentHER, LfH, and BPS on the reverse side.
  - Use a reached state only to define a new task and sample fresh rollouts: State2State and, as written, TBRM's Algorithm 1.
  - The fresh-rollout form stays on-policy and has a working GRPO recipe in State2State. It gives up the sample reuse that motivates HER.
- CodeIt and SOAR are Countdown's closest structural peers: an executed result defines a valid new instance, and the checker is exact. Neither uses GRPO.

### Gaps
- For several rows I did not extract model names or numbers, marked "not checked" or "not read". They are leads for a second pass.
- EVOKE's source of alternative goals was not extracted.

## The fixed-goal "hindsight" family: how does it differ from goal relabeling?

### Takeaway
This family is far larger than the 12 papers in the earlier notes, with about 35 here in F1 to F4 and about 20 more failure-and-reflection papers in F5, and it **never changes the goal**. Hindsight there means using information unavailable at decision time (the outcome, future turns, gold answer, execution feedback) to decide how much each token or step should learn. A failed rollout stays failed. It solves credit assignment, while goal relabeling mainly addresses the problem of having no successes.

### Cited Findings
All are [Abstract] unless tagged otherwise.

**F1. Hindsight credit assignment (ratio or divergence between hindsight and causal views)**
- [HCAPO, 2603.08754](https://arxiv.org/abs/2603.08754): the LLM acts as a post-hoc critic for step-level Q; authors report a 7.7% success gain on WebShop or ALFWorld (benchmark cut off in what I read).
- [Where Hindsight Credit Can Reside, 2604.11056](https://arxiv.org/abs/2604.11056): token entropy upper-bounds possible hindsight credit, low-entropy updates saturate quickly; proposes a sign-preserving "HAPO".
- [GraphHCA, 2609.35084](https://arxiv.org/abs/2609.35084), [TreeHCA, 2610.12828](https://arxiv.org/abs/2610.12828), [TriGRPO, 2611.02706](https://arxiv.org/abs/2611.02706), [TrajEvolve, 2610.28060](https://arxiv.org/abs/2610.28060) (NeurIPS 2026 per arXiv comment).
- [HP-RLVR, 2610.20497](https://arxiv.org/abs/2610.20497): one rollout per prompt, with Jensen-Shannon divergence between causal and hindsight views as token weight; no reference solution or critic.
- [RICOL, 2602.17497](https://arxiv.org/abs/2602.17497) (NeurIPS 2025 per arXiv comment): uses pretrained LLM knowledge for retrospective credit.
- [Hindsight Policy Optimization, 2607.16257](https://arxiv.org/abs/2607.16257) (ICML 2026 poster per a search result): compares policy and success-weighted occupancy in embedding space with a Wasserstein term [Full, passages].
- [CriticSearch](https://doi.org/10.18653/v1/2026.findings-acl.596), [Entropy-guided credit, 2609.33781](https://arxiv.org/abs/2609.33781) [Snippet or partial].

**F2. Self-distillation from a teacher given privileged hindsight context**
- [SDPO, 2601.20802](https://arxiv.org/abs/2601.20802) and [RLTF, 2602.02482](https://arxiv.org/abs/2602.02482): feedback-conditioned self-teacher, with SDPO claiming the same discovery probability with 3× fewer attempts at test time.
- [SERL, 2605.19447](https://arxiv.org/abs/2605.19447), [HINT-SD, 2605.17873](https://arxiv.org/abs/2605.17873) (up to 13.60 points over a per-turn baseline, EMNLP Findings 2026), [H²SD, 2607.18955](https://arxiv.org/abs/2607.18955), [TurnSight, 2608.04007](https://arxiv.org/abs/2608.04007), [GHD, 2608.06065](https://arxiv.org/abs/2608.06065) (next screenshot as privileged context), [TRIAL, 2608.07371](https://arxiv.org/abs/2608.07371), [HindSearch, 2608.01597](https://arxiv.org/abs/2608.01597), [AHEAD, 2608.24114](https://arxiv.org/abs/2608.24114), [UniOPSD, 2609.34810](https://arxiv.org/abs/2609.34810), [SELF, 2610.11384](https://arxiv.org/abs/2610.11384), [SCOPE, 2610.38391](https://arxiv.org/abs/2610.38391), [HinD, 2511.11132](https://arxiv.org/abs/2511.11132), [Bidirectional Context SD, 2608.09555](https://doi.org/10.48550/arxiv.2608.09555) [Snippet], [HSAD, 2610.13000](https://arxiv.org/abs/2610.13000) (trains an advisor; executor frozen).
- [HERO, 2606.11559](https://arxiv.org/abs/2606.11559) [Full]: naive multi-turn self-distillation degraded performance, attributed to misaligned feedback. Limits: works for errors recognizable in hindsight and may not suffice for deep math reasoning.

**F3. Hindsight-modulated reward or preference**
- [HISR, 2603.18683](https://arxiv.org/abs/2603.18683), [MISE, 2604.11611](https://arxiv.org/abs/2604.11611), [Hindsight Memory-PRM, 2608.29605](https://arxiv.org/abs/2608.29605).
- [ZipRL, 2605.28069](https://arxiv.org/abs/2605.28069) [Full, passages]: "Hindsight Response Replay" is inspired by HER, but it is a heuristic segment score fed into GRPO advantage, not goal relabeling.
- [Hindsight Preference Optimization, 2604.23988](https://arxiv.org/abs/2604.23988): an LLM judge ranks financial advisories against later-observed outcomes for DPO.
- [FLARE, 2609.23808](https://arxiv.org/abs/2609.23808): step-level generative reward model for coding agents, no relabeling in its abstract (earlier).

**F4. Hindsight as replaced actions or injected successes**
- [Hindsight Regenerations, 2411.05194](https://arxiv.org/abs/2411.05194) [Full, section headings and abstract only]: "Hindsight Action Relabeling" and forward dialogue regeneration, then RL. The goal appears fixed, though I did not read the method text.
- [HAPO, 2603.11321](https://arxiv.org/abs/2603.11321): injects verified teacher trajectories into groups, gated and annealed. Warns that persistent off-policy mass risks collapse.

**F5. Learning from failure and reflection**
- [RSHD, 2610.21018](https://arxiv.org/abs/2610.21018) [Full]: the policy writes an answer-blind note on a failure, and the note is admitted only if replays beat the group. Works on all-fail groups.
  - Qwen3-4B: MATH-500 76.9 → 84.5, MMLU-Pro 48.7 → 61.2.
  - One note in nine states the answer, and three in five fail the replay test.
  - About double the sampled tokens per step.
  - At 1.7B on MATH-500, RSHD's 70.0 trails SEED's 71.2 and OPSD's 70.3.
- [RLTLDR, 2609.37633](https://arxiv.org/abs/2609.37633): Pass@128 = 0 tasks, Qwen 3.5 9B. GRPO stays at 0 to 1%, and RLTLDR reaches 12 to 13% with no insight in context at eval.
- [CIPO, 2605.14539](https://arxiv.org/abs/2605.14539), [LEAFE, 2603.16843](https://arxiv.org/abs/2603.16843) (up to 14% on Pass@128), [P-BRIDGE](https://doi.org/10.18653/v1/2026.findings-acl.938), [D2Skill, 2603.28716](https://arxiv.org/abs/2603.28716), [Agent Error Dataset, 2609.40111](https://arxiv.org/abs/2609.40111) (50,228 error-diagnosis pairs), [AOI, 2603.03378](https://arxiv.org/abs/2603.03378), [E2CL, 2409.03256](https://arxiv.org/abs/2409.03256), [TriPosT, 2310.13522](https://arxiv.org/abs/2310.13522), [SALAM, 2305.13829](https://arxiv.org/abs/2305.13829), [CUT, 2312.14591](https://arxiv.org/abs/2312.14591), [FIGA, 2311.04072](https://arxiv.org/abs/2311.04072), [SCoRe, 2409.12917](https://arxiv.org/abs/2409.12917), [S²R, 2502.12853](https://arxiv.org/abs/2502.12853).
- [LEMMA, 2503.17439](https://arxiv.org/abs/2503.17439): error analysis, then revision trajectories [Full, table of contents only].
- Other all-fail or saturation fixes:
  - [PICO, 2610.36849](https://arxiv.org/abs/2610.36849): policy-compatible joint decoding.
  - [PSRA, 2609.33085](https://arxiv.org/abs/2609.33085): strategy allocation.
  - [Save Your Saturated Data, 2609.33126](https://arxiv.org/abs/2609.33126): nudges negative rollouts into saturated groups, +6.4 to 9.0% on Qwen3-1.7B and 4B.

**Name collisions to watch**
- "HAPO" is both [2603.11321](https://arxiv.org/abs/2603.11321) and [2604.11056](https://arxiv.org/abs/2604.11056).
- "HPO" is both [2607.16257](https://arxiv.org/abs/2607.16257) and [2604.23988](https://arxiv.org/abs/2604.23988).
- HIR ([2302.05206](https://arxiv.org/abs/2302.05206)) and HiR ([2512.23457](https://arxiv.org/abs/2512.23457)) differ only by case.

| Property | Goal relabeling | Fixed-goal hindsight |
|---|---|---|
| Prompt or goal in the loss | Changed to what was achieved | Original; a teacher may see extra context |
| Reward of a failed rollout | Becomes success under the new goal | Stays failure |
| Signal source when all rollouts fail | New goal gives a success (group structure permitting) | Needs privileged context or a new rollout (RSHD, RLTLDR) |
| Needs r(s, g) for arbitrary g | Yes | No |
| Off-policy gap | In the goal argument | Usually none in the policy; teacher is on-policy |
| Main risk | Goal skew, triviality, judge error | Misaligned or leaked feedback |

### Inferences
- The table above is my own synthesis. The boundary is not always crisp: SOLO relabels and self-distills, BPS relabels and uses a teacher, and AgentBrew pairs relabeling with PMI credit. Combining them looks like the current direction, which is an observation from a small sample.
- RSHD and RLTLDR are the only ones here reporting progress on all-fail or near-all-fail groups without changing the goal. They are direct alternatives to HER for your zero-gradient problem, at the cost of extra rollouts.

### Gaps
- Most of F1 to F4 were read at abstract level, so a relabeling component not mentioned in an abstract would be missed here. I also did not locate OPSD, RLSD, SDAR, OPID, PCSD and GRSD, which [EVOKE](https://arxiv.org/abs/2609.38334) lists as baselines.
- I did not locate [Escaping the Echo Trap](https://doi.org/10.18653/v1/2026.acl-long.1636) beyond metadata, even though its title suggests a reflection pitfall.

## Provers and formal verification: do they relabel?

### Takeaway
**Yes, and this corrects the earlier notes and report**, which said named provers do not relabel and that real hindsight in proving is limited to non-LLM systems. Four LLM provers reuse proof states or sub-trees as goals. AlphaProof's training does not relabel in what I read, but it keeps wrong formalizations as valid goals, which has a similar effect. In what I read, direct evidence for a benefit exists only for ProD-RL, and it is limited to test sets near the training distribution.

### Cited Findings

| System | Reuse of states or lemmas as goals | Term scan: hindsight, relabel | Read |
|---|---|---|---|
| [Aristotle](https://arxiv.org/abs/2510.01346) | **Yes.** "Similar to Hindsight Experience Replay", proofs of non-root states are rendered as root states. Value head trains on proven states and nearby disproven or unproven ones. Test-time retraining on search traces | 1, 0 | Full |
| [ProD-RL](https://arxiv.org/abs/2411.01829) | **Yes.** Rewards correct sub-trees even if the root is unproved, "an instantiation of hindsight experience replay". Proposed correct lemmas were 37.7% of the replay buffer on AFP | 4, 0 | Full |
| [Goedel-Prover-V2](https://arxiv.org/abs/2508.03613) | **Yes, without the word.** `extract_goal` turns unsolved states of failed attempts into statements for the next phase, with negations included because provability is not guaranteed | 0, 0 | Full |
| [HunyuanProver](https://arxiv.org/abs/2412.20735) | **Yes, without the word.** Rules convert "the last state of an unfinished proving trajectory" into a new statement, motivated by prover diversity | 0, 0 | Full |
| [LeanNavigator](https://arxiv.org/abs/2503.04772) | Data generation only: states on a path to completion become theorems | 0, 0 | Full |
| [AlphaProof, Nature 2025](https://www.nature.com/articles/s41586-025-09833-y) | **No relabeling found.** Failed attempts are "filtered out". Wrong formalizations are kept as valid prove-or-disprove targets. About 1M problems yield about 80M statements. Test-time RL trains on generated variants | Not mentioned | Summarized, third-party reader copy of the Nature text, because nature.com redirected. Verify against Nature |
| [Seed-Prover](https://arxiv.org/abs/2507.23726), [Seed-Prover 1.5](https://arxiv.org/abs/2512.17260) | None found. Failed attempts and lemmas enter as prompt context and inference memory. 1.5 filters RL data by whether the SFT model solves it | 0, 0 for both | Full, scan |
| [Kimina-Prover](https://arxiv.org/abs/2504.11354) | None found. Uses negation to discard bad formalizations; also filters trivial ones. `have`-heavy proofs are an emergent style, not a data source | 0, 0 | Full, scan |
| [DeepSeek-Prover-V1.5](https://arxiv.org/abs/2408.08152), [V2](https://arxiv.org/abs/2504.21801), [BFS-Prover](https://arxiv.org/abs/2502.03438), [TheoremLlama](https://arxiv.org/abs/2407.03203), [Mathesis](https://arxiv.org/abs/2506.07047), [APOLLO](https://arxiv.org/abs/2505.05758) | None found by term scan | 0, 0 for all | Full, scan |
| [STP](https://arxiv.org/abs/2502.00212) | Self-play conjecturer instead, and explicitly positions itself against HER: LeanWorkbook 28.5% vs 13.2% | 1, 0 | Full |
| [GAR](https://arxiv.org/abs/2510.11769) | Statement fusion for harder problems | 0, 0 | Full, scan |

**Other prover items**
- [Learning to Plan by Looking Back, 2610.12168](https://arxiv.org/abs/2610.12168): reverse-engineers solution ideas from known solutions in Lean, with "empirical evaluation remains future work" [Abstract].
- [Repair, Retry, and the Cost of Hindsight, 2610.22698](https://arxiv.org/abs/2610.22698): frozen models, no weight updates, and showing the failed predecessor reduces success [Abstract, partial].
- [Bourbaki, 2507.02726](https://arxiv.org/abs/2507.02726): self-generated goal-conditioned MDPs solved with MCTS-like search at 7B. Its abstract portion reads as search, not training [Abstract].

**Reported pitfalls**
- [STP](https://arxiv.org/abs/2502.00212): final performance is bounded by the dataset's difficulty, "because synthetic statements are most likely easier" than the given ones.
- [ProD-RL](https://arxiv.org/abs/2411.01829): the gain over SFT without lemma proposals is significant only near the training distribution. On miniF2F it does worse and fails to propose meaningful lemmas. Vanilla RL without lemma proposals did not improve SFT.
- [Goedel-V2](https://arxiv.org/abs/2508.03613): extracted goals are not guaranteed provable. The LLM filter loses some valid statements. Output diversity falls late in training, which motivates model averaging. GRPO variants showed no significant differences, and multi-turn RL is called immature.
- [AlphaProof](https://www.nature.com/articles/s41586-025-09833-y): multi-day test-time RL, compute beyond most academic groups, and research math needing theory building.

### Inferences
- The term scan understates reuse: Goedel-V2 and HunyuanProver do this with zero uses of "hindsight". Any prover marked "none found" could use different vocabulary, so those rows are weak negatives.
- Provers get something Countdown lacks: a sub-goal is a strictly smaller problem. Countdown has an analog in remaining-number states, which the earlier report's stitching toy explored.
- The STP critique maps directly to Countdown. Reached values from a weak model may be easier than natural targets, which is measurable.

### Gaps
- No prover paper isolates HER's effect with an ablation in what I read, other than ProD-RL's lemma comparison, which is not the same as removing HER alone.
- [OProver, 2605.17283](https://arxiv.org/abs/2605.17283) and [Compiler-Guided Adaptive Proof Search, 2608.18084](https://arxiv.org/abs/2608.18084) surfaced on "failed proofs" but are unread [Snippet].

## Return, reward and outcome conditioning for LLMs

### Takeaway
This also corrects the earlier notes, which found no return-token method for LLM post-training. Several exist, and they are older than the relabeling line, including Quark (2022) and conditional training (2023). The most relevant to your setup is **RC-GRPO**, which uses reward tokens to restore within-group variance. This family relabels a *return*, not a goal, and sorts existing samples rather than creating successes.

### Cited Findings
All [Abstract] unless tagged.

| Paper | Conditioning | Task, model | Result | Pitfall or note |
|---|---|---|---|---|
| [RC-GRPO, 2602.03025](https://arxiv.org/abs/2602.03025) | Tokens like high and low reward, then GRPO | Multi-turn tool calling | Abstract portion gives no numbers | Motivated by vanishing updates when groups are all 0 or all 1 |
| [Quark, 2205.13636](https://arxiv.org/abs/2205.13636) | Samples sorted into quantiles; quantile reward token prepended; LM loss plus KL | Toxicity, sentiment, repetition | Not read | Online loop close to return-conditioned RL |
| [Conditional training, 2302.08582](https://arxiv.org/abs/2302.08582) | Tokens conditioned on preference scores during pretraining | Three tasks | Undesirable content down by up to an order of magnitude | Best trade-off of five objectives |
| [CTRL, 1909.05858](https://arxiv.org/abs/1909.05858) | Control codes from corpus structure | 1.63B | Not read | Not reward-based |
| [LeTI, 2305.10314](https://arxiv.org/abs/2305.10314) | Binary reward token with execution feedback | Code, MBPP | Beats a fine-tuned baseline; half the gradient steps vs binary feedback | Fine-tunes on its own programs without ground truth outputs |
| [RiC, 2402.10207](https://arxiv.org/abs/2402.10207) | Multi-reward in prompt, supervised | LLMs and diffusion | About 10% of GPU hours of a multi-objective RL baseline | Addresses forgetting (passage read) |
| [Reward-augmented DPO, 2410.08067](https://arxiv.org/abs/2410.08067) | Reward-conditioned preference data, then DPO | UltraFeedback; Zephyr, Mistral, Qwen2, Llama-3.1 | Boosts DPO (numbers not checked) | Names DPO's flaws: good rejected responses unlearned, poor chosen ones learned, sparse top rewards [Full] |
| [CPO, 2402.19085](https://arxiv.org/abs/2402.19085), [CLP, 2407.15762](https://arxiv.org/abs/2407.15762) | Preference scores; steerable multi-objective | Alignment; summarization | CLP Pareto-dominates on two datasets | Aim is control, not improvement |
| [GCSL-bey, 2605.16345](https://arxiv.org/abs/2605.16345) | Quantized thresholds | See census | See census | Goals too far beyond training reverse gains (earlier) |
| [Language Decision Transformers, 2302.05507](https://arxiv.org/abs/2302.05507) | Goal conditions on trajectory quality, exponential tilt | Text games | Not read | Compares quality measures as goals [Full, passages] |
| [Agentic Transformer, 2305.16554](https://arxiv.org/abs/2305.16554), [Chain of Hindsight, 2302.02676](https://arxiv.org/abs/2302.02676) | Relabel target return to the max in a sorted chain; or feedback sequences | RL benchmarks; summarization, dialogue | Not read | Note that "Chain of Hindsight" is not goal relabeling |
| [Upside-down RL for SLMs, 2502.09854](https://arxiv.org/abs/2502.09854) | UDRL plus distillation | Search and recommendation; 100M GPT-2 | Within 6% of 8B baselines | Task is prompt generation |
| [Personalized headlines](https://doi.org/10.1145/3637528.3671638) | Offline goal-conditioned policy by supervised learning, then online exploration | Headlines | Not read | KDD 2024 |

**Theory**
- [GDT, 2111.10364](https://arxiv.org/abs/2111.10364) frames HER and Decision Transformer as the same "hindsight information matching".
- [On the Convergence and Stability of UDRL, GCSL and ODT, 2502.05672](https://arxiv.org/abs/2502.05672) studies which environments let these algorithms reach optimal solutions and whether they stay stable under tiny noise [Abstract only; conclusions not read].

**Not LLM post-training.** These use LLMs inside Decision Transformers for other tasks [Snippet, except the first, Abstract]: [2411.17900](https://arxiv.org/abs/2411.17900), [2509.13934](https://arxiv.org/abs/2509.13934), [2405.05060](https://arxiv.org/abs/2405.05060), [2611.04031](https://arxiv.org/abs/2611.04031), [2308.13278](https://arxiv.org/abs/2308.13278).

### Inferences
- These methods need many quality levels to condition on. On Countdown with a binary verifier there are only two, so return conditioning has less to work with. RC-GRPO's "exploration by token" is what could still transfer. A continuous distance-to-target would add levels but changes your reward.
- Combining return tokens with GRPO shares a risk with HER noted in the earlier report (outcome conditioning need not improve the policy), and I found no test of it on arithmetic.

### Gaps
- I found no study comparing return conditioning and goal relabeling on one task, apart from what GCSL-bey's own design implies.
- [Introspective X Training, 2605.20285](https://arxiv.org/abs/2605.20285) surfaced on "reward-conditioned" but is unread [Snippet].

## Natural-language math: relabeling wrong answers, questions from wrong solutions, backward reasoning as data

### Takeaway
I still found **no paper that relabels a wrong final answer as a new goal on natural-language math**, or that generates a question from a wrong solution. Inverting *correct* problems is common, and gains are small. There is a direct conflict about training on answer-conditioned reasoning: one paper reports it harmful, by up to about 27 points, and another reports it roughly doubling hard-prompt pass@1 on Countdown.

### Cited Findings
- **Inverting correct problems into new ones**
  - [ReverseMath](https://arxiv.org/abs/2605.27709) [Full]: a mask-and-rewrite generator with a verifier, since generations may be ambiguous or leak the masked value. RL augmentation of GSM8K is "best in 14 of 24", in the format untuned / duplicated / reversed. Llama3.2-3B on GSM8K is 48.1 / 50.7 / 50.1, so duplication wins that cell. Qwen2.5-3B on MATH-500 is 45.6 / 46.2 / 48.5. I did not extract its RL algorithm.
  - [RevThink](https://arxiv.org/abs/2411.19865) [Full]: teacher-generated backward questions, with a verification step worth about 1 to 2 points.
  - [MetaMath](https://arxiv.org/abs/2309.12284): rewrites questions "from multiple perspectives", 66.4% on GSM8K and 19.4% on MATH at 7B [Abstract].
- **Backward reasoning at inference or as an evaluation, not training**
  - [FOBAR](https://arxiv.org/abs/2308.07758) masks a number and verifies candidates at inference.
  - [Fill in the Blank, 2310.01991](https://arxiv.org/abs/2310.01991) finds a significant accuracy drop on backward tasks.
  - [Reverse QA, 2410.15512](https://arxiv.org/abs/2410.15512) finds LLMs much less accurate on reverse QA for numerical answers [Abstract].
- **The conflict**
  - [Answer-Conditioned CoTs Degrade Distillation, 2607.14552](https://arxiv.org/abs/2607.14552) [Full]: same generator, problems and correctness filter. Training on chains produced under "reach this gold answer" lowers accuracy on Qwen3-8B. AIME 2024–2025 goes 71.7 blind to 44.4 leaked, a 27.2-point penalty. Chains "rationalize backward", and correctness filters cannot see it. A prompt ablation points to the rationalize-toward instruction rather than the answer's visibility. Limits: single-seed rows give sign rather than magnitude, and the code domain is not length-controlled.
  - [Inverse Reasoning Models, 2610.18878](https://arxiv.org/abs/2610.18878) [Full]: an inverse model q(C | P, A) trained by SFT on the forward model's own correct chains. Only traces where the forward model then reaches A ("forward consistency") are kept. After GRPO saturates on Qwen3-0.6B, one offline round moves hard-prompt pass@1 from 0.08 to 0.19 on Countdown and beats rejection sampling on hard-tail metrics at every mix ratio, with smaller gains on GSM8K. The authors attribute the gap to a Countdown answer being a full expression that exposes solution structure.
- **Related**
  - [R³, 2402.05808](https://arxiv.org/abs/2402.05808) slides the start state backward along correct demonstrations, a reverse curriculum rather than a relabel [Abstract].
  - [ReverseGen, 2410.16736](https://arxiv.org/abs/2410.16736) trains a proposer for failure-inducing queries [Abstract].
  - [OC-GRPO](https://arxiv.org/abs/2607.19313) remains the mirror-image method (earlier).
  - [What Outcome RL Buys, 2610.34894](https://arxiv.org/abs/2610.34894) reports RL rarely solves what its base could not: reach adds at most 2.1 points [Abstract]. That is a general caution for claims of new capability.

### Inferences
- The conflict may be only apparent, and this is my reading, not a tested explanation. The two differ in three ways: instructed rationalization vs a model trained to imitate the forward policy's own chains; correctness filtering vs forward consistency; and math answers vs Countdown expressions. Note that IRM's Countdown result conditions on the full expression, so it is a different object from HER on a reached *value*.
- For your rig this matters more than for most: `Qwen3-0.6B` on Countdown appears in your repo's recent commit history, so IRM's setting is close to yours. It is also a post-GRPO step you could compare against HER directly.
- Why wrong-answer relabeling stays absent is unclear. The earlier explanation, that a wrong number defines no natural question, still fits, and ReverseMath shows what a verifier-backed version needs. BPS's near-miss rule (constraint pass ratio of at least 0.5) is the nearest analog for "mostly right" outputs.

### Gaps
- IRM's seed count and the exact definition of its hard set were not checked.
- The "wrong solution to question" queries ran on OpenAlex only, with a title filter, so a paper using other wording could be missed.

## What goes wrong: reported pitfalls and stated open problems

### Takeaway
The reported failures fall into eight groups. Trivial goals and judge error are reported most often, while mode collapse and skew have the least direct evidence and one conflicting data point. Very few papers measure the goal distribution directly.

### Cited Findings

| Pitfall | Evidence |
|---|---|
| **Trivial or easier goals** | [STP](https://arxiv.org/abs/2502.00212): synthetic statements likely easier. [Aristotle](https://arxiv.org/abs/2510.01346) filters by nontriviality. [Kimina](https://arxiv.org/abs/2504.11354) drops trivial formalizations. [State2State](https://arxiv.org/abs/2608.04934) filters uninformative observations. [Better Goals](https://doi.org/10.65109/enpn5664): many HER goals are uninformative |
| **Mode collapse, diversity** | [TBRM](https://arxiv.org/abs/2610.21060): late collapse blamed on relabeled goals (earlier). [Goedel-V2](https://arxiv.org/abs/2508.03613): diversity falls late. **Opposite:** [SOAR](https://arxiv.org/abs/2507.14172) preserves diversity on unsolved tasks, "likely due to hindsight relabeling", yet says it is still insufficient. [HunyuanProver](https://arxiv.org/abs/2412.20735) uses state conversion *to raise* diversity |
| **Judge noise** | [SOLO](https://arxiv.org/abs/2609.34321): precision 0.35 to 0.76 did not order success, though the lowest-precision run on VisualWebArena (0.35) lost the most. [RevThink](https://arxiv.org/abs/2411.19865): removing verification costs 1 to 2 points. [Goedel-V2](https://arxiv.org/abs/2508.03613): LLM filter drops valid statements. [AgentHER](https://arxiv.org/abs/2603.21357), [HSL](https://arxiv.org/abs/2607.04235) (earlier) |
| **Skew** | [HSL](https://arxiv.org/abs/2607.04235): "examine" under 5% (earlier). [SAC-GLAM](https://arxiv.org/abs/2410.12481): positive-dominated (earlier). [BPS](https://arxiv.org/abs/2610.04328): format and structure mismatches are 54.3% of reverse anchors, which the authors call descriptive |
| **Give-up-early, rationalizing, leakage** | [Answer-Conditioned CoTs](https://arxiv.org/abs/2607.14552): up to about 27 points. [RSHD](https://arxiv.org/abs/2610.21018): one note in nine states the answer. [IRM](https://arxiv.org/abs/2610.18878): repeating the answer inflates its metric. [ReverseMath](https://arxiv.org/abs/2605.27709): rewrites may leak the value |
| **Overfitting, distribution shift** | [ProD-RL](https://arxiv.org/abs/2411.01829): no gain away from training distribution. [GCSL-bey](https://arxiv.org/abs/2605.16345) (earlier). [Open-Ended Relabeling](https://arxiv.org/abs/2506.20061): small buffer forgets rare tasks |
| **Mismatch between relabel and trajectory** | [LfH](https://arxiv.org/abs/2607.09042): permuted instructions, 94% to 0% (earlier report). [BPS](https://arxiv.org/abs/2610.04328): shuffled prompts weaken IFBench. [Phi-Nav](https://arxiv.org/abs/2607.01754): harder on long paths, weaker RxR-CE gains. [AgentBrew](https://arxiv.org/abs/2609.05837): training on original instead of inferred instructions halves Notion Acc, 7.1 vs 14.2 |
| **Cost and attack surface** | [SOAR](https://arxiv.org/abs/2507.14172): 6,000 attempts per task per iteration. [RSHD](https://arxiv.org/abs/2610.21018): about double the tokens. [BPS](https://arxiv.org/abs/2610.04328): about 2,500 teacher calls for 282 reverse pairs among 1,725. [SOLO](https://arxiv.org/abs/2609.34321): page content that sways the judge trains the adapter, unstudied |

**Stated open problems (this pass; earlier notes hold the rest)**
- [SOAR](https://arxiv.org/abs/2507.14172): whether diminishing gains are intrinsic or methodological, and how to raise diversity further.
- [ProD-RL](https://arxiv.org/abs/2411.01829): lemma proposal away from the training distribution.
- [AgentBrew](https://arxiv.org/abs/2609.05837): real user logs, and whether PMI captures causal effects in entangled action sequences.
- [State2State](https://arxiv.org/abs/2608.04934): scaling to larger models; visual, web, software-engineering and device environments.
- [SOLO](https://arxiv.org/abs/2609.34321): how often real deployments repeat tasks, and adversarial pages.
- [Phi-Nav](https://arxiv.org/abs/2607.01754): reference-free alignment scoring and longer horizons.
- [Open-Ended Relabeling](https://arxiv.org/abs/2506.20061): buffer management, instruction filtering, human verification.
- [HERO](https://arxiv.org/abs/2606.11559): reflection on deep math errors the model cannot diagnose.
- [Goedel-V2](https://arxiv.org/abs/2508.03613): effectiveness and efficiency of multi-turn RL.
- [AlphaProof](https://www.nature.com/articles/s41586-025-09833-y): cheaper test-time RL, and research math.
- [Hindsight Hierarchies](https://arxiv.org/abs/2610.12168): any empirical test at all.
- [2610.21060](https://arxiv.org/abs/2610.21060): curriculum scheduling between relabeled and real data (earlier).

### Inferences
Reasoning from the sources, for GRPO and PPO on Countdown:
1. **Measure the conflict directly.** TBRM reports collapse, while SOAR and HunyuanProver report relabeling helps diversity. All are exact-check settings, and neither side measured this with controlled arms in what I read. A step-matched Countdown run logging output diversity and P@1 and P@16 together would add evidence where it is thinnest.
2. **Keep answer visibility in mind.** Conditioning on a reached value is less extreme than on a full expression, but your repo's "give-up-early" note and the answer-conditioning results target the same risk. Log how early the target or answer appears in reasoning, the symptom [2607.14552](https://arxiv.org/abs/2607.14552) measures.
3. **Compare target difficulty.** STP's critique is directly testable by comparing P@1 on natural vs relabeled targets. Provers' nontriviality filters are the published fix, and I found no arithmetic version.
4. **State2State is a working GRPO template for the fresh-rollout form.** It uses dynamic sampling to discard zero-variance groups, which your `HER_GOALS` design could be compared against.
5. **Baselines beyond plain GRPO.** RC-GRPO, RSHD and IRM each address sparse-signal groups differently and are closer competitors for this project than DPO-based relabelers.

### Gaps
- No pitfall here has a controlled multi-seed measurement on arithmetic.
- Pitfalls for [Abstract] and [Snippet] rows were not collected, so the counts behind "reported most often" are approximate.

## How complete is this census? Query families and coverage limits

### Takeaway
Coverage is good for the citation map and for titles containing "hindsight" or "relabel", and weak for work using other vocabulary. I should not call this exhaustive: my search budget and API access ended before all planned queries ran, and no proceedings site was browsed.

### Cited Findings
| Source | Attempted | Completed | Notes |
|---|---|---|---|
| Semantic Scholar citations | 13 papers | 13 | Worked with backoff |
| OpenAlex citations | 10 papers | 10 | Far smaller counts than S2 |
| OpenAlex keyword search | 69 queries | 57 | Last 12 returned HTTP 429. Results reviewed through a title filter (1,784 records), so an on-topic paper with a neutral title could be missed |
| arXiv API | 16 queries | 14 | "hindsight relabeling" and "instruction backtranslation" failed with 429. 184 records. A first 46-query run was killed and saved nothing. A second run read another researcher's query file by mistake, because the scratchpad was shared, and was discarded |
| Semantic Scholar keyword search | 50 queries | 1 | Persistent 429 |
| WebSearch | 7 | 4 | Three refused after the session's shared search budget ran out |
| Google Scholar, ACL Anthology, OpenReview, proceedings, GitHub | 0 | 0 | Not tried |

**Query families covered, on at least one source:**
- Hindsight and HER with LLM terms; goal or instruction or constraint relabeling; goal-conditioned LLM training.
- Hindsight GRPO; failed trajectories; reflection and failure-to-demonstration; hindsight credit and distillation.
- Instruction backtranslation and reverse instructions; code with tests as goals.
- Program synthesis with HER, REPL and DreamCoder terms; ARC relabeling; SQL.
- Tools and agent trajectories; robot and vision-language hindsight.
- Return or reward conditioning, Decision Transformer, upside-down RL, Quark, conditional pretraining.
- Prover hindsight, failed proofs, `have` lemmas, autoformalization.
- Backward reasoning, wrong-answer and inverse math.

**Not completed (the 429s):** OpenAlex queries on SOAR-style self-improvement, test-target generation, prompt relabeling in diffusion, recontextualization, answer-conditioned CoT, inverse reasoning, InverseCoder, code inversion, autoformalization self-play, proof repair and `have` decomposition. Several were aimed at papers I already had, but the last three prover and repair queries could have found new work.

**Other limits**
- The 46-query arXiv plan was reduced to 16 queries after throttling. The planned variants on `"reverse" instruction generation`, `round-trip code`, `"failed" demonstrations relabel`, `"control tokens"` and `"lemma" "failed" proof` never ran on arXiv.
- The arXiv API's relevance sort and 40-result cap limit broad queries such as "hindsight LLM".
- Google Scholar was requested as a citation source but not used. Before the budget notice I prioritized the APIs, and after it I stopped all search as instructed.
- One AlphaProof read used a third-party reader copy, as noted in its row.
- Tags for [Full, scan] rows reflect term matching only.

**Corrections to earlier notes from this pass**

| Earlier statement | Now |
|---|---|
| Named provers do not relabel; real hindsight in proving is non-LLM only (report); Aristotle and Seed-Prover checked by abstract | Aristotle, ProD-RL, Goedel-V2 and HunyuanProver all reuse states as goals. Seed-Prover and 1.5 show none on scan |
| Goedel-V2 relabeling "not confirmed either way" | Confirmed: `extract_goal` on failed attempts |
| No return-to-go token method for LLM post-training | Quark, conditional training, LeTI, RiC, reward-augmented DPO, RC-GRPO, LDT |
| OpenAlex citing count of 1 for PNLC, S2 unavailable | S2 gives 11 entries |
| Fixed-goal family of about 12 | About 35 in F1 to F4, about 20 more in F5 |
| ReGenesis and SelfGoal | Not re-read; status unchanged |

### Inferences
- The new finds came mostly from citation walking and from OpenAlex's broader matching. New work with no "hindsight" or "relabel" in its text, such as Goedel-V2, is what a keyword census misses, so more such papers probably exist, especially among provers and data-synthesis methods.

### Gaps
- A follow-up should run the unfinished queries, Google Scholar, and ACL and OpenReview browsing, once the search budget is restored.
