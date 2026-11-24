# State abstraction, step granularity, subgoals and hierarchy for LLM RL: a census

Notes as of 2026-11-05. Most 2026 items are preprints with 3 seeds or fewer and no independent replication. Treat their numbers as provisional.

**Read-depth tags**
- **[Full]**: I downloaded the arXiv full text and read the abstract, target sections and result tables directly. Not every line, and figure-only values are unreadable.
- **[Summarized]**: read through a fetch-and-extract model or a secondary summary. "[Summarized: prior note]" means I rely on `why_not_scaled.md` and did not re-read the paper this session.
- **[Abstract]**: abstract, or abstract plus a few matched sentences from the text. No tables read.
- **[Snippet]**: search-tool excerpt only.

Everything under "Inferences" is mine, not the literature's.

## What counts as a state and an action, and the full census

### Takeaway
The field uses at least seven state definitions, and the choice decides what merges. The largest finding for your argument is a working abstraction line you may not have been tracking: agentic RL defines state as the environment's observation string, merges it across rollouts within a prompt group, and runs Bellman iteration on the resulting graph. It posts large gains on ALFWorld and WebShop. I found no method that pools abstract-state value across prompts during RL training, which is the case your Countdown multiset would test.

### Cited Findings

**State and action definitions in use**

| State definition | Action | Merges? | Examples |
|---|---|---|---|
| Full token prefix | Token | Never | [Q♯](https://arxiv.org/html/2502.20548) assumes deterministic prefix MDP; [Offline Learning and Forgetting](https://arxiv.org/html/2504.11364) uses a token MDP on Countdown |
| Prefix at a step boundary | Sentence or step | Only if text repeats | [OREO step-level](https://arxiv.org/html/2412.16145); [DVO](https://arxiv.org/html/2502.13723) with `\n\n` delimiters; [ERSR](https://arxiv.org/html/2609.32674) treats semantic steps as macro-actions |
| Prefix at arbitrary cut points | Segment | No, but trees share prefixes | [SPO](https://arxiv.org/html/2505.23564v2) allows arbitrary partitions without semantic coherence; [TreePO](https://arxiv.org/html/2508.17445v1) uses fixed-length segments |
| Conversation up to a turn | Whole response | Rarely | [Turn-PPO](https://arxiv.org/html/2512.17008) defines the state as all prior turns plus the current query and the action as the response; [ArCHer](https://arxiv.org/html/2402.19446) uses an utterance-level high-level MDP |
| Environment observation string | Tool or environment action | Yes, within a prompt group | [GiGPO](https://arxiv.org/html/2505.10978v3), [GraphGPO](https://arxiv.org/html/2605.26684), [G2PO](https://arxiv.org/html/2606.22995), [GRAFT](https://arxiv.org/html/2609.28963) |
| Verified symbolic state | Tactic | Yes, by the checker | [AlphaProof](https://hn.jakechampion.name/reader/https://www.nature.com/articles/s41586-025-09833-y), [Aristotle](https://arxiv.org/html/2510.01346v1), [Reap](https://arxiv.org/html/2611.02678) |
| Model-written text state | Rewrite at a reset | Not by design; text replaces history | [Markovian Thinker](https://arxiv.org/html/2510.06557v3), [ThinkReset](https://arxiv.org/html/2607.28642) |

A semantic or policy-based merge sits across these: [FETCH](https://arxiv.org/html/2502.11183v2) uses embedding clusters, [GUT](https://arxiv.org/html/2609.05284) uses NLI entailment, and [T-STAR](https://arxiv.org/html/2604.07165v2) uses KL between next-action distributions plus matching state-modifying history.

The most compact statement of the two state concepts: [GRAFT](https://arxiv.org/html/2609.28963) writes the state as both the environment state and the response prefix, then canonicalizes through φ by exact hash when states are environment strings, or by embedding cosine above τ when they come from raw LLM contexts.

**Census.** "—" means not recorded in what I read. "Result" gives the headline number and baseline. Cross-paper baselines are flagged where the paper admits them.

*A. Step granularity and credit grain*

| Paper | Idea category | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [ArCHer 2402.19446](https://arxiv.org/html/2402.19446) | Utterance-level TD critic, token-level actor | Twenty Questions and 3 other dialogue tasks | — | Over 100k samples for PPO vs under 1k for ArCHer to pass return −17, "at least 100x". Token-level ILQL over 10 days vs filtered BC under 1 day | MC critic ablation fails to learn reliably with replay; naive IQL critic biases the PG. 3 seeds | [Full] |
| [OREO 2412.16145](https://arxiv.org/html/2412.16145) | Token vs step vs response soft Bellman | GSM8K, MATH, ALFWorld | 7B | Response-level worse than token; step comparable to token, slightly better on GSM8K. Beam B=7 gives +11.4% GSM8K, +17.9% MATH (relative) | Variant numbers are in a table I read only through its prose | [Full] |
| [TDRM 2509.15110](https://arxiv.org/html/2509.15110) | n-step TD on a process reward model | MATH-500, GSM8K | DS-R1-Distill-Qwen-7B, Llama3.1-8B | Best-of-1024: ORM 54.8, PRM 56.2, TDRM 58.4. n=1 best at 1024 (58.4), n=2 best at 128 (55.4) | Verifier selection, not policy learning; λ and γ interact non-linearly | [Full] |
| [AgentPRM 2511.08325](https://arxiv.org/html/2511.08325v1) | Step critic with TD and GAE | WebShop, TextCraft and others | Qwen2.5-3B | Over 8× compute efficiency vs baselines. WebShop 8×8 76.0 vs ORM 57.0 per [survey](https://arxiv.org/html/2604.09459v1) | Learned PRM rewards are exploitable, per [LVRL](https://arxiv.org/html/2610.15840v1) | [Abstract] |
| [Q♯ 2502.20548](https://arxiv.org/html/2502.20548) | Token-level soft Q, MC-trained | GSM8K, MATH | 1B value, 70B policy | MATH pass@1 60.6 to 63.1, per prior note | Assumes deterministic transitions; saturates after about 2 iterations | [Summarized: prior note] |
| [DVO 2502.13723](https://arxiv.org/html/2502.13723) | Step-level value regression from MCTS | GSM8K, MATH, AGIE, commonsense | 7B, 8B, 70B | GSM8K 85.2 vs KTO 83.0 (7B), 80.6 vs Step-DPO 76.6 (8B), 90.7 vs 87.7 (70B) | Too few MCTS iterations cause a noticeable drop; offline iterative method | [Full] |
| [SPO 2505.23564](https://arxiv.org/html/2505.23564v2) | Segment MC advantage | GSM8K, MATH-500, AIME24 | R1-Distill-Qwen-1.5B, RhoMath 1.1B | MATH-500 at 2K context .736 vs GRPO .62; 4K .828 vs .752; 32K .848 vs .84 | The gain mostly vanishes at 32K | [Full] |
| [Turn-PPO 2512.17008](https://arxiv.org/html/2512.17008) | Turn-level MDP vs token MDP | WebShop, Sokoban | Qwen2.5-3B, 7B; Qwen3-1.7B | WebShop .75 vs token-PPO .73 vs GRPO .72. Sokoban 3.74 vs 2.90 (7B), GRPO crash | State misalignment in the token MDP; GRPO crashes in several settings | [Full] |
| [VETTA 2610.08402](https://arxiv.org/html/2610.08402) | Turn and token heads on one critic | ALFWorld, WebShop, Sokoban, ScienceWorld | Qwen2.5 family | WebShop: token-actor token-critic 44.8; turn-actor turn-critic 68.0; centered combination 72.8; uncentered combination 55.0 | Naive addition is worse than either alone | [Full] |
| [MA-RLHF 2410.02743](https://arxiv.org/html/2410.02743v2) | Macro-actions in PPO | TL;DR, HH-RLHF, WebGPT | 2B to 27B | 1.7× to 2× faster learning than token-level | Termination rule is decisive | [Abstract] |
| [GACA 2609.12424](https://arxiv.org/html/2609.12424v1) | State-dependent blend of step and episode credit | ALFWorld, WebShop | Qwen2.5-1.5B, 7B | ALFWorld 1.5B 96.88, +10.2 over GiGPO. Criticality alone moves 93.05 to 96.88 | GRPO and GiGPO numbers quoted from another paper | [Full] |
| [SORL 2511.20718](https://arxiv.org/html/2511.20718) | Turn-level importance sampling | Multi-turn search | — | Reports stabler off-policy training | Token policy vs turn structure is named a source of collapse | [Abstract] |
| [CAPO 2604.18401](https://arxiv.org/html/2604.18401) | Critic value at action boundary | Agents | — | Not read | Token updates vs action-level state change | [Abstract] |
| [SeeUPO 2602.06554](https://arxiv.org/html/2602.06554) | Reverse-order turn updates | Agents | — | Proves GRAE+PPU breaks monotonic improvement in most cases | Critic-free and convergent cannot coexist in mainstream multi-turn backbones | [Abstract] |
| [SP3O 2608.02951](https://arxiv.org/html/2608.02951) | Segment preferences | General PbRL | — | Not read | — | [Abstract] |
| [SLCA-GRPO 2609.29050](https://arxiv.org/html/2609.29050) | Segment-locked credit in tool calls | Tool agents | — | Not read | Summary gradient noise leaks into tool tokens | [Abstract] |
| [CARL 2605.27788](https://arxiv.org/html/2605.27788) | Segment credit at tool boundaries | HotpotQA, 2WikiMQA | 7B | F1 51.9 vs GRPO 47.0, per [survey](https://arxiv.org/html/2604.09459v1) | — | [Abstract] |
| [CA survey 2604.09459](https://arxiv.org/html/2604.09459v1) | Taxonomy of 47 methods | — | — | Mean gain over GRPO: agentic +8.5 (n=5), reasoning +6.0 (n=8) | Evidence "limited"; dominated by GiGPO; different base models | [Full] |

*B. State merging and canonicalization*

| Paper | Idea category | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [GiGPO 2505.10978](https://arxiv.org/html/2505.10978v3) | Exact observation anchor groups, MC within group | ALFWorld, WebShop, search QA | Qwen2.5 1.5B to 7B | ALFWorld 86.7 vs GRPO 72.8; WebShop 65.0 vs 56.8 (1.5B, as tabulated in GRAFT). Group size 1 under 35% of states throughout training | Exact matching degrades to GRPO when states rarely repeat | [Full] |
| [GEPO 2510.26270](https://arxiv.org/html/2510.26270v1) | Sentence-BERT nodes, centrality | ALFWorld, WebShop, Workbench | 1.5B, 7B | ALFWorld 89.1. Rollouts 2 to 16: 80.4 to 89.4, cost ×2.01; 20 rollouts 88.6 | Large graphs accumulate noisy edges (hypothesis) | [Full] |
| [GraphGPO 2605.26684](https://arxiv.org/html/2605.26684) | Merged graph, distance to goal | ALFWorld, WebShop, Sokoban | Qwen2.5 | ALFWorld 92.71 vs GiGPO 90.88 in its own ablation table (1.5B). Noisy WebShop: raw match 74.22 to 77.85, embedding (95% sim) 77.42 to 78.26 | Random text makes raw-match graphs sparse | [Full] |
| [G2PO 2606.22995](https://arxiv.org/html/2606.22995) | Node value plus edge-centric advantage | ALFWorld, WebShop, AppWorld | 1.5B, 7B, 14B | ALFWorld 95.0 (1.5B), 96.9 (7B); AppWorld 27.6 vs GRPO 24.8. Noisy + similarity 95.3 vs clean + exact 95.0 | Correlation with action importance modest: r .253 edge, .049 node, .030 episode | [Full] |
| [GRAFT 2609.28963](https://arxiv.org/html/2609.28963) | Bellman iteration plus Graph GAE | ALFWorld, WebShop, search QA | 1.5B, 7B | ALFWorld 97.4, WebShop success 82.3 (1.5B). Average node group size 4 to 5 | Baselines copied from other papers. Without node normalization, 96.10 falls to 71.33 | [Full] |
| [T-STAR 2604.07165](https://arxiv.org/html/2604.07165v2) | KL + history compatibility merge at each depth; Bellman backup; grafting | ALFWorld, WebShop, search QA | Qwen2.5-3B, others | ALFWorld: GRPO 78.8 to 81.7; GiGPO 87.6 to 90.1. Ablations −11.6 grafting, −7.3 Q-tree, −2.6 surgical loss | O(M²TK) forward passes with K=16; MC KL noisy at high entropy | [Full] |
| [MCGPO 2610.13755](https://arxiv.org/html/2610.13755) | Match on state summary plus rubric progress | ALFWorld, WebShop | Qwen2.5, Qwen3 | Over GraphGPO: +0.47 to +1.46 (Qwen2.5), +3.96 and +5.16 (Qwen3). Full key beats state-only by 3.96 to 9.90 | Stricter keys reduce evidence. Needs task-rule rubrics | [Full] |
| [HGPO 2602.22817](https://arxiv.org/html/2602.22817) | Hierarchical groups by history | Long-horizon agents | — | Reports trajectory and step advantages both biased vs "Oracle" steps | Oracle-only steps are too few to train on | [Abstract] |
| [FETCH 2502.11183](https://arxiv.org/html/2502.11183v2) | Sibling merge via SimCSE clusters | GSM8K, MATH | — | BFS GSM8K 2.47 to 0.88k tokens | Needs a fine-tuned embedder. Search, not training | [Full] |
| [EquivPruner 2505.16312](https://arxiv.org/html/2505.16312v1) | Trained math-equivalence classifier | MATH, GSM8K | Qwen2.5-Math-7B, others | Tokens to 69.5% (MATH) and 51.9% (GSM8K); accuracy 83.40 to 84.00, 96.44 to 96.59 | Standard embedding similarity misjudges math equivalence | [Full] |
| [SSDP 2511.08595](https://arxiv.org/html/2511.08595v2) | Online sibling clusters | GSM8K, MATH500 | — | 85% to 90% fewer nodes, up to 2.3× speedup | Sibling-level only | [Abstract] |
| [GUT 2609.05284](https://arxiv.org/html/2609.05284) | NLI-merged DAG for uncertainty | 5 datasets | 4 LLMs | Beats 45 UQ methods (authors' claim) | Merging is non-differentiable; LLM judging is costly and stochastic | [Abstract] |
| [ToE 2608.09044](https://arxiv.org/html/2608.09044) | Canonical multiset nodes with outcome-calibrated experience | Game of 24, FinEvolveBench | — | 85.3% vs ToT 64.9%, calls 11.0 vs 51.7 | Generic memories underperform plain ToT (58.4 to 61.6). Inference-time, not RL training | [Full] |
| [Novelty ToT 2605.06040](https://arxiv.org/html/2605.06040) | Atom-based novelty pruning | Planning | — | Most states pruned as duplicates | Adds prompts per state | [Abstract] |
| [AlphaProof](https://hn.jakechampion.name/reader/https://www.nature.com/articles/s41586-025-09833-y) | Lean tactic state; merges equal-state tactics | IMO, Lean | — | About 80M statements, about 1M steps | Failed attempts are filtered from updates. No merging ablation in text seen | [Summarized] |
| [Aristotle 2510.01346](https://arxiv.org/html/2510.01346v1) | Hypergraph MCGS over state equivalence | IMO 2025 | — | 5 of 6 problems | `aesop` breaks action equivalence through global state | [Full] |
| [Reap 2611.02678](https://arxiv.org/html/2611.02678) | Lean-native MCTS, on-path and sibling dedup | miniF2F | 1.7B | 79.9% at pass@32 | No global transposition in the text I read | [Full] |
| [DS-Prover V1.5 2408.08152](https://arxiv.org/html/2408.08152) | Truncate and resume as state-action abstraction | miniF2F | — | RMaxTS 62.7 vs RL alone 60.2 ([summary](https://ar5iv.labs.arxiv.org/html/2408.08152)) | Node stores a set of equivalent tactic codes | [Full] |
| [Seed-Prover 2507.23726](https://www.alphaxiv.org/abs/2507.23726v2) | Lemma pool | IMO 2025, PutnamBench, miniF2F | — | 331/657 Putnam; 99.6% miniF2F | No pool ablation; pool does not persist across problems | [Summarized] |
| [RoT 2509.21743](https://arxiv.org/html/2509.21743) | Thought graph templates | AIME, AMC | — | Output tokens down up to 40%, cost 59% | Search and inference only | [Abstract] |
| [LAG 2505.14398](https://arxiv.org/html/2505.14398v1) | KV-cache reuse of past traces | Musique, 2WikiMultiHop, GPQA, MMLU-Pro | — | Not extracted | — | [Abstract] |
| [Graph-Memoized Reasoning 2511.15715](https://arxiv.org/pdf/2511.15715) | Reasoning subgraph memoization | Conceptual | — | Protocol only, no experiment | No evidence yet | [Snippet] |
| [Graph of Thoughts](https://ojs.aaai.org/index.php/AAAI/article/view/29720), [taxonomy 2401.14295](https://arxiv.org/pdf/2401.14295) | DAG prompting schemes | Puzzles | — | Not extracted | One survey did not implement aggregation | [Snippet] |
| [Topology of Reasoning 2506.05744](https://arxiv.org/html/2506.05744v1) | Descriptive graph analysis | GSM8K, MATH500, AIME24 | R1-Distill-Qwen-32B, others | About 5 recurrent cycles per sample | Cycle share rises with difficulty | [Abstract] |
| [Mapping the Minds 2505.13890](https://arxiv.org/html/2505.13890) | Clusters CoT into steps and a graph | Several | Several | Convergence and branching correlate with accuracy | Descriptive | [Abstract] |
| [rStar2-Agent 2508.20722](https://arxiv.org/html/2508.20722v1) | Python interpreter as environment | AIME24, AIME25 | 14B | Pass@1 80.6, 69.8 | Environment noise; persistence of state not documented in what I saw | [Snippet] |
| [L0 2506.23667](https://arxiv.org/pdf/2506.23667v1) | Notebook agent as POMDP | Agents | — | Kernel output is the observation | Environment state can be huge, per snippet | [Snippet] |

*C. Stitching, recombination, prefix reuse, resets, resampling*

| Paper | Idea category | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [PPFG 2610.00047](https://arxiv.org/html/2610.00047) | Verbatim graft of a pruned chain's prefix into a sibling | MATH500 and 5 others | Qwen2.5-7B, R1-Distill-7B, Llama3.1-8B | Null: Pass@k within one seed SE of independent; hindsight oracle at most +0.13 pp; parity to N=256 | Only 14% of 322 fires hit a struggling chain with room to act | [Full] |
| [SNDT 2602.22871](https://arxiv.org/html/2602.22871) | PRM-scored step stitching across diffusion traces, then a solver | GSM8K, Math500, Countdown, code | 8B diffusion | Average 72.38 vs LLaDA 48.51 | No compatibility check; solver must reconcile contradictions | [Full] |
| [RSE 2601.21684](https://arxiv.org/html/2601.21684v1) | Shared experience bank across rollouts | HMMT, IMO-Bench, HLE | — | Beats baselines at comparable cost (authors' claim) | Test-time; self-assessed | [Abstract] |
| [SE-Agent 2508.02085](https://arxiv.org/pdf/2508.02085) | Trajectory crossover and revision | SWE-bench Verified | 5 LLMs | Up to 55% relative; 80.0 vs 66.6 baseline on Claude-4-Sonnet | Crossover not isolated in what I read; no weight updates | [Abstract] |
| [TrajEvolve 2610.28060](https://arxiv.org/html/2610.28060) | Refine low-quality steps, hindsight necessity labels | ALFWorld, WebShop, ScienceWorld | Qwen2.5 1.5B, 7B | ALFWorld 92.2 vs GiGPO 86.7 vs GRPO 78.1 (1.5B) | Edits, rather than recombines | [Full] |
| [SPLICE 2610.13996](https://arxiv.org/html/2610.13996) | Truncate failed trace, splice tutor hint | AIME, olympiad proofs | — | Beats unedited distillation; 1,362 of 2,130 accepted traces are hinted | Hinted traces have higher base-model NLL (.38 vs .25 nats) | [Full] |
| [Thought Branches 2510.27484](https://arxiv.org/html/2510.27484) | Off-policy vs on-policy insertion | Safety scenarios | — | Off-policy edits cluster near zero effect; on-policy resampling up to 100% reduction | Same-model sentences from other contexts also weak | [Full] |
| [TD-Grokking 2606.09883](https://arxiv.org/html/2606.09883v1) | RL only on subproblems of zero-reward problems | Math, medical | — | Sub-only recovers 77 of 507 roots (15.2%); medical average 43.57 to 46.78 | Gains "modest but consistent" | [Full] |
| [PrefixRL 2601.18795](https://arxiv.org/html/2601.18795) | Condition on correct off-policy prefixes, mask gradients | Hard math | Llama-3.1-8B, Qwen3-4B | 2× faster, 3× final reward vs SFT+RL; AIME'25 pass@1 +12% | Needs realizable correct traces | [Full] |
| [BREAD 2506.17211](https://arxiv.org/html/2506.17211) | Binary search for expert anchor when rollouts fail | Math | Qwen-2.5-3B | About 20% of correct-trace tokens, about 75% FLOP savings, over 15% vs GRPO | Expert traces requested for 36.7% of NuminaMath samples | [Full] |
| [LPPO 2507.06573](https://arxiv.org/html/2507.06573v1) | Prefix-guided sampling | Math | — | Not read | — | [Snippet] |
| [PPPO 2512.15274](https://arxiv.org/html/2512.15274) | Update only prefix tokens | AIME, GPQA and others | R1-Distill family, Qwen3-1.7B | Up to 18.02% on 26.17% of tokens; best in 14 of 15 settings | Comparison to DAPO; no independent test | [Full] |
| [RRPO, SRPO 2605.25507](https://arxiv.org/html/2605.25507) | Reset to random or self-located state, mask prefix | Math, science, CSQA, code | OLMo-3-7B, Qwen2.5-14B | Qwen 14B: MAT 39.3 vs GRPO 29.4; PHYS 45.5±11.8 vs 26.9±6.8. Code 2× to 3× faster | RRPO unstable (CSQA 56.9±25.7 on OLMo). Localization is the bottleneck | [Full] |
| [VinePPO 2410.01679](https://arxiv.org/html/2410.01679) | MC value by K=9 resampling at steps | Math | RhoMath 1.1B, DeepSeekMath 7B | 9× and 2.8× fewer steps; 3.0× and 1.51× less time | Rollout cost (about 4.3× FLOPs per GenAC, prior note) | [Full] |
| [TreePO 2508.17445](https://arxiv.org/html/2508.17445v1) | Tree sampling with subtree subgroups | Math | — | 22% to 43% GPU-hour savings | — | [Abstract] |
| [TreeRL 2506.11902](https://arxiv.org/html/2506.11902v1) | Entropy-guided on-policy tree | Math | Qwen-2.5-14B | About 3% PassRate over multi-chain | — | [Abstract] |
| [TEMPO 2509.18314](https://arxiv.org/html/2509.18314v2) | Prefix tree, TD only at branches | MATH, MedQA | Qwen3-1.7B, 4B | Beats PPO and GRPO (authors' claim) | Reduces to GRPO at non-branching tokens | [Abstract] |
| [ProbePO 2610.24515](https://arxiv.org/html/2610.24515) | Budgeted probe rollouts redistribute credit | Math | 1.5B to 7B | Best in 16 of 18 settings | Keeps each trajectory's mean advantage | [Abstract] |
| [ERSR 2609.32674](https://arxiv.org/html/2609.32674) | MC@128 on steps as macro-actions | DAPO-17K | Qwen3-1.7B, 4B teacher | 30,000 steps analyzed. Mean step advantage +.032 on success, −.021 on failure | — | [Full] |
| [Thought Anchors 2506.19143](https://arxiv.org/html/2506.19143) | 100 resamples per sentence | MATH | R1-Distill-Qwen-14B | 40 traces, mean 144.2 sentences; plan and backtrack sentences most important | Costly; 95% CI at worst ±10% | [Full] |
| [Intelligent Go-Explore 2405.15143](https://arxiv.org/html/2405.15143) | Foundation-model agent archives and returns to states | Games | — | Not extracted | Search, not LLM post-training | [Abstract] |

*D. Subgoals, plans, decomposition, hierarchy*

| Paper | Idea category | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [HiPER 2602.16165](https://arxiv.org/html/2602.16165v1) | Options formulation, plan and execute, two value heads | ALFWorld, WebShop | Qwen2.5 1.5B, 7B | ALFWorld 97.4, WebShop 83.3 (7B); 2.8× sample efficiency to 80% | Some baselines quoted from GiGPO | [Full] |
| [STAC 2610.05473](https://arxiv.org/html/2610.05473) | Stabilizes HiPER's boundary policy | ALFWorld, WebShop | Qwen3-0.6B, others | ALFWorld best checkpoint 52.1 vs HiPER 28.6 (non-instruction backbone) | HiPER replans early on .553 and .597 of turns | [Full] |
| [HiMAC 2603.00977](https://arxiv.org/html/2603.00977v2) | Blueprint plus goal-conditioned execution, alternating | ALFWorld, WebShop, Sokoban | — | Not extracted | Bi-level non-stationarity | [Abstract] |
| [MiRA 2603.19685](https://arxiv.org/html/2603.19685) | Milestones plus potential critic | WebArena-Lite | Llama-3.1-SFT, Gemma-3-SFT | 31% to 43%; baseline saturates near 35%, as does no-critic ablation | Subgoal model is proprietary at inference | [Full] |
| [ReMA 2503.09501](https://arxiv.org/html/2503.09501v3) | Meta-thinker and reasoner as two RL agents | Math, judge | 1B, 8B | Beats single-agent RL (authors' claim) | 1B collapses to EMPTY; repetition; token ratio biases long turns | [Full] |
| [PTA-GRPO 2510.01833](https://arxiv.org/html/2510.01833) | Plan first, plan reward by resampled accuracy | Math | Qwen2.5-7B | Average 58.46 vs GRPO 54.81; no plan reward 54.56; no SFT 46.33 | Depends on SFT cold start | [Full] |
| [RLAD 2510.02263](https://arxiv.org/html/2510.02263) | Abstraction generator and solver trained jointly | AIME 2025, DeepScaleR Hard, AMC | Qwen3-1.7B | AIME25 w/o abs 38.04; avg 42.45; best 48.33 vs DAPO 37.92, 34.90, 39.79 | Most configurations of raw abstractions give no gain; solver and length matter | [Full] |
| [Cog-Rethinker 2510.15979](https://arxiv.org/html/2510.15979) | Decompose zero-accuracy problems, buffer | Math | Qwen2.5-1.5B, Llama3.2-1B | Not fully extracted | Needs SFT to the buffer | [Abstract] |
| [A²D 2602.00759](https://arxiv.org/html/2602.00759) | RL-trained decomposer | Math | Qwen2.5-7B, Llama3.2-3B | Average 26.5 vs GRPO 23.4 (7B) | OMATH-H falls 2.9 to 1.8 | [Full] |
| [VERIFY-RL 2602.07559](https://arxiv.org/html/2602.07559) | Symbolically verified decomposition | Symbolic differentiation | — | Hardest problems 32% to 68%; 40% overall | Narrow domain | [Abstract] |
| [SCRL 2605.22074](https://arxiv.org/html/2605.22074) | External LLM builds verifiable subproblems | Math | Qwen3-4B-Base | Not extracted | Needs reference solution | [Abstract] |
| [DaSLaM](https://aclanthology.org/2023.emnlp-main.225.pdf), [LM² 2404.02255](https://arxiv.org/html/2404.02255v1) | Decomposer rewarded through a solver | Math | — | Not extracted | Solver is a black box | [Snippet] |
| [DS-Prover V2 2504.21801](https://arxiv.org/html/2504.21801) | Sketch with `sorry` subgoals, GRPO | miniF2F, PutnamBench | 7B prover for cold start | 88.9% miniF2F; 49/658 Putnam (a secondary source says 47) | Consistency reward fights deviation from plan | [Abstract] |
| [Hilbert 2509.22819](https://arxiv.org/html/2509.22819) | Recursive subgoals (I saw no RL training) | miniF2F, PutnamBench | Prover plus reasoner LLMs | 99.2%; 462/660 (70.0%) vs Seed-Prover 50.4% | Treats theorems independently, per DreamProver | [Abstract] |
| [DreamProver 2604.26311](https://arxiv.org/html/2604.26311v1) | Persistent lemma library | Lean; benchmark set not recorded | — | +61% success, proof length −50% | Library capped under 100 lemmas | [Abstract] |
| [Don't Eliminate Cut 2602.10512](https://arxiv.org/html/2602.10512v1) | Theory: cut-free vs hierarchical learner | — | — | Exponential separation under a latent-DAG model | Modeling assumption | [Abstract] |
| [VMOC 2507.16473](https://arxiv.org/html/2507.16473v2) | Latent options as "implicit CoT" | Mostly control | — | Proposal for LLMs | Not an LLM training result | [Snippet] |
| [STO-RL 2601.08107](https://arxiv.org/html/2601.08107), [shaping 2608.18008](https://arxiv.org/html/2608.18008) | LLM planner, low-level RL | Offline RL, hybrid agents | — | Not extracted | Prior subgoals may be inconsistent with progress; shaping proved policy-invariant under wrong scores | [Snippet] |
| [CodeSkill 2609.33243](https://arxiv.org/html/2609.33243) | Teacher-distilled skills, latent conditioning | Code agents | — | Faster reward convergence vs PPO | Teacher dependent | [Abstract] |
| [ThinkPrune 2504.01296](https://arxiv.org/html/2504.01296v1) | Iterative token-cap RL | AIME24 | R1-Distill-1.5B, QwQ-32B | Length halved with 2% drop | Length, not abstraction | [Abstract] |
| [SHAPE 2604.06636](https://arxiv.org/html/2604.06636) | Solvability potential over segments | Math | 3 base models | +3% accuracy, −30% tokens | — | [Abstract] |

*E. Long-horizon credit and where outcomes are decided* (see that section for measurements)

| Paper | Idea category | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [Temporal Predictors 2511.14773](https://arxiv.org/html/2511.14773v1) | Linear probe on early tokens | Math CoT | — | ROC-AUC .84 at t=4 | Selection artifact: hard items dominate long CoTs | [Full] |
| [Decide Early 2604.22266](https://arxiv.org/html/2604.22266) | Answer probing along prefixes | Several | Qwen3-4B | Answers change in 32% of queries; 760 further tokens after the last switch | Prediction, not causation | [Full] |
| [Lost at the Beginning 2506.22058](https://arxiv.org/html/2506.22058) | First step edit | Long-CoT LLMs | 5 families | 40% accuracy drop when the first step is wrong | Prompted manipulation | [Abstract] |
| [ASCoT 2508.05282](https://arxiv.org/html/2508.05282) | Error position study | GSM8K | — | First-step operator error −69.67% vs last-step −80.80% ([snippet](https://arxiv.org/pdf/2508.05282)) | Short horizons | [Abstract] |
| [seqBench 2509.16866](https://arxiv.org/html/2509.16866) | Tunable path length | Synthetic | — | Pass@1 decays exponentially in length; first errors shift earlier | Synthetic | [Abstract] |
| [Attention Illuminates 2510.13554](https://arxiv.org/html/2510.13554) | Preplan and anchor token credit | Countdown, math | Qwen3-4B-Base | Countdown GRPO 52.6, random credit 55.0, high entropy 57.7, coupled 63.1 | Random credit also improves Countdown | [Full] |
| [FlowTracer 2606.10646](https://arxiv.org/html/2606.10646) | Max-flow on attention DAG | Countdown, math | — | Countdown 63.2 vs same baselines | Baseline row matches the paper above | [Abstract] |
| [HICRA 2509.03646](https://arxiv.org/html/2509.03646v1) | Weight planning tokens | AIME | Qwen3-4B | 73.1 vs 68.5; 65.1 vs 60.0 per [survey](https://arxiv.org/html/2604.09459v1) | Single-pass only, per a later survey | [Abstract] |
| [OPPO 2605.21851](https://arxiv.org/html/2605.21851) | Bayesian running success probability | Math | — | Not extracted | — | [Abstract] |
| [Counterfactual Sensitivity 2607.27888](https://arxiv.org/html/2607.27888) | Tests privileged-likelihood credit | Long CoT | — | Most tokens shift the same direction under opposite conditions | Signal measures sensitivity, not outcome credit | [Abstract] |

*F. Markov state, compressed state, aliasing*

| Paper | Idea category | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [Markovian Thinker 2510.06557](https://arxiv.org/html/2510.06557v3) | Reset context each chunk, keep short carryover | AIME and others | R1-Distill 1.5B to GPT-OSS 120B | 8K chunks think to 24K, match LongCoT-RL 24K; 27 vs 7 H100-months at 94K | 14×14 crosswords decline; 2K chunks fail to terminate | [Full] |
| [ThinkReset 2607.28642](https://arxiv.org/html/2607.28642) | RL-optimized writeback of a reusable text state | AIME24, AIME25, ZebraLogic, AutoLogi | 8B | Full 81.3 vs SFT-only 77.4 (AIME24); 73.2 vs 68.5 (AIME25) | Without filtering, the model stuffs near-complete solutions into the state | [Full] |
| [CoEM 2609.36935](https://arxiv.org/html/2609.36935) | Learned commit from pending excerpts to memory | Long context | — | Not extracted | Partial observability; irreversible compression | [Abstract] |
| [RL-STaR 2410.23912](https://arxiv.org/html/2410.23912) | Theory under imposed Markov assumption | — | — | Assumes the LLM sees only the current step | Real CoT includes the full context | [Full] |
| [Practitioner's Guide 2510.01132](https://arxiv.org/html/2510.01132) | Multi-turn RL as POMDP | TextWorld | — | Dense turn rewards speed training | Algorithm-specific tuning | [Abstract] |
| [Not All Reasoning Visible 2607.22925](https://arxiv.org/html/2607.22925v1) | Filler token computation | Synthetic | 13 frontier LLMs | Up to 13 pp from filler | RL does not produce a benefit that persists at test | [Abstract] |
| [Bad Habits 2306.02419](https://arxiv.org/pdf/2306.02419) | Policy confounding, policy-relative Markov state | Control | — | Theory and examples | State may be Markov only under the current policy | [Abstract] |

### Inferences
**How your argument fares.**
- *"Exact prefixes never merge" holds where the state is text the model wrote.* Nothing I read contradicts it. TEMPO confirms the tree result in passing: at non-branching tokens the TD error is zero and only branch points carry signal ([TEMPO](https://arxiv.org/html/2509.18314v2)).
- *"Goal-conditioned value structure needs a state abstraction" gets real support, with limits.* Merged-state Bellman iteration has large reported gains, but only where the environment supplies the state string, and only within one prompt's rollout group.
- *Your within-prompt lemma predicts this.* The merged-graph papers I read mostly motivate themselves with crediting valuable steps inside failed rollouts ([GRAFT](https://arxiv.org/html/2609.28963); [T-STAR](https://arxiv.org/html/2604.07165v2)). None I read claims to create a new solution by recombination. Their value is lower-variance credit, not new solutions, which is what the lemma says within-prompt stitching can do.
- *TD ≠ MC does reappear on merged graphs.* GRAFT's Proposition 1 replaces the sampled continuation with the policy-averaged successor value, which matches your certainty-equivalence point ([GRAFT](https://arxiv.org/html/2609.28963)). This is the first LLM-RL line where the tabular TD advantage you ruled out for trees should exist.
- *A resolved gap.* The text I saw says AlphaProof's value head predicts observed returns from the replay buffer, not a bootstrapped target ([AlphaProof, via extractor](https://hn.jakechampion.name/reader/https://www.nature.com/articles/s41586-025-09833-y)). Reap trains on returns backed up through the AND-OR proof tree ([Reap](https://arxiv.org/html/2611.02678)). So the flagship success for abstract-state value uses completed outcomes, not TD. Your earlier note left this open. Confirm it in the Methods section, since the extractor read only 100k of 158k characters.
- *A correction to the earlier note.* It describes AlphaProof's tactic state as "Markov". The extractor did not find that word in the portion it read. Treat this as your reasonable reading, not a quoted claim.

### Gaps
**Coverage limits, stated plainly.**
- The arXiv API returned HTTP 429 from the start. arXiv's listing search worked for one batch of 8 queries, then mostly 429. Of 38 listing queries, 14 got a response and 24 returned 429. Many that did respond returned few hits, because that search requires all words to match.
- The session's WebSearch budget ran out before my last planned query (Go-Explore and reset). I did not work around it. After that I only read papers already identified, directly from arXiv by ID.
- ACL, EMNLP, NeurIPS, ICLR and ICML proceedings were not crawled. Conference hits came only through search results. Findings on prover internals rest on technical reports, not on code.
- 2026 papers are numerous. Sorted newest-first, the 50 hits for "step-level reward model reasoning" all fell between early September and November 2026, where the listing capped. This census therefore has real misses, especially in recent credit-assignment papers.

**Query families tried.** Token, step and turn granularity; segment policy gradient; step-level reward models; turn-level PPO; thought anchors; state abstraction; DAG and graph merging; memoization; deduplication and transposition; Monte Carlo graph search; crossover and recombination; splicing and grafting; prefix-guided rollouts and SPIN; reset methods; tree RL; subgoal, kSubS, HRL, options and macro-actions; decomposition RL; rPrune, DeComposition and META-Thinker by name; lemma reuse and provers; programmatic state and REPL; aliasing, bisimulation and Markov; hindsight bias; Countdown state; cross-prompt value pooling; diversity collapse and prefix sharing; first-error location; early commitment.

**Names you listed that I could not find as such.**
- *SPIN*: only the 2024 DPO-style Self-Play Fine-Tuning came up, unrelated to reasoning prefixes. Closest: LPPO's prefix-guided sampling and PrefixRL.
- *rPrune*: no paper by that name. [ThinkPrune](https://arxiv.org/html/2504.01296v1) is the likely referent, and it prunes length, not states.
- *DeComposition*: no paper by that name. See A²D, TD-Grokking, SCRL, VERIFY-RL, DaSLaM, LM².
- *META-Thinker*: no paper by that name. See ReMA, Cog-Rethinker, HICRA.

**Leads seen at title or excerpt level, not read.** [Step Potential Advantage 2601.03823](https://arxiv.org/abs/2601.03823), [EG-GRPO 2610.25269](https://arxiv.org/abs/2610.25269), [Hindsight-Privileged RLVR 2610.20497](https://arxiv.org/abs/2610.20497), [ArenaFlow 2609.21378](https://arxiv.org/abs/2609.21378), [Dependency-Aware Shaping 2610.01207](https://arxiv.org/abs/2610.01207), [GraphOPD 2610.08959](https://arxiv.org/abs/2610.08959), [SCOPE-RL 2607.11506](https://arxiv.org/abs/2607.11506), [ConsensusBench 2609.04648](https://arxiv.org/abs/2609.04648), [TRACE 2607.13988](https://arxiv.org/html/2607.13988), [Verifier-Anchored Credit 2608.13179](https://arxiv.org/html/2608.13179), [Attribution-based Credit 2510.08899](https://arxiv.org/pdf/2510.08899), [Objective-aware Process 2604.19234](https://arxiv.org/pdf/2604.19234), [Graph CoT Pruning 2604.05643](https://arxiv.org/html/2604.05643), [Step Entropy 2508.03346](https://arxiv.org/html/2508.03346), [Erasable RL 2606.17735](https://arxiv.org/html/2606.17735), [PENCIL summary](https://learn.aisingapore.org/2025/05/empowering-llms-to-think-deeper-by-erasing-thoughts/), [Subgoal Graph Planning 2511.20993](https://arxiv.org/pdf/2511.20993), [Abstract CoT 2604.22709](https://arxiv.org/html/2604.22709v1), [DPT 2610.29501](https://arxiv.org/html/2610.29501), [Mode-Conditioning 2512.01127](https://www.arxiv.org/pdf/2512.01127), [Output Diversity Collapse 2604.16027](https://arxiv.org/html/2604.16027v1), [Trainable Graph Memory 2511.07800](https://arxiv.org/abs/2511.07800).

## Step granularity: token-level vs step-level vs segment-level

### Takeaway
Direct within-paper comparisons favor coarser steps for critics in multi-turn agents. In single-pass math they are close to a tie when both use value targets, though that rests mainly on OREO. Trajectory-level credit is usually worst, but segment gains shrink at long context, and turn or token alone can each win depending on what the critic is supervised on.

### Cited Findings
**Within-paper comparisons with numbers**
- VETTA's composition table on WebShop is the cleanest matched grid I found. Success was token actor with token-only critic 44.8, token actor with dual critic 67.4, turn actor with turn-only critic 68.0, turn actor with dual critic 59.8, and centered combination 72.8 ([VETTA](https://arxiv.org/html/2610.08402)). Uncentered addition gave 55.0.
- Turn-PPO vs token-PPO, same recipe: WebShop .75 vs .73 (Qwen2.5-3B), .80 vs .77 (Qwen3-1.7B no-think), .55 vs .54 (think). Sokoban 2.29 vs 1.93 (3B), 3.74 vs 2.90 (7B) ([Turn-PPO](https://arxiv.org/html/2512.17008)). GRPO crashed on three of those five settings.
- OREO: response-level below token-level. Step-level is comparable to token-level and slightly ahead on GSM8K ([OREO](https://arxiv.org/html/2412.16145)).
- SPO: MATH-500 at 2K, .736 vs GRPO .62. At 4K, .828 vs .752. At 32K, .848 vs .84 vs base .838 ([SPO](https://arxiv.org/html/2505.23564v2)). The segment advantage nearly disappears once context is long.
- ArCHer: token-level ILQL took over 10 days to converge on one task, against under a day for filtered BC. At equal return, token PPO needed over 100k samples vs under 1k for hierarchy ([ArCHer](https://arxiv.org/html/2402.19446)).
- DVO: step-level MSE value targets beat Step-DPO by 3 to 4 points on GSM8K at each size ([DVO](https://arxiv.org/html/2502.13723)).
- MA-RLHF: macro-actions learned 1.7× to 2× faster than token-level in reward score ([MA-RLHF](https://arxiv.org/html/2410.02743v2)).
- GACA argues the correct grain is state-dependent. Adding a likelihood-based criticality score moves ALFWorld 1.5B from 93.05 to 96.88 in its own grid ([GACA](https://arxiv.org/html/2609.12424v1)).

**TD at coarse grain**
- TDRM's lookahead on verifier selection (Best-of-128 / Best-of-1024): n=1 54.2/58.4, n=2 55.4/56.2, n=3 54.2/56.8 ([TDRM](https://arxiv.org/html/2509.15110)). Differences between n are small and flip by budget.
- AgentPRM calls TD plus GAE far more compute-efficient than MC labels, reporting over 8× ([AgentPRM](https://arxiv.org/html/2511.08325v1)).
- ArCHer's MC-critic ablation learned faster early, then failed to improve reliably on replay data ([ArCHer](https://arxiv.org/html/2402.19446)). This is one of few direct TD-vs-MC tests, at the utterance level and off-policy.
- Q♯ is token-level and supervised, and depends on deterministic transitions ([Q♯](https://arxiv.org/html/2502.20548)).

**Across papers**
- A 47-method survey finds a mean gain over GRPO of +8.5 for agentic (n=5) vs +6.0 for reasoning (n=8), and calls this limited evidence with confounds ([survey](https://arxiv.org/html/2604.09459v1)). It also reports current credit methods were tested on 5 to 30 turns, while real agents can run 50 to 100+.

### Inferences
- The VETTA grid suggests the *critic's target grain* matters more than the actor's. Token-only supervision is the single bad cell. That fits your signal-scale arithmetic from `why_not_scaled.md`, but one benchmark and 3 seeds cannot settle it.
- SPO's shrinking gain at 32K, plus Q♯ and OREO's near-ties, suggests granularity matters most when budget is scarce. This may explain why it is not the headline in long-CoT math.
- Your predicted TD(λ) sweep is still undone. Nothing here varies λ across token and step grain on a fixed critic.

### Gaps
- OREO's Table 5 numbers and several curve-only results were not readable. I could not confirm ScalarPRM's exact target in TDRM, so I avoid calling that row an MC-vs-TD test.
- No matched comparison exists on Countdown-like single-pass puzzles at token vs step vs state grain.

## Merging or canonicalizing reasoning states: does any method show different prefixes share value?

### Takeaway
Yes for environment-given and verifier-given states; weakly for free text. Observation strings recur at high rates and support better credit. Lean states are merged by the leading provers, with no published ablation of the merge itself. For model-written text, merging saves search tokens but nobody has measured whether merged states have equal value.

### Cited Findings
**Agentic merging within a group**
- Recurrence: under 35% of step-level groups have size 1 in ALFWorld, so over 65% of states recur across trajectories ([GiGPO](https://arxiv.org/html/2505.10978v3)). Average outgoing edges per node run about 4 to 5 ([GRAFT App. D.2](https://arxiv.org/html/2609.28963)).
- ALFWorld 1.5B overall success in one table: GRPO 72.8, GiGPO 86.7, GraphGPO 92.7, GRAFT 97.4. WebShop success: 56.8, 65.0, 78.7, 82.3 ([GRAFT Table 1](https://arxiv.org/html/2609.28963), baselines copied from other papers by its own admission).
- Other runs give a less dramatic ordering. G2PO reports 95.0 ([G2PO](https://arxiv.org/html/2606.22995)). GraphGPO's ablation table has GiGPO 90.88 vs GraphGPO 92.71 ([GraphGPO](https://arxiv.org/html/2605.26684)). TrajEvolve's table has GRPO at 78.1 ([TrajEvolve](https://arxiv.org/html/2610.28060)).
- Harder task: AppWorld 14B reaches only G2PO 27.6 vs GRPO 24.8, GiGPO 25.7 ([G2PO](https://arxiv.org/html/2606.22995)). Gains are much smaller where states are less repetitive.
- Fuzzy matching seems to survive injected noise: WebShop raw-match 74.22 to 77.85 vs 95%-embedding 77.42 to 78.26 ([GraphGPO](https://arxiv.org/html/2605.26684)). ALFWorld with distractor sentences plus 0.95 SequenceMatcher was 95.3 vs 95.0 clean exact ([G2PO](https://arxiv.org/html/2606.22995)).
- Advantage quality: correlation with action importance is r=.030 episode, .049 node-centric, .253 edge-centric. Critical actions outscore non-critical in 91.0% of tasks ([G2PO](https://arxiv.org/html/2606.22995)).
- Component check: GRAFT without node normalization drops from 96.10 to 71.33 ([GRAFT Table 3](https://arxiv.org/html/2609.28963)).

**Free-text merging**
- FETCH merges siblings by embedding clusters: BFS on GSM8K falls from 2.47k to 0.88k tokens ([FETCH](https://arxiv.org/html/2502.11183v2)).
- EquivPruner trains an equivalence classifier: MCTS tokens down to 69.49% (MATH), 51.89% (GSM8K), with small accuracy gains. It reports plain embedding or Levenshtein similarity misjudges mathematical equivalence ([EquivPruner](https://arxiv.org/html/2505.16312v1)).
- SSDP: 85 to 90% fewer nodes, up to 2.3× speedup ([SSDP](https://arxiv.org/html/2511.08595v2)).
- GUT merges by bidirectional NLI entailment into a DAG for uncertainty, and notes merging is non-differentiable ([GUT](https://arxiv.org/html/2609.05284)).
- T-STAR is the one policy-based criterion: merge at the same depth if estimated next-action KL is below ε *and* the state-modifying action history matches ([T-STAR](https://arxiv.org/html/2604.07165v2)). This is behavioral equivalence, not value equivalence.
- Graph-of-Thoughts merges through an aggregation operation, and one survey said it did not implement this transformation ([summary of 2401.14295](https://arxiv.org/pdf/2401.14295)).
- MCTS reasoning systems largely remain trees ([search summary](https://queelius.github.io/latex/mcts-reasoning/main.pdf)). The classical transposition issue is that updating only the traversed path gives parents value from a subset of information ([MCGS for AlphaZero](https://arxiv.org/pdf/2012.11045)).

**Tactic states**
- AlphaProof merges tactics reaching the same Lean state, keeping the cheapest, and takes min-return over subgoals ([AlphaProof, via extractor](https://hn.jakechampion.name/reader/https://www.nature.com/articles/s41586-025-09833-y)).
- Aristotle treats states as equivalent when goal expressions, local context and variable names match, and actions as equivalent if they cause equivalent transitions, turning a hypertree into a hypergraph. It notes `aesop` as a counterexample and works around it ([Aristotle](https://arxiv.org/html/2510.01346v1)). It also avoids sequence log-probs in the prior because they penalize actions with many textual forms.
- Reap discards a candidate matching a state already on the path, and merges prior weight into an existing sibling ([Reap](https://arxiv.org/html/2611.02678)).
- DeepSeek-Prover-V1.5 stores equivalent tactic codes at one node ([V1.5](https://arxiv.org/html/2408.08152)).
- I found no ablation isolating merging in any of these.

**Canonical multisets in the reader's setting**
- ToE represents Game-of-24 states as "the canonicalized multiset of its remaining numbers". It reaches 85.3% vs ToT 64.9%, with 11.0 vs 51.7 LLM calls, and cross-task experience calibrated on outcomes ([ToE](https://arxiv.org/html/2608.09044)). Generic memory systems scored *below* no memory: mem0 58.4, MemRL 61.6, ReMe 61.1.
- It is the only canonical-multiset result I found, and it is inference-time experience retrieval, not RL training.

**Programmatic state**
- Search found no paper naming a notebook kernel a Markov state for LLM RL ([L0](https://arxiv.org/pdf/2506.23667v1), snippet, frames it as observation of a cell output). [rStar2-Agent](https://arxiv.org/html/2508.20722v1) trains with an interpreter but the snippets did not describe persistence. Treat PoT and REPL state as an unused opportunity in this literature, based on what I could reach.

**Descriptive evidence of structure**
- Distilled reasoning models show about 5 recurrent cycles per sample, rising with difficulty ([Topology](https://arxiv.org/html/2506.05744v1)).
- RLVR concentrates completions into few structural modes on seen prompts ([Structural Convergence](https://arxiv.org/html/2602.11792)).
- Clustering by activation signatures recovers reusable "approach" structure, not topics, across 40 model-source cells ([Approach Not Topic](https://arxiv.org/html/2609.27041)).
- Prefix consistency lets inference expand only the dominant cluster of short prefixes, saving up to 60% of tokens ([PoLR](https://arxiv.org/html/2601.21494)).

### Inferences
- *The merge ladder from your earlier note needs a new rung.* Below "Lean tactic state" and "Countdown multiset" comes "environment observation string", which merges easily but aliases (see the Markov section). The ladder appears to predict results: Lean has the biggest absolute successes, observation graphs have the largest published RL gains, embeddings save tokens with no RL gain measured.
- *Merging as credit, not as search economy.* Text-merging papers report token savings in search. Agentic papers report policy gains in training. I found no paper that applies the second use to the first state type, which would be the direct version of your question for single-pass reasoning.
- *GRAFT's normalization result is a warning.* If removing normalization puts the graph method below GRPO, then a large part of the gain may come from within-node relative comparison, not from Bellman values as such. This could be tested by swapping Bellman values for simple MC means on the same graph.
- *For Countdown, the ToE memory hit may be partly a lookup effect.* The Game-of-24 state space is small and reachable multisets recur. This echoes your toy's "shallow" warning. Check whether rescue comes from 2-number states before generalizing.

### Gaps
- No paper reports E[|V(s₁) − V(s₂)|] for merged pairs by resampling, on any state type. This is your experiment 2 and it remains open.
- I found no merge-ablation data for Lean provers, and no cross-prompt value pooling during RL. A targeted search returned [POISE](https://arxiv.org/html/2605.07579v1), [LVRL](https://arxiv.org/html/2610.15840v1) and [V₀](https://arxiv.org/html/2602.03584v1), none of which pool intermediate values across prompts. [KAE](https://arxiv.org/html/2604.28005) cuts value MSE 64% to 73% vs GRPO but appears to smooth across training iterations for a prompt, not across states.

## Evidence for or against stitching: recombination, prefix reuse, resets, resampling

### Takeaway
Verbatim recombination by itself has the strongest negative result in this census. What works is placing the current policy at a good state and letting it continue on-policy (prefix conditioning, resets), or recombining with an extra learned or solver step. "Stitching" as used in these papers means within-prompt credit transfer or context injection, not classic combinatorial generalization across goals.

### Cited Findings
**Against verbatim recombination**
- PPFG grafts a pruned chain's high-PRM prefix into a sibling. It finds parity with independent CoT at Pass@1 to 8, on 3 base models, 6 benchmarks, and up to N=256. A hindsight oracle picking the better arm per problem gains at most +0.13 pp ([PPFG](https://arxiv.org/html/2610.00047)).
  - Only 14% of 322 stagnation fires reached a struggling chain with room to act (6/55 in a hand-validated slice).
  - Random targeting at 2.4× the firing rate gives the same parity.
  - Injected text depresses local PRM score (−.134, 322 events), with a format part of −.074.
  - Scope: the authors call it "inert, not refuted in general", at 7 to 8B, and note prior reported gains all add a compensating ingredient: a solver pass, a training gradient, or learned distillation.
- Thought Branches: off-policy inserted sentences, including same-model sentences from other contexts, have small effects, while on-policy resampling can eliminate the target behavior for some targets ([Thought Branches](https://arxiv.org/html/2510.27484)). Domain is safety scenarios, not math.
- A later analysis of LEGO-Prover (Berlot-Attwell et al., 2025) found no clear evidence of effective lemma reuse or performance gains under controlled budgets, as reported by [DreamProver](https://arxiv.org/html/2604.26311v1). I did not read the original, and DreamProver is a competing method.

**For recombination with a compensating step**
- SNDT: PRM-scored stitching across diffusion traces with an autoregressive solver reaches 72.38 vs LLaDA 48.51 on average at 8B. Its text notes redundancy and possible contradictions from mixed paths ([SNDT](https://arxiv.org/html/2602.22871)).
- T-STAR's thought grafting has the largest ablation effect at −11.6 on ALFWorld. Its authors use the word "stitching" for Bellman credit across merged nodes ([T-STAR](https://arxiv.org/html/2604.07165v2)).
- SE-Agent: crossover plus revision on SWE-bench Verified, 80.0 vs 66.6 on one LLM ([SE-Agent](https://arxiv.org/pdf/2508.02085)). This is a search method, and I did not see crossover isolated.
- RSE distills conclusions and failure patterns into a shared bank at test time. Its authors frame it as checkpointing intermediate conclusions across rollouts ([RSE](https://arxiv.org/html/2601.21684v1)).
- RoT recombines stored thought nodes into templates, with tokens down by up to 40% ([RoT](https://arxiv.org/html/2509.21743)).
- TrajEvolve edits low-quality steps in old trajectories to expose compositions inside base-model support but rarely sampled: ALFWorld 1.5B 92.2 vs GiGPO 86.7. The module helps GRPO more than GiGPO ([TrajEvolve](https://arxiv.org/html/2610.28060)).
- SPLICE: failed traces are truncated and hints spliced by a tutor; the student outperforms unedited distillation on AIME and proofs ([SPLICE](https://arxiv.org/html/2610.13996)).

**Cross-problem composition (closest to classic stitching)**
- TD-Grokking trains on subproblems only, never on root rewards. Yet 77 of 507 zero-reward roots (15.2%) become nonzero ([TD-Grokking](https://arxiv.org/html/2606.09883v1)). This is the nearest published result to learning from subgoal rewards that recompose into a larger task, though the gain is modest.
- DreamProver's persistent lemma library reports +61% success, a persistent cross-problem abstraction ([DreamProver](https://arxiv.org/html/2604.26311v1)).
- ToE's Game-of-24 result above is cross-task, at inference time.

**Prefix conditioning**
- PrefixRL conditions on prefixes of a single correct off-policy trace per problem and masks gradients on them. It gets 2× faster training and 3× final reward vs SFT then RL, including rejection-sampling cost. Training only on prefixed problems improves unprefixed test ("back-generalization") ([PrefixRL](https://arxiv.org/html/2601.18795)).
- BREAD binary-searches for an expert prefix when rollouts fail: >15% over vanilla GRPO, 25% of steps to reach SFT+GRPO, about 75% fewer FLOPs ([BREAD](https://arxiv.org/html/2506.17211)).
- PPPO optimizes only the first tokens: 18.02% gain on 26.17% of tokens ([PPPO](https://arxiv.org/html/2512.15274)).

**Resets**
- RRPO and SRPO sample G continuations from a reset state in a failed seed, mask the prefix, and analyze this as conservative policy iteration with a credit-assignment oracle ([Resets](https://arxiv.org/html/2605.25507)).
- Qwen2.5-14B: GRPO vs SRPO is 29.4 vs 39.3 (MAT), 26.9 vs 45.5 (PHYS), 66.1 vs 80.6 (CSQA), and a near tie on oly (25.0 vs 25.5). Random resets can be unstable: CSQA 56.9±25.7 on OLMo-3-7B.
- Clean prefixes correct nearly 2× as often as erroneous ones, and localization quality is the active bottleneck. A 1×4 rollout split beat 2×4 and 1×8 at a fixed budget.
- A reset-style cousin outside post-training: [Intelligent Go-Explore](https://arxiv.org/html/2405.15143) uses a foundation model to pick archived states to return to.

**Resampling as a Monte Carlo value estimator**
- VinePPO: K=9, with explained variance of .7 to .9 yet near-chance ranking of 5 candidate steps ([VinePPO](https://arxiv.org/html/2410.01679)).
- SPO, TreePO and TEMPO cut the cost by sampling trees instead of chains. TreePO: 22 to 43% GPU-hour savings ([TreePO](https://arxiv.org/html/2508.17445v1)).
- ProbePO spends a capped budget on selected states and redistributes GRPO's advantage without changing each trajectory's mean ([ProbePO](https://arxiv.org/html/2610.24515)).
- ERSR used MC@128 on 30,000 steps ([ERSR](https://arxiv.org/html/2609.32674)). See the credit section below.
- Thought Anchors used 100 resamples per sentence ([Thought Anchors](https://arxiv.org/html/2506.19143)).

### Inferences
- *On-policy continuation is the common element of what works.* Prefix, reset, and resample methods keep the suffix on-policy, and the failures are splices the model must interpret off-policy. This matches Thought Branches. It also suggests that a Countdown stitch should *re-emit* a canonical state as model-generated text, not paste another rollout's sentences.
- *Back-generalization is suggestive for value sharing.* If training on prefixed states helps unprefixed test, then some generalization across states is happening. But it is not evidence of equal value, and the authors do not claim this.
- *SRPO's gain may be structural to your lemma.* Reset-group comparison gets a real sibling set at a state, which your tabular-IQL argument said one-path data lacks. This is effectively your experiment 5 at the policy-gradient level, and it supports the "branching needed" prediction.
- *Classic stitching remains untested.* No paper here concatenates a prefix to a suffix from another rollout at a canonical state and trains on it with an unbiased correction. Your cross-prompt toy (39.7% of unsolved prompts rescued) still has no LLM counterpart.

### Gaps
- SNDT and T-STAR do not separate how much gain comes from recombined content vs the extra pass. PPFG argues this may be most of it, but within a different regime.
- SE-Agent's crossover effect is not isolated. I could not get Countdown-specific reset or prefix results.

## Subgoals and hierarchical RL for LLMs

### Takeaway
Hierarchy has large reported gains in agent tasks and moderate gains in math. In these papers, subgoals mostly help through extra reward signal, plan-level resampling, and curriculum, not through a subgoal-conditioned value function that composes. Termination and non-stationarity are the recurring failures. No LLM analogue of kSubS (value over generated subgoal graph) with reported training gains turned up.

### Cited Findings
**Agent hierarchies**
- ArCHer: utterance-level off-policy TD critic, token-level on-policy actor trained "in silico" against it ([ArCHer](https://arxiv.org/html/2402.19446)).
- HiPER: option formulation with subgoal, switch and action. 95.3 and 71.4 at 1.5B; 97.4 and 83.3 at 7B. 2.8× sample efficiency to ~80% vs PPO and GRPO, 2.5× at 1.5B. Largest gains on Pick2 and Look ([HiPER](https://arxiv.org/html/2602.16165v1)).
- STAC audits HiPER: premature replanning stays at .553 on ALFWorld and .597 on WebShop, so over half of turns replace a one-turn subgoal, and stale persistence grows to .147 and .110. Stabilizing gives +23.5 on a non-instruction-tuned backbone, up from +8.1 on Qwen3-0.6B ([STAC](https://arxiv.org/html/2610.05473)).
- HiMAC alternates planner and executor phases to address bi-level non-stationarity ([HiMAC](https://arxiv.org/html/2603.00977v2)).
- MiRA: 31% to 43% on WebArena-Lite vs a plateau near 35% without a potential critic ([MiRA](https://arxiv.org/html/2603.19685)).
- Hybrid planners: STO-RL offline with temporally ordered subgoals ([STO-RL](https://arxiv.org/html/2601.08107)); a policy-invariance proof for LLM progress scores used as potentials ([2608.18008](https://arxiv.org/html/2608.18008)).

**Reasoning hierarchies**
- PTA-GRPO: plan reward is empirical accuracy from resampled continuations per plan. Average 58.46 vs GRPO 54.81, DAPO 55.04; ablation without plan reward 54.56 ([PTA-GRPO](https://arxiv.org/html/2510.01833)).
- RLAD at 1.7B: without abstractions 38.04 vs DAPO 37.92 on AIME 2025; with average abstraction 42.45 vs 34.90; best of four 48.33 vs 39.79 ([RLAD](https://arxiv.org/html/2510.02263)). It claims a 44% improvement over DAPO on AIME 2025. Raw abstractions usually fail: in its pre-study most configurations gave no gain, and only strong models with long abstractions were consistent.
- ReMA: 1B collapses to an EMPTY meta action, while 8B adapts; some configs produce repetition or empty turns; token-level ratios bias multi-turn training ([ReMA](https://arxiv.org/html/2503.09501v3)).
- HICRA reweights planning tokens, reporting +4.6 and +5.1 on AIME per survey ([survey](https://arxiv.org/html/2604.09459v1)). Its source paper describes a shift from procedural skill to planning during training ([2509.03646](https://arxiv.org/html/2509.03646v1)).

**Decomposition with RL**
- A²D: average 26.5 vs GRPO 23.4 at 7B, though OlymMATH-Hard falls from 2.9 to 1.8 ([A²D](https://arxiv.org/html/2602.00759)).
- VERIFY-RL: symbolic differentiation with verification by construction. Hardest problems 32% to 68%, 40% overall ([VERIFY-RL](https://arxiv.org/html/2602.07559)).
- SCRL and TD-Grokking generate subproblems in training only ([SCRL](https://arxiv.org/html/2605.22074); [TD-Grokking](https://arxiv.org/html/2606.09883v1)).
- Earlier: DaSLaM trains a small decomposer against a black-box solver ([DaSLaM](https://aclanthology.org/2023.emnlp-main.225.pdf)); LM² adds a verifier ([LM²](https://arxiv.org/html/2404.02255v1)).

**Lemmas and provers**
- DeepSeek-Prover-V2: DeepSeek-V3 decomposes into `sorry` subgoals, a 7B prover closes them, and these become cold-start data. It then adds GRPO with a consistency reward ([V2](https://arxiv.org/html/2504.21801); numbers per [search summary](https://arxiv.org/abs/2504.21801v1)).
- Hilbert: recursion until all subgoals resolve, 99.2% miniF2F and 462/660 PutnamBench ([Hilbert](https://arxiv.org/html/2509.22819)).
- Theory: exponential separation for hierarchical over flat learners under a latent proof-DAG model ([Don't Eliminate Cut](https://arxiv.org/html/2602.10512v1)).
- Seed-Prover's pool is instance-specific, per [DreamProver](https://arxiv.org/html/2604.26311v1).
- Reap reports RL favors substantial intermediate results over repeated small adjustments ([Reap](https://arxiv.org/html/2611.02678)).

**kSubS as context (pre-2022)**
- Czechowski et al. use a transformer subgoal generator, a low-level policy and a value function, and report subgoal planning mitigates value-function error on Sokoban, Rubik's and INT ([kSubS](https://arxiv.org/abs/2108.11204v1), snippet).

**Latent options**
- VMOC proposes latent options as abstract reasoning steps ([VMOC](https://arxiv.org/html/2507.16473v2)). Excerpts I read show this as a proposal, not an LLM training result.

### Inferences
- *A pattern in the gains.* Largest are multi-stage environment tasks where the subgoal is checkable by the environment. Math gains are single digits except in narrow verified domains. VERIFY-RL's size suggests verification matters more than hierarchy.
- *Mechanism check.* PTA-GRPO's plan reward is a resampled value at a plan state. PrefixRL's is a value at a prefix. So "plan" methods partly reduce to MC value at a high-leverage state. HiPER's two heads are the only explicit subgoal-level value here, and they are not goal-conditioned across subgoals in the UVFA sense.
- *For Countdown.* A subgoal is naturally "reach intermediate number n", and a subgoal-conditioned V(multiset, target) composes exactly. Nothing in the census tests this, so it is an open niche. It also connects to your earlier transitive RL proposal.

### Gaps
- No paper reports a learned V(s, subgoal) for LLM policy training with a composition test. My queries on kSubS-like LLM systems returned only kSubS itself. I also found no comparison between subgoal-conditioned value and flat MC at equal budget.

## Compressing long-horizon credit: where in the sequence is the outcome decided?

### Takeaway
Measurements conflict, and they measure different things. Prediction and prefix-edit studies say early. Error-injection studies say late fragility or a task-dependent mix. Best reading: between-problem difficulty is readable very early, whereas within-problem causal pivots are sparse and cluster at plan and backtrack sentences. Measured per-step value increments are small on average, roughly the scale your arithmetic predicted at sentence grain.

### Cited Findings
**Early**
- Linear probe on hidden states: ROC-AUC .84, accuracy .76 at four reasoning tokens, staying near .8 to 100 tokens. The authors flag a selection artifact on long CoTs ([Temporal Predictors](https://arxiv.org/html/2511.14773v1)).
- Answer probe on Qwen3-4B: predicted answers change in 32% of queries, typically early; 760 further tokens on average after the last switch ([Decide Early](https://arxiv.org/html/2604.22266)).
- Fixed first 15% of tokens from correct or incorrect rollouts: accuracy up to +20.2 or −27.5 points. "Wait" and "however" interventions recover at most 9.2%. The effect appears by 15% of tokens and is established by 35% ([PPPO](https://arxiv.org/html/2512.15274)).
- First reasoning step wrong: 40% accuracy drop ([Lost at the Beginning](https://arxiv.org/html/2506.22058)).
- Prefix consistency predicts final correctness at inference ([PoLR](https://arxiv.org/html/2601.21494)). Incorrect paths settle into wrong answers earlier ([Landscape of Thoughts](https://arxiv.org/pdf/2503.22165), snippet).

**Late or mixed**
- ASCoT reports "Late-Stage Fragility", with later errors more likely to corrupt the answer. Operator edit at first error step −69.67%, final step −80.80% on GSM8K, per [excerpt](https://arxiv.org/pdf/2508.05282) ([ASCoT](https://arxiv.org/html/2508.05282)).
- Correct and incorrect solutions follow similar representation paths early and diverge late, AUC up to .87 on late features, per prior note ([Sun et al.](https://aclanthology.org/2026.acl-long.1237.pdf)).
- Longer required paths move first errors earlier, against a fixed independent-error model ([seqBench excerpt](https://arxiv.org/pdf/2509.16866)).
- Critical errors in agent trajectories often appear mid-to-late, and not always at the first local error ([TrajDebug](https://arxiv.org/pdf/2608.06346), snippet).

**Causal importance**
- Thought Anchors: 40 traces, 144.2 sentences average, 4,208 tokens. Plan generation and uncertainty management have highest counterfactual importance and most attention via "receiver heads". Causal link distance tracks difficulty ([Thought Anchors](https://arxiv.org/html/2506.19143)). Correlation misleads here: "Therefore, the answer is no" links to a 99% no rate but has minuscule causal effect ([Thought Branches](https://arxiv.org/html/2510.27484)).

**Measured value increments**
- ERSR at MC@128 across 30,000 steps, Qwen3-1.7B: mean step advantage +.032 on successes (positive 51.6%, zero 15.9%, negative 32.6%) and −.021 on failures (30.2%, 26.8%, 43.0%). Teacher replacement steps: +.007 and +.064 ([ERSR](https://arxiv.org/html/2609.32674)).
- In a long-horizon task, G2PO's edge advantage reaches r=.253 with importance; the episode level is .030 ([G2PO](https://arxiv.org/html/2606.22995)).

**Token-credit signals on Countdown**
- Qwen3-4B-Base: GRPO 52.6, random credit 55.0, high-entropy 57.7, local-chunk 59.9, global-anchor 60.4, coupled 63.1 ([Attention Illuminates](https://arxiv.org/html/2510.13554)). FlowTracer reports 63.2 against the same row of baselines ([FlowTracer](https://arxiv.org/html/2606.10646)).
- On its math table with 1K length, random and high-entropy credit add almost nothing on average: GRPO 37.1, random 37.1, high-entropy 37.2 ([Attention Illuminates](https://arxiv.org/html/2510.13554)).

**Skepticism about credit signals**
- Privileged-likelihood shifts mostly move the same way under opposing outcome conditions and concentrate on substitutable tokens like "Wait" and "Therefore" ([Counterfactual Sensitivity](https://arxiv.org/html/2607.27888)).
- Learned process rewards let a policy gain reward on failing trajectories, per [LVRL](https://arxiv.org/html/2610.15840v1).

### Inferences
- *Reconciling early and late.* Probe AUC pools problems, so it largely reflects difficulty. RFPO's within-problem AUC of .60 at 1,024 tokens (prior note) supports this split. Prefix-edit studies are causal but select extreme prefixes. Error injection is causal but off-policy, with Thought Branches warning that off-policy edits behave differently. I would not treat any one as "where value resolves".
- *Implication for your martingale result.* V-baselines with MC gain when value resolves early *within a problem*. That still has not been measured at scale. ERSR's mean values are in range of your 0.041 rms estimate at T=150, but they are signed means, not rms, so this is suggestive only.
- *Countdown's random-credit bump.* A +2.4 gain from random credit suggests a recipe or entropy effect, and sets a floor for any credit method's claim on your benchmark. Measure against this, not just GRPO.

### Gaps
- No resampled, within-problem distribution of value increments by position at scale, for Countdown or math. ERSR Appendix A.4.2 may have more; I did not read it.

## Markov violations: is a prefix or hidden state Markov, and what does abstraction cost?

### Takeaway
A prefix is trivially Markov, but compressed states are not. The literature recognizes the problem, and several papers show performance costs from aliasing in agents, but these are ablations rather than value-gap measurements. I found no paper that names or measures hindsight bias for abstract states in LLMs.

### Cited Findings
**Direct evidence of aliasing cost**
- MCGPO: "the same state summary describes different remaining decision problems". Example: two empty-handed visits to one countertop share a key, though one follows relocating the target. Representation controls: joint state plus progress beats state-only by 3.96 to 9.90 and rubric-only by 5.15 to 9.01. Tension: stricter keys reduce evidence, with exact keys used in only 8.3% (1.5B) and 20.1% (7B) of accepted WebShop pairs ([MCGPO](https://arxiv.org/html/2610.13755)). On WebShop, preference-to-outcome agreement was only 68.74 to 73.88%.
- HGPO: steps sharing a current state may differ in memory context. Both trajectory and step advantages show notable bias against an "Oracle" subset, the trajectory one larger ([HGPO](https://arxiv.org/html/2602.22817)). Figures only.
- GiGPO warns exact matching degenerates when states rarely repeat ([GiGPO](https://arxiv.org/html/2505.10978v3)). T-STAR adds a history predicate for this reason ([T-STAR](https://arxiv.org/html/2604.07165v2)).
- EquivPruner reports learning preferences from equivalent pairs can give noisy or conflicting signals ([EquivPruner](https://arxiv.org/html/2505.16312v1)).

**Evidence on text-state sufficiency**
- Markovian Thinker: R1-Distill models sample traces that survive a context wipe plus short carryover zero-shot, recovering most of LongCoT performance. RL then matches LongCoT-RL at 24K with 8K chunks ([Markovian Thinker](https://arxiv.org/html/2510.06557v3)). Limits: 14×14 crosswords decline when live state exceeds carryover; 2K chunks fail to terminate.
- ThinkReset: removing RL on the writeback drops AIME 2024 from 81.3 to 77.4 and AIME 2025 from 73.2 to 68.5. The authors see superficial paraphrases without RL pressure, and exclude solved long traces to stop solution-stuffing ([ThinkReset](https://arxiv.org/html/2607.28642)). Continuation success is the training signal.
- RL-STaR imposes the Markov assumption and acknowledges it differs from standard CoT ([RL-STaR](https://arxiv.org/html/2410.23912)).
- Multi-turn agents are often framed as POMDPs ([Practitioner's Guide](https://arxiv.org/html/2510.01132)).

**Evidence that text omits state**
- Filler tokens improve accuracy up to 13 points across 13 frontier models, with RL shaping preferences but no persistent test benefit ([Not All Reasoning Visible](https://arxiv.org/html/2607.22925v1)). Prior note: [Dot by Dot](https://arxiv.org/abs/2404.15758).

**Classical frame**
- Li, Walsh and Littman's exact abstractions preserve optimality; Abel et al. bound approximate Q*-based abstractions at 2ε/(1−γ) loss ([Abel et al.](https://arxiv.org/pdf/1701.04113), snippet).
- Policy-relative Markov representations can look fine on-trajectory and fail off-trajectory ([Bad Habits](https://arxiv.org/pdf/2306.02419)).
- Hindsight bias is benign in deterministic settings and overoptimistic in stochastic ones ([BHER](https://scholar.hit.edu.cn/en/publications/addressing-hindsight-bias-in-multigoal-reinforcement-learning/), [USHER](https://arxiv.org/pdf/2207.01115), both snippet).
- Search on "aliased goals" returned nothing specific.

### Inferences
- *The exact-for-Q\*, inexact-for-Qπ split.* Countdown's (multiset, target) is exact for the game's Q\*: optimal value depends only on it. It is not exact for an LLM's Qπ, because the policy reads the whole prefix. Two prefixes with the same multiset differ in style, length left, confusion, or arithmetic slips. So on-policy V(φ(s)) has within-class variance, and pooled values are biased for any prefix. This is Aristotle's situation too: its state equivalence excludes history, but its policy conditions on proof history ([Aristotle](https://arxiv.org/html/2510.01346v1)).
- *Claimed vs true state.* An LLM may write a wrong remaining multiset. Parsed claimed state then differs from true state, and that is a separate aliasing channel. Lean eliminates it because the verifier produces the state; a Countdown parser can do the same by recomputing from valid moves.
- *Hindsight on abstract states.* Relabeling is safe for Q\* with exact deterministic dynamics. For Vπ, the policy is stochastic, so classic hindsight optimism should return. Abstraction adds a second channel, since a merged state has an effectively stochastic transition even in a deterministic ground MDP. This is unmeasured for LLMs, so treat it as my hypothesis. GRAFT's empirical P̂(v|u,a) makes this stochasticity explicit, which is a useful sign ([GRAFT](https://arxiv.org/html/2609.28963)).
- *A cheap direct measure.* Across pairs with equal φ, measure Var(V̂ᵐᶜ | φ) by resampling, on the same prompt and across prompts, plus the same for Q\*. The gap between them is the aliasing cost in value units. I found nobody who has done this.

### Gaps
- No paper reports aliasing as a value gap. MCGPO comes closest, through policy ablations. There is no Bellman-residual-across-merges measurement, nor any bias study of relabeling on abstract LLM states.

## Pitfalls and open problems for every family

### Takeaway
Three problems recur: evaluation practice (copied baselines, few seeds, math-only or ALFWorld-only), the gap between what merges and what is equal in value, and off-policy text behaving differently from on-policy text. Each family also has its own failure mode below.

### Cited Findings
| Family | Reported pitfall | Source |
|---|---|---|
| Copied baselines | GRAFT adopts baselines directly from GiGPO and GraphGPO; GACA and G2PO quote the same GRPO row; FlowTracer's Countdown row matches an earlier paper | [GRAFT](https://arxiv.org/html/2609.28963); [GACA](https://arxiv.org/html/2609.12424v1); [G2PO](https://arxiv.org/html/2606.22995); [FlowTracer](https://arxiv.org/html/2606.10646) |
| Saturated benchmarks | MCGPO: ALFWorld baselines above 92% leave limited headroom | [MCGPO](https://arxiv.org/html/2610.13755) |
| Task scope | Credit methods tested at 5 to 30 turns vs 50 to 100+ in real agents | [Survey](https://arxiv.org/html/2604.09459v1) |
| Exact merge | Degrades to GRPO if states rarely repeat | [GiGPO](https://arxiv.org/html/2505.10978v3) |
| Fuzzy merge | Surface similarity misses math equivalence; merged history can differ | [EquivPruner](https://arxiv.org/html/2505.16312v1); [HGPO](https://arxiv.org/html/2602.22817) |
| Graph size | Performance dips beyond 16 rollouts, hypothesized to be noisy edges | [GEPO](https://arxiv.org/html/2510.26270v1) |
| Graph normalization | Dropping normalization gives 71.33 vs 96.10 | [GRAFT](https://arxiv.org/html/2609.28963) |
| Verbatim splice | Inert at 7 to 8B; only 14% well-targeted | [PPFG](https://arxiv.org/html/2610.00047) |
| Prefix conditioning | Requires correct traces from a realizable policy; hinted traces deviate more from base-model likelihood | [PrefixRL](https://arxiv.org/html/2601.18795); [SPLICE](https://arxiv.org/html/2610.13996) |
| Resets | Self-localization is the bottleneck; RRPO high variance | [Resets](https://arxiv.org/html/2605.25507) |
| MC resampling | Costly; 100 samples per sentence still ±10% worst case | [Thought Anchors](https://arxiv.org/html/2506.19143) |
| Hierarchical policies | Over half of turns replan; stale persistence; 1B collapses to EMPTY | [STAC](https://arxiv.org/html/2610.05473); [ReMA](https://arxiv.org/html/2503.09501v3) |
| Bi-level training | Non-stationary, needs alternation | [HiMAC](https://arxiv.org/html/2603.00977v2) |
| Abstraction text | Most configs give no gain; needs strong solver | [RLAD](https://arxiv.org/html/2510.02263) |
| Memory | Generic memory underperforms no memory on Game of 24 | [ToE](https://arxiv.org/html/2608.09044) |
| Written state | Stuffing and paraphrase; capacity limits | [ThinkReset](https://arxiv.org/html/2607.28642); [Markovian Thinker](https://arxiv.org/html/2510.06557v3) |
| Learned PRM | Exploitable; distribution shift | [LVRL](https://arxiv.org/html/2610.15840v1); [GRAFT](https://arxiv.org/html/2609.28963) |
| Provers | Failed attempts not used; merge effect not isolated; expensive, 80,000 TPU days of RL | [AlphaProof, via extractor](https://hn.jakechampion.name/reader/https://www.nature.com/articles/s41586-025-09833-y) |

### Inferences
**Open problems I consider most decision-relevant, in order.**
1. **Measure value-equivalence before building.** Var(V̂ | φ) for multiset, embedding and T-STAR-style KL keys on Countdown. All merging papers skip this.
2. **Port the graph line to Countdown, within a prompt.** Parse each step, recompute the true multiset, key on (multiset, target), and run GraphGPO or GRAFT-style credit against GRPO. Include a control that replaces Bellman values with MC means, to isolate the Bellman contribution. Your prior toy's 2.45 median merge ratio predicts modest gains, so a null here is informative.
3. **Cross-prompt pooling, the actual gap.** Pool values across prompts by canonical state and use them as baselines. No published method does this during RL. Expect the benefit to concentrate at 2-number states, per your toy, and check against ToE's memory-style result.
4. **On-policy re-emission vs paste.** Compare resets to a canonical state with the model re-writing it, against verbatim stitching. PPFG and Thought Branches predict paste fails.
5. **Benchmark floor.** Report against random credit on Countdown, since it gave +2.4 in one study.
6. **Hierarchy only with termination diagnostics.** Log premature-replan and stale rates, as STAC does.

**Falsifiers for the claim that abstraction is the route.** A raw-prefix critic matching a canonical-state critic on within-prompt ranking; merged-graph credit no better than GRPO on Countdown; or Var(V̂ | multiset) close to overall Var(V̂). Any of these would weaken the argument in `why_not_scaled.md`.

### Gaps
- All of the above are my proposals. I found no published replication of any graph-credit result on a reasoning benchmark, and no independent replication of any 2026 merged-graph gain. Labs may have unpublished results I cannot observe.
