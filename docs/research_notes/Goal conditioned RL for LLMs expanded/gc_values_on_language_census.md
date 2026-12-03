# Census: goal-conditioned values, contrastive RL, successor representations and latent planning on language or reasoning (as of 2026-11-05)

Read-depth tags:
- **[Full]**: read end to end. Only PNLC qualifies, and only through the earlier pass (`gcrl_post_training.md`). I read nothing end to end in this pass.
- **[Summarized]**: page text went through a fetch summarizer, usually the first 100k characters. Check numbers against the paper before quoting them.
- **[Abstract]**: abstract retrieved from the arXiv or DataCite record. I usually read an excerpt, either the opening or the result-bearing sentences.
- **[Snippet]**: search-result text or title only. Treat these as leads.

All sections separate sourced claims from my inference.

## Is this area empty or under-searched?

### Takeaway
It was under-searched. The earlier pass found a few papers; this pass lists 189, because the area splits into three very different densities:
- **Values on hidden states, outcome probes and latent reasoning:** crowded, and growing fast in 2026.
- **Explicit goal-aware values on LLM decisions:** a small set, which grew in 2026.
- **Quasimetrics, successor measures and forward-backward on language:** I still found none. A targeted falsification pass returned zero hits, so "no application found" survives. It remains a search result, not a proof.

### Cited Findings

**Corrections to the earlier notes**
- Earlier claim: no Q(s,a,g) trained on rollouts and used as a baseline or advantage for GRPO/PPO. This is now partly wrong.
  - [LaPha](https://arxiv.org/abs/2602.09375) uses a goal-aware distance potential on hidden states as GRPO step credit.
  - [T2SPO](https://arxiv.org/abs/2610.00388) adds the change in predicted remaining distance to the GRPO advantage.
  - [PF-RL](https://arxiv.org/abs/2609.32634) adds a goal-conditioned value difference to the GRPO advantage, on a robot VLA.
  - None of the three relabels goals across problems, so a hindsight-relabeled Q on text tasks is still unfilled.
- Earlier claim: no contrastive RL objective in LLM policy training. This holds for text tasks but not in general. [PRTS](https://arxiv.org/abs/2604.27472) puts a contrastive RL loss in a VLM's pretraining, with language goals. [ConPoLe](https://arxiv.org/abs/2106.09146) applied InfoNCE to text states in 2021, with a small model rather than an LLM.
- Earlier gap: nobody had measured d^π on prefixes. This is now outdated. Monte Carlo prefix values and token-candidate values have been measured directly ([2610.17633](https://arxiv.org/abs/2610.17633), [2610.15412](https://arxiv.org/abs/2610.15412), [2609.03436](https://arxiv.org/abs/2609.03436)).

**Falsification pass (DataCite index of arXiv records; title or abstract; language terms = LLM, language model, GPT, chain-of-thought, natural language)**

| Query | Hits | Relevant hits |
|---|---|---|
| quasimetric + language terms | 0 | none |
| quasi-metric + language terms | 0 | none |
| interval quasimetric or metric residual network + language terms | 0 | none |
| successor distance + language terms | 0 | none |
| quasimetric RL or QRL + language terms | 0 | none |
| TD InfoNCE + language terms | 0 | none |
| forward-backward representation or successor measure + language terms | 0 | none |
| goal-conditioned Q or goal-conditioned critic + language terms | 0 | none |
| goal-conditioned value + language terms | 3 | PNLC, PF-RL, VITA |
| contrastive + future + goal-conditioned + language terms | 1 | Nath et al. |
| successor representation or features + language terms | 6 | SF-GEN, word-level SR, multi-agent SR, a cognitive-map paper |
| temporal distance + language terms | 16 | none on language reasoning; on inspection of titles, mostly time-related retrieval or video |
| contrastive RL + language terms | 3 | [2603.22083](https://arxiv.org/abs/2603.22083) uses contrastive inverse RL on a finite-MDP abstraction of agent reasoning; the other two are a compiler paper and a robot paper |

**Census**

Categories:
- **A**: explicit goal-aware value or potential.
- **B1**: critic-guided decoding or search.
- **B2**: value as an RL baseline or credit signal, no explicit goal.
- **C**: contrastive with temporal or outcome positives. **C′**: contrastive in name only, not temporal.
- **D**: progress, distance, remaining steps.
- **E1**: outcome probes. **E2**: early stopping. **E3**: agent failure prediction.
- **F1**: JEPA for language. **F2**: latent reasoning or planning. **F3**: world models for language agents. **F4**: latent dynamics analysis.
- **G**: quasimetric, successor, temporal distance.
- **H**: language-conditioned RL.

"n/s" means not seen in what I read, not that the paper lacks it.

| Paper | Cat. | Task | Model | Result | Reported pitfall | Read |
|---|---|---|---|---|---|---|
| [PNLC, 2505.18098](https://arxiv.org/abs/2505.18098) | A | WebShop, Avalon, Persuasion | GPT-4 plus MLP critic | 78.2 score, 47% win, $0.87; no-goal ablation returns to ReAct level | Task-specific critics; train/query goal shift | [Full] (earlier pass) |
| [Nath et al., 2407.13887](https://arxiv.org/abs/2407.13887) | A, C | Reward models on MATH, GSM8k; steering | Llama 3 | AUROC up to +0.09; Q filtering +1.2/+3.9 majority vote | 65.6% filtered on MATH, including correct ones; train and inference goals differ | [Summarized] plus limitations passage |
| [LaPha, 2602.09375](https://arxiv.org/abs/2602.09375) | A, G-adjacent | MATH-500, AIME | Qwen2.5-Math 1.5B, 7B | MATH 66.0→79.6, 88.2 with value-guided search | Value-head proxy shown qualitatively; no seed variance; invariance unproven | [Summarized] |
| [T2SPO, 2610.00388](https://arxiv.org/abs/2610.00388) | A, D | ALFWorld, WebShop | Qwen2.5 1.5B, 7B; frozen TabPFN | WebShop success +16.9, +9.7; ALFWorld +1.9, +6.0 | Normalization breaks PBRS invariance; ignores dead ends; 3 seeds | [Summarized] |
| [PF-RL, 2609.32634](https://arxiv.org/abs/2609.32634) | A, C | LIBERO, RoboTwin, real robot | OpenVLA-OFT, π0.5 | LIBERO 99.1 vs 97.1 GRPO | Offline-only 81.7 is below SFT; mostly 1 seed | [Summarized] |
| [OGPO, 2610.12914](https://arxiv.org/abs/2610.12914) | A (name only) | LIBERO, MetaWorld | π0, π0.5 | LIBERO 77.1→97.1 | Critic input excludes the goal; offline dependence | [Summarized] |
| [SIOP, 2605.04984](https://arxiv.org/abs/2605.04984) | A | 7 search-agent benchmarks | n/s | Beats verifier-free baselines | n/s | [Abstract] |
| [Bourbaki, 2507.02726](https://arxiv.org/abs/2507.02726) | A | PutnamBench | 7B ensemble | 26 problems | Goal-conditioned MDP solved by search; learned GC value not seen | [Abstract] |
| [SAC-GLAM, 2410.12481](https://arxiv.org/abs/2410.12481) | A | Playground-Text | Flan-T5 | More sample efficient than PPO | Positive-dominated buffers | [Summarized] (earlier pass) |
| [Text games HRL, 2109.09968](https://arxiv.org/abs/2109.09968) | A, H | Text games | KG-based agent | Meta-policy picks textual goals, sub-policy runs GC RL; favorable generalization | n/s | [Abstract] |
| [GVL, 2411.04549](https://arxiv.org/abs/2411.04549) | A, H | Over 300 robot tasks | VLM | Zero-shot value prediction | n/s | [Abstract] |
| [VITA, 2506.10085](https://arxiv.org/abs/2506.10085) | A, H | Meta-World | VLM | Shaping beats simulator's dense reward | n/s | [Abstract] |
| [Retrospex, 2505.11807](https://arxiv.org/abs/2505.11807) | B1 | ScienceWorld, ALFWorld, WebShop | LLM plus IQL GRU critic | ScienceWorld 48.80→55.98 per a secondary site | Number not checked against paper | [Snippet] |
| [Best-of-Q, 2601.22701](https://arxiv.org/abs/2601.22701) | B1 | WebVoyager | Qwen2.5-VL-7B, GPT-4.1 | 38.8→55.7, 82.4→88.8 | Goal conditioning not stated | [Abstract] |
| [ILQL, 2206.11871](https://arxiv.org/abs/2206.11871) | B1 | Text utility optimization | n/s | Value functions guide generation | n/s | [Abstract] |
| [CriticControl, 2212.10938](https://arxiv.org/abs/2212.10938) | B1 | Controlled generation | Frozen LM plus critic | Better zero-shot generalization | n/s | [Abstract] |
| [PPO-MCTS, 2309.15028](https://arxiv.org/abs/2309.15028) | B1 | 4 text tasks | PPO LM | Greatly improved preference | n/s | [Abstract] |
| [TS-LLM, 2309.17179](https://arxiv.org/abs/2309.17179) | B1 | Reasoning, planning, alignment | LLM value | Outperforms prior search | Prompted values fail at depth | [Abstract], [Snippet] |
| [ReST-MCTS*, 2406.03816](https://arxiv.org/abs/2406.03816) | B1 | Self-training | 3 LMs | Beats other self-training | n/s | [Abstract] |
| [Q*, 2406.14283](https://arxiv.org/abs/2406.14283) | B1 | GSM8K, MATH, MBPP | Plug-in Q model | Superior per abstract | n/s | [Abstract] |
| [Transfer Q*, 2405.20495](https://arxiv.org/abs/2405.20495) | B1 | Alignment | SFT reference | Smaller suboptimality gap | n/s | [Abstract] |
| [VerifierQ, 2410.08048](https://arxiv.org/abs/2410.08048) | B1 | Math | Verifier | Better than supervised | Large actions, overestimation | [Abstract] |
| [GRACE, 2305.14934](https://arxiv.org/abs/2305.14934) | B1 | 4 math, 2 symbolic | Flan-T5, LLaMA | Beats greedy, verifiers | n/s | [Abstract] |
| [Self-eval beam, 2305.00633](https://arxiv.org/abs/2305.00633) | B1 | GSM8K, AQuA, StrategyQA | Codex, Llama-2 | +6.34, +9.56, +5.46 | n/s | [Abstract] |
| [Evolutionary Guided Decoding, 2503.02368](https://arxiv.org/abs/2503.02368) | B1 | Summaries, dialogue | n/s | Effective, cheaper | n/s | [Abstract] |
| [URS, 2502.11155](https://arxiv.org/abs/2502.11155) | B1 | GSM8K, MATH, OOD sets | Value distributions | Robust search claimed | Value-model OOD failure is the motivation | [Abstract] |
| [APPS, 2605.02427](https://arxiv.org/abs/2605.02427) | B1 | Reasoning | Base LLM | Future-value signal from rollouts or a learned head | n/s | [Abstract] |
| [BAVT, 2603.12634](https://arxiv.org/abs/2603.12634) | B1 | 4 multi-hop QA | 2 families | Beats 4× budget baselines | Residual critic used against overconfidence | [Abstract], [Snippet] |
| [APIVIS, 2610.01080](https://arxiv.org/abs/2610.01080) | B1 | Math | n/s | Beats search baselines | Guarantee assumes bounded value error | [Abstract] |
| [ReST-RL, 2508.19576](https://arxiv.org/abs/2508.19576) | B1 | Code benchmarks | n/s | Beats GRPO, DAPO | n/s | [Abstract] |
| [CLEAT, 2610.12655](https://arxiv.org/abs/2610.12655) | B1 | Clarification | Qwen3-4B | Up to +13.2 pp | n/s | [Abstract] |
| [StepProver, 2410.15700](https://arxiv.org/abs/2410.15700) | B1, D | Lean | InternLM2.5 | Critic 59.4→65.9% | Over 20,000 CPU days | [Abstract] |
| [POISE, 2605.07579](https://arxiv.org/abs/2605.07579) | B2 | GURU, LiveBench, IFEval | Qwen3-4B, OLMo-3-7B | 58.10 vs DAPO 56.75 | Sequence-level only; bias without cross-rollout | [Summarized] |
| [Hista/Numca, 2605.29782](https://arxiv.org/abs/2605.29782) | B2 | SVEB, DAPO, MATH | Qwen, R1-Distill | Math MAE 0.208→0.145; DAPO small gains | PPO critic collapses to group mean; Numca fails off numbers | [Summarized] |
| [CompPO, 2608.21501](https://arxiv.org/abs/2608.21501) | B2 | Held-out accuracy | Qwen3-4B, 5 seeds | 61.4 vs GRPO 53.8; standard-critic variant 55.2 | Standard critic mismatched | [Abstract], [Snippet] |
| [ProbePO, 2610.24515](https://arxiv.org/abs/2610.24515) | B2 | Math | DeepSeekMath, Qwen | Best in 16 of 18; 76% less time than VinePPO | n/s | [Abstract] |
| [SPAE, 2601.03823](https://arxiv.org/abs/2601.03823) | B2 | Math | n/s | Better accuracy, shorter | n/s | [Abstract] |
| [CAPO, 2604.18401](https://arxiv.org/abs/2604.18401) | B2 | Agents | n/s | Action-aligned critic | Token-level PPO misaligned with state changes | [Abstract] |
| [G2PO, 2606.22995](https://arxiv.org/abs/2606.22995) | B2 | Agents | n/s | Graph TD standardization | n/s | [Abstract] |
| [GRAFT, 2609.28963](https://arxiv.org/abs/2609.28963) | B2 | Agents | n/s | Beats GRPO | n/s | [Abstract] |
| [CRBC, 2609.35082](https://arxiv.org/abs/2609.35082) | B2 | ALFWorld, WebShop, Sokoban | Qwen2.5 | +5.59 on ALFWorld 1.5B | Shortest-path estimators overweight rare routes | [Abstract] |
| [3SPO, 2606.09961](https://arxiv.org/abs/2606.09961) | B2 | Agents | n/s | State score from history | n/s | [Abstract] |
| [Dense Reward for Free, 2402.00782](https://arxiv.org/abs/2402.00782) | B2 | RLHF | n/s | Stabilizes training | n/s | [Abstract] |
| [MemQ, 2605.08374](https://arxiv.org/abs/2605.08374) | B2 | Memory agents, 5 benchmarks | LLM agents | Q-values over a provenance DAG; +2.53, +4.23, +2.13 pp | Values memories, not reasoning states | [Abstract] |
| [Dark Room, 2607.21273](https://arxiv.org/abs/2607.21273) | B2 pitfall | ALFWorld, WebShop | Qwen3 1.7–8B | Std-normalized shaping 1.0% vs 49.5% baseline | Mostly single-seed | [Summarized] |
| [DQO, 2410.09302](https://arxiv.org/abs/2410.09302) | B2 | GSM8K, MATH | LM as Q | Beats prior offline | n/s | [Abstract] |
| [DVO, 2502.13723](https://arxiv.org/abs/2502.13723) | B2 | Math, commonsense | LM as Q | Beats DPO-style | n/s | [Abstract] |
| [ShiQ, 2505.11081](https://arxiv.org/abs/2505.11081) | B2 | UltraFeedback, BFCL-V3 | LM | Token-wise off-policy | n/s | [Abstract] |
| [NLAC, 2512.04601](https://arxiv.org/abs/2512.04601) | B2 | Language Bellman | LLM | Off-policy language critic | Not verified | [Snippet] |
| [NLRL, 2411.14251](https://arxiv.org/abs/2411.14251) | B2 | Language value functions | LLM | n/s | Not verified | [Snippet] |
| [ConPoLe, 2106.09146](https://arxiv.org/abs/2106.09146) | C | 4 symbolic math domains | Small learned model | Solves all four | No numbers in abstract | [Abstract] |
| [PRTS, 2604.27472](https://arxiv.org/abs/2604.27472) | C, H | Robot benchmarks | Qwen3-VL-4B | LIBERO-Plus 76.5→81.4 | Q only up to normalization; object axis −2.2 | [Summarized] |
| [CRTR, 2508.13113](https://arxiv.org/abs/2508.13113) | C | Rubik's, Sokoban (no language) | Non-LLM | A* 0.63 vs 0.54 | Spurious features; dead ends | [Summarized] (earlier pass) |
| [TRA, 2502.05454](https://arxiv.org/abs/2502.05454) | C, G, H | Robot instruction following | Non-LLM | Better composition | n/s | [Abstract] |
| [DecisionNCE, 2402.18137](https://arxiv.org/abs/2402.18137) | C, H | Robots | Language plus vision | Downstream benefit | n/s | [Abstract] |
| [EmbedPlan, 2602.04557](https://arxiv.org/abs/2602.04557) | C, F3 | ACPBench PDDL | Frozen LLM embeddings | Hit@5 99.7 seen, 54.6 unseen problem, 9.2 unseen domain | Near chance on new domains | [Summarized] |
| [CPMI, 2604.10660](https://arxiv.org/abs/2604.10660) | C | Step labels for PRMs | LLM | Cheaper than Monte Carlo | n/s | [Abstract] |
| [Critical Tokens, 2411.19943](https://arxiv.org/abs/2411.19943) | C′ | GSM8K, MATH500 | n/s | Rollout-identified tokens | n/s | [Abstract] |
| [DLR, 2601.17275](https://arxiv.org/abs/2601.17275) | C′ | GSM8K, MATH | LLaMA-2-7B | 55.4, 22.1 | Self-positive only; many internal inconsistencies; low trust | [Summarized] |
| [CLIPO, 2603.10101](https://arxiv.org/abs/2603.10101) | C′ | RLVR | n/s | Contrast among successes | n/s | [Abstract] |
| [GCPO, 2510.07790](https://arxiv.org/abs/2510.07790) | C′ | All-fail groups | n/s | Golden-trajectory contrast | Needs golden answers | [Abstract] |
| [DT-MDP-CE, 2603.22083](https://arxiv.org/abs/2603.22083) | C′, F4 | Enterprise agents | LLM agents | Finite MDP abstraction of reasoning plus contrastive inverse RL guides context | Result not in excerpt | [Abstract] |
| [CLSP, 2409.15806](https://arxiv.org/abs/2409.15806) | C′, H | Text-state retrieval | n/s | State encoder | n/s | [Abstract] |
| [Goal Retrieval vs Action-Value Ordering, 2607.27422](https://arxiv.org/abs/2607.27422) | C pitfall | OGBench (no language) | Contrastive critics | Retrieval AUC 0.96–1.00 | Retrieval does not establish action ranking | [Abstract] |
| [LeanProgress, 2502.17925](https://arxiv.org/abs/2502.17925) | D | Lean Mathlib4 | DeepSeek Coder 1.3B | 75.8%, MAE 3.15; search +3.8 on 41.4 | Skewed proof lengths | [Snippet] |
| [Progress prediction, 2506.23274](https://arxiv.org/abs/2506.23274) | D | Reasoning traces | DeepScaleR-1.5B | MAE about 0.10, floor 5–10% | Token-based label; accuracy degrades | [Summarized] |
| [Prefix values, 2610.17633](https://arxiv.org/abs/2610.17633) | D, E3 | SWE-bench Verified | Qwen3.6-27B | Median t*/T 0.28 | About 331 continuations per curve; 74% replay | [Summarized] |
| [SPA-RL, 2505.20732](https://arxiv.org/abs/2505.20732) | D | WebShop, ALFWorld, VirtualHome | n/s | +2.5% success | n/s | [Abstract] |
| [Progress Advantage, 2606.26080](https://arxiv.org/abs/2606.26080) | D | Agents | RL-trained | Beats trained reward models | n/s | [Abstract] |
| [PABU, 2602.09138](https://arxiv.org/abs/2602.09138) | D, F4 | AgentGym | n/s | 81.0%, +23.9 | n/s | [Abstract] |
| [Unreliable Progress Bar, 2609.08589](https://arxiv.org/abs/2609.08589) | D pitfall | τ²-bench, StageIF | Agents | Capability gap in self-reports | n/s | [Abstract] |
| [TokenCast, 2609.35760](https://arxiv.org/abs/2609.35760) | D | 4 suites | 6 agents | MAE −14.5%; 21.3% fewer tokens | Forecasts tokens, not success | [Abstract] |
| [EGTP/PLP, 2602.11812](https://arxiv.org/abs/2602.11812) | D | Output length | Activations | MAE −29.16% | n/s | [Abstract] |
| [Strength planning, 2506.08390](https://arxiv.org/abs/2506.08390) | D | Pre-reasoning probe | Reasoning models | Predicts token count; steerable | n/s | [Abstract], [Snippet] |
| [DiffAdapt, 2510.19669](https://arxiv.org/abs/2510.19669) | D | 8 benchmarks | 5 models | Tokens −22.4% | n/s | [Abstract] |
| [Failures in activations, 2602.09924](https://arxiv.org/abs/2602.09924) | D, E1 | Math, code | n/s | ρ 0.83–0.87 with IRT; AUROC 0.78→0.64 as budget grows | Weakens with reasoning | [Abstract], [Snippet] |
| [Difficulty, 2510.18147](https://arxiv.org/abs/2510.18147) | D | AMC, code | 60 models | ρ≈0.88 | LLM-derived difficulty weaker | [Abstract] |
| [PROGRESSLM, 2601.15224](https://arxiv.org/abs/2601.15224) | D | 14 VLMs | VLMs | Most not ready | Viewpoint sensitive | [Abstract] |
| [ProgRouter, 2608.25992](https://arxiv.org/abs/2608.25992) | D | Code, math, QA | Multi-agent | Lower cost | n/s | [Abstract] |
| [Lean Feedback, 2610.21881](https://arxiv.org/abs/2610.21881) | D-adjacent | Lean verdicts | Neural evaluator | 87.8% verdict accuracy | Verdict, not distance | [Abstract] |
| [Self-verification, 2504.05419](https://arxiv.org/abs/2504.05419) | E1, E2 | GSM8K, MATH, AIME, KnowLogic | R1-Distill, QwQ | AUC above 0.7; tokens −24% | Weak OOD; one early-exit setup | [Summarized] |
| [Temporal Predictors, 2511.14773](https://arxiv.org/abs/2511.14773) | E1 | MATH | Qwen3-8B | t=4 AUC 0.84 | Controls incomplete; no causal test | [Summarized] |
| [It's the Problem, 2609.03436](https://arxiv.org/abs/2609.03436) | E1 pitfall | MATH | Gemma-4, Ministral-3 | Pooled 0.849, within-problem 0.496 | Two small models | [Summarized] |
| [Hidden Error Awareness, 2605.09502](https://arxiv.org/abs/2605.09502) | E1 | MATH-500 | Qwen2.5, others | About 0.95; first step 0.787 | Diagnostic only; headline and table disagree | [Summarized] |
| [Correctness Directions, 2610.25464](https://arxiv.org/abs/2610.25464) | E1 | ChainSearch (Countdown) | 3M-param transformer | AUROC to about 0.94; steering 5/256 helped | Decodable, not causal | [Summarized] |
| [Candidate Value, 2610.15412](https://arxiv.org/abs/2610.15412) | E1 | RCTV math | Qwen3 1.7B, 8B | Pairwise AUC 58.7–62; steering +4.30 | Math only | [Summarized] |
| [Localizing failures, 2610.22046](https://arxiv.org/abs/2610.22046) | E1 pitfall | Hard math | Qwen3 4B, 8B | Detection 0.81; text baseline 0.78 | No probe beats length rule at locating pits | [Summarized] |
| [Horizon, 2602.02103](https://arxiv.org/abs/2602.02103) | E1 | 12 tasks | Qwen3, GRPO Qwen2.5 | Parity 0.49–0.51, then 0.97 at last step | Fixed answer spaces | [Summarized] |
| [Post-Hoc, 2603.01437](https://arxiv.org/abs/2603.01437) | E1 | 4 binary tasks | Gemma 2, Qwen 2.5 | Pre-CoT AUC up to 1.000; Logical Deduction 0.69–0.88 | Weak on reasoning models | [Summarized] |
| [Alignment before finish, 2507.12428](https://arxiv.org/abs/2507.12428) | E1 | Safety | s1.1, R1-Distill | Probe F1 about 13 above text | Causality unclear | [Summarized] |
| [ReProbe, 2511.06209](https://arxiv.org/abs/2511.06209) | E1, B1 | Math, planning, QA | Qwen3 | Beam 76.6 vs 71.6 PRM | Per-model probes; $2,000+ labels | [Summarized] |
| [SWIFT, 2505.12225](https://arxiv.org/abs/2505.12225) | E1, B1 | BoN on 6 sets | Llama, Ministral | MATH 57.5 vs 52.9 | Per-model | [Summarized] |
| [Step importance, 2604.18307](https://arxiv.org/abs/2604.18307) | E1 | HARP, MATH-500 | 5 models | About 80% vs judge 60% | Removability is a proxy | [Summarized] |
| [Question-only, 2509.10625](https://arxiv.org/abs/2509.10625) | E1 | Trivia | 7–70B | Predicts before generation | n/s | [Abstract] |
| [Arithmetic errors, 2507.12379](https://arxiv.org/abs/2507.12379) | E1 | Addition, GSM | n/s | Above 90% | n/s | [Abstract] |
| [Reasoning DAGs, 2601.17593](https://arxiv.org/abs/2601.17593) | E1, G-adjacent | Reasoning DAG probes | n/s | Depth and pairwise distance decodable | Page failed to load | [Abstract] |
| [Knowing-Saying, 2608.07528](https://arxiv.org/abs/2608.07528) | E1 pitfall | Arithmetic chains | Llama-3.1-8B, others | Branch-and-pick 4 rescued, 0 broken | Corruption probe says little about correctness | [Abstract] |
| [Decodability criterion, 2608.17124](https://arxiv.org/abs/2608.17124) | E1 | Voting vs selection | LLMs | r=0.75; threshold AUC near 0.60 | n/s | [Abstract] |
| [Gnosis, 2512.20578](https://arxiv.org/abs/2512.20578) | E1 | Math, QA | 1.7–20B | About 5M params | n/s | [Abstract] |
| [Not All Reasoning Visible, 2607.22925](https://arxiv.org/abs/2607.22925) | E1 | CoT visibility | n/s | Title only | n/s | [Snippet] |
| [Therefore I Am, 2604.01202](https://arxiv.org/abs/2604.01202) | E1 | Tool calls | n/s | Predictable before CoT; CoT rationalizes flips | n/s | [Snippet] |
| [Decide Early, 2604.22266](https://arxiv.org/abs/2604.22266) | E2 | Multiple | Qwen3-4B | Switches in 32%; 760 tokens after last | n/s | [Abstract] |
| [Reasoning Theater, 2603.05488](https://arxiv.org/abs/2603.05488) | E2 | MMLU, GPQA | R1, GPT-OSS | Tokens −80%, −30% | Difficulty dependent | [Abstract], [Snippet] |
| [Performative traces, 2605.11746](https://arxiv.org/abs/2605.11746) | E2 | 7 benchmarks | 9 models | Aligned on 61.9% of steps | n/s | [Abstract] |
| [Commitment Boundary, 2606.13603](https://arxiv.org/abs/2606.13603) | E2 | Diverse tasks | Reasoning families | CoT −55% | n/s | [Abstract] |
| [Non-convergence, 2607.21433](https://arxiv.org/abs/2607.21433) | E2 | AIME | R1-Distill-Qwen-7B | 90.3% vs 6.6% | n/s | [Abstract] |
| [Self-consensus, 2609.09989](https://arxiv.org/abs/2609.09989) | E2 pitfall | 3 benchmarks | 2 models | 0 of 3,520 rules pass gates | n/s | [Abstract] |
| [Learning to Stop, 2606.30852](https://arxiv.org/abs/2606.30852) | E2 | 18 settings | Qwen3, R1-Distill | Result not in excerpt | n/s | [Abstract] |
| [LYNX, 2512.05325](https://arxiv.org/abs/2512.05325) | E2 | GSM8K, MATH, AIME | 1.5–32B | Tokens −40–65% | n/s | [Abstract] |
| [BELT, 2610.30450](https://arxiv.org/abs/2610.30450) | E2 | OOD math | Qwen3-1.7B, OLMo-3-7B | Tokens −41%, −51% | n/s | [Abstract] |
| [NEAT, 2602.02010](https://arxiv.org/abs/2602.02010) | E2 | 4 benchmarks | 6 models | Tokens −22–28% | n/s | [Abstract] |
| [Answer Convergence, 2506.02536](https://arxiv.org/abs/2506.02536) | E2 | Math | n/s | Converge after 60% of steps | n/s | [Abstract] |
| [HALT-CoT, OpenReview](https://openreview.net/forum?id=CX5c7C1CZa) | E2 | GSM8K, StrategyQA, CSQA | 5 LLMs | Tokens −15–30% | Threshold tuning, per later critique | [Snippet] |
| [ES-CoT, 2509.14004](https://arxiv.org/abs/2509.14004) | E2 | Reasoning | n/s | 41% vs 16.08% across versions | Conflict between versions | [Snippet] |
| [Task vs run failure, 2610.05572](https://arxiv.org/abs/2610.05572) | E3 pitfall | SWE, LiveClawBench | Many | Pooled 0.75, within 0.65 at best | Coding-heavy | [Summarized] |
| [Latent Programming Horizons, 2607.05188](https://arxiv.org/abs/2607.05188) | E3 | SWE-Bench | Qwen3.6, Laguna | k=0 about 0.77–0.82; k=50 about 0.52–0.60 | No within-task evaluation | [Summarized] |
| [Doomed, 2607.06503](https://arxiv.org/abs/2607.06503) | E3 | TextCraft, WebShop | Qwen, Llama | Tokens up to −60.2% | n/s | [Abstract] |
| [PrefixGuard, 2605.06455](https://arxiv.org/abs/2605.06455) | E3 | 24 settings | Agents | AUPRC +12–21.9 | n/s | [Abstract] |
| [Sparse evidence, 2606.05414](https://arxiv.org/abs/2606.05414) | E3 | Dialogs, agents | n/s | Evidence in 4.7–11.3% of turns | Signal late | [Abstract], [Snippet] |
| [AgentForesight, 2605.08715](https://arxiv.org/abs/2605.08715) | E3 | AFTraj-2K | 7B auditor | n/s | Terminal labels on prefixes mislead | [Abstract], [Snippet] |
| [FailFast, 2608.03222](https://arxiv.org/abs/2608.03222) | E3 | SWE-bench | 0.6B monitor | Tokens −14.6–20.4% | n/s | [Abstract] |
| [Automata, 2608.23670](https://arxiv.org/abs/2608.23670) | E3 | 12 datasets | FSMs | AUROC up to 0.94 | Reimplementation within-task 0.507 per 2610.05572 | [Abstract] |
| [JEPA-Reasoner, 2512.19171](https://arxiv.org/abs/2512.19171) | F1 | GSM8K 8-shot, synthetic | 0.9B | +149.5% relative | Absolute values not seen | [Abstract] |
| [LLM-JEPA, 2509.14252](https://arxiv.org/abs/2509.14252) | F1 | NL-RX, GSM8K, Spider | Llama3, others | Improvement claimed | Mode collapse per STP | [Abstract], [Snippet] |
| [STP, 2602.22617](https://arxiv.org/abs/2602.22617) | F1 | NL-RX-SYNTH | LLMs | 16× less data | Audit of 22 auxiliaries on these datasets, including STP, found no corrected gain | [Abstract] |
| [Semantic Step Prediction, 2604.18464](https://arxiv.org/abs/2604.18464) | F1 | ProcessBench | LLM | 168× vs 4× forecasting | Measures geometry only | [Abstract], [Snippet] |
| [JEPA Audit, 2605.15394](https://arxiv.org/abs/2605.15394) | F1 pitfall | NL-RX | Llama-3.2-1B | No cell survives correction | 3 seeds, one model | [Summarized] |
| [JEPA Paradox, 2607.23531](https://arxiv.org/abs/2607.23531) | F1 pitfall | C4 sentences | BERT-Large | IMDB 50.02 vs 81.91 | Schedule tuned to expose collapse | [Summarized] |
| [DLLM-JEPA, 2606.00091](https://arxiv.org/abs/2606.00091) | F1 | GSM8K | LLaDA-8B, others | Up to +18.7 pp | n/s | [Abstract] |
| [ER-JEPA, 2609.36952](https://arxiv.org/abs/2609.36952) | F1 | NL-RX, GSM8K | LLM | Beats LLM-JEPA | n/s | [Abstract] |
| [Predict and Reconstruct, 2606.05173](https://arxiv.org/abs/2606.05173) | F1 | Wikipedia | Encoder | Result not in excerpt | n/s | [Abstract] |
| [Coconut, 2412.06769](https://arxiv.org/abs/2412.06769) | F2 | Logic | LLM | Better on search-heavy logic | n/s | [Abstract] |
| [LatentSeek, 2505.13308](https://arxiv.org/abs/2505.13308) | F2 | GSM8K, MATH-500, AIME | Llama, Qwen | Self-reward PG on latents | Per-query optimization cost, per critics | [Abstract], [Snippet] |
| [LTPO, 2510.04182](https://arxiv.org/abs/2510.04182) | F2 | 5 benchmarks | n/s | Robust on AIME | Self-reward from logits | [Abstract], [Snippet] |
| [PLaT, 2601.21358](https://arxiv.org/abs/2601.21358) | F2 | GSM8K | Llama-1B | Pass@128 80.59 vs 72.37 | Lower Pass@1 | [Abstract] |
| [ATP-Latent, 2601.21598](https://arxiv.org/abs/2601.21598) | F2 | 4 benchmarks | LLaMA-1B | +4.1% acc, −3.3% tokens | n/s | [Abstract] |
| [iCLP, 2512.24014](https://arxiv.org/abs/2512.24014) | F2 | Math, code | n/s | Plans in latent | n/s | [Abstract] |
| [Sentence embedding prediction, 2505.22202](https://arxiv.org/abs/2505.22202) | F2 | Reasoning | Pretrained LM | Contextual embeddings | n/s | [Abstract] |
| [CTRLS, 2507.08182](https://arxiv.org/abs/2507.08182) | F2 | Benchmarks | n/s | Latent state-transition MDP | n/s | [Abstract] |
| [SubLAT, 2610.40283](https://arxiv.org/abs/2610.40283) | F2, A-adjacent | Arithmetic, deduction | Latent LM | Relative answer potential plus subtrajectory balance | n/s | [Abstract] |
| [Thought validity, 2606.27378](https://arxiv.org/abs/2606.27378) | F2 pitfall | Audit | Latent methods | Training-free methods fail all 4 | n/s | [Abstract] |
| [Depth Ceiling, 2604.06427](https://arxiv.org/abs/2604.06427) | F2 pitfall | Graph path-finding | Up to GPT-5.4 | Latent steps 3, 5, 7 by class | n/s | [Abstract] |
| [Not All Thinking, 2609.35643](https://arxiv.org/abs/2609.35643) | F2 | Depth generalization | Latent recurrence | Reusable forward search | n/s | [Abstract] |
| [Thoughts-as-Planning, 2605.28842](https://arxiv.org/abs/2605.28842) | F3 | GSM8K, MATH, others | Inconsistent list | 83.7 vs 81.0; edits 47 vs 150 | Tables, theory and citations conflict; low trust | [Summarized] |
| [From Word to World, 2512.18832](https://arxiv.org/abs/2512.18832) | F3 | 5 text environments | LLM | Keeps coherent state | Needs behavior coverage | [Abstract] |
| [Imagine-then-Plan, 2601.08955](https://arxiv.org/abs/2601.08955) | F3 | Agent tasks | LLM | Adaptive lookahead | n/s | [Abstract] |
| [WebDreamer, 2411.06559](https://arxiv.org/abs/2411.06559) | F3 | Web | LLM as model and value | 4–5× more efficient | Irreversible actions | [Abstract] |
| [LLM world models, 2411.08794](https://arxiv.org/abs/2411.08794) | F3 | 31 environments | GPT-4o, mini | Rigorous evaluation | n/s | [Abstract] |
| [HYBRID-WM, 2606.27806](https://arxiv.org/abs/2606.27806) | F3 | 4 planning benchmarks | LLM plus parametric | Less hallucinated state | n/s | [Abstract] |
| [PriorZero, 2605.12289](https://arxiv.org/abs/2605.12289) | F3 | Jericho, BabyAI | LLM prior plus UniZero | Better exploration | LLM only at root | [Abstract], [Snippet] |
| [ADWM, 2606.05558](https://arxiv.org/abs/2606.05558) | F3 | OPE of agents | Latent diffusion | Accurate value estimates | n/s | [Abstract] |
| [GUI-JEPA, 2610.36877](https://arxiv.org/abs/2610.36877) | F3 | AndroidControl | JEPA, no decoder | 2.8–4× faster; 86–92% accuracy | n/s | [Abstract] |
| [Text KG world model, 2106.09608](https://arxiv.org/abs/2106.09608) | F3 | Text games | Transformer | Predicts graph changes | n/s | [Abstract] |
| [Latent policy states, 2607.18532](https://arxiv.org/abs/2607.18532) | F4, C | GSM8K, MATH-500, others | Base vs reasoning pairs | PrefixGuard 11 of 12, +4.5 | One layer; SDS approximate | [Summarized] |
| [Latent, Not CoT, 2604.15726](https://arxiv.org/abs/2604.15726) | F4 | Position | None | H1 favored | Not empirical | [Abstract] |
| [SF-GEN, 2311.04921](https://arxiv.org/abs/2311.04921) | G | Controlled text | LLM | Comparable control, cheaper | Reward decoupling only; no numbers seen | [Abstract] |
| [Word SR, 2605.24585](https://arxiv.org/abs/2605.24585) | G | WikiText-103 | 56M ResNet | Purity 0.85–0.91 | Context-free aliasing | [Summarized] |
| [SR spectrum, 2605.11453](https://arxiv.org/abs/2605.11453) | G | Multi-agent topologies | Closed form | Spectra to failure modes | Not learned, not a state value | [Abstract] |
| [SR of language, 2202.11190](https://arxiv.org/abs/2202.11190) | G | Language, space | NN | Cognitive-map model | Neuroscience framing | [Abstract] |
| [SR with word embeddings, 2307.01577](https://arxiv.org/abs/2307.01577) | G | Concept map | NN | Cognitive-map model | Neuroscience framing | [Abstract] |
| [SR of semantic space, 2210.16062](https://arxiv.org/abs/2210.16062) | G | 32 animal species | NN | About 30% accuracy | Neuroscience framing | [Abstract] |
| [Neural Spacetimes, 2408.13885](https://arxiv.org/abs/2408.13885) | G | DAG embedding | NN | Quasi-metric plus partial order | Graphs, not language | [Abstract] |
| [Intrinsic-energy JEPA, 2602.12245](https://arxiv.org/abs/2602.12245) | G | Theory | None | JEPA energy ↔ QRL class | No language | [Abstract] |
| [TD-JEPA, 2607.25337](https://arxiv.org/abs/2607.25337) | G | Control | JEPA | Two-Room 100.0 vs 97.4 | No language | [Abstract] |
| [VLD, 2512.07976](https://arxiv.org/abs/2512.07976) | G, H | Navigation | Text goals | Beats ViNT, VIP on ordinal consistency | Robot only | [Abstract] |
| [ACTRCE, 1902.04546](https://arxiv.org/abs/1902.04546) | H | 3D navigation | RNN | HER with non-language goals fails | n/s | [Abstract] |
| [HIGhER, 1910.09451](https://arxiv.org/abs/1910.09451) | H | BabyAI | Learned state-to-text | Relabels without expert | n/s | [Abstract] |
| [Language as Abstraction, 1906.07343](https://arxiv.org/abs/1906.07343) | H | Sorting, rearrangement | Hierarchical | Compositionality critical | n/s | [Abstract] |
| [Colas et al., 2006.07043](https://arxiv.org/abs/2006.07043) | H | Simulated | CVAE | Language to goal generator | n/s | [Abstract] |
| [IMAGINE, 2002.09253](https://arxiv.org/abs/2002.09253) | H | Playground | Autotelic | Better exploration | n/s | [Abstract] |
| [LCIL, 2005.07648](https://arxiv.org/abs/2005.07648) | H | Robot play | Imitation | Under 1% labels | n/s | [Abstract] |
| [LOReL, 2109.01115](https://arxiv.org/abs/2109.01115) | H | Offline manipulation | Language reward | Over 25% better | n/s | [Abstract] |
| [GRIF, 2307.00117](https://arxiv.org/abs/2307.00117) | H | Manipulation | Image plus language goals | Semi-supervised | n/s | [Abstract] |
| [SayCan, 2204.01691](https://arxiv.org/abs/2204.01691) | H, B1 | Mobile manipulator | LLM times value | Long-horizon tasks | Fixed skill ontology | [Abstract], [Snippet] |
| [LIV, 2306.00958](https://arxiv.org/abs/2306.00958) | H, G | Robots | Vision-language | Implicit universal value | n/s | [Abstract], [Snippet] |
| [ELLM, 2302.06692](https://arxiv.org/abs/2302.06692) | H | Crafter, Housekeep | LLM goals | Better coverage | n/s | [Abstract] |
| [LMA3, 2305.12487](https://arxiv.org/abs/2305.12487) | H | Text | LLM relabeler, generator | Abstract goals | n/s | [Abstract] |
| [Textual autotelic, 2302.05244](https://arxiv.org/abs/2302.05244) | H | ScienceWorld | Agents | Over-sample rare goals | n/s | [Abstract] |
| [ETHER, 2307.15494](https://arxiv.org/abs/2307.15494) | H | BabyAI | Emergent language | HER assumptions break for language | n/s | [Abstract], [Snippet] |
| [LRS brittle, 2305.16621](https://arxiv.org/abs/2305.16621) | H pitfall | Instruction following | RL | Slower than pure RL | Prior wins from weak baselines | [Abstract] |
| [Referential ambiguity, 2209.12758](https://arxiv.org/abs/2209.12758) | H pitfall | Block stacking | Teacher-learner | Better sample efficiency | Ambiguity | [Abstract] |
| [DAIL, 2510.19562](https://arxiv.org/abs/2510.19562) | H pitfall | Benchmarks | LCRL | Resolves ambiguity | Ambiguity | [Abstract] |
| [Language exploration, 2202.08938](https://arxiv.org/abs/2202.08938) | H | MiniGrid, MiniHack | Language variants | +47–85% | n/s | [Abstract] |
| [LC offline multi-robot, 2407.20164](https://arxiv.org/abs/2407.20164) | H | Navigation | LLM embeddings | 20 min data | n/s | [Abstract] |
| [IGLU, 2407.09287](https://arxiv.org/abs/2407.09287) | H | IGLU, Crafter | LLM plan plus GC RL | Effective | n/s | [Abstract] |
| [SuperIgor, 2604.20601](https://arxiv.org/abs/2604.20601) | H | Stochastic environments | LLM plus GC RL | Stricter adherence | n/s | [Abstract] |
| [LED-WM, 2511.22904](https://arxiv.org/abs/2511.22904) | H, F3 | Unseen games | DreamerV3 | Better generalization | n/s | [Abstract] |
| [GWM, 2604.11751](https://arxiv.org/abs/2604.11751) | H, F3 | WISER | Latent WM | 87% vs 22% | n/s | [Abstract] |
| [LfGC to LC, 2409.16024](https://arxiv.org/abs/2409.16024) | H | Humanoid | VLM over GC agents | Beats MTRL baselines | Ambiguity in single views | [Abstract] |

**Query families and coverage limits**
- **Intended channel failed.** The arXiv API, arXiv search UI, Semantic Scholar and OpenAlex all returned HTTP 429, so 110 prepared arXiv queries never ran. OpenAlex's notice said that unkeyed requests share one free daily budget per IP. I did not request a key, because that requires the user's email.
- **Substitutes used:**
  - The public DataCite index of arXiv DOIs (prefix 10.48550, title or abstract search): 59 boolean queries, 1,135 unique records, plus 13 falsification queries.
  - About 24 web searches, some restricted to arxiv.org, openreview.net, aclanthology.org and proceedings.mlr.press.
- **Query families:** goal-conditioned plus LLM; critic-guided and value-guided; offline RL and IQL; contrastive RL and InfoNCE; temporal contrastive; remaining steps and progress; cost-to-go; proof value; hardness; JEPA; latent dynamics; MuZero and Dreamer; activation planning; state abstraction; probes; early exit; failure prediction; performative reasoning; quasimetric; successor representation, features and measures; forward-backward; temporal distance; hitting time; knowledge graphs; language-conditioned RL; autotelic agents; LLM-generated goals.
- **Limits:**
  - DataCite returned at most 100 records per query, newest first. Queries with larger totals were truncated (latent reasoning 300, JEPA 140, probing 114), so older papers in those families may be missing.
  - I screened all titles and read abstracts for about 150. A paper whose relevance is not visible in the title could have been missed.
  - NeurIPS, ICML, ICLR, CoRL and RLC proceedings were not crawled, so non-arXiv papers are under-covered. Author pages were not visited.
  - No citation chasing was possible.

### Inferences
- The earlier "few papers" result came from search terms. Most of this work never says "goal-conditioned". It says state value, process reward, prefix value, progress, probe or potential.
- The strict gap is narrower but real: a critic trained with hindsight goals across problems, used in GRPO/PPO on a text task. I found no example.

### Gaps
- The zero-hit results depend on exact term matching. A paper describing an asymmetric learned distance on reasoning states without these words would not surface.

## Goal-conditioned Q or V for LLMs: who follows PNLC or uses Q(s,a,g)?

### Takeaway
I found no direct PNLC extension. Goal-aware values appear in three uses: inference-time refinement (PNLC), step credit in GRPO (LaPha, T2SPO, PF-RL), and reward-model steering (Nath et al.). Non-goal critics for decoding and search are far more common, and critic quality is a repeatedly reported problem.

### Cited Findings
**Goal-aware**
- [LaPha](https://arxiv.org/abs/2602.09375) [Summarized] is the closest text-task analogue:
  - The goal distance is the minimum Poincaré geodesic from a node's pooled hidden state to any hidden state of a verified-correct leaf.
  - The potential is V = d_root/(d_root + d_goal), and a linear value head regresses it for test-time search.
  - Shaping ablation on AIME'24/AIME'25/MATH: binary 18.4/16.7/77.4, Euclidean 13.3/10.0/70.5, Poincaré 30.0/26.7/79.6.
  - The summarizer's reading: the potential is computed from the sampled tree, so it is non-stationary and the classic invariance result does not directly apply.
- [T2SPO](https://arxiv.org/abs/2610.00388) [Summarized]:
  - A frozen TabPFN predicts turns remaining from embedded instruction, observation and history, conditioned on up to 256 labeled states.
  - The distance change enters as credit, arsinh-transformed, normalized and weighted 0.10. Offline MAE is 0.65 turns at 512 context on 1,951 WebShop states.
  - On Turn-PPO the change is 0.0 and +1.2 points (2 seeds), much weaker than on GRPO. Baselines were not rerun.
- [PF-RL](https://arxiv.org/abs/2609.32634) [Summarized]:
  - V = −‖z_t − z_g‖ on projected VLA hidden states, trained with expectile TD, step-to-goal calibration and InfoNCE on terminal goals.
  - For failed online runs it swaps in an EMA prototype of successful goals, because a failed terminal state is not a true goal. Goals are observations, not text.
- [Nath et al.](https://arxiv.org/abs/2407.13887) [Summarized, limitations read directly]: names better inference-time goal states, disentangling Q-values from partial reward scores, and feeding Q into policy RL as future work.
- [OGPO](https://arxiv.org/abs/2610.12914) [Summarized]: despite the title, the relabeled goal is explicitly not an input to the critic.
- PNLC citation status is unchanged, and no extension surfaced in any query family.

**Critic-guided decoding and search (no explicit goal)**
- [Best-of-Q](https://arxiv.org/abs/2601.22701) [Abstract]: offline Q reranks frozen-VLM candidates, 38.8→55.7 and 82.4→88.8 on WebVoyager.
- [ReProbe](https://arxiv.org/abs/2511.06209) [Summarized]: a probe under 10M parameters on hidden states reaches beam accuracy 76.6 vs 71.6 for the best PRM, with a 2.6–25× speedup.
- [SWIFT](https://arxiv.org/abs/2505.12225) [Summarized]: a linear token-level reward from hidden states, MATH average 57.5 vs 52.9.
- [StepProver](https://arxiv.org/abs/2410.15700) [Abstract]: a critic raises Lean proving from 59.4% to 65.9%.

**Value as a baseline**
- [POISE](https://arxiv.org/abs/2605.07579) [Summarized]: a linear probe on the actor's own states predicts prompt-level expected reward.
  - Probe MAE/Pearson against Avg@8: full 0.126/0.838; reasoning states 0.132/0.821; entropy 0.152/0.780; prompt states 0.234/0.569; length 0.251/0.494.
  - End-to-end Avg@32: POISE 50.1, token-level PPO critic 49.3, no cross-rollout 40.7, base 25.8.
- [Hista/Numca](https://arxiv.org/abs/2605.29782) [Summarized]: PPO's critic differences from the GRPO baseline cluster around zero, described as collapse toward the group average. Hista with DAPO adds small gains (0.5B 19.6→21.2; 7B 53.1→53.6).
- [CompPO](https://arxiv.org/abs/2608.21501): 61.4 vs tuned GRPO 53.8 over five seeds [Abstract]. Its critic diagnosis, including negative explained variance, comes from a search excerpt [Snippet].
- [CAPO](https://arxiv.org/abs/2604.18401) [Abstract]: argues token-level value is misaligned because the agent's environment state changes only after a full action.

**Shaping pitfall**
- [Dark Room](https://arxiv.org/abs/2607.21273) [Summarized]:
  - In all-fail GRPO groups the only variance is the shaping term, so std normalization amplifies it to about ±5–9.
  - Their Proposition 1 shows the normalized advantage is independent of λ in that regime, and a tenfold smaller λ left the scale unchanged.
  - ALFWorld at 4B: std arm 1.0%, baseline 49.5%, mean-only normalization 51.6%, all-fail filtering 39.6%.
  - Auxiliary-loss gains were matched by content-free placebos (69.3 gold vs 76.0, 73.4, 61.5).
  - Its signal is prediction accuracy, so it does not test a goal value directly.

### Inferences
- For GRPO on Countdown, the Dark Room mechanism looks more important than the choice of critic. Whenever a group has no correct rollout, any shaping term becomes the entire normalized signal. Tunix runs with low success would be in that regime.
- Mitigations supported by the sources: mean-only normalization, or adding the term after normalization (PF-RL adds A^prog to A^GRPO, T2SPO adds credit to the outcome advantage). I did not confirm the normalization order in either paper.
- POISE suggests the cheap place to start is the actor's own reasoning states with a linear head, rather than a second backbone as in `configs/tunix/ppo.yaml`. But it predicts a prompt-level mean, which GRPO's group mean already estimates, so it mainly buys rollout efficiency rather than step credit.

### Gaps
- No calibration data for PNLC's Q. No head-to-head of goal-aware and plain critics on the same text task, other than LaPha's shaping ablation.
- LaPha's value-head accuracy is not reported numerically in what I read.

## Contrastive and InfoNCE objectives on language trajectories

### Takeaway
Truly temporal contrastive work on language is rare: Nath et al. on reward models, ConPoLe on symbolic text, PRTS on a robot VLM, and PF-RL's goal term. Most "contrastive" RLVR papers are not temporal at all. I found no CRTR-style or future-positive critic trained on LLM reasoning for policy training.

### Cited Findings
- [Nath et al.](https://arxiv.org/abs/2407.13887) [Summarized]: positive goals are future tokens of preferred responses, negatives any token of dispreferred ones. Q is cosine similarity to a mean goal state. Q filtering raised majority vote by 1.2% and 3.9%, but filtered 65.6% of MATH sequences, including some correct ones.
- [ConPoLe](https://arxiv.org/abs/2106.09146) [Abstract]: states and actions are unstructured text, and InfoNCE lower-bounds mutual information between a state and next states on a path to the solution. It solved four Common Core domains where baselines did poorly.
- [PRTS](https://arxiv.org/abs/2604.27472) [Summarized]:
  - Goal is the instruction, shared across all timesteps, so all same-task samples are positives weighted by γ^(T−t).
  - Sample weighting alone only rescales the loss, so a language-to-state direction is added to carry the temporal signal.
  - The value is only determined up to a state-action-dependent normalization, and the text did not show it being used to choose actions.
- [EmbedPlan](https://arxiv.org/abs/2602.04557) [Summarized]: an InfoNCE state-transition loss on frozen LLM embeddings is a dynamics model, not a goal value.
- [Latent policy states](https://arxiv.org/abs/2607.18532) [Summarized] compresses reasoning activations with a CEBRA contrastive encoder, finding it better than PCA. This is the only temporal-contrastive representation of reasoning activations I found, and it is used for analysis and pruning rather than as a critic.
- [CRTR](https://arxiv.org/abs/2508.13113): still no language experiments (earlier pass).
- [Goal Retrieval vs Action-Value Ordering](https://arxiv.org/abs/2607.27422) [Abstract]: critics reach retrieval AUC 0.96–1.00 on OGBench, but this does not establish correct action ranking. A search listing shows the same ID as "Good Rankers, Bad Objectives", so titles differ across versions.
- **Name collisions:** [DLR](https://arxiv.org/abs/2601.17275) has only self-positives and many internal inconsistencies, so I give it low trust. [CLIPO](https://arxiv.org/abs/2603.10101), [GCPO](https://arxiv.org/abs/2510.07790) and [Critical Tokens](https://arxiv.org/abs/2411.19943) contrast across rollouts or tokens, not time.

### Inferences
- PRTS's point transfers directly. Countdown states within a rollout share one target, so a goal-to-state InfoNCE needs temporal weighting or a future-state goal, or it learns only task identity.
- Retrieval AUC is the wrong acceptance test for a contrastive critic. Test within-prefix candidate ranking, as RCTV does.

### Gaps
- No CRTR-style same-trajectory negatives on reasoning traces, and no temporal contrastive critic evaluated on within-problem outcome prediction.

## Progress, distance and remaining-steps estimators

### Takeaway
These are common and often useful as credit, but many track position or task difficulty rather than remaining work. Lean and turn-based agents give the cleanest evidence. I found no token-level "steps to goal" estimator shown to be goal-aware on reasoning.

### Cited Findings
- [LeanProgress](https://arxiv.org/abs/2502.17925) [Snippet]: 75.8% accuracy, MAE 3.15, best-first search +3.8 points over 41.4 baseline. Its authors propose remaining steps as an RL reward signal, which I did not find anyone trying.
- [Progress prediction](https://arxiv.org/abs/2506.23274) [Summarized]:
  - Probes reach only accuracy about 0.30 over 10 bins.
  - Fine-tuned models reach MAE about 0.10 under 16K tokens, and 0.27–0.39 above it (clipped where stated).
  - Rollout sampling suggests a 5–10% floor.
  - The label is token count, so it does not measure real remaining work. A search excerpt says much of the signal is tied to position and expected trace length [Snippet].
  - Adding the objective usually lowered math accuracy. The ID also appears under the title "Towards a Progress Bar for Reasoning".
- [Horizon study](https://arxiv.org/abs/2602.02103) [Summarized]: reasoning-length predictions from early states are generally unreliable. Parity and Subsum correlate, but the authors attribute that to input length. Cycle, whose length is not visible in the input, shows no correlation. The ID appears under two titles.
- [Prefix values](https://arxiv.org/abs/2610.17633) [Summarized], on SWE-bench:
  - V(h_t) is the success probability when resumed with the remaining budget, estimated at about 331 continuations per curve.
  - Median decisive step t*/T is 0.28, with 17 cliffs and 30 erosions out of 47 failures.
  - Only 7 of 162 judge labels name the decisive step, and about two-thirds of probed labels show no value drop.
  - Restart at the measured point raises expected success from 0.44 to 0.57 offline; real restarts reached 0.39, against a predicted 0.45 and a continuation value of 0.26.
- [Reasoning DAGs](https://arxiv.org/abs/2601.17593) [Abstract]: probes predict node depth and pairwise distance on reasoning graphs from activations. The full page returned 404, so I could not check whether distance is directed.
- [Difficulty](https://arxiv.org/abs/2510.18147) [Abstract]: human difficulty is decodable at ρ≈0.88 across 60 models. [Failures in activations](https://arxiv.org/abs/2602.09924): ρ 0.83–0.87 and AUROC falls from 0.78 to 0.64 as reasoning budget grows [Snippet].
- **Self-report fails:** [Unreliable Progress Bar](https://arxiv.org/abs/2609.08589) [Abstract] reports a capability gap. [PROGRESSLM](https://arxiv.org/abs/2601.15224) [Abstract] finds most VLMs not ready.

### Inferences
- A remaining-steps target needs steps with semantic content. On Countdown, every solution has exactly n−1 operations (earlier notes), so step count is nearly constant and the informative target is reachability, not distance. This matches ChainSearch's reachability label.
- Budget belongs in the state. Prefix values and the restart work both define value relative to remaining budget, which matches a fixed Tunix token cap.

### Gaps
- No remaining-steps estimator is evaluated within-problem on reasoning. No paper tests LeanProgress's RL reward suggestion that I found.

## Latent state and world models for language

### Takeaway
Three lines exist and rarely meet: JEPA objectives on text, latent reasoning that replaces tokens with vectors, and world models for agents. I found no MuZero-style learned value and dynamics over LLM reasoning itself. Deterministic JEPA on text has specific reported failures, and latent objectives often change geometry without changing decoded output.

### Cited Findings
**JEPA**
- [JEPA Paradox](https://arxiv.org/abs/2607.23531) [Summarized]: masked text lacks a single conditional center, so squared error predicts a centroid and rank collapses (validation rank 1.57). T-JEPA downstream: IMDB 50.02, SNLI 33.34, against BERT's IMDB 81.91. The authors suggest distributional, contrastive or mixture objectives, or keeping a generative term.
- [JEPA Audit](https://arxiv.org/abs/2605.15394) [Summarized]: 22 auxiliaries on Llama-3.2-1B with regex tasks. Best cell +2.53 pp, and no cell survives correction. DV-JEPA full fine-tuning gives +0.04 pp (p=0.96) and +0.52 pp (p=0.28). It calls this a "structured null", which contrasts with [STP](https://arxiv.org/abs/2602.22617)'s claim of 16× less data on the same SYNTH dataset [Abstract].
- [Semantic Step Prediction](https://arxiv.org/abs/2604.18464) [Abstract]: multi-step latent forecasting improves 168× at reasoning-step boundaries against 4× at random tokens, but this measures latent geometry and not answers.
- [JEPA-Reasoner](https://arxiv.org/abs/2512.19171) [Abstract]: +149.5% relative GSM8K accuracy against one baseline, with absolute numbers unseen.

**Latent planning**
- [LatentSeek](https://arxiv.org/abs/2505.13308) and [LTPO](https://arxiv.org/abs/2510.04182) [Abstract, Snippet] run test-time gradient or RL on latents with self-generated reward, not a learned goal value.
- [SubLAT](https://arxiv.org/abs/2610.40283) [Abstract] uses a relative answer potential with subtrajectory balance, the nearest latent-state value I found in latent reasoning.
- [Thought validity](https://arxiv.org/abs/2606.27378) [Abstract]: training-free methods fail all four proposed properties.
- [Depth Ceiling](https://arxiv.org/abs/2604.06427) [Abstract]: unsupervised latent planning tops out at 3 steps for tiny transformers, 5 for fine-tuned GPT-4o and Qwen3-32B, and 7 for GPT-5.4.
- [Thoughts-as-Planning](https://arxiv.org/abs/2605.28842) [Summarized] is the most on-the-nose title, with a learned latent transition and utility over CoT edits. But its tables, theory and citations conflict, so I give it low trust. Its own ablation suggests the latent model saves queries rather than improving accuracy.

**Agent world models**
- [EmbedPlan](https://arxiv.org/abs/2602.04557) [Summarized]: Hit@5 99.7 seen, 54.6 unseen problems, 9.2 unseen domains. Sparse lexical features beat frozen LLM embeddings on templated states (79.4 vs 56.8). Test trajectories average only 2.2 steps. Snapping to real states is essential (Logistics 69.0 vs 40.0 without).
- [From Word to World](https://arxiv.org/abs/2512.18832) [Abstract]: gains depend on behavior coverage and environment complexity.
- [PriorZero](https://arxiv.org/abs/2605.12289) [Abstract, Snippet]: the MuZero-like model is on game states, and the LLM only supplies a root prior. It is not a MuZero of language.

**Does a latent value on hidden states work?** See the next section. In short: as a pooled predictor yes, as a within-problem predictor weakly, and as a steering direction mostly no.

### Inferences
- Token-level latent dynamics look like a poor bet: the JEPA Paradox mechanism (multiple valid continuations) applies strongly to free reasoning, and the Audit shows little decoded benefit. Step or equation boundaries look better, and on Countdown equations give a natural segment.
- Countdown's remaining-number multiset is a ground-truth state abstraction. EmbedPlan's result, that lexical features beat LLM embeddings on templated states, suggests testing a symbolic encoder first as an upper bound.

### Gaps
- No planning evaluation in a learned latent model of an LLM's own reasoning that I would trust. EmbedPlan explicitly does not evaluate end-to-end planning.
- I found no activation-space planner with a learned goal-reaching objective. [Activation-space exploration, 2610.27012](https://arxiv.org/abs/2610.27012) [Snippet] diversifies RLVR rollouts by steering, which is exploration, not planning.

## Predicting reasoning outcomes from prefixes: when is outcome resolved?

### Takeaway
Early pooled AUROCs of 0.8 and above are real, but much of that signal is measured difficulty. Within-problem evidence ranges from chance to moderate, and compositional tasks resolve late. Decodable signals have mostly failed as steering directions. This is the strongest constraint on token-level state values.

### Cited Findings
| Source | Setting | Pooled or headline | Within-problem or control | Read |
|---|---|---|---|---|
| [Temporal Predictors](https://arxiv.org/abs/2511.14773) | MATH, Qwen3-8B | t=4 AUC 0.84, about 0.8 at t≈100 | Easy 0.77, hard 0.72 at t=4 (bucket control only) | [Summarized] |
| [It's the Problem](https://arxiv.org/abs/2609.03436) | MATH, reconstruction | t=4 pooled 0.849 | 0.496 within 22 problems, n=5,632 | [Summarized] |
| same | DeepSeek-R1 public, 192,315 generations | Trace-blind difficulty proxy 0.873 | n/a | [Summarized] |
| same | Held-out early features | Baseline 0.83, plus features 0.85 | Δ +0.026, CI [−0.054, +0.167] | [Summarized] |
| [Task vs run](https://arxiv.org/abs/2610.05572) | SWE-agent, 80,036 runs | k=2: 0.6435; k=20: 0.7463; difficulty oracle 0.9454 | k=2: 0.5169; k=20: 0.6527 | [Summarized] |
| same | SWE-rebench | 0.660–0.672 | 0.4935–0.5014 | [Summarized] |
| same | Hidden-state probes | n/a | 0.513, 0.509; length-only 0.502–0.503 | [Summarized] |
| [Hidden Error](https://arxiv.org/abs/2605.09502) | MATH-500, Qwen2.5-3B | 0.953 (n=200); first step 0.787, full trace 0.800 (n=89) | Cohen's d 0.55, 0.63, 0.69, 0.13; DS-R1-7B n.s. (14 problems) | [Summarized] |
| [Self-verification](https://arxiv.org/abs/2504.05419) | R1-Distill-Llama-8B, MATH | Peak accuracy 79%; −14 at 10%, −10 at 50%, −5 at 95% | Not reported in what I read | [Summarized] |
| [Candidate Value](https://arxiv.org/abs/2610.15412) | Qwen3-1.7B | n/a | Within-prefix pairwise AUC 58.7; log prob 50.9 | [Summarized] |
| [Correctness Directions](https://arxiv.org/abs/2610.25464) | ChainSearch, 3M params | AUROC above chance early, about 0.94 at end | Not reported | [Summarized] |
| [Horizon](https://arxiv.org/abs/2602.02103) | Parity | 0.49–0.51 then 0.97 at last position | n/a | [Summarized] |
| [Post-Hoc](https://arxiv.org/abs/2603.01437) | Pre-CoT, Gemma/Qwen 2.5 | Anachronisms up to 1.000; Logical Deduction 0.688–0.878 | n/a | [Summarized] |
| [Localizing failures](https://arxiv.org/abs/2610.22046) | Qwen3 4B, 8B | Detection 0.814, 0.809; text baseline 0.778, 0.773 | Pit step: 0.463 vs length rule 0.469 Hit@±2 | [Summarized] |
| [Coding horizons](https://arxiv.org/abs/2607.05188) | SWE-Bench | k=0 about 0.77–0.82; k=25 about 0.55–0.65; k=50 about 0.52–0.60 | Task-level split only | [Summarized] |

**Causal and interventional evidence**
- [Correctness Directions](https://arxiv.org/abs/2610.25464) [Summarized]: on a Countdown extension, at most 5 of 256 problems improved by attention-head steering. CAA improved 5 and worsened 4, and probe steering improved 3 and worsened 7. Reachability and correctness directions have cosine about 0.5.
- [Hidden Error](https://arxiv.org/abs/2605.09502) [Summarized]: steering gives at most +4 points. Probe best-of-12 is 0.62 against majority 0.75 and oracle 0.88. Retrying lowers accuracy.
- [Candidate Value](https://arxiv.org/abs/2610.15412) [Summarized] is the main positive: probe-picked tokens at budget 64 give 54.51% vs 50.21% (+4.30, CI [+0.60, +8.28]).
- [ReProbe](https://arxiv.org/abs/2511.06209) and [SWIFT](https://arxiv.org/abs/2505.12225) also work when used for selection rather than steering. [Decodability criterion](https://arxiv.org/abs/2608.17124) [Abstract] predicts when selection beats voting (r=0.75, threshold near AUC 0.60).
- [Post-Hoc](https://arxiv.org/abs/2603.01437) [Summarized]: steering flipped answers more than orthogonal controls on small models, but negligibly on GPT-OSS 20B.

**When outcome is resolved**
- Answers converge after about 60% of steps on math ([2506.02536](https://arxiv.org/abs/2506.02536)) [Abstract]. Qwen3-4B answers change in only 32% of queries, with 760 tokens after the final switch ([2604.22266](https://arxiv.org/abs/2604.22266)) [Abstract].
- Latent commitment and explicit answers align on 61.9% of steps ([2605.11746](https://arxiv.org/abs/2605.11746)) [Abstract].
- Non-convergence is a large signal: converged runs 90.3%, non-converged 6.6% on AIME ([2607.21433](https://arxiv.org/abs/2607.21433)) [Abstract].
- [It's the Problem](https://arxiv.org/abs/2609.03436) [Summarized]: only 1 of 178 cells is prefix-limited, and most apparent breakthroughs are budget artifacts. The authors read long reasoning as "predominantly compute compression rather than expanded reachability".
- Early exit works but has pitfalls: 24% token savings ([2504.05419](https://arxiv.org/abs/2504.05419)) [Summarized]; none of 3,520 self-consensus rules passed preregistered gates ([2609.09989](https://arxiv.org/abs/2609.09989)) [Abstract]. Abort only helps at within-task AUROC of about 0.84–0.93, far above the observed early 0.50–0.55 ([2610.05572](https://arxiv.org/abs/2610.05572)) [Summarized].

**Conflicts**
- Bulut's reconstruction targets "the closest published positive" with pooled 0.849 at t=4. I infer it is [2511.14773](https://arxiv.org/abs/2511.14773), but the summary I read did not name it.
- [Hidden Error](https://arxiv.org/abs/2605.09502) reports moderate within-problem effects, which conflicts in direction with Bulut's chance result. Both have small samples, and they use different models. Its own numbers also disagree internally (0.95 vs 0.80, d range).
- [Zhang et al.](https://arxiv.org/abs/2504.05419) state ECE below 0.1, but its table has values up to 0.14.

### Inferences
- GRPO's group mean already removes between-prompt difficulty. So the extra information a critic must add is exactly the within-prompt signal, and this is where measured performance is weakest. That is why pooled probe numbers say little about usefulness as a GRPO/PPO baseline.
- Countdown is compositional, and Parity and Logical Deduction are the nearest measured analogues, so I expect late resolution on hard instances. ChainSearch's rise toward 0.94 at the end fits this but lacks a within-problem number.
- Selection appears safer than steering. A critic used for choosing among rollouts or candidates has positive evidence. A critic used to push the activation or the policy gradient has much less.
- **Acceptance test before any critic training on Countdown:** train a probe on frozen rollouts at equation boundaries, and report within-prompt AUROC next to pooled AUROC and a question-only baseline. Use exhaustive `_count_paths`-style reachability of the remaining numbers as a second label. If within-prompt AUROC stays under about 0.60, the threshold reported by [2608.17124](https://arxiv.org/abs/2608.17124) for a different task, I would not proceed to shaping. This threshold is my transfer, not a sourced rule for Countdown.

### Gaps
- No within-problem token-level curve exists for reasoning models on Countdown, and only one reconstruction exists for MATH.
- The Bulut study uses two small models under 4-bit MLX, so its null may not hold for larger models.

## Quasimetrics, successor measures, forward-backward and temporal distance on language, graphs or knowledge graphs

### Takeaway
"No application exists" survived for quasimetrics and forward-backward on language. It fell in a limited way for successor methods: SF-GEN applies successor features to LLM decoding, and word-level neural successor representations exist. Knowledge-graph reasoning RL uses distance in rewards, but I found no goal-conditioned critic or learned quasimetric for it.

### Cited Findings
- [SF-GEN](https://arxiv.org/abs/2311.04921) [Abstract]: successor features separate LLM dynamics from task reward, combined with rectification. The authors believe it is the first use of successor features in text generation. Results were qualitative in what I read.
- [Word SR](https://arxiv.org/abs/2605.24585) [Summarized]: TD(λ) SR on WikiText-103 at γ of 0.2, 0.5, 0.8. Clusters recover noun, verb and adjective with purity 0.85–0.91, and POS agreement falls as γ rises. Open items include contextualized SRs, which is the step needed for reasoning states. No next-token control model was trained.
- [SR spectrum](https://arxiv.org/abs/2605.11453) [Abstract]: closed-form SR of a multi-agent communication graph. It is a structural diagnostic, not a learned state value.
- Neuroscience-framed SR on concepts: [2202.11190](https://arxiv.org/abs/2202.11190), [2307.01577](https://arxiv.org/abs/2307.01577), [2210.16062](https://arxiv.org/abs/2210.16062) [Abstract].
- **Graphs, not language:**
  - [Neural Spacetimes](https://arxiv.org/abs/2408.13885) [Abstract] uses a quasi-metric plus partial order for DAGs.
  - [Directed state graphs](https://arxiv.org/abs/2609.10781) [Abstract] uses quasimetric-aware graph rewards in goal-conditioned HRL.
  - [Hitting-time quasi-metric](https://arxiv.org/abs/1801.00413) [Abstract] is pure math.
- **Temporal distance in control with language goals or JEPA:** [VLD](https://arxiv.org/abs/2512.07976), [TD-JEPA](https://arxiv.org/abs/2607.25337), [Intrinsic-energy JEPA](https://arxiv.org/abs/2602.12245) [Abstract]. None is on language reasoning. The last links JEPA energies to QRL's value class and notes symmetric energies mismatch one-way reachability.
- **Knowledge graphs:** [MMKGR](https://arxiv.org/abs/2209.01416) uses a distance reward, [dual-agent KG reasoning](https://arxiv.org/abs/2408.01880) gives stage-wise hints, and [self-supervised KG RL](https://arxiv.org/abs/2405.13640) replaces sparse reward [Snippet]. "Knowledge graph + goal-conditioned" returned 3 records. Two are agent-memory papers by title. The third, [text games HRL](https://arxiv.org/abs/2109.09968) [Abstract], uses a KG to pick textual goals for a goal-conditioned sub-policy, so it is goal-conditioned RL on text with a KG, but the KG is state input rather than the thing being reasoned over and no critic is described in the abstract. "Successor + knowledge graph + embedding" returned 0.
- **Asymmetric text embeddings:** [entailment cones](https://arxiv.org/abs/1804.01882), [box lattices](https://arxiv.org/abs/1805.06627) and [AWE](https://arxiv.org/abs/1809.04047) [Snippet] model entailment direction, but they are not temporal distances or learned from dynamics.
- [LaPha](https://arxiv.org/abs/2602.09375) [Summarized] is the nearest learned geometry on reasoning, but hyperbolic distance is symmetric, so it is not a quasimetric. Its Poincaré-over-Euclidean gain suggests geometry matters on a search tree.

### Inferences
- The strongest open slot in this family: replace LaPha's symmetric geodesic with an asymmetric distance. Prefix trees are one-way by construction, and LaPha's minimum over verified leaves already has the form of the set-goal distance in `tmd_qrl_online.md`. Nobody appears to have tried this, and the earlier full-control argument still applies: an optimal distance may reward skipping reasoning. LaPha's behavior-sampled tree is closer to a behavior distance.
- Bulut's budget result gives indirect support to that argument, since reachability from a prefix rarely differs from a restart. In that case d* carries little information beyond budget, though this is my reading across very different setups.

### Gaps
- I could not search full text. A method using an asymmetric head without naming it would be missed here.
- No forward-backward work on text surfaced, including language-to-latent inference for zero-shot policies.

## Classic language-conditioned RL and universal value functions

### Takeaway
This literature is older and robot-centered, and it reports that language goals generalize and compose, but also that they break HER's assumptions, carry ambiguity, and do not automatically improve RL. Almost all of it treats language as a goal input to a separately encoded small policy, rather than the policy being the language model.

### Cited Findings
**What text goals gave**
- [ACTRCE](https://arxiv.org/abs/1902.04546) [Abstract]: HER with non-language goals failed in 3D navigation where language goals succeeded and generalized to unseen instructions.
- [Language as Abstraction](https://arxiv.org/abs/1906.07343) [Abstract]: language compositionality is critical for diverse sub-skills, compared with non-compositional abstractions.
- [LOReL](https://arxiv.org/abs/2109.01115) [Abstract]: a language-conditioned reward beats goal images and imitation by over 25%.
- [Language exploration](https://arxiv.org/abs/2202.08938) [Abstract]: language variants beat non-linguistic exploration by 47–85% across 13 tasks.
- [LIV](https://arxiv.org/abs/2306.00958) [Abstract, Snippet]: a representation implicitly encoding a universal value for language or image goals, generalizing VIP and CLIP-style objectives.
- [LCIL](https://arxiv.org/abs/2005.07648) [Abstract]: under 1% of data needs language labels. [GRIF](https://arxiv.org/abs/2307.00117) [Abstract]: joint image and language goal representations with sparse labels.

**What went wrong**
- [LRS brittle](https://arxiv.org/abs/2305.16621) [Abstract]: language reward shaping converges more slowly than pure RL, and prior wins are attributed to weak baselines. This parallels the Dark Room result.
- [HIGhER](https://arxiv.org/abs/1910.09451) and [ETHER](https://arxiv.org/abs/2307.15494) [Abstract, Snippet]: HER does not apply directly because language goals differ from state space, so a state-to-instruction mapping must be learned.
- Ambiguity: [DAIL](https://arxiv.org/abs/2510.19562) and [referential ambiguity](https://arxiv.org/abs/2209.12758) [Abstract].
- [Textual autotelic agents](https://arxiv.org/abs/2302.05244) [Abstract]: selective feedback matters, replay must over-sample rare goals, and intermediate-competence goals work best.
- [Colas et al.](https://arxiv.org/abs/2006.07043) [Abstract, Snippet]: argue against feeding instruction embeddings straight into policy or reward, and instead condition a goal generator on language.
- [PRTS](https://arxiv.org/abs/2604.27472) [Summarized]: a goal shared across timesteps needs temporal weighting and reverse-direction loss.

**LLM-generated goals for GCRL**
- [ELLM](https://arxiv.org/abs/2302.06692) [Abstract, Snippet]: the LLM proposes goals, and reward comes from text similarity to observation descriptions.
- [LMA3](https://arxiv.org/abs/2305.12487) [Abstract]: LLM relabeler and goal generator.
- [IGLU/Crafter hierarchy](https://arxiv.org/abs/2407.09287) and [SuperIgor](https://arxiv.org/abs/2604.20601) [Abstract]: LLM plans executed by a goal-conditioned RL agent.
- [SayCan](https://arxiv.org/abs/2204.01691) [Abstract, Snippet]: LLM probability times a TD-trained affordance value. It is a precedent for multiplying likelihood and value, the same structure as Retrospex and Best-of-Q.
- [GVL](https://arxiv.org/abs/2411.04549) and [VITA](https://arxiv.org/abs/2506.10085) [Abstract]: VLMs used as zero-shot value estimators.

### Inferences
- Countdown goals avoid most of this literature's problems. The goal is an integer checked exactly, so ambiguity and relabeler noise disappear. What remains is that the goal sits inside the prompt, so the state is not independent of it, which classic UVFA factorization assumes (see `tmd_qrl_online.md`).
- The intermediate-competence result on goals agrees with SEC's advantage-peak argument in the earlier notes.

### Gaps
- Most entries here were read at abstract level. I did not extract comparisons of text encoders (CLIP, SBERT, learned), and found no head-to-head study through searching.
- UVFA with text encoders specifically got thin results. The "universal value function + language" query returned 3 records.

## Pitfalls and limits by family, and stated open problems

### Takeaway
Each family has one main reported pitfall: pooled metrics that measure difficulty (probes), shaping amplification under GRPO (values), non-temporal "contrastive" objectives and retrieval-versus-ranking confusion (contrastive), token-count labels (progress), and representation change without decoded benefit (latent). Authors' open problems cluster on token-level credit, causality, and transfer between tasks and models.

### Cited Findings
**Pitfalls**

| Family | Pitfall | Source |
|---|---|---|
| Probes | Pooled AUROC measures task difficulty; under 0.07% of pairs compare the same task | [2610.05572](https://arxiv.org/abs/2610.05572), [2609.03436](https://arxiv.org/abs/2609.03436) |
| Probes | Decodable without being a usable steering direction | [2610.25464](https://arxiv.org/abs/2610.25464), [2605.09502](https://arxiv.org/abs/2605.09502) |
| Probes | Per-model; weak transfer (MATH to ARC 0.54–0.55) | [2605.09502](https://arxiv.org/abs/2605.09502), [2511.06209](https://arxiv.org/abs/2511.06209), [2504.05419](https://arxiv.org/abs/2504.05419) |
| Probes | Trained-label design changes what the probe ranks | [2610.22046](https://arxiv.org/abs/2610.22046) |
| Prefix labels | Copying terminal failure to prefixes mislabels valid early steps | [2605.08715](https://arxiv.org/abs/2605.08715) [Snippet], [2610.17633](https://arxiv.org/abs/2610.17633) |
| Critics | PPO critic collapses to group mean | [2605.29782](https://arxiv.org/abs/2605.29782) |
| Critics | Response-dependent features bias gradients without cross-rollout | [2605.07579](https://arxiv.org/abs/2605.07579) |
| Critics | Prompted LLM values fail at depth or overestimate | [2309.17179](https://arxiv.org/abs/2309.17179) [Snippet], [2505.18098](https://arxiv.org/abs/2505.18098) |
| Shaping | Std normalization amplifies shaping in all-fail groups, regardless of λ | [2607.21273](https://arxiv.org/abs/2607.21273) |
| Shaping | Metric choice can make it worse than binary (Euclidean) | [2602.09375](https://arxiv.org/abs/2602.09375) |
| Shaping | Invariance claims fail once normalized or policy-dependent | [2610.00388](https://arxiv.org/abs/2610.00388), [2607.21273](https://arxiv.org/abs/2607.21273) |
| Shaping | Language reward shaping slower than pure RL | [2305.16621](https://arxiv.org/abs/2305.16621) |
| Distance | Success-only context; dead ends unaddressed | [2610.00388](https://arxiv.org/abs/2610.00388) |
| Distance | Failed terminal state is not a true goal | [2609.32634](https://arxiv.org/abs/2609.32634) |
| Contrastive | Retrieval AUC does not imply action ranking | [2607.27422](https://arxiv.org/abs/2607.27422) |
| Contrastive | Shared goal needs temporal weighting | [2604.27472](https://arxiv.org/abs/2604.27472) |
| Contrastive | Spurious features constant within a trajectory | [2508.13113](https://arxiv.org/abs/2508.13113) |
| Progress | Label tracks tokens; degrades above training lengths | [2506.23274](https://arxiv.org/abs/2506.23274) |
| Latent | Text lacks a conditional center; collapse | [2607.23531](https://arxiv.org/abs/2607.23531) |
| Latent | Geometry changes without decoded gain | [2605.15394](https://arxiv.org/abs/2605.15394) |
| World models | Near chance on unseen domains; needs candidate pool | [2602.04557](https://arxiv.org/abs/2602.04557) |
| Evaluation | Placebo signals match real ones | [2607.21273](https://arxiv.org/abs/2607.21273) |

**Stated open problems**
- **Token-level credit:** POISE lists token-level credit, judge rewards and agentic tasks ([2605.07579](https://arxiv.org/abs/2605.07579)). Hista notes no method reaches the MCS@3 ceiling ([2605.29782](https://arxiv.org/abs/2605.29782)).
- **Q in policy RL:** Nath et al. name it directly, along with better inference goals and disentangling Q from reward, and iterating reward-model retraining ([2407.13887](https://arxiv.org/abs/2407.13887)).
- **Causal tests:** nonlinear geometry ([2610.25464](https://arxiv.org/abs/2610.25464)); masking and resampling interventions ([2511.14773](https://arxiv.org/abs/2511.14773)); steering for coding agents ([2607.05188](https://arxiv.org/abs/2607.05188)).
- **Training from probes:** RL from probe feedback untested ([2605.09502](https://arxiv.org/abs/2605.09502)); step importance not yet used to fine-tune ([2604.18307](https://arxiv.org/abs/2604.18307)).
- **Remaining steps as RL reward:** suggested by [LeanProgress](https://arxiv.org/abs/2502.17925) [Snippet].
- **Dead ends and failure handling (a stated limitation):** [T2SPO](https://arxiv.org/abs/2610.00388).
- **Contextual SRs:** [2605.24585](https://arxiv.org/abs/2605.24585).
- **Text-compatible JEPA objectives:** distributional, contrastive or mixture ([2607.23531](https://arxiv.org/abs/2607.23531)); coupling metrics that make geometry decoder-visible ([2605.15394](https://arxiv.org/abs/2605.15394)).
- **Scope limits authors flag rather than state as open problems:** stronger pre-generation baselines and non-math domains ([2609.03436](https://arxiv.org/abs/2609.03436)); other model families and domains ([2610.22046](https://arxiv.org/abs/2610.22046)).
- **Uncertainty-aware planning:** listed by [2605.28842](https://arxiv.org/abs/2605.28842), though I distrust that paper's other claims.
- **Goal generality:** task-specific critics and data needs ([2505.18098](https://arxiv.org/abs/2505.18098), earlier pass).

### Inferences
**Suggested order for the reader's project (my reasoning, untested)**
1. **Measure first.** Run the within-prompt probe test above on Countdown rollouts at equation boundaries, for example from the Qwen3-0.6B runs. I did not check which rollouts are saved, and intermediate equations need a parser (see `tmd_qrl_online.md`). It needs no training changes, and it decides whether later steps are worth doing.
2. **Fix the normalizer before any shaping.** Log the all-fail group share and the shaping share of within-group spread. Try mean-only normalization as its own arm first, since Dark Room's mean-only arm alone was about level with baseline.
3. **Try a Numca-style abstract state as the baseline.** Hista's Numca averages final rewards over rollouts sharing numeric milestones ([2605.29782](https://arxiv.org/abs/2605.29782)), and Countdown's reached values fit that exactly. Its reported weakness, reliance on numeric patterns, does not apply here. This also tests state merging without any learned critic.
4. **Then add a goal-aware potential.** Use a LaPha-style distance to verified solutions, comparing symmetric and asymmetric heads at equation boundaries, with PACK=1 and multiple seeds. Include a shuffled-signal placebo arm, which the Dark Room result makes necessary.
5. **Keep critic use in selection if steps 1–4 are weak.** Selection among rollouts or candidates has the best evidence.

**Trust notes**
- Most evidence here is 2026 preprints, frequently single-seed or few-seed, and I did not check any results independently.
- I would give the most weight to the studies with preregistration or explicit controls ([2610.05572](https://arxiv.org/abs/2610.05572), [2609.03436](https://arxiv.org/abs/2609.03436), [2607.21273](https://arxiv.org/abs/2607.21273), [2605.15394](https://arxiv.org/abs/2605.15394)), though these are also unreviewed.

### Gaps
- Open problems for [Abstract] and [Snippet] entries were not collected.
- PF-RL's limitations appendix fell outside the text I could read. T-JEPA's multi-seed appendix was also not available.
