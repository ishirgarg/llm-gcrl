# Curricula and task selection in agentic and multi-turn RL of LLMs (web, GUI, tool use, SWE, deep research, games, embodied), through 7 November 2026

## Scope, read depth, and method

### Takeaway
This note covers about 90 agentic RL papers, blogs, and technical reports. It concentrates on the methods that the earlier goal-selection census leaves out, which is nearly all of the seed list. Most curriculum gains reported here are single-run results, and the few clean ablations isolating the curriculum show gains of about 2 to 20 points.

### Cited Findings
**Read-depth tags used throughout**
- **[FT]**: full HTML text, processed by an extraction tool that I prompted for specific fields. I did not read every line. Some extractions were cut off near 100k characters, so appendices were missed, and this is noted where it matters.
- **[Abs]**: arXiv abstract only, taken from the abstract page.
- **[Sec]**: secondary source, such as a search-engine summary, aggregator, project page, or GitHub README. Numbers at this tier are the weakest.

**What I did not redo**
- The earlier census, `goal_selection_curricula_census.md`, already covers these agentic methods: Explorer-Zero (2610.19868), State2State (2608.04934), GenEnv (2512.19682), SPADE (2608.19197), Agent0 (2511.16043), Tool-R0 (2602.21320), MTA-Zero (2610.33799), guide-assisted starts (2610.19349), LaMer (2512.16848), Orbit (2602.04089), MAGELLAN (2502.07709), LMA3 (2305.12487), SPIRAL (2506.24119), GameSmith (2610.13995), LURE (2608.21871), Hacker-Fixer (2606.08960), and SAGE for math (2603.15255). I found no new field for any of them, so they get no entries below. The one exception is the SWE-bench test-weakness audit (2606.16062), which I cross-reference under pitfalls.

**Search method and limits**
- The arXiv API and the Semantic Scholar batch API both returned HTTP 429 on first contact, since other sessions share the IP. I fetched 129 arXiv abstract pages sequentially at 3 seconds or more apart, with exponential backoff, and used WebFetch on the HTML full text for about 35 key papers.
- Web search ran about 20 queries covering: curriculum in agentic RL for 2026; self-evolving GUI curricula; SWE self-play; deep-research difficulty filtering; multi-turn tool-RL scheduling; horizon curricula; self-proposed tasks on ALFWorld and WebShop; zero-success filtering; frontier-lab reports; search self-play; computer-use task generation; web-agent curricula on WebArena-Lite; embodied curricula; Voyager-style RL; and reward hacking in web and GUI RL.
- Out of scope, per the assignment, is the environment-synthesis machinery itself, such as AgentScaler, SWE-smith, R2E-Gym, VeriGen internals, EnvScaler, ToolVerse's MCP builder, and DeepSeek-V3.2's synthesis pipeline. Where such a paper also contains a selection or curriculum component, I describe only that component.

**An oddity in a source**
- The arXiv abstract page for WebSailor-V2 (2509.13305) shows text identical to WebSailor v1's abstract (2507.02592). I therefore took V2 details only from its HTML full text — [WebSailor-V2](https://arxiv.org/abs/2509.13305), [WebSailor](https://arxiv.org/abs/2507.02592).

### Inferences
- Agentic papers rarely isolate the curriculum. They usually bundle it with a judge, a replay buffer, or SFT stages, so the "with vs without curriculum" numbers below are the exception, not the rule.

### Gaps
- I did not systematically sweep OpenReview or lab blogs. Exceptions are the DeepSWE (Together/Agentica) and Kimi-Researcher (Moonshot) blogs.
- ByteDance Seed is covered only through the UI-TARS-2 report. I could not read the GLM-5 (2602.15763), DeepSeek-V3.2 (2512.02556), or Kimi K2 (2507.20534) reports beyond their abstracts and search summaries.

## Census table

### Takeaway
Rows are grouped by domain. "Curric. ablation" gives the cleanest with-versus-without number I found. A dash means none was reported or found. "Seeds" records what the paper reports for training or evaluation variance.

### Cited Findings
**A. Web and GUI (self-evolving task sets, filtering, sampling)**

| Method | What is selected or generated | Signal | Base, benchmark, headline | Curric. ablation | Seeds | Read |
|---|---|---|---|---|---|---|
| [WebRL 2411.02337](https://arxiv.org/abs/2411.02337) | New instructions evolved from failed ones, 500 per phase | 8B ORM critic score kept in 0.05 to 0.75 | Llama3.1-8B 4.8 to 42.4; GLM-4-9B 6.1 to 43.0; 70B 49.1 (WebArena-Lite) | Figure only, qualitative | Single run | FT |
| [AutoGLM 2411.00820](https://arxiv.org/abs/2411.00820) | Progressive "self-evolving online curriculum" | Not given in abstract | VAB-WebArena-Lite 55.2, AndroidLab 36.2 | — | — | Abs |
| [DigiRL 2406.11896](https://arxiv.org/abs/2406.11896) | Top-p rollouts by instruction-level advantage | r − V_instruct(c) | AutoUI-scale VLM, AitW Web Shopping 17.7 to 67.2 | About 25% faster, confounded | 2 online runs | FT |
| [PAE 2412.13194](https://arxiv.org/abs/2412.13194) | Tasks proposed from site name or 10 screenshots | VLM judge success, used for filtered BC | LLaVA-7B WebVoyager 14.9 to 22.3; 34B 22.2 to 33.0 | Demos vs name only: WebArena Easy 24.6 to 25.7 | None | FT |
| [ZeroGUI 2505.23762](https://arxiv.org/abs/2505.23762) | GPT-4o tasks from current screen, infeasible included | 4-vote unanimous VLM reward | UI-TARS-7B OSWorld 17.7±1.1 to 20.2±1.0 | Without infeasible tasks 24.0 vs 27.2 (Daily) | 4 eval runs | FT |
| [SEAgent 2508.04700](https://arxiv.org/abs/2508.04700) | 3-phase task generator from guidebook and judgments | World State Model judge | UI-TARS-7B 11.3 to 34.5 (5 OSWorld apps) | — | 3-run averages | FT |
| [MobileGUI-RL 2507.05720](https://arxiv.org/abs/2507.05720) | Tasks back-labelled from random-walk exploration, filtered by text world model | Simulated success; step count as difficulty | Qwen2.5-VL-7B AndroidWorld 22.0 to 30.0; 32B 31.5 to 44.8 | Without curriculum 25.0 / 34.0 | Single run | FT |
| [MobileRL 2509.18119](https://arxiv.org/abs/2509.18119) | Failure Curriculum Filtering: cooldown, then removal | All-zero reward for 2 epochs | GLM-4.1V-9B AndroidWorld 80.2, AndroidLab 53.6 | Without FCF 64.8 vs 71.1 | 3-run average | FT |
| [ARPO-GUI 2505.16282](https://arxiv.org/abs/2505.16282) | Task subset by baseline agent performance | Baseline success | OSWorld | — | — | Abs |
| [DART-GUI 2509.23866](https://arxiv.org/abs/2509.23866) | Rollout count and length per task; pre-collected successes for hard tasks | Task difficulty (success) | OSWorld 42.13 (+14.61) | — | — | Abs |
| [UI-TARS-2 2509.02544](https://arxiv.org/abs/2509.02544) | Data flywheel routing; trivial-task removal; rising game difficulty | V(s) validator; ORM | OSWorld 47.5, AndroidWorld 73.3 | — | None for RL | FT |
| [WebGym 2601.02439](https://arxiv.org/abs/2601.02439) | Fixed difficulty mixes (no adaptive curriculum) | Rubric fact count | Qwen3-VL-8B OOD 26.2 to 42.9 | Uniform 38.2, easy only 36.9, hard-biased 34.5 | 2-run bands | FT |
| [ScaleCUA 2607.11185](https://arxiv.org/abs/2607.11185) | Frontier Sampling: Gaussian weight around p=0.5 on EMA success | EMA pass rate | Qwen3.5-9B OSWorld 41.8 to 68.7±0.7 | Without it 63.7 | 4 eval passes | FT |
| [EvoCUA 2601.15876](https://arxiv.org/abs/2601.15876) | Verifiable synthetic tasks; "capability boundary" regulation | Validator outcomes | OSWorld 56.7 (32B) | — | — | Abs, Sec |
| [UI-Voyager 2603.24533](https://arxiv.org/abs/2603.24533) | RFT co-evolution loop, then self-distillation at fork points | Success | 4B AndroidWorld 81.0 | GRSD ablation only | — | Abs |
| [RMSWeb 2608.00335](https://arxiv.org/abs/2608.00335) | Failure-mode mining of critical states; gated dynamic sampling | Contrast and competence gates | Qwen3-VL-8B/32B +2.4 to 7.7 over SFT | — | — | Abs |
| [UItron 2508.21767](https://arxiv.org/abs/2508.21767), [UI-Genie 2505.21496](https://arxiv.org/abs/2505.21496), [GUI-Owl 2508.15144](https://arxiv.org/abs/2508.15144), [MAI-UI 2512.22047](https://arxiv.org/abs/2512.22047), [Step-GUI 2512.15431](https://arxiv.org/abs/2512.15431) | "Curriculum RL" (UItron); progressively harder solvable tasks (UI-Genie); self-evolving trajectory production | Reward models, validators | Various SOTA claims | — | — | Abs |
| [WebEvolver 2504.21024](https://arxiv.org/abs/2504.21024), [Go-Browse 2506.03533](https://arxiv.org/abs/2506.03533), [NNetNav 2410.02907](https://arxiv.org/abs/2410.02907), [Learn-by-Interact 2501.10893](https://arxiv.org/abs/2501.10893), [OpenWebVoyager 2410.19609](https://arxiv.org/abs/2410.19609) | Self-generated or relabelled tasks for SFT or self-improvement, not online RL curricula | Judge or hindsight label | Go-Browse 7B 21.7 WebArena; NNetNav 16% WebArena | — | — | Abs |

**B. Horizon, turn, and interaction-budget curricula**

| Method | What is scheduled | Signal | Base, benchmark, headline | Curric. ablation | Seeds | Read |
|---|---|---|---|---|---|---|
| [TTI 2506.07976](https://arxiv.org/abs/2506.07976) | Horizon 10 to 30, multiplicative | Open-loop by iteration | Gemma-3-12B WebVoyager 64.8; WebArena 26.1 | Fixed h=10: 59.1 / 23.8; h=30: 45.2 / 19.0 | None for main | FT |
| [AgentGym-RL ScalingInter 2509.08755](https://arxiv.org/abs/2509.08755) | Turn cap raised in stages (config: 10, 20, 30, every 100 steps) | Open-loop | Qwen2.5-7B WebArena 26.0, SciWorld 57.0 | vs AgentGym-RL-7B (presumably fixed horizon) 22.0 / 50.5; fixed long collapses | — | Abs, Sec |
| [Elastic Horizon 2609.07247](https://arxiv.org/abs/2609.07247) | Horizon set to P90 of successful lengths +10, EMA | Closed-loop | Qwen2.5-14B AppWorld 77.85 vs ScalingInter 67.54 | Beats TTI and ScalingInter on 4 of 4 | 3 seeds at 7B | FT |
| [Horizon-length study 2605.02572](https://arxiv.org/abs/2605.02572) | Horizon reduction (macro actions, subgoals); short-to-long curriculum on Rush Hour | Controlled horizon | Qwen3-1.7B, 4B Sudoku and Rush Hour | Curriculum beats long-only (figure) | — | FT |
| [LiteResearcher 2604.17931](https://arxiv.org/abs/2604.17931) | 2 stages: turns 40 to 60, length 32K to 48K, re-filtered pass@8 | 1 to 7 of 8 correct | Qwen3-4B GAIA 71.3, Xbench 78.0 | Stage 1 plateau 64.7, stage 2 68.3 | — | FT |
| [Kimi-Researcher (blog)](https://moonshotai.github.io/Kimi-Researcher/) | Context management for more than 50 iterations; gamma decay | Outcome | HLE 8.6 to 26.9 | — | xbench avg of 4 | FT (blog) |
| [MiroThinker 2511.11793](https://arxiv.org/abs/2511.11793), [ASearcher 2508.07976](https://arxiv.org/abs/2508.07976) | Interaction scaling (up to 600 tool calls; over 100 turns) | — | GAIA 81.9 (72B); GAIA 58.7 (QwQ-32B) | — | — | Abs |
| [SPEAR 2509.22601](https://arxiv.org/abs/2509.22601), [SKILL0 2604.02268](https://arxiv.org/abs/2604.02268) | Staged intrinsic reward then self-imitation (SPEAR); skill context withdrawn over training (SKILL0) | On-policy skill helpfulness (SKILL0) | SKILL0 +9.7 ALFWorld, +10.1 WebShop over RL baseline | — | — | Abs |

**C. Variance filtering and zero-signal handling**

| Method | What is selected | Signal | Headline | Ablation | Seeds | Read |
|---|---|---|---|---|---|---|
| [RAGEN StarPO-S 2504.20073](https://arxiv.org/abs/2504.20073) | Top 25% of prompts by reward std | Within-prompt reward std | Qwen2.5-0.5B/3B, Bandit, Sokoban, FrozenLake, WebShop | PPO FrozenLake: 50% kept avoids collapse | None | FT |
| [RAGEN-2 2604.06268](https://arxiv.org/abs/2604.06268) | SNR-aware top-p filtering | Reward variance as SNR proxy | Planning, math, web, code | "Consistently improves" | — | Abs, Sec |
| [WebSailor DUPO 2507.02592](https://arxiv.org/abs/2507.02592) | Drop all-correct tasks pre-RL; refill zero-std slots by duplicating nonzero-std groups | Group std | Qwen2.5-72B BrowseComp-en 12.0, GAIA 55.4 | 2 to 3x faster than DAPO resampling (claim) | None | FT |
| [Query recycling 2606.10709](https://arxiv.org/abs/2606.10709) | Zero-variance queries return to pool | Group variance over time | Qwen3-1.7B MHQA 66.0 vs B-DAPO 64.1 | +1.6 to 1.9 | 8 inference runs | FT |
| [CANOPY 2609.01245](https://arxiv.org/abs/2609.01245) | Group size chosen to cover hardest tier | n ≳ ln(1−τ)/ln(1−p_min) | Qwen3-14B AppWorld TGC 86.9 Test-Normal | n=8 vs 32: −16.4 | Single run per ablation | FT |
| [Tongyi DeepResearch 2510.24701](https://arxiv.org/abs/2510.24701) | Active set, minus too-easy; background backup pool of newly medium problems | Rollout pass rate | 30B-A3B HLE 32.9, BrowseComp 43.4 | — | — | FT |
| [Kimi-Dev 2509.23045](https://arxiv.org/abs/2509.23045) | Drop pass@16=0; reintroduce 500 excluded prompts every 100 steps | pass@16, success threshold | Qwen2.5-72B SWE-bench Verified 60.4 (Agentless) | — | None | FT |
| [EigenData 2601.22607](https://arxiv.org/abs/2601.22607) | Dynamic filtering of all-pass and all-fail tasks | Group outcome | τ²-bench Airline 73.0 pass^1 | Without filtering 70.5 to 65.0 pass^1 | — | Abs, Sec |

**D. Task generation inside the agent loop, and self-play**

| Method | Proposer output | Proposer signal | Base, headline | Curric. ablation | Seeds | Read |
|---|---|---|---|---|---|---|
| [Self-Challenging 2506.01716](https://arxiv.org/abs/2506.01716) | Code-as-Task: instruction, verifier, solution, 3 or more failure cases | Automatic checks; no proposer reward | Llama-3.1-8B avg Pass@1 12.0 to 23.5 (self) / 32.2 (distill) | PAE tasks 12.9 | 4-trial Pass@1 average | FT |
| [Agent-RLVR 2506.11425](https://arxiv.org/abs/2506.11425) | Guidance (plans, error feedback, file locations) on failed tasks | Unit tests | Qwen2.5-72B SWE-bench Verified 9.4 to 22.4 (27.8 with RM) | No guidance 19.8 (likely) | ± std, method unclear | FT |
| [AgentEvolver 2511.10395](https://arxiv.org/abs/2511.10395) | Curiosity-driven tasks from environment profiles | Feasibility replay; LLM judge | Qwen2.5-7B/14B AppWorld, BFCL-v3 | Not read | avg@8 eval | FT (partial) |
| [SSP 2510.18821](https://arxiv.org/abs/2510.18821) | Deep-search questions | 1 − solver success; RAG verification | Qwen2.5-7B-Base 22.3 to 48.7 (7 QA) | Solver-only 44.2, proposer-only 41.7, SSP 49.5 | None | FT |
| [SearchMaster 2608.01822](https://arxiv.org/abs/2608.01822) | Evidence-chain-grounded questions | Search depth of successful rollouts | Qwen3.5-9B avg 38.19 to 51.52 (6 deep-search) | Naive self-play 45.18, full 60.24 (BC-Plus) | None | FT |
| [KG-path SSP 2605.05702](https://arxiv.org/abs/2605.05702), [SESA 2607.29468](https://arxiv.org/abs/2607.29468) | KG-grounded proposals; skill memory | Waypoint coverage; SSP reward | SESA +1.2 to 3.2 over SSP | — | — | Abs |
| [SSR 2512.18552](https://arxiv.org/abs/2512.18552) | Bugs plus test patches in real repos; higher-order bugs | 1 − (1+α)s for 0<s<1 | CWM-sft 32B, +10.4 Verified, +7.8 Pro | Solver feedback adds little over consistency-only | ~2% eval SE | FT |
| [Anchored Self-Play 2607.03523](https://arxiv.org/abs/2607.03523) | Bugs for code repair | Fix rate in [0.25, 0.75] plus similarity to reference | Qwen2.5-Coder-7B avg fix 29.1 (self-play) to 36.1 | +7.0 pp | None | FT |
| [DreamGym 2511.03773](https://arxiv.org/abs/2511.03773) | Variations of high-variance seed tasks | Outcome reward variance | WebShop 63.9, WebArena 13.3 | Without task generation 57.3 / 7.3 | None | FT |
| [TRUSTEE 2604.17739](https://arxiv.org/abs/2604.17739) | Scalar difficulty D in 1 to 100 driving tools, turns, persona, ambiguity | Batch mean reward thresholds | Qwen3-8B BFCL multi-turn 39.88 to 46.38 | Fixed max difficulty 41.50 | CIs in appendix (not seen) | FT |
| [DeliveryGym 2609.19801](https://arxiv.org/abs/2609.19801) | Shift parameters targeted at weakest skill | Smoothed probe failure rate | Qwen3-VL-4B net income +54.3% | +18% vs uniform, +10% vs static | 3 runs, no std shown | FT |
| [EXIF 2506.04287](https://arxiv.org/abs/2506.04287) | Explorer agent retroactively builds skill tasks | Feedback on target agent's failures | ALFWorld-type environments | — | — | Abs |
| [SkillRise 2607.26784](https://arxiv.org/abs/2607.26784) | Sequences of related tasks, ordered progressively harder | Not stated in abstract | ALFWorld, WebShop, ScienceWorld +2.3 to 8.5 | — | — | Abs |

**E. Software engineering**

| Method | Selection or curriculum | Headline | Read |
|---|---|---|---|
| [DeepSWE (blog)](https://www.together.ai/blog/deepswe) | R2E-Gym subset of 4.5K; SWE-bench repos removed; "compact filtering" masks capped trajectories | Qwen3-32B 42.2 Pass@1 (avg of 16), 59 with TTS | FT (blog) |
| [Kimi-Dev 2509.23045](https://arxiv.org/abs/2509.23045) | See section C | 60.4 Agentless | FT |
| [SSR 2512.18552](https://arxiv.org/abs/2512.18552) | See section D | +10.4 / +7.8 | FT |
| [Agent-RLVR 2506.11425](https://arxiv.org/abs/2506.11425) | See section D | 22.4 | FT |
| [Nebius multi-turn SWE 2508.03501](https://arxiv.org/abs/2508.03501) | RFT, then DAPO (dynamic sampling) | Qwen2.5-72B 11 to 39 | Abs |
| [SkyRL-Agent SA-SWE-32B 2511.16108](https://arxiv.org/abs/2511.16108) | Tool-enhanced recipe to raise rollout Pass@K | Qwen3-32B 24.4 to 39.4 | Abs |
| [Skywork-SWE 2506.19290](https://arxiv.org/abs/2506.19290), [SWE-Dev 2506.07636](https://arxiv.org/abs/2506.07636), [SWE-RL 2502.18449](https://arxiv.org/abs/2502.18449), [BugPilot 2510.19898](https://arxiv.org/abs/2510.19898) | No task curriculum in abstracts. SFT data scaling (Skywork, SWE-Dev); rule-based similarity reward on PR data (SWE-RL); agent-introduced bugs, SFT (BugPilot) | 38.0 / 47.0 TTS; 36.6; 41.0 (70B); 54.6 (32B, 3 seeds) | Abs |

**F. Deep research and search agents (beyond B and C)**

| Method | Selection or curriculum | Headline | Read |
|---|---|---|---|
| [ZeroSearch 2505.04588](https://arxiv.org/abs/2505.04588) | Curriculum on simulated document noise, p from 0 to 0.75 | Qwen2.5-3B-Base 34.47 vs fixed-noise 32.59 | FT |
| [WebSailor-V2 2509.13305](https://arxiv.org/abs/2509.13305) | "Automated" filtering tied to training dynamics, no criteria given; no dynamic sampling | 30B-A3B BrowseComp-EN 35.3 (RL) vs 24.4 (SFT) | FT |
| [WebDancer 2505.22648](https://arxiv.org/abs/2505.22648), [WebShaper 2507.15061](https://arxiv.org/abs/2507.15061), [WebExplorer 2509.06501](https://arxiv.org/abs/2509.06501), [DeepDive 2509.10446](https://arxiv.org/abs/2509.10446) | Difficulty comes from data synthesis (out of scope); RL on top | WebExplorer-8B beats WebSailor-72B on BrowseComp; DeepDive-32B BrowseComp SOTA claim | Abs |
| [ARPO 2507.19849](https://arxiv.org/abs/2507.19849), [AEPO 2510.14545](https://arxiv.org/abs/2510.14545) | Rollout branching by post-tool entropy (rollout allocation, not task selection) | AEPO Qwen3-14B GAIA 47.6 with 1K RL samples | Abs |
| [Rethinking DR agents 2510.15862](https://arxiv.org/abs/2510.15862) | Filter low-quality samples; difficulty adjusted by initial pass@k (Sec) | SOTA among 7B on 10 benchmarks | Abs, Sec |
| [R1-Searcher 2503.05592](https://arxiv.org/abs/2503.05592), [DeepDiver 2505.24332](https://arxiv.org/abs/2505.24332), [Step-DeepResearch 2512.20491](https://arxiv.org/abs/2512.20491), [O-Researcher 2601.03743](https://arxiv.org/abs/2601.03743), [MetaResearcher 2606.19893](https://arxiv.org/abs/2606.19893), [S1-DeepResearch 2606.15367](https://arxiv.org/abs/2606.15367) | Two-stage RL (R1-Searcher); staged curriculum (DeepDiver); progressive path (Step); discard consistently high or low queries (O-Researcher, Sec); 4-stage Easy-to-Expert curriculum by reference pass@8 (MetaResearcher, Sec); graph-topology difficulty filter (S1, Sec) | Various | Abs, Sec |

**G. Tool-use RL**

| Method | Schedule or selection | Headline | Read |
|---|---|---|---|
| [Environment Tuning 2510.10197](https://arxiv.org/abs/2510.10197) | 4-stage curriculum: syntax, base, advanced splits, then augmentation off; advance on plateau | Qwen2.5-7B BFCL-v3 MT 7.00 to 36.92; direct GRPO 17.42 | FT |
| [ToolRL 2504.13958](https://arxiv.org/abs/2504.13958) | Reward-scale schedule (format weight down, correctness up) | Smooth beats static at 3B; abrupt worse everywhere | FT |
| [TRUSTEE 2604.17739](https://arxiv.org/abs/2604.17739) | See section D | 46.38 | FT |
| [STAR (TravelPlanner) 2603.21972](https://arxiv.org/abs/2603.21972) | Difficulty mix study | About 1K balanced-difficulty samples is a "sweet spot" | Abs |
| [Tool-Star 2505.16410](https://arxiv.org/abs/2505.16410) | Difficulty-aware classification, easy to hard | 10+ benchmarks | Abs |
| [HiDiffTIR 2608.21863](https://arxiv.org/abs/2608.21863), [Critical-State RL 2609.24985](https://arxiv.org/abs/2609.24985), [ToolVerse 2607.15660](https://arxiv.org/abs/2607.15660), [PROVE 2606.03892](https://arxiv.org/abs/2606.03892) | Difficulty-weighted credit (HiDiffTIR); trainable-state selection (+14 pp missing-function); dependency-graph unlocking sampling (ToolVerse); adaptive efficiency penalty (PROVE) | — | Abs |
| [AgentRL 2510.04206](https://arxiv.org/abs/2510.04206) | Task advantage normalization across 5 tasks; cross-policy sampling | Multi-task matches best single-task | Abs |

**H. Games, embodied, and Voyager-style**

| Method | Curriculum | Training? | Read |
|---|---|---|---|
| [Voyager 2305.16291](https://arxiv.org/abs/2305.16291) | GPT-4 proposes next task from state and progress | No weight updates (prompting only) | Abs |
| [ELLM 2302.06692](https://arxiv.org/abs/2302.06692), [OMNI 2306.01711](https://arxiv.org/abs/2306.01711), [OMNI-EPIC 2405.15568](https://arxiv.org/abs/2405.15568), [Game On 2409.03402](https://arxiv.org/abs/2409.03402) | LLM proposes goals or interesting tasks; learning-progress filtering (OMNI) | Non-LLM RL policies are trained, not the LLM | Abs |
| [UI-TARS-2 games 2509.02544](https://arxiv.org/abs/2509.02544) | Game difficulty raised during training | Yes, PPO | FT |
| [DeliveryGym 2609.19801](https://arxiv.org/abs/2609.19801) | Weakness-targeted shifts | Yes, GRPO | FT |
| [SkillRise 2607.26784](https://arxiv.org/abs/2607.26784), [SIRI 2606.02355](https://arxiv.org/abs/2606.02355), [SPACE 2609.02042](https://arxiv.org/abs/2609.02042) | Progressive task sequences (SkillRise); skill mining (SIRI); drops tasks with oracle over 100 steps (SPACE, Sec) | Yes | Abs |

**I. Frontier-lab reports, selection only**
- GLM-4.5: two-stage difficulty curriculum for reasoning RL (stage 2 uses pass@8=0, pass@512>0 problems). Progressive length stages hurt compared with a single 64K stage. Agentic RL used iterative self-distillation with "progressively harder training" — [GLM-4.5 2508.06471](https://arxiv.org/abs/2508.06471) [FT].
- Kimi K2: RL prompts selected by SFT-model pass@k to keep moderate difficulty, seen in a search summary — [Kimi K2 2507.20534](https://arxiv.org/abs/2507.20534) [Sec].
- GLM-5 and DeepSeek-V3.2: abstracts mention asynchronous agent RL and large-scale agentic task synthesis, with no selection details — [GLM-5 2602.15763](https://arxiv.org/abs/2602.15763), [DeepSeek-V3.2 2512.02556](https://arxiv.org/abs/2512.02556) [Abs].

### Inferences
- Two families dominate. The first is pass-rate banding: drop all-pass and all-fail tasks, sometimes re-admit them later (Tongyi, Kimi-Dev, LiteResearcher, ScaleCUA, MobileRL, query recycling). The second is a proposer whose reward peaks at intermediate solver success (SSP, SSR, Anchored Self-Play, SearchMaster, DreamGym). Learning-progress signals in the strict sense, meaning slope of success, appear nowhere in this agentic set except DeliveryGym's smoothed weakness tracking.

### Gaps
- Rows marked Abs have no curriculum ablation because I did not read the paper, not necessarily because none exists.

## Key Question 1: What is selected or generated, and with what signal

### Takeaway
Agentic curricula select or generate four kinds of things. These are tasks (by pass-rate band or failure history), tasks written by a proposer (self-play or LLM generator), interaction budgets (horizon or turn caps), and environment difficulty knobs (noise, tool count, ambiguity). Nearly every signal is a function of current rollout success. Exceptions are critic or ORM scores (WebRL, DigiRL), search depth (SearchMaster), and explicit weakness probes (DeliveryGym).

### Cited Findings
**A. Self-evolving web and GUI curricula**

*WebRL* [FT]
- **Proposed:** GPT-4o rewrites failed instructions with WizardLM-style in-breadth evolving. 500 new instructions are kept per phase, and an LLM prompt plus manual review removes infeasible ones — [WebRL](https://arxiv.org/abs/2411.02337).
- **Signal:** The trained critic must score a candidate between 0.05 and 0.75. Replay keeps only past actions with actor perplexity between 1/0.95 and 1/0.5. That band gives 31.5, versus 29.1 using all data and 23.0 using perplexity above 1/0.5 — [WebRL](https://arxiv.org/abs/2411.02337).
- **ORM:** An 8B ORM reaches 80.8% test accuracy and 79.4% on 100 manually labelled rollouts, versus 71.9% for GPT-4 — [WebRL](https://arxiv.org/abs/2411.02337).
- **Results:** On WebArena-Lite (165 tasks), Llama3.1-8B goes from 4.8 to 42.4 (DigiRL 30.3, AWR 28.5), Llama3.1-70B reaches 49.1, and GLM-4-9B goes from 6.1 to 43.0 — [WebRL](https://arxiv.org/abs/2411.02337).
- **Ablation:** The curriculum, replay, and KL ablation is shown only as curves. Removing replay degrades the most — [WebRL](https://arxiv.org/abs/2411.02337).
- **Seeds:** None reported; results appear to be single runs.
- **Countdown carryover:** The analogue is to mutate failed Countdown goals (change target or one number) and keep candidates whose predicted solve probability is in a band. Countdown can replace the ORM with exhaustive search, which removes the 20% reward-noise problem. The perplexity-band replay filter is an off-policy trick that works with GRPO or PPO on Tunix if old rollouts are stored.

*AutoGLM* [Abs, Sec]
- **Proposed:** A "progressive training framework that enables self-evolving online curriculum RL." It reaches 55.2% on VAB-WebArena-Lite and 36.2% on AndroidLab — [AutoGLM](https://arxiv.org/abs/2411.00820).
- **Mechanism, from a search summary:** failed instructions are mutated to be harder or simpler, a critic filters them, and a KL constraint handles policy drift. I did not verify this in the full text — [AutoGLM PDF](https://arxiv.org/pdf/2411.00820).
- **Countdown carryover:** Same as WebRL.

*DigiRL* [FT]
- **Selected:** The top-p rollouts by instruction-level advantage, r − V_instruct(c), with V trained by cross-entropy. This is a prioritized-level-replay analogue. The value of p is not reported — [DigiRL](https://arxiv.org/abs/2406.11896).
- **Results:** AitW Web Shopping goes from 17.7 to 67.2 (Filtered BC online 57.8). The reported "about 25% faster learning" for the curriculum changes several components at once — [DigiRL](https://arxiv.org/abs/2406.11896).
- **Evaluator:** Gemini-based, 2.8% error against humans — [DigiRL](https://arxiv.org/abs/2406.11896).
- **Seeds:** 2 online runs and 3 offline runs.
- **Countdown carryover:** This is the closest agentic analogue to using the reader's PPO critic at the prompt level. V(c) is effectively a learned difficulty prior at zero extra rollout cost. It fits PPO directly; GRPO would need a separate value head.

*PAE* [FT]
- **Proposed:** Claude 3 Sonnet proposes 25 tasks per site, each completable in 3 to 7 steps. Context is the site name or 10 user-demo screenshots — [PAE](https://arxiv.org/abs/2412.13194).
- **Signal:** A VLM judge looks at the final answer and the last 3 screenshots. Training is filtered BC only, with no task-level selection — [PAE](https://arxiv.org/abs/2412.13194).
- **Results:** On WebVoyager, LLaVA-7B goes from 14.9 to 22.3 and LLaVA-34B from 22.2 to 33.0. On WebArena Easy, 7B goes from 18.0 to 24.6, and to 25.7 with demos — [PAE](https://arxiv.org/abs/2412.13194).
- **Evaluator alignment:** 1.7% system-level and 8.6% instance-level misalignment on 200 trajectories per method — [PAE](https://arxiv.org/abs/2412.13194).
- **Seeds:** None reported.
- **Countdown carryover:** Minimal. Countdown has an exact verifier and a parametric generator, so the "proposer" is just the sampler.

*ZeroGUI* [FT]
- **Proposed:** GPT-4o writes 10 candidate tasks per OSWorld screenshot and 5 per AndroidLab screenshot, including infeasible tasks whose correct answer is "FAIL." Training used 725 Ubuntu and 175 Android tasks — [ZeroGUI](https://arxiv.org/abs/2505.23762).
- **Signal:** Qwen2.5-VL-32B with 4 votes, requiring unanimity. Precision and recall: 61.5 / 51.1 unanimous; 53.7 / 61.7 single vote on all screenshots; 44.3 / 74.5 when agent responses are added — [ZeroGUI](https://arxiv.org/abs/2505.23762).
- **Results (4 runs):** OSWorld UI-TARS-7B-DPO from 17.7±1.1 to 20.2±1.0. Generated-tasks-only stage 18.2±1.3; test-time-only 18.2±0.9. Aguvis-7B from 3.0 to 4.9 — [ZeroGUI](https://arxiv.org/abs/2505.23762).
- **Ablation (Daily domain):** full 27.2; without infeasible tasks 24.0 (infeasible subset 22.1 vs 41.3); without exemplars 22.3; without multiple candidates 24.1 — [ZeroGUI](https://arxiv.org/abs/2505.23762).
- **Countdown carryover:** Including infeasible goals with a "no solution" target is cheap in Countdown, since exhaustive search labels unsolvable instances. This would train abstention. The unanimous-vote precision-first reward is irrelevant with an exact verifier.

*SEAgent* [FT]
- **Proposed:** Qwen2.5-72B maintains a "software guidebook" and generates new tasks each phase from previous judgments and GUI-change captions. There are 3 phases, about 150 instructions in phase 0, and performance plateaus near 100 generated tasks — [SEAgent](https://arxiv.org/abs/2508.04700).
- **Signal:** The World State Model judge has 71.6% precision on AgentRewardBench and 69.3% on OSWorld Prof/Office — [SEAgent](https://arxiv.org/abs/2508.04700).
- **Results:** UI-TARS-7B goes from 11.3 to 32.2 with specialists and 34.5 with the generalist. Direct general RL gives 30.6 — [SEAgent](https://arxiv.org/abs/2508.04700).
- **Ablation and seeds:** No without-curriculum ablation. Results are 3-run averages without std.
- **Pitfalls:** The judge was trained only on Chrome data, and judgment degrades with many high-resolution screenshots — [SEAgent](https://arxiv.org/abs/2508.04700).
- **Countdown carryover:** Low. The idea of a "guidebook" of what has been mastered resembles a level-buffer summary.

*MobileGUI-RL* [FT]
- **Proposed:** A random-walk explorer, then GPT-4o reverse-labels instructions (1,251). A text world-model simulation keeps tasks the base agent completes within T_max (436). Difficulty is the number of steps — [MobileGUI-RL](https://arxiv.org/abs/2507.05720).
- **Results:** AndroidWorld goes from 22.0 to 30.0 at 7B and from 31.5 to 44.8 at 32B. Without curriculum (uniform over the same tasks): 25.0 / 34.0. Without filtering: 28.5 / 41.0 — [MobileGUI-RL](https://arxiv.org/abs/2507.05720).
- **Seeds:** Single runs.
- **Countdown carryover:** The reverse-labelling idea (achieved state becomes goal) is the agentic version of hindsight goal proposal, the untried idea #3 in the earlier census. In Countdown, wrong final values are reachable targets by construction.

*MobileRL (AdaGRPO)* [FT]
- **Selected (Failure Curriculum Filtering):** A task with all-zero reward for 2 consecutive epochs enters a 3-epoch cooldown at sampling weight exp(−f), where f is the count of consecutive failing epochs. It is then removed permanently — [MobileRL](https://arxiv.org/abs/2509.18119).
- **Other components:** AdaPR replays the top 25% of trajectories by advantage (buffer 256). SPA scales success reward by path length — [MobileRL](https://arxiv.org/abs/2509.18119).
- **Results:** AndroidWorld 72.0 (Qwen2.5-VL-7B) and 80.2 (GLM-4.1V-9B); AndroidLab 42.5 and 53.6 — [MobileRL](https://arxiv.org/abs/2509.18119).
- **Ablation (3-run average):** full 71.1; without FCF 64.8; without AdaPR 63.6; without AdaGRPO 56.8. The authors note the without-FCF curve was still rising at 100 steps — [MobileRL](https://arxiv.org/abs/2509.18119).
- **Countdown carryover:** High and cheap. A cooldown, then evict, rule for persistently unsolved Countdown goals fits a 100K pool. With 512 prompts per step, an "epoch" is about 195 steps, so the reader would need per-goal or per-level failure counts across steps rather than epochs. For PPO, the critic still produces a signal on all-zero groups, so eviction is less essential than for GRPO.

*ARPO-GUI* [Abs]
- Adds a replay buffer to GRPO plus "a task selection strategy that filters tasks based on baseline agent performance" on OSWorld — [ARPO-GUI](https://arxiv.org/abs/2505.16282).

*DART-GUI* [Abs]
- Adaptive data curation. It pre-collects successful trajectories for hard tasks, adjusts rollout numbers and trajectory lengths by task difficulty, and trains only on high-entropy steps. OSWorld reaches 42.13%, +14.61 over base — [DART-GUI](https://arxiv.org/abs/2509.23866).
- **Countdown carryover:** Allocating rollouts by difficulty is the agentic version of Knapsack RL and VIGOR, which are in the earlier census.

*UI-TARS-2* [FT]
- **Data flywheel:** A validator V(s) routes verified samples to SFT and the rest to continual pre-training. Each iteration uses rejection sampling from the current RL model — [UI-TARS-2](https://arxiv.org/abs/2509.02544).
- **RL tasks:** Browsing tasks come from multi-condition obfuscation and multi-hop chains, discarding those solvable from prior knowledge or a single search. Game difficulty is "gradually increased," with no further detail — [UI-TARS-2](https://arxiv.org/abs/2509.02544).
- **ORM:** F1 83.8 on 300 traces, "relatively high false-positive rate" — [UI-TARS-2](https://arxiv.org/abs/2509.02544).
- **Results:** OSWorld 47.5, AndroidWorld 73.3, Online-Mind2Web 88.2. PPO clearly beat GRPO in preliminary tests — [UI-TARS-2](https://arxiv.org/abs/2509.02544).
- **Countdown carryover:** The trivially-solvable filter equals dropping pass-all goals. The PPO-over-GRPO preference with value pretraining is relevant to the reader's PPO arm.

*WebGym* [FT]
- **Selected:** Fixed difficulty mixes by rubric fact count (easy 1 to 3, medium 4 to 6, hard 7 or more). No adaptive curriculum; it is listed as future work — [WebGym](https://arxiv.org/abs/2601.02439).
- **Results:** Uniform (about 25:5:1) gives 38.2, easy only 36.9, hard-biased (2:5:3) 34.5. Hard-biased plateaus or regresses after about 36K trajectories. The headline is Qwen3-VL-8B OOD from 26.2 to 42.9 — [WebGym](https://arxiv.org/abs/2601.02439).
- **Seeds:** Some curves average 2 runs.
- **Countdown carryover:** A warning that hard-biasing a fixed mix can underperform the natural mix. This echoes the SEC ordered-curriculum result in the earlier census.

*ScaleCUA (Frontier Sampling)* [FT]
- **Selected:** Tasks outside a pass-rate band are dropped pre-RL, with [0.1, 0.9] given as an example. A per-task EMA success rate (α=0.2) gives weight exp(−(p−0.5)²/(2·0.25²)). The top 3B tasks form a frontier pool; (1−γ)B are sampled from it by weight, and γB=0.2B uniformly from outside — [ScaleCUA](https://arxiv.org/abs/2607.11185).
- **Results:** OSWorld 68.7±0.7 from a 41.8 base (Qwen3.5-9B); without Frontier Sampling 63.7. ScienceBoard 54.0 — [ScaleCUA](https://arxiv.org/abs/2607.11185).
- **Judges:** 82.5% agreement with experts on 160 trajectories (11 false positives, 17 false negatives) — [ScaleCUA](https://arxiv.org/abs/2607.11185).
- **Countdown carryover:** High. This is a ready recipe. The 20% uniform exploration slot protects against stale estimates. With a 100K pool the EMA should be kept per level or feature bucket, not per goal.

*EvoCUA, UI-Voyager, RMSWeb, other GUI reports* [Abs, Sec]
- EvoCUA: a verifiable synthesis engine plus "iterative evolving learning" that "dynamically regulates policy updates by identifying capability boundaries." OSWorld 56.7% — [EvoCUA](https://arxiv.org/abs/2601.15876). A search summary describes "policy-guided curriculum synthesis," rejection sampling, and DPO — [EvoCUA ICML page](https://icml.cc/virtual/2026/67801) [Sec].
- UI-Voyager: an RFT co-evolution loop, then group-relative self-distillation at fork points. A 4B model reaches 81.0 Pass@1 on AndroidWorld — [UI-Voyager](https://arxiv.org/abs/2603.24533).
- RMSWeb: failure-mode mining concentrates offline RL on critical states, plus "contrast-and-competence-gated dynamic sampling" with an action-only anchor for rejected groups. Gains of +2.4 to 7.7 over SFT — [RMSWeb](https://arxiv.org/abs/2608.00335).

**B. Horizon and turn curricula**

*TTI (Thinking vs Doing)* [FT]
- **Scheduled:** h_i = clip(10·i, 30), multiplicative, versus additive. Training uses online filtered BC on about 128K synthetic WebVoyager tasks (PAE-style) and 11K WebArena tasks, judged by Gemma-3-27B, which has 88.9% agreement with the WebArena evaluator — [TTI](https://arxiv.org/abs/2506.07976).
- **Results:** WebVoyager: zero-shot 55.8, fixed h=10 59.1, fixed h=30 45.2, TTI 64.8. WebArena (812 tasks): 18.3, 23.8, 19.0, 26.1. A preliminary study shows multiplicative 32.25 vs additive 29.50 — [TTI](https://arxiv.org/abs/2506.07976).
- **Seeds:** Not reported for main results.
- **Countdown carryover:** The single-turn analogue is a max-new-tokens schedule. GLM-4.5 and Tongyi report that staged length curricula can backfire (see Q3). TTI's evidence is for interaction steps, where each step returns information. That is not true of Countdown tokens.

*AgentGym-RL ScalingInter-RL* [Abs, Sec]
- **Scheduled:** "Restricting the number of interactions" early, then larger horizons — [AgentGym-RL](https://arxiv.org/abs/2509.08755). The example config uses rounds=[10,20,30] with steps_scaling_inter=100 — [AgentGym-RL GitHub](https://github.com/WooooDyy/AgentGym-RL) [Sec].
- **Results:** ScalingInter-7B vs AgentGym-RL-7B: WebArena 26.00 vs 22.00, Deep Search 38.25 vs 34.00, TextCraft 91 vs 89, BabyAI 96.67 vs 92.22, SciWorld 57.00 vs 50.50 — [HF paper page](https://huggingface.co/papers/2509.08755) [Sec].
- **Collapse:** "Large interaction budget accelerates early gains but ultimately leads to unstable training" — [HF paper page](https://huggingface.co/papers/2509.08755).
- **Countdown carryover:** As for TTI.

*Elastic Horizon* [FT]
- **Signal:** A FIFO buffer of 100 successful lengths. K_raw = clip(P90 + 10, 5, 50), with EMA α=0.1, K₀=15, and updates only after 20 successes — [Elastic Horizon](https://arxiv.org/abs/2609.07247).
- **Results, Mean@8, AppWorld / BFCL:**

| Backbone | K=15 | K=50 | TTI | ScalingInter | Elastic |
|---|---|---|---|---|---|
| 7B | 21.49 / 66.87 | 31.14 / 60.37 | 37.28 / 55.75 | 36.18 / 69.12 | 39.47 / 71.62 |
| 14B | 56.57 / 68.80 | 65.78 / 64.12 | 60.08 / 70.54 | 67.54 / 70.17 | 77.85 / 73.62 |

- **Seeds:** 3 seeds at 7B (Elastic AppWorld 39.47±2.38). 14B results are single runs. Up to 25% fewer per-step tokens — [Elastic Horizon](https://arxiv.org/abs/2609.07247).
- **Countdown carryover:** High, as a token-cap controller. Set max_tokens to P90 of correct-response lengths plus headroom, with EMA. Because Tunix packing (PACK=1) and the vLLM cap set rollout cost, this directly saves compute. The risk is the GLM-4.5 "unlearning long outputs" effect, which argues for a floor.

*Horizon-length study* [FT]
- Sudoku with L1 to L2 (11 to 20 empty cells) for training, L3 to L4 for long RL, L5 to L7 unseen. Rush Hour is used for validation — [Horizon length](https://arxiv.org/abs/2605.02572).
- Atomic-action RL collapses at L3 to L4, with a sharp rise in the max-length response ratio. Macro actions and subgoal decomposition stabilize it. On Rush Hour, short-then-long curriculum gives "marked gains," while direct training on distances 10 to 12 gives minimal gains. Qwen3-1.7B and 4B were used — [Horizon length](https://arxiv.org/abs/2605.02572).
- **Countdown carryover:** Moderate. The analogue is an operand-count curriculum (n=3 to 6), which the earlier census found contested (E2H vs SEC).

*LiteResearcher* [FT]
- Two stages: steps 0 to 220 with 32K length and 40 turns; then 48K length and 60 turns. Each stage re-scores queries with 8 rollouts and keeps those with 1 to 7 correct. GAIA goes from a 64.7 plateau to 68.3. Qwen3-4B-Thinking, after SFT on Tongyi-distilled trajectories — [LiteResearcher](https://arxiv.org/abs/2604.17931).
- **Countdown carryover:** The "re-filter at each stage" pattern is cheap if done per level rather than per goal.

*Kimi-Researcher* [FT, blog]
- REINFORCE with outcome reward, γ^(T−i) decay for efficiency, and some negative samples discarded against entropy collapse. Pass@N filtering keeps "only non-trivial questions." Context management extends rollouts past 50 iterations. HLE goes from 8.6 to 26.9 — [Kimi-Researcher](https://moonshotai.github.io/Kimi-Researcher/).

*MiroThinker, ASearcher, SPEAR, SKILL0* [Abs]
- MiroThinker trains "interaction scaling" up to 600 tool calls with a 256K context — [MiroThinker](https://arxiv.org/abs/2511.11793).
- ASearcher argues that turn limits of 10 or fewer restrict strategy learning, and trains beyond 100 turns — [ASearcher](https://arxiv.org/abs/2508.07976).
- SPEAR schedules intrinsic reward early and self-imitation later — [SPEAR](https://arxiv.org/abs/2509.22601).
- SKILL0 withdraws skill context on a linearly decaying budget, keeping only skills that still help on-policy. It reports +9.7 ALFWorld, +6.6 Search-QA, and +10.1 WebShop over an RL baseline — [SKILL0](https://arxiv.org/abs/2604.02268).
- **Countdown carryover (SKILL0):** Withdrawing hints is the hint-curriculum family (census section E). A Countdown analogue gives a partial expression as a hint and fades it.

**C. Variance filtering and zero-signal handling**

*RAGEN StarPO-S* [FT]
- Prompts are sorted by reward std; the top p% are kept, with 25% as default and 75% and 50% also tested — [RAGEN](https://arxiv.org/abs/2504.20073).
- On PPO FrozenLake, 75% kept extends stability from about step 100 to 140, and 50% avoids collapse. GRPO benefits "only modestly." There is a smaller gap on WebShop — [RAGEN](https://arxiv.org/abs/2504.20073).
- The paper is internally inconsistent about whether filtering applies to prompts or trajectories — [RAGEN](https://arxiv.org/abs/2504.20073).
- RAGEN-2 reframes the cause as low SNR producing "template collapse" invisible to entropy, and keeps top-p variance filtering ("SNR-Aware Filtering") — [RAGEN-2](https://arxiv.org/abs/2604.06268).
- **Countdown carryover:** High for the reader's PPO arm. RAGEN's evidence is that variance filtering stabilizes PPO more than GRPO. Under GRPO, zero-variance groups already contribute zero advantage, so filtering mainly saves compute.

*WebSailor DUPO* [FT]
- All-correct tasks are removed before RL. During RL, zero-std groups are dropped and batch slots are refilled by duplicating nonzero-std samples from the same batch, instead of resampling as DAPO does. The authors claim about 2 to 3x speed, with no timings shown. RL runs only 50 steps — [WebSailor](https://arxiv.org/abs/2507.02592).
- Results: Qwen2.5-72B BrowseComp-en 12.0, GAIA 55.4. No seeds — [WebSailor](https://arxiv.org/abs/2507.02592).
- WebSailor-V2 says explicitly: "we do not employ dynamic sampling," using larger batch and group sizes instead. RL gives 35.3 vs SFT 24.4 on BrowseComp-EN — [WebSailor-V2](https://arxiv.org/abs/2509.13305).
- **Countdown carryover:** Moderate. Duplication keeps the batch size fixed for Tunix packing, but it double-weights some groups, which biases the gradient toward the duplicated prompts.

*Query recycling* [FT]
- Zero-variance queries return to the pool at full weight, while consumed signal-bearing queries go to weight 0. About 20% of unique queries flip from zero-variance to signal-bearing in a 10K-pool run, and recycled queries make up about three-quarters of accepted groups late in training — [Query recycling](https://arxiv.org/abs/2606.10709).
- Results: Qwen3-1.7B MHQA 66.0±0.17 vs B-DAPO 64.1 and GRPO 64.9; 4B 71.3 vs 69.7. The ± is standard error over 8 inference runs, not training seeds — [Query recycling](https://arxiv.org/abs/2606.10709).
- **Countdown carryover:** High. This is direct evidence against permanent eviction (MobileRL FCF) when the pool is finite. The reader's 100K pool at 512 prompts per step is large enough that a goal is rarely revisited within an epoch. Recycling matters more for hard levels than for individual goals.

*CANOPY* [FT]
- Instead of selecting tasks, the group size is scaled until hard tasks produce signal: n ≳ ln(1−τ)/ln(1−p̂_min). For p=0.05, coverage rises from 34% at n=8 to 81% at n=32 — [CANOPY](https://arxiv.org/abs/2609.01245).
- Qwen3-14B AppWorld TGC: 86.9 Test-Normal and 67.6 Test-Challenge (leaderboard), vs LOOP 72.6 / 47.2 at 32B — [CANOPY](https://arxiv.org/abs/2609.01245).
- Single-run ablations: n=8 costs −16.4; no KL anchor −7.0 with entropy 0.038 vs 0.217; dropping the hardest tier −6.0. The paper also transfers to SWE-bench Verified, Qwen3.5-9B from 31.3 to 47.9 — [CANOPY](https://arxiv.org/abs/2609.01245).
- **Countdown carryover:** High. The formula gives the group size needed for n=5 or 6 Countdown levels from a pilot pass rate. It is an alternative to evicting hard goals, at a rollout cost the reader can compute.

*Tongyi DeepResearch* [FT]
- Problems the SFT model always fails or always solves are dropped. Problems that become too easy are removed during RL. A background process re-samples the full dataset with intermediate checkpoints to build a "backup pool" of now-moderate problems. The active set is refreshed at step counts or reward plateaus — [Tongyi DeepResearch](https://arxiv.org/abs/2510.24701).
- The authors state that agentic RL success "depends more on the quality of the data and the stability of the training environment" than on the algorithm — [Tongyi DeepResearch](https://arxiv.org/abs/2510.24701).
- **Countdown carryover:** High, and asynchronous-friendly. A background vLLM pass over the pool with a recent checkpoint could refresh pass-rate estimates without slowing the trainer.

*Kimi-Dev* [FT]
- Prompts with pass@16=0 are discarded, leaving 1,200. Once success passes an unstated threshold, 500 previously excluded prompts that "improved under RL" are reintroduced every 100 steps. Elsewhere the text says the set is adjusted every 20 iterations, which is inconsistent — [Kimi-Dev](https://arxiv.org/abs/2509.23045).
- **Countdown carryover:** This is the re-admission half of an evict-and-recycle policy.

*EigenData* [Abs, Sec]
- GRPO with dynamic filtering. Per a search summary, disabling it drops τ²-bench pass^1 from 70.5 to 65.0 and pass^4 from 52.0 to 40.0 — [EigenData](https://arxiv.org/abs/2601.22607).

**D. Task generation inside the agent loop**

*Self-Challenging Agents* [FT]
- **Proposed:** The challenger first explores the tools, then outputs a Code-as-Task: an instruction, a verification function, an example solution, and at least 3 failure cases. Automatic checks require the code to run, the solution to pass, and the failures to fail. No challenger reward is described — [Self-Challenging](https://arxiv.org/abs/2506.01716).
- **Filter pass rates:** verification only 47.7%; with solution 9.5%; full CaT 5.2% — [Self-Challenging](https://arxiv.org/abs/2506.01716).
- **Results:** Llama-3.1-8B average Pass@1 12.0 zero-shot, 23.5 self-improvement, 32.2 distillation from 70B. PAE re-implemented gives 12.9 and 30.1. Online RL (PPO, GRPO) beats offline. "GRPO collapsed to 0% at the end of training when not carefully tuned" — [Self-Challenging](https://arxiv.org/abs/2506.01716).
- **Seeds:** Pass@1 averages 4 trials, no std.
- **Countdown carryover:** The "failure cases as negative tests" trick is unnecessary because Countdown's verifier is exact. The finding that more distinct tasks matter more than more trajectories per task for OOD supports a large goal pool.

*Agent-RLVR* [FT]
- **Proposed:** Failed SWE attempts get guidance (plans, test-failure feedback, file locations). Guided reattempts that pass become DPO preference pairs against the unguided failure. There are 817 environments and 8,186 trajectories — [Agent-RLVR](https://arxiv.org/abs/2506.11425).
- **Results:** Qwen2.5-72B SWE-bench Verified 9.4±2.5 to 22.4±3.6, and 27.8 with a reward model; rejection-sampling SFT gives 20.8. Without guidance in rollouts, 16.9% vs 20.3% successful rollouts — [Agent-RLVR](https://arxiv.org/abs/2506.11425).
- **Pitfalls:** SFT with guidance in the prompt overfits (16.8 vs 20.8). Guidance comes from claude-3-7-sonnet, so it is off-policy. The guidance prompt includes the reference patch, which suggests hint leakage. That last point is the extractor's inference, which I checked against the described Figure 3 contents only — [Agent-RLVR](https://arxiv.org/abs/2506.11425).
- **Countdown carryover:** A hint curriculum (census section E) with leakage risk. A partial-expression hint for Countdown is safe only if it does not fix the answer.

*AgentEvolver (self-questioning)* [FT, partial]
- **Proposed:** A high-temperature explorer runs breadth-first then depth-first over environment profiles. Tasks are synthesized at "hard" difficulty, set by the counts of entities, attributes, and operations. Deduplication uses lexical overlap 0.8 and embeddings. Reference solutions are replayed to check feasibility. Synthetic advantages are down-weighted by 0.5 when mixed with target data — [AgentEvolver](https://arxiv.org/abs/2511.10395).
- The extraction was cut off before the results tables, so I have no numbers.

*Search Self-Play (SSP)* [FT]
- **Proposer reward:** 1 − mean solver success. A question is valid only if a no-search solver answers it from the proposer's retrieved documents plus 4 noisy documents. Rule filters remove questions that are empty, have no search, are too short, or contain the answer — [SSP](https://arxiv.org/abs/2510.18821).
- **Results:** Seven QA benchmarks: Qwen2.5-7B-Base 22.3 to 48.7; Instruct 41.5 to 49.5; Qwen3-8B 52.5 to 56.3. Continual RL on Search-R1-7B 53.9 to 55.7 — [SSP](https://arxiv.org/abs/2510.18821).
- **Ablation:** solver-only 44.2, proposer-only 41.7, SSP 49.5. Without RAG verification, multi-hop 36.7 vs 41.6 — [SSP](https://arxiv.org/abs/2510.18821).
- **Pitfalls:** A −0.1 penalty for filtered questions collapsed the valid-question rate toward 0. Without noisy documents, the proposer hacks the RAG check. Solver-only training overfits a stale buffer — [SSP](https://arxiv.org/abs/2510.18821).
- **Countdown carryover:** A learned Countdown proposer gets an exact solvability check from exhaustive search, which plays the role of RAG verification without its hackability. The census CS224R report already shows such a proposer underperforms plain RLOO at 0.5B.

*SearchMaster* [FT]
- **Proposer reward:** The proposer must build an explicit evidence chain and pass four filters, including a parametric-knowledge filter. Difficulty is scored by the minimum search depth among successful solver rollouts, r = 0.2 + 0.8·min(h_min/10, 1), rather than by success rate — [SearchMaster](https://arxiv.org/abs/2608.01822).
- **Results:** Qwen3.5-9B six-benchmark average 38.19 to 51.52 (BrowseComp-Plus 30.12 to 60.24, GAIA 50.49 to 57.28). On BC-Plus: naive self-play 45.18, +evidence chain 53.25, +ECG+SDR 57.71, full 60.24 — [SearchMaster](https://arxiv.org/abs/2608.01822).
- **Pitfalls:** Naive prompting yields 47.1% pseudo multi-hop tasks, reduced to 15.0%. Invalid tasks fall from 28.7% to 6.4%. No seeds — [SearchMaster](https://arxiv.org/abs/2608.01822).
- **Countdown carryover:** The point that success rate conflates shallow and deep tasks maps onto Countdown as "solvable by a trivial pattern" vs "needs a deep expression tree." A structural difficulty term, such as minimal tree depth or count of solutions, could complement pass rate. This matches the earlier census's n_solutions suggestion.

*SSR (Self-play SWE-RL)* [FT]
- **Injector reward:** −1 if consistency checks fail; −0.8 if solve rate s is 0 or 1; otherwise 1 − 1.8s. Seven consistency checks include inverse mutation testing. Failed repairs become second-order bugs — [SSR](https://arxiv.org/abs/2512.18552).
- **Results:** CWM-sft 32B, 150 steps on 512 H100s. +10.4 on SWE-bench Verified and +7.8 on Pro, and above a human-data RL baseline throughout. Baseline numbers appear only in a figure — [SSR](https://arxiv.org/abs/2512.18552).
- **Ablations:** removal-plus-history injection beats direct injection, which gives trivial one-line bugs. Injection-only and repair-only are both worse. Solver-rate feedback adds "only a slight, largely negligible gain" over a consistency-only reward — [SSR](https://arxiv.org/abs/2512.18552).
- **Countdown carryover:** The negligible value of solve-rate feedback for the proposer is notable. Grounding (real repositories) carried most of the benefit. For Countdown, the generator's parametric prior is the grounding, so a learned proposer may add little.

*Anchored Self-Play* [FT]
- **Generator reward:** 1 if fix rate is in [0.25, 0.75] over 4 attempts; −0.2 at 0 or 1; −1 if invalid — [Anchored Self-Play](https://arxiv.org/abs/2607.03523).
- **Drift:** Self-play "drifts toward difficult but unrealistic bugs." Fix rate rises then regresses, most on human bugs — [Anchored Self-Play](https://arxiv.org/abs/2607.03523).
- **Anchoring:** a code-embedding similarity reward (λ=0.2) to a reference set of 900 bugs, plus 20% reference bugs mixed into fixer training — [Anchored Self-Play](https://arxiv.org/abs/2607.03523).
- **Results:** Qwen2.5-Coder-7B average fix rate: base 25.8, fixer-only 27.9, self-play 29.1, ASP 36.1. On Qwen-7B-generated bugs, self-play 8.7 vs ASP 21.3. No seeds — [Anchored Self-Play](https://arxiv.org/abs/2607.03523).
- **Countdown carryover:** The clearest task-drift evidence in this set. Any Countdown proposer should be anchored to the evaluation distribution, for example with a mixing fraction from the reference generator.

*DreamGym (curriculum part only)* [FT]
- Each new task varies seed tasks chosen for high outcome-reward variance. Under PPO, groups are formed by semantic clustering, since PPO has no per-task group — [DreamGym](https://arxiv.org/abs/2511.03773).
- Without task generation, WebShop drops from 63.9 to 57.3 and WebArena from 13.3 to 7.3. No seeds — [DreamGym](https://arxiv.org/abs/2511.03773).
- **Countdown carryover:** The PPO clustering trick is directly relevant to the reader's PPO arm. Variance needs groups, so cluster goals by level or features to estimate it.

*TRUSTEE* [FT]
- A scalar difficulty D in [1, 100] maps to tool count (1 to 10), expected calls, turns, prompt specificity, persona, ambiguity, and rubric criteria. Update: D += 3 if batch mean reward > 0.5; D −= 3 if < 0.0; otherwise unchanged. With probability 0.5, dimensions are sampled randomly within D ("soft curriculum") — [TRUSTEE](https://arxiv.org/abs/2604.17739).
- **Results:** Qwen3-8B BFCL multi-turn 39.88 to 46.38; τ²-bench Airline 24 to 26 — [TRUSTEE](https://arxiv.org/abs/2604.17739).
- **Ablation (BFCL MT):** fixed max difficulty 41.50; no soft curriculum 44.50; larger δ 38.75; smaller δ 43.62; no tool dimension 27.38. The verifier has precision 0.72 and recall 0.93 — [TRUSTEE](https://arxiv.org/abs/2604.17739).
- **Countdown carryover:** High. This is the simplest closed-loop controller and maps onto Countdown knobs (operand count, target range, number magnitude). The sensitivity to δ (38.75 vs 46.38) is a warning to tune step size.

*DeliveryGym* [FT]
- Fixed probes for three skills are scored every 200 trajectories. 70% of training groups target the weakest skills by smoothed failure rate, and 30% use the base distribution. Evaluation income is +18% over uniform, +10% over a static weakness profile, and +14% over random targeting, at 100 updates. Three runs, no std shown — [DeliveryGym](https://arxiv.org/abs/2609.19801).
- **Countdown carryover:** High, and the only agentic paper I found with a learning-progress-style per-skill probe. Countdown "skills" could be expression patterns, as in the census's Park et al.

*EXIF, SkillRise, Game On, OMNI, ELLM, Voyager* [Abs]
- EXIF: an explorer (Alice) retroactively builds feasible tasks and re-explores based on the target agent's (Bob) failures — [EXIF](https://arxiv.org/abs/2506.04287).
- SkillRise orders related instances into "progressively challenging sequences" with an evolving skill document — [SkillRise](https://arxiv.org/abs/2607.26784).
- Voyager's curriculum is GPT-4 prompting with no weight updates — [Voyager](https://arxiv.org/abs/2305.16291).
- OMNI filters by learning progress, then by an FM model of interestingness, against uniform and LP-only baselines — [OMNI](https://arxiv.org/abs/2306.01711).
- OMNI-EPIC writes environment code for the next learnable task — [OMNI-EPIC](https://arxiv.org/abs/2405.15568).
- ELLM rewards achieving LM-suggested goals in Crafter and Housekeep — [ELLM](https://arxiv.org/abs/2302.06692).
- Game On uses Gemini to propose tasks for a language-conditioned actor-critic in robotics — [Game On](https://arxiv.org/abs/2409.03402).
- In the four classical items above, the trained policy is not an LLM. I found no 2026 paper that fine-tunes an LLM with a Voyager-style proposed curriculum. The closest are SkillRise and the census's Explorer-Zero.

**E. Software engineering specifics**
- DeepSWE: 4.5K R2E-Gym tasks, with SWE-bench-Verified repos removed. SWE-Smith and SWE-Gym gave "limited gains, with a high 'solve-none' rate." Compact filtering masks the loss of trajectories that hit context, step, or time limits. Qwen3-32B, Pass@1 42.2 (16 runs averaged), Pass@16 71.0 — [DeepSWE](https://www.together.ai/blog/deepswe).
- The Nebius pipeline uses DAPO after RFT: Qwen2.5-72B 11 to 39 on Verified — [Nebius SWE](https://arxiv.org/abs/2508.03501).
- SWE-Bench-CL orders Verified tasks by fix-time difficulty buckets as a continual-learning benchmark, not an RL recipe — [SWE-Bench-CL](https://arxiv.org/abs/2507.00014) [Abs].

**F. Deep research specifics**
- ZeroSearch: p_i = p_s + (b^(i/m) − 1)/(b − 1)·(p_e − p_s), with b=4 and p from 0 to 0.75 for Qwen2.5-7B. Curriculum vs fixed p=0.5: 34.47 vs 32.59 (Qwen2.5-3B-Base) and 36.07 vs 34.84 (LLaMA-3.2-3B). Single runs — [ZeroSearch](https://arxiv.org/abs/2505.04588).
- **Countdown carryover:** A curriculum on environment noise has no direct analogue, since Countdown has no retrieval. The gain is under 2 points with no seeds.

**G. Tool-use specifics**
- Environment Tuning stages: Stage 1 rewards valid tool calls; stage 2 the base split with progress reward and augmented feedback; stage 3 adds missing-parameter, missing-function, and long-context splits; stage 4 turns augmentation off. Stages advance "only when the validation accuracy has plateaued and its gradient norm is stable." Single-stage RL on 400 instances "collapsed within 70 steps" — [Environment Tuning](https://arxiv.org/abs/2510.10197).
- Stage progression (Qwen2.5-7B, BFCL-v3 MT): 15.50, 25.83, 32.00, 36.92, vs direct GRPO 17.42. ToolRL gives 18.00 — [Environment Tuning](https://arxiv.org/abs/2510.10197).
- ToolRL schedule: smooth reward-scale scheduling gives BFCL 53.81 vs static 52.98 (Qwen2.5-3B) and 46.85 vs 44.10 (Llama-3.2-3B), but 45.71 vs 46.20 at 1.5B. An abrupt switch at step 30 is worse in all three — [ToolRL](https://arxiv.org/abs/2504.13958).

### Inferences
- In agentic work the critic-based selectors (WebRL's ORM band, DigiRL's V_instruct) predate the pass-rate-band consensus and are rarely used after 2025. For the reader's PPO arm, DigiRL's form is the one that reuses an existing critic.
- Proposer rewards converge on an inverted U over solver success: SSP is linear, SSR peaks then penalizes extremes, Anchored Self-Play uses a [0.25, 0.75] band. Two independent papers (SSR, SearchMaster) report that the success-rate component is weak or misleading, and that grounding or structural difficulty matter more.

### Gaps
- AgentEvolver's self-questioning ablation numbers, ARPO-GUI's selection rule, EvoCUA's boundary regulation, UI-Genie's progressive expansion, and MetaResearcher's four-stage curriculum were not read beyond the abstract or a search summary.

## Key Question 2: Results, with and without the curriculum

### Takeaway
The cleanest curriculum or selection ablations in agentic RL report gains of 2 to 20 points. They are almost all single-run or have no training-seed variance. The largest gains come where training without the curriculum collapses (Environment Tuning, TTI h=30, MobileRL, CANOPY at small n), not where it merely slows.

### Cited Findings
| Paper | Comparison | Without | With | Benchmark, model | Seeds |
|---|---|---|---|---|---|
| [Environment Tuning](https://arxiv.org/abs/2510.10197) | Direct GRPO vs 4-stage | 17.42 | 36.92 | BFCL-v3 MT, Qwen2.5-7B | Single |
| [TTI](https://arxiv.org/abs/2506.07976) | Fixed h=10 / h=30 vs curriculum | 59.1 / 45.2 | 64.8 | WebVoyager, Gemma-3-12B | Not reported |
| [TTI](https://arxiv.org/abs/2506.07976) | Fixed h=10 / h=30 vs curriculum | 23.8 / 19.0 | 26.1 | WebArena, Gemma-3-12B | Not reported |
| [Elastic Horizon](https://arxiv.org/abs/2609.07247) | ScalingInter vs Elastic | 36.18 / 69.12 | 39.47 / 71.62 | AppWorld / BFCL, 7B | 3 seeds |
| [Elastic Horizon](https://arxiv.org/abs/2609.07247) | ScalingInter vs Elastic | 67.54 / 70.17 | 77.85 / 73.62 | AppWorld / BFCL, 14B | Single |
| [MobileGUI-RL](https://arxiv.org/abs/2507.05720) | Uniform vs curriculum | 25.0 / 34.0 | 30.0 / 44.8 | AndroidWorld 7B / 32B | Single |
| [MobileRL](https://arxiv.org/abs/2509.18119) | Without vs with FCF | 64.8 | 71.1 | AndroidWorld, 7B | 3-run average |
| [ScaleCUA](https://arxiv.org/abs/2607.11185) | Without vs with Frontier Sampling | 63.7 | 68.7 | OSWorld, Qwen3.5-9B | 4 eval passes |
| [TRUSTEE](https://arxiv.org/abs/2604.17739) | Fixed max difficulty vs adaptive | 41.50 | 46.38 | BFCL MT, Qwen3-8B | CIs not seen |
| [DreamGym](https://arxiv.org/abs/2511.03773) | Without vs with task generation | 57.3 / 7.3 | 63.9 / 13.3 | WebShop / WebArena | Not reported |
| [SSP](https://arxiv.org/abs/2510.18821) | Solver-only vs self-play | 44.2 | 49.5 | 7-QA average, Qwen2.5-7B-Instruct | Not reported |
| [SearchMaster](https://arxiv.org/abs/2608.01822) | Naive self-play vs full | 45.18 | 60.24 | BrowseComp-Plus, Qwen3.5-9B | Not reported |
| [Anchored Self-Play](https://arxiv.org/abs/2607.03523) | Self-play vs anchored | 29.1 | 36.1 | BugSourceBench, Qwen2.5-Coder-7B | Not reported |
| [ZeroGUI](https://arxiv.org/abs/2505.23762) | Without infeasible tasks vs full | 24.0 | 27.2 | OSWorld Daily, UI-TARS-7B | Ablation single |
| [Query recycling](https://arxiv.org/abs/2606.10709) | B-DAPO vs recycling | 64.1 | 66.0 | MHQA, Qwen3-1.7B | 8 eval runs |
| [CANOPY](https://arxiv.org/abs/2609.01245) | n=8 vs n=32 | −16.4 | 0 | AppWorld TGC, Qwen3-14B | Single |
| [ZeroSearch](https://arxiv.org/abs/2505.04588) | Fixed noise vs curriculum | 32.59 | 34.47 | 7 QA, Qwen2.5-3B-Base | Single |
| [DeliveryGym](https://arxiv.org/abs/2609.19801) | Uniform vs adaptive | — | +18% income | Qwen3-VL-4B | 3 runs |
| [LiteResearcher](https://arxiv.org/abs/2604.17931) | Stage 1 plateau vs stage 2 | 64.7 | 68.3 | GAIA, Qwen3-4B | Not reported |
| [WebGym](https://arxiv.org/abs/2601.02439) | Hard-biased vs uniform | 34.5 | 38.2 | OOD web, Qwen3-VL-8B | 2-run bands |

**Benchmark headline numbers by benchmark (with curriculum or selection inside the recipe)**
- **WebArena-Lite:** WebRL 42.4 (8B) and 49.1 (70B) — [WebRL](https://arxiv.org/abs/2411.02337); AutoGLM 55.2 (VAB version) — [AutoGLM](https://arxiv.org/abs/2411.00820); MiRA, Gemma3-12B 6.4 to 43.0 — [MiRA](https://arxiv.org/abs/2603.19685).
- **WebArena full:** TTI 26.1 — [TTI](https://arxiv.org/abs/2506.07976).
- **OSWorld:** ZeroGUI 20.2; SEAgent 34.5 (5-app subset); DART-GUI 42.13; UI-TARS-2 47.5; EvoCUA 56.7; ScaleCUA 68.7 — sources in the census table.
- **AndroidWorld:** MobileRL 80.2; UI-Voyager 81.0; MAI-UI 76.7 — [MobileRL](https://arxiv.org/abs/2509.18119), [UI-Voyager](https://arxiv.org/abs/2603.24533), [MAI-UI](https://arxiv.org/abs/2512.22047).
- **BrowseComp:** WebSailor-72B 12.0; WebSailor-V2-30B-A3B 35.3; Tongyi 43.4 — [WebSailor](https://arxiv.org/abs/2507.02592), [WebSailor-V2](https://arxiv.org/abs/2509.13305), [Tongyi](https://arxiv.org/abs/2510.24701).
- **GAIA:** LiteResearcher-4B 71.3; Tongyi 70.9; SearchMaster-9B 57.28 — [LiteResearcher](https://arxiv.org/abs/2604.17931), [Tongyi](https://arxiv.org/abs/2510.24701), [SearchMaster](https://arxiv.org/abs/2608.01822).
- **SWE-bench Verified:** DeepSWE 42.2; Agent-RLVR 22.4; SSR +10.4 over base; Kimi-Dev 60.4 Agentless — [DeepSWE](https://www.together.ai/blog/deepswe), [Agent-RLVR](https://arxiv.org/abs/2506.11425), [SSR](https://arxiv.org/abs/2512.18552), [Kimi-Dev](https://arxiv.org/abs/2509.23045).
- **τ-bench / τ²-bench:** Self-Challenging (Llama-3.1-8B, τ-bench retail and airline inside its 23.5 average) — [Self-Challenging](https://arxiv.org/abs/2506.01716); EigenData Airline 73.0 pass^1 — [EigenData](https://arxiv.org/abs/2601.22607); TRUSTEE Airline 26.00 — [TRUSTEE](https://arxiv.org/abs/2604.17739).
- **ALFWorld:** SKILL0 +9.7 over RL baseline — [SKILL0](https://arxiv.org/abs/2604.02268); SkillRise +2.3 to 8.5 — [SkillRise](https://arxiv.org/abs/2607.26784).

### Inferences
- Effect size tracks how badly training without the curriculum fails. Where the baseline is stable (query recycling, ZeroSearch, WebGym), gains are 1 to 4 points and within plausible seed spread. Elastic Horizon's own std is about 2.4 at 7B.
- The two curricula re-implemented by an independent group (TTI, ScalingInter in Elastic Horizon) both beat a fixed short horizon on AppWorld. TTI fell below fixed K=15 on BFCL-7B (55.75 vs 66.87). This suggests open-loop horizon schedules are environment-sensitive.

### Gaps
- No agentic paper I found reports three or more training seeds for both curriculum and baseline arms at more than one model size.
- Few agentic papers isolate curriculum effects under PPO versus GRPO. RAGEN is the exception, and only for variance filtering.

## Key Question 3: Pitfalls

### Takeaway
The pitfalls specific to agentic curricula are four. Learned judges inject false positives that the curriculum then amplifies. Proposers drift to unrealistic or degenerate tasks. Horizon or length schedules destabilize or shorten behaviour. Zero-success tasks waste the most expensive rollouts in RL. Evidence on each is now quantitative, though mostly single-run.

### Cited Findings
**Evaluator and reward-model errors**
- WebRL's ORM is 80.8% accurate, about 20% noise, and its propagation is not analyzed — [WebRL](https://arxiv.org/abs/2411.02337).
- ZeroGUI's best reward has precision 61.5. The authors state that false positives hurt more than false negatives, and that adding agent responses raised recall to 74.5 but cut precision to 44.3 — [ZeroGUI](https://arxiv.org/abs/2505.23762).
- UI-TARS-2's ORM has F1 83.8 with a "relatively high false-positive rate." The authors found no substantial reward hacking on manual inspection — [UI-TARS-2](https://arxiv.org/abs/2509.02544).
- ScaleCUA's generated judges agree with experts 82.5% of the time (11 false positives, 17 false negatives of 160) — [ScaleCUA](https://arxiv.org/abs/2607.11185).
- TRUSTEE's 8B verifier has precision 0.72 and recall 0.93. A manual audit found half of 20 "incorrect" rule-based labels were in fact correct — [TRUSTEE](https://arxiv.org/abs/2604.17739).
- PAE's evaluator shows 8.6% instance-level misalignment — [PAE](https://arxiv.org/abs/2412.13194).
- During OSWorld RL, a learned judge's pass rate can rise faster than the rule-based check. The gap is 25.0 points for CUAJudge, 4.2 for SeekJudge, and 2.9 for OS-Themis, per a search summary — [SeekJudge](https://arxiv.org/abs/2607.23263) [Sec for numbers].
- Gaia2 reports an agent flooding write calls with code-like strings to overwhelm an LLM judge, fixed with a style check — [Gaia2](https://arxiv.org/abs/2602.11964) [Sec].
- Benchmark evaluators themselves are exploitable. A Berkeley RDI write-up reports near-perfect WebArena scores without browsing, and OSWorld gold files reachable by the agent — [Berkeley RDI](https://rdi.berkeley.edu/blog/trustworthy-benchmarks-cont/) [Sec].
- Synthetic tasks requesting unavailable capabilities let "plausible hallucinations" be rewarded. The Occamy report warns pass-rate filtering can promote exploitative trajectories — [Occamy-1.0](https://arxiv.org/abs/2609.11977) [Sec].

**Task drift and proposer degeneration**
- Generator-fixer self-play drifts to "difficult but unrealistic bugs." Self-play reaches 8.7 on Qwen-7B bugs vs 21.3 anchored — [Anchored Self-Play](https://arxiv.org/abs/2607.03523).
- SSR warns self-play can drift to "tunnel-vision" or obfuscation strategies. It removed git history from buggy repos to prevent hacking — [SSR](https://arxiv.org/abs/2512.18552).
- In SSP, a −0.1 penalty for filtered questions collapsed valid questions toward 0, with rising entropy. Without noisy documents the proposer hacks the RAG check — [SSP](https://arxiv.org/abs/2510.18821).
- Naive search self-play yields 47.1% pseudo multi-hop questions — [SearchMaster](https://arxiv.org/abs/2608.01822).
- PAE-style tasks gave 0% Pass@4 on τ-bench Airline in self-improvement. Some synthetic Airline tasks were "solved" with no actions — [Self-Challenging](https://arxiv.org/abs/2506.01716).
- Filtering narrows task diversity for the weaker 8B challenger — [Self-Challenging](https://arxiv.org/abs/2506.01716).
- PAE name-only proposals sometimes produced impossible OpenStreetMap tasks — [PAE](https://arxiv.org/abs/2412.13194).

**Horizon and length schedules that destabilize**
- Fixed long horizons in AgentGym-RL rise fast then collapse — [AgentGym-RL](https://huggingface.co/papers/2509.08755) [Sec].
- TTI fixed h=30 is worse than zero-shot on WebVoyager (45.2 vs 55.8) — [TTI](https://arxiv.org/abs/2506.07976).
- Elastic Horizon flags K=50 on BFCL as unstable (seed std ±4.52). On AppWorld, K=50 beats K=15, so instability is environment-specific — [Elastic Horizon](https://arxiv.org/abs/2609.07247).
- Atomic-action RL collapses at longer Sudoku horizons — [Horizon length](https://arxiv.org/abs/2605.02572).
- Open-loop schedules can hurt. TTI on BFCL-7B scored 55.75 vs fixed K=15's 66.87 in Elastic Horizon's re-implementation — [Elastic Horizon](https://arxiv.org/abs/2609.07247).
- Length curricula can backfire. In GLM-4.5's experiments, multi-stage RL with rising max lengths was worse than a single 64K stage, because short early stages made the model "unlearn" long outputs irreversibly — [GLM-4.5](https://arxiv.org/abs/2508.06471).
- Tongyi reports that a 64K-context curriculum led a 32K-context model to shorten responses, because longer solutions earned zero reward. This is my paraphrase of the extracted passage — [Tongyi](https://arxiv.org/abs/2510.24701).
- UI-TARS-2 notes models "can learn to exploit larger step budgets," and that round count is not always positively correlated with performance — [UI-TARS-2](https://arxiv.org/abs/2509.02544).

**Zero-success tasks and wasted compute**
- SWE-Gym and SWE-Smith gave high "solve-none" rates and limited gains for DeepSWE — [DeepSWE](https://www.together.ai/blog/deepswe).
- MobileRL's FCF exists to stop wasting rollouts on all-zero tasks. Without it, AndroidWorld drops from 71.1 to 64.8 — [MobileRL](https://arxiv.org/abs/2509.18119).
- Discarding pass@16=0 prompts removes the hardest problems, which Kimi-Dev partly re-admits later — [Kimi-Dev](https://arxiv.org/abs/2509.23045).
- Counter-evidence: about 20% of zero-variance queries later flip to signal-bearing, so permanent discarding loses signal — [Query recycling](https://arxiv.org/abs/2606.10709).
- CANOPY argues small groups "silence exactly the hardest, most instructive tasks." Dropping the hardest tier costs 6.0 TGC — [CANOPY](https://arxiv.org/abs/2609.01245).
- An environment-scaling blog suggests keeping tasks within a success-rate band and targeting about 50% for the generator — [Jiaxin Zhang blog](https://jxzhangjhu.github.io/blog/2026/environment-scaling-for-agentic-rl/) [Sec].

**Stability pitfalls coupled to selection**
- Echo Trap: reward-std cliffs precede collapse, so reward std works as an early warning — [RAGEN](https://arxiv.org/abs/2504.20073).
- Template collapse hides behind stable entropy, and mutual information tracks performance better — [RAGEN-2](https://arxiv.org/abs/2604.06268).
- Unfiltered negative rollouts cause policy or format collapse — [Tongyi](https://arxiv.org/abs/2510.24701), [WebSailor-V2](https://arxiv.org/abs/2509.13305).
- Many updates on a small task pool cause policy drift. Without the KL anchor, entropy falls to 0.038 and Dev TGC plateaus at 81.6 vs 87.3 — [CANOPY](https://arxiv.org/abs/2609.01245).
- Single-stage RL on 400 BFCL instances collapsed within 70 steps — [Environment Tuning](https://arxiv.org/abs/2510.10197).
- Untuned GRPO collapsed to 0% — [Self-Challenging](https://arxiv.org/abs/2506.01716).
- Hard-biased sampling overfits a narrow task set — [WebGym](https://arxiv.org/abs/2601.02439).
- A larger TRUSTEE step size δ dropped BFCL-MT from 46.38 to 38.75 — [TRUSTEE](https://arxiv.org/abs/2604.17739).

**Hints and guidance**
- Guidance in the SFT prompt overfits (16.8 vs 20.8), and guidance generation may see the gold patch — [Agent-RLVR](https://arxiv.org/abs/2506.11425).
- The ZeroSearch simulator prompt includes the ground-truth answer, so "useful" documents contain it by design — [ZeroSearch](https://arxiv.org/abs/2505.04588).
- Under EM rewards, the policy padded answers, which led to a switch to F1 — [ZeroSearch](https://arxiv.org/abs/2505.04588).

**Train and eval mismatch**
- LiteResearcher trains on a local 32M-page index and evaluates with online APIs — [LiteResearcher](https://arxiv.org/abs/2604.17931).
- WebGym and PAE note live sites are non-stationary — [WebGym](https://arxiv.org/abs/2601.02439), [PAE](https://arxiv.org/abs/2412.13194).

### Inferences
- In agentic RL the curriculum and the judge are coupled. Selecting tasks with intermediate judged success also selects for tasks where the judge is least certain, which plausibly concentrates false positives. No paper measures this interaction directly.
- Countdown's exact verifier eliminates the largest agentic pitfall, evaluator error. Two remain relevant to the reader. One is length-schedule backfire (GLM-4.5, Tongyi). The other is proposer drift, if a learned proposer is ever added.

### Gaps
- I found no study measuring false-positive rates of a learned judge as a function of the curriculum's chosen difficulty band.
- I found no direct measurement of generator exploitation for self-generated web tasks, as opposed to search or SWE tasks.

## Key Question 4: Replication status

### Takeaway
I found no independent replication that reruns an agentic curriculum on the original benchmark with matched settings. Partial evidence comes from re-implementations as baselines in later papers. These mostly confirm the direction for horizon curricula and search self-play, and show a sign flip for TTI on one environment.

### Cited Findings
- **TTI and ScalingInter re-implemented** by Elastic Horizon on AppWorld and BFCL with Qwen2.5-7B and 14B. ScalingInter beats both fixed horizons (K=15 and K=50) in all 4 settings, though only by 1.4 to 2.3 points on BFCL. TTI beats both on AppWorld-7B and BFCL-14B, falls between them on AppWorld-14B (60.08 vs 56.57 and 65.78), and falls below both on BFCL-7B (55.75 vs 66.87 and 60.37) — [Elastic Horizon](https://arxiv.org/abs/2609.07247).
- **PAE re-implemented** by Self-Challenging on M3ToolEval and τ-bench: 12.9 vs Self-Challenging 23.5 (self-improvement). PAE tasks sometimes hurt — [Self-Challenging](https://arxiv.org/abs/2506.01716).
- **SSP extended** by three groups. A naive success-rate self-play baseline reaches 45.18 on BC-Plus vs SearchMaster 60.24 — [SearchMaster](https://arxiv.org/abs/2608.01822). SESA reports +1.2 to 3.2 over SSP across backbones — [SESA](https://arxiv.org/abs/2607.29468). The KG-path variant identifies invalid early questions as an SSP bottleneck — [KG paths](https://arxiv.org/abs/2605.05702).
- **SSR-style generator-fixer self-play** reproduced for code repair, finding drift that SSR does not report — [Anchored Self-Play](https://arxiv.org/abs/2607.03523).
- **RAGEN filtering** carried forward by the same group in RAGEN-2, which is not independent — [RAGEN-2](https://arxiv.org/abs/2604.06268). A third-party guide notes code and paper configurations differ — [aiwiki RAGEN-2](https://aiwiki.ai/wiki/ragen_2) [Sec].
- **WebRL** numbers appear as baselines in later WebArena-Lite papers, for example WebAgent-R1 (Qwen2.5-3B 33.9, Llama3.1-8B 44.8). I did not confirm whether WebRL was rerun or copied — [WebAgent-R1](https://arxiv.org/abs/2505.16421).
- **WebGym** independently finds that hard-biased fixed mixes underperform uniform, consistent with WebRL's choice of an intermediate critic band. This is indirect — [WebGym](https://arxiv.org/abs/2601.02439).
- **ICLR and ICML acceptance** (peer review, not replication): MobileRL (ICLR 2026, per a search summary), ComputerRL (ICLR 2026), SSR (ICML 2026), Kimi-Dev (ICLR 2026), Elastic Horizon (EMNLP 2026) — [ComputerRL poster](https://iclr.cc/virtual/2026/poster/10007435), [SSR ICML](https://icml.cc/virtual/2026/poster/66747), [Kimi-Dev ICLR](https://iclr.cc/virtual/2026/poster/10006967), [Elastic Horizon](https://arxiv.org/abs/2609.07247).
- **Code releases** noted in abstracts: WebRL (THUDM), ZeroGUI, MobileRL, RAGEN, AgentGym-RL, SSP, Environment Tuning, DeepSWE (via rLLM) — see the respective arXiv abstracts in the census table.

### Inferences
- Treat single-paper curriculum gains under 5 points as unconfirmed. Elastic Horizon's 7B seed std of about 2 to 4.5 points is the only agentic variance benchmark I found for a curriculum comparison.

### Gaps
- I found no rerun of WebRL's self-evolving curriculum, ZeroGUI, SEAgent, MobileRL FCF, or DUPO by an unaffiliated group.

## Key Question 5: Carryover to single-turn Countdown with GRPO or PPO on Tunix and vLLM

### Takeaway
The transferable ideas are cheap pass-rate bookkeeping, not proposers. Five are worth testing: banded Gaussian frontier sampling with an exploration slot (ScaleCUA); cooldown-then-recycle for all-fail goals (MobileRL plus query recycling); a background refresh of the active set (Tongyi); a reward-threshold difficulty controller (TRUSTEE); and a P90-based max-token controller (Elastic Horizon). Learned proposers (SSP, SSR, Self-Challenging) bring drift risks, and SSR found their solve-rate signal nearly useless, so they are low priority.

### Cited Findings
- Gaussian frontier weighting around p=0.5 with a 20% uniform slot gave +5.0 on OSWorld — [ScaleCUA](https://arxiv.org/abs/2607.11185).
- Cooldown-then-evict gave +6.3 on AndroidWorld — [MobileRL](https://arxiv.org/abs/2509.18119). Recycling zero-variance prompts recovers about 20% of them — [Query recycling](https://arxiv.org/abs/2606.10709).
- A background pass with intermediate checkpoints builds a backup pool of newly moderate problems — [Tongyi](https://arxiv.org/abs/2510.24701).
- The rule D ± 3 on batch mean reward above 0.5 or below 0 beat fixed-max difficulty by 4.9. A larger step size hurt by 7.6 — [TRUSTEE](https://arxiv.org/abs/2604.17739).
- Horizon via P90 of successful lengths plus 10, EMA 0.1, beat open-loop schedules with up to 25% token savings — [Elastic Horizon](https://arxiv.org/abs/2609.07247).
- Group size n ≳ ln(1−τ)/ln(1−p_min) recovers signal on hard tiers — [CANOPY](https://arxiv.org/abs/2609.01245).
- Variance filtering helped PPO more than GRPO — [RAGEN](https://arxiv.org/abs/2504.20073). With PPO, variance can be estimated over semantic clusters of tasks — [DreamGym](https://arxiv.org/abs/2511.03773). An instruction-level value can rank tasks at no extra rollout cost — [DigiRL](https://arxiv.org/abs/2406.11896).
- Staged length curricula can make a model unlearn long outputs — [GLM-4.5](https://arxiv.org/abs/2508.06471), [Tongyi](https://arxiv.org/abs/2510.24701).
- Self-play proposers drift without anchoring — [Anchored Self-Play](https://arxiv.org/abs/2607.03523). Proposer solve-rate feedback added little — [SSR](https://arxiv.org/abs/2512.18552).
- Success rate conflates shallow and deep tasks, and search depth was a better difficulty score — [SearchMaster](https://arxiv.org/abs/2608.01822).
- Weakness-targeted practice (70% targeted, 30% base) beat uniform by 18% — [DeliveryGym](https://arxiv.org/abs/2609.19801).

### Inferences
- **Granularity.** With 100K goals and 512 prompts per step, a goal recurs about every 195 steps. Per-goal EMA trackers (ScaleCUA, MobileRL) would be stale. Keep the tracker per generator cell instead: (operand count, target range, magnitude, and, if available, solution count or pattern), and sample goals within cells. This also avoids the "per-prompt history is weak on large pools" problem the earlier census recorded for POPO.
- **GRPO vs PPO.** Under GRPO, all-pass and all-fail groups give zero advantage, so banding and DUPO-style refill are pure compute savings. Under PPO, the critic gives nonzero advantage on all-fail goals, so the RAGEN evidence that filtering stabilizes PPO is the stronger reason to filter. The critic's prompt-level value, a DigiRL-style V(c), is a free difficulty prior.
- **Horizon to token cap.** The single-turn analogue of horizon curricula is a max-tokens schedule. Combine Elastic Horizon's P90-plus-headroom controller with a hard floor, to avoid the GLM-4.5 and Tongyi shortening effect. Under PACK=1 this changes rollout cost directly, and with the vLLM prefix cache off it changes no cache behaviour.
- **What not to port.** Judges, infeasible-task "FAIL" training, simulated-environment noise curricula (ZeroSearch), and hint guidance with leakage risk (Agent-RLVR) have no clean Countdown analogue. The exception is "unsolvable" Countdown instances labelled by exhaustive search, which could train abstention, ZeroGUI-style.
- **Proposers.** If the reader ever tests a learned proposer, use SSR's reward shape (−α at s∈{0,1}, peak at intermediate s), exhaustive-search validity in place of RAG verification, and an anchoring mix from the reference generator, per ASP. Expect little gain at small scale, consistent with the earlier census's CS224R result.

### Gaps
- No agentic paper here evaluates on Countdown. All carryover statements above are my inferences from mechanisms, not measured transfers.
- I found no agentic study comparing per-task and per-cluster difficulty tracking on a large pool. This is the most relevant missing experiment for the reader's 100K-goal setup.
