# Unsupervised online RL for web agents: a map of the literature and the ideas

Prepared 23 November 2026. The goal behind it: drop a small open model (about 1–8B) into an arbitrary website with no human tasks or labels, and have it explore, set its own goals and learn to navigate the site, do tasks on it, and act as an assistant for it.

**Sources.** This map draws on three search passes run on 23 November 2026, which covered about 150 papers through mid-November 2026. Almost every arXiv ID was checked against arXiv for title match. Most numbers come from abstracts or the arXiv HTML; a minority come from full-text reads. It also draws on two earlier briefs: *Self play and unsupervised GCRL handoff* and *Token MDP state abstraction brief*. Items marked **[U]** are unverified (a search snippet, a secondary source, or an ID that could not be checked). Numbers are the papers' own. Almost no paper in this area reports training seeds, so treat any single-run gain under about 5 points as unconfirmed.

---

## 0. Bottom line

1. **No one has done the full thing yet.** No paper combines all of the following: a ≤8B model, goals it proposes itself, a single unseen website, online RL, and evaluation on held-out human tasks for that site. The nearest neighbours each drop at least one piece:
   - [ACuRL](https://arxiv.org/abs/2602.10356): per-app RL, but GPT-5 proposes the tasks.
   - [SEAgent](https://arxiv.org/abs/2508.04700): per-app specialists, guided by a curriculum.
   - [VeriEnv](https://arxiv.org/abs/2603.10505): clones the site and checks tasks against its database, but trains by rejection fine-tuning and gains little.
   - [TTED](https://arxiv.org/abs/2608.29305): label-free RL at test time.
   - [ZeroGUI](https://arxiv.org/abs/2505.23762): label-free, +2.5 points.
   - [SCALE](https://arxiv.org/abs/2605.31365): fully self-supervised with a 7B model, but weak.
2. **Two findings are robust.**
   - *Goals written after interacting with the site beat goals proposed blind.* This "reverse synthesis" or hindsight result recurs: OS-Genesis 17.4 vs 6.3, Learn-by-Interact 24.2 vs 10.2, EXIF 70–85% valid tasks vs under 30%, Explorer-Zero 4.8 → 42.9.
   - *Online RL beats filtered SFT for 3–8B models when the reward is good.* OpenWebRL's 4B model goes 47 → 67 after SFT; WebAgent-R1 takes 3B from 6.1 to 33.9.
3. **The certifier is the binding constraint.** LLM/VLM judges of web trajectories reach about 62–82% precision, lean towards leniency, and can be prompt-injected. Exact success checks require a resettable copy of the site with database access. Whether to work on a live site or a clone is the first design decision of the project, and most of the rest follows from it.
4. **The classical unsupervised-RL toolbox has barely been ported.**

   | Family | Status on LLM agents |
   |---|---|
   | Count or coverage novelty | One web paper, trained with rejection fine-tuning; episodic counts on WebShop and ALFWorld only |
   | Empowerment | Used only as an evaluation metric |
   | Mutual-information skill discovery (DIAYN, METRA) | No papers found |
   | Low-density goal selection (Skew-Fit, MEGA) | No papers found |
   | Forward-backward and successor features | No papers found |
   | Online hindsight relabeling inside GRPO or PPO for web | No papers found |

   That is the opening.
5. **Web states merge; token prefixes do not.** The token-MDP brief explained why classical goal-conditioned machinery stalls on single-turn generation: prefixes form a tree and never merge. On a website, the same page or database state is reached by many paths. So the tools that brief had to rule out as "agentic analogies" apply directly here: visit counts, Go-Explore restore, state-graph credit (GiGPO, GraphGPO, TIGPO), goal-conditioned values, and stitching. This is the strongest argument that web navigation is the right testbed for the broader research programme.

---

## 1. Framing the problem

Treat each website as its own MDP, defined as follows.

- **State:** the URL, the DOM or accessibility tree (AXTree), the hidden backend state (database rows, session, cart) and the browser history.
- **Actions:** click, type, select, scroll, navigate, go back, and answer (emit text).
- **Observation:** partial. The agent sees the rendered page but never the database.
- **Unsupervised phase:** a budget of N environment steps, with no tasks and no rewards.
- **Evaluation:** held-out human tasks on that site, of two kinds: tasks that *change state* ("add X to cart", "open an issue") and tasks that *seek information* ("what was my last order?"). Questions *about the site* ("where do I change my address?") are a third kind.

Five design axes describe every method in this area. The first three come from the handoff brief.

1. **Goal source:** none (intrinsic reward only), a frontier-LLM proposer, the agent itself as proposer, hindsight goals taken from reached states, or documents and tutorials.
2. **Certifier:** an exact state check (database or event log), an LLM/VLM judge, the agent judging itself, or none.
3. **Learner:** SFT or filtered behaviour cloning, DPO, GRPO or PPO, value-based off-policy RL, or non-parametric memory and skills.
4. **Exploration and state representation:** random or LLM-driven exploration, URL-frontier graphs, novelty counts over page keys, or code coverage.
5. **Substrate:** a live site (judge only), a cloned or self-hosted site (resettable, database checks), or a generated site.

---

## 2. The map: goal source × certifier

Each cell lists representative papers. The bottom-left cells, hindsight or intrinsic goals with an exact certifier on a web substrate, are almost empty.

| Goal source ↓ / Certifier → | **Exact state check** (DB, event log, FSM, generated checker) | **LLM/VLM judge** | **Self-judge or none** |
|---|---|---|---|
| **Human or benchmark tasks** | WebAgent-R1, MiRA, WebServ (WebArena-Lite rule checks) | WebGym, OpenWebRL, TTI | TTED (target tasks, no labels, self-assessment) |
| **Frontier LLM proposes before interacting** | InfiniteWeb, CUA-Gym, VeriEnv, MAI-Gym (generated or cloned sites) | PAE, WebRL, ZeroGUI, OpenWebVoyager, InSTA, ACuRL, SEAgent, CLIFT | — |
| **Agent proposes for itself** | Self-Challenging (tools, code verifiers) | — | SCALE (web, weak); DAEDALUS (AppWorld, memory) |
| **Hindsight: label what was reached** | **Not done on the web.** Non-web: State2State, Explorer-Zero (ALFWorld, ScienceWorld, AppWorld) | NNetNav, OS-Genesis, Learn-by-Interact, Explorer, Go-Browse, SynthAgent, MobileGUI-RL, AgentHER, HSL | BAGEL (self-consistency) |
| **No goal (intrinsic or reward-free)** | JAMEL (JS code coverage, rejection fine-tuning); Productive State-Space Exploration and Look Before You Leap (episodic counts; WebShop, ALFWorld) | — | Early Experience, RWML (next-state prediction); world-knowledge exploration (2604.18131) |

How to read the map:
- Moving down the rows reduces the dependence on human or frontier supervision.
- Moving left across the columns reduces reward noise.
- The project's target is the bottom two rows in the left column, run online.

---

## 3. Paper clusters

The format is Name (arXiv) · date · what it does · model, benchmark and headline result. Relevance notes are in italics.

### 3.1 Explore first, then label ("reverse synthesis", offline hindsight)

The most directly relevant lineage. The agent wanders, and a labeller (almost always a frontier LLM) writes the task that the trajectory accomplished.

| Paper | Date | Idea | Result |
|---|---|---|---|
| [BAGEL](https://arxiv.org/abs/2403.08140) | Mar 2024 | Random exploration; round trips between an LM labeller and the agent; no training | MiniWoB++, ToolQA: +2–13 |
| [NNetNav](https://arxiv.org/abs/2410.02907) | Oct 2024 | Exploration policy; hierarchical retroactive labelling; prune when no sub-task label fits | Llama-3.1-8B SFT: WebArena 16%, WebVoyager 35%. *Closest in spirit to "any website"* |
| [OS-Genesis](https://arxiv.org/abs/2412.19723) | Dec 2024 | Rule-based UI traversal, then GPT-4o writes the task and re-executes it | Qwen2-VL-7B at 1K trajectories: AndroidWorld 17.4 vs 6.3 with forward tasks; WebArena 10.8 vs 7.1 |
| [Learn-by-Interact](https://arxiv.org/abs/2501.10893) | Jan 2025 | Tasks self-instructed from documentation, then each sub-trajectory relabelled | Codestral-22B WebArena 4.7 → 24.2 (10.2 without relabelling) |
| [Explorer](https://arxiv.org/abs/2502.11357) | Feb 2025 | Task proposed from the homepage and refined after every action; 94K trajectories at $0.28 each | Qwen2-VL-7B Mind2Web-Live 14.5 → 19.3. About 25% of accepted trajectories are actually failures |
| [InSTA](https://arxiv.org/abs/2502.06776) | Feb 2025 | Tasks for 150K sites, re-proposed after exploring; judge-filtered SFT | Qwen3-1.7B, 56.9% on its own judged tasks |
| [Go-Browse](https://arxiv.org/abs/2506.03533) | Jun 2025 | Go-Explore-style URL frontier with reset to frontier pages; tasks proposed per page | Qwen2.5-7B SFT WebArena 21.7 (vs NNetNav 18.8, p = 0.094). *Per-site exploration on the benchmark's own sites* |
| [EXIF](https://arxiv.org/abs/2506.04287) | Jun 2025 | Goal-free explorer labels its own runs; the learner's failures steer the next round | WebShop 52.6 vs 38.6 for proposing tasks first. *A same-model explorer nearly matches GPT-4o* |
| [SynthAgent](https://arxiv.org/abs/2511.06101) | Nov 2025 | Explores site elements by category; rewrites tasks that conflict with the page | Qwen2.5-VL-7B WebArena 8.8 → 20.8, beating SFT on the test-set tasks themselves (16.4) |
| [SCALE](https://arxiv.org/abs/2605.31365) | May 2026 | The same MLLM picks uncertain actions, predicts the outcome, and keeps the cases where it was wrong; graph exploration; self-judged | VisualWebArena Shopping 4.1 → 14.4. *Fully self-supervised and small, but weak, with inconsistent tables* |

### 3.2 Online RL for web agents: recipes and reference numbers

| Paper | Date | Recipe | Result |
|---|---|---|---|
| [DigiRL](https://arxiv.org/abs/2406.11896) | Jun 2024 | Offline then online AWR with a VLM evaluator reward and a curriculum | 1.3B, Android-in-the-Wild 17.7 → 67.2 |
| [ArCHer](https://arxiv.org/abs/2402.19446) / [Digi-Q](https://arxiv.org/abs/2502.15760) | 2024–25 | Utterance-level critic with a token-level policy; TD-learned Q on frozen VLM features | *The value-based template for agent RL* |
| [WebRL](https://arxiv.org/abs/2411.02337) | Nov 2024 | GPT-4o rewrites failed tasks into new ones; 8B outcome reward model (80.8% accurate); KL-constrained actor-critic; perplexity-band replay | Llama-3.1-8B WebArena-Lite 4.8 → 42.4 (others' reruns: 38.8) |
| [WebAgent-R1](https://arxiv.org/abs/2505.16421) | May 2025 | Behaviour-cloning warm-up (9.5K trajectories), then multi-turn GRPO with a binary rule reward; old observations replaced by placeholders | Qwen2.5-3B 6.1 → 33.9; Llama-3.1-8B 44.8. *The simplest strong recipe; the warm-up matters* |
| [TTI](https://arxiv.org/abs/2506.07976) | Jun 2025 | Horizon curriculum h = 10 → 30; filtered BC; Gemma-27B judge (88.9% agreement) | Gemma-3-12B WebVoyager 64.8, WebArena 26.1 |
| [GiGPO](https://arxiv.org/abs/2505.10978) | May 2025 | Step-level advantage over identical "anchor states" across a group | 7B WebShop 66.1 → 75.2 (3 seeds). *Needs exact state repeats* |
| [GraphGPO](https://arxiv.org/abs/2605.26684) | May 2026 | Rollouts merged into a state graph; advantage = reduction in shortest-path distance to the goal | WebShop 7B: GRPO 75.0, GiGPO 78.4, GraphGPO 80.3 (3 seeds) |
| [TIGPO](https://arxiv.org/abs/2609.03383) | Sep 2026 | Persistent per-task transition graph across policy versions | Beats GiGPO and GraphGPO (ALFWorld, WebShop). *Fits per-site continual learning* |
| [Turn-PPO](https://arxiv.org/abs/2512.17008) | Dec 2025 | PPO with a turn-level critic; more robust than GRPO on multi-turn tasks | WebShop, Sokoban |
| [WebGym](https://arxiv.org/abs/2601.02439) | Jan 2026 | ~300K rubric-judged real-site tasks; asynchronous rollouts | Qwen3-VL-8B unseen sites 26.2 → 42.9 |
| [MiRA](https://arxiv.org/abs/2603.19685) | Mar 2026 | Gemini subgoals as milestones with potential-based shaping | Gemma3-12B WebArena-Lite 6.4 → 43.0 |
| [WebServ](https://arxiv.org/abs/2510.16252) | Oct 2025 | Copy-on-write containers (200+ per host); SFT, then GRPO | Qwen3-4B on a 110-task subset: 24.5 → 54.1 (SFT) → 57.3 (RL). *Most of the gain is from SFT* |
| [OpenWebRL](https://arxiv.org/abs/2606.02031) | Jun 2026 | Multi-turn GRPO, 15 → 30 step curriculum, GPT-4.1 judge distilled to 8B (89.8% accurate) | Qwen3-VL-4B Online-Mind2Web 32 → 47 (SFT) → 67 (RL). *A Qwen3-VL-8B judge used directly was reward-hacked* |
| [JHiMA-WebRL](https://arxiv.org/abs/2611.05263) | Nov 2026 | Jointly trained decomposer and actor, hierarchical GRPO | 7B+7B WebArena-Lite-v2 37.2 |

**A caveat on WebArena-Lite reference numbers.** The training tasks come from the same five sites as the test tasks, and rule checkers are used. So the 3–8B numbers of 34–45 measure *in-site learning with ground-truth checkers*, not unsupervised discovery. Cold-start GRPO at 8B with no warm-up sits around 6% on WebArena-Lite.

### 3.3 Per-environment and test-time adaptation (closest to "drop it into a site")

| Paper | Date | Idea | Result |
|---|---|---|---|
| [SEAgent](https://arxiv.org/abs/2508.04700) | Aug 2025 | Per-app task generator from a "software guidebook"; World State Model judge (~70% precision); GRPO plus imitation of failures; per-app specialists, then a generalist | UI-TARS-7B, 5 OSWorld apps: 11.3 → 34.5 |
| [ACuRL](https://arxiv.org/abs/2602.10356) | Feb 2026 | Agent explores the target app; GPT-5 writes 256 tasks per iteration; rule curriculum (harder, vary, decompose); multi-turn GRPO, one model per environment | UI-TARS-1.5-7B: Impress 31.1 → 40.7, KAlgebra 10.8 → 28.0; little forgetting. *The best per-environment autonomous RL result* |
| [ZeroGUI](https://arxiv.org/abs/2505.23762) | May 2025 | VLM proposes tasks (including infeasible ones) and judges them by unanimous vote; online RL plus test-time RL | UI-TARS-7B OSWorld 17.7 → 20.2; judge precision 61.5, recall 51.1 |
| [TTED](https://arxiv.org/abs/2608.29305) | Aug 2026 | At test time, the page is split into simpler sub-environments; self-assessed reward (κ = 0.85 with humans); REINFORCE | Qwen3-8B WebArena subset 12.1 → 21.0, *beating RL with ground-truth reward (14.8)*. Single paper **[partly U]** |
| [SOLO](https://arxiv.org/abs/2609.34321) | Sep 2026 | One rollout per task with no labels; judge filter, relabelling of failed prefixes, adapter self-distillation | UI-TARS-7B, Qwen3-VL-8B on WebArena and VisualWebArena streams: +3–6 |
| [Grounded TTA](https://arxiv.org/abs/2511.04847) | Nov 2025 | Persona-guided exploration at test time learns the site's transition rules, used in context | GPT-4.1 WebArena multi-site 2 → 23 |
| [VeriEnv](https://arxiv.org/abs/2603.10505) | Mar 2026 | GPT-5.2 clones the site (~$3.6; 39 of 136 sites failed); an LLM proposes tasks with SDK validators that query the database; rejection fine-tuning | Qwen3-4B WebArena-Lite 7.9 → 13.9. *The most aligned substrate idea: "clone, then self-evolve"* |
| [WebMix](https://arxiv.org/abs/2610.22539) | Oct 2026 | A scout explores the site and writes a manual; a router mixes a bank of LoRA adapters; no gradient steps on the target | Qwen3.5-4B WebArena-Lite-v2 21.9 → 34.4 (specialist 37.2); 3 runs |
| [World-knowledge exploration](https://arxiv.org/abs/2604.18131) | Apr 2026 | Task-free exploration of the site, written up as a knowledge document; the explorer is trained on how much its document improves downstream success | Qwen3-30B-A3B WebVoyager 41.1 → 57.4. *The cleanest "learn the site before any task" result, and the closest to "assistant for the site"* |

### 3.4 Certifiers: judges, process rewards, exact checks

**Judge reliability on web trajectories** (precision is what matters for RL):

| Judge | Reliability |
|---|---|
| AgentRewardBench ([2504.08942](https://arxiv.org/abs/2504.08942)), best LLM judge | Precision 69.8. No judge exceeds 70% |
| AgentRewardBench, rule-based checkers | Precision 83.8, recall 55.9 |
| WebJudge ([Online-Mind2Web, 2504.01382](https://arxiv.org/abs/2504.01382)) | 83.6–87.0% agreement with humans; precision 73.7–82.0 on AgentRewardBench |
| ZeroGUI's judge | Precision 61.5, recall 51.1 |
| WebRL's outcome reward model | ~80% accuracy |
| TTI's Gemma-27B judge | 88.9% agreement |
| ACuRL's CUAJudge | 93.7% agreement |

- **Leniency is systematic.** Judges follow the agent's narration rather than the screen ([OSReward, 2607.28609](https://arxiv.org/abs/2607.28609)). Adding the agent's final message to the judge's input dropped ZeroGUI's precision from 53.7 to 44.3. False positives hurt RL more than false negatives.
- **Judges can be hacked.** [BenchJack (2605.12673)](https://arxiv.org/abs/2605.12673) and the Berkeley RDI write-up reach about 100% on WebArena without solving tasks. Methods: `file://` reads of the gold configuration, DOM injection against `must_include` checks, prompt injection of the judge, and `eval()` on agent strings. Rule checkers also miss 5.5–8.5 points of real successes on WebArena-Lite ([2610.01491](https://arxiv.org/abs/2610.01491)).
- **Making judges usable for RL:**
  - [SeekJudge (2607.23263)](https://arxiv.org/abs/2607.23263): the first model-based reward to match rule-based reward in online RL.
  - [CLIFT (2610.06829)](https://arxiv.org/abs/2610.06829): self-verification questions, certified against a judge, used as a step reward.
  - Process reward models: [Web-Shepherd (2505.15277)](https://arxiv.org/abs/2505.15277) and [WebArbiter (2601.21872)](https://arxiv.org/abs/2601.21872).
  - Distilling the judge from a frontier model (OpenWebRL).
- **Exact checks need state access.** Options:
  - Database or SDK queries: VeriEnv, the WebArena databases, the WorkArena API, REAL, TheAgentCompany.
  - Site event logs: [WebPageBench (2609.35026)](https://arxiv.org/abs/2609.35026) finds up to a 41-point gap between "declared done" and "confirmed by the log".
  - Finite-state-machine goal states: AutoWebWorld.
  - Generated checker code: InfiniteWeb, GUI-Genesis, MAI-Gym, CUA-Gym.

### 3.5 World models and reward-free pretraining

| Paper | Date | Idea | Result |
|---|---|---|---|
| [WMA](https://arxiv.org/abs/2410.13232) | Oct 2024 | Predict the transition as a natural-language state diff | Better action selection on WebArena and Mind2Web |
| [WebDreamer](https://arxiv.org/abs/2411.06559) | Nov 2024 | LLM imagines one step ahead for model-predictive control | About equal to tree search at 4–5× lower cost; multi-step imagination does not help |
| [WebEvolver](https://arxiv.org/abs/2504.21024) | Apr 2025 | World model co-evolves with the policy to fix stagnation in self-improvement | +10%; breaks beyond depth 2 |
| [Early Experience](https://arxiv.org/abs/2510.08558) | Oct 2025 | The policy tries K alternative actions at expert states and trains to predict the resulting next states. No reward | Llama-3B WebShop 41.8 → 60.2; WebArena-Lite 6.1 → 8.5; a better starting point for GRPO. *Still needs expert anchor states* |
| [RWML](https://arxiv.org/abs/2602.05842) | Feb 2026 | RL reward = embedding similarity between predicted and real next state | ALFWorld, τ²: +6.9 / +5.7 on top of task RL |
| [DreamGym](https://arxiv.org/abs/2511.03773) | Nov 2025 | Reasoning experience model as a synthetic environment; task variations chosen by reward variance | 8B WebArena-Lite: 9.1 in simulation vs 6.1 for real-environment GRPO |
| [DynaWeb](https://arxiv.org/abs/2601.22149) | Jan 2026 | Dyna-style model-based RL | 8B WebArena 31.0 vs WebRL 26.7. Useful imagined horizon is about 5 steps |
| [WebWorld](https://arxiv.org/abs/2602.14721) / [Qwen-AgentWorld](https://arxiv.org/abs/2606.24597) | 2026 | Large open-web simulators; world-model training used as a warm-up | +9.2 on WebArena (WebWorld) |
| Negative results: [2610.24372](https://arxiv.org/abs/2610.24372), [2611.04073](https://arxiv.org/abs/2611.04073) | Oct–Nov 2026 | World-model lookahead for action ranking | Predicted screens add no ranking signal; the judge is the bottleneck |

**Takeaway.** World models pay off as an *auxiliary or warm-up objective* and as a *source of exploration signal*. They do not pay off as a planner.

### 3.6 Skills, memory and site knowledge (non-parametric adaptation)

| Paper | Idea | Result |
|---|---|---|
| [AWM](https://arxiv.org/abs/2409.07429) | Workflows induced from solved episodes | WebArena +51% relative |
| [SkillWeaver](https://arxiv.org/abs/2504.07079) | Agent proposes and practises skills on a new site and compiles them into APIs | +31.8% relative; +54.3% when given to weak agents |
| [ASI](https://arxiv.org/abs/2504.06821) | Skills as programs, verified by execution | WebArena +23.5 |
| [PolySkill](https://arxiv.org/abs/2510.15863) | Abstract skill goal separated from its site-specific implementation; task-free continual setting | Reuse 18% → 31% |
| [WALT](https://arxiv.org/abs/2510.01524) | Reverse-engineers site features into tools | Gains less consistent in a reproduction (Tool Illusion, [2604.03465](https://arxiv.org/abs/2604.03465)) |
| [SkillRL](https://arxiv.org/abs/2602.08234) | Skill bank co-evolves with RL | ALFWorld, WebShop +14–15 **[margin U]** |

*Relevance:* these are cheap baselines for "learn a site", and a skill library is a natural *output* of an unsupervised phase. None of them uses an information-theoretic skill objective.

### 3.7 Environments (the substrate decision)

| Substrate | Examples | Reset | Exact checks | Cost or limits |
|---|---|---|---|---|
| Self-hosted benchmark sites | [WebArena](https://arxiv.org/abs/2307.13854) (5 sites, 812 tasks), WebArena-Verified **[no arXiv]**, [VisualWebArena](https://arxiv.org/abs/2401.13649), [WorkArena](https://arxiv.org/abs/2403.07718), [TheAgentCompany](https://arxiv.org/abs/2412.14161), [REAL](https://arxiv.org/abs/2504.11543) | Docker snapshot | Yes (DB, API, URL) | Few sites; human tasks exist for held-out evaluation |
| Clones of real sites | [VeriEnv](https://arxiv.org/abs/2603.10505), [WebAnything](https://arxiv.org/abs/2610.37786) (244 sites), [WebHarbor](https://arxiv.org/abs/2611.03634) **[U]**, [MAI-Gym](https://arxiv.org/abs/2610.20939) (transfers to the real app: 28.8 → 48.1) | Yes | Yes, through an SDK | ~29% of clones fail; clone fidelity matters |
| Generated sites | [InfiniteWeb](https://arxiv.org/abs/2601.04126), [AutoWebWorld](https://arxiv.org/abs/2602.14296), [GUI-Genesis](https://arxiv.org/abs/2602.14093), [CUA-Gym](https://arxiv.org/abs/2605.25624), WebArena-Infinity **[no arXiv]** | Yes | Generated checkers | Sloppy generation erases the gain (InfiniteWeb with Claude-Code-built sites: +0.7) |
| Live sites | Online-Mind2Web, WebVoyager, WebGym | No | Judge only | Bot-blocking hits 17–26% of rollouts (OpenWebRL); irreversible actions |
| Toy or simple | [MiniWoB++](https://arxiv.org/abs/1802.08802), [WebShop](https://arxiv.org/abs/2207.01206) | Yes | Built-in reward | WebShop is where state-merging methods were tested |
| Harness | [BrowserGym/AgentLab](https://arxiv.org/abs/2412.05467), [AgentGym-RL](https://arxiv.org/abs/2509.08755), [WebServ](https://arxiv.org/abs/2510.16252) | — | — | — |

### 3.8 Non-web mechanisms worth porting

| Paper | What to take from it |
|---|---|
| [Explorer-Zero (2610.19868)](https://arxiv.org/abs/2610.19868) | The proposer explores, *declares* a task and executes it; state snapshots become the verifier, so every goal is reachable by construction. Qwen3-4B ALFWorld 85.1 vs Self-Challenging 66.4. *The best judge-free proposer template* |
| [State2State (2608.04934)](https://arxiv.org/abs/2608.04934) | Random policy reaches a state; the goal "reach this observation" is checked by exact match and trained with GRPO. Good as mid-training (86.1 → 92.0), hurts when used alone. *Random exploration beat LLM exploration* |
| [Self-Challenging (2506.01716)](https://arxiv.org/abs/2506.01716) | An 8B self-proposer works when tasks come with code verifiers (12.0 → 23.5). Only 5.2% of proposals survive filtering |
| [HSL (2607.04235)](https://arxiv.org/abs/2607.04235) | Offline hindsight relabelling of agent trajectories with *every* goal achieved; gains grow with goal diversity |
| [AgentHER (2603.21357)](https://arxiv.org/abs/2603.21357) | Full text read (v4). Takes failures of GPT-3.5 on WebArena's training tasks. gpt-4o-mini detects the failure type, lists what was achieved, and writes a new natural-language request. Two judges (gpt-4o-mini, Qwen2.5-72B) must both pass it. Offline LoRA SFT plus DPO, where chosen = (new goal, trajectory) and rejected = (original goal, same trajectory). WebArena held-out tasks, Qwen-7B: 17.8 with success-only SFT → 26.5, beating AWM at 22.4. 3 seeds, SD < 0.5. Relabel precision 94–97% (human-rated). Without the confidence filter: 22.3, with label noise at 15%. Not RL and not online; acceptance falls over iterated rounds (71.5 → 66.0%). *The best evidence that natural-language hindsight relabelling works on the web; its relabel step is the bridge from reached states to language tasks* |
| [LfH (2607.09042)](https://arxiv.org/abs/2607.09042) | Hindsight relabelling inside GRPO needs one shared reached goal per group, gated by group accuracy (robotics) |
| [Productive State-Space Exploration (2610.25957)](https://arxiv.org/abs/2610.25957) | Episodic-count penalty for repeated observations; Qwen2.5-1.5B PPO: WebShop 78.3 vs GiGPO 65.0 |
| [Look Before You Leap (2605.16143)](https://arxiv.org/abs/2605.16143) | Exploration rollouts rewarded by coverage, interleaved 1:5 with task rollouts; repeated actions fall from 63% to 25% |
| [ExpDis (2610.10536)](https://arxiv.org/abs/2610.10536) | Novelty bonus only in explorer policies; a bonus-free student is distilled from them. *Keeps the bonus out of the deployed policy* |
| [CovGPO (2607.22724)](https://arxiv.org/abs/2607.22724) | Coverage bonus applied only to groups where every rollout failed |
| [SPIRAL (2506.24119)](https://arxiv.org/abs/2506.24119), [GPT-Red (2607.26115)](https://arxiv.org/abs/2607.26115) | Self-play is robust when the rules supply the reward and there is a population of opponents |

---

## 4. The classical unsupervised-RL toolbox, mapped onto a website

This is the menu of ideas to work with. "Status" means status on LLM agents as of November 2026.

| Family | Canonical deep-RL papers | Web mapping: state key, signal, goal | What breaks on the web | Status on LLM agents |
|---|---|---|---|---|
| **Count or novelty exploration** | Count-based and pseudo-counts, ICM, RND, NGU, E3B | State key = canonical URL + hash of the AXTree with dynamic text masked, or JavaScript code coverage (JAMEL). Bonus = 1/√N(key) or first visit | "Noisy TV": feeds, timestamps and search permutations make every page look new, so canonicalisation is everything. Bonuses also pay for irreversible actions | Episodic counts: WebShop and ALFWorld (1.5–7B, works). JAMEL: real web apps, rejection fine-tuning. i-MENTOR, CDE and Outcome-based Exploration: reasoning only. **Not done: persistent coverage reward in online RL on a website** |
| **Go-Explore** | [Go-Explore](https://arxiv.org/abs/1901.10995), [IGE](https://arxiv.org/abs/2405.15143) | Cells = canonical page states. Return to a cell = restore a browser or DB snapshot, or replay the URL. Explore from frontier cells | Some states are reachable only through history (session, cart); replaying a URL is not always a restore | Go-Browse (data collection only), IGE and GLoW (prompting only). **Not done: archive restarts inside RL** |
| **Goal-conditioned RL with self-generated goals** | HER, RIG, [Skew-Fit](https://arxiv.org/abs/1903.03698), [MEGA](https://arxiv.org/abs/2007.02832), LEXA, IMGEP / [MAGELLAN](https://arxiv.org/abs/2502.07709) | Goal = state predicate: URL, DOM elements, or a DB diff ("issue #12 exists with label X"). Select goals at low density (Skew-Fit, MEGA) or by learning progress | Predicate goals are not natural-language tasks, so a bridge is needed for evaluation (see §6). Checking goals needs state access | Hindsight is used only offline on the web (NNetNav, OS-Genesis, AgentHER). **Not done: online hindsight in GRPO or PPO on the web; density or learning-progress goal selection on the web** |
| **State-graph credit and goal-conditioned values** | Quasimetric and contrastive GCRL ([CRL](https://arxiv.org/abs/2206.07568), [QRL](https://arxiv.org/abs/2304.01203), [TMD](https://arxiv.org/abs/2509.20478)); search on the replay buffer | Pages *merge*, so V(s, g), shortest paths and temporal distance are meaningful. GiGPO, GraphGPO and TIGPO advantages over exploration graphs | Exact merging needs good canonicalisation; a learned metric φ(page) is needed beyond that | GiGPO, GraphGPO and TIGPO only on WebShop and ALFWorld. **No quasimetric or contrastive GCRL on language agents** |
| **Reward-free world models and curiosity** | [Plan2Explore](https://arxiv.org/abs/2005.05960), LEXA, DreamerV3 | Predict the AXTree diff after (page, action). Bonus = ensemble disagreement or the policy's own prediction error, masked on dynamic regions | Prediction error rewards unpredictable noise; world models are poor planners | Early Experience and RWML (auxiliary losses, work); GLANCE (curiosity, other domains). **Not done: disagreement exploration on the web; Early Experience without expert anchors** |
| **Skill discovery by mutual information** | [DIAYN](https://arxiv.org/abs/1802.06070), DADS, LSD, CSD, [METRA](https://arxiv.org/abs/2310.08887), [LGSD](https://arxiv.org/abs/2406.06615) | Skill z with discriminator q(z \| final page); or METRA: reward (φ(s′) − φ(s))·z under a temporal-distance constraint on φ(page) | Discriminators latch onto trivial distinctions (which tab is open). φ over pages is an unsolved representation problem | **No papers found.** All LLM "skills" papers are library induction |
| **Empowerment** | [VIC](https://arxiv.org/abs/1611.07507), variational empowerment | High-empowerment states have many distinguishable futures (logged in, cart filled, admin panel) | Cosmetic control (typing into a search box) inflates it; needs branched rollouts from snapshots | [EELMA (2509.22504)](https://arxiv.org/abs/2509.22504): correlates with task success, used only as a metric. **Never used as a training reward** |
| **Forward-backward and successor features** | [FB](https://arxiv.org/abs/2103.07945), [HILP](https://arxiv.org/abs/2402.15567), successor features | φ(page) such that any DB-predicate reward becomes zero-shot through a task vector | Needs broad coverage data, which the first family produces; predicate rewards are a poor fit for linear-in-φ rewards | **No papers found.** A second-stage idea |
| **Reset-free, continual and test-time RL** | Leave No Trace, MEDAL, EARL **[canonical IDs U]** | The site is one persistent MDP; a reversibility classifier gates write actions | Live sites drift and sessions expire; plasticity loss | TTED, SOLO, SEAgent (episodic); [WebOperator](https://arxiv.org/abs/2512.12692) (reversibility for search). **Not done: reset-free RL on a site** |

---

## 5. What the evidence supports

1. **Interaction-grounded goals beat blind proposals, by large margins.** This holds across OS-Genesis, Learn-by-Interact, EXIF, SynthAgent and Explorer-Zero. It is the web counterpart of the handoff brief's "goals taken from reached states are honest by construction".
2. **Almost every web pipeline uses a frontier model as proposer, labeller and judge.** Only SCALE (web, weak), EXIF (WebShop) and State2State and Explorer-Zero (non-web) let the small model or a random policy produce the goals. Hidden frontier supervision is the norm, so the project should state exactly what it uses.
3. **The judge decides whether RL works.**
   - About 25% of Explorer's accepted trajectories are failures.
   - OpenWebRL's 8B judge, used directly, was reward-hacked.
   - InfiniteWeb's gain disappeared with a sloppy environment.
   - Exact checks on clones (VeriEnv, WebAnything, MAI-Gym) remove this problem at the price of building the clone.
4. **Warm starts do most of the work.** WebServ: +29.6 from SFT, +3.2 from RL. Cold GRPO at 8B: about 6% on WebArena-Lite. In an unsupervised setting the warm start has to come from exploration (Go-Browse-style SFT, Early-Experience-style world modelling) rather than demonstrations.
5. **Horizon needs a curriculum and context management.** Evidence: TTI h = 10 → 30, OpenWebRL 15 → 30, and WebAgent-R1's observation placeholders. Trajectories can reach about 77K tokens.
6. **Per-environment specialisation is real but small-sample.** ACuRL gains 9–17 points per app with little forgetting. WebMix matches specialists without gradients. TTED beats ground-truth-reward RL with self-assessment, in a single paper.
7. **Self-play loops degrade after 1–4 rounds** (handoff brief, reasoning domains). No web loop has been run long enough to check, so build stop rules and non-regression tests in from the start.
8. **Evaluation noise is comparable to most reported gains.**
   - WebArena-Lite has 165 tasks, 19–45 per site.
   - WebRL's 42.4 reruns at 38.8.
   - Go-Browse's margin has p = 0.094; GUI-Genesis's is 2 of 149 tasks.
   - Training seeds are essentially never reported.

---

## 6. Open gaps

1. **The full loop.** One ≤8B model as proposer and solver, online RL on one unseen site, evaluated on held-out human tasks for that site, with sample-efficiency curves (environment steps per site).
2. **A judge-free reward for web goals.** Explorer-Zero-style snapshot verifiers and State2State-style "reach this state" goals have not been ported to URL, DOM or database-diff goals.
3. **Online hindsight relabelling inside GRPO or PPO for web agents.** Your Tunix hindsight code is directly relevant here.
4. **Intrinsic rewards inside RL on websites.** This covers coverage and count bonuses, Go-Explore restarts, disagreement curiosity, empowerment and mutual-information skills. None has been run online on a site.
5. **Goal-conditioned values and quasimetrics on a domain where states merge.** This tests the token-MDP thesis where it should work.
6. **Bridging state goals to natural-language tasks.** Exploration yields state predicates, but users ask in language. Ways to bridge them:
   - hindsight natural-language descriptions written by the small model itself;
   - questions generated from database contents for information-seeking tasks;
   - evaluating language grounding separately from control.
7. **A learned proposer for the web.** Every web proposer so far is a frozen frontier model with a rule curriculum.
8. **Safe exploration on live sites.** This covers irreversible actions, logins and bot blocking. So far it has been avoided by cloning.
9. **"Assistant for the site".** Answering questions about the site and its contents has only been touched by 2604.18131 and WebWalker-style evaluation.

---

## 7. Candidate research directions

These are ranked by judgment of value against cost. They are proposals, not results.

**1. Judge-free hindsight goal RL on a resettable site.** This is the core project.
- *Substrate:* WebArena's self-hosted sites (shopping, GitLab, CMS, forum, map), using WebArena-Verified tasks *only for held-out evaluation*. Each site has database access, snapshot reset (WebServ-style copy-on-write containers), and human tasks per site. VeriEnv or WebAnything clones come later, for "arbitrary site".
- *Goals:* predicates on reached states: URL plus key DOM elements, database diffs, and answers checkable against the database. Following Explorer-Zero and State2State, every goal is reachable by construction and checked exactly.
- *Learner:* PPO or GRPO with online hindsight. Use LfH-style shared goals per group and accuracy gating, as in your `tools/hindsight.py` design.
- *Prediction:* this beats a frozen-frontier-proposer arm (PAE or ZeroGUI style) with an LLM judge at equal environment steps on held-out human tasks.
- *Falsified if* neither beats SFT on exploration data (Go-Browse style) at equal steps.

**2. Count or coverage exploration in the RL loop.**
- Use a canonical state key (URL template plus masked AXTree hash) with a persistent per-site count bonus.
- Apply the bonus only on all-failed groups (CovGPO) or only in explorer policies with a distilled bonus-free student (ExpDis), interleaving exploration and task rollouts (Look Before You Leap).
- Measure state coverage, plus UIExplore-Bench's hUFO coverage of actionable UI elements, against held-out success.
- Cheap, verifiable, and the 1.5–7B evidence on WebShop and ALFWorld is positive.

**3. Exploit the fact that web states merge.**
- Build a per-site state graph from all rollouts across training (TIGPO's persistent graph).
- Compute GraphGPO-style advantages from shortest-path reduction, and train a goal-conditioned critic V(s, g) on hindsight goals.
- This is the token-MDP brief's programme (pooled credit, stitching, class-level exploration) on a domain where the abstraction comes nearly free from URLs and DOM.
- Natural extension: learn φ(page) as a temporal-distance quasimetric, which also unlocks METRA-style skills (direction 7).

**4. Go-Explore archive restarts inside on-policy RL.**
- Start rollouts from frontier cells restored from snapshots, selected by low count or learning progress (MAGELLAN).
- Go-Browse and IGE did this only for data collection or prompting.

**5. A reward-free world-model warm-up from the agent's own exploration.**
- Early-Experience implicit world modelling, or the RWML embedding reward, on self-collected transitions with no expert anchors, before any goal RL.
- Prediction error (masked for dynamic regions) doubles as a curiosity bonus.

**6. Proposer comparison at matched compute.** Arms:
- small self-proposer with a learning-progress reward;
- frozen frontier proposer;
- reached-state hindsight goals;
- random-walk goals (State2State found random exploration beat LLM exploration).

This addresses the handoff brief's open question, on the web. It needs 4+ seeds.

**7. Site knowledge for the assistant role.**
- Train the explorer to write a site manual, rewarded by downstream success on hindsight goals (2604.18131), instead of a frontier-labelled question set.
- Pair it with a skill library (SkillWeaver or ASI) as an output of the unsupervised phase.
- Evaluate on questions about the site, not only tasks.

**8. Speculative ideas.**
- Empowerment as a reward for reaching high-control states.
- METRA or DIAYN skills over page embeddings.
- Forward-backward representations trained on the coverage data from direction 2.

All three are untried and depend on a usable φ(page).

**Practical constraints for any arm:**
- Gate write actions with a reversibility classifier.
- Sandbox `file://` access and keep the agent's narration out of any judge's input (the BenchJack and OSReward lessons).
- Use context placeholders for old observations and a horizon curriculum.
- Your stack is Tunix and vLLM on TPU, while web rollouts need a browser and container farm (BrowserGym, WebServ-style copy-on-write containers). Budget for that infrastructure first; it is the long pole.

---

## 8. Evaluation standard

- Report **environment steps per site** and compare arms at equal steps. Plot sample-efficiency curves.
- Evaluate on **held-out human tasks for the same site** that never enter the proposal or training paths (WebArena-Verified), and separately on an **unseen site**.
- Use patched evaluators: block `file://`, no `eval` on agent strings, judges never see the agent's narration.
- Run **4+ training seeds**. With 19–45 tasks per site, also generate a larger exact-checked held-out set from database contents.
- Baselines:
  - zero-shot;
  - SFT on exploration data (Go-Browse or NNetNav style);
  - a frozen-frontier-proposer arm with a judge (PAE or ZeroGUI style);
  - memory-only adaptation (AWM, SkillWeaver);
  - RL with ground-truth tasks as an upper reference (WebAgent-R1 recipe).
- Log state coverage, goal validity rate, functional goal diversity, and judge or certifier precision on a hand-labelled sample.

---

## 9. Suggested reading order

1. [Explorer-Zero](https://arxiv.org/abs/2610.19868) and [State2State](https://arxiv.org/abs/2608.04934): the judge-free hindsight templates.
2. [NNetNav](https://arxiv.org/abs/2410.02907), [OS-Genesis](https://arxiv.org/abs/2412.19723) and [Go-Browse](https://arxiv.org/abs/2506.03533): explore, then label, on the web.
3. [ACuRL](https://arxiv.org/abs/2602.10356) and [SEAgent](https://arxiv.org/abs/2508.04700): per-environment autonomous RL.
4. [WebAgent-R1](https://arxiv.org/abs/2505.16421) and [WebRL](https://arxiv.org/abs/2411.02337): small-model online RL recipes.
5. [VeriEnv](https://arxiv.org/abs/2603.10505) and [WebServ](https://arxiv.org/abs/2510.16252): substrate and infrastructure.
6. [AgentRewardBench](https://arxiv.org/abs/2504.08942), [ZeroGUI](https://arxiv.org/abs/2505.23762) and [BenchJack](https://arxiv.org/abs/2605.12673): how certifiers fail.
7. [GraphGPO](https://arxiv.org/abs/2605.26684) and [TIGPO](https://arxiv.org/abs/2609.03383): credit assignment over merged states.
8. [Productive State-Space Exploration](https://arxiv.org/abs/2610.25957), [Look Before You Leap](https://arxiv.org/abs/2605.16143), [ExpDis](https://arxiv.org/abs/2610.10536) and [JAMEL](https://arxiv.org/abs/2606.01528): count, coverage and novelty for agents.
9. [Early Experience](https://arxiv.org/abs/2510.08558) and [RWML](https://arxiv.org/abs/2602.05842): reward-free world-model objectives.
10. [World-knowledge exploration (2604.18131)](https://arxiv.org/abs/2604.18131) and [SkillWeaver](https://arxiv.org/abs/2504.07079): learning a site before any task arrives.

## 10. Cautions

- Most entries were read at abstract or HTML level by search agents. Read a paper before relying on a number from it.
- Rows marked [U] need checking: WebHarbor, StepLearn, TTED's exact figures, SkillRL's margin, and the canonical reset-free IDs.
- WebArena-Verified and WebArena-Infinity have no arXiv entry.
- Withdrawn or empty sources noted in the handoff brief (SPEED-RL, MetaResearcher) are not cited here.

---

## 11. Proposed experiment plan

Added 23 November 2026 after discussion. These are proposals, not results.

### Benchmark choice

- **Main testbed: WebArena's self-hosted sites, run one site at a time.** Score with WebArena-Verified's deterministic, patched evaluators.
  - Use GitLab, shopping admin, shopping and the forum. Skip maps, which is shallow and depends on external tiles.
  - The 812 tasks split roughly as shopping 187, shopping admin 182, GitLab 180, maps 109, forum 106, and 48 cross-site.
  - Why these sites: resettable containers, database access for exact goal checks, human tasks per site for held-out evaluation, small-model reference numbers, and real depth (hundreds of distinct pages and real state changes).
- **Debugging bed: WebShop.** Single site, text, fast, with an exact built-in reward and about 12K human instructions. Its instructions were written from product attributes, so hindsight goals ("buy a product with attributes X") are checkable exactly. It is also the home benchmark of GiGPO, GraphGPO and the count-based exploration papers. It is too shallow to test exploration, so use it only to get the RL and hindsight loop working (see note below).
- **Later, for "arbitrary website":** reconstructed real sites (WebAnything, or VeriEnv-style clones). Use live sites only qualitatively.
- **Models:** Qwen3-1.7B and 4B on text accessibility-tree observations, plus one non-Qwen replication (Llama-3.2-3B or Gemma-3-4B).

**Note on WebShop.** Its four page types (search, results, item, buy) leave almost no site structure to discover. What there is to learn is query formulation for a BM25 search engine, reading attributes from product text, choosing options, and deciding when to page or go back. Exploration there is effectively a search over queries and products. Treat it as a test of the goal-relabelling and RL machinery, not of exploration.

### Protocol: reward-free phase, then evaluation (URLB-style, per site)

1. **Unsupervised phase:** N environment steps on site S with no tasks and no reward, at budgets of 0, 2K, 10K and 50K steps, to get a curve.
2. **Zero-shot evaluation:** held-out human tasks on S. This is the headline number.
3. **Fine-tuning efficiency:** 20–50 labelled training tasks with the real evaluator, then compare the RL learning curve against the base model's.
4. **Procedure transfer:** develop the method on two sites, then run it unchanged on the other two.

### Evaluation details

- **Split by template, not by task.** WebArena has about 240 templates with 3–4 instances each, so hold out whole templates (half for development, half for test).
- **Enlarge the test set.** Re-instantiate held-out templates with values drawn from the site's database, aiming for 500–1,000 exactly-checked tasks per site. The generator must be separate from the agent's own goal machinery.
- **Patch the evaluators.** Block `file://`, never `eval` agent strings, and keep the agent's narration out of any judge's input.
- **Report success by task type:** state-changing, information-seeking and navigation. Information-seeking tasks need their own goal type during exploration: an answer goal, where the answer is a value the agent saw, checked against the database.
- **Assistant evaluation:** questions about the site. Navigation questions have a replayable URL or path as the answer; content questions are answered from the database.
- **Diagnostics to log:**
  - coverage: distinct normalised states, URL templates, database tables written;
  - goal validity rate and functional goal diversity;
  - certifier precision on 100 hand-labelled items;
  - trajectory length and repeated-action rate;
  - zero-shot success on the other sites, to catch forgetting.
- **Accounting:** compare arms at equal environment steps, and report frontier-model tokens per arm.
- **Seeds:** at least 4 training seeds per E2 arm, paired across arms.

### Experiment sequence

| # | Experiment | Purpose |
|---|---|---|
| E0 | Infrastructure. Multi-turn rollouts against containerised sites with snapshot reset (WebServ-style copy-on-write containers); check that rollout and trainer log-probs agree; zero-shot base numbers per site | The long pole. The Tunix/TPU stack needs a CPU fleet for browsers and sites |
| E1 | **Bounds.** Lower: base model; prompting with an exploration memory (AWM- or SkillWeaver-style notes); random-reward RL. Upper: RL on WebArena's human training tasks for that site (WebAgent-R1 recipe) | Brackets every later result. The memory baseline matters most |
| E2 | **Core: judge-free hindsight-goal RL**, per site, at equal steps. Arms: (a) random-walk reached states as goals (State2State); (b) goals from the policy's own exploration; (c) b plus a coverage-count bonus; (d) a frozen frontier proposer with an LLM judge (PAE/ZeroGUI-style); (e) AgentHER-style offline SFT+DPO on the same exploration data | Main claim: exact state goals plus online RL beat a judge-based proposer and offline relabelling |
| E3 | **Goal-language bridge.** Goals given as raw predicates, as natural language written by the model itself, or as natural language written by a frontier model; all checked by database predicates | Is the bottleneck control or language grounding? |
| E4 | **Credit over merged states.** Add GraphGPO/TIGPO-style advantages over a per-site state graph, or a goal-conditioned critic V(s, g) in PPO | Tests the token-MDP thesis where states actually merge |
| E5 | **Procedure transfer** to the two held-out sites, then to a few reconstructed real sites | The "any website" claim |

**Early kill criterion.** E2 (b) and (c) fail to beat E1's memory-only baseline and E2 (e) at equal steps on two sites. That would mean online RL is not paying for itself over cheap non-parametric adaptation.
