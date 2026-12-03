# Census of value-based, offline, and actor-critic RL on language models (2019 to November 2026)

Read-depth tags, used throughout:
- **[Full]**: I downloaded the raw full text in this pass and read the method and result passages directly. This was targeted extraction, not cover-to-cover reading, and figure-only values were not readable.
- **[Summarized]**: reached through a fetch-and-summarize tool, or carried from the earlier notes without re-reading. "(sm)" means I string-matched the carried numbers in the raw full text this pass. That confirms the digits appear in the paper, not their table context.
- **[Abstract]**: abstract only, sometimes plus a setup paragraph. **[Snippet]**: search excerpt, title, or a citation inside another paper.

Most items are preprints by the proposing authors, with no independent replication. "None found" under seeds means a regex over the paper text found no statement about seeds or repeated runs, so it may miss some.

## What is the census, by idea category, and how complete is it?

### Takeaway
The census below has 95 entries. Three corrections to the earlier pass stand out: critic-based RL now reaches 397B, a real medical log study with a live A/B test exists but is deliberately value-free, and a TD(λ) sweep exists with a 70B critic. Coverage is partial because search tools ran out early, so this is not exhaustive.

### Cited Findings

**Census table.** Sizes are the policy unless noted. Results are in each paper's own metric.

| Paper | Idea category | Policy size | Task | Result vs. baseline | Seeds | Reported pitfall | Read |
|---|---|---|---|---|---|---|---|
| [Guo SQL 2106.07704](https://arxiv.org/abs/2106.07704) | Soft Q + path consistency on logits | Not extracted | Entailment from noisy SNLI (50k), attacks, prompts | Best entailment-diversity trade-off vs. MLE, MLE+PG, GOLD-s (figure only) | None found | Single-step PCL unstable under sparse reward; multi-step needed | [Full] |
| [ILQL 2206.11871](https://arxiv.org/html/2206.11871v2) | IQL + CQL per token | GPT-2 small | Visual Dialogue, Reddit, Wordle | y/n reward -5.57 vs. fine-tune -10.85; no gain on standard reward | Not checked | 3 transformers; about 2x time; may fail on very suboptimal data | [Summarized] |
| [CHAI 2204.08426](https://arxiv.org/abs/2204.08426) | Offline Q scoring of LM proposals (CQL, BRAC) | GPT2-medium | CraigslistBargain, 6,682 ads; 16-person study | CQL accept 88.7%, revenue 0.67 vs. retrieval 80.4%, 0.66; LM 32.9%, 0.21 | None found | Revenue tie (p=0.946); regularizer choice barely mattered | [Full] |
| [ETPO 2402.06700](https://arxiv.org/abs/2402.06700) | Per-token soft Bellman | CodeLlama-7B | 14 tabular ML code tasks | Mean ROC AUC 0.8090 vs. PPO-KL 0.8005 (column labels partly garbled) | 5 repeats/splits | Action space and token credit named as core hurdles | [Full] |
| [VerifierQ 2410.08048](https://arxiv.org/abs/2410.08048) | IQL + CQL on a verifier, utterance level | 1.1B verifier | GSM8K, MATH | Beats PRM on both; on MATH every method loses to majority vote (figure only) | None found | Overestimation; small model limit | [Full] |
| [Q-SFT 2411.05193](https://arxiv.org/html/2411.05193v2) | Q-values inside cross-entropy | GPT2-medium; LLaVA-1.6 | LMRL-Gym, ALFWorld, WebShop | 20Q -13.1 vs. SFT -17.3; WebShop 0.63 vs. 0.55 | Not checked | Chose GPT-2 since frontier models are API-only | [Summarized] |
| [OREO 2412.16145](https://arxiv.org/html/2412.16145) | Soft Bellman + value net, offline | 1.5B, 7B | Math, ALFWorld | 7B MATH 49.2 vs. SFT 46.8; DPO 47.2 | None found | Limited per-step value accuracy | [Summarized] (sm) |
| [DVO 2502.13723](https://arxiv.org/html/2502.13723) | Logits as soft Q, MSE to MCTS values | Up to Llama-3-70B | Math, ARC-C | 70B MATH 40.3 vs. 36.7; loses ARC-C | None found | MCTS width 5 from compute; offline only | [Summarized] (sm) |
| [ShiQ 2505.11081](https://arxiv.org/html/2505.11081v1) | Logits as Q, multi-step loss, no target net | 7B | HH, BFCL-V3 | Figure only | None found | Needs reliable reward model | [Summarized] (sm) |
| [TBRM 2505.15311](https://arxiv.org/html/2505.15311) | Single trajectory-level residual | 1.5B, 7B | DAPO math, 2048 tokens | 7B n=4 AIME24 30.5 vs. GRPO 28.9 | None found | Token-level BRM collapsed at 1.5B | [Full] for F.3; else (sm) |
| [ReVal 2603.23355](https://arxiv.org/abs/2603.23355) | TBRM variant + FIFO replay | 1.5B, 7B | Math, 650 iterations | Avg@16 mean 45.6 vs. GRPO 43.4, TBRM 42.3 (1.5B); 39.6 vs. 38.4, 36.9 (7B) | None found | TBRM drifts absent reward; low β collapses | [Full] |
| [TBRM-RLOO 2610.21060](https://arxiv.org/abs/2610.21060) | TBRM + RLOO + hindsight goals | Not extracted | Countdown | Pass@16 0.84 vs. RLOO 0.74, SFT 0.76; pass@1 0.64 vs. 0.51 | None found | Pass@1 dropped to 0.46 in one run; reads like a course project | [Full] |
| [ROVER 2509.24981](https://arxiv.org/abs/2509.24981) | Q of a fixed uniform policy, log-ratio form | Qwen3-4B, 8B; Qwen2.5-3B | Math, Countdown | 4B pass@1 mean 36.5 vs. GRPO 35.3, PPO 32.9 | None found | Direct Q form unstable as target drifts | [Full] |
| [A*-PO 2505.20686](https://arxiv.org/abs/2505.20686) | Offline V* from reference, least squares | Not extracted | Math | Up to 2x faster, 30% less memory | None found | Not extracted | [Abstract] |
| [OAPL 2602.19362](https://arxiv.org/html/2602.19362) | Log-ratio regression to group V* | Qwen3-4B, R1-Distill-14B | Math, DeepCoder | Claims match with 200K vs. 650K samples | Not checked | Could not reproduce a baseline figure | [Summarized] |
| [FlowRL 2509.15207](https://arxiv.org/html/2509.15207) | Trajectory-balance-derived | Up to 32B | Math | 32B Avg@16 48.39 vs. PPO 43.25, GRPO 38.34 | Not checked | Loses AIME24 to PPO; needs importance sampling | [Summarized] |
| [TBA 2503.18929](https://arxiv.org/abs/2503.18929) | Trajectory balance + async replay | Pythia 410M to Qwen2.5-7B | Math, preference, red-team | Win rate 0.86 vs. Online DPO 0.82, PPO 0.76 at 15-step lag; 4x+ speed | Multiple runs on red-team | On-policy baselines degrade with lag | [Full] |
| [GFlowNet FT 2410.20147](https://arxiv.org/abs/2410.20147) | Reward-proportional fine-tune | Llama3-8B LoRA | GSM8K, MATH | No significant accuracy gap vs. RFT, DPO, PPO; more diverse | None found | No accuracy gain | [Full] |
| [GFlowNets Transfer 2503.01819](https://arxiv.org/abs/2503.01819) | GFlowNet transfer test | Llama 1B, 8B | Game of 24 to 42 | Good in-task; limited transfer | None found | Poor cross-task generalization | [Full] |
| [Flow of Reasoning 2406.05673](https://arxiv.org/abs/2406.05673) | Step-level trajectory balance | Llama-3-8B | Puzzles, GSM8K | Gains reported; not extracted | 3 runs | GFN-CoT baseline suboptimal | [Snippet] |
| [GDPO, EMNLP 2024](https://doi.org/10.18653/v1/2024.emnlp-main.951) | GFlowNet preference alignment | Not read | Preference | Not read | Not read | Says DPO overfits reward signal | [Abstract] |
| [LTF 2606.16222](https://arxiv.org/abs/2606.16222) | Continuous GFlowNet, subtrajectory balance in latents | Llama 1B-8B, R1-Distill-1.5B | Math, DU | +9.5% accuracy, -27.2% length vs. latent baselines | 5 | Not extracted | [Abstract] |
| [Way Off-Policy 1907.00456](https://arxiv.org/html/1907.00456) | KL-control Q, discrete BCQ baseline | VHRED (RNN) | Dialog, real raters | 14.67 vs. Batch Q 11.91, BCQ 10.58 | Not checked | Rewards imperfect quality proxy | [Summarized] |
| [Sodhi 2307.12425](https://arxiv.org/html/2307.12425) | Decision Transformer, ILQL ranker | distilGPT2, GPT2-Medium | ABCD customer-service dialog | DT 0.321 vs. teacher forcing 0.276, PPO 0.274 | Not checked | Compute limited to small models | [Summarized] |
| [ArCHer 2402.19446](https://arxiv.org/html/2402.19446) | Utterance TD critic + token PG | GPT-2; Mistral 7B ablation | LMRL-Gym | Fewer than 1k vs. over 100k samples; offline -14.1 vs. BC -16.8 | Not checked | Token DQN never above zero; ILQL over 10 days | [Summarized] |
| [Retrospex 2505.11807](https://arxiv.org/abs/2505.11807) | IQL critic rescoring LLM actions | Small LLM | ScienceWorld, ALFWorld, WebShop | Not extracted | None found | Not extracted | [Abstract] |
| [GLIDER 2505.19761](https://arxiv.org/html/2505.19761) | Hierarchical IQL + AWAC on frozen backbone | Llama-3-8B | ScienceWorld | 68.34 vs. ETO 52.33 | None found | Needs mixed expert/medium data | [Summarized] (sm) |
| [SWEET-RL 2503.15478](https://arxiv.org/abs/2503.15478) | Turn-level asymmetric advantage, Bradley-Terry | Llama-3.1-8B | ColBench | +6% absolute | None found | Scalar value head generalized worse | [Abstract] plus intro |
| [NLAC 2512.04601](https://arxiv.org/html/2512.04601) | Text critic, language Bellman backup | Qwen2.5-7B, QwQ-32B | τ-bench, MATH | Retail 0.58 vs. PPO 0.52; no win on MATH | 3 runs | Scalar MC critic EV higher (0.41 vs. 0.33) | [Summarized] (sm) |
| [SAC-GLAM 2410.12481](https://arxiv.org/abs/2410.12481) | SAC + HER on LLM agents | Not stated | Multi-goal envs | Better than on-policy methods | Not read | Not stated | [Abstract] |
| [Learn-to-Ask 2510.25441](https://arxiv.org/abs/2510.25441) | Offline logs, value-free, GRPO with log-derived reward | Qwen2.5 7B, 32B | RealMedConv pharmacist logs; live service | 7B total reward 3.27 vs. SFT 2.41, DPO 1.78; 4-week A/B | None found | Rejects Q-methods; simulator gap | [Full] |
| [RLUF 2505.14946](https://arxiv.org/html/2505.14946v1) | Reward model from production reactions, then PG | Not re-read | Meta live product | +28% in live test | None found | Reward hacking; sparse signal | [Summarized] (sm) |
| [SalesLoop 2607.20655](https://arxiv.org/abs/2607.20655) | GRPO on real outcomes, discriminative LLM ranker | Not extracted | CRM, 16.5M leads | A/B lift +4.7% (p=0.047), +8.7% (p=0.002) | None found | Offline metrics mismatch production; DPO not uniformly above SFT | [Abstract] plus TOC |
| [Multi-domain dialog 2411.05340](https://arxiv.org/abs/2411.05340) | Authors' "offline RL" with reward in fine-tune | GPT-2 | MultiWOZ2.1 | +1.60% inform, +3.17% success | None found | Not extracted | [Abstract] |
| [Counseling DT, ClinicalNLP 2024](https://doi.org/10.18653/v1/2024.clinicalnlp-1.16) | Decision Transformer, topic actions | LLM embeddings | Patient-therapist transcripts | Not read | Not read | Not read | [Abstract] |
| [MORE-CLEAR, npj 2026](https://doi.org/10.1038/s41746-026-02611-8) | Offline RL, LLM encodes notes into state | Policy is not the LLM | Sepsis | Not read | Not read | Not read | [Abstract] |
| [Sepsis AWR 2601.14228](https://arxiv.org/abs/2601.14228) | AWR agent, LLM only explains | Policy is not the LLM | Sepsis | Not read | None found | Not read | [Abstract] |
| [SeqRoute 2605.25424](https://arxiv.org/abs/2605.25424) | CQL over model routing, hindsight budgets | Router; 8B and 70B arms | 10k real first-turn queries, simulated follow-ups | CQL λ=0 cost 3275, return -3.44 vs. BC 3482, -3.65; Always-8B returns -2.94 (table read only to λ=0.0001) | Appendix E | Follow-ups simulated, scored by reward model | [Full] |
| [HarnessMDP 2607.05458](https://arxiv.org/abs/2607.05458) | AWR controller over frozen LLM | Harness only | Coding, τ-bench | Improves over baselines; not extracted | 3 | Not extracted | [Abstract] |
| [SPaRK 2507.11371](https://arxiv.org/abs/2507.11371) | "Offline PPO" on synthetic trajectories | Llama-3.1-8B | MMLU-Pro | Competitive; more tool entropy | Not stated | Not extracted | [Abstract] |
| [GCSL 2605.16345](https://arxiv.org/abs/2605.16345) | Goal-conditioned SL on graded feedback | Qwen3-4B LoRA | Toxicity, code, recommendation | Avg max toxicity 0.115 vs. SFT 0.139, DPO 0.142, KTO 0.147 | 3 | Bounded-learning effect in filtering | [Full] |
| [REGEN 2607.19450](https://arxiv.org/abs/2607.19450) | Offline RL on recycled replay | Not extracted | Math, code, instructions | Matches multi-teacher OPD at lower cost | None found | Not extracted | [Abstract] |
| [Decoupled KL 2605.16826](https://arxiv.org/abs/2605.16826) | Unifies SFT, DAgger, offline RL, OPD | Not extracted | Math | Accuracy-entropy, quality-compute, accuracy-stability trade-offs | 3 runs | Long-sequence stability | [Abstract] |
| [Offline code RL 2609.11956](https://arxiv.org/abs/2609.11956) | Offline PG, no value function | 0.5B and up | CodeNet | Gains, then pass@1 of 0 by epoch 7 at 0.5B | None found | Collapse across all families | [Full] for 2.3, 4.3 |
| [Offline RLOO 2605.28409](https://arxiv.org/html/2605.28409v1) | Offline advantage-weighted | 0.5B, 7B | CodeNet | 7B 2.67 vs. SFT 1.38 | Not checked | Little gain on MBPP | [Summarized] |
| [Meta FAIR 2506.21495](https://arxiv.org/html/2506.21495) | Offline vs. semi-online DPO vs. GRPO | Llama-3.1-8B | Math, AlpacaEval | Offline 53.7, semi-online 58.9, GRPO 58.1 | N=50 for standard error | s=100 unstable on non-verifiable | [Summarized] (sm) |
| [G2D 2605.21266](https://arxiv.org/abs/2605.21266) | GRPO warm-up, then offline DPO | Qwen2.5-7B, Llama-3.1-8B | MATH-500 | 7B 62.4 vs. GRPO 51.6 (G=2), 53.2 (G=4) | 5 | Too much warm-up hurts | [Full] |
| [SimPO 2405.14734](https://arxiv.org/abs/2405.14734) | Offline preference, no reference | 7B-9B class | Chat benchmarks | Up to +6.4 AlpacaEval 2, +7.5 Arena-Hard vs. DPO | None found | Not extracted | [Abstract] |
| [ORPO 2403.07691](https://arxiv.org/abs/2403.07691) | Odds-ratio, no SFT stage | Mistral 7B | AlpacaEval | 91.41% vs. Zephyr-β 90.60% | None found | Not extracted | [Full] for table |
| [KTO 2402.01306](https://arxiv.org/abs/2402.01306) | Prospect-theoretic binary signals | Not extracted | Alignment | Section heading claims KTO at least DPO | None found | Sensitive to design changes (heading) | [Snippet] |
| [Alignment eval 2404.14723](https://arxiv.org/abs/2404.14723) | DPO, KTO, IPO, CPO vs. SFT | Mistral | 13 benchmarks | Limited gains on reasoning; MMLU 63.14 vs. SFT 60.92 | None found | RL-free methods barely move reasoning | [Full] partial |
| [DAR 2504.14177](https://arxiv.org/html/2504.14177v1) | Weighted SFT, sampled baseline | Qwen2-7B | Summaries, HH | TL;DR 98.27 vs. PPO 65.87 | Not checked | PPO too sensitive to tune | [Summarized] |
| [ASFT 2509.23753](https://arxiv.org/html/2509.23753v3) | Anchored dynamic fine-tune | Up to 70B | Math, medical | Math 30.50 vs. SFT 19.15 | Not checked | DFT below base in some settings | [Summarized] |
| [VC-PPO 2503.01491](https://arxiv.org/html/2503.01491) | Value pretrain + decoupled GAE | Qwen 32B | AIME, 8K-16K | 16K 48.8 vs. GRPO 38.9; 8K PPO 5.6 to 41.9 | None found | Init bias; λ<1 reward decay | [Summarized] (sm) |
| [VAPO 2504.05118](https://arxiv.org/abs/2504.05118) | Length-adaptive λ on actor | Qwen2.5-32B | AIME 2024 | 60.4; over 10 points above DAPO | Multiple runs, no crash | λ=0.95 decays reward signal | [Full] partial |
| [T-PPO 2506.15050](https://arxiv.org/abs/2506.15050) | Extended GAE, partial rollouts | Qwen2.5-32B | AIME 2024 | Up to 2.5x faster | None found | Avoids GAE for value target | [Full] partial |
| [VinePPO 2410.01679](https://arxiv.org/html/2410.01679) | MC resampling, step-level | RhoMath 1.1B, 7B | Math | 9x fewer steps than PPO at 1.1B | 16 eval rounds | PPO critic near chance at ranking | [Summarized] (sm) |
| [AsyPPO 2510.01656](https://arxiv.org/abs/2510.01656) | Mini-critics on prompt shards | Not extracted | Math | Over 20% less overhead (figure per survey 2606.21943) | Mentions seeds | Large λ amplifies critic disagreement | [Abstract] |
| [GenAC 2604.10701](https://arxiv.org/html/2604.10701v1) | Generative text critic | Qwen3-8B | Six benchmarks | 51.90 vs. VC-PPO 50.39, GRPO 50.22 | Not stated | Discriminative critics weak; about 2.1x cost | [Summarized] (sm) |
| [DVPO 2512.03847](https://arxiv.org/html/2512.03847) | Token-level value distribution | Qwen3-8B | Math, more | 39.70 vs. GRPO 35.28, PPO 34.72 | None found | PPO baseline swing across papers | [Summarized] (sm) |
| [DFPO 2602.05890](https://arxiv.org/html/2602.05890) | Distributional flow critic | Qwen3-8B | Math, more | 39.34 vs. FlowRL 38.78, GRPO 35.39 | Claims multiple | Same PPO swing | [Summarized] (sm) |
| [EVPO 2604.19485](https://arxiv.org/html/2604.19485) | Adaptive critic use by EV | Not re-read | Sokoban, MATH, more | Sokoban 0.604 vs. PPO 0.314, GRPO 0.156 | None found | Critic noise can add variance | [Summarized] (sm) |
| [CAPO 2604.18401](https://arxiv.org/html/2604.18401) | Action-boundary critic, interaction GAE | Qwen3-4B | HotpotQA, ALFWorld | 64.12 vs. PPO 56.75, GRPO 56.61 | 3 | Critic cost | [Summarized] (sm) |
| [POISE 2605.07579](https://arxiv.org/html/2605.07579) | Linear probe on actor hidden states | Qwen3-4B | Math | 58.10 vs. DAPO 56.75 | None found | m=8 raised gradient variance | [Summarized] (sm) |
| [Le Critique 2608.16739](https://arxiv.org/html/2608.16739) | Privileged critic | Qwen3-4B | Sudoku, CodeIO, others | Best per authors; figure only | 2-3 | Plain VF slightly below mean on CodeIO | [Summarized] (sm) |
| [CompPO 2608.21501](https://arxiv.org/html/2608.21501) | Critic aligned to actor hidden states | Qwen3-4B; Llama-3.1-8B | Math, 16K | 61.4 vs. tuned GRPO 53.8 | 5 | Standard critic EV -0.15, -0.08 | [Summarized] (sm) |
| [HL-Gauss PPO 2608.02181](https://arxiv.org/abs/2608.02181) | Categorical critic | Qwen2.5-Math-7B, Qwen3-4B | Math, tools, Search-R1 | 7B avg@256 18.74 vs. PPO 15.88, DAPO 16.00 | None found | MSE critic asymmetry 2.63x; 2-bin form no gain | [Full] |
| [SP3O 2609.18708](https://arxiv.org/abs/2609.18708) | Sparse critic supervision | Qwen3-4B, 8B | Math, 8K | 4B 45.57 vs. PPO 37.60, GRPO 39.26 | Bands, count not found | Value Flattening; random anchors 36.59 | [Full] |
| [RFPO 2609.37119](https://arxiv.org/html/2609.37119v1) | Frozen critic as reward | Not re-read | Math | AUC 0.60 at 1,024 tokens, 0.84 at 4,096 | 3 runs | Multi-update loops caused entropy failure | [Summarized] (sm) |
| [S3AC 2610.35518](https://arxiv.org/abs/2610.35518) | Critic recipe, small-init value head | 1.5B, 35B, **397B** | Math, science, multimodal | 397B avg 87.3 vs. GRPO-X 85.1; 35B single rollout 80.9 vs. REINFORCE++ 70.4 | Not systematic | Value head over 99% of early gradient norm; +27-40% time | [Full] |
| [T5 2609.32791](https://arxiv.org/abs/2609.32791) | Twin critics, mid-training | Qwen3.5 2B, 9B | Unlabeled text, then benchmarks | Mean 69.56 vs. RLP 64.52 | No seed-level uncertainty | PPO variant below base (54.42 vs. 56.28) | [Full] partial |
| [LVRL 2610.15840](https://arxiv.org/abs/2610.15840) | Frozen frontier LLM as value critic | Qwen3 4B-32B | AppWorld, BabyAI, SWE-bench | SWE 32B 30.9 vs. GRPO 22.3, PPO 24.9; BabyAI 75.0 vs. near 0 | 3; 1 on R2E | PPO critic collapses to zero; large critic cost | [Full] |
| [SR-PPO 2606.25451](https://arxiv.org/abs/2606.25451) | Online critic for one rollout | Not extracted | Math, logic | Ties GRPO within noise; GPQA-D 67.68 vs. 65.49 | 3 | Unreliable critic; off-policy variant weaker | [Full] |
| [Turn-PPO 2512.17008](https://arxiv.org/abs/2512.17008) | Turn-level critic and GAE | Qwen2.5-3B, 7B; Qwen3-1.7B | WebShop, Sokoban | Sokoban 7B 3.74 vs. token PPO 2.90, GRPO crash | None found | Token-level γ, λ below 1 diverge | [Full] |
| [SORL 2511.20718](https://arxiv.org/abs/2511.20718) | Turn-level IS, clip-triggered normalization | Llama-3.1-8B, others | QA, medical MCQ | Prevents collapse | 3 runs | IS variance and bad advantages | [Abstract] plus table header |
| [BRACE 2609.09783](https://arxiv.org/abs/2609.09783) | Windowed Bellman correction + MC tail | Qwen3-8B, 30B; Qwen2.5-7B | Search-R1, BrowseComp, math | BrowseComp 0.269 vs. AReaL 0.245, PPO 0.206 | None found | V-trace does not transfer | [Full] |
| [CAST 2607.25308](https://arxiv.org/abs/2607.25308) | Solver value differences as credit; DQN variant | Qwen3-4B | Sokoban, Minesweeper, Rush Hour | ID 62.1 vs. DAPO 44.7, GRPO 44.9 | 3 | Needs a solver or game-state net | [Full] |
| [FRPO 2601.10201](https://arxiv.org/abs/2601.10201) | Future-KL credit, no critic | Qwen3 1.7B, 4B, 30B | Math | 30B AIME24 63.88 vs. GRPO 53.06 | Bootstrap only | KL-in-reward collapsed; trails KL-loss GRPO at 4B on AIME | [Full] |
| [TDRM 2509.15110](https://arxiv.org/html/2509.15110v2) | n-step TD process reward model | 7B | Math | 47.6 vs. GRPO 46.8 | None found | Intro claim not matched in tables | [Summarized] (sm) |
| [GRPO-λ 2510.00194](https://arxiv.org/abs/2510.00194) | Eligibility-style traces, no critic | 1.5B-7B | Math | 1.5B mean 0.333 vs. 0.318 | None found | Dataset dependence | [Full] partial |
| [ECHO 2510.10304](https://arxiv.org/abs/2510.10304) | Hindsight rewriting at prompt level | No weight updates | XMiniGrid, PeopleJoinQA | Up to 80% over baselines | None found | Not a gradient method | [Summarized] |
| [Q♯ 2502.20548](https://arxiv.org/html/2502.20548) | Distributional value guides frozen policy | Value 1-3B, policy 70B | Math | 70B MATH 60.6 to 64.1; PPO 68.4 | None found | Deterministic assumption; serving cost | [Summarized] (sm) |
| [VAS 2405.06639](https://www.arxiv.org/pdf/2405.06639) | Value net + frozen LLM | LLaMA 7B; GPT-3.5 | Summaries, HH, tools | About Best-of-128 at 6x lower FLOPs | Not checked | PPO unstable across 20+ settings | [Summarized] |
| [CriticControl 2212.10938](https://arxiv.org/abs/2212.10938) | Critic steers frozen LM | GPT-2 medium | Topic, sentiment | Topic 0.89 vs. FUDGE 0.78 | Not checked | Not extracted | [Summarized] |
| [CD 2310.17022](https://arxiv.org/abs/2310.17022) | Prefix scorer via Bellman identity | Frozen base | Control benchmarks | Effective per authors | None found | Not extracted | [Abstract] plus method |
| [PNLC 2505.18098](https://arxiv.org/abs/2505.18098) | Offline goal-conditioned language critic | Frontier API models | Negotiation, WebShop, Avalon | Best on all tasks, under 10% inference budget | 100 test runs | RL hard to scale to frontier | [Abstract] plus Table 1 caption |
| [Q-Adapter 2407.03856](https://arxiv.org/abs/2407.03856) | Residual Q added to frozen LLM | Llama-3.1 | DSP, HH-RLHF | Win rate 55.59 vs. DPO 53.93; better retention | None found | IFEval still drops | [Full] tables |
| [Q* 2406.14283](https://arxiv.org/html/2406.14283) | Q-value model in A*-style search | Llama-2-7b | GSM8K, MATH | 80.8 vs. PPO 67.6 | Not checked | Favors best-rollout labels | [Summarized] |
| [SWE guided search 2505.13652](https://arxiv.org/abs/2505.13652) | TD(λ) action-value critic, lookahead | Qwen2.5-72B; critic 70B | SWE-bench Verified | 40.8% full set; Verified-50 default regime 41.7 vs. 16.2 | 10 | Value hacking | [Full] |
| [FETCH 2502.11183](https://arxiv.org/abs/2502.11183) | TD(λ) verifier + state merging | Llama and Mistral-7B class | GSM8K, MATH | TD(λ) 0.843 vs. MC 0.836 | None found | Similarity merge is heuristic | [Full] for table |
| [MCT 2405.00451](https://arxiv.org/abs/2405.00451) | MCTS preferences + DPO | Not extracted | Math, logic | Not extracted | None found | Stresses on-policy data | [Abstract] |
| [AlphaMath 2405.03553](https://arxiv.org/abs/2405.03553) | MCTS + value model | Not extracted | Math | Not extracted | None found | Not extracted | [Abstract] |
| [Aristotle 2510.01346](https://arxiv.org/html/2510.01346v1) | Learned value in MCTS-style prover | Over 200B | IMO 2025 | 5 of 6 solved | None found | No value ablation | [Summarized] |
| [Asymmetric AC 2604.00304](https://arxiv.org/abs/2604.00304) | Small critic supervises frozen actor at runtime | Proprietary actor | Conversation | Not extracted | Not applicable | Not a training method | [Abstract] |
| [ALOE 2602.12691](https://arxiv.org/abs/2602.12691) | Chunked TD + conservative aggregation (robot VLA, adjacent) | Foundation VLA | 4 real manipulation tasks | Beats other VLA post-training | None found | Mixed replay mismatches current policy | [Abstract] |

**Corrections to the earlier notes and lead list**
- The ID the earlier notes call PRL now resolves to Future-KL Regularized GRPO (FRPO, v2 May 2026). The name PRL does not appear in the v2 text, so I could not confirm the old name. It has no learned critic. — [arXiv 2601.10201](https://arxiv.org/abs/2601.10201) [Full]
- "Turn-PPO" names two things. The critic paper is 2512.17008. arXiv 2511.20718 used the term for turn-level sampling, and its v3 title is now SORL. — [2512.17008](https://arxiv.org/abs/2512.17008), [2511.20718](https://arxiv.org/abs/2511.20718) [Full], [Abstract]
- "Echo" names two things: hindsight rewriting at the prompt level, and an evolving critic for critique-guided RL. — [2510.10304](https://arxiv.org/abs/2510.10304) [Summarized], [2601.06794](https://arxiv.org/abs/2601.06794) [Abstract]
- CFHRL and LAVL: my searches found no source using either name. The closest hits were the credit-assignment survey's counterfactual methods and NLRL. This is one query each, so it is weak evidence. — [2604.09459](https://arxiv.org/abs/2604.09459), [2411.14251](https://arxiv.org/abs/2411.14251) [Snippet]

**Query families tried**
- arXiv API: 60 query strings written across soft Q, Bellman, path consistency, GFlowNet, TD, IQL, CQL, TD3+BC, AWR, DT, OPE, logs, medical, recommendation, critics, retention. Only the first 4 returned before HTTP 429, and the rest never completed.
- OpenAlex: 38 queries completed, giving 816 records and about 276 relevant titles. A second list of 34 added no records, and the tail of its log was HTTP 429.
- DBLP: 41 queries were attempted, and they returned non-JSON error responses, so nothing was usable.
- Web search: 16 queries, by author statement, production, medical, TD versus MC, and named leads. Then the shared session search limit ended searching.
- Full text: about 100 arXiv HTML papers downloaded and grepped.

### Inferences
- The scale picture changed by class. Critic actor-critic is now at 397B, with one preprint. Logit-Q residual methods remain at 7B. A separate bootstrapped token-level Q network remains at GPT-2 scale. This is my reading of the table.
- Critic-positive results are mostly proposers' preprints with weak seed reporting, so the magnitudes deserve discounting.

### Gaps
- **Coverage limit:** no proceedings were browsed directly, TD3+BC never got a working query, and about 150 OpenAlex hits were seen by title only. Absence here is weak evidence.
- Many "Not extracted" cells are unread results, not missing results.

## Bootstrapped or residual objectives: every soft Q, Bellman, path-consistency, and GFlowNet objective found

### Takeaway
Token-level bootstrapping works at small scale when multi-step or trajectory-level terms carry the terminal reward, and it collapses without them. Above 1B, the objectives that survive use logits as Q with one residual or telescoped term. Gains over GRPO are about 1 to 3 points on average, and they are not uniform.

### Cited Findings
- Guo et al. find single-step path consistency unstable under sparse reward, and their multi-step form uses the end reward directly instead of bootstrapped intermediate Q-values. — [2106.07704](https://arxiv.org/abs/2106.07704) [Full]
- Classical token-level BRM on Qwen2.5-Math-1.5B collapsed training reward and produced random outputs, under the same hyperparameters as TBRM. This is an ablation inside the proposer's paper. — [TBRM F.3](https://arxiv.org/html/2505.15311) [Full]
- ReVal argues TBRM lacks calibrated initialization and drifts when no reward signal is present, and it adds a replay buffer. — [2603.23355](https://arxiv.org/abs/2603.23355) [Full]
- ReVal's headline gain is not uniform: on 7B, AIME24 is 34.0 against GRPO 34.8, and on 1.5B, AIME25 is 23.8 against 24.4. Its average lead is 2.2 points on 1.5B and 1.2 on 7B. — [2603.23355](https://arxiv.org/abs/2603.23355) [Full]
- Third-party evidence on TBRM (from competing authors) is ReVal's table, where it trails GRPO on both models (42.3 vs. 43.4, 36.9 vs. 38.4). TBRM's own paper had it ahead only at n=4 on some benchmarks. — [ReVal](https://arxiv.org/abs/2603.23355) [Full]; [TBRM](https://arxiv.org/html/2505.15311) [Summarized] (sm)
- TBRM-RLOO is the only value-style Countdown result with hindsight goals that I found. Peak pass@1 and peak pass@16 come from different runs, and the text says rollout accuracy is the highest reached during training. — [2610.21060](https://arxiv.org/abs/2610.21060) [Full]
- ROVER states the RLVR MDP is deterministic, tree-structured, with binary terminal reward, and proves the optimal action can be recovered from a uniform policy's Q. Its practical form is a relative log-ratio because the direct form diverged as targets drifted. — [2509.24981](https://arxiv.org/abs/2509.24981) [Full]
- ETPO decomposes the soft Bellman update to token level and reports a small AUC gain on CodeLlama-7B. — [2402.06700](https://arxiv.org/abs/2402.06700) [Full]
- ShiQ says Guo et al.'s target network is unnecessary given better initialization, and it reports no target network. — [2505.11081](https://arxiv.org/abs/2505.11081) [Full] for this passage
- GFlowNet record is mixed: no accuracy gain over RFT, DPO, or PPO on GSM8K and MATH at 8B, and limited transfer from Game of 24 to 42. TBA keeps a 0.86 win rate under a lag where PPO falls to 0.76. — [2410.20147](https://arxiv.org/abs/2410.20147), [2503.01819](https://arxiv.org/abs/2503.01819), [2503.18929](https://arxiv.org/abs/2503.18929) [Full]
- Bellman residual applied to stale critics rather than to the policy: BRACE shows a short reward-free correction window has zero direct terminal-reward coefficient if bootstrap values are held fixed, while a window reaching the terminal has a product of ratios that drifts. — [2609.09783](https://arxiv.org/abs/2609.09783) [Full]

### Inferences
- These objectives mostly deliver the terminal reward by telescoping, so calling them bootstrapped overstates it. They are close to Monte Carlo in information flow. That fits the earlier ranking of Monte Carlo sufficiency.
- I found no paper that keeps per-token bootstrapping with a separate target network above about 2B.

### Gaps
- I did not extract FlowRL's seeds, Guo's model size, or TBRM-RLOO's base model. ETPO's column labels were partly garbled in extraction.

## Offline RL on LLMs, including logs, medical, dialog, recommendation, and off-policy evaluation

### Takeaway
The earlier "no real medical or production-log study" is now wrong in part. Learn-to-Ask trains on real pharmacist logs and ran a live test, but it avoids value functions on purpose. I still found no IQL or CQL on LLM weights from real production or patient logs. Where offline RL touches real or log-seeded data, it sits over a router, a critic scoring actions, or structured clinical state.

### Cited Findings

**Real logs with live evidence (no learned Q on LLM weights)**
- Learn-to-Ask uses anonymized pharmacist-user logs of 3 to 5 turns, derives turn-level rewards from each log's observed future, and trains with GRPO. It explicitly positions itself as value-function-free offline RL. — [2510.25441](https://arxiv.org/abs/2510.25441) [Full]
- Offline results: 7B total reward 3.27 against SFT 2.41, DPO 1.78, base 2.17. On 32B: 3.15 against 2.70, 1.61, 2.43. DPO falls below base here. — [2510.25441](https://arxiv.org/abs/2510.25441) [Full]
- Deployment: a four-week live A/B against the previous production model, with thousands of daily users, reporting 93% information completeness and 88% good-question rate. — [2510.25441](https://arxiv.org/abs/2510.25441) [Full]
- Caveat: the ×1.87 purchase conversion lift is against historical data from a human service, not the concurrent control arm, and all of this is self-reported by the deployer. — [2510.25441](https://arxiv.org/abs/2510.25441) [Full]
- The authors say 32B beat 7B only at production scale (over 100x data), reversing saturation seen on the small public set. — [2510.25441](https://arxiv.org/abs/2510.25441) [Full]
- RLUF trains a reward model on Love reactions (about 0.1% of messages), then optimizes the policy with a KL penalty, with +28% in a live test and reward hacking. — [2505.14946](https://arxiv.org/html/2505.14946v1) [Summarized] (sm)
- SalesLoop runs a 160-day A/B on 16.5M leads with a GRPO-derived objective over a discriminative LLM ranker. DPO did not uniformly beat SFT offline. — [2607.20655](https://arxiv.org/abs/2607.20655) [Abstract]

**Value-based offline near LLMs on real or log-seeded data**
- SeqRoute trains CQL over routing between 8B and 70B models. Queries are real first turns from ShareGPT, WildChat, and Chatbot Arena, but follow-ups are simulated and quality is scored by a reward model, so this is not a production log. — [2605.25424](https://arxiv.org/abs/2605.25424) [Full]
- SeqRoute's unconstrained CQL beats BC on return (-3.44 vs. -3.65), but it trails Always-8B and a heuristic (both -2.94) on that metric. My extraction cut off after λ=0.0001 (-3.10), so larger-λ rows are unread, and the paper's main claim is a cost and bankruptcy frontier. — [2605.25424](https://arxiv.org/abs/2605.25424) [Full]
- ABCD is a customer-service dialog set: Decision Transformer 0.321 vs. teacher forcing 0.276, on distilGPT2. — [Sodhi 2307.12425](https://arxiv.org/html/2307.12425) [Summarized]
- A Decision Transformer handles counseling topic recommendation on patient-therapist conversations, as a topic selector rather than an LLM policy. — [ClinicalNLP 2024](https://doi.org/10.18653/v1/2024.clinicalnlp-1.16) [Abstract]
- In ICU sepsis work, the LLM encodes notes or writes rationales while the offline RL policy acts on structured state. — [MORE-CLEAR](https://doi.org/10.1038/s41746-026-02611-8), [2601.14228](https://arxiv.org/abs/2601.14228) [Abstract]
- Warehouse study: offline RL used a custom Transformer in learned simulators (+2.4%), while the LLM route used supervised fine-tuning. — [2603.24883](https://arxiv.org/abs/2603.24883) [Abstract]
- Named-algorithm status on LLMs: IQL (ILQL, ArCHer offline, GLIDER, VerifierQ, Retrospex), CQL (ILQL comparators, CHAI, VerifierQ, SeqRoute), AWAC-style (GLIDER), discrete BCQ (Way Off-Policy baseline), AWR (ArCHer, HarnessMDP). — sources in the census.

**Off-policy evaluation**
- A web-deployed health coach pilot used SNIPS and AIPW on 280 rated turns from seven users. A uniform heavy-tool policy raised average logged value while harming low-literacy, high-self-efficacy users. This is very small and from a workshop. — [2510.17173](https://arxiv.org/abs/2510.17173) [Abstract]
- OPE from logged human rankings (Amazon) proposes model-based and model-free estimators, and evaluates over 50 runs. — [2406.10030](https://arxiv.org/abs/2406.10030) [Abstract]
- In slate recommendation, off-policy estimators are reliable only when target utility matches the logged behavior. — [2511.04541](https://arxiv.org/abs/2511.04541) [Abstract]
- POPE and DR-DPO adapt pluralistic OPE and doubly robust ideas to alignment datasets. — [2509.19333](https://arxiv.org/abs/2509.19333), [2506.01183](https://arxiv.org/abs/2506.01183) [Abstract]
- Production translation logs show the exploration problem: systems log the likeliest output, and human feedback was noisy. — [Kreutzer 2011.02511](https://arxiv.org/html/2011.02511) [Summarized]

### Inferences
- Practice on real logs converges on one pattern: extract a reward from the log, then run a policy-gradient method on the LLM as its own simulator. That matches Schulman's 2022 framing below. Learn-to-Ask is a strong instance, though its method reuses the log's observed future, so it resembles reward modeling more than offline RL in the D4RL sense.
- I infer log support may matter more than algorithm, because logged systems explore little.

### Gaps
- No study I found validates OPE on LLM logs against a later live A/B for the same candidates. I did not read Learn-to-Ask's dataset size, and its appendix on general-capability retention was not read.

## Actor-critic at scale: distributional, step-level, and shared-backbone critics

### Takeaway
Learned critics now post wins at sizes the earlier pass did not show, up to 397B, usually by about 1 to 8 points, with some larger outliers. But the recurring recipe uses γ=λ=1, warmup, and a redesigned loss or structure. So critics scale as Monte Carlo baselines, not as bootstrapped value learners. Failure modes are now named and measured.

### Cited Findings

**Scale**
- S3AC on Intern-S2-397B at step 1,200: average 87.3 against GRPO-X 85.1, better on all five benchmarks. — [2610.35518](https://arxiv.org/abs/2610.35518) [Full]
- S3AC on 35B: 80.5 against 76.4 in group mode, and 80.9 against REINFORCE++ 70.4 and FlashREINFORCE 67.4 with one rollout. — [2610.35518](https://arxiv.org/abs/2610.35518) [Full]
- At 1.5B the gap is small and mixed: 43.3 vs. 42.7 with MATH500 lower (71.7 vs. 72.3). — [2610.35518](https://arxiv.org/abs/2610.35518) [Full]
- Limits the authors state: no systematic seed variability, 27 to 40% more wall time per actor step, and no agentic tasks. Table 3 selects each run's best checkpoint by the same benchmarks it reports. — [2610.35518](https://arxiv.org/abs/2610.35518) [Full]

**New measurements of critic failure**
- Value Flattening: Monte Carlo state values change sharply within a response while critic predictions stay flat, worse as FrozenLake grows. The authors attribute it to an implicit variance penalty and correlated updates. — [SP3O 2609.18708](https://arxiv.org/abs/2609.18708) [Full]
- Supervising only three spaced states gives 45.57 vs. PPO 37.60 on 4B. But random anchors give 36.59, which is below PPO, and more anchors do not help. — [2609.18708](https://arxiv.org/abs/2609.18708) [Full]
- MSE critics yield asymmetric advantages (negative about 2.63x larger on AIME24), corrected to about 1.02x by HL-Gauss. Brier improves from 0.2031 to 0.1637 against 256-continuation oracle values. — [2608.02181](https://arxiv.org/abs/2608.02181) [Full]
- A 2-bin Bernoulli head showed no gain (15.50 vs. PPO 15.88), and one-hot was worse on AIME24, so the loss form matters, not classification by itself. — [2608.02181](https://arxiv.org/abs/2608.02181) [Full]
- The new value head accounts for over 99% of squared gradient norm in the first 10 critic updates, and a clip of 1 clips 99.7% of steps. — [S3AC](https://arxiv.org/abs/2610.35518) [Full]
- When all rollouts fail, a PPO critic predicts zero everywhere, and both PPO and GRPO stay near 0% on BabyAI. — [LVRL 2610.15840](https://arxiv.org/abs/2610.15840) [Full]
- One-rollout PPO showed unreliable critic credit and high seed variability, and on-policy SR-PPO only ties GRPO within noise. — [SR-PPO 2606.25451](https://arxiv.org/abs/2606.25451) [Full]
- V-trace does not transfer to terminal-reward long-horizon tasks. — [BRACE](https://arxiv.org/abs/2609.09783) [Full]

**Successes by structure**
- Frozen frontier model as value oracle: SWE-bench 30.9 against GRPO 22.3 and PPO 24.9 at 32B, one training seed there. It uses Claude Opus 4.6 for values, and the authors flag the cost. — [LVRL](https://arxiv.org/abs/2610.15840) [Full]
- Turn-level critic: Sokoban 7B 3.74 vs. token-PPO 2.90, GRPO crashed. WebShop gaps are small (0.75, 0.73, 0.72). — [Turn-PPO](https://arxiv.org/abs/2512.17008) [Full]
- Solver differences as turn credit: 62.1 vs. DAPO 44.7. A DQN-trained game-state network closely tracks the exact solver on Rush Hour (figure only). Note the DQN operates on game state, not LLM tokens. — [CAST](https://arxiv.org/abs/2607.25308) [Full]
- Mid-training twin critics: 69.56 vs. RLP 64.52 and Quiet-STaR GRPO 60.15, while Quiet-STaR PPO fell below base. The authors warn no seed-level uncertainty supports significance. — [T5](https://arxiv.org/abs/2609.32791) [Full]
- Long-CoT PPO family at 32B: VAPO 60.4 on AIME 2024, T-PPO up to 2.5x speedup. — [2504.05118](https://arxiv.org/abs/2504.05118), [2506.15050](https://arxiv.org/abs/2506.15050) [Full]

**Carried from the earlier notes, numbers string-matched**
- VC-PPO, GenAC, CompPO, Le Critique, RFPO, POISE, DVPO, DFPO, EVPO, CAPO: see the census rows.
- Rankings across recipes remain unstable: PPO for Honor-Dialogue is 85.20 in DVPO and 61.55 in DFPO. — [DVPO](https://arxiv.org/html/2512.03847), [DFPO](https://arxiv.org/html/2602.05890) [Summarized] (sm)

### Inferences
- This weakens compute as an explanation: if the 397B result holds, a critic adds about a third to step time, not an order of magnitude.
- It does not weaken Monte Carlo sufficiency. Nearly all of these runs use λ=1 for the critic target, so they do not test bootstrapping.

### Gaps
- S3AC's λ settings were not confirmed in what I read, and its 397B run has no seed variance. No independent replication exists for any of these.

## Value-augmented inference and steering, and tree search with learned values

### Takeaway
Keeping the policy frozen is the cheapest way to get value-function gains, and it reaches large models: a 70B critic on a 72B policy, a 3B value on 70B, and critics over API-only frontier models. Gains are often large in agents and smaller in math. The cost shifts to serving and to value hacking under search.

### Cited Findings
- SWE-bench Verified: a critic initialized from Llama-3.1-70B, trained on 80,000 trajectories, doubles Qwen2.5-72B's rate to 40.8% on the full set. On Verified-50 with lookahead and N=10 selection it reaches 41.7 vs. 16.2 in the default regime, and 44.07 vs. 22.8 until submitted. — [2505.13652](https://arxiv.org/abs/2505.13652) [Full]
- Same paper: GPT-4o policy 22.0 to 40.0 on Verified-50. — [2505.13652](https://arxiv.org/abs/2505.13652) [Full]
- Critic size mattered there, contrary to GenAC: 26.8 (70B), 22.8 (72B), 21.0 (8B), 20.2 (7B), 16.2 (no critic), without per-model tuning. — [2505.13652](https://arxiv.org/abs/2505.13652) [Full]; contrast [GenAC](https://arxiv.org/html/2604.10701v1) [Summarized]
- Lookahead raises average critic values on failed trajectories (value hacking), so the authors expect iterative retraining on adversarial trajectories to be needed. — [2505.13652](https://arxiv.org/abs/2505.13652) [Full]
- Planning without Search: a critic trained offline with goal-conditioned RL over high-level strategies guides API-only frontier models, and it is best on all tasks with under 10% of the next-best inference budget, on 100 test runs. — [2505.18098](https://arxiv.org/abs/2505.18098) [Abstract]
- Q♯: value model as small as 1B on a 70B policy, 60.6 to 63.1 and 64.1 (3B), while PPO reaches 68.4 at about 10x the KL. — [2502.20548](https://arxiv.org/html/2502.20548) [Summarized] (sm)
- CD trains a prefix scorer off-policy using a DQN-inspired Bellman identity on a frozen model. — [2310.17022](https://arxiv.org/abs/2310.17022) [Abstract] plus method
- Q-Adapter adds a residual Q on a frozen pretrained LLM. — [2407.03856](https://arxiv.org/abs/2407.03856) [Full]
- Retrospex combines LLM action likelihood with IQL action values at inference. — [EMNLP 2024](https://doi.org/10.18653/v1/2024.emnlp-main.268) [Abstract]
- Merging semantically equivalent siblings in search cuts tokens sharply (BFS 2.47k to 0.88k). — [FETCH](https://arxiv.org/html/2502.11183) [Summarized]
- Provers use value inside search without isolating its effect. — [Aristotle](https://arxiv.org/html/2510.01346v1) [Summarized]
- Runtime asymmetric critics over a fixed proprietary actor are a distinct, non-training form. — [2604.00304](https://arxiv.org/abs/2604.00304) [Abstract]

### Inferences
- Steering dodges both forgetting and API limits, which makes it the practical home for offline value learning. The value hacking report implies it inherits classical extrapolation problems once search optimizes against the critic.
- The critic-size contradiction with GenAC may reflect task. SWE-bench needs code understanding, while GenAC's math result is about a different function. I did not test this.

### Gaps
- I did not read PNLC's table values, MCT's or AlphaMath's numbers, or AlphaProof's methods. IPA and Re-Control were downloaded but not read, so they are not in the census.

## SFT-like weighted objectives: DPO family, reward-weighted fine-tuning, and offline versus online

### Takeaway
Offline weighted losses are real and cheap, but their gap to online training seems driven by data informativeness more than by the loss. The best evidence is that a short online warm-up closes or reverses the gap. Independent evaluation is less kind to preference methods on reasoning.

### Cited Findings
- G2D at K=150 warm-up steps reaches 62.4 on Qwen2.5-7B MATH-500, 5 seeds, against GRPO G=2 at 51.6 and G=4 at 53.2. Roughly 4x cheaper than G=2 by the authors' count. — [2605.21266](https://arxiv.org/abs/2605.21266) [Full]
- Warm-up is non-monotonic, excess warm-up yields overconfident policies, and the number of preference pairs barely correlates (r=0.021). Rollout entropy (r=0.253) and mid-band fraction (r=0.366) predict better. On Llama-3.1-8B the gain is modest: 49.4 vs. GRPO 47.5. — [2605.21266](https://arxiv.org/abs/2605.21266) [Full]
- Meta FAIR: offline DPO 53.7, semi-online 58.9, online 58.7, GRPO 58.1 on math. Offline falls further behind on AlpacaEval (53.2 vs. 83.1), and s=100 was too unstable there. — [2506.21495](https://arxiv.org/html/2506.21495) [Summarized] (sm)
- Theory for bandits: updating rollouts every S steps still converges, S only affects burn-in, and from a weak initial policy S>1 can converge faster than S=1. This is a bandit result. — [2609.36945](https://arxiv.org/abs/2609.36945) [Abstract]
- GCSL: treating feedback as a goal gives toxicity 0.115 vs. SFT 0.139, DPO 0.142, KTO 0.147, and importance-weighted SFT 0.131. So DPO and KTO lose to plain SFT here. — [2605.16345](https://arxiv.org/abs/2605.16345) [Full]
- Evaluation across 13 benchmarks found alignment methods give limited gains on complex reasoning, with small differences. On MMLU: DPO 63.14, KTO 62.31, IPO 62.44, CPO 62.61, SFT 60.92. — [2404.14723](https://arxiv.org/abs/2404.14723) [Full] partial
- SimPO up to +6.4 and +7.5 points over DPO on chat benchmarks. ORPO-β 91.41 vs. Zephyr-β 90.60 on AlpacaEval. — [2405.14734](https://arxiv.org/abs/2405.14734) [Abstract]; [2403.07691](https://arxiv.org/abs/2403.07691) [Full]
- DPO can leave preferred-response likelihood below the reference with growing KL in Japanese medical tuning. — [EMNLP Findings 2026](https://doi.org/10.18653/2026.findings-emnlp.716) [Abstract]
- DRO uses a value function on single-trajectory data, and RPO removes it citing variance and off-policy sensitivity. — [2405.19107](https://arxiv.org/abs/2405.19107), [2506.13702](https://arxiv.org/abs/2506.13702) [Abstract]
- Reward-weighted fine-tuning is applied to image-editing planning, citing a NeurIPS 2025 paper on conversation optimization that I did not read and whose ID I lack. — [2603.07148](https://arxiv.org/abs/2603.07148) [Snippet]
- Carried: DAR, ASFT, FPA, PCL-Reasoner, Lightning OPD. — [earlier notes](https://arxiv.org/html/2504.14177v1) [Summarized]

### Inferences
- G2D plus Meta FAIR suggest "offline vs. online" is partly a mislabel. Fresh data from a policy near the current one appears to carry the benefit. Offline value methods would not fix that if the data is uninformative. G2D's GRPO comparison uses G=2, and with G=4 the gap narrows by 1.6 points.
- Offline-only runs on human-preference data seem to fall behind more than on verifiable tasks. Only Meta FAIR tests this directly.

### Gaps
- I found no large AWR versus SFT study with seeds, and no IQL or CQL arm in any offline versus online comparison.

## Direct statements on why not: Levine, Schulman, Kumar, Lambert, Yang Song, DeepSeek, Kimi

### Takeaway
The earlier "none found from Schulman" is corrected. Schulman directly addressed this in 2022, and a secondary summary reports a December 2025 statement that value functions give little variance reduction on current tasks. Sutskever said in 2025 that value functions play little role today but will. I found no direct statement from Levine or Kumar on why Q-learning is not used, and none from Yang Song.

### Cited Findings
- **Schulman, TalkRL, Oct 2022, asked whether off-policy would work for RLHF:** he framed RLHF as model-based, with the reward model as the unknown part and the token transition known. He said small updates suffice with pretrained models. — [TalkRL transcript](https://www.talkrl.com/episodes/john-schulman/transcript) [Full]
- He said this works in part because the setting has been one time step. For a conversation rewarded only at the end, or a hard-to-simulate real system, "you would have to probably train a Q function or something like that", and he expected this to matter eventually. — [TalkRL transcript](https://www.talkrl.com/episodes/john-schulman/transcript) [Full]
- **Schulman, Cursor podcast, Dec 2025, secondary summary only:** value functions are unpopular because they seem not to help much on RLHF and verifiable-reward tasks, including tens of thousands of tokens. Their purpose is variance reduction, and they provide little of it here. It is hard to say why, and he expects a comeback. This is a note-taker's wording, not a transcript. — [Podchemy notes](https://www.podchemy.com/notes/john-schulman-on-dead-ends-scaling-rl-and-building-research-institutions-1fda9584-e1d8-54d4-8ae6-8a393eaa0529) [Summarized]; [episode](https://www.youtube.com/watch?v=29BYxvvF1iM) not read
- **Schulman, Dwarkesh, May 2024:** policy gradient is not the most sample-efficient, and fast learning at test time would lean more on in-context learning. This is not about Q-learning directly. — [transcript](https://rosetta.to/u/dwarkeshpatel/john-schulman-openai-cofounder-reasoning-rlhf-plan-for-2027-agi) [Full], auto-transcribed
- **Sutskever, Dwarkesh, Nov 2025:** he describes o1 and R1 as apparently using naive end-of-attempt signal, says value functions could short-circuit this after a dead end, and expects them to be used if not already. — [transcript](https://rosetta.to/u/dwarkeshpatel/ilya-sutskever-we-re-moving-from-the-age-of-scaling-to-the-age-of-research) [Full], auto-transcribed
- He also says anything value functions enable could be done without them more slowly, so they are not the most fundamental gap. — [transcript](https://rosetta.to/u/dwarkeshpatel/ilya-sutskever-we-re-moving-from-the-age-of-scaling-to-the-age-of-research) [Summarized]
- Dwarkesh attributes to the R1 paper the view that trajectories are too wide to map intermediate states to value. I did not verify this in R1, and the earlier notes also could not. — [same transcript](https://rosetta.to/u/dwarkeshpatel/ilya-sutskever-we-re-moving-from-the-age-of-scaling-to-the-age-of-research) [Full]
- **Levine co-authored papers, not direct answers:** frontier scaling of multi-turn RL is limited by sample and training cost and by API access, motivating critics at inference. — [PNLC 2505.18098](https://arxiv.org/abs/2505.18098) [Abstract] plus intro
- A value head is a different objective from next-token pretraining, which they link to worse generalization. — [SWEET-RL](https://arxiv.org/abs/2503.15478) [Abstract] plus intro
- A 2023 tweet lists offline RL for language models as a talk topic. — [X](https://x.com/svlevine/status/1639770434857218049) [Snippet]
- **Sutton, Dwarkesh, 2025:** defends TD as the basis of learning from long-term goals generally. He does not address its absence from LLM post-training in passages I read. — [transcript](https://www.dwarkesh.com/p/richard-sutton) [Full] for passages
- **Karpathy, Dwarkesh transcript:** a regex for value function, Q-learning, TD, policy gradient, off-policy, and critic had zero hits. — [transcript](https://www.dwarkesh.com/p/andrej-karpathy) [Full] by search only
- **Kumar:** course slides cover offline and online RL for reasoning, and no statement on why Q-learning is avoided surfaced. — [CS224R slides](https://cs224r.stanford.edu/slides/10_cs224r-rl_for_reasoning_lecture.pdf) [Snippet]
- **Tworek, Brown:** podcast listings mention RL and GRPO, and no value-function passage surfaced. — [MAD Podcast page](https://www.podrocket.ai/podcast/951df989-c796-4e34-9f19-327dff30a846/episode/3d428792-e28c-41f3-9af8-92fda05f3ab1) [Snippet]
- **Lambert:** no Q-learning discussion found beyond the RLHF book's note that GRPO sidesteps value learning from an LM backbone. — [RLHF book](https://rlhfbook.com/c/11-policy-gradients.html) [Summarized]
- **DeepSeek, Kimi (carried):** memory cost and last-token reward; training efficiency and doubt about credit assignment on CoT with recoverable mistakes. — [2402.03300](https://arxiv.org/html/2402.03300), [2501.12599](https://arxiv.org/html/2501.12599) [Summarized]

**Statements inside papers and surveys**
- A 2026 RL-centric survey gives two reasons for critic-free dominance: resettable batch sampling substitutes compute for a critic, and a full-size critic doubles memory. It adds that SAC-style methods are absent because backprop through a large critic is costly and discrete SAC assumes small action spaces. — [2606.21943](https://arxiv.org/abs/2606.21943) [Full]
- That survey also says these gaps need not be easy wins, since there may be good reasons for non-adoption. — [2606.21943](https://arxiv.org/abs/2606.21943) [Full]
- TBRM's authors conjecture that perceived difficulty of iterative bootstrapping at LLM scale is the reason. — [2505.15311](https://arxiv.org/html/2505.15311) [Full] passage
- Learn-to-Ask cites extrapolation error and divergence over effectively infinite histories and questions for rejecting Q-methods. — [2510.25441](https://arxiv.org/abs/2510.25441) [Full]
- An offline code paper argues a pretrained policy stays close to human reward data, so offline is effectively on-policy and PG is acceptable. — [2609.11956](https://arxiv.org/abs/2609.11956) [Full]
- AsyPPO's authors call critic avoidance pragmatic, given cost and failure under sparse reward and long horizon. Le Critique says lower λ should generally be avoided in LLM RL. — [2510.01656](https://arxiv.org/abs/2510.01656) [Abstract]; [2608.16739](https://arxiv.org/abs/2608.16739) [Full] passage
- A personal blog, AI-assisted by its own note, gives vocabulary max and bootstrapping delays as reasons. I give it low weight, and the earlier notes argue the vocabulary claim is mostly wrong. — [Zhang blog](https://jxzhangjhu.github.io/blog/2026/everything-about-rl-and-agentic-rl/) [Summarized]

### Inferences
- Schulman's 2022 reasoning anticipates the structural account: known transition, cheap rollouts, reward model as the only unknown. The 2025 summary adds an empirical claim (little variance reduction) without a mechanism. The earlier notes' martingale argument offers one candidate mechanism, but that remains my inference and does not come from him.
- No one I found cites a controlled experiment for their reason. These are judgments, not results.

### Gaps
- I could not read the December 2025 transcript. Caption retrieval returned nothing, so the most relevant statement rests on a third-party summary. Timestamp 16:57 is where to check.
- Yang Song: no query specifically targeted him before searching ended, so this is not a tested negative. Levine and Kumar: two queries, so a weak negative. Talks without transcripts remain unsearched.

## Controlled TD versus Monte Carlo at LLM scale

### Takeaway
The earlier "none found" is corrected, but only partly. One sweep exists at large scale: on SWE-bench, TD(0.7) beat both MC and TD(0) with a 70B critic. It is a turn-level critic for search, not training. At token level, evidence is one-sided toward λ=1, and I found no sweep on the same critic for policy training.

### Cited Findings

**Direct comparisons**
- SWE-bench: a critic with TD(λ) targets, at 1-step lookahead with 4 candidates, had success peak at λ=0.7, above λ=1 and λ=0, and success rose as γ approached 1 with MC targets. Values are figure-only. Experiments used 10 seeds with SEM on Verified-50, though it is unclear whether the sweep itself used them all. — [2505.13652](https://arxiv.org/abs/2505.13652) [Full]
- Internal inconsistency: that section says λ=0.7 is best while another figure caption uses a TD(0.8) critic. — [2505.13652](https://arxiv.org/abs/2505.13652) [Full]
- FETCH verifier, Table 3: TD(λ) 0.843 vs. MC 0.836 at BFS, and 0.852 vs. 0.848 with ensembling, at equal token cost. No seeds found, and differences under one point. — [2502.11183](https://arxiv.org/abs/2502.11183) [Full]
- Guo et al.: multi-step path consistency, which uses the end reward, beat single-step bootstrapping on small text-generation tasks (figure only). — [2106.07704](https://arxiv.org/abs/2106.07704) [Full]
- TBRM F.3: token-level BRM versus trajectory-level, same hyperparameters at 1.5B, with collapse for token-level. It tests structure more than target type. — [2505.15311](https://arxiv.org/html/2505.15311) [Full]
- TDRM: 1-step TD best at Best-of-1024 (58.4), 2-step best at Best-of-128 (55.4). A summary figure lists MC and TD types, but I saw no MC arm trained in the same way. — [2509.15110](https://arxiv.org/html/2509.15110v2) [Summarized] (sm)
- BRACE sweeps a correction window on BrowseComp-Plus: k=10 trails, while k=20 and k=100 stay within 0.01. This is a window sweep with an MC tail, not TD versus MC. — [2609.09783](https://arxiv.org/abs/2609.09783) [Full]

**One-sided statements at token level**
- Turn-PPO: in token MDPs, γ and λ must be 1, since even a small reduction makes early tokens invisible and training diverges. At turn level, γ=0.99 and λ=0.9 were stable and best (figure only). I read no token-level sweep data, so this is an assertion backed by reasoning. — [2512.17008](https://arxiv.org/abs/2512.17008) [Full]
- VC-PPO on 8K: without decoupled GAE 29.4, with it 41.9. The value target is λ=1 in the fix. Confounded with other parts of the recipe. — [2503.01491](https://arxiv.org/html/2503.01491) [Summarized] (sm)
- VinePPO: λ=1 worked best, as in two other papers it cites. — [2410.01679](https://arxiv.org/abs/2410.01679) [Full] passage
- T-PPO deliberately uses MC targets to keep the value estimates unbiased. — [2506.15050](https://arxiv.org/abs/2506.15050) [Full] passage
- Le Critique sets both λ to 1 and argues against lower values, reporting no sweep in what I read. — [2608.16739](https://arxiv.org/abs/2608.16739) [Full] passage
- A survey calls whether hybrid bootstrapping can beat MC variants an open question, and notes most LLM training defaults to MC because of sparse reward. — [2606.21943](https://arxiv.org/abs/2606.21943) [Full]
- GRPO-λ uses traces with λ of 0.98 or 0.99, without a critic. — [2510.00194](https://arxiv.org/abs/2510.00194) [Full] partial

### Inferences
- The combined pattern supports a horizon-based reading: at coarse steps (turns, verifier steps), intermediate λ can help. At token level, nobody seems to run below 1 with success. That is consistent with the earlier "critic resolution" and signal-scale argument, though every comparison is confounded by granularity, purpose, or recipe.
- The SWE result is partial evidence against ranking Monte Carlo sufficiency first in agent settings: Docker environments are non-resettable mid-episode, which fits the earlier notes' prediction of where TD should matter.

### Gaps
- Still missing: same critic, same data, λ swept from 0 to 1 at token and step levels, scored against resampled ground truth and on policy outcomes. This is the earlier notes' experiment 1 and remains unrun as far as I can find. SWE's sweep values need reading from its figure.

## Retention: does value or offline training damage pretrained capabilities?

### Takeaway
Measurements exist for on-policy RL, SFT, offline preference methods, and one residual-Q method. They show KL distance predicts forgetting and that offline SimPO behaves like SFT. I found no retention measurement for token-level TD or offline Q-learning updates on LLM weights. RL's protective effect is not absolute.

### Cited Findings
- RL's Razor, Qwen 2.5 3B: forgetting tracks KL from the base model, with quadratic fit R²=0.71 on LLMs. On-policy GRPO and 1-0 Reinforce reach the same task score at smaller KL. Offline SimPO resembles SFT, so the authors credit on-policy data rather than negative gradients. No seed count found. — [2509.04259](https://arxiv.org/abs/2509.04259) [Full]
- Continual post-training on Qwen2.5-VL-7B: forgetting measure SFT -10.4, ReMax -3.8, GRPO -2.3, RLOO -2.1. Average accuracy SFT 54.0, GRPO 60.0. — [2507.05386](https://arxiv.org/abs/2507.05386) [Full]
- Counter-evidence: GRPO shows considerable forgetting with ProofWriter as target, mostly on GSM8K, also Countdown and MMLU-Pro. The authors recast much of this as recoverable drift. Three runs. — [2605.30148](https://arxiv.org/abs/2605.30148) [Full]
- Value-based, frozen-weights form: Q-Adapter on Llama-3.1, Academy domain. MMLU base 67.68, Q-Adapter 66.40, SFT 63.49. GSM8K 84.46, 77.86, 71.65. IFEval 79.19, 68.14, 60.60. So it retains better than SFT and Replay but still loses capability on some benchmarks. — [2407.03856](https://arxiv.org/abs/2407.03856) [Full]
- Sequential SFT then DPO or RLHF forgets the first stage, and joint training is proposed with gains up to 23%. — [2410.15483](https://arxiv.org/abs/2410.15483) [Abstract]
- Learn-to-Ask claims preservation of general capabilities on nine public benchmarks. The appendix was not read. — [2510.25441](https://arxiv.org/abs/2510.25441) [Full] claim only
- ARMOR attributes instability to over-optimization, and it argues reverse KL gives insufficient coverage of the reference distribution. — [2607.10481](https://arxiv.org/abs/2607.10481) [Abstract]
- Q♯ KL from reference 6.46 against PPO 69.52, with units unconfirmed by the earlier notes. — [2502.20548](https://arxiv.org/html/2502.20548) [Summarized] (sm)
- Offline policy gradient collapse: pass@1 of 0 by epoch 7 at 0.5B, across all model families. This shows divergence rather than selective forgetting. — [2609.11956](https://arxiv.org/abs/2609.11956) [Full]

### Inferences
- If RL's Razor generalizes, off-policy value updates could lose its implicit KL bias, as SimPO did. This is extrapolation from a preference loss, and no direct test exists. Steering avoids it by not updating the base model.
- Q-Adapter's drops on IFEval and GSM8K suggest residual Q is not a free pass, though I did not check whether reward scale tuning changes this.

### Gaps
- Open measurement: retention under TBRM, ReVal, OREO, or ILQL-style updates, at matched KL against GRPO. This is the earlier notes' experiment 8, and I found no one reporting it.

## Every reported pitfall and every stated open problem found

### Takeaway
Pitfalls cluster around critic fit at long horizons, drift and collapse under reuse, offline data quality, and weak evaluation practice. Authors' open problems repeat one theme: bootstrapping, SAC-style updates, and non-verifiable, long-horizon agents remain untested.

### Cited Findings

**Critic and value pitfalls**
- Value Flattening; implicit variance penalty and correlated updates. — [SP3O](https://arxiv.org/abs/2609.18708) [Full]
- Asymmetric advantages from MSE on sparse rewards. — [HL-Gauss](https://arxiv.org/abs/2608.02181) [Full]
- New head dominates gradient norm; clipping saturates. — [S3AC](https://arxiv.org/abs/2610.35518) [Full]
- Critic collapses to zero when no rollout succeeds. — [LVRL](https://arxiv.org/abs/2610.15840) [Full]
- Initialization bias and reward decay under λ<1. — [VC-PPO](https://arxiv.org/html/2503.01491) [Summarized] (sm)
- Near-chance action ranking despite high explained variance. — [VinePPO](https://arxiv.org/html/2410.01679) [Summarized] (sm)
- Negative EV and rank correlation 0.11, 0.16 on TD targets. — [CompPO](https://arxiv.org/html/2608.21501) [Summarized] (sm)
- Scalar value head diverges from pretraining objective. — [SWEET-RL](https://arxiv.org/abs/2503.15478) [Abstract] plus intro
- Stale critic converges to the behavior policy's value; V-trace fails at terminal reward. — [BRACE](https://arxiv.org/abs/2609.09783) [Full]
- Value hacking under search. — [2505.13652](https://arxiv.org/abs/2505.13652) [Full]
- Common offset in advantages survives PPO clipping and sampling mismatch, causing drift. — [T5](https://arxiv.org/abs/2609.32791) [Full]
- Learning rate is very sensitive, and the critic needs a larger value than the actor. — [Turn-PPO](https://arxiv.org/abs/2512.17008) [Full]

**Q-learning and residual pitfalls**
- Token-level DQN never above zero; ILQL over 10 days on one task. — [ArCHer](https://arxiv.org/html/2402.19446) [Summarized]
- Token-level BRM collapse. — [TBRM](https://arxiv.org/html/2505.15311) [Full]
- Direct Q target drift and divergence. — [ROVER](https://arxiv.org/abs/2509.24981) [Full]
- Uncalibrated initialization and collapse at low β. — [ReVal](https://arxiv.org/abs/2603.23355) [Full]
- Offline Q needs extrapolation over unseen actions and histories. — [Learn-to-Ask](https://arxiv.org/abs/2510.25441) [Full]
- ILQL extraction issues are sometimes over-read; ILQL's own text faults AWR and naive extraction, not its own method. — [earlier notes via 2206.11871](https://arxiv.org/html/2206.11871v2) [Summarized]

**Reuse, off-policy, and offline pitfalls**
- Heavy-tailed weights and collapsing effective sample size under asynchrony. — [2602.17616](https://arxiv.org/abs/2602.17616) [Abstract]
- Granularity mismatch plus IS variance causing collapse. — [SORL](https://arxiv.org/abs/2511.20718) [Abstract]
- Multiple inner updates caused entropy failure in both directions, attributed to the update rule and not the critic. Authors acknowledge confounds, per the earlier notes. — [RFPO](https://arxiv.org/html/2609.37119v1) [Full] passage
- KL-in-reward GRPO collapsed at all three model sizes. — [FRPO](https://arxiv.org/abs/2601.10201) [Full]
- Primacy bias under high replay. — [LoRR 2508.06412](https://arxiv.org/abs/2508.06412) [Abstract]
- Offline collapse across families. — [2609.11956](https://arxiv.org/abs/2609.11956) [Full]
- Data dependence, for example GLIDER 68.3 mixed vs. 29.7 expert-only. — [GLIDER](https://arxiv.org/html/2505.19761) [Summarized] (sm)
- Excess warm-up yields less informative preference data. — [G2D](https://arxiv.org/abs/2605.21266) [Full]
- Offline metrics mismatch production. — [SalesLoop](https://arxiv.org/abs/2607.20655) [Abstract]
- Average OPE gains hide subgroup harm. — [2510.17173](https://arxiv.org/abs/2510.17173) [Abstract]

**Evaluation pitfalls**
- No seed variance on main results, and checkpoints selected on reported benchmarks. — [S3AC](https://arxiv.org/abs/2610.35518) [Full]
- Authors warn point estimates do not establish significance. — [T5](https://arxiv.org/abs/2609.32791) [Full]
- Baseline swings across one group's papers. — [DVPO](https://arxiv.org/html/2512.03847), [DFPO](https://arxiv.org/html/2602.05890) [Summarized] (sm)
- Differences within seed noise: the authors decline to rank SR-PPO against GRPO. — [SR-PPO](https://arxiv.org/abs/2606.25451) [Full]
- Critic-size conclusions conflict by task. — [2505.13652](https://arxiv.org/abs/2505.13652) [Full]; [GenAC](https://arxiv.org/html/2604.10701v1) [Summarized]

**Stated open problems**
- Whether hybrid bootstrapping beats MC variants; whether process rewards or critics allow deeper bootstrapping at scale. — [2606.21943](https://arxiv.org/abs/2606.21943) [Full]
- SAC-style gradient-through-critic updates, enabled by smaller critics. — [2606.21943](https://arxiv.org/abs/2606.21943) [Full]
- Value-aware auxiliary objectives during pretraining to bridge logits and scalar values. — [2606.21943](https://arxiv.org/abs/2606.21943) [Full]
- Systematic comparison across task type, reward structure, and model scale. — [2606.21943](https://arxiv.org/abs/2606.21943) [Full]
- The survey calls for a dedicated survey of offline RL in the LLM context. — [2606.21943](https://arxiv.org/abs/2606.21943) [Full]
- Ultra-long-horizon agents (50 to 100+ turns), where turn-level credit may fail and deeper hierarchies are conjectured. Open-world agents without verifiable rewards. — [2604.09459](https://arxiv.org/abs/2604.09459) [Full] passage
- Actor-critic in agentic settings, and seed variability. — [S3AC](https://arxiv.org/abs/2610.35518) [Full]
- Distilling LLM value oracles into smaller learned critics, and extending step-level credit to math. — [LVRL](https://arxiv.org/abs/2610.15840) [Full]
- More sophisticated KL baselines; verification across models and scales. — [FRPO](https://arxiv.org/abs/2601.10201) [Full]
- Q-learning for offline code. — [2605.28409](https://arxiv.org/html/2605.28409v1) [Summarized]
- Retraining critics on adversarial trajectories found by search. — [2505.13652](https://arxiv.org/abs/2505.13652) [Full]

### Inferences
**How this changes the earlier ranking (my judgment; no experiment separates these):**
- *Monte Carlo sufficiency* stays first for verifiable single-turn text, now with a direct Schulman statement behind it. It weakens further for non-resettable agents, where SWE's λ=0.7 is the first supporting data.
- *Non-merging prefixes* stays second as an argument, but this census adds no direct test. ROVER states tree structure explicitly, and it uses tree structure for a different end.
- *Critic resolution* moves up in evidence: Value Flattening, calibration studies, and token-level λ fragility all point at it, and they are measured rather than argued.
- *Compute* weakens further, given a 397B critic run at +27 to 40% wall time, if that holds.
- *Incentives* gain support from the survey's map of research effort, though that shows density, not cause.
- A new candidate: **the reward-model pattern absorbs offline RL's motivation on real logs**. Every live deployment I found uses it.

### Gaps
- This list is limited to what I read. Pitfall reporting is itself biased toward authors motivating their fix. Failed value-based attempts at frontier labs remain unobservable.
