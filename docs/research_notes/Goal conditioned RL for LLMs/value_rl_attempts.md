# Empirical record of value-based, offline, and Q-learning RL on language models (2019 to November 2026)

Verification tags used below. **[PDF]**: I read the numbers in text extracted from the paper's PDF. **[HTML]**: taken from the arXiv HTML full text through a fetch-and-summarize tool, so the numbers are likely right but were not read by eye; a few were spot-checked and matched. **[ABS]**: abstract page only. **[SNIPPET]**: search result text only, full paper not read. Almost all results are the proposing authors' own, and I found almost no independent replications.

## What did value-based work on language models achieve (the named candidates, 2019 to 2024)?

### Takeaway
Before 2024, value-based work on language models stayed at about 100M to 345M trainable parameters, or else froze the LLM and trained a separate value model for guided decoding (up to LLaMA 7B). It usually beat fine-tuning on rewards that fine-tuning cannot target. Several later papers record token-level Q-learning failing or being impractically slow: token-level DQN never scored above zero, and ILQL took more than 10 days on one task and did poorly at 1B.

### Cited Findings

**Corrections to the lead list**
- Q-SFT's authors are Joey Hong, Anca Dragan, and Sergey Levine, not Kumar et al. — [ICLR 2025 poster / arXiv 2411.05193](https://www.iclr.cc/virtual/2025/poster/27935) [SNIPPET]
- Decision-Pretrained Transformer (arXiv 2306.14892) studies transformers on bandits and MDPs. Its abstract does not cover language tasks, so it is not an LLM attempt. — [arXiv 2306.14892](https://arxiv.org/abs/2306.14892) [ABS]
- QAM (Li and Levine, ICLR 2026) is a continuous-action method evaluated on OGBench. I found no application to language models. The nearest relative is Discrete Adjoint Matching, a separate paper on diffusion-based LLMs. — [QAM poster](https://iclr.cc/virtual/2026/poster/10006800), [DAM](https://arxiv.org/abs/2602.07132v2) [SNIPPET]

**Way Off-Policy (Jaques et al., 2019; ICLR 2020 version)** [HTML]
- Model and scale: VHRED hierarchical seq2seq (not a transformer), 20,000-word action space, responses capped at 30 tokens. — [arXiv 1907.00456](https://arxiv.org/html/1907.00456)
- Data: over 40 dialog models were trained on movie dialogs and Reddit. The deployed batch had 14,232 input and response pairs, and 90 Mechanical Turk workers gave 718 ratings. — [arXiv 1907.00456](https://arxiv.org/html/1907.00456)
- Total human rating: KL-control Q 13.98 (±1.81) and KL-control Ψ 14.67 (±1.82), versus Batch Q 11.91 (±1.58) and discrete BCQ 10.58 (±1.55). — [arXiv 1907.00456](https://arxiv.org/html/1907.00456)
- Limit: the RL models raised elicited human reward but not quality ratings, and the authors say their rewards are an imperfect proxy for quality. — [arXiv 1907.00456](https://arxiv.org/html/1907.00456)

**ILQL (Snell et al., 2022)** [HTML]
- Model: GPT-2 small for all transformers (random initialization for Wordle). Training needs three transformers: behavior, Q/V, and target. — [arXiv 2206.11871](https://arxiv.org/html/2206.11871v2)
- Data and length: 4 million Reddit comments, 214,930 human Wordle games from tweets, and Visual Dialogue; maximum sequence length 1024 (512 for Reddit). — [arXiv 2206.11871](https://arxiv.org/html/2206.11871v2)
- Visual Dialogue "y/n" reward (higher is better): ILQL -5.57, single-step RL -5.91, Decision Transformer -6.70, per-token CQL -7.32, filtered fine-tuning -7.48, ψ-learning -10.05, fine-tuning -10.85. — [arXiv 2206.11871](https://arxiv.org/html/2206.11871v2)
- On the "standard" reward there is no ILQL gain: ILQL -5.21, single-step RL -5.14, filtered fine-tuning -5.07, fine-tuning -5.25. — [arXiv 2206.11871](https://arxiv.org/html/2206.11871v2)
- Reddit upvotes (real): ILQL 9.83, filtered fine-tuning 7.06, single-step RL 6.23, fine-tuning 4.87. Natural Wordle: ILQL -2.13, single-step RL -2.23, filtered fine-tuning -2.38, fine-tuning -2.61. — [arXiv 2206.11871](https://arxiv.org/html/2206.11871v2)
- Costs and limits: about 2x training time over supervised, runs of up to 72 V100 hours, and 5.10 seconds per dialogue at inference. The authors warn the method may fail on highly suboptimal data. — [arXiv 2206.11871](https://arxiv.org/html/2206.11871v2)

**Independent tests of ILQL and token-level Q-learning**
- APA paper: offline on the HH dataset at 125M and 1B, AWR typically beat ILQL, and both did poorly with larger models. Values appear only in a figure. — [arXiv 2306.02231](https://arxiv.org/html/2306.02231v2) [HTML]
- ArCHer paper: token-level ILQL took more than 10 days to converge on one task, and token-level DQN was left out of plots because it never reached non-zero performance. — [arXiv 2402.19446](https://arxiv.org/html/2402.19446) [HTML]
- Sodhi et al. (2023): on ABCD dialogue with distilGPT2, Decision Transformer 0.321, fine-tuning on top-return data 0.307, teacher forcing 0.276, PPO 0.274 (1.95 versus 1.24 hours per epoch against DT). ILQL as a ranker scored 0.285 versus 0.251 for teacher forcing. — [arXiv 2307.12425](https://arxiv.org/html/2307.12425) [HTML]
- Sodhi et al. scale: GPT2-Medium DT 0.334 versus teacher forcing 0.278. The authors studied only small and medium models because of compute and say results may not extend to billion-parameter models. The prose gain claims (33%, 55%) appear larger than their tables support, so use the table values. — [arXiv 2307.12425](https://arxiv.org/html/2307.12425) [HTML]

**ArCHer (Zhou et al., 2024): TD critic at utterance level, policy gradient at token level** [HTML]
- Models: GPT-2 (about 100M) actor with RoBERTa-base critic. A Mistral 7B actor appears only as a single ablation. — [arXiv 2402.19446](https://arxiv.org/html/2402.19446)
- Sample efficiency: on Twenty Questions, PPO needed more than 100k samples to pass a return of -17, while ArCHer needed fewer than 1000, the authors' "100x" claim. — [arXiv 2402.19446](https://arxiv.org/html/2402.19446)
- Offline Twenty Questions: ArCHer with IQL + AWR -14.1, Filtered BC -15.4, BC -16.8, IQL + REINFORCE -20. The authors call these offline results preliminary. — [arXiv 2402.19446](https://arxiv.org/html/2402.19446)

**NLPO / RL4LMs (Ramamurthy et al., 2022; online actor-critic, not offline)** [HTML]
- Models: GPT-2 (117M) and T5-base (220M). The critic is a copy of the policy with a fresh scalar final layer, trained with GAE. — [arXiv 2210.01241](https://arxiv.org/html/2210.01241)
- IMDB sentiment score: supervised 0.539, PPO 0.602, NLPO 0.611, PPO+supervised 0.626, NLPO+supervised 0.620. The human evaluation ranking puts Supervised+NLPO on top, and Supervised at or above Supervised+PPO. — [arXiv 2210.01241](https://arxiv.org/html/2210.01241)
- Efficiency claim: a 220M model with supervision plus NLPO beat a 3B supervised model. — [arXiv 2210.01241](https://arxiv.org/html/2210.01241)

**Guided decoding with a frozen LLM and a separate value model**
- CriticControl (2022): frozen GPT-2 medium, critic trained actor-critic style. Topic success 0.89 versus FUDGE 0.78 and PPLM 0.45. Sentiment 0.90 versus GeDi 0.84, while its table's PPO row scores 0.94 and PPO-CriticControl 0.99. — [arXiv 2212.10938](https://arxiv.org/abs/2212.10938) [PDF]
- Q* (2024): Q-value model fitted by fitted-Q iteration, best rollout rewards, or stronger-model completions, used in A*-style search. GSM8K on Llama-2-7b: MetaMath 65.2, PPO (QVM) 67.6, Best-of-N (QVM) 74.5, Q* (QVM) 78.8, Q* (PRM+QVM) 80.8. — [arXiv 2406.14283](https://arxiv.org/html/2406.14283) [HTML]
- Q* on MATH with DeepSeek-Math-7b: 50.8 to 55.4. The authors favor best-rollout labels as most robust, which is a Monte Carlo rather than a bootstrapped label. — [arXiv 2406.14283](https://arxiv.org/html/2406.14283) [HTML]
- VAS (2024): LLaMA 7B frozen, and a separate value network trained on data from the base policy only, which avoids alternating policy and value updates. Summarization uses SEAHORSE (96K) and dialogue uses HH (about 161K). — [arXiv 2405.06639](https://www.arxiv.org/pdf/2405.06639) [PDF]
- VAS head-to-head win rates on summarization, average across three attributes: versus SFT 75.0%, PPO 60.1%, FUDGE 59.7%, PPO+MCTS 57.0%, Best-of-128 49.1%. VAS matches Best-of-128 at at least 6x lower FLOPs by the authors' figure. — [arXiv 2405.06639](https://www.arxiv.org/pdf/2405.06639) [PDF]
- VAS failure report on PPO: across three codebases and over 20 hyperparameter settings, the authors found PPO unstable on HH and report the best they could get. — [arXiv 2405.06639](https://www.arxiv.org/pdf/2405.06639) [PDF]
- VAS on a black-box model: GPT-3.5 tool use went from about 17% zero-shot, to 62.8% one-shot, to 84.5% one-shot plus VAS. — [arXiv 2405.06639](https://www.arxiv.org/pdf/2405.06639) [PDF]

**Q-SFT (Hong, Dragan, Levine; ICLR 2025)** [HTML]
- Models: GPT2-medium for text, LLaVA-1.6 for ALFWorld, random initialization for Chess and Wordle, and an RT-1 style transformer for robotics. The authors say they chose GPT-2 because state-of-the-art models often expose only inference APIs. — [arXiv 2411.05193](https://arxiv.org/html/2411.05193v2)
- Language games: Chess Q-SFT 0.15, SFT 0.11, ILQL 0.09. Wordle ILQL -2.08, Q-SFT -2.11, SFT -3.81. 20Q ReAct -13.2 (GPT-3.5), Q-SFT -13.1, ILQL -14.2, SFT -17.3. — [arXiv 2411.05193](https://arxiv.org/html/2411.05193v2)
- ALFWorld (success): Q-SFT beat ILQL and SFT on all six tasks, for example Clean 19 versus 0 and 0. ReAct with GPT-4V beat Q-SFT on Pick (45 versus 39) and Pick2 (24 versus 21). — [arXiv 2411.05193](https://arxiv.org/html/2411.05193v2)
- WebShop: Q-SFT 0.63, ReAct 0.60, Offline ArCHer 0.57, SFT 0.55. — [arXiv 2411.05193](https://arxiv.org/html/2411.05193v2)
- Data: 625K chess trajectories, 20K Wordle, 100K 20Q. Other sizes render ambiguously in the HTML (likely 12k WebShop, 10k ALFWorld, 300k robotics), so check the PDF before citing them. — [arXiv 2411.05193](https://arxiv.org/html/2411.05193v2)

**Reward conditioning (not value-based, but a common comparator)**
- Quark (2022), GPT2-large: average max toxicity 0.196 versus PPO 0.218, DExperts 0.314, GPT-2 0.527. — [arXiv 2205.13636](https://arxiv.org/abs/2205.13636) [PDF]

**Early soft Q and offline dialogue, abstract level only**
- Guo et al. "Efficient (Soft) Q-Learning for Text Generation with Limited Good Data" (2021) and CHAI (2022) exist as described, but their abstracts give no numbers. — [arXiv 2106.07704](https://arxiv.org/abs/2106.07704), [arXiv 2204.08426](https://arxiv.org/abs/2204.08426) [ABS]
- ILQL's own comparison puts CHAI at over 30 hours of caching preprocessing on a V100 and 12.13 seconds per dialogue. — [arXiv 2206.11871](https://arxiv.org/html/2206.11871v2) [HTML]

### Inferences
- Value-based methods mainly helped when fine-tuning on the data cannot reach the objective, such as stochastic or subjective rewards or dialogue utility, and gave about no gain on rewards aligned with the data (ILQL's "standard" Visual Dialogue reward).
- The token-level failure evidence (DQN at zero, ILQL at 10+ days, poor at 1B) comes from competing authors' reimplementations, so tuning effort is a live confound.

### Gaps
- Exact ILQL and AWR values on 125M and 1B in the APA paper are only in a figure.
- I did not read Guo et al. or CHAI full texts. ETPO (entropy-regularized token-level policy optimization) was seen only through a third-party review, and I did not confirm its ID or venue.

## What about recent work (2024 to 2026)?

### Takeaway
Since late 2024 there are real value-based attempts at 1.5B to 8B on math and agent tasks, reporting gains of a few points over SFT, DPO, or GRPO: OREO, ShiQ, TBRM, Q♯. DVO reached 70B using MCTS targets. At frontier sizes, learned value functions appear only as search heuristics in theorem provers (Aristotle at over 200B), with no measured value contribution. I found no bootstrapped token-level Q-learning at tens of billions of parameters. The offline runs at 32B use policy-style losses with no value function.

### Cited Findings

**Lead status**
- "Trust the Process": two searches found no such paper. Closest actual matches are TBRM, ShiQ's multi-step loss, and the GFlowNet work below. I cannot confirm this lead exists under that name. — [search result, closest non-matching DPPO paper](https://arxiv.org/abs/2602.04879)
- Q♯ is not offline. It alternates data collection and updates, unlike CD and VAS. — [arXiv 2502.20548](https://arxiv.org/html/2502.20548) [HTML]
- SCoRe uses REINFORCE with a KL penalty, and I saw no value function mentioned. MATH on Gemini 1.5 Flash: Acc@t2 64.4 versus base 41.4. HumanEval on Gemini 1.0 Pro: 64.6 versus 56.7. — [arXiv 2409.12917](https://arxiv.org/html/2409.12917) [HTML]
- SPCT (DeepSeek-GRM) is a reward model: rejective fine-tuning, then GRPO. It is not a value function for the policy. A "SelfCritic" method from DeepSeek was not found. — [arXiv 2504.02495](https://arxiv.org/abs/2504.02495) [SNIPPET]
- Critic-RM (Meta) is also a reward model. It reports 3.7% to 7.3% better reward modeling accuracy and uses no MCTS or value network that I could find. — [NAACL 2025](https://preview.aclanthology.org/setup/2025.naacl-long.573) [SNIPPET]
- Llemma: no learned value function or RL training found. A Princeton thesis used Llemma-7b with GPT-4 as the evaluator. — [Princeton thesis](https://dataspace.princeton.edu/handle/88435/dsp01w3763b12c) [SNIPPET]
- "ReAct/Rainbow" Q for tools: I found no Rainbow-style work. ReAct appears only as a prompting baseline in these tables. — [arXiv 2411.05193](https://arxiv.org/html/2411.05193v2) [HTML]

**Soft Bellman and Q-function objectives on LLMs**
- OREO (Dec 2024, ACL Findings 2025): offline soft Bellman objective with a separate value network, on Qwen2.5-Math-1.5B and DeepSeekMath-7B, sampling 10 or 16 responses per query. — [arXiv 2412.16145](https://arxiv.org/html/2412.16145) [HTML]
- OREO accuracy (1.5B GSM8K / 1.5B MATH / 7B GSM8K / 7B MATH): SFT 73.5, 47.5, 82.9, 46.8. Rejection sampling 74.9, 50.3, 83.6, 47.2. DPO 74.4, 49.2, 82.4, 47.2. OREO 77.3, 52.5, 85.9, 49.2. — [arXiv 2412.16145](https://arxiv.org/pdf/2412.16145) [PDF for main rows]
- OREO on ALFWorld (3,119 trajectories, MiniCPM-2B): 79.1 unseen and 80.7 seen, versus DPO 69.4 and 64.3. Limits: compute forced iterative and search tests to 1.5B, and the authors note limited per-step value accuracy. — [arXiv 2412.16145](https://arxiv.org/html/2412.16145) [HTML]
- DVO (Feb 2025): treats the LLM as a soft Q-function, MSE against stepwise values from MCTS or an outcome model. MCTS worked better, with search width limited to 5 by compute, and offline only. — [arXiv 2502.13723](https://arxiv.org/html/2502.13723) [HTML]
- DVO results, MATH: Llama-3-70B 40.3 versus 36.7 (best baseline), Llama-3-8B 26.5 versus 24.1, DeepSeek-Math-7B 47.6 versus 46.0. It lost on ARC-C (81.7 versus 82.0). Data was 10,000 MetaMath problems per round. — [arXiv 2502.13723](https://arxiv.org/html/2502.13723) [HTML]
- ShiQ (Cohere, May 2025; NeurIPS 2025): offline token-level loss with logits as Q and a multi-step extension, on Cohere R7B (7B). The authors say naive Q-learning needs a third target network, which is memory-costly. — [arXiv 2505.11081](https://arxiv.org/html/2505.11081v1) [HTML], [NeurIPS page](https://neurips.cc/virtual/2025/poster/118082) [SNIPPET]
- ShiQ results are figure-only in the text: comparable to CoPG on HH with wider reward range than DPO and DRO, and better than multi-turn DPO and CoPG on BFCL-V3. Limits: it needs a reliable reward model and was tested offline only. — [arXiv 2505.11081](https://arxiv.org/html/2505.11081v1) [HTML]
- TBRM (May 2025): logits as Q, a single squared trajectory-level residual, no critic or ratios, on verl with Qwen2.5-Math 1.5B and 7B, about 17.4k DAPO prompts, response length 2048. — [arXiv 2505.15311](https://arxiv.org/html/2505.15311) [HTML]
- TBRM 7B results (AIME24 / AMC23 / MATH500): PPO n=1 25.4, 63.4, 76.4. TBRM n=1 24.1, 63.4, 78.6. GRPO n=4 28.9, 66.8, 79.8. TBRM n=4 30.5, 68.4, 79.8. — [arXiv 2505.15311](https://arxiv.org/pdf/2505.15311) [PDF]
- TBRM efficiency: compared with PPO, 22.5% less training time and 33% less GPU memory. TBRM n=1 is 3.1x faster than GRPO n=4, though GRPO leads it by about 1.27 points on average at 7B. — [arXiv 2505.15311](https://arxiv.org/pdf/2505.15311) [PDF], [HTML](https://arxiv.org/html/2505.15311)
- Q♯: distributional value of the reference policy, trained with a Llama 3.2 1B or 3B value model guiding policies up to Llama 3.1 70B. Default is two iterations. MATH on 70B: 60.6 to 63.1 (1B value) and 64.1 (3B value). — [arXiv 2502.20548](https://arxiv.org/html/2502.20548) [HTML]
- Q♯ versus PPO, MATH: reference 58.6, reference+Q♯ 61.9, PPO 68.4, PPO+Q♯ 71.1. KL from reference: Q♯ 6.46, PPO 69.52. Cost: PPO about 20 hours on 4 H100s, Q♯ about 5 hours on one H100. — [arXiv 2502.20548](https://arxiv.org/pdf/2502.20548) [PDF]
- Q♯ synthetic star-graph result: policy methods stay at random-guess level while Q♯ reaches near-perfect accuracy. — [arXiv 2502.20548](https://arxiv.org/html/2502.20548) [HTML]

**Actor-critic with offline or replay data on agent tasks**
- GLIDER (May 2025): offline hierarchical, IQL-style expectile value and AWAC-style actor, with critic MLPs on a frozen backbone; 7B to 8B with LoRA. ScienceWorld unseen on Llama-3-8B: 68.34 versus 52.33 (ETO). — [arXiv 2505.19761](https://arxiv.org/html/2505.19761) [HTML]
- GLIDER data sensitivity: 1:2 expert to medium mix 68.3, expert-only 29.7, medium-only 36.0. — [arXiv 2505.19761](https://arxiv.org/html/2505.19761) [HTML]
- NLAC (Hong et al., NeurIPS 2026): LLM critic that outputs text rather than scalars, trained off-policy; Qwen2.5-7B and QwQ-32B. τ-bench retail on QwQ: NLAC replay 0.58, online 0.56, PPO 0.52, GRPO 0.49. — [arXiv 2512.04601](https://arxiv.org/html/2512.04601) [HTML]
- NLAC limit: on single-step MATH it does not win (QwQ: PPO 73.4, NLAC 72.7, NLAC replay 71.9), because the critic has no action-level credit to give. A scalar Monte Carlo critic's explained variance was higher than NLAC's own critic (retail 0.41 versus 0.33). — [arXiv 2512.04601](https://arxiv.org/html/2512.04601) [HTML]
- SAC-GLAM: SAC with hindsight relabeling on LLM agents, reported as better than on-policy methods on classic multi-goal environments, with no numbers or base models in the abstract. — [arXiv 2410.12481](https://arxiv.org/abs/2410.12481) [ABS]

**Off-policy, ratio-free objectives with no learned critic**
- OAPL (Feb 2026): log-ratio regression to an advantage from a group-based V* estimate, tolerating lags over 400 gradient steps, on Qwen3-4B and DeepSeek-R1-Distill-Qwen-14B. It claims match or better than DeepCoder with about 200K versus 650K samples, though the authors could not reproduce DeepCoder's reported 60.6. — [arXiv 2602.19362](https://arxiv.org/html/2602.19362) [HTML]
- Sakhi et al. (May 2026): this family optimizes toward more pessimistic targets than nominal, and OAPL can be unstable for small β. Qwen3-8B, plots only. — [arXiv 2605.28150](https://arxiv.org/html/2605.28150) [HTML]
- FPA (Sep 2025): offline policy gradient, Pass@1 average on Qwen3-4B-Base: SFT 40.79, A*-PO 44.82, Off-RL 46.26, DPO 47.85, FPA 51.77. MATH500 73% in about 3 hours on 2 H200s versus about 17 hours for DAPO. — [arXiv 2509.19893](https://arxiv.org/html/2509.19893) [HTML]
- PCL-Reasoner-V1.5 (Jan 2026): 32B, offline loss with reward ±1 on geometric-mean token probability, no importance sampling and no critic, 30,215 samples, 800 steps, positive samples up to 48K tokens. — [arXiv 2601.14716](https://arxiv.org/html/2601.14716) [HTML]
- PCL-Reasoner results: AIME 2024 85.7 to 90.9, AIME 2025 84.2 to 85.6, over its SFT parent. No numeric GRPO comparison is reported, and each AIME set has only 30 problems. — [arXiv 2601.14716](https://arxiv.org/html/2601.14716) [HTML]
- Lightning OPD (Apr 2026, NVIDIA): teacher log-probability gap as advantage on fixed rollouts, 3.6x to 4x cheaper than on-policy distillation, with 8B AIME24 69.9 versus 68.5. On Qwen3-30B-A3B it reached 71.0 versus SFT 66.8, while standard OPD ran out of memory. It needs the same teacher for SFT and OPD. — [arXiv 2604.13010](https://arxiv.org/html/2604.13010) [HTML]
- Offline RLOO for code (May 2026): Qwen2.5-Coder 0.5B and 7B on CodeNet. On 7B competition problems pass@1 went 1.42 (base), 1.38 (SFT), 2.67 (RLOO with GRPO advantage). It gave little benefit on MBPP (base 64.4, GRPO advantage 64). The authors suggest Q-learning as future work. — [arXiv 2605.28409](https://arxiv.org/html/2605.28409v1) [HTML]

**Direct offline versus online comparison**
- Meta FAIR (Jun 2025), Llama-3.1-8B, Math500: seed 47.4, offline DPO 53.7, semi-online DPO (s=100) 58.9, online DPO 58.7, GRPO 58.1. — [arXiv 2506.21495](https://arxiv.org/html/2506.21495) [HTML]
- Same paper, AlpacaEval (GPT-4-1106 judge): seed 27.3, offline DPO 53.2, online DPO 83.1, GRPO 75.2. Refreshing data periodically matched fully online training on math; s=100 was too unstable on non-verifiable tasks. — [arXiv 2506.21495](https://arxiv.org/html/2506.21495) [HTML]

**GFlowNet and flow-balance training**
- FlowRL (Sep 2025): reward-distribution matching derived from trajectory balance, with a learned partition MLP that is not a critic, 8 rollouts per prompt. Avg@16 on 32B: FlowRL 48.39, PPO 43.25, GRPO 38.34. On 7B: 35.63, 31.98, 32.48. — [arXiv 2509.15207](https://arxiv.org/html/2509.15207) [HTML]
- FlowRL mixed results: on 32B it trails PPO on AIME24 (23.95 versus 26.87). Removing importance sampling drops the 7B average from 35.63 to 26.71. No error bars appear in what I read. — [arXiv 2509.15207](https://arxiv.org/html/2509.15207) [HTML]
- Flow of Reasoning (trajectory balance, step-level) and PRM-guided GFlowNets exist, and both report gains; I read snippets only. — [arXiv 2406.05673](https://arxiv.org/pdf/2406.05673), [arXiv 2504.19981](https://arxiv.org/html/2504.19981v2) [SNIPPET]

**Value functions in theorem provers**
- Aristotle (Harmonic): MCTS-style search with a learned value function, using the same model over 200B parameters for policy and value. Value targets are proven states and heavily explored unproven or disproven states. It solved 5 of 6 IMO 2025 problems. The paper has no ablation isolating value. — [arXiv 2510.01346](https://arxiv.org/html/2510.01346v1) [HTML]
- AlphaProof (Nature): an AlphaZero-inspired agent with about 80 million formalized statements. It solved 3 of 5 non-geometry IMO 2024 problems. The value-head details and the 3B parameter figure come only from secondary summaries, so treat those as unverified. — [Nature reader copy](https://hn.jakechampion.name/reader/https://www.nature.com/articles/s41586-025-09833-y), [Nature Asia press release](https://www.natureasia.com/en/info/press-releases/detail/9147) [SNIPPET]

**Decision Transformer and reward-to-go on LLMs**
- The only direct LLM test I found is Sodhi et al. above (82M and 355M). No search result applied return-to-go conditioning to LLM reasoning post-training. — [arXiv 2307.12425](https://arxiv.org/html/2307.12425) [HTML]

### Inferences
- "Value-based" at larger scale has mostly meant one of three things that avoid a separate bootstrapped token-level critic: logits as Q with no extra network (TBRM, ShiQ), Monte Carlo or search targets (DVO, Q♯, Q*, Aristotle), or freezing the policy (Q♯, VAS). This is my reading across the papers rather than a claim any one of them makes.
- Reported gains cluster at about 1 to 5 points on math benchmarks over SFT, DPO, or GRPO, usually without seeds. PPO beats Q♯ alone on pass@1 (68.4 versus 61.9), though at about 10x the KL and more compute.
- The strongest offline versus online evidence (Meta FAIR) comes from DPO rather than a value method, so it says little directly about IQL or CQL. I found no comparable large-scale study for those.

### Gaps
- I found no CQL or IQL results on reasoning LLMs at 1B or more beyond the agent-task GLIDER setup. Absence from searches is not proof of absence.
- Exact results for ShiQ, OAPL math, and Sakhi et al. are figure-only.
- Not opened: PRL (arXiv 2601.10201), Turn-PPO, CAST (arXiv 2607.25308), LTF (arXiv 2606.16222), DAM, and the Hassid et al. position paper's numbers ([arXiv 2606.07527](https://arxiv.org/abs/2606.07527) abstract only: it argues post-training acts mainly as distribution fitting).
- AlphaProof's value training needs the Nature methods section, which I did not read.

## What do policy-gradient LLM reports use for a value baseline, and did learned critics succeed or fail?

### Takeaway
The flagship critic-free reports dropped the value network mainly for cost and a stated suspicion about credit assignment, without publishing a head-to-head test. The later record is mixed. Standard critics have measured negative explained variance and collapsed outright at long horizons in some runs, while fixed or redesigned critics beat GRPO by a few points up to 8B to 32B.

### Cited Findings

**Why critics were dropped**
- GRPO (DeepSeekMath): a value model is another model of comparable size, a large memory and compute burden. Only the last token gets a reward, which makes per-token value hard to train. The baseline is the group mean reward. — [arXiv 2402.03300](https://arxiv.org/html/2402.03300) [HTML]
- Kimi k1.5: Section 2.3.2 excludes the value network for training efficiency, and hypothesizes that value-based credit assignment may not fit long chain-of-thought, since exploring a flawed step that recovers can still be useful. Better credit assignment is listed as future work. — [arXiv 2501.12599](https://arxiv.org/html/2501.12599) [HTML]
- verl docs state GRPO trains no critic, with a training loop otherwise similar to PPO's. AReaL lists vanilla PPO as critic-based with GAE alongside GRPO. Neither gave head-to-head results in what I saw. — [verl docs](https://verl.readthedocs.io/en/v0.5.x/algo/grpo.html), [AReaL docs](https://inclusionai.github.io/AReaL/algorithms/grpo_series.html) [SNIPPET]
- MiniMax-M1 uses CISPO, which clips importance weights. I found no explicit statement about a critic. — [arXiv 2506.13585](https://arxiv.org/html/2506.13585v1) [SNIPPET]

**Reported critic failures**
- VC-PPO paper (ByteDance Seed): plain PPO at 8K context scored AIME pass@1 5.6 with output length collapse. The authors blame value initialization from the reward model and terminal-reward decay under GAE with λ below 1. — [arXiv 2503.01491](https://arxiv.org/html/2503.01491) [HTML]
- CompPO (Aug 2026), Qwen3-4B, 16K responses: the standard critic had explained variance -0.15 and -0.08 and TD-target rank correlation 0.11 and 0.16. PPO was stable in 3 of 12 grid runs. — [arXiv 2608.21501](https://arxiv.org/html/2608.21501) [HTML]
- EVPO (Apr 2026): batch explained variance stays low for about the first 150 PPO steps on Sokoban, and the authors state a critic can add variance when its noise exceeds its signal. — [arXiv 2604.19485](https://arxiv.org/html/2604.19485) [HTML]
- GenAC (Apr 2026): as a zero-shot value model, GPT-5 is weak (MSE 0.164, or 0.129 with in-context conditioning), and SFT alone gives 0.137 to 0.164. RL pretraining brought it to 0.051 to 0.058. — [arXiv 2604.10701](https://arxiv.org/html/2604.10701v1) [HTML]
- Le Critique (Mistral, Aug 2026): an unprivileged value function slightly underperforms mean baseline on CodeIO. — [arXiv 2608.16739](https://arxiv.org/html/2608.16739) [HTML]
- DAR: PPO with a value head scored 65.87 on TL;DR versus RLOO 80.23, and was too hyperparameter-sensitive to run on HelpSteer2. — [arXiv 2504.14177](https://arxiv.org/html/2504.14177v1) [HTML]
- PPO baselines can vary sharply in the same group's own papers: Honor-Dialogue PPO is 85.20 in DVPO but 61.55 in DFPO, with GRPO near 28 in both. — [arXiv 2512.03847](https://arxiv.org/pdf/2512.03847), [arXiv 2602.05890](https://arxiv.org/pdf/2602.05890) [PDF]

**Reported critic successes**
- VC-PPO (Qwen 32B base, verl): value pretraining and decoupled GAE. At 16K context, AIME pass@1 48.8 versus GRPO 38.9, and pass@32 73.3 versus 70.0. GPQA is level (48.8 versus 49.4). At 8K: PPO 5.6, without decoupled GAE 29.4, VC-PPO 41.9. — [arXiv 2503.01491](https://arxiv.org/html/2503.01491) [HTML]
- CompPO: critic aligned with actor hidden states and attention, explained variance 0.45 to 0.52. In-distribution accuracy 61.4 [60.8, 62.0] versus tuned GRPO 53.8 [52.9, 54.7] over five seeds, and frozen benchmark macro +4.3 on Qwen3-4B and +3.9 on Llama-3.1-8B. This is a single recent preprint. — [arXiv 2608.21501](https://arxiv.org/html/2608.21501) [HTML]
- GenAC, Qwen3-8B policy: average accuracy 51.90 versus VC-PPO 50.39, GRPO 50.22, RLOO 49.93, at about 2.1x PPO cost per iteration. — [arXiv 2604.10701](https://arxiv.org/html/2604.10701v1) [HTML]
- EVPO best validation (PPO / GRPO / EVPO): Sokoban 0.314, 0.156, 0.604; FrozenLake 0.611, 0.234, 0.684; WebShop 0.252, 0.143, 0.303; MATH 0.373, 0.379, 0.416. No error bars are reported. — [arXiv 2604.19485](https://arxiv.org/html/2604.19485) [HTML]
- Le Critique: privileged critics explain more variance than plain value functions in every environment, are the best in all settings per the authors, and reach 32K-token Sudoku responses on Qwen3-4B. Exact values are figure-only. — [arXiv 2608.16739](https://arxiv.org/html/2608.16739) [HTML]
- DVPO, math-trained overall average: 39.70 versus GRPO 35.28 and PPO 34.72. DFPO: 39.34 versus FlowRL 38.78, GRPO 35.39, PPO 34.80. Both are Qwen3-8B, and both come from the same Fudan group. — [arXiv 2512.03847](https://arxiv.org/html/2512.03847), [arXiv 2602.05890](https://arxiv.org/html/2602.05890) [HTML]
- CAPO (Apr 2026), Qwen3-4B, three seeds, action-boundary critic with interaction-step GAE: HotpotQA 64.12 versus PPO 56.75 and GRPO 56.61. ALFWorld seen 92.86 versus 76.43 and 81.43. — [arXiv 2604.18401](https://arxiv.org/html/2604.18401) [HTML]

**Value signal without a policy critic**
- TEMPO: nonparametric prefix-tree values added to GRPO, on Qwen3 1.7B and 4B. 4B MATH: PPO 87.4, GRPO 87.6, TEMPO 91.0. No seeds. — [arXiv 2509.18314](https://arxiv.org/html/2509.18314v2) [HTML]
- TDRM: an n-step TD-trained process reward model used as reward, not baseline. Qwen2.5-Math-7B average 47.6 versus GRPO 46.8. Its introduction cites gains up to 51.1%, but I could not find that figure in the tables, which show +4.4% (Table 4) and +6.0% (Table 7) for this model. — [arXiv 2509.15110](https://arxiv.org/html/2509.15110v2) [HTML]

**Plain PPO versus GRPO in third-party baselines**
- Results differ by paper: FlowRL 32B PPO 43.25 over GRPO 38.34; NLAC QwQ MATH PPO 73.4 over GRPO 71.8; TEMPO 4B roughly equal; TBRM 7B GRPO over PPO, with different rollout counts. — [FlowRL](https://arxiv.org/html/2509.15207), [NLAC](https://arxiv.org/html/2512.04601), [TEMPO](https://arxiv.org/html/2509.18314v2), [TBRM](https://arxiv.org/html/2505.15311) [HTML]
- In classical RL environments, critic-free baselines including GRPO generally underperformed PPO with a learned value. This is not LLM evidence. — [arXiv 2511.03527](https://arxiv.org/html/2511.03527v1) [SNIPPET]

### Inferences
- The published record does not show that critic-free methods are more accurate. It shows they are cheaper and avoid a failure mode. On tasks with intermediate structure (agents, games), critic methods often lead, and on single-step math the gaps shrink.
- The critic-positive results are mostly recent preprints whose authors propose the critic design. Baselines are often tuned less carefully, and the DVPO versus DFPO PPO swing suggests baseline numbers should be treated cautiously.

### Gaps
- I did not confirm from R1's primary text how it describes the critic-free design, though GRPO itself is confirmed from DeepSeekMath. I found no disclosure on GPT-5, Qwen3, or GLM value model use.
- The redirected AReaL docs page returned 404, so I rely on the snippet. I found no verl or AReaL benchmark table comparing a critic to GRPO on the same LLM task.

## What about SFT-adjacent methods (advantage-weighted, reward-weighted, rejection sampling)?

### Takeaway
Weighted or filtered SFT usually beats plain SFT by a small to moderate margin at low cost, up to 7B to 8B with some medical runs at 70B. But online variants can be unstable, and full RL still usually leads where it was compared. I found no large clean AWR versus SFT study.

### Cited Findings
- Rejection sampling versus SFT (in OREO): MATH 50.3 versus 47.5 on 1.5B and 47.2 versus 46.8 on 7B, below OREO. ALFWorld seen 79.3 versus 62.9. It saturates by the third iteration while OREO keeps improving. — [arXiv 2412.16145](https://arxiv.org/html/2412.16145) [HTML]
- APA: on GPT-J-class models up to 6B, online AWR lost training stability (λ=0.1 caused loss explosion, and it dropped immediately in one appendix test). AWR did better offline. — [arXiv 2306.02231](https://arxiv.org/html/2306.02231v2) [HTML]
- DAR (Apr 2025): weighted SFT with no critic, sampling-based baseline, Qwen2-7B. Win rate TL;DR 98.27, Helpful 92.67, Harmless 85.84, versus SFT+Best-of-N 98.07, 88.26, 84.37, RLOO 80.23, 88.33, 84.59, PPO 65.87, 72.86, 82.19. — [arXiv 2504.14177](https://arxiv.org/html/2504.14177v1) [HTML]
- Dynamic Fine-Tuning and Anchored SFT, math, Qwen2.5-7B at 100k: base 12.61, SFT 19.15, DFT 26.04, ASFT 30.50. DFT falls below base in some settings (medical Qwen2.5-7B 45.67 versus base 65.27). — [arXiv 2509.23753](https://arxiv.org/html/2509.23753v3) [HTML]
- ASFT versus GRPO on medical: LLaMA-2-7B 42.03 versus 32.53, cost 0.648 versus 51.24 hours; Qwen2.5-7B 65.86 versus 66.03. LLaMA-2-70B: base 53.30, SFT 41.56, ASFT 55.35. The paper has some internal table inconsistencies. — [arXiv 2509.23753](https://arxiv.org/html/2509.23753v3) [HTML]
- Exponential advantage on code offline (7B competition pass@1): SFT 1.38, exp-advantage 2.38, GRPO advantage 2.67. On 0.5B: SFT beats plain RLOO on introductory problems (1.94 versus 0.06). — [arXiv 2605.28409](https://arxiv.org/html/2605.28409v1) [HTML]
- Filtered SFT in older work: ILQL Visual Dialogue y/n filtered -7.48 versus plain -10.85. ArCHer Twenty Questions Filtered BC -15.4 versus BC -16.8, with fast plateau. FPA's table SFT 40.79 versus Off-RL 46.26. — [ILQL](https://arxiv.org/html/2206.11871v2), [ArCHer](https://arxiv.org/html/2402.19446), [FPA](https://arxiv.org/html/2509.19893) [HTML]
- Return conditioning: Decision Transformer 0.321 and top-return fine-tuning 0.307 versus teacher forcing 0.276 on ABCD. The authors note both need trajectories that reach high return. — [arXiv 2307.12425](https://arxiv.org/html/2307.12425) [HTML]

### Inferences
- The largest gains appear when the base model is weak or the data contains informative negatives. Reward-weighted variants often give much of RL's benefit at far lower cost (ASFT about 80x cheaper than GRPO in its own table), but this relies on proposers' numbers.

### Gaps
- "RWKV" did not appear as an RL method in anything I found. I did not investigate it further.
- A related 2026 paper (arXiv 2602.11523) was seen only as a snippet. The DFT paper itself was not read and is cited through ASFT.

## What scale was reached and what limits did authors report?

### Takeaway
Bootstrapped or residual value objectives reach 7B to 8B on the record I found. Search-target value training reaches 70B, scalar actor-critic for reasoning reaches 32B at 16K context, and offline losses without values reach 32B at 48K tokens. Learned value functions in search reach over 200B. Authors repeatedly name compute, memory for extra networks, and critic accuracy as the limits.

### Cited Findings

| Attempt | Class | Largest trained policy | Length / data | Headline vs baseline | Source |
|---|---|---|---|---|---|
| Way Off-Policy | KL-control Q, offline | VHRED (RNN) | 30 tokens; 14,232 pairs (deployed batch) | 14.67 vs Batch Q 11.91 | [1907.00456](https://arxiv.org/html/1907.00456) |
| ILQL | IQL + CQL per-token | GPT-2 small | 1024 tokens; 4M Reddit | -5.57 vs FT -10.85 | [2206.11871](https://arxiv.org/html/2206.11871v2) |
| Q-SFT | weighted-CE Q | GPT2-medium; LLaVA-1.6 | 625K chess | 20Q -13.1 vs SFT -17.3 | [2411.05193](https://arxiv.org/html/2411.05193v2) |
| ArCHer | TD critic + PG | GPT-2; Mistral 7B ablation | utterance up to 64 tokens | about 100x fewer samples than PPO | [2402.19446](https://arxiv.org/html/2402.19446) |
| OREO | soft Bellman, offline | 7B | 10 to 16 samples per query | MATH 49.2 vs SFT 46.8 | [2412.16145](https://arxiv.org/html/2412.16145) |
| ShiQ | logits as Q, offline | 7B | HH, UltraFeedback, BFCL-V3 | figure-only | [2505.11081](https://arxiv.org/html/2505.11081v1) |
| TBRM | trajectory residual | 7B | 2048 tokens; 17.4k prompts | n=4 AIME24 30.5 vs GRPO 28.9 | [2505.15311](https://arxiv.org/pdf/2505.15311) |
| DVO | soft Q MSE to MCTS | Llama-3-70B | 10k problems per round | MATH 40.3 vs 36.7 | [2502.13723](https://arxiv.org/html/2502.13723) |
| Q♯ | distributional value guides frozen policy | Value 3B guiding 70B | 2 iterations | MATH 64.1 vs 60.6 | [2502.20548](https://arxiv.org/html/2502.20548) |
| VAS | frozen LLM + value net | LLaMA 7B; GPT-3.5 via API | HH about 161K | about equal to Best-of-128 | [2405.06639](https://www.arxiv.org/pdf/2405.06639) |
| VC-PPO | PPO with fixed critic | Qwen 32B | 16K | AIME 48.8 vs GRPO 38.9 | [2503.01491](https://arxiv.org/html/2503.01491) |
| CompPO | aligned critic | Llama-3.1-8B; Qwen3-4B main | 16K | 61.4 vs GRPO 53.8 | [2608.21501](https://arxiv.org/html/2608.21501) |
| Le Critique | privileged critic | Qwen3-4B | up to 32K | figure-only | [2608.16739](https://arxiv.org/html/2608.16739) |
| GLIDER | IQL-style + AWAC, offline | Llama-3-8B | agent tasks | 68.34 vs 52.33 | [2505.19761](https://arxiv.org/html/2505.19761) |
| NLAC | language critic, off-policy | QwQ-32B | 30,720 gradient steps | τ-retail 0.58 vs PPO 0.52 | [2512.04601](https://arxiv.org/html/2512.04601) |
| FlowRL | trajectory balance | Qwen2.5-32B | 8 rollouts per prompt | 48.39 vs GRPO 38.34 | [2509.15207](https://arxiv.org/html/2509.15207) |
| PCL-Reasoner-V1.5 | offline, no value | 32B | 48K tokens; 30,215 samples | AIME24 90.9 vs SFT 85.7 | [2601.14716](https://arxiv.org/html/2601.14716) |
| Aristotle | value in search | over 200B | data size not stated | IMO 2025 5 of 6 | [2510.01346](https://arxiv.org/html/2510.01346v1) |

Reported limits, by paper:
- Compute limited the size or scope tested: OREO (iterative and search tests only at 1.5B), DVO (MCTS width 5), ArCHer (mostly GPT-2), Sodhi et al. (no billion-parameter models). — [OREO](https://arxiv.org/html/2412.16145), [DVO](https://arxiv.org/html/2502.13723), [ArCHer](https://arxiv.org/html/2402.19446), [Sodhi](https://arxiv.org/html/2307.12425)
- Memory and cost of extra networks: three transformers in ILQL, target-network cost in ShiQ, critic cost in GRPO's rationale and CAPO, 2.1x per iteration in GenAC. — [ILQL](https://arxiv.org/html/2206.11871v2), [ShiQ](https://arxiv.org/html/2505.11081v1), [DeepSeekMath](https://arxiv.org/html/2402.03300), [CAPO](https://arxiv.org/html/2604.18401), [GenAC](https://arxiv.org/html/2604.10701v1)
- Data quality: ILQL warns about highly suboptimal data, GLIDER needs mixed expert and medium data, and PCL-Reasoner says offline RL is bounded by the best examples in its static dataset. — [ILQL](https://arxiv.org/html/2206.11871v2), [GLIDER](https://arxiv.org/html/2505.19761), [PCL-Reasoner](https://arxiv.org/html/2601.14716)
- Stochastic domains: Q♯'s theory targets deterministic MDPs and needs TD for stochastic transitions, which may bring instability. — [Q♯](https://arxiv.org/html/2502.20548)
- Recent critic work is small by its own account: CompPO tested up to 8B and 16K responses only on math, and Le Critique calls its experiments small-scale at 4B. — [CompPO](https://arxiv.org/html/2608.21501), [Le Critique](https://arxiv.org/html/2608.16739)

### Inferences
- No attempt in this record combines a bootstrapped token-level value objective, tens of billions of parameters, and responses beyond about 16K tokens. Each attempt relaxes at least one of these.
- This is a statement about what I could find, not a proof that labs have not tried. Frontier labs mostly do not disclose failed or critic-based post-training runs.

### Gaps
- Dataset size is not reported in comparable units across papers, so token counts are approximate, and most papers report maximum response length rather than mean.
- Few of these papers report seeds or error bars. Exceptions include Meta FAIR, CompPO, and CAPO. Independent replications are almost absent, apart from comparators in later papers (for example, ILQL in APA, Sodhi et al., and Q-SFT).
