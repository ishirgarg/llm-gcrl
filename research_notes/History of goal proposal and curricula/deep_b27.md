# Deep reading notes, batch b27

All sixteen texts were present and matched their expected titles. No paper in this batch is UNREAD.

### RL in Name Only: Analyzing the Structural Assumptions in RL Post-Training for LLMs (2505.13697, May 2025, Arizona State, Kambhampati group)
Weight: supporting

The paper asks what is left of "reinforcement learning" once post-training is written as an MDP whose states are concatenated tokens and whose terminal reward is split evenly over tokens. The authors argue this is a degenerate MDP, so GRPO reduces to Filtered Iterative SFT: an on-policy loop that raises the likelihood of tokens in correct samples, lowers it in wrong ones, and drops groups that are all right or all wrong. They build on R1's GRPO, and read Spurious Rewards and GMPO as symptoms. They also derive a length bias: dividing the advantage by length favours short correct answers and long wrong ones. In verl with equal samples per prompt, F-ISFT+- tracks GRPO on GSM8K across Qwen, Llama and DeepSeek-Math models. No training seeds are reported. The comparison is narrower than the rhetoric, because F-ISFT+- keeps GRPO's importance ratio, clipping and group filter and differs mainly in using fixed 0.5 weights, so it is closer to an ablation of advantage normalization. A sanity check is more damaging to the benchmark than to GRPO: negative-only training reaches 76% on GSM8K with the 1.5B model and 0% on Countdown. Nobody is reported to have adopted the recipe.

CORRECTION: "comparable to GRPO" is weaker on Countdown than the survey row suggests. With Qwen2.5-1.5B, GRPO scores 71.43, F-ISFT+- 65.89 and positive-only 53.57, and Llama-3.2-1B stays at 0 for every method.

### Backtracking depth: How Much Backtracking is Enough? Exploring the Interplay of SFT and RL in Enhancing LLM Reasoning (2505.24273, May 2025, Duke and Mila)
Weight: supporting

Prompted by Qwen's large RL gains and Llama's small ones, and by the view that RL amplifies what the warm-up provides, the authors treat backtracking as a state-space operator and make its frequency a controllable property of SFT data. For Countdown and Sudoku a DFS solver walks back from the solution and splices in wrong branches as k explicit recovery events; Arc-1D uses a heuristic search. Models are warm-started on these traces and then trained with PPO on an answer reward, with gradient steps held equal between pure RL and SFT plus RL. On Countdown, one backtrack beats zero by large margins for all three models (69.7 vs 38.9 for Qwen2.5-3B), and Qwen3.5-2B repeats the pattern in an appendix. Zero is best on Arc-1D, five or more on Sudoku, where pure RL stalls. Prompt-shuffled traces break training, yet incorrect but aligned traces work about as well as correct ones (40.5 vs 37.5 on 7B Countdown). No training seeds are reported, and Sudoku is unstable, with 0.0 at low and high depth for Qwen 3B. "Depth scales with difficulty" rests on three tasks, and depth is picked by evaluating every setting rather than predicted. The recipe needs a solver; a teacher-rewritten MATH version gives only 20.78 to 25.74.

### VL Norm: Rethink Loss Aggregation in RLVR (2509.07558, September 2025, Microsoft Research and Tsinghua)
Weight: minor

Treats GRPO, DAPO and Dr. GRPO normalizers as linear combinations of per-sample gradients whose variance grows with length, and derives an unbiased weighting proportional to L^-α. The 2.67× is one best case (Countdown, 3B, inside DAPO, reaching DAPO's step-1000 score at step 375). The further rise to 0.913 comes from dynamic sampling. GRPO's normalizer still wins Countdown at 7B. No seeds are reported.

### AGRPO: Simple Policy Gradients for Reasoning with Diffusion Language Models (2510.04019, October 2025, Stanford)
Weight: minor

Treats each unmasking step of a diffusion language model as an MDP action, giving exact stepwise likelihoods without ELBOs, and estimates the sum with k≪m sampled timesteps (k=24, m=128). On LLaDA-8B it beats SPG, wd1 and diffu-GRPO on most tasks, but MATH only by +0.2 at length 512. It reports the best test checkpoint from the last 150 steps, and no seeds.

CORRECTION: +59.4 on Countdown holds at length 256 (20.3 to 79.7); at length 512 the gain is +55.1.

### ESPO: Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective (2512.03759, December 2025, Renmin, Stanford, Lambda, Tsinghua)
Weight: minor

Takes the opposite stance from AGRPO: the whole sequence is one action, with the ELBO as likelihood proxy, a per-token-normalized log ratio and a k2 KL estimator. Countdown reaches about 81 on LLaDA against 48 for wd1, though several baselines are copied from earlier papers. Neither paper compares against the other, so the action-space dispute is unsettled. No seeds are reported.

### Order-Token Search: Improving Diffusion Language Model Decoding through Joint Search in Generation Order and Token Space (2601.20339, January 2026, Stanford and Zhejiang)
Weight: minor

A beam search over which positions to denoise and what to write, pruned by an incremental likelihood estimate. Countdown rises about 7.9 points over low-confidence remasking at roughly 2 to 3× the wall-clock time. Its named wins over diffu-GRPO are on GSM8K, MATH500 and HumanEval, not Countdown.

CORRECTION: the survey's diffusion row groups this with post-training methods, but this paper does no training at all; it changes decoding only.

### RARO: Escaping the Verifier: Learning to Reason via Demonstrations (2511.21667, November 2025, Together AI and MIT)
Weight: supporting

RLVR cannot reach tasks without checkers, and SFT on expert answers does not produce RL-style reasoning. RARO recasts the problem as inverse RL in the GAIL line: one LLM plays both a reasoning policy and a reasoning critic. The critic sees a pair (expert answer, policy answer) and names the expert or declares a tie, and the policy is rewarded when the critic picks its answer or ties. Both roles train by GRPO in the same batch, with a replay buffer of past pairs. Only expert answers are used, not expert reasoning. The key comparison is the oracle: Countdown 54.4 vs RLVR 57.7 and SFT 40.7; DeepMath at 7B 57.5 vs RLVR 66.2 and RL-Logit 49.3; poetry win rate at 7B 25.0% vs 5.9% for SFT, judged by GPT-5. Uncertainty is bootstrap over test items, so training seeds are not reported. Dropping any component costs about 2 to 6 points on DeepMath 1.5B. The authors concede it needs more iterations than RLVR on Countdown and oscillates on poetry, and they name curriculum learning and critic pretraining as future fixes. No production use is reported.

CORRECTION: the Countdown here is a variant with target fixed at 24 and four integers, with GPT-5 demonstrations, rather than the usual Countdown task.

### Shape of Thought: When Distribution Matters More Than Correctness in Reasoning Tasks (2512.22255, December 2025, Waterloo, UMass, Mila, Microsoft Research India, DeepMind, Periodic Labs)
Weight: supporting

Questioning the assumption that correctness determines data quality, this SFT-only study (no RL anywhere) samples 64 solutions per problem from Gemma-2-27B-IT, sorts them by final answer into correct (G) and wrong (W), and fine-tunes smaller models on one of each per problem. W traces beat human-written traces on GSM8K, MATH and MBPP, and sometimes beat G on GSM8K. The authors offer two explanations: synthetic traces are closer to the model's own distribution (starting train loss 0.55 to 0.59 vs 0.86), and wrong answers contain many valid steps. Paraphrasing human solutions helps too, although perplexity moves only from 3.996 to 3.873, so the distribution account is inferred more than measured. Fully fabricated traces degrade steadily past a 25% mix, and at 100% lose 9 points. Five seeds appear only for Gemma-2B on MATH. They build on STaR-style distillation and noisy-label work.

CORRECTION: on Countdown correctness matters strongly, and this paper says so: G reaches 0.34 to 0.38 and W 0.16 to 0.21. No human traces exist there, so "incorrect traces can still help" means only relative to a four-shot prompt baseline of at most 16%.

### Premature confidence: Understanding and Mitigating Premature Confidence for Better LLM Reasoning (2605.24396, May 2026, CMU, Raghunathan lab)
Weight: supporting

Long chains of thought often rationalize an answer already fixed, and process rewards need scarce annotations. The authors truncate a CoT at evenly spaced points and ask the model to answer directly, giving a confidence trajectory. Early high confidence correlates with flaws found by an external monitor, 2.8× on CSQA and only 1.1× on GPQA and MuSR, and the correlation holds on correct-only samples. Training then subtracts an inner product of the trajectory with a fixed decreasing vector from every token's GRPO advantage, using 6 checkpoints and 10 samples each. Hard Countdown (4 operands, up to 30, target up to 100) goes from 19.1 to 61.1 pass@1, while easy Countdown moves only from 79.2 to 81.4. The strongest caveat comes from the authors' own ablation: probes during training match the gold answer, which pays partial credit to wrong traces, and applying the shaping only to correct samples yields +24 rather than +42 points. So the signal is not label-free in practice, and the abstract's "no external labels" means no extra labels beyond the answer key. Extra probing compute is not equalized, no training seeds are reported, and AIME's +6.6 points is two problems of 30. The useful concept is "reasoning accessibility": on hard tasks the model rarely samples progressive reasoning, so RL has nothing to reinforce.

CORRECTION: the survey's "Countdown. 1.5B to 8B" conflates two things. Countdown used Qwen2.5-3B only; 1.5B to 8B describes the science and math tasks.

### ReuseRL: Skill Reuse as Compression in Agentic RL (2605.31509, May 2026, Arizona State, Penn, USC)
Weight: minor

Adds to GRPO a penalty on successful trajectories equal to their segmentation cost under a dictionary of skill phrases mined online by BPE, framed as MDL. Most of the Countdown-Stepwise and ALFWorld gain comes from plain length penalty (GRPO 68.46, length 77.02, ReuseRL 80.37). Without the global buffer, Countdown falls to 68.94. Three seeds on two of the tasks; skills are hand-mapped per environment.

CORRECTION: "better ID and OOD" applies only to ALFWorld's splits. Countdown-Stepwise reports only Pass@1.

### CPE: Mechanistically Eliciting Latent Behaviors in Language Models (2606.29604, June 2026, Mack, Panickssery, Turner; MATS)
Weight: minor

Finds rank-1 weight perturbations with large downstream effects from very few prompts, then uses a labelled validation metric to pick the best of 512 adapters, so only training is unsupervised. It also shows a low-hacking adapter can start GRPO in a less reward-hacking basin.

CORRECTION: the survey's 85% vs 87% omits that Qwen3-8B starts at 73%. On Llama-3.1-8B, CPE gets 36% against GRPO's 82%.

### Tool RL: Learning to Use Tools: Reinforcement Learning for Tool-Integrated Mathematical Reasoning (2608.28447, August 2026, Stanford)
Weight: minor

Injects calculator calls into SFT data, then trains with RLOO variants, GRPO and DAPO on final-answer reward. Tool-DAPO's 66.0 is the best pass@1, from 35.8 for Tool-SFT, helped by filtering out 60.7% of groups. Tool-GRPO diverged and was cut at step 30. No seeds are reported, and the extracted text never names the base model. Prompts with no correct samples stay hard.

### Locked at the Entrance: Locked at the Entrance, Open Inside: Where RLVR Narrows the Solution Space (2608.29188, August 2026, Shanghai University and Birmingham)
Weight: supporting

Earlier diversity studies count final answers, so they cannot say whether a policy stops reaching a solution or fails to finish it. Because Countdown can be solved exhaustively, the authors partition each problem's solutions by first operand and operator, and test access by free sampling and execution by supplying a minimal prefix such as "Let me try: 4 *". They analyse one self-trained PPO run on Qwen2.5-3B and one public GRPO checkpoint series. Teacher-forced likelihood shifts are 16× and 11× larger before the first operator than after. Supplying an unselected entrance lifts designated-family completion from 0.018 to 0.212, and families never sampled late still complete at 0.529. Blending layers 20 to 28 toward step-50 weights raises coverage from 0.111 to 0.152 with no significant loss in pass@1. The headline 67% drop is measured from the step-50 peak, since the base model's coverage is only 0.097, and PPO's pass@1 itself declines after step 150. The text's "fiftyfold between steps 50 and 275" does not match its table, which shows about 5.6×, and fifty-fold matches step 25. Reassuringly, entropy collapse recurs on SimpleRL at 7B and 14B, while distilled models and OLMo-3's staged SFT, DPO, RLVR ladder keep early entropy, which points to initialization and training order rather than RL as such.

### CanvasAnneal: Curriculum Reinforcement Learning for Diffusion Language Models (2609.13060, September 2026, Google DeepMind)
Weight: supporting

The clearest curriculum in this batch. Diffusion RL starts from an all-mask canvas with little reward signal, so the authors place a Gemini 3.1 Pro reasoning trace of about 256 tokens in the canvas and mask its suffix, with the mask fraction drawn from a Beta moving from mean 1/6 to 5/6 over training. A share of prompt groups (75% on math) always start from pure noise, and the same canvas is shared across a group so advantages compare like with like. Teacher tokens stay in the likelihood term, which the authors call advantage-weighted distillation. They position it against IGPO, BREAD and scheduled sampling: global, progress-driven fading rather than failure-adaptive. Measured at step 1,600 on LLaDA-7B-A1B against diffu-GRPO, it gains 0.4 to 6.0 points on MATH500 and 2 to 4 on Countdown, the latter within the ±6.1 test-item interval, and loses on GSM8K at every length. The 18.8× faster reward on Countdown compares training curves that include teacher-assisted groups, so it may flatter the method. A mostly pure-noise mixture does best in several settings, and part of the schedule ablation is confounded with random masking. No training seeds are reported, and the authors call the benefit task-dependent.

### Critical-State RL: Diagnosing Trainable States for Multi-Turn Tool Use (2609.24985, September 2026, Salesforce AI Research)
Weight: supporting

A Gemma pilot produced prompt groups of identical clean refusals whose rewards swung between 0 and 1, which DAPO's mixed-outcome filter would keep although nothing about the action explained the difference. Building on PivotRL, CSO and Karino's variance-of-conditional-means, the method samples 8 actions at a fixed prefix and 4 continuations per action, then uses a corrected estimate of action-dependent variance to rank candidate turns that pass task-defined gates for return alignment and headroom. Only the selected call receives gradient. In a four-cell BFCL study with no-think Gemma-4-26B, the diagnostic picks recovery for missing-function (0.14 to 0.283, four seeds) and decision for missing-parameter (+3.8 points, which the authors call directional), while the alternatives give -4.5 and +1, as single runs. The return-to-go comparison is single-seed, and equal compute is not the framing: in the Nemotron setting a whole-trajectory step costs 16 to 30× an occurrence-local one. Targeted SFT falls 6 points below base on recovery. The authors concede they validate only which turn is chosen, not variance magnitudes, and the other applications are not matched tests. The method was applied to Nemotron-Super-120B and an internal xLAM checkpoint, which they state is not in any product.

### Inverse Models: Inverse Reasoning Models for Efficient Post-Training and Verification from Answer-Only Data (2610.18878, October 2026, Striveworks)
Weight: supporting

After GRPO saturates, the prompts a model never solves give no gradient and rejection sampling is blind to them. Treating chain of thought as a latent variable in the line of STaR, TRICE, RAVR and CoVRL, this paper trains a separate LoRA inverse model to write the forward model's reasoning given prompt and answer, using a likelihood term plus a contrastive margin. Traces are kept only if the forward model, conditioned on them, greedily reaches the answer, and all generation is done once up front before plain SFT. On fresh Countdown data with Qwen3-0.6B, hard pass@8 rises from 0.38 to 0.64 at mix 0.75 against 0.50 for rejection sampling and 0.59 for continued GRPO, which still leads on hard pass@1 (0.23 vs 0.19). Gains on GSM8K are small, likely because a Countdown answer exposes the solution's structure. Two seeds, a very small model, a workshop paper. Compute savings are argued structurally rather than measured end to end.

CORRECTION: the 0.753 to 0.969 selection result holds only on mixed prompts (n=32 samples with at least one right and one wrong answer), and on GSM8K the gain over majority vote is within noise.

## How these papers relate

The first responses to R1, in May 2025, asked what RL actually adds. RL in Name Only recast GRPO as on-policy filtered SFT, and Backtracking depth showed that the shape of warm-up data decides how far RL can go. Shape of Thought and the incorrect-trace result in Backtracking depth then loosened the link between correctness and data value, while also showing that correctness still matters on combinatorial tasks. VL Norm continued the length-bias thread as an estimator problem. RARO asked whether a verifier was needed at all, and Inverse Models later used answer conditioning to reach problems the forward model cannot sample.

A parallel line on diffusion models split between AGRPO's stepwise and ESPO's sequence-level action spaces with no head-to-head test. Order-Token Search showed decoding alone can buy gains, and CanvasAnneal added teacher fading, with modest results.

The strongest shared finding is about reach. Tool RL, Inverse Models, Premature confidence's "accessibility" and Locked at the Entrance all find that on-policy updates only reinforce what is already sampled, that all-wrong groups give no signal, and that breadth is lost at the first decision while later computation stays intact. Critical-State RL extends this: even mixed groups may carry no action-dependent signal, so which state to train should be measured.

Still unsettled is whether curricula beat simply starting from better data, since CanvasAnneal's gains sit inside noise and staged pipelines preserve breadth without any explicit curriculum. Training seeds are usually absent, and compute is rarely held equal, so many margins remain unconfirmed.
