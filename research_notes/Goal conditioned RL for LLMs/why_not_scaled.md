# Why offline and off-policy value-based RL (IQL, CQL, QAM, etc.) has not been adopted for LLM post-training

Reading notes (as of 2026-11-04):
- Quotation is deliberately limited, so wording is mostly paraphrased.
- Most 2026 items are preprints with 1 to 3 seeds and no independent replication. Treat their numbers as provisional.
- "(abstract only)" marks sources where I read only the abstract. Everything else was read through a fetch of the full HTML or PDF, but figure-only values were not readable.
- "Toy" results are my own small simulations, not literature. They involve no LLM. The setups are described under the relevant question so they can be reproduced.

## Overall: which explanations are best supported?

### Takeaway
No single explanation accounts for this. The best-supported account separates three claims that usually get merged:
- **Learned value functions are useful for LLM RL.** This has growing support.
- **Bootstrapped TD is useful for LLM RL.** This has little support beyond short, step-level horizons.
- **Offline RL is useful for LLM RL.** This is real but niche.

Text generation is deterministic and resettable, has a terminal verifier, and has states that never merge at the prefix level. That removes the things TD is good at. It is not a matter of the algorithms failing to run at scale.

### Cited Findings
- Researchers give different reasons, and none cites a controlled test of TD against Monte Carlo at scale:
  - DeepSeek cites memory and compute plus the difficulty of token-level accuracy under final-token rewards ([DeepSeekMath, 2402.03300](https://arxiv.org/html/2402.03300)).
  - Lambert says GRPO sidesteps the difficulty of learning a value function from an LM backbone, where best practices are not established ([RLHF book](https://rlhfbook.com/c/11-policy-gradients.html)). The chapter does not discuss Q-learning as an option.
  - Mistral-affiliated authors cite infrastructure cost and the fact that critic-free methods do well when critics are poorly fit ([Le Critique, 2608.16739](https://arxiv.org/html/2608.16739)).
  - Park attributes the gap to horizon-driven bias accumulation, unique to TD ([Park blog](https://seohong.me/blog/q-learning-is-not-yet-scalable/)).
- A survey of 16 open-source RL libraries describes the field as converging on critic-free variants and does not mention Q-learning ([Hugging Face](https://huggingface.co/blog/async-rl-training-landscape)).
- I found no statement by Levine or Schulman answering this question directly. Levine co-authored a 2026 critic-free method ([VIMPO, 2606.20008](https://huggingface.co/papers/2606.20008.md)).

### Inferences
My ranking, from strongest to weakest support as a reason for non-adoption:

| Rank | Explanation | Verdict |
|---|---|---|
| 1 | Monte Carlo suffices: deterministic, resettable, terminal verifier | Structural, specific to this setting. Weakens with exogenous, non-resettable environments |
| 2 | No state merging in prefix trees removes stitching and tabular IQL's implicit max, and makes density ratios path-length | Fundamental to the prefix representation, not to LLMs. AlphaProof shows the escape |
| 3 | Critic resolution: per-token value differences are tiny compared with critic error | Semi-fundamental. Coarser steps ease it |
| 4 | Incentives: GRPO is good enough, simple and robust | Incidental but decisive in practice |
| 5 | Fine-tuning dynamics: init mismatch and collapse | Real but largely fixable, and already partly fixed |
| 6 | Policy extraction and deployment (not on the original list) | Real and under-discussed |
| 7 | Group baseline removes the need for a critic | True for V-baselines at the prompt level, false as a general bound |
| 8 | Data is cheap, so offline is unnecessary | Half right. The accounting is often wrong |
| 9 | Compute | Weak as a primary reason |
| 10 | Action-space size as such | Weak. The popular version is mostly wrong |
| 11 | Conservatism and support | Secondary |
| 12 | QAM or FQL non-transfer | True but mostly irrelevant, since tokens do not have the problem they solve |

The ranking is my judgment. No head-to-head experiment separates these explanations.

### Gaps
- I found no controlled study that varies TD versus MC targets at LLM scale on the same critic. This is the largest missing measurement (see the final question).

## Critic quality: enormous action spaces, long horizons, sparse terminal rewards, bootstrap error

### Takeaway
Vocabulary size is not the obstacle, because a Q head is the same shape as an LM head. The obstacle is resolution and horizon. Per-token advantages are far smaller than critic error, and token-level bootstrapping has collapsed when tried directly.

### Cited Findings
**Mechanism**
- Park: TD targets are biased, those biases build up over the horizon, and long-horizon means more than about 100 semantic decision steps ([Park blog](https://seohong.me/blog/q-learning-is-not-yet-scalable/)).
- On OGBench tasks, even 1B-sized datasets left standard methods plateaued, and horizon reduction was the only technique found to substantially improve scaling ([2506.04168, abstract only](https://arxiv.org/abs/2506.04168); [Park blog](https://seohong.me/blog/q-learning-is-not-yet-scalable/)).
- Theory:
  - Offline evaluation can need samples exponential in horizon, even with linear realizability and good feature coverage ([Wang, Foster, Kakade, 2010.11895, abstract only](https://arxiv.org/abs/2010.11895)).
  - Over-coverage is a barrier even with concentrability and realizability ([Foster et al., 2111.10919, abstract only](https://arxiv.org/abs/2111.10919)).
- Bellman error is a poor stand-in for value accuracy, so low TD loss does not certify a critic ([Fujimoto et al., 2201.12417, abstract only](https://arxiv.org/abs/2201.12417)).

**Evidence for**
- PPO's value network picks the best of 5 candidate next steps at near chance for most of training, even though explained variance is 0.7 to 0.9 ([VinePPO, 2410.01679](https://arxiv.org/html/2410.01679)). High explained variance and useless action ranking coexist.
- Top-1 ranking among 2, 4 and 8 candidates: discriminative critic 0.604, 0.388, 0.204 (chance 0.5, 0.25, 0.125); generative 0.711, 0.492, 0.332. Critics from 0.6B to 14B reach very similar approximation errors ([GenAC, 2604.10701](https://arxiv.org/html/2604.10701v1)).
- With 45k SFT examples and about 563k verifier-labeled rollouts, a critic's explained variance rose from −32 to about 0.55. Within-problem AUC was 0.60 at 1,024 tokens and 0.84 at 4,096 tokens ([RFPO, 2609.37119](https://arxiv.org/html/2609.37119v1)).
- Token-level Bellman residual minimization on Qwen2.5-Math-1.5B collapsed quickly, with outputs random and meaningless. The authors attribute this to propagating a sparse final reward through many token-wise regressions ([TBRM appendix F.3, 2505.15311](https://arxiv.org/html/2505.15311)). This is the most direct failure report I found, though it comes from authors motivating their own alternative.
- Successful LLM critics overwhelmingly use λ = 1 Monte Carlo targets:
  - VinePPO's PPO baseline, where the authors found λ=1 best.
  - VC-PPO's critic ([2503.01491](https://arxiv.org/html/2503.01491)).
  - GenAC and its baselines.
  - Le Critique's value methods.
  - RFPO's γ=λ=1 fixed point.

**Evidence against**
- Successful TD on language:
  - ILQL uses token-level TD on GPT-2 (Wordle, Visual Dialogue, 4M Reddit comments) with sequences up to 1,024 tokens ([2206.11871](https://arxiv.org/html/2206.11871)).
  - OREO uses token-level soft Bellman at 7B on math and ALFWorld. Step-level performs about the same as token-level ([2412.16145](https://arxiv.org/html/2412.16145)).
- TD at coarse steps can work:
  - TDRM: 1-step TD was best at Best-of-1024 (58.4) and 2-step was best at Best-of-128 (55.4) on MATH-500 ([2509.15110](https://arxiv.org/html/2509.15110)). This is verifier training, not policy learning, and there is no direct MC comparison in the text.
  - FETCH trains a verifier with TD(λ=0.8) ([2502.11183](https://arxiv.org/html/2502.11183)).
- GenAC argues that the limit on discriminative critics is expressiveness (fixed-depth forward pass), not TD, resting on an assumed TC⁰ ≠ P separation ([2604.10701](https://arxiv.org/html/2604.10701v1)). That would make critic failure independent of bootstrapping.
- Policy extraction, not value learning, is often the bottleneck in offline RL ([Park et al., 2406.09329, abstract only](https://arxiv.org/abs/2406.09329)).
- Classification losses help Transformer value functions, including on a Wordle language task ([Stop Regressing, 2403.03950, abstract only](https://arxiv.org/abs/2403.03950)). Le Critique reports only a small early gain from a binary classification loss.

### Inferences
- **The action-space claim is mostly wrong as usually stated.**
  - Enumeration is free: Q(s,·) comes from one forward pass through a vocabulary-sized head.
  - Only a noisy max is expensive. Toy: E[max of K iid N(0,1)] is 1.36 at K=8, 2.52 at K=100 and 4.38 at K=100,000. Going from 100 to 100,000 actions raises overestimation by only about 1.7×, so the size effect is logarithmic.
  - Effective branching is also small. RFPO reports entropy of 0.32 falling to 0.21. If that is per-token in nats (the units are my assumption), e^H is about 1.2 to 1.4 effective actions per token.
- **Signal scale is the sharper statement of the horizon curse.** Write R − V(s₀) as a sum of value increments. They are orthogonal, so their variances sum to Var(R).
  - If Var(R) = 0.25 is spread evenly, rms per-step advantage is 0.0158 at T=1,000 and 0.0056 at T=8,000. At T=150 sentences it is 0.041, and at T=20 plans it is 0.11.
  - Reported critic MSEs of 0.05 to 0.13 ([GenAC Table 4, discriminative](https://arxiv.org/html/2604.10701v1)) imply rms error around 0.23 to 0.36.
  - So a per-token critic must resolve differences about 15 to 60× below its absolute error. This fits near-chance ranking alongside high explained variance, which between-prompt and late-token variance dominate.
  - Caveats: sibling errors are correlated, so differences may be more accurate than absolutes. Value also moves in sparse jumps rather than evenly (Thought Anchors, below), which is favorable.
- Semantic horizon sits right at Park's threshold: 144 sentences per MATH response on average ([Thought Anchors, 2506.19143](https://arxiv.org/html/2506.19143)). The token horizon is well past it.
- **Verdict:** semi-fundamental. The signal-scale problem is arithmetic and cannot be engineered away at token level. Macro-steps and the TD-versus-expressiveness question remain open.

### Gaps
- GenAC's discriminative MSE by size appears only in a figure, and I could not read the values.
- Nobody appears to have measured the distribution of value increments at scale. Thought Anchors did it for only 40 responses.

## Compute: a comparable critic, target networks, double critics, memory

### Takeaway
The cost is real and it is cited, but it is a weak primary explanation. Labs ran full-size critics for years, and the evidence suggests critics need not be comparable in size to the policy.

### Cited Findings
**Mechanism and evidence for**
- A critic for a 7B model takes 112 GB including its optimizer ([VinePPO](https://arxiv.org/html/2410.01679)). It doubles the memory footprint of a training node ([Hugging Face](https://huggingface.co/blog/async-rl-training-landscape)). PPO-style critics roughly double memory and optimization cost ([POISE, 2605.07579](https://arxiv.org/html/2605.07579)).
- ILQL takes roughly 2× SFT training time, with three transformers in training and two at inference ([2206.11871](https://arxiv.org/html/2206.11871)). QAM uses an ensemble of 10 critics plus EMA targets ([2601.14234](https://arxiv.org/html/2601.14234)).
- Dropping or freezing the critic measurably helps: 28% lower per-step time and 9.4 GB less per GPU ([RFPO](https://arxiv.org/html/2609.37119v1)), and about 22.5% less time and 33% less GPU memory against PPO ([TBRM](https://arxiv.org/html/2505.15311)). GenAC costs about 2.1× PPO per iteration and VinePPO about 4.3× by FLOP estimate ([GenAC](https://arxiv.org/html/2604.10701v1)).

**Evidence against**
- Size does not buy accuracy across 0.6B to 14B ([GenAC](https://arxiv.org/html/2604.10701v1)).
- A 1B value model steers a 70B model, improving MATH pass@1 from 60.6 to 63.1 ([Q♯, 2502.20548](https://arxiv.org/html/2502.20548)).
- OREO's 7B critic uses LoRA ([2412.16145](https://arxiv.org/html/2412.16145)).
- A linear probe on the actor's hidden states reached Pearson r 0.838 and matched or beat a token-level PPO critic in one ablation (Avg@32 50.1 vs 49.3) ([POISE](https://arxiv.org/html/2605.07579)).
- Generation is the dominant cost anyway, at 65 to 72% of step time ([2604.26779](https://arxiv.org/html/2604.26779)).

### Inferences
- A second full-size critic adds perhaps 20 to 30% to step time, given that training is about 20 to 30% of the step. That is not prohibitive for a frontier lab. It is prohibitive only with no measured gain to justify it, so compute is an amplifier of the incentive problem, not an independent barrier.
- Ensembles are the exception: QAM-style 10-critic ensembles would need shared backbones or small critics at LLM scale.
- **Verdict:** incidental.

### Gaps
- I found no frontier-scale cost disclosure specific to critics.

## Fine-tuning dynamics: pretrained policy against random critic

### Takeaway
The offline-to-online fine-tuning problem has a close LLM analogue that has been diagnosed and largely fixed for PPO. Forgetting evidence is mixed for on-policy methods and thin for value-based ones. This looks incidental, except for its interaction with off-policy reuse.

### Cited Findings
**Mechanism (RL literature)**
- Value divergence at the onset of fine-tuning causes unlearning, attributed to mismatch between offline and online distributions, and fixed by a short warmup ([WSRL, 2412.07762, abstract only](https://arxiv.org/abs/2412.07762)).
- Cal-QL calibrates a conservative initialization so it carries over to online fine-tuning ([2303.05479, abstract only](https://arxiv.org/abs/2303.05479)).
- Poor RL fine-tuning is largely forgetting of capabilities in states not yet revisited ([Wołczyk et al., 2402.02868, abstract only](https://arxiv.org/abs/2402.02868)).

**Evidence for an LLM analogue**
- PPO collapse in long CoT is attributed to value initialization bias and reward signal decay. AIME pass@1 went from 5.6 to 41.9 with value pretraining on a frozen policy and decoupled λ ([VC-PPO, 2503.01491](https://arxiv.org/html/2503.01491)). Pretraining was sensitive: 50, 100 and 150 steps gave 20.6, 30.1 and 25.1. It closely resembles WSRL's warmup, though the authors do not draw this link.
- Critic explained variance starts at −32 ([RFPO](https://arxiv.org/html/2609.37119v1)). Le Critique uses 20 warmup steps and suggests that relying early on a poorly fit critic slowed Sudoku learning ([2608.16739](https://arxiv.org/html/2608.16739)).
- RFPO: "The cause was the update, not the critic", meaning instability was fixed with one gradient step per batch ([2609.37119](https://arxiv.org/html/2609.37119v1)). The authors acknowledge confounds in their failure analysis.
- Offline policy-gradient training of code models collapsed to pass@1 of 0 by the seventh epoch ([2609.11956](https://arxiv.org/html/2609.11956)). AGRO reports that off-policy learning is less stable and crashes under weak regularization ([2503.19612](https://arxiv.org/html/2503.19612v2)). GRPO lost 1.20 points going from 1 to 4 reuse epochs, and GSPO lost 2.18 ([PNPO, 2608.01418](https://arxiv.org/html/2608.01418)).

**Forgetting**
- On-policy RL forgets less than SFT. Forward KL predicts forgetting (R² = 0.71 on LLM experiments), and 1-0 REINFORCE matched GRPO, while **offline SimPO behaved like SFT** ([RL's Razor, 2509.04259](https://arxiv.org/html/2509.04259)). Off-policy value methods were not studied.
- Contrary: GRPO can forget severely in some configurations ([Cognizant blog, search excerpt only](https://www.cognizant.com/us/en/ai-lab/blog/overcoming-forgetting-in-llm-fine-tuning)). Temporal forgetting has been reported across SFT and GRPO ([2510.17776, citing Li et al.](https://arxiv.org/html/2510.17776)).

**Evidence against this being fundamental**
- Value-based methods can avoid touching policy weights entirely. Q♯ steers with the reference model's weights unmodified ([2502.20548](https://arxiv.org/html/2502.20548)), and ILQL keeps π_β separate ([2206.11871](https://arxiv.org/html/2206.11871)).
- Q-SFT initializes from pretrained logits with no new head, avoiding the random-critic asymmetry ([2411.05193](https://arxiv.org/html/2411.05193)).
- TBRM, VIMPO, BPO and SPO derive values from the policy itself ([TBRM](https://arxiv.org/html/2505.15311); [VIMPO](https://huggingface.co/papers/2606.20008.md); [BPO, 2609.15987](https://www.alphaxiv.org/abs/2609.15987.md); [SPO, 2503.05453](https://arxiv.org/html/2503.05453v1)).

### Inferences
- The asymmetry is a design choice with several published escapes. The more durable issue is that RL's Razor ties retention to on-policy sampling, so moving off-policy may give up a protection the field relies on without noticing. This is untested for Q-learning and is a real open risk.
- A CQL observation of my own: with Q as logits, the CQL(H) penalty is log-sum-exp Q(s,·) − Q(s,a_data), which is exactly the negative log-likelihood of the data token. So for logit-parameterized Q, CQL's regularizer is the supervised pretraining loss, and a pretrained model starts nearly optimal for it.
- **Verdict:** incidental for the critic's initialization. Open question for retention under off-policy updates.

### Gaps
- No study I found measures capability retention under TD-based policy updates at LLM scale.

## Why SFT and verifier-based policy gradient work so well: does Monte Carlo beat TD here?

### Takeaway
Yes, in this setting, on theory and on revealed preference. With a deterministic environment, resets and a terminal verifier, Monte Carlo is unbiased, cheap to resample and competitive. This is the best-supported structural explanation, and it weakens as environments become exogenous or non-resettable.

### Cited Findings
**Evidence for**
- Finite-horizon MC was not worse than TD, even with sparse or delayed rewards; infinite-horizon MC reproduces classic results that favor TD ([Amiranashvili et al., 1806.01175, abstract only](https://arxiv.org/abs/1806.01175)).
- Batch TD(0) converges to the certainty-equivalence estimate for the maximum-likelihood Markov model, while batch MC minimizes training-set MSE. The authors expect the TD answer to generalize better if the process is Markov ([Sutton & Barto §6.3](http://incompleteideas.net/book/first/ebook/node63.html)).
- Q♯ is explicitly supervised, with no bootstrapping or moving targets, and it assumes deterministic transitions. It says stochastic settings would need TD, which relies on stronger Bellman-completeness assumptions ([2502.20548](https://arxiv.org/html/2502.20548)).
- MC value estimates via resampling reach PPO's peak in 9× fewer steps on RhoMath 1.1B and 2.8× on DeepSeekMath 7B, with 3.0× and 1.51× wall-clock gains, despite K=9 auxiliary rollouts ([VinePPO](https://arxiv.org/html/2410.01679)).
- The agent controls transitions, which enables multiple trajectory sampling and makes RLOO viable ([lancelqf notes](https://lancelqf.github.io/note/llm_post_training)). Simple REINFORCE variants outperform PPO, DPO and RAFT in one study ([Back to Basics, 2402.14740, abstract only](https://arxiv.org/abs/2402.14740)). Rejection sampling is close: RAFT++ 56.1 versus GRPO 56.3 ([2504.11343](https://arxiv.org/html/2504.11343)). It often beats DPO as well ([OREO](https://arxiv.org/html/2412.16145)).
- Sutton's Bitter Lesson favors general methods that leverage computation, naming search and learning. It is not anti-value: it credits self-play learning of a value function ([essay](http://www.incompleteideas.net/IncIdeas/BitterLesson.html)).
- Park lists LLM post-training, AlphaGo and OpenAI Five among on-policy successes without TD ([blog](https://seohong.me/blog/q-learning-is-not-yet-scalable/)). GAE handles longer horizons at the cost of variance.

**Evidence against**
- Park argues off-policy RL still needs a scalable way to learn values, and that larger n in TD-n brings higher variance and suboptimality, so n must be tuned per task ([BAIR post](https://bair.berkeley.edu/blog/2025/11/01/rl-without-td-learning/)).
- Outcome-only rewards can make the sample complexity of leaving the base model's support exponential in sequence length, while process rewards make it linear in N ([Base Model Barrier, 2603.06957](https://arxiv.org/html/2603.06957)). This is theoretical support for intermediate signals, whether or not they are bootstrapped.
- MC needs verifiers. Human or user rewards are sparse, noisy and not resampleable (see the next question).
- Sutton & Barto note TD has usually been found to converge faster than constant-α MC on stochastic tasks ([§6.2](http://incompleteideas.net/book/first/ebook/node62.html)). LLM rollouts are stochastic through the policy, so this applies to prediction on merging states but not, per the toy below, to tabular prefix trees.

### Inferences
- **Toy check of the tree result.** For a tabular on-policy batch, TD(0) and MC agree exactly on a prefix tree: V(s) is a visit-weighted average of children, which by induction from the leaves is the mean return below s. In simulation: max |V_TD − V_MC| was 2e-16 on a prefix tree versus 0.30 on a merging graph, with 40 episodes, depth 6, 3 actions.
- So on exact-prefix states, TD's classical data-efficiency advantage is zero by construction in the tabular case. Any advantage must come from the max (control) or from function-approximator generalization.
- SFT and GRPO do not lack long-horizon credit because the terminal verifier makes the label unbiased, and resampling turns variance into a compute problem. The Bitter Lesson reading: MC plus resampling is the general-method-plus-compute option here.
- **Verdict:** structural to deterministic, resettable, verifier-rewarded text. Not fundamental to LLMs in general.

### Gaps
- I read Amiranashvili only at abstract level, and applying it to LLM text is an extrapolation.

## Simulator abundance: is offline RL's motivation absent, and where does it remain?

### Takeaway
"Rollouts are cheap" is true relative to robots but false relative to training steps, since generation dominates cost. That pressure has produced off-policy reuse by importance weighting and logit-parameterized methods, not Q-learning. Data-limited domains are the real offline case, but practice there goes through reward models rather than offline Q-learning.

### Cited Findings
**Costs**
- Generation is 65 to 72% of step time ([2604.26779](https://arxiv.org/html/2604.26779)).
- 512 rollouts at 32K tokens are estimated (not measured) at about 45 minutes on one H100 with a 7B model and about 3.7 hours with a 32B model ([Hugging Face](https://huggingface.co/blog/async-rl-training-landscape)).
- Reaching target accuracy took 1 to 42M rollouts depending on method and model ([2605.26606](https://arxiv.org/html/2605.26606)). RFPO's critic alone saw about 563k.

**Reuse already happening**
- PNPO at 4 reuse epochs matched the 1-epoch result with about a quarter of new responses, but it is a biased estimator, from one run per configuration ([2608.01418](https://arxiv.org/html/2608.01418)).
- SPO gets about 85% wall-clock speedup over PPO and halves sampling with 50% offline data, though PPO still led on pass@1 at 8.4 versus 6.3 ([2503.05453](https://arxiv.org/html/2503.05453v1)). Its motivation is reuse of hard-to-find solutions.
- Offline code RL trains in 35 minutes to about 6 hours on one A100 with 8,321 samples, but collapse is a risk ([2609.11956](https://arxiv.org/html/2609.11956)).

**Data-limited domains**
- User interaction logs are argued to be highly valuable for off-policy learning. However, production systems log the most likely output, which removes exploration, and feedback can be too noisy (5-point α = 0.51, pairwise α = 0.39). A few hundred cardinal judgments significantly improved an NMT system via a reward estimator ([Kreutzer et al., 2011.02511](https://arxiv.org/html/2011.02511)).
- Meta's RLUF: Love reactions on about 0.1% of messages, a classifier from about 1M upsampled examples, then policy optimization with a KL penalty. That gave +28% in a live A/B test, along with reward hacking ([2505.14946](https://arxiv.org/html/2505.14946v1)).
- Learn-to-Ask decomposes logged expert dialogues into single-turn tasks ([2510.25441, search excerpt only](https://arxiv.org/html/2510.25441)).

### Inferences
- In text-only domains, a reward model trained on logs turns the LLM into its own simulator, so offline RL's motivation collapses into reward-model learning plus cheap rollouts. RLUF is exactly this pattern.
- Offline value learning is only strictly necessary when **transitions** are exogenous and costly: user turns, tool calls, medical or scientific environments, non-resettable sandboxes. There, MC resampling is unavailable and Q♯'s deterministic assumption fails. This is the setting where the pro-TD argument is strongest and least tested.
- Deterministic or low-temperature logging limits off-support learning regardless of algorithm.
- **Verdict:** half right. The claim holds for verifier math but does not hold for agents and logs.

### Gaps
- I found no credible paper on offline value-based LLM training on real medical data or on production agent logs with off-policy correction. No dollar-per-rollout data either; only time estimates, and those are not always measured.

## Stitching: does it happen, is a prefix a Markov state, do states recur?

### Takeaway
A text prefix is trivially Markov but never recurs, so exact-prefix stitching does not exist. Within one prompt with a terminal reward, stitching cannot even create a new solution. Real stitching requires shared subproblems across prompts, either via an environment-given canonical state (AlphaProof) or soft merging through generalization. Evidence for semantic convergence exists, but evidence that it is value-equivalent is thin. This is the least-explored and most interesting part of the question.

### Cited Findings
**The formal state**
- The state is the prefix, the action is the next token, and transitions are deterministic ([Q♯ Assumption 2.1](https://arxiv.org/html/2502.20548)). A survey notes a reasoning action deterministically leads to a fixed next state ([2510.09988, search excerpt only](https://arxiv.org/pdf/2510.09988)).
- BPO: under deterministic transitions and terminal rewards, per-token advantages telescope, so only the terminal reward and initial value remain. The optimum matches only on states reachable under the rollout policy ([2609.15987](https://www.alphaxiv.org/abs/2609.15987.md)).

**What stitching is**
- Stitching is combinatorial generalization, evaluating (state, goal) pairs never seen together. SL-based methods should not be expected to stitch, even with large data and models, and the authors suggest relevance to text ([Ghugare et al., 2401.11237, abstract only](https://arxiv.org/abs/2401.11237)).
- ILQL claims dynamic programming lets it combine locally optimal parts of suboptimal trajectories, but it presents no direct test in the text I read ([2206.11871](https://arxiv.org/html/2206.11871)).
- OREO does not test or claim stitching, though it credits failed trajectories for its ALFWorld gains ([2412.16145](https://arxiv.org/html/2412.16145)).

**Evidence for merging or recurrence**
- AlphaProof uses a Markov tactic state as the state and merges tactics leading to the same Lean state, modulo renaming and reordering of identical hypotheses. It has a value head and handles multi-subgoal states with min-return, ~80M auto-formalized statements in training per secondary sources, and 3 of 5 non-geometry IMO 2024 problems solved ([Nature mirror](https://hn.jakechampion.name/reader/https://www.nature.com/articles/s41586-025-09833-y); [abstract page](https://research.google/pubs/olympiad-level-formal-mathematical-reasoning-with-reinforcement-learning/)). It is AlphaZero-style and I could not confirm whether targets are bootstrapped.
- FETCH: sibling redundancy N/C grows linearly in N, and merging semantically equivalent siblings cuts BFS from 2.47 to 0.88k tokens and MCTS from 10.7 to 3.03k, while slightly raising accuracy ([2502.11183](https://arxiv.org/html/2502.11183)). This covers only siblings and uses sentence-embedding similarity.
- Thought Anchors filtered resampled sentences at a median embedding similarity of 0.8 to the original, so about half of the resamples are similar ([2506.19143](https://arxiv.org/html/2506.19143)). Thought Branches shows content reappearing after removal, and plan sentences resist removal ([2510.27484](https://arxiv.org/html/2510.27484)).
- Early reasoning steps follow similar representation-space paths for correct and incorrect solutions, diverging late, with AUC up to 0.87 on late-step features ([Sun et al., ACL 2026](https://aclanthology.org/2026.acl-long.1237.pdf)).
- Lemma pools: Seed-Prover keeps proven lemmas for retrieval and recombination across a proof ([2507.23726, abstract and secondary summaries](https://www.alphaxiv.org/abs/2507.23726v2)).
- SNDT stitches steps across diffusion traces: +23.9 points average against LLaDA in the 8B setting, and +4.3 against Qwen3-8B ([2602.22871](https://arxiv.org/html/2602.22871v1)).

**Evidence against**
- SNDT has no compatibility check. An autoregressive solver must reconcile steps, instructed to disregard contradictions, which suggests stitched steps are not reliably compatible and that the benefit partly comes from the solver and from ensembling ([2602.22871](https://arxiv.org/html/2602.22871v1)).
- FETCH's merging is a similarity heuristic with a score aggregator. Similar text may not share value.
- Filler tokens can carry computation that the visible text does not show ([Let's Think Dot by Dot, 2404.15758, abstract only](https://arxiv.org/abs/2404.15758)). This argues that a semantic summary of the text need not be a sufficient state.
- "Consistent Paths" concerns convergence of a trajectory toward its own answer, not sharing between trajectories ([CoVo, 2506.08745](https://arxiv.org/abs/2506.08745)).
- "Path reuse" evidence comes from synthetic graphs and is not a quantified metric ([2604.03557](https://arxiv.org/html/2604.03557)).
- No paper I found directly tests whether value-based training stitches in LLM reasoning.
- AlphaProof filters out failed attempts from network updates, so it does not resemble offline learning from suboptimal data ([Nature mirror](https://hn.jakechampion.name/reader/https://www.nature.com/articles/s41586-025-09833-y)).

### Inferences
**1. A within-prompt no-new-solutions lemma.** Take a deterministic environment, a single start state and a terminal-only reward.
- Any stitched path from the data ends in a suffix of a successful rollout B. B started at the same s₀, so B itself already solves the prompt.
- Therefore stitching cannot turn an unsolved prompt into a solved one.
- It can only extend credit to the prefixes of failed rollouts that reached a state on B.
- Classic stitching benefits require different starts or different goals, so for LLMs they must come from **across prompts**.

**2. Exact prefixes contain the prompt, so they never merge across prompts.** Any real cross-prompt stitching needs an abstraction function, explicit or learned.

**3. Toy on the Countdown generator in `tools/countdown.py`** (4 numbers from 1 to 99, targets 10 to 100, uniform random legal moves, state = remaining multiset plus target, integer-only moves):

| Setting | Solved directly | Unsolved prompts rescued by cross-prompt stitching | Same, with hindsight relabeling |
|---|---|---|---|
| 100k goals, 8 rollouts | 23.2% | 39.7% | 55.8% |
| 20k goals, 8 rollouts | 23.1% | 18.9% | 41.4% |
| 100k goals, 1 rollout | 3.4% | 2.2% | 6.4% |
| 100k goals, 8 rollouts, numbers 1 to 25 | 19.5% | 54.9% | 80.0% |

- Most rescues are shallow: 36.3% were possible via a 2-number state, against 7.3% via a 3-number state. Only 7.1% of visited (state, target) pairs recurred across prompts at 100k goals.
- Within one prompt, the median merge ratio of action sequences to canonical states is only 2.45.
- Interpretation: in a benchmark with an obvious Markov abstraction, stitching is real, grows with data, and benefits strongly from hindsight goals, but is shallow. A 2-number rescue is nearly a one-step lookup an LLM can do unaided.
- A random policy is not an LLM, and the LLM would have to actually express canonical states.

**4. What non-merging does to IQL.** With one sampled action per prefix, expectile regression has only one target, so V(s) = Q(s,a) for any τ, and tabular IQL equals MC. At true branch points, τ interpolates from the mean to best-of-sampled-subtree. So tabular IQL on a prefix tree is a softened rejection sampler, which plausibly connects to why RAFT-style methods are so competitive. Upper-expectile improvement comes only from function-approximator collisions between nearby prefixes.

**5. Density ratios.** In a tree, state visitation ratio = path likelihood ratio = product of per-token ratios. Marginalized IS beats the curse of horizon by reweighting on state visitation instead of paths ([Liu et al., 1810.12429, abstract only](https://arxiv.org/abs/1810.12429)), and I infer this needs state recurrence to gain anything; a tree gets none of that benefit.
- TBRM argues the Markov property leaves only state-wise distribution shift, improving horizon dependence by H² ([2505.15311](https://arxiv.org/html/2505.15311)). On a prefix tree its concentrability may hide exactly this path ratio. I did not read the proof, so this is a question, not a refutation.
- PNPO's geometric-mean compression of the cumulative prefix importance ratio is a practical response to the same object ([2608.01418](https://arxiv.org/html/2608.01418)).

**6. Generalization is the only way in.** VinePPO's authors hypothesize that critics rely on memorization early and struggle to generalize to more diverse later steps ([2410.01679](https://arxiv.org/html/2410.01679)). If true, soft merging by function approximation is weak precisely where it is needed.

**7. Analogies, ordered by how well they satisfy Markov sufficiency:**
- Lean tactic state: environment-given, verified.
- Countdown multiset, or a program state or REPL environment: canonical.
- Lemma pool: compositional but not a single state.
- Agent-written summaries or plans: constructed, and possibly lossy.
- Sentence embeddings: soft, value-equivalence unverified.

This ordering predicts where value-based methods should work first. AlphaProof's success sits at the top.

**Verdict:** fundamental to the raw prefix MDP, not to LLM RL. The most promising positive reading is that the right question is not "Q-learning on tokens", but "value learning on abstractions where states recur".

### Gaps
- There is no quantitative measurement of how often value-equivalent states recur in natural LLM reasoning, within or across prompts.
- I could not establish how much AlphaProof's merging contributes, or whether its value targets bootstrap.

## Conservatism and support constraints when the behavior policy is the pretrained policy

### Takeaway
On-policy small-step training is implicitly conservative, and the leading recipes have removed explicit KL penalties without disaster. Conservatism matters when extracting a policy from offline data, and the π_β·exp(Q) form builds in support. It is not the binding constraint, and the support limit may itself be a cost.

### Cited Findings
- GRPO adds KL directly to the loss, coefficient 0.04 ([DeepSeekMath](https://arxiv.org/html/2402.03300)). DAPO removes it, reasoning that in long CoT the model may legitimately move far from its initial state ([2503.14476](https://arxiv.org/html/2503.14476)). RLUF keeps it ([2505.14946](https://arxiv.org/html/2505.14946v1)).
- On-policy RL is biased toward low-KL solutions, while SFT can end up arbitrarily far from the base model ([RL's Razor](https://arxiv.org/html/2509.04259)).
- Support as a limit: PG struggles to go beyond base-model support, with exponential cost under outcome rewards, and empirical likelihood quantiles near zero for small ε ([2603.06957](https://arxiv.org/html/2603.06957)).
- Naive off-policy KL-regularized PG does not reach π\*, since KL is the wrong regularizer in the off-policy case ([AGRO](https://arxiv.org/html/2503.19612v2)).
- π_β·exp(Q) steering: Q♯ has lower KL than CD for higher accuracy (2.65 vs 6.39 on GSM8K, Llama 3 8B) ([2502.20548](https://arxiv.org/html/2502.20548)). ILQL uses the same form plus a CQL term ([2206.11871](https://arxiv.org/html/2206.11871)). QAM's target has the same form with a KL-derived constraint, and notes low-behavior-probability optima are hard to represent ([2601.14234](https://arxiv.org/html/2601.14234)).
- CQL(H) needs log-sum-exp over actions ([2006.04779](https://ar5iv.labs.arxiv.org/html/2006.04779)); ILQL adds such a term on tokens.

### Inferences
- GRPO's small steps plus fresh sampling act as an implicit trust region (RL's Razor supports this; it is a tendency, not a guarantee), which is why dropping KL is survivable.
- At the first iteration, β equals the current policy, and conservatism mainly governs what counts as a step away. Off-support overestimation matters as soon as one extracts from replay. With one action per prefix, all other tokens are unobserved at that prefix, so everything relies on generalization or π_β weighting.
- CQL's enumeration is a non-issue: `logsumexp` over a vocabulary head is cheap and, for logit-Q, equals the data NLL (see the fine-tuning section).
- **Verdict:** incidental. Conservatism is available off the shelf and does not explain non-adoption. The Base Model Barrier suggests too much support-constraint is a separate cost.

### Gaps
- Q♯'s KL units (per-sequence or otherwise) were not confirmed. I found no direct study of how far on-policy LLM training moves in path KL as a function of learning rate.

## The group baseline: when does GRPO's mean remove most of the need for a critic?

### Takeaway
A V-baseline with MC returns only subtracts information about the past, so it is near-useless if outcomes resolve late. The group mean captures most of the available prompt-level reduction. A true per-token advantage could reduce variance by up to a factor of T, but critics are not accurate enough to realize that. Measurements show small, setting-dependent gains.

### Cited Findings
- GRPO's mean baseline vs ordinary value baseline vs privileged value:
  - Value baselines beat the group mean on variance only when the critic is well fit ([Le Critique](https://arxiv.org/html/2608.16739)).
  - VF beat Mean on Reasoning Gym, slightly underperformed on CodeIO, and was weakest on Sudoku; privileged was best everywhere; Tether beat VF on all four tasks.
  - LOO mean baseline error is p(1−p)/(K−1), and doubling K from 8 to 16 at p = 0.5 cuts standard error from 0.19 to 0.13 at the cost of half as many tasks.
  - The paper reports no numeric gradient-variance values.
- Average validation across six benchmarks: GRPO 50.22, RLOO 49.93, VC-PPO 50.39, GenAC 51.90, with no RL seed variance reported ([GenAC](https://arxiv.org/html/2604.10701v1)).
- POISE 58.10 vs DAPO 56.75 vs RLOO 56.42 on Qwen3-4B, and token-level PPO critic 49.3 vs POISE 50.1, without cross-rollout 40.7 ([2605.07579](https://arxiv.org/html/2605.07579)). A controlled experiment found m=8 gave higher gradient variance than m=1 at fixed rollout budget, per the same paper's summary. That suggests group size trades against prompt diversity.
- VC-PPO at 16K context: AIME 2024 pass@1 of 48.8 vs 38.9 for GRPO, pass@32 73.3 vs 70.0 ([2503.01491](https://arxiv.org/html/2503.01491)). RAFT table: GRPO 56.3 vs PPO 52.5 on Qwen2.5-Math-7B ([2504.11343](https://arxiv.org/html/2504.11343)). So rankings flip with the recipe.
- Large groups cause straggler delays ([Le Critique](https://arxiv.org/html/2608.16739)). Differential rollout allocation saves 1.5× or more over GRPO at n=64 to 128, with savings shrinking to 1.0 to 1.4× at n=16 ([2605.26606](https://arxiv.org/html/2605.26606)). The RL's Razor study found REINFORCE and GRPO retain similarly, and ablations show GRPO's specific form matters little in that respect.
- The critic-free update may already carry a value-gradient-like signal via backprop through hidden states; the authors describe their setup as controlled and partly toy-like ([Value-Gradient Hypothesis, 2605.21654](https://arxiv.org/html/2605.21654)). Pivotal Token Search finds tokens where success probability shifts ([SPO](https://arxiv.org/html/2503.05453v1)).

### Inferences
**A martingale decomposition (my derivation; toy-verified).** Let A_t = V(s_{t+1}) − V(s_t), which are orthogonal and sum to R − V(s₀). With unit-scale, independent per-token scores:
- Constant or group-mean baseline: gradient second-moment trace ≈ T·c·Var(R)·K/(K−1).
- V(s_t) baseline with MC return: T terms, each c·Var(R | s_t). The result depends on **when** value resolves, removing only past increments.
- True advantage (Q(s,a) − V(s), or TD(0) with an oracle): c·Var(R), independent of T. That is up to a factor of T lower.

Toy results (T = 1,000 Bernoulli tokens, 21 pivots with majority rule, K = 8, 20k samples):

| Estimator | Pivots spread evenly | Pivots early | Pivots late |
|---|---|---|---|
| Exact mean baseline | 62.5 | 62.5 | 62.5 |
| Leave-one-out group mean | 71.2 | 70.9 | 71.2 |
| Oracle V + MC return | 39.2 | 1.66 | 61.5 |
| Oracle advantage | 0.06 | 0.06 | 0.06 |

Implications:
- The group mean is near the best a constant can do, with a K/(K−1) penalty. It removes the need for a *prompt-level* critic.
- PPO with λ = 1, the setting everyone found best, gains from a critic only when outcomes resolve early. Sun et al.'s late-stage divergence suggests the late case is common. This would explain why V-baselines add so little, without assuming they are bad critics.
- The unexplored prize is **action-level** advantage, which needs either resampling, as in VinePPO's large gains, or Q functions. So the value-based case is not refuted by GRPO, because GRPO comparisons have tested a weak form of critic. Bias and token-level resolution stand in the way (see the critic-quality section).
- Bounds on this toy: independent tokens, separate per-token parameters, no shared-network cross-terms, and prompt-sampling noise ignored. In real training, between-prompt diversity (POISE's m=1 finding) may dominate and shrink the gain.

**Verdict:** The baseline removes much of the need for V-style critics, as the literature measures them. It does not remove the case for action-level credit.

### Gaps
- No paper I read reports numeric gradient-variance reductions for a learned Q-style advantage against the group mean at scale. VinePPO's and POISE's figures were not readable as numbers.

## Flow and diffusion policies (QAM, FQL), and what IQL and CQL actually need

### Takeaway
QAM and FQL's assumptions do not transfer to tokens. More importantly, they solve a problem tokens do not have, since sampling from π_β·exp(τQ) is closed-form for a categorical policy. IQL and CQL have no such formal barrier: IQL fails for a subtler reason (no sibling actions), and CQL's enumeration is easy.

### Cited Findings
- **FQL:** 𝒜 = ℝ^d. Flow matching uses linear interpolation in action space. The one-step policy maximizes Q_φ(s, μ_ω(s,z)) with gradients through a^π, so it needs Q differentiable in a. It has a distillation loss, 10 Euler steps, two Q functions, and no mention of discrete actions ([2502.02538](https://arxiv.org/html/2502.02538)).
- **QAM:** 𝒜 = ℝ^A. The terminal adjoint is g̃₁ = −τ∇_{a₁}Q_φ(s,a₁). It uses a memoryless SDE schedule, target π\* ∝ π_β·exp(τQ_φ), T = 10 steps, K = 10 critics, chunks of h = 5 on some domains. Low-behavior-probability optima are hard, so a Wasserstein relaxation is added ([2601.14234](https://arxiv.org/html/2601.14234)).
- **TRQAM:** small critic errors can be amplified exponentially in QAM (abstract claim) ([2605.27079](https://arxiv.org/abs/2605.27079)).
- **IQL:** Uses only dataset tuples, avoids querying unseen actions, and uses expectile regression with AWR extraction. It is not formally restricted to continuous actions. It warns that environment stochasticity makes a large target not reflect a single good action ([2110.06169](https://arxiv.org/html/2110.06169)).
- **ILQL on tokens:** Expectile V, Bellman Q with target networks, CQL term, and π ∝ π_β·exp(β(Q−V)) by adding to logits. AWR was reported as somewhat unstable on language models, but its own extraction is reported as stable ([2206.11871](https://arxiv.org/html/2206.11871)).
- **CQL(H):** log-sum-exp over actions minus data Q. Sampling variance is the concern for the continuous case, per the paper's discussion of estimation ([2006.04779](https://ar5iv.labs.arxiv.org/html/2006.04779)).
- **Embedding actions:** Wolpertinger embeds actions and uses nearest neighbors, up to 1M actions, and names language models as an application; it requires prior information about actions ([1512.07679, abstract only](https://arxiv.org/abs/1512.07679)).
- **Diffusion LLMs:** Mercury's latents live in discrete token space, with a forward Markov chain over tokens; the paper mentions RLHF or DPO only as possible with the loss swapped ([2506.17298](https://arxiv.org/html/2506.17298)).
- **Latent RL for LLMs:** DLR's latent policy with a frozen decoder uses no critic and leaves the latent policy density unspecified, so I treat its numbers as weak ([2601.17275](https://arxiv.org/html/2601.17275v1)). A community write-up lists other latent-GRPO variants ([dev.to, search excerpt only](https://dev.to/g_factor/latent-grpo-reinforcement-learning-in-continuous-thought-space-50cl)).
- **Other:** Q-Transformer applies autoregressive per-dimension discretized Q-learning to robot actions ([2309.10150, abstract only](https://arxiv.org/abs/2309.10150)), the closest structural analogue, and reports beating prior offline RL and imitation methods on a real-robot suite. Q-SFT puts Q into cross-entropy on GPT-2 sizes ([2411.05193](https://arxiv.org/html/2411.05193)). Soft Q-learning is equivalent to a policy gradient method ([Schulman et al., 1704.06440, abstract only](https://arxiv.org/abs/1704.06440)).

### Inferences
- **What breaks for tokens:** ∇_a Q at an action has no meaning without an embedding, linear interpolation between tokens lands off-manifold, and the memoryless and continuous assumptions fail.
- **Why that barely matters:** Per-token categorical policies are fully expressive and exp-tilting is a logit addition. Expressive policies matter in continuous control because a Gaussian cannot represent multimodal data, while an autoregressive LLM already can. The FQL and QAM contribution is therefore mostly moot for tokens.
- **Where the ideas could matter:** Macro-actions (a sentence or plan embedding as "action"), where the policy over chunks really is intractable and chunking gives horizon reduction. Risks: decoder fidelity, off-manifold gradients and TRQAM-style error amplification given weak critics. I found no paper using action-gradient critics through a latent to decoded tokens.
- The Value-Gradient paper hints that the policy's own backprop through hidden states is already a partial substitute, but that is a toy setup.
- **IQL verdict:** Formally the best fit: no max, no OOD queries, and deterministic text transitions avoid its stochasticity caveat. In practice it degenerates with one action per prefix (stitching section). It needs branching data or generalization, and its AWR extraction is noted as unstable. TBRM's token-level failure is a warning, but ILQL's success says this is not universal.
- **Verdict:** Non-transfer of QAM and FQL is fundamental but irrelevant to explaining non-adoption of value-based RL on tokens.

### Gaps
- QAM's task horizons and discount were not in the text I read. I found no diffusion-LLM-plus-Q-gradient work.

## Policy extraction and deployment (added obstacle)

### Takeaway
Even a good Q must become a deployable policy. Steering keeps a value model in the serving path and distillation via AWR is unstable, so the path to a single deployable model is weakly developed. This gets less attention than critic quality.

### Cited Findings
- Extraction often matters more than value learning ([2406.09329, abstract only](https://arxiv.org/abs/2406.09329)).
- ILQL: AWR unstable due to high-variance gradients; naive perturbation gives over-smoothed probabilities; its calibrated extraction is reported more stable than AWR and GOLD ([2206.11871](https://arxiv.org/html/2206.11871)).
- A 2026 paper states that the ILQL authors observed that extraction from the value head results in instability, and cites this as a reason for using PG ([2609.11956](https://arxiv.org/html/2609.11956)). ILQL's text supports only part of that: it says AWR and naive extraction had problems, and that its own method is stable.
- Guidance requires running the reference and value model together at inference ([Q♯](https://arxiv.org/html/2502.20548)). ILQL uses two transformers at inference.
- Q♯ gains saturate after about two iterations ([2502.20548](https://arxiv.org/html/2502.20548)).

### Inferences
- The "Q-learning is unstable on LLMs" meme partly traces to a compressed reading of ILQL. That is a good example of how popular explanations outrun their evidence.
- Serving cost and tooling are probably underweighted. Logit-parameterized methods (TBRM, SPO, Q-SFT) are attractive because extraction is a non-problem.
- **Verdict:** Incidental engineering, but real.

### Gaps
- I have no evidence on what labs actually tried internally and did not publish.

## Organizational and incentive factors, and the counter-position

### Takeaway
Incentives likely matter as much as any technical factor: a simple, robust baseline, a math benchmark that favors it, and no shared test where off-policy value methods should win. The evidence is compatible with "underexplored", and I cannot rule that out. However, the strongest reading is narrower: value functions are underexplored, while token-level TD has weak prospects unless states are abstracted.

### Cited Findings
- **Baselines and recipes:** GRPO removes a model and avoids an unestablished practice ([RLHF book](https://rlhfbook.com/c/11-policy-gradients.html)). The libraries are critic-free by convergence ([Hugging Face](https://huggingface.co/blog/async-rl-training-landscape)). Recipe sensitivity is severe: 5.6 to 41.9 from fixes to the same PPO setup ([VC-PPO](https://arxiv.org/html/2503.01491)), and stability from a single update rule ([RFPO](https://arxiv.org/html/2609.37119v1)).
- **Benchmarks:** LMRL-Gym exists with 8 multi-turn tasks and offline value-based tooling, and its motivation explicitly names the need for stable algorithms and benchmarks ([2311.18232, abstract only](https://arxiv.org/abs/2311.18232)). Q-SFT uses it with GPT-2-scale models ([2411.05193](https://arxiv.org/html/2411.05193)). OGBench and D4RL are the RL community's benchmarks ([FQL](https://arxiv.org/html/2502.02538)). Post-training results are almost entirely math: GenAC, RFPO, TBRM (main experiments), PNPO, VIMPO. Le Critique and POISE are broader, with up to six domains.
- **Scale gap:** ILQL and Q-SFT top out at GPT-2 sizes and LLaVA, OREO at 7B, TBRM at 7B. Q♯ steers 70B but is MC-trained. I found no bootstrapped token-level method at 30B or larger; BPO runs at 30B but has no intermediate value estimates ([BPO](https://www.alphaxiv.org/abs/2609.15987.md)).
- **Pro-underexplored evidence:**
  - Better credit can be very valuable: 9× fewer steps with VinePPO.
  - Instability has been traced to recipes rather than critics by several papers.
  - Multi-turn Sudoku showed the largest privileged-critic gain ([Le Critique](https://arxiv.org/html/2608.16739)).
  - Process rewards turn exponential barriers into linear ones in theory ([2603.06957](https://arxiv.org/html/2603.06957)).
  - Bellman-structured critic-free methods post gains: BPO's 11.0 points over GRPO-ClipHigher, with checkpoint selection on the same benchmarks; VIMPO 20.8 vs 17.6 on AIME 2025, single seed.
  - 2026 alone produced many of the critic papers cited here.
- **Anti-underexplored evidence:**
  - Average gains from learned critics or probes are about 0 to 2 points ([GenAC](https://arxiv.org/html/2604.10701v1); [POISE](https://arxiv.org/html/2605.07579)). VC-PPO at 16K context is the notable outlier, on a single benchmark.
  - The token-level BRM collapse in TBRM.
  - RFPO's continuous reward is unstable late in training, and binarization is needed.

### Inferences
**Best case for the counter-position:**
- Every published failure confounds TD with recipes, critic size, loss, step granularity or math-only tasks.
- No one has run a well-engineered TD method (classification loss, warmup, small steps, step-level actions, frozen backbone) against tuned GRPO at scale on a task with exogenous transitions.
- The "doesn't scale" evidence mostly comes from continuous-control OGBench, a different domain.

**Why I do not fully accept it:**
- The tree argument and the lemma are not recipe issues. They predict TD's distinctive gains are absent on raw prefixes, however good the engineering.
- Value-function progress so far has come with λ = 1, and no one seems to have pushed in the other direction and succeeded at long horizon.

**Revealed preference caveat:** Labs may have tried and not published, which I cannot observe. A negative-results bias would inflate "underexplored".

**Bellman structure is already being adopted**, in logit form. "Value-based RL is not used" is becoming partly a question of naming, given the soft-Q and PG equivalence. What is really absent is a *separate bootstrapped critic*.

**Verdict:** Incentive factors are incidental but powerful. Underexplored: yes for action-level values, abstractions and exogenous environments. Unworkable: plausibly yes for offline Q-learning directly on tokens with terminal rewards, though this is not proven.

### Gaps
- Direct commentary from primary authors explaining the absence of Q-learning is scarce. I relied on paper introductions and Park's posts. No verified talk transcript was used.

## Most promising research directions, each with a falsifying experiment (all my own inference)

### Takeaway
Test the structural claims directly before building new algorithms. The highest-value experiments are a TD-versus-MC sweep on one critic, a measurement of whether value-equivalent states recur, and a cross-prompt stitching test on a task with a real Markov abstraction. Countdown is a good first testbed.

### Cited Findings
- All items below are my own proposals. They build on sources cited in earlier sections. They are not findings from the literature.

### Inferences
1. **TD(λ) sweep on identical critics.** Same frozen policy, critic and data, with λ ∈ {0, 0.5, 0.9, 0.95, 1}, and T ∈ {256, 1K, 4K, 16K}, at token and sentence granularity. Score against resampled ground truth and on within-prefix ranking (VinePPO's protocol).
   - *Prediction:* λ=1 wins at token level for long T; lower λ becomes competitive at step level.
   - *Falsified if* λ < 1 clearly beats MC at T ≥ 4K at token level.
2. **Do value-equivalent states recur?** Take pairs of intermediate states from different rollouts (same prompt, then different prompts), measure embedding distance, and estimate each state's MC value by resampling.
   - *Prediction:* near neighbors have only modestly lower value gaps than random pairs, except where a canonical state exists.
   - *Falsified if* nearest neighbors are strongly value-equivalent across prompts, which would make soft stitching viable and undermine my pessimism.
3. **Cross-prompt stitching on Countdown.** Train value models on raw prefixes versus prompts rewritten to show canonical state (remaining numbers, target), with and without hindsight goals, at equal rollout budget.
   - *Prediction:* canonical plus hindsight beats raw and beats GRPO on hard goals (`COUNTDOWN_MAX_SOLUTIONS=1`), with the gain concentrated in shallow states per the toy.
   - *Falsified if* canonical states give no sample-efficiency gain over tuned GRPO, or if a raw-prefix critic matches canonical (then abstraction is unnecessary).
4. **Empirical gradient-variance decomposition.** On a subset of prompts, use expensive resampling to compute oracle-like V and Q, and measure gradient variance for group mean, V + MC, and Q advantage, at token and step granularity, including prompt-sampling noise.
   - *Prediction:* V + MC gives little when value resolves late; Q gives a much larger reduction.
   - *Falsified if* the Q advantage's reduction is under about 2× after prompt noise is included, which would validate GRPO as near-sufficient.
5. **Branch-augmented IQL.** Sample K continuations at high-entropy or pivotal prefixes, so that expectile regression has real sibling actions, versus standard one-path data at equal tokens.
   - *Prediction:* IQL gets real improvement only with branching.
   - *Falsified if* one-path IQL matches, meaning generalization already supplies the siblings, or if branching IQL does not beat RAFT or GRPO.
6. **Exogenous-transition test, the case TD should win.** A multi-turn tool or simulated-user task with charged environment steps and no resets, comparing logged offline value learning, GRPO with a learned reward model, and hybrid, under a fixed environment budget.
   - *Prediction:* value-based wins at low budgets.
   - *Falsified if* a reward model plus self-simulation wins or ties at every budget. In that case, the offline motive is mostly illusory.
7. **Transitive and divide-and-conquer value learning with achieved-goal subgoals.** Apply TRL-style updates ([BAIR post](https://bair.berkeley.edu/blog/2025/11/01/rl-without-td-learning/)) to Countdown or Lean subgoals, where V(s,g) composes through subgoals and depth is logarithmic.
   - *Falsified if* no gain over n-step or MC at equal data, or if the deterministic-dynamics and same-trajectory subgoal assumptions block generalization across prompts.
8. **Retention under off-policy updates.** Extend RL's Razor to TBRM, OREO-style and a Q-distillation arm, with a warmup sweep, measuring forward KL and held-out capabilities.
   - *Prediction:* forgetting tracks KL regardless of on- or off-policy.
   - *Falsified if* off-policy updates forget more at matched KL, which would mean on-policy sampling is protective beyond KL.
9. **Small critic sufficiency.** Compare linear probe, LoRA, 1B and policy-size critics on the same ranking metric at several T.
   - *Prediction:* no size benefit, per GenAC.
   - *Falsified if* a large critic gives significantly better within-prefix ranking. Then compute returns as a true barrier.
10. **Macro-action QAM (lowest priority).** QAM on sentence-embedding actions with a decoder, against step-level categorical methods.
    - *Falsified if* it does not beat step-level exp-tilting over sampled sentences. I expect this outcome given error amplification, and the experiment is valuable mainly if a reasonable latent decoder exists.

### Gaps
- Experiments 1, 2 and 4 are the cheapest and can run on small models, but small-model conclusions may not extrapolate to long-CoT frontier training.
