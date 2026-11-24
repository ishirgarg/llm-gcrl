# Deep reading notes, batch b22: hints, guidance on failure, and rewritten prompts

All 16 papers were read from the extracted full text: introduction, method, experiments, limitations and the main-text ablations in each case. Appendices were consulted selectively, where they held ablations, seeds or setup details, not line by line. None is UNREAD. Cards are in chronological order. Where I say "no training seeds are reported", I searched the full text for seed and independent-run language and found only evaluation-sampling repeats or nothing. Where a remark is my own arithmetic or inference rather than the authors' statement, it says so.

### TemplateRL: TemplateRL: Structured Template-Guided Reinforcement Learning for LLM Reasoning (2505.15692, May 2025, Tsinghua with NTU, Princeton and Shanghai AI Lab)
Weight: supporting

The complaint is that GRPO samples without structure, so weak models rarely hit a good trajectory and learn surface steps rather than strategies. An earlier version of the paper circulated as Thought-Augmented Policy Optimization, and it builds on the authors' MCTS in-context reasoning work. MCTS runs over 500 seed problems with a fixed set of five reasoning actions (ask a subquestion, verify, and so on). The best path per problem, scored by reward minus length, is stripped to its action sequence and stored with the average number of problem conditions. For each training question the two templates with the closest condition count are retrieved, and rollouts are generated segment by segment with each action prompt inserted. Rollouts from all templates go into an ordinary GRPO update (Dr.GRPO loss, no KL, binary verifier, 16 samples, 500 steps on 5k MATH problems).

The headline is 55.8 against GRPO's 43.8 averaged over five benchmarks on Qwen2.5-Math-7B. The famous +99% on AIME is 16.7 to 33.3, which is 5 versus 10 of 30 problems by my arithmetic. GRPO collapses on Llama-3.2-3B while TemplateRL stays above 0.25 reward, which is the more persuasive evidence. Significance is a Wilcoxon test across benchmarks, not across seeds, and no training seeds are reported. Library updates from successful rollouts only help with enough data: dynamic growth trails the fixed library at 1k and 2k training examples and wins only at 5k (51.9 against 49.6). Performance also depends on seed-set size (38.7 at 100 seeds, 51.4 at 1,000). No production use is reported.

### ExPO: ExPO: Unlocking Hard Reasoning with Self-Explanation-Guided Reinforcement Learning (2507.02834, July 2025, UT Austin; NeurIPS 2025)
Weight: supporting

ExPO asks what makes a good positive sample when the model almost never produces one. Its answer is two properties: the sample should be likely under the current policy, and it should make the correct answer more likely than the model's own attempts. A first-order argument says that a gradient step on a low-probability sample contributes little to the true objective, which explains why expert solutions disappoint. The practical recipe, close to STaR as the authors acknowledge, is to prompt the model with the question and the correct answer and let it write the reasoning. In DPO this explanation is the preferred response, regenerated periodically in the online variant because fixed explanations drift out of distribution. In GRPO it enters as an added log-likelihood term on a self-explanation generated once at the start.

The strongest evidence is by difficulty on MATH with Qwen2.5-3B: on level 5, pass@4 is 23% for ExP-GRPO, 12% for GRPO with an SFT term on expert solutions, 2% for GRPO, and 9% for the base model at pass@128. Most of the gain is on levels 4 and 5. No training seeds are reported. The theory rests on a simplified orthogonal-gradient softmax model. One table cuts against the caption: in online DPO on Llama-3.2-3B, the expert solution beats the self-explanation on MATH (53.6 against 50.2), although the caption says ExP-DPO consistently wins. The authors concede that if the model cannot explain the known answer, RL will not help. No production use is reported, though later work here (SORT) treats it as a standard baseline idea.

### AMPO: More Than One Teacher: Adaptive Multi-Guidance Policy Optimization for Diverse Exploration (2510.02227, October 2025, Tongji with PolyU, Shanghai AI Lab, NUS and UESTC)
Weight: minor

AMPO extends LUFFY's mixed-policy GRPO to several peer-sized teachers. When every rollout fails, up to two wrong rollouts are replaced by verified teacher traces, chosen by how probable the student finds the correct answer given the teacher's reasoning. With 8.5k examples it scores 40.4 against GRPO's 36.1, but below LUFFY (41.0, on 46k examples) and SFT+GRPO (42.7).

CORRECTION: the survey's +4.3% and +12.2% are points, and by my arithmetic about 96% of the out-of-distribution gain comes from one benchmark, GPQA, where GRPO scores 5.1 against AMPO's 40.4. Removing the failure trigger leaves accuracy unchanged (40.4) and mostly lengthens answers. No seeds are reported.

### RAVR: RAVR: Reference-Answer-Guided Variational Reasoning for Large Language Models (2510.25206, October 2025, Zhejiang University and Alibaba)
Weight: supporting

RAVR starts from the observation that explaining why an answer is right is easier than finding it: given the answer, Qwen3-1.7B produced valid reasoning on 28 of 50 hard questions it had failed eight times. A Bayes argument shows that conditioning on the answer reweights reasoning paths by how well they support that answer. The paper treats answer-conditioned reasoning as a variational posterior and derives an ELBO. GRPO maximizes a reward on the answer-conditioned monologue, namely how much it raises the length-normalized log-probability of the reference answer over question-only reasoning, clipped at zero. A reward-weighted KL then pulls the question-only policy toward that posterior. A role-play prompt keeps the monologue in think-aloud style, and an ordinary question-only objective runs jointly.

The clearest result is GPQA-Diamond after training on general data: 40.91 against 34.97 for GRPO and 35.35 for DAPO. RAVR at group size 8 matches or beats GRPO at 24, though RAVR also samples and trains a question-only branch, so group size is not its whole compute cost. Math gains are small and uneven (AMC23 62.03 against GRPO's 64.53 on the general training set). The ablation undercuts the variational story on math: removing the KL term gives slight gains, which the authors attribute to posterior and prior being similar there. Dropping the utility term makes it worse than GRPO. No training seeds are reported and no production use is claimed.

### LTE: Do Not Step Into the Same River Twice: Learning to Reason from Trial and Error (2510.26109, October 2025, Peking University and Tencent)
Weight: supporting

LTE targets exploration stagnation without any external solutions. When all rollouts for a problem fail, the wrong answers already sampled are put in the prompt as "possible incorrect answers" with an instruction not to mention them. If responses were truncated, the model is told to think concisely. A fresh group is sampled from this hinted prompt, and the correct ones replace random members of the failed group. Those rollouts are treated as off-policy, with the importance ratio's denominator computed under the hinted prompt and LUFFY's regularized weighting applied.

The most useful comparison is against GRPO with the same number of extra rollouts but no hint: LTE gains 7.29 and 10.04 points on Qwen3-8B, so it is the hint that matters, not the extra samples. Against plain GRPO the gains are 5.02 (pass@1) and 9.96 (pass@k). Ablating the wrong-answer hint costs 4.54 and 4.30 points. The number of unsolved training problems keeps falling, where GRPO stalls after about 150 steps. Against this: LTE without entropy loss is below DAPO and LUFFY on Qwen3-4B (39.62 against 44.45 and 43.08), and only the entropy-loss variant wins. It costs about 30% more training time, and at matched wall-clock it stays below DAPO. The authors could not reproduce good ReLIFT or EvoCoT results, so those baselines are weak. No training seeds are reported and no production use is claimed.

### ICPO: Think Outside the Policy: In-Context Steered Policy Optimization (2510.26519, October 2025, Peking University and Tencent)
Weight: minor

ICPO replaces LUFFY's stronger-teacher traces with the model's own rollouts given few-shot demonstrations from another dataset (MATH). One of eight rollouts is generated this way and enters the group only if correct, weighted as off-policy. On Qwen3 it gains 4.1 and 2.2 points over GRPO in distribution, but the 1.7B out-of-distribution average falls 1.9. Comparisons to LUFFY and Prefix-RFT use numbers from those papers.

CORRECTION: the annealed expert bonus belongs only to the variant ICPO†, and plain ICPO, without it, is better in distribution on both models. The five seeds mentioned concern demonstration sampling for the few-shot evaluation, not training.

### SCOPE: Recycling Failures: Salvaging Exploration in RLVR via Fine-Grained Off-Policy Guidance (2602.24110, February 2026, Beihang with PolyU, Leicester, NTU and Kuaishou)
Weight: supporting

SCOPE rests on the view that binary rewards throw away rollouts that were mostly right. Whole-trajectory replacement also brings text the model would never write. When at least two rollouts fail, a process reward model (Qwen2.5-Math-PRM-7B) marks where step confidence first drops below 0.5, and the failed rollout with the best verified share and a typical length is chosen. DeepSeek-R1 then writes a correct continuation from that prefix. In the loss, the student's prefix gets the usual clipped objective and the teacher's suffix a probability-weighted likelihood term, with rewards recomputed for the group.

On Qwen2.5-Math-7B it reaches 46.6 against 43.4 for LUFFY and 39.2 for on-policy RL, and the out-of-distribution average is 53.4. Its ablation row for whole-trajectory replacement is numerically identical to the LUFFY row (43.4 on every benchmark), so that comparison is really against LUFFY, and the two differ in more than where the correction starts. Using the PRM as a dense reward does worse than plain RL (37.7 against 39.2), which supports using it only to locate errors. A weaker refiner still gets 44.6. Diversity improves by 13.5%. The share of steps kept rises during training, which suggests less correction is needed. It needs both a PRM and a strong teacher during training, and no training seeds are reported or production use claimed.

### HAPO: Hindsight-Anchored Policy Optimization: Learning Through Hindsight with Thompson Sampling-Inspired Adaptive Gating (2603.11321, March 2026, Amazon)
Weight: supporting

HAPO is an add-on that asks when teacher traces should be present at all. Its premise is that persistently mixing in teacher traces builds an off-policy gradient that eventually destabilizes training. The worst rollout in a group is replaced by a verified teacher trace only if the group's Beta-Binomial posterior mean is below a threshold, and a sigmoid drives the threshold below the lowest attainable value at a chosen epoch, ending injection for good. Applied to LUFFY, SRFT and TRAPO, it raises average accuracy by 0.87 to 4.52 points on Qwen2.5-3B and 7B.

Gating is the active ingredient: ungated replacement lowers TRAPO from 24.87 to 23.80, and gating lifts it to 28.90. By the paper's own Proposition 1 the gate is equivalent to a count check, and with the default it is literally "all rollouts failed", so the Thompson-sampling framing adds nothing operational.

CORRECTION: annealing does not raise accuracy in the ablation (28.90 falls to 27.64), and the TRAPO-HAPO entry of the 3B main table has exactly the values of the no-annealing row. The case for annealing is a separate long-horizon figure, in which entropy explodes after about 100 steps without it. The authors state results are single runs, so differences of about a point are noise. No production use is reported.

### SORT: Selective Off-Policy Reference Tuning with Plan Guidance (2605.11505, May 2026, Hanoi University of Science and Technology with Oregon and others)
Weight: supporting

SORT leaves rollouts untouched. All-wrong prompts go to a buffer, and when it fills an auxiliary update trains on the verified reference solution. The model writes a plan from the reference and each reference token is scored twice, with and without the plan in context. The token's loss weight is the geometric mean of the two probabilities, which reduces to Dynamic Fine-Tuning's probability-weighted loss when the plan is ignored, so tokens the plan makes more predictable get more pressure. A bound ties the error to plan quality, but only under assumed smoothness.

The ablations are its best feature, all on Qwen2.5-7B. Uniform SFT on the buffered references gives 42.2 in distribution and 45.5 out of distribution, whereas the geometric weight gives 43.5 and 50.1, with both pure student and pure plan weights worse. Baselines were reproduced with matched batch size and steps. LUFFY and ReLIFT fall below base on Llama-3.2-3B.

CORRECTION: "largest gains on weak models" is true only against the untrained base. Against GRPO the in-distribution gains are 2.0, 2.4 and 1.0 on the three backbones, so the middle model gains most. The paper's text says 2.0 for Qwen3-4B where its table gives 1.0 (69.8 against 68.8), and 1.4 out of distribution where the table gives 0.4. No training seeds are reported and no production use is claimed.

### HDPO: Hint-Guided Diversified Policy Optimization for LLM Reasoning (2606.03021, June 2026, Soochow University and Ant Group)
Weight: minor

Here the hint is part of the model's own output: it lists up to five solution outlines, picks one, then reasons. A teacher-generated, verified SFT cold start teaches the format; RL then adds format, accuracy, sine-scheduled diversity, and reliability rewards. It beats GRPO by 7 to 8 points, but that compares an SFT-plus-RL pipeline with RL alone. Dropping cold start loses roughly 3 points. Using 0/1 reward alone instead of shaping loses about 2. No seeds are reported.

### SGPO: Beyond Trajectory Imitation: Strategy-Guided Policy Optimization for LLM Reasoning (2606.24064, June 2026, Sun Yat-sen, Meituan and Meta; COLM 2026)
Weight: supporting

SGPO's argument is that imitating a strong model's solution transfers what to answer rather than how to reason. DeepSeek-R1 solutions are compressed into strategy descriptions with no computation or answer. Each problem gets eight autonomous rollouts, trained by GRPO, and four rollouts with the strategy in the prompt. From the correct guided rollouts, the one most probable under the unguided policy is chosen, and at each token a forward KL pulls the unguided distribution toward the guided one, with the guided side detached and high-divergence tokens masked. The per-problem weight grows with how much the strategy raises the pass rate over autonomous rollouts, so it fades as the model catches up.

All baselines share the SFT warm-up and total sample budget, and on Qwen2.5-7B SGPO scores 52.1 against 49.9 for SFT+GRPO, 49.6 for HPT and 48.8 for LUFFY. Margins over the best baseline are 1.1 to 2.2 points across models, within what seed noise might produce, and no training seeds are reported. Removing the proximal constraints costs 6.8 points, more than removing distillation (2.2), so stability machinery carries much of the method. Gains are larger on stronger bases (9.9 against 6.7 over base), and the authors concede very weak models may not benefit. No production use is reported.

### HCGRec: Learning from Unreachable Rewards: Hint-Conditioned Reinforcement Learning for Generative Recommendation (2608.11980, August 2026, Shanghai Jiao Tong University and Meituan; CIKM 2026)
Weight: supporting

Items are four-token semantic IDs, so one wrong early token makes the exact-match reward unreachable and the GRPO group goes silent. Before RL, the SFT checkpoint is run with beam search at each prefix length from zero to three, and the shortest target prefix for which the beams contain the target is stored for that example. That hint is fixed for the whole run. Only suffix tokens receive GRPO credit, and the hinted prefix gets a small supervised loss (weight 0.005) on the original context. It cites HiLL and Scaf-GRPO as the reasoning precedents.

CORRECTION: the abstract's "over 70% to below 20%" is not an end-of-training comparison. Figure 2's end-of-training zero-variance ratios are about 0.55 and 0.63 unhinted against 0.12 and 0.17 hinted.

The recommendation metrics are far less dramatic. HCGRec trails plain GRPO on top-rank Instruments (NDCG@10 0.0945 against 0.0960), and an older non-RL model, TIGER, wins HR@50 on two datasets. The credit decomposition adds little over hinting alone, a result the authors themselves call mixed. Recomputing hints online is competitive only on some metrics. Starting from the same checkpoint with matched budgets is a strength; no training seeds are reported. Meituan co-authors notwithstanding, no deployment is reported.

### Weak-model prefixes: Boosting LLM Exploration via Weak-Model Guidance in RLVR (2608.27420, August 2026, Peking University)
Weight: supporting

Instead of a stronger teacher, this paper feeds the target model the opening of a solution from a smaller model of a different family. The motivation is that Qwen2.5-7B shows higher early-step entropy when continuing Gemma-2-2B's text than its own. Each truncated prefix ends where the target base model's step entropy falls most sharply. With probability 0.2 a prompt is trained as prefix completion, and the reward applies to the completed text with ordinary GRPO.

The surprise is that a judge model rates most prefixes as unhelpful or wrong, yet they help, while prefixes from the same family, of higher quality, help less (Qwen-1.5B reaches pass@128 of 67.22 against vanilla 67.76). The authors conclude guidance accuracy and perturbation value are separable. Gains are modest: Gemma prefixes give pass@1 39.01 against 38.29 and pass@128 70.71 against 67.76, and even so remain below the untrained base's 72.15. The evidence is fragile. Injection probability is non-monotone (0.5 gives 67.89, near vanilla), random truncation is only 0.5 below the entropy rule, and Llama-1B prefixes do little at pass@1. The authors call the improvement delicate with respect to hyperparameters. No training seeds are reported and no production use is claimed.

### Prior injection study: Hints, Critics, and Teachers: Prior Injection for Sparse-Reward RL in Vision–Language Math Reasoning (2608.21811, August 2026, Qiqian Fu, single author, UIUC)
Weight: supporting

This is the most useful comparative paper in the batch: eleven arms under one set of conditions. After three earlier rounds found UFT merely tied GRPO, the author built a truly sparse pool, 21,630 problems Qwen2-VL-2B solves at most one time in eight. Selecting with semantic scoring mattered, because the strict format scorer gave 3.5% against a true 43.4%. All-wrong groups open at 85 to 97%, and half a reference solution lifts accuracy from 7.2 to 34.4%. Hints, on-policy distillation, and critics all train 500 steps with identical budget, and a blind LLM judge scores outputs with McNemar tests.

Six arms whose prior actually reaches the policy separate cleanly from five that do not, at 30.6 to 32.9 versus 27.0 to 29.1 on the out-of-domain set. The hint-only arm matches both UFT arms, so the auxiliary likelihood term contributes nothing. Hints are worth about 10 points in this sparse pool, and the earlier tie is explained by reward that was never sparse enough. Replacing MSE with HL-Gauss in the critic is worth 14.4 points on the hard slice. Annealed global distillation works, failure-gated persistent distillation does not, and stacking hints with distillation adds nothing.

The evaluation finding is striking: a held-out slice, 69% four-option multiple choice near chance, ranks arms backwards relative to transfer (rho -0.74).

CORRECTION: the survey's "best-checkpoint selection can mislead" is not in the paper, which never uses the word checkpoint. The claim concerns a fixed held-out slice used as a generalization check.

There is a single training seed, with seed standard deviation put at 2.4 to 2.7 points from an earlier round, so within-group order means nothing. This failure-gated result sits in tension with AMPO and LTE, but the setting differs. The explanation of the inversion is offered as interpretation, untested. No production use.

### Prompt scaffolding (EPS): Not All Prompts Are Equal: Exploration-Guided Prompt Scaffolding for Multimodal Reinforcement Post-Training (2609.15051, September 2026, Alibaba Cloud with SJTU, Fudan and Xi'an Jiaotong)
Weight: supporting

EPS gives a per-prompt usefulness score from rollouts already collected: the softmax-weighted mean reward minus the plain mean, an approximation to the gap between a KL-regularized improved policy and the current one. Prompts scoring at or below zero leave the active pool, and a stronger model (Qwen-VL-Max), shown the prompt, the student's rollouts, the rewards and the reference answer, writes a scaffolded rewrite asynchronously. Removed originals are periodically rechecked for reactivation. By my reading, with a binary verifier a score of zero or less is simply a group with no reward variance, so the fancy score reduces to the all-right or all-wrong test.

Against GRPO on Qwen3-VL-2B trained on MMK12, the in-domain score goes from 51.40 to 56.40 and the out-of-domain average from 39.50 to 42.83, with smaller gains on 4B. A filtering study helps: training only on positive-score prompts reaches 46.00, four points above the unfiltered pool. Rewrites are answer-aware, and the authors say results should be read as teacher-assisted. The authors present the analyses as supporting rather than causal, and no comparison to other hint or curriculum methods appears, only GRPO and SFT. No training seeds are reported. No production use is claimed.

### Ladders of Thought: Ladders of Thought: A Self-Evolving Curriculum of Progressively Simplified Reasoning Traces (2609.25643, September 2026, University of Maryland and Capital One)
Weight: minor

An LLM rewrites each question by replacing premises with the conclusion they entail, giving a ladder of easier versions labelled by remaining steps. A Matiisen-style bandit chooses buckets by validation-accuracy gain. Self-evolving scheduling beats staged and flat sampling, but only in figures.

CORRECTION: this is supervised distillation with cross-entropy on teacher rationales, not RL post-training. The survey's +16pp and +25pp are the best per-model pass@5 cells; MuSiQue falls 19.6 on one model.

The OPT-1.3B headline row matches the all-depth setting, which is worse than depth three (42.55 against 46.09). The appendix reports standard errors across evaluation runs and no training seeds.

## How these papers relate

TemplateRL (May 2025) and ExPO (July 2025) start from the same observation, that on-policy sampling cannot teach what it cannot reach, but they answer differently: one supplies abstract structure, and the other makes the model explain a known answer so that the positive sample stays in distribution. That in-distribution idea runs through everything after. In October 2025, AMPO, RAVR, LTE and ICPO all responded to LUFFY's use of stronger-teacher traces, asking whether the guidance could come from peers, from the reference answer, from the model's own wrong answers, or from few-shot demonstrations.

The 2026 papers narrow the question to which part of the guidance matters and when. SCOPE keeps the model's valid prefix and repairs only the suffix. SORT keeps rollouts intact and weights reference tokens selectively. SGPO transfers strategy text through a KL on token distributions. HAPO withdraws the teacher on a schedule. HCGRec carries the reachability idea to recommendation, and EPS turns it into a per-prompt score.

Two papers from August 2026 unsettle the story. The prior injection study suggests that hint benefit depends on how sparse the reward really is, and that auxiliary loss terms may do nothing. The weak-model study suggests that a prefix need not even be correct to help, which points to perturbation as well as information. Together they imply that some gains credited to better guidance may be exploration in disguise.

Still unsettled: whether failure-gated injection helps (AMPO and HAPO say yes, while the prior injection study finds never-decayed, failure-gated distillation does nothing, which fits HAPO's argument that guidance must retract), and how much of any of this exceeds seed noise. Only a few of these papers measure that noise at all. Most margins over the strongest baseline are one to three points on single runs.
