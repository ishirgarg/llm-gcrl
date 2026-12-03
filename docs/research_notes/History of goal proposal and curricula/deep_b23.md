# Deep reading notes, batch b23: self-distillation, privileged hints, few-shot guidance and effort control

All sixteen papers were read from the extracted text. The body, method, experiments and limitations were read in each case. Prompt listings and some long appendix tables were skimmed. Unless a card says otherwise, the paper reports no production or open-model recipe use.

### OPSD: Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models (2601.18734, January 2026, UCLA, HKU and Meta)
Weight: core

The problem is that GRPO gives one sparse bit per rollout and no signal at all when every sample in a group is right or every sample is wrong, while on-policy distillation gives dense token feedback but needs a separate stronger teacher. The authors build on GKD and the Thinking Machines on-policy distillation recipe, and name context distillation as the closest ancestor. Their step is to make the teacher the same model with extra context. The student samples one rollout from the question alone, capped at 1,024 tokens. A frozen copy of the initial checkpoint, whose prompt also contains the reference solution and an instruction to solve the problem in its own words, re-scores the same prefixes in one forward pass without generating anything. Loss is full-vocabulary forward KL per token, with pointwise clipping because stylistic tokens otherwise dominate the signal. Only the student's logits receive gradients. Correctness is never checked during training.

The strongest evidence is against GRPO on AIME and HMMT at Qwen3 1.7B, 4B and 8B: +5.7 points at 1.7B, but only +0.9 at 4B and +0.8 at 8B. Compute is deliberately unequal, since OPSD uses 1 rollout of 1,024 tokens for 100 steps and GRPO uses 8 rollouts of 16k for 500 steps. Both sides report best checkpoints scored on the test benchmarks, and no training seeds are reported. SFT on the same data degrades every scale.

Two setup choices later became contested. The student runs with thinking off and the teacher with thinking on, chosen because it maximised KL on math tokens, and the teacher is pinned to the initial checkpoint. The authors concede the result stops at 8B and that a problem beyond the model's comprehension gives the teacher nothing to teach, and they explicitly suggest curricula that keep problems at the frontier. No production use is reported in the paper itself, but Rethinking OPSD attributes the related hinted-teacher idea to Cursor's Composer 2.5 stack.

### Rethinking OPSD: Rethinking On-Policy Self-Distillation for Thinking Models (2607.05184, July 2026, Princeton Language and Intelligence)
Weight: core

This is the main negative result of the family. Self-distillation had mostly been tested on instruction-tuned models, short budgets or thinking-off rollouts, so the authors ask what happens when the supervised trajectory is the long deliberation trace itself. They use the OPSD recipe with JSD, one epoch, 4,096-token training rollouts, and evaluation at up to 38,912 tokens over 16 samples. With full OpenThoughts solutions in the teacher prompt, all five thinking models lose avg@16, from 0.8 points on OLMo-7B-Think to 6.4 on Qwen3-1.7B, the latter being the 17% relative drop. Paired problem-level bootstrap intervals exclude zero for four of the five, but they capture evaluation-problem uncertainty only, and training is a single seed.

The controls are what make it valuable. Disabling thinking during training preserves the base score (0.591 to 0.590). Vanilla on-policy distillation from a larger, unprivileged teacher moves Qwen3-1.7B up from 0.372 to 0.392, while adding a gold demonstration to the same teacher gives 0.350. That difference between privileged and vanilla OPD is significant, but vanilla OPD's own gain over base has an interval touching zero. Damage scales with context density, since answer-only teaching hurts less than full demonstrations. Harm appears at long budgets only: at 4k to 8k tokens OPSD often helps, because it compresses reasoning. The teacher itself, given the demonstration, stays accurate, so the student inherits shortness without inheriting the benefit.

Mechanistically, privileged context cuts the median fork rate in thinking rollouts from about 0.083 to 0.035, leaves instruct rollouts flat, flips the per-token advantage on "wait" and "but" from positive to strongly negative, and trained students emit fewer verification, backtracking and hedging markers even per thousand tokens. The authors state plainly that the mechanism is not shown to be causal and that they offer no fix. They also report that the OPSD method has since been updated to disable feedback on deliberation tokens, which I could not confirm from the v3 text I read.

### AntiSD: Anti-Self-Distillation for Reasoning RL via Pointwise Mutual Information (2605.11609, May 2026, Xiaohongshu and CASIA)
Weight: supporting

Prompted by inconsistent self-distillation gains on hard math, the authors show that with shared weights the per-token log ratio of teacher to student is exactly the conditional pointwise mutual information between the next token and the privileged context. The signal rewards tokens the solution already implies and penalises "Wait" and "Maybe". The fix is to flip the sign: add to the GRPO advantage a token bonus from ascent on Jensen-Shannon divergence, which caps the bonus on the over-sampled deliberation side. An entropy gate, calibrated from five warmup steps, turns the term off when teacher entropy collapses.

Across five models from 4B to 30B, it gains 2.1 to 11.5 points over GRPO at equal steps and rollouts, and reaches GRPO's level 2 to 10 times sooner. Continuing from a saturated GRPO checkpoint recovers almost the same peak. No training seeds are reported and all numbers are best checkpoints selected on the test sets. Removing the teacher collapses every model, and removing the gate collapses Qwen but not Olmo.

CORRECTION: the abstract-level "up to +11.5" is over GRPO on one model, and the margin on the strongest baseline is +2.1. Caution on the comparator: the default self-distillation arm is a reverse-KL signal added to the GRPO advantage with 32k rollouts, not the clipped forward-KL OPSD recipe, so "SD underperforms GRPO" does not directly test OPSD. In the Qwen3-8B sensitivity table, the "rev. KL ascent" row is digit-identical to the descent "+SD" row of the main table, which looks like a reporting error.

### OP²SD: Privileged Solutions or Context-Induced Teacher Behavior? Dissecting On-Policy Self-Distillation (2608.09228, August 2026, MBZUAI, Nagoya and RIKEN)
Weight: supporting

The paper asks whether OPSD's gain requires knowing the answer. It keeps rollout, frozen teacher and clipped forward-KL unchanged but gives the teacher a worked solution to a different problem, labelled as unrelated. On 1.7B the result ties OPSD. On non-thinking 4B and 8B it beats OPSD, by roughly 10 points at 8B, on Avg@12.

The control series is the contribution. A single repeated algebra example matches or exceeds varied examples, a locally corrupted solution with a wrong answer does no worse, and a verbose correct solution does worse, while a trivial 1+1 example and physics solutions fall below base. A vital confound is exposed: at 1.7B the inherited non-thinking student and thinking teacher already gain with no context at all, so much of OPSD's largest headline gain may be mode transfer. With modes matched at 4B, problem-only teaching collapses accuracy to around 1%, and answer-only falls below base.

Each condition is one training run, and the four seeds measure decoding only. The authors also flag that the original implementation right-pads prompts differently for student and teacher; left-padded replay leaves OP²SD ahead but shrinks OPSD, which falls below base on AIME 2025 at 4B. Gains concentrate on problems the base already solves sometimes; at 1.7B, the 22 base-zero problems gain 0.14 correct out of 48 each.

CORRECTION: the earlier survey's "competitive with OPSD" understates the result, which leads OPSD in eight of nine model-benchmark cells.

### Self-teacher context: What Should a Self-Teacher See? Privileged Context Design for On-Policy Self-Distillation (2609.25623, September 2026, Fudan and Shanghai AI Laboratory)
Weight: supporting

Fixing student, frozen teacher and loss, the study compares five teacher-only contexts built from the same solutions: the full solution, a named strategy, a method-independent framing, a problem category, and the final answer alone. An offline model writes the abstractions under contracts forbidding the answer, at 18 to 39 tokens against 657. On AIME and HMMT the best abstraction exceeds the full solution by 1.39 points at 4B and 1.57 at 8B in the primary run, and answer-only is within 0.2 there, but 1.76 behind at 1.7B. The full solution induces the largest initial KL at every scale, yet does not win at 4B or 8B, so disagreement does not rank usefulness.

Three training seeds exist only for full solution, framing and category. There the gains are smaller than the headline, for example +0.25 ± 0.65 for framing at 8B peak, and at 1.7B they vanish. Mixed and routed assignments do not beat the best fixed level on peak score. The winner varies by task and compiler. The authors admit the packages differ in length, answer access and wording, so abstraction is not isolated. The thinking-mode asymmetry that OP²SD implicates is retained, and the main text has no trained no-hint arm.

The survey's figures are correct but are single-run peaks.

### HHD: Hindsight Hint Distillation: Scaffolded Reasoning for SWE Agents from CoT-free Answers (2605.11556, May 2026, Tsinghua with Moonshot AI)
Weight: supporting

Most code data has final patches but no reasoning. HHD uses that. The agent attempts tasks, failed trajectories are compressed to action sequences, and an external model (DeepSeek-V3) with the gold patch writes a two-to-three-sentence hint. The agent re-runs with the hint attached once at the start, successes are pooled with unaided successes, and the model is fine-tuned over three rounds. Despite the name, this is rejection-sampling SFT on hint-scaffolded trajectories rather than token-level distillation, and the text I read does not state whether the hint stays in the training prompt.

On SWE-bench Verified, starting from a Kimi-K2-bootstrapped Qwen2.5-72B at 43.0, HHD reaches 51.2 pass@1 against 44.0 for naive RFT and 45.8 for the best baseline, with the same SFT settings and hint expert. The GLM-Air margin is smaller (42.0 against 38.0 for RFT and 40.0 for the best baseline). The key ablation holds the same hint and injects it mid-trajectory instead, giving 47.2, which the authors attribute to loss of autoregressive consistency. Seeds are not reported, and the best of three checkpoints is chosen.

CORRECTION: "outperforms all baselines" on Multilingual is a tie at Qwen pass@1 with SE-agent-Reflect (both 21.0), and Agent-RLVR-Plan ties at Verified pass@5. The survey's "+8%" is measured against the base model, not the RFT baseline, which is +7.2.

### SWE-Ladder: Learning to Localize, Reproduce, and Patch via Progressive Privileged Self-Distillation (2610.33667, October 2026, Zhejiang University)
Weight: supporting

Full-patch teachers conflate three skills, and the authors measure that a full-patch teacher lowers post-edit verification. SWE-Ladder keeps the agent end to end, labels each step from its tool call as localization, reproduction or patching, and gives a frozen self-teacher only that stage's evidence: changed files and old lines, failing tests, or the diff. OPSD applies only to tokens of the active stage, added to GRPO on all tokens with weight 0.15, across phases of 30, 20 and 20 iterations.

From Qwen3-4B-Instruct under R2E-Gym, pass@1 rises from 9.6 to 16.4, against 10.4 for GRPO and 12.4 for full-patch OPSD, with 70 iterations for all. On OpenHands it goes from 13.0 to 17.6 while all baselines stay at or below base. What matters for the curriculum story is order: reversed gives 11.4, reproduction-first 12.6, all at once 12.4, and each dropped stage costs 2.4 to 5.2 points. This is a curriculum over evidence, not over problems. Each curve is one checkpoint lineage without seed repeats, which the authors acknowledge, and with 500 issues a difference of two or three points is close to binomial noise. The reproduction phase temporarily lowers reproduction and verification, recovered only after the patch phase.

### FEST: Boosting Reinforcement Learning with Verifiable Rewards via Randomly Selected Few-Shot Guidance (2605.15012, May 2026, University of Illinois Urbana-Champaign)
Weight: supporting

SFT-plus-RL hybrids consume thousands of demonstrations, so FEST asks how few suffice. GRPO runs on the answer-only pool, and on 128 random demonstrations a semi-online DPO loss treats the expert trace as preferred and the student's own rollout as rejected. The authors show this loss decomposes into weighted SFT plus REINFORCE with a negative reward, and the FEST-GRPO variant swaps that REINFORCE term for token-level GRPO to fix a 100- to 1,000-fold gradient mismatch.

CORRECTION: the "decaying weight" in the survey's table is not a schedule. It is the sigmoid factor inside DPO, which shrinks as the demonstration's implicit reward overtakes the rollout's, modulated by β set per case (group all wrong, rollout wrong in a mixed group, rollout right).

On Qwen2.5-Math-1.5B over 600 steps, FEST-GRPO scores 42.38 Avg@8 against 39.79 for GRPO at equal RL budget, and the ablation is revealing: few-shot SFT with the same decay alone gives 39.91, and RL on the gold set with the decay collapses to 28.83, so the on-policy negative term is load-bearing. Reported spreads are across evaluation rollouts, not training seeds, though three random 128-shot draws agree. The authors also find that pure GRPO at a tuned learning rate matches ReLIFT with full data, an awkward finding for the hybrid literature. The "matches full-data methods" claim holds at 512 shots against HPT, and is shown only on a 1.5B model.

### MInTRL: Off-policy Intervention can boost On-policy RL (2609.12419, September 2026, Amazon Web Services and Boston University)
Weight: supporting

MInTRL asks how much off-policy information RL can absorb. The student writes chunks of 512 tokens in math and 128 in code, a judge marks the earliest wrong step, the suffix is discarded, a corrector appends at most 64 tokens, and the student resumes, for at most four reviews. Learning ignores whether the correction is true: rule-based reward is regressed against the log-likelihood ratio, which removes importance weighting, with the baseline taken only from eight pure on-policy rollouts. Intervention tokens get a constant anchor κ rather than a student log-probability, and interventions stop after 200 of 500 steps.

The clearest finding is an inverted U: gains peak at about 2 to 4% of tokens authored by the intervener, and at 40% performance falls below no intervention. Over the strongest baseline, MInTRL-Const gains 9.44 points at 1.7B math, but only 0.38 at 4B math and 0.83 at 4B code. Seeds are not reported, and results are the best checkpoint against the test sets, although final-checkpoint results in the appendix largely agree. With a self-judge given a private plan, the ranking of the two anchor variants flips. A much stronger DeepSeek judge does not help consistently. The "MENTOR" baseline here is Jiang et al.'s selective expert guidance, a different paper from the MENTOR card below.

### ThinkDial: An Open Recipe for Controlling Reasoning Effort in Large Language Models (2508.18773, August 2025, ByteDance Seed with Fudan, SJTU and Tsinghua AIR)
Weight: supporting

ThinkDial reproduces gpt-oss-style Low, Medium and High effort modes in the open on Qwen2.5-32B-Instruct. Long traces are truncated to 50% and 25%, a connective is added, the answer regenerated, and only coherent correct samples kept, then 6K such examples are mixed with 12K originals in SFT. RL then runs 95 steps of DAPO to reach peak accuracy, followed by 40 steps where a group-normalised length reward is scaled by 0, 0.5 or 1 according to mode.

Its most reusable discovery is "reasoning length hacking": the length reward shifts reasoning past the think tag, and total tokens rise, which a keyword-based leak penalty of ±0.5 fixes. Ablations support ordering: no budget SFT makes modes interfere and collapses High mode, skipping warm-up hurts High and Medium, and twice the budget SFT data lowers the ceiling. Evidence is a composite score rewarding compression, with accuracy shown only in plots, and no seeds are reported. The survey's "−50% tokens at under 10% loss" is the authors' stated target, confirmed only from figures.

### HDPO: Hybrid Distillation Policy Optimization via Privileged Self-Distillation (2603.23871, March 2026, NVIDIA)
Weight: minor

On prompts where all 16 rollouts fail, HDPO samples from the model given the ground truth, keeps correct samples, and adds JSD toward that teacher, so unlike OPSD it distills along teacher-generated paths. At Qwen2.5-Math-1.5B, there is no pass@1 gain. The weight trades pass@1 for pass@8.

CORRECTION: the table gives pass@4 gains of +0.63 to +1.12 and pass@8 from −0.10 to +1.70, wider than the abstract's ranges used by the survey. A replicate on different GPUs shows the small-weight effects are near the noise floor, as the author says.

### PAINT: Partial-Solution Adaptive Interpolated Training for Self-Distilled Reasoners (2604.26573, April 2026, Tsinghua and Beihang)
Weight: minor

PAINT hides the solution's suffix, 30 to 40% depending on rollout overlap with reference anchors, and nudges teacher logits toward the student on the 3% of positions with highest entropy ratio. It gains 0.8 to 2.1 points over OPSD. Base, SFT, GRPO and OPSD rows match the OPSD paper digit for digit, so they appear reused rather than rerun. No seeds; ablations cover AIME 2024 at 1.7B only.

### PS-OPSD: Is More Privileged Information Better? From Solution Traces to Problem-Solving Structure in Self-Distilled Reasoning (2608.01589, August 2026, Nankai and Huawei)
Weight: minor

An offline model rewrites each solution as initial state, goals, constraints and a transition path, and the teacher sees that instead. Over three seeds it exceeds the best baseline by 1.5 to 2.0 points using per-benchmark oracle checkpoints. Mismatched or path-scrambled guidance loses about 2 points, which sits awkwardly with OP²SD's finding that mismatched solutions still work. Explicit appeals to unseen references fall from 3.0% to 0.5%.

### Fin-SD: How Much Does the Hint Matter? Scope Conditions for Hindsight Self-Distillation in Financial Reasoning (2610.36082, October 2026, UC Berkeley and CTGT)
Weight: minor

GPT-OSS-20B locates its own first wrong clause, the trajectory is cut there, and a hinted frozen copy is distilled over 100 tokens by reverse KL. Over five seeds, a fixed string "Your mistake is conceptual" (+3.36) matches a real critique (+3.03), and a 6× larger hint writer adds nothing, suggesting location matters more than content. Intervals overlap and the training set is about 25 problems per epoch.

### BARD: Budget-Aware Reasoning Distillation (2511.01470, November 2025, Alibaba Taobao and Tmall)
Weight: minor

An 8B student learns from teacher traces compressed to randomly sampled token budgets, then RL with reward accuracy times budget fidelity. The useful finding is that an additive reward produces trivial wrong answers that satisfy the budget, while the product does not; RL without budget SFT ignores budgets. Fidelity counts only overruns. Accuracy appears in plots, without seeds.

### MENTOR: Learning from Failure with On-Policy Pedagogical Intervention (2610.13594, October 2026, Xi'an Jiaotong University-affiliated authors)
Weight: minor

When all four samples fail, a four-agent Qwen3-32B pipeline diagnoses the error, writes a hint with access to the answer, and validates it, and the hinted question replaces the original under unchanged GRPO. It beats eight baselines by a few points, at 12% more GPU-hours than GRPO, with no seeds. CORRECTION: the 78.3% is relative to the untrained base; GRPO alone already adds 47%, and the margin over GRPO is 5.9 points.

## How these papers relate

The effort-control pair came first. ThinkDial and BARD in late 2025 established that compressed-trace SFT must precede length-rewarded RL, and that the reward's form invites hacking. Self-distillation began with OPSD in January 2026, which showed that a model's own solution-conditioned distribution could replace a stronger teacher. HDPO and later MENTOR and Fin-SD restricted such help to failure cases, and HHD carried hindsight hints into repository repair as filtered SFT. FEST and MInTRL approached the same question from demonstrations and interventions, and both found that small doses work and that the on-policy component is what makes them usable.

The diagnostic turn followed. AntiSD identified the signal as conditional mutual information and reversed its sign, Rethinking OPSD showed privileged teachers suppress forking in long thinking traces, and OP²SD showed that an unrelated worked solution works as well as the true one, while exposing a mode asymmetry and a padding artifact in the original setup. PS-OPSD, PAINT and the self-teacher study then treated context as a design variable, and SWE-Ladder sequenced evidence by stage.

Collectively, the group learned that more privileged information is not automatically better, that gains are concentrated on problems already partly solvable, and that dense signals may buy compression rather than capability at long budgets. Still unsettled is what the teacher signal actually transmits. AntiSD says ascend, while OPSD and its descendants descend, and they differ in divergence, weight, rollout length and thinking mode. Nearly all these comparisons rest on one training seed and test-selected checkpoints, with gains of a few points, so the fine rankings among context designs should not be trusted yet.
