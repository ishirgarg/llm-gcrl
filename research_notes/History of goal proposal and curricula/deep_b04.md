# Deep read, batch b04: rollout allocation inside group-based RLVR

All sixteen papers were read from their extracted full text, including main text and the appendices holding ablations. None is UNREAD. "Seeds not stated" means the word seed, or any equivalent count of training runs, does not appear in the paper.

### CurES: From Gradient Analysis to Efficient Curriculum Learning for Reasoning LLMs (2510.01037, Oct 2025, CAS Institute of Automation, Baidu, UCL, Renmin; ICLR 2026)
Weight: supporting

CurES responds to coarse hand-staged curricula and to filtering that still pays for discarded rollouts. It builds explicitly on SPEED-RL (prompt selection) and GVM (rollout allocation), arguing each covers half the problem. A trust-region expansion bounds one prompt's possible improvement by sqrt(2δ p(1-p)), giving a softmax over sqrt(p(1-p)) as the prompt-sampling distribution. Trace-variance minimization separately sets rollouts per prompt, bell-shaped around p=0.5, unlike GVM's monotone decrease. Difficulty is a Beta posterior mean seeded by 4 pilot rollouts per prompt and reset each iteration over 15 data subsets.

The headline is +3.30 and +4.82 over GRPO and +2.12 over the best prior method, at equal steps and per-step budget; the pilot rollouts sit outside that budget. On 1.5B, removing rollout allocation gives 43.71 and removing prompt sampling 44.08, against 44.94 for both and 41.64 for GRPO, so the levers overlap heavily. The 5.5× is step-to-peak on MATH500 only. Seeds not stated. XRPO later reports CurES behind it on Qwen3-1.7B (31.98 vs 35.13). No production use reported.

### Reinforce-Ada: An Adaptive Sampling Framework under Non-linear RL Objectives (2510.04996, Oct 2025, UIUC, Microsoft Research, Amsterdam)
Weight: core

This paper changes the question. Earlier allocators treated "which prompts deserve rollouts" as a heuristic; Reinforce-Ada says the answer follows from the objective. Its target is the zero-gradient group, which DAPO discards so that hard prompts are never learned. On Open-R1 a base model at 26.5% pass@1 reaches 81.3% pass@256, and all-correct groups fall from 35.3% at n=4 to 10.2% at n=256, so most collapse is undersampling. The authors credit GVM's observation of a 1/p weight in EM-style RAFT.

The framework optimizes E[f(p)]. A concave f gives a prompt weight f'(p), which can multiply the gradient, be absorbed into the sampling rate, or be split. Appendix B holds the most useful result in this batch: under a log objective the variance-optimal allocation is sqrt((1-p)/p), favouring hard prompts, while under the linear objective the same derivation favours p near 0.5. Est allocates by 1/sqrt(p-hat) from an EMA Beta counter or value network, with a residual gradient weight. Seq samples in rounds until K correct (Pos) or K correct and K incorrect (Balance) appear, up to 32, computes the group mean on the whole pool, then downsamples to a balanced 4 for the update.

The most honest comparison is Seq-Balance at 47.6 against GRPO-n16 at 47.3 on 1.5B, at inference cost near n=8 to 10 and update cost n=4. Against GRPO-n4 the gain is +2.3 (1.5B) and +1.3 (7B), rising on a hard subset. Using the full 1/p as sampling rate made batch reward decline, an over-allocation warning. Step time rises 2.2 to 2.8× on 1.5B. Training data is prefiltered to prompts with some base-model success. Seeds not stated. No production recipe, though the authors ship a Tinker version.

CORRECTION: "up to 2× while maintaining the same total inference budget" is not what the tables compare. No table quantifies 2×, budgets differ, and the authors concede "coarse-grained comparisons". The prose ranking of Ada-Est first conflicts with Table 2.

### XRPO: Pushing the Limits of GRPO with Targeted Exploration and Exploitation (2510.06672, Oct 2025, UIUC, CMU; ICML 2026)
Weight: supporting

XRPO bundles three additions to GRPO. Rollouts are allocated in phases: 4 base rollouts each, then a priority combining the expected shrinkage of a Student-t confidence interval on the mean reward with a UCB-style bonus. The distinctive part targets prompts stuck at zero reward: their remaining rollouts are generated from a prompt carrying up to 2 verified solutions to similar training problems, retrieved by embedding from a corpus of the model's own successes. Those rollouts join the group for the original prompt, with no off-policy correction discussed. Evaluation uses plain prompts. Third, correct rollouts that are unlikely under the model get a capped advantage bonus. The authors position this against DAPO, GRESO, and TreePO, and call it the first use of in-context learning in RLVR training.

Component ablations on Qwen3-1.7B give 37.81 for the full method, 36.87 without seeding, 34.35 without sharpening, 35.10 without planning, and 33.28 for DAPO. Retrieval quality matters but random exemplars still help slightly. Overhead is 4.7%. Code gains over GSPO are nil (Codeforces 13.80 vs 13.72), and Llama-3.2 BRUMO falls. Seeds not stated. No production use reported.

CORRECTION: "up to +4% pass@1" is against DAPO. Against GSPO, the strongest baseline, the paper's own text gives +1.4. The 2.7× is steps on training curves against GRPO on one small model.

### PREPO: Efficient Reinforcement Learning for Large Language Models with Intrinsic Exploration (2511.00794, Nov 2025, NUS, Ant Group; NeurIPS 2025 workshop)
Weight: minor

PREPO sorts a 1,280-prompt candidate batch by prompt perplexity under the current model and slides a 20% window from low to high across training, then weights rollouts by their entropy relative to the batch. This is free of generation, but the correlation with pass rate is weak (Spearman -0.17 to -0.23), and high-perplexity prompts contain more non-English text, so the signal partly reflects language rather than difficulty. It reports matching random 20% selection with up to 3× fewer rollouts, yet never defines how rollouts are counted given a fixed selection ratio. In the ablation, the Qwen2.5-7B PPL-schedule row is identical to the Random row of the main table. Seeds not stated. No production use reported.

### ERPO: Explore Data Left Behind in Reinforcement Learning for Reasoning Language Models (2511.04800, Nov 2025, Maryland, ByteDance, Duke, Penn State)
Weight: minor

ERPO attends to the opposite end from most allocators: prompts that have become all-correct, which reach 74.8% in a trained 32B model. A per-prompt counter raises sampling temperature by a fixed step each time a prompt comes back all-correct, up to a cap, so errors reappear and advantages are non-zero. Temperature 1.2 cuts all-correct prompts from 21.3% to 5.5% on 7B but raises all-incorrect from 25.1% to 33.2%, and the paper does not discuss treating these as on-policy samples. A simpler variant adds a pseudo-negative reward. Seeds not stated. No production use reported.

CORRECTION: the numbers exist but are small, and "strong baselines" means DAPO alone, plus one comparison with a figure copied from another paper. Mean accuracy goes 30.7 to 31.9 (3B) and 41.8 to 42.8 (7B). On 3B the simpler pseudo-negative variant beats ERPO on mean accuracy (32.1).

### VIP: Adaptive Rollout Allocation for Online Reinforcement Learning with Verifiable Rewards (2602.01601, Feb 2026, CUHK, Huawei; ICLR 2026)
Weight: minor

VIP derives per-prompt gradient variance for Dr. GRPO and RLOO, proportional to p(1-p), with n dependence (n-1)/n² or 1/(n-1). It predicts p before any rollout with a Gaussian process over fixed MiniLM prompt embeddings, then solves the convex allocation by bisection with greedy integer rounding under per-prompt bounds. Budgets are equal at 8 or 16 rollouts per prompt, and overhead is about 1%. The ablation on RLOO credits the allocator more than the GP. Evaluation is AIME only for math, plus a retrieval task. Seeds not stated. No production use reported.

CORRECTION: "beats uniform and heuristics" is uneven. RLOO, the weaker base, gains most. Against Dr. GRPO, several cells fall (1.5B AIME25 Mean@32 7.62 to 6.14), and 7B RLOO AIME25 Pass@32 drops 45 to 34.

### CoBA-RL: Capability-Oriented Budget Allocation for Reinforcement Learning in LLMs (2602.03048, Feb 2026, Zhejiang, Meituan, Nanjing, NUS, SJTU)
Weight: minor

CoBA makes the target difficulty a function of global capability: a Beta density over pass rate whose mean tracks the batch failure rate, multiplied by a saturating budget term and solved exactly by heap greedy because marginal gains diminish. The notable finding is direction: exploit easy prompts first, then explore (46.78), beats the reverse schedule (44.50), with fixed-shape and linear-decay schedules between. The gain over GRPO is 3.8 to 4.7 points and over Knapsack-RL 1.1 to 3.2, at equal budget. Knapsack-RL was re-implemented by the authors. How per-prompt p is obtained is left implicit (allocation is keyed by prompt index before generation). Seeds not stated. No production use reported.

### CBS: Contextual Rollout Bandits for Reinforcement Learning with Verifiable Rewards (2602.08499, Feb 2026, Beihang, Meituan, Huawei; ICML 2026)
Weight: minor

CBS treats each rollout as a bandit arm described by 10 cheap features (reward, advantage, group statistics, length, truncation, entropy, clip ratio, usage count, age). An MLP predicts utility, and its label is the EMA-normalized change in mean training reward between consecutive steps, scaled by each rollout's advantage, with an entropy penalty. It selects the top 30% (CBS*, cutting update time 50%) or reuses from a FIFO buffer of past rollouts (CBS). Regret bounds cover a simplified single-sample setting, and the implementation pools selection globally rather than per group. Without the entropy penalty training degrades; a buffer of 5120 falls below GRPO. Checkpoints are selected on the evaluation sets. Seeds not stated. No production use reported.

CORRECTION: "consistent gains" overstates Table 2, which has negative rows (GSPO 4B -0.4%, DAPO 8B with CBS* -1.7%), and the largest gains are on a weak 1.7B DAPO baseline.

### AERO: Train Less, Learn More: Adaptive Efficient Rollout Optimization for Group-Based Reinforcement Learning (2602.14338, Feb 2026, UCLA, AWS)
Weight: minor

AERO probes each prompt with 8 of 16 rollouts, then rescues all-fail prompts two rollouts at a time with early exit, replaces empirical mean with a Beta(1,1) posterior so all-fail and all-correct groups retain non-zero advantages, and for low-success prompts keeps all correct rollouts with an equal number of incorrect ones. A bound on gradient norm motivates that 1:1 ratio. The savings are entirely on the update side: rollout FLOPs match GRPO, and training uses about 4.6 rollouts per prompt. Accuracy gains over full GRPO are not significant on 1.5B (p=0.28) and borderline on 7B (p=0.05), with the test undefined. The telling control is uniform N/2 at equal FLOPs, which scores 0.321 against 0.345. Seeds not stated. No production use reported.

### DynaMO: How to Allocate, How to Learn? Dynamic Rollout Allocation and Advantage Modulation for Policy Optimization (2602.19208, Feb 2026, Meituan, Tsinghua, Fudan, Peking)
Weight: minor

DynaMO allocates rollouts in proportion to an unbiased Bernoulli variance computed from per-prompt historical counts, with water-level bounds. It also boosts advantages on low-entropy correct tokens and damps tokens with large estimated entropy change. Three training seeds, a rarity here. Baselines are all entropy interventions, with no competing allocator. On 7B the full method scores 41.6, GRPO 37.2, and allocation alone 38.4, so allocation supplies about a quarter of the gain. No production use reported.

CORRECTION: the earlier row files this as a rollout method only; most of its measured gain comes from token-level advantage modulation.

### ARRoL: Prune as You Generate: Online Rollout Pruning for Faster and Better RLVR (2603.24840, Mar 2026, UIUC, Amazon)
Weight: minor

ARRoL trains a small head online, on detached hidden states, to predict rollout correctness at token 512. It maps the score through a binned posterior and randomly keeps about half the rollouts, favouring a 50% positive rate in the group, freeing vLLM capacity immediately. It reports +2.30 to +2.99 at 1.6 to 1.7×, with generation itself sped only 1.46×. The same head improves test-time voting. Survivors are not reweighted, the bias PAIR later targets. Random pruning at equal keep rate is the key control, and ARRoL beats it, though that table's column headers appear mislabelled. Seeds not stated. DUET's re-implementation on MATH found only about 8% of rollouts reach token 512, saving 2 to 3% of tokens, with three-seed accuracy near GRPO, so benefits depend on long responses. No production use reported.

### HORA: Where to Spend Rollouts: Hit-Utility Optimal Rollout Allocation for Group-Based RLVR (2605.07114, May 2026, Penn, NJIT, Tennessee)
Weight: supporting

HORA moves the goal of allocation from gradient quality to coverage, responding to reports that RL raises Pass@1 while lowering Pass@K. It defines hit utility as the posterior probability that at least one additional rollout is correct. Eight same-step pre-rollouts give a Beta(1,1) posterior for each prompt; the remaining budget (G=32 in total) goes greedily to the largest marginal gain, which is provably optimal because marginals diminish. No per-prompt state or learned model is kept. Prompts with zero of eight correct are 15% of inputs but get 58% of the second-phase budget, while all-correct prompts are 51% and get 12%.

The compute-matched comparison against GRPO shows Pass@K improving on 10 of 12 settings, sometimes above the untrained base where GRPO falls below it, with Pass@1 flat apart from +3.1 and +4.1 on two 7B benchmarks. It also lifts RLOO. VIP and DARS trail at large K. Two ablations matter: sending the budget only to all-fail prompts loses (AIME25 Pass@1024 70.0 to 56.7), and the benefit disappears on AIME 2025 at G=16. Five learned priors do not consistently beat the uniform one. On a 30-problem AIME set, 6.7 points is two problems, and seeds are not stated. No production use reported.

CORRECTION: the earlier row lists "Needs: H". HORA keeps no history; it needs same-step multi-stage generation (MS).

### DUET: Optimize Token-Budget Allocation for Reinforcement Learning with Verifiable Rewards (2605.08441, May 2026, Cornell, Berkeley, Columbia; NeurIPS 2026)
Weight: supporting

DUET's observation is that the budget is tokens, so "how many rollouts" and "how long" should share one constraint. Cost-weighted Neyman allocation sets n proportional to sigma over sqrt(expected length), from a running per-prompt estimate of gradient spread, with one multiplier closing the budget. Rollouts stop shortly after a parsable answer. Those without one past an adaptive length are aborted, except with probability ε they run on and are reweighted by 1/ε, unbiased under an action-independent baseline.

In the three-seed Qwen3-1.7B table, final MATH-500 is 61.9 at full budget, 60.1 at half budget, and about 59.4 for the best full-budget baseline. Allocator alone and abort alone each gain nearly as much as both (+5.3, +4.9, +5.7). Swapping gradient variance for verifier accuracy gives 60.5 vs 60.1, so the signal may matter little. Tighter budgets shift allocation toward harder prompts, an emergent curriculum in the authors' reading, fading when budget is ample. No production use reported.

CORRECTION: the 1.62× and 2.51× are single-seed, best-checkpoint values; the three-seed table gives 1.38 ± 0.21× and 2.09 ± 0.20×. "At 50% beats baselines at full budget" holds on Qwen3-1.7B, but not on 4B AIME-24 (13.3 vs 18.3 for DAPO) or Llama GSM8K (72.8 vs 75.7 for GRPO). "Needs: AUX" is also wrong: the surrogate is per-prompt history and the paper states no auxiliary model is trained.

### TRACE: A Unified Rollout Budget Allocation Framework for Efficient Agentic Reinforcement Learning (2606.11119, Jun 2026, Tsinghua, Tencent)
Weight: supporting

TRACE extends allocation below the prompt, treating each ReAct thought-action-observation turn as a node where more continuations can be sampled. Its unifying claim is that prompt filtering, rollout counts, and branching are one decision: spend budget where descendants will disagree in outcome. A shared predictor of conditional success, trained on empirical descendant success rates from the trees, scores roots by 1 - v^m - (1-v)^m and prefixes by the chance that k continuations flip the observed reward. Dynamic programming solves both, per prompt for prefixes so workers need not wait on each other. A martingale argument identifies V(1-V) as expected remaining forecast movement.

Compared with GRPO, PCL, and random TreePO at matched budget, across math with a Python tool, multi-hop QA, and function calling, effective-group ratio rises sharply (26.8% to 60.6% on math 8B), yet accuracy gains stay at 0.7 to 2.8. More than doubling the fraction of informative groups bought about one point. Staged ablation gives 49.5 uniform, 49.8 root only, 50.0 prefix only, 50.6 both. Seeds not stated. No production use reported.

CORRECTION: +2.8 on 14B multi-hop QA is against GRPO (51.2 to 54.0). Against TreePO, the best baseline, it is +1.0.

### VIGOR: Learning as Reasoning Unfolds: Progressive Rollout Allocation for Efficient Reinforcement Learning (2607.22002, Jul 2026, UCLA; COLM 2026)
Weight: minor

VIGOR needs no predictor or history. Within each step it starts every prompt at 2 rollouts, keeps the half with the highest empirical reward variance, doubles their rollouts, and repeats for 4 rounds, spending the same average 8 per prompt. It argues early epochs dominate gains, so history-based methods start too late. Math reaches target accuracy with up to 2.3× fewer rollouts, yet final averages rise only 0.5 to 1.3 over GRPO. Coding gains +1.7 full pass at three seeds; three seeds are also reported for one math model. Variance selection beats difficulty and random ablations. Rollout-weighted difficulty rises during training, another emergent curriculum. The Pareto speedup theorem rests on an assumed tail. No production use reported.

### PAIR: Pairwise-Aware Inclusion Reweighting for Adaptive Rollout Allocation in RLVR (2608.11368, Aug 2026, UW-Madison and University of Washington as listed)
Weight: supporting

PAIR objects to a shared assumption in the methods above: that rollouts have individual value. Building on Zhou et al.'s result that the unclipped leave-one-out gradient is a U-statistic over rollout pairs, it observes that adaptive selection changes which pair terms are seen, so averaging survivors estimates a different target. PAIR generates 16 independent 256-token prefixes, predicts correctness and remaining cost, solves a convex program for continuation probabilities (with a floor) under an expected token budget, and divides each observed pair by its joint inclusion probability. The Horvitz-Thompson argument gives design-unbiasedness only for the unclipped, unstandardized target, and the authors state this limit clearly.

In a frozen-population audit, PAIR recovers near-zero bias at MSE 0.145, slightly better than uniform design (0.154), and removing the correction costs 2.1 accuracy points. The numbers need caution: unweighted adaptive selection has MSE 0.050 in the audit table, yet dropping the correction gives 0.218 in the ablation table, and the paper does not reconcile them. The protocol lists three training seeds, but main tables show no spread, and the probability floor differs between text (0.05) and appendix (0.08). No production use reported.

CORRECTION: the 51 to 52% token saving is against full-group GRPO. Against DUET, the allocator it beats by +1.2 and +1.4, tokens are 0.49 vs 0.52 and 0.48 vs 0.51.

## How these papers relate

The batch begins in October 2025 from two parents, GVM's variance-minimizing allocation and DAPO's discarding of uninformative groups. CurES and Reinforce-Ada appeared together and disagreed: one concentrates rollouts near p=0.5, the other on hard prompts. Reinforce-Ada's appendix explains why, since a linear objective implies the first and a log objective the second. Much of what followed restates one of those two answers with a new estimator: VIP with a Gaussian process, DynaMO with history counts, CoBA with a capability-tracking schedule, VIGOR with within-step doubling. ERPO and XRPO instead changed the sampling distribution for stuck prompts, by temperature or retrieved exemplars.

From spring 2026 the unit of decision shifted. HORA changed the objective to multi-sample coverage. ARRoL and DUET moved decisions inside generation and DUET priced them in tokens. TRACE moved them to agent turns. PAIR then questioned the premise of pointwise value and showed selection needs correction, a concern ARRoL and AERO leave unaddressed.

The reported pattern is that adaptive allocation saves compute at matched quality, while accuracy gains at equal budget stay small, usually one to three points. DUET and VIGOR both report that a difficulty curriculum emerges without an explicit schedule. Unsettled is whether the choice of signal matters: DUET finds accuracy substitutes for gradient variance, HORA finds learned priors add nothing, while CoBA finds the direction of the schedule matters. Most papers state no seed count, most evidence is on math with models at or below 14B, and none reports use in a production or open-model recipe. Whether gains survive standard clipped, standardized GRPO under PAIR's correction is also open.
