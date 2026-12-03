# Critiques, theory, negative results and replication record for curricula, prompt selection and self-generated tasks in LLM RL post-training (through 7 November 2026)

**Scope.** This note gathers cross-cutting evidence: theory, null results, replications, evaluation hygiene, blog commentary, new Countdown results, and classical ancestors. It does not repeat the method census. Items already described in `goal_selection_curricula_census.md` (Key Questions 6 to 8) or `arc_and_pitfalls.md` get a one-line "(in census)" or "(in arc)" entry, and only when I add a new field.

**Read-depth tags**
- **[Full]**: I downloaded the PDF, converted it to text, and read the relevant sections and tables myself. This means targeted sections, not cover to cover.
- **[Summarized]**: page read through the fetch tool's summarizer.
- **[Abstract]**: abstract only.
- **[Secondary]**: seen only through a search summary or another paper's description.
- **[Memory]**: a classical paper cited from my prior knowledge and not re-read this session. Treat these as identity citations.

**The reader's setup ("Implication" lines).** GRPO or PPO on Tunix with vLLM rollouts, on Countdown, with small Qwen3 models. Every "Implication" line is my inference, not a sourced claim.

## Compact table of findings

| # | Finding | Evidence (models, numbers, seeds) | Implication for Tunix/vLLM Countdown, small Qwen3 | Source, depth |
|---|---|---|---|---|
| T1 | For any advantage-based PG with unnormalized advantages (RLOO, PPO, VinePPO), the expected squared advantage equals p(1−p). The one-step improvement is bounded by learnability times a factor. GRPO's std normalization removes this dependence, so prompts with p strictly between 0 and 1 give equal expected gradient magnitude | Theorem 3.1 with a stated uncorrelatedness assumption, checked statistically in App. C. Gains 1.5x to 3.3x fewer steps, +1.6 to +2.7 points. **No error bars** (NeurIPS checklist answer "No") | With Dr. GRPO or PPO, learnability selection changes gradient size. With std-normalized GRPO, it only removes all-0 and all-1 waste | [LILO 2502.12272](https://arxiv.org/abs/2502.12272) [Full] |
| T2 | Expected gradient vanishes when reward std is small, even far from optimum. A small SFT phase on as little as 1% of inputs is the best fix found | Theory plus RFT benchmark and controlled settings, 2023 | Qwen3-0.6B on hard Countdown (n≥5) sits in the vanishing regime. A brief format/SFT warm start may beat any selection rule | [Razin et al. 2310.20703](https://arxiv.org/abs/2310.20703) [Abstract via Full PDF intro] |
| T3 | Autocurriculum (choose prompts by the model's own errors) cuts RLVR compute from Õ(d·C_seq/ε) to Õ(d·C_seq + d/ε), with no assumption on prompt difficulty. Benefit comes from adaptive **selection**, not ordering | Theory only. Microsoft Research and UIUC, v2 Aug 2026 | Supports selection, not easy-to-hard schedules. Coverage C_seq of the base model is the burn-in cost | [Curriculum I 2603.18325](https://arxiv.org/abs/2603.18325) [Full, intro] |
| T4 | Balanced online filtering maximizes a lower bound tied to reward variance. Beats plain GRPO's best reward in less wall-clock, but the 0.4 to 0.6 band needs many more rollouts and longer total time | Qwen2.5 3B/7B after SFT on 1.1K R1 traces, 16 prompts × 16 rollouts, NuminaMath. No seeds reported | Keep the band wide, around 0.1 to 0.9. Narrow bands cost rollouts on vLLM | [ODF 2504.03380](https://arxiv.org/abs/2504.03380) [Full] (in census, abstract only there) |
| T5 | Zero-variance status persists. Over 90% of zero-variance prompts were already zero-variance in an earlier epoch, but about 20% become informative again. Pre-rollout skipping gives up to 2.4x rollout and 2.0x total speedup vs dynamic sampling (DS), at equal accuracy (57.5 vs 57.8; 6.3M vs 13.1M rollouts) | Qwen2.5-Math-1.5B/7B, R1-Distill-1.5B. Baseline is DS, not plain GRPO. No seeds | With a 100K pool at 512 prompts per step, per-prompt history is thin. Track at level or feature scale | [GRESO 2506.02177](https://arxiv.org/abs/2506.02177) [Full] |
| N1 | The only RLVR curriculum study I found with matched total steps and unique problems shows no robust advantage of ordering over random. Every other gain is measured against an unfiltered or uniform baseline that changes the training data | Essay surveying RLVR curriculum papers, Sept 2026, not peer reviewed | Run a selection-matched random control at equal rollouts, not only plain GRPO | [Mahendrakar, Life of Research](https://lifeofresearch.com/articles/51/files/51/curriculum-three-claims-rlvr.pdf) [Full] |
| N2 | ScaleRL: curriculum "primarily modulate[s] compute efficiency without materially shifting the asymptote" (abstract). Its own Fig. 6 shows zero-variance filtering and No-Positive-Resampling (drop prompts with pass ≥0.9) raise the asymptote | 16k GPU-hours per leave-one-out run, math (model details not re-extracted here) | Cheap wins: drop zero-variance groups from the loss and retire mastered prompts. Do not expect curricula to raise the ceiling | [ScaleRL 2510.13786](https://arxiv.org/abs/2510.13786) [Full] (in arc, new fields) |
| N3 | Curriculum (train learnable first, then add unlearnable) does not improve success or reasoning quality on hard "unlearnable" examples. Validation accuracy drops at the switch | Unlearnable share of hard examples: Qwen2.5-0.5B 30.2%, Llama-3.2-3B-Inst 21.9%, Qwen2.5-3B 16.7%. Sets are intersections over **3 independent trainings** | Some Countdown targets will stay at p≈0 even with occasional successes. Do not spend buffer slots on them | [Unlearnability 2605.16787](https://arxiv.org/abs/2605.16787) [Full] |
| N4 | LILO's own limit: prioritizing high-learnability questions on Oat-Zero-1.5B "only minimally improves". Train vs test accuracy of all runs fall on one line, so LILO raises train accuracy without changing generalization per unit train accuracy | Same paper | Selection speeds fitting the training distribution. Held-out Countdown buckets are the real test | [LILO](https://arxiv.org/abs/2502.12272) [Full] |
| N5 | Dynamic sampling off gave the best DAPO results on Countdown | Qwen2.5-1.5B-Instruct, single-author preprint | (in census) The new field is that the Three Claims essay names this the only isolating ablation of DAPO's selection component | [2512.07611](https://arxiv.org/abs/2512.07611) [Secondary via essay] |
| N6 | 1-shot RLVR works with many single examples, including low-variance ones, so the selection score is "not necessarily optimal". Variance selection beats random only on Qwen2.5-Math-7B | Qwen2.5-Math-1.5B/7B, Llama-3.2-3B-Inst, R1-Distill-1.5B | On Qwen-Math, the choice of data barely matters, which is a warning sign for the testbed, not the method | [One-shot RLVR 2504.20571](https://arxiv.org/abs/2504.20571) [Full] |
| R1 | R-Zero degrades after a few iterations. Qwen3-0.6B peaks at iteration 1. Qwen3-4B peaks at iteration 3 then drops. Pseudo-label accuracy falls 79% → 69% → 63% over 3 iterations | My reading of Fig. 3 labels: 0.6B 16.77 → 27.39 → 25.15; 1.7B 32.71 → 39.20 → 38.27; 4B 42.58 → 49.07 → 46.52. No seeds | Qwen3-0.6B is the reader's size. Expect at most one productive self-play round without external grounding | [R-Zero 2508.05004](https://arxiv.org/abs/2508.05004) [Full] (in census, new fields) |
| R2 | Independent R-Zero re-run on Qwen3-4B/8B (Vocabulary Dropout, COLM 2026). Proposer diversity collapses between iterations 1 and 2. Mean difficulty jumps 0.50→0.86 (4B) and 0.71→0.92 (8B) in one iteration, past the 0.7 cap. Self-BLEU stays flat, so surface metrics miss the collapse. Proposer itself does not improve | 5 iterations, **3 independent runs, mean ± SE**. Baseline avg 38.3 (4B), 39.4 (8B). VD best +4.4 at 8B | Log functional diversity of proposed Countdown goals (distinct patterns, targets), not n-gram metrics | [2604.03472](https://arxiv.org/abs/2604.03472) [Full] |
| R3 | GitHub reproduction complaints: TTRL (#46, #50, open; one user got 8.55 AIME24 on Qwen2.5-Math-7B; another reports "catastrophic accuracy loss"). SeRL (#2, "Unable to Reproduce"). AZR (#27, smaller gains; result flips with eval template; authors use the step-100 checkpoint). R-Zero (#30: base GSM8K 87.79 matches the Qwen3 tech report's 4-shot number, not the repo's eval) | GitHub issues 2025 to 2026 | Re-evaluate base and trained checkpoints with one harness. Never copy baseline numbers | GitHub [Full read of issue threads] |
| R4 | Spurious rewards: random rewards +21.4 vs +29.1 true on MATH-500 for Qwen2.5-Math-7B. Not on Llama3, OLMo2, or general Qwen2.5. The authors also ran **TTRL and one-shot RL** on other families, and these "often fail to yield performance gains" there | v2 Feb 2026. Removing clipping removes the random-reward gain | Run a random-reward control on Qwen3 Countdown once. Countdown is procedurally generated, so contamination is less of a risk | [2506.10947](https://arxiv.org/abs/2506.10947) [Full] (in arc, new fields) |
| R5 | Self-rewarded RL (majority vote) gives sudden, complete collapse. Pseudo-reward and KL spike while test accuracy falls. The model emits near-random tokens then a fixed answer such as \boxed{1}. GRPO vs RLOO and the KL coefficient do not prevent it, and lower LR only delays it | Qwen2.5-Math-7B, Qwen3-4B-Base and 14B-Base, Llama-3.1-8B-Inst; Reasoning Gym, DAPO | Any proposer whose solver reward is self-consistency, not exact Countdown arithmetic, needs a ground-truth monitor | [SRT 2505.21444](https://arxiv.org/abs/2505.21444) [Full] |
| R6 | Internal-feedback RL (entropy, self-certainty) helps early, then falls **below the pre-training model**. Little gain on instruction-tuned models | Abstract-level claims | Same as R5 | [No Free Lunch 2506.17219](https://arxiv.org/abs/2506.17219) [Full, abstract section] |
| R7 | Data gating, not reward design, decides whether self-play survives. Gate off means collapse under every reward. A ground-truth proposer paired with a self-consistency solver collapses faster ("Grounded Proposer Paradox") | Python output prediction and a deterministic DSL twin | Countdown already has a perfect gate: exhaustive solvability check. Use it on every proposed goal | [Survive or Collapse 2605.22217](https://arxiv.org/abs/2605.22217) [Full, abstract and Sec. 3] |
| R8 | SQLM: never updating the proposer is nearly as good as updating it. Multiplication 0.934 vs 0.948, linear equations 0.563 vs 0.600, Codeforces 0.343 vs 0.391. Pre-generated problem sets lose diversity | Qwen2.5-3B-Instruct, **3 training runs**. Base: 0.791, 0.440, 0.320 | Much of the self-play gain comes from training on on-topic problems at all. A fixed generator, which Countdown already has, captures most of it | [SQLM 2508.03682](https://arxiv.org/abs/2508.03682) [Full] |
| C1 | Countdown, Qwen2.5-0.5B, RLOO, p(1−p)-rewarded tiny proposer over generator knobs. Learned curriculum is **worst of four** (40.5% vs 59.0% curated). It degrades monotonically (48.9 → 47.6 → 40.5 at steps 25, 44, 100). Proposer entropy collapses. Generated-problem arms trail the curated set. OOD n=5 to 6 at floor for all | Student report, N=50 in-distribution test, no seeds | This is the setup closest to the reader's plan. Use a strong diversity term, mix in fixed-distribution data, and check generator-vs-curated distribution shift | [CS224R, Kai Wen](https://cs224r.stanford.edu/projects/pdfs/Kai%20Wen%20submission_416185414/CS224R_Final_Report.pdf) [Full] |
| C2 | New Countdown-mentioning RL papers not in census, none on curricula: TPPO (PPO critic), HPO (early sparse-reward regime), Tropical RL, distillation dynamics, Neural Garbage Collection | Abstract-level | HPO and TPPO bear directly on all-fail groups and on PPO critics | see Q6 [Abstract] |
| A1 | Classical UED: PLR and ACCEL regret proxies track **success rate, not regret or learnability**. SOTA UED failed to beat domain randomization on JaxNav. Sampling for learnability p(1−p) won | Minigrid, JaxNav, 2024 | Ancestor of LILO. "Uniform beats fancy" is an old result, not a new LLM one | [No Regrets 2408.15099](https://arxiv.org/abs/2408.15099) [Full] |

## Key Question 1: Theory: why learnability, p(1−p) or the zone of proximal development matters for GRPO and PPO

### Takeaway
The theory is narrow but consistent. With binary reward, expected gradient magnitude per prompt scales with p(1−p) for unnormalized-advantage methods (RLOO, Dr. GRPO, PPO with an accurate critic), and it vanishes at p∈{0,1} for every group method. GRPO's std normalization makes the update magnitude flat in p strictly inside (0,1). So for std-normalized GRPO, selection mainly avoids wasted rollouts, while for Dr. GRPO and PPO it also changes the step size. The one sample-complexity theory for RLVR curricula credits adaptive selection, not ordering.

### Cited Findings
**Gradient magnitude and learnability**
- **LILO (NeurIPS 2025).** Under a terminal-reward MDP and an assumption that score-function products and advantage products are uncorrelated across timesteps, Σ_t E[A_t²] equals Var[r]. For binary r this is p(1−p). Via a first-order Taylor step, J(θ_{k+1})−J(θ_k) ≈ β‖∇J‖², so improvement per step is upper-bounded by learnability times a factor, for RLOO, PPO, and VinePPO. The paper states that GRPO's normalized advantage "removes the dependency of the expected gradient magnitude on learnability". The authors note R1-Zero replications did better without normalization, which restores the dependence — [2502.12272](https://arxiv.org/abs/2502.12272) [Full].
  - *Evidence:* PPO on MATH 19.1→21.8 (2.5x fewer steps) and GSM8K 51.1→53.2 (1.9x). VinePPO MATH 22.8→24.9 (3.2x) and GSM8K 53.2→55.9 (3.3x). GRPO on ORZ57K 35.5→37.1 (1.5x). Models: Rho-Math-1B and Qwen2.5-1.5B. Candidate pool |D|=4×|B| with 8 attempts per candidate. When N_train=8, the sampling overhead is about 4x. The authors argue it is cheaper in wall-clock on fast inference nodes, noting "We ran on TPUs so sampling is fast" — [2502.12272](https://arxiv.org/abs/2502.12272) [Full].
  - *Seeds:* the NeurIPS checklist answers **No** to error bars, "Since LLM training is computationally expensive" — [2502.12272](https://arxiv.org/abs/2502.12272) [Full].
  - *Related work note:* LILO reports that Havrilla et al. tried PLR and backtracking on LLM RL and "see no improvement over PPO" — [Havrilla et al. 2403.04642](https://arxiv.org/abs/2403.04642) [Secondary via LILO].
  - *Implication:* the reader's Tunix runs may use Dr. GRPO (the memory notes mention a PACK_NORM Dr. GRPO constant). That puts them in the regime where learnability scales the gradient, so a learnability-weighted level sampler has a theoretical rationale beyond zero-variance avoidance. With std-normalized GRPO, Arcus's point (in census) that 0.5 is not privileged applies.
- **Vanishing gradients (Razin et al., Apple, ICLR 2024).** They prove the expected gradient for an input vanishes when its reward std under the model is small, "even if the expected reward is far from optimal". They show this is prevalent on an RFT benchmark and controlled settings. A small initial SFT phase (as few as 1% of inputs, few steps) is the most promising remedy — [2310.20703](https://arxiv.org/abs/2310.20703) [Abstract, read from PDF].
  - *Implication:* if Qwen3-0.6B starts near p=0 on n≥5 Countdown, a short format or solution SFT warm start addresses the cause, while a curriculum only routes around it.
- **Online Difficulty Filtering (Bae et al.)** (in census, abstract only there). New fields: the lower bound on policy improvement is proportional to the Bernoulli variance p(x)(1−p(x)), from a reverse-KL argument extended to general rewards via the cumulant generating function. Setup: SFT on 1.1K R1-distilled NuminaMath solutions, then GRPO with 16 prompts × 16 rollouts and 1,024 held-out validation problems. Wall-clock: balanced filtering beats plain GRPO's maximum validation reward in less wall time. However, "overly aggressive filtering, such as … 0.4 < p(x) < 0.6 … can require significantly more rollouts to fill a batch, leading to longer training times overall". I found no seed reporting in the text — [2504.03380](https://arxiv.org/abs/2504.03380) [Full].

**Sample complexity**
- **Learning to Reason with Curriculum I (Rajaraman, Huang, Foster, Dudík, Schapire, Krishnamurthy; v2 Aug 2026).** For SFT, autocurriculum needs exponentially fewer reasoning demonstrations than non-adaptive fine-tuning. For RLVR with a reference model of sequence-level coverage C_seq, the computational cost goes from Õ(d·C_seq/ε) to Õ(d·C_seq + d/ε). Coverage becomes a burn-in cost nearly independent of target accuracy. The gains "arise purely from adaptive data selection" (boosting, learning from counterexamples) and require "no assumption on the distribution or difficulty of prompts" — [2603.18325](https://arxiv.org/abs/2603.18325) [Full, intro]. Curriculum II (compositional generalization) is (in census) as [2606.27721](https://arxiv.org/abs/2606.27721).
  - *Implication:* the theory supports error-focused selection (retire solved goals, revisit failures), not fixed easy-to-hard schedules. The burn-in term predicts that small Qwen3 models, with poorer coverage of long Countdown solutions, pay a larger fixed cost before selection helps.

**Signal-to-noise and zero-variance groups**
- **GRESO.** Effective-prompt ratio in vanilla GRPO on Qwen2.5-Math-7B falls to about 20% late in training. Dynamic sampling (DS) "consistently outperforms the vanilla GRPO", but at 80% zero-variance it needs about 5x rollouts. Over 90% of zero-variance prompts in an epoch were zero-variance earlier, and about 20% of earlier zero-variance prompts become effective again. Probabilistic pre-rollout skipping (target 25% zero-variance, split 1:2 easy:hard, minimum exploration 5%) gives up to 2.4x rollout and 2.0x total speedup vs DS "without accuracy degradation" (for example 57.5% vs 57.8%, 6.3M vs 13.1M rollouts). Models: Qwen2.5-Math-1.5B/7B, R1-Distill-Qwen-1.5B — [2506.02177](https://arxiv.org/abs/2506.02177) [Full]. I found no seed reporting.
- **ScaleRL** (in arc). New fields: zero-variance filtering here means dropping those prompts from the loss's effective batch without resampling, unlike DAPO's DS, and Fig. 6a shows it "performs better asymptotically". No-Positive-Resampling (permanently drop prompts with pass rate ≥0.9, after An et al.) "improves scalability and the asymptotic reward A" (Fig. 6b). Both are kept in the final recipe, validated by 16k GPU-hour leave-one-out runs — [2510.13786](https://arxiv.org/abs/2510.13786) [Full].
- **Unlearnability (Chen, He, Zhao; May 2026).** Among hard examples (initial success under 10%) that do see correct rollouts, a substantial subset stays below pass@1 0.1 (N=32) at convergence. Shares: Qwen2.5-0.5B 30.2%, Llama-3.2-3B-Instruct 21.9%, Qwen2.5-3B 16.7%, against 23.5%, 37.7%, and 47.2% with no positive reward at all. The authors attribute this to low cross-example gradient similarity (a representation issue). Existing optimization and sampling fixes and data augmentation do not resolve it — [2605.16787](https://arxiv.org/abs/2605.16787) [Full].
  - *Implication:* p(1−p) based on a few successes overrates such goals. A goal that stays near p≈0.05 for several visits despite successes is probably unlearnable at this scale. Its weight should decay, which is what a learning-progress signal, rather than a learnability signal, would do.

**Arithmetic on group size (my calculation, not sourced)**
- The probability a group of G binary rollouts has zero variance is p^G + (1−p)^G.
  - G=8: p=0.05 gives 0.663, p=0.1 gives 0.430, p=0.2 gives 0.168, p=0.5 gives 0.008.
  - G=16: p=0.05 gives 0.440, p=0.1 gives 0.185, p=0.2 gives 0.028.
- So on hard Countdown buckets, doubling G often matters more than reselecting prompts. This is consistent with the census finding that a larger group size was more stable on Countdown ([2512.07611](https://arxiv.org/abs/2512.07611), in census).

### Inferences
- **PPO is not GRPO here.** A learned critic gives nonzero per-token advantages on all-fail prompts. LILO's bound still says the expected useful gradient is bounded by learnability when the critic is accurate. With an inaccurate critic, gradients on all-fail Countdown prompts are mostly critic error. For PPO, selecting away from p≈0 reduces noise rather than removing exact zeros.
- The theory is all one-step or burn-in style. Nothing I found proves that a non-stationary teacher (a proposer trained by RL) converges or beats a fixed generator. Self-play has no theoretical support in this literature beyond "keep p in (0,1)".

### Gaps
- I could not retrieve SPEED-RL's SNR analysis. The census ID 2506.09016 returned HTTP 404 on arXiv PDF, so the ID may be wrong.
- I did not read [What makes a reward model a good teacher, 2503.15477](https://arxiv.org/abs/2503.15477) (reward variance and optimization speed). I know it only by title.
- No paper derives the optimal p target for PPO with a learned critic, or for Dr. GRPO versus GRPO, on the same task.

## Key Question 2: Negative and null results: curricula, ordering and online filtering that don't help, or help only early or at unequal compute

### Takeaway
Where a study holds compute and unique problems fixed, ordering effects vanish. Selection gains survive mainly as efficiency, with a few cheap filters raising the asymptote at scale. Most reported curriculum gains are measured against a baseline that also changes the data, and with single seeds.

### Cited Findings
**Matched-control critique**
- **"Curriculum Is Three Claims, Not One" (Mahendrakar, Life of Research, 24 Sep 2026; essay, not peer reviewed).** It splits "curriculum" into static ordering, adaptive selection, and structural decomposition. It anchors to Wu et al. (2021), who found that across thousands of orderings, curricula beat random only with a restricted budget or noisy labels, and attributed even that to a growing training set.
  - "Of the RLVR papers surveyed here … only one holds total training steps and total unique problems fixed": Rethinking E2H, [2603.27226](https://arxiv.org/abs/2603.27226), (in census). That paper reports no robust advantage.
  - Every comparison against an unfiltered or uniform baseline reports a gain, and every matched comparison reports none, or a negative result for the isolated component (Lian's DAPO DS ablation on Countdown).
  - "Few of the uncontrolled entries … report the result across multiple seeds."
  - It proposes a matched-control algorithm: a random schedule that draws the same number of (prompt, rollout) pairs and unique problems per checkpoint, repeated across at least two model families or seeds — [essay PDF](https://lifeofresearch.com/articles/51/files/51/curriculum-three-claims-rlvr.pdf) [Full].
  - Wu et al. is cited as [2012.03107](https://arxiv.org/abs/2012.03107) [Secondary via essay].
  - Caveat: the essay is a single-author literature reading, and its "surveyed papers" set is not enumerated in what I read.
- **Lian 2512.07611** (in census). New field: the essay quotes it: DS "does not improve performance; in fact, the best overall results are achieved with DAPO when DS is disabled" (Countdown, Qwen2.5-1.5B-Instruct). It flags the paper as a single-author, unrefereed preprint — [essay](https://lifeofresearch.com/articles/51/files/51/curriculum-three-claims-rlvr.pdf) [Secondary].

**Help only early, or only for efficiency**
- ScaleRL's abstract: curriculum, loss aggregation, normalization, and the off-policy algorithm "primarily modulate compute efficiency without materially shifting the asymptote". Its own adaptive-prompt-filtering figure reports a higher asymptote for No-Positive-Resampling, so "curriculum" in the abstract appears to refer to schedules rather than mastered-prompt retirement — [2510.13786](https://arxiv.org/abs/2510.13786) [Full].
- Internal-feedback RL boosts base models "at the beginning phase of the training", then "performance degrades even below the model before training" — [No Free Lunch 2506.17219](https://arxiv.org/abs/2506.17219) [Full, abstract].
- LILO on an already-strong Oat-Zero-1.5B: high-learnability batches can be found, but "performance only minimally improves". All runs lie on the same train-vs-test accuracy line, so LILO speeds training accuracy without a generalization advantage — [2502.12272](https://arxiv.org/abs/2502.12272) [Full].
- Prompt Replay early gains converge to baseline (in census).

**Selection at unequal compute**
- ODF's narrowest band (0.4 to 0.6) learns most per step but is slower overall in wall-clock — [2504.03380](https://arxiv.org/abs/2504.03380) [Full].
- DS beats vanilla GRPO but at up to about 5x rollouts. GRESO recovers the compute while matching DS, not exceeding it — [2506.02177](https://arxiv.org/abs/2506.02177) [Full].
- LILO's 4x sampling overhead at N_train=8 is not charged in its step-based speedups — [2502.12272](https://arxiv.org/abs/2502.12272) [Full].

**Curriculum does not cure hard examples**
- Unlearnability App. A.5: train first on learnable data to convergence, then add an equal-size random subset plus the unlearnable set. "Training on learnable data first does not boost reasoning quality on unlearnable data, nor does it improve success rate". Validation accuracy drops at the switch — [2605.16787](https://arxiv.org/abs/2605.16787) [Full].

**"Random or fixed is a strong baseline"**
- Classical precedent: SOTA UED (PLR, ACCEL) "fail to outperform Domain Randomisation" on JaxNav. Their score functions correlate with success rate, not regret — [No Regrets 2408.15099](https://arxiv.org/abs/2408.15099) [Full].
- SQLM: a frozen proposer (frequency ∞) is within about 1.5 SD of the best on multiplication and close on algebra — [2508.03682](https://arxiv.org/abs/2508.03682) [Full].
- 1-shot RLVR: "many examples, including those with moderate or low historical variance, can individually produce improvements on MATH500" — [2504.20571](https://arxiv.org/abs/2504.20571) [Full].
- Census items already showing uniform at or above fancy methods on Countdown: Frontier Learning (Uniform 44.2 vs PLR 44.3 vs SEC 40.1) and PAC (SEC below random) (in census).

### Inferences
- For the reader's experiment, the strongest null to beat is not plain GRPO. It is plain GRPO plus two free filters (drop zero-variance groups from the loss, retire goals with pass ≥0.9), with uniform level sampling at equal rollouts, over at least 3 seeds. A curriculum that does not beat that has not shown anything beyond what ScaleRL already gives.
- Ordering claims and selection claims need different controls. A Countdown level schedule (n=3 then 4 then 5) is ordering. A learnability buffer is selection. Report them separately.

### Gaps
- I found no compute-matched (equal total rollouts, equal wall-clock) head-to-head of DS, GRESO, LILO, and uniform on the same Countdown setup.
- I did not read Rethinking E2H's numbers myself (it is in census). The essay's characterization is secondary.

## Key Question 3: Replication record for self-play and self-generated tasks

### Takeaway
I found no clean independent reproduction of headline numbers for Absolute Zero, SeRL, TTRL, or SQLM. There are public GitHub reports of failed or weaker reproductions for AZR, SeRL, and TTRL, and an evaluation-protocol question on R-Zero. The best independent evidence is a 3-run re-implementation of R-Zero on Qwen3 (Vocabulary Dropout). It confirms modest gains over base and early proposer collapse. Every self-referential reward studied long enough collapses. Spurious-reward and contamination results show that Qwen2.5-Math-centred evidence for TTRL and one-shot style signals does not transfer to other families.

### Cited Findings
**R-Zero** (in census, new fields)
- *Iteration degradation, authors' own:* "After multiple iterations, we observe a consistent and concerning trend of performance degradation across all models". Larger models degrade later. The 0.6B model "reaches its peak performance as early as the first iteration (Step 15)". My reading of Fig. 3 labels, math average:
  - Qwen3-0.6B-Base 16.77 → 27.39 (iteration 1) → 27.15 → 25.05 → 25.15.
  - 1.7B 32.71 → 39.19 → 39.20 → 37.03 → 38.27.
  - 4B 42.58 → 48.06 → 48.44 → 49.07 → 46.52.
  
  Pseudo-label accuracy against GPT-4o labels on 200 sampled questions falls 79.0% → 69.0% → 63.0% over iterations. OctoThinker-3B/8B (Llama-3.1 lineage) was chosen because plain Llama RL "yielded suboptimal results". No training seeds reported — [2508.05004](https://arxiv.org/abs/2508.05004) [Full].
- *GitHub:* issue #9 asks about evaluation stability across runs. The author answers that AIME/AMC are mean@32 and other datasets greedy, which is evaluation sampling, not training seeds — [issue #9](https://github.com/Chengsong-Huang/R-Zero/issues/9). Issue #30 (Apr 2026, open) notes that the paper's Qwen3-4B-Base GSM8K 87.79 equals the Qwen3 technical report's 4-shot CoT number, while the repo's eval is zero-shot boxed greedy. It asks whether the baseline was re-evaluated — [issue #30](https://github.com/Chengsong-Huang/R-Zero/issues/30) [Full].
- *Independent re-run:* Vocabulary Dropout (Dineen et al., ASU, COLM 2026) runs R-Zero on Qwen3-4B/8B-Base with verl and vLLM for 5 iterations (longer than R-Zero's 3, "because peak evaluation performance did not always land on the final iteration"). Every number is the mean of 3 independent runs ± SE, temperature 0.7, 4096 context. The final iteration is reported without best-checkpoint selection. Findings:
  - The baseline improves over base, with averages 38.3 (4B) and 39.4 (8B).
  - Proposer functional collapse happens between iterations 1 and 2.
  - Mean difficulty jumps 0.50→0.86 (4B) and 0.71→0.92 (8B) in one iteration, past the 0.7 target.
  - Self-BLEU and novelty stay flat while Vendi score and entropy lock in, so surface metrics miss the collapse.
  - The co-evolved proposer does not improve at reasoning (8B 38.8 vs base 38.9).
  - A stronger 8B proposer for a 4B solver does no better (38.8 vs 38.3).
  - Co-evolution does not consistently help instruction-tuned Qwen2.5-1.5B-Instruct.
  - Vocabulary dropout +4.4 avg at 8B; at 4B, VD85 39.3 vs 38.3 and VD75 below baseline.
  
  — [2604.03472](https://arxiv.org/abs/2604.03472) [Full].

**Absolute Zero** (in census)
- GitHub issue #27 (Jun 2025): a user training AZR from Qwen2.5-Coder-3B on 2×A800 reports "The improvement is not as good as reported". Collaborators' replies:
  - Base must be evaluated with the `qwen-boxed` template and AZR with the `azr` template. Switching templates made the base better and AZR worse in the user's re-run.
  - The released 3B result uses a step-100 checkpoint because "smaller models may tend to overfit on the coding task, so the OOD math performance may drop".
  - The user found step 100 worse than step 210.
  
  — [issue #27](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner/issues/27) [Full read of thread].
- The repo README (via a mirror) says reproduction requires the `paper` branch with a static veRL copy, and that Qwen3 base models need untrained-token removal — [mirror](https://gitee.com/mirrors_trending/Absolute-Zero-Reasoner) [Secondary].
- Census already records that AZR self-play is bounded by base-model support and that entropy collapses ([2510.27072](https://arxiv.org/abs/2510.27072)).

**SeRL** (in census, abstract only)
- GitHub issue #2 "Unable to Reproduce Experimental Results" (Jun 2025, closed): the user followed the README and got "significantly" different results. The owner shared a W&B log and suggested `--init_kl_coef 1e-4` for Reinforce++ and longer training — [issue #2](https://github.com/wantbook-book/SeRL/issues/2) [Full].

**TTRL** (not in census)
- *Claim:* Qwen2.5-Math-7B AIME 2024 12.9→40.2 (+211%), with an average gain of 76% across AIME, AMC, and MATH-500, using majority-vote rewards on unlabeled test data. It also reports Llama gains, for example LLaMA-3.2-3B-Instruct AIME 6.0→13.3 and LLaMA-3.1-8B gains on MATH-500 levels. Mistral-Nemo AIME 0.8→0.0. The paper's "When Might TTRL Fail?" section names "strong reliance on priors" and hyperparameter sensitivity (temperature 0.6 vs 1.0, batch size). Failed runs show entropy that never falls — [2504.16084](https://arxiv.org/abs/2504.16084) [Full].
- *GitHub:* issue #46 (Nov 2025, open): one user "only got 8.55 on AIME2024" with Qwen2.5-Math-7B, and another reports "catastrophic accuracy loss". Issue #50 (Jan 2026, open) reports the same "Unexpected AIME results". Issue #45 asks how to reproduce PPO or PRIME results — [TTRL issues](https://github.com/PRIME-RL/TTRL/issues/46) [Full].
- *Cross-family test by others:* Spurious Rewards v2 ran TTRL and one-shot RL. These signals give strong gains on Qwen2.5-Math or Qwen2.5, matching ground truth, but "often fail to yield performance gains on other model families" — [2506.10947](https://arxiv.org/abs/2506.10947) [Full].

**Self-rewarded RL collapse (TTRL-style signals run long)**
- SRT (Shafayat, Tajwar, Salakhutdinov, Schneider, Zanette): majority-vote self-training first improves, then shows "sudden and complete performance collapse" across all models and datasets tried. Training pseudo-reward and KL spike at the collapse point. After collapse, outputs are high-entropy junk followed by a fixed answer such as \boxed{1}. GRPO vs RLOO and the KL coefficient "do not affect model collapse significantly". Lower LR slows it. Fewer generations (a noisier vote) slows it. A simple curriculum lets Qwen3-4B-Base climb Reasoning Gym levels without labels. Models: Qwen2.5-Math-7B, Qwen3-14B-Base, Llama-3.1-8B-Instruct, Qwen3-4B-Base — [2505.21444](https://arxiv.org/abs/2505.21444) [Full].
- RLIF (No Free Lunch): entropy and self-certainty rewards help early, then fall below the initial model, with little effect on instruction-tuned models — [2506.17219](https://arxiv.org/abs/2506.17219) [Full, abstract].
- Self-Improvement Can Self-Regress (Meta, Jun 2026): REINFORCE on competitive programming with binary grader reward over 10 sequential 20-step campaigns. Qwen2.5-3B/7B show rise-then-collapse within campaigns, sometimes to near zero. KL and EWC do not prevent it. Out-of-the-box GRPO reaches 20.7% [95% CI 15.7, 25.1] (n=5 seeds) at 7B, nearly matching an early-stop controller (22.2%, n=3). At 3B, a memory controller lifts 4.9%→9.5% (paired CI excludes zero, n=5) — [2606.21090](https://arxiv.org/abs/2606.21090) [Full, abstract].

**Mechanisms of self-play failure**
- Data gate vs reward: "A strict gate is sufficient for stability under every reward variant we test … while no reward variant is sufficient once the gate is removed." A ground-truth-access proposer paired with a self-consistency solver collapses faster ("Grounded Proposer Paradox") — [Survive or Collapse 2605.22217](https://arxiv.org/abs/2605.22217) [Full, abstract and Sec. 3].
- Self-play systems "quickly enter a plateau or collapse after only a few rounds" when the pipeline does not add learnable information. Remedies are asymmetric co-evolution, growing capacity, and external information seeking — [Self-Play Only Evolves 2603.02218](https://arxiv.org/abs/2603.02218) [Full, intro] (in census, abstract only there).
- SQLM: a fixed (never-updated) proposer is close to the trained one, and pre-generating 6,400 problems reduced diversity and hurt multiplication. The format-reward baseline was lower (0.826 multiplication, 0.553 algebra). Three training runs, ± std. Llama results only for Codeforces in the appendix — [2508.03682](https://arxiv.org/abs/2508.03682) [Full].
- DARC: non-stationary questioner objectives and pseudo-label bootstrapping cause instability. Decoupling into a two-stage, corpus-conditioned pipeline reports +10.9 average over 9 benchmarks and 3 backbones — [2601.13761](https://arxiv.org/abs/2601.13761) [Abstract].

**Contamination and spurious rewards undercut Qwen-centric claims**
- Spurious Rewards (in arc). New fields: v2 (Feb 2026) lists Qwen2.5-Math-centred conclusions, including TTRL (Zuo), Shafayat (SRT), and Prabhudesai, and recommends spurious rewards "as dummy baselines". Random-reward gains vanish when clipping is removed (no-clip variants show no consistent gain across seeds, Fig. 10) — [2506.10947](https://arxiv.org/abs/2506.10947) [Full].
- Spurious Rewards Paradox (v2 Jun 2026): under spurious RLVR, answer-token perplexity drops while prompt coherence degrades. An "Anchor–Adapter" circuit (L18–20 then L21+) retrieves memorized solutions in Qwen2.5-Math-7B. Per a search summary, Qwen3-8B also shows contamination but "significantly less pronounced" memory activation — [2601.11061](https://arxiv.org/abs/2601.11061) [Abstract from PDF; Qwen3 claim Secondary].
- Clipping bias under spurious rewards lowers policy entropy, and entropy reduction alone does not explain gains (ICLR 2026) — [2512.16912](https://arxiv.org/abs/2512.16912) [Abstract].
- Reasoning or Memorization (in arc): no new field.

### Inferences
- **How this undercuts self-play claims.** Most proposer-solver papers evaluate on MATH-500, AMC, and AIME with Qwen2.5 or Qwen3 bases, with pseudo-labels or self-consistency. On Qwen2.5-Math, even random rewards close much of the gap. A self-play gain on that stack is not evidence that the proposer's curriculum mattered unless a spurious-reward and fixed-generator control is shown. SQLM's frozen-proposer ablation and Vocabulary Dropout's flat proposer suggest much of the "self-play" gain is ordinary RL on in-domain generated problems.
- **Countdown removes two of the three confounds.** The verifier is exact, so there are no pseudo-labels, and goals are procedural, so contamination is low. Proposer collapse remains (R2, C1), and so does the base-prior question.
- **Plan for one useful round.** R-Zero at Qwen3-0.6B peaks after one iteration, and functional collapse happens by iteration 2 at 4B and 8B. A Countdown proposer should be monitored per iteration on a fixed held-out goal set, with early stopping.

### Gaps
- I found no independent reproduction of SPIRAL. Its repo has 4 issues, none about reproduction.
- I found no independent reproduction of Language Self-Play or of AZR on non-Qwen bases.
- GitHub issue screenshots with the users' actual numbers were images and were not readable. Only text replies were used.
- I did not verify the TTRL paper's exact evaluation protocol against the issue reporters' scripts.

## Key Question 4: Evaluation hygiene: seed variance and multi-seed reporting in curriculum papers

### Takeaway
Seed and evaluation variance on AIME and AMC is larger than most reported curriculum gains (in arc, from Sober Look). In the 16 primary texts I grepped this session, multi-run training statistics appear in about 6, mostly the critical or analysis papers. The headline methods (LILO, ODF, GRESO, R-Zero, TTRL, SRT, DARC, one-shot RLVR) report none that I could find. Countdown can fix this cheaply with large generated test sets.

### Cited Findings
- **Sober Look** (in arc): swings of up to 15 points on AIME24 across seeds, about K≥30 seeds needed, and claimed 1.5B gains within R1-1.5B's own variance — [2504.07086](https://arxiv.org/abs/2504.07086). New field: Raschka's April 2025 survey post quotes it that "results on small benchmarks like AIME24 are highly unstable" — [Raschka](https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training) [Summarized].
- **Explicitly no error bars:** LILO's NeurIPS checklist "[No] … unable to run the additional experiments needed to plot error bars" — [2502.12272](https://arxiv.org/abs/2502.12272) [Full].
- **Multi-run reporting present:**
  - SQLM, 3 training runs ± std — [2508.03682](https://arxiv.org/abs/2508.03682).
  - Vocabulary Dropout, 3 runs ± SE, final-iteration reporting without post hoc selection — [2604.03472](https://arxiv.org/abs/2604.03472).
  - Unlearnability, sets intersected over 3 trainings — [2605.16787](https://arxiv.org/abs/2605.16787).
  - Self-Regress, n=3 to 5 seeds with bootstrap CIs — [2606.21090](https://arxiv.org/abs/2606.21090).
  - Spurious Rewards, multiple seeds for the clipping ablations — [2506.10947](https://arxiv.org/abs/2506.10947).
  - (Census: ClosedLoopGaussian 4 seeds, Frontier ±.) [all Full]
- **No training-seed statement found** (grep for seed, runs, repeat, error bar, standard error): ODF [2504.03380](https://arxiv.org/abs/2504.03380), GRESO [2506.02177](https://arxiv.org/abs/2506.02177), R-Zero [2508.05004](https://arxiv.org/abs/2508.05004), SRT [2505.21444](https://arxiv.org/abs/2505.21444), TTRL [2504.16084](https://arxiv.org/abs/2504.16084), RLIF [2506.17219](https://arxiv.org/abs/2506.17219), Understanding self-play [2510.27072](https://arxiv.org/abs/2510.27072), DARC [2601.13761](https://arxiv.org/abs/2601.13761), and 1-shot RLVR [2504.20571](https://arxiv.org/abs/2504.20571). This is grep-level evidence [Full text, keyword search]; a seed statement phrased differently could be missed.
- **Baseline provenance:** R-Zero's Qwen3-4B-Base GSM8K baseline equals the Qwen3 tech report's 4-shot CoT number, while the method uses a zero-shot boxed protocol — [issue #30](https://github.com/Chengsong-Huang/R-Zero/issues/30). AZR results flip with the evaluation template, base vs AZR — [issue #27](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner/issues/27).
- **Small test sets in Countdown course work:** the Kai Wen CS224R report uses N=50 in-distribution test problems — [report](https://cs224r.stanford.edu/projects/pdfs/Kai%20Wen%20submission_416185414/CS224R_Final_Report.pdf) [Full].
- **The essay's tally:** few uncontrolled curriculum entries report multiple seeds or base models with variance — [Three Claims](https://lifeofresearch.com/articles/51/files/51/curriculum-three-claims-rlvr.pdf) [Full].

### Inferences
- Binomial evaluation noise alone (p≈0.5) is about ±7.1 pp SE at N=50, 3.5 at N=200, 1.6 at N=1,000, and 0.8 at N=4,096 (my arithmetic). Training-seed variance on Countdown is larger still (ClosedLoopGaussian, in census: 4-seed SD 11 to 22 points, bimodal GRPO). With 4 seeds and N≥1,000 per bucket, a 5-point curriculum effect is detectable. With 1 seed it is not.
- The GRESO and LILO style "speedup in steps to reach baseline's best" is a single-curve statistic. It is most sensitive to seed noise, because the baseline's best is a maximum over a noisy curve. Report area-under-curve or final-k-checkpoint means instead.

### Gaps
- I did not systematically count seeds across all ~150 census papers. The tally above covers only papers whose full text I read this session.

## Key Question 5: Commentary from blogs (Interconnects, Weng, Raschka, Thinking Machines, Prime Intellect, Hugging Face)

### Takeaway
None of the named blogs makes curricula a central topic. The commentary that bears on this question is about base-model dependence (Lambert on random rewards), the low information content of RL episodes (Thinking Machines), skepticism that self-improvement compounds (Lambert, Mar 2026), and practitioners quietly standardizing on zero-variance filtering (Olmo 3, INTELLECT-2/3, Open-R1). The absence is itself informative: practitioners treat difficulty filtering as plumbing, not as a research claim.

### Cited Findings
- **Interconnects, "Reinforcement learning with random rewards actually works with Qwen 2.5" (27 May 2025).** Lambert co-authored Spurious Rewards. He reports Qwen2.5-Math-7B +15.8 on MATH-500 from random rewards, absent on Llama-3.2-3B-Instruct and OLMo-2-7B. He attributes the gain to amplified code-reasoning. He recommends replicating on more model families, using random-reward baselines, and testing with and without clipping. He says TTRL-style majority vote depends on the base model's reliability. Fetch summary claim: random-reward gains "persist without GRPO clipping". This **conflicts** with the paper's v2 finding that removing clipping removes consistent random-reward gains ([2506.10947](https://arxiv.org/abs/2506.10947) [Full]). It may be a summarizer error or a pre-v2 view — [post](https://www.interconnects.ai/p/reinforcement-learning-with-random) [Summarized].
- **Interconnects, "Lossy self-improvement" (22 Mar 2026).** Self-improvement is real but "lossy" and not a fast takeoff. Humans struggle to specify the hundreds of tasks per day that agents would need, so task generation is a bottleneck. RL environments can double as evaluations. Gains on specific tasks do not imply better self-improvement — [post](https://www.interconnects.ai/p/lossy-self-improvement) [Summarized].
- **Interconnects, "What comes next with reinforcement learning" (9 Jun 2025).** Sparser rewards raise over-optimization risk, and hard problems reduce the value of parallel tries. No discussion of curricula or self-play — [post](https://www.interconnects.ai/p/what-comes-next-with-reinforcement) [Summarized].
- **Interconnects, Olmo 3 (20 Nov 2025).** OlmoRL uses "active refilling" until there is a "full batch of completions with nonzero gradients", that is, DAPO-style dynamic sampling. RLVR data was decontaminated, and Spurious Rewards is cited as motivation — [post](https://www.interconnects.ai/p/olmo-3-americas-truly-open-reasoning) [Summarized].
- **Thinking Machines, "LoRA Without Regret" (2025).** Policy gradient learns O(1) bits per episode, bounded by about log B for B advantage bins. A MATH run of about 10k problems × 32 samples is about 320k bits. R1-Zero is about 5.3M episodes. Rank-1 LoRA matches full fine-tuning for RL. A policy that never gets reward has zero advantage entropy and "won't learn anything" — [post](https://thinkingmachines.ai/blog/lora/) [Summarized].
- **Raschka, "The State of RL for LLM Reasoning" (19 Apr 2025).** Covers DAPO dynamic sampling, a small-model paper finding that mixing easy and hard problems stabilizes early training, and Sober Look's warning on AIME instability. No curricula or self-play section — [post](https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training) [Summarized].
- **Raschka, "The State of LLMs 2025" (30 Dec 2025).** Lists Olmo 3 and DeepSeek V3.2's zero-gradient filtering and active sampling among GRPO modifications. Warns about "benchmaxxing". No curriculum or self-play discussion — [post](https://magazine.sebastianraschka.com/p/state-of-llms-2025) [Summarized].
- **Lilian Weng, "Why We Think" (May 2025).** Notes the early open R1 replications (Open-R1, SimpleRL-reason, TinyZero) were "all based on Qwen models". No treatment of curricula, data selection, or self-play — [post](https://lilianweng.github.io/posts/2025-05-01-thinking/) [Summarized]. (Weng co-authored the classical ACL survey [2003.04664](https://arxiv.org/abs/2003.04664) [Secondary via essay reference list].)
- **Prime Intellect.**
  - INTELLECT-2 studies offline filtering (drop tasks too easy or hard for the base model) and online filtering (resample until the batch has non-zero advantages) as research question RQ2 — [2505.07291](https://arxiv.org/abs/2505.07291) [Secondary].
  - INTELLECT-3 uses online difficulty filtering, removing pass rates of 0 and 1 — [2512.16144](https://arxiv.org/abs/2512.16144) [Secondary].
  - The Environments Hub is (in census).
- **Hugging Face Open-R1.** The repo includes a pass-rate filtering script, with dataset names suggesting a 0.3 to 0.7 band — [open-r1 docs](https://docsearch.algolia.com/mcp/docs/repo/huggingface/open-r1) [Secondary]. Update #2 filtered by correctness, not difficulty — [update 2](https://huggingface.co/blog/open-r1/update-2) [Secondary].

### Inferences
- Practitioner consensus (Olmo 3, INTELLECT, DAPO, ScaleRL) is to filter zero-variance groups and stop at that. No widely followed blog argues that learned curricula or self-play are needed for verifiable-reward training at small scale.
- Thinking Machines' bits-per-episode bound gives a different reason for selection. If an episode carries at most about 1 bit, a group with zero variance carries 0 bits, so cutting such groups raises information per rollout. The bound says nothing about ordering.

### Gaps
- I found no Hugging Face blog post analyzing curricula or self-play, and no Prime Intellect post on curricula beyond filtering.
- I did not find a Lambert post dedicated to Absolute Zero or R-Zero. The Interconnects archive search for "self-play" returned no such post.
- Interconnects' "Recent reasoning research: GRPO tweaks, base model RL, and data curation" (31 Mar 2025) was found but not read — [post](https://www.interconnects.ai/p/papers-im-reading-base-model-rl-grpo).

## Key Question 6: Countdown-specific results published after the census

### Takeaway
I diffed an arXiv query (Countdown in abstract with RL, GRPO, or reinforcement; 45 hits, newest first) against all earlier notes. The census already holds the curriculum and selection papers. The new Countdown-mentioning papers are about optimizers, critics, and diffusion LMs, not curricula. The one new curriculum and self-play Countdown result is a student report, and it is negative.

### Cited Findings
- **Learned p(1−p) proposer on Countdown (CS224R, Kai Wen; not peer reviewed).** Setup: Qwen2.5-0.5B solver with RLOO, and a ~70k-parameter non-LM proposer over generator difficulty knobs, rewarded by p(1−p) with an entropy bonus. Results:
  - The learned curriculum is worst of four (fixed curated, uniform generated, hand-scheduled, learned): 40.5% vs 59.0% in-distribution (3 to 4 numbers).
  - Accuracy falls with curriculum training (step 25 48.9%, step 44 47.6%, step 100 40.5%).
  - The proposer's entropy goes to zero and it concentrates on one hard difficulty.
  - Raising λ to 0.1–0.3 recovers about 51%, matching uniform generation. Adding 50% curated data reaches 58.3%, matching the baseline and slightly exceeding it on pass@k.
  - All generated-problem arms trail the curated dataset, which the author attributes to distribution shift.
  - OOD 5 to 6 numbers is at the floor for every method.
  - N=50 test set, and some runs ended early due to infrastructure failures.
  
  — [report](https://cs224r.stanford.edu/projects/pdfs/Kai%20Wen%20submission_416185414/CS224R_Final_Report.pdf) [Full]. Census has a similar earlier report (Allen and Stäblein), so this is a second independent student failure of a learned Countdown proposer.
- **TPPO (Oct 2026).** Tracking-value PPO critic built from a Bayesian log-odds decomposition of prefix values. +7.0 and +8.4 over PPO on Qwen3-4B-Base and 8B-Base math aggregates. Gains also on Qwen3-4B, Qwen2.5-Math-1.5B, Qwen3.5-9B, and Countdown — [2610.16794](https://arxiv.org/abs/2610.16794) [Abstract]. *Implication:* critic quality under sparse terminal reward is where PPO on Countdown can lose to GRPO. This is a direct candidate for the reader's PPO arm.
- **HPO (May 2026).** Early sparse-reward GRPO updates are dominated by negative advantages, and per-response length normalization ties update size to length. Down-weighting negatives adaptively and using mean-length normalization gives "the largest gains in initial and most difficult configurations" on Countdown across 1.5B to 7B — [2605.30201](https://arxiv.org/abs/2605.30201) [Abstract]. *Implication:* an optimizer-side alternative to curricula for the p≈0 regime.
- **Tropical RL (Oct 2026).** Max-plus value replaces expected return so best prefix and best suffix from different rollouts can be composed. It outperforms on-policy baselines on Sokoban, Countdown, FrozenLake, and WebShop. It needs resettable deterministic environments — [2610.02478](https://arxiv.org/abs/2610.02478) [Abstract].
- **Distillation dynamics (Sep 2026).** On-policy data improves generalization to harder Countdown variants under both KL directions. Rollout policy otherwise matters less than KL direction. Llama3 and Qwen2.5 families — [2609.35259](https://arxiv.org/abs/2609.35259) [Abstract].
- **Neural Garbage Collection (Apr 2026)** trains KV-eviction decisions by outcome reward on Countdown, AMC, and AIME — [2604.18002](https://arxiv.org/abs/2604.18002) [Abstract]. Not about curricula.
- **Diffusion-LM RL papers using Countdown, not in census:** [2610.17266](https://arxiv.org/abs/2610.17266), [2608.01717](https://arxiv.org/abs/2608.01717), [2606.08501](https://arxiv.org/abs/2606.08501), [2606.04396](https://arxiv.org/abs/2606.04396), [2512.09675](https://arxiv.org/abs/2512.09675), [2510.09541](https://arxiv.org/abs/2510.09541), [2509.21474](https://arxiv.org/abs/2509.21474), [2508.13148](https://arxiv.org/abs/2508.13148), [2508.09138](https://arxiv.org/abs/2508.09138) [Title and date only, from arXiv API].
- **Community data point:** a Qwen3-4B GRPO Countdown model card claims pass@1 15.2% → 57.4% — [model card](https://featherless.ai/models/NotoriousH2/Qwen3-4B-Countdown-RLVR) [Secondary; unreviewed].

### Inferences
- Two independent student attempts (census and this one) at a learned Countdown proposer at 0.5B both failed to beat fixed data, and both failed through proposer collapse. Combined with R-Zero's 0.6B peak at iteration 1, the prior for a small-Qwen3 Countdown proposer should be "matches uniform at best, unless diversity is enforced and fixed-distribution data is mixed in".
- The "generated trails curated" observation in C1 suggests the reader should verify that the local Countdown generator's pattern distribution matches the evaluation distribution. The census already flags generator bias toward additive patterns.

### Gaps
- The arXiv query only matches "Countdown" in abstracts. Papers that mention Countdown only in the body would be missed, beyond what web search found.
- I found no 2026 Countdown paper testing self-play with a learned LLM proposer and a Qwen3 solver.

## Key Question 7: Classic curriculum-RL ancestors: which lessons transferred to LLMs

### Takeaway
The "intermediate difficulty" lesson transferred almost verbatim, and its strongest classical form (sampling for learnability) is the direct parent of LLM practice. Regret estimation, open-ended co-evolution, and learning progress over continuous parameters did not transfer well. The reasons are the strong pretrained prior, very few revisits per prompt, and noisy pseudo-verifiers.

### Cited Findings
- **Sampling For Learnability (No Regrets, Rutherford, Beukman, Willi, Lacerda, Hawes, Foerster, 2024).** UED score functions (MaxMC, positive value loss) "do not correlate with regret but with success rate". So much experience goes to mastered levels. SFL trains on p(1−p) levels, outperforms DR, PLR, and ACCEL on four binary-outcome domains, and notes SOTA UED "fail[s] to outperform Domain Randomisation" on JaxNav — [2408.15099](https://arxiv.org/abs/2408.15099) [Full]. LILO is explicitly SFL applied to LLMs (shared authors, Foerster) — [2502.12272](https://arxiv.org/abs/2502.12272) [Full].
- **Classical ancestors** [Memory unless noted]:
  - Goal GAN generates "goals of intermediate difficulty" via a success-rate band — [1705.06366](https://arxiv.org/abs/1705.06366).
  - Teacher-Student Curriculum Learning uses learning-progress bandits — [1707.00183](https://arxiv.org/abs/1707.00183).
  - POET co-evolves environment–agent pairs with a minimal criterion and transfer — [1901.01753](https://arxiv.org/abs/1901.01753).
  - ALP-GMM fits a GMM over continuous task parameters, weighted by absolute learning progress — [1910.07224](https://arxiv.org/abs/1910.07224).
  - PAIRED — [2012.02096](https://arxiv.org/abs/2012.02096).
  - PLR — [2010.03934](https://arxiv.org/abs/2010.03934).
  - Robust PLR — [2110.02439](https://arxiv.org/abs/2110.02439).
  - ACCEL — [2203.01302](https://arxiv.org/abs/2203.01302).
  - MAGELLAN (LLM-agent learning progress) is (in census).
- **LLM-side transfer evidence:**
  - Frontier Learning's ACCEL-style mutation drives its Countdown and Dice gains (in census).
  - Havrilla et al. found PLR gave no improvement over PPO for LLM reasoning — [2403.04642](https://arxiv.org/abs/2403.04642) [Secondary via LILO].
  - Census found ALP-GMM cited only once in 168 LLM papers.

### Inferences
**Paragraph for the report (my synthesis).**

The lesson that transferred is Goal GAN's and SFL's: train where the agent sometimes succeeds. In GRPO it became a near-mechanical necessity, because all-0 or all-1 groups give exactly zero gradient. It is now standard plumbing (DAPO DS, Olmo 3 active refilling, INTELLECT online filtering, ScaleRL zero-variance filtering, LILO).

Three classical lessons transferred badly:
1. **Regret proxies.** PLR and ACCEL scores, which classical work already showed track success rate rather than regret, were largely superseded by direct pass-rate statistics. LLM "regret" is usually just a binary-rollout learnability estimate.
2. **Open-ended co-evolution in the POET and PAIRED mould.** In LLM form (AZR, R-Zero, SQLM), the proposer collapses in diversity within one or two iterations unless a hard gate, external grounding, or an action-space constraint (vocabulary dropout) plays the role that POET's minimal criterion and novelty played. Without exact verifiers, pseudo-label noise compounds (R-Zero 79→63%), which classical environments never had.
3. **Learning-progress and region models over continuous parameters (ALP-GMM, Teacher-Student).** These are barely tried. Large prompt pools are rarely revisited, making per-item progress estimates thin.

The deeper reason is the prior. Classical agents start from scratch, so the curriculum shapes what is learnable at all. A pretrained LLM already solves many tasks and fails others for representational reasons ("unlearnable" sets of 17 to 30%). So the curriculum mostly decides efficiency, as ScaleRL concludes, and base-model choice dominates outcomes (spurious rewards on Qwen2.5-Math). The one classical warning that transferred intact is that domain randomization, or a uniform sampler, is a hard baseline. It holds in JaxNav, and again on Countdown (Frontier's Uniform ≈ PLR, SEC below uniform, learned proposers below uniform in two student reports).

Countdown with exact generators is the closest LLM analogue to a classical parameterized environment. It is therefore the most favorable place to test the untransferred ideas (ALP-GMM over count, magnitude, and target range; ACCEL mutation), as the census Key Question 8 also argues.

### Gaps
- Classical claims marked [Memory] were not re-read this session.
- I found no LLM paper that directly re-tests PAIRED's protagonist and antagonist regret, or POET's transfer mechanism, with ablations.
