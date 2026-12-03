# Curricula that set difficulty by construction in LLM RL: hints, partial solutions, reverse curricula, scaffolds, and decomposition (census through 7 November 2026)

## Census table and method details

### Takeaway
The field grew from a handful of papers in early 2025 to over 100 by November 2026, counting the curated list and the citing papers I triaged. Giving hints on all-fail problems and withdrawing them reliably raises pass rate on hard problems, but independent replications shrink most headline gains, and the amount attributable to the hint itself is often small once data and compute are held fixed. Among the papers I read beyond the abstract, only four have Countdown or arithmetic-game evidence, and the best of it favours a faded hint at small model size.

### Cited Findings

**Read-depth key.** `F` means I converted the full PDF to text and a helper pass extracted method, results, ablations, and appendix hyperparameters into structured notes; I read those notes and re-checked selected numbers against the text (UFT, CBRL, Provable curriculum, AdaPrefix, MFC, SMEPO, TRAPO). `P` means I read targeted sections and greps of the full text myself. `A` means abstract only. `S` means secondary (a search summary or a list). "fig" means the number was read from a figure label in extracted text and may be misaligned.

**Citation convention.** Each method has its source link in the table row and in its detail entry. Within a detail entry, an unlinked claim comes from that entry's paper. Claims about one paper made by another paper carry that other paper's link.

**Scope and search.** I used 25 arXiv keyword queries, of which at least 3 failed (the first "hint" query and the "privileged information" and "self-distillation" queries), and Semantic Scholar citation lists for [R3](https://arxiv.org/abs/2402.05808) (98 citing records), [QuestA](https://arxiv.org/abs/2507.13266) (52), and [LUFFY](https://arxiv.org/abs/2504.14945) (349). I also used web searches and the curated [Awesome-Hint-Based-RL list](https://github.com/WYRipple/Awesome-Hint-Based-RL), which accompanies a [June 2026 survey on Preprints.org](https://www.preprints.org/manuscript/202606.1050) (S, not peer-reviewed). That survey sorts methods into trajectory-based hints, scaffold-based hints, and task-level experience bases. I excluded the agent memory and skill-bank cluster from its list as out of scope.

**Abbreviations.** ID = in-domain average. "Avg6" = AIME24, AIME25, AMC, MATH-500, Minerva, Olympiad. RFT = reinforcement fine-tuning (GRPO). "Fit" rates suitability for GRPO or PPO on Tunix with vLLM on Countdown, as my judgment: H high, M medium, L low. Countdown hint names are defined under KQ6: SP(k) = first k solver steps, IN = intermediate number, SKEL = operator skeleton, FO = fewer operands.

**A. Prefix and partial-solution curricula**

| Method | What is given, by whom | Amount, fade, signal | Loss on hinted rollouts | Headline (model; benchmark) | Seeds | Fit | Read |
|---|---|---|---|---|---|---|---|
| [R3, 2402.05808](https://arxiv.org/abs/2402.05808) (in census) | Demo start states slid back | Staged | Continuation RL | Replication added below | Not noted | H | P |
| [AdaBack, 2506.18110](https://arxiv.org/abs/2506.18110) | Reference CoT prefix | Per-sample stochastic binary search on ratio; target avg reward 0.5; 10% forced ratio 0 | GRPO on continuation; masking implied, not stated | Tensor-2 GSM8k 3B: RL 0.0, SFT+RL 42.7, AdaBack 49.2 | Not stated | H | F |
| [UFT, 2505.16984](https://arxiv.org/abs/2505.16984) | Human solution prefix, 5 sentence buckets | Global cosine 0.95 to 0.05 over 300 of 500 steps, then 0 | RFT on suffix plus log-likelihood on hint tokens, weight 0.001 | Avg, Qwen-0.5B: RFT 3.25, UFT 9.45; Qwen-3B: 32.15, 30.93 | Not stated | H | F |
| [Provable curriculum, 2511.07372](https://arxiv.org/abs/2511.07372) (in census) | Teacher CoT prefix on Countdown | Cosine ratio 0.9 to 0.1, SFT weight 1 to 0 | RFT plus prefix SFT | Countdown pass@1 GRPO 5.2, hint 9.4; pass@256 66.3, 75.7 | Not established | H | P |
| [Prefix-RFT, 2507.01679](https://arxiv.org/abs/2507.01679) | DeepSeek-R1 prefix; 1 of 8 rollouts | l ~ U(low_t, 0.95), low_t cosine 0.95 to 0.05; never 0 | Prefix tokens in loss; only top 20% entropy tokens | Math-7B Avg6 RFT 45.5, LUFFY 50.1, Prefix-RFT 51.8 | Inference runs only | M | F |
| [QuestA, 2507.13266](https://arxiv.org/abs/2507.13266) | R1 solution prefix in prompt | Fixed 50% for 100 steps, then 25% for 1900 | Prompt context; GRPO with no KL | Nemotron-1.5B avg 53.14 to 63.26; no-hint control 60.44 | Not stated | H | F |
| [BREAD, 2506.17211](https://arxiv.org/abs/2506.17211) | Expert or ground-truth prefix in prompt, 10 episodes | Binary search on all-fail groups, per step | Hinted group replaces failed group; prompt context | Numina 3B GRPO .475, SFT+GRPO .537, BREAD .647 | Not stated | H | F |
| [POPE, 2601.18779](https://arxiv.org/abs/2601.18779) | Short human or oracle prefix plus "complete from here" instruction | Shortest prefix giving 1 success; fixed; no anneal; 1:1 with unguided | On-policy, prompt context | Hard set (0/128) pass@16: base 7.42, +hard 32.89, POPE 42.53 | Not stated | H | F |
| [PrefixRL, 2601.18795](https://arxiv.org/abs/2601.18795) | Prefix of own rejection-sampled correct trace | 3 cuts at 40 to 80%, 3:1 with no-prefix; no anneal | Masked; REINFORCE with group mean | AIME'25 about 12% higher pass@1 than SFT+RL; +28 at k=64 (fig) | CI over problems | H | F |
| [DAHS+BHA, 2604.07747](https://arxiv.org/abs/2604.07747) | Student-style verified teacher prefix (gpt-oss-120b) | 100 length buckets, ratio 0.9 down by 0.05 when bucket accuracy reaches about 0.637; 75% no-hint | Suffix only; DAPO | 4B AIME24 pass@1 DAPO 21.9, BHA 25.4 | Single seed (stated) | H | F |
| [PieceHint, 2604.15830](https://arxiv.org/abs/2604.15830) | Top-valued solution pieces, GPT-4 scored | Up to 3 pieces; remove one per 2 visits | Prompt context | Nemotron-1.5B 55.5 to 62.6; 7B GRPO 58.8, PieceHint 62.9 | Not stated | M | F |
| [OC-GRPO, 2607.19313](https://arxiv.org/abs/2607.19313) | Reference prefix, 5 levels | Shortest level giving a success, once or online | Importance ratio with unguided numerator | 7B P@1 GRPO 27.8, POPE* 30.3, OC-Fixed 31.7 | 3 at 7B | M | F |
| [AdaPrefix, 2607.07674](https://arxiv.org/abs/2607.07674) (in census) | Reference prefix | Secant controller to pass 0.5 with per-sample offsets; annealed to 0 | Loss mask; unnormalized advantage | Qwen3-1.7B MATH-500 GRPO 63.7, AdaPrefix 70.1 | 3 main rows | H | P |
| [MFC, 2609.13997](https://arxiv.org/abs/2609.13997) (in census) | Partial teacher trace | Monotone non-increasing per-sample frontier | Prompt hint mode | Uns-22 at 1.7B: GRPO 23.9, AdaBack 29.5, MFC 31.8 | Not found | H | P |
| [CCL, 2506.04065](https://arxiv.org/abs/2506.04065) | Human prefix on hardest third | Offline search; fixed; 3 staged bins | Prompt context | 1.5B GRPO 24.74 to 38.54 | Single run | M | F |
| [MOER, 2610.30873](https://arxiv.org/abs/2610.30873) | R1 prefix; on failure, full trace | Ratio 1 for 50 steps, cosine to 0.1 | Trust-region SFT, weight 0.2 | 7B Avg6 LUFFY 48.4, MOER 49.1 | Not found | L | F |
| [TRAPO, 2512.17636](https://arxiv.org/abs/2512.17636) | Expert prefix | Length set by return of failed rollouts | SFT on prefix in trust region, RL on suffix | Avg GRPO 50.4, LUFFY 55.5, TRAPO 56.6 | Not found | L | P |
| [Failure-Prefix, 2601.20829](https://arxiv.org/abs/2601.20829) | Own rare wrong rollout prefix on saturated problems | Prefix nearest pass 0.5; fixed | Prompt context | R1-Distill-1.5B Avg base 40.6, FP 44.5 | Single run | M | F |
| [Weak-model prefixes, 2608.27420](https://arxiv.org/abs/2608.27420) | Partial traces from a smaller model | Not read | Not read | Gains grow with k (abstract) | Not read | M | A |
| [DenoiseRL, 2605.28421](https://arxiv.org/abs/2605.28421) | Noisy failure prefixes from weak models | Noise intensity controlled | Not read | Beats on-policy baselines (abstract) | Not read | M | A |
| [RPO, 2601.19404](https://arxiv.org/abs/2601.19404) | Cached prefix; suffix only | Not read | Suffix RL | 90% less training time at 1.5B | Not read | M | A |
| [HCGRec, 2608.11980](https://arxiv.org/abs/2608.11980) | Minimal target-prefix on semantic IDs | Only when checkpoint rollouts fail | SFT on hint tokens, GRPO on suffix | Zero-advantage share from over 70% to below 20% | Not read | L | A |

**B. Stepwise and adaptive hints**

| Method | What is given, by whom | Amount, fade, signal | Loss on hinted rollouts | Headline | Seeds | Fit | Read |
|---|---|---|---|---|---|---|---|
| [StepHint, 2507.02841](https://arxiv.org/abs/2507.02841) | Teacher chain prefix at 3 levels plus full chain | All levels at once; no fade | Prefix in loss; negative advantage clipped to 0 | Instruct-7B GRPO 52.59, StepHint 57.69 | Single run | L | F |
| [GHPO, 2507.10628](https://arxiv.org/abs/2507.10628) | Human solution prefix in prompt | Escalate 0.25, 0.5, 0.75 on all-zero groups; 20-step cold start | Hinted group replaces; prompt context | 7B Numina-S GRPO .409, GHPO .442 | Single run | H | F |
| [SEELE, 2509.06923](https://arxiv.org/abs/2509.06923) | DeepSeek-V3 rewritten solution prefix | Per-sample logistic fit in 4 rounds; target 0.5 | Log-likelihood on hint, weight 0.001; rounds pooled | 3B GRPO 30.4, UFT 40.5, SEELE 42.2 | Single run | M | F |
| [G²RPO-A, 2508.13023](https://arxiv.org/abs/2508.13023) | Thinking prefix | Length scaled by reward ratio; fixed guided share | Guidance tokens in loss | MATH-500 at 1.7B GRPO 63.74, method 67.21; 0.6B loses | Single run | L | F |
| [ADHint, 2512.13095](https://arxiv.org/abs/2512.13095) | Stronger VL teacher prefix | Ratio from naive-rollout failure rate; cap 0.2 or 0.4 | Hint tokens in loss, selective masking, entropy weights | Qwen2.5-VL-7B GRPO 56.5, ADHint 58.6 | Single run | L | F |
| [Guide, 2506.13923](https://arxiv.org/abs/2506.13923) | GPT-4o tutoring hints in prompt | Only if all 8 fail; 8 more rollouts; fixed content | IS to no-hint policy; clip removed | Math-7B p@1 GRPO 49.34, Guide 51.03; p@16 67.06, 70.15 | Eval CIs only | H | F |
| [Scaf-GRPO, 2510.19807](https://arxiv.org/abs/2510.19807) | DeepSeek-R1 tiered hints | 15% exemption, then K1..S4 search on all-fail | One success replaces one failure; hinted context | Math-7B GRPO 45.2, LUFFY 46.6, Scaf 50.9 | Single run, best checkpoint | M | F |
| [HATCH, 2609.34975](https://arxiv.org/abs/2609.34975) | Self hints from reference | 4 hints on all-fail; loss weight from solve-none rate | Separate hinted groups; weighted; gradient projection | Qwen3-8B GRPO 47.58, QuestA 49.07, HiLL 49.44, HATCH 53.76 | 3, std ≤ 0.8 | M | F |
| [RGPO, 2610.07342](https://arxiv.org/abs/2610.07342) | Rationale prefix or verifier feedback, staircase per example | Up on failure, down on success, per epoch | Hinted outputs out of RL; gated SFT on original prompt | Qwen2.5-3B ID GRPO 19.7, HINT 21.8, RGPO 26.8 | Toy only | H | F |
| [ARG, 2610.11128](https://arxiv.org/abs/2610.11128) | R1 prefix in surprisal units | Shared selector over 3 levels; all-fail only | Replace failures; prefix tokens in likelihood; original prompt | 4B pass@12 GRPO 64.00, ARG 67.33; BREAD wins avg@12 | Single run | M | F |
| [SMEPO, 2605.25198](https://arxiv.org/abs/2605.25198) | Expert trace with numbers masked | Fixed | Prompt context; same RL objective | Qwen3-8B Avg GRPO 47.6, full trace 41.0, SMEPO 50.3 | Not found | H | P |
| [CBRL, 2603.18953](https://arxiv.org/abs/2603.18953) | 2 few-shot demos | Injection probability linear 0.5 to 0 | Prompt context | Puzzle24 3B GRPO 48.00, CBRL 60.67 | 3, SE | H | P |
| [Prompt scaffolding (EPS), 2609.15051](https://arxiv.org/abs/2609.15051) | Teacher rewrite of low-utility prompts | By exploration potential score | GRPO | Up to 9.7% relative (multimodal) | Not read | L | A |
| [Prior injection study, 2608.21811](https://arxiv.org/abs/2608.21811) | Text, teacher, and value priors across 11 arms | Includes cosine prefix | Varied | Hint-guided exploration, not UFT's auxiliary loss, drives gains | Paired tests | M | A |

**C. Self-generated, learned, and abstract hints**

| Method | What is given, by whom | Amount, fade, signal | Loss on hinted rollouts | Headline | Seeds | Fit | Read |
|---|---|---|---|---|---|---|---|
| [NuRL, 2509.25666](https://arxiv.org/abs/2509.25666) | Self-generated abstract cue from gold answer | Offline; only when all fail; after GRPO converges | G-1 hinted plus 1 plain in one group | Llama avg GRPO 35.87, self 37.49, o4-mini 39.31 | Not stated | M | F |
| [SAGE, 2602.03143](https://arxiv.org/abs/2602.03143) | Online self-hint at 3 levels | Lowest level with a success | Conditioned on hinted prompt | Llama GRPO 21.9, SAGE 23.9 | Not stated, best checkpoint | M | F |
| [HiPO, ICLR 2026](https://openreview.net/forum?id=rcb20pHmT1) | Initial steps of the policy's own rare success | Near-miss groups only | Hinted groups replace collapsed | Higher entropy than GRPO (summary) | Not read | H | S |
| [HiLL, 2604.00698](https://arxiv.org/abs/2604.00698) | Co-trained hinter policy | 4 candidates on all-fail; score includes reliance penalty | Conditioned on hinted prompt | Qwen2.5 GRPO 41.1, SAGE 42.3, HiLL 44.2 (baselines copied) | Not stated | L | F |
| [KnowRL, 2604.12627](https://arxiv.org/abs/2604.12627) | Minimal knowledge points from R1 | Offline subset search; fixed | Not discussed | Nemotron JustRL 68.58, KnowRL 70.08 | Not stated | L | F |
| [HINT, 2510.09388](https://arxiv.org/abs/2510.09388) | One-sentence Meta-Hint from 72B teacher | On all-fail | Gradient against original prompt plus stability weight | 3B GRPO 29.0, LUFFY 30.0, BREAD 30.4, HINT 33.8 | Not stated | M | F |
| [RLAD, 2510.02263](https://arxiv.org/abs/2510.02263) | Generated abstractions | 4 at eval; difficulty stages | Advantage zeroed on no-abstraction prompts | AIME25 no-abs DAPO 37.92, RLAD 38.04; with abs 42.45 | Not stated | L | F |
| [Hint-GRPO, 2503.23905](https://arxiv.org/abs/2503.23905) | Reference prefix as output start | Lowest of 3 ratios with a correct answer | GRPO on homogeneous group | Qwen2-VL-7B GRPO 33.92, Hint 37.60 | Not stated | H | F |
| [H2R, 2610.39934](https://arxiv.org/abs/2610.39934) | Sub-questions with answers | Always; no fade | Hinted prompt; judge reward | HiMath Qwen2.5-7B-Inst 19.57 to 34.78 (46 problems) | 3 | M | F |
| [HIPPO, 2606.29481](https://arxiv.org/abs/2606.29481) | Answer given only to build negative anchors | No fade | Hinted traces never in loss | Math avg SFT+RL 54.0, HIPPO 55.5 | Not stated | L | F |
| [LSPO, 2607.27787](https://arxiv.org/abs/2607.27787) | Transient LoRA fit to solutions; no prompt hint | Each step on cliff prompts | IS ratio; spliced successes | 16-cell avg DAPO 56.08, LSPO 59.90 | 5 paired | M | F |
| [PICO, 2610.36849](https://arxiv.org/abs/2610.36849) | Teacher-restricted joint decoding | On all-fail; dynamic top-k | IS ratio; nothing masked | 4B avg@16 GRPO 27.9, PICO 32.0 | Single run | M | F |
| [ExPO, 2507.02834](https://arxiv.org/abs/2507.02834) | Answer-conditioned self-explanations | Not read | Integrates with GRPO, DPO | Beats expert demos on MATH L5 (abstract) | Not read | M | A |
| [RAVR, 2510.25206](https://arxiv.org/abs/2510.25206) | Answer-conditioned reasoning as variational surrogate | Not read | Variational | Consistent gains (abstract) | Not read | M | A |
| [LTE, 2510.26109](https://arxiv.org/abs/2510.26109) | Own past mistakes as hints | Not read | Not read | Qwen3-8B +5.02 pass@1, +9.96 pass@k | Not read | H | A |
| [TemplateRL, 2505.15692](https://arxiv.org/abs/2505.15692) | Template library by MCTS | Online updates | Not read | +99% AIME, +41% AMC relative | Not read | M | A |
| [ICPO, 2510.26519](https://arxiv.org/abs/2510.26519) | Dataset few-shot in context | Annealed expert bonus | Reject sampling | Better than RLVR baselines (abstract) | Not read | M | A |
| [SGPO, 2606.24064](https://arxiv.org/abs/2606.24064) | Strategy text from strong model | Weight falls as competence grows | Forward-KL on unguided policy | +2.2 over strongest at Qwen2.5-7B-Instruct | Not read | M | A |
| [HDPO (hint-guided), 2606.03021](https://arxiv.org/abs/2606.03021) | Model lists candidate outlines, then selects | Part of output | Two-stage RLVR | Better diversity (abstract) | Not read | L | A |

**D. Decomposition and simplification**

| Method | What is given, by whom | Amount, fade, signal | Loss | Headline | Seeds | Fit | Read |
|---|---|---|---|---|---|---|---|
| [LADDER, 2503.00735](https://arxiv.org/abs/2503.00735) | Easier variants, self-generated | Static; depth up to 3 | Plain GRPO on variants, own numeric verifier | Llama 3B integrals base 1%, LADDER 82% | 3 runs on one setting | H | F |
| [A2D, 2602.00759](https://arxiv.org/abs/2602.00759) | RL-trained decomposer writes sub-questions | Gate on group reward | SFT on guided responses under plain question | Qwen2.5-7B GRPO 23.4, Scaf 24.1, A2D 26.5 | Single run | M | F |
| [TD-Grokking, 2606.09883](https://arxiv.org/abs/2606.09883) | Verifiable subproblems from zero-reward roots | Static mix; dynamic retires at 7/8 | Plain GRPO; no hints | AIME24 avg@8 vanilla 42.08, QuestA 47.50, Mixed 48.33 | Single run | H | F |
| [ARQ, 2602.19069](https://arxiv.org/abs/2602.19069) | Generated stepping-stone problem at inference | 1 to 3 stones | No solver training | GPT-OSS-120B 69.8 to 72.8 | Not reported | L | F |
| [DECOMP, 2602.20296](https://arxiv.org/abs/2602.20296) | Teacher subproblems, staged | Easy to hard bins | SFT only | Qwen3-4B AIME25 3.3 (SFT), 16.7 ±6.9 | 3 | L | F |
| [SCRL, 2605.22074](https://arxiv.org/abs/2605.22074) (in census) | Subproblems from reference chains | Fixed sequence ending in original | Per-subproblem normalization | Hard benches pass@64 +4.6 at 4B | Not found | H | P |
| [Cog-DRIFT, 2604.04767](https://arxiv.org/abs/2604.04767) (in census) | Multiple-choice and cloze reformulations | Adaptive easy to hard | GRPO | BMH (pass@64 0): 0 to 10.11, 8.64 | Not found | M | P |
| [Projected Distillation, 2610.27467](https://arxiv.org/abs/2610.27467) | Minimal edit of own failure into a correct solution | Refreshed each round | Diff-local DPO plus own-correct SFT | Held-out hard MATH pass@16 GRPO .205, method .354 | 3 mostly | M | F |

**E. Off-policy expert guidance as a fading curriculum**

| Method | What is given | Fade | Loss | Headline | Seeds | Fit | Read |
|---|---|---|---|---|---|---|---|
| [LUFFY, 2504.14945](https://arxiv.org/abs/2504.14945) | 1 R1 trace plus 7 on-policy per group | Implicit; never 0 | Shaping x/(x+0.1); clips removed | Avg6 RL 45.5, LUFFY 50.1 | Single, paired bootstrap | L | F |
| [SRFT, 2506.19767](https://arxiv.org/abs/2506.19767) | R1 traces, SFT plus group insertion | Entropy-gated; never 0 | SFT plus off-policy RL | Avg5 GRPO 49.3, LUFFY 55.5, SRFT 59.5 (text 59.1) | Not found | L | F |
| [ReLIFT, 2506.07527](https://arxiv.org/abs/2506.07527) | R1 trace on all-fail problems | Buffer of 64, SFT step; rarer over time | Interleaved SFT | Overall RL 46.9, LUFFY 50.9, ReLIFT 52.6 | Not found | M | F |
| [CHORD, 2508.11408](https://arxiv.org/abs/2508.11408) | Separate SFT set | SFT weight 0.9 to 0.05, or fixed 0.1 with token weights | Token weight p(1-p) | Qwen2.5-7B-Inst AIME25 GRPO 8.54, CHORD-ϕ 17.2 | Not found | M | F |
| [HPT, 2509.04419](https://arxiv.org/abs/2509.04419) | Full trace when pass rate is at most 0 or 2/8 | Share falls; not to 0 | SFT or RL per question | Math-7B GRPO 43.1, LUFFY 49.8, HPT 52.7 | Not found | M | F |
| [MENTOR, 2510.04140](https://arxiv.org/abs/2510.04140) | Live expert at high-entropy tokens | Weight cosine 1 to 0 over 120 steps | Positive-only advantage for mixed | Qwen2.5-7B RL 42.8, QuestA 44.1, MENTOR 46.7 | Not found | L | F |
| [SFT-then-RL audit, 2604.23747](https://arxiv.org/abs/2604.23747) | Same R1 traces | 100% then 0 | SFT then GRPO | Avg6 corrected 57.0 ±0.3; LUFFY reproduced 46.3 | 3 | H | F |
| [ReGFT, 2603.01223](https://arxiv.org/abs/2603.01223) | First 80% of human solution, pre-RL | Zero during RL | SFT on verified self-trajectories | AIME24 DAPO 67.1, ReGFT+DAPO 70.0 | Not found | M | F |
| [GATS, 2609.37898](https://arxiv.org/abs/2609.37898) | Teacher logits (agents) | Gap-adaptive; exactly 0 | L_GRPO + λ OPD | 1.5B to 7B GRPO 52.97, fixed OPD 39.11, GATS 64.84 | 1 training run | M | F |
| [Adaptive Expert Guidance, 2610.06019](https://arxiv.org/abs/2610.06019) | Expert acts in blocks of 100 (not LLM) | Learned share to 0 | PPO on learner blocks | DMC steps to bar PPO 10.1M, ours 4.8M | 5 | M | F |
| [GA-GRPO theory, 2610.06861](https://arxiv.org/abs/2610.06861) | Thought patterns | λ* decays like 1/T | Mixture | Treat as unreliable | 5 on analysis | L | F |
| [AMPO, 2510.02227](https://arxiv.org/abs/2510.02227) | Multiple teachers when failing | Guidance on demand | Not read | +4.3% math, +12.2% OOD | Not read | L | A |
| [HAPO, 2603.11321](https://arxiv.org/abs/2603.11321) | Teacher trace replaces worst rollout | Beta-Binomial gate, annealed threshold | Not read | Improves three mixed methods | Not read | M | A |
| [SCOPE, 2602.24110](https://arxiv.org/abs/2602.24110) | Step-wise correction at first error | Not read | Not read | Diversity +13.5%; math 46.6% | Not read | M | A |
| [FEST, 2605.15012](https://arxiv.org/abs/2605.15012) | 128 random demos | Decaying SFT weight | SFT plus on-policy | Matches full-data baselines | Not read | H | A |
| [SORT, 2605.11505](https://arxiv.org/abs/2605.11505) | Plan from reference, on all-wrong | Not read | Repair update weighted by plan effect | Largest gains on weak models | Not read | M | A |
| [MInTRL, 2609.12419](https://arxiv.org/abs/2609.12419) | Short suffix corrections by a judge | Sparse; peak at moderate intensity | Advantage regression, no IS | Beats baselines (abstract) | Not read | M | A |
| [PIVOT, 2610.40576](https://arxiv.org/abs/2610.40576) | Teacher corrections inserted in rollouts | Not read | RLVR plus KL on segments | Logic avg@8 19.5 to 35.6 | Not found | M | P |
| [MENTOR (pedagogical), 2610.13594](https://arxiv.org/abs/2610.13594) | Live diagnosis prompts | Not read | GRPO plug-in | Up to 78.3% relative on Llama 3B | Not read | L | A |

**F. Privileged self-distillation (hint-conditioned teacher, adjacent family, not exhaustive)**

| Method | Idea | Result | Read |
|---|---|---|---|
| [OPSD, 2601.18734](https://arxiv.org/abs/2601.18734) | Same model sees solution as teacher, student sees only question | Better token efficiency than RL (abstract) | A |
| [HDPO, 2603.23871](https://arxiv.org/abs/2603.23871) | Privileged self-distillation on cliff prompts | Pass@4 +0.8 to 1.1 at Math-1.5B | A |
| [PAINT, 2604.26573](https://arxiv.org/abs/2604.26573) | Masks solution by rollout overlap | Avg@12 +2.9 over GRPO at 8B | A |
| [AntiSD, 2605.11609](https://arxiv.org/abs/2605.11609) | Ascends student-teacher divergence | Up to +11.5 points | A |
| [Rethinking OPSD, 2607.05184](https://arxiv.org/abs/2607.05184) | Negative result on thinking models | Up to 17% relative avg@16 drop | A |
| [PS-OPSD, 2608.01589](https://arxiv.org/abs/2608.01589) | Structured guidance instead of solutions | Best question-only accuracy among those compared | A |
| [OP²SD, 2608.09228](https://arxiv.org/abs/2608.09228) | Reference from a different problem | Competitive with OPSD | A |
| [Self-teacher context, 2609.25623](https://arxiv.org/abs/2609.25623) | Named strategy, framing, category, answer-only | Best contexts +1.4, +1.6 over full solution; answer-only within 0.2 | A |
| [Fin-SD, 2610.36082](https://arxiv.org/abs/2610.36082) | Hint at first wrong step | Generic feedback matches the full +3.03 gain | A |
| [SWE-Ladder, 2610.33667](https://arxiv.org/abs/2610.33667) | Stage-specific privileged evidence | Pass@1 9.6 to 16.4; reversed order 11.4 | A |
| [HHD, 2605.11556](https://arxiv.org/abs/2605.11556) | Hindsight hints from own failed rollouts | +8% on SWE-bench Verified | A |

**G. Classic ancestors (one line each, A)**
- [Florensa et al. 2017](https://arxiv.org/abs/1707.05300): reverse curriculum generation for sparse goal-reaching tasks, without expert demonstrations or shaping.
- [Backplay 2018](https://arxiv.org/abs/1807.06919): start near the end of a single demonstration and move the start backward.
- [Salimans and Chen 2018](https://arxiv.org/abs/1812.03381): Montezuma's Revenge from one demonstration by resetting to demonstration states and maximizing reward directly.
- [STaR 2022](https://arxiv.org/abs/2203.14465): iterative bootstrapping from the model's own correct rationales.

**Method details: fields not in the table.** Each entry gives pitfalls, replication, and the Countdown mapping with cost. Unlinked claims come from the paper linked in the heading.

*A. Prefix curricula*

- **[R3](https://arxiv.org/abs/2402.05808) (in census; adds replication).** On GSM8k 1B/3B, R3 41.5/74.2 vs AdaBack 39.2/73.3; on DeepScaleR 6.6/9.6 vs 9.0/10.6 — [AdaBack](https://arxiv.org/abs/2506.18110). On parity it reaches only 0.8 test reward after more than 16,000 iterations, same source. In UFT's Table 8 multi-dataset average, Qwen-1.5B R3 is 18.65 vs RFT 16.08 and UFT 22.23, and Qwen-3B is 28.02 vs 32.15 and 30.93 — [UFT](https://arxiv.org/abs/2505.16984). Uniform hint lengths are said to cause collapse at test time, same source. Countdown: staged SP(k) with k falling, the simplest arm. Fit H.
- **[AdaBack](https://arxiv.org/abs/2506.18110).** Signal: average group reward per sample against tau = 0.5; a sweep of tau on GSM8k converged to indistinguishable final results. Pitfalls: no gains on Llama 3.2 3B-Instruct on MATH or on Qwen2.5-1.5B on GSM8k, which the authors attribute to pretraining exposure. Rarely seen samples fall back on global moving averages. Random token cuts lose to step boundaries when delimiters exist. Replication: own R3 comparison on GSM8k 3B is R3 74.2, AdaBack 73.3, and AdaBack wins on DeepScaleR (10.6 vs 9.6). [MFC](https://arxiv.org/abs/2609.13997) reruns it: 45.8 vs GRPO 44.3 on Qwen3-1.7B and 32.8 vs 31.3 on 0.6B. Countdown: SP(k) with ratio k/(n-1), which is coarse because n is 3 to 6. Per-prompt state is wasted on a 100K pool, so track per (n, pattern) bucket. Cost: no extra rollouts. Compute reported at about 80,000 A100 GPU-hours including development.
- **[UFT](https://arxiv.org/abs/2505.16984).** This is one of the few papers with Countdown as a main task. Ablations on Qwen2.5-0.5B Countdown: hint weight 0.0005, 0.001, 0.002 gives 46.09, 50.39, 59.95; on 3B 77.93, 75.59, 78.22. Hint phase of 200, 300, 400 steps gives 52.15, 50.39, 50.00. Pitfalls: at Qwen2.5-1.5B Countdown RFT and UFT tie at 71.48% (Table 7). Table 8 averages over models trained on three datasets, so its Countdown column (Qwen-1.5B RFT 27.86, R3 23.57, UFT 24.54; 3B 34.08, 27.12, 31.38) mixes non-Countdown training. In that same table, Llama-3.2-1B RFT is 0.00 and UFT 17.87, and SFT alone reaches 13.41. Replication: [Prefix-RFT](https://arxiv.org/abs/2507.01679) gets 44.2 vs RFT 45.5, below RFT, whereas [SEELE](https://arxiv.org/abs/2509.06923) finds it the best prior method (40.5 vs GRPO 30.4). [The prior-injection study](https://arxiv.org/abs/2608.21811) attributes gains to hint exploration rather than the auxiliary loss. Countdown: already mapped; adopt with Tunix prefix masking plus an optional small likelihood term. Cost: rollouts start mid-solution so steps are faster.
- **[Provable curriculum](https://arxiv.org/abs/2511.07372) (in census; adds the missing Countdown numbers).** Qwen2.5-1.5B-Instruct LoRA, GRPO KL 1e-3, 8 generations, 1600 steps, train 327,680 and test 1,024 Countdown instances, reward 1 / 0.1 / 0. Table 1 pass@1 / @16 / @256, Avg, Level 4 (Hard), Level 5 (OOD): base 0.3 / 11.3 / 50.7, 18.5, 4.2, 0.8. GRPO 5.2 / 37.8 / 66.3, 36.0, 11.9, 3.8. Depth-increasing 9.4 / 42.8 / 70.6, 40.5, 14.3, 5.2. Hint-decreasing 9.4 / 43.6 / 75.7, 42.6, 22.6, 9.4. Pitfalls: the E2H run used 7 GPUs and the others 4. The ratio floor is 0.1, not 0. Error bars with multiple trials appear for the synthetic task; I did not find training seeds for the Countdown table.
- **[Prefix-RFT](https://arxiv.org/abs/2507.01679).** Pitfalls: variants with more prefix tokens overfit demo length. Multiple prefixes per problem are counterproductive. SFT learning rates cause collapse. On hard problems SFT still leads: final avg@16 RFT 0.01, Prefix-RFT 0.14, SFT 0.23. Masking ablation: freeze prefix 45.4 (equal to RFT 45.5) and context-only 33.8. Replication: reported 51.8 vs [MOER's rerun](https://arxiv.org/abs/2610.30873) 44.3, below RL. [PICO](https://arxiv.org/abs/2610.36849) gets 25.5 vs GRPO 27.9 at Qwen3-4B. [AdaPrefix](https://arxiv.org/abs/2607.07674) gets 67.4 vs GRPO 63.7 on MATH-500. Countdown: needs token-level entropy at the prefix, which is inconvenient, and short hints leave few tokens. Fit M.
- **[QuestA](https://arxiv.org/abs/2507.13266).** Pitfalls: the same data without hints gives 60.44 vs 63.26, so most of the +10.1 over base comes from RL on hard-filtered data. Partial-25 is about as hard as no hint (3,155 vs 3,812 problems at 0/8). A 50% hint held for all 2000 steps gives 60.26. Replication: [HATCH](https://arxiv.org/abs/2609.34975) 49.07 vs GRPO 47.58 at Qwen3-8B. [RGPO](https://arxiv.org/abs/2610.07342) 19.5 vs 19.7. [MENTOR](https://arxiv.org/abs/2510.04140) +1.3, +0.8, -1.6. Countdown: SP(1) of 3 or 4 steps, then SP(0). Cost: data preparation only.
- **[BREAD](https://arxiv.org/abs/2506.17211).** Signal: the group outcome after binary search. Pitfalls: assumes a strong expert. The student may fail even with the full solution. [BHA](https://arxiv.org/abs/2604.07747) reports that BREAD retains long hints and its transfer stagnates. Replication: [ARG](https://arxiv.org/abs/2610.11128) has BREAD best on avg@12. [OC-GRPO](https://arxiv.org/abs/2607.19313) has BREAD* 22.7 vs GRPO 23.5 at 3B. [HINT](https://arxiv.org/abs/2510.09388) ties GRPO at 39.9 for 7B. Countdown: binary search over at most 4 levels is cheap; rollouts are short. Fit H.
- **[POPE](https://arxiv.org/abs/2601.18779).** Pitfalls: mixing easy problems plateaus hard-set pass@32 ("ray interference"). Oracle-solution SFT collapses hard pass@1 to 2.00. Transfer depends on overlap: a no-restate instruction lowers unguided pass@32. The authors could not train [LUFFY](https://arxiv.org/abs/2504.14945) stably on these problems. Replication: POPE* in [OC-GRPO](https://arxiv.org/abs/2607.19313) has 30.3 vs GRPO 27.8 at 7B and 17.9 vs 17.6 at 1.5B. Countdown: pre-mine the shortest SP(k) that yields a success, once per bucket. Note that in the reader's setup, hard buckets (n = 5, 6) are the natural target. Fit H.
- **[PrefixRL](https://arxiv.org/abs/2601.18795).** Pitfalls: SFT on off-policy data collapses entropy to about 0.01. Importance-weighted off-policy RL had gradient spikes and reward collapse. Cross-family prefixes are asymmetric. Replication: [OC-GRPO](https://arxiv.org/abs/2607.19313) finds -7.2% vs GRPO at 1.5B and calls transfer capacity-dependent. [AdaPrefix](https://arxiv.org/abs/2607.07674) finds 65.4 vs GRPO 63.7. Countdown: prefixes from the model's own correct traces avoid solver-style mismatch; rejection sampling is cheap at short length. Fit H.
- **[DAHS+BHA](https://arxiv.org/abs/2604.07747).** Pitfalls: always hinting is worst (AIME24 pass@1 8.7 vs 13.2). 14% of questions solved with a hint become permanently broken in annealing. Non-aligned teacher hints cost about 6.6 points of pass@2048. Llama-3.2-1B gains only at large k. Answer exposure in prefixes was not audited. 78 of 996 teacher solutions shared an error with the student. Replication: none external. Countdown: bucket by n and pattern; dropout 0.75 is directly copyable. Fit H.
- **[PieceHint](https://arxiv.org/abs/2604.15830).** Pitfalls: requires an LLM oracle. Excludes zero-success problems. Internal inconsistencies: StepHint 58.8 in Table 5 vs 60.4 in Table 2. Nemotron AIME24 base 44.0 here vs 61.77 in QuestA. Countdown: "pieces" map to SP or IN, but a value score is not needed when a solver exists. Fit M.
- **[OC-GRPO](https://arxiv.org/abs/2607.19313).** Pitfalls: on hard problems p/q is near 0, so positive credit is suppressed; at 3B and 1.5B it solves fewer training problems than guided baselines (3B train P@1 1.3 vs POPE* 6.1). P@16 gains are small (51.4 vs 49.6). Variance bound grows with guidance length. Countdown: needs per-token probabilities under the unhinted prompt, doubling teacher-forced passes. Fit M.
- **[AdaPrefix](https://arxiv.org/abs/2607.07674) (in census; adds seeds and ablations).** 3 seeds on the main rows with per-seed spread ≤1.2 pp, others single-seed. Target tau ablation on DeepMath-hold: 0.125 gives 41.9, 0.25 44.7, 0.50 48.2, 0.75 45.1. Binary vs secant 46.8 vs 48.2. Off-policy vs reference prefix 46.2 vs 48.2. Std-normalized vs unnormalized advantage 44.1 vs 48.2. No annealing 44.8 vs delayed 48.2. Global decay 36.8, base-only 45.3, base + offsets 48.2. Group size 4, 8, 16: 43.6, 48.2, 48.7. Replication: its GRPO, PrefixRL, Prefix-RFT columns are reruns on one FLOPs budget. The tau result holds at a matched budget, but in a single-seed ablation. Countdown: this is the closest recipe, implemented in data preparation plus a loss mask. Fit H.
- **[MFC](https://arxiv.org/abs/2609.13997) (in census; adds numbers).** Qwen3-1.7B nine-benchmark average: base 36.8, GRPO on 2k 44.3, Mixture 45.2, AdaBack 45.8, MFC 47.3; SFT full trace on the same 128 problems 39.8. At 0.6B: GRPO 31.3, Mixture 30.6, AdaBack 32.8, MFC 34.0. It states that staged reverse curricula can drop sharply at stage transitions and degrade earlier skill. Countdown: monotone per-bucket frontier. Fit H.
- **[CCL](https://arxiv.org/abs/2506.04065).** Pitfalls: retaining hard problems 26.36, discarding them 37.46, adapting with hints 38.54 at 1.5B, so hints add only +1.08 over discarding. 7B gains +0.40. AMC23 fell at 7B. Countdown: static search is cheap, but on a 100K pool, per-problem offline search is expensive at 16 samples each. Fit M.
- **[MOER](https://arxiv.org/abs/2610.30873) and [TRAPO](https://arxiv.org/abs/2512.17636).** MOER pitfalls: without rollback guidance collapses; margin over LUFFY is 0.7; baseline rows are copied from LUFFY. TRAPO's own table shows plain SFT added to micro-group sampling collapses to about 32 (the ablation row is partly cut off in my extraction), and MOER's rerun of TRAPO collapsed to 2.0. Countdown: both require an off-policy loss on the prefix; low priority. Fit L.
- **[Failure-Prefix](https://arxiv.org/abs/2601.20829).** This inverts hinting: it makes saturated problems harder. Result 44.5 vs Full MATH GRPO 40.9, but Medium data alone reaches 44.0 and 44.4 with a length limit. Pitfalls: mixing with unsaturated data dilutes (42.3); models adhere less to correct prefixes. Countdown: useful for saturated n = 3 buckets, with wrong prefixes taken from model rollouts. Fit M.

*B. Stepwise and adaptive hints*

- **[StepHint](https://arxiv.org/abs/2507.02841).** Claimed clipping benefit has no ablation. Replication: [ADHint](https://arxiv.org/abs/2512.13095) reruns on vision-language models give 25.6 vs GRPO 56.5 at Qwen2.5-VL-7B and 49.8 vs 50.0 on text. Math-7B comparisons in the original use public checkpoints. Fit L, since all-level mixing inflates cost and adds off-policy tokens.
- **[GHPO](https://arxiv.org/abs/2507.10628).** Pitfalls: about 60% of minibatch problems still need hints late in training. GRPO-CL hurt some benchmarks. Replication: [RGPO](https://arxiv.org/abs/2610.07342) 19.7, equal to GRPO. [ADHint](https://arxiv.org/abs/2512.13095) 51.8 vs GRPO 56.5 on VL. Countdown: map 0.25, 0.5, 0.75 to SP levels on all-zero groups. Fit H.
- **[SEELE](https://arxiv.org/abs/2509.06923).** Pitfalls: text claim about rounds is contradicted by its Table 2. Early fit noise. No dedicated unhinted rollouts. Countdown: a logistic fit over 4 levels is overkill when k takes few values; use a tracker per bucket. Fit M.
- **[G²RPO-A](https://arxiv.org/abs/2508.13023).** Pitfalls: all-rollouts-guided hurts math (MATH500 45.95 vs 52.05 at 1.7B). Results are highly sensitive to length (54.20 to 69.80 vs 62.00 with no guidance). Several cells lose to GRPO, and fixed 3,072 tokens beat adaptive on 1.7B. Fit L.
- **[ADHint](https://arxiv.org/abs/2512.13095).** Reported cost: 52.8 vs 41.3 s/step. Time-annealed ratio causes late entropy rise. Pooled groups collapse naive reward. More hint hurts (0.6 cap 56.2 vs 0.2 cap 58.6). Mostly multimodal. Fit L for Countdown.
- **[Guide](https://arxiv.org/abs/2506.13923).** Pitfalls: hints always on give 40.97 vs 51.03. Clipping or a wrong IS denominator diverges at about 50 steps. Theorem requires unguided success probability above zero. Guide-PPO is specified, not evaluated. Replication: [Scaf-GRPO](https://arxiv.org/abs/2510.19807) tests the same ratio with clipping and gets 47.3 vs 50.9. Countdown: hints such as IN or a hint at the level of the first operation; IS needs teacher-forced probabilities under the plain prompt. Fit H for GRPO and notable for PPO.
- **[Scaf-GRPO](https://arxiv.org/abs/2510.19807).** Pitfalls: no exemption period 46.2 vs 50.9. Replication: [SAGE](https://arxiv.org/abs/2602.03143) reruns are equal to or below GRPO (21.5 vs 21.9, 41.0 vs 41.1, 68.5 vs 68.7) with GPT-5.2 hints. Time cost 1.5x GRPO per SAGE. Countdown: tiers map to pattern hint, then IN, then SP(1). Up to 12 extra sequential generations are affordable at Countdown lengths. Fit M.
- **[HATCH](https://arxiv.org/abs/2609.34975).** Key result: hinted and original gradients are nearly orthogonal (60 to 110 degrees). Fixed weighting 44.96 falls below GRPO 47.58. Bigger external hinter does not help (48.80). Answer leakage is not discussed. Countdown: adopt the weight-on-solve-none idea rather than self-hints, since a solver supplies exact hints. Fit M.
- **[RGPO](https://arxiv.org/abs/2610.07342).** Simulation: hard test no-hint accuracy after RL under the hint 0.4, RGPO 99.5 ±0.2. 24-Points on Qwen2.5-VL-7B: solver traces 40.00, verifier feedback only 36.67, MM-HELIX 33.33; no GRPO baseline. Pitfalls: requires verifier-gated acceptance; shortcut outputs with a full hint. Baselines may be copied from HINT. Countdown: the verifier-feedback variant needs no solver and directly transfers to Countdown (wrong use of a number, distance to target). Fit H.
- **[ARG](https://arxiv.org/abs/2610.11128).** Pitfalls: reference insertion 56.67 vs GRPO 64.00. Margin over BREAD is one question out of 150. SFT and OPSD checkpoints were picked on evaluation benchmarks. Fit M.
- **[SMEPO](https://arxiv.org/abs/2605.25198).** Ablation on Qwen3-8B Avg: full trace 41.0, 75% prefix 46.1, 50% 44.7, 25% 47.1, random word mask 39.1, mask final only 43.2, mask answer uses 48.0, SMEPO 50.3. Countdown: it maps cleanly to SKEL by masking the numbers in a solver equation; this is the leakage-safe way to present a full route. Fit H.
- **[CBRL](https://arxiv.org/abs/2603.18953).** Results: Puzzle24 Qwen2.5-3B-Instruct GRPO 48.00 ±1.00 to 60.67 ±0.88; Llama-3.2-3B 20.67 ±0.67 to 22.00 ±0.00; with RLOO 23.00 to 66.00 ±1.73. Pitfalls: RLOO results fell on ARC-1D (-2.3) and Manipulate Matrix (-7.0). Initial probability shows an inverted V on ARC-1D (0.26 at 0, 0.31 at 0.5, 0.23 at 1.0). Countdown: lowest-cost test; two worked examples per prompt, no per-problem hint, linear 0.5 to 0. Fit H.

*C. Self-generated, learned, and abstract hints*

- **[NuRL](https://arxiv.org/abs/2509.25666).** Pitfalls: hints without the trigger fall below GRPO. Answer hints reward-hack (Llama 27.6 vs 58.0 fig). Leakage prevention is a prompt instruction only. Replication: [Cog-DRIFT](https://arxiv.org/abs/2604.04767) NuRL Abstract 7.73 on BMH vs GRPO 6.37 at Qwen3-4B. Countdown: a verifiable self-hint could be "the target is reached via IN", but an abstract cue is not obviously useful for search over expressions. Fit M.
- **[SAGE](https://arxiv.org/abs/2602.03143).** Never-solved prompts: Llama 56.9 base, 40.2 GRPO, 30.0 SAGE. Off-policy re-scoring 56.5 vs 59.2. Latency 2.3x GRPO. Offline self-hints 55.4 vs online 58.3. External GPT-5 hints 56.5. Best-checkpoint selection on test benchmarks. Replication: [ARG](https://arxiv.org/abs/2610.11128) at 4B has SAGE 62.67 vs GRPO 64.00, and at 8B 66.00 vs 62.67. Its Table 1 is reused verbatim by [HiLL](https://arxiv.org/abs/2604.00698). Fit M.
- **[HiPO](https://openreview.net/forum?id=rcb20pHmT1).** S only, from a [notes page](https://en.papernotes.org/ICLR2026/llm_reasoning/hipo_self-hint_policy_optimization_for_rlvr/): hints from near-miss successes; off-policy hints from top base-model trajectories did worse. Countdown: cheap on near-miss groups, no solver required. Fit H.
- **[HiLL](https://arxiv.org/abs/2604.00698).** Cost 2.6 to 3.8x GRPO wall-clock. Without transfer weighting hints grow longer and reliance climbs. Fit L: a second policy.
- **[KnowRL](https://arxiv.org/abs/2604.12627).** Training zero-correct 41.21% to 13.00%. Pitfalls: without entropy scheduling 68.61 vs JustRL 68.58, and no no-KP control. KP selection used test benchmarks. Fit L.
- **[HINT](https://arxiv.org/abs/2510.09388).** Pitfalls: slow initial convergence. Meta-hints alone reach 32.2 at 3B, so the stabilization weight adds 1.6. Answer-hint baselines show low trust-region fraction. Countdown: a one-sentence cue is hard to write for arithmetic search. Fit M.
- **[RLAD](https://arxiv.org/abs/2510.02263).** Pass@k: DAPO k=1,16,256 is 0.37, 0.65, 0.82; RLAD at matched compute 0.41, 0.71, 0.87. Claimed 44% over DAPO is not supported by Table 2 (best +27%). Most generator and solver combinations gain nothing. Single-model proposal lost the ability during RL. Leakage check: abstraction alone yields 0 accuracy over 16 samples. Fit L.
- **[Hint-GRPO](https://arxiv.org/abs/2503.23905).** Pitfalls: query-side hint 43.91 vs GRPO 44.59; output-side hint 48.78. Ratios 0.5 and 0.75 hurt. Replication: [ADHint](https://arxiv.org/abs/2512.13095) mostly below GRPO on VL and 53.4 vs 50.0 on text. Countdown: an assistant-side prefix is a natural fit. Fit H.
- **[H2R](https://arxiv.org/abs/2610.39934).** Pitfalls: random-hint control has no gain, unordered about half. Error propagation from wrong sub-answers. Reporting inconsistencies. Test set of 46 problems. Countdown: IN as a sub-answer directly maps; no fade tested. Fit M.
- **[HIPPO](https://arxiv.org/abs/2606.29481).** Useful as evidence: answer injection produces rationalized traces with more coupled errors. Fit L.
- **[LSPO](https://arxiv.org/abs/2607.27787).** Converts about 43% of 10,864 cliff groups, per-rollout pass 5.8%. Peak-vs-peak comparison; one model. Cost not quantified; a transient LoRA fit per step would be heavy in Tunix. Fit M to L.
- **[PICO](https://arxiv.org/abs/2610.36849).** Rescues about 80% of all-fail questions at 4B. Sampling directly from the teacher 33.8 vs 37.2. Overhead +54% per step and a teacher forward pass per token. In vLLM this needs custom decoding. Fit M to L.

*D. Decomposition and simplification*

- **[LADDER](https://arxiv.org/abs/2503.00735).** Pitfalls: about 8% of variants effectively unsolvable, many harder than the parent. Depth 3 trivial. Reward hacking through trivial outputs needed filters. Static schedule. Countdown: variants come for free as FO; exact solver checks replace numeric verification. Fit H.
- **[A2D](https://arxiv.org/abs/2602.00759).** Ablation: hint left in training context 31.0, near GRPO 30.4; without selection and diversity prompt 28.9. Coarse hints help pass@k, fine hints pass@1. On OMATH-Hard A2D 1.8 < base 2.1 < GRPO 2.9. Replication within: LUFFY and Scaf-GRPO reruns use A2D's decomposer. Fit M.
- **[TD-Grokking](https://arxiv.org/abs/2606.09883).** Sub-only recovers 77/507 roots but lowers AIME24 below base (40.42 vs 42.08). Root and child accuracy correlate weakly (Pearson 0.23 to 0.27). Dynamic saves 34.8% tokens. Countdown: subproblems are smaller Countdown instances; keep originals in the mix. Fit H.
- **[ARQ](https://arxiv.org/abs/2602.19069).** Inference only. Decomposition prompts (Least-to-Most 64.2, Plan-and-Solve 60.7) hurt a strong long-reasoning model below 69.8. Stones are not verified. Fit L.
- **[DECOMP](https://arxiv.org/abs/2602.20296).** SFT only. Error bars overlap most gains. Fit L.
- **[SCRL](https://arxiv.org/abs/2605.22074) (in census; adds pass@k).** +3.7 pass@1 and +4.6 pass@64 on AIME24, AIME25, IMO-Bench at Qwen3-4B-Base, per its abstract. Countdown: a chained-step rollout with per-step advantage is an unusual but promising way to use IN. Fit H.
- **[Cog-DRIFT](https://arxiv.org/abs/2604.04767) (in census; adds zero-pass).** BMH (all pass@64 = 0): Qwen3-4B zero-shot 0.0, GRPO 6.37, NuRL Abstract 7.73, NuRL Prefix 6.51, Cog-DRIFT 10.11. Llama 0.0, 0.0, 1.38, 1.04, 8.64. Countdown: multiple-choice among candidate expressions is cheap but changes the task. Fit M.
- **[Projected Distillation](https://arxiv.org/abs/2610.27467).** Training-seed spread on MATH-500 is 0.749, 0.311, 0.688. A 32B projector corrects only 9.2% of failures. Bigger edits reduce retention (0.916 to 0.807; gold 0.744). Fit M.

*E. Off-policy guidance*

- **[LUFFY](https://arxiv.org/abs/2504.14945).** Pitfalls: on LLaMA 13.2 is below the official Instruct 17.1, and it needed an easy subset. Without shaping entropy collapses faster. See the replication table under KQ5. Countdown: requires a full trace; a solver equation is a very short "trace", so the weight mechanics may not transfer. Fit L.
- **[SRFT](https://arxiv.org/abs/2506.19767).** Replication: [HPT's implementation](https://arxiv.org/abs/2509.04419) gets 44.2, with AIME24 18.4 vs 35.3 claimed, and [CHORD](https://arxiv.org/abs/2508.11408) 73.6 vs RL 77.1 on tool use. Its SFT baseline is under-tuned by about 5.5 points per [the audit](https://arxiv.org/abs/2604.23747). HPT states the official code is not public. Fit L.
- **[ReLIFT](https://arxiv.org/abs/2506.07527).** SFT after every step collapses (23.8). Uniform every-8-steps 49.1. On LLaMA it is below Instruct. Replication: [audit](https://arxiv.org/abs/2604.23747) 48.8, [PICO](https://arxiv.org/abs/2610.36849) 23.2 vs GRPO 27.9 at 4B. Countdown: cheap interleaved SFT on all-fail problems with solver equations. Fit M.
- **[CHORD](https://arxiv.org/abs/2508.11408).** Fixed weights fail to beat RL. Style drift: 6,081 vs 659 tokens. Base models absorb mixed data better than instruct models. Weak model Qwen2.5-3B-Instruct: base AIME24 4.8, pure RL 7.0, CHORD-ϕ 7.9. Fit M.
- **[HPT](https://arxiv.org/abs/2509.04419).** Offline ablation: SFT on all-fail 41.9, SFT plus off-policy 40.3, off-policy only 38.1. Gate 0 best. Exclusive solves on MATH-500 +58 / -15 vs GRPO. Fit M: the simplest SFT-on-failure design.
- **[MENTOR](https://arxiv.org/abs/2510.04140).** Fixed weight 1 no better than GRPO on AIME24. Needs a live same-vocabulary expert. Fit L.
- **[Audit](https://arxiv.org/abs/2604.23747).** See KQ5. Fit H as a control arm.
- **[ReGFT](https://arxiv.org/abs/2603.01223).** Hints newly unlock 5.85% of problems and remove 3.61%. Fit M.
- **[GATS](https://arxiv.org/abs/2609.37898).** Teacher minus student gap vs OPD gain: +41.3 gives +14.1; -9.9 gives -20.8. One training run per method. Fit M.
- **[Adaptive Expert Guidance](https://arxiv.org/abs/2610.06019).** PPO; a price term is needed for withdrawal; c_E = 0 leaves the share above 0 on 13 of 25 tasks. Fit M: a design idea only, not LLM.
- **[GA-GRPO](https://arxiv.org/abs/2610.06861).** Inconsistent numbers (55.8 vs 60.8), an algebra step dropped, an appendix that does not exist. Do not use its numbers.

### Inferences
- Roughly speaking, the field has converged on one recipe: identify all-fail groups, add the shortest help that creates at least one success, keep hint tokens out of the loss, keep a share of no-hint prompts, and withdraw to zero. AdaPrefix and BHA are the closest full implementations.
- On a task with an exact solver, the expensive parts of this literature (teacher models, hint writers, leakage checks) largely disappear. That shifts the comparison to which hint form and which withdrawal rule, and away from hint quality.

### Gaps
- Abstract-only rows do not give me seeds or loss details. "Not found" means a targeted search of the extract or text failed, not proof of absence.
- The field is too large to read in full: many hint-adjacent on-policy distillation papers from mid-2026 onward appear only in the Semantic Scholar list and were not triaged.
- I did not read the Preprints.org survey beyond its abstract.

## Key Question 1: What is provided, how much, and how is it annealed?

### Takeaway
Provided help ranges along a spectrum from a full trace, to a solution prefix, to a stepwise hint, to an abstract cue, to a simpler problem. Per-problem or bucket-level controllers targeting about 50% pass rate are the most-supported schedule, with evidence that withdrawal to zero matters.

### Cited Findings
**Forms of help**
- Reference prefix in the prompt: [QuestA](https://arxiv.org/abs/2507.13266), [GHPO](https://arxiv.org/abs/2507.10628), [BREAD](https://arxiv.org/abs/2506.17211), [POPE](https://arxiv.org/abs/2601.18779).
- Prefix at the start of the response: [Hint-GRPO](https://arxiv.org/abs/2503.23905), [ADHint](https://arxiv.org/abs/2512.13095), [ARG](https://arxiv.org/abs/2610.11128).
- Pieces other than a prefix: [PieceHint](https://arxiv.org/abs/2604.15830) uses top-valued pieces. [SMEPO](https://arxiv.org/abs/2605.25198) masks numbers in a full trace.
- Abstract cues: [NuRL](https://arxiv.org/abs/2509.25666), [HINT](https://arxiv.org/abs/2510.09388), [Guide](https://arxiv.org/abs/2506.13923).
- Few-shot demos: [CBRL](https://arxiv.org/abs/2603.18953). Own mistakes: [LTE](https://arxiv.org/abs/2510.26109).
- Subproblems and easier variants: [LADDER](https://arxiv.org/abs/2503.00735), [TD-Grokking](https://arxiv.org/abs/2606.09883).

**Critical-segment evidence**
- Accuracy against prefix ratio is S-shaped: about 0 until a critical fraction, then rising to about 1 — [SEELE](https://arxiv.org/abs/2509.06923). A flat then jump pattern is also reported — [KnowRL](https://arxiv.org/abs/2604.12627).
- A 25% prefix is nearly as hard as no hint — [QuestA](https://arxiv.org/abs/2507.13266). This implies a global ratio can stay in a dead zone for most of training.

**Schedules**
- Fixed-schedule anneals: [UFT](https://arxiv.org/abs/2505.16984) (cosine, reaches 0), [Prefix-RFT](https://arxiv.org/abs/2507.01679) (never 0), [QuestA](https://arxiv.org/abs/2507.13266) (2 stages).
- Adaptive on pass rate with a target: [AdaBack](https://arxiv.org/abs/2506.18110), [SEELE](https://arxiv.org/abs/2509.06923), [AdaPrefix](https://arxiv.org/abs/2607.07674), [BHA](https://arxiv.org/abs/2604.07747). All aim near 0.5, though BHA's bucket rule uses about 0.637.
- Per-problem minimal search on failure: [BREAD](https://arxiv.org/abs/2506.17211), [POPE](https://arxiv.org/abs/2601.18779), [Scaf-GRPO](https://arxiv.org/abs/2510.19807), [SAGE](https://arxiv.org/abs/2602.03143).
- Per-example staircase: [RGPO](https://arxiv.org/abs/2610.07342). Monotone frontier: [MFC](https://arxiv.org/abs/2609.13997).
- Reward-ratio scaling is unstable: results are "highly sensitive" to length, and no schedule consistently wins — [G²RPO-A](https://arxiv.org/abs/2508.13023).

**Withdrawal evidence**
- Hints always on: 40.97 vs 51.03 for fail-only — [Guide](https://arxiv.org/abs/2506.13923). 8.7 vs 13.2 pass@1 — [BHA](https://arxiv.org/abs/2604.07747). Below plain GRPO without a trigger — [NuRL](https://arxiv.org/abs/2509.25666).
- Decaying the expert weight 1 to 0 beats fixed settings — [MENTOR](https://arxiv.org/abs/2510.04140). Never-withdrawn teacher logits fall below plain GRPO (39.11 vs 52.97) — [GATS](https://arxiv.org/abs/2609.37898).
- Delayed annealing 48.2 vs no annealing 44.8 — [AdaPrefix](https://arxiv.org/abs/2607.07674). Contrary evidence: extending to a no-hint stage gave no significant benefit — [QuestA](https://arxiv.org/abs/2507.13266). No curriculum at all is claimed unnecessary — [POPE](https://arxiv.org/abs/2601.18779).
- Withdrawing has a cost: 14% of hint-solved questions were permanently lost — [BHA](https://arxiv.org/abs/2604.07747).

### Inferences
- A 50% target is well supported by several sweeps ([AdaPrefix](https://arxiv.org/abs/2607.07674), [SEELE](https://arxiv.org/abs/2509.06923)), though [AdaBack](https://arxiv.org/abs/2506.18110) found tau barely matters on GSM8k. The same [Arcus](https://arxiv.org/abs/2609.38018) caveat noted in the census applies: this target is partly a GRPO artifact.
- A short, discrete hint ladder is likely enough on Countdown because the number of useful levels is small (n-1 steps at most).

### Gaps
- No head-to-head of annealing rules with multiple seeds beyond [AdaPrefix](https://arxiv.org/abs/2607.07674)'s single-seed ablations.
- I found no evidence on how much of a Countdown solution corresponds to the "critical segment".

## Key Question 2: How are hinted rollouts treated in the loss, and is there train-test mismatch?

### Takeaway
There is no consensus. Keeping hint tokens out of the loss and training on hinted context works in many papers, but three papers argue this optimizes the wrong objective, and their fix (importance correction or re-conditioning on the original prompt) has mixed results.

### Cited Findings
**The five treatments**
- Hint is context, on-policy ratio under the hinted prompt, no correction: [QuestA](https://arxiv.org/abs/2507.13266), [GHPO](https://arxiv.org/abs/2507.10628), [POPE](https://arxiv.org/abs/2601.18779), [Scaf-GRPO](https://arxiv.org/abs/2510.19807), [SAGE](https://arxiv.org/abs/2602.03143), [HiLL](https://arxiv.org/abs/2604.00698), [HATCH](https://arxiv.org/abs/2609.34975).
- Prefix masked, assistant-side: [PrefixRL](https://arxiv.org/abs/2601.18795), [BHA](https://arxiv.org/abs/2604.07747), [AdaPrefix](https://arxiv.org/abs/2607.07674).
- Hint tokens receive some gradient: [UFT](https://arxiv.org/abs/2505.16984) and [SEELE](https://arxiv.org/abs/2509.06923) (small log-likelihood), [Prefix-RFT](https://arxiv.org/abs/2507.01679) (top-entropy tokens), [StepHint](https://arxiv.org/abs/2507.02841) (positive only), [G²RPO-A](https://arxiv.org/abs/2508.13023) (all), [ADHint](https://arxiv.org/abs/2512.13095) (selective).
- Correction to the no-hint policy: [Guide](https://arxiv.org/abs/2506.13923) (ratio with clip removed), [OC-GRPO](https://arxiv.org/abs/2607.19313) (ratio with clip), [HINT](https://arxiv.org/abs/2510.09388) (gradient on original prompt plus stability weight).
- Hinted output re-conditioned on the original prompt and trained by SFT: [RGPO](https://arxiv.org/abs/2610.07342), [A2D](https://arxiv.org/abs/2602.00759).

**Direct conflicts**
- Off-policy re-scoring hurts: [SAGE](https://arxiv.org/abs/2602.03143) 56.5 vs 59.2. [Scaf-GRPO](https://arxiv.org/abs/2510.19807) 47.3 vs 50.9, with clipping retained.
- Off-policy correction helps: [Guide](https://arxiv.org/abs/2506.13923) needs the clip removed, or training diverges at about 50 steps. Removing the IS ratio costs 1.9 points in [PICO](https://arxiv.org/abs/2610.36849) (35.3 vs 37.2). [OC-GRPO](https://arxiv.org/abs/2607.19313) reports reward collapse without correction.
- Masking: freeze prefix equals plain RL (45.4 vs 45.5), and prefix-as-context-only gives 33.8 — [Prefix-RFT](https://arxiv.org/abs/2507.01679). Yet masked and in-prompt methods report gains — [POPE](https://arxiv.org/abs/2601.18779), [PrefixRL](https://arxiv.org/abs/2601.18795), [BHA](https://arxiv.org/abs/2604.07747).
- Leaving the hint context in training hurts: [A2D](https://arxiv.org/abs/2602.00759) 31.0 vs 35.4, with GRPO 30.4.
- Query-side hints underperform: 43.91 vs 48.78 for output-side — [Hint-GRPO](https://arxiv.org/abs/2503.23905).

**Grouping**
- Mixing hinted with unhinted rollouts: mixing lowers the chance of a non-degenerate group — [SAGE](https://arxiv.org/abs/2602.03143). Pooled advantages make the model lose no-hint ability — [ADHint](https://arxiv.org/abs/2512.13095). [NuRL](https://arxiv.org/abs/2509.25666) and [Guide](https://arxiv.org/abs/2506.13923) do mix.

**Mismatch evidence**
- Hinted and original gradients are nearly orthogonal (60 to 110 degrees) — [HATCH](https://arxiv.org/abs/2609.34975).
- Simulation: RL under hinted context reaches 0.4% on hard test problems, against 99.5 for hint-gated SFT on the plain prompt — [RGPO](https://arxiv.org/abs/2610.07342).
- Masking does not change what the model conditions on, and existing guided methods optimize a different objective — [OC-GRPO](https://arxiv.org/abs/2607.19313).
- Back-generalization is observed: RL trained with prefixes improves no-prefix accuracy — [PrefixRL](https://arxiv.org/abs/2601.18795). Transfer depends on overlap between guided and unguided behavior — [POPE](https://arxiv.org/abs/2601.18779).
- Transfer is "sign-indeterminate" in general — [MFC](https://arxiv.org/abs/2609.13997) (in the census). Capacity-dependent at small model size — [OC-GRPO](https://arxiv.org/abs/2607.19313).

### Inferences
- The gap between the "on-policy under hint" and "correct to no-hint" camps is unresolved because no paper runs [Guide](https://arxiv.org/abs/2506.13923)'s unclipped ratio against [Scaf-GRPO](https://arxiv.org/abs/2510.19807) or [SAGE](https://arxiv.org/abs/2602.03143)'s on-policy design on one setup.
- For PPO on Tunix, the choice also defines the critic state. An in-prompt hint gives a well-defined state and a separate value function. A masked prefix leaves the critic to value a mid-solution state.

### Gaps
- I found no LLM paper that evaluates a hint curriculum with a learned critic. [Guide](https://arxiv.org/abs/2506.13923) specifies Guide-PPO but does not run it, and [Adaptive Expert Guidance](https://arxiv.org/abs/2610.06019) is not an LLM study.

## Key Question 3: Results, gains on zero-advantage problems, and pass@k

### Takeaway
Hints raise success on hard training problems substantially, but benchmark gains are usually 1 to 5 points over GRPO. Pass@k improves in several papers, while a few find it falls below the base model at very large k. Most papers do not report it.

### Cited Findings
**Zero-advantage problems (definitions differ, so numbers are not comparable across papers)**

| Paper | Set definition | Result |
|---|---|---|
| [POPE](https://arxiv.org/abs/2601.18779) | 0/128 at 32k budget | Pass@16 base 7.42, hard-only 32.89, POPE 42.53 |
| [OC-GRPO](https://arxiv.org/abs/2607.19313) | 595 problems at 0/64, 7B, 3 seeds | Train P@1/P@16: base 0.7/4.7, GRPO 1.0/7.0, POPE* 6.8/13.2, OC-Fixed 6.2/14.8 |
| [MFC](https://arxiv.org/abs/2609.13997) | Held-out Uns-22 at 1.7B | Base 0.6, GRPO 23.9, Mixture 25.6, AdaBack 29.5, MFC 31.8 |
| [Cog-DRIFT](https://arxiv.org/abs/2604.04767) | BMH (pass@64 = 0) | Qwen3-4B GRPO 6.37, NuRL Abstract 7.73, method 10.11; Llama GRPO 0.0, method 8.64 |
| [BHA](https://arxiv.org/abs/2604.07747) | Training, under DAPO | 39.7% unsolved under DAPO; below 5% among hinted |
| [SAGE](https://arxiv.org/abs/2602.03143) | Never correct during run | Llama 56.9 base, 40.2 GRPO, 30.0 SAGE |
| [KnowRL](https://arxiv.org/abs/2604.12627) | Training zero-correct of 8 | 41.21% to 13.00% |
| [TD-Grokking](https://arxiv.org/abs/2606.09883) | 507 roots at zero, sub-only | 77 recovered (15.2%) |
| [LSPO](https://arxiv.org/abs/2607.27787) | Cliff groups, all 16 fail | 43% converted |
| [PICO](https://arxiv.org/abs/2610.36849) | All-fail training questions | About 80% rescued at 4B |
| [Prefix-RFT](https://arxiv.org/abs/2507.01679) | 256 hard | Final avg@16 RFT 0.01, method 0.14, SFT 0.23 |
| [Projected Distillation](https://arxiv.org/abs/2610.27467) | Held-out hard MATH | Pass@16 base .150, GRPO .205, method .354 |
| [ReGFT](https://arxiv.org/abs/2603.01223) | OmniMath coverage at 64 samples | 5.85% solved only with hint; 3.61% only without |

- GRPO barely moves true capability gain: each model converts about 25% of its unsolved set, with self-distillation dominating — [Guide](https://arxiv.org/abs/2506.13923).

**Pass@k**
- Countdown: pass@1 5.2 to 9.4 and pass@256 66.3 to 75.7 for hint-decreasing, with base 50.7 at k=256 — [Provable curriculum](https://arxiv.org/abs/2511.07372).
- Prefix-RFT p@2048 AIME24 base 86.67, RFT 90.00, LUFFY 90.00, method 96.67, and AIME25 70.00, 70.00, 70.0, 76.67 — [Prefix-RFT](https://arxiv.org/abs/2507.01679).
- Gap widens with k: +18 at k=8 and +28 at k=64 — [PrefixRL](https://arxiv.org/abs/2601.18795) (fig). Pass@32 +9.2 average — [MENTOR](https://arxiv.org/abs/2510.04140).
- Teacher-guided curricula: pass@256 +9.8 — [Boundary-aware](https://arxiv.org/abs/2606.22317) (A, in census).
- GPQA pass@1024 63.6 to 69.7 with self hints — [NuRL](https://arxiv.org/abs/2509.25666) (fig).
- Small or no improvement: OC-GRPO P@16 51.4 vs GRPO 49.6, with OmniMath slightly negative — [OC-GRPO](https://arxiv.org/abs/2607.19313).
- Falls below base: BHA at 1.7B AIME24 p@2048 70.0 vs base 76.7 and DAPO 66.7. Llama-1B AIME25 p@2048 26.7 vs base 56.7 and DAPO 23.3. MATH500 p@128 falls from 95.4 to 72-73 for RL methods — [BHA](https://arxiv.org/abs/2604.07747).
- No pass@k reported in [UFT](https://arxiv.org/abs/2505.16984), [BREAD](https://arxiv.org/abs/2506.17211), [GHPO](https://arxiv.org/abs/2507.10628), [SEELE](https://arxiv.org/abs/2509.06923), [G²RPO-A](https://arxiv.org/abs/2508.13023), [SAGE](https://arxiv.org/abs/2602.03143), [HiLL](https://arxiv.org/abs/2604.00698), [HINT](https://arxiv.org/abs/2510.09388), or [KnowRL](https://arxiv.org/abs/2604.12627).

**Direct Countdown and arithmetic-game evidence**
- Countdown: [Provable curriculum](https://arxiv.org/abs/2511.07372) above. [UFT](https://arxiv.org/abs/2505.16984): tie at Qwen2.5-1.5B (71.48 each), Llama-3.2-1B from RFT 0.00 to UFT 17.87 in the multi-dataset average.
- Puzzle24: [CBRL](https://arxiv.org/abs/2603.18953), GRPO 48.00 to 60.67 at Qwen2.5-3B-Instruct.
- 24-Points: [RGPO](https://arxiv.org/abs/2610.07342), Qwen2.5-VL-7B, 40.00 with solver traces, 36.67 with verifier feedback only. No GRPO baseline.

### Inferences
- The Countdown evidence is consistent: hint fading helps small and weak models, and it helps most on hard levels (Level 4 at 11.9 vs 22.6). The Qwen2.5-1.5B tie in UFT versus the gain in Provable curriculum, on the same base model, likely reflects different setups (different step counts and hint implementation). I cannot confirm this.
- Pass@k gains at moderate k are more common than at very large k, consistent with hints adding some capacity but not expanding it beyond base-model coverage. BHA's Llama-1B result is the clearest counterexample.

### Gaps
- No paper reports pass@k on Countdown for more than one hint schedule.
- No paper I found compares pass@1 on zero-pass problems held out from the hint data across more than two hint families.

## Key Question 4: Pitfalls

### Takeaway
The recurring failures are hint dependence, more help producing worse transfer, entropy collapse from any imitation on hint tokens, answer leakage, and hints that benefit only small models.

### Cited Findings
**More hint, worse transfer**
- Ratio caps: 0.6 vs 0.2 — [ADHint](https://arxiv.org/abs/2512.13095). Ratios 0.5 and 0.75 hurt — [Hint-GRPO](https://arxiv.org/abs/2503.23905). All rollouts guided on math falls below none — [G²RPO-A](https://arxiv.org/abs/2508.13023).
- Reference insertion below GRPO: 56.67 vs 64.00 — [ARG](https://arxiv.org/abs/2610.11128). Full expert trace 41.0 vs 47.6 — [SMEPO](https://arxiv.org/abs/2605.25198).
- Without a transfer penalty, hints get longer and reliance grows — [HiLL](https://arxiv.org/abs/2604.00698).
- Exception: oracle sub-answers help steadily — [H2R](https://arxiv.org/abs/2610.39934).

**Hint dependence and distribution shift**
- Early hints cost: no exemption period 46.2 vs 50.9 — [Scaf-GRPO](https://arxiv.org/abs/2510.19807). Retaining hints in train and test shows loss of exploration after about 100 steps — [A2D](https://arxiv.org/abs/2602.00759). Hints at all prompts lose to fail-only hints — [NuRL](https://arxiv.org/abs/2509.25666).
- Ten percent forced no-hint samples were needed to close the gap — [AdaBack](https://arxiv.org/abs/2506.18110). Seventy-five percent no-hint prompts were used in [BHA](https://arxiv.org/abs/2604.07747).
- Decoding mismatch can also matter: train at T=1.0 and 16k vs eval at T=0.6 and up to 38,912 tokens — [TD-Grokking](https://arxiv.org/abs/2606.09883).
- Subproblem-only training lowers benchmarks below base — [TD-Grokking](https://arxiv.org/abs/2606.09883). Root and child accuracy correlate only 0.23 to 0.27 — same source.

**Entropy**
- SFT on oracle solutions or off-policy data collapses entropy — [POPE](https://arxiv.org/abs/2601.18779), [PrefixRL](https://arxiv.org/abs/2601.18795) (about 0.01). Mixed-policy GRPO without shaping collapses faster — [LUFFY](https://arxiv.org/abs/2504.14945).
- Time-annealed hint ratio raises entropy late, and removing the consistency weight collapses it — [ADHint](https://arxiv.org/abs/2512.13095).
- Entropy bonus or higher clipping leads to explosion with no solvability gain — [POPE](https://arxiv.org/abs/2601.18779).
- The entropy schedule can matter as much as the hint: 68.61 vs 70.08 — [KnowRL](https://arxiv.org/abs/2604.12627).

**Answer leakage**
- Hints containing the answer are reward-hacked: 27.6 vs 58.0 — [NuRL](https://arxiv.org/abs/2509.25666) (fig). Shortcuts and chance-level no-hint accuracy in simulation — [RGPO](https://arxiv.org/abs/2610.07342).
- Checks range from a prompt instruction only ([NuRL](https://arxiv.org/abs/2509.25666), [SAGE](https://arxiv.org/abs/2602.03143), [HINT](https://arxiv.org/abs/2510.09388)) to invalidating leaking hints ([HiLL](https://arxiv.org/abs/2604.00698)), reviewer checks ([KnowRL](https://arxiv.org/abs/2604.12627)), a no-problem test of 0 accuracy over 16 samples ([RLAD](https://arxiv.org/abs/2510.02263)), and systematic numeric masking ([SMEPO](https://arxiv.org/abs/2605.25198)).
- Without a hard reward gate, 34.2% of incorrect responses score at least 3 of 5 — [H2R](https://arxiv.org/abs/2610.39934).
- Answer injection produces rationalized traces with coupled errors — [HIPPO](https://arxiv.org/abs/2606.29481).
- Not audited: final-answer exposure in prefixes — [BHA](https://arxiv.org/abs/2604.07747).

**Who benefits**
- Weak models absorb expert data poorly — [CHORD](https://arxiv.org/abs/2508.11408). Instruct models destabilize more than base — same.
- Strong models gain little: Qwen +0.79 — [NuRL](https://arxiv.org/abs/2509.25666). AdaBack no gain on instruct models — [AdaBack](https://arxiv.org/abs/2506.18110).
- Guided baselines fall below GRPO at small scale — [OC-GRPO](https://arxiv.org/abs/2607.19313). Privileged self-distillation hurts thinking models, with up to a 17% relative drop — [Rethinking OPSD](https://arxiv.org/abs/2607.05184).
- Model family matters: [ReGFT](https://arxiv.org/abs/2603.01223) chose Qwen3 because it found Qwen2.5 sensitive to spurious rewards.

**Benchmark and method quality**
- An in-domain slice anti-correlates with cross-domain transfer (Spearman -0.74), so best-checkpoint selection can mislead — [Prior injection](https://arxiv.org/abs/2608.21811) (A).
- Best-checkpoint selection on test benchmarks: [SAGE](https://arxiv.org/abs/2602.03143), [LSPO](https://arxiv.org/abs/2607.27787). The ablation-based KP selection is done on the test benchmarks — [KnowRL](https://arxiv.org/abs/2604.12627).

**Generated-hint quality**
- Teacher errors: 7.8% of teacher solutions share an error with the student — [BHA](https://arxiv.org/abs/2604.07747). Corrupted hint lines drop pass@100 from 0.569 to 0.331, same source. Random or irrelevant hints do not help — [H2R](https://arxiv.org/abs/2610.39934), [ARQ](https://arxiv.org/abs/2602.19069).
- Conflict: a o4-mini teacher hint beats self hints in [NuRL](https://arxiv.org/abs/2509.25666), while online self hints beat GPT-5 hints in [SAGE](https://arxiv.org/abs/2602.03143) (58.3 vs 56.5).
- Generic feedback matched a targeted critique's entire gain — [Fin-SD](https://arxiv.org/abs/2610.36082) (A). Reference from a different problem remains competitive — [OP²SD](https://arxiv.org/abs/2608.09228) (A).

### Inferences
- The last two findings suggest that some "hint" gains are from where supervision is applied or from context-induced behavior, rather than from hint content. A random-hint control arm is cheap and rarely run.

### Gaps
- Few papers quantify how often models copy a hint verbatim during evaluation-like rollouts.
- I found no analysis of hint dependence on a task with a known exact solution distribution.

## Key Question 5: Replication status

### Takeaway
Independent replications exist for several methods and usually find smaller gains. Bugs in common SFT pipelines have weakened mixed-policy comparisons, and many baseline rows are copied between papers. Training-seed variance is reported in fewer than ten of the sixty or so papers read beyond abstract.

### Cited Findings
**LUFFY on Qwen2.5-Math-7B and OpenR1-46k**

| Source | AIME24 | AIME25 | AMC | MATH500 | Minerva | Olympiad | Avg6 |
|---|---|---|---|---|---|---|---|
| [LUFFY paper](https://arxiv.org/abs/2504.14945) | 29.4 | 23.1 | 65.6 | 87.6 | 37.5 | 57.2 | 50.1 |
| [ReLIFT rerun](https://arxiv.org/abs/2506.07527) | 27.3 | 23.0 | 63.5 | 85.6 | n/a | 53.8 | overall with MMLU-Pro 50.9 |
| [HPT rerun](https://arxiv.org/abs/2509.04419) | 26.1 | 21.8 | 66.2 | 88.4 | 41.9 | 54.1 | 49.8 |
| [MOER rerun](https://arxiv.org/abs/2610.30873) | 28.5 | 21.6 | 61.0 | 86.4 | 40.4 | 52.4 | 48.4 |
| [Audit rerun](https://arxiv.org/abs/2604.23747) | 25.0 | 16.9 | 64.2 | 85.2 | 35.7 | 50.8 | 46.3 |

- Corrected SFT-then-RL on the same setup: 40.4 / 29.8 / 73.2 / 92.0 / 43.9 / 62.8, Avg6 57.0 ±0.3 — [Audit](https://arxiv.org/abs/2604.23747).
- On other setups: LUFFY equals plain RL at 42.8 — [MENTOR](https://arxiv.org/abs/2510.04140). Below base on Llama (14.7 vs 17.8) and Qwen3 (60.6 vs 65.8) — [SAGE](https://arxiv.org/abs/2602.03143). Above GRPO on all three models — [HINT](https://arxiv.org/abs/2510.09388). Could not be trained stably on hard problems — [POPE](https://arxiv.org/abs/2601.18779). Collapsed on Instruct models — [MOER](https://arxiv.org/abs/2610.30873).

**The audit of mixed-policy methods** — [2604.23747](https://arxiv.org/abs/2604.23747)
- A DeepSpeed CPU-offload bug drops all but the first micro-batch gradient, and a loss-averaging bug affects OpenRLHF and early verl. SFT on Math-7B goes from 48.3 ±0.8 buggy to 54.0 ±0.2 fixed.
- On LLaMA-3.1-8B, SFT-then-RL 43.7 ±0.2 exceeds HPT 21.5 and LUFFY 14.4.
- Caveats stated or evident: math only, no mixed-policy stage on a correct SFT checkpoint, and its RL recipe differs (asymmetric clip).
- Hard-problem hybrids are still competitive: [POPE](https://arxiv.org/abs/2601.18779) reports warm-start SFT collapses entropy, so the finding does not settle the question for zero-pass problems.

**Other reruns**
- QuestA: 49.07 vs GRPO 47.58 at Qwen3-8B, 37.01 vs 36.43 at 1.7B, 6.07 vs 5.39 at Llama-1B — [HATCH](https://arxiv.org/abs/2609.34975). 19.5 vs GRPO 19.7 — [RGPO](https://arxiv.org/abs/2610.07342). +1.3, +0.8, -1.6 — [MENTOR](https://arxiv.org/abs/2510.04140). AIME24 avg@8 47.50 vs vanilla 42.08 — [TD-Grokking](https://arxiv.org/abs/2606.09883).
- POPE, PrefixRL, BREAD at 7B / 3B / 1.5B avg P@1: GRPO 27.8 / 23.5 / 17.6, POPE* 30.3 / 24.0 / 17.9, PrefixRL* 28.4 / 23.4 / 16.4, BREAD* 29.5 / 22.7 / 17.5 — [OC-GRPO](https://arxiv.org/abs/2607.19313). The 7B row is 3 seeds; the others 1.
- SFT comparison in the original Prefix-RFT table: UFT 44.2 — [Prefix-RFT](https://arxiv.org/abs/2507.01679); vs [SEELE](https://arxiv.org/abs/2509.06923) where UFT is the best prior. These are different data and models.
- Prefix-RFT: 44.3 (below RL 45.5) — [MOER](https://arxiv.org/abs/2610.30873). 25.5 vs GRPO 27.9 — [PICO](https://arxiv.org/abs/2610.36849). 67.4 vs GRPO 63.7 on MATH-500 — [AdaPrefix](https://arxiv.org/abs/2607.07674).
- StepHint and GHPO: below GRPO on vision-language backbones; on text Qwen2.5-Math-7B, LUFFY 52.5, StepHint 49.8, GHPO 53.5, HintGRPO 53.4, vs GRPO 50.0 — [ADHint](https://arxiv.org/abs/2512.13095).
- Scaf-GRPO: no gain over GRPO on three models — [SAGE](https://arxiv.org/abs/2602.03143), against the original's +5.7 — [Scaf-GRPO](https://arxiv.org/abs/2510.19807).
- SRFT: 44.2 vs claimed 59.1 on different metric sets, with AIME24 18.4 vs 35.3 — [HPT](https://arxiv.org/abs/2509.04419).
- SAGE: 62.67 below GRPO 64.00 at Qwen3-4B, 66.00 above 62.67 at 8B — [ARG](https://arxiv.org/abs/2610.11128).
- TRAPO: collapsed to 2.0 in a rerun with 4 of 8 rollouts off-policy — [MOER](https://arxiv.org/abs/2610.30873).
- AdaBack: 45.8 vs GRPO 44.3, and 32.8 vs 31.3 — [MFC](https://arxiv.org/abs/2609.13997).

**Contamination of the literature**
- Copied baselines: SAGE's Table 1 is reused by [HiLL](https://arxiv.org/abs/2604.00698), and partly by [H2R](https://arxiv.org/abs/2610.39934). [MOER](https://arxiv.org/abs/2610.30873) copies LUFFY's SFT and RL rows.
- Base model scores disagree: Nemotron-1.5B AIME24 61.77 in [QuestA](https://arxiv.org/abs/2507.13266) and 44.0 in [PieceHint](https://arxiv.org/abs/2604.15830).
- [H2R](https://arxiv.org/abs/2610.39934) lists SAGE on Qwen3 AIME24 at 25.1, while [SAGE](https://arxiv.org/abs/2602.03143) reports 58.1.
- Stated claims not supported by tables: the 44% for [RLAD](https://arxiv.org/abs/2510.02263), and the rounds claim in [SEELE](https://arxiv.org/abs/2509.06923).

**Seeds**
- Multi-seed training: [HATCH](https://arxiv.org/abs/2609.34975) 3, [LSPO](https://arxiv.org/abs/2607.27787) 5 paired, [OC-GRPO](https://arxiv.org/abs/2607.19313) 3 at 7B, [AdaPrefix](https://arxiv.org/abs/2607.07674) 3 on main rows, [CBRL](https://arxiv.org/abs/2603.18953) 3, [H2R](https://arxiv.org/abs/2610.39934) 3, [DECOMP](https://arxiv.org/abs/2602.20296) 3, [Audit](https://arxiv.org/abs/2604.23747) 3 for its own runs, [Projected Distillation](https://arxiv.org/abs/2610.27467) 3.
- Variance can dwarf effects: three training seeds of one recipe scored 0.749, 0.311, 0.688 on MATH-500 — [Projected Distillation](https://arxiv.org/abs/2610.27467). The census notes GRPO on Countdown can be bimodal — [ClosedLoopGaussian](https://arxiv.org/abs/2610.39056).

### Inferences
- Few methods survive independent replication with a clear gain over GRPO. QuestA's rerun gains range from -1.6 ([MENTOR](https://arxiv.org/abs/2510.04140), LLaMA) to +5.4 on one AIME metric ([TD-Grokking](https://arxiv.org/abs/2606.09883)), and most sit within 2 points of GRPO. BREAD and POPE sit modestly above GRPO at 7B and near it at small size. AdaBack replicates by about 1.5 points. I would not rely on a single reported gain.
- The audit means any claim "beats SFT-then-RL" from before late 2025 should be discounted for papers using the affected pipelines.

### Gaps
- No preregistered comparison of hint methods exists, as far as I found. I found no GitHub reproduction reports for QuestA or other hint methods.
- Replication on Countdown specifically is absent, other than [Provable curriculum](https://arxiv.org/abs/2511.07372) using a [UFT](https://arxiv.org/abs/2505.16984)-style implementation.

## Key Question 6: Cost and fit for GRPO or PPO on Tunix with vLLM on Countdown

### Takeaway
Countdown's solver turns this literature into a low-cost experiment. A solver-step prefix and a reduced-operand instance coincide, and an intermediate number is a weaker form of the same help, so a bucket-level adaptive prefix schedule withdrawn to zero is the first thing to try. The main risks are style mismatch between solver traces and model reasoning, and small hint ladders.

### Cited Findings
- Evidence directly on point: [Provable curriculum](https://arxiv.org/abs/2511.07372), [UFT](https://arxiv.org/abs/2505.16984), [CBRL](https://arxiv.org/abs/2603.18953), and [RGPO](https://arxiv.org/abs/2610.07342), as listed in KQ3.
- Non-aligned hints cost about 6.6 points of pass@2048 with pass@1 unchanged — [BHA](https://arxiv.org/abs/2604.07747). Solver-trace scaffolds worked on 24-Points in [RGPO](https://arxiv.org/abs/2610.07342).
- Masking numbers while keeping structure improved results over full traces and prefixes — [SMEPO](https://arxiv.org/abs/2605.25198).
- Verifier-only feedback reached 36.67 on 24-Points — [RGPO](https://arxiv.org/abs/2610.07342).
- Rollouts decoding only the continuation allow more passes on the data at the same FLOPs — [AdaPrefix](https://arxiv.org/abs/2607.07674), [PrefixRL](https://arxiv.org/abs/2601.18795).
- Repository note: the `cb373bb` commit in this repo says the vLLM prefix cache is off by default because rollouts that hit it lose the end of the prompt. The `5d805f2` commit sets 100k training goals and 512 prompts per step.

### Inferences
**Natural hint forms (my mapping, none tested on Countdown except a prefix form)**
- **SP(k)**: reveal the first k solver steps, for example "25 + 5 = 30". After k steps, the remainder is a Countdown instance with the same target on a reduced multiset (two operands merged into their result), so SP(k) is exactly a smaller instance. Revealing all n-1 steps is the full answer, so cap k at n-2.
- **IN**: state a reachable intermediate number, for example "you can reach 30", without saying how. This is a subgoal, closest to [H2R](https://arxiv.org/abs/2610.39934) and [SCRL](https://arxiv.org/abs/2605.22074).
- **SKEL**: the operator skeleton with numbers removed, "( _ + _ ) * _ - _", the [SMEPO](https://arxiv.org/abs/2605.25198) idea inverted for a task where numbers are the search.
- **FO**: a smaller instance built by merging operands (identical to SP) or by dropping operands and recomputing the target (a different, easier problem), the [LADDER](https://arxiv.org/abs/2503.00735) and [TD-Grokking](https://arxiv.org/abs/2606.09883) route, with exhaustive solvability checks.

**Practical costs on the reader's stack**
- In-prompt hints change only data preparation, and all GRPO groups stay homogeneous. Assistant-side prefixes need a loss mask over prefix tokens, which must stay aligned under sequence packing (`PACK=1`). I have not checked how Tunix handles this.
- Keep the vLLM prefix cache off for any hint method, because many rollouts share a long prompt or prefix and that is exactly the observed failure case.
- Hint searches (BREAD, Scaf-GRPO, POPE) multiply calls, but Countdown rollouts are short, so it is cheap relative to math. UFT's Countdown response limit is 1,024 tokens.
- A 100K pool at 512 prompts per step is about 195 steps per pass, so per-prompt state (AdaBack, Hint-Limited search) is rarely reused. Track state per (n, pattern, hint level) bucket instead, as in [BHA](https://arxiv.org/abs/2604.07747).
- Solver-derived hints are exact, so teacher error propagation is removed. However, a single reference solution favours one family and may narrow coverage, which matters given [Locked at the Entrance](https://arxiv.org/abs/2608.29188). Sample among all solutions when a problem has several.
- For GRPO, target near 50% with an all-fail trigger. For PPO, an in-prompt hint gives a defined critic state, and a learned critic already gives non-zero advantage on all-fail groups, so the benefit may come from positive examples rather than from recovering signal. No LLM paper tests this.

**Recommended first runs, as my judgment (each with at least 4 seeds, pass@1 and pass@256, no-hint eval)**
1. Plain GRPO on the hard buckets, as baseline, plus the same-data no-hint control that [QuestA](https://arxiv.org/abs/2507.13266) ran.
2. [CBRL](https://arxiv.org/abs/2603.18953)-style few-shot with p 0.5 to 0, as the cheapest arm.
3. AdaPrefix-style bucket controller using SP(k), masked or in-prompt, with withdrawal to zero and a share of no-hint prompts.
4. A fail-only variant ([BREAD](https://arxiv.org/abs/2506.17211) or [GHPO](https://arxiv.org/abs/2507.10628) style) with the same hints, to separate triggering from scheduling.
5. Random-hint and wrong-hint controls per [H2R](https://arxiv.org/abs/2610.39934), and an SFT-then-RL control per the [audit](https://arxiv.org/abs/2604.23747).
6. If 3 works, the IN and SKEL forms, and [OC-GRPO](https://arxiv.org/abs/2607.19313) or [Guide](https://arxiv.org/abs/2506.13923) corrections to test objective mismatch.

### Gaps
- I found no study comparing prefix, intermediate-number, skeleton, and fewer-operand hints on Countdown, and none testing a learned critic with hint curricula. These look like open and cheap experiments.
- Hint schedules on Qwen3-0.6B-scale Countdown are essentially untested. Closest are [MFC](https://arxiv.org/abs/2609.13997) and [AdaPrefix](https://arxiv.org/abs/2607.07674), on math.
