# Online prompt selection, learning-progress goal selection, frontier filtering and rollout allocation during LLM RL (through 7 November 2026)

## Census table of methods not already in the earlier census

### Takeaway
I found 64 online selection or allocation methods missing from the earlier census, all in the table below, plus 4 methods that learn from zero-variance groups instead of filtering them (Key Question 4). 39 of the 64 date from 2026. Most are unreplicated single-seed preprints whose gains over the strongest baseline are 0.3 to 3 points. Their efficiency claims (1.5x to 4x) are almost always measured against DAPO dynamic sampling (DS), counted in rollouts rather than in wall-clock time, and rarely tested at equal compute.

### Cited Findings
**Read-depth key.** [Sum] means I read large parts of the arXiv HTML full text (usually the first ~100k characters, so the main text but not every appendix) through an extraction tool. Numbers come from that extraction, and I did not check them against the PDF. [Abs] means abstract only, from the arXiv API. [Sec] means a search-engine summary or a third-party mirror. [Src] means I read the source code myself. None of the papers below was read cover to cover.

**Scope.** Excluded as offline, before-training selection (another researcher covers these): SHIFT [2605.28631](https://arxiv.org/abs/2605.28631), LIFT [2610.24229](https://arxiv.org/abs/2610.24229), IRDS [2605.28247](https://arxiv.org/abs/2605.28247), CircuitLens [2609.07183](https://arxiv.org/abs/2609.07183), PivotTrace [2606.04503](https://arxiv.org/abs/2606.04503), LearnAlign [2506.11480](https://arxiv.org/abs/2506.11480) and GIST [2611.06395](https://arxiv.org/abs/2611.06395). Two static probe-run priors, Aperture [2610.25325](https://arxiv.org/abs/2610.25325) and TrajVal [2608.09217](https://arxiv.org/abs/2608.09217), appear only as add-ons to online schedulers. "Act Only When It Pays" in the seed list is GRESO's own title, not a separate method ([2506.02177](https://arxiv.org/abs/2506.02177)).

"Loop needs" uses these codes. **OS** = oversample and discard. **H** = per-prompt history. **FP** = an extra forward pass. **VM** = a value or critic model. **AUX** = an auxiliary learned predictor. **MS** = multi-stage or incremental generation inside one step. **REF** = reference-model scores. **None** = no extra cost.

**A. Filtering, after or before rollout**

| Method (arXiv) | Selects | Signal | Staleness handling | Loop needs | Headline result | Seeds | Read |
|---|---|---|---|---|---|---|---|
| DAPO dynamic sampling [2503.14476](https://arxiv.org/abs/2503.14476) | Prompts, after rollout | Group accuracy not 0 and not 1 | Fresh every step | OS until batch full | Cumulative ablation on Qwen2.5-32B: AIME24 42 to 50 when DS is added | None | Sum |
| LILO / sampling for learnability [2502.12272](https://arxiv.org/abs/2502.12272) | Prompts | p(1-p) from rollouts | Re-estimated online | OS | PPO on MATH reaches PPO's best in 2.5x fewer steps; VinePPO +2.1 on MATH; GRPO 1.5x | Not seen | Sec |
| GRESO [2506.02177](https://arxiv.org/abs/2506.02177) | Prompts, before rollout | Count of consecutive zero-variance epochs; skip probability 1−p_e^z | Exploration probability p_e adapts toward a 25% zero-variance target | H | DS and GRESO accuracy equal (48.4 vs 48.5, 1.5B); rollouts 7.6M vs 3.3M; total time 2.0x faster at 7B | Single run | Sum |
| HIVE [2603.25184](https://arxiv.org/abs/2603.25184) | Prompts, before rollout | Reward history, then prompt-side entropy (keep above median) | Entropy check removes stale picks | H + FP over prompt tokens | 7B: DS 57.8 at 13.1M rollouts, GRESO 58.6 at 6.3M, HIVE 59.7 at 3.9M; 198.4 h vs 85.8 h | Single run (seed 4242) | Sum |
| SRPO history resampling [2504.14286](https://arxiv.org/abs/2504.14286) | Prompts per epoch | Drops prompts all-correct in the previous epoch | Epoch-level | H | Qwen2.5-32B beats R1-Zero-32B on AIME24 and LiveCodeBench with about 1/10 of the steps | Not seen | Abs |
| Multi-stage zero-variance elimination (CompassMax) [2512.07710](https://arxiv.org/abs/2512.07710) | Prompts | Zero variance | Not stated | Not stated | Part of a 100B-scale MoE recipe; no isolated number | Not seen | Abs |
| StarPO-S trajectory filtering (RAGEN) [2504.20073](https://arxiv.org/abs/2504.20073) | Prompts or trajectories (multi-turn agents) | Reward variance | Online | OS | Stabilizes "Echo Trap" collapse | Not seen | Abs |
| DEPO, data-efficient (not the DEPO already in the census) [2509.01321](https://arxiv.org/abs/2509.01321) | Online filter plus replay of under-explored samples | "Explorability" | Replay | H | 20% of the data; 1.85x and 1.66x speedups on AIME24 and AIME25 vs full-data GRPO | Not seen | Abs |
| LSPO [2510.01459](https://arxiv.org/abs/2510.01459) | Prompts | Average response length | Per step | OS | "Consistently improves" | Not seen | Abs |
| VADE [2511.18902](https://arxiv.org/abs/2511.18902) | Prompts, before rollout (multimodal) | Beta posterior plus Thompson sampling on information gain | Two-scale prior decay | H | Better than baselines with no extra rollouts | Not seen | Abs |
| MMR1 VAS [2509.21268](https://arxiv.org/abs/2509.21268) | Prompts (multimodal) | Variance Promotion Score: outcome variance plus trajectory diversity | Not stated | H | Proves reward variance lower-bounds gradient magnitude | Not seen | Abs |
| Learning-Zone Energy [2605.17003](https://arxiv.org/abs/2605.17003) | Prompts, with a forward pruner | Initial difficulty + outcome uncertainty + pass-rate momentum | Replay periodically rechecks pruned prompts for forgetting | H | 40% of the data per step; AIME25 +45.9% and AMC23 +18.2% relative; about 36% fewer FLOPs | Not seen | Abs |
| ReMind (correct-set turnover) [2606.03087](https://arxiv.org/abs/2606.03087) | Re-inserts mastered prompts before rollout | Graduation at 16/16 correct; FIFO review | Review every 5 steps; 10% of the batch | H | GRPO 60.25 to 64.06 on 8 image-text benchmarks (Qwen3-VL-8B) | 3 extra runs: 64.18 ± 0.03 | Sum |
| Query recycling [2606.10709](https://arxiv.org/abs/2606.10709) | Returns zero-variance queries to the pool | Zero variance is treated as temporary | Re-sampling | None | Recycled queries supply about 3/4 of the effective batch late in training; 1.7B search agent at 66.0 Pass@1 | Not seen | Abs |

**B. Learned, Bayesian or predictive selection**

| Method (arXiv) | Selects | Signal | Staleness handling | Loop needs | Headline result | Seeds | Read |
|---|---|---|---|---|---|---|---|
| MPTS [2501.11039](https://arxiv.org/abs/2501.11039) | Tasks | Risk predictive model (generative, posterior inference) | Amortized | AUX + H | Precursor of MoPPS; non-LLM settings | Not seen | Abs |
| MPTS in-context RPM [2610.14913](https://arxiv.org/abs/2610.14913) | Prompts | Sequence-model risk predictor with one-step look-ahead | Temporal-weighted sliding window fixes a "one-step lag" | AUX + H | More reliable difficulty estimates; gains include LLM prompt curricula | Not seen | Abs |
| DPS [2603.10887](https://arxiv.org/abs/2603.10887) | Prompts, before rollout | HMM over {unsolved, partial, solved}; pick top P(partial) | Exponential decay λ on Dirichlet transition counts (λ=0 and λ=1 both hurt) | H | Countdown Qwen2.5-3B: CD-34 74.27 vs DS 74.95 vs uniform 69.87, at 246k vs 1141k rollouts | None | Sum |
| GPS [2602.01970](https://arxiv.org/abs/2602.01970) | Prompt batches | Shared latent generative model over prompt embeddings (WordLlama); target γ=0.5 plus diversity | Prior conditioned on the shared history | AUX (small) | DSR-1.5B in-domain 56.5 = DS 56.5 at 16 h vs 30 h; up to 69% fewer rollouts than DS; logic (Countdown) +4.1 to 5.7 claimed | None | Sum |
| BOTS [2510.26374](https://arxiv.org/abs/2510.26374) | Tasks | Beta posterior + implicit evidence interpolated from weak and strong reference models; Thompson sampling toward p*=0.5 | Discount λ=0.1 | H + REF | 1.5B: 10 first and 6 second places in 18 metrics; overhead ≤0.2% of time | 3 seeds, 95% CI (curves only) | Sum |
| MaPP [2609.34990](https://arxiv.org/abs/2609.34990) | Prompts, plus advantage denoising | Beta posterior; score E[1−γ^G−(1−γ)^G] | Discount λ=0.5 (λ=0 gives 74.85 vs 79.50) | H | Countdown Qwen3-4B: Random 80.95, MoPPS 83.68, DPS 83.42, DS 83.83, MaPP 85.67 | None | Sum |
| FADE [2611.03625](https://arxiv.org/abs/2611.03625) | Prompts (a plug-in estimator for other schedulers) | Bilinear filter: fast K=32 ability vector times prompt skill loadings, minus a slow difficulty intercept | Two timescales (ρ=0.82, γb=0.985) | Frozen text encoder | Adds +1.3 to +2.9 to DAPO-Filter, PCL, GRESO and GVM; <0.6 ms per step | Multi-seed in an appendix I did not see | Sum |
| CDAS [2505.17652](https://arxiv.org/abs/2505.17652) | Prompts | Aggregated gap between expected and actual pass rate; competence as a fixed point; symmetric sampling | Running average | H | Qwen2.5-7B average 45.89 vs DS 45.52 vs random 44.09; DS 2.33x slower | None | Sum |
| SAI-DPO [2505.16176](https://arxiv.org/abs/2505.16176) | Data distribution | Knowledge-point weakness + self-aware difficulty | Iterative recalibration | H | Up to about 6 points over static baselines | Not seen | Abs |
| LPPO learning-progress weighting [2507.06573](https://arxiv.org/abs/2507.06573) | Sample weights | Learning progress from an EMA of per-sample pass rates | EMA | H | Faster convergence, higher ceiling | Not seen | Abs |
| SPaCe [2508.05015](https://arxiv.org/abs/2508.05015) | Clusters (bandit arms) | Solve rate + learning progress | Bandit | H | Comparable accuracy with up to 100x fewer samples | Not seen | Abs |
| HeaPA [2601.22448](https://arxiv.org/abs/2601.22448) | Prompts from an evolving pool | Heap-based boundary sampling; on-policy query augmentation | Topology-aware re-estimation | H | Fewer computations to target at comparable wall-clock | Not seen | Abs |
| CoDaPO [2606.07950](https://arxiv.org/abs/2606.07950) | Re-samples within mini-batches, plus reweighting | Rollout confidence × empirical difficulty | Per step | None | Better on 12 benchmarks | Not seen | Abs |
| Prompt-GDRO [2601.19280](https://arxiv.org/abs/2601.19280) | Difficulty groups | EMA-debiased multiplicative-weights bandit over pass@k groups | EMA | H | +10.6% relative pass@8 over GRPO at 1.7B, 4B, 8B | Not seen | Abs |
| MT-GRPO [2602.05547](https://arxiv.org/abs/2602.05547) | Task weights + ratio-preserving sampler | Worst-task performance | Online | None | Worst task +16 to 28 points over GRPO, +6 over DAPO | Not seen | Abs |
| HarnessBandit [2609.13739](https://arxiv.org/abs/2609.13739) | Harness per step | Mean absolute advantage + gradient-sketch transfer | Sliding-window normalization | Gradient sketch | Beats mixed multi-harness training (Qwen3.5-2B) | Not seen | Abs |
| PACED-RL [2602.12642](https://arxiv.org/abs/2602.12642) | Prompts + replay | GFlowNet partition function as accuracy estimate | Error-prioritized replay | None extra under GFlowNet | Beats GRPO and GFlowNet baselines | Not seen | Abs |
| GAIN-RL [2506.02281](https://arxiv.org/abs/2506.02281) | Position in a sorted list (Gaussian window) | Hidden-state angle concentration (one prefill pass at the start) + batch accuracy moves the window | Window centre moves with accuracy | One-time FP | 2.50x and 2.86x fewer epochs than GRPO (math); 1.81x (code) | None | Sum |
| CROPI [2510.26491](https://arxiv.org/abs/2510.26491) | Per-stage subset | Off-policy influence with sparse random projection | Re-selected each stage | Gradients on stored trajectories | 2.66x step-level speedup with 10% of the data per stage (1.5B) | Not seen | Abs |
| S3AC / DAPS [2610.35518](https://arxiv.org/abs/2610.35518) | Prompts, before rollout | Critic's prompt-level baseline + outcome history | Critic is trained online | VM | Beats GRPO-X from 1.5B to 397B | Not seen | Abs |
| VSPO [2512.07478](https://arxiv.org/abs/2512.07478) | Replaces zero-advantage prompts | Task value: difficulty + uncertainty | Not stated | H | Faster and more stable than PPO and GRPO (agentic QA) | Not seen | Abs |
| CVPO [2608.03068](https://arxiv.org/abs/2608.03068) | Question weights | Dynamic curriculum weight from difficulty | Not stated | VM | Beats VAPO | Not seen | Abs |
| SGAC [2605.01823](https://arxiv.org/abs/2605.01823) | 1-shot RLVR instances | Learned selector; output disagreement predicts gain better than reward variance | Micro-bursts | AUX | MATH hold-out 68.0 vs 64.0 SOTA vs 66.0 for 1-shot RLVR | Not seen | Abs |
| Positive-negative pairing [2602.03452](https://arxiv.org/abs/2602.03452) | One q+ and one q− per update | Hard-but-solvable + easy-but-brittle | Rollout estimates | OS | AIME25 Pass@8 16.8 to 22.2 vs variance selection | Not seen | Abs |
| RIDGE [2610.25330](https://arxiv.org/abs/2610.25330) | Prompts (web and tool rollouts) | Gaussian target marginalized over a Beta posterior, divided by tool cost; centre moved only by mixed groups | Posterior | H | +3.4 and +2.9 over GRPO; 29.6% fewer rollouts than DS | Not seen | Abs |
| ExGRPO [2510.02245](https://arxiv.org/abs/2510.02245) | Replayed experiences | Medium difficulty + low entropy | Buffer | H + replay | +3.5 and +7.6 over on-policy RLVR (math and general) | Not seen | Abs |
| CLPO [2509.25004](https://arxiv.org/abs/2509.25004) | Buckets problems by on-policy accuracy, then rewrites them | Rollout accuracy | Per step | Rewriting model | Qwen3-8B +10.21 over GRPO, +7.75 over DAPO | Not seen | Abs |
| LLM-informed learning progress [2610.04604](https://arxiv.org/abs/2610.04604) | Goals (Craftax, 256 textual goals) | Online LP + LLM forecasts of transfer and readiness | LP window | LLM queries | Largest gains for single-target objectives | Not seen | Abs |
| SPARD [2604.07837](https://arxiv.org/abs/2604.07837) | Reward weights and data importance | Learning progress | Self-paced | H | "Significantly enhances" (alignment) | Not seen | Abs |

**C. Rollout budget allocation and rollout-level selection**

| Method (arXiv) | Allocates | Signal | Loop needs | Headline result | Seeds | Read |
|---|---|---|---|---|---|---|
| PODS [2504.13818](https://arxiv.org/abs/2504.13818) | Generates n, trains on m<n rollouts | Max reward variance (top m/2 and bottom m/2) | OS on rollouts | Reaches GRPO's peak ≥1.7x faster in wall-clock | Shaded ±1.96 SE; count not stated | Sum |
| GVM-RAFT [2505.02391](https://arxiv.org/abs/2505.02391) | Rollouts per prompt | Acceptance rate + gradient norm, to minimize gradient variance | H | 2 to 4x speedup over RAFT; transfers to GRPO | Not seen | Abs |
| DARS [2508.13755](https://arxiv.org/abs/2508.13755) | Extra rollouts for hard prompts | Low accuracy | MS | Pass@K gains; more rollouts alone "may impair"; breadth (batch size) helps Pass@1 | Not seen | Abs |
| XRPO [2510.06672](https://arxiv.org/abs/2510.06672) | Rollouts per prompt | Uncertainty reduction; in-context seeding of zero-reward prompts | MS | Up to +4% pass@1; up to 2.7x faster convergence | Not seen | Abs |
| VIP [2602.01601](https://arxiv.org/abs/2602.01601) | Rollouts per prompt in a batch | Gaussian-process predicted p, then a convex variance-minimization problem | AUX + H | Beats uniform and heuristics | Not seen | Abs |
| CoBA-RL [2602.03048](https://arxiv.org/abs/2602.03048) | Rollouts | Capability-oriented value; heap greedy | H | Generalization gains | Not seen | Abs |
| DynaMO [2602.19208](https://arxiv.org/abs/2602.19208) | Rollouts | Bernoulli variance (variance-minimizing allocation) | H | Consistent gains | Not seen | Abs |
| AERO [2602.14338](https://arxiv.org/abs/2602.14338) | Rollouts + rejection | Bayesian posterior | MS | About 48% less compute, about 45% less wall-clock per step, at equal rollout budget | Not seen | Abs |
| Rollout-GDRO [2601.19280](https://arxiv.org/abs/2601.19280) | Rollouts across difficulty groups | Shadow price; square-root allocation | H | +10.1% relative pass@8 | Not seen | Abs |
| HORA [2605.07114](https://arxiv.org/abs/2605.07114) | Rollouts | Posterior probability of at least one hit | H | Pass@1 equal, Pass@K better; a uniform prior matches 5 learned priors | Not seen | Abs |
| Pilot-Commit [2605.26606](https://arxiv.org/abs/2605.26606) | Pilot rollouts, then commit | Pilot p̂ in [0.125, 0.75] | OS (3× batch) + MS + off-policy delay d=4 | 1.5 to 1.9x fewer rollouts than GRPO, 2.3 to 4.0x fewer than DAPO; per step 299 s vs GRPO 248 s | Not stated | Sum |
| DUET [2605.08441](https://arxiv.org/abs/2605.08441) | Rollouts per prompt + abort rule | Pre-rollout informativeness surrogate | AUX | 1.62x wall-clock; at 50% of the token budget beats baselines at full budget | Not seen | Abs |
| CERO [2606.05606](https://arxiv.org/abs/2606.05606), [2610.09679](https://arxiv.org/abs/2610.09679) | Prompt admission and pacing across the whole run | Beta-posterior variance; concave utility, primal-dual | H | Avg@16 30.19 to 32.81 (1.5B), 43.26 to 45.36 (4B), 40.22 to 41.81 (7B) | 3-seed ablation: 32.26 ± 0.94 | Sum (2610), Abs (2606) |
| SARA [2607.26253](https://arxiv.org/abs/2607.26253) | Stops saturated groups after a 2-rollout probe; reallocates the budget | Beta predictive P(group effective), SPRT-style | MS | Countdown Qwen2.5-3B CD-34 / CD-4 with GRPO: 70.0 to 73.3 / 40.7 to 45.3; same gains with PPO | Not seen | Sum |
| PAIR [2608.11368](https://arxiv.org/abs/2608.11368) | Continuation of rollout prefixes | Pairwise U-statistic, inverse inclusion weighting | Prefix predictor | +1.2 and +1.4 over the best pointwise allocator with 51 to 52% fewer tokens | Not seen | Abs |
| SERA [2609.36552](https://arxiv.org/abs/2609.36552) | Rollouts for MaxRL | Equalizes success-dependent gradient attenuation | H | Better multi-sample coverage | Not seen | Abs |
| FastRL [2609.36932](https://arxiv.org/abs/2609.36932) | Prunes trajectories + adapts sampling scale | Advantage, gradient diversity | MS | 2.07x speedup (visual geometry) | Not seen | Abs |
| TRACE [2606.11119](https://arxiv.org/abs/2606.11119) | Rollouts to prompts and to turn prefixes (agents) | Predicted P(mixed outcome) | AUX | +2.8 on multi-hop QA at equal cost | Not seen | Abs |
| BRACE [2610.28785](https://arxiv.org/abs/2610.28785) | Rollouts (MCP agents) | Historical bank + correlated reward model forecast of mixed groups | H | Fewer new rollouts; bank cost reported separately | Not seen | Abs |
| arrol [2603.24840](https://arxiv.org/abs/2603.24840) | Prunes partial rollouts | Online quality head predicts success | AUX head | +2.30 to +2.99; up to 1.7x speedup | Not seen | Abs |
| Contextual rollout bandits [2602.08499](https://arxiv.org/abs/2602.08499) | Rollouts kept and reused | Neural bandit; arm reward = performance gain | AUX + buffer | Consistent gains on 6 math benchmarks | Not seen | Abs |

**D. Methods already in the census, with only the new fields**
- PCL (in census) [2510.01135](https://arxiv.org/abs/2510.01135). Replications disagree. GPS reports PCL 55.8 vs uniform 54.9 on DSR-1.5B ([2602.01970](https://arxiv.org/abs/2602.01970)). FADE reports PCL below uniform on Qwen2.5-Math-1.5B, 35.0 vs 37.0, though slightly above on Llama-3.2-1B, 13.4 vs 12.9 ([2611.03625](https://arxiv.org/abs/2611.03625)). [Sum]
- MoPPS (in census) [2507.04632](https://arxiv.org/abs/2507.04632). Independent reruns: on Countdown with Qwen3-4B, MoPPS 83.68 vs DS 83.83 vs random 80.95 ([2609.34990](https://arxiv.org/abs/2609.34990)). On DSR-1.5B, 55.4 vs uniform 54.9 ([2602.01970](https://arxiv.org/abs/2602.01970)). Pitfalls named by follow-ups: sparse per-prompt history and a one-step lag that biases difficulty estimates ([2610.14913](https://arxiv.org/abs/2610.14913)). [Sum, Abs]
- DOTS (in census) [2506.05316](https://arxiv.org/abs/2506.05316). Re-implemented inside BOTS as "BOTS-DOTS", it was the strongest baseline ([2510.26374](https://arxiv.org/abs/2510.26374)). [Sum]
- VCRL (in census) [2509.19803](https://arxiv.org/abs/2509.19803). Independent rerun on 8 image-text benchmarks with Qwen3-VL-8B: VCRL 63.42 vs GRPO 60.25 vs DAPO 61.02 ([2606.03087](https://arxiv.org/abs/2606.03087)). [Sum]
- Knapsack RL (in census) [2509.25849](https://arxiv.org/abs/2509.25849). Rerun at matched response budget by CERO: 29.53 vs GRPO 30.19 (R1-Distill-1.5B), 44.69 vs 43.26 (Qwen3-4B), 41.75 vs 40.22 (Qwen2.5-7B-Instruct). So it was below GRPO on one of the three backbones ([2610.09679](https://arxiv.org/abs/2610.09679)). [Sum]
- Prioritized Replay (in census) [2601.02648](https://arxiv.org/abs/2601.02648). The abstract confirms heap sampling and "periodic retesting of solved and unsolved problems to mitigate starvation and forgetting". [Abs]
- SPEED-RL (in census) [2506.09016](https://arxiv.org/abs/2506.09016). The abstract claims 2x to 6x faster training with no accuracy loss and no manual tuning. I found no independent rerun. [Abs]
- MAGELLAN (in census) [2502.07709](https://arxiv.org/abs/2502.07709). The closest 2026 follow-up uses an LLM to forecast the value of curriculum decisions alongside learning progress, on 256 Craftax goals ([2610.04604](https://arxiv.org/abs/2610.04604)). [Abs]

### Inferences
- The field has converged on one statistical object, a per-prompt Beta or logistic posterior over the pass rate, scored by P(group is mixed). That object appears in BOTS, VADE, MaPP, SARA, RIDGE, CERO, HORA and FADE. The differences between methods lie in how each shares information across prompts and handles drift.
- Two methods in the seed list are mislabelled. "Act Only When It Pays" is GRESO, and DEPO is the name of two different methods (2509.01321 and 2602.06375).

### Gaps
- Several items could not be confirmed from primary text: Kimi k1.5's "prioritized sampling", Skywork-OR1's online filtering, and the 25% keep-ratio of RAGEN's StarPO-S. The abstracts I read do not mention them ([2501.12599](https://arxiv.org/abs/2501.12599), [2505.22312](https://arxiv.org/abs/2505.22312), [2504.20073](https://arxiv.org/abs/2504.20073)).
- Semantic Scholar lists student or workshop reports with no arXiv IDs, such as "Curriculum Learning for Countdown Reasoning in RL Fine-Tuning: Static Schedules Help, Adaptive Frontiers Forget". I could not retrieve them, and their claims are not used here.

## Key Question 1: What is selected, with what signal, and how stale estimates are handled

### Takeaway
There are three families. Post-rollout filters such as DS, LILO and PODS are exact but pay for oversampling. History-based pre-rollout predictors such as GRESO, DPS, MaPP, BOTS and CDAS are cheap but go stale and need repeat visits. Generalizing predictors such as GPS, FADE and BOTS's implicit evidence share information across prompts, and they are the only kind that works when a prompt is seen rarely. Rollout allocators such as SARA, Pilot-Commit and CERO sidestep prediction by probing first.

### Cited Findings
**Signals**
- Exact zero-variance test after rollout: keep a group only if 0 < correct < G, and "keep sampling until the batch is fully filled" — [DAPO](https://arxiv.org/abs/2503.14476).
- Learnability p(1−p) applied to PPO and VinePPO — [LILO](https://arxiv.org/abs/2502.12272) (secondary summary).
- Probability that a group of size G is mixed, 1−γ^G−(1−γ)^G, under a posterior — [MaPP](https://arxiv.org/abs/2609.34990), [SARA](https://arxiv.org/abs/2607.26253), [FADE](https://arxiv.org/abs/2611.03625), [Aperture](https://arxiv.org/abs/2610.25325).
- Pass-rate change, or learning progress: an EMA of per-sample pass rates ([LPPO](https://arxiv.org/abs/2507.06573)), a pass-rate momentum term ([LZE](https://arxiv.org/abs/2605.17003)), and solve rate plus progress as a bandit reward ([SPaCe](https://arxiv.org/abs/2508.05015)).
- Gradient-based: acceptance rate times gradient norm ([GVM-RAFT](https://arxiv.org/abs/2505.02391)), off-policy influence ([CROPI](https://arxiv.org/abs/2510.26491)), and a gradient-sketch cosine for transfer ([HarnessBandit](https://arxiv.org/abs/2609.13739)).
- Model-internal: hidden-state angle concentration from one prefill pass ([GAIN-RL](https://arxiv.org/abs/2506.02281)), prompt-side entropy ([HIVE](https://arxiv.org/abs/2603.25184)), and a critic's prompt-level baseline ([S3AC](https://arxiv.org/abs/2610.35518)).
- Output disagreement predicted reasoning gains better than reward variance in 1-shot RLVR — [SGAC](https://arxiv.org/abs/2605.01823).

**Staleness and drift**
- FADE measures that absolute pass rates decorrelate within about 100 steps while the difficulty ordering holds for hundreds of steps. A per-prompt tracker waits about 580 steps between visits. At cold start the rank correlations are VIP 0.34, DPS 0.38 and FADE 0.68 — [FADE](https://arxiv.org/abs/2611.03625).
- GRESO finds over 90% of zero-variance prompts were also zero-variance earlier, yet about 20% of previously zero-variance prompts become effective again — [GRESO](https://arxiv.org/abs/2506.02177).
- Discount tuning is fragile. BOTS reports that small λ fails to track capability while large λ is near random ([BOTS](https://arxiv.org/abs/2510.26374)). MaPP gets 74.85 at λ=0, 79.50 at λ=0.5 and 75.21 at λ=0.9 ([MaPP](https://arxiv.org/abs/2609.34990)). DPS degrades at both λ=0 and λ=1 ([DPS](https://arxiv.org/abs/2603.10887)).
- MoPPS-style risk predictors suffer a "one-step lag" — [MPTS in-context](https://arxiv.org/abs/2610.14913).
- Mitigations seen:
  - Exploration floors: GRESO's p_e has a 5% minimum ([GRESO](https://arxiv.org/abs/2506.02177)); HIVE's ϵp is 0.01 ([HIVE](https://arxiv.org/abs/2603.25184)).
  - An online check right before rollout: prompt entropy ([HIVE](https://arxiv.org/abs/2603.25184)).
  - Probe-then-commit: [SARA](https://arxiv.org/abs/2607.26253), [Pilot-Commit](https://arxiv.org/abs/2605.26606).
  - Periodic retesting of solved prompts: [Prioritized Replay](https://arxiv.org/abs/2601.02648), [ReMind](https://arxiv.org/abs/2606.03087).

### Inferences
- If prompts are revisited rarely, per-prompt history has almost nothing to work with. The fix in FADE, GPS and BOTS is to share statistics across prompts through embeddings, skills or reference models.

### Gaps
- No paper compares learning-progress signals (Δ pass rate) head to head with p(1−p) on the same pool. LPPO, LZE and SPaCe each fold LP into a composite score.

## Key Question 2: Compute accounting — wasted rollouts, how savings are measured, and whether they hold at equal wall-clock time

### Takeaway
DS is the accuracy ceiling in most comparisons, at 3x to 4.5x the rollouts of uniform sampling. Pre-rollout predictors claim to match it at uniform cost. Savings are almost always reported in rollouts or steps. Few papers compare at equal wall-clock time, and per-step wall-clock can rise even when rollouts fall.

### Cited Findings
**Zero-variance waste**
- With uniform sampling, about 26% of groups are effective ([SARA](https://arxiv.org/abs/2607.26253)).
- 30% to 99% of each batch is zero-variance, depending on the dataset ([RL-ZVP](https://arxiv.org/abs/2509.21880)).
- The effective prompt ratio falls to about 20% late in training at 7B ([GRESO](https://arxiv.org/abs/2506.02177)).
- The all-correct fraction keeps rising during training ([DAPO](https://arxiv.org/abs/2503.14476)).

**What DS costs**
- Math 1.5B: DS 2933k rollouts and 89 h, vs uniform 737k and 27 h, vs DPS 737k and 32 h — [DPS](https://arxiv.org/abs/2603.10887).
- DSR-1.5B: DS 30 h, uniform 16 h, GPS 16 h — [GPS](https://arxiv.org/abs/2602.01970).
- Qwen2.5-Math-7B: DS 198.4 h, GRESO 112.3 h, HIVE 85.8 h — [HIVE](https://arxiv.org/abs/2603.25184).
- DS is "2.33x" slower than CDAS — [CDAS](https://arxiv.org/abs/2505.17652).
- DAPO itself argues the extra sampling "does not necessarily impede training efficiency", because a synchronous system's step time is dominated by long-tail samples — [DAPO](https://arxiv.org/abs/2503.14476).

**Equal-budget comparisons**
- At equal rollout budget, RL-ZVP beats DS and GRESO by 19.20 Acc@8 at large scale. At equal gradient steps the baselines use 1.58x to 5.29x more rollouts — [RL-ZVP](https://arxiv.org/abs/2509.21880).
- PODS is the clearest wall-clock design: time to reach 0.99x GRPO's peak, 1.7x to 3.0x faster — [PODS](https://arxiv.org/abs/2504.13818).

**Per-step wall-clock can rise**
- Pilot-Commit takes 299 s per step vs GRPO 248 s vs DAPO 453 s, and reports no wall-clock time-to-target — [Pilot-Commit](https://arxiv.org/abs/2605.26606).
- GRESO ran slower than uniform in GPS's rerun, 27 h vs 16 h — [GPS](https://arxiv.org/abs/2602.01970).
- CERO's end-to-end GPU-hours at matched budget: 16.94 vs GRPO 17.57 (1.5B), 36.31 vs 36.89 (4B). These are not equal-wall-clock comparisons — [CERO](https://arxiv.org/abs/2610.09679).

**The survey's view**
- "Of the 80 methods we compare, only 12 report a gain on both levers" (rollout cost and end-to-end cost). The survey also warns that "a method may reduce tokens while increasing wall-clock time" and that "every reported speedup is a property of the cluster as much as of the method." It notes predictors have never been compared on a common workload — [Rollout-efficiency survey](https://arxiv.org/abs/2609.25463).
- A second survey offers a Generate-Filter-Control-Replay taxonomy and a diagnostic index of pathologies — [GFCR survey](https://arxiv.org/abs/2605.02913) (Abs).

### Inferences
- "X% fewer rollouts than DS" overstates the saving relative to uniform GRPO, which is the reader's baseline. DPS, MaPP and GPS use the same rollout count as uniform sampling, so their real claim is DS-level accuracy at uniform cost.

### Gaps
- I found no paper reporting time-to-target at equal accelerator-hours across several selection methods. The survey ([2609.25463](https://arxiv.org/abs/2609.25463)) names this as open.

## Key Question 3: Results — base models, benchmarks, seeds, and whether gains persist

### Takeaway
Final-accuracy gains over uniform GRPO are typically 1 to 5 points. Over DS they are within ±1.5 points. Most efficiency claims concern early training. Almost no paper reports seed variance for its main table, so most single-point margins are within plausible noise.

### Cited Findings
**Countdown evidence beyond the census**
- DPS, Qwen2.5-3B / 7B, CD-34: uniform 69.87 / 77.84, DS 74.95 / 81.26, DPS 74.27 / 81.15. DPS uses 22 to 24% of DS rollouts — [DPS](https://arxiv.org/abs/2603.10887).
- MaPP, Qwen3-8B, Countdown: Random 81.29, DS 83.79, DPS 85.80, MaPP 87.51. At G=4 the margins over the best baseline shrink to +0.28 and +0.33 — [MaPP](https://arxiv.org/abs/2609.34990).
- SARA, Qwen2.5-3B, CD-34 / CD-4. PPO 69.6 to 72.9 / 40.3 to 44.9. GRPO 70.0 to 73.3 / 40.7 to 45.3. RLOO and Reinforce++ give similar gains — [SARA](https://arxiv.org/abs/2607.26253).
- GPS uses Countdown (CD34 subset with Qwen3-4B and 8B-Base) and claims +4.1 to 5.7 on logic. Its Countdown table was cut off in my read — [GPS](https://arxiv.org/abs/2602.01970).

**Persistence**
- GRESO's claim is parity, "without accuracy degradation" — [GRESO](https://arxiv.org/abs/2506.02177).
- CDAS leads DS by 0.37 at step 110 — [CDAS](https://arxiv.org/abs/2505.17652).
- Pilot-Commit gets less accuracy per prompt consumed than GRPO — [Pilot-Commit](https://arxiv.org/abs/2605.26606).
- LILO reports higher best test accuracy, not just speed: +2.1 on MATH with VinePPO (secondary) — [LILO](https://arxiv.org/abs/2502.12272).

**Seeds**
- BOTS: 3 seeds with 95% CI, for curves only ([BOTS](https://arxiv.org/abs/2510.26374)).
- CERO: 3-seed ablation, 32.26 ± 0.94 ([CERO](https://arxiv.org/abs/2610.09679)).
- ReMind: 64.18 ± 0.03 over three runs ([ReMind](https://arxiv.org/abs/2606.03087)).
- Phantom-advantage study: 4 runs per arm ([Filter metric](https://arxiv.org/abs/2609.13866)).
- No seed counts reported: GRESO, DPS, GPS, MaPP, CDAS, GAIN-RL, HIVE and RL-ZVP. GRESO and RL-ZVP also pick the best checkpoint on test benchmarks — [GRESO](https://arxiv.org/abs/2506.02177), [RL-ZVP](https://arxiv.org/abs/2509.21880).

### Inferences
- A run-to-run spread of 11 to 22 points on Countdown is recorded in the earlier census, from four seeds of [ClosedLoopGaussian](https://arxiv.org/abs/2610.39056). Against that spread, none of the Countdown margins above (0.3 to 4.6 points) is established.

### Gaps
- I found no multi-seed Countdown comparison of DS, DPS, MaPP and SARA.

## Key Question 4: Pitfalls

### Takeaway
The best-documented pitfalls are four:
- Filtering on a shaped score instead of the binary outcome causes collapse.
- Solved prompts regress, so prompts dropped for being solved must be re-tested.
- Estimates lag and need tuned decay.
- Discarding zero-variance groups throws away signal that other methods recover.

I found no direct study of how filtering interacts with KL.

### Cited Findings
**Wrong filter metric**
- When the filter follows a shaped score, all-fail groups keep nonzero spread, and std normalization creates "phantom advantages". On GSM8K with Qwen2.5-1.5B: no filter EM 0.080 ± 0.112, shaped-score filter 0.040 ± 0.008, binary-outcome filter 0.754 ± 0.005 (4 runs per arm).
- On verl's native DAPO recipe, the score-metric arm never refilled in 40 steps and ended at EM 0.160, vs 0.763 for the accuracy-metric arm. Disabling std normalization avoided the collapse — [Filter metric](https://arxiv.org/abs/2609.13866).

**Forgetting and regression of easy skills**
- About 21% of review records of mastered prompts showed mixed outcomes. GRPO fully forgot 11.0% of fragile prompts, vs 6.8% with review — [ReMind](https://arxiv.org/abs/2606.03087).
- In GAIN-RL's ablation, the accuracy-only variant degrades late in training, which the authors attribute to dropping fully correct data — [GAIN-RL](https://arxiv.org/abs/2506.02281).
- LZE adds replay to check pruned prompts for forgetting — [LZE](https://arxiv.org/abs/2605.17003).

**Zero-variance prompts are not useless**
- Zero-variance prompts flip back to mixed states; recycled queries make up about 3/4 of the late effective batch — [Query recycling](https://arxiv.org/abs/2606.10709).
- Methods that extract signal from zero-variance groups instead of filtering them: RL-ZVP ([2509.21880](https://arxiv.org/abs/2509.21880)), EBPO's shrinkage baseline ([2602.05165](https://arxiv.org/abs/2602.05165)), Discounted Beta-Bernoulli advantages ([2603.18444](https://arxiv.org/abs/2603.18444)) and Miner ([2601.04731](https://arxiv.org/abs/2601.04731)).

**Bias in effective batch and advantage statistics**
- Group composition adds irreducible "composition noise" to GRPO advantages, which also degrades selection — [MaPP](https://arxiv.org/abs/2609.34990).
- PODS's down-sampling makes training behave off-policy. Statistics computed after down-sampling beat those computed before. Keeping only max-reward rollouts degrades performance — [PODS](https://arxiv.org/abs/2504.13818).
- GRPO, Dr. GRPO and DAPO are "three settings of one dial", the group standard deviation. For binary rewards, that std is the size of the update — [Std identity](https://arxiv.org/abs/2607.00152).
- Multi-task gradient imbalance is not explained by rewards or advantages — [Imbalanced gradients](https://arxiv.org/abs/2510.19178).
- Tasks differ in zero-advantage frequency, which distorts their effective weight — [MT-GRPO](https://arxiv.org/abs/2602.05547).

**Overfitting to the frontier and variance heuristics**
- Removing CDAS's symmetric sampling lowers accuracy late in training — [CDAS](https://arxiv.org/abs/2505.17652).
- Variance selection gives "unstable optimization directions and weaker transfer" — [Pairing](https://arxiv.org/abs/2602.03452).
- Reward variance is "inherently misleading" as a transfer signal in 1-shot RLVR — [SGAC](https://arxiv.org/abs/2605.01823).

**Entropy**
- Raising the rollout count alone "may actually impair" Pass@1. Breadth helps through higher token entropy — [DARS](https://arxiv.org/abs/2508.13755).
- ExGRPO prefers low-entropy trajectories in replay — [ExGRPO](https://arxiv.org/abs/2510.02245).

### Inferences
- The reader's Countdown reward is binary (`tools/countdown_reward.py`), so the phantom-advantage failure does not apply unless format shaping is added. Dr. GRPO without std division is also the configuration the study found safe.
- Inference, not tested by any paper I read. Under Dr. GRPO the loss is a per-sequence sum divided by a constant and averaged over sequences. Zero-variance groups then contribute zero gradient but still count in the averaging denominator. Filtering or refilling them therefore raises the effective step size compared with an unfiltered batch. When comparing a filtered run with a baseline, re-check the learning rate.

### Gaps
- I found no study isolating how selection interacts with the KL coefficient. DAPO and the reader both use β=0.
- No paper tests whether frontier selection harms easy-skill retention on Countdown specifically.

## Key Question 5: Replication status and framework support

### Takeaway
DS is widely reproduced and is the de facto oracle baseline. GRESO, MoPPS, DPS, PCL, CDAS and GVM have been rerun by at least one other group, with mixed results. Most 2026 methods have no independent rerun. verl hosts almost all reference implementations, and Tunix does not implement dynamic sampling yet.

### Cited Findings
**Independent reruns**
- GRESO: in FADE, native 39.1 vs uniform 37.0 ([FADE](https://arxiv.org/abs/2611.03625)). In GPS, 55.2 vs 54.9, and slower ([GPS](https://arxiv.org/abs/2602.01970)). In HIVE, 58.6 vs DS 57.8 ([HIVE](https://arxiv.org/abs/2603.25184)).
- DPS as an add-on in FADE: DAPO-Filter improves from 38.8 to 39.7 ([FADE](https://arxiv.org/abs/2611.03625)).
- GVM as a scheduler in FADE: 42.7 vs uniform 37.0 on Qwen, but 12.3 vs 12.9 on Llama ([FADE](https://arxiv.org/abs/2611.03625)).
- CDAS as an estimator inside PCL and GVM in FADE: +1.7 and +1.3 ([FADE](https://arxiv.org/abs/2611.03625)).

**Frameworks**
- verl:
  - The DAPO recipe exposes `algorithm.filter_groups.{enable, metric, max_num_gen_batches}` with a `gen_batch_size` above `train_batch_size`. I read this through a mirror ([verl recipe mirror](https://github-users.yhajoa.workers.dev/sutro-planet/verl/blob/main/recipe/dapo)) [Sec].
  - GRESO, DPS, GPS, HIVE, CDAS and SARA are built on verl, per their papers ([GRESO](https://arxiv.org/abs/2506.02177), [DPS](https://arxiv.org/abs/2603.10887), [GPS](https://arxiv.org/abs/2602.01970), [HIVE](https://arxiv.org/abs/2603.25184), [CDAS](https://arxiv.org/abs/2505.17652), [SARA](https://arxiv.org/abs/2607.26253)).
  - DE-Venus packages seven data-efficiency methods on top of verl ([DE-Venus](https://arxiv.org/abs/2609.03324)).
- OpenRLHF: `--dynamic_filtering` and `--dynamic_filtering_reward_range` — [OpenRLHF](https://github.com/HarderThenHarder/OpenRLHF) [Sec].
- NeMo RL: `use_dynamic_sampling`, `dynamic_sampling_max_gen_batches` and `batch_multiplier` — [NeMo RL DAPO guide](https://docs.nvidia.com/nemo/rl/0.7.0/guides/dapo.html) [Sec].
- AReaL: `dynamic_bs` and a `dapo_dynamic_bs` GSM8K example — [AReaL CLI](https://inclusionai.github.io/AReaL/en/cli_reference.html), [AReaL GRPO series](https://inclusionai.github.io/AReaL/algorithms/grpo_series.html) [Sec].
- Trinity-RFT ships BOTS under `examples/bots` — [BOTS](https://arxiv.org/abs/2510.26374).
- Tunix, local clone at commit c2ee3bd (1 Oct 2026): `tunix/rl/grpo/dapo_learner.py` declares `dynamic_sampling: bool = True  # TODO(sizhi): Add dynamic sampling.`, and no filtering code exists elsewhere. Prompts enter through a plain Python iterator consumed in `rl_learner._prepare_data` [Src, local file `/Users/ishirgarg/Github/third_party/tunix`].

### Inferences
- In Tunix, any selector has to be written as a stateful iterator that reads per-prompt outcomes logged by the reward function. The reader's `countdown_reward.py` already logs per-group `all_right` and `all_wrong` fractions.

### Gaps
- I did not verify ms-swift's or ROLL's implementations, and checked no official verl docs page directly.

## Key Question 6: Fit for GRPO or PPO on Tunix with vLLM on Countdown

### Takeaway
The reader's runs draw 512 prompts per step from a 100k-goal pool with G=8, so per-prompt history is thin: about 195 steps between visits. The best-fitting methods need no history, or they generalize across prompts, or they reuse the PPO critic. History-only methods (GRESO, DPS, MaPP, CDAS, BOTS explicit evidence) need a smaller pool or multiple epochs.

### Cited Findings
- POPO (census) already found that MoPPS's advantage fades at 40K Countdown prompts — [POPO](https://arxiv.org/abs/2606.01281).
- FADE derives that a per-prompt tracker waits about 1/q steps between visits — [FADE](https://arxiv.org/abs/2611.03625).
- SARA needs no history. It gains about 3.3 points on CD-34 under both GRPO and PPO with Qwen2.5-3B, but it requires incremental generation: a 2-rollout probe, then continuation — [SARA](https://arxiv.org/abs/2607.26253).
- S3AC's DAPS uses the critic's prompt baseline as a difficulty estimate before rollout — [S3AC](https://arxiv.org/abs/2610.35518).
- GPS and FADE use a small embedding-conditioned model or a frozen text encoder — [GPS](https://arxiv.org/abs/2602.01970), [FADE](https://arxiv.org/abs/2611.03625).
- DS on Countdown sits within about 1 to 2 points of the best predictor in DPS and MaPP tables, at 4 to 4.6x the rollouts — [DPS](https://arxiv.org/abs/2603.10887), [MaPP](https://arxiv.org/abs/2609.34990).

### Inferences
Per-method cost and fit for the reader, in order of how cheaply each could be built:

1. **DS-style filter** in a custom Tunix iterator. Cost: OS (about 3 to 4x rollouts, or a smaller effective batch). It is the simplest upper bound on accuracy. Watch the effective learning rate under Dr. GRPO, per Key Question 4.
2. **Critic-based pre-rollout selection for PPO** (DAPS-like or PCL-like). Cost: one value forward pass per candidate prompt, with no extra rollouts. One caveat: PCL fell below uniform in one rerun ([FADE](https://arxiv.org/abs/2611.03625)).
3. **A tiny pass-rate predictor over Countdown's explicit features** (number count, target, solution count), in the spirit of GPS or FADE. This is my extrapolation; no paper tests hand features.
4. **SARA or Pilot-Commit allocation.** Cost: MS, meaning two vLLM calls per step, which adds latency. Pilot-Commit's off-policy delay would need Tunix changes.
5. **History-based methods** (GRESO, DPS, MaPP, BOTS). These fit only with a pool small enough for repeat visits, for example 2k-prompt CD-34 subsets as used by MaPP.

Under PPO with a learned baseline, all-fail groups still produce nonzero advantages, so the zero-variance rationale for filtering is weaker. SARA's PPO numbers are the only PPO Countdown evidence here.

### Gaps
- No paper evaluates any of these methods at the reader's scale (Qwen3-0.6B-class models, 100k procedural Countdown goals).
- No paper compares selection with hindsight relabeling (the reader's HER) as competing ways to rescue all-fail groups.
