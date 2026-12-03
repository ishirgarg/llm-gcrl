# TMD and QRL as online methods, and whether they transfer to LLM post-training

Bottom line: QRL has a small online evaluation (three Fetch tasks, 50-step episodes, its own authors). TMD has no online evaluation that I could find, and its title says "Offline", so the "TMD as an online method" premise is not supported by any published result. I found no application of either method, or of any quasimetric, to language models. My main inference is that the optimal distance both methods target is close to meaningless on raw token prefixes, for a reason other than prefix trees not merging (see the last question).

Reading caveat: I read papers through a fetch tool that summarizes page text. Where equations or numbers carry weight I re-queried them, but check them against the PDFs before quoting. Equation numbers differ between TMD v1 and v2; the numbers below are v2.

## What is TMD, and what does it optimize?

### Takeaway
TMD is Temporal Metric Distillation (Myers, Zheng, Eysenbach, Levine; arXiv 2509.20478; NeurIPS 2025). It trains a contrastive Monte Carlo distance and adds two invariance losses inside a quasimetric architecture, which moves the distance from the behavior policy's value toward the optimal one, including under stochastic dynamics. Its reported gains are real but narrower than the headline suggests, and its table omits HIQL.

### Cited Findings
**Identity**
- Title "Offline Goal-conditioned Reinforcement Learning with Quasimetric Representations"; authors Vivek Myers, Bill Chunyuan Zheng, Benjamin Eysenbach, Sergey Levine; v1 24 Sep 2025, v2 2 Dec 2025 — [arXiv](https://arxiv.org/abs/2509.20478). Venue NeurIPS 2025 poster — [NeurIPS](https://neurips.cc/virtual/2025/poster/118249). Code at vivekmyers/tmd-release — [project site](https://tmd-website.github.io/).
- One search-result summary named the second author as Chongyi Zheng; the arXiv page, project site and NeurIPS page all say Bill (Chunyuan) Zheng, so that summary is wrong — [arXiv](https://arxiv.org/abs/2509.20478).

**What it learns**
- The target is the successor distance, a log ratio of discounted occupancies: d((s,a),g) = -log[ P(s+ = g | s,a) / P(s+ = g | g) ], with optimal form d*((s,a),g) = log V*_g(g) - log Q*_g(s,a) — [TMD v2](https://arxiv.org/html/2509.20478v2).
- The distance is defined on S×A ∪ S, with an encoder φ(s,a) and an encoder ψ(s) for states and goals, joined by an MRN quasimetric (K = 8 components in the implementation). IQE is mentioned only as a future option — [TMD v1](https://arxiv.org/html/2509.20478v1).

**Objective (v2 Eq. 27)**: L_TMD = L_NCE(φ,ψ) + ζ·(L_I(φ,ψ) + L_T(φ,ψ̄)) — [TMD v2](https://arxiv.org/html/2509.20478v2).
- L_NCE: backward InfoNCE with critic f(s,a,g) = -d((s,a),g), where goals come from K ~ Geom(1-γ) steps ahead. Alone, this recovers the behavior policy's distance, not the optimal one.
- L_I = Σ_{i,j} d(ψ(s_i), φ(s_i,a_j)): pushes the distance from a state to any batch action at that state toward 0.
- L_T = Σ_{i,j} D_T( d(φ(s_i,a_i),ψ(g_j)), d(ψ(s_i'),ψ(g_j)) - log γ ), with D_T(d,d') = exp(d-d') - d, and a stop-gradient on ψ̄ instead of a target network.
- Hyperparameters: ζ = 0.01 or 0.1, γ = 0.995, batch 256; about 22 GPU-hours per state-based run — [TMD v1](https://arxiv.org/html/2509.20478v1).

**Theory**
- For a policy with full state and action coverage, repeated application of path relaxation, T and I converges pointwise to d*. The operator is not a contraction, so the proof uses monotonicity — [TMD v1](https://arxiv.org/html/2509.20478v1).

**Results (offline OGBench only, 6 seeds, 5 tasks per environment; success %)** — [TMD v2](https://arxiv.org/html/2509.20478v2), [TMD v1](https://arxiv.org/html/2509.20478v1)

| Environment | TMD | CMD | CRL | QRL | GCIQL | GCIVL |
|---|---|---|---|---|---|---|
| humanoidmaze_medium_stitch | 68.5 | 64.8 | 36.2 | 18.0 | 12.1 | 12.3 |
| humanoidmaze_large_stitch | 23.0 | 9.3 | 4.0 | 3.5 | 0.5 | 1.2 |
| antmaze_large_stitch | 37.3 | 29.0 | 10.8 | 18.4 | 7.5 | 18.5 |
| antmaze_teleport_explore (stochastic) | 49.6 | 0.2 | 19.5 | 2.3 | 7.3 | 32.0 |
| pointmaze_teleport_stitch (stochastic) | 29.3 | 15.7 | 4.1 | 8.6 | 25.2 | 44.4 |
| scene_noisy | 19.6 | 4.0 | 1.2 | 9.1 | 25.9 | 26.4 |
| antmaze_large_navigate | 81.5 | 84.1 | 82.7 | 74.6 | 34.2 | 15.7 |

- Ablations on pointmaze_teleport_stitch: full 29.3; no contrastive 9.8; no L_I 13.3; no L_T 18.5; no stop-gradient 18.7; ℓ2 instead of D_T 16.1; BCE 15.1 — [TMD v1](https://arxiv.org/html/2509.20478v1).

**Problems in the source**
- The text claims TMD beats CRL and QRL by "over 33x" on pointmaze_teleport_stitch, but the table gives about 7x and 3.4x, and GCIVL and GCBC beat TMD on that row — [TMD v2](https://arxiv.org/html/2509.20478v2).
- The GCBC/GCIQL/GCIVL entries for antmaze_medium_navigate (29.0, 12.1, 12.3) duplicate the humanoidmaze_medium_stitch row, while OGBench gives 29/71/72 for GCBC/GCIQL/GCIVL. This looks like a copy error in the TMD table — [TMD v2](https://arxiv.org/html/2509.20478v2), [OGBench](https://arxiv.org/html/2410.20092).
- The TMD table has no HIQL column. OGBench's HIQL scores are higher on stitch tasks TMD highlights: antmaze-large-stitch 67 vs 37.3, humanoidmaze-medium-stitch 88 vs 68.5, humanoidmaze-large-stitch 28 vs 23.0 — [OGBench](https://arxiv.org/html/2410.20092).

### Inferences
- Mechanism (my reading of the losses): L_T is the expectation part of a Bellman backup. D_T is minimized when e^{-d} = E[e^{-d'}], which I derived by setting its gradient to zero, so e^{-d((s,a),g)} = γ E[e^{-d(s',g)}]. L_I supplies the max: if d(s,(s,a)) = 0, the triangle inequality gives d(s,g) ≤ d((s,a),g) for every action, so d(s,g) behaves like min_a. The architecture supplies path relaxation. This gives a max backup with no expectile and no separate target network.
- The MQE paper prints the same divergence as exp(d-d') - d' ([MQE v3](https://arxiv.org/html/2511.07730v3) Eq. 10). As a function of d that has no stationary point, so it is likely a typo or a different convention.
- Cross-paper comparison with HIQL is fair only loosely, though TMD itself reuses OGBench reference numbers for most baselines.

### Gaps
- Alternate meanings of the acronym: a regret-analysis paper uses "TMD" as the name of an online-learning oracle ([arXiv 1905.06466](https://arxiv.org/pdf/1905.06466)), seen in a search snippet only, and I could not confirm its expansion. Temporal Difference Models ("TDM", Pong et al.) is a near-collision I recall from memory and did not verify. In a quasimetric context I found no competing meaning.
- I did not independently re-count the 80-task aggregate. A fetch-tool count over the table has TMD highest in 10 of 16 rows, ignoring HIQL.

## What is QRL, and how does it handle constraints and stochasticity?

### Takeaway
QRL (Wang, Torralba, Isola, Zhang; ICML 2023; arXiv 2304.01203) learns -V* directly by maximizing distances between random pairs while holding each observed transition's distance at or below its cost. It is derived for deterministic dynamics, and its per-transition constraint is the part that breaks under stochasticity.

### Cited Findings
- Identity, code (quasimetric-learning/quasimetric-rl) and project page — [arXiv](https://arxiv.org/abs/2304.01203).
- Ideal objective (Eq. 9): max_θ E_{s,g}[d_θ(s,g)] s.t. d_θ(s,s') ≤ -r for every transition — [QRL](https://arxiv.org/html/2304.01203v7).
- Practical objective (Eq. 12): min_θ max_{λ≥0} -E_{s,g}[φ(d_θ(s,g))] + λ(E[relu(d_θ(s,s')+r)²] - ε²), with ε = 0.25 and φ(x) = -softplus(500-x, β=0.01), which down-weights distances that are already large — [QRL](https://arxiv.org/html/2304.01203v7).
- Theorem 1: -V* is a quasimetric for any MDP, every quasimetric is the optimal value of some MDP, and on-policy values generally are not quasimetrics. Theorem 2: exact recovery when optimizing over all quasimetrics, given coverage. A later theorem gives an approximate version under the relaxed constraint — [QRL](https://arxiv.org/html/2304.01203v7).
- The method is "derived with the assumption that the environment dynamics P are deterministic"; the paper treats image observations as a partial violation of this — [QRL](https://arxiv.org/html/2304.01203v7).
- Actions are not in the quasimetric. A latent model T(z,a) = g(z,a) + z is trained with a symmetric squared-distance loss, Q*(s,a;g) ≈ -[d^z(T(z,a), z_g) - r], and the policy minimizes d^z(T(f(s),a), f(g)). The paper leaves guarantees for this Q* and policy step as future work — [QRL](https://arxiv.org/html/2304.01203v7).
- Architecture: IQE in the main method, with MRN as an online comparison — [QRL](https://arxiv.org/html/2304.01203v7). IQE ([arXiv 2211.15120](https://arxiv.org/abs/2211.15120), Wang & Isola, NeurIPS 2022 NeurReps workshop) defines four desirable properties for quasimetric models and satisfies them. MRN ([arXiv 2208.08133](https://arxiv.org/abs/2208.08133), Liu, Feng, Liu, Stone) writes Q(s,a,g) as a negated metric plus an asymmetric residual, and reports better sample efficiency on 12 GCRL benchmarks.
- Stochastic evidence: OGBench says value-only methods such as HIQL and QRL are optimistically biased under stochasticity. QRL scores 4 on pointmaze-teleport-navigate against GCIVL 45 and HIQL 18 — [OGBench](https://arxiv.org/html/2410.20092).
- Conflicting statements on the triangle inequality: QRL Theorem 1 covers any MDP ([QRL](https://arxiv.org/html/2304.01203v7)); CMD says prior stochastic temporal-distance definitions violate it and that hitting-time definitions break down ([CMD abstract](https://arxiv.org/abs/2406.17098), [CMD v1](https://arxiv.org/html/2406.17098v1)); TMD says it holds for temporal distances even when stochastic ([TMD v2](https://arxiv.org/html/2509.20478v2)).
- CMD's successor distance is a quasimetric even for a fixed policy on an uncontrolled chain, proved via an occupancy-ratio lemma, but its theory requires discrete states — [CMD v1](https://arxiv.org/html/2406.17098v1).

### Inferences
- The triangle-inequality conflict is mostly about different objects. The optimal expected additive cost does satisfy it by policy composition (first go to w, then to g), which matches QRL's theorem. QRL's stochastic failure comes from the constraint: one lucky teleport forces d(s,s') ≤ 1 although the true expected cost is larger, which gives the optimism OGBench reports. So the triangle inequality is not the broken part; the local constraint is.
- TMD avoids that by averaging in exponential space (L_T) rather than constraining each sample. I did not find a paper stating this exact contrast.

### Gaps
- I did not see a worked counterexample for QRL's failure in the text available to me (CMD Appendix H was truncated).
- I could not reconcile QRL's headline maze2d improvement percentages with its table averages (below), so I report only the table.

## How do they perform online? What did each paper actually test?

### Takeaway
QRL is the only one of the two with online results: Fetch only, with 50-step episodes, from its own authors. TMD, and its successor MQE, are offline only. I found no independent large-scale online re-evaluation of QRL or TMD. The one online test of a quasimetric head in a discrete environment (CMD, 500M transitions) did worse than plain contrastive RL.

### Cited Findings
| Method | Offline | Online | Source |
|---|---|---|---|
| QRL (2023) | maze2d, discretized MountainCar | FetchReach, FetchPush, FetchSlide (state); Reach, Push (image) | [QRL](https://arxiv.org/html/2304.01203v7) |
| CMD (2024) | synthetic 2D, AntMaze | none in paper | [CMD v1](https://arxiv.org/html/2406.17098v1) |
| TMD (2025) | OGBench | none; site and paper frame it as offline | [site](https://tmd-website.github.io/), [TMD v2](https://arxiv.org/html/2509.20478v2) |
| MQE (2025/26) | OGBench, BridgeData real robot | none; online listed as future work | [MQE v3](https://arxiv.org/html/2511.07730v3) |
| Eik-QRL/Eik-HiQRL (2025/26) | OGBench | small appendix: Pointmaze, FetchReach | [Eik](https://arxiv.org/html/2512.12046v2) |

**QRL online**
- Reports 4.9× sample efficiency over Contrastive RL on state FetchPush and 2.7× on state FetchSlide. The ratio is where QRL's smoothed success first exceeds Contrastive RL's final performance at 10⁶ samples — [QRL](https://arxiv.org/html/2304.01203v7).
- Setup: 5 seeds, 50-step episodes, 200 random prefill episodes, 10 rollouts per 500 gradient steps, batch 256, N(0, 0.3²) exploration noise, adaptive entropy. Baselines also include DDPG with relabeling plus IQE or MRN Q-functions. Image FetchSlide was dropped because no method got non-trivial success — [QRL](https://arxiv.org/html/2304.01203v7).
- The authors argue QRL is less sensitive to exploration noise since it estimates optimal rather than on-policy values. Quasimetric-aware exploration is listed only as future work — [QRL](https://arxiv.org/html/2304.01203v7).

**QRL offline (own paper)**
- Maze2d normalized return, single-goal: QRL 142.27, MSG 105.80, Contrastive RL 62.29. Multi-goal: QRL 162.94, Contrastive RL 150.69 — [QRL](https://arxiv.org/html/2304.01203v7).

**QRL offline (independent, [OGBench](https://arxiv.org/html/2410.20092))**
- The paper says QRL significantly leads only in PointMaze. Examples: pointmaze-large-stitch QRL 84 vs HIQL 13; pointmaze-giant-navigate 68 vs HIQL 46.
- It collapses on manipulation and Powderworld: puzzle-3x3-play 1 vs GCIQL 95; cube-single-play 5 vs 68; scene-play 5 vs 51; powderworld-easy-play 12 vs GCIVL 99.

**TMD vs QRL in the follow-up from overlapping authors ([MQE v3](https://arxiv.org/html/2511.07730v3))**
- pointmaze-giant-stitch: QRL 49.7, TMD 9.1, MQE 59.2. antmaze-colossal-navigate: QRL 0, TMD 22.3, MQE 48.6. humanoidmaze-giant-stitch: QRL 0.4, TMD 6.3, MQE 26.5. antmaze-large-explore: QRL 0, TMD 0.9, MQE 67.7.
- Ablation on humanoidmaze-giant-stitch: fixed one-step waypoints score 0%, fixed k' = 50 scores 1.7%, the mixed scheme 26.5%; removing L_I drops it to 7.9%.

**Later online work**
- Eik-QRL/Eik-HiQRL Appendix H.6 compares QRL with its variants online. Pointmaze (3 seeds): all learn, Eik-HiQRL best. FetchReach (5 seeds): QRL and Eik-QRL nearly identical. No budget or table numbers are stated — [Eik](https://arxiv.org/html/2512.12046v2). A search-result summary called this ICLR 2026, but the arXiv page names no venue.
- Bortkiewicz et al. (arXiv 2510.21995) is online, 500M transitions, on a discrete Sokoban-like grid. CMD gets lower success and a wider generalization gap than CRL, which the authors attribute to symmetric dynamics. It does not test QRL or TMD — [paper](https://arxiv.org/html/2510.21995v1).
- JaxGCRL's listed baselines are CRL, PPO, SAC, SAC+HER, TD3, TD3+HER, with no QRL listed — [repo](https://github.com/MichalBortkiewicz/JaxGCRL).
- TLDR (arXiv 2407.08464) uses temporal-distance representations online for Go-Explore-style unsupervised GCRL on six locomotion environments. It contrasts itself with QRL rather than extending it. I saw snippets only — [PMLR](https://proceedings.mlr.press/v270/bae25a.html).

### Inferences
- "QRL works online" rests on 50-step tasks, far shorter than the token lengths here, and on a sample-efficiency ratio against one baseline. Treat it as evidence of feasibility, not as a claim about long-horizon online performance.
- Online TMD is plausible but unevidenced. The contrastive term is well tested online through CRL. Risks specific to online use: the fixed-point theorem assumes full coverage, the replay mixture is non-stationary, and the DDPG+BC term has no fixed behavior policy to clone.
- The CMD result is weak evidence against quasimetric heads in discrete settings, but its stated cause (symmetric dynamics) does not carry to text, which is sharply asymmetric.

### Gaps
- I found no 2026 paper running TMD or QRL online at scale. Search coverage of late-2026 preprints may be incomplete, so this means "not found", not "does not exist".
- I could not read off JaxGCRL's available energy functions from the README, so a quasimetric energy could exist in `losses.py`.

## What are their structural assumptions?

### Takeaway
Both need goals that live in state space and a useful encoder. QRL assumes determinism and an action-free distance with a latent model. TMD allows stochasticity, but its action-conditioned critic is paired with a continuous DDPG+BC extractor. Neither paper has a discrete-action design for large action spaces.

### Cited Findings
| Property | QRL | TMD | Source |
|---|---|---|---|
| Dynamics | Deterministic derivation | Stochastic allowed | [QRL](https://arxiv.org/html/2304.01203v7), [TMD v1](https://arxiv.org/html/2509.20478v1) |
| Distance domain | State to state | S×A ∪ S | same |
| Value semantics | -V*, additive cost | Log occupancy ratio, discounted | same |
| Actions in value | Through latent T(z,a) | Through φ(s,a) | same |
| Policy extraction | Minimize d through T (reparameterized, with entropy online) | DDPG+BC (Eqs. 29–30) | same, [TMD v2](https://arxiv.org/html/2509.20478v2) |
| Discrete actions | Only 3-action MountainCar: one-hot in T, greedy, no policy net, offline | Not discussed | [QRL](https://arxiv.org/html/2304.01203v7), [TMD v1](https://arxiv.org/html/2509.20478v1) |
| Stitching route | Triangle inequality plus maximization | Architecture plus L_I, L_T | same |

- CMD lists AWR as an alternative regularizer for extraction ([CMD v1](https://arxiv.org/html/2406.17098v1)). Eik-HiQRL trains both levels with AWR ([Eik](https://arxiv.org/html/2512.12046v2)). MQE keeps DDPG+BC ([MQE v3](https://arxiv.org/html/2511.07730v3)).
- CRTR plans with Best-First Search or greedily over latent distances in fully discrete domains. Rubik's Cube A* success is 0.63 vs CRL 0.54 at a 6000-node budget; mean solution length without search is about 449 vs 1830, optimal 26. It is offline — [CRTR](https://arxiv.org/html/2508.13113v2).
- Eik-QRL assumes unit-speed isotropic dynamics and Lipschitz values, and its authors say contact and categorical structure hurts it — [Eik](https://arxiv.org/html/2512.12046v2).
- The stitching paper argues that outside small tabular settings trajectories essentially never intersect, and that bigger critics narrow generalization gaps for both TD and Monte Carlo — [paper](https://arxiv.org/html/2510.21995v1).
- OGBench's teleport environments have stochastic dynamics, while "noisy" datasets only add action noise to the behavior policy — [OGBench](https://arxiv.org/html/2410.20092).

### Inferences
- TMD's stochastic-dynamics evidence therefore rests on teleport tasks, not scene_noisy. There it is mixed: best on antmaze_teleport_explore, behind GCIVL on pointmaze_teleport_stitch.
- Eik-QRL's PDE constraint needs a gradient over a smooth state space, so I would drop it for text.

### Gaps
- OGBench's handling of QRL's extraction and of Powderworld's action space was in appendices I did not reach. I recall Powderworld having discrete actions but did not confirm it, so the QRL 12 vs GCIVL 99 result may or may not be a discrete-action signal.

## Could these apply to LLMs with tokens as actions?

### Takeaway
I found nothing that applies a quasimetric to language models. Sourced neighbors exist: token-level contrastive critics without quasimetrics, and supervised remaining-step prediction in Lean. My inference: on raw prefixes, the optimal distance both methods target is nearly uninformative. A behavior-policy distance, or an abstract state like Countdown's remaining-number multiset, is where the structure has content.

### Cited Findings
**Search result: no direct application.** Several searches combining quasimetric or temporal-distance terms with LLM, text, reasoning and chain-of-thought surfaced no such paper. The closest work:
- Nath et al. (arXiv 2407.13887): the state is prompt plus tokens so far, the action is the next token, and the goal is a later token's hidden representation. Reward models get an added contrastive loss using cosine similarity (λ = 0.5), which the authors link to a Q-function up to a constant. It has no quasimetric and no explicit temporal-distance weighting. Results: AUROC gains up to 0.09 on MATH and GSM8k; majority-vote accuracy on MATH 55.6 to 59.6 with Q-value filtering; PPO weighted average gain 1.7% — [paper](https://arxiv.org/html/2407.13887).
- LeanProgress (arXiv 2502.17925, TMLR): supervised prediction of remaining Lean proof steps, 75.8% accuracy, and best-first search with a 3.8% improvement over a 41.4% baseline on Mathlib4, larger on long proofs. It is not RL and not a quasimetric, and its steps are tactics over proof states, not tokens — [arXiv](https://arxiv.org/abs/2502.17925).
- CRTR (arXiv 2508.13113, NeurIPS 2025): shows temporal contrastive learning latches onto features that stay constant within a trajectory, and fixes this with same-trajectory negatives. No language experiments. Sokoban success stays low, which the authors attribute to dead ends — [CRTR](https://arxiv.org/html/2508.13113v2).
- Not language, seen in snippets only: VLD, a distance predictor with text goals for robot navigation ([arXiv 2512.07976](https://arxiv.org/pdf/2512.07976)); DeLPI, a depth-recurrent transformer value model on gridworlds ([NeurIPS 2026](https://neurips.cc/virtual/2026/157353)); Quasimetric Decision Transformer, a thesis on RL benchmarks ([Ontario Tech](https://ontariotechu.scholaris.ca/bitstreams/f4586de4-7ce5-44e2-bded-ea52e9c29bdf/download)).

**Repo facts**
- `tools/countdown.py` has `NUMBER_RANGE = (1, 99)`, a prompt that states the target, and an exhaustive `_count_paths`. `tools/hindsight.py` notes that relabeling wrong final answers pushes the policy to give up early, and that some tokens only make sense for the original target. `configs/tunix/ppo.yaml` has a critic that is the same backbone plus a scalar value head.

### Inferences
All of this subsection is my reasoning, not sourced.

**Token-level MDP**
1. *Determinism holds exactly.* s' = s + token, so QRL's assumption is satisfied and TMD's main selling point is unneeded at this level. Randomness is in the policy, not the dynamics.
2. *Non-merging alone is not fatal.* Robot trajectories do not literally intersect either, and these methods generalize through the encoder. On a tree, d is the length difference for descendants and infinite otherwise, so all useful structure must come from the encoder mapping different wordings of the same partial progress close together. The quasimetric cannot provide that; it only constrains what the encoder has learned.
3. *Full control is the actual problem.* From almost any prefix the policy can emit `<answer>expr</answer>` directly. So d*(s, "answer equals v") is about the length of the expression, regardless of how hard finding it is. Q* gaps are near zero during reasoning, and the only credit goes to answering sooner. d* describes an unbounded solver, while the actual difficulty is the model's limited computation. A TMD or QRL fixed point, if reached, would teach "skip the reasoning", which is an amplified version of the give-up-early effect already noted in `tools/hindsight.py`.
4. *So the behavior distance may be the more useful one.* d^π asks how likely and how soon this model reaches g from here. That is a quasimetric under CMD's theory for a fixed policy, and CMD's discrete-state requirement fits text. This inverts the usual ranking, where optimality is the reason to add distillation.
5. *Goals are sets, and states contain the goal.* "Answer equals v" is a set of leaves. d(s,G) = min over x in G keeps the s-to-w-to-G inequality, but d(G,·) has no meaning. Also, the prompt states the target and the reasoning refers to it, so f(s) is not independent of g, which the factorization d(f(s), f(g)) needs. A goal-free prefix encoding is required, and relabeling then needs masking.
6. *Horizon.* γ = 0.995 gives γ^1000 ≈ 0.007 over 1000 tokens, and one-step backups failed long-horizon tasks in MQE. Use sentence or equation boundaries as steps (semi-MDP), and multistep waypoints.
7. *Extraction.* DDPG+BC cannot differentiate through tokens, and QRL's T(z,a) means one model call per candidate over a huge vocabulary. Workable options are AWR on sampled tokens, potential-based shaping inside GRPO/PPO (the classic Ng et al. result, from memory), or re-ranking at segment boundaries as in LeanProgress.
8. *Spurious features.* Numbers in the prompt are constant within a trajectory, so a contrastive encoder can match on them. CRTR's same-trajectory negatives are needed here.

**Abstract level: remaining-number multiset**
- States do merge, including across problems: (3,7,25,50) with 3+7 and (4,6,25,50) with 4+6 both reach {10,25,50}. Literal stitching exists, so hindsight transfers across instances.
- Every full solution with n numbers takes exactly n-1 operations, so d is in {0,...,n-1,∞}, and shortest-path length carries no information. The quasimetric reduces to a reachability order, and the triangle inequality becomes transitivity. That is still valuable, because it is a solvability heuristic. From `_count_paths`, n = 4 has 6·6 × 3·6 × 1·6 = 3888 paths, so ground truth is cheap.
- Abstraction brings stochasticity back if the model makes arithmetic slips or skips steps, which is the only place TMD's advantage over QRL could matter here.

**Experiment 1: abstract Countdown, no LLM training (CPU or one GPU, hours)**
- Question: does quasimetric structure help where merges actually exist?
- Data: random operation chains, with a knob p for stochastic arithmetic errors. First measure the merge rate; with numbers up to 99 it may be low, in which case also try a smaller range.
- Models with one shared set encoder: an unconstrained MLP or bilinear head; IQE or MRN with supervised BCE; QRL (Eq. 12); TMD (Eq. 27, discrete action as pair and operation).
- Test: held-out (s,g) pairs never seen on one trajectory but connected through a shared intermediate. Ground truth from exhaustive search. Metrics: reachability AUROC, and BestFS node expansions to solve.
- Decision: require a quasimetric head to beat the unconstrained head by at least 0.03 AUROC over 5 seeds at p = 0, or drop the quasimetric idea for this project. Prediction: QRL degrades faster than TMD as p rises. If it does not, TMD has no case here.

**Experiment 2: text-level critic, then shaping (existing rollouts, then Tunix)**
- Stage A, offline on saved rollouts: at sentence or equation boundaries of frozen hidden states, with the target masked from the prefix, compare (a) the PPO-style scalar critic, (b) an IQE or MRN head with a contrastive loss and same-trajectory negatives (behavior distance), and (c) the same with L_I and L_T added (TMD).
- Metrics: AUROC for "this prefix ends at value v" on held-out goals, and how much d changes during reasoning versus at the answer tag.
- Prediction: (b) beats (c), and (c) concentrates its signal at the answer tag. If (c) wins clearly, my full-control argument is wrong or irrelevant in practice.
- Stage B, only if (b) or (c) beats (a) by a clear margin: add shaping d(s_t,g) - d(s_{t+1},g) to GRPO advantages with `HER_SOURCE=attempts`, PACK=1 per the user's standing preference, 3 seeds, compared with GRPO+HER via `tools/rl_eval.py`.

### Gaps
- No source tests the full-control argument, and I could not find anyone who has measured d* or d^π on token prefixes.
- Intermediate operations are not currently parsed: `_CLAIM` and `value` in `tools/hindsight.py` and `tools/countdown.py` accept only complete expressions over all numbers. Using rollouts in Experiment 1 needs a new parser, and its reliability on real model text is unknown.
- I did not open "Intrinsic-Energy JEPAs Induce Quasimetric Spaces" ([arXiv 2602.12245](https://arxiv.org/html/2602.12245)) or ProQ ([arXiv 2506.18847](https://arxiv.org/html/2506.18847v2), offline, snippet only) beyond search results. Either could bear on latent abstraction.
