# Core goal-conditioned RL outside LLMs: history from 1993 to November 2026 and census by idea family

**Read-depth tags.** **[Full]**: I read the extracted PDF text directly, covering the method, results tables and conclusions, though not every appendix. **[Summarized]**: a whole HTML page went through a summarizing fetch tool, so numbers are probably right but can carry extraction errors, and should be re-checked before quoting. **[Abstract]**: arXiv or proceedings landing page only. **[Snippet]**: search-result text only, paper not opened. **"(prior)"** means the fact and its depth come from the earlier notes `gcrl_state_of_art.md` or `tmd_qrl_online.md` and were not re-read here. Their tags map as T→Full, H→Summarized, A→Abstract, S→Snippet.

**"Tried on LLMs" column.** "yes" means I saw a paper applying the idea to a language model. "adjacent" means a language-model paper uses a close relative, and the cell names it. "not found" means no hit in what I read. It does not mean none exists. I ran dedicated LLM searches only for quasimetrics (prior) and for goal selection and relabeling (here), not for each method. I never write "no", because I cannot verify absence.

**Score caveat.** Scores are each paper's own numbers against its own tuned baselines. Almost none are independently replicated. OGBench scores average 5 test goals per task, so 20 usually means one goal solved and four at zero.

## Origin story and chronological arc: what motivated each turning point, and what did it leave open?

### Takeaway
GCRL has asked five questions in sequence. How do we generalize across goals (1993 to 2015)? How do we get signal from sparse goals (2017)? What should the agent practice (2017 to 2020)? What is the right value object: reachability, density or distance (2019 to 2023)? How do we survive long horizons (2023 to 2026)? The current frontier reduces bootstrap depth and builds temporal geometry into the critic. Stochasticity, manipulation-style combinatorics and non-state goals remain open.

### Cited Findings

In the "left open" column, a link means a later paper states the gap. A dagger (†) means it is my reading.

| Year | Turning point | Problem that motivated it | What it left open | Depth |
|---|---|---|---|---|
| 1992/93 | [Feudal RL](https://papers.nips.cc/paper/1992/hash/d14220ee66aeec73c49038385428ec4c-Abstract.html) (Dayan, Hinton; NIPS 5): a Q-learning hierarchy where managers set tasks for sub-managers | Learning time scales badly; work at multiple resolutions | How to learn goal spaces with function approximation; [FuN](https://arxiv.org/abs/1703.01161) picks this up in 2017 | [Snippet] |
| 1993 | [Learning to Achieve Goals](https://mlanthology.org/ijcai/1993/kaelbling1993ijcai-learning) (Kaelbling; IJCAI, pp. 1094-1099): DG-learning | Q-learning can handle changing goals but ignores their structure. Goal knowledge should transfer. Tested in a moderately large, synthetic, **non-deterministic** domain, beating Q-learning. The abstract says relaxation techniques apply | Scaling past moderate state spaces† | [Abstract] |
| 1999 | [Options](https://people.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf) (Sutton, Precup, Singh; AIJ 112): closed-loop temporally extended actions, an SMDP layer, intra-option learning | Temporal abstraction in the MDP framework | Where options and subgoals come from† | [Snippet] |
| 2011 | [Horde](https://www.cs.huji.ac.il/~jeff/aamas11/papers/A6_R70.pdf) (Sutton et al.; AAMAS, pp. 761-768): many demons, each an off-policy GVF with its own policy, reward and termination | Learn general world knowledge from unsupervised sensorimotor data on a robot | One demon per question, so no generalization across goals†. Search summaries say scale was argued rather than shown, and that [White et al. 2012](https://arxiv.org/pdf/1206.6262) later learned value functions for a thousand policies in real time on a robot | [Snippet] |
| 2015 | [UVFA](https://proceedings.mlr.press/v37/schaul15.html) (Schaul et al.; ICML): V(s,g), factorized into state and goal embeddings | Generalize values to unseen goals | Where the signal comes from when goals are rarely reached† | [Abstract] |
| 2017 | [HER](https://arxiv.org/abs/1707.01495) (Andrychowicz et al.): relabel failures with achieved goals | Binary rewards with no reward engineering; off-policy learning only. Described as an implicit curriculum | Off-policy only, which [HPG](https://arxiv.org/abs/1711.06006) addresses. Bias under stochasticity, per [USHER](https://arxiv.org/abs/2207.01115). Object tasks reward trajectories that never touch the object, per [HInt](https://arxiv.org/abs/2505.03172) | [Abstract] |
| 2017 to 2019 | [Hindsight Policy Gradients](https://arxiv.org/abs/1711.06006) (Rauber et al.; ICLR 2019): importance-weighted hindsight for on-policy learning | Bring hindsight to policy gradient methods | Variance and bias behavior is not stated in what I saw (gap) | [Snippet] |
| 2017 to 2018 | [GoalGAN](https://arxiv.org/abs/1705.06366), [asymmetric self-play](https://arxiv.org/abs/1703.05407), [IMGEP](https://arxiv.org/abs/1708.02190) | What should the agent practice when no goal distribution is given? | Coverage guarantees, which [Skew-Fit](https://arxiv.org/abs/1903.03698) adds | [Abstract] |
| 2018 | [TDM](https://arxiv.org/abs/1802.09081) and [RIG](https://arxiv.org/abs/1807.04742) | TDM: goal values trained model-free for model-based control. RIG: goals from raw images with a learned reward | Good distance functions; [DISCERN](https://arxiv.org/abs/1811.11359) argues pixel distance is wrong and learns a controllability-aware reward | [Abstract] |
| 2018 to 2019 | [HIRO](https://arxiv.org/abs/1805.08296), [HAC](https://arxiv.org/abs/1712.00948), [SoRB](https://arxiv.org/abs/1906.05253), [LEAP](https://arxiv.org/abs/1911.08453), [SGT](https://arxiv.org/abs/1906.05329) | Goal RL fails at long horizons, so plan over subgoals. SGT introduces a dynamic programming equation that replaces Bellman with recursive midpoints | Non-stationary low levels and value noise at distance, later addressed by [HIQL](https://arxiv.org/abs/2307.11949) | [Abstract] |
| 2019 | [GCSL](https://arxiv.org/abs/1912.06088) (Ghosh et al.): "any trajectory is a successful demonstration" of reaching its own final state | Value-based sparse RL is brittle | Policy may not improve, per [Eysenbach et al. 2022](https://arxiv.org/abs/2206.03378). Stitching, per [Ghugare et al. 2024](https://arxiv.org/abs/2401.11237) | [Abstract] |
| 2019 to 2021 | [Go-Explore](https://arxiv.org/abs/1901.10995) and [First return, then explore](https://arxiv.org/abs/2004.12919) | Agents forget how to reach promising states. Goal-conditioned return helps efficiency and stochastic environments | Simulator resets in the first version† | [Abstract] |
| 2020 to 2021 | [C-learning](https://arxiv.org/abs/2011.08909), [Rewriting History](https://arxiv.org/abs/2002.11089), [FB](https://arxiv.org/abs/2103.07945), [Blier et al.](https://arxiv.org/abs/2101.07123) | What does relabeling compute? C-learning: future-state density via a classifier. Rewriting History: "hindsight relabeling is inverse RL". FB and Blier: successor measures, finite variance where exact goal hits are infinitely sparse | Which features generalize, and FB's fixed low rank, per [FB π-Switch](https://arxiv.org/abs/2605.13207) | [Abstract] |
| 2021 | [kSubS](https://arxiv.org/html/2108.11204v3), [RIS](https://arxiv.org/abs/2107.00541), [Actionable Models](https://arxiv.org/abs/2104.07749), [XLand](https://arxiv.org/abs/2107.12808) | Subgoals in discrete reasoning; offline real-robot goal chaining; goal-specified games at open-ended scale | Completeness, per [Kujanpää et al.](https://arxiv.org/abs/2310.12819). Expert data dependence, per kSubS itself | Mixed |
| 2022 | [CRL](https://arxiv.org/abs/2206.07568), [WGCSL](https://arxiv.org/abs/2202.04478), [GoFAR](https://arxiv.org/abs/2206.03023), [USHER](https://arxiv.org/abs/2207.01115), [OCBC critique](https://arxiv.org/html/2206.03378) | Remove the separate representation loss; offline goal learning; correct relabeling bias | Stitching for Monte Carlo methods, per Ghugare et al. | Mixed |
| 2023 | [QRL](https://arxiv.org/abs/2304.01203), [HIQL](https://arxiv.org/abs/2307.11949), [METRA](https://arxiv.org/abs/2310.08887), [Stable CRL](https://arxiv.org/abs/2306.03346) | Build optimal value geometry into the model; offline long-horizon; unsupervised scale; real-robot CRL | Determinism in QRL ([QRL](https://arxiv.org/html/2304.01203v7)); QRL collapse on manipulation ([LAVL](https://arxiv.org/abs/2605.25740)) | Mixed |
| 2024 | [OGBench](https://arxiv.org/abs/2410.20092), [CMD](https://arxiv.org/abs/2406.17098), [HILP](https://arxiv.org/abs/2402.15567), [JaxGCRL](https://arxiv.org/abs/2408.11052), [Closing the Gap](https://arxiv.org/abs/2401.11237) | Earlier offline GCRL used tasks not built for it; stochastic temporal distances; stitching as combinatorial generalization | No method works across categories, per OGBench | Mixed |
| 2025 | [Horizon Reduction/SHARSA](https://arxiv.org/abs/2506.04168), [QC](https://arxiv.org/abs/2507.07969), [DQC](https://arxiv.org/abs/2512.10926), [TRL](https://arxiv.org/abs/2510.22512), [TMD](https://arxiv.org/abs/2509.20478), [MQE](https://arxiv.org/abs/2511.07730), [GAS](https://arxiv.org/html/2506.07744v3), [1000 Layers](https://arxiv.org/abs/2503.14858), [MAGELLAN](https://arxiv.org/abs/2502.07709) | With 1B transitions, TD bias still accumulates, so the fix is shorter bootstrap chains | TRL's unbiased stochastic update; DQC's stochastic shortcuts | Prior; GAS [Summarized] |
| 2026 | [LAVL](https://arxiv.org/abs/2605.25740), [DCRL](https://arxiv.org/abs/2609.02237), [GTRL](https://arxiv.org/abs/2609.33259), [BGP](https://arxiv.org/abs/2610.40130), [GITA](https://arxiv.org/abs/2610.00849), [ChronoForest](https://arxiv.org/abs/2606.06618), [Beyond Success Rates](https://www.alphaxiv.org/abs/2602.05459) | Value overgeneralization; parent-before-child bootstrapping; stochastic mirages; timescale tradeoffs | Stochastic recursive updates and when hierarchy helps ([DCRL](https://arxiv.org/abs/2609.02237)). See the pitfalls section | Mixed |

Seed surveys: [Liu, Zhu, Zhang, IJCAI-ECAI 2022 survey track](https://arxiv.org/abs/2201.08299) [Abstract] and [Colas et al., JAIR 2022](https://arxiv.org/abs/2012.09830) [Abstract], which frames "autotelic" agents and classifies goal representations. I read neither in full, so neither shaped this arc beyond its scope statement.

### Inferences
- Kaelbling's abstract already pairs goal knowledge transfer with "relaxation", and the test domain is non-deterministic. If the full text means all-pairs style relaxation, TRL and DCRL are recognizably descended from it, and the stochastic problem they exclude was present at the start. I read only the abstract, so this link is tentative.
- The field's arc moves from data tricks to architecture tricks. HER changes the replay distribution, CRL changes the loss, QRL and LAVL change the critic's parameterization, and TRL and DCRL change the backup graph.

### Gaps
- I could not open the full text of Kaelbling 1993, Horde or Options. Precise claims about DG-learning's algorithm are unverified.
- HER's venue is not on its arXiv page. NIPS 2017 is my recollection, not verified here.
- Schmidhuber's early subgoal work and Dayan's successor representation are likely part of this origin story. I did not verify citations for them, so they are omitted.

## Goal selection and exploration: what should be sampled as a goal?

### Takeaway
The proposed answers form a progression: intermediate difficulty, low-density or maximum-entropy goals, learning progress, predicted novelty, reachability frontiers, then LLM-judged interestingness. Recent work sharpens "frontier" using reachability failures, and one result suggests a single hard goal can be enough. I found no head-to-head across these criteria. Goal selection is also the family with the clearest existing LLM uptake.

### Cited Findings

| Paper | Core idea | Motivating problem | Best result | Known limitation | Tried on LLMs | Depth |
|---|---|---|---|---|---|---|
| [GoalGAN](https://arxiv.org/abs/1705.06366) (Florensa et al.; ICML 2018) | Adversarial generator proposes goals at suitable difficulty | Single-reward RL does not scale to many tasks | Learns wide task sets and sparse tasks with no prior knowledge | No numbers on page | not found | [Abstract] |
| [Asymmetric self-play](https://arxiv.org/abs/1703.05407) (Sukhbaatar et al.; ICLR 2018) | Alice sets tasks, Bob undoes or repeats | Unsupervised exploration curriculum | Fewer later supervised episodes, sometimes higher final reward | Needs reversible or resettable environments | not found | [Abstract] |
| [Asymmetric self-play for manipulation](https://arxiv.org/abs/2101.04882) (OpenAI; 2021) | Alice's trajectories relabeled as goal demos for Bob | Discover goals with no human priors | Generalizes to unseen table setting, stacking, simple puzzles | No numbers in abstract | not found | [Abstract] |
| [IMGEP](https://arxiv.org/abs/1708.02190) (Forestier et al.; JMLR 2022) | Self-generated goals chosen by intrinsic reward; skills become stepping stones | Child-like autonomous exploration | Real humanoid in goal spaces of several hundred dimensions with distractors | Not stated on page | adjacent: MAGELLAN uses learning progress | [Abstract] |
| [RIG](https://arxiv.org/abs/1807.04742) (Nair et al.; NeurIPS 2018) | Sample goals from a learned latent prior, with latent reward and relabeling | Test goals unknown; images | Real-robot off-policy from images | No figures on page; prior covers only what data shows† | not found | [Abstract] |
| [Skew-Fit](https://arxiv.org/abs/1903.03698) (Pong et al.; ICML 2020) | Learn a max-entropy goal distribution by skewing toward rare states | State coverage with unknown valid set | Proof of convergence to uniform over valid states under regularity; real door opening from pixels | Density estimate needed. Rare frontier goals are hard to reach, per [CE²](https://arxiv.org/pdf/2411.01396) [Snippet] | not found | [Abstract] |
| [DISCERN](https://arxiv.org/abs/1811.11359) (Warde-Farley et al.) | Jointly learn policy and goal-achievement reward in a cooperative game | Observation-space distance ignores controllability | Atari, DM Control, DM Lab | No numbers on page | not found | [Abstract] |
| [MEGA](https://arxiv.org/abs/2007.02832) (Pitis et al.; ICML 2020) | Pursue past achieved goals in sparse regions, maximizing entropy of achieved-goal distribution | Test goals too distant to give signal | "Order of magnitude" sample efficiency on mazes and block stacking | Frontier from density estimates, per CE² | not found | [Abstract] |
| [Go-Explore](https://arxiv.org/abs/1901.10995), [Nature version](https://arxiv.org/abs/2004.12919) (Ecoffet et al.) | Remember promising states, return, then explore; robustify | Agents detach from frontiers and fail to return before exploring | Montezuma over 43k mean without domain knowledge, over 650k with; Pitfall almost 60k. Goal-conditioned return helps stochastic settings | Simulator resets in the first version† | adjacent: [PrefixRL](https://arxiv.org/abs/2601.18795) conditions on prefixes of successful traces, and frames this as difficulty control (prior) | [Abstract] |
| [C-learning goal ratio](https://arxiv.org/abs/2011.08909) (Eysenbach et al.; ICLR 2021) | Derives an optimal goal-sampling ratio for Q-learning | Principled target for goal learning | Confirmed experimentally per abstract | Ratio's derivation unread | not found | [Abstract] |
| [XLand](https://arxiv.org/abs/2107.12808) (Open Ended Learning Team; 2021) | Continually changing task distribution in generated 3D multi-agent worlds | Reward scales vary across tasks, so measure generational improvement | Reward on every humanly solvable evaluation level; zero-shot to Tag and Capture the Flag | No quantitative values on page | not found | [Abstract] |
| [PEG](https://arxiv.org/abs/2303.13002) (Hu et al.; ICLR 2023 spotlight) | Plan goals through a world model to maximize exploration value | Which goal best unlocks exploration | Ant in long maze; robot arm stacking three blocks on command | Needs a good world model† | not found | [Abstract] |
| [OMNI](https://arxiv.org/abs/2306.01711) (Zhang, Lehman, Stanley, Clune; 2023) | Foundation model as a model of human interestingness, filtering learnable tasks | Learning progress leaves many learnable but dull tasks | Beats uniform and learning-progress-only baselines | No numbers on page; judge is external to the agent | yes, LLM as selector | [Abstract] |
| [Autotelic LLM exploration](https://neurips.cc/virtual/2024/101056) (Pourcel et al.; NeurIPS 2024 IMOL workshop) | LLM writes goals as reward code, sampled by learning progress | Goal spaces hard to hand-specify | Not read | Not read | yes, LLM as generator | [Snippet] |
| [Single Goal](https://arxiv.org/abs/2408.05804) (Liu, Tang, Eysenbach; 2024) | CRL with one hard goal; skills and directed exploration emerge | Whether curricula and subgoals are needed | Reach, push, then pick-and-place progression with no rewards, demos or density models | Authors say they lack a theoretical explanation | not found | [Abstract] |
| [CE²](https://arxiv.org/pdf/2411.01396) (2024) | Explore edges of latent state clusters, then launch exploration | Frontier density heuristics are imprecise and goals unreachable | Not read | Not read | not found | [Snippet] |
| [MAGELLAN](https://arxiv.org/abs/2502.07709) (Gaven et al.; ICML 2025) | Agent predicts its own competence and learning progress, generalizing across semantically related goals | Prior LP needs heavy sampling or brittle expert goal groups | Only method to fully master a large, evolving goal space in its environment; comparable to an expert-grouped LP estimator per the [search snippet](https://arxiv.org/html/2502.07709v3) | No figures read | **yes**: LLM agents trained by online RL | [Abstract] |
| [SSE](https://arxiv.org/abs/2506.21039) (ICLR 2026 per snippet) | Graph-based HRL; Frontier Experience Replay uses failures and partial successes to mark reachability | Unreliable high-level subgoals | Reported gains on long-horizon benchmarks | Not read | not found | [Snippet] |
| [SIERL](https://arxiv.org/pdf/2602.00460) (Feb 2026) | Select frontier sub-goal by cost-to-come and cost-to-go at episode start | Search-style informed exploration | Not read | Preprint | not found | [Snippet] |
| [Reset-free goal selection](https://scholarlypublications.universiteitleiden.nl/access/item%3A4196078/download) (Leiden dissertation; 2025) | Studies selection without episodic resets | Selection built for resets fails without them; under-trained policies lag frontier goals | Not read | Not read | not found | [Snippet] |

Also surfaced: [language goals in textual environments](https://arxiv.org/pdf/2207.04118) (Teodorescu et al.) [Snippet]; [LLM goal selection differs from humans](https://www.alphaxiv.org/abs/2603.03295) (Molinaro et al.; 2026), which cautions against replacing human goal selection with current models [Snippet].

### Inferences
- For LLMs, the "return" half of Go-Explore is free, because any prefix can be restored exactly. The costly half is deciding which prefix is promising. This makes frontier selection more relevant than usual and detachment less so. PrefixRL looks like an unstated Go-Explore relative, but I have not seen the paper make that link.
- Frontier measures from density estimates would need an abstract goal space for tokens. Learning progress (MAGELLAN) sidesteps that because it works on semantic goals, which may explain why it reached LLMs first.
- Liu et al.'s single-goal result, if it survives, cuts against the assumption that goal curricula are necessary, at least for CRL in simple manipulation. It has no theory, and the task count is unclear to me.

### Gaps
- No head-to-head across goal-selection criteria found. I searched for one only in passing.
- Abstract-only reads mean most "best results" here are qualitative.
- Curriculum surveys and Hindsight Goal Generation are not verified, so they are not listed.
- OMNI's sequel work and any 2026 open-endedness work beyond those listed were not surveyed.

## Representation and metric learning: which object should the critic represent?

### Takeaway
Three value objects compete: contrastive or classifier-based behavior occupancy (CRL family), optimal temporal distances with quasimetric structure (QRL, TMD, MQE), and low-rank successor measures (FB, TD flows). The newest empirical turn is that architecture bias matters more than objective, and that relaxing strict quasimetric constraints can help. LAVL reports QRL's objective, rather than its architecture, causes manipulation collapse. Nothing here has an LLM application except a token-level contrastive critic.

### Cited Findings

| Paper | Core idea | Motivating problem | Best result | Known limitation | Tried on LLMs | Depth |
|---|---|---|---|---|---|---|
| [C-learning](https://arxiv.org/abs/2011.08909) (ICLR 2021) | Classifier for "is this from the future", Bayes to density | Principled foundation for goal value | Competitive with prior goal RL | Prior notes cite a claim that relabeling solves an unclear objective in stochastic continuous settings [Snippet, prior]; abstract page does not say this | not found | [Abstract] |
| [CRL](https://arxiv.org/abs/2206.07568) (Eysenbach et al.; NeurIPS 2022) | Inner product of contrastive embeddings is a goal-conditioned value | RL needs auxiliary representation losses | Higher success than non-contrastive, including offline and images | Weak stitching; aggregate 38 on standard OGBench in TRL's table (prior) | adjacent: [Nath et al.](https://arxiv.org/abs/2407.13887) add a contrastive token-level loss to reward models (prior) | [Abstract] |
| [Stable CRL](https://arxiv.org/abs/2306.03346) (Zheng et al.; ICLR 2024 spotlight) | Architecture and hyperparameter choices | CRL instability on hard tasks | Doubles simulated success; real image robot goal reaching | Abstract only | not found | [Abstract] |
| [JaxGCRL](https://arxiv.org/abs/2408.11052) (ICLR 2025 spotlight) | GPU environments and replay | Slow CRL iteration | Up to 22x faster | Mostly non-quasimetric baselines | not found | [Abstract, prior] |
| [1000 Layers](https://arxiv.org/abs/2503.14858) (NeurIPS 2025) | Residual depth to 1024 layers in CRL | Scaling RL depth | Depth 4 to 64 gains up to 1051x, though the abstract says 2x to 50x | Offline usually got worse with depth; TD saturated at depth 4 | not found | [Summarized, prior] |
| [CRTR](https://arxiv.org/html/2508.13113v2) (NeurIPS 2025) | Same-trajectory negatives remove latching on trajectory-constant features | Contrastive encoders match spurious features | Rubik A* success 0.63 vs CRL 0.54 at 6000 nodes; solution length about 449 vs 1830 without search (optimal 26) | Low Sokoban success, attributed to dead ends | not found | [Summarized, prior] |
| [MRN](https://arxiv.org/abs/2208.08133) (Liu et al.) | Q as negated metric plus asymmetric residual | Respect asymmetric structure | Better sample efficiency on 12 benchmarks | Superseded in some tables | not found | [Abstract, prior] |
| [IQE](https://arxiv.org/abs/2211.15120) (Wang, Isola; 2022) | Quasimetric model satisfying four desiderata | Prior quasimetric models lacked them | Used in QRL | Can degrade manipulation, per [LAVL](https://arxiv.org/abs/2605.25740) | not found | [Abstract, prior] |
| [QRL](https://arxiv.org/html/2304.01203v7) (ICML 2023) | Maximize random-pair distance under per-transition constraint; recovers −V* | Directly learn optimal geometry | Maze2d multi-goal 162.94 vs CRL 150.69; online Fetch 4.9x sample efficiency over CRL | Deterministic derivation; near-zero on manipulation; 12 aggregate on OGBench (prior) | not found (prior search) | [Summarized, prior] |
| [CMD](https://arxiv.org/abs/2406.17098) (Myers et al.; ICML 2024) | Contrastive successor features as a distance satisfying the triangle inequality under stochastic dynamics | Earlier temporal distances fail under stochasticity | Baseline in TMD and MQE | Theory assumes discrete states; worse than CRL on a Sokoban-like grid, per [Bortkiewicz et al.](https://arxiv.org/html/2510.21995v1) | not found | [Summarized, prior] |
| [TMD](https://arxiv.org/abs/2509.20478) (NeurIPS 2025) | Quasimetric plus contrastive term plus action and temporal invariance losses | Move distance toward optimal, including stochastic | humanoidmaze-large-stitch 23.0 vs CMD 9.3 | No online test; table omits HIQL (prior) | not found (prior search) | [Summarized, prior] |
| [MQE](https://arxiv.org/abs/2511.07730) (2025/26) | MRN, multistep waypoints, action invariance | Horizons about 10x training trajectories | antmaze-giant-stitch 35 vs 9; humanoidmaze-giant-navigate 46.5 vs HIQL 12.5 | Heuristic waypoint sampling; offline only | not found | [Summarized, prior] |
| [Eik-QRL/Eik-HiQRL](https://arxiv.org/abs/2512.12046) (Giammarino, Qureshi; ICLR 2026) | Replace trajectory constraints with an Eikonal PDE, trajectory-free | Discrete QRL constraints; out-of-distribution generalization | antmaze-giant-navigate 59 ± 7 vs QRL 0; antmaze-giant-stitch 47 vs 0 (table states 10⁵ steps as extracted) | Assumes isotropic dynamics and regularity. Contact and categorical structure introduces bias, cube-single 12 vs HIQL 31. Authors state this directly | not found | [Full] |
| [ProQ](https://arxiv.org/abs/2506.18847) (Kobanda et al.; v3 Jan 2026) | Learned asymmetric distance spreads keypoints; detector keeps them reachable | Compounding value error | "Meaningful subgoals" on navigation; no figures on page | Navigation only per abstract | not found | [Abstract] |
| [JEPA quasimetric](https://arxiv.org/abs/2602.12245) (Kobanda, Radji; Feb 2026) | Intrinsic JEPA energies are quasimetrics under closure and additivity | Connect JEPAs to QRL's value class | Theoretical, no experiments | Short conceptual note | not found | [Abstract] |
| [LAVL/LAN](https://arxiv.org/abs/2605.25740) (Kang, Kim, Oh; ICML 2026) | V(s,g) = −‖φS(s) − φG(g)‖₂ with **asymmetric encoders**, with goal-only subgoal representations in a HIQL-style policy | Erroneous value generalization is the bottleneck | Best on 20 of 22 datasets. Pointmaze-giant-stitch 95 vs OTA 52. Cube-single 83 vs GCIQL 68. Medium to giant maze drop 9.6%, vs OTA 23.1%, HIQL 75.4% | Cube-triple only 11. Humanoidmaze large and giant navigate lose to OTA (74 vs 83, 83 vs 92). Extractor unchanged | not found | [Full] |
| [Dual Goal Reps](https://arxiv.org/abs/2510.06714) (ICLR 2026) | Represent a state by temporal distances from all states | Noise and representation invariance | 20 OGBench tasks, no numbers on page | Abstract | not found | [Abstract, prior] |
| [HILP](https://arxiv.org/abs/2402.15567) (ICML 2024) | Temporal-structure latent with directional skills | Zero-shot prompts | Baseline HHILP in GAS | Weak on stitching per GAS table | not found | [Abstract, prior] |
| [METRA](https://arxiv.org/abs/2310.08887) (Park, Rybkin, Levine; ICLR 2024) | Cover a compact latent metrically tied to state through temporal distance | Mutual-information skills fail to explore; pure exploration struggles in large spaces | First unsupervised diverse locomotion on pixel Quadruped and Humanoid per authors | Five environments only | not found | [Abstract] |
| [TLDR](https://proceedings.mlr.press/v270/bae25a.html) (arXiv 2407.08464) | Temporal-distance representations for Go-Explore-style unsupervised GCRL | Online exploration | Six locomotion environments | Not opened | not found | [Snippet, prior] |
| [FB](https://arxiv.org/abs/2103.07945), [zero-shot study](https://arxiv.org/abs/2209.14935) (Touati, Ollivier et al.; ICLR 2023) | Low-rank forward-backward factorization yields near-optimal policies for any reward | Solve any task after reward-free phase | 85% of supervised RL zero-shot with a good buffer; beats most SF variants | Buffer dependence. Low-rank global factorization may be too restrictive, per [FB π-Switch](https://arxiv.org/abs/2605.13207) (prior) | not found | [Abstract] |
| [Blier et al. 2021](https://arxiv.org/abs/2101.07123) | TD for successor states; backward and Bellman-Newton operators capturing path compositionality | Sparse exact-goal reward | Provably better tabular convergence for the BN operator | BN more complex and less robust to sampling noise | not found | [Abstract] |
| [TD-Flow](https://arxiv.org/abs/2503.09817) (ICML 2025), [InFOM](https://arxiv.org/abs/2506.08902), [ORS](https://arxiv.org/abs/2604.20627), [FB-CPR](https://arxiv.org/abs/2504.11054) | Flow matching on Bellman paths; intention latent; shaping from occupancy velocity; FB with mocap prior | Geometric horizon models and long-horizon occupancy | TD-Flow: accurate models over 5x prior horizon | Continuous states; InFOM and ORS not opened | not found | [Abstract to Snippet, prior] |
| [TRA](https://arxiv.org/abs/2502.05454) (Myers et al.; Feb 2025) | Align current and future representations (successor features) | Compositional generalization | Language and image goal tasks improved, per abstract | No numbers on page | not found on LLM training; it uses language goals on robots | [Abstract] |
| [Horizon Generalization](https://arxiv.org/abs/2501.02709) (Myers, Ji, Eysenbach; ICLR 2025) | Generalizing to distant goals is tied to invariance to planning | Why nearby-goal training should work far away | Theory under assumptions plus experiments | Assumption scope unread | not found | [Abstract] |

**Direct evidence on architecture vs objective.** LAVL reports that QRL with IQE has strong maze results, but near-zero success on manipulation, and QRL with an MLP fails similarly. GCIVL with IQE does not fail that way. It therefore attributes the collapse to the QRL objective and argues TD learning is needed for robustness across domains. It also says IQE's bias can hurt manipulation — [LAVL](https://arxiv.org/abs/2605.25740) [Full].

### Inferences
- LAN's asymmetric encoders mean V(s,s) need not be 0, so it is not a quasimetric by construction. That it beats IQE and MRN in its own comparison is a real counterpoint to the view that exact quasimetric structure is what matters.
- A cross-paper pattern: quasimetric heads help on geometry-like spaces such as mazes and hurt on categorical structure. Eik-QRL's authors say this about contacts and LAVL about manipulation, and the Sokoban-like CMD result agrees in direction. Token sequences are categorical, so the a priori case for quasimetric heads on text is weak unless a smoothing abstraction is supplied. The [full-control argument in tmd_qrl_online.md](../Goal%20conditioned%20RL%20for%20LLMs/tmd_qrl_online.md) points the same way.
- FB and successor-measure work has no discrete-sequence evaluation in what I read beyond pixel MsPacman. It would need rewriting for 100k-way branching.

### Gaps
- I read most of this family at abstract depth. I did not re-open QRL, TMD, CMD or MQE here.
- The "not found" entries rely mostly on a prior quasimetric-focused search, not on a separate LLM search per method.

## Offline and long-horizon families

### Takeaway
Offline GCRL moved from relabel-and-imitate, through implicit value learning, to shortening or restructuring the bootstrap graph. On OGBench's hardest tasks, DCRL leads the mean in its own table at 64 against SHARSA's 55, while SHARSA keeps cube tasks and DQC reports higher cube scores in a table DCRL does not cite. The maze side appears close to saturated. Manipulation is not.

### Cited Findings

| Paper | Core idea | Motivating problem | Best result | Known limitation | Tried on LLMs | Depth |
|---|---|---|---|---|---|---|
| [GCSL](https://arxiv.org/abs/1912.06088) (Ghosh et al.; 2019) | Iterated relabel and imitate, bound on RL objective | Brittle value RL | Beats RL on several benchmarks per authors | Can degrade, per [Eysenbach 2022](https://arxiv.org/html/2206.03378) | adjacent: relabel-and-imitate underlies CodeIt, see cross-domain section | [Abstract] |
| [Actionable Models](https://arxiv.org/abs/2104.07749) (2021) | Offline goal Q-learning with relabeling, real cameras | Skills from unlabeled offline data | Real robots, unseen scenes, goal chaining | No numbers on page | not found | [Abstract] |
| [WGCSL](https://arxiv.org/abs/2202.04478) (Yang et al.; ICLR 2022) | Discount, advantage and best-advantage weights | GCSL's quality | Beats GCSL and offline baselines on own benchmark | Weights need a value model† | not found | [Abstract] |
| [GoFAR](https://arxiv.org/abs/2206.03023) (Ma et al.; NeurIPS 2022) | Goal reaching as occupancy matching; regression without relabeling | Relabeling instability and no guarantees | Real dexterous task where others made little progress | Abstract read only | not found | [Abstract] |
| [HIQL](https://arxiv.org/abs/2307.11949) (NeurIPS 2023) | Action-free value, latent subgoal high level | Value noise at distance | Most consistent OGBench reference; antmaze-giant-navigate 65 | humanoidmaze-giant-navigate 12; antmaze-giant-stitch 2 | not found | [Abstract, prior] |
| [GCIVL/GCIQL](https://arxiv.org/abs/2410.20092) (OGBench references) | Goal-conditioned implicit value and Q learning | Reference baselines | GCIQL cube-single 68; GCIVL pointmaze-teleport-navigate 45 | Zero on giant mazes | not found | [Summarized, prior] |
| [Horizon Reduction/SHARSA](https://arxiv.org/abs/2506.04168) (NeurIPS 2025) | SARSA subgoal value with best-of-N rejection, flow BC | TD bias accumulates even at 1B | puzzle-4x5 77 at 10M, 91 at 100M, 93 at 1B | 0 at 1M. Idealized state and oracle-goal setup | adjacent: best-of-N mirrors sampling reranking (my read) | [Summarized, prior] |
| [Q-chunking](https://arxiv.org/abs/2507.07969) (2025) | Critic scores h actions | Off-policy n-step bias | Offline to online 52→86 on 25 tasks | Task-specific h; h=50 fails | not found | [Summarized, prior] |
| [DQC](https://arxiv.org/abs/2512.10926) (Dec 2025) | Long critic chunk, short policy chunk, distilled partial critic | Open-loop suboptimality of QC | cube-quadruple-100M 92, cube-octuple-1B 34, puzzle-4x6-1B 83 | Stochastic shortcuts favored by chunked critics | not found | [Full, prior] |
| [OTA](https://arxiv.org/abs/2505.12737) (2025) | Option-aware value updates | Hierarchy's high-level value noise | Humanoidmaze-giant-navigate 91 in [GITA's table](https://arxiv.org/html/2610.00849) | Fixed k | not found | [Abstract, prior] |
| [TRL](https://arxiv.org/abs/2510.22512) (ICLR 2026) | Triangle-inequality targets, in-trajectory midpoints with expectile | Bootstrapping depth | humanoidmaze-giant 79 (MC also 79), puzzle-4x5 97 | Deterministic only; states unbiased stochastic update as open | not found | [Full, prior] |
| [DCRL](https://arxiv.org/abs/2609.02237) (Jeon, Lee; Sep 2026) | Balanced binary tree over a segment. Leaves train before parents using exact factorization of the observed route, with separate propagation across trajectories for optimality | Long values bootstrap from still-wrong short values; max-backup overestimation | Average 64 vs SHARSA 55, TRL 45, TD-n 49. humanoidmaze-giant 93, puzzle-4x6 87. Standard OGBench state aggregate 68 (Table 3), with TRL about 55 read from a garbled figure. Only flat method completing all 4 CALVIN subtasks. Reversing order: 93→18. Removing recursion: 68→39 | Deterministic only: E[XY] ≠ E[X]E[Y]. Hierarchy beats it on cube: cube-quadruple 37 vs SHARSA 74, cube-octuple 5 vs 15 | not found | [Full] |
| [GTRL](https://arxiv.org/abs/2609.33259) (Sep 2026) | TRL plus one-step target, dataset-wide goals, hindsight weight | TRL's lucky-successor fixed point | Stitch 35.2 vs QRL 24.8, TRL 9.8; deterministic 72.7 vs TRL 55.2 | Single-paper result | not found | [Summarized, prior] |
| [BGP](https://arxiv.org/abs/2610.40130) (NeurIPS 2026) | Branch-point graph nodes with local segment edges | Path mirages from lucky trajectories | Teleport antmaze navigate 90 vs best baseline 53 | No formal hindsight bias analysis | not found | [Summarized, prior] |
| [GITA](https://arxiv.org/html/2610.00849) (Robles Dutenhefner, Shehmar, Meira, Machado; Oct 2026) | One k-conditioned value with advantages aggregated over k in a set; high-level AWR on exp-then-average weights; k_opt ≈ −d·log γ in an idealized model | Discounting shrinks value gaps below approximation error; k tradeoff | Mean +25 points over HIQL, +7 over OTA. Pointmaze-giant-navigate 80 vs OTA 72, antmaze-giant-stitch 38 vs 29, humanoidmaze-giant-navigate 89 vs OTA 91 | Weak on Cube (single 15, double 3) and Scene (26). Fixed k-set. No off-policy correction | not found | [Summarized] |
| [ChronoForest](https://arxiv.org/abs/2606.06618) (Seo, Park; Jun 2026) | Closed-loop multi-tree diffusion planning with bridge search and route re-solving | Long-horizon from short data | AntMaze-Stitch 99.8 / 99.3 / 99.5 for medium, large, giant | AntMaze stitch and route composition only; preprint | not found | [Abstract] |
| [Hierarchical Implicit Flow Q](https://arxiv.org/abs/2604.08960) (Apr 2026) | Mean-flow HIQL with LeJEPA goal loss | One-step sampling | No numbers on page | Abstract | not found | [Abstract, prior] |

**Relabeling-regularized online methods surfaced earlier and now read.** [HInt](https://arxiv.org/abs/2505.03172) (Chuck et al.; ICLR 2025) filters relabeling to trajectories with object-object interactions, defined by a null counterfactual, for up to 4x sample efficiency [Abstract]. [GCHR](https://arxiv.org/abs/2508.06108) (Aug 2025) adds action priors from hindsight goals, claiming better reuse than HER and self-imitation methods, with no numbers on the page [Abstract].

### Inferences
- LAVL, DCRL and GITA use different baselines and each claims best overall. They cannot all be ordered from these tables. DCRL's Table 1 does not include DQC, and "DQC" and "chunk" do not appear in its text at all. DQC's own table gives cube-quadruple-100M 92 and cube-octuple-1B 34, far above DCRL's 37 and 5, though I did not check that the two tables use the same task formulation.
- Recursive-tree scheduling appears to be the key insight worth transferring. DCRL's reversed order drops 93 to 18, a large effect for such a small change, and an analogous bottom-up segment scheduling over token spans costs little to test.
- These methods need states that decompose along observed routes. The factorization along a single trajectory does not need states to merge across trajectories, so DCRL's recursion part (without propagation) could in principle work on a tree MDP. Its propagation term could not. This is untested.

### Gaps
- Per-task DCRL tables 8 and 15 and CALVIN tables 6 and 7 exist but I read only Tables 1 to 3 and the conclusion. Figure-only values are approximate.
- CFHRL ([2605.28127](https://arxiv.org/abs/2605.28127), recursive coarse-to-fine subgoals stopping on a learned reachability cost, "substantial gains", no numbers) was abstract-only.
- I could not reconcile why TRL scores 79 on humanoidmaze-giant in DCRL's Table 1 but 54 in Table 2, except that Table 2 uses a fixed batch of 1024. The dataset size in Table 2 is unstated in what I read.

## Hierarchical and subgoal methods, and planning over goal graphs

### Takeaway
Hierarchy began as a remedy for sample inefficiency, then for instability, and now mainly for value noise. Graph planning has the most dramatic stitching results: GAS moved antmaze-giant-stitch from 1 to 88 and ChronoForest to 99.5, but those rely on temporal-distance embeddings of a maze-like state space. Whether hierarchy helps manipulation is contested among the 2026 papers themselves.

### Cited Findings

| Paper | Core idea | Motivating problem | Best result | Known limitation | Tried on LLMs | Depth |
|---|---|---|---|---|---|---|
| [FuN](https://arxiv.org/abs/1703.01161) (2017) | Manager sets abstract goals, Worker acts | Long-timescale credit assignment | Beats baseline on Atari and DM Lab | No numbers on page | not found | [Abstract] |
| [HIRO](https://arxiv.org/abs/1805.08296) (NIPS 2018) | High-level goals with off-policy correction | HRL on-policy and task-specific | Few-million-sample robot pushing | Abstract read only | not found | [Abstract] |
| [HAC](https://arxiv.org/abs/1712.00948) (ICLR 2019) | Each level learns as if lower levels were already optimal, with hindsight | Joint learning is unstable | First parallel 3-level hierarchies in continuous spaces per authors | Abstract read only | not found | [Abstract] |
| [SoRB](https://arxiv.org/abs/1906.05253) (2019) | Replay buffer nodes, goal value edge weights, graph search | Planning needs graphs and RL lacks horizon | Over 100 step sparse tasks | Buffer-size memory† | not found | [Abstract] |
| [LEAP](https://arxiv.org/abs/1911.08453) (NeurIPS 2019) | Goal-conditioned policies as planner actions | Planner needs abstractions | Beats planners and model-free on image multi-stage tasks | Latent validity model needed | not found | [Abstract] |
| [SGT](https://arxiv.org/abs/1906.05329) (Jurgenson et al.; 2019) | Recursive midpoint trajectory prediction, tree DP equation in place of Bellman | Sequential prediction accumulates error | "Exponentially faster" prediction on motion planning per abstract | No numbers on page | not found | [Abstract] |
| [RIS](https://arxiv.org/abs/2107.00541) (ICML 2021) | Halfway subgoals define a prior policy in KL-constrained PI; training only | Temporally extended reasoning | Large margin over baselines on robotics | No numbers on page | not found | [Abstract] |
| [SIR](https://arxiv.org/abs/2103.07607) (Li et al.; 2021) | Reduce a hard task to a solved one, then self-imitate | Compositional sparse tasks | Accelerates learning per abstract | No numbers on page | not found | [Abstract] |
| [HIPS](https://arxiv.org/abs/2301.12962) (ICML 2023) | RL-found subgoals plus VQ generative subgoal planner | Long-horizon from demos | Finds trajectories better than training data per abstract | No numbers on page | not found | [Abstract] |
| [GAS](https://arxiv.org/html/2506.07744v3) (Baek et al.; ICML 2025) | Temporal-distance representation; filter by Temporal Efficiency; cluster; Dijkstra; low-level DDPG+BC | Learned high-level policies degrade with horizon and fail to stitch | antmaze-giant-stitch 88.3 vs HIQL 1.0; antmaze-large-explore 94.2 vs 2.9; scene-play 73.6 vs 43.4; visual antmaze-giant-stitch 55.8 | Per-environment tuning; depends on representation quality | not found | [Summarized] |
| [FB π-Switch](https://arxiv.org/abs/2605.13207) (May 2026) | Hierarchy from one FB representation via switching | Global factorization too restrictive | Comparable to HIQL (headers garbled) | Successor reps most reliable locally | not found | [Summarized, prior] |
| [SSE](https://arxiv.org/abs/2506.21039), [CFHRL](https://arxiv.org/abs/2605.28127), [ProQ](https://arxiv.org/abs/2506.18847) | Reachability-frontier graph; recursive refinement until locally executable; quasimetric keypoints | Unreliable or over-many subgoals | Qualitative claims only | Not fully read | not found | [Snippet]/[Abstract] |

**A direct conflict on hierarchy.** GITA says hierarchical methods are weaker on Cube and Scene because those tasks are short-horizon and compositional — [GITA](https://arxiv.org/html/2610.00849) [Summarized]. DCRL says hierarchical approaches beat it on cube — [DCRL](https://arxiv.org/abs/2609.02237) [Full]. LAVL's hierarchical agent has the top cube and scene scores in its table, and argues the hierarchy helps there — [LAVL](https://arxiv.org/abs/2605.25740) [Full]. DCRL lists "when hierarchy remains beneficial" as open.

### Inferences
- These positions are reconcilable if value architecture and policy structure interact. LAVL changes the value architecture and uses a goal-only subgoal latent, while GITA's reported changes concern aggregation over k. So "hierarchical method" does not name one design across these papers.
- Graph methods assume nodes can be reused across trajectories, which is what fails at token level. They become usable only at an abstract level, as in a Countdown remaining-number state, or in discrete proof-state search (next sections).

### Gaps
- No independent replication of GAS's 88.3 found. ChronoForest's 99.5 was read only from the abstract.
- Older hierarchical work between HAC and HIQL, such as HRAC or LESSON-type methods, is not surveyed here.

## Theory of relabeling and its bias: when does goal-conditioned imitation work or fail, and what fails when the goal is not a state?

### Takeaway
There are now at least three separately proved failure mechanisms: averaging over goals (OCBC), hindsight density mismatch under stochasticity (USHER), and lucky-successor optimism in backups (TRL family and GTRL). Deterministic token dynamics remove some of these but not the averaging one. When goals are not states, relabeling needs a learned or logical state-to-goal mapping, and the many-to-one mapping reintroduces stochasticity-like problems. Direct analysis of this case was not found.

### Cited Findings

**Identifiable conditions**
- **Goal-conditioned imitation can get worse, and more data does not fix it.** OCBC's policy is a Q-reweighting of behavior plus an averaging step across tasks; the averaging hurts when tasks have different best actions but share states, which is likelier with wide initial and task distributions and stochastic dynamics. Propositions 3.3 to 3.5 show it can be suboptimal, can underperform its behavior policy, and can decrease when iterated. A one-step example loses about 13% of task reward. A bandit with three actions and three tasks yields worse-than-initial policies on two tasks. — [Eysenbach, Udatha, Levine, Salakhutdinov](https://arxiv.org/html/2206.03378) [Summarized]
- **Fix and conditions.** Normalized OCBC reweights by π(a|s,e)/π_N(a|s) with an unconditional BC policy and filters relabels with weights in 1±ε. Limit gap is at most 2γε/(1−γ)², assuming finite states, actions and tasks, Bayes-optimal policies each iteration and rewards in [0,1]. Function approximation and sampling are not analyzed. In practice: +3% median on original GCSL tasks, and about +149% and +62% under biased actions and goals. Using one desired outcome removes the averaging step, as in EM-style methods. — [same](https://arxiv.org/html/2206.03378) [Summarized]
- **GCSL has a lower-bound story and improvement claims.** GCSL optimizes a lower bound on goal-reaching, and WGCSL's weighted version is claimed monotone for any behavior policy. — [WGCSL](https://arxiv.org/abs/2202.04478) [Abstract]. The Eysenbach result concerns unweighted OCBC, so these are not direct contradictions.
- **HER as divergence minimization.** Under the {−1,0} reward, multi-goal Q-learning with HER is a special case of minimizing an f-divergence imitation objective (Lemma 4.3). Naive BC on relabeled data hurts, since self-generated relabeled actions are often suboptimal, and {0,1} variants fail to teach the policy to stop at the goal. BC helps only when filtered by a Q threshold (HDM). HDM's best results are in discrete-action settings, for example Four Rooms 96.27%. 5 seeds; thresholds tuned per environment. — [Zhang, Stadie](https://ar5iv.labs.arxiv.org/html/2209.13046) [Summarized], [NeurIPS listing](https://neurips.cc/virtual/2022/59623) [Snippet]
- **Hindsight is inverse RL.** — [Eysenbach, Geng, Levine, Salakhutdinov](https://arxiv.org/abs/2002.11089) [Abstract]. It generalizes relabeling to arbitrary task classes.
- **Stochastic density mismatch.** USHER Proposition 1: HER's transition density equals the true one times a goal-density ratio, generally not 1 under stochasticity, which overestimates success. Clipped importance weights fix it at about 2.5x network evaluations. — [USHER](https://arxiv.org/abs/2207.01115) [Summarized, prior]
- **Optimistic backups.** GTRL shows TRL's fixed point is the shortest path over the transition graph, an error that does not shrink with data, 2 vs about 6.4 steps on its teleporter example. — [GTRL](https://arxiv.org/abs/2609.33259) [Summarized, prior]. DQC formalizes stochastic shortcuts for chunked critics. — [DQC](https://arxiv.org/pdf/2512.10926) [Full, prior]. BGP's path mirage describes the same behavior without formal analysis. — [BGP](https://arxiv.org/abs/2610.40130) [Summarized, prior]. DCRL states exact factorization fails because E[XY] ≠ E[X]E[Y]. — [DCRL](https://arxiv.org/abs/2609.02237) [Full]
- **Return-conditioned analogue.** DT and RvS fail because returns reflect chance; ESPER conditions on cluster-average return, tested on 2048 and Connect Four. — [Paster, McIlraith, Ba](https://arxiv.org/abs/2205.15967) [Abstract, prior]
- **Stitching.** Stitching is combinatorial generalization, so supervised RL should not stitch even with big data and models; temporal augmentation helps; authors suggest relevance to text. — [Ghugare et al.](https://arxiv.org/abs/2401.11237) [Abstract, prior]. But see the counterpoint from [Bortkiewicz et al.](https://arxiv.org/html/2510.21995v1) in the pitfalls section.
- **Goal value theory is weak under function approximation.** Prior notes found no general theorem bounding hindsight bias as a function of stochasticity and horizon under function approximation. Nothing read here changes that. — [gcrl_state_of_art.md](../Goal%20conditioned%20RL%20for%20LLMs/gcrl_state_of_art.md)

**When "goal" is not a state**

| Goal type | Paper | How relabeling is defined | Reported effect | What breaks | Tried on LLMs | Depth |
|---|---|---|---|---|---|---|
| Language instruction | [HIGhER](https://arxiv.org/pdf/1910.09451) (Cideron et al.; 2019) | Learn instruction generator from positive trajectories, relabel failures | Clear improvement over RL baselines on BabyAI; robust to noise | HER's state-goal map no longer exists, so mapping is learned and may err | adjacent: instruction relabeling | [Snippet] |
| Language, continuous robot | [Röder et al.](https://arxiv.org/pdf/2204.04308) (2022) | Hindsight instructions | Not read | Goal-state to instruction mapping is many-to-one, per snippet | adjacent | [Snippet] |
| Vision-language instruction | [Learning from Hindsight](https://arxiv.org/abs/2607.09042) (Xu et al.; Jul 2026) | A VLM writes hindsight instructions, rescores, GRPO loss with importance ratio | About 1/5 of training steps; real Franka 56% vs 22% | Depends on failure diversity and relabel quality; no formal bias analysis read | **yes**, on vision-language action models | [Summarized, prior] |
| Arbitrary reward or task | [Generalized Hindsight](https://arxiv.org/abs/2002.11708) (Li, Pinto, Abbeel; 2020) | Approximate IRL finds a task the behavior suits | More efficient than standard relabeling on multi-task nav and manipulation | No numbers on page | not found | [Abstract] |
| Logical clause | [Aygün et al.](https://ar5iv.labs.arxiv.org/html/2112.10664) (ICML 2022) | Any generated clause D in a failed attempt becomes a goal, ancestors are positives | See below | Few positives from small proofs; difficulty jumps stall learning | not found on LLMs (their model is a clause scorer) | [Summarized] |
| Program output | [CodeIt](https://arxiv.org/abs/2402.04858) (Butt et al.; ICML 2024) | Relabel task to what the sampled program produced | 59 of 400 ARC evaluation tasks; hindsight gives about 40% in ablations | Prioritized replay needed to reduce catastrophic forgetting | **yes**, language models | [Snippet] |
| Objective-space region | [Goal-conditioned GFlowNets](https://arxiv.org/pdf/2306.04620) (Roy et al.; 2023) | Goal is a cosine-defined focus region, HER on missed goals | More complete, higher-entropy Pareto approximations assuming goal coverage | Infeasible goals waste samples, worsening with objective count | not found | [Snippet] |
| Avoid-region | [RADT](https://arxiv.org/abs/2505.19337) (Li, Zitnik; comment says NeurIPS 2026) | Hindsight relabel on avoid regions, prompts as tokens | 35.7% normalized cost improvement in one zero-shot setting; 17 settings | Random-policy data only | adjacent: it is a sequence model conditioned on goal prompts | [Abstract] |
| Interaction-defined goals | [HInt](https://arxiv.org/abs/2505.03172) | Filter relabels by counterfactual interaction | Up to 4x | HER rewards trajectories never touching the object | not found | [Abstract] |
| Wrong intent at test | [Goal misgeneralization](https://arxiv.org/abs/2105.14111) (Langosco et al.; ICML 2022) | Not a relabeling method | Capable agent pursues wrong goal out of distribution | Failure is goal-level, not capability-level | not found | [Abstract] |

### Inferences
- **Mapping the mechanisms to LLMs.** Averaging (OCBC) applies directly even with deterministic dynamics, because it depends on shared states and differing best actions across goals. Density mismatch and lucky-successor optimism come from environment stochasticity, so they weaken for closed tasks at token level. They can return through abstraction, when many prefixes map to one abstract state. The optimistic-backup point about policy-sampling luck is separate and still applies.
- **The HER+BC negative matters for GRPO/PG-style LLM post-training.** Zhang and Stadie show naive relabel-and-imitate hurts, because actions in self-generated data are suboptimal for the relabeled goal. That is the same failure pattern as the repo's `tools/hindsight.py` note that relabeling wrong final answers pushes the policy to give up early ([tmd_qrl_online.md](../Goal%20conditioned%20RL%20for%20LLMs/tmd_qrl_online.md)). Q-filtered relabeling (HDM) and Rauber-style importance weights are the two sourced precedents worth testing, and the former was run on discrete actions with Q-values as softmax logits, close in form to token logits. Neither has been tried on LLMs in what I read.
- **Non-state goals add a fourth failure I did not see named in the literature.** The relabel-generating mapping itself can be wrong or lossy. If the goal is "answer equals v", the mapping is a deterministic parser. If it is an instruction or property, it depends on a learned judge, so relabel noise and judge bias enter the training target. LfH and HIGhER report dependence on relabel quality, and neither analyzes it formally in what I read.
- **Goal in the prompt.** Standard HER assumes the state does not contain the goal. In LLM rollouts, the prompt contains the target and reasoning refers to it, so a relabeled example contains text that is inconsistent with the new goal. Aygün's clause-conditioned network and CodeIt's relabeled specification avoid this differently: they regenerate or re-condition the context. Whether that matters is untested, and this is my argument, not a sourced one.

### Gaps
- No source I read analyzes relabeling bias for symbolic, abstract, or language goals as a formal theorem.
- Aygün's arXiv text reports on TPTP (949 of 1,116, vs E 935 at one hour) — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.10664). A search summary attributes MPTP2078, M2k and Mizar40 results to the published version — [PMLR](https://proceedings.mlr.press/v162/aygun22a.html) [Snippet]. I did not reconcile these. They may be different versions.
- Hindsight Policy Gradients was read only through snippets, so its variance properties are unverified. ACTRCE, a teacher-advice relabeling method I recalled, did not surface in the search, so it is not cited.
- [Multi-step off-policy bias analysis 2311.17565](https://arxiv.org/pdf/2311.17565) remains unopened.

## Transfer across domains: where has GCRL gone beyond robots and mazes, and what happened?

### Takeaway
Transfer has worked best where the goal has a cheap verifier and hindsight is free: theorem proving and program synthesis. Elsewhere, "goal-conditioned" usually means supervised conditioning on a target property, or a goal-conditioned GFlowNet. I found no goal-conditioned chip-placement work. Explicit GCRL in biology is recent and mostly preprints.

### Cited Findings

| Domain | Paper | Goal and mechanism | What happened | Limitation | LLM link | Depth |
|---|---|---|---|---|---|---|
| Theorem proving | [Aygün et al. 2022](https://ar5iv.labs.arxiv.org/html/2112.10664) | Generated clauses become hindsight goals in incremental learning | TPTP 1,116 conjectures: basic 490, incremental without HER 753, with HER 949; E 935 at 1 h, 972 at 7 days. Shorter proofs on 921 of 941 common. Without HER, stalled on hard domains | First-order without equality; 25.6x slower per clause than E | Not LLM | [Summarized] |
| Program synthesis | [CodeIt 2024](https://arxiv.org/abs/2402.04858) | Output of sampled program becomes the spec | 59/400 ARC; about 40% from hindsight | Only an ARC evaluation seen; snippet-level read | **LLM** | [Snippet] |
| Molecules | [Goal-conditioned GFlowNets](https://arxiv.org/pdf/2306.04620) | Goal regions in objective space, HER | Better Pareto coverage under goal coverage assumption | Infeasible goals; many objectives | none | [Snippet] |
| Molecules | [LLMol](https://arxiv.org/pdf/2607.19044) (Jul 2026) | Goal-conditioned sequence prediction, supervised then GRPO with verifiable rewards | Claims better success than prior | Preprint, benchmarks unverified | **LLM** | [Snippet] |
| Molecules | [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Asmani%20Yamin%20Megan%20Santhumayor%20Katie%20Liu%20submission_416286923/cs224r_final_report__Copy_.pdf) | Assemble BRICS fragments to match a property vector | Largest gains from goal representation over shaping | Student project | none | [Snippet] |
| Games | [XLand](https://arxiv.org/abs/2107.12808) | Procedurally generated goals in multi-agent 3D worlds | Reward on all humanly solvable eval levels | Enormous compute† | none | [Abstract] |
| Games | [Go-Explore](https://arxiv.org/abs/2004.12919) | Return to archived states | Solves previously unsolved Atari | Domain-specific cell choice† | see PrefixRL | [Abstract] |
| Recommendation | [GoalRec](https://ojs.aaai.org/index.php/AAAI/article/view/16569) (AAAI 2021) | Disentangled UVF, reward-independent world model | Addresses massive state/action, high variance, unspecific reward | Abstract snippet only | none | [Snippet] |
| Recommendation | [MOGCSL](https://arxiv.org/abs/2412.08911) (2024) | GCSL with vector goals, filters uninformative instances | Next-action prediction in commercial setting | "Goal" is long-term objectives, not user intent | none | [Snippet] |
| Tutoring | [Goal-oriented ITS](https://arxiv.org/pdf/2312.10053) | Goal-conditioned education policy | User simulation and prerequisites are hard | Not read | none | [Snippet] |
| Biology | [DiRL](https://www.biorxiv.org/content/10.64898/2025.12.09.693267.full.pdf) (bioRxiv Dec 2025) | Target cell type as goal, single goal-conditioned actor-critic over a cell foundation model | Reported steering across lineages | Preprint; validation unverified | Foundation model as environment, not policy | [Snippet] |
| Biology | [RADT](https://arxiv.org/abs/2505.19337) | Goal and avoid-region prompts; hindsight relabel; applied to cell reprogramming | Reduces undesirable intermediate expression (cell application per [search summary](https://arxiv.org/abs/2505.19337)); 35.7% in one zero-shot setting, not necessarily the cell one | Not checked for wet lab | Sequence model on goals | [Abstract] |
| Biology | [Compositional Perturbation Planning](https://neurips.cc/virtual/2026/172657) (NeurIPS 2026) | Goal-conditioned GFlowNet proposing TF cocktails with a causal world model | Not read | Not read | none | [Snippet] |
| Biology | [pbn-STAC](https://arxiv.org/html/2402.08491v3) (2024) | Deep RL control on probabilistic Boolean gene networks | Pushes to target attractors | Simulated models | none | [Snippet] |
| Chip design | [Mirhoseini et al.](https://research.google/blog/chip-design-with-deep-reinforcement-learning/) (Nature 2021) | Sequential macro placement with a pretrained policy | Zero-shot on unseen blocks per blog | **Not goal-conditioned.** My search found no goal-conditioned formulation | none | [Snippet] |

### Inferences
- The success pattern suggests a rule. Hindsight transfers well when (a) the outcome of any attempt is a valid goal, (b) validity is checkable with no learned judge, and (c) outcome space is rich. ARC, FOL and Countdown-style arithmetic all qualify, and the program synthesis and FOL results suggest the benefit is often about stall prevention more than raw sample efficiency.
- Aygün's detail that HER matters most in hard domains with few positives also matches the sparse-reward story in the HER abstract. Worth emphasizing in a report, since this is one of the few domains with a verifiable hindsight gain against a strong classical baseline (E).
- Goal-conditioned GFlowNets' "infeasible goals" caveat is a warning for any LLM setting where the sampled target may be unreachable. For example, choosing random Countdown targets can pick unsolvable instances, which would need goals sampled from achieved values instead.

### Gaps
- Coverage here depends on a few broad searches. A more careful pass could find more on program synthesis (DreamCoder-like methods with goal-directed search) or retrosynthesis, which I did not search for.
- For most rows I read only snippets, so claimed results are unverified.

## Discrete and combinatorial settings: GCRL on sequences, tree-structured MDPs and symbolic domains

### Takeaway
This is the closest analogy to tokens. Subgoal search with generated states, verifiers and adaptive horizons is the best-developed idea, with strong results at low search budgets. The whole family relies on a perfect model and mostly on offline successful data, and none I read trains from a policy's own rollouts in a tree-structured MDP in the way LLM post-training would. Value-only "backward from the goal" training solves Rubik's cube outright, but this depends on known dynamics and a backward-sampleable goal.

### Cited Findings

| Paper | Core idea | Motivating problem | Best result | Known limitation | Tried on LLMs | Depth |
|---|---|---|---|---|---|---|
| [DeepCubeA](https://www.nature.com/articles/s42256-019-0070-z.pdf) (Agostinelli et al.; Nat. Mach. Intell. 2019) | Approximate value iteration backward from the goal, cost-to-go as heuristic in weighted A* | 4.3×10¹⁹ states, one goal; prior ML failed or used domain knowledge | Solved every test cube, shortest path 60.3%; also 15 to 48 puzzles, Lights Out, Sokoban | Needs reverse sampling and known dynamics† | not found | [Snippet] |
| [kSubS](https://arxiv.org/html/2108.11204v3) (Czechowski et al.; NeurIPS 2021) | Transformer predicts the state k steps ahead; low-level policy verifies; value as −distance; Best-First or MCTS | Low-level search wastes budget and value errors dominate | INT length 15: 0.91 vs BestFS 0.24 to 0.47. Sokoban 12×12: 0.93 vs 0.83. Rubik about 100% vs under 10%. Up to about 7x wall-time on INT | Expert or MCTS data; perfect deterministic model; about 50% of INT and Rubik subgoals reachable; 17% of Sokoban subgoals move away, 5% are dead | adjacent: remaining-step prediction in Lean (LeanProgress), not subgoal generation | [Summarized] |
| [AdaSubS](https://arxiv.org/html/2206.00702v10) (Zawalski et al.; ICLR 2023) | Generators at several k tried longest-first; verifier filters | Fixed k fails where complexity varies | Rubik 400 nodes 58.0% vs kSubS 28.8%, BestFS 0.0%. Sokoban 100 nodes 72.2% vs 26.0%. INT 50 nodes 59.0% vs up to 4.0%. OOD INT lengths 15→28 keep over 50%; kSubS loses half by 21 | Deterministic; successful trajectories only; no completeness; finds any solution, not shortest; degrades with little data in walk-the-line | not found | [Summarized] |
| [HIPS](https://arxiv.org/abs/2301.12962) (ICML 2023) | Find subgoals by low-level predictability, plan over VQ codes | Fixed-distance subgoals; prefers discrete | Beats state of the art per abstract | No numbers on page | not found | [Abstract] |
| [Complete Subgoal Search](https://arxiv.org/abs/2310.12819) (Kujanpää et al.; NeurIPS 2023) | Add low-level actions to high-level search | Subgoal search may fail when a solution exists | Complete in discrete actions; can reduce expansions on already-solved instances | Abstract read only | not found | [Abstract] |
| [HDM](https://ar5iv.labs.arxiv.org/html/2209.13046) (Zhang, Stadie) | Q-filtered hindsight BC with Q-values as softmax logits | Naive HER + BC hurts | Best on 5 discrete-action tasks, Four Rooms 96.27 | Per-environment threshold; 5 seeds | not found | [Summarized] |
| [Is TD the Gold Standard for Stitching?](https://arxiv.org/html/2510.21995v1) (Bortkiewicz et al.; 2025) | Lift-and-drop box grid with 6 actions; TD vs MC stitching | Whether MC can stitch | TD best on Quarters but 0% on the 4-box test. MC can stitch; bigger critic narrows gaps | Simple gridworld; no separate actor studied. CMD worse than CRL. Figure-only values | not found | [Summarized] |
| [CRTR](https://arxiv.org/html/2508.13113v2) | Same-trajectory negatives, then BestFS on distance in latent | Spurious contrastive features | See representation section | Dead ends limit Sokoban | not found | [Summarized, prior] |
| [Aygün et al.](https://ar5iv.labs.arxiv.org/html/2112.10664) | Clause hindsight goals in incremental learning | Difficulty gaps in theorem sets | See cross-domain table | No equality | not found | [Summarized] |
| [SGT](https://arxiv.org/abs/1906.05329) | Recursive midpoints with tree DP | Sequential models | Motion planning | Continuous only in abstract | not found | [Abstract] |
| [LeanProgress](https://arxiv.org/abs/2502.17925) (TMLR) | Supervised remaining-step prediction for Lean | Search guidance | 75.8% accuracy; 3.8% improvement over 41.4% baseline | Not RL, not token-level | **yes (adjacent)**, supervised distance on tactic states | [Abstract, prior] |
| [Stop Regressing Wordle](https://arxiv.org/abs/2403.03950) | Classification value loss | Scale | Works on a Wordle transformer | Not goal-conditioned | adjacent | [Abstract, prior] |

**Reported success rates on the same three domains at low budget, from AdaSubS Table 1.** — [AdaSubS](https://arxiv.org/html/2206.00702v10) [Summarized]

| Domain, budget | BestFS | kSubS | AdaSubS (longest-first) |
|---|---|---|---|
| Sokoban, 100 nodes | 45.9 | 26.0 | 72.2 |
| Rubik's, 400 nodes | 0.0 | 28.8 | 58.0 |
| INT, 50 nodes | 1.7 | at most 4.0 | 59.0 |

- A text-table conflict: the AdaSubS text says BestFS does not exceed 10% on INT at 50 nodes while the table says 1.7%, which are compatible only loosely — [AdaSubS](https://arxiv.org/html/2206.00702v10).
- The authors attribute most of AdaSubS's gain to adaptivity rather than to the verifier, whose value shrinks at large budgets — [AdaSubS](https://arxiv.org/html/2206.00702v10).
- Most AdaSubS subgoals are long: Sokoban uses k=8 91.8% of the time, k=4 7.4%, k=2 0.8% — [AdaSubS](https://arxiv.org/html/2206.00702v10).
- Training data is backward or scripted. Rubik's data reverses random scrambles (30 moves in kSubS, 20 in AdaSubS), which are often suboptimal. INT proofs are built from axioms and read backward — [kSubS](https://arxiv.org/html/2108.11204v3), [AdaSubS](https://arxiv.org/html/2206.00702v10).
- Prior notes on large discrete action spaces (Q-Transformer, Sampled MuZero, DT, BraVE, DGRL) are in [gcrl_state_of_art.md Section 5](../Goal%20conditioned%20RL%20for%20LLMs/gcrl_state_of_art.md) and not repeated here.

### Inferences
- **Reverse-generated data is hindsight at the symbolic level.** "Scramble, then reverse" and "apply axioms, then read proof backward" produce goal-labeled data where the goal is defined by construction. Forward-chaining a Countdown operation sequence is exactly this. Countdown data of this kind gives a supervised subgoal generator with zero rollouts.
- **Subgoal search transposed to LLMs.** The generator is the LLM proposing an intermediate proof state or remaining-number multiset. The low-level policy is token generation between boundaries. The verifier is a cheap classifier that stops low-probability subgoal branches. AdaSubS's "longest-first" finding means long subgoals, verified cheaply, can beat fine steps, in line with the chunking evidence in other sections. It also supports a semi-MDP over logical steps rather than a token MDP.
- **Assumptions that hold and don't hold on tokens.** Deterministic dynamics and a perfect model hold. Prefix restore is free, which AdaSubS and DeepCubeA need. Offline successful data is abundant only after solving is possible, whereas for hard tasks a bootstrapping loop like Aygün's is needed. Exact state match fails, and subgoal identity needs abstraction. Search budget is costly, because each node is an LLM call.
- **Tree MDP observation.** Unlike Sokoban or Rubik's, a token MDP has no state merges, so a shortest-path value is uninformative at token level. It only becomes useful through abstract states, which already exist in Lean, INT and Countdown.

### Gaps
- I found no 2024 to 2026 paper extending kSubS or AdaSubS beyond 2023 (one dedicated search). Absence here may reflect search limits.
- I could not verify the DeepCube (McAleer et al. 2018) predecessor, so it is omitted.
- I found no GCRL evaluation on an explicit tree-structured MDP. The tree argument remains mine.
- Powderworld's action space was not confirmed in the read parts of OGBench.
- HIPS and Complete Subgoal Search have no numbers here because I read only abstracts.

## Pitfalls, negative results, reproducibility, and open problems stated by leading authors

### Takeaway
Reported numbers are not comparable across papers without care. The same baselines differ by nearly 20 points across tables, conventions for reporting vary, and tables sometimes contradict their text. Maze tasks look near-saturated while hard manipulation and stochasticity are open. The negative results point toward lower trust in quasimetric heads, in naive relabel-and-imitate, and in best-tuned peak success as a ranking.

### Cited Findings

**Benchmark and metric issues**
- **The overall row hides per-goal failure.** OGBench score is the average of binary success over 5 goals per task, 8 seeds (4 for pixels), last three evaluation epochs averaged — [OGBench](https://arxiv.org/html/2410.20092) [Summarized]. IQL's 20 on puzzle-4x5 is 100 on task 1 and 0 on tasks 2 to 5 — [TRL table](https://arxiv.org/abs/2510.22512) [Full, prior]. Multi-goal evaluation was OGBench's own stated improvement over single-goal evaluation — [OGBench](https://arxiv.org/pdf/2410.20092) [Snippet].
- **Baseline numbers shift across papers.** OTA's scores, from two 2026 tables: pointmaze-large-stitch 46 ([GITA](https://arxiv.org/html/2610.00849)) vs 66 ([LAVL](https://arxiv.org/abs/2605.25740)); humanoidmaze-giant-stitch 61 vs 79; antmaze-giant-stitch 29 vs 37; antmaze-giant-navigate 70 vs 77. HIQL's published OGBench numbers are shared by those two tables, but [GAS](https://arxiv.org/html/2506.07744v3) gives antmaze-large-stitch 71.7 vs OGBench 67, and [Eik-HiQRL](https://arxiv.org/abs/2512.12046) gives cube-single 31 and scene-play 52 vs OGBench 15 and 38.
- **Reporting conventions differ.** OGBench averages the last three evaluations. Eik-HiQRL's Table 1 uses the last evaluation and Table 2 reports "the best evaluation". DCRL averages checkpoints at 800k, 900k, 1M over 4 seeds on long-horizon tasks. GAS reports "normalized return". — [Eik](https://arxiv.org/abs/2512.12046) [Full], [DCRL](https://arxiv.org/abs/2609.02237) [Full], [GAS](https://arxiv.org/html/2506.07744v3) [Summarized]
- **Baseline omissions.** TMD's table has no HIQL column, and HIQL beats it on several stitch tasks it highlights [prior]. DCRL's table has no DQC column [Full].
- **Internal errors.** TMD's "over 33x" vs table's about 7x, with copy-like entries in one row [prior]. 1000 Layers' 1051x vs the abstract's 2x to 50x [prior]. DQC's "all environments" vs caption's "most" [prior]. AdaSubS's INT text vs table, above.
- **Peak success hides brittleness.** Töpperwien, Mohan, Lindauer argue best-tuned success conceals extractability: under a shared AWR extractor, on GCIQL, GCIVL, QRL, CRL across AntMaze, Cube, Scene, some methods rank goals well but fail downstream on Cube and Scene, while others succeed by action-conditioned advantages despite weak goal separation. The page lists NeurIPS 2026, and its BibTeX carries an alternate title, "When Are RL Hyperparameters Benign?" — [alphaXiv](https://www.alphaxiv.org/abs/2602.05459) [Abstract], [NeurIPS poster](https://neurips.cc/virtual/2026/poster/139429) [Snippet].
- **Tuning leakage.** Undocumented online evaluation for hyperparameter tuning can inflate offline RL numbers — [Clean Slate for Offline RL](https://arxiv.org/html/2504.11453v1) [Snippet]. OGBench says it tunes methods similarly and extensively but, in what I read, does not say whether tuning used online rollouts — [OGBench](https://arxiv.org/html/2410.20092) [Summarized].
- **Benchmark saturation.** I found no paper arguing OGBench is saturated. Antmaze-giant-stitch went from 2 in OGBench's references to 88.3 in [GAS](https://arxiv.org/html/2506.07744v3), 82 in [LAVL](https://arxiv.org/abs/2605.25740) and 99.5 in [ChronoForest](https://arxiv.org/abs/2606.06618). Those are different method classes, on the authors' own runs.

**Negative results**
- QRL's objective collapses on manipulation regardless of architecture, and IQE can degrade manipulation — [LAVL](https://arxiv.org/abs/2605.25740) [Full].
- Naive HER + BC underperforms HER — [Zhang, Stadie](https://ar5iv.labs.arxiv.org/html/2209.13046) [Summarized].
- Iterated outcome-conditioned imitation can lose performance — [Eysenbach et al.](https://arxiv.org/html/2206.03378) [Summarized].
- TD does not uniformly stitch best, MC can stitch, and CMD trails CRL on a discrete grid — [Bortkiewicz et al.](https://arxiv.org/html/2510.21995v1) [Summarized]. This partly complicates [Ghugare et al.'s](https://arxiv.org/abs/2401.11237) framing that supervised methods should not stitch. Larger critics narrow gaps for both.
- Offline CRL usually gets worse with depth, and TD saturates at depth 4 — [1000 Layers](https://arxiv.org/abs/2503.14858) [Summarized, prior].
- AdaSubS's kSubS at 100 Sokoban nodes loses to plain BestFS, 26.0 vs 45.9, so subgoal search is not uniformly better at very low budgets — [AdaSubS](https://arxiv.org/html/2206.00702v10) [Summarized].
- QRL scored only 4 on pointmaze-teleport-navigate, against GCIVL 45 — [OGBench](https://arxiv.org/html/2410.20092) [Summarized, prior].

**Open problems, as stated by authors**
- Unbiased divide-and-conquer under stochasticity — [TRL](https://arxiv.org/abs/2510.22512) [Full, prior]; [DCRL](https://arxiv.org/abs/2609.02237) [Full].
- When hierarchy helps, given cube tasks are hard despite short horizons — [DCRL](https://arxiv.org/abs/2609.02237) [Full].
- Compositional notions of temporal abstraction, off-policy distance correction, and explicit intrinsic-distance representations — [GITA](https://arxiv.org/html/2610.00849) [Summarized].
- Test-time generalization, a single method across all categories, and why PointMaze is so hard — [OGBench](https://arxiv.org/html/2410.20092) [Summarized].
- Separately parameterized actor generalization, exploration effects, richer environments — [Bortkiewicz et al.](https://arxiv.org/html/2510.21995v1) [Summarized].
- Representations whose geometry supports PDE value learning, and contact-rich extensions — [Eik-QRL](https://arxiv.org/abs/2512.12046) [Full].
- Why simple single-goal CRL explores — [Liu et al.](https://arxiv.org/abs/2408.05804) [Abstract].
- Goal and task distribution selection, and function-approximation analysis of OCBC — [Eysenbach et al.](https://arxiv.org/html/2206.03378) [Summarized].
- Stochastic domains and recursive combination for subgoal search — [AdaSubS](https://arxiv.org/html/2206.00702v10) [Summarized].

### Inferences
- Treat cross-paper rankings as ties unless margins exceed about 15 to 20 points, given OTA's table-to-table drift. This threshold is my rough heuristic from a handful of cells.
- "Solved mazes, unsolved cubes" is the honest summary. Cube-octuple's best score I saw is DQC's 34, and LAVL's cube-triple is 11, while mazes reach the 90s. Since DCRL observes cube difficulty is not just horizon, an LLM report should not assume horizon is its main problem either.
- The saturation pattern suggests maze scores now mostly measure planning over temporal-distance embeddings, not value learning under challenge. A dedicated stochastic and compositional suite would be more informative.

### Gaps
- I found no dedicated reproducibility audit of OGBench's reference code, and I did not check its GitHub issues.
- OTA's two-table difference may come from different seeds or code. LAVL marks OTA reproduced only on manipulation tasks, so the maze discrepancies are unexplained.
- [Beyond Success Rates](https://www.alphaxiv.org/abs/2602.05459) was read only at abstract level, so the extent of its diagnostics is unverified.
- Leading authors' open-problem statements here come from paper conclusions. I did not read talks or blogs.

## Which core GCRL ideas have not been tried on LLMs?

### Takeaway
On what I read, four families have an LLM application: hindsight relabeling on outcomes, learning-progress goal selection, LLM-generated goals, and a token-level contrastive critic. Nearly everything else in this census is untried or unfound. This includes quasimetrics, divide-and-conquer backups, subgoal search with verifiers on token streams, Q-filtered relabeling, successor measures, importance-weighted hindsight in policy gradients, and frontier-based goal sampling.

### Cited Findings

| Status | Idea | Evidence |
|---|---|---|
| Applied on LLMs or language models | Hindsight goal relabeling on outcomes | [CodeIt](https://arxiv.org/abs/2402.04858) [Snippet]; [LfH on VLAs](https://arxiv.org/abs/2607.09042) [Summarized, prior] |
| Applied | Learning-progress prioritization | [MAGELLAN](https://arxiv.org/abs/2502.07709) [Abstract] |
| Applied, LLM as selector or generator rather than the trained agent | Interesting-task or goal generation | [OMNI](https://arxiv.org/abs/2306.01711) [Abstract]; [Pourcel et al.](https://neurips.cc/virtual/2024/101056) [Snippet] |
| Applied, adjacent | Goal-conditioned sequence with GRPO on molecules | [LLMol](https://arxiv.org/pdf/2607.19044) [Snippet] |
| Applied, adjacent | Token-level contrastive critic | [Nath et al.](https://arxiv.org/abs/2407.13887) [Summarized, prior] |
| Applied, adjacent | Prefix conditioning on successes, with Go-Explore-like logic | [PrefixRL](https://arxiv.org/abs/2601.18795) [Abstract, prior] |
| Applied, adjacent | Supervised distance on Lean proof states | [LeanProgress](https://arxiv.org/abs/2502.17925) [Abstract, prior] |
| Not found | Quasimetric heads, CMD, TMD, MQE, QRL | prior notes ran searches for this and found none |
| Not found | Divide-and-conquer backups (TRL, DCRL, SGT) | no hit in what I read |
| Not found | k-step subgoal generation with verifier, in LLM post-training | no hit, LeanProgress is the nearest neighbor |
| Not found | Q-filtered relabeling (HDM) and normalized OCBC | no hit |
| Not found | Importance-weighted hindsight in PG for LLMs (HPG style) | no hit; LfH uses an importance ratio in a GRPO loss, so this is partly covered for VLAs |
| Not found | Multi-timescale value conditioning (GITA) | no hit |
| Not found | Successor-measure and FB representations | no hit |
| Not found | Frontier and density goal sampling (Skew-Fit, MEGA, SSE) | no hit |
| Not found | Asymmetric self-play (Alice proposing, Bob solving) | no hit |
| Not found | Graph planning over abstract states (GAS, SoRB) | no hit |

### Inferences
- A rough ranking of what to prioritize, as a judgment call, is Q-filtered or normalized relabeling, then verified subgoal generation at logical boundaries, then frontier sampling of goals by verifier-labeled solvability, then bottom-up segment scheduling. These have sourced evidence on discrete or deterministic problems and low incremental cost.
- Asymmetric self-play maps naturally to LLMs: one model proposes a task it has solved and another must solve it. Its "repeat" variant needs only a replay of prefixes. It is an open space.
- Lowest prior: quasimetric heads and optimal temporal distance on raw tokens, for reasons in the earlier notes, plus the categorical-structure evidence here.

### Gaps
- "Not found" is limited by search depth, and another researcher may have more on the LLM side.
- I did not verify whether industry reports use these methods without publication.
- Read-depth coverage limits: of the 113 distinct arXiv IDs linked here (plus non-arXiv sources), in this pass I read 3 papers directly from PDF text (DCRL, LAVL, Eik-QRL), 9 through summarized full pages (GITA, GAS, kSubS, AdaSubS, Zhang and Stadie, the OCBC critique, Aygün et al., Bortkiewicz et al., OGBench). The rest are abstract, snippet or prior-note entries. Claims marked [Abstract] or [Snippet] should be opened before being quoted in a final report.
