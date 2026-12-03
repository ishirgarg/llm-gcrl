# Census of Replay, Staleness, and Off-Policy Correction in LLM RL

Date of search: 2026-11-05. Covers 2023 to November 2026 for LLM work, plus older foundations.

**Read-depth tags.** These describe how I read each paper.
- **[Full]**: I pulled the full text (arXiv HTML or PDF) and read the method passage and the results table or passage directly in raw text. I did not read every page.
- **[Summarized]**: I read it through keyword excerpts of the full text, a summarizing fetch or search digest, or the earlier notes, which used a summarizing fetch. Numbers that exist only in figures were not seen.
- **[Abstract]**: abstract only.
- **[Snippet]**: a search-result excerpt or a listing title only. Check before relying on it.

**Seeds column.** "n/s" means no training-seed count appeared in the passages I read. It does not mean the paper has none.

**Name collisions that will cause citation errors.** BAPO is two papers: Batch Adaptation ([2602.20722](https://arxiv.org/abs/2602.20722), titled "Buffer Matters", the one the earlier notes cite) and BAlanced ([2510.18927](https://arxiv.org/abs/2510.18927)). POPO is two papers: Group Prioritized ([2606.01281](https://arxiv.org/abs/2606.01281)) and Positive-Only ([2605.06650](https://arxiv.org/abs/2605.06650)). P3O is the classic [1905.01756](https://arxiv.org/abs/1905.01756), adopted for LLMs in [2605.12380](https://arxiv.org/abs/2605.12380). RPG is Retrospective PG ([2506.06178](https://arxiv.org/abs/2506.06178)) or KL-regularized RPG ([2505.17508](https://arxiv.org/abs/2505.17508)). BPO is Bellman ([2609.15987](https://arxiv.org/abs/2609.15987)) or Bounded Ratio ([2604.18578](https://arxiv.org/abs/2604.18578)). SPEAR is [2509.22601](https://arxiv.org/abs/2509.22601) or [2605.07977](https://arxiv.org/abs/2605.07977). In LLM titles, "MPO" means Magnetic, Mixed, or Maximum Preference Optimization, not maximum a posteriori policy optimization.

## How was this census searched, and what changed from the earlier pass?

### Takeaway
The literature is far larger than the earlier pass implied, with most of it from 2026, and the flagged gaps mostly have answers now. V-trace has been run on LLMs, the prefix-tree argument is now a published theorem, and Kimi and MiniMax turn out to take opposite approaches to off-policy data.

### Cited Findings
**Query families tried**
- arXiv API abstract queries (40, with sort by submission date, 40 results each; 698 unique IDs after dedup): experience replay, replay buffer, prioritized replay, off-policy plus GRPO, importance sampling, stale, staleness, asynchronous, V-trace, Retrace, DICE, doubly robust, off-policy evaluation, mirror descent, trust region, MPO, advantage weighted, self-imitation, rejection sampling, best-of-N, reinforced self-training or iterated distillation, policy mixture, population-based, federated, behavior policy, cross-model, student-teacher, memory plus experience, sample efficiency, sample reuse, policy divergence bound, staleness bound, effective sample size, token-level importance, rollout reuse, hindsight, offline RL, on-policy vs off-policy.
- arXiv site abstract search (10 queries completed before HTTP 429): experience replay, replay GRPO, prioritized replay, hindsight GRPO, off-policy GRPO, off-policy LLM, importance sampling GRPO, off-policy correction, stale rollouts, staleness.
- About 25 web searches on lab reports, framework docs, AWR/RWR, IDA, mixture IS, memory, pitfalls, and OPE.
- Direct reads of raw Tunix source and of framework docs.

**Corrections to the earlier notes**
- "No paper applying V-trace to LLM RL" is now false. [COPC](https://arxiv.org/abs/2610.09597) runs V-trace as a baseline on Qwen3-4B and Llama-3.2-3B, and [BRACE](https://arxiv.org/abs/2609.09783) analyzes why it fails on long-horizon agents.
- The prefix-tree argument the notes labeled "my derivation" is published as a theorem: under history-injective dynamics the state-visitation ratio equals the product of per-step ratios on every trajectory ([2609.39634](https://arxiv.org/abs/2609.39634)). Related objectives use it: MinPRO ([2601.22718](https://arxiv.org/abs/2601.22718)), CTPO ([2605.07331](https://arxiv.org/abs/2605.07331)), PNPO ([2608.01418](https://arxiv.org/abs/2608.01418)), TAPO ([2610.13020](https://arxiv.org/abs/2610.13020)), EPIC ([2610.29999](https://arxiv.org/abs/2610.29999)).
- "No paper tests hindsight relabeling with GRPO or PPO on math or Countdown" still holds narrowly but needs a qualifier: TBRM-RLOO with hindsight relabeling on Countdown raises Pass@1 from 0.56 to 0.64, using a Bellman-residual loss with RLOO grouping rather than GRPO or PPO ([2610.21060](https://arxiv.org/abs/2610.21060)) [Summarized]. Many "hindsight" GRPO hits from the API are credit assignment, not goal relabeling, and I did not read them all.
- Tunix does have a staleness knob: `off_policy_steps` in the agentic learner, default 0, which prefills the prompt queue with `off_policy_steps + 1` batches and tags trajectories with `policy_version` ([agentic_rl_learner.py](https://github.com/google/tunix/blob/main/tunix/rl/agentic/agentic_rl_learner.py)) [Full]. I found no replay buffer there. The `buffer` in that file is a micro-batch accumulator.

### Inferences
- Much of the "finite window" evidence confounds three different things: sample age, sample reuse count, and whether the KL anchor or reference is ever refreshed. The new literature separates them, and they behave differently (see the staleness section).

### Gaps
- Not all 698 hits were read. I reviewed titles from the API queries and abstracts for about 90. Full text was pulled for 174 papers, most read only by targeted extraction, and most 2026 preprints are tagged accordingly.
- Thirty-odd site-search queries were blocked by rate limiting (other agents share this IP), as were OpenAlex and Semantic Scholar. I ran the same families through the API instead. OpenReview, ACL Anthology, and NeurIPS were reached only incidentally through web search, so conference-only work is likely undercounted.
- October 2026 alone contains dozens of relevant preprints, almost none peer reviewed. Expect a long tail I missed, especially in on-policy self-distillation, which I treated only as adjacent.
- HTML extraction lost some digits in equations and tables, and figure-only results were not seen.

## Census: what has been tried, by idea?

### Takeaway
About 200 cited works follow (207 unique arXiv IDs across these notes, including foundations). They cluster by what they do with old data: replay it into a policy gradient, tolerate it once, correct it, pull it from other models, imitate it, or turn it into context.

### Cited Findings

**A. Replay into the update**

| Paper | Idea | Task | Model | Result (baseline) | Seeds | Reported pitfall | Read |
|---|---|---|---|---|---|---|---|
| [Arnal et al., 2604.08706](https://arxiv.org/abs/2604.08706) | Uniform FIFO; positive-bias δ; AsymRE | OpenR1-Math-220k, MATH | Qwen2.5-7B, Qwen3-0.6B | Up to 40% compute saved at N=84, (W,T)=(5,3) (no buffer) | 10 for headline, ≥4 elsewhere; median, IQR | Lower diversity; theory says x*→0 at small μ | [Full] |
| [DOTS+RR, 2506.05316](https://arxiv.org/abs/2506.05316) | Recent-rollout FIFO plus prompt selection | 6 LLM-dataset pairs | n/s | 25-65% less time to GRPO's performance (joint effect) | n/s | Slightly off-policy, modified loss | [Summarized] |
| [RePO, 2506.09340](https://arxiv.org/abs/2506.09340) | Recency, reward-oriented vs random; split group advantages | 7 math sets | 5 LLMs | +18.4 at Qwen2.5-Math-1.5B, +4.1 at Qwen3-1.7B (GRPO); +15% cost, +48% effective steps | n/s | Pooling old and new in one group costs 7.7, 16.4 pts | [Summarized] |
| [2606.04560](https://arxiv.org/abs/2606.04560) | Age cap, rollout-level priority, fresh-anchored | Math | Qwen3 0.6B, 1.7B, 4B | Avg +0.38/+0.83/+4.35 (GRPO) | 1 | Cap 60 below GRPO; pool mixing below GRPO at 4B | [Summarized] |
| [FreshPER, 2604.16918](https://arxiv.org/abs/2604.16918) | exp(-age/τ) priority | 8 tasks, agents, VLM | 0.5B-7B | +46% NQ, +133% FrozenLake, +367% Sokoban (on-policy) | 1 | PER without decay loses; τ=1500 fails Sokoban | [Summarized] |
| [Headroom-Drift, 2609.03941](https://arxiv.org/abs/2609.03941) | Group replay gated by drift | Math, search | Qwen2.5-Math-1.5B | Mean@32 0.3533 vs GRPO 0.3356; recency-only 0.3117 | partly 1 | Age is a poor proxy; rejection seen at youngest ages | [Summarized] |
| [POPO-group, 2606.01281](https://arxiv.org/abs/2606.01281) | Replace ineffective groups by recent effective ones; decoupled IS | Math, Countdown, geometry | DSR-1.5B, Qwen-3B, Qwen-VL | Countdown CD4 48.7 vs GRPO 39.0, DAPO 49.8, at 205k vs 877k rollouts; matches DAPO with 30% of rollouts | n/s | POPO-stale(10) collapses; replay-all-groups degrades; π_old objective collapses | [Full] |
| [BAPO-Batch, 2602.20722](https://arxiv.org/abs/2602.20722) | Short buffer plus re-rolled hard prompts | Math | 1.5B, 7B | 56.01 vs GRPO 51.58, DAPO 54.20; 733k vs 1921k rollouts | n/s | Policy stability across buffer ages | [Summarized] |
| [BAPO-Balanced, 2510.18927](https://arxiv.org/abs/2510.18927) | Adaptive clip under replay, partial rollout, staleness | AIME | 7B, 32B | Above SkyWork-OR1-7B (authors' claim) | n/s | Negative samples dominate gradient; clip blocks entropy increases | [Abstract] |
| [ExGRPO, 2510.02245](https://arxiv.org/abs/2510.02245) | 50% experience, lowest-entropy selection | Math | Qwen2.5-Math-7B and others | Avg +3.5 ID, +7.6 OOD (GRPO) | n/s | ρ=75% below on-policy; lucky-hit snowball | [Summarized] |
| [RLEP, 2507.07451](https://arxiv.org/abs/2507.07451) | Age-free verified successes from a prior run | AIME, AMC | Qwen2.5-Math-7B | AIME24 38.2→39.9, AIME25 19.8→22.3, AMC 77.0→82.2 | no variance given | Adding failures gave no gain | [Summarized] |
| [AR3PO, 2509.25808](https://arxiv.org/abs/2509.25808) | Reuse past correct answers when all fresh fail | Math | 7B, 8B, 32B | Up to 4.2× fewer rollouts vs DAPO; no-correct prompts about 0.3 to 0.2 | n/s | At 32B comparable only | [Summarized] |
| [Re:Max, 2610.11064](https://arxiv.org/abs/2610.11064) | One verified sample per discovered mode, uniform, age-free | ModeBench (multi-solution synthetic) | Qwen2.5-0.5B, Falcon3-1B, Qwen2.5-3B | Pass@8 +90% vs Dr.GRPO, 1.9× effective modes | 5 | RLVR cuts modes in 14 of 15 comparisons | [Summarized] |
| [ReRULE, 2606.15333](https://arxiv.org/abs/2606.15333) | Low-reward hard-case group replay with IS | Unlearning | n/s | MUSE-Books Retain Quality 46.3→56.2 | n/s | Limited gain on simple TOFU | [Abstract] |
| [ReFlow, 2610.21640](https://arxiv.org/abs/2610.21640) | Dual replay cycle, global staleness δ, adaptive replay ratio | Reasoning, agents | Qwen3-1.7B and others | Up to 2.06× throughput, comparable accuracy | n/s | Larger staleness gives diminishing returns | [Summarized] |
| [FTW, 2610.03361](https://arxiv.org/abs/2610.03361) | CEM ordinal filter on buffer, no groups or critic | Sokoban, Search-R1 | Qwen2.5 | Matches GRPO and PPO with buffers 2000 and 10k | 10 (diagnostics) | Bounded risk-seeking offset | [Summarized] |
| [TBA, 2503.18929](https://arxiv.org/abs/2503.18929) | Trajectory balance on recency/reward buffer | GSM8K, TL;DR, red-teaming | Pythia 410M to Qwen2.5-7B | ≥4× wall-clock; beats Online DPO, Dr. GRPO | n/s | Sync period and m trade off off-policyness | [Summarized] |
| [ReVal, 2603.23355](https://arxiv.org/abs/2603.23355) | Logits as Q; Bellman plus reward shaping; replay | Math | DSR-1.5B, Qwen2.5-Math-7B | Avg 45.6 vs GRPO 43.4; 39.6 vs 38.4; avg 4.3× speedup | n/s | TBRM alone mis-calibrated at start | [Full] |
| [VSR, 2610.15888](https://arxiv.org/abs/2610.15888) | Prefix replay ∝ value-variance proxy, on-policy continuation | Math, Sokoban, BabyAI | n/s | Beats GRPO, GiGPO on most | n/s | Approximation, not unbiased | [Summarized] |
| [SOUP, 2601.21476](https://arxiv.org/abs/2601.21476) | Old-policy prefix, on-policy continuation | Math | Two backbones | Above on-policy at all nonzero ratios | n/s | Whole-trajectory mixing destabilizes | [Summarized] |
| [Kimi k1.5, 2501.12599](https://arxiv.org/abs/2501.12599) | Partial rollout segments reused across iterations | Math, code, vision | Kimi k1.5 | Infrastructure, no isolated effect | n/a | Segments can be excluded from loss | [Full] |
| [SPEC-RL, 2509.23232](https://arxiv.org/abs/2509.23232) | Prior segments as verified speculative prefixes (remains on-policy) | Math | n/s | Cuts rollout compute | n/s | n/s | [Abstract] |
| [RoRecomp, 2509.25958](https://arxiv.org/abs/2509.25958) | Priority batches plus compensation batches from buffer | Reasoning, agents | n/s | Shorter responses | n/s | Buffer needed to prevent collapse | [Abstract] |
| [DyJR, 2603.16157](https://arxiv.org/abs/2603.16157) | JS regularizer against recent trajectories | Reasoning | n/s | Reported above RLEP, ExGRPO | n/s | Direct replay concentrates policy | [Abstract] |
| [Fatemi, 2601.02648](https://arxiv.org/abs/2601.02648) | Problem-level priority | Reasoning | n/s | None in abstract | n/s | n/s | [Abstract] |
| [EFRame, 2506.22200](https://arxiv.org/abs/2506.22200) | Filter plus replay of rare useful | Geometry3K and others | n/s | +37.9% relative | n/s | n/s | [Abstract] |
| [LoRR, 2508.06412](https://arxiv.org/abs/2508.06412) | Repeated training per batch with resets | Preference | n/s | None in abstract | n/s | n/s | [Abstract] |
| [ARPO, 2505.16282](https://arxiv.org/abs/2505.16282) | Success replay for GUI agents | OSWorld | VLM | n/s | n/s | n/s | [Abstract] |
| [CodeIt, 2402.04858](https://arxiv.org/abs/2402.04858) | Prioritized hindsight replay, supervised | ARC | LLM | 15% of ARC eval | n/s | n/s | [Abstract] |
| [DART-ES, 2610.06993](https://arxiv.org/abs/2610.06993) | Rare-solvable replay for evolution strategies | GSM8K, math | 5 base models | 73.53 vs ES 72.07, GRPO 73.26 | n/s | n/s | [Abstract] |
| [OP-GRPO, 2604.04142](https://arxiv.org/abs/2604.04142) | Replay with sequence IS (flow-matching, not LLM) | Image, video | Flow models | 34.2% of steps vs Flow-GRPO | n/s | Late-step ratios ill-conditioned | [Abstract] |
| [ExpReS-VLA, 2511.06202](https://arxiv.org/abs/2511.06202) | Retrieval plus prioritized replay in embeddings | LIBERO | OpenVLA | 82.6% to 93%+ | n/s | n/s | [Abstract] |
| [f-TB, 2605.15417](https://arxiv.org/abs/2605.15417), [RapTB, 2603.00454](https://arxiv.org/abs/2603.00454), [FlowRL, 2509.15207](https://arxiv.org/abs/2509.15207) | GFlowNet objectives, off-policy capable | RLVR | n/s | n/s | n/s | Prefix collapse, biased replay | [Snippet] |
| [Prompt Replay, 2603.21177](https://arxiv.org/abs/2603.21177) | Prompts only, on-policy completions | Math | Qwen2.5, Qwen3-8B | About 30% more steps, converges to baseline | n/s | Baseline ended 2 points higher in two runs | [Summarized] |

**B. Tolerating or controlling staleness (each sample used about once)**

| Paper | Idea | Task | Model | Result (baseline) | Seeds | Reported pitfall | Read |
|---|---|---|---|---|---|---|---|
| [OAPL, 2602.19362](https://arxiv.org/abs/2602.19362) | KL-to-sampler squared regression, no IS, buffer cleared at sync | Math; LiveCodeBench | Qwen3-4B-Thinking; DSR-14B | Stable at L=50, 100, about 400 on code; about 200K samples vs DeepCoder 650K | 3 (math curves) | Could not reproduce DeepCoder's 60.6% | [Full] |
| [Lambert / β-shift, 2605.28150](https://arxiv.org/abs/2605.28150) | Shifted-advantage target | Off-policy math | n/s | Stable at L=32, 128, 256 where OAPL degrades | n/s | OAPL entropy collapse at small β | [Summarized] |
| [GGPO, 2610.20814](https://arxiv.org/abs/2610.20814) | Log-mean-exp contrast, no learner IS, refresh | Math | Qwen3-1.7B | 46.58 at N=8, 46.39 at N=128; GRPO 42.64, 39.02 | 3 at N=8, 128; 1 otherwise | Fixed reference 32.96 vs 46.58 | [Full] |
| [μ-GRPO, 2605.17570](https://arxiv.org/abs/2605.17570) | Relaxed clip, negative-suffix veto, four stages | Math | 5 models | μ=1024 Avg 48.0 vs GRPO μ=4 47.3 (7B); 2.2× speedup DS-7B | n/s | Below GRPO at Qwen3-8B (48.2 vs 50.3) | [Full] |
| [M2PO, 2510.01161](https://arxiv.org/abs/2510.01161) | Second-moment mask ≤0.04 | Math | 6 models | Matches at s=256 (51.3 vs 50.7) | n/s | Unstable in [VCPO](https://arxiv.org/abs/2602.17616)'s GSM8K setup | [Summarized] |
| [VCPO, 2602.17616](https://arxiv.org/abs/2602.17616) | ESS-scaled step, optimal baseline | Countdown, MATH, AIME | Up to Qwen2.5-7B+ | Countdown 41.9% at k=10 vs sync 38.4% | n/s | TIS alone collapses at k=10-12 | [Summarized] |
| [VESPO, 2602.10693](https://arxiv.org/abs/2602.10693) | Variational sequence-weight kernel | Math | Qwen3-30B | N=64 Avg 58.5 vs GRPO 44.7; N=4 66.4 vs 49.8 | n/s | Sequence-level "SAPO" fell to 18.4 at N=64 | [Full] |
| [GAC, 2603.01501](https://arxiv.org/abs/2603.01501) | Project out stale-aligned gradient direction | Math | Qwen3 1.7-8B, Llama-3.2-3B | s=16: Llama 20.5 vs GRPO 18.5, M2PO 18.9, sync 20.1 | n/s | High cosine between consecutive gradients | [Summarized] |
| [GMC-GRPO, 2610.01896](https://arxiv.org/abs/2610.01896) | Group-mass capping with bound | Math | Qwen3 | Best among stable baselines at avg delay about 160 | n/s | Trajectory clipping bias persists as G→∞ | [Summarized] |
| [Proximal KL, 2610.18738](https://arxiv.org/abs/2610.18738) | Reference separated from sampler; future KL credit | Math | Qwen3 1.7B, 4B | Above GRPO in 7 of 7 off-policy comparisons, up to +2.58 | 3 at 1.7B | PG, CISPO collapse | [Summarized] |
| [Cool the Sampler, 2609.36953](https://arxiv.org/abs/2609.36953) | Sampler T=0.8, learner T=1, TIS | GSM8K | Qwen2.5-Math 1.5B, 7B | Interval 192 cooled 0.857 = 96 uncooled | 3; 2 at 7B | Sharp cliff at step 185-190 | [Summarized] |
| [Probe the Harness, 2610.02911](https://arxiv.org/abs/2610.02911) | Harness audit | GSM8K | verl, single-GPU | Harness errors reverse rankings | 3 | Clip fraction 0 on every update | [Summarized] |
| [DLC, 2610.40945](https://arxiv.org/abs/2610.40945) | Center numerics, clip lag, resync at ESS<½ | Math | Qwen3 0.6B, 1.7B | Within 2× on-policy noise floor | 3 | IS fails at step 11 on 1.7B | [Summarized] |
| [TETPO, 2610.14440](https://arxiv.org/abs/2610.14440) | Target-ESS power tempering | Math | n/s | Reported above baselines at high staleness | n/s | n/s | [Abstract] |
| [COPC, 2610.09597](https://arxiv.org/abs/2610.09597) | Token mask plus clipped-ratio TD residual, actor-critic | Tool math, search | Qwen3-4B, Llama-3.2-3B | 50.29 vs V-trace 45.35, AReaL 48.26; stable s=8-64 | n/s | Advantage staleness; baseline late collapse | [Full] |
| [BRACE, 2609.09783](https://arxiv.org/abs/2609.09783) | Bounded prefix correction, anchored MC tail for critic | BrowseComp-Plus | n/s | +2.4% mean@1; 2.46× per step; stable at 50 | n/s | V-trace horizon dilemma | [Summarized] |
| [SAO, 2607.07508](https://arxiv.org/abs/2607.07508), [Li2SAO, 2610.40726](https://arxiv.org/abs/2610.40726) | Single rollout, critic, double-sided clip | Coding, math | n/s | Above GRPO on agents; reverse on reasoning without pretrained value | n/s | Cold critic lags early | [Abstract] |
| [ESTR, 2607.22186](https://arxiv.org/abs/2607.22186) | Entropy-scaled log-ratio mask | Agents, AIME | n/s | Matches sync at 2.6× speed | n/s | Magnitude-only masks admit noise | [Abstract] |
| [SIS, 2607.04728](https://arxiv.org/abs/2607.04728) | Token rejection | Math | Qwen3 8B, 30B | 52.59 vs 49.05; 57.66 vs 51.29 | n/s | Falls with N | [Summarized] |
| [SAT, 2607.18722](https://arxiv.org/abs/2607.18722) | Mismatch-shrunk clip | AIME | Qwen3-30B | 35.83 vs 31.25 | 1 | GRPO, GSPO collapse at lag 8 | [Summarized] |
| [Score centering, 2609.20807](https://arxiv.org/abs/2609.20807) | Additive drift correction | Math | 0.6B-30B | Beats IS under quantization; composes under staleness | n/s | n/s | [Abstract] |
| [ASymPO, 2606.03070](https://arxiv.org/abs/2606.03070) | No behavior probabilities needed | Math | n/s | n/s | n/s | n/s | [Abstract] |
| [PACE, 2609.36830](https://arxiv.org/abs/2609.36830) | Pool-aware staleness filter | 6 benchmarks | n/s | +18.7% vs unfiltered async; 47.1% less GPU than sync | n/s | n/s | [Snippet] |
| [AsyncOPD, 2606.24143](https://arxiv.org/abs/2606.24143), [f-OPD, 2605.17862](https://arxiv.org/abs/2605.17862) | Staleness in distillation | Reasoning, agents | n/s | 1.6-3.8× throughput | n/s | Reverse KL fragile; forward KL robust | [Abstract] |
| [Async ES, 2610.04196](https://arxiv.org/abs/2610.04196) | Bounded-staleness ES, no correction | Endless Terminals | Qwen2.5-7B | Async-1 25.9 vs sync 25.4; delay 8 costs 3.1; GRPO 29.0 | 3 eval | n/a | [Abstract] |

**C. Off-policy correction and trust regions** (rows not already above)

| Paper | Idea | Task | Model | Result (baseline) | Seeds | Reported pitfall | Read |
|---|---|---|---|---|---|---|---|
| [Free Everywhere, 2609.39634](https://arxiv.org/abs/2609.39634) | Exact prefix ratio, tempered by α | Scheduling; structured record | Qwen2.5-0.5B | α=0.1 +6.7 pp vs PPO, 16 of 16 seeds; α=1 +0.1 | 10-25 | Full correction null to harmful when held | [Summarized] |
| [PNPO, 2608.01418](https://arxiv.org/abs/2608.01418) | Geometric-mean prefix weight | Long-context math | n/s | 4 epochs 50.24 vs GSPO 47.24, GRPO 47.05 | 1 | Inconsistent at 1 epoch | [Full] |
| [EPIC, 2610.29999](https://arxiv.org/abs/2610.29999) | Exact-KL prefix sequence clip | Math, off-policy MoE | Qwen3-30B-A3B | 39.34 vs DAPO 35.45, CTPO 33.98, GRPO 28.65 | 3 | n/s | [Full] |
| [TAPO, 2610.13020](https://arxiv.org/abs/2610.13020) | State-distribution correction, geometric mean, dynamic clip | Math, code | Qwen3-8B | Up to +48% vs GRPO | n/s | n/s | [Summarized] |
| [MinPRO, 2601.22718](https://arxiv.org/abs/2601.22718), [CTPO, 2605.07331](https://arxiv.org/abs/2605.07331), [HISPO, 2609.15471](https://arxiv.org/abs/2609.15471), [SSPO, 2602.19327](https://arxiv.org/abs/2602.19327) | Prefix, cumulative, segment, soft sequence weights | Math, tool math | Varied | Reported gains | n/s | Product unstable | [Summarized] |
| [GSPO, INTELLECT-3, 2512.16144](https://arxiv.org/abs/2512.16144) | Sequence vs token masks [0.5, 5] | Math | Qwen3 | max_off_policy 8 | n/s | GSPO collapsed at high off-policyness | [Summarized] |
| [CISPO, MiniMax-M1, 2506.13585](https://arxiv.org/abs/2506.13585) | Clip IS weight, no token dropped | AIME 2024 | Qwen2.5-32B | Matches DAPO in 50% of steps | n/s | PPO clip removes reflective tokens | [Full] |
| [DISPO, 2602.00983](https://arxiv.org/abs/2602.00983) | Four-way clip by correctness | AIME'24 | n/s | 61.04 vs CISPO 55.42, DAPO 50.21 | n/s | Bad negative clip causes collapse | [Abstract] |
| [TOPR, 2503.14286](https://arxiv.org/abs/2503.14286) | Tapered clip on negatives | GSM8K, MATH, offline | Llama 3 8B, DS-R1 8B | Above PPO, DPO, naive REINFORCE; 79.6 vs 75.4 with curated balance | n/s | Naive REINFORCE collapses; PPO stalls | [Summarized] |
| [AGRO, 2503.19612](https://arxiv.org/abs/2503.19612) | Generation consistency | MATH | n/s | +7% vs +4% lift | 2 | KL-PG misses optimum off-policy | [Summarized] |
| [RPG-KL, 2505.17508](https://arxiv.org/abs/2505.17508) | KL-correct objective, iterative reference | AIME | Qwen3-4B | 52% vs official 47% on AIME25 | n/s | n/s | [Abstract] |
| [Kimi k1.5](https://arxiv.org/abs/2501.12599), [K2, 2507.20534](https://arxiv.org/abs/2507.20534) | Online mirror descent, squared log-ratio, optimizer reset | Multi-domain | Kimi | Production | n/a | K2.5 needed a token gradient mask | [Full] |
| [PMD-mean, 2602.05933](https://arxiv.org/abs/2602.05933) | Mixed KL-χ² implicit regularizer | Math | n/s | Reported above baselines | n/s | n/s | [Summarized] |
| [BPO, 2609.15987](https://arxiv.org/abs/2609.15987), [KLPO, 2610.08963](https://arxiv.org/abs/2610.08963), [GBMPO, 2602.04380](https://arxiv.org/abs/2602.04380) | PMD family; KL at sampler; Bregman | Math, code | n/s | GBMPO 86.7% vs 81.2% GSM8K | n/s | n/s | [Abstract] |
| [A*-PO, 2505.20686](https://arxiv.org/abs/2505.20686) | Regress to optimal advantage with fixed reference | Math | n/s | Up to 2× faster | n/s | n/s | [Abstract] |
| [DPPO, 2602.04879](https://arxiv.org/abs/2602.04879) | TV or KL mask anchored at rollout policy | Math, Gem | Qwen3-1.7B etc. | Stable with minimal mask at δ=0.5 | n/s | Decoupled anchor collapses; TIS degrades | [Full] |
| [DRPO, 2606.09821](https://arxiv.org/abs/2606.09821), [QUATRO, 2602.04620](https://arxiv.org/abs/2602.04620), [TRM, 2512.23075](https://arxiv.org/abs/2512.23075) | Smooth, exact, sequence-mask trust regions | Math | n/s | Stability claims | n/s | Bounds O(T²) vacuous | [Abstract] |
| [RGPO, 2604.14895](https://arxiv.org/abs/2604.14895) | Smooth acceptance gate on ratio | HH-RLHF; MuJoCo | Qwen2.5-1.5B | +14.8% reward vs PPO-RLHF; −53.1% KL vs GRPO | 3 | AWR fails in MuJoCo at 10 epochs | [Summarized] |
| [R2VPO, 2601.03320](https://arxiv.org/abs/2601.03320) | Ratio-variance constraint plus buffer | Math | openPangu 1B | R2VPO-OFF 28.17 vs GRPO 27.03 | n/s | n/s | [Summarized] |
| [P3O-LLM, 2605.12380](https://arxiv.org/abs/2605.12380) | ESS-set clip and KL | Math, FP8 | Qwen3-8B | Avoids GRPO's late collapse | n/s | n/s | [Abstract] |
| [Comedy of Estimators, 2512.21852](https://arxiv.org/abs/2512.21852) | KL estimator study | Math | n/s | KL helps async stability | n/s | Biased gradient setups unstable | [Abstract] |

**D. Other models' data**

| Paper | Idea | Task | Model | Result (baseline) | Seeds | Reported pitfall | Read |
|---|---|---|---|---|---|---|---|
| [RL-PLUS, 2508.00222](https://arxiv.org/abs/2508.00222) | Mixture IS over π_old and unknown π_ω; static external data | Math | Qwen2.5-Math-7B | 53.4 vs GRPO 45.5, DAPO 46.8, LUFFY 50.1 | n/s | Removing MIS drops to 45.5 | [Full] |
| [LUFFY, 2504.14945](https://arxiv.org/abs/2504.14945) | Off-policy traces when rollouts fail | Math | Qwen2.5-Math-7B | 49.6 vs on-policy 44.8, SFT 47.6 | n/s | n/s | [Summarized] |
| [GRAFT, 2609.37868](https://arxiv.org/abs/2609.37868) | Peer group replaces all-fail group; compatibility weight | Math | Three pairs ≤3B | +2.1 avg, +4.5 max vs GRPO; stored peers +1.78 | 5 eval | No compatibility weight −8.36 | [Full] |
| [F-TIS, 2605.22537](https://arxiv.org/abs/2605.22537) | Filtered TIS across heterogeneous models | Math | Qwen2.5 1.5B, 3B and others | Matches on-policy final; up to +12% OOD | n/s | Vanilla IS underperforms | [Summarized] |
| [S2L-PO, 2605.30789](https://arxiv.org/abs/2605.30789) | Frozen small model explores, annealed to self | Math | Qwen3, InternLM | AIME24 23.8 vs 15.0 at 8B | n/s | Capacity limit needs annealing | [Summarized] |
| [W2SPO, 2607.16205](https://arxiv.org/abs/2607.16205) | Weak auxiliary short branches | Math | 4B | 64.2 vs 62.3; 3.55× speedup | n/s | n/s | [Abstract] |
| [Weak-model guidance, 2608.27420](https://arxiv.org/abs/2608.27420) | Weak model for coverage | Math | n/s | Gain grows with k | n/s | n/s | [Abstract] |
| [RLAD, 2602.22495](https://arxiv.org/abs/2602.22495) | Ratio anchored to teacher-old mixture on student rollouts | Logic, math | n/s | Above GRPO, offline, KL distillation | n/s | n/s | [Abstract] |
| [MOER, 2610.30873](https://arxiv.org/abs/2610.30873) | Expert prefix with selective rollback | Math | n/s | Reported best | n/s | n/s | [Abstract] |
| [PopuLoRA, 2605.16727](https://arxiv.org/abs/2605.16727) | Population of LoRA teachers and students, PFSP, PBT | Code, math | 7B | Population mean above compute-matched single | n/s | Larger populations not always better | [Summarized] |
| [Fed-GRPO, 2610.11502](https://arxiv.org/abs/2610.11502), [FGRPO, 2606.03094](https://arxiv.org/abs/2606.03094), [FedGRPO, 2602.12014](https://arxiv.org/abs/2602.12014), [FedMOA, 2602.00453](https://arxiv.org/abs/2602.00453) | Federated GRPO aggregating gradients or rewards, not rollouts | Math, domains | n/s | Reported improvements | n/s | Reward-misaligned aggregation | [Abstract] |
| [ECHO-2, 2602.02192](https://arxiv.org/abs/2602.02192) | Wide-area distributed rollouts, bounded staleness | GRPO | 4B, 8B | Better cost with similar reward | n/s | Dissemination latency | [Abstract] |
| [Qwen3, 2505.09388](https://arxiv.org/abs/2505.09388), [MOPD, NeMo](https://docs.nvidia.com/nemo/rl/latest/about/algorithms/mopd.html) | Off- then on-policy distillation | Multi | Qwen3 | On-policy distill beats RL per GPU-hour on small models | n/s | n/s | [Summarized] |

**E. Critic-free reuse by imitation or weighting**

| Paper | Idea | Task | Model | Result (baseline) | Seeds | Reported pitfall | Read |
|---|---|---|---|---|---|---|---|
| [RFT vs GRPO, 2610.25812](https://arxiv.org/abs/2610.25812) | RFT on base-model samples vs GRPO, same data | Counting task | Qwen3-4B LoRA | GRPO +10.9 test (curated); +8.4, +9.2 matched budget | 3 (pre-registered) | Iterated RFT recovers only 3.2 of 10.9 | [Summarized] |
| [ROSS, 2609.35954](https://arxiv.org/abs/2609.35954) | Selective SFT from saved rollouts at final checkpoint | Math, code, IF, SWE | Qwen3.6-35B | MOPD avg 58.40→62.20; SWE-bench 64.20→68.40 | n/s | Mistakes must be masked out | [Summarized] |
| [ReST, 2308.08998](https://arxiv.org/abs/2308.08998) | Grow and Improve, filtered BC, BVMPO | Translation | n/s | 77.8 at 16M vs online 71.6 at 24M | n/s | Reward hacking in online RL | [Summarized] |
| [Llama 2, 2307.09288](https://arxiv.org/abs/2307.09288) | RFT, then PPO after V4 | Chat | Llama 2 | Breadth vs depth trade-off stated | n/a | n/s | [Summarized] |
| [BOND, 2407.14622](https://arxiv.org/abs/2407.14622) | Best-of-N distribution matching, moving anchor | Summarization | Gemma | n/s | n/s | n/s | [Abstract] |
| [TUP, 2608.19748](https://arxiv.org/abs/2608.19748) | Lower-tail truncation is optimal rank weighting | Offline alignment | n/s | Competitive | n/s | n/s | [Abstract] |
| [RAFT, 2504.11343](https://arxiv.org/abs/2504.11343) | Positive-only filter on current policy | Math | Qwen2.5-Math-7B, Llama-3.2-3B | 52.3 vs GRPO 56.3; RAFT++ 56.1 | n/s | Lower entropy | [Summarized] |
| [SPEAR, 2509.22601](https://arxiv.org/abs/2509.22601) | Group-based SIL, curriculum | ALFWorld, WebShop | Qwen2.5 | +16.1%, +20.7% vs GRPO | n/s | Plain SIL entropy near zero | [Summarized] |
| [GSIL, 2410.10093](https://arxiv.org/abs/2410.10093) | Density-ratio self-imitation on demos | HumanEval, GSM8K, MT-Bench | n/s | Reported above baselines | n/s | n/s | [Abstract] |
| [Per-step negatives, 2406.14532](https://arxiv.org/abs/2406.14532) | Pos and per-step neg data, shown equal to advantage-weighted RL | Math | n/s | Equal to 8× more synthetic data | n/s | Positive-only learns spurious features | [Abstract] |
| [TPO, 2604.06159](https://arxiv.org/abs/2604.06159) | Group target, cross-entropy fit | Bandits, LLM RLVR | n/s | Above PG, PPO, GRPO under sparse reward | n/s | n/s | [Summarized] |
| [Step RFT, 2605.10674](https://arxiv.org/abs/2605.10674) | Mask bad steps by critic LLM | SWE-bench | n/s | +3.7% vs RFT +2.4% | n/s | n/s | [Abstract] |
| [Inverse models, 2610.18878](https://arxiv.org/abs/2610.18878) | Self-distill from answer-only data | Countdown etc. | n/s | Best-of-n 0.969 vs voting 0.753 | n/s | GRPO keeps hard pass@1 edge | [Abstract] |
| [GLM-4.5, 2508.06471](https://arxiv.org/abs/2508.06471) | RL then self-distill, repeated | Agents | GLM | Production | n/a | n/s | [Summarized] |
| [Deep Cogito IDA](https://huggingface.co/deepcogito/cogito-v1-preview-qwen-14B) | Amplify plus distill, company method | Benchmarks | Cogito | Self-reported | n/a | Details undisclosed | [Snippet] |
| [wd1, 2507.08838](https://arxiv.org/abs/2507.08838), [Reg-GRPO, 2506.07464](https://arxiv.org/abs/2506.07464), [Mroueh, 2503.06639](https://arxiv.org/abs/2503.06639) | Weighted likelihood or regression forms of GRPO | Diffusion LLM, video, theory | n/s | wd1 above d1, Diffu-GRPO | n/s | Not autoregressive text math | [Abstract] |

**F. Experience as context, not weights**

| Paper | Idea | Task | Model | Result (baseline) | Seeds | Reported pitfall | Read |
|---|---|---|---|---|---|---|---|
| [ACE, 2510.04618](https://arxiv.org/abs/2510.04618) | Itemized playbook with delta updates | AppWorld, finance | Varied | +10.6% agents, +8.6% finance | n/s | Context collapse under rewriting | [Summarized] |
| [ReasoningBank, 2509.25140](https://arxiv.org/abs/2509.25140) | Memory items from success and failure | Web, SWE | Varied | Up to 34.2% relative, 16% fewer steps; 49.7→55.1 with k=5 | n/s | Raw trajectories worse | [Summarized] |
| [Hippo, 2610.24453](https://arxiv.org/abs/2610.24453) | Consolidation with conflict resolution | SWE-bench, WebArena | Varied | Gains and fewer retained items | n/s | Accumulation inverted-U, ends below no-memory | [Summarized] |
| [Anti-Persistence, 2610.27406](https://arxiv.org/abs/2610.27406) | Keep trajectories, rebuild abstractions | ALFWorld, WebShop, ScienceWorld | 3 backbones | 59.9 vs trajectory 53.5, abstraction 49.0, joint 49.3 | 3 | Error reproduction | [Summarized] |
| [SLEA-RL, 2603.18079](https://arxiv.org/abs/2603.18079) | Step-level retrieval during GRPO | ALFWorld, WebShop | n/s | Above GRPO, GiGPO | n/s | Needs quality admission | [Summarized] |
| [AlphaOPT, 2510.18428](https://arxiv.org/abs/2510.18428) | Solver-verified insight library | Optimization modeling | n/s | n/s | n/s | Retrieval misalignment | [Abstract] |
| [ZPPO, 2606.18216](https://arxiv.org/abs/2606.18216) | Student's wrong rollouts and teacher answers as prompts | Small models | n/s | n/s | n/s | Teacher in gradient causes drift | [Abstract] |
| [AMARIS, 2605.18592](https://arxiv.org/abs/2605.18592), [M2Note, 2607.00685](https://arxiv.org/abs/2607.00685), [Supersede, 2606.27472](https://arxiv.org/abs/2606.27472) | Memory for rubrics, mistakes, updates | Varied | n/s | n/s | n/s | n/s | [Snippet] |

**G. Off-policy evaluation.** See the correction section below. [OTROPE, 2609.36264](https://arxiv.org/abs/2609.36264), [PFN-OPE, 2610.10848](https://arxiv.org/abs/2610.10848), [ADWM, 2606.05558](https://arxiv.org/abs/2606.05558), [CJE, 2512.11150](https://arxiv.org/abs/2512.11150), [APRIL, 2511.17818](https://arxiv.org/abs/2511.17818), [OCEAN, 2410.23703](https://arxiv.org/abs/2410.23703).

### Inferences
- Seed reporting is weak. Multi-seed work includes Arnal (4 to 10), Re:Max (5), and the 3-seed group (OAPL math, EPIC, GGPO partly, Proximal KL, RFT vs GRPO, Anti-Persistence, Cool the Sampler). Many headline gains under 3 points rest on one seed or an unstated number.

### Gaps
- Benchmarks are not shared, so these rows cannot be averaged. Best-checkpoint selection is common and inflates values (μ-GRPO selects by best checkpoint, PNPO selects per benchmark).

## All LLM replay and buffer work: what does each variant actually show?

### Takeaway
Every variant has one positive study, and the controlled ablations agree on the shape: uniform or stale-heavy replay loses, fresh-anchored and recency or drift gating wins, and only verified, deduplicated successes survive at any age. No study trains on all past rollouts with a fair baseline.

### Cited Findings
**Uniform**
- A buffer of size 84 at (5,3) saves up to 40% compute on Qwen2.5-7B, 10 seeds, median and IQR, against no buffer. The authors also report the reuse risk: "as the same samples are reused, the training distribution ... becomes less diverse" — [2604.08706](https://arxiv.org/abs/2604.08706) [Full].
- Naive uniform and σ-priority pool baselines fall below fresh-anchored, and pool composition falls below GRPO at 4B, one seed — [2606.04560](https://arxiv.org/abs/2606.04560) [Summarized].

**Age-capped**
- Qwen3-1.7B, GRPO baseline 15.75 avg / 27.64 pass: cap 1 gives 16.49 / 29.59, cap 10 gives 16.58 / 32.35, cap 30 gives 16.01 / 27.34, cap 60 gives 15.28 / 26.66, one seed — [2606.04560](https://arxiv.org/abs/2606.04560) [Summarized].
- Random replay from a buffer of size 1×B is slightly worse than recency-based POPO, and from 10×B it collapses "due to a large off-policy gap". KL-ranked selection from a 5× buffer gives similar accuracy but costs 4.8 h vs 3.2 h, so recency is a cheap proxy for distance — [POPO-group, 2606.01281](https://arxiv.org/abs/2606.01281) [Full].
- ReFlow only makes samples from the last δ steps available, with a replay ratio that tracks rollout and training rates, 2.06× throughput — [2610.21640](https://arxiv.org/abs/2610.21640) [Summarized].
- Exponential decay: τ=500 best on Sokoban and τ=1500 fails completely there, while τ=1000 is best on FrozenLake and every τ beats baseline, one seed — [FreshPER, 2604.16918](https://arxiv.org/abs/2604.16918) [Summarized]. Standard PER without decay loses on most of eight tasks (NQ 0.336 vs 0.508).

**Prioritized**
- RePO: recency and reward-oriented strategies beat random and no-replay on Qwen2.5-Math-1.5B and Qwen3-1.7B — [2506.09340](https://arxiv.org/abs/2506.09340) [Summarized].
- Advantage magnitude with age cap 10 at r=0.5 gives +4.35 avg at 4B, one seed — [2606.04560](https://arxiv.org/abs/2606.04560) [Summarized].
- Priority by drift: Mean@32 0.3533 vs GRPO 0.3356 and recency-only 0.3117; on agentic search recency-only beats GRPO (0.3548 vs 0.3196) with a lead for drift of 0.0029 — [Headroom-Drift, 2609.03941](https://arxiv.org/abs/2609.03941) [Summarized].
- Low-reward hard-case groups: MUSE-Books Retain Quality 46.3 to 56.2 at 5 to 11% extra time, with little gain on TOFU — [ReRULE, 2606.15333](https://arxiv.org/abs/2606.15333) [Abstract].

**Success-only**
- Age-free verified pool from a prior 400-step run: AIME24 38.2 to 39.9, no variance reported; adding failures gave no measurable improvement — [RLEP, 2507.07451](https://arxiv.org/abs/2507.07451) [Summarized].
- One verified sample per discovered mode, trained uniformly with no added sampling budget: pass@8 +90% relative to Dr.GRPO with 1.9× effective verified modes on ModeBench, five seeds, three small models. At level 2, Graph goes from 1.04 to 1.55 effective modes under Dr.GRPO — [Re:Max, 2610.11064](https://arxiv.org/abs/2610.11064) [Summarized]. This task family is synthetic and built to reward multiple solutions.
- Reuse only when all fresh responses fail lowers no-correct prompts from about 0.3 to 0.2 and contributes to up to 4.2× fewer rollouts — [AR3PO, 2509.25808](https://arxiv.org/abs/2509.25808) [Summarized].
- Positive-bias δ∈{0, 0.2, 0.5} at N=4608, with AsymRE as the loss, improved on the plain buffer on Qwen3-0.6B, at least 4 seeds, figure only — [2604.08706](https://arxiv.org/abs/2604.08706) [Summarized].

**Group-level**
- POPO replaces all-same-reward groups by recent effective groups: on Qwen-3B Countdown, CD4 48.7 and CD34 72.1 at 205k rollouts and 3.2 h, against GRPO 39.0 and 64.3 at 205k, and DAPO 49.8 and 73.2 at 877k and 5.6 h — [2606.01281](https://arxiv.org/abs/2606.01281) [Full]. Seeds not stated in passages read.
- Replaying recent groups regardless of effectiveness causes "substantial performance degradation". GRPO-filter, which just drops ineffective groups, barely beats GRPO — same source.
- The objective matters too: with the replay fixed, using π_old in the off-policy objective collapses and π_β slows learning — same source.
- Computing advantages separately for fresh and replayed samples beats pooling them, by 7.7 and 16.4 points on Qwen3-1.7B across all math benchmarks — [RePO, 2506.09340](https://arxiv.org/abs/2506.09340) [Summarized]. RLEP does pool them — [2507.07451](https://arxiv.org/abs/2507.07451) — and GRAFT's pooled variant trails its full-group replacement — [2609.37868](https://arxiv.org/abs/2609.37868).

**Fresh-anchored**
- Fresh-anchored composition is "necessary at scale" per ablation at 1.7B and 4B — [2606.04560](https://arxiv.org/abs/2606.04560) [Summarized]. 16 fresh plus 2 replayed in RLEP — [2507.07451](https://arxiv.org/abs/2507.07451). 50% experience best in ExGRPO, 75% below baseline, 25% marginal — [2510.02245](https://arxiv.org/abs/2510.02245) [Summarized].

**Prefix replay (old prefix, new continuation)**
- SOUP confines off-policy influence to a historical prefix and generates continuations on-policy; all nonzero ratios beat on-policy on its benchmarks — [2601.21476](https://arxiv.org/abs/2601.21476) [Summarized]. VSR samples prefixes ∝ a value-variance proxy from a recency-windowed buffer, beating GRPO and GiGPO on most tasks with fewer tokens — [2610.15888](https://arxiv.org/abs/2610.15888) [Summarized].
- Kimi k1.5's partial rollouts store unfinished segments in the "replay buffer"; only the current iteration's segment is computed on-policy, and earlier segments "can be efficiently reused" — [2501.12599](https://arxiv.org/abs/2501.12599) [Full]. This is continuation, not repeat training.

**Replay with non-GRPO objectives**
- TBA: buffer sampled by recency and reward, an off-policy objective, ≥4× wall-clock gains — [2503.18929](https://arxiv.org/abs/2503.18929) [Summarized]. A third-party table lists 82 minutes at 54.6% vs VinePPO about 1,000 minutes at about 52% on GSM8K — [Snippet](https://www.emergentmind.com/topics/trajectory-balance-with-asynchrony-tba).
- ReVal: a value-based method with Bellman replay beats GRPO by 2.2 and 1.2 Avg points, and averages 4.3× speedup — [2603.23355](https://arxiv.org/abs/2603.23355) [Full].
- FTW: CEM filter on a buffer replaces groups and critic, matching GRPO and PPO on Sokoban and Search-R1 — [2610.03361](https://arxiv.org/abs/2610.03361) [Summarized].
- R2VPO-OFF on openPangu-1B: 28.17 vs GRPO 27.03 and R2VPO-ON 27.78 — [2601.03320](https://arxiv.org/abs/2601.03320) [Summarized].

**Reuse by repeat epochs**
- Four PPO epochs per batch: GRPO 47.05 and GSPO 47.24 (one epoch 48.25 and 49.42), while PNPO stays at 50.24. Matched at 2,400 updates, four-epoch PNPO gets 49.66 after 150 batches vs 49.56 after 600 one-epoch batches, one seed — [2608.01418](https://arxiv.org/abs/2608.01418) [Full].
- Magistral: performance "suddenly degrades" when there are more than 2 minibatches per batch at fixed batch size; final training kept batch = minibatch — [2506.10910](https://arxiv.org/abs/2506.10910) [Full]. Compare 16 updates per batch in [MiniMax-M1](https://arxiv.org/abs/2506.13585), which reports PPO clipping as the failure there and fixes it with CISPO [Full].

### Inferences
- The replay window looks tied to objective rather than being universal. GRPO's window is near 3 to 10 steps. The AsymRE and CISPO lines, which remove the PPO clip's anchor to the old policy, tolerate more. Treat this as a hypothesis, since these come from different setups.
- The strongest case for age-free reuse is deduplicated success (Re:Max) rather than accumulation (uniform buffers). The positive signal in Re:Max plausibly reflects what is rare, not what is old: replay restores coverage a policy has lost.
- Re:Max and RLEP are both "imitation of correct answers", which supports the earlier recommendation of routing old data to imitation terms.

### Gaps
- No study trains on every past rollout with a fair baseline. POPO-stale(10), cap 60, and τ=1500 are the nearest, and all degrade. Arnal's N=20736 numbers appear only in figures.
- No replay comparison for critic-based PPO exists. [COPC](https://arxiv.org/abs/2610.09597) and [BRACE](https://arxiv.org/abs/2609.09783) address critic staleness, not replay. FTW compares against PPO without replaying PPO.
- Lucky-hit rates inside a success buffer have not been measured directly.

## All stale-data and async work: what do frameworks and labs actually do about stale rollouts?

### Takeaway
No major lab report I read describes correcting long-stale data by principled IS. Labs either keep lag near one step, mask tokens by a ratio or KL threshold, or (Kimi) use a KL-to-sampler regression. Research shows sample-once staleness can be pushed to 128 to 1024 steps with a refreshed anchor, which is a different claim from replaying old data.

### Cited Findings
**Lab reports**

| Lab | Report | What it does about stale rollouts | Read |
|---|---|---|---|
| Moonshot | [Kimi k1.5, 2501.12599](https://arxiv.org/abs/2501.12599) | "Iterative synchronous" RL. Rollout workers are asynchronous within an iteration. OMD objective: squared (r − r̄ − τ log π_θ/π_θi), sampled from reference π_θi, called off-policy by construction, with optimizer reset each iteration and no value network. Partial-rollout segments are reused. No staleness bound stated. | [Full] |
| Moonshot | [Kimi K2, 2507.20534](https://arxiv.org/abs/2507.20534) | Same objective. Colocated synchronous RL. Adds a PTX loss on hand-curated high-quality data to prevent forgetting. | [Full] |
| Moonshot | [Kimi K2.5, 2602.02276](https://arxiv.org/abs/2602.02276) | Adds token-level gradient masking by log-ratio interval [α, β], sign-agnostic, called "essential" for long-horizon tool use. Partial rollout retained. | [Full] |
| MiniMax | [MiniMax-M1, 2506.13585](https://arxiv.org/abs/2506.13585) | CISPO: clips IS weights, preserves all tokens, no lower bound, no KL. Off-policy here means minibatches: 16 rounds per generation batch. Trust-region clipping blamed for removing "However, Recheck, Wait" tokens. No async or staleness bound in the sections read. Comparison is figure-only on one AIME curve. | [Full] |
| Zhipu | [GLM-5, 2602.15763](https://arxiv.org/abs/2602.15763) | slime; pushes weights every K updates with optimizer reset. Direct double-sided token mask [1−ε_l, 1+ε_h] against recorded rollout log-probs. Discards a sample if the oldest version it uses is older than τ. TITO gateway. | [Full] |
| Zhipu | [GLM-4.5, 2508.06471](https://arxiv.org/abs/2508.06471) | Sync for reasoning, async for agents; iterative self-distillation between RL phases. | [Summarized] |
| DeepSeek | [V3.2, 2512.02556](https://arxiv.org/abs/2512.02556) | Masks negative-advantage sequences with KL from π_old above δ, keeps positive ones. Empirically stabilizes "certain" settings. Routing replay, top-p consistency. | [Full] |
| DeepSeek | [R1, 2501.12948](https://arxiv.org/abs/2501.12948) | 16 minibatches, one inner epoch. | [Summarized] |
| Mistral | [Magistral, 2506.10910](https://arxiv.org/abs/2506.10910) | In-flight NCCL weight updates under 5 s, in-flight sequences kept. KV cache not recomputed. Blocking queue limits off-policy degree. Kept n_async/n_batch ≤ 2. | [Full] |
| Alibaba | [Qwen3, 2505.09388](https://arxiv.org/abs/2505.09388) | "Off-policy training to improve sample efficiency", large batches, entropy control. AIME'24 70.1 to 85.1 over 170 RL steps on 3,995 pairs. No bound stated. ScaleRL calls this PPO-off-policy-k. | [Full] |
| Alibaba | [Qwen stabilization, 2512.01374](https://arxiv.org/abs/2512.01374) | Token objective valid only for small mismatch and staleness. | [Summarized] |
| ByteDance | [Seed1.5-Thinking, 2504.13914](https://arxiv.org/abs/2504.13914) | Streaming rollout with ratio α on-policy and 1−α from versioned snapshots, continued asynchronously. | [Summarized] |
| Tencent | [Hunyuan-A13B, 2506.15211](https://arxiv.org/abs/2506.15211) | Nothing on staleness in text searched. [DRPO, 2606.09821](https://arxiv.org/abs/2606.09821) from Hunyuan's UniRL replaces masks with a smooth regularizer. | [Summarized] |
| OpenAI | [gpt-oss, 2508.10925](https://arxiv.org/abs/2508.10925) | "CoT RL techniques similar to o3", nothing on staleness. | [Summarized] |
| Prime Intellect | [INTELLECT-3, 2512.16144](https://arxiv.org/abs/2512.16144), [prime-rl docs](https://docs.primeintellect.ai/prime-rl/algorithms) | `max_staleness` 8; tokens past it masked, sample dropped only when none remain, rollouts never cancelled. IPO loss, eps 0.3; IcePop [0.2, 5] opt-in. Logs mismatch KL per log₂ staleness bin. | [Summarized] |
| Meta | [LlamaRL, 2505.24034](https://arxiv.org/abs/2505.24034) | Async with AIPO, 1 to n steps delay. | [Summarized] |
| Motif | [Motif 3, 2608.09119](https://arxiv.org/abs/2608.09119) | Trajectory age bound of 1 optimizer step, excess discarded; TIS [0.2, 5]; ICE-POP filter. | [Full] |
| Solar Open | [Solar Open 2, 2607.20062](https://arxiv.org/abs/2607.20062) | Per-token version tag. Trajectory admitted if fresh-token fraction ≥ρ; stale prefix tokens masked. | [Summarized] |

**Frameworks**

| Framework | Policy | Source |
|---|---|---|
| verl | Truncated IS plus rejection; token thresholds 1.5 to 5, sequence 2 to 10, default 2; warns at ESS<0.3 | [docs](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html) [Summarized] |
| AReaL | `max_head_offpolicyness` (0 means sync); decoupled loss cap 5; default η=8 math, 4 code | [docs](https://inclusionai.github.io/AReaL/algorithms/async.html) [Snippet]; [2505.24298](https://arxiv.org/abs/2505.24298) [Summarized] |
| OpenRLHF | `async_queue_size` default 1; partial rollout swaps weights mid-generation; `is_correction_enable` with `icepop`. No replay feature | [docs](https://openrlhf.readthedocs.io/en/latest/async_training.html) [Summarized] |
| NeMo-RL | `max_trajectory_age_steps` example 1 (v10 usable to v11); IS flag; older docs size buffer as prompts × age × 2 | [docs](https://docs.nvidia.com/nemo/rl/latest/guides/async-grpo.html) [Snippet] |
| SkyRL | `max_staleness_steps`; capacity formula; in-flight updates in v0.3 | [DeepWiki fork](https://deepwiki.com/fleet-ai/SkyRL-Fleet/2.5-fully-async-and-off-policy-training) [Snippet]; official docs not read |
| slime | PR #1781 proposes a threshold and `window_evict` vs `legacy_backpressure`, open at search time | [PR](https://github.lionck.workers.dev/THUDM/slime/pull/1781) [Snippet] |
| PipelineRL | `max_lag` per sample per HF survey; paper says clamped IW REINFORCE; conflict unresolved | [HF blog](https://huggingface.co/blog/async-rl-training-landscape) [Summarized]; [2509.19128](https://arxiv.org/abs/2509.19128) |
| Tinker | Cookbook losses include `importance_sampling`, `ppo`, `cispo`, `dro`; docs warn IS is unbounded. Earlier pass read `AsyncConfig.max_steps_off_policy`, `stable_reinforce` in repo; this pass's docs search did not confirm those names | [docs](https://tinker-docs.thinkingmachines.ai/losses) [Snippet]; [repo](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/rl/train.py) |
| Tunix | `off_policy_steps` default 0; queue prefilled by that +1; overlap only on separate meshes per a guide | [source](https://github.com/google/tunix/blob/main/tunix/rl/agentic/agentic_rl_learner.py) [Full]; [guide](https://agentpedia.codes/blog/google-tunix-agentic-rl-guide) [Snippet] |
| ROLL | Broad IS suite; `async_generation_ratio`, 0 sync; ratio 1 gave +25% throughput at 32 train, 8 infer | [2510.11345](https://arxiv.org/abs/2510.11345) [Summarized] |
| Systems papers | Laminar 5.48× ([2510.12633](https://arxiv.org/abs/2510.12633)); DORA multi-version streaming ([2604.26256](https://arxiv.org/abs/2604.26256)); StaleFlow ([2601.12784](https://arxiv.org/abs/2601.12784)); RollArt 1.35-2.05× ([2512.22560](https://arxiv.org/abs/2512.22560)); AsyncFlow 1.59× ([2507.01663](https://arxiv.org/abs/2507.01663)); CoPRIS 1.94× ([2511.05589](https://arxiv.org/abs/2511.05589)); Periodic Asynchrony 3× and on-policy ([2511.18871](https://arxiv.org/abs/2511.18871)); LoongSage sliding windows ([2610.16352](https://arxiv.org/abs/2610.16352)); AReaL-Hex ([2511.00796](https://arxiv.org/abs/2511.00796)); Relax ([2604.11554](https://arxiv.org/abs/2604.11554)) | [Abstract] or [Snippet] |

**How far single-use staleness goes** (the earlier notes' AReaL η sweep, M2PO s=256 table, and ScaleRL k=8 result still stand and are not repeated)
- Synchronization delay on Qwen3-1.7B, problem-weighted mean@32, 8,000 updates: GRPO N=8 42.64, N=16 42.39, N=32 42.28, N=64 42.15, N=128 39.02 (GRPO+TIS at N=128 40.69). AGRO 45.07, 45.17, 44.17, 41.92, 40.88. GGPO 46.58, 46.54, 46.32, 46.64, 46.39. Three seeds at N=8 and N=128, one seed otherwise — [GGPO, 2610.20814](https://arxiv.org/abs/2610.20814) [Full].
- But fixed-reference GGPO scored 32.96 against 46.58 with refresh — same source. The refresh is what makes this work.
- μ=1024 on five models with four large stages and each sample used once. Best-checkpoint Avg, GRPO μ=4 / GRPO μ=1024 / M2PO μ=1024 / μ-GRPO: Llama-3.2-3B 22.6/18.3/21.4/22.9; Qwen2.5-Math-7B 47.3/41.8/46.8/48.0; Qwen3-Base-1.7B 29.5/25.5/28.1/29.7; Qwen3-Base-8B 50.3/41.2/50.1/48.2; DeepSeek-7B 66.1/60.2/67.8/68.6. Ttotal on DeepSeek-7B 61.9 h vs 51.3 h — [2605.17570](https://arxiv.org/abs/2605.17570) [Full]. Diagnosis: instability sits in post-trigger suffix tokens of negative-advantage responses under poorly supported prefixes, not generic off-policyness — same source.
- OAPL: synchronizes every L=50 or 100 trainer steps on Qwen3-4B, and about 400 updates on 14B code, with a buffer that is cleared on each sync. It avoids GRPO's entropy collapse (three runs, figure only). DeepCoder match with about 200K samples vs about 650K (or about 580K counting 16K-length generations as half), training on prompts with at least one correct response. Authors could not reproduce DeepCoder's 60.6% — [2602.19362](https://arxiv.org/abs/2602.19362) [Full].
- OAPL is less stable than a Lambert-target variant at L∈{32, 128, 256}, with entropy collapse at small β — [2605.28150](https://arxiv.org/abs/2605.28150) [Summarized].
- VESPO on Qwen3-30B-A3B at N=gbs/mbs: GRPO 49.8, 54.9, 47.7, 49.2, 44.7 and VESPO 66.4, 66.9, 63.9, 61.4, 58.5 for N=4, 8, 16, 32, 64 — [2602.10693](https://arxiv.org/abs/2602.10693) [Full].
- GAC at s=16, Qwen3-1.7B: sync 38.7, GRPO 33.1, M2PO 32.7 — [2603.01501](https://arxiv.org/abs/2603.01501) [Summarized]. This conflicts with M2PO's staleness-matching claim at s=256 — [2510.01161](https://arxiv.org/abs/2510.01161) — though setups differ.

**Sharper limits**
- Importance-corrected GRPO refreshed every 192 steps on Qwen2.5-Math-1.5B, token TIS cap 2: all three seeds reach about 0.81, then fall within ten steps at step 185 to 190, ending 0.61, 0.59, 0.47 — [Cool the Sampler, 2609.36953](https://arxiv.org/abs/2609.36953) [Summarized].
- Cooling the sampler to T=0.8 moves the cliff (7B: about 120 to about 180 steps), matching 0.857 at interval 96. Lowering LR instead ends 3 to 7 points lower. Cooling delays but does not prevent failure at 3× the safe interval, and without correction it collapses — same source.
- On 1B and 3B policies, Song et al. find M_collapse·S·η̃ invariant at 320 across S=8, 16, 32 (η̃=η/1e-7; for example S=8 collapses at 4 syncs for η=1e-6), so collapse step depends only on η — [2607.01083](https://arxiv.org/abs/2607.01083) [Summarized]. HTML extraction dropped the mantissa of the constant; a third-party digest gives 6.4e-5 for its Table 1, and Table 2 implies 3.2e-5 (my arithmetic). Verify before quoting.
- Two Clocks: under √B LR scaling, samples to failure are fixed while samples for progress grow with batch, on Qwen2.5-Math-1.5B across a 16× batch range — [2610.18853](https://arxiv.org/abs/2610.18853) [Abstract].
- K=12 sweeps on Qwen2-1.5B and Llama 3.1 8B: every clip and mask method eventually collapsed, sequence TIS lasted longest; K=4 recovers most async speedup at short sequences. An independent blog, not peer reviewed — [Huang](https://personal-website-6r8.pages.dev/blog/is-frontier-asynchronous-rl-solved) [Summarized].
- Fixed offline pool, each minibatch consumed once, Qwen3-1.7B MATH-500, three seeds. Base 32.96. Updates 80/160/240/320/400: GRPO 37.63, 38.36, 38.93, 39.79, 39.64. GRPO+TIS 54.58, 57.93, 58.28, 54.51, 42.71. AGRO 54.58, 53.72, 57.91, 53.03, 46.43. GGPO 54.83, 59.31, 59.79, 55.83, 48.31 — [GGPO](https://arxiv.org/abs/2610.20814) [Full]. These peak and then fall, even offline.

### Inferences
- Age and reuse need separate curves. Age with single use can reach N=128 or μ=1024 with a suitable objective and with refreshes. Reuse via replay peaks near 10 under clipped GRPO. Nothing shows long age with heavy reuse, which is what "learn from all experience" requires. Those are different experiments, and the earlier report's Inference is confirmed and sharpened.
- A consistent thread across labs is that they favor conservative lag (1 to 8), plus masks. Published 128-plus claims come from research papers, mostly on math, and I found no model report claiming such lag in production.
- Kimi and MiniMax stand at opposite poles. Kimi embraces a KL-regularized off-policy objective with a mandated optimizer reset. MiniMax drops the trust region and keeps all tokens. GLM-5 and DeepSeek V3.2 go a third way, masking. Whether K2.5's added mask means pure PMD was insufficient on long-horizon tools is my reading of "essential", not a stated conclusion.
- The refreshed reference is likely doing much of the work in "staleness-tolerant" objectives. GGPO's ablation is the clearest evidence, and OAPL clears its buffer on sync.

### Gaps
- Kimi k1.5 reports no lag measurement, MiniMax-M1 reports no async, gpt-oss says nothing. Absence is not evidence these labs have no internal policy.
- Official SkyRL and slime docs were not read, and slime's PR status is unknown.
- Hunyuan's and Seed's newest reports were not found by the queries used. I could not verify a "Seed2" report. No multi-model curve of degradation vs staleness exists with one recipe.

## Off-policy correction: importance sampling, V-trace, DICE, DR, OPE, trust regions

### Takeaway
V-trace has now been run and it did not stand out: 45.35 vs DAPO 46.35 and COPC 50.29 on math. Exact prefix correction exists and helps only when strongly tempered. Mixed IS is the frontier for hybrid data, while the PMD and KL-to-sampler family avoids IS altogether. I found no DICE, no Retrace, and no proper TRPO, V-MPO, or MDPO training run on an LLM.

### Cited Findings
**V-trace, Retrace, and critics**
- V-trace with ρ̄=c̄=ρ̄_PG=1 on Qwen3-4B-Instruct tool math, avg@32 across five benchmarks: PPO 43.63, V-trace 45.35, DAPO 46.35, SAO 47.85, AReaL 48.26, COPC without return correction 48.11, COPC 50.29. On Llama-3.2-3B search: PPO 37.40, V-trace 37.80, COPC without correction 40.80, COPC 44.57 — [COPC, 2610.09597](https://arxiv.org/abs/2610.09597) [Full].
- COPC uses two-sided clipped-ratio weighting of TD residuals, a V-trace-style advantage correction, plus token masking. Its advantage-staleness argument says actor-only correction is insufficient. Stable across s=8 to 64 on AIME 2025, with about 1.7× speedup vs sync PPO. Its bias decomposition shows nonseparable multiplicative coupling of the two channels — same source.
- BRACE: V-trace-style correction "does not carry over to long-horizon agentic tasks", since a short horizon leaves the target free of reward while a long one makes ratio products drift exponentially. It uses a bounded prefix and an anchored MC tail, +2.4% mean@1 on BrowseComp-Plus, stable 50 updates off-policy — [2609.09783](https://arxiv.org/abs/2609.09783) [Summarized].
- Retrace: an API query returned only name collisions, and it appears only in related-work sections ([2610.18738](https://arxiv.org/abs/2610.18738), [2610.29999](https://arxiv.org/abs/2610.29999), [2610.09597](https://arxiv.org/abs/2610.09597)).

**Per-token vs prefix vs sequence**
- Under history-injective dynamics, which autoregressive generation satisfies, the dropped visitation ratio equals the prefix product pointwise. Tempered α∈[0.05, 0.25] and clipped variants beat PPO on Qwen2.5-0.5B, and full correction fails: α=0.10 +6.7 pp over PPO in 16 of 16 paired seeds on a prefix-dependent reward, α=1 +0.1 pp (6 of 10) and −4.4 pp (0 of 10) on a falsifier. "A correction held throughout ... is null to harmful" — [2609.39634](https://arxiv.org/abs/2609.39634) [Summarized].
- Cumulative prefix ratio has provably lower variance than full-sequence ratio and is unbiased for the token gradient, CTPO — [2605.07331](https://arxiv.org/abs/2605.07331) [Summarized]. MinPRO replaces it with current ratio times minimum prefix ratio — [2601.22718](https://arxiv.org/abs/2601.22718) [Summarized].
- Geometric mean: GSPO token-free normalization is "biased as an IS correction" per CTPO; PNPO uses prefix geometric means; TAPO geometric mean plus length-aware clip — [2608.01418](https://arxiv.org/abs/2608.01418), [2610.13020](https://arxiv.org/abs/2610.13020).
- Exact-KL prefix trust region: EPIC 39.34 vs GRPO 28.65, DAPO 35.45, CTPO 33.98, three runs, Qwen3-30B-A3B-Base — [2610.29999](https://arxiv.org/abs/2610.29999) [Full].
- Segment level: HISPO +3.75 Acc@8 over GRPO on AIME25 at Qwen3-1.7B — [2609.15471](https://arxiv.org/abs/2609.15471) [Abstract].

**Truncation and clipping: mixed evidence**
- GRPO+TIS at N=128 improves from 39.02 to 40.69 — [GGPO](https://arxiv.org/abs/2610.20814) [Full]. TIS removes a harness-driven drop — [2610.02911](https://arxiv.org/abs/2610.02911) [Summarized].
- DPPO reports TIS consistently degrades stability (PG-TIS and MiniRL-TIS collapse prematurely), because truncating low-probability high-ratio tokens down-weights signal — [2602.04879](https://arxiv.org/abs/2602.04879) [Full]. Same reason MiniMax gave against PPO clipping — [2506.13585](https://arxiv.org/abs/2506.13585) [Full].
- CISPO matches DAPO at 50% of steps; DPPO and Proximal KL show CISPO collapses elsewhere — [2506.13585](https://arxiv.org/abs/2506.13585), [2610.18738](https://arxiv.org/abs/2610.18738) [Summarized]. DISPO's four-way clip 61.04 vs 55.42 vs 50.21 — [2602.00983](https://arxiv.org/abs/2602.00983) [Abstract].
- Trust-region anchor: enforcing against recomputed π instead of behavior μ collapses, shown by flipping a stable DPPO-KL to decoupled form — [2602.04879](https://arxiv.org/abs/2602.04879) [Full]. Missing training-side old logits entangle mismatch and staleness — [2605.12070](https://arxiv.org/abs/2605.12070) [Abstract].

**ESS gating**
- verl warns at ESS below 0.3 — [docs](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html). On Qwen3-1.7B IS fails at the step ESS of the lag ratio falls below one half (step 11, three steps before the Gaussian prediction), and DLC resynchronizes there — [2610.40945](https://arxiv.org/abs/2610.40945) [Summarized].
- VCPO scales LR by ESS; P3O-LLM sets clip and KL by batch ESS; TETPO bisects a tempering exponent to target ESS with bounds independent of drift — [2602.17616](https://arxiv.org/abs/2602.17616), [2605.12380](https://arxiv.org/abs/2605.12380), [2610.14440](https://arxiv.org/abs/2610.14440).
- High ESS is not sufficient: IPS and SNIPS fail on chatbot arena data even after stabilization boosts ESS from under 1% to over 80%; the problem is coverage. SNIPS gets 38% pairwise accuracy — [CJE, 2512.11150](https://arxiv.org/abs/2512.11150) [Summarized].

**DICE, DR, and OPE**
- DICE: API query returned zero. Web search gave only name collisions ([2510.09211](https://arxiv.org/abs/2510.09211), DiCE) and distribution-matching relatives. DISA estimates a partition function offline by IS, closest in spirit — [2605.17295](https://arxiv.org/abs/2605.17295) [Abstract].
- Doubly robust and OPE exist only for evaluation. CJE: DR 94.1% vs direct 94.4% in calibrated pairwise ranking — [2512.11150](https://arxiv.org/abs/2512.11150) [Summarized]. OTROPE: likelihood-free DR-style correction in semantic space via optimal transport — [2609.36264](https://arxiv.org/abs/2609.36264) [Abstract]. PFN-OPE: amortized OPE across policy and reward shifts — [2610.10848](https://arxiv.org/abs/2610.10848) [Abstract]. ADWM: diffusion world model for multi-turn agents without weights — [2606.05558](https://arxiv.org/abs/2606.05558) [Summarized]. APRIL and OCEAN — [2511.17818](https://arxiv.org/abs/2511.17818), [2410.23703](https://arxiv.org/abs/2410.23703) [Abstract].

**Trust regions, mirror descent**
- TRPO, MPO, V-MPO, MDPO were not found run as named on LLMs. Nearest: ReST's BVMPO — [2308.08998](https://arxiv.org/abs/2308.08998); TPO's taxonomy places MPO, V-MPO, AWR with its own target-fitting without running them on LLMs — [2604.06159](https://arxiv.org/abs/2604.06159) [Summarized]. RGPO's TRPO comparison is on MuJoCo only — [2604.14895](https://arxiv.org/abs/2604.14895) [Summarized].
- PMD family: Kimi; PMD-mean shown to be mirror descent with an adaptive mixed KL-χ² regularizer — [2602.05933](https://arxiv.org/abs/2602.05933) [Summarized]; Bellman PO — [2609.15987](https://arxiv.org/abs/2609.15987) [Abstract]; KLPO anchoring KL at sampler, with Table 1 mapping SPPO, GPO, REBEL, BPO, AWR, and RPG into the same family — [2610.08963](https://arxiv.org/abs/2610.08963) [Summarized]; GBMPO, Bregman, 86.7% on GSM8K vs Dr. GRPO 81.2% — [2602.04380](https://arxiv.org/abs/2602.04380) [Snippet]. Mirror descent can be exponentially more sensitive to initialization than GD — [2606.11431](https://arxiv.org/abs/2606.11431) [Abstract].
- Proximal KL: under coverage and local expressiveness, full future KL credit makes the proximal optimizer the unique stationary policy, including under a mixture of older policies, with no full-response weight and no critic — [2610.18738](https://arxiv.org/abs/2610.18738) [Summarized].

### Inferences
- V-trace's unremarkable result fits classic theory: a clip at ρ̄=1 anchors to behavior and matters most with bootstrapped critics. Since your shipped PPO config uses γ=λ=1 (see earlier report), V-trace would mainly change the actor ratio. Lowering λ makes correcting the critic relevant, and COPC is the place to start. This is reasoning, not evidence on Tunix.
- Interior-α results plus GSPO's collapses suggest a shared principle: correct a little. Full product correction, heavy-tailed, loses to tempered forms on nearly every experiment, while no prefix correction gives bias that grows with reuse.
- IS-free regressions (OAPL, GGPO, AGRO, K1.5) do not eliminate off-policy issues. They exchange ratio variance for coverage assumptions and need refreshes.
- DICE has an obvious structural problem here: the marginal ratio in a prefix tree equals the path product, so stationary-ratio methods offer no variance relief ([2609.39634](https://arxiv.org/abs/2609.39634) proves the premise). That is a likely reason nobody has built it, though I found no paper saying so.

### Gaps
- No direct evaluation of per-token vs sequence vs prefix on one benchmark with several seeds; COPC's seed count not stated in the passages read.
- V-trace appears only as a baseline with fixed thresholds, not tuned, and not on Countdown.
- The earlier note's question on measuring ESS against rollout age remains open. GGPO logs normalized ESS by N in a figure not read numerically.

## Population and multi-policy data: is there a mixture-IS with known propensities?

### Takeaway
Yes for pieces, no for the whole. RL-PLUS uses a true mixture-IS denominator but with an estimated external policy; GRAFT and others use proxies. I found no LLM paper running a balance-heuristic mixture over multiple behavior policies with all propensities known, even though every buffer already stores birth-time log-probs that would permit it.

### Cited Findings
- RL-PLUS defines per-token r = 2π_θ / (π_ω + π_old), the deterministic mixture of old policy and external policy, for static external data. It proves variance stays low if one policy in the pool approximates the target, and it replaces unknown π_ω by a Bayes estimator mixing π_old and a uniform policy. Qwen2.5-Math-7B Avg 53.4 vs GRPO 45.5, DAPO 46.8, LUFFY 50.1; removing MIS gives 45.5 — [2508.00222](https://arxiv.org/abs/2508.00222) [Full].
- GRAFT replaces all-fail groups by peer groups, with source-computed advantages, token clipping, compatibility weighting, peer-last minibatches. +2.1 average, +4.5 max vs GRPO at the same per-model budget across three pairs and five math sets; exceeds GRPO n=32 by 1.18 at 0.45× cost. Stored peer trajectories retain +1.78 of +2.11. Heterogeneous models solve what others fail: SmolLM3-3B solves 47.9% of Qwen3-1.7B's all-fail prompts, reverse 18.7%. Removing compatibility weighting costs up to 8.36. LUFFY-style, pooled, and success-only variants trail. "The compatibility score is a proxy, not a density ratio" and it covers two-model pairs, ≤3B, math only — [2609.37868](https://arxiv.org/abs/2609.37868) [Full].
- F-TIS: heterogeneous models share rollouts in collaborative GRPO; negative samples above a KL threshold are used for group advantage but filtered from updates. Identical final convergence with on-policy training, up to +12% OOD; vanilla IS with filter underperforms TIS — [2605.22537](https://arxiv.org/abs/2605.22537) [Summarized].
- S2L-PO: fixed small model explores with annealing back to self, AIME24 15.0 to 23.8 at 1.7B→8B, using the standard ratio against the rollout policy — [2605.30789](https://arxiv.org/abs/2605.30789) [Summarized].
- LUFFY mixes teacher traces when rollouts fail: 49.6 vs on-policy 44.8, using "amplified" IS on low-probability actions — [2504.14945](https://arxiv.org/abs/2504.14945) [Summarized].
- RLAD anchors a ratio to a teacher-old-policy mixture; W2SPO uses a 4B-scale weak branch; prefix mixing in SOUP, Prefix-RFT, MOER — [2602.22495](https://arxiv.org/abs/2602.22495), [2607.16205](https://arxiv.org/abs/2607.16205), [2601.21476](https://arxiv.org/abs/2601.21476), [2610.30873](https://arxiv.org/abs/2610.30873) [Abstract].
- Population-based training: PopuLoRA, LoRA teacher and student adapters with PFSP and weight-space evolution at 7B; population mean beats compute-matched single agent on 10 benchmarks; a Hacker News comment says 1T-1S beats some larger populations, not verified — [2605.16727](https://arxiv.org/abs/2605.16727) [Summarized]. Evolution strategies ([2608.12679](https://arxiv.org/abs/2608.12679)) and multi-branch ([2608.07581](https://arxiv.org/abs/2608.07581)) only by title [Snippet].
- Federated: Fed-GRPO, FGRPO, FedGRPO, FedMOA share gradients or reward signals instead of rollouts, chiefly for privacy — [2610.11502](https://arxiv.org/abs/2610.11502), [2606.03094](https://arxiv.org/abs/2606.03094), [2602.12014](https://arxiv.org/abs/2602.12014), [2602.00453](https://arxiv.org/abs/2602.00453) [Abstract]. INTELLECT-2 and ECHO-2 use distributed inference with bounded lag — [2505.07291](https://arxiv.org/abs/2505.07291), [2602.02192](https://arxiv.org/abs/2602.02192).
- Classic balance heuristic: retrospective PG uses a power-mean corrected multiple-importance-weight estimator, with rate Õ(ε⁻¹) — [2506.06178](https://arxiv.org/abs/2506.06178) [Summarized]. EPO and SAPG aggregate follower data by IS, MuJoCo-type — [2503.19037](https://arxiv.org/abs/2503.19037) [Snippet]. A draft blog proposes balance-heuristic MIS for sliding-window LLM trajectories, no results — [tongyx361](https://tongyx361.github.io/blogs/posts/is-slapt/index.html) [Snippet; direct fetch returned only a redirect].

### Inferences
- Mixture IS looks cheap to try. A buffer with stored per-token log-probs from M past policies can compute Σ_i n_i π_i(a|s) only if those policies are queried at the token, which is impossible without their weights. The cheap form uses each sample's own recorded behavior probability plus the current one, a two-point RL-PLUS-style denominator. This is the implementation constraint that probably explains why no one does full balance heuristic, though no paper states it.
- Cross-model reuse may be a stronger near-term win than cross-time reuse. Peer models are not "stale", they are different, and complementarity supplies signal where GRPO's own group has none. GRAFT's stored-trajectory result shows this is effectively a precollected success pool, which is cheap to test on Countdown with another small model.

### Gaps
- No LLM study with M>2 behavior policies, all propensities known, balance heuristic or deterministic mixture, and a comparison with plain per-sample ratios.
- No results for crowdsourced rollouts as such. Multi-actor LLM RL exists only as multi-agent or distributed inference.
- RL-PLUS's Theorem 3.1 addresses a pool, but the method's own denominators are not all known. I did not check how close the Bayes estimator's mixture term is in practice.

## Rollout reuse without a critic: AWR, RWR, MARWIL, SIL, distillation, RFT, IDA, ReST

### Takeaway
No direct AWR, RWR, or MARWIL evaluation exists on verifiable-reward text LLM RL that I could find. AWR has been run in MuJoCo only, inside a paper with LLM results, and it failed under multi-epoch updates. The one controlled head-to-head I found favors GRPO over RFT, by about 8 to 11 points on one synthetic task, with only about 30% of the gap attributable to resampling from the current policy.

### Cited Findings
**AWR, RWR, MARWIL**
- AWR with β=1 and 10 epochs in MuJoCo: mean KL 1.98 on HalfCheetah and 18.85 on Ant per update (RGPO 0.019 to 0.021), spike rate 73 to 100%, "fails catastrophically", attributed to lack of IS anchoring. Single-epoch AWR is left for future work. RGPO's LLM experiment did not include AWR — [2604.14895](https://arxiv.org/abs/2604.14895) [Summarized].
- Per-step negatives in math SFT are equivalent to advantage-weighted RL, reaching gains like 8× more positive data — [2406.14532](https://arxiv.org/abs/2406.14532) [Abstract]. This is the nearest published LLM evidence, and it is synthetic-data SFT rather than a replay study.
- AWR and RPG share the Gibbs target with KLPO, fit by weighted ML — [2610.08963](https://arxiv.org/abs/2610.08963) [Summarized]. TPO notes AWR's gradient does not self-extinguish at the target — [2604.06159](https://arxiv.org/abs/2604.06159) [Summarized].
- wd1 uses weighted likelihood on diffusion LLMs, and Reg-GRPO uses regression for video — [2507.08838](https://arxiv.org/abs/2507.08838), [2506.07464](https://arxiv.org/abs/2506.07464) [Abstract]. Binary rewards reduce GRPO to likelihood-based form — [Mroueh, 2503.06639](https://arxiv.org/abs/2503.06639) [Snippet].
- DAR uses a reward-minus-MC-baseline advantage, QRPO uses precomputed quantile rewards — [2504.14177](https://arxiv.org/abs/2504.14177), [2507.08068](https://arxiv.org/abs/2507.08068) [Snippet].
- OAPL's closed form is π* ∝ π_vllm exp(r/β), so its target is AWR's, while its fit is a squared log-ratio regression — [2602.19362](https://arxiv.org/abs/2602.19362) [Full]. Its target can over-amplify; a shifted target stays tempered — [2605.28150](https://arxiv.org/abs/2605.28150) [Summarized].

**Self-imitation**
- SIL added as a complementary loss drives entropy monotonically to near zero and stalls on AIME 2025; SPEAR's curriculum and baseline gets +16.1% ALFWorld, +20.7% WebShop, and destabilized AIME24 at 32B — [2509.22601](https://arxiv.org/abs/2509.22601) [Summarized]. GSIL handles offline demos by density ratios — [2410.10093](https://arxiv.org/abs/2410.10093) [Abstract].

**RFT, filtering, distillation**
- GRPO vs tuned RFT, both from Qwen3-4B-Base with LoRA on a procedural counting task, 19,200 completions per arm on easy and mixed sets, three seeds, pre-registered, RFT sweep 27 runs: GRPO +10.9 on curated, and post hoc +8.4 and +9.2. Curating prompts gives −2.7 for RFT; mixed difficulty +3.7. Iterated RFT from the current policy recovers 3.2 of 10.9, about 30% — [2610.25812](https://arxiv.org/abs/2610.25812) [Summarized]. The authors limit this to one task family and model.
- Contrast: RAFT's positive-only 52.3 vs GRPO 56.3 at 7B, with RAFT++ 56.1 — [2504.11343](https://arxiv.org/abs/2504.11343) [Summarized].
- ReST amortizes generation over four Improve steps: 77.8 at 16M samples vs online 71.6 at 24M; gains flatten above the 90th percentile — [2308.08998](https://arxiv.org/abs/2308.08998) [Summarized].
- ROSS relearns from saved rollouts at the final checkpoint with imitation loss on selected model-generated tokens only, and history as context: Math 75.19 to 76.98, Code 42.09 to 44.21, MOPD six-benchmark 58.40 to 62.20 on Qwen3.6-35B-A3B, SWE-bench 64.20 to 68.40 — [2609.35954](https://arxiv.org/abs/2609.35954) [Summarized].
- Llama 2: sample K outputs from the initial policy, keep the best, fine-tune, using RFT only to RLHF V4, then alternating with PPO; "breadth" vs "depth" — [2307.09288](https://arxiv.org/abs/2307.09288) [Summarized]. BOND iterates best-of-N with a moving anchor — [2407.14622](https://arxiv.org/abs/2407.14622) [Abstract]. Lower-tail truncation is shown optimal among monotone rank-reweightings under assumptions — [TUP, 2608.19748](https://arxiv.org/abs/2608.19748) [Abstract].
- TOPR: fully offline positive and negative REINFORCE with tapered weights. Anna Karenina sampling (keep first positive of 64, fill with random negatives) gets 79.6% vs 75.4% pass@1 on GSM8K; on MATH early iterations less so. Baseline sets effective positive share, from 1% to 100% tested. Positive-only slower — [2503.14286](https://arxiv.org/abs/2503.14286) [Summarized]. A student project reports fast Countdown convergence — [CS224R](https://cs224r.stanford.edu/projects/pdfs/CS224R_final_default_project_mpu217.pdf) [Snippet].

**IDA primary source**
- Iterated Amplification primary paper verified: Christiano, Shlegeris, Amodei, "Supervising strong learners by amplifying weak experts", [1810.08575](https://arxiv.org/abs/1810.08575) [Summarized]. It targets algorithmic environments with decomposition by a human, no external reward. Blog form on [Alignment Forum](https://www.alignmentforum.org/posts/HqLxuZ4LhaFhmAHWk/iterated-amplification-welcome-to-the-neighborhood) [Snippet].
- Deep Cogito's IDA is company-defined: amplification by subroutines with more compute, distillation into parameters, not bounded by overseer. Performance is self-reported, and outside commenters note missing details — [VentureBeat](https://venturebeat.com/ai/new-open-source-ai-company-deep-cogito-releases-first-models-and-theyre-already-topping-the-charts), [mirror of company post](https://deep-cogito-website.vercel.app/research/cogito-v1-preview) [Snippet]. No technical paper found.
- GLM-4.5 runs iterative self-distillation between RL phases — [2508.06471](https://arxiv.org/abs/2508.06471) [Summarized]. Temporal self-distillation: near-future teacher 63.23 vs far-future 61.92 after further RL — [NPO, 2604.20733](https://arxiv.org/abs/2604.20733) [Abstract].

**Conservative-improvement theory**
- Success conditioning exactly solves a trust-region problem with a χ² radius set by the data. Exactly applied it cannot degrade performance, and when it fails it does so "by hardly changing the policy". Return thresholding can amplify improvement but risks misalignment with the true objective — [2601.18175](https://arxiv.org/abs/2601.18175) [Abstract]. Eysenbach et al. warn outcome-conditioned imitation need not improve the policy — [2206.03378](https://arxiv.org/abs/2206.03378) [Abstract].

### Inferences
- Exact success conditioning's guarantee plus the RFT-vs-GRPO gap suggests imitation is safe but weak. The likely price is losing negative signal. TOPR, RAFT, and the per-step-negative result all point to negatives being worth keeping when they are fresh, while μ-GRPO, DeepSeek V3.2, and F-TIS all drop negatives when they are stale. A sensible rule: use old positives and fresh negatives. No study tests this exactly.
- Direct AWR on Countdown would be new work, and an easy addition: exp(A/β) with group-relative A and no ratio, at one epoch, since RGPO's failure was under multi-epoch updates in MuJoCo. Its KL should be monitored.

### Gaps
- MARWIL and RWR: no LLM evaluation found.
- No comparison of AWR vs GRPO vs OAPL on a shared LLM benchmark. The counting-task RFT study is the only pre-registered controlled comparison I found.
- Whether Cogito's method uses rollouts or teacher reasoning is undisclosed.

## Experience as non-rollout data: how much reuse do memory, playbooks, and prompts achieve?

### Takeaway
Context reuse can use experience of any age without off-policy concerns, reported gains are about 8 to 34% relative, and it has its own finite window: accumulating memory has an inverted-U shape. No paper reports reuse as a fraction of experience.

### Cited Findings
- ACE: playbook of itemized entries, +10.6% on agents, +8.6% on finance, with no labels needed. Monolithic rewriting collapses contexts into shorter summaries with sharp drops — [2510.04618](https://arxiv.org/abs/2510.04618) [Summarized].
- ReasoningBank: distills memory from self-judged success and failure, up to 34.2% relative improvement and 16.0% fewer steps. With MaTTS, parallel scaling 49.7 at k=1 to 55.1 at k=5, against no-memory 39.0 to 42.2 and vanilla TTS 52.4 at k=5 — [2509.25140](https://arxiv.org/abs/2509.25140) [Summarized].
- Hippo: an accumulation baseline adding success and failure experience improves at first, then falls below no-memory as memory grows, and a single reflection can extract a flawed lesson repeated by retrieval. Consolidation retains far fewer items with gains on SWE-bench Verified, WebArena, Mind2Web — [2610.24453](https://arxiv.org/abs/2610.24453) [Summarized].
- Anti-Persistence: held-out success at K=10, three seeds, nine settings: 59.9% vs trajectory memory 53.5%, abstraction 49.0%, joint 49.3%. "Error reproduction" cycles errors through abstraction and execution, so more memory can make agents worse — [2610.27406](https://arxiv.org/abs/2610.27406) [Summarized].
- SLEA-RL retrieves experience per step in training and inference, evolving a library by semantic analysis rather than gradients, with score-based admission — [2603.18079](https://arxiv.org/abs/2603.18079) [Summarized].
- Survey cautions: systems rely on LLM self-assessment; agents follow successful trajectories too closely; separate fixed reuse, feedback-driven improvement, and improving the learning mechanism — [2605.06716](https://arxiv.org/abs/2605.06716) [Snippet].
- Prompts as replay: Prompt Replay stays on-policy, about 30% more training steps but no asymptotic gain, and in two runs baseline ended 2 points higher; savings vanish when rollouts stop being the bottleneck — [2603.21177](https://arxiv.org/abs/2603.21177) [Summarized]. LZE retains 40% of data per step at equal accuracy, 36% fewer FLOPs — [2605.17003](https://arxiv.org/abs/2605.17003) [Abstract]. NGU keeps sampling until a correct one exists — [2609.13443](https://arxiv.org/abs/2609.13443) [Abstract].
- Failures as prompts: ZPPO uses the student's wrong rollouts and teacher answers as in-prompt candidates, avoiding off-policy gradients — [2606.18216](https://arxiv.org/abs/2606.18216) [Abstract]. OC-GRPO corrects guided rollouts back to the unguided prompt — [2607.19313](https://arxiv.org/abs/2607.19313) [Summarized].

### Inferences
- The inverted U in memory and the replay age curve look analogous, though the mechanisms differ. Stale gradient weight vs noise accumulation in retrieved context. In both, curation beats accumulation. I would not claim a common theory.
- For "learn from everything", context is the least constrained channel: no ratio, no KL. But its gains are on agent benchmarks, generally with unknown seed counts, and may not apply to short tasks like Countdown.

### Gaps
- No paper measures what fraction of past trajectories contributes to later success, nor compares memory vs policy-gradient reuse on the same data budget.
- Memory work is typically single-pass on benchmark streams, with weights frozen. Combined weight-plus-memory reuse studies other than SLEA-RL are rare.

## Theory of finite-window reuse: what bounds exist?

### Takeaway
There are now several bounds, and they agree on structure. Per-step bias grows as staleness times learning rate, reuse carries a variance benefit that is capped by correlation, and policy divergence penalizes reuse. They give scaling laws but few measured constants, so they do not yet predict a window for a given run.

### Cited Findings
**LLM-specific**
- Arnal et al.: non-convex bound with variance term V = σ̄²(N/R)(1/B + 1/N + ρ/R). Optimal staleness x* = argmin σ̄²(x)(1/μ + ρ + 1/x)² and replay ratio r* = μ/(ρ + 1/x*), with x*→0 at small μ or fast-growing σ — [2604.08706](https://arxiv.org/abs/2604.08706) [Full]. Constants not validated empirically.
- Song et al.: stale rollouts induce O(Sη) per-step surrogate-gradient bias; the stability rule is η ≪ min{R_batch/(S G_upd), R_crit/(T G_upd)}. So when horizon is binding, max stable LR looks independent of S, while when the local condition binds, η_max ∝ 1/S. Empirical invariance across S=8, 16, 32 and η from 1e-7 to 1e-6, 1B and 3B policies — [2607.01083](https://arxiv.org/abs/2607.01083) [Summarized].
- GMC-GRPO: convergence bound for trajectory-level IW estimators in which delay enters only through clipping or rescaling bias once the second moment is controlled. Delay term falls as G^(-2/5) with step tuning, penalty improves O(ε⁻⁴) to O(ε⁻²) vs TIC-GRPO; rescaling bias vanishes as G→∞ while clip bias can persist — [2610.01896](https://arxiv.org/abs/2610.01896) [Summarized].
- Anatomy: consistency under off-policy PG requires trajectory IW or KL regularization with a baseline equal to the optimal soft value, instantiated by group mean. Equivalent to trajectory Bellman residual minimization, finite-sample regret under all-policy coverage. A constant baseline shift implements pessimism, regret under single-policy coverage — [2610.25725](https://arxiv.org/abs/2610.25725) [Abstract]. The authors say they do not know how to remove one closure assumption — same source [Summarized].
- GGPO: on policy, loss is the KL-regularized optimality gap; learner's reward ≥ behavior's best-of-K minus finite-data terms, with a bound under reference refresh — [2610.20814](https://arxiv.org/abs/2610.20814) [Abstract].
- History-injective identity — [2609.39634](https://arxiv.org/abs/2609.39634). Trust-region bounds of O(T²), tighter O(T^{3/2}) and O(T) — [TRM, 2512.23075](https://arxiv.org/abs/2512.23075) [Abstract]; [DPPO, 2602.04879](https://arxiv.org/abs/2602.04879) [Summarized].
- Two Clocks: critical batch beyond which sample efficiency degrades; failure clock fixed in samples — [2610.18853](https://arxiv.org/abs/2610.18853) [Abstract]. Sign law: a constant advantage shift under sampler truncation changes entropy at first order, with a sign fixed by truncation; correcting it raised held-out accuracy by 8.2 to 8.8 points on a 9B model — [2610.34044](https://arxiv.org/abs/2610.34044) [Abstract]. Entropy-Clip rule — [2510.18927](https://arxiv.org/abs/2510.18927) [Abstract].

**Classic foundations**
- GePPO: lower bound in terms of the last M policies, with penalty controlled by TV distance from each. Connects it to clipping, restricts to uniform weights in analysis, and shows reuse requires smaller per-update TV changes (the paper's Lemma 4), with total TV change over training up by a factor 2B/(B+1) at M=B because updates can be more frequent — [2111.00072](https://arxiv.org/abs/2111.00072) [Summarized]. Extended in Generalized Policy Improvement — [2206.13714](https://arxiv.org/abs/2206.13714) [Abstract].
- Retrospective PG gives Õ(ε⁻¹) for reusing all past trajectories with power-mean MIW, but experiments restrict to a window ω because computation grows and "older parameterizations tend to diverge ... causing ... lower IWs" — [2506.06178](https://arxiv.org/abs/2506.06178) [Summarized]. This is the closest formal support for the "all experience" view, and its authors abandon it in practice.
- Replay convergence: buffer size, correlation, and mixing jointly determine rate; larger buffers reduce variance but increase bias from staleness — [2110.08902](https://arxiv.org/abs/2110.08902) [Abstract].
- Off-PAC: first off-policy actor-critic, online and linear, [1205.4839](https://arxiv.org/abs/1205.4839) [Snippet]; fixed in later work because earlier OPG could converge to the wrong solution, emphatic weightings — [1811.09013](https://arxiv.org/abs/1811.09013) [Abstract]. ACER: truncation with bias correction plus trust region — [1611.01224](https://arxiv.org/abs/1611.01224) [Snippet]. Retrace: c_s = λ min(1, π/μ) — [1606.02647](https://arxiv.org/abs/1606.02647) [Snippet]. V-trace in replay — [1802.01561](https://arxiv.org/abs/1802.01561) [Snippet].
- P3O interleaves on- and off-policy updates, and sets IS clip and KL coefficient from normalized ESS — [1905.01756](https://arxiv.org/abs/1905.01756) [Summarized], now applied to large LLMs — [2605.12380](https://arxiv.org/abs/2605.12380) [Abstract]. PPG separates phases and gives the value function higher reuse, so policy reuse stays limited — [2009.04416](https://arxiv.org/abs/2009.04416) [Abstract].

### Inferences
- Combined form of the theory, as a working model: per-step bias ∝ Sη; bias from correlated reuse ∝ ρ/R; variance ∝ σ²(age)/effective data; penalty ∝ TV(π, π_i) over the window; and an absolute budget Tη set by a trust radius. Reuse helps only while the variance reduction outweighs those. This is my synthesis, not a stated theorem.
- A smaller LR should widen the version window but costs progress, as seen at both [Cool the Sampler](https://arxiv.org/abs/2609.36953) and the student GSM8K study. Report windows in Sη or measured KL units.
- Generalized Policy Improvement theory (GePPO) predicts the shape well but was built for short horizons and continuous-control. The LLM case differs in having deterministic transitions and exact prefix identities.

### Gaps
- No theorem gives a window for repeated-use replay with GRPO's clip. No one has measured σ(age) or ρ across models.
- Whether relabeling changes any of these bounds remains unexplored.

## Every pitfall reported, with numbers, and every stated open problem

### Takeaway
The main failure modes recur across independent papers: entropy collapse, negative-tail instability, lucky-hit contamination, and harness errors. Harness errors in particular may undermine some rankings above.

### Cited Findings
**Contamination by lucky hits**
- Flawed positives reach up to 50% in some models — [FAPO, 2510.22543](https://arxiv.org/abs/2510.22543) [Summarized], with an earlier study citing reasoning errors 3.5 to 51.8% despite correct answers — [via S-GRPO](https://arxiv.org/abs/2508.05928) [Snippet]. They help early and limit later — FAPO.
- Advantage is largest for the rarest correct rollout, so one lucky hit in 8 gets the highest weight. On k=4 multiple choice, random hits occur 25% of the time — [2609.04063](https://arxiv.org/abs/2609.04063) [Summarized].
- Replay "contaminates training, leading to systematic reasoning errors"; ExGRPO's example is invalid code blocks for math, traced to high-entropy buffer trajectories — [2510.02245](https://arxiv.org/abs/2510.02245) [Summarized].
- Memory analogue: flawed lessons persist through retrieval — [2610.24453](https://arxiv.org/abs/2610.24453), [2610.27406](https://arxiv.org/abs/2610.27406) [Summarized].

**Entropy collapse**
- Plain SIL near zero — [2509.22601](https://arxiv.org/abs/2509.22601). OAPL at weak β rapid collapse — [2605.28150](https://arxiv.org/abs/2605.28150). GRPO's collapses while OAPL's does not — [2602.19362](https://arxiv.org/abs/2602.19362) [Full]. Clip blocks entropy-raising updates — [2510.18927](https://arxiv.org/abs/2510.18927). Excess ρ traps the policy — [2510.02245](https://arxiv.org/abs/2510.02245). RLVR concentrates modes: 14 of 15 comparisons fewer, 8 draws gave 1.16 colorings, 95.1% of correct pairs repeat — [2610.11064](https://arxiv.org/abs/2610.11064) [Summarized]. DISPO's clipped weights: weights above 1 raise entropy for correct responses and below 1 lower it — [2602.00983](https://arxiv.org/abs/2602.00983). Direct replay concentrates policy — [DyJR](https://arxiv.org/abs/2603.16157) [Abstract].

**Positive-buffer skew and negatives**
- ρ=75% below on-policy — [2510.02245](https://arxiv.org/abs/2510.02245). Negative-advantage samples dominate gradient and can explode — [2510.18927](https://arxiv.org/abs/2510.18927). Negative suffix under off-support prefix drives collapse — [2605.17570](https://arxiv.org/abs/2605.17570) [Full]. DeepSeek V3.2 masks negatives only — [2512.02556](https://arxiv.org/abs/2512.02556) [Full]. F-TIS filters them — [2605.22537](https://arxiv.org/abs/2605.22537). AsymRE's shift is pessimism — [2610.25725](https://arxiv.org/abs/2610.25725). In negative-shift regime targets become more aggressive — [2605.28150](https://arxiv.org/abs/2605.28150). TOPR's baseline sets effective balance — [2503.14286](https://arxiv.org/abs/2503.14286). Adding failed trajectories gave no gain — [2507.07451](https://arxiv.org/abs/2507.07451).

**Numerical and harness pitfalls**
- A PPO-clip arm with ratio computed against the learner's own recomputed probabilities had clip fraction 0 on every update, peaked at 73-74%, then fell below 30% on GSM8K in all three seeds, mimicking method failure. A replay queue reused its first batch for 33 updates. A data seed did not reach the TIS arm. Fixing these flipped the ranking on verl — [PTH, 2610.02911](https://arxiv.org/abs/2610.02911) [Summarized].
- Decoupled trust region collapses — [2602.04879](https://arxiv.org/abs/2602.04879) [Full]. Post-exponential clamp overflow gives NaNs; clamp the log-ratio before exponentiating — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Henry%20Bosch%20Shurui%20Liu%20submission_416282587/cs224r_proposal__1_.pdf) [Summarized]. Numerical discrepancy is a nearly fixed bias; policy lag feeds back — [2610.40945](https://arxiv.org/abs/2610.40945) [Summarized]. Exact product underflow median 1.9e-12, 16.6% zero — [LfH, 2607.09042](https://arxiv.org/abs/2607.09042) [Summarized]. Consecutive gradient cosines remain high under staleness — [GAC](https://arxiv.org/abs/2603.01501) [Summarized]. Top-p and quantized sampling violate IS — [2512.02556](https://arxiv.org/abs/2512.02556), [2610.34044](https://arxiv.org/abs/2610.34044). Router drift in MoE — [Pr2, 2606.00395](https://arxiv.org/abs/2606.00395) [Abstract]. Evaluation seed count matters: 2% GRPO-variant variance — [2603.21177](https://arxiv.org/abs/2603.21177).

**Stated open problems**
- Larger-model and τ-autotuning for freshness — [FreshPER](https://arxiv.org/abs/2604.16918). Objective portability of drift gating — [Headroom-Drift](https://arxiv.org/abs/2609.03941). Whether rollout-level priority generalizes; priority signal design — [2606.04560](https://arxiv.org/abs/2606.04560). Exchange among more than two peers and non-verifiable domains — [GRAFT](https://arxiv.org/abs/2609.37868). VCPO on MoE, FP8, long horizon — [VCPO](https://arxiv.org/abs/2602.17616). Off-policy value functions and leveraging human data — [OAPL](https://arxiv.org/abs/2602.19362). Single-epoch AWR — [RGPO](https://arxiv.org/abs/2604.14895). Removing a closure assumption in regret bound — [Anatomy](https://arxiv.org/abs/2610.25725). Stable sequence IS at low batch, detecting collapse from gradient statistics — [Huang](https://personal-website-6r8.pages.dev/blog/is-frontier-asynchronous-rl-solved). Bucketing for non-binary rewards — [ExGRPO](https://arxiv.org/abs/2510.02245). Choosing the staleness bound is "a difficult tuning problem" — [Laminar](https://arxiv.org/abs/2510.12633).

### Inferences
- PTH's checks should be run before trusting any cross-paper ranking above, and before your own comparisons. My guess is some published "stale-tolerant" gains depend on harness details like these, but this is unmeasured.
- A short safety list for your runs, drawn from the above: log clip fraction, ESS, entropy, and mismatch KL by age; assert ratio denominators are the rollout's own log-probs; hold data seeds fixed across arms; run at least 3 seeds. This is drawn from cited results, not validated on Tunix.
- For Countdown, the only direct numbers I saw here are [POPO-group](https://arxiv.org/abs/2606.01281) at Qwen-3B, [VCPO](https://arxiv.org/abs/2602.17616), [TBRM-RLOO](https://arxiv.org/abs/2610.21060), and the best-of-n verifier in [2610.18878](https://arxiv.org/abs/2610.18878). POPO at 205k rollouts close to DAPO at 877k is the most relevant replay data point, with unknown seeds.

### Gaps
- No systematic reanalysis exists of published off-policy results under PTH's checks.
- Pitfall rates (lucky hits per buffer age, or contamination vs replay ratio) have not been measured at all.
