# Relabel goals now, bootstrap values later

Goal-conditioned RL for LLMs currently works as goal relabeling on policy or supervised losses, while goal-conditioned value learning remains a side module, and that split answers most of your questions. arXiv 2505.18098 (PNLC) trains a small offline IQL critic on embeddings and leaves GPT-4's weights frozen, so the methods that actually train LLM weights are a separate 2025 to 2026 relabeling line (HiR, LfH, HSL, AgentHER, GCSL-bey), and the only Countdown paper in it is single-author and reports no seeds. Reuse pays, with up to 40% compute savings in the best multi-seed study, but "learn from everything" fails in controlled sweeps, where replay value falls below no replay as data ages. Goal relabeling adds labels per rollout and does not extend a rollout's usable age, and in policy-gradient form it adds a second off-policy gap. IQL-style and Bellman methods have been tried up to 7B to 8B, and search-target value training has reached 70B; what stays absent is bootstrapped token-level Q-learning at tens of billions of parameters. The best-supported reason is structural: deterministic, resettable generation with a terminal verifier makes Monte Carlo sufficient, and non-merging prefixes remove what TD is good at. TMD has no online evaluation at all, QRL's online evidence is three 50-step Fetch tasks, and neither has been applied to language. The team's main inference is that the optimal distance both target is nearly uninformative on token prefixes, so quasimetric structure only has content on abstract states such as Countdown's remaining-number multiset.

**How to read the evidence.** Unmarked numbers come from full-text reads, some direct and some through a summarizing fetch tool, so check them against the PDFs before quoting. "(abstract)" and "(snippet)" mark thinner reads. Scores are the proposing authors' own, mostly from preprints with few seeds and almost no independent replication. Headers beginning "Inference" contain the researchers' reasoning and toy simulations, which involve no LLM and which no source has tested. Repo statements come from reading this repository's `tools/` and `configs/` directly.

| Premise | What the evidence says |
|---|---|
| 2505.18098 is goal-conditioned post-training | It trains a critic used at inference; GPT-4's weights never change, and no prompt is rewritten |
| TMD is an online method | Every evaluation found is offline; the title itself says "Offline", and online use is unevidenced |
| QRL is established online | Fetch only, 50-step episodes, its own authors, plus one small later appendix |
| LLM RL is mostly on-policy | Each rollout is usually trained on once, but production async systems already tolerate about 8 versions of staleness, and a GRPO replay literature exists |
| Agents should learn from all past experience | Replay at the longest age cap tested fell below no replay; old data seems to survive only as demonstrations or prompts |
| Goal conditioning maximizes data use | It raises labels per rollout; nothing reviewed shows it lengthens the staleness window |
| Offline RL algorithms have not been scaled to LLMs | Partly wrong: bootstrapped or residual objectives reach 7B to 8B and search-target training 70B. QAM's contribution does not apply to tokens |

## PNLC trains a critic, and relabeling papers train the weights

### Sourced findings: 2505.18098 leaves the LLM frozen

PNLC (Hong, Dragan, Levine; NeurIPS 2025) was read in full, and it fits a goal-conditioned IQL critic offline. States and goals are LLM summaries embedded with "GPT-3", the Q-function is a two-hidden-layer MLP (64×64 or 128×128), and goals are random future states from the same trajectory. That is HER's "future" sampling applied to a critic, although the researchers did not see the word "relabeling" in the paper. At decision time an LLM proposes two positive and two negative hypothetical goals, the critic scores them, and **GPT-4 revises its thought once** ([PNLC](https://arxiv.org/abs/2505.18098)).

PNLC reports WebShop 78.2, Avalon 47%, Persuasion $0.87, against ReAct on GPT-4 at 55.1, 21% and $0.54, and online ArCHer on GPT-2 at 62.3, 19% and $0.36. Removing goals drops it to 55.4, 25% and $0.53. These are means over 100 test runs with no confidence intervals, and the authors list model heterogeneity as a limitation of the comparison ([PNLC](https://arxiv.org/abs/2505.18098)). The paper reports no critic calibration metric. The citation search is incomplete: Semantic Scholar rate-limited every attempt, OpenAlex's count of one is certainly an undercount, and Google Scholar was not tried. No paper extending PNLC's critic was found.

### Sourced findings: the weight-training line relabels goals

| Paper | Relabel rule | Loss | Task, model | Reported result | Read |
|---|---|---|---|---|---|
| [TBRM-RLOO-Hindsight, 2610.21060](https://arxiv.org/abs/2610.21060) | Failed rollout's actual value becomes target | Trajectory Bellman residual, no IS | **Countdown** 3to4, Qwen2.5-0.5B | P@1 0.64, P@16 0.74 at 200 steps; without hindsight 0.46, 0.84 at 150 steps | Method direct, table summarized |
| [LfH, 2607.09042](https://arxiv.org/abs/2607.09042) | VLM names what one failed anchor did; all K rollouts rescored | GRPO + λ·hindsight GRPO on groups with mean reward below 0.8 | Robot VLAs | About 5× sample efficiency; real robot 56% vs 22% at 160 rollouts | Ratio direct, rest summarized |
| [HSL, 2607.04235](https://proceedings.iclr.cc/paper_files/paper/2026/file/efcf4c92de26fdd19b64ce553636d422-Paper-Conference.pdf) | LLM lists all achieved goals; each pairs with prefix to first achievement | SFT or DPO, masking, reweighting | ALFWorld, PlanCraft, WebShop; Llama-3.2-1B | ALFWorld unseen 78.36 → 97.76; WebShop DPO 69.54 → 70.52 | Limits direct, rest summarized |
| [GCSL-bey, 2605.16345](https://arxiv.org/abs/2605.16345) | Sample is a positive for each threshold it exceeds | Offline supervised | Toxicity, code, recommendation; Qwen3-4B | Code pass rate SFT 0.723 → 0.777 | Summarized |
| [AgentHER, 2603.21357](https://arxiv.org/abs/2603.21357) | LLM writes a prompt the trajectory satisfies; judge gates it | SFT, DPO | WebArena, ToolBench | About +7 to +12 points over success-only SFT | Summarized |
| [HiR, 2512.23457](https://arxiv.org/abs/2512.23457) | Drop unmet constraints | REINFORCE++ with PPO clipping | Instruction following; Llama-3.2-3B | MulDimIF 35.8 → 84.9; IFEval 71.2 → 83.6 | Objective direct, rest summarized |
| [SAC-GLAM, 2410.12481](https://arxiv.org/abs/2410.12481) | HER "future" on language goals | Discrete SAC, MLP critic on decoder | Playground-Text; Flan-T5-base | More sample efficient than PPO; no exact success numbers | Summarized |

**The goal-reaching test separates these methods more than goal encoding does.** Almost all encode the goal as prompt text and the state as prompt plus prefix. They differ in whether reaching the goal is checked by a deterministic evaluator, a proof checker, a rule verifier, or an LLM judge. Judge reliability dominates the stated limits of AgentHER, HSL and LfH, and those authors name relabeler quality as an open problem ([HSL](https://arxiv.org/abs/2607.04235), [AgentHER](https://arxiv.org/abs/2603.21357), [LfH](https://arxiv.org/abs/2607.09042)). Relabeling has the most support where outcomes are checkable or goal spaces diverse. HSL's gains are smallest on short-horizon, narrow-goal WebShop, and AgentHER's are +11.2 points on incomplete trajectories but +2.1 on tool errors.

**Goal selection has clear evidence in the same direction.** HSL's variant relabeling only failed trajectories' final goals was consistently worse than relabeling all achieved goals on ALFWorld, and Aygün et al. and HIR also favor many intermediate goals ([HSL](https://arxiv.org/abs/2607.04235), [Aygün](https://arxiv.org/abs/2112.10664), [HIR](https://arxiv.org/abs/2302.05206)). LfH's 0.8 gate beat 0.1, 0.5, relabeling everything, and a random 70%. Permuting hindsight instructions across groups took one LfH task from 94% to 0%, because group members need a shared goal for comparable advantages ([LfH](https://arxiv.org/abs/2607.09042)).

**Direct evidence on bias is thin and mostly anecdotal.** 2610.21060 reports late mode collapse that its author attributes to overfitting relabeled goals, HSL's relabeled mix is skewed with "examine" under 5%, SAC-GLAM's buffers become positive-dominated, and GCSL-bey's gains reverse when inference goals lie too far beyond training ([2610.21060](https://arxiv.org/abs/2610.21060), [HSL](https://arxiv.org/abs/2607.04235), [SAC-GLAM](https://arxiv.org/abs/2410.12481), [GCSL-bey](https://arxiv.org/abs/2605.16345)). On math, the published approach runs the other way: [OC-GRPO](https://arxiv.org/abs/2607.19313) guides the prompt beforehand and corrects back to the original goal, calling itself HER's mirror image, with average P@1 of 31.7 against GRPO's 27.8 on Qwen2.5-7B. No paper relabeling natural-language math problems with wrong answers was found.

Two adjacent literatures can mislead a search. Most 2026 "hindsight" titles keep the goal fixed and use hindsight for credit or distillation, such as [HP-RLVR](https://arxiv.org/abs/2610.20497) (abstract) and [GraphHCA](https://arxiv.org/abs/2609.35084) (abstract). Named provers do not relabel in what was read: DeepSeek-Prover-V1.5's only non-reference "hindsight" mention describes other work, and Seed-Prover 1.5 reports none ([DeepSeek-Prover](https://arxiv.org/abs/2408.08152), [Seed-Prover 1.5](https://arxiv.org/abs/2512.17260)). Real hindsight in proving appears in a Hilbert system with a small policy, which is neither an LLM nor Lean ([Ota et al.](https://arxiv.org/abs/2606.28747)).

Goal-conditioned values on LLMs remain rare. [Nath et al.](https://arxiv.org/abs/2407.13887) train a reward model contrastively, with future-token positives and Q-values as cosine similarities, gaining up to 0.09 AUROC, and leave policy RL to future work. [NLAC](https://arxiv.org/html/2512.04601) trains a text-valued critic off-policy, scoring 0.58 on τ-bench retail against PPO's 0.52 and GRPO's 0.49, but it does not win on single-step MATH (PPO 73.4, NLAC 72.7), and a scalar Monte Carlo critic explains more variance than its own (0.41 vs 0.33). **No paper was found using a learned Q(s,a,g) as the advantage for LLM GRPO or PPO, and none applying a contrastive RL objective to LLM policy training**, on a small number of queries.

### Inference: what this means for your rig

PNLC's lead over RL fine-tuning is mostly GPT-4 against GPT-2. The informative result is the ablation: removing goals returned PNLC to ReAct level, which supports goals as a medium for a critic to inform an LLM and says nothing on whether goal-conditioned policies train better. PNLC also trains on real future-state summaries but queries on generated hypothetical goals, and its binary r(s,g) on continuous embeddings is underspecified. It transfers to Tunix as a critic design at most.

The notes recommend a shared-anchor design as a first experiment, and **`tools/hindsight.py` already implements it**: each group gets `HER_GOALS` copies of the same G completions rescored against a reached value, with no extra rollouts, restricted to in-range targets. Its token weight, min(π_train(y_t | g′, y_<t) / π_vLLM(y_t | g, y_<t), `TIS_CAP`), has LfH's local form. Three gaps remain. `HER_MAX_ACC` defaults to 1.0, so LfH's gating is off unless set. `hindsight.jsonl` logs only the mean capped weight, so the ratio distribution and cap-hit fraction are invisible. And `tools/tunix_run.py` raises an error unless `TUNIX_ALGO=grpo`, so hindsight is GRPO-only: your PPO runs cannot use it today.

The LLM-specific risk is that the prompt is both observation and goal. Changing the target changes the input to every token's conditional, unlike concatenating a goal vector in classic HER, and reasoning often names the target. LfH's median local ratio of 0.94 comes from robot actions that share skills across instructions and may not transfer. A per-token ratio also leaves the prefix's sampling distribution uncorrected, so the hindsight estimator should not be assumed unbiased. With no ratio or clip, relabeled GRPO is advantage-weighted goal-conditioned imitation, which should be judged under the warning that outcome-conditioned imitation need not improve the policy ([Eysenbach et al.](https://arxiv.org/abs/2206.03378), abstract).

Relabeling looks safest where a reached outcome defines a valid new instance: arithmetic targets, program outputs, proved formulas, dropped constraints. It is weakest where the outcome defines no problem, as with a wrong math answer. Countdown's exact verifier removes judge noise, but success on a relabeled goal is guaranteed by construction for the source rollout, so the signal must come from comparison within the group. Your code's note that relabeling wrong final answers teaches giving up early, and its `HER_SOURCE=attempts` alternative, address the same issue from another direction.

## Reuse pays inside a finite window, and relabeling does not widen it

### Sourced findings: the value of replay decays with age

The strongest study (4 to 10 seeds) finds strictly on-policy sampling suboptimal when generation is costly, with **up to 40% compute savings** on Qwen2.5-7B and MATH ([Arnal et al.](https://arxiv.org/abs/2604.08706)). M2PO roughly matches on-policy GRPO at 256 steps of staleness, 51.3% vs 50.7% on Qwen3-Base-4B, while plain GRPO falls to 40.1% ([M2PO](https://arxiv.org/abs/2510.01161)). ReST reached 77.8 with 16M samples against online RL's 71.6 with 24M ([ReST](https://arxiv.org/abs/2308.08998)).

The controlled sweeps set the limit. At Qwen3-1.7B, on one seed, against a GRPO baseline of 15.75 avg and 27.64 pass, an age cap of 10 gives 16.58 and 32.35, a cap of 30 gives 16.01 and 27.34, and **a cap of 60 gives 15.28 and 26.66, below no replay** ([2606.04560](https://arxiv.org/abs/2606.04560)). Recency-only replay scored below GRPO on math ([Headroom-Drift](https://arxiv.org/abs/2609.03941)), prioritized replay without age decay lost on most of eight tasks ([FreshPER](https://arxiv.org/abs/2604.16918)), and a 75% experience ratio fell below baseline ([ExGRPO](https://arxiv.org/abs/2510.02245)). A 400,000+ GPU-hour study found the off-policy algorithm mainly changes compute efficiency, not asymptotic performance ([ScaleRL](https://arxiv.org/abs/2510.13786), abstract), while Arnal et al. report buffers sometimes raising peak accuracy. **No study trains on all past rollouts across a full run with fair baselines.**

Default pipelines train on each rollout once: DeepSeek-R1 uses one inner epoch over 16 mini-batches ([R1](https://arxiv.org/abs/2501.12948)), and Tunix defaults `num_iterations` to 1 ([Tunix](https://github.com/google/tunix/blob/main/tunix/rl/algorithm_config.py)). Your GRPO and PPO configs match that. Plain clipped GRPO tolerates about 2 to 8 versions, with collapse reported around 8 to 12 on medium settings. INTELLECT-3 discards past 8 ([INTELLECT-3](https://arxiv.org/abs/2512.16144)), ScaleRL's sweep found k = 8 optimal for PipelineRL, and GSPO and GRPO collapsed at lag 8 on Qwen3-30B-A3B ([SAT](https://arxiv.org/abs/2607.18722)). On Countdown specifically, VCPO reports 41.9% at k = 10 in 89.6 GPU-hours against sync 38.4% in 143.2 ([VCPO](https://arxiv.org/abs/2602.17616)).

Importance weighting does not rescue long sequences. On robot rollouts, exact hindsight products had **median 1.9e-12 with 16.6% underflowing to zero**, while the local one-step ratio had median 0.94, and unclipped full hindsight policy gradient underperformed GRPO ([LfH](https://arxiv.org/abs/2607.09042)). Token objectives are first-order approximations valid only when mismatch and staleness are small ([Qwen](https://arxiv.org/abs/2512.01374)). Falling ESS precedes KL spikes and collapse ([VCPO](https://arxiv.org/abs/2602.17616)), and M2PO masks the largest log-ratio contributions until the batch second moment is under 0.04. verl warns at ESS below 0.3 ([verl](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html)). Several reuse results work without IS at all, such as AsymRE and FreshPER's default.

Economics favor reuse where generation dominates: the cost ratio μ is about 4 to 10, and cost per update falls to 0.43 of baseline at a (5,3) split on 7B, though small GPU counts prefer ratios nearer 1 ([Arnal et al.](https://arxiv.org/abs/2604.08706)). The case disappears when generation stops being the bottleneck, as Prompt Replay found ([2603.21177](https://arxiv.org/abs/2603.21177)). Critic-free reuse has hazards: plain self-imitation pushed entropy near zero on AIME ([SPEAR](https://arxiv.org/abs/2509.22601)), lucky hits contaminate buffers ([ExGRPO](https://arxiv.org/abs/2510.02245)), and adding failed trajectories gave no measurable gain in RLEP ([RLEP](https://arxiv.org/abs/2507.07451)). Basic RAFT scored 52.3 against GRPO's 56.3, though its RAFT++ variant reached 56.1 ([RAFT](https://arxiv.org/abs/2504.11343)).

On theory, the exact hindsight gradient is a product of goal ratios, assumes r(s,g) is known for all pairs, and was unstable in preliminary experiments; the weighted form is consistent but biased ([Rauber et al.](https://arxiv.org/abs/1711.06006)). HER is biased under stochastic transitions, and its bias does not vanish with data, but it matches correction in deterministic settings ([USHER](https://arxiv.org/abs/2207.01115); [2106.08863](https://arxiv.org/abs/2106.08863), snippet). That snippet attributes the same bias to hindsight policy gradients, which sits in unresolved tension with Rauber's unbiasedness theorem. No paper tests hindsight relabeling with GRPO or PPO on math or Countdown. No LLM replay study compares critic-based PPO, and [2606.04560](https://arxiv.org/abs/2606.04560) names that out of scope.

### Inference: a better form of the intuition

Reuse is valuable, its value decays with policy divergence, and the best window is finite and depends on the generation-to-training cost ratio. Two camps measure different things: M2PO's 256-step result is staleness with each sample used once, while replay studies reuse samples repeatedly. Version counts are also a weak unit. Very small learning rates make versions nearly identical, so tolerance should be reported in divergence terms. A back-of-envelope from Arnal et al., assuming the headline uses the (5,3) configuration, puts a replay-heavy update at about 70% of a fresh one's value (0.43 / 0.60).

Relabeling and staleness compound. Hindsight at fixed θ is off-policy in the goal argument, stale data is off-policy in θ, and in policy-gradient form the ratios multiply. A prefix-tree argument adds a further limit: each prefix has one path, so its state-visitation ratio equals the product of per-token ratios, and marginalized IS offers no relief. Token-level clipping therefore trains on prefixes the current policy may no longer visit, which stays tolerable only while the policy has moved little. Short-output tasks like Countdown should tolerate more staleness than 32K-token math, consistent with VCPO's result but not isolated by it. Countdown does meet some favorable conditions for relabeling, with a cheap verifiable r(s,g) and deterministic token transitions, though not every target is reachable from every prefix, so the deterministic-HER unbiasedness condition holds only in part.

**One correction to the notes:** they warn that Tunix PPO with GAE at λ below 1 bootstraps and so faces the deadly triad under replay. Your shipped `configs/tunix/ppo.yaml` sets γ = λ = 1, so it is Monte Carlo minus a value baseline, and that exposure begins only if you lower λ. The gap in evidence for PPO replay still stands.

"Maximum usage" then means routing data by age rather than treating all data alike:

| Data age | Best-supported use | Basis |
|---|---|---|
| Fresh | On-policy update plus relabeled copies with a shared anchor goal | LfH; your `tools/hindsight.py` |
| Up to about 10 steps | Policy-gradient replay, fresh-anchored, gated by drift rather than age | 2606.04560; Headroom-Drift |
| Hundreds of steps, under variance control | Single-use staleness, ESS or second-moment gating | M2PO; VCPO |
| Any age, verified successes | Imitation-style terms or small mixed-in success pools, watching entropy | RLEP; ReST; AsymRE; no head-to-head exists |
| Any age, prompts only | Re-sample hard prompts on the current policy | Prompt Replay; BAPO |

`tools/` has no replay buffer, and the notes found none in the three Tunix files read, so any row beyond the first needs new code.

## Monte Carlo displaced token-level TD, mostly for structural reasons

### Sourced findings: attempts exist, at a price

The premise that these methods were never scaled needs narrowing. **Scalar bootstrapped or residual objectives reach 7B to 8B, search-target value training reaches 70B, and Monte Carlo actor-critic reaches 32B at 16K context.** NLAC's language-valued off-policy critic also runs at QwQ-32B. No bootstrapped token-level method was found at tens of billions of parameters, though frontier labs rarely disclose failed runs.

| Attempt | Class | Largest trained policy | Headline | Source |
|---|---|---|---|---|
| ILQL | IQL + CQL per token | GPT-2 small | y/n reward −5.57 vs fine-tuning −10.85; no gain on "standard" reward | [2206.11871](https://arxiv.org/html/2206.11871v2) |
| Q-SFT | Weighted-CE Q | GPT2-medium, LLaVA-1.6 | 20Q −13.1 vs SFT −17.3 | [2411.05193](https://arxiv.org/html/2411.05193v2) |
| OREO | Soft Bellman, offline | 7B | MATH 49.2 vs SFT 46.8 | [2412.16145](https://arxiv.org/pdf/2412.16145) |
| TBRM (2505.15311) | Logits as Q, trajectory residual | 7B | n=4 AIME24 30.5 vs GRPO 28.9 | [2505.15311](https://arxiv.org/pdf/2505.15311) |
| GLIDER | IQL-style + AWAC, offline | Llama-3-8B | ScienceWorld 68.34 vs 52.33 | [2505.19761](https://arxiv.org/html/2505.19761) |
| DVO | Soft Q MSE to MCTS | Llama-3-70B | MATH 40.3 vs 36.7 | [2502.13723](https://arxiv.org/html/2502.13723) |
| Q♯ | Supervised distributional value, frozen policy | 3B value steering 70B | MATH 64.1 vs 60.6 | [2502.20548](https://arxiv.org/html/2502.20548) |
| VC-PPO | PPO, value pretraining, decoupled GAE | Qwen 32B | AIME 48.8 vs GRPO 38.9 at 16K | [2503.01491](https://arxiv.org/html/2503.01491) |
| Aristotle | Value in search | Over 200B | IMO 2025 5 of 6; no ablation isolating value | [2510.01346](https://arxiv.org/html/2510.01346v1) |

Note that two papers are called TBRM here: 2505.15311 is a multi-author math paper, and 2610.21060 is the single-author Countdown paper.

Token-level failure reports are direct but come from interested parties. Bellman residual minimization per token on Qwen2.5-Math-1.5B collapsed quickly to meaningless outputs, reported by authors motivating their alternative ([TBRM appendix F.3](https://arxiv.org/html/2505.15311)). Token-level ILQL took more than 10 days on one task, and token-level DQN never scored above zero, reported by ArCHer's authors ([ArCHer](https://arxiv.org/html/2402.19446)). On the other side, ILQL itself ran token TD on GPT-2 with sequences up to 1,024 tokens, and OREO ran token-level soft Bellman at 7B, with step-level performing about the same.

Critic quality is the sharper problem. PPO's value network picks the best of 5 candidate next steps near chance for most of training, **while explained variance sits at 0.7 to 0.9** ([VinePPO](https://arxiv.org/html/2410.01679)). Critics from 0.6B to 14B reach similar errors ([GenAC](https://arxiv.org/html/2604.10701v1)), and a standard critic had explained variance of −0.15 and −0.08 in another study, whose aligned critic beat tuned GRPO 61.4 to 53.8 over five seeds ([CompPO](https://arxiv.org/html/2608.21501)). Successful LLM critics overwhelmingly use λ = 1 targets, while TD's positive results sit at coarse verifier steps ([TDRM](https://arxiv.org/html/2509.15110)). GenAC offers a rival explanation, that discriminative critics are limited by expressiveness, resting on an assumed TC⁰ ≠ P separation. Fine-tuning dynamics are real but fixable: value pretraining and decoupled GAE took AIME pass@1 from 5.6 to 41.9, sensitively to pretraining steps ([VC-PPO](https://arxiv.org/html/2503.01491)).

Compute is cited often but is weak as a primary reason. A critic for 7B takes 112 GB with optimizer ([VinePPO](https://arxiv.org/html/2410.01679)), yet a 1B value model steers a 70B policy ([Q♯](https://arxiv.org/html/2502.20548)), and a linear probe on actor hidden states matched a token-level PPO critic in one ablation, 50.1 vs 49.3 ([POISE](https://arxiv.org/html/2605.07579)). DeepSeek cites memory and final-token rewards ([DeepSeekMath](https://arxiv.org/html/2402.03300)), Kimi cites efficiency and doubts value-based credit in long chains ([k1.5](https://arxiv.org/html/2501.12599)), and **none of these reports cites a controlled test of TD against Monte Carlo at scale.** Offline-versus-online evidence comes from DPO rather than value methods: on Llama-3.1-8B Math500, offline DPO scored 53.7, semi-online 58.9, online 58.7, GRPO 58.1 ([Meta FAIR](https://arxiv.org/html/2506.21495)). Retention is an open risk, since on-policy RL forgets less than SFT, offline SimPO behaved like SFT, and off-policy value methods were not studied ([RL's Razor](https://arxiv.org/html/2509.04259)).

QAM has no language application in anything found, and FQL's paper does not mention discrete actions. Both assume continuous actions: FQL interpolates in ℝ^d and differentiates Q through actions ([FQL](https://arxiv.org/html/2502.02538)), and QAM's terminal adjoint is −τ∇_a Q with a 10-critic ensemble and target π_β·exp(τQ) ([QAM](https://arxiv.org/html/2601.14234)). QAM also scores 3 on cube-triple and 0 on puzzle-4x4, and a follow-up claims critic errors can amplify exponentially ([TRQAM](https://arxiv.org/abs/2605.27079), abstract). Long-horizon scaling work points the same way: on 1B-transition OGBench datasets standard methods plateaued, and horizon reduction was the only technique that substantially moved scores ([Park et al.](https://arxiv.org/abs/2506.04168)).

### Inference: three claims that usually get merged

"Value functions help LLM RL" has growing support. "Bootstrapped TD helps LLM RL" has little support beyond short step-level horizons. "Offline RL helps LLM RL" is real but niche. The researchers' ranking follows, and it is judgment, since no experiment separates these explanations.

| Rank | Explanation | Verdict |
|---|---|---|
| 1 | Monte Carlo suffices: deterministic, resettable, terminal verifier | Structural here; weakens with exogenous, non-resettable environments |
| 2 | Prefix trees do not merge | Fundamental to the prefix representation, not to LLMs; AlphaProof's tactic states escape it |
| 3 | Per-token value differences are far smaller than critic error | Semi-fundamental; coarser steps ease it |
| 4 | GRPO is good enough, simple, and robust | Incidental but decisive in practice |
| 5 | Pretrained policy against untrained critic | Real, largely fixable, partly fixed |
| 6 | Policy extraction and serving | Real and under-discussed |
| 7 | Group baseline replaces a critic | True for prompt-level V-baselines, false as a general bound |
| 8 | Data is cheap, so offline is unnecessary | Half right: generation dominates step cost |
| 9 | Compute | Weak as a primary reason |
| 10 | Vocabulary size | Weak; a Q head has the same shape as an LM head |
| 11 | Conservatism and support | Secondary; CQL(H) on logit-Q equals the data NLL, which a pretrained model nearly minimizes |
| 12 | QAM and FQL do not transfer | True but irrelevant, because exp-tilting a categorical policy is a logit addition |

**Stitching arguments.** In a deterministic environment with one start and terminal reward, any stitched path ends in a suffix of a successful rollout that already solved the prompt, so **within-prompt stitching cannot create a new solution**, only extend credit to failed prefixes. Exact prefixes also contain the prompt, so cross-prompt stitching requires an abstraction. Tabular TD(0) and Monte Carlo coincide on a prefix tree by induction from the leaves; the team's toy gave a maximum difference of 2e-16 on a tree against 0.30 on a merging graph. With one sampled action per prefix, expectile regression has one target, so tabular IQL equals Monte Carlo, and at real branch points it behaves like a softened rejection sampler. That offers one reason RAFT-style methods stay competitive.

**Signal-scale arithmetic.** Value increments are orthogonal, so with Var(R) = 0.25 spread evenly, rms per-step advantage is 0.016 at T = 1,000 and 0.11 at T = 20. Reported critic MSEs of 0.05 to 0.13 imply rms error of 0.22 to 0.36, so a per-token critic must resolve differences about 15 to 60× below its absolute error. Correlated sibling errors and sparse value jumps soften this. Noisy-max overestimation grows only logarithmically with vocabulary, 2.51σ at 100 actions and 4.38σ at 100,000.

**Group-baseline toy.** With T = 1,000 independent Bernoulli tokens, 21 majority-rule pivots, K = 8, the gradient second-moment trace is:

| Estimator | Pivots even | Pivots early | Pivots late |
|---|---|---|---|
| Exact mean baseline | 62.5 | 62.5 | 62.5 |
| Leave-one-out group mean | 71.2 | 70.9 | 71.2 |
| Oracle V + Monte Carlo return | 39.2 | 1.66 | 61.5 |
| Oracle action advantage | 0.06 | 0.06 | 0.06 |

The group mean is close to the best a constant can do, and your λ = 1 PPO is the third row, which gains only when outcomes resolve early. Evidence that correct and incorrect reasoning diverge late ([Sun et al.](https://aclanthology.org/2026.acl-long.1237.pdf)) suggests the late column is common. So GRPO comparisons have tested a weak form of critic, and the action-level prize remains unclaimed, because of bias and resolution. The toy ignores shared-network cross-terms and prompt-sampling noise, which POISE's group-size result suggests could dominate.

**Countdown stitching toy.** Using the repo's generator with uniform random legal moves, integer-only, and state = remaining multiset plus target:

| Setting | Solved directly | Unsolved rescued by cross-prompt stitching | Same with hindsight goals |
|---|---|---|---|
| 100k goals, 8 rollouts | 23.2% | 39.7% | 55.8% |
| 20k goals, 8 rollouts | 23.1% | 18.9% | 41.4% |
| 100k goals, 1 rollout | 3.4% | 2.2% | 6.4% |
| 100k goals, 8 rollouts, numbers 1 to 25 | 19.5% | 54.9% | 80.0% |

Stitching is real, grows with data, and benefits from hindsight, but it is shallow: 36.3% via a 2-number state against 7.3% via a 3-number state, with only 7.1% of visited pairs recurring across prompts. A 2-number rescue is nearly a lookup an LLM does unaided, and a random policy is not an LLM. This recheck did not rerun this toy.

**The counter-position has force.** Every published failure confounds TD with recipes, critic size, loss, step granularity, or math-only tasks, and no one has run well-engineered TD against tuned GRPO on a task with exogenous transitions. Bellman structure is also arriving under other names through logit-parameterized methods, so what is truly absent is a separate bootstrapped critic. The "Q-learning is unstable on LLMs" belief partly traces to a compressed reading of ILQL, which reported AWR and naive extraction as unstable and its own method as stable. The tree argument and lemma, however, are not recipe issues. The narrower conclusion is that action-level values, abstractions, and exogenous environments are underexplored, while offline Q-learning directly on tokens with terminal rewards has weak prospects, though that is unproven.

## TMD is offline-only, QRL barely online, and both need abstract states

### Sourced findings: the frontier shortens the bootstrap chain

Outside LLMs, the leading long-horizon results come from fewer biased recursions. On 1B datasets, humanoidmaze-giant scores TRL 79, Monte Carlo 79, 1-step TD 3, IQL 3, and puzzle-4x5 scores TRL 97, Monte Carlo 47, TD 19 ([Transitive RL](https://arxiv.org/abs/2510.22512)). Decoupled Q-chunking reaches 92 on cube-quadruple-100M against n-step 27 and SHARSA 64 ([DQC](https://arxiv.org/abs/2512.10926)). Depth helps online CRL greatly but did not help offline CRL, BC or QRL, and TD methods saturated at depth 4 ([1000 Layer Networks](https://arxiv.org/abs/2503.14858)). Stochastic long-horizon work is the newest thread, with GTRL showing Transitive RL's fixed point reads a lucky successor as chosen, an error that does not shrink with data ([GTRL](https://arxiv.org/abs/2609.33259)). BGP reports 90 to 99 on teleport tasks ([BGP](https://arxiv.org/abs/2610.40130)), while [GITA](https://arxiv.org/abs/2610.00849) and [DCRL](https://arxiv.org/abs/2609.02237) were read as abstracts only. No head-to-head on one protocol exists, and "overall" OGBench rows averaging 5 tasks mean a score of 20 usually indicates one solved task.

### Sourced findings: what TMD and QRL actually tested

TMD (Myers, Zheng, Eysenbach, Levine; NeurIPS 2025) combines a backward-InfoNCE contrastive distance with an action-invariance loss and a temporal loss, inside an MRN quasimetric: L_NCE + ζ(L_I + L_T). The title is "Offline Goal-conditioned Reinforcement Learning with Quasimetric Representations", and its experiments are OGBench only, at about 22 GPU-hours per state-based run ([TMD v2](https://arxiv.org/html/2509.20478v2), [v1](https://arxiv.org/html/2509.20478v1)). Convergence to d* assumes full state and action coverage. It reaches 23.0 on humanoidmaze-large-stitch against CMD's 9.3 and QRL's 3.5, and 49.6 on stochastic antmaze-teleport-explore, but on pointmaze-teleport-stitch GCIVL's 44.4 beats its 29.3.

QRL (Wang, Torralba, Isola, Zhang; ICML 2023) maximizes distances between random pairs while constraining each transition's distance to its cost, and it is **"derived with the assumption that the environment dynamics P are deterministic"** ([QRL](https://arxiv.org/html/2304.01203v7)). Its actions enter through a latent model, not the distance. On OGBench it leads only PointMaze (pointmaze-large-stitch 84 vs HIQL 13) and collapses on manipulation (puzzle-3x3-play 1 vs GCIQL 95), with 4 on pointmaze-teleport-navigate against GCIVL's 45 ([OGBench](https://arxiv.org/html/2410.20092)). It scores 12 on 50 standard tasks in the [TRL](https://arxiv.org/abs/2510.22512) table.

| Method | Offline evidence | Online evidence | Source |
|---|---|---|---|
| QRL (2023) | maze2d, discretized MountainCar | FetchReach, FetchPush, FetchSlide state; Reach, Push image; 4.9× and 2.7× over CRL on state Push and Slide; 5 seeds, 50-step episodes | [QRL](https://arxiv.org/html/2304.01203v7) |
| CMD (2024) | Synthetic 2D, AntMaze | None in paper; lost to CRL online in a 500M-transition discrete grid, attributed to symmetric dynamics | [CMD](https://arxiv.org/html/2406.17098v1), [Bortkiewicz](https://arxiv.org/html/2510.21995v1) |
| TMD (2025) | OGBench | **None found** | [TMD v2](https://arxiv.org/html/2509.20478v2) |
| MQE (2025/26) | OGBench, BridgeData robot | None; listed as future work | [MQE v3](https://arxiv.org/html/2511.07730v3) |
| Eik-QRL (2025/26) | OGBench | Small appendix: Pointmaze, FetchReach; no budget or table numbers | [Eik](https://arxiv.org/html/2512.12046v2) |

The ranking between them flips with the task. In a follow-up from overlapping authors, pointmaze-giant-stitch gives QRL 49.7 and TMD 9.1, while antmaze-colossal-navigate gives QRL 0 and TMD 22.3, with MQE ahead of both at 59.2 and 48.6 ([MQE v3](https://arxiv.org/html/2511.07730v3)). HIQL is missing from TMD's table, and OGBench's HIQL scores are higher on stitch tasks TMD highlights, such as antmaze-large-stitch at 67 vs 37.3. Neither paper has a discrete-action design for large vocabularies: QRL's only discrete case is 3-action MountainCar, and TMD extracts with DDPG+BC, which does not apply directly to discrete actions ([Park et al.](https://arxiv.org/abs/2406.09329), abstract). JaxGCRL lists no QRL baseline, though a quasimetric energy could exist in code. No application of any quasimetric to language was found. Nearest neighbors are Nath et al.'s contrastive critic and LeanProgress's supervised remaining-step prediction ([LeanProgress](https://arxiv.org/abs/2502.17925)). Search coverage of late-2026 preprints is imperfect, so this means not found.

### Inference: why the target distance is wrong for tokens

"QRL works online" is feasibility on 50-step tasks, measured as a sample-efficiency ratio against one baseline. "TMD online" is plausible, since its contrastive term is well tested online through CRL, but it faces a coverage assumption, non-stationary replay, and a DDPG+BC term with no fixed behavior policy.

At token level, determinism holds exactly, so QRL's assumption is satisfied and TMD's main selling point is unneeded. Non-merging alone is not fatal, because robot trajectories do not intersect either and these methods generalize through encoders. **The real problem is full control.** From almost any prefix the policy can emit `<answer>expr</answer>`, so d*(s, "answer equals v") is about the expression's length regardless of how hard finding it is. Q* gaps stay near zero during reasoning. d* describes an unbounded solver, while the actual difficulty is the model's limited computation, and a TMD or QRL fixed point, if reached, would teach "skip the reasoning", an amplified form of the give-up-early effect your code already notes. This inverts the usual ranking: the behavior distance d^π, how likely and how soon this model reaches g from here, looks more useful than the optimal one, and adding distillation could hurt. No source tests this, and the researchers found no measurement of d* or d^π on token prefixes.

Several other problems follow. Goals are sets of leaves, so d(G,·) is meaningless. Prompts state the target, so a factorized d(f(s), f(g)) needs a goal-free prefix encoding with masking. γ = 0.995 gives about 0.007 over 1,000 tokens, which points to sentence or equation boundaries as steps. Prompt numbers are constant within a trajectory, so a contrastive encoder can match on them, and CRTR's same-trajectory negatives apply ([CRTR](https://arxiv.org/html/2508.13113v2)). DDPG+BC cannot differentiate through tokens, leaving AWR on sampled tokens, potential-based shaping in GRPO advantages, or re-ranking at boundaries.

At the abstract level, the remaining-number multiset does merge: (3,7,25,50) via 3+7 and (4,6,25,50) via 4+6 both reach {10,25,50}. But every full solution takes exactly n−1 operations, so shortest-path length carries no information and the quasimetric reduces to a reachability order, with the triangle inequality becoming transitivity. That remains valuable as a solvability heuristic, and n = 4 has only 3,888 paths, so ground truth is cheap. Abstraction also brings stochasticity back when the model makes arithmetic slips, the only place TMD's advantage over QRL could matter here. The apparent conflict on triangle inequalities across QRL, CMD and TMD looks like different objects: optimal additive cost satisfies it by composition, and QRL's stochastic failure comes from the per-transition constraint, where one lucky teleport forces a too-small distance.

## Seven experiments on Countdown would settle most of this

All of these are the researchers' proposals, not published results. Tunix runs use `PACK=1`, per your standing preference. Countdown's short outputs limit the horizon arms of the TD sweep, so its longest settings need a math task.

| Experiment | Setup | Prediction | Falsified if |
|---|---|---|---|
| Step-matched HER | GRPO vs GRPO+HER, `HER_SOURCE` answer vs attempts, `HER_MAX_ACC` 1.0 vs 0.8, at least 4 seeds, natural-target eval, count gradient updates, log per-token and cumulative log-ratios and cap-hit fraction | Ratios start far from 1 for relabeled rows; P@1 and P@16 can diverge as in 2610.21060 | Relabeled ratios stay near 1 and P@16 holds at matched updates |
| Fresh-anchored replay | Buffer capped near 10, r about 0.5, drift gate, log ESS by age | Window exceeds math's, given short outputs | Value falls by cap 10, or ESS shows no age signal |
| TD(λ) sweep | Same frozen policy, critic, data; λ in {0, 0.5, 0.9, 0.95, 1}; token and sentence steps; score within-prefix ranking against resampled truth | λ = 1 wins at token level for long T; lower λ competitive at step level | λ below 1 clearly beats Monte Carlo at T ≥ 4K at token level |
| Gradient-variance decomposition | Resampled oracle V and Q, group mean vs V+MC vs Q advantage, including prompt noise | V+MC adds little when value resolves late; Q much more | Q's reduction is under about 2× |
| Canonical-state stitching | Raw prefixes vs prompts rewritten to remaining numbers and target, with and without hindsight, hard goals via `COUNTDOWN_MAX_SOLUTIONS=1` | Canonical plus hindsight beats raw and GRPO; gain is shallow | No sample-efficiency gain over tuned GRPO, or raw matches canonical |
| Abstract quasimetric | Random operation chains, error knob p; unconstrained head vs IQE or MRN, QRL, TMD; held-out connected pairs; exhaustive ground truth | Quasimetric head gains; QRL degrades faster than TMD as p rises | Under 0.03 AUROC gain over 5 seeds at p = 0: drop the idea |
| Text-level distance critic | Frozen hidden states at equation boundaries with target masked; scalar critic vs contrastive IQE or MRN vs that plus L_I and L_T; shape GRPO advantages only on a clear win | Behavior distance beats TMD, and TMD concentrates signal at the answer tag | TMD clearly wins, undermining the full-control argument |

Intermediate operations are not parsed today: `_CLAIM` and `value` accept only complete expressions over all numbers, so rollout-based versions of the abstract experiments need a new parser whose reliability on model text is unknown.

## Source defects that limit how far these numbers travel

The notes flagged these inconsistencies, and this report's recheck added the last row.

| Source | Issue | Consequence |
|---|---|---|
| [2610.21060](https://arxiv.org/abs/2610.21060) | One author, no venue, no "seed" in extracted text; β of 0.01–0.02 in one section and 0.001 in another; prose says failures become demonstrations but Algorithm 1 line 29 samples G new rollouts; `global_step` skips the relabel phase; 150 vs 200 steps, no matched ablation | Countdown question remains open; as written it is goal sampling, not trajectory reuse, and "200 steps" may undercount updates |
| [TMD v2](https://arxiv.org/html/2509.20478v2) | Text claims a gain above 33× on pointmaze-teleport-stitch, while the table implies about 7× and 3.4×; GCBC, GCIQL, GCIVL entries for antmaze-medium-navigate duplicate another row (OGBench gives 29/71/72); no HIQL column | Use tables, and compare to OGBench only loosely |
| [MQE v3](https://arxiv.org/html/2511.07730v3) | Prints divergence as exp(d−d′) − d′, which has no stationary point in d | Likely typo or different convention |
| [QRL](https://arxiv.org/html/2304.01203v7), [CMD](https://arxiv.org/abs/2406.17098), [TMD](https://arxiv.org/html/2509.20478v2) | Conflicting triangle-inequality statements under stochasticity; QRL's maze2d headline percentages could not be reconciled with its tables | Team reports only table values; conflict read as different objects, which is inference |
| [1000 Layer Networks](https://arxiv.org/abs/2503.14858) | Abstract says 2x to 50x, while a table row shows 1051x; award status differs between the [NeurIPS blog](https://blog.neurips.cc/?p=1443) and a third-party post | Do not quote 1051x without context |
| [DQC](https://arxiv.org/abs/2512.10926), [QAM](https://arxiv.org/abs/2601.14234) | DQC text says all environments, caption says most, with a tie at 34; QAM page text ranks ReBRAC fifth behind QSM, while v4 shows 40 vs 39, and a summarizer's QSM 42 was not found | Use tables |
| [TDRM](https://arxiv.org/html/2509.15110v2), [Sodhi et al.](https://arxiv.org/html/2307.12425) | TDRM's claimed gain of up to 51.1% not found in tables (+4.4%, +6.0%); Sodhi's prose gains exceed its tables | Use tables |
| [DVPO](https://arxiv.org/pdf/2512.03847), [DFPO](https://arxiv.org/pdf/2602.05890) | Same group's PPO baseline is 85.20 in one paper and 61.55 in the other, with GRPO near 28 in both | Treat baseline numbers across preprints cautiously |
| [AReaL](https://arxiv.org/abs/2505.24298), [OAPL](https://arxiv.org/html/2602.19362) | AReaL's η = 4 dip is non-monotonic across benchmarks; OAPL could not reproduce DeepCoder's reported 60.6 | Noise and reproducibility are live |
| [PipelineRL](https://arxiv.org/abs/2509.19128), [2106.08863](https://arxiv.org/abs/2106.08863) | PipelineRL is no-IS in one survey, clamped IS in its paper; the snippet-level bias claim conflicts with Rauber's theorem | Unresolved |
| [AgentHER](https://arxiv.org/abs/2603.21357) | Full-text read gives +7.1 to +11.7 points; abstract gives +7.6 to 11.4%; WebArena training and evaluation share 812 environments | Treat as about +7 to +12; held-out generalization untested there |
| Leads | "Trust the Process" not found; Q-SFT is by Hong, Dragan, Levine; Decision-Pretrained Transformer is not an LLM attempt; Q♯ is not offline; SPCT and Critic-RM are reward models; one search summary misnamed TMD's second author, who is Bill (Chunyuan) Zheng | Do not cite under the original framing |
| Notes vs repo and arithmetic | One note says no relabeling study exists on verifiable-reward reasoning, while another found 2610.21060 and HiR; the accurate gap is GRPO or PPO on math or Countdown. The deadly-triad warning does not apply at your λ = 1. E[max of 8 normals] is 1.42, not the notes' 1.36. The group-baseline toy's even column and exact values reproduced; adjacent early and late pivots give 0.86 and 62.0, and the notes' 1.66 and 61.5 match pivots spread over about 42 tokens, a placement they do not state | Conclusions unchanged |

Coverage limits also apply. The fixed-goal hindsight family and most prover rows were read at abstract level. Lab technical reports were only partly read. Failed internal runs are unobservable, so revealed-preference arguments here overstate what is known about why labs chose as they did.

## Conclusion

"Goal-conditioned" covers three objects with very different evidence: goals as data labels, which train weights today; goals as critic inputs, which work as side modules; and goals as metric structure, which has no language evidence at all. Treating these as one research program hides where to spend effort, and your repo sits on the first and most supported rung with the missing piece being measurement rather than a new algorithm. Countdown's strength also limits generalization: because a reached value defines a valid new instance and a verifier checks it exactly, a Countdown win will speak for program outputs and formal goals, and much less for math, where a wrong answer defines no question.

The most consequential idea here is an inference: value methods built around optimal distances assume that difficulty lives in the dynamics, whereas in token MDPs the optimal path is trivially short and the difficulty lives in the computation the MDP does not represent. If that holds, it explains more than TD's poor record, because it predicts better optimal-value learners will not help on raw text, while behavior-relative values and state abstractions will. Three results would overturn this view: λ below 1 winning at T ≥ 4K at token level, near-neighbor reasoning states proving value-equivalent across prompts, or TMD beating behavior distance on text. None of these has been measured, and the first two are cheap enough to run on small models.
