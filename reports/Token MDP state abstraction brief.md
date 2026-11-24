# Research brief: collapsing the token MDP for goal-conditioned RL on LLMs

**Purpose.** This is a self-contained handoff for an agent continuing this research thread. It records the problem framing, the formal definitions, what the literature has done as of November 2026, the gaps, and the proposed first experiments. Claims are tagged **[Sourced]** when they come from the surveys below and **[Inference]** when they are the reasoning of this thread and have not been tested.

**Background material in this repo** (read these for depth and citations):
- `reports/Goal conditioned RL for LLMs.md`: first survey (goal-conditioned RL for post-training, off-policy reuse, why IQL/CQL/QAM have not scaled, TMD and QRL).
- `reports/Goal conditioned RL for LLMs expanded.md`: expanded survey with a census appendix of about 1,300 sources.
- `research_notes/Goal conditioned RL for LLMs expanded/state_abstraction_hierarchy_census.md`: the most relevant notes for this brief (merging, stitching, written states, Markov violations).
- `research_notes/Goal conditioned RL for LLMs expanded/relabeling_census.md`: the relabeling census, including the math, prover and return-conditioning sections.

**Coverage caveat.** Both surveys were heavily rate limited and ran out of web search budget, so "not found" means not found in a partial search. No search specifically targeted "learned bisimulation metric on LLM states". Most cited results are single-lab 2025–2026 preprints with few seeds and were often read through a summarizer. Check numbers against the papers before relying on them.

---

## 1. Setting and constraints

- **Researcher's setup.** GRPO and PPO on Tunix (JAX) with vLLM rollouts. Countdown with hindsight relabeling already implemented in `tools/hindsight.py` (configured by `HER_SOURCE`, `HER_MAX_ACC`, `HER_GOALS`, `TIS_CAP`). `HER=1` currently runs only with GRPO. Sequence packing (`PACK=1`) is always on. Verify these names against the code before relying on them.
- **Scope of this thread.** Single-turn generation only. The MDP is at **token level**: the state is the prompt plus the generated prefix, an action is a token, and a verifier gives a terminal reward. No environment observations are available, so agentic methods that merge environment states (GiGPO, GraphGPO, G2PO, GRAFT, State2State, EVOKE) are **out of scope** except as analogies.
- **Target domains.** Countdown (in place), then natural-language math with long reasoning (e.g. MATH, DAPO-17k), plus other single-turn tasks with exact checkers.

## 2. The core problem

**[Inference, backed by sourced findings]** In the token MDP:

1. **Prefixes form a tree and never merge.** Tabular TD(0) equals Monte Carlo on a tree, which a toy check confirmed to about 2e-16. Stitching has nothing to work with, and tabular IQL reduces to a softened rejection sampler. Within one prompt with a terminal reward, stitching cannot create a new solution. This is the leading structural explanation for why value-based and offline RL (IQL, CQL, QAM) has not displaced Monte Carlo policy gradient on LLMs.
2. **Temporal distance is degenerate.** Generation only appends, so two sibling prefixes such as "I like dogs" and "I love dogs" are *unreachable* from each other, at infinite temporal distance. Successor measures of siblings are disjoint, and quasimetrics (QRL, TMD) learn reachability. All of these treat siblings as maximally different.
3. **Optimal distance to a goal is uninformative.** From almost any prefix the model can emit an answer, so d*(s, g) is roughly the answer's length. The real difficulty lives in computation the MDP does not represent. Policy-relative quantities, such as P_π(reach g | s), carry the information.

**The intuition being pursued.** Semantically equivalent prefixes should be treated as the same state. This needs a notion of equivalence based on *futures and values*, not on reachability.

## 3. Formal definitions

Let M = (S, A, P, R, γ).

**Bisimulation (Givan, Dean & Greig 2003).** An equivalence relation E is a bisimulation if s E s′ implies, for every action a:
- R(s, a) = R(s′, a), and
- P(C | s, a) = P(C | s′, a) for every class C ∈ S/E.

Bisimilarity is the largest such relation, defined coinductively.

**Bisimulation metric (Ferns, Panangaden & Precup 2004).** The unique fixed point of

  d(s, s′) = maxₐ [ |R(s,a) − R(s′,a)| + γ · W_d(P(·|s,a), P(·|s′,a)) ],

where W_d is Wasserstein-1 with d as the ground metric. V* is 1-Lipschitz in this metric: |V*(s) − V*(s′)| ≤ d(s, s′). The proof uses Kantorovich duality and one Bellman step.

**Variants.**
- **π-bisimulation (Castro 2020).** Uses R^π and P^π, and bounds |V^π(s) − V^π(s′)|.
- **Lax bisimulation and MDP homomorphisms (Taylor, Precup & Panangaden 2008; Ravindran & Barto).** Actions may be matched differently in each state. This matters for language, because paraphrases need different but corresponding next tokens.
- **Goal-conditioned bisimulation (Hansen-Estruch et al. 2022).** Equivalence is relative to a goal.

**Value equivalence (Grimm, Barreto, Singh & Silver 2020).** This relates *models*, not states. A model m̃ is value-equivalent to m with respect to policies Π and functions 𝒱 if T^π_{m̃} v = T^π_m v for all π ∈ Π and v ∈ 𝒱. **Proper value equivalence (Grimm et al. 2021)** requires only V^π_{m̃} = V^π_m. **MuZero** is the practical, sampled, multi-step latent version.

**State-level value irrelevance (Li, Walsh & Littman 2006).** Q^π-irrelevance means φ(s) = φ(s′) ⇒ Q^π(s, a) = Q^π(s′, a). Their hierarchy, from finest to coarsest, is model-irrelevance (bisimulation), Q^π, Q*, a*, π*.

**The key contrast.** Bisimulation merges states by *what futures they have*, while value equivalence merges them by *how good they are*. Value equivalence alone merges unrelated prefixes that happen to have the same success probability. That is enough for a variance-reducing baseline, but it is useless for stitching, exploration over classes, or fact storage.

**[Inference: the Myhill–Nerode result]** Take deterministic append dynamics and a reward given by a verifier on the finished string. Then s ~ s′ exactly when, for every suffix w, R(s·w) = R(s′·w). This is the **Myhill–Nerode right-congruence** of the language the verifier accepts. **The bisimulation quotient of the token MDP is the minimal automaton of the reward.** Consequences:
- Equivalence is goal-relative. "I like dogs" ~ "I love dogs" under "be positive about dogs", but not under "use the word love", and nothing merges under "repeat exactly".
- **The richer the goal space, the finer the abstraction.** Over all of language, nothing collapses, so useful collapse needs a restricted goal family.

This has not been found stated for LLM RL, though it was not searched for.

**Practical target [Inference].** Aim for π-bisimulation or Q^π-irrelevance **per goal**, in metric form, not full bisimulation. The policy reads exact tokens, so π(·|s) ≠ π(·|s′) for paraphrases and exact equivalence almost never holds.

## 4. What exists

### 4.1 Learned bisimulation-style metrics outside LLMs [Sourced, from known literature; verify details]

| Method | What it does | How the metric is used |
|---|---|---|
| DBC (Zhang et al. 2021) | Encoder whose L1 distances match the bisimulation metric | Representation for SAC; robust to distractors |
| MICo (Castro et al. 2021) | Sample-based metric, cheaper to compute | Auxiliary loss on Atari agents |
| PSE (Agarwal et al. 2021) | Policy-similarity metric with contrastive embeddings | Generalization to unseen environments |
| SimSR (Zang et al. 2022); robust bisimulation (Kemertas & Aumentado-Armstrong 2021) | More stable variants | Representation |
| Goal-conditioned bisimulation (Hansen-Estruch et al. 2022) | Goal-relative bisimulation representation | Transfer to new goals by analogy. **Closest to this thread** |
| DeepMDP (Gelada et al. 2019); TD-MPC/TD-MPC2 | Latent models without reconstruction | Planning and control |
| Approximate information state (Subramanian et al. 2022); Ni et al., ICLR 2024 | Compress *histories* into sufficient states; Ni et al. unify self-prediction, bisimulation and value equivalence | **Best theoretical starting point for LLMs**, since the prefix is a history |

**Pattern.** In deep RL the learned metric is almost always an **auxiliary representation loss**. It is not used to merge states, pool values or stitch. **Known failure:** under sparse rewards a reward-based metric collapses toward "everything is equivalent" (Zang et al., NeurIPS 2023). A binary terminal verifier is exactly that case.

### 4.2 LLM work in pure token space [Sourced]

**Collapsing free text, used only to save search compute:**
- [FETCH, 2502.11183](https://arxiv.org/abs/2502.11183) merges sibling steps by embedding cluster (GSM8K BFS tokens 2.47k → 0.88k).
- [EquivPruner, 2505.16312](https://arxiv.org/abs/2505.16312) trains a math-equivalence classifier, cutting MCTS tokens to 52–69%. It **warns that embedding and edit-distance similarity misjudge mathematical equivalence.**
- SSDP ([2511.08595](https://arxiv.org/abs/2511.08595)), GUT (entailment DAG, [2609.05284](https://arxiv.org/abs/2609.05284)) and PoLR (prefix clustering, [2601.21494](https://arxiv.org/abs/2601.21494)) do similar things.
- [ToE, 2608.09044](https://arxiv.org/abs/2608.09044) uses canonical multisets of remaining numbers on Game of 24, at inference only (85.3% vs ToT 64.9%).
- Semantic entropy (Kuhn et al.) clusters outputs by meaning for uncertainty estimation, not RL.

**The model writes a compact state, used only for efficiency:**
- [Markovian Thinker, 2510.06557](https://arxiv.org/abs/2510.06557) wipes the context each chunk and keeps a short carryover, so memory is bounded and compute grows linearly. With 8K chunks it matches long-context RL at 24K; the authors estimate 7 vs 27 H100-months at 94K. It fails when the live state outgrows the carryover (14×14 crosswords), and 2K chunks fail to terminate.
- [ThinkReset, 2607.28642](https://arxiv.org/abs/2607.28642) uses RL on the written-back state, with continuation success as the signal. AIME24 81.3 vs SFT-only 77.4. Without RL the states become superficial paraphrases, and without filtering the model stuffs near-complete solutions into them. **This objective is effectively value-equivalence training of an approximate information state.**
- [RL-STaR, 2410.23912](https://arxiv.org/abs/2410.23912) imposes a Markov assumption for theory only.
- **None of these use the state as RL structure:** no merging, pooling, exploration over classes, or relabeling.

**Partial metric-like pieces:**
- [T-STAR, 2604.07165](https://arxiv.org/abs/2604.07165) merges when next-action KL < ε and the action history matches, a one-step behavioral criterion. It uses environment states, so it is an analogy only.
- [Nath et al., 2407.13887](https://arxiv.org/abs/2407.13887) train a contrastive critic with future-token positives, used as a reward model. It never feeds back into policy RL.

**Relabeling in token space:**
- **Works where the output defines a new instance:**
  - Countdown ([2610.21060](https://arxiv.org/abs/2610.21060), weak evidence).
  - Programs ([CodeIt, 2402.04858](https://arxiv.org/abs/2402.04858); [SOAR, 2507.14172](https://arxiv.org/abs/2507.14172)).
  - Whole-proof Lean generation ([Goedel-Prover-V2 `extract_goal`, 2508.03613](https://arxiv.org/abs/2508.03613); [HunyuanProver, 2412.20735](https://arxiv.org/abs/2412.20735); [ProD-RL sub-tree rewards, 2411.01829](https://arxiv.org/abs/2411.01829)).
  - Instruction constraints ([HiR, 2512.23457](https://arxiv.org/abs/2512.23457); [BPS, 2610.04328](https://arxiv.org/abs/2610.04328)).
- **Natural-language math:** no relabeling of wrong answers or of intermediate results was found.
  - Inversion of *correct* problems exists and gains are small ([ReverseMath, 2605.27709](https://arxiv.org/abs/2605.27709)).
  - Answer conditioning conflicts: −27 points on AIME in [2607.14552](https://arxiv.org/abs/2607.14552), versus Countdown hard-prompt pass@1 0.08 → 0.19 at Qwen3-0.6B in [Inverse Reasoning Models, 2610.18878](https://arxiv.org/abs/2610.18878).
- **The strongest all-fail-group results keep the goal fixed:**
  - [RSHD, 2610.21018](https://arxiv.org/abs/2610.21018): MATH-500 76.9 → 84.5 at Qwen3-4B.
  - [RLTLDR, 2609.37633](https://arxiv.org/abs/2609.37633), abstract only: pass@128 = 0 tasks, 0–1% → 12–13%.
  - Prefix resets ([SRPO/RRPO, 2605.25507](https://arxiv.org/abs/2605.25507); [BREAD, 2506.17211](https://arxiv.org/abs/2506.17211)).
- **Verbatim splicing across rollouts fails** ([PPFG, 2610.00047](https://arxiv.org/abs/2610.00047): at most +0.13 even with a hindsight oracle). What works keeps the continuation on-policy.
- **Prefix probes:** success predictors on hidden states mostly measure problem difficulty. Pooled AUROC is about 0.85, but within a problem it is about 0.50 ([2609.03436](https://arxiv.org/abs/2609.03436)). GRPO's group mean already removes between-problem difficulty, so a critic must add *within*-problem signal.

## 5. Gaps (not found in limited search)

1. A learned bisimulation-, π-bisimulation- or value-equivalence metric over LLM token-space states, **used** for training: merging, value pooling, exploration or relabeling.
2. Any measurement that merged states share value, E|V(s₁) − V(s₂)| by resampling, for any state type. Every merging paper skips this.
3. Combining a model-written compact state (Markovian Thinker, ThinkReset) with merging or pooling on it.
4. Cross-prompt pooling of abstract-state values during RL.
5. Relabeling of intermediate verifiable claims on natural-language math. The formal analogs are ProD-RL and Goedel-V2. This was not specifically searched.
6. Goal-conditioned bisimulation applied to text.
7. A measurement of aliasing or hindsight bias on abstract LLM states.

## 6. What a metric would be used for [Inference]

A value-equivalence metric for a single goal is just the level sets of V, so it adds nothing over learning V. The metric must capture **futures**, **families of goals**, or **invariance across policies** to be worth learning. Uses, in order of importance:

1. **Exploration over classes rather than token entropy** (the discovery problem). Count classes, give novelty bonuses, run Go-Explore from archived frontier classes (restoring a prefix is free), and diversify groups across classes. Class coverage is also a cleaner measure of discovery vs sharpening than pass@k.
2. **Nonparametric credit.** V̂(s) = Σᵢ k(d(s, sᵢ)) Rᵢ pooled across rollouts and prompts, with step advantages from the class of the next state minus the class of the current one. A toy showed oracle action-level advantages cut gradient variance by up to a factor of T, while V-plus-Monte-Carlo baselines gain little when outcomes resolve late.
3. **Real TD and stitching** over the quotient MDP. This must use on-policy re-emission, not text pasting.
4. **Goal-reaching rewards for open goals,** r = 1[d(s, g) < ε]. This carries a Goodhart risk, so keep a held-out checker.
5. **Experience that doesn't expire.** Store class-keyed facts about what is reachable, and dedupe replay by class.
6. **Goal proposal.** Generalize competence over a goal metric.
7. **Value-preserving context compression** for long reasoning: accept a summary s′ if d(s, s′) ≈ 0.
8. **Transposition tables** in tree search.

**Risks:**
- Circularity: the metric is learned from the policy that is trained with it.
- Collapse under sparse reward.
- Drift of a π-relative metric as the policy changes.
- Cost of pairwise distances.
- The need to validate Var(V | class).

## 7. Proposed experiments, in order [Inference]

All Tunix arms use `PACK=1`, at least 4 seeds, and matched gradient updates. A prior paper found vanilla GRPO on Countdown bimodal across seeds (7.7 vs 43–47).

0. **Harness and baseline floor.** Check that rollout and trainer log-probs agree. Run GRPO on 4+ seeds with a random-credit control.
1. **Oracle-abstraction test on Countdown (decides whether to proceed).** The remaining-number multiset plus target is a ground-truth abstraction, exact for Q* but approximate for Q^π. It requires a parser for intermediate operations; today only complete expressions are parsed. Recompute the true multiset from valid moves rather than trusting the model's claimed state.
   - (a) GRPO plus step advantages pooled by multiset, within the group and across prompts, versus GRPO.
   - (b) GRPO plus a novelty bonus over multisets. Measure whether it solves problems with **base pass@1024 = 0**, which is the discovery test.
   - **If the oracle abstraction does not help, a learned metric will not either.**
2. **Value-equivalence measurement.** Compute Var(V̂ | φ) by resampling for φ ∈ {multiset, hidden-state embedding, T-STAR-style KL key}, within and across prompts. Also compute within-problem AUROC of hidden-state probes.
3. **Learn the metric.** Train on hidden states at equation boundaries with the target masked:
   - an approximate-information-state or self-prediction objective in the style of Ni et al.;
   - a goal-conditioned π-bisimulation loss, using dense targets (resampled success per goal, success over related goals) to avoid the sparse-reward collapse.

   Measure how closely the learned partition matches the multiset partition, then repeat experiment 1 with the learned metric.
4. **Written state plus merging.** Train a Markovian-Thinker or ThinkReset-style written state on math, then merge or pool on that written state.
5. **Natural-math relabeling (parallel track).**
   - First, measure what fraction of failed traces contain correct, sympy-checkable intermediate claims, and where the first wrong claim falls.
   - If there is enough raw material, relabel verified claims as subgoals in the original context (prompt P + "First, find Q") and use the first wrong claim to split credit.
   - Compare against GRPO and a reset baseline (SRPO).
   - Use one shared relabeled goal per group (LfH anchor design) and log the full importance-ratio distribution.

**Falsifiers for the overall thesis:**
- Oracle-abstraction pooling and novelty give no gain over tuned GRPO at matched rollouts.
- Var(V | multiset) is close to the overall variance.
- TD(λ < 1) beats Monte Carlo at token level on long horizons without any abstraction. That would contradict the tree argument's practical relevance.

## 8. One-paragraph thesis

PPO/GRPO with outcome rewards sharpens existing behavior on a fixed set of goals, using evidence that expires: it compresses each rollout to one scalar and learns no reusable knowledge. Goal-conditioned RL promises outcome-centric learning, durable facts and frontier curricula, but its classical machinery needs states that merge, and token prefixes never merge. The missing piece is a **goal-relative behavioral equivalence over token-space states**. Formally, this is the Myhill–Nerode quotient of the reward for each goal family, approximated as a π-bisimulation metric. Learning it, or having the model write states that respect it, and then *using* it for exploration, pooled credit and stitching has not been done for LLMs, as far as the surveys found. Countdown's remaining-number multiset gives an oracle to test the whole program before any metric is learned.
