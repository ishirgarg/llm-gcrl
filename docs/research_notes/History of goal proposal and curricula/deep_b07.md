# Deep reading notes, batch b07

All sixteen papers had a full extracted text matching the expected title, so none is marked UNREAD. Cards are in arXiv ID order, which is roughly chronological. None of the sixteen reports use in a production or open-model training recipe, so the cards do not repeat that.

### DARC: Decoupled Asymmetric Reasoning Curriculum for LLM Evolution (2601.13761, January 2026, Renmin University of China)
Weight: supporting

DARC argues that coupled self-play chases a moving target, since the questioner is rewarded relative to a solver that keeps changing. It positions itself against R-Zero and SPICE, and backs the diagnosis with a toy theorem and a heatmap of R-Zero's difficulty oscillating across iterations. The fix splits training in two. A questioner is trained by GRPO on external documents and a requested difficulty τ, with reward 1−|D(q)−τ|, where D is a fixed base model's solve rate and an LLM judge rejects ungrounded questions. It is then frozen to produce an offline set ordered easy to hard. A teacher with the same weights reads the document and majority-votes the label, and a student trains on the question alone.

The headline is +10.9 points over nine benchmarks and three backbones, with parity against supervised General-Reasoner on Qwen3-8B. But R-Zero, Absolute Zero and R-Few numbers are copied from the R-Few paper, only SPICE is rerun, and seeds and compute matching are not reported. Ordering matters little: it reaches 0.7 validation reward in 24 steps against 32 for shuffling, and the paper claims only faster early progress. The authors concede reliance on a corpus and on noisy labels.

### TTCS: Test-Time Curriculum Synthesis for Self-Evolving (2601.22628, January 2026, Xiamen University and collaborators)
Weight: minor

TTCS repairs test-time RL on hard questions, where majority votes are wrong. A synthesizer writes structure-preserving variants of each test question, rewarded by (4s(1−s))^1.2 on solver self-consistency s minus similarity; the solver trains on both with vote labels. On 7B it reaches 52.54 against TTRL's 48.42, and a frozen 14B synthesizer adds only +2.66 where a learned 1.5B one adds +5.34. The authors admit few runs, with no seeds or error bars, and labels remain votes.

### CPMöbius: Iterative Coach-Player Reasoning for Data-Free Reinforcement Learning (2602.02979, February 2026, Tsinghua University and collaborators)
Weight: supporting

CPMöbius changes what the proposer is paid for. The Coach (REINFORCE) receives, per instruction, the Player's mean agreement with its own majority vote multiplied by Δt, the change in the Player's accuracy on a fixed held-out set after the update. It is the batch's clearest attempt to reward learning progress directly, although Δt is one number shared across the batch. Tasks are kept only at Player agreement between 0.2 and 0.8.

CORRECTION: the survey lists seed data as none. The Coach is a separate Qwen2.5-Math-7B-Instruct warmed up on 4K PRIME Eurus-2-RL examples, and the reward needs a labeled validation set (AMC) inside the loop; only the Player is data-free. The warm-up carries weight, since removing it drops 1.5B from 28.8 to 23.7 (base 23.3).

Headline gains on 7B are +4.9 overall and +5.4 OOD. The appendix is sobering: at 60 steps, matched to R-Zero's step count though not its batch sizes, 7B scores 37.1 against 36.9 and 1.5B scores 26.9 against 27.1, with a real lead only on OctoThinker (23.3 against 20.5). No seed counts are given.

### AERO: Autonomous Evolutionary Reasoning Optimization via Endogenous Dual-Loop Feedback (2602.03084, February 2026, Xi'an Jiaotong University)
Weight: minor

One model generates tasks, solves each 16 times, and keeps those with normalized answer entropy between 0.3 and 0.7. Labels come from counterfactual correction: re-solve assuming each of the top two answers is wrong, and accept only if both agree. KTO trains the roles, with answer data lagged one round. Gains are +4.6 and +5.1, against baselines quoted from earlier papers, with no seeds. Correction beats voting on DeepSeek-R1 proxy labels (50.9% against 35.1% at round 5), yet both decay, and gains saturate by round 5.

### ALIVE: Awakening LLM Reasoning via Adversarial Learning and Instructive Verbal Evaluation (2602.05472, February 2026, independent researchers)
Weight: minor

One policy masks a span of a document, solves for it, and critiques its attempts against the hidden span. CORRECTION: the survey's "Label: Self" is imprecise. The key is the masked corpus span; only the soft score and critique are self-generated. On QA-derived corpora final answers are 50–60% of masks, and the Reviewer is bootstrapped for 256 of 2,048 steps on Kimi-K2 critiques. Some baselines are copied from earlier papers despite the matched-compute claim, and no seeds appear. A shared-weights Constructor beats a stronger external one (66.82 against 62.58 on MMLU-Pro).

### WIST: Web-Grounded Iterative Self-Play Tree for Domain-Targeted Reasoning Improvement (2603.22352, March 2026, Harbin Institute of Technology, Shanghai Innovation Institute and Shanghai AI Laboratory)
Weight: minor

WIST replaces a curated corpus with the open web, organized as a growing domain tree whose nodes carry Thompson-sampled Beta posteriors over learnability. CORRECTION: the survey's "Label: Verifiable" overstates it. The key is the Challenger's own document-conditioned answer, and nothing checks that key. Gains are +9.8 on Qwen3-4B and +9.7 on OctoThinker-8B, but +4.6 on Qwen3-8B, where it edges SPICE by 0.7, and it loses to SPICE on OctoThinker-3B. No seeds are reported.

### G-Zero: Self-Play for Open-Ended Generation from Zero Data (2605.09959, May 2026, Washington University in St. Louis and collaborators)
Weight: supporting

G-Zero targets domains with no checker, where LLM judges cap progress and invite hacking. Its signal, Hint-δ, is the per-token drop in log-probability of the Generator's own unassisted response when a hint is added. A Proposer (GRPO) writes query and hint together, rewarded by δ minus length and BLEU penalties, and δ is large only if the query is hard and the hint informative. The Generator then trains by length-normalized DPO, preferring hint-assisted responses, on the lower half of δ. A best-iterate bound is proved for an idealized variant.

Results are modest: on Qwen3-8B the seven-metric average goes from 33.95 to 35.43 and AIME25 from 7.19 to 12.40; on Llama-3.1 AlpacaEval goes from 24.12 to 27.86. Over 70% of the training pool is non-verifiable writing and advice, yet math improves. Every cell is a single run.

CORRECTION: the survey says judge hacking is avoided by design and gives no number. The limitations section reports that a third round on Llama-3.1 collapsed, the filter rejecting all 1,994 pairs because responses became too short, and attributes this partly to reward hacking of δ itself through idiosyncratic hints. Results are capped at two rounds for this reason.

### CoSPlay: Cooperative Self-Play at Test-Time with Self-Generated Code and Unit Test (2605.23491, May 2026, HKUST Guangzhou and JITRI)
Weight: minor

An inference-only pipeline: pools of 16 programs and 16 tests refine each other through an execution matrix. CORRECTION: the survey's "Label: Output consensus" names only the final tie-break; a test's expected output needs 3 of 4 sampled outputs to agree. Qwen2.5-7B goes from 22.1 to 33.2 best-of-16, and on a 200-problem subset reaches 37.2 pass@1 against 22.5 for BoN-256 at similar tokens. The authors describe weak and saturated regimes where it does not help.

### PROPEL: Breaking the Solver Bottleneck, Training Task Generators at the Learnable Frontier (2606.18284, June 2026, Vmax and Goodfire AI)
Weight: supporting

PROPEL asks whether a generator can be trained without running the solver each step, which is impractical when one software-engineering rollout takes tens of minutes. Building on RL from Feature Rewards, and taking its target from Absolute Zero and Self-play SWE-RL, it collects one labeled corpus offline, a task being positive if solved 1 to 3 of 8 times. A small probe learns that label from a frozen reference copy of the generator's activations, and GRPO trains the generator on the probe logit behind a cheap validity gate, with no solver calls.

Against online solver-in-the-loop training on code induction, PROPEL gains +9.86 points of frontier share from 22.6K offline trials, versus +3.95 from 53.7K online trials, so it wins while using fewer trials. Math and code use three RL seeds; SWE is one run, doubling frontier share from 9.8% to 19.6% on held-out repositories. Probes are weak (balanced accuracy 0.59 to 0.66).

Two caveats matter. Optimizing one probe collapses semantically, with about 74% of tasks on a single topic, and a two-probe objective recovers only part of this. And the paper measures only whether tasks fall in the band: no result shows that training a solver on them makes it better.

### J-Zero: Unified Challenger-Solver-Judge Self-Evolution from Zero Data (2608.26582, August 2026, KAIST and Google DeepMind)
Weight: supporting

J-Zero argues that a frozen judge caps self-improvement, so the judge must learn too without grading itself. It extends R-Zero and treats G-Zero as concurrent. The Challenger minimizes the judge's score of Solver answers, high-variance tasks go to the Solver, and the Judge takes a Bradley-Terry update on pairs ordered by construction: Solver over Challenger answers, and a decomposed-and-recomposed answer over a one-shot answer.

Gains are the batch's largest on open-ended tasks: +8.0 over the best baseline, with AlpacaEval from 6.22 to 28.56 on Qwen3-4B, and +4.2 on verifiable ones. The key ablation is a frozen judge tracking J-Zero for three iterations and then plateauing, ending 1.66 and 4.44 points lower. An external audit finds role pairs reliable throughout, but amplification pairs correct only 21.1% of the time at iteration 1, exceeding half from iteration 4.

CORRECTION: "Seed data: none" hides that the Judge starts from Skywork-Reward-V2, an off-the-shelf reward model, as the limitations concede. Checkpoints are chosen by stopping when benchmark scores drop, seed counts are absent, and J-Zero's best checkpoint comes after ten iterations against about two for baselines, so compute is not matched.

### Multi-solver disagreement: Beyond Uncertainty, Multi-Solver Disagreement Rewards for Self-Evolving Reasoning Curricula (2608.30035, August 2026, independent researchers)
Weight: minor

The R-Zero Challenger gains entropy over the plurality answers of three solvers. CORRECTION: the survey repeats that single-solver uncertainty goes to zero. The reward is composite (uncertainty plus 0.5 disagreement), and the paper's own logs show uncertainty stable near 0.20, so collapse is argued rather than observed. The evidence is one extra iteration: +1.34 on competition math, −0.60 on GSM8K, at about three times the GPU-hours, with no seeds.

### DiagEvo: Learning What to Practice, Diagnosis-Guided Self-Evolution for Language Models (2609.00768, September 2026, Meituan LongCat and collaborators)
Weight: supporting

DiagEvo observes that difficulty signals say how hard to ask but not what to practice. A frozen external diagnostician (by default Qwen3-4B-Instruct) compares a failed trajectory with one matching the majority answer and extracts a transferable error cause. Causes sit in a memory under skill nodes, marked Active or Mastered by self-consistency on targeted questions, and recurring failures raise the odds of targeted generation against free exploration. Solver training keeps a question only if the top answer also leads the runner-up by a set ratio.

The evidence is better than most: three runs with standard deviations and checkpoint selection on 600 held-out labeled questions. On Qwen3-8B math average is 72.3 against a rerun R-Zero's 67.8 and DARC's 71.1 (copied). Frozen Challenger costs 3.8, no filtering 2.9, and a 235B diagnostician adds only about one point. Against human-corrected references, voting accuracy falls from 83% to 65% by round 5 without memory, and reaches 75% with memory and filtering.

The survey's plateau-without-guidance claim needs softening: DiagEvo also peaks at round 5 and falls to 71.4 by round 7, so memory delays decline. "Seed data: none" holds for tasks, but an external model writes diagnoses and labeled data selects checkpoints.

### ATRI: When Updating Stops Being Learning, Rethinking LLM Self-Evolution via Learnable Information Gain (2609.36535, September 2026, Beijing University of Posts and Telecommunications and collaborators)
Weight: supporting

ATRI asks whether another round is worth running. Ct is the extra per-token negative log-likelihood of round t's text under a small proxy (Pythia-160M) fitted to round t−1, relative to round t−1's own data; under an exact fit it equals KL divergence plus entropy change. GRPO advantages are scaled by each sample's positive gain, and training halts when Ct stays below 0.1·C1 for two rounds.

The most useful contribution is descriptive. A vanilla R-Zero-style loop peaks at round 4 (42.99) and falls to 28.93 by round 15, with distinct correct solution paths down 46.6%. Six methods show the same rise, plateau and decline, and Ct crosses its threshold one to four rounds before the peak, while reward variance, policy entropy and n-gram diversity give no warning. Runs are repeated five times. On Qwen3-4B, math average is 53.55 against R-Zero's 48.94 and R-Diverse's 52.56.

The stop rule carries more than reweighting (52.49 stop only, 51.27 filter only, 50.18 neither), so much of the gain is knowing when to stop. The proxy adds about 2% per round, and comparisons are not stated to be compute-matched. The label is a majority vote, which "Label: Self" should say.

### SynCo: Data Synthesis Co-Training for Self-Evolving LLMs via Multi-Agent Reinforcement Learning (2610.11345, October 2026, University of Southern California)
Weight: minor

A Synthesizer and Reasoner update from the same online batch. CORRECTION: the survey's "Label: Reasoner rollouts" is wrong. The key is the Synthesizer's own reference answer, checked by a verifier and consensus solve; rollouts only supply teachability. Qwen3-8B averages 78.72 against 75.85 with a frozen Synthesizer and 73.58 for R-Zero, with no seeds. Against its premise, gradient-bearing tasks fall from 31.3% to 9.5% as all-correct tasks rise to 59.9%.

### False belief: When Can Self-Play Fix a False Belief? Answer Keys, Pass Bands and Replacement Rules in an Execution-Grounded Loop (2611.06965, November 2026, AltSlate Labs)
Weight: supporting

A diagnostic study of which false beliefs an execution-grounded loop can remove, using Qwen3-4B-Base, expert iteration on output prediction, natural beliefs about Python semantics, and two planted misreadings of specifications. Correction needs three gates: the generator writes a touching task, the key contradicts the belief, and the solver sometimes hits the key.

Executing the generator's own code encoded the planted misreading on every audited task, and truth rate stayed at or below 0.03; a key from the unplanted model reached 0.23 to 0.58 by round 3. The authors call the first result close to a manipulation check and the second a privileged upper bound. The survey should add the counterweight that execution keys did sharply cut natural runtime beliefs, to 0.04 to 0.19. A belief held on nearly every sample passes almost no corrective task through the pass band.

The new findings are side effects. After the fix, the model increasingly overcounts the nearest value above an absent limit (0.18 to 0.38 on controls), invisible to diagnostic items. Asked for the missing cases, the planted generator wrote none in 2,061 checkable tasks, and both generators often moved the request into the specification. There are two seeds and four specification runs on one GPU, and no causal test of the side effects.

### TTSP: Test-Time Self-Play, Scaling without a Verifier (2611.07367, November 2026, ETH Zurich and Tufa Labs)
Weight: supporting

TTSP takes asymmetric self-play from Absolute Zero and R-Zero and points it at a single target problem. Two LoRA adapters share a frozen Qwen3-8B. The proposer, shown the target and past problems with their solve rates, writes a reference program first and then the statement and tests. The solver gets 16 fresh and 32 replayed problems with latest solve rate in [0.1, 0.8], paid by execution on held-out tests, and the proposer receives 1−2|r̄−½|.

On 28 LiveCodeBench v6 problems chosen so the base model has 0 < mean@512 < 0.7, TTSP beats rejection sampling, functional majority voting and ACE at every verifier strength, and is +35 points on mean@8 with no verifier. Voting matches it only when the correct cluster is already modal. Uncertainty is bootstrapped over problems, with no training seeds reported.

The best lesson is the limit: below mean@512 of about 0.1 the gain is near zero, so the curriculum concentrates mass already in the model's support and does not discover. CORRECTION: "Label: No verifier" applies only to the target problem. Synthetic problems are graded by executing the proposer's own reference program, and "Weights: 1" should read two adapters over one frozen backbone.

## How these papers relate

The batch opens in January 2026 with two responses to R-Zero's instability. DARC removes the proposer's moving target by training it against a fixed solver and a corpus, while TTCS applies solve-rate targeting at test time to repair TTRL's unreliable votes. February's papers look for better signals: CPMöbius rewards measured learning progress, AERO stabilizes labels with counterfactual correction, and ALIVE uses hidden corpus spans. WIST then asks where tasks should come from.

May brings the turn to domains with no checker. G-Zero replaces the judge with a hint-induced probability shift, and J-Zero, which calls it concurrent, keeps a judge but lets it learn from pairs ordered by construction. On J-Zero's own comparison the learned judge does better, though it starts from a human-trained reward model. PROPEL addresses cost, amortizing solver feedback into a probe. DiagEvo cites DARC and tries to do without its external resources, adding what to practice to how hard.

ATRI generalizes the earlier complaints about decay into a lifecycle and offers a signal for when to stop. False belief supplies the matching caution about grounding: execution checks what code does, not what a specification means. TTSP applies the proposer loop to single problems and finds a sharp limit at near-zero coverage.

Collectively, the group learned that the mid-range solve-rate target is easy to hit, that labels decay as tasks harden, and that most loops eventually decline, with memory postponing it and a learned judge showing no decline only within ten iterations. Still unsettled is whether any proposer reward beats another at matched compute; most comparisons copy baselines and few report seeds. It also remains open whether these loops can move beyond what the base model can already sample.
