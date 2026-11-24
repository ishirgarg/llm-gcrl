# Deep-read notes, batch b08

All sixteen papers were read from the extracted text, covering main text and the appendices that hold the key ablations; the long proofs in the theory paper were not checked line by line. The CoEvo text ends at its references, so the "technical appendix" it cites repeatedly was not available and claims resting on it are marked. Cards run in chronological order.

### Genius: Genius: A Generalizable and Purely Unsupervised Self-Training Framework For Advanced Reasoning (2504.08672, April 2025, Shanghai AI Lab and Xi'an Jiaotong)
Weight: minor

Genius tries to improve a model from unlabeled general queries alone. It builds responses step by step, rolls out possible futures, scores each candidate step by the average log-probability of its continuation, and trains on the resulting preference pairs with a calibrated DPO-style loss. Nothing proposes tasks, and the reward is the model's own confidence. On Llama-3.1-8B with 25K Magpie queries, the seven-benchmark average rises from 49.65 to 57.08; removing foresight costs about 3 points. No seed counts are reported.

### SPC: SPC: Evolving Self-Play Critic via Adversarial Games for LLM Reasoning (2504.19162, April 2025, HKU and Tencent)
Weight: supporting

SPC proposes errors rather than problems. A "sneaky generator" rewrites a correct reasoning step into a wrong one, and a critic tries to catch it, with win or loss giving rewards of +1 or -1. Labels need no judge: a rewrite counts as a real error only if the original step keeps solver completions at 75% success or better and the rewrite drops them to 0%. Both Qwen2.5-7B roles are first fine-tuned on PRM800K-derived data with GPT-4 rewrites and human-filtered critiques, so this is not a label-free start. Over two rounds ProcessBench accuracy goes from 70.8 to 77.7, against 75.2 for prompted R1-Distill-7B; the initial fine-tune alone had already added 8 points over the prompted base. The most useful finding concerns opponent balance: when Sneaky-1 played Critic-1 it won only 13.2% of games and the next critic fell to 72.0, whereas playing Sneaky-1 against the older Critic-0 (32.5% wins) gave 77.7. No seed counts. The survey's "NeurIPS 2025" could not be confirmed; this v2 still says under review.

### SeRL: SeRL: Self-Play Reinforcement Learning for Large Language Models with Limited Data (2505.20347, May 2025, Zhejiang University and NTU)
Weight: supporting

SeRL asks whether RL can run from 500 seed instructions and no labels. Despite the name, no proposer is trained. At each training step the model few-shot-generates instructions from seeds plus recent generations, a filter removes near-duplicates, image references, bad lengths and anything with majority-answer agreement outside 0.2 to 0.8, and samples that match the majority answer get reward 1 under Reinforce++. The strongest result is the ablation: without the difficulty filter, MATH-500 falls from 52.6 to 11.6 while training reward climbs, because all samples converge on "\boxed{0}" and consensus pays them. Llama-3.2-3B goes from 47.6 to 52.6, and Qwen2.5-7B barely moves (74.2 to 75.8).

The "on par with verifiable data" headline compares three SeRL rounds with one round of RL on labels, so compute is not equal. The authors concede that Maj@16 does not rise across iterations, which caps what majority-vote training can reach. Their own appendix finds generated tasks elicit response lengths close to the MATH training set, so difficulty is held rather than raised. No seed counts. The GitHub reproduction issue in the survey was not checked here.

### SPARQ: SPARQ: Synthetic Problem Generation for Reasoning via Quality-Diversity Algorithms (2506.06499, June 2025, Google Research, DeepMind and Georgia Tech)
Weight: supporting

SPARQ mutates MATH seed problems, estimates each one's solve rate from 16 student rollouts, keeps those between 0.1 and 0.9, and fine-tunes offline on the successful rollouts. There is no loop and no learned proposer. It builds on quality-diversity search, with skill-set labels as niches. Student accuracy on MATH rises from 38 to 47. The informative results are negative. The evolving and diversity-seeking generators lose to simply mutating the original seeds (44 versus 47), which the authors attribute to invalid "hard" problems entering the working set and breeding more of the same. Validity, checked with Gemini-2.5-flash, falls as solve rate falls, so the quality score inversely tracks correctness. Yet training on harder subsets still helps by over 2.5 points at a fixed sample budget, and diversity filtering helps out-of-distribution pass@96 on AIME. No seed counts.

CORRECTION: the survey's "One model generates 20M problems" is off twice. The main runs use Gemma-2-27b-it as generator and a fine-tuned Gemma-2-9b as student; same-model generation appears only in section 3.3 (20% relative gain at 9B). And each method generates 320K problems and about 5M verifying solutions, so "20 million" appears to count solutions across the four methods (my arithmetic). The "+24%" is 9 absolute points.

### ExIt: Bootstrapping Task Spaces for Self-Improvement (2509.04575, September 2025, Meta Superintelligence Labs)
Weight: supporting

ExIt imports Prioritized Level Replay into LLM fine-tuning. Its observation is that self-revision is recurrent: any partial attempt can start a new task. A buffer keeps partial histories scored by the variance of returns in a GRPO group, reuses them as one-step revision tasks, and rewards normalized improvement. Variants add prompts to diverge from a previous solution and a bonus for distance from the group's embedding centroid. Since the score comes from existing rollouts, the curriculum costs almost nothing extra. With 3 training runs, full ExIt beats GRPO on math (20.4 versus 18.7), tool use (76.4 versus 73.5) and MLE-bench (58.6 versus 48.0), and math corrections keep accumulating to 16 revisions although mean training depth stays under two. The instructive negative is that prioritized sampling alone matches GRPO on math (18.8) and shrinks the number of distinct training tasks; the gains arrive only with iteration and explicit exploration. Absolute math scores remain low on Llama-3.2-3B, and variances on MLE-bench are wide (curriculum-only 53.0 ± 9.7).

### Agent0: Agent0: Unleashing Self-Evolving Agents from Zero Data via Tool-Integrated Reasoning (2511.16043, November 2025, UNC-Chapel Hill with collaborators)
Weight: supporting

Agent0 extends R-Zero with a code interpreter. A curriculum agent is trained with GRPO on a reward peaking when executor majority agreement is 0.5, plus a capped bonus per tool call and a BLEU-cluster repetition penalty. Tasks in a middle agreement band train the executor on majority-vote pseudo-labels, with low-agreement advantages scaled down and clipping loosened. Over three iterations, Qwen3-8B math rises from 49.2 to 58.2, against 54.7 for R-Zero and 56.1 for teacher-using Socratic-Zero.

The ablations deserve more attention than the headline. Simply giving the base model the tool yields 53.2, nearly half the gain. Removing curriculum training, the tool reward or the repetition penalty yields 46.8, 48.7 and 47.9, all below the untrained base, so the same pseudo-label pipeline hurts unless the curriculum is tuned. The curriculum does shift: tasks from later iterations are harder for a fixed executor (64.0, 58.5, 51.0) and draw more tool calls. Tables highlight peak performance during training, seed counts are absent, and no verifier checks tasks. The stated band (0.3 to 0.8) does not match delta = 0.25 around 0.5.

CORRECTION: the survey's "18%, 24%" are relative gains: 9 math points, and about 7 points on the non-math average (29.6 to 36.7, my arithmetic).

### GenEnv: GenEnv: Difficulty-Aligned Co-Evolution Between LLM Agents and Environment Simulators (2512.19682, December 2025, Princeton with collaborators)
Weight: supporting

GenEnv trains a Qwen2.5-7B simulator alongside a 7B agent. The simulator writes task variations with their evaluation targets, the agent attempts them with GRPO, and the batch success rate sets a simulator reward peaking at 0.5. The simulator update is reward-weighted supervised tuning on batches already within 0.1 of target. Valid traces accumulate in a pool with the base training data. A simple bandit argument shows signal scales with p(1-p). The controlled evidence is on BFCL: 45.8 against 40.8 for an untrained simulator and 43.8 for Gemini-written augmentation at 3.3 times the data. Curriculum evidence is success on generated tasks settling near 0.5 and response length growing 49%. The paper describes no external check that a generated task or target is correct, the multi-turn benchmarks are evaluated turn by turn, TravelPlanner gains 2.3, and seed counts are absent.

CORRECTION: "+40.3%" is 40.3 absolute points on ALFWorld over an untrained base (14.2 to 54.5). "3.3× less data" counts only the static Gemini corpus; GenEnv's own online simulation is not counted, so compute was not held equal.

### ANCORA: ANCORA: Learning to Question via Manifold-Anchored Self-Play for Verifiable Reasoning (2604.27644, April 2026, Wuhan University)
Weight: supporting

ANCORA diagnoses why proposers collapse when valid outputs are rare: groups with no valid sample give no useful gradient, and the policy drifts further from validity. It builds on GRPO, maximum-likelihood RL and PSV. One Qwen2.5-Coder-3B proposes Verus specifications and solves them. Specifications are rewarded when exactly one of eight solutions verifies, using mean-normalized advantages, and heuristics only gate candidates, never enter reward. Verified, novel specifications join a DAG sampled by UCB. Before RL, three rounds of self-distilled SFT lift pass@1 from 0.4 to 26.6, seeded by 68 demonstrations from Kimi and DeepSeek.

Test-time training reaches 81.5 on Dafny2Verus, 15.8 above PSV, but PSV's numbers are copied from its paper at 1-shot and compute is not matched. Every result is one run, about five days each. Ablations are the value: a frozen proposer plateaus, a frozen solver collapses, removing DAG descent collapses after step 500, and empirical-mean UCB collapses where max-ratcheted UCB does not. The authors say the reward shape's ranking is unresolved, with variance sometimes beating the band reward; entropy still collapses inside the valid region, and runs plateau.

CORRECTION: "Seed data: Dafny2Verus seeds" describes only the transfer runs. The 81.5 headline uses 436 filtered roots from all three evaluation sets.

### Theory of STP: A Theoretical Framework for Self-Play Theorem Proving Algorithms (2606.01861, June 2026, Thomas Chen and Zhiyuan Li)
Weight: supporting

This is, by its own claim, the first analysis of prover-conjecturer self-play, formalizing STP. Theorems are graph nodes; edges join theorems every prover in the class finds about equally hard. A conjecturer is a one-step random walk filtered to theorems the current prover can sometimes prove. If the walk satisfies a strong isoperimetric inequality on an infinite graph, the provable set grows exponentially in iterations. Notably, the baseline needs only a solvability filter, with no reward for difficulty. Motivated by STP's and Minimo's artificially complicated conjectures, the paper measures diversity as the size of the knowledge set's tau-step neighborhood, and gives a conjecturer that spreads mass among neighbors using diffusion similarity, learnable by contrastive embedding. On clustered clique graphs it provably mixes faster. There are no experiments. The authors concede the conjecturer adapts to the prover class rather than the current prover, the walk is time-homogeneous, and compositions such as combining X→Y and Y→Z fall outside the framework.

### SQL-Zero: SQL-Zero: Self-Evolving Text-to-SQL (2609.04697, September 2026, Universidade Federal de Goiás)
Weight: supporting

SQL-Zero applies the challenger-solver spiral to databases with no annotated pairs. It combines Dr. Zero's difficulty term, peaking when one of five solver samples matches, with R-Zero's repetition penalty on masked SQL templates and OmniSQL's SQL-first generation. Execution verifies the proposed gold query and scores the solver. Roles alternate in separate checkpoints. BIRD dev gains 6.6 points at 3B and 7.3 at 7B over the zero-shot base, most of it from the first iteration.

The paper is unusually candid. Its matched control, the same recipe on 8,390 human gold pairs, is beaten by 1.8 to 3.4 points, but exact paired tests give p of 0.14 to 0.41, every arm is a single run, and the control had 32 updates against 78. Iterations do not compound: paid hard-but-solvable tasks dip at the second turn, one 3B iteration yields only 7,084 pairs and 27 updates, and entropy falls from 0.34 to about 0.06. At 7B later turns lose transfer. A static generator at 7B fails within 75 steps because groups saturate at 8/8. Published supervised systems stay well ahead (Arctic 68.5).

### STRETCH: STRETCH the Boundaries: A Unified Self-Taught Framework for Progressive LLM Evolution (2609.18642, September 2026, University of Birmingham)
Weight: minor

One shared LoRA alternates Scaffolder and Learner steps; the Scaffolder earns (p(1-p))^alpha, and successes are replayed by SFT each epoch. Replay matters most (63.6 versus 44.7 without it on Mano Complex), more than the difficulty target (p=0.8 gives 56.7, p=0.2 gives 50.5). GPT-4o-mini helps judge both domains, and no seeds are reported.

CORRECTION: the survey says it "beats prompting baselines"; it also reports small margins over controlled AZR and R-Zero (about 1 to 3.5 points).

### CoEvo: CoEvo: Oracle-Grounded Self-Evolution of a Single Model for Multi-Step Causal Reasoning (2609.26094, September 2026 by ID, stamped 18 August, Zhejiang University)
Weight: supporting

CoEvo starts from an asymmetry: producing a correct causal chain is hard, but checking one asserted step against codified rules is easy. One Qwen3-8B proposes executable scenarios the rule engine certifies, then samples competing chains. Every step is screened, and steps where chains conflict go to a one-round debate in which only the oracle's query decides. Proposers earn validity plus the fraction of transitions disputed and later resolved; tiers of chain depth advance when accuracy rises and disputes fall. Average path correctness is 82.1 against 71.4 for zero-shot Claude-Sonnet-4.6, while final-answer accuracy merely ties, and the legal margin is not significant. Self-evolution used three seeds. Industrial ablations are clean: consensus voting instead of the oracle costs 13.9 points, a frozen proposer 9.3, and real-task RL without a proposer 7.8.

The caveats are real. Oracles cost 58 to 186 rules and 28 to 62 expert-hours, and they share their knowledge source with the benchmarks, which the authors bound with audits reported mostly in the unavailable appendix. The outcome-only baseline also lacks the oracle and proposer, so it does not isolate the reward.

### Self-Play Pretraining: Self-Play Pretraining with Zero Data (2609.30063, September 2026, Tel Aviv University, Stanford and LAPTh)
Weight: core

This paper moves task proposal from post-training into pretraining and replaces difficulty as the signal. Two randomly initialized transformers co-train. A generator writes programs for a Brainf*ck-like universal machine, and a learner predicts their output bytes by cross-entropy. The lineage it claims is Solomonoff induction, Schmidhuber's compression progress, and Grau-Moya's and Bloem's universal pretraining; its addition is making the program distribution adaptive. The authors first tried a difficulty reward as in earlier self-play and found the defect: a program becomes arbitrarily hard just by injecting random bytes. Instead, a program is rewarded by the absolute alignment between the learner's gradient on its output and the learner's own parameter movement over the last half of training, under AdamW's preconditioner. Mastered programs give near-zero gradients and unlearnable ones are expected not to align with accumulated movement. The generator trains on this reward with a GRPO-style estimator, a KL pull toward a uniform description-length prior, reward-weighted distillation, and a pool of fresh, mutated and replayed programs.

Evidence is zero-shot loss on natural text, code, images, audio and DNA, with no gradient on natural data. Loss follows power laws in compute with exponents similar to natural-data scaling, while the same program space sampled from the fixed prior scales far more slowly. Fresh learners trained on corpora from later generators transfer better, four seeds per point. Self-play also acquires in-context learning that fixed priors do not.

The limits are substantial. Models stay under 25M parameters, a hand-designed PCFG curriculum beats self-play on text and code, and hyperparameters were tuned on DCLM and DNA validation loss. The reward was picked after a small-scale search. In its four-seed ablation at 1M parameters the signed variant beats the canonical one on text (5.06 versus 5.34), and shuffling rewards costs less on text (5.96) than removing the generator (7.75). This is a scientific proof of concept with no production use, and natural facts cannot be learned this way.

### OPT-Zero: Learning to Optimize through Solver-Grounded Self-Play (2609.34205, September 2026, Eindhoven University of Technology and Shanghai Jiao Tong)
Weight: supporting

One Qwen3-8B-Base proposes linear and integer programs as formulation, story and code; a canonical solver independently solves the formulation, and the Solver role must rebuild both model and code from the story alone. Fifteen alternating GRPO iterations cost about 292 H100-hours. Macro accuracy over six benchmarks reaches 81.6, near StepORLM's 83.9 with no curated data, though ComplexLP lags badly (58.6 versus 77.5). Without proposer training it is 75.1, and without the buffer 72.9. Training only the proposer still reaches 69.1 from a 56.2 base, so proposing itself teaches. Mixed-outcome problems are scarce: 55.7% of verified candidates are solved in zero of eight tries. No seed counts.

CORRECTION: "Harder valid problems" hides the mechanism. The proposer's reward is validity times code correctness times a structural score of variable and constraint coupling; solve rate is used only to filter and sample. The appendix comparison favoring this over a solve-rate reward changes the algorithm too (GRPO against DPO), so it does not isolate the reward.

### LongZero: LongZero: Enhancing Long-Context Reasoning in LLMs from Zero Data (2610.30132, October 2026, Tsinghua University)
Weight: minor

The useful idea is generating in reverse: the model writes a short specification of fictional facts, question and answer, then expands it into long documents, so the answer exists before the text. Questions answered inconsistently are kept (13 to 18%), and GRPO trains on one static round, with no learned proposer. Eval is two runs.

CORRECTION: the survey says "no number." Average gains over the corpus baseline are 0.85 points at 4B and 0.63 at 8B, over bases of 54.68 and 44.63.

### EoG: Evolve on Graph: Self-Evolving Knowledge Graph Reasoning without Question Annotations (2610.35598, October 2026, BUPT with collaborators)
Weight: supporting

EoG gets exact answers for free from a knowledge graph. Six first-order query shapes are grounded and executed on the graph, giving complete answer sets. A shared Qwen-2.5-7B proposer turns each skeleton into a natural question through tool exploration, and a question counts only if a solver restricted to the proposer's evidence recovers the full answer set. A Gaussian reward peaks at solver score variance 1/4, and the proposer updates by REINFORCE. Over 140 steps, average Hit@1 is 7.46 above the best annotation-free baseline, while supervised KG-R1 on its own training set stays ahead. CWQ ablations give the best view: removing proposer updates costs 14.4 points, replacing query execution with random walks 14.7, and an adversarial reward 8. Removing solver updates costs only 4.2, again suggesting proposing teaches solving. The triangular reward is close to the Gaussian and wins on WebQSP. No seed counts.

On my reading, "topologies follow the solver" is overstated: the proposer receives a sampled skeleton and cannot choose its topology, so it controls phrasing and validity. Topology mix shifts through which questions pass the check.

## How these papers relate

The batch opens in spring 2025 with methods that filter or reward without training a proposer. Genius needs only queries and confidence; SeRL generates instructions but controls difficulty with a filter, and shows that majority-vote reward collapses without one. SPARQ then shows why difficulty is a dangerous quality signal: harder-looking problems are likelier to be invalid, and an evolving pool amplifies them. ExIt, from the autocurriculum tradition, reframes the task space as the agent's own partial attempts and finds prioritization alone insufficient without exploration.

From late 2025, learned proposers spread into new domains, mostly rewarding uncertainty near one half. Agent0, GenEnv and STRETCH do this with model-based or partial verification. The 2026 papers respond by putting labels outside the model: Verus in ANCORA, execution in SQL-Zero, solvers in OPT-Zero, rule engines in CoEvo, query execution in EoG. Ablations across them repeatedly show a frozen proposer hurts, and OPT-Zero and EoG show that merely training the proposer teaches solving.

Collectively they learned that validity is the first constraint, that replay or anchoring is what keeps long runs stable, and that peak-at-one-half rewards are interchangeable within noise, as ANCORA and EoG both suggest. Still unsettled: whether loops compound (SQL-Zero's and ANCORA's plateau, entropy collapse in both), whether difficulty is even the right target (the theory needs only solvability; OPT-Zero uses structure; Self-Play Pretraining rejects difficulty for learning progress), and how much of any margin survives multiple seeds, since most of these papers report a single run or no seed count at all.
