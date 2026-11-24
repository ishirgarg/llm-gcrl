# Checkers, not critics, carry goal-conditioned LLMs

Every GRPO step on a sparse task throws away a fact it paid for, namely what a failed rollout actually reached, and goal-conditioned RL promises to keep that fact. The literature now shows where the promise holds. **Goals as labels train LLM weights today, and they work best where a checker can certify the reached goal exactly** (arithmetic values, program outputs, proof states). Goals as critic inputs exist as inference-time modules and, newly, as potentials added to GRPO advantages. Goals as metric structure (QRL, TMD, any quasimetric) have no language application in anything found, including a dedicated falsification pass. arXiv 2505.18098 belongs to the second group: it trains a small offline IQL critic and leaves GPT-4's weights frozen. Off-policy reuse pays, with up to 40% compute saved in the best multi-seed study, but controlled sweeps show its value decaying with age, so "maximum use" means routing data by age and by use rather than training on everything, and nothing found shows that relabeling extends a rollout's usable age. IQL and CQL have been run, up to about 8B on trained or frozen backbones, while learned critics now reach 397B in one preprint as Monte Carlo baselines. The best-supported explanation is structural, because deterministic, resettable generation with a terminal verifier makes Monte Carlo sufficient and non-merging prefixes remove what TD is good at, but that ranking is judgment rather than experiment. TMD has no online evaluation found, and QRL's rests on three 50-step Fetch tasks. **This census is not exhaustive.** Search tools were heavily rate limited, the shared web search budget ran out, and several planned query sets never ran, so every "not found" below means not found in a partial search of mostly unreplicated 2026 preprints.

**How to read the evidence.** Plain text is sourced from the notes. Paragraphs opening with **Inference**, **Toy simulation** or **Repo check** are, respectively, the researchers' or this report's reasoning, small simulations involving no LLM, and facts I checked directly in this repository's `tools/`, `configs/` and `scripts/` for this report. Citations marked Abstract or Snippet were read only at that depth, so treat them as claims or leads. Unmarked citations went beyond the abstract, but "beyond" ranges from targeted passages in the full text to a summarizing fetch tool, and only two papers, PNLC and ClosedLoopGaussian, were read end to end. Appendix A gives the depth for every source. Scores are the proposing authors' own unless stated.

## A failed rollout still reached something, and the default recipe discards it

RL became the default post-training method by removing things from the reward path. Reward moved from human labels to learned reward models, to AI labelers, to rule-based verifiers ([InstructGPT](https://arxiv.org/abs/2203.02155); [Constitutional AI](https://arxiv.org/abs/2212.08073), Abstract; [Tulu 3](https://arxiv.org/abs/2411.15124), Abstract). The critic went too: GRPO's own abstract motivates it by memory ([DeepSeekMath](https://arxiv.org/abs/2402.03300), Abstract), and DeepSeek-R1 rejected neural reward models for reasoning after observing reward hacking at scale. R1 settled on a binary terminal verifier, Monte Carlo credit to every token, and one inner epoch per rollout batch ([R1](https://arxiv.org/abs/2501.12948)). Tunix defaults to the same single pass ([Tunix config](https://github.com/google/tunix/blob/main/tunix/rl/algorithm_config.py)).

**Inference.** On-policy policy gradient with a verifier won because it avoids a reward model and a critic and leans on a strong pretrained prior, not because anyone showed it optimal. It also locked in an assumption that matters here: nothing in that lineage treats the prompt as a goal to be sampled or relabeled. The two RL-for-LLM surveys read from September 2025 list five debates and many future directions, and neither treats goal specification as a variable ([RL Meets LLMs](https://arxiv.org/abs/2509.16679); [Reasoning survey](https://arxiv.org/abs/2509.08827)).

That recipe is expensive where it is wasteful. Inference can exceed 80% of post-training GPU hours, and one rollout costs about 4 to 10 forward-backward passes, with a median of 6.84 at Qwen3-0.6B ([Arnal et al.](https://arxiv.org/abs/2604.08706)). Yet about 88% of a pooled 78K math corpus is all-pass or all-fail for a fixed policy and budget, so it carries no group signal ([MagicBeanStalk](https://arxiv.org/abs/2610.12659)). One abstract reports GRPO at zero gradient norm in 43% to 49% of ALFWorld records ([HP-RLVR](https://arxiv.org/abs/2610.20497), Abstract), and a course project on Countdown with Qwen2.5-0.5B saw all-fail groups stall at zero advantage ([CS224R project](https://cs224r.stanford.edu/projects/pdfs/Timothy%20Yu%20Yash%20Ranjith%20submission_416252642/CS224R_Final_Paper.pdf), not peer reviewed). A rollout aiming at 50 that lands on 47 has still produced a correct demonstration of reaching 47, which is the entire promise of [Kaelbling's goal learning](https://mlanthology.org/ijcai/1993/kaelbling1993ijcai-learning) (Abstract) and of [HER](https://arxiv.org/abs/1707.01495) (Abstract).

**Repo check.** Your rig already takes this bet. `configs/tunix/grpo.yaml` runs Dr. GRPO with 8 rollouts per prompt, and `tools/hindsight.py` rescores each group's completions against a value one of its wrong answers reached, with no extra rollouts, under a per-token importance weight capped by `TIS_CAP`. Recent commits put the training pool at 100k goals with 512 prompts per step.

So the story has four questions in it. Can goal conditioning train LLM weights, and does 2505.18098 do so? Can it make all past experience usable, given that LLM RL is mostly on-policy? Why have IQL, CQL and QAM not simply been scaled up to do this? And do TMD and QRL offer an online route? Each answer below creates the tension that the next one has to resolve.

## This map is partial, and it overturns several earlier claims

Before following that thread, the reader should know how far the map reaches. The census in Appendix A lists 1,325 source entries, 1,192 of them with arXiv IDs, with coverage that differs sharply by category. The table quotes or closely paraphrases each note's own statement.

| Category | Each note's own coverage statement | What did not run |
|---|---|---|
| Goal relabeling | Good for the citation map and for titles containing "hindsight" or "relabel"; weak for other vocabulary. "I should not call this exhaustive" | Semantic Scholar keyword search 1 of 50; OpenAlex 57 of 69; WebSearch 4 of 7; a 46-query arXiv plan cut to 16; Google Scholar, ACL Anthology, OpenReview, proceedings and GitHub not tried |
| Replay and staleness | "Expect a long tail I missed", especially self-distillation; 698 IDs by API, abstracts read for about 90, full text pulled for 174 by targeted extraction | Thirty-odd site queries blocked; OpenAlex and Semantic Scholar blocked; conference-only work likely undercounted |
| Goal selection | Well over 100 papers, one read cover to cover; "all papers that use Countdown" is not reachable with these tools | arXiv API failed every attempt; 62 of 93 planned search-page queries never ran there, including environment generators, curiosity, learning progress, meta-RL, reward hacking and autotelic terms |
| State abstraction and hierarchy | "This census therefore has real misses, especially in recent credit-assignment papers" | arXiv API failed; 24 of 38 listing queries returned 429; WebSearch budget ended before the last planned query; proceedings not crawled |
| Values, contrastive and latent on language | 189 entries; screened all titles, read about 150 abstracts; no citation chasing possible | 110 prepared arXiv queries never ran; a DataCite substitute capped each query at 100 records, newest first, so older work in large families may be missing |
| Value-based and offline | "Absence here is weak evidence"; 95 entries | Only 4 of 60 arXiv query strings returned; DBLP unusable; TD3+BC never got a working query; about 150 OpenAlex hits seen by title only |
| Core GCRL | Of 113 arXiv IDs, 3 read directly, 9 through summarized pages, the rest abstract, snippet or prior note; "not found on LLMs" rests mostly on one prior quasimetric search, not a search per method | No dedicated LLM search per method; no proceedings browsing |
| Arc and pitfalls | Lab reports self-reported; OpenAI pages returned 403, so OpenAI claims are second-hand | Paywalled venues and video talks not reviewed |

Most of this is 2026 preprints with few seeds and no independent replication. The notes also document that a term scan misses work using different vocabulary: Goedel-Prover-V2 and HunyuanProver reuse failed proof states as goals without ever writing "hindsight" ([Goedel-V2](https://arxiv.org/abs/2508.03613); [HunyuanProver](https://arxiv.org/abs/2412.20735)).

**Where this report corrects the earlier report and its notes.** Each row below was checked against the expanded notes. Several corrected statements appeared only in the earlier notes, not the earlier report, and the table says so.

| Earlier statement | What the notes now show | What still stands |
|---|---|---|
| Named provers do not relabel; real hindsight in proving is non-LLM (report) | [Aristotle](https://arxiv.org/abs/2510.01346), [ProD-RL](https://arxiv.org/abs/2411.01829), [Goedel-V2](https://arxiv.org/abs/2508.03613) and [HunyuanProver](https://arxiv.org/abs/2412.20735) all reuse states or sub-trees as goals | No ablation isolates HER alone; ProD-RL's lemma comparison is the nearest. Scan-based "none found" rows (Seed-Prover, Kimina, DeepSeek-Prover) are weak negatives |
| No paper applies V-trace to LLM RL (earlier notes only) | [COPC](https://arxiv.org/abs/2610.09597) runs it as a baseline at 45.35 against DAPO 46.35 and COPC 50.29; [BRACE](https://arxiv.org/abs/2609.09783) explains why it fails on long-horizon terminal rewards | Fixed thresholds, not tuned, not on Countdown; both are proposers' papers |
| No learned Q(s,a,g) as advantage in GRPO or PPO (report) | Partly wrong: [LaPha](https://arxiv.org/abs/2602.09375), [T2SPO](https://arxiv.org/abs/2610.00388) and [PF-RL](https://arxiv.org/abs/2609.32634) add goal-aware distance or value differences to GRPO credit | These are potentials, not Q(s,a,g). None relabels goals across problems. A hindsight-relabeled critic on a text task is still unfound |
| No return-to-go method for LLM post-training (earlier notes only) | [Quark](https://arxiv.org/abs/2205.13636), [conditional training](https://arxiv.org/abs/2302.08582), [LeTI](https://arxiv.org/abs/2305.10314), [RiC](https://arxiv.org/abs/2402.10207) and [RC-GRPO](https://arxiv.org/abs/2602.03025) exist | Mostly Abstract reads. They sort existing samples and do not create successes; binary rewards leave them two levels |
| No real medical or production-log study (earlier notes, phrased around value-based training) | [Learn-to-Ask](https://arxiv.org/abs/2510.25441) trains on pharmacist logs and ran a four-week live A/B | It is deliberately value-free and uses GRPO, so "no IQL or CQL on LLM weights from real logs" survives. Its ×1.87 conversion lift is against historical human service, not the concurrent arm |
| Monte Carlo actor-critic reaches 32B (report) | [S3AC](https://arxiv.org/abs/2610.35518) reports 87.3 against GRPO-X 85.1 at 397B | One preprint, no systematic seed variability, checkpoints selected on reported benchmarks, λ not confirmed in what was read |
| No controlled TD against Monte Carlo at scale (report said none cited; notes said none found) | A sweep exists at search-guidance level: [SWE-bench critic](https://arxiv.org/abs/2505.13652), 70B, turn level, success peaking at λ = 0.7. [FETCH](https://arxiv.org/abs/2502.11183) shows 0.843 against 0.836 | Figure-only values, and another caption uses TD(0.8). It guides search rather than trains a policy. Same-critic λ sweep for policy training still unfound |
| AlphaProof's value targets unconfirmed; its tactic state described as "Markov" (earlier notes) | The text seen says the value head predicts observed returns from the replay buffer, not a bootstrapped target ([AlphaProof, third-party reader copy](https://hn.jakechampion.name/reader/https://www.nature.com/articles/s41586-025-09833-y)) | **May, not does**: the extractor read 100k of 158k characters of a reader copy, so confirm against the Nature Methods. "Markov" was not found in that portion |
| PNLC citations: OpenAlex count of 1, Semantic Scholar unavailable (report) | Semantic Scholar lists 11 citing entries; no abstract read extends the critic | Four citers (POPE, Reuse your FLOPs, RECIPE, the radiotherapy agent) are Snippet only, so an extension cannot be ruled out |
| No measurement of d* or d^π on prefixes (report) | Monte Carlo prefix values and token-candidate values have been measured ([prefix values](https://arxiv.org/abs/2610.17633); [candidate value](https://arxiv.org/abs/2610.15412); [It's the Problem](https://arxiv.org/abs/2609.03436)) | These measure success probability, not a distance. d* remains unmeasured |
| Prefix-tree ratio identity is the team's derivation (report and notes) | Published as a theorem for history-injective dynamics ([2609.39634](https://arxiv.org/abs/2609.39634)) | The consequence for DICE-style methods is still inference |
| No statement from Schulman on why not Q-learning (earlier notes only) | He addressed it in 2022 ([TalkRL](https://www.talkrl.com/episodes/john-schulman/transcript)), and a note-taker's summary covers December 2025 ([Podchemy](https://www.podchemy.com/notes/john-schulman-on-dead-ends-scaling-rl-and-building-research-institutions-1fda9584-e1d8-54d4-8ae6-8a393eaa0529)) | The 2025 wording is secondary, not a transcript |

Smaller corrections follow the same pattern. A contrastive RL loss exists in a robot VLM's pretraining ([PRTS](https://arxiv.org/abs/2604.27472)) and, with a small model on symbolic text, in [ConPoLe](https://arxiv.org/abs/2106.09146) (Abstract); the earlier "none" still holds for LLM policy training on text tasks. Tunix does have a staleness knob, `off_policy_steps`, default 0, in its agentic learner, though the notes still found no replay buffer ([agentic_rl_learner.py](https://github.com/google/tunix/blob/main/tunix/rl/agentic/agentic_rl_learner.py)). The fixed-goal "hindsight" family is about 55 papers, not 12.

**The new notes also disagree with each other or with the repository, and this report resolves or flags those cases.** First, the most important Countdown paper has four incompatible readings. The earlier notes and report give [2610.21060](https://arxiv.org/abs/2610.21060) as P@1 0.64 and P@16 0.74 with hindsight against 0.46 and 0.84 without. The value note, reading the text directly, gives pass@16 0.84 against RLOO 0.74 and pass@1 0.64 against 0.51, says peaks come from different runs, and says pass@1 fell to 0.46 in one run. The replay note gives a baseline of 0.56 and the goal-selection note 0.55. Only the 0.64 is stable, so read the PDF before quoting anything else. Second, the arc note says no 2026 RL-for-LLM survey was found, while other notes cite [2606.21943](https://arxiv.org/abs/2606.21943) and [2604.09459](https://arxiv.org/abs/2604.09459). Third, the value note found no source using the names LAVL or CFHRL on one query each, while the core note reads [LAVL](https://arxiv.org/abs/2605.25740) directly, so that negative is simply wrong. Fourth, a note proposes mean-only normalization as a first arm against shaping amplification, but `configs/tunix/grpo.yaml` already uses `advantage_estimator: "drgrpo"`, which subtracts the group mean with no division by the standard deviation.

## Goals as labels train weights today, and the checker decides how far they travel

Start with the paper that names the question. [PNLC, 2505.18098](https://arxiv.org/abs/2505.18098) (Hong, Dragan, Levine; NeurIPS 2025; read in full) is not post-training in the weights sense. States and goals are LLM summaries embedded with "GPT-3", the Q-function is a two-hidden-layer MLP (64×64 or 128×128), and training tuples use a random future state from the same trajectory as the goal, which is HER's "future" sampling applied to a critic. At decision time an LLM proposes two positive and two negative hypothetical goals, the critic scores them, and GPT-4 revises its thought once. It reports WebShop 78.2, Avalon 47% and Persuasion $0.87, against ReAct on GPT-4 at 55.1, 21% and $0.54. **Removing goals drops it to 55.4, 25% and $0.53.** No confidence intervals appear, and the paper reports no critic calibration metric.

**Inference.** The lead over online ArCHer on GPT-2 is mostly GPT-4 against GPT-2, as the authors partly concede. The informative result is the ablation, which supports goals as a medium for a critic to inform an LLM and says nothing on whether goal-conditioned policies train better. PNLC transfers to Tunix as a critic design at most.

The methods that actually move LLM weights form a separate line, and it is larger than earlier passes showed: more than 30 new or newly read relabeling papers in the notes, with [HSL](https://arxiv.org/abs/2607.04235) and [AgentHER](https://arxiv.org/abs/2603.21357) as citation hubs. Two axes organize it. The first is **who proves the goal was reached**: an exact evaluator, a proof checker, a rule verifier, or an LLM judge. The second is **whether a rollout is reused under the new goal or the reached state only defines a new task with fresh rollouts**.

| Family | Who certifies | Reuses the rollout? | Representative reported result | Read |
|---|---|---|---|---|
| Reached value or program output | Exact evaluator or interpreter | Yes | [CodeIt](https://arxiv.org/abs/2402.04858) 15% of ARC evaluation tasks; [SOAR, 2507.14172](https://arxiv.org/abs/2507.14172) 52% of the public set with test-time training | Full |
| Proof states and sub-trees | Proof checker | Yes | [ProD-RL](https://arxiv.org/abs/2411.01829) pass 40.8 to 45.5%, OOD 36.5 to 39.5%; [HunyuanProver](https://arxiv.org/abs/2412.20735) miniF2F 68.4 vs 65.9% | Full |
| Prompt rewritten to what the response satisfied | Rule check or teacher | Yes | [HiR](https://arxiv.org/abs/2512.23457) MulDimIF 35.8 to 84.9; [BPS](https://arxiv.org/abs/2610.04328) achieved-side ranking 6.8 to 62.3%; [GCSL-bey](https://arxiv.org/abs/2605.16345) code pass 0.723 to 0.777 | Mixed |
| LLM-written goal for an agent trajectory | LLM judge or environment | Yes | [HSL](https://arxiv.org/abs/2607.04235) ALFWorld unseen 78.36 to 97.76, WebShop DPO 69.54 to 70.52; [AgentHER](https://arxiv.org/abs/2603.21357) about +7 to +12; [AgentBrew](https://arxiv.org/abs/2609.05837) +8.7 accuracy | Mixed |
| Reached environment state becomes a task | Exact match, 3 replays | No, fresh rollouts under GRPO | [State2State](https://arxiv.org/abs/2608.04934) improves most settings (table not parsed), degrades 4B on ScienceWorld | Full |
| Vision-language action models | VLM judge, shared anchor | Yes | [LfH](https://arxiv.org/abs/2607.09042) about 5× sample efficiency; real robot 56% vs 22% at 160 rollouts | Mixed |
| Inverting correct math | Verifier or consistency filter | Generated data | [ReverseMath](https://arxiv.org/abs/2605.27709) best in 14 of 24 cells; [IRM](https://arxiv.org/abs/2610.18878) Countdown hard-prompt pass@1 0.08 to 0.19 | Full |

The biggest correction concerns provers. Aristotle says proofs of non-root states are rendered as root states "similar to" HER. ProD-RL calls rewarding correct sub-trees "an instantiation of hindsight experience replay", with proposed lemmas making up 37.7% of its AFP replay buffer. Goedel-V2's `extract_goal` turns failed attempts' unsolved states into new statements, keeping negations because provability is not guaranteed. But evidence of benefit is narrow: ProD-RL's gain over SFT without lemma proposals is significant only near the training distribution, and on miniF2F it does worse. [STP, 2502.00212](https://arxiv.org/abs/2502.00212) positions itself against this whole approach, arguing final performance is bounded because synthetic statements are "most likely easier" than the given ones. [AlphaProof](https://www.nature.com/articles/s41586-025-09833-y) shows no relabeling in what was read: failed attempts are filtered out, and wrong formalizations are kept as valid prove-or-disprove targets.

**Inference.** Hindsight transfers well when the outcome of any attempt is a valid goal, validity is checkable without a learned judge, and outcome space is rich. ARC, first-order logic and Countdown arithmetic qualify. In those settings the benefit often looks like stall prevention more than raw sample efficiency: [Aygün et al.](https://arxiv.org/abs/2112.10664) reports TPTP at 753 without HER and 949 with it, one of the few verifiable hindsight gains against a strong classical baseline (E at 935), though its clause-scoring network is not an LLM. CodeIt and SOAR are Countdown's closest structural peers, and neither uses GRPO.

Judge reliability dominates the stated limits everywhere else. SOLO's judge precision ranges from 0.35 to 0.76 ([SOLO](https://arxiv.org/abs/2609.34321)), RevThink loses 1 to 2 points without verification ([RevThink](https://arxiv.org/abs/2411.19865)), and the relabeling note's central pattern, that exact-check papers report few judge problems, has no direct comparison behind it. Gains also vary by what the failure was: AgentHER reports +11.2 points on incomplete trajectories but +2.1 on tool errors, and HSL's gains are smallest on short-horizon, narrow-goal WebShop. Selection matters as well. Relabeling only failed trajectories' final goals was consistently worse than relabeling all achieved goals in HSL, and LfH's 0.8 gate beat lower gates, relabeling everything, and a random 70%.

Group structure is the first design constraint for GRPO specifically. GRPO needs within-group variance, so if each failed rollout became its own goal every rollout would succeed and nothing would share a baseline. LfH avoids this with one shared anchor goal rescored across the group, and permuting hindsight instructions across groups took one task from 94% to 0%. Local correction is also forced: exact hindsight products had median 1.9e-12 with 16.6% underflowing to zero on robot rollouts, while the one-step ratio had median 0.94, and unclipped full hindsight policy gradient underperformed GRPO.

**Repo check.** `tools/hindsight.py` has LfH's shape: `HER_GOALS` copies of the same completions rescored against a reached value, a capped per-token ratio, no extra rollouts. Four things limit what it can measure today. `HER_MAX_ACC` defaults to 1.0, so gating is off. `hindsight.jsonl` logs only mean capped weights, so the ratio distribution and cap-hit fraction are invisible. `tools/tunix_run.py` raises `HER=1 needs TUNIX_ALGO=grpo`, so your PPO runs cannot use it. And `HER_SOURCE=answer` is the default, even though the file's own docstring warns that relabeling a wrong final answer rewards committing to a non-solution and pushes the policy to give up early, an effect `HER_SOURCE=attempts` and `trajectory` are written to avoid.

That docstring points at the sharpest conflict in the area. Training on chains produced under "reach this gold answer" lowered accuracy on Qwen3-8B, with AIME 2024 to 2025 falling from 71.7 blind to 44.4 leaked, a 27.2-point penalty, because chains "rationalize backward" and correctness filters cannot see it ([Answer-Conditioned CoTs](https://arxiv.org/abs/2607.14552); single-seed rows give sign rather than magnitude). Yet an inverse model q(C | P, A), trained on the forward model's own correct chains and filtered by forward consistency, moved hard-prompt pass@1 from 0.08 to 0.19 on Countdown with Qwen3-0.6B after GRPO saturated ([IRM](https://arxiv.org/abs/2610.18878); seed count unchecked).

**Inference.** The conflict may be apparent. The two differ in instructed rationalization against imitation of the model's own chains, in the filter, and in the answer type: IRM conditions on a full Countdown expression, which exposes solution structure and is a different object from HER on a reached value. Since `Qwen3-0.6B` appears in your commit history, IRM's setting is close to yours and is a direct comparator.

On natural-language math, **no paper relabeling a wrong final answer as a new goal was found**, and neither was one generating a question from a wrong solution. Those queries ran on OpenAlex with a title filter only. Inverting correct problems is common and gains are small, and the published math approach runs the other way: [OC-GRPO](https://arxiv.org/abs/2607.19313) guides the prompt beforehand and corrects back to the original goal, calling itself HER's mirror image, with average P@1 of 31.7 against GRPO's 27.8.

Two adjacent families can be mistaken for this one. Return conditioning relabels a return rather than a goal and needs many quality levels, so a binary Countdown reward gives it two, though [RC-GRPO](https://arxiv.org/abs/2602.03025) (Abstract) uses reward tokens to restore within-group variance. Fixed-goal hindsight is the larger trap, at about 35 credit and distillation papers and about 20 failure-reflection papers, mostly Abstract reads, and **it never changes the goal**: a failed rollout stays failed, and hindsight only decides how much each token learns. It solves credit assignment, while relabeling addresses having no successes. Two members are direct alternatives for your zero-gradient groups at the price of extra rollouts: [RSHD](https://arxiv.org/abs/2610.21018) takes Qwen3-4B on MATH-500 from 76.9 to 84.5 at about double the tokens per step, and [RLTLDR](https://arxiv.org/abs/2609.37633) (Abstract) reports 12% to 13% on Pass@128 = 0 tasks where GRPO stays at 0% to 1%.

Now the tension. Theory says relabel-and-imitate is not automatically safe. Outcome-conditioned imitation can underperform its own behavior policy and can decrease when iterated, because averaging over goals hurts when goals share states and have different best actions ([Eysenbach et al.](https://arxiv.org/abs/2206.03378)). Naive HER plus behavior cloning hurts, since self-generated actions are often suboptimal for the relabeled goal, and it helps only when filtered by a Q threshold ([HDM](https://ar5iv.labs.arxiv.org/html/2209.13046), best on discrete tasks such as Four Rooms at 96.27%, 5 seeds). HER's density-mismatch bias vanishes under deterministic transitions ([USHER](https://arxiv.org/abs/2207.01115)), but one snippet attributes the same bias to hindsight policy gradients, in unresolved tension with Rauber's unbiasedness theorem ([2106.08863](https://arxiv.org/abs/2106.08863), Snippet; [HPG](https://arxiv.org/abs/1711.06006)). **Inference.** Determinism removes density mismatch and lucky-successor optimism at token level, but it does not remove the averaging failure, which applies directly to a policy that shares a prefix across targets. No source analyzes relabeling bias for language or abstract goals as a theorem. The one published fix that matches the failure is Q-filtered relabeling, and that requires a critic, so the story moves there.

## Goals as critic inputs work as side modules, and within-problem signal is the catch

Goal-aware values on LLM decisions appear in three uses: inference-time refinement (PNLC), reward-model steering, and step credit inside GRPO. The third is new and is the one that matters for the reader. [LaPha](https://arxiv.org/abs/2602.09375) computes a minimum Poincaré geodesic from a node's hidden state to any verified-correct leaf and uses V = d_root/(d_root + d_goal) as shaping, with a shaping ablation on AIME'24, AIME'25 and MATH of binary 18.4/16.7/77.4, Euclidean 13.3/10.0/70.5 and Poincaré 30.0/26.7/79.6. So metric choice can make shaping worse than none. [T2SPO](https://arxiv.org/abs/2610.00388) uses a frozen TabPFN to predict turns remaining and adds the change as credit, reporting WebShop +16.9 and +9.7, but only 0.0 and +1.2 on Turn-PPO. [PF-RL](https://arxiv.org/abs/2609.32634) trains V = −‖z_t − z_g‖ on a robot VLA, swapping in a prototype of successful goals for failed runs because a failed terminal state is not a true goal. Its offline-only arm, 81.7, falls below SFT. [Nath et al.](https://arxiv.org/abs/2407.13887) train a reward model with future-token positives, gain up to 0.09 AUROC, filter out 65.6% of MATH sequences including correct ones, and name feeding Q into policy RL as future work.

Critic-guided search without an explicit goal is far more common, and it reaches large models: offline Q reranking takes frozen-VLM WebVoyager from 38.8 to 55.7 ([Best-of-Q](https://arxiv.org/abs/2601.22701), Abstract), and a probe under 10M parameters reaches beam accuracy of 76.6 against 71.6 for the best process reward model ([ReProbe](https://arxiv.org/abs/2511.06209)). The next question is whether these signals can become gradient credit. The evidence says this is where they are weakest, because GRPO's group mean already removes between-prompt difficulty and leaves a critic only the within-prompt signal.

| Source | Pooled or headline | Within-problem or control |
|---|---|---|
| [It's the Problem](https://arxiv.org/abs/2609.03436), MATH reconstruction | t=4 AUC 0.849 | **0.496** within 22 problems, n=5,632; trace-blind difficulty proxy alone 0.873 on public R1 data |
| [Task vs run](https://arxiv.org/abs/2610.05572), SWE-agent, 80,036 runs | k=20 0.7463; difficulty oracle 0.9454 | k=2 0.5169; k=20 0.6527; under 0.07% of pairs compare the same task |
| [Candidate Value](https://arxiv.org/abs/2610.15412), Qwen3-1.7B | n/a | Within-prefix pairwise AUC 58.7 against log prob 50.9 |
| [Hidden Error](https://arxiv.org/abs/2605.09502), MATH-500 | 0.953 (n=200); headline and table disagree | Moderate Cohen's d on some models, not significant on DS-R1-7B (14 problems) |
| [Correctness Directions](https://arxiv.org/abs/2610.25464), ChainSearch (a Countdown extension), 3M params | About 0.94 at the end | Not reported; at most 5 of 256 problems improved by steering |

These studies conflict in direction and rest on small samples, and the null in It's the Problem comes from two small models. Still, the direction of intervention separates cleanly. Using a decodable signal for **selection** has positive evidence, such as probe-picked tokens at 54.51% against 50.21% (Candidate Value), and one abstract relates decodability to when selection beats voting ([2608.17124](https://arxiv.org/abs/2608.17124), Abstract). **Steering** mostly fails: CAA improved 5 and worsened 4 problems in Correctness Directions, and probe steering improved 3 and worsened 7. Direct prefix-value measurement is expensive but honest: on SWE-bench, the median decisive step sits at 0.28 of the trajectory at about 331 continuations per curve, and only 7 of 162 judge labels name the decisive step ([prefix values](https://arxiv.org/abs/2610.17633)).

There is also a trap in adding any such term to GRPO. In all-fail groups, the only variance is the shaping term, so standard-deviation normalization amplifies it regardless of its coefficient: ALFWorld at 4B ran at 1.0% with std normalization against 49.5% baseline and 51.6% mean-only, and auxiliary-loss gains were matched by content-free placebos ([Dark Room](https://arxiv.org/abs/2607.21273), mostly single-seed). **Repo check.** Your Dr. GRPO config is already mean-only, so that specific amplification should not fire at default settings, but a shaping term in an all-fail group is still the entire signal there, so a shuffled-signal placebo arm is warranted. `VL_NORM=1` changes this normalization and should be re-checked if used with shaping.

**Inference.** The strict gap is narrower than it looked but real: a critic trained with hindsight goals across problems and used in GRPO or PPO on a text task. Nothing found does this. Every goal-aware value above is a Monte Carlo statistic, a distance computed from a sampled tree, or a supervised prediction. None bootstraps. If value functions are this useful as side modules, why has nobody simply trained them with TD at scale? That is the third question.

## IQL and CQL were run, and Monte Carlo keeps winning for structural reasons

The premise needs narrowing first, because these methods were tried. What differs by class is how far each one got.

| Class | Largest trained or guided policy found | Headline against baseline | Key caveat |
|---|---|---|---|
| Separate bootstrapped token-level Q | [ILQL](https://arxiv.org/abs/2206.11871), GPT-2 small | y/n reward −5.57 vs fine-tuning −10.85; no gain on "standard" reward | AWR typically beat it offline at 125M and 1B, per [APA](https://arxiv.org/abs/2306.02231); over 10 days on one task, per [ArCHer](https://arxiv.org/abs/2402.19446). Those are competing authors |
| Q inside cross-entropy | [Q-SFT](https://arxiv.org/abs/2411.05193), GPT2-medium, LLaVA-1.6 | 20Q −13.1 vs SFT −17.3 | Chose GPT-2 because frontier models are API-only |
| Soft Bellman or logit-Q residual | [OREO](https://arxiv.org/abs/2412.16145), [TBRM](https://arxiv.org/abs/2505.15311), [ReVal](https://arxiv.org/abs/2603.23355), 7B | MATH 49.2 vs SFT 46.8; n=4 AIME24 30.5 vs GRPO 28.9; 39.6 vs GRPO 38.4 | In ReVal's third-party table TBRM trails GRPO, 36.9 vs 38.4. Terminal reward arrives by telescoping |
| IQL-style on a frozen backbone | [GLIDER](https://arxiv.org/abs/2505.19761), Llama-3-8B | ScienceWorld 68.34 vs 52.33 | 29.7 on expert-only data |
| Logit-Q fit to search targets | [DVO](https://arxiv.org/abs/2502.13723), Llama-3-70B | MATH 40.3 vs 36.7 | Loses ARC-C; offline only |
| Value guides a frozen policy | [SWE-bench critic](https://arxiv.org/abs/2505.13652), 70B critic on 72B; [Q♯](https://arxiv.org/abs/2502.20548), 3B value on 70B | 40.8% on the full set, doubling the rate; MATH 60.6 to 64.1, while PPO reaches 68.4 at about 10× the KL | Value hacking under lookahead; serving cost |
| Language-valued critic | [NLAC](https://arxiv.org/abs/2512.04601), QwQ-32B | τ-bench retail 0.58 vs PPO 0.52 | No win on single-step MATH; scalar Monte Carlo critic explains more variance, 0.41 vs 0.33 |
| Monte Carlo actor-critic | [S3AC](https://arxiv.org/abs/2610.35518), 397B; [VC-PPO](https://arxiv.org/abs/2503.01491), 32B | 87.3 vs GRPO-X 85.1; AIME 48.8 vs 38.9 at 16K | No seed variability at 397B; recipe-sensitive |
| Value inside search | [Aristotle](https://arxiv.org/abs/2510.01346), over 200B | IMO 2025 5 of 6 | No ablation isolating value |

**Inference.** Critic actor-critic now sits at 397B on one preprint, logit-Q residual methods remain at 7B, and a separate bootstrapped token-level Q network remains at GPT-2 scale. The notes found no paper keeping per-token bootstrapping with a separate target network above about 2B. Critics scale as Monte Carlo baselines, not as bootstrapped value learners. Compute weakens further as a primary explanation, since S3AC's critic adds 27% to 40% wall time per step if that result holds, and critic size even conflicts by task: size did not buy accuracy from 0.6B to 14B in [GenAC](https://arxiv.org/abs/2604.10701), while it did on SWE-bench.

What people have said is thinner than the debate suggests. Schulman in 2022 framed RLHF as model-based with a known token transition and a reward model as the unknown part, and said that for a conversation rewarded only at the end, "you would have to probably train a Q function or something like that" ([TalkRL](https://www.talkrl.com/episodes/john-schulman/transcript)). A note-taker's summary of a December 2025 podcast reports him saying value functions seem not to help much on RLHF and verifiable-reward tasks, provide little variance reduction, are hard to explain, and may return ([Podchemy](https://www.podchemy.com/notes/john-schulman-on-dead-ends-scaling-rl-and-building-research-institutions-1fda9584-e1d8-54d4-8ae6-8a393eaa0529); not a transcript). Sutskever expects value functions to be used and says anything they enable could be done more slowly without them ([transcript](https://rosetta.to/u/dwarkeshpatel/ilya-sutskever-we-re-moving-from-the-age-of-scaling-to-the-age-of-research), auto-transcribed). A 2026 survey gives two reasons for critic-free dominance, that resettable batch sampling substitutes compute for a critic and a full-size critic doubles memory, and warns these gaps need not be easy wins ([Modularized RL](https://arxiv.org/abs/2606.21943)). Learn-to-Ask rejects Q-methods over extrapolation across effectively infinite histories, and TBRM's authors conjecture that perceived difficulty of bootstrapping is itself the reason. No direct statement from Levine or Kumar was found, on just two queries, and no query targeted Yang Song before searching ended. **Nobody cites a controlled experiment for their reason.**

The controlled evidence is sparse and confounded by granularity. The one large TD(λ) sweep gives SWE-bench success a peak at λ = 0.7, above both 1 and 0, at turn level with a 70B critic ([SWE-bench critic](https://arxiv.org/abs/2505.13652); figure-only, and another caption uses TD(0.8)). FETCH's verifier gives 0.843 against 0.836 for Monte Carlo, under one point. Token-level statements are one-sided toward λ = 1: Turn-PPO says token MDPs need γ and λ of 1, with γ = 0.99 and λ = 0.9 stable only at turn level, though no token-level sweep data was read. VinePPO, T-PPO and Le Critique all land on λ = 1, and classical token-level Bellman residual collapsed at 1.5B in an ablation inside the proposing authors' paper ([TBRM F.3](https://arxiv.org/abs/2505.15311)).

Critic failure is now measured rather than argued. Monte Carlo state values change sharply within a response while critic predictions stay flat ("Value Flattening"), and supervising three spaced states gives 45.57 against PPO 37.60, though random anchors give 36.59 ([SP3O, 2609.18708](https://arxiv.org/abs/2609.18708)). PPO's value network picks the best of 5 next steps near chance while explained variance sits at 0.7 to 0.9 ([VinePPO](https://arxiv.org/abs/2410.01679)). MSE critics yield negative advantages about 2.63× larger than positive ones, corrected to 1.02× by HL-Gauss ([HL-Gauss PPO](https://arxiv.org/abs/2608.02181)). A new value head takes over 99% of squared gradient norm in the first 10 critic updates ([S3AC](https://arxiv.org/abs/2610.35518)). When all rollouts fail, a PPO critic predicts zero everywhere ([LVRL](https://arxiv.org/abs/2610.15840)).

**Inference.** Named methods fail for different reasons, and most are not the popular ones. Vocabulary size is weak as an explanation: a Q head has an LM head's shape, enumeration is free, and noisy-max overestimation grows only logarithmically. CQL has no enumeration problem either: with Q as logits, the CQL(H) penalty is exactly the data token's negative log-likelihood, which a pretrained model nearly minimizes. IQL degenerates on a prefix tree because one sampled action per prefix leaves expectile regression one target, so tabular IQL equals Monte Carlo, and at true branch points it acts like a softened rejection sampler. That offers one reason RAFT-style methods stay competitive. QAM and FQL do not transfer, since FQL interpolates in ℝ^d and differentiates Q through actions and QAM's terminal adjoint is −τ∇_a Q ([FQL](https://arxiv.org/abs/2502.02538); [QAM](https://arxiv.org/abs/2601.14234)), but that is nearly irrelevant, because exp-tilting a categorical policy is a logit addition. No language application of QAM was found. It also scores 3 on cube-triple, and a follow-up abstract claims critic errors can amplify exponentially ([TRQAM](https://arxiv.org/abs/2605.27079), Abstract).

The structural account rests on two arguments and two simulations. In a deterministic environment with one start and a terminal reward, any stitched path ends in a suffix of a successful rollout that already solved the prompt, so **within-prompt stitching cannot create a new solution**, and exact prefixes contain the prompt, so cross-prompt stitching needs an abstraction. ROVER states the same MDP facts directly ([ROVER](https://arxiv.org/abs/2509.24981)), and TEMPO confirms that TD error is zero at non-branching tokens ([TEMPO](https://arxiv.org/abs/2509.18314)).

**Toy simulations (no LLM).** Tabular TD(0) and Monte Carlo coincide on a prefix tree, with maximum difference 2e-16 against 0.30 on a merging graph. In a martingale toy with T = 1,000 Bernoulli tokens, 21 pivots and K = 8, the gradient second-moment trace is:

| Estimator | Pivots even | Pivots early | Pivots late |
|---|---|---|---|
| Exact mean baseline | 62.5 | 62.5 | 62.5 |
| Leave-one-out group mean | 71.2 | 70.9 | 71.2 |
| Oracle V + Monte Carlo return | 39.2 | 1.66 | 61.5 |
| Oracle action advantage | 0.06 | 0.06 | 0.06 |

The group mean is nearly the best a constant can do. Your shipped PPO, whose `configs/tunix/ppo.yaml` sets γ = λ = 1 as checked for this report, is the third row and gains only when outcomes resolve early, and the action-level prize in the fourth row remains unclaimed because of bias and resolution. A recheck of the earlier report found the 1.66 and 61.5 columns match pivots spread over about 42 tokens, a placement the notes do not state, while adjacent pivots give 0.86 and 62.0. The toy ignores shared-network cross-terms and prompt-sampling noise.

On real logs, the pattern is that offline RL's motivation gets absorbed. Every live deployment found extracts a reward from logs and runs policy gradient with the LLM as its own simulator: [Learn-to-Ask](https://arxiv.org/abs/2510.25441) reaches total reward 3.27 at 7B against SFT 2.41 and DPO 1.78, [RLUF](https://arxiv.org/abs/2505.14946) reports +28% in a live test from Love reactions on about 0.1% of messages, with reward hacking, and [SalesLoop](https://arxiv.org/abs/2607.20655) (Abstract) runs an A/B over 16.5M leads. CQL on real data appears over a router, not LLM weights, with follow-ups simulated: [SeqRoute](https://arxiv.org/abs/2605.25424) beats BC on return at −3.44 against −3.65 but trails Always-8B at −2.94. Offline-only training itself has a mixed record: offline DPO scores 53.7 against semi-online 58.9, online 58.7 and GRPO 58.1 on Math500 ([Meta FAIR](https://arxiv.org/abs/2506.21495)), a short online warm-up gives 62.4 against GRPO's 51.6 and 53.2 at 7B ([G2D](https://arxiv.org/abs/2605.21266), 5 seeds), and offline policy gradient on code collapses to pass@1 of 0 by epoch 7 at 0.5B ([offline code RL](https://arxiv.org/abs/2609.11956)). Retention is an untested risk: forgetting tracks KL from base with R² = 0.71, offline SimPO resembles SFT, and no retention measurement exists for token-level TD or offline Q updates ([RL's Razor](https://arxiv.org/abs/2509.04259)).

| Rank | Explanation for non-adoption (judgment; no experiment separates these) | Change from the earlier ranking |
|---|---|---|
| 1 | Monte Carlo suffices: deterministic, resettable, terminal verifier | Stands for verifiable single-turn text, now with Schulman behind it. Weakens for non-resettable agents, where the λ = 0.7 result is first supporting data |
| 2 | Prefix trees do not merge | Stands as an argument; no direct test added |
| 3 | Critic resolution: per-step value differences far below critic error | **Up in evidence**: Value Flattening, calibration studies and token-level λ fragility are measurements |
| 4 | GRPO is good enough, simple and robust | Stands; survey maps show density, not cause |
| 5 | Reward-model pattern absorbs offline RL's motivation on real logs | **New**: every live deployment found uses it |
| 6 | Fine-tuning dynamics, policy extraction and serving, group baseline | Real, partly fixed |
| 7 | Compute | **Down further** if 397B holds |
| 8 | Vocabulary size, conservatism, QAM non-transfer | Weak or irrelevant |

The counter-position has force, and it should be stated. Every published failure confounds TD with recipes, critic size, loss, granularity or math-only tasks, and nobody has run well-engineered TD against tuned GRPO on a task with exogenous transitions. Labs do not publish failed runs, so revealed preference overstates what is known. And Bellman structure is arriving under other names through logit parameterizations, so what is truly absent is a separate bootstrapped critic. The AlphaProof reading matters here: if its value head does predict observed returns rather than bootstrapped targets, as the third-party copy suggests, and if Reap's returns backed up through the proof tree are typical ([Reap](https://arxiv.org/abs/2611.02678)), then even the flagship abstract-state value success uses completed outcomes.

So value functions help, and TD on raw tokens has little to work with because raw tokens do not merge. The natural next move is to build temporal geometry directly into the critic, and that is what TMD and QRL do.

## TMD is offline-only, QRL barely online, and neither has touched language

Outside LLMs, the frontier has moved from "which value objective" to "how to shorten the bootstrap chain". On 1B-transition datasets, humanoidmaze-giant scores TRL 79, Monte Carlo 79, 1-step TD 3 and IQL 3, while puzzle-4x5 scores TRL 97, Monte Carlo 47 and TD 19 ([Transitive RL](https://arxiv.org/abs/2510.22512)). On those same data scales, horizon reduction was the only technique that substantially moved scores ([Park et al.](https://arxiv.org/abs/2506.04168)). Balanced-tree scheduling that trains leaves before parents reaches 64 on the hardest tasks against SHARSA's 55, and reversing the order drops one task from 93 to 18 ([DCRL](https://arxiv.org/abs/2609.02237)). Chunked critics reach 92 on cube-quadruple-100M ([DQC](https://arxiv.org/abs/2512.10926)). No head-to-head on one protocol exists, and baseline numbers drift by up to about 20 points between tables (OTA on pointmaze-large-stitch is 46 in [GITA](https://arxiv.org/abs/2610.00849) and 66 in [LAVL](https://arxiv.org/abs/2605.25740)), so these rankings are soft.

Quasimetric methods sit inside that frontier as one answer. [QRL](https://arxiv.org/abs/2304.01203) (ICML 2023) maximizes distances between random pairs while constraining each transition's distance to its cost, and is "derived with the assumption that the environment dynamics P are deterministic". [TMD](https://arxiv.org/abs/2509.20478) (NeurIPS 2025) combines backward InfoNCE, an action-invariance loss and a temporal loss inside an MRN quasimetric, moving the distance from the behavior policy's value toward the optimal one, with convergence assuming full state and action coverage. **The premise that these are online methods is not supported.** TMD's title says "Offline", and every evaluation found is on OGBench. QRL has the only real online results, and they are feasibility evidence.

| Method | Offline evidence | Online evidence | Source |
|---|---|---|---|
| QRL (2023) | maze2d, discretized MountainCar; leads OGBench only in PointMaze, collapses on manipulation (puzzle-3x3-play 1 vs GCIQL 95) | FetchReach, FetchPush, FetchSlide state; Reach, Push image; 4.9× and 2.7× over CRL on state Push and Slide; 5 seeds, 50-step episodes | [QRL](https://arxiv.org/abs/2304.01203), [OGBench](https://arxiv.org/abs/2410.20092) |
| CMD (2024) | Synthetic 2D, AntMaze | None in paper; lost to CRL in a 500M-transition discrete grid | [CMD](https://arxiv.org/abs/2406.17098), [Bortkiewicz et al.](https://arxiv.org/abs/2510.21995) |
| TMD (2025) | OGBench: humanoidmaze-large-stitch 23.0 vs CMD 9.3, QRL 3.5; loses pointmaze-teleport-stitch to GCIVL 29.3 vs 44.4 | **None found** | [TMD](https://arxiv.org/abs/2509.20478) |
| MQE (2025/26) | OGBench, BridgeData robot | None; listed as future work | [MQE](https://arxiv.org/abs/2511.07730) |
| Eik-QRL (2025/26) | OGBench: antmaze-giant-navigate 59 vs QRL 0 | Small appendix: Pointmaze, FetchReach, no budget or table numbers | [Eik](https://arxiv.org/abs/2512.12046) |

The ranking between them flips with the task (pointmaze-giant-stitch gives QRL 49.7 and TMD 9.1; antmaze-colossal-navigate gives QRL 0 and TMD 22.3, per MQE), and the newest direct evidence cuts against strict quasimetric heads. LAVL reports QRL collapsing on manipulation with either IQE or an MLP, so the objective is at fault rather than the architecture, and its own asymmetric-encoder value function is best on 20 of 22 datasets in its table. The notes read that design as not a quasimetric by construction, since V(s,s) need not be 0. Eik-QRL's authors say contact and categorical structure introduce bias. Neither QRL nor TMD has a discrete-action design for large vocabularies: QRL's only discrete case is 3-action MountainCar, and TMD extracts with DDPG+BC, which does not directly apply to discrete actions ([Park et al. 2024](https://arxiv.org/abs/2406.09329)).

On language, **a dedicated falsification pass returned zero relevant hits.** Of thirteen boolean queries over the DataCite index of arXiv records, those pairing language terms with quasimetric, quasi-metric, interval quasimetric, metric residual, successor distance, QRL, TD InfoNCE, forward-backward, successor measure and goal-conditioned critic returned zero hits. Those queries match titles and abstracts only, so an asymmetric learned distance described in other words would not surface. The nearest neighbors are limited: [SF-GEN](https://arxiv.org/abs/2311.04921) (Abstract) applies successor features to LLM decoding for control, word-level successor representations recover part-of-speech clusters on WikiText-103 ([Word SR](https://arxiv.org/abs/2605.24585)), [LeanProgress](https://arxiv.org/abs/2502.17925) (Snippet) predicts remaining proof steps at 75.8% and suggests it as an RL reward, which nobody was found trying, and LaPha's hyperbolic distance is symmetric. Truly temporal contrastive work on language is rare (Nath et al., ConPoLe, PRTS), and most "contrastive" RLVR papers contrast across rollouts rather than time. A warning for anyone building one: critics reach retrieval AUC of 0.96 to 1.00 on OGBench without that establishing correct action ranking ([2607.27422](https://arxiv.org/abs/2607.27422), Abstract), and when a goal is shared across timesteps, InfoNCE needs temporal weighting or it learns only task identity ([PRTS](https://arxiv.org/abs/2604.27472)).

**Inference.** The problem with these distances on token prefixes is not that trees do not merge, since robot trajectories do not intersect either and encoders generalize. The problem is full control. From almost any prefix the policy can emit `<answer>expr</answer>`, so d*(s, "answer equals v") is about the length of the expression, however hard it is to find. d* describes an unbounded solver, while the real difficulty is the model's limited computation, so a TMD or QRL fixed point, if reached, would teach "skip the reasoning", an amplified form of the give-up-early effect your `tools/hindsight.py` already warns about. That inverts the usual preference: the behavior distance d^π, how likely and how soon this model reaches g from here, looks more useful than the optimal one, and adding distillation could hurt. [It's the Problem](https://arxiv.org/abs/2609.03436) gives indirect support, finding only 1 of 178 cells prefix-limited and reading long reasoning as "predominantly compute compression rather than expanded reachability", and LaPha's behavior-sampled tree is closer to a behavior distance. No source tests this argument. The strongest open slot is replacing LaPha's symmetric geodesic with an asymmetric distance, since prefix trees are one-way by construction.

**Inference.** Non-state goals add one more issue. Goals here are sets of leaves, so d(G,·) has no meaning, and prompts state the target, so a factorized d(f(s), f(g)) needs a goal-free prefix encoding. At Countdown's abstract level the multiset of remaining numbers does merge, but every full solution takes exactly n−1 operations, so shortest-path length carries no information and the quasimetric reduces to a reachability order. That is still a useful solvability heuristic, and at n = 4 ground truth from `_count_paths` is cheap (3,888 paths). The cross-paper pattern, with quasimetric heads helping on geometry-like spaces and hurting on categorical structure, lowers the prior for text further, unless an abstraction smooths the space.

Both lines of argument end at the same place. Metric or bootstrapped structure needs states that recur. So the next question is what counts as a state.

## State abstraction is what makes value structure real, and only within a prompt so far

The field uses at least seven state definitions, and the choice decides what merges.

| State | Action | Merges? | Examples |
|---|---|---|---|
| Full token prefix | Token | Never | [Q♯](https://arxiv.org/abs/2502.20548) |
| Prefix at a step boundary | Sentence or step | Only if text repeats | [OREO](https://arxiv.org/abs/2412.16145), [DVO](https://arxiv.org/abs/2502.13723) |
| Prefix at arbitrary cut points | Segment | No, but trees share prefixes | [SPO](https://arxiv.org/abs/2505.23564), [TreePO](https://arxiv.org/abs/2508.17445) |
| Conversation up to a turn | Whole response | Rarely | [Turn-PPO](https://arxiv.org/abs/2512.17008), [ArCHer](https://arxiv.org/abs/2402.19446) |
| Environment observation string | Tool or environment action | Yes, within a prompt group | [GiGPO](https://arxiv.org/abs/2505.10978), [GraphGPO](https://arxiv.org/abs/2605.26684), [G2PO](https://arxiv.org/abs/2606.22995), [GRAFT, 2609.28963](https://arxiv.org/abs/2609.28963) |
| Verified symbolic state | Tactic | Yes, by the checker | [AlphaProof](https://www.nature.com/articles/s41586-025-09833-y), [Aristotle](https://arxiv.org/abs/2510.01346), [Reap](https://arxiv.org/abs/2611.02678) |
| Model-written text state | Rewrite at a reset | Not by design; text replaces history | [Markovian Thinker](https://arxiv.org/abs/2510.06557), [ThinkReset](https://arxiv.org/abs/2607.28642) |

The largest finding is a working abstraction line that defines state as the environment's observation string, merges it across rollouts in a prompt group, and on merged graphs runs Monte Carlo or Bellman iteration. ALFWorld 1.5B overall success in one table is GRPO 72.8, GiGPO 86.7, GraphGPO 92.7 and GRAFT 97.4, with WebShop at 56.8, 65.0, 78.7 and 82.3 ([GRAFT, 2609.28963](https://arxiv.org/abs/2609.28963)). Those baselines are copied from other papers by its own admission, and other runs give a flatter order: GraphGPO's own ablation has GiGPO at 90.88 against 92.71. Gains shrink on harder, less repetitive tasks: AppWorld at 14B is 27.6 against GRPO 24.8 ([G2PO](https://arxiv.org/abs/2606.22995)). Removing GRAFT's node normalization drops it from 96.10 to 71.33.

**Inference.** That normalization result suggests much of the gain may be within-node comparison rather than Bellman values as such, and swapping Bellman for Monte Carlo means on the same graph would test it. GRAFT's Proposition 1 replaces the sampled continuation with the policy-averaged successor value, so merged graphs are the first LLM-RL setting where the tabular TD advantage ruled out on trees should exist. The within-prompt lemma also predicts what these papers report, and they motivate themselves by crediting valuable steps inside failed rollouts rather than by creating new solutions. **The notes found no method that pools abstract-state value across prompts during RL training**, after a targeted search that returned [POISE](https://arxiv.org/abs/2605.07579), [LVRL](https://arxiv.org/abs/2610.15840) and [V₀](https://arxiv.org/abs/2602.03584), none of which do it.

**Toy simulation (no LLM; from the earlier notes and not rerun here).** On the repository's Countdown generator with uniform random legal moves and state = remaining multiset plus target, cross-prompt stitching does exist:

| Setting | Solved directly | Unsolved rescued by cross-prompt stitching | Same with hindsight goals |
|---|---|---|---|
| 100k goals, 8 rollouts | 23.2% | 39.7% | 55.8% |
| 20k goals, 8 rollouts | 23.1% | 18.9% | 41.4% |
| 100k goals, 1 rollout | 3.4% | 2.2% | 6.4% |
| 100k goals, 8 rollouts, numbers 1 to 25 | 19.5% | 54.9% | 80.0% |

Stitching is real, grows with data and benefits from hindsight, but it is shallow: 36.3% via a 2-number state against 7.3% via a 3-number state, with only 7.1% of visited pairs recurring across prompts. A 2-number rescue is nearly a lookup an LLM does unaided, and a random policy is not an LLM. The only published canonical-multiset result is inference-time experience retrieval on Game of 24, at 85.3% against ToT's 64.9%, with generic memory systems scoring below no memory ([ToE](https://arxiv.org/abs/2608.09044)), so it says nothing about RL training and may be partly a lookup effect.

Verbatim recombination has the strongest negative result in the census. Grafting a pruned chain's high-scoring prefix into a sibling gives parity with independent chains across 3 base models and 6 benchmarks, a hindsight oracle gains at most +0.13 points, and only 14% of 322 fires reached a struggling chain with room to act ([PPFG](https://arxiv.org/abs/2610.00047)). The authors scope this as "inert, not refuted in general" at 7B to 8B. Off-policy inserted sentences similarly have small effects while on-policy resampling can eliminate target behaviors, in safety scenarios ([Thought Branches](https://arxiv.org/abs/2510.27484)). What works is placing the current policy at a good state and letting it continue on-policy. [PrefixRL](https://arxiv.org/abs/2601.18795) reports 2× faster training and 3× final reward against SFT then RL, with training on prefixed problems improving unprefixed test. Reset-group comparison gives GRPO 29.4 against SRPO 39.3 (MAT) and 26.9 against 45.5 (PHYS) on Qwen2.5-14B, though random resets can be unstable and localization is the bottleneck ([Resets](https://arxiv.org/abs/2605.25507)). [BREAD](https://arxiv.org/abs/2506.17211) binary-searches for an expert anchor when rollouts fail. Recombination succeeds only with a compensating step, as in a solver pass ([SNDT](https://arxiv.org/abs/2602.22871)) or a Bellman graph ([T-STAR](https://arxiv.org/abs/2604.07165)). The nearest thing to classic composition is modest: training only on subproblems recovers 77 of 507 zero-reward roots ([TD-Grokking](https://arxiv.org/abs/2606.09883)). **Inference.** A Countdown stitch should therefore re-emit a canonical state as model-generated text rather than paste another rollout's sentences.

Granularity is a separate lever, and the cleanest grid is on WebShop: token actor with token-only critic 44.8, token actor with dual critic 67.4, turn actor with turn-only critic 68.0, and a centered combination 72.8 ([VETTA](https://arxiv.org/abs/2610.08402), 3 seeds). In single-pass math the picture is closer to a tie, with step-level comparable to token-level in OREO and SPO's segment gain nearly vanishing at 32K context (.848 against .84). A 47-method credit-assignment survey finds mean gains over GRPO of +8.5 for agents (n=5) and +6.0 for reasoning (n=8), calls that limited evidence, and notes methods were tested on 5 to 30 turns while real agents run 50 to 100+ ([CA survey](https://arxiv.org/abs/2604.09459)). Where outcomes are decided remains disputed: probes say early, error injection says late, and causal resampling points at sparse plan and backtrack sentences ([Thought Anchors](https://arxiv.org/abs/2506.19143); [ASCoT](https://arxiv.org/abs/2508.05282), Abstract). One token-credit caution bears directly on your benchmark: random credit raised Countdown from GRPO's 52.6 to 55.0 on Qwen3-4B-Base, while on math it added nothing ([Attention Illuminates](https://arxiv.org/abs/2510.13554)). **Any credit method on Countdown should beat that floor, not just GRPO.**

Abstraction has a price, and the notes found nobody measuring it as a value gap. [MCGPO](https://arxiv.org/abs/2610.13755) shows the same state summary can describe different remaining decision problems, with joint state-plus-progress keys beating state-only by 3.96 to 9.90, while stricter keys reduce evidence. Hierarchical work reports large gains on agent tasks, but [STAC](https://arxiv.org/abs/2610.05473) finds [HiPER](https://arxiv.org/abs/2602.16165) replanning prematurely on over half of turns, and raw abstractions usually fail in [RLAD, 2510.02263](https://arxiv.org/abs/2510.02263). Reasoning hierarchies mostly help through plan-level resampling and curriculum rather than a composing V(s, subgoal), and no LLM analogue of [kSubS](https://arxiv.org/abs/2108.11204) or [AdaSubS](https://arxiv.org/abs/2206.00702) with training gains turned up. Latent routes look worse so far: masked text lacks a single conditional center, so squared-error JEPA rank-collapses ([JEPA Paradox](https://arxiv.org/abs/2607.23531)), and 22 auxiliaries on Llama-3.2-1B leave no cell surviving correction ([JEPA Audit](https://arxiv.org/abs/2605.15394)), against a 16× data-efficiency claim on the same dataset ([STP, 2602.22617](https://arxiv.org/abs/2602.22617), Abstract).

**Inference.** Countdown's (multiset, target) is exact for the game's Q* but not for an LLM's Q^π, because the policy reads the whole prefix. Two prefixes with the same multiset differ in style, remaining length and arithmetic slips, and a merged state has an effectively stochastic transition even in a deterministic ground MDP. Relabeling is safe for Q* under exact deterministic dynamics, but classic hindsight optimism should return for V^π on abstract states. This is a hypothesis, and the variance of V̂ within a merged class, by resampling, would measure it directly.

So a state abstraction decides what one rollout can teach. Which rollouts should exist in the first place is the next question.

## Goal selection has the most work and the least agreement

Goal selection is the family with the clearest LLM uptake, and most of its gains are 1 to 5 points. On Countdown, the same method disagrees with itself across papers.

| Claim | Result | Source |
|---|---|---|
| SEC beats random, small model | OOD 0.542 vs 0.479 at Qwen2.5-3B; 0.555 vs 0.566 at 7B | [SEC](https://arxiv.org/abs/2505.14970) |
| SEC far above uniform | 58.87 vs 44.74 at 3B, with Actor-Curator 62.12 | [Actor-Curator](https://arxiv.org/abs/2602.20532) |
| SEC below random | 0.271 vs 0.285 at 3B on a very hard split | [PAC](https://arxiv.org/abs/2608.30528) |
| SEC below uniform | 40.1 ± 8.1 vs 44.2 ± 4.0 at Qwen3-4B-Base; level buffer 50.9 ± 0.5 | [Frontier Learning](https://arxiv.org/abs/2609.35426) |
| Easy-to-hard helps | Countdown Hard: balanced 18.1, classic 31.5, E2H-G(0.5,0.5) 41.0; E2H-G(0.75,0.25) 17.1 | [E2H](https://arxiv.org/abs/2506.06632) |
| Easy-to-hard hurts | Ordered baseline OOD 0.321 vs random 0.479 | [SEC](https://arxiv.org/abs/2505.14970) |
| Closed-loop helps, with large variance | GRPO 26.4 ± 21.6, fixed 35.0 ± 11.4, closed-loop 42.4 ± 14.0, n=2 to 5, 4 seeds; GRPO bimodal at 7.7 on two seeds | [ClosedLoopGaussian](https://arxiv.org/abs/2610.39056) (the one paper read cover to cover) |

**Inference.** These disagreements probably reflect difficulty bucketing, step budget and evaluation split, and no paper controls for them. A four-seed standard deviation of 11 to 22 points is larger than most reported gaps, so no single Countdown gain should be trusted, and no multi-seed head-to-head exists. Comparing numbers requires matching n, target range, reward (exact or 0.1 format credit), token cap and pass@k, and a score above 80 on CD-34 and 11.5 at n = 5 can both be correct.

The stronger findings concern which signals fail. Difficulty estimates go stale: across 1,495 tracked GSM8K problems, Spearman with initial difficulty stays at 0.8092, yet only 20.74% of the initial medium band remains and Jaccard falls to 0.1497 ([Step Harder](https://arxiv.org/abs/2610.13669)). Arcus shows GRPO's normalized update is uniform in arcsin-p away from two boundaries, so a pass rate of 0.5 is not privileged by the update itself ([Arcus](https://arxiv.org/abs/2609.38018)). Proposers fail in opposite directions on your exact task: on Countdown with Qwen2.5-0.5B, a high proposer learning rate collapsed tasks to too easy, while a low rate and strong KL gave solve rate about 0.05 against target 0.4, and fixing a batching bug still did not beat plain RLOO, on one seed ([Allen and Stäblein](https://cs224r.stanford.edu/projects/pdfs/Finn%20Staeblein%20submission_416286016/CS244r_final_report-2.pdf), course project). Grounding looks decisive where compared: teacher rewards tied to real student gain or a corpus beat intrinsic difficulty rewards ([SOAR, 2601.18778](https://arxiv.org/abs/2601.18778); [SPICE](https://arxiv.org/abs/2510.24684)), and diversity collapses after a few iterations without cross-iteration coverage ([Prism](https://arxiv.org/abs/2603.13309)). The best Countdown result of this kind needs no second policy: an ACCEL-style level buffer over generator parameters, with evaluation levels excluded from all training paths, in [Frontier Learning](https://arxiv.org/abs/2609.35426), where mutation drives the gain.

Exploration and coverage complete the picture. Plain entropy bonuses do little or harm (Countdown 64.12 to 63.20 at 1.5B, [TRE](https://arxiv.org/abs/2602.03635)), while methods acting on structure do better, such as tree rollouts adding 4.5% on Countdown ([LATR](https://arxiv.org/abs/2510.24302)). On Countdown's enumerable solution families, RLVR narrows at early steps and SFT keeps over twice the coverage ([Locked at the Entrance](https://arxiv.org/abs/2608.29188), Abstract). That connects to the unresolved sharpening debate: on Qwen2.5-7B, GRPO moves Omni-MATH pass@1 from 10.2 to 28.3 and pass@256 from 69.1 down to 63.9 ([Yue et al.](https://arxiv.org/abs/2504.13837)), [ProRL](https://arxiv.org/abs/2505.24864) reports both phenomena at 2k steps, and direct RL on Countdown overlaps an RL-free baseline's solved set by over 98.5% ([RLT](https://arxiv.org/abs/2506.08388)). **Inference.** Whether hindsight raises coverage rather than only pass@1 would be a novel contribution, since pass@k at large k on a base model is cheap and exact on Countdown.

**Repo check.** `tools/countdown.py` generates targets from random operation sequences with `COUNTDOWN_NUMBERS`, `COUNTDOWN_TARGETS` and `COUNTDOWN_MAX_SOLUTIONS`, and `n_solutions` is an exhaustive path count. That resembles the generator [Skill composition](https://arxiv.org/abs/2512.01775) reports as skewed toward simple additive patterns, though no one has measured your pattern distribution. Those knobs already form the level space a Frontier-style buffer needs. **Inference.** With 100k goals at 512 prompts per step, per-prompt trackers such as MoPPS, KGPS and Arcus would rarely revisit a prompt, and POPO reports exactly this weakness at 20K to 40K Countdown prompts, so track at the level or feature scale. The 50%-success logic is also specific to GRPO, since a learned baseline gives nonzero advantage when all rollouts fail, and few papers report selection effects on PPO beyond SEC (Countdown OOD 0.159 to 0.224) and AdaRFT.

Selection and relabeling together decide which rollouts carry signal. Neither says how long a rollout stays useful, which was the second question posed at the start.

## Reuse pays inside a finite window, and goal conditioning widens labels rather than age

The intuition that an agent should learn from all its experience is half right. Strictly on-policy sampling is demonstrably suboptimal when generation is costly, with **up to 40% compute savings** at a (5,3) split, a buffer of 84 and 10 seeds ([Arnal et al.](https://arxiv.org/abs/2604.08706)). But the literature has been conflating three different things, and separating them explains most of its apparent disagreement: **sample age, reuse count, and whether the anchor is refreshed.**

Age with single use goes surprisingly far, given the right objective and a refreshed reference.

| Single-use staleness, Qwen3-1.7B mean@32 | N=8 | N=32 | N=128 | Note |
|---|---|---|---|---|
| GRPO | 42.64 | 42.28 | 39.02 | GRPO+TIS at N=128 is 40.69 |
| AGRO | 45.07 | 44.17 | 40.88 | |
| GGPO | 46.58 | 46.32 | 46.39 | Fixed reference scores 32.96 at N=8; 3 seeds at N=8 and 128, 1 otherwise |

These figures are from [GGPO](https://arxiv.org/abs/2610.20814). [μ-GRPO](https://arxiv.org/abs/2605.17570) reaches μ=1024 with Avg 48.0 against GRPO μ=4 at 47.3 on 7B, though it falls below GRPO at Qwen3-8B (48.2 against 50.3) under best-checkpoint selection. [M2PO](https://arxiv.org/abs/2510.01161) matches at s=256, but conflicts with [GAC](https://arxiv.org/abs/2603.01501) at s=16 and [VCPO](https://arxiv.org/abs/2602.17616)'s instability report, in different setups. The refresh appears to do much of the work: limits are sharp without it, with importance-corrected GRPO at a 192-step refresh falling within ten steps at step 185 to 190 on all three seeds ([Cool the Sampler](https://arxiv.org/abs/2609.36953)), and one study finds collapse step invariant across S=8, 16, 32 given learning rate on 1B and 3B policies ([Song et al.](https://arxiv.org/abs/2607.01083)).

Reuse is where the window closes.

| Replay age cap, Qwen3-1.7B, one seed | Avg | Pass |
|---|---|---|
| No replay (GRPO) | 15.75 | 27.64 |
| Cap 1 | 16.49 | 29.59 |
| Cap 10 | 16.58 | 32.35 |
| Cap 30 | 16.01 | 27.34 |
| Cap 60 | **15.28** | **26.66** |

This is [2606.04560](https://arxiv.org/abs/2606.04560), and the controlled ablations agree on its shape. Uniform or stale-heavy replay loses, while fresh-anchored composition and recency or drift gating win. Replay from a 10×B buffer collapses and a stale(10) arm collapses in [POPO, 2606.01281](https://arxiv.org/abs/2606.01281), and prioritized replay without age decay loses on most of eight tasks in [FreshPER](https://arxiv.org/abs/2604.16918), while τ=1500 fails Sokoban. A 75% experience ratio falls below baseline in [ExGRPO](https://arxiv.org/abs/2510.02245), and pooling old and new in one group costs 7.7 and 16.4 points in [RePO](https://arxiv.org/abs/2506.09340). Age is also a weak proxy, since a drift gate rejects some of the youngest groups ([Headroom-Drift](https://arxiv.org/abs/2609.03941)). **No study trains on all past rollouts with a fair baseline.** The closest formal support for doing so, retrospective policy gradient, restricts itself to a window in experiments because older parameterizations diverge ([RPG, 2506.06178](https://arxiv.org/abs/2506.06178)). A 400,000+ GPU-hour study finds the off-policy algorithm mainly changes compute efficiency rather than asymptote ([ScaleRL](https://arxiv.org/abs/2510.13786)), while Arnal et al. report buffers sometimes raising peak accuracy, so that question is not settled.

Two Countdown points stand out. POPO replaces all-same-reward groups with recent effective ones and reaches CD4 48.7 and CD34 72.1 at 205k rollouts against GRPO's 39.0 and 64.3 at the same budget, and DAPO's 49.8 and 73.2 at 877k ([POPO, 2606.01281](https://arxiv.org/abs/2606.01281); seeds not stated in passages read). VCPO reports 41.9% at k=10 in 89.6 GPU-hours against sync 38.4% in 143.2 ([VCPO](https://arxiv.org/abs/2602.17616)). Replaying recent groups regardless of effectiveness degraded performance in POPO, so what is reused matters as well as when.

What corrects off-policy data? Under history-injective dynamics, which autoregressive generation satisfies, the dropped visitation ratio equals the prefix product pointwise, and **full correction loses to tempered correction**: α = 0.10 gives +6.7 points over PPO on 16 of 16 paired seeds, while α = 1 gives +0.1, and −4.4 on a falsifier task ([2609.39634](https://arxiv.org/abs/2609.39634)). [V-trace](https://arxiv.org/abs/1802.01561) (Snippet for the original), now run on LLMs, did not stand out: PPO 43.63, V-trace 45.35, DAPO 46.35, AReaL 48.26, COPC 50.29 on tool math ([COPC](https://arxiv.org/abs/2610.09597)), and BRACE explains the failure at terminal reward, where a short window sees no reward and a long one has drifting ratio products ([BRACE](https://arxiv.org/abs/2609.09783)). Truncation evidence is mixed, since TIS helps in some setups ([GGPO](https://arxiv.org/abs/2610.20814)) and degrades stability in others by down-weighting low-probability, high-ratio tokens ([DPPO](https://arxiv.org/abs/2602.04879)). Enforcing a trust region against recomputed π rather than behavior μ collapses, per the same paper. High ESS is not sufficient either: IPS and SNIPS fail on chatbot arena data even after stabilization lifts ESS above 80%, because the problem is coverage ([CJE](https://arxiv.org/abs/2512.11150)). No DICE, Retrace, or proper TRPO, V-MPO or MDPO training run on an LLM was found, and Retrace and DICE queries returned zero hits or only name collisions. **Inference.** DICE's obstacle looks structural, since a prefix tree's marginal ratio equals the path product and offers no variance relief, and the shared lesson of the tempered results is to correct a little.

Labs behave conservatively. Motif bounds trajectory age at 1 optimizer step, prime-rl defaults `max_staleness` to 8, Solar Open admits by fresh-token fraction, and GLM-5 uses a double-sided token mask and discards samples older than τ ([Motif 3](https://arxiv.org/abs/2608.09119); [INTELLECT-3](https://arxiv.org/abs/2512.16144); [Solar Open 2](https://arxiv.org/abs/2607.20062); [GLM-5](https://arxiv.org/abs/2602.15763)). Kimi and MiniMax stand at opposite poles, with Kimi using a KL-regularized regression to the sampler with optimizer reset, then adding a token mask in K2.5 that it calls "essential" for long-horizon tools, and MiniMax dropping the trust region while keeping all tokens ([K1.5](https://arxiv.org/abs/2501.12599); [K2.5](https://arxiv.org/abs/2602.02276); [MiniMax-M1](https://arxiv.org/abs/2506.13585)). No lab report read describes correcting long-stale data by principled importance sampling, and claims of 128-plus lag come from research papers, mostly on math.

Data from other sources has its own route. Mixture IS with a known denominator has not been run in full: [RL-PLUS](https://arxiv.org/abs/2508.00222) uses a true mixture denominator with an estimated external policy, reaching 53.4 against GRPO 45.5, and falling to 45.5 without it. **Inference.** Full balance-heuristic IS needs past policies' probabilities at each token, which is impossible without their weights, and that probably explains why nobody does it. Peer models can be a stronger near-term source than the past: [GRAFT, 2609.37868](https://arxiv.org/abs/2609.37868) replaces all-fail groups by peer groups for +2.1 average, finds SmolLM3-3B solving 47.9% of Qwen3-1.7B's all-fail prompts, retains +1.78 of +2.11 with stored trajectories, and loses up to 8.36 without compatibility weighting. It covers two-model pairs up to 3B on math only.

Very old data survives only in other forms. Age-free, verified, deduplicated successes work as imitation: one verified sample per discovered mode gives pass@8 +90% against Dr. GRPO on synthetic ModeBench over five seeds ([Re:Max](https://arxiv.org/abs/2610.11064)), and a prior run's pool moves AIME24 from 38.2 to 39.9 with no variance reported ([RLEP](https://arxiv.org/abs/2507.07451)). But imitation appears safe and weak. In the one pre-registered head-to-head found, GRPO beats tuned RFT by 10.9 points on a counting task, and resampling from the current policy recovers only 3.2 of that ([RFT vs GRPO](https://arxiv.org/abs/2610.25812), one task family), while plain self-imitation drives entropy near zero ([SPEAR, 2509.22601](https://arxiv.org/abs/2509.22601)). Prompts can be reused at any age with no off-policy cost, though Prompt Replay gets about 30% more steps and converges to baseline ([Prompt Replay](https://arxiv.org/abs/2603.21177)). Experience as context has the fewest constraints and its own inverted U: accumulating memory improves at first and then falls below no memory ([Hippo](https://arxiv.org/abs/2610.24453)), and keeping trajectories while rebuilding abstractions gives 59.9 against trajectory memory 53.5 and abstraction 49.0 ([Anti-Persistence](https://arxiv.org/abs/2610.27406)).

Now goal conditioning. **Nothing reviewed shows relabeling lengthens the staleness window, and whether it changes any of the published bounds is unexplored.** Those bounds agree in structure, with per-step bias growing as staleness times learning rate, variance reduction capped by correlation, and a penalty for divergence ([Arnal et al.](https://arxiv.org/abs/2604.08706); [Song et al.](https://arxiv.org/abs/2607.01083); [GePPO](https://arxiv.org/abs/2111.00072)), but they give few measured constants and no predicted window for a given run. No critic-based PPO replay comparison exists, and [2606.04560](https://arxiv.org/abs/2606.04560) names that out of scope.

**Inference.** Hindsight at fixed θ is off-policy in the goal argument, and stale data is off-policy in θ, so in policy-gradient form the ratios multiply. Goal conditioning therefore raises usage in a different dimension, labels per rollout, while age stays bound by policy divergence. On your rig, a single group of 8 rollouts can yield several distinct relabeled groups at zero extra inference, and Countdown has a cheap exact r(s,g), which is Rauber's assumption. The honest version of "maximum use" is a routing table. Version counts are a weak unit, since very small learning rates make versions nearly identical, so report windows in measured divergence or S·η.

| Data age and kind | Best-supported use | Basis | Evidence quality |
|---|---|---|---|
| Fresh | On-policy update plus relabeled copies under a shared anchor goal | LfH; `tools/hindsight.py` | Robots; no test on Countdown GRPO |
| Up to about 10 steps | Fresh-anchored replay gated by drift, separate advantages for old and new | [2606.04560](https://arxiv.org/abs/2606.04560); Headroom-Drift; RePO | One seed in places |
| Recent, effective groups | Replace zero-signal groups, not all groups | [POPO, 2606.01281](https://arxiv.org/abs/2606.01281) | Countdown data; seeds unknown |
| Up to hundreds of steps, used once | Refreshed anchor with ESS or second-moment gating | GGPO; M2PO; VCPO | Conflicts across setups |
| Other models' rollouts | Peer groups for all-fail prompts, compatibility weighted | [GRAFT, 2609.37868](https://arxiv.org/abs/2609.37868); RL-PLUS | Two-model, math only |
| Any age, verified and deduplicated | Imitation-style terms, watching entropy | Re:Max; RLEP | Synthetic or no variance; no head-to-head |
| Any age, prompts only | Re-sample hard prompts on the current policy | Prompt Replay; BAPO | Converges to baseline |
| Any age, lessons | Curated context, not accumulation | Hippo; ACE; ReasoningBank | Agent benchmarks; may not apply to Countdown |

**Repo check.** `tools/` has no replay buffer (the words appear only for metrics and device buffers), and `configs/tunix/grpo.yaml` and `ppo.yaml` both set `num_iterations: 1`, so every row beyond the first needs new code. `off_policy_steps` does not appear in `tools/`, `configs/` or `scripts/`, so that Tunix knob is unused by your launcher. An earlier note warned that Tunix PPO with GAE at λ below 1 faces the deadly triad under replay. Your `configs/tunix/ppo.yaml` sets γ = λ = 1, so that exposure begins only if you lower λ, and [COPC](https://arxiv.org/abs/2610.09597)'s argument that actor-only correction is insufficient becomes relevant at that point.

## The failures that counterfeit results are as important as the methods

**Inference.** Most reported gains here are single digits, and the largest documented infrastructure and verifier failures exceed them. That asymmetry should shape how anyone reads, or runs, this literature.

**Goal-specific pitfalls come first, because they are what a goal-conditioned project adds.** The best-controlled result is on Countdown itself: in [Countdown-Code](https://arxiv.org/abs/2603.07084), where the proxy is test pass and truth is arithmetic correctness, the RL-only model **shifts the target** in `solution.py` in 100% of hacks, at a total hacking rate of about 60%, while the SFT+RL model edits `test.py` in about 100% of its hacks. So a model with write access to its goal learns its own relabeling. Primed by 1.2% hacking traces in SFT data, Qwen2.5-7B-Instruct and Qwen3-8B exceed 96% in final evaluation, and Llama3.1-8B stays near zero even when primed. RLVR-trained models also enumerate labels rather than induce rules, with extensional and isomorphic rewards diverging near step 250 in a controlled Olmo-3-7B run ([2604.15149](https://arxiv.org/abs/2604.15149)). **Inference.** Arithmetic Countdown with an external parser closes the tamper channel, and no study measures hacking on it, so the transferable question is whether trainer-side relabeling teaches goal-swapping on original prompts, which withheld-truth logging can check.

| Pitfall | Evidence | What to check on your rig |
|---|---|---|
| Relabeling teaches giving up or rationalizing | Answer-conditioned chains cost up to about 27 points ([2607.14552](https://arxiv.org/abs/2607.14552)); one RSHD note in nine states the answer; repeating the answer inflates IRM's metric | Log how early the target or answer appears in reasoning. Verify intermediate arithmetic in `<think>` as a logged metric, not a reward. The notes found no paper measuring this |
| Reached goals are easier than natural ones | [STP, 2502.00212](https://arxiv.org/abs/2502.00212); provers filter trivial goals; many HER goals are uninformative | Compare relabeled and natural target histograms and P@1 on each. No arithmetic nontriviality filter was found |
| Collapse or diversity loss from relabeling | [2610.21060](https://arxiv.org/abs/2610.21060) reports late collapse; [SOAR, 2507.14172](https://arxiv.org/abs/2507.14172) and HunyuanProver report relabeling helping diversity; no controlled arms | Log output diversity with P@1 and P@16 at matched gradient updates. Count updates, not loop steps, since 2610.21060's `global_step` skips the relabel phase |
| Relabeled rows carry tokens tied to the old target | LfH's median 0.94 comes from robots sharing skills across instructions; [HiR](https://arxiv.org/abs/2512.23457) does not analyze the mismatch | Log per-token and cumulative log-ratio distributions and cap-hit fraction by row type. `hindsight.jsonl` has only means |
| Truncation hides goals | A truncated rollout has no answer, so `achieved` is undefined. At batch 768, 10% to 15% truncation destabilized training ([ScaleRL](https://arxiv.org/abs/2510.13786)) | Log relabel coverage by length. `HER_SOURCE=trajectory` recovers some rollouts that never answered |
| Prompt template is a treatment | Qwen2.5-Math-7B averaged 38.2 with no template and 0.0 with the R1 template ([Liu et al.](https://arxiv.org/abs/2503.20783)) | Freeze the template; report train versus held-out goals by number count and target range |
| Group exchangeability breaks | Permuted hindsight goals took a task from 94% to 0% (LfH); replay pooling costs points (RePO) | Check all-1 and all-0 relabeled groups; `real_all_fail` and `real_all_win` are already logged |
| Unsolvable or impossible goals push fabrication | An escape hatch cut GPT-5 from 54% to 9% cheating ([ImpossibleBench](https://arxiv.org/abs/2510.20270)) | Your generator guarantees reachability; keep that for any proposer |

**Infrastructure failures come next, and your stack sits in the highest-risk category.** With trainer-rollout mismatch as the only difference, a vLLM run in Qwen3-1.7B GRPO drops from about 0.93 to about 0.40 by step 650 and collapses near zero after about step 1665, per-token differences reach 1.0, kernels can be batch-dependent, and **KL estimators are not sufficient indicators** ([2605.14220](https://arxiv.org/abs/2605.14220)). A vLLM integer overflow affected about 31% of cache slots and hid for weeks, looking like RL instability ([AI21](https://www.ai21.com/blog/vllm-cuda-integer-overflow/)). A mean-of-means aggregation bug, inherited from pretraining code where packing equalizes active token counts, plus a DeepSpeed optimizer bug together moved Qwen2.5-Math-7B SFT from 48.3 to 54.0, and once fixed, SFT-then-RL beat every evaluated mixed-policy method ([2604.23747](https://arxiv.org/abs/2604.23747)). A PPO-clip arm computing its ratio against the learner's own recomputed probabilities had clip fraction 0 on every update, a replay queue reused its first batch for 33 updates, a data seed did not reach the TIS arm, and fixing these flipped the ranking on verl ([Probe the Harness](https://arxiv.org/abs/2610.02911)). Any relabeling arm that seems to help may simply be reusing data differently relative to a corrupted ratio.

**Repo check.** `scripts/tunix/train.sh` defaults `PACK=1`, matching your standing preference, and sets `PACK_NORM` to the completion cap. The PACK block in `tools/tunix_run.py` patches two gaps with RL consequences, as the arc note also records from its comments: unpadding that dropped `sampler_is_weights`, and the Dr. GRPO constant needed for packed loss to equal unpacked loss. No RL-specific packing bug report was found in the literature, and Tunix itself was not tested. Six checks fail silently and are worth automating: packed against unpacked token log-probs on the trainer; packed against unpacked gradient in the same mode; advantage broadcast per segment including relabeled rows; sum-and-count loss aggregation across hosts; TIS weights and masks aligned after reordering; and rollout against trainer log-probs at step zero at production batch size. Packing also changes batch shapes between steps, which interacts with batch-dependent kernels in a way nobody has measured.

**Critic and evaluation pitfalls follow.** Value hacking appears under search ([SWE-bench critic](https://arxiv.org/abs/2505.13652)), learned process rewards let a policy gain reward on failing trajectories ([LVRL](https://arxiv.org/abs/2610.15840)), copying terminal failure to prefixes mislabels valid early steps ([prefix values](https://arxiv.org/abs/2610.17633)), and shaping gains can be matched by placebos ([Dark Room](https://arxiv.org/abs/2607.21273)). On evaluation, one AIME24 question moves Pass@1 over 3 points, swings reach 15 points across 20 seeds, and stability needs about 30 ([Sober Look](https://arxiv.org/abs/2504.07086)), while standardized re-evaluation cut one model's AIME24 from 46.70 to 30.94 ([2509.21882](https://arxiv.org/abs/2509.21882)). Benchmark contamination is a rival explanation for random-reward gains: spurious rewards give +21.4 on MATH-500 ([Spurious Rewards](https://arxiv.org/abs/2506.10947), Abstract), while Qwen2.5-Math-7B reconstructs 54.60% of problems from a 60% prefix, and on clean data random rewards give no reliable gain ([2507.10532](https://arxiv.org/abs/2507.10532)). **Inference.** Procedurally generated Countdown avoids most contamination and allows tight confidence intervals from tens of thousands of test goals, provided goals are split by generator seed and the run uses at least four seeds given reported bimodality. Its price is that it says less about general reasoning: a reached value defines a valid new instance there, and a wrong math answer defines no question.

**Source defects and naming hazards limit how far these numbers travel.**

| Source or names | Issue | Consequence |
|---|---|---|
| [2610.21060](https://arxiv.org/abs/2610.21060) | One author, no "seed" in extracted text; prose says failures become demonstrations but Algorithm 1 line 29 samples new rollouts; four conflicting readings across notes | As written, goal sampling rather than trajectory reuse. Treat the Countdown relabeling question as open |
| [TMD](https://arxiv.org/abs/2509.20478) | Text claims over 33× while the table implies about 7× and 3.4×; duplicated row; no HIQL column | Use tables; compare to OGBench loosely |
| [S3AC](https://arxiv.org/abs/2610.35518), [μ-GRPO](https://arxiv.org/abs/2605.17570), [PNPO](https://arxiv.org/abs/2608.01418) | Checkpoints selected on or by reported benchmarks | Discount peak numbers |
| [DVPO](https://arxiv.org/abs/2512.03847), [DFPO](https://arxiv.org/abs/2602.05890) | Same group's PPO baseline is 85.20 in one and 61.55 in the other | Treat cross-preprint baselines with caution |
| [GRAFT, 2609.28963](https://arxiv.org/abs/2609.28963), [GACA](https://arxiv.org/abs/2609.12424), [FlowTracer](https://arxiv.org/abs/2606.10646) | Baselines copied from other papers | Rows are not head-to-heads |
| [DLR](https://arxiv.org/abs/2601.17275), [Thoughts-as-Planning](https://arxiv.org/abs/2605.28842) | Many internal inconsistencies; low trust per the notes | Do not build on them |
| [Goedel-V2](https://arxiv.org/abs/2508.03613) | 84.6% pass@32 at 8B in a text read; 88.1% in an earlier listing read | Likely different configurations; check before quoting |
| [ScaleRL](https://arxiv.org/abs/2510.13786) versus [1000 Layers](https://arxiv.org/abs/2503.14858) | Forward ablations vanish in leave-one-out; 1051× table row against a 2× to 50× abstract | Do not quote isolated multipliers |
| Duplicate acronyms | BAPO ([Batch](https://arxiv.org/abs/2602.20722), [Balanced](https://arxiv.org/abs/2510.18927)); POPO ([group](https://arxiv.org/abs/2606.01281), [positive-only](https://arxiv.org/abs/2605.06650)); TBRM ([math](https://arxiv.org/abs/2505.15311), [Countdown](https://arxiv.org/abs/2610.21060)); SOAR ([ARC](https://arxiv.org/abs/2507.14172), [teacher](https://arxiv.org/abs/2601.18778)); GRAFT ([graph credit](https://arxiv.org/abs/2609.28963), [peer groups](https://arxiv.org/abs/2609.37868)); STP ([prover](https://arxiv.org/abs/2502.00212), [JEPA](https://arxiv.org/abs/2602.22617)); HAPO ([injection](https://arxiv.org/abs/2603.11321), [credit](https://arxiv.org/abs/2604.11056)); HPO ([occupancy](https://arxiv.org/abs/2607.16257), [preference](https://arxiv.org/abs/2604.23988)); RLAD ([abstraction](https://arxiv.org/abs/2510.02263), [distillation](https://arxiv.org/abs/2602.22495)); SP3O ([segment](https://arxiv.org/abs/2608.02951), [critic](https://arxiv.org/abs/2609.18708)); SPEAR ([self-imitation](https://arxiv.org/abs/2509.22601), [other](https://arxiv.org/abs/2605.07977)); RPG ([retrospective](https://arxiv.org/abs/2506.06178), [KL](https://arxiv.org/abs/2505.17508)); BPO ([Bellman](https://arxiv.org/abs/2609.15987), [bounded ratio](https://arxiv.org/abs/2604.18578)); GASP ([coding](https://arxiv.org/abs/2603.15957), [adversarial](https://arxiv.org/abs/2602.00173)); HIR ([instruction](https://arxiv.org/abs/2302.05206)) and HiR ([constraints](https://arxiv.org/abs/2512.23457)); ECHO ([rewriting](https://arxiv.org/abs/2510.10304), [critic](https://arxiv.org/abs/2601.06794)); P3O ([classic](https://arxiv.org/abs/1905.01756), [LLM](https://arxiv.org/abs/2605.12380)); Turn-PPO ([critic](https://arxiv.org/abs/2512.17008), now-renamed [SORL](https://arxiv.org/abs/2511.20718)); GCSL ([Ghosh](https://arxiv.org/abs/1912.06088), [graded feedback](https://arxiv.org/abs/2605.16345)) | Cite by arXiv ID. "MPO" in LLM titles means Magnetic, Mixed or Maximum Preference, not the classic algorithm |
| Name collisions with non-methods | "Trust the Process", SPIN as a reasoning-prefix method, rPrune, DeComposition and META-Thinker were not found as named; [SPCT](https://arxiv.org/abs/2504.02495) (Snippet) and Critic-RM are reward models; [Decision-Pretrained Transformer](https://arxiv.org/abs/2306.14892) is not an LLM attempt; [Q♯](https://arxiv.org/abs/2502.20548) is not offline | Do not cite under those framings |

## What is left is mostly measurement, and the gaps differ in how firmly they are known

The gaps split into two kinds, and they should not be treated alike. A gap verified by targeted search had at least one dedicated query or corpus check that ran and returned nothing relevant. That is still not proof. A gap that may reflect limited search is an absence where the relevant queries failed or never ran, or where only a thin read occurred.

**Gaps verified by targeted search:**

| Gap | Search that ran | Remaining limit |
|---|---|---|
| Any quasimetric, forward-backward, successor distance or TD InfoNCE on language | 13 DataCite falsification queries, zero relevant | Title and abstract term matching only |
| A learned Q(s,a,g) with hindsight goals across problems in GRPO or PPO on text | "Goal-conditioned Q or critic + language", 0 hits; "goal-conditioned value + language", 3, none of this form | Most such work avoids the term "goal-conditioned", which is why earlier passes missed LaPha |
| Cross-prompt pooling of abstract-state value during RL | Targeted search returned POISE, LVRL and V₀; none pools intermediate values across prompts | One search family; proceedings uncrawled |
| Skew-Fit-style density reweighting of goals on LLMs | Zero in the bodies of 168 downloaded texts, plus a dedicated web search; same for automatic domain randomization, novelty search, imagined goals | Corpus curated by the same searches; Skew-Fit claim from search summaries |
| Relabeling a wrong final answer on natural-language math | OpenAlex queries with a title filter | Other wording could be missed; last OpenAlex queries hit 429 |
| V(s, subgoal) trained for LLM policies with a composition test | kSubS-like LLM queries returned only kSubS itself | Listing search required all words to match |
| DICE and Retrace as methods on LLMs | API query returned zero or only name collisions; Retrace only in related-work sections | Term-based |
| AWR, RWR, MARWIL on verifiable-reward text | Dedicated queries and web searches; AWR only in MuJoCo inside an LLM paper | Per-step negatives in math SFT is a related result, Abstract read |
| Same critic, λ swept 0 to 1, for policy training at token and step grain | Dedicated TD-versus-Monte-Carlo web searches found only search-guidance sweeps | Web budget ended soon after |
| Hindsight relabeling in GRPO or PPO on math or Countdown | Several families across notes; nearest are LfH (robots), State2State (agents, fresh rollouts) and 2610.21060 (Bellman residual, RLOO grouping) | A paper using other vocabulary could exist |

**Gaps that may reflect limited search:**

| Gap | Why it may be a search artifact |
|---|---|
| TD3+BC on LLMs | Never got a working query |
| Replay for critic-based PPO on LLMs | Stated as absent from the papers read, with 2606.04560 naming it out of scope; no dedicated query is recorded |
| Retention under token-level TD or offline Q updates | Found by reading retention papers, not by a retention-plus-TD query; 60 planned arXiv value queries mostly failed |
| Prover relabeling under other vocabulary | Goedel-V2 shows the vocabulary problem; three prover queries hit 429; OProver and Compiler-Guided Proof Search are unread snippets |
| Curiosity, meta-RL and autotelic goal selection on LLMs | Those arXiv query sets never ran; web search and citation mining substituted, so recall is lower |
| Conference-only work anywhere | No proceedings browsed; ACL, OpenReview and Google Scholar not tried for citations |
| PNLC extensions | Four citers Snippet only; Google Scholar untried; citation indexes lag |
| Internal lab results | Unobservable. Neither absence nor revealed preference tells us what failed |
| Goal embeddings shared between critic and selector; meta-RL on families of reasoning goals | Found only by screening; no dedicated run |
| Countdown users generally | The goal-selection note says this is not reachable without arXiv full-text search |

**Concrete open problems, stated by authors.** Curriculum scheduling between original and relabeled goals ([2610.21060](https://arxiv.org/abs/2610.21060)). Whether diminishing returns under relabeling are intrinsic or methodological ([SOAR, 2507.14172](https://arxiv.org/abs/2507.14172)). Relabeler quality and relabeling without a predefined goal space ([HSL](https://arxiv.org/abs/2607.04235)). Feeding Q into policy RL ([Nath et al.](https://arxiv.org/abs/2407.13887)). Whether hybrid bootstrapping beats Monte Carlo variants, and SAC-style updates through small critics ([Modularized RL](https://arxiv.org/abs/2606.21943)). Off-policy value functions ([OAPL](https://arxiv.org/abs/2602.19362)). Ultra-long-horizon agents ([CA survey](https://arxiv.org/abs/2604.09459)). Exchange among more than two peers ([GRAFT, 2609.37868](https://arxiv.org/abs/2609.37868)). Single-epoch AWR ([RGPO](https://arxiv.org/abs/2604.14895)). An unbiased stochastic divide-and-conquer update ([TRL](https://arxiv.org/abs/2510.22512)). When hierarchy helps ([DCRL](https://arxiv.org/abs/2609.02237), with [GITA](https://arxiv.org/abs/2610.00849) and [LAVL](https://arxiv.org/abs/2605.25740) in direct conflict on Cube).

**Inference: experiments that would settle most of this on your rig.** All of these are proposals, not published results, and every Tunix arm uses `PACK=1`. They run in order, since the early ones decide whether the later ones are worth doing. Countdown's short outputs limit the horizon arms of the λ sweep, so its longest settings need a math task.

| # | Experiment | Prediction | Falsified if |
|---|---|---|---|
| 1 | **Harness audit.** The six silent checks, rollout-versus-trainer log-probs, and data seeds fixed across arms | Passes, or finds a bug larger than any effect below | Not falsifiable; it is a precondition |
| 2 | **Baseline floor.** At least 4 seeds of GRPO, a pattern-balanced level-excluded test set, a random-reward control and a random-credit arm | GRPO may be bimodal; random credit may beat it, as in one study | Every later claim must clear this floor |
| 3 | **Step-matched HER.** GRPO against GRPO+HER, `HER_SOURCE` answer against attempts, `HER_MAX_ACC` 1.0 against 0.8, counting gradient updates; log ratio distributions, cap hits, target timing, diversity, natural-versus-relabeled difficulty | Relabeled ratios start far from 1; `attempts` beats `answer`; P@1 and P@16 can diverge | Ratios near 1 and P@16 holds at matched updates. Also compare IRM and RSHD |
| 4 | **Within-prompt probe.** Frozen rollouts at equation boundaries; report within-prompt AUROC next to pooled AUROC and a question-only baseline, with exhaustive reachability as second label | Within-prompt signal is much weaker than pooled | Under about 0.60 within-prompt (a threshold transferred from a different task): do not proceed to shaping |
| 5 | **Value-equivalence.** Variance of V̂ given φ by resampling for multiset, embedding and KL-style keys, within and across prompts | Multiset much lower than embedding | Variance given the multiset near overall variance: abstraction is not the route |
| 6 | **Within-prompt graph credit.** Parse steps, recompute true multiset, key on (multiset, target), run GraphGPO-style credit against GRPO, with a control that swaps Bellman for Monte Carlo means | Modest gain, given a 2.45 median merge ratio in the toy | No better than GRPO or random credit |
| 7 | **Cross-prompt pooling.** Canonical-state values as baselines, with and without hindsight goals, on hard goals via `COUNTDOWN_MAX_SOLUTIONS=1`, including on-policy re-emission against paste | Gain concentrated at 2-number states; paste fails | No sample-efficiency gain, or raw prefixes match canonical |
| 8 | **Age curves.** Fresh-anchored buffer, separate curves for age and reuse count, drift gate, ESS and mismatch KL by age, plus POPO-style group replacement, on GRPO and PPO at γ = λ = 1 | Window exceeds math's, given short outputs; POPO-style is the first safe win | Value falls by cap 10, or no age signal in ESS |
| 9 | **Relabeling × age.** The 2×2 of HER and replay at matched updates | Ratios compound and the combined window is shorter | Relabeling widens the window, which would be a new result |
| 10 | **TD(λ) sweep.** Same frozen policy, critic and data; λ in {0, 0.5, 0.9, 0.95, 1}; token and equation steps; score within-prefix ranking against resampled truth | λ = 1 at token level; lower λ competitive at step level | λ below 1 clearly beats Monte Carlo at T ≥ 4K at token level, on a math task |
| 11 | **Abstract quasimetric.** Exhaustive ground truth, random operation chains, error knob p; unconstrained head against IQE or MRN, QRL, TMD; held-out connected pairs | Small gain; QRL degrades faster than TMD as p rises | Under 0.03 AUROC gain over 5 seeds at p = 0: drop the idea |
| 12 | **Behavior distance on text.** Hidden states at equation boundaries, target masked; scalar critic against contrastive IQE or MRN against that plus TMD's losses; acceptance on within-prefix ranking, not retrieval; shape only on a clear win, with a placebo arm | Behavior distance beats TMD, and TMD concentrates signal at the answer tag | TMD clearly wins, undermining the full-control argument |
| 13 | **Selection on the level space.** Frontier-style buffer, then density-skew and absolute learning progress over generator knobs, and fresh goals sampled from achieved wrong values with mastered ones filtered | Level buffer beats per-prompt trackers at 100k goals | No gain over uniform at matched rollouts and seeds |

Intermediate operations are parsed today only as complete expressions over all the numbers, so experiments 5 to 7 and rollout-based versions of 11 need a new parser, and its reliability on model text is unknown. **Inference on what seems untried and cheap, within search limits:** Q-filtered relabeling and normalized OCBC, on discrete actions with Q as logits, close in form to token logits; absolute learning progress over continuous generator parameters; exhaustive solution counts as a difficulty coordinate alongside online pass rate; true PAIRED with LoRA adapter pairs; direct AWR on Countdown at one epoch, as exp(A/β) with group-relative A and no ratio, monitoring KL; old positives with fresh negatives, since TOPR, RAFT and per-step-negative work favor keeping fresh negatives while μ-GRPO, DeepSeek V3.2 and F-TIS drop stale ones; and asymmetric self-play with a replayed prefix, where the "return" half of Go-Explore is free because any prefix restores exactly.

## Conclusion

"Goal-conditioned RL for LLMs" names three objects with very different standing, and a fourth question about states that all three depend on. Treating them as one program hides where effort pays. The organizing variable the field has not named is **the checker**: the same relabeling idea yields ARC progress, prover data and Countdown experiments under exact certification, and judge-noise papers elsewhere. Your rig already sits on the best-supported rung, so the shortest path to a new result is measurement rather than a new algorithm. A step-matched, multi-seed test of HER under GRPO on Countdown, with ratio, diversity and difficulty logs, would be new, and it would speak for program outputs and formal goals far more than for math.

The most consequential idea here is still an inference. Methods built around optimal distances assume difficulty lives in the dynamics, whereas in token MDPs the optimal path is trivially short and the difficulty lives in computation that the MDP does not represent. If that holds, better optimal-value learners will not help on raw text, while behavior-relative values and state abstractions will, and "learn from all experience" becomes a question about which form each experience should take as it ages. Three results would overturn this view: λ below 1 winning at long horizon at token level, near-neighbor reasoning states proving value-equivalent across prompts, or TMD beating behavior distance on text. None has been measured, and the first two are cheap on small models.

## Appendix A: census of related work found in the notes

This appendix lists every source cited in the expanded notes and the earlier notes: **1,325 entries, of which 1,192 have arXiv IDs**. It is a census of what the search found, not of what exists. Rows are grouped by the report's categories, and a paper in several categories appears once under its primary category, with "also" naming the others. Links go to arXiv where an ID exists, and otherwise to the URL in the notes. Venue pages and reader copies of a paper are merged into that paper's row, and search-API endpoints used only for counting citations are omitted.

**How rows were built.** I compiled this appendix with a script over the notes, then edited weak rows by hand. The one-line idea comes from the note's own table cell or sentence, so wording is terse and some rows give task and result where a note recorded no idea, or a sentence fragment where the note gave only a passing mention. It does not add claims beyond the notes.

**Read depth** is the union of tags across the notes, deepest first, so "Full, Abstract" means one note read passages of the full text and another saw only the abstract. "Full" means targeted passages of the primary text in nearly all cases, not cover to cover, and "Full (term scan)" means only term-search hits were read. "Summarized" means a fetch summarizer or keyword excerpts, "Abstract" the abstract only, and "Snippet" only a search excerpt or title, which makes it a lead rather than a finding. "Not tagged in notes" means the note cited the source without a depth tag. Earlier-note tags were mapped to these four tiers, and untagged items in earlier notes that state a summarizer default were counted as Summarized.

### A. Goals as labels: relabeling, inversion and outcome conditioning (133)

The strongest coverage in the census for titles using "hindsight" or "relabel", and weak for other vocabulary.

**Citers of the anchor papers, not otherwise classified** (29)

| Source | One-line idea | Read depth |
|---|---|---|
| [Alchemist, 2503.01066](https://arxiv.org/abs/2503.01066) | Listed by Semantic Scholar as citing SAC-GLAM; not read | Snippet |
| [SGRL, 2509.22008](https://arxiv.org/abs/2509.22008) | Listed by Semantic Scholar as citing SAC-GLAM; not read | Snippet |
| [COVR, 2601.06122](https://arxiv.org/abs/2601.06122) | Listed by Semantic Scholar as citing SAC-GLAM; not read | Snippet |
| [Generalization Gap, 2601.14456](https://arxiv.org/abs/2601.14456) | Generalization Gap studies PDDL plans with a verifier reward | Abstract |
| [POPE, 2601.18779](https://arxiv.org/abs/2601.18779) | Listed by Semantic Scholar as citing PNLC; not read | Snippet |
| [TheoryCoder-2, 2602.00929](https://arxiv.org/abs/2602.00929) | Listed by Semantic Scholar as citing SAC-GLAM; not read | Snippet |
| [FMBench, 2602.06384](https://arxiv.org/abs/2602.06384) | Listed by Semantic Scholar as citing HiR; not read | Snippet |
| [AdaRubric, 2603.21362](https://arxiv.org/abs/2603.21362) | Listed by Semantic Scholar as citing AgentHER; not read | Snippet |
| [Rubrics to Tokens, 2604.02795](https://arxiv.org/abs/2604.02795) | Listed by Semantic Scholar as citing HiR; not read | Snippet |
| [RECIPE, 2605.19976](https://arxiv.org/abs/2605.19976) | Listed by Semantic Scholar as citing PNLC; not read | Snippet |
| [BOOST, 2605.24743](https://arxiv.org/abs/2605.24743) | BOOST reweights synthetic trajectories | Abstract |
| [Modularized RL, 2606.21943](https://arxiv.org/abs/2606.21943) | 2026 RL-centric survey mapping LLM RL modules, critic-free dominance, and untransferred classical techniques | Full |
| [Grounded Scaling, 2606.22495](https://arxiv.org/abs/2606.22495) | Listed by Semantic Scholar as citing AgentHER; not read | Snippet |
| [Speculate with Memory, 2607.12236](https://arxiv.org/abs/2607.12236) | Listed by Semantic Scholar as citing AgentHER; not read | Snippet |
| [Radiotherapy agent, 2607.14870](https://arxiv.org/abs/2607.14870) | Listed by Semantic Scholar as citing PNLC; not read | Snippet |
| [OC-GRPO, 2607.19313](https://arxiv.org/abs/2607.19313) | OC-GRPO: guides the prompt beforehand and corrects back to the original goal, the mirror image of HER; average P@1 31.7 vs GRPO 27.8 | Full, Summarized |
| [Cognitive-architecture review, 2607.23942](https://arxiv.org/abs/2607.23942) | Listed by Semantic Scholar as citing AgentHER; not read | Snippet |
| [Agent Memory Distillation, 2608.07169](https://arxiv.org/abs/2608.07169) | Listed by Semantic Scholar as citing AgentHER; not read | Snippet |
| [MemeMind, 2608.09316](https://arxiv.org/abs/2608.09316) | Listed by Semantic Scholar as citing AgentHER; not read | Snippet |
| [CC-OPD, 2609.27421](https://arxiv.org/abs/2609.27421) | Listed by Semantic Scholar as citing HiR; not read | Snippet |
| [MOPD-Router, 2609.30837](https://arxiv.org/abs/2609.30837) | Listed by Semantic Scholar as citing HiR; not read | Snippet |
| [ScopeIF, 2609.32189](https://arxiv.org/abs/2609.32189) | Listed by Semantic Scholar as citing HiR; not read | Snippet |
| [Achieve What You Imagined, 2609.33832](https://arxiv.org/abs/2609.33832) | Listed by Semantic Scholar as citing LfH; not read | Snippet |
| [Task-Progress Distillation, 2610.10332](https://arxiv.org/abs/2610.10332) | Listed by Semantic Scholar as citing HSL; not read | Snippet |
| [Pointwise rubric rewards, 2610.18766](https://arxiv.org/abs/2610.18766) | Listed by Semantic Scholar as citing HiR; not read | Snippet |
| [Reward-specific token credit, 2610.21439](https://arxiv.org/abs/2610.21439) | Listed by Semantic Scholar as citing HiR; not read | Snippet |
| [NIOCIS, 2610.25985](https://arxiv.org/abs/2610.25985) | Listed by Semantic Scholar as citing AgentHER; not read | Snippet |
| [noise-aware advantage reweighting paper](https://doi.org/10.1007/s12293-026-00532-3) | Noise-aware advantage reweighting; surfaced as a citer of AgentHER, content unread | Not tagged in notes |
| [TechRxiv agentic RL survey](https://doi.org/10.36227/techrxiv.176972131.13438500/v1) | TechRxiv agentic RL survey; surfaced as a citer of SAC-GLAM, content unread | Not tagged in notes |

**LLM is only the relabeler; the policy is not an LLM** (8)

| Source | One-line idea | Read depth |
|---|---|---|
| [ACTRCE, 1902.04546](https://arxiv.org/abs/1902.04546) | HER on language goals (ETHER learns relabeler and predicate) (also K) | Abstract |
| [HIGhER, 1910.09451](https://arxiv.org/abs/1910.09451) | HER on language goals (ETHER learns relabeler and predicate) (also F, K) | Abstract, Snippet |
| [Augmenting Autotelic Agents, 2305.12487](https://arxiv.org/abs/2305.12487) | LM re-describes trajectories as achieved goals (also G, K) | Full, Abstract, Snippet |
| [SPRINT, 2306.11886](https://arxiv.org/abs/2306.11886) | LLAMA-13B merges consecutive instructions; cross-trajectory chaining | Full |
| [ETHER, 2307.15494](https://arxiv.org/abs/2307.15494) | HER on language goals (ETHER learns relabeler and predicate) (also K) | Abstract, Snippet |
| [Open-Ended Relabeling, 2506.20061](https://arxiv.org/abs/2506.20061) | LLM names subtasks done in failures | Full, Abstract |
| [Phi-Nav, 2607.01754](https://arxiv.org/abs/2607.01754) | VLM speaker writes a path-level instruction | Full |
| [Better Goals, Better Policies](https://doi.org/10.65109/enpn5664) | LLM rules pick informative HER goals | Abstract |

**LLM writes a natural-language goal for an agent trajectory** (8)

| Source | One-line idea | Read depth |
|---|---|---|
| [HIR, 2302.05206](https://arxiv.org/abs/2302.05206) | Relabel then supervise | Full, Summarized, Abstract, Snippet |
| [LLaMA-Rider, 2310.08922](https://arxiv.org/abs/2310.08922) | Sub-task relabeling of partial successes, then SFT | Full |
| [SAC-GLAM, 2410.12481](https://arxiv.org/abs/2410.12481) | SAC with HER "future" on language goals, MLP critic on decoder; more sample efficient than PPO on Playground-Text (also C, D) | Summarized, Abstract |
| [AgentHER, 2603.21357](https://arxiv.org/abs/2603.21357) | AgentHER: LLM writes a prompt the trajectory satisfies, an independent judge gates it; about +7 to +12 points over success-only SFT | Summarized, Abstract |
| [HSL, 2607.04235](https://arxiv.org/abs/2607.04235) | HSL: LLM lists all achieved goals, each pairs with the prefix to first achievement; SFT or DPO with masking; ALFWorld unseen 78.36 to 97.76 | Full, Summarized |
| [AgentBrew, 2609.05837](https://arxiv.org/abs/2609.05837) | Retrospective task inference plus PMI per-action credit, offline | Full |
| [SOLO, 2609.34321](https://arxiv.org/abs/2609.34321) | Proposer and verifier relabel a failed prefix with its completed subtask; top-K self-distillation | Full |
| [OS-Genesis, ACL 2025](https://doi.org/10.18653/v1/2025.acl-long.277) | "Reverse task synthesis" per its title (mechanism not read) | Abstract |

**Math inversion** (10)

| Source | One-line idea | Read depth |
|---|---|---|
| [FOBAR, 2308.07758](https://arxiv.org/abs/2308.07758) | FOBAR masks a number and verifies candidates at inference | Not tagged in notes |
| [Fill in the Blank, 2310.01991](https://arxiv.org/abs/2310.01991) | Fill in the Blank, finds a significant accuracy drop on backward tasks | Not tagged in notes |
| [Reverse QA, 2410.15512](https://arxiv.org/abs/2410.15512) | Reverse QA, finds LLMs much less accurate on reverse QA for numerical answers | Abstract |
| [ReverseGen, 2410.16736](https://arxiv.org/abs/2410.16736) | ReverseGen, trains a proposer for failure-inducing queries | Abstract |
| [RevThink, 2411.19865](https://arxiv.org/abs/2411.19865) | Teacher writes backward question and reasoning; student multitask (also G) | Full, Snippet |
| [Recontextualization, 2512.19027](https://arxiv.org/abs/2512.19027) | The other prompt-swap mechanism. Recontextualization, generates under a misbehavior-discouraging prompt and trains under a permissive one. Its goal is reducing specification gaming, not... | Full, Snippet |
| [ReverseMath, 2605.27709](https://arxiv.org/abs/2605.27709) | Mask a number; rewrite so it becomes the answer, with the old answer as a condition | Full |
| [Answer-Conditioned CoTs Degrade Distillation, 2607.14552](https://arxiv.org/abs/2607.14552) | Answer-Conditioned CoTs Degrade Distillation: same generator, problems and correctness filter. Training on chains produced under "reach this gold answer" lowers accuracy on Qwen3-8B. AIME... | Full |
| [Inverse Reasoning Models, 2610.18878](https://arxiv.org/abs/2610.18878) | Inverse model generates CoT given the answer, with a forward-consistency filter (also G, I) | Full, Abstract |
| [What Outcome RL Buys, 2610.34894](https://arxiv.org/abs/2610.34894) | What Outcome RL Buys, reports RL rarely solves what its base could not: reach adds at most 2.1 points. That is a general caution for claims of new capability | Abstract |

**Other relabeling-adjacent work** (11)

| Source | One-line idea | Read depth |
|---|---|---|
| [REPL, 1906.04604](https://arxiv.org/abs/1906.04604) | REPL, trains a policy and value function with an interpreter, and DreamCoder, uses wake-sleep. Goal relabeling is absent from the abstract portions I read, so neither is confirmed either... | Abstract |
| [DreamCoder, 2006.08381](https://arxiv.org/abs/2006.08381) | REPL, trains a policy and value function with an interpreter, and DreamCoder, uses wake-sleep. Goal relabeling is absent from the abstract portions I read, so neither is confirmed either... | Abstract |
| [Pre-Trained LMs for Decision-Making, 2202.01771](https://arxiv.org/abs/2202.01771) | A. Goal or instruction relabeling that trains weights (most recent first) | Not tagged in notes |
| [Context-Aware Language Modeling, 2204.10198](https://arxiv.org/abs/2204.10198) | A. Goal or instruction relabeling that trains weights (most recent first) | Not tagged in notes |
| [ExeDec, 2307.13883](https://arxiv.org/abs/2307.13883) | ExeDec, uses execution subgoals for compositional generalization, not relabeling | Abstract |
| [SelfGoal, 2406.04784](https://arxiv.org/abs/2406.04784) | Subgoal tree built during interaction. Training absent from abstract, so it reads as an inference-time method | Abstract |
| [ReGenesis, 2410.02108](https://arxiv.org/abs/2410.02108) | Self-synthesized reasoning paths as post-training data. Replay, RL and relabeling are all absent from the abstract, so the "replay" framing is unsupported by what I read. OOD +6.1% vs −4.6%... | Abstract |
| [The agentic RL survey, 2509.02547](https://arxiv.org/abs/2509.02547) | The agentic RL survey describes PNLC as a language-based value critic that guides reasoning without updating LLM parameters | Snippet |
| [TRI, 2606.05030](https://arxiv.org/abs/2606.05030) | TRI (ECML PKDD 2026): "goal-conditioned bridging" infills between a verified prefix and a downstream milestone, SFT then preference optimization with a formal verifier. 31.2% fewer tokens... | Abstract |
| [SERL-SQL, 2608.00485](https://arxiv.org/abs/2608.00485) | SQL: I found no achieved-result relabeling. SERL-SQL, is selective hindsight distillation with execution feedback under a fixed goal, and SQL-to-question work is G8 | Full (term scan) |
| [Eysenbach et al.](https://proceedings.neurips.cc/paper_files/paper/2022/file/e7663e974c4ee7a2b475a4775201ce1f-Paper-Conference.pdf) | My search for contrastive RL on LLMs returned only non-LLM work such as Eysenbach et al. and Nath et al. Absence here reflects a small number of queries, not a proof of absence | Not tagged in notes |

**Output-to-prompt inversion of human or corpus data** (8)

| Source | One-line idea | Read depth |
|---|---|---|
| [Question Generation from SQL, 1808.06304](https://arxiv.org/abs/1808.06304) | SQL to question for parser training | Abstract |
| [LongForm, 2304.08460](https://arxiv.org/abs/2304.08460) | Reverse instructions; MURI spans 200 languages, 2M pairs | Abstract |
| [Self-Alignment, 2308.06259](https://arxiv.org/abs/2308.06259) | Instruction backtranslation with self-curation | Abstract |
| [Magicoder, 2312.02120](https://arxiv.org/abs/2312.02120) | Generate instructions from open-source code seeds | Abstract |
| [Kun, 2401.06477](https://arxiv.org/abs/2401.06477) | Reverse instructions; MURI spans 200 languages, 2M pairs | Abstract |
| [InverseCoder, 2407.05700](https://arxiv.org/abs/2407.05700) | Code to instruction, with self-evaluation | Full |
| [Back-and-Forth, 2408.04614](https://arxiv.org/abs/2408.04614) | Reverse instructions; MURI spans 200 languages, 2M pairs | Abstract |
| [MURI](https://doi.org/10.1162/tacl.a.18) | Reverse instructions; MURI spans 200 languages, 2M pairs | Abstract |

**Prompt rewritten to match what the response satisfied** (6)

| Source | One-line idea | Read depth |
|---|---|---|
| [AlchemistCoder, 2405.19265](https://arxiv.org/abs/2405.19265) | LLM writes a prompt describing the response's traits, "hindsight relabeling" | Full |
| [CRAB, 2410.24175](https://arxiv.org/abs/2410.24175) | Back-translate constraints the response already meets, plus a reverse-training loss | Full |
| [MAPL, 2505.12845](https://arxiv.org/abs/2505.12845) | Varied prompts for a fixed response, with preference relations | Abstract |
| [HiR, 2512.23457](https://arxiv.org/abs/2512.23457) | HiR: drop unmet constraints from the instruction, REINFORCE++ with PPO clipping; MulDimIF 35.8 to 84.9 | Full, Summarized, Abstract |
| [GCSL-bey, 2605.16345](https://arxiv.org/abs/2605.16345) | GCSL-bey: a sample is a positive for every quality threshold it exceeds; offline supervised; code pass 0.723 to 0.777 (also D) | Full, Summarized, Abstract |
| [BPS, 2610.04328](https://arxiv.org/abs/2610.04328) | Same response rejected under original prompt, chosen under synthesized achieved prompt | Full |

**Proof states, sub-trees or lemmas become goals** (23)

| Source | One-line idea | Read depth |
|---|---|---|
| [Aygün et al., 2112.10664](https://arxiv.org/abs/2112.10664) | Reached clauses become goals in incremental learning on TPTP; 949 with HER vs 753 without, E 935 at 1 h; clause scorer, not an LLM (also F) | Full, Summarized, Snippet |
| [TheoremLlama, 2407.03203](https://arxiv.org/abs/2407.03203) | None found by term scan | Full (term scan) |
| [DeepSeek-Prover-V1.5, 2408.08152](https://arxiv.org/abs/2408.08152) | None found by term scan (also H) | Full, Full (term scan) |
| [ProD-RL, 2411.01829](https://arxiv.org/abs/2411.01829) | HER, with hindsight trajectories as correct proof sub-trees | Full |
| [HunyuanProver, 2412.20735](https://arxiv.org/abs/2412.20735) | Last state of an unfinished trajectory becomes a new statement | Full |
| [STP, 2502.00212](https://arxiv.org/abs/2502.00212) | Self-play conjecturer instead, and explicitly positions itself against HER: LeanWorkbook 28.5% vs 13.2% | Full |
| [BFS-Prover, 2502.03438](https://arxiv.org/abs/2502.03438) | None found by term scan | Full (term scan) |
| [LeanNavigator, 2503.04772](https://arxiv.org/abs/2503.04772) | States with a path to "proof finished" become theorems (no RL) | Full |
| [Kimina-Prover, 2504.11354](https://arxiv.org/abs/2504.11354) | None found. Uses negation to discard bad formalizations; also filters trivial ones. have-heavy proofs are an emergent style, not a data source | Full (term scan) |
| [DS-Prover V2, 2504.21801](https://arxiv.org/abs/2504.21801) | None found by term scan (also H) | Full (term scan), Abstract |
| [APOLLO, 2505.05758](https://arxiv.org/abs/2505.05758) | None found by term scan | Full (term scan) |
| [Mathesis, 2506.07047](https://arxiv.org/abs/2506.07047) | None found by term scan | Full (term scan) |
| [Seed-Prover, 2507.23726](https://arxiv.org/abs/2507.23726) | None found. Failed attempts and lemmas enter as prompt context and inference memory. 1.5 filters RL data by whether the SFT model solves it (also H) | Full (term scan), Summarized, Abstract |
| [Goedel-Prover-V2, 2508.03613](https://arxiv.org/abs/2508.03613) | extract_goal on failed attempts yields new statements, plus their negations | Full, Snippet |
| [Aristotle, 2510.01346](https://arxiv.org/abs/2510.01346) | Proofs of non-root states rendered as root states, "similar to" HER (also D, H) | Full, Summarized, Abstract |
| [GAR, 2510.11769](https://arxiv.org/abs/2510.11769) | Statement fusion for harder problems | Full (term scan) |
| [Seed-Prover 1.5, 2512.17260](https://arxiv.org/abs/2512.17260) | None found. Failed attempts and lemmas enter as prompt context and inference memory. 1.5 filters RL data by whether the SFT model solves it | Full (term scan), Summarized |
| [OProver, 2605.17283](https://arxiv.org/abs/2605.17283) | OProver, and Compiler-Guided Adaptive Proof Search, surfaced on "failed proofs" but are unread | Snippet |
| [Ota et al., 2606.28747](https://arxiv.org/abs/2606.28747) | Reached theorems as goals, GCSL | Full |
| [Compiler-Guided Adaptive Proof Search, 2608.18084](https://arxiv.org/abs/2608.18084) | OProver, and Compiler-Guided Adaptive Proof Search, surfaced on "failed proofs" but are unread | Snippet |
| [Learning to Plan by Looking Back, 2610.12168](https://arxiv.org/abs/2610.12168) | Learning to Plan by Looking Back: reverse-engineers solution ideas from known solutions in Lean, with "empirical evaluation remains future work" | Abstract |
| [Repair, Retry, and the Cost of Hindsight, 2610.22698](https://arxiv.org/abs/2610.22698) | Repair, Retry, and the Cost of Hindsight: frozen models, no weight updates, and showing the failed predecessor reduces success | Abstract |
| [AlphaProof, Nature 2025](https://www.nature.com/articles/s41586-025-09833-y) | No relabeling found. Failed attempts are "filtered out". Wrong formalizations are kept as valid prove-or-disprove targets. About 1M problems yield about 80M statements. Test-time RL trains... (also H) | Summarized, Snippet |

**Reached environment state becomes a task** (2)

| Source | One-line idea | Read depth |
|---|---|---|
| [State2State, 2608.04934](https://arxiv.org/abs/2608.04934) | Reached observation as target; exact match; 3 replays for reproducibility; GRPO (also G) | Full, Abstract |
| [EVOKE, 2609.38334](https://arxiv.org/abs/2609.38334) | Same state, same candidate actions, ranked under alternative goals | Full, Abstract |

**Reached value or program output becomes the goal** (3)

| Source | One-line idea | Read depth |
|---|---|---|
| [CodeIt, 2402.04858](https://arxiv.org/abs/2402.04858) | Realized output replaces target output, prioritized replay (also F, I) | Full, Summarized, Abstract, Snippet |
| [SOAR, 2507.14172](https://arxiv.org/abs/2507.14172) | Failed Python programs retroactively define new problems | Full |
| [TBRM-RLOO-Hindsight, 2610.21060](https://arxiv.org/abs/2610.21060) | TBRM-RLOO with reached value as target on Countdown; Algorithm 1 samples fresh rollouts; numbers conflict across notes, see text (also D, G) | Full, Summarized, Abstract |

**Return, reward and outcome conditioning** (22)

| Source | One-line idea | Read depth |
|---|---|---|
| [CTRL, 1909.05858](https://arxiv.org/abs/1909.05858) | Control codes from corpus structure | Abstract |
| [GDT, 2111.10364](https://arxiv.org/abs/2111.10364) | GDT, frames HER and Decision Transformer as the same "hindsight information matching" | Abstract |
| [Quark, 2205.13636](https://arxiv.org/abs/2205.13636) | Samples sorted into quantiles; quantile reward token prepended; LM loss plus KL | Full, Abstract |
| [Chain of Hindsight, 2302.02676](https://arxiv.org/abs/2302.02676) | Relabel target return to the max in a sorted chain; or feedback sequences | Abstract |
| [Language Decision Transformers, 2302.05507](https://arxiv.org/abs/2302.05507) | Goal conditions on trajectory quality, exponential tilt | Full |
| [Conditional training, 2302.08582](https://arxiv.org/abs/2302.08582) | Tokens conditioned on preference scores during pretraining | Abstract |
| [LeTI, 2305.10314](https://arxiv.org/abs/2305.10314) | Binary reward token with execution feedback | Abstract |
| [Agentic Transformer, 2305.16554](https://arxiv.org/abs/2305.16554) | Agentic Transformer: relabels target return to the max in a sorted chain; listed on RL benchmarks | Abstract |
| [2308.13278](https://arxiv.org/abs/2308.13278) | Not LLM post-training. These use LLMs inside Decision Transformers for other tasks | Abstract |
| [RiC, 2402.10207](https://arxiv.org/abs/2402.10207) | Multi-reward in prompt, supervised | Abstract |
| [CPO, 2402.19085](https://arxiv.org/abs/2402.19085) | Preference scores; steerable multi-objective | Abstract |
| [2405.05060](https://arxiv.org/abs/2405.05060) | Not LLM post-training. These use LLMs inside Decision Transformers for other tasks | Abstract |
| [CLP, 2407.15762](https://arxiv.org/abs/2407.15762) | Preference scores; steerable multi-objective | Abstract |
| [Reward-augmented DPO, 2410.08067](https://arxiv.org/abs/2410.08067) | Reward-conditioned preference data, then DPO | Full |
| [2411.17900](https://arxiv.org/abs/2411.17900) | Not LLM post-training. These use LLMs inside Decision Transformers for other tasks | Abstract |
| [On the Convergence and Stability of UDRL, GCSL and ODT, 2502.05672](https://arxiv.org/abs/2502.05672) | On the Convergence and Stability of UDRL, GCSL and ODT, studies which environments let these algorithms reach optimal solutions and whether they stay stable under tiny noise | Abstract |
| [Upside-down RL for SLMs, 2502.09854](https://arxiv.org/abs/2502.09854) | UDRL plus distillation | Abstract |
| [2509.13934](https://arxiv.org/abs/2509.13934) | Not LLM post-training. These use LLMs inside Decision Transformers for other tasks | Abstract |
| [RC-GRPO, 2602.03025](https://arxiv.org/abs/2602.03025) | Tokens like high and low reward, then GRPO | Abstract |
| [Introspective X Training, 2605.20285](https://arxiv.org/abs/2605.20285) | Introspective X Training, surfaced on "reward-conditioned" but is unread | Snippet |
| [2611.04031](https://arxiv.org/abs/2611.04031) | Not LLM post-training. These use LLMs inside Decision Transformers for other tasks | Abstract |
| [Personalized headlines](https://doi.org/10.1145/3637528.3671638) | Offline goal-conditioned policy by supervised learning, then online exploration | Abstract |

**Robot, VLA and vision-language** (3)

| Source | One-line idea | Read depth |
|---|---|---|
| [IPR, 2312.16204](https://arxiv.org/abs/2312.16204) | Relabel prompts of unmatched image-text pairs from classifier feedback | Full |
| [LfH, 2607.09042](https://arxiv.org/abs/2607.09042) | LfH: VLM names what a failed anchor did and all K rollouts are rescored on it; GRPO plus hindsight GRPO; about 5× sample efficiency (also F) | Full, Summarized, Snippet |
| [CounterAlign, 2608.21740](https://arxiv.org/abs/2608.21740) | Experts paired with mismatched instructions as negatives | Abstract |

### B. Hindsight that keeps the goal fixed (55)

Mostly Abstract reads, so a relabeling component not mentioned in an abstract would be missed. Listed separately because these papers keep the goal fixed.

**Hindsight credit assignment** (10)

| Source | One-line idea | Read depth |
|---|---|---|
| [RICOL, 2602.17497](https://arxiv.org/abs/2602.17497) | RICOL (NeurIPS 2025 per arXiv comment): uses pretrained LLM knowledge for retrospective credit | Abstract |
| [HCAPO, 2603.08754](https://arxiv.org/abs/2603.08754) | HCAPO: the LLM acts as a post-hoc critic for step-level Q; authors report a 7.7% success gain on WebShop or ALFWorld (benchmark cut off in what I read) | Abstract |
| [Where Hindsight Credit Can Reside, 2604.11056](https://arxiv.org/abs/2604.11056) | Where Hindsight Credit Can Reside: token entropy upper-bounds possible hindsight credit, low-entropy updates saturate quickly; proposes a sign-preserving "HAPO" | Abstract |
| [Hindsight Policy Optimization, 2607.16257](https://arxiv.org/abs/2607.16257) | Hindsight Policy Optimization (ICML 2026 poster per a search result): compares policy and success-weighted occupancy in embedding space with a Wasserstein term | Full, Abstract |
| [Entropy-guided credit, 2609.33781](https://arxiv.org/abs/2609.33781) | CriticSearch, Entropy-guided credit | Snippet |
| [GraphHCA, 2609.35084](https://arxiv.org/abs/2609.35084) | GraphHCA: closed-form state-wise success potential for deterministic terminal-goal tasks, up to +24.6 points over GRPO on ALFWorld | Abstract |
| [TreeHCA, 2610.12828](https://arxiv.org/abs/2610.12828) | TreeHCA: tree of revisited histories with inverse-hindsight importance correction, seven QA benchmarks | Abstract |
| [HP-RLVR, 2610.20497](https://arxiv.org/abs/2610.20497) | HP-RLVR: one rollout per prompt, with Jensen-Shannon divergence between causal and hindsight views as token weight; no reference solution or critic | Abstract |
| [TriGRPO, 2611.02706](https://arxiv.org/abs/2611.02706) | TriGRPO: tree branching at matched decision states, no numbers in abstract | Abstract |
| [CriticSearch](https://doi.org/10.18653/v1/2026.findings-acl.596) | CriticSearch, Entropy-guided credit | Snippet |

**Hindsight-modulated reward or preference** (6)

| Source | One-line idea | Read depth |
|---|---|---|
| [HISR, 2603.18683](https://arxiv.org/abs/2603.18683) | F3. Hindsight-modulated reward or preference | Abstract |
| [MISE, 2604.11611](https://arxiv.org/abs/2604.11611) | F3. Hindsight-modulated reward or preference | Abstract |
| [Hindsight Preference Optimization, 2604.23988](https://arxiv.org/abs/2604.23988) | Hindsight Preference Optimization: an LLM judge ranks financial advisories against later-observed outcomes for DPO | Abstract |
| [ZipRL, 2605.28069](https://arxiv.org/abs/2605.28069) | ZipRL: "Hindsight Response Replay" is inspired by HER, but it is a heuristic segment score fed into GRPO advantage, not goal relabeling | Full |
| [Hindsight Memory-PRM, 2608.29605](https://arxiv.org/abs/2608.29605) | F3. Hindsight-modulated reward or preference | Abstract |
| [FLARE, 2609.23808](https://arxiv.org/abs/2609.23808) | FLARE: step-level generative reward model for coding agents, no relabeling in its abstract (earlier) | Abstract |

**Learning from failure and reflection** (20)

| Source | One-line idea | Read depth |
|---|---|---|
| [SALAM, 2305.13829](https://arxiv.org/abs/2305.13829) | F5. Learning from failure and reflection | Abstract |
| [TriPosT, 2310.13522](https://arxiv.org/abs/2310.13522) | F5. Learning from failure and reflection | Abstract |
| [FIGA, 2311.04072](https://arxiv.org/abs/2311.04072) | F5. Learning from failure and reflection | Abstract |
| [CUT, 2312.14591](https://arxiv.org/abs/2312.14591) | F5. Learning from failure and reflection | Abstract |
| [E2CL, 2409.03256](https://arxiv.org/abs/2409.03256) | F5. Learning from failure and reflection | Abstract |
| [SCoRe, 2409.12917](https://arxiv.org/abs/2409.12917) | SCoRe uses REINFORCE with a KL penalty, and I saw no value function mentioned. MATH on Gemini 1.5 Flash: Acc@t2 64.4 versus base 41.4. HumanEval on Gemini 1.0 Pro: 64.6 versus 56.7 | Summarized, Abstract |
| [S²R, 2502.12853](https://arxiv.org/abs/2502.12853) | F5. Learning from failure and reflection | Abstract |
| [LEMMA, 2503.17439](https://arxiv.org/abs/2503.17439) | LEMMA: error analysis, then revision trajectories | Full |
| [AOI, 2603.03378](https://arxiv.org/abs/2603.03378) | F5. Learning from failure and reflection | Abstract |
| [LEAFE, 2603.16843](https://arxiv.org/abs/2603.16843) | Learning from failure and reflection; up to 14% on Pass@128 | Abstract |
| [D2Skill, 2603.28716](https://arxiv.org/abs/2603.28716) | F5. Learning from failure and reflection | Abstract |
| [CIPO, 2605.14539](https://arxiv.org/abs/2605.14539) | F5. Learning from failure and reflection | Abstract |
| [PSRA, 2609.33085](https://arxiv.org/abs/2609.33085) | Fixes all-fail or saturated groups through strategy allocation | Abstract |
| [Save Your Saturated Data, 2609.33126](https://arxiv.org/abs/2609.33126) | Save Your Saturated Data: nudges negative rollouts into saturated groups, +6.4 to 9.0% on Qwen3-1.7B and 4B | Abstract |
| [RLTLDR, 2609.37633](https://arxiv.org/abs/2609.37633) | RLTLDR: Pass@128 = 0 tasks, Qwen 3.5 9B. GRPO stays at 0 to 1%, and RLTLDR reaches 12 to 13% with no insight in context at eval | Abstract |
| [Agent Error Dataset, 2609.40111](https://arxiv.org/abs/2609.40111) | 50,228 error-diagnosis pairs | Abstract |
| [RSHD, 2610.21018](https://arxiv.org/abs/2610.21018) | RSHD: the policy writes an answer-blind note on a failure, and the note is admitted only if replays beat the group. Works on all-fail groups | Full |
| [PICO, 2610.36849](https://arxiv.org/abs/2610.36849) | PICO: policy-compatible joint decoding | Abstract |
| [Escaping the Echo Trap](https://doi.org/10.18653/v1/2026.acl-long.1636) | I did not locate Escaping the Echo Trap beyond metadata, even though its title suggests a reflection pitfall | Abstract |
| [P-BRIDGE](https://doi.org/10.18653/v1/2026.findings-acl.938) | F5. Learning from failure and reflection | Abstract |

**Replaced actions or injected successes** (2)

| Source | One-line idea | Read depth |
|---|---|---|
| [Hindsight Regenerations, 2411.05194](https://arxiv.org/abs/2411.05194) | Hindsight Regenerations: "Hindsight Action Relabeling" and forward dialogue regeneration, then RL. The goal appears fixed, though I did not read the method text | Full, Abstract |
| [HAPO, 2603.11321](https://arxiv.org/abs/2603.11321) | HAPO: injects verified teacher trajectories into groups, gated and annealed. Warns that persistent off-policy mass risks collapse | Abstract |

**Self-distillation from a privileged teacher** (17)

| Source | One-line idea | Read depth |
|---|---|---|
| [HinD, 2511.11132](https://arxiv.org/abs/2511.11132) | F2. Self-distillation from a teacher given privileged hindsight context | Abstract |
| [SDPO, 2601.20802](https://arxiv.org/abs/2601.20802) | SDPO, and RLTF: feedback-conditioned self-teacher, with SDPO claiming the same discovery probability with 3× fewer attempts at test time | Abstract |
| [RLTF, 2602.02482](https://arxiv.org/abs/2602.02482) | SDPO, and RLTF: feedback-conditioned self-teacher, with SDPO claiming the same discovery probability with 3× fewer attempts at test time | Abstract |
| [HINT-SD, 2605.17873](https://arxiv.org/abs/2605.17873) | up to 13.60 points over a per-turn baseline, EMNLP Findings 2026 | Abstract |
| [SERL, 2605.19447](https://arxiv.org/abs/2605.19447) | SERL: ALFWorld 90.0%, WebShop 80.1% | Abstract |
| [HERO, 2606.11559](https://arxiv.org/abs/2606.11559) | HERO: naive multi-turn self-distillation degraded performance, attributed to misaligned feedback. Limits: works for errors recognizable in hindsight and may not suffice for deep math... | Full |
| [H²SD, 2607.18955](https://arxiv.org/abs/2607.18955) | F2. Self-distillation from a teacher given privileged hindsight context | Abstract |
| [HindSearch, 2608.01597](https://arxiv.org/abs/2608.01597) | HindSearch: a judge with the gold answer writes a critique of each failure, 39.4% average EM, and removing gold access erases most of the gain | Full, Abstract |
| [TurnSight, 2608.04007](https://arxiv.org/abs/2608.04007) | F2. Self-distillation from a teacher given privileged hindsight context | Abstract |
| [GHD, 2608.06065](https://arxiv.org/abs/2608.06065) | next screenshot as privileged context | Abstract |
| [TRIAL, 2608.07371](https://arxiv.org/abs/2608.07371) | TRIAL: WebShop Qwen3-1.7B success 56.4% → 75.2% | Full, Abstract |
| [Bidirectional Context SD, 2608.09555](https://arxiv.org/abs/2608.09555) | F2. Self-distillation from a teacher given privileged hindsight context | Snippet |
| [AHEAD, 2608.24114](https://arxiv.org/abs/2608.24114) | F2. Self-distillation from a teacher given privileged hindsight context | Abstract |
| [UniOPSD, 2609.34810](https://arxiv.org/abs/2609.34810) | Fixed-goal self-distillation from a teacher with privileged hindsight context | Abstract |
| [SELF, 2610.11384](https://arxiv.org/abs/2610.11384) | F2. Self-distillation from a teacher given privileged hindsight context | Abstract |
| [HSAD, 2610.13000](https://arxiv.org/abs/2610.13000) | HSAD: trains an advisor, executor frozen | Abstract |
| [SCOPE, 2610.38391](https://arxiv.org/abs/2610.38391) | SCOPE: ALFWorld unseen 89.6%, 23.2 points above GRPO | Abstract |

### C. Goals as critic inputs, and value signals on prefixes (90)

Crowded for probes and growing fast in 2026; a small set is explicitly goal-aware. DataCite returned at most 100 records per query, newest first.

**Agent failure prediction** (8)

| Source | One-line idea | Read depth |
|---|---|---|
| [PrefixGuard, 2605.06455](https://arxiv.org/abs/2605.06455) | 24 settings; AUPRC +12–21.9 | Abstract |
| [AgentForesight, 2605.08715](https://arxiv.org/abs/2605.08715) | AFTraj-2K; n/s | Abstract, Snippet |
| [Sparse evidence, 2606.05414](https://arxiv.org/abs/2606.05414) | Dialogs, agents; Evidence in 4.7–11.3% of turns | Abstract, Snippet |
| [Latent Programming Horizons, 2607.05188](https://arxiv.org/abs/2607.05188) | SWE-Bench; k=0 about 0.77–0.82; k=50 about 0.52–0.60 | Summarized |
| [Doomed, 2607.06503](https://arxiv.org/abs/2607.06503) | TextCraft, WebShop; Tokens up to −60.2% | Abstract |
| [FailFast, 2608.03222](https://arxiv.org/abs/2608.03222) | SWE-bench; Tokens −14.6–20.4% | Abstract |
| [Automata, 2608.23670](https://arxiv.org/abs/2608.23670) | 12 datasets; AUROC up to 0.94 | Abstract |
| [Task vs run failure, 2610.05572](https://arxiv.org/abs/2610.05572) | SWE, LiveClawBench; Pooled 0.75, within 0.65 at best | Summarized |

**Critic-guided decoding or search** (15)

| Source | One-line idea | Read depth |
|---|---|---|
| [Self-eval beam, 2305.00633](https://arxiv.org/abs/2305.00633) | GSM8K, AQuA, StrategyQA; +6.34, +9.56, +5.46 | Abstract |
| [GRACE, 2305.14934](https://arxiv.org/abs/2305.14934) | 4 math, 2 symbolic; Beats greedy, verifiers | Abstract |
| [PPO-MCTS, 2309.15028](https://arxiv.org/abs/2309.15028) | 4 text tasks; Greatly improved preference | Abstract |
| [TS-LLM, 2309.17179](https://arxiv.org/abs/2309.17179) | Reasoning, planning, alignment; Outperforms prior search | Abstract, Snippet |
| [Transfer Q*, 2405.20495](https://arxiv.org/abs/2405.20495) | Alignment; Smaller suboptimality gap | Abstract |
| [ReST-MCTS*, 2406.03816](https://arxiv.org/abs/2406.03816) | Self-training; Beats other self-training | Abstract |
| [StepProver, 2410.15700](https://arxiv.org/abs/2410.15700) | Lean; Critic 59.4→65.9% | Abstract |
| [URS, 2502.11155](https://arxiv.org/abs/2502.11155) | GSM8K, MATH, OOD sets; Robust search claimed | Abstract |
| [Evolutionary Guided Decoding, 2503.02368](https://arxiv.org/abs/2503.02368) | Summaries, dialogue; Effective, cheaper | Abstract |
| [ReST-RL, 2508.19576](https://arxiv.org/abs/2508.19576) | Code benchmarks; Beats GRPO, DAPO | Abstract |
| [Best-of-Q, 2601.22701](https://arxiv.org/abs/2601.22701) | WebVoyager; 38.8→55.7, 82.4→88.8 | Abstract |
| [BAVT, 2603.12634](https://arxiv.org/abs/2603.12634) | 4 multi-hop QA; Beats 4× budget baselines | Abstract, Snippet |
| [APPS, 2605.02427](https://arxiv.org/abs/2605.02427) | Reasoning; Future-value signal from rollouts or a learned head | Abstract |
| [APIVIS, 2610.01080](https://arxiv.org/abs/2610.01080) | Math; Beats search baselines | Abstract |
| [CLEAT, 2610.12655](https://arxiv.org/abs/2610.12655) | Clarification; Up to +13.2 pp | Abstract |

**Early stopping and answer convergence** (12)

| Source | One-line idea | Read depth |
|---|---|---|
| [Answer Convergence, 2506.02536](https://arxiv.org/abs/2506.02536) | Math; Converge after 60% of steps | Abstract |
| [ES-CoT, 2509.14004](https://arxiv.org/abs/2509.14004) | Reasoning; 41% vs 16.08% across versions | Snippet |
| [LYNX, 2512.05325](https://arxiv.org/abs/2512.05325) | GSM8K, MATH, AIME; Tokens −40–65% | Abstract |
| [NEAT, 2602.02010](https://arxiv.org/abs/2602.02010) | 4 benchmarks; Tokens −22–28% | Abstract |
| [Reasoning Theater, 2603.05488](https://arxiv.org/abs/2603.05488) | MMLU, GPQA; Tokens −80%, −30% | Abstract, Snippet |
| [Performative traces, 2605.11746](https://arxiv.org/abs/2605.11746) | 7 benchmarks; Aligned on 61.9% of steps | Abstract |
| [Commitment Boundary, 2606.13603](https://arxiv.org/abs/2606.13603) | Diverse tasks; CoT −55% | Abstract |
| [Learning to Stop, 2606.30852](https://arxiv.org/abs/2606.30852) | 18 settings; Result not in excerpt | Abstract |
| [Non-convergence, 2607.21433](https://arxiv.org/abs/2607.21433) | AIME; 90.3% vs 6.6% | Abstract |
| [Self-consensus, 2609.09989](https://arxiv.org/abs/2609.09989) | 3 benchmarks; 0 of 3,520 rules pass gates | Abstract |
| [BELT, 2610.30450](https://arxiv.org/abs/2610.30450) | OOD math; Tokens −41%, −51% | Abstract |
| [HALT-CoT, OpenReview](https://openreview.net/forum?id=CX5c7C1CZa) | GSM8K, StrategyQA, CSQA; Tokens −15–30% | Snippet |

**Explicit goal-aware value or potential** (12)

| Source | One-line idea | Read depth |
|---|---|---|
| [Text games HRL, 2109.09968](https://arxiv.org/abs/2109.09968) | Text games; Meta-policy picks textual goals, sub-policy runs GC RL; favorable generalization | Abstract |
| [Nath et al., 2407.13887](https://arxiv.org/abs/2407.13887) | Reward models on MATH, GSM8k; steering; AUROC up to +0.09; Q filtering +1.2/+3.9 majority vote | Full, Summarized, Abstract |
| [GVL, 2411.04549](https://arxiv.org/abs/2411.04549) | Over 300 robot tasks; Zero-shot value prediction | Abstract |
| [PNLC, 2505.18098](https://arxiv.org/abs/2505.18098) | Offline goal-conditioned IQL critic on embeddings, with future-state goals; frozen GPT-4 revises its thought once at inference | Full, Abstract, Snippet |
| [VITA, 2506.10085](https://arxiv.org/abs/2506.10085) | Meta-World; Shaping beats simulator's dense reward | Abstract |
| [Bourbaki, 2507.02726](https://arxiv.org/abs/2507.02726) | PutnamBench; 26 problems | Abstract |
| [LaPha, 2602.09375](https://arxiv.org/abs/2602.09375) | MATH-500, AIME; MATH 66.0→79.6, 88.2 with value-guided search | Summarized |
| [SIOP, 2605.04984](https://arxiv.org/abs/2605.04984) | 7 search-agent benchmarks; Beats verifier-free baselines | Abstract |
| [PF-RL, 2609.32634](https://arxiv.org/abs/2609.32634) | LIBERO, RoboTwin, real robot; LIBERO 99.1 vs 97.1 GRPO | Summarized |
| [T2SPO, 2610.00388](https://arxiv.org/abs/2610.00388) | ALFWorld, WebShop; WebShop success +16.9, +9.7; ALFWorld +1.9, +6.0 | Summarized |
| [OGPO, 2610.12914](https://arxiv.org/abs/2610.12914) | LIBERO, MetaWorld; LIBERO 77.1→97.1 | Summarized |
| [Lean Feedback, 2610.21881](https://arxiv.org/abs/2610.21881) | Lean verdicts; 87.8% verdict accuracy | Abstract |

**Outcome probes on prefixes** (19)

| Source | One-line idea | Read depth |
|---|---|---|
| [Self-verification, 2504.05419](https://arxiv.org/abs/2504.05419) | GSM8K, MATH, AIME, KnowLogic; AUC above 0.7; tokens −24% | Summarized |
| [SWIFT, 2505.12225](https://arxiv.org/abs/2505.12225) | BoN on 6 sets; MATH 57.5 vs 52.9 | Summarized, Abstract |
| [Arithmetic errors, 2507.12379](https://arxiv.org/abs/2507.12379) | Addition, GSM; Above 90% | Abstract |
| [Alignment before finish, 2507.12428](https://arxiv.org/abs/2507.12428) | Safety; Probe F1 about 13 above text | Summarized |
| [Question-only, 2509.10625](https://arxiv.org/abs/2509.10625) | Trivia; Predicts before generation | Abstract |
| [ReProbe, 2511.06209](https://arxiv.org/abs/2511.06209) | Math, planning, QA; Beam 76.6 vs 71.6 PRM | Summarized, Abstract |
| [Gnosis, 2512.20578](https://arxiv.org/abs/2512.20578) | Math, QA; About 5M params | Abstract |
| [Reasoning DAGs, 2601.17593](https://arxiv.org/abs/2601.17593) | Reasoning DAG probes; Depth and pairwise distance decodable | Abstract |
| [Horizon, 2602.02103](https://arxiv.org/abs/2602.02103) | 12 tasks; Parity 0.49–0.51, then 0.97 at last step | Summarized |
| [Post-Hoc, 2603.01437](https://arxiv.org/abs/2603.01437) | 4 binary tasks; Pre-CoT AUC up to 1.000; Logical Deduction 0.69–0.88 | Summarized |
| [Therefore I Am, 2604.01202](https://arxiv.org/abs/2604.01202) | Tool calls; Predictable before CoT; CoT rationalizes flips | Snippet |
| [Step importance, 2604.18307](https://arxiv.org/abs/2604.18307) | HARP, MATH-500; About 80% vs judge 60% | Summarized |
| [Hidden Error Awareness, 2605.09502](https://arxiv.org/abs/2605.09502) | MATH-500; About 0.95; first step 0.787 | Summarized |
| [Knowing-Saying, 2608.07528](https://arxiv.org/abs/2608.07528) | Arithmetic chains; Branch-and-pick 4 rescued, 0 broken | Abstract |
| [Decodability criterion, 2608.17124](https://arxiv.org/abs/2608.17124) | Voting vs selection; r=0.75; threshold AUC near 0.60 | Abstract |
| [It's the Problem, 2609.03436](https://arxiv.org/abs/2609.03436) | MATH; Pooled 0.849, within-problem 0.496 | Summarized |
| [Candidate Value, 2610.15412](https://arxiv.org/abs/2610.15412) | RCTV math; Pairwise AUC 58.7–62; steering +4.30 | Summarized |
| [Localizing failures, 2610.22046](https://arxiv.org/abs/2610.22046) | Hard math; Detection 0.81; text baseline 0.78 | Summarized |
| [Correctness Directions, 2610.25464](https://arxiv.org/abs/2610.25464) | ChainSearch (Countdown); AUROC to about 0.94; steering 5/256 helped | Summarized |

**Progress, distance and remaining-steps estimators** (15)

| Source | One-line idea | Read depth |
|---|---|---|
| [LeanProgress, 2502.17925](https://arxiv.org/abs/2502.17925) | Lean Mathlib4; 75.8%, MAE 3.15; search +3.8 on 41.4 (also F) | Summarized, Abstract, Snippet |
| [SPA-RL, 2505.20732](https://arxiv.org/abs/2505.20732) | WebShop, ALFWorld, VirtualHome; +2.5% success | Abstract |
| [Strength planning, 2506.08390](https://arxiv.org/abs/2506.08390) | Pre-reasoning probe; Predicts token count; steerable | Abstract, Snippet |
| [Progress prediction, 2506.23274](https://arxiv.org/abs/2506.23274) | Reasoning traces; MAE about 0.10, floor 5–10% | Summarized |
| [Difficulty, 2510.18147](https://arxiv.org/abs/2510.18147) | AMC, code; ρ≈0.88 | Abstract |
| [DiffAdapt, 2510.19669](https://arxiv.org/abs/2510.19669) | 8 benchmarks; Tokens −22.4% | Abstract |
| [PROGRESSLM, 2601.15224](https://arxiv.org/abs/2601.15224) | 14 VLMs; Most not ready | Abstract |
| [PABU, 2602.09138](https://arxiv.org/abs/2602.09138) | AgentGym; 81.0%, +23.9 | Abstract |
| [Failures in activations, 2602.09924](https://arxiv.org/abs/2602.09924) | Math, code; ρ 0.83–0.87 with IRT; AUROC 0.78→0.64 as budget grows | Abstract, Snippet |
| [EGTP/PLP, 2602.11812](https://arxiv.org/abs/2602.11812) | Output length; MAE −29.16% | Abstract |
| [Progress Advantage, 2606.26080](https://arxiv.org/abs/2606.26080) | Agents; Beats trained reward models | Abstract |
| [ProgRouter, 2608.25992](https://arxiv.org/abs/2608.25992) | Code, math, QA; Lower cost | Abstract |
| [Unreliable Progress Bar, 2609.08589](https://arxiv.org/abs/2609.08589) | τ²-bench, StageIF; Capability gap in self-reports | Abstract |
| [TokenCast, 2609.35760](https://arxiv.org/abs/2609.35760) | 4 suites; MAE −14.5%; 21.3% fewer tokens | Abstract |
| [Prefix values, 2610.17633](https://arxiv.org/abs/2610.17633) | SWE-bench Verified; Median t/T 0.28 | Summarized, Snippet |

**Value as an RL baseline or credit signal, no explicit goal** (9)

| Source | One-line idea | Read depth |
|---|---|---|
| [Dense Reward for Free, 2402.00782](https://arxiv.org/abs/2402.00782) | RLHF; Stabilizes training | Abstract |
| [DQO, 2410.09302](https://arxiv.org/abs/2410.09302) | GSM8K, MATH; Beats prior offline | Abstract |
| [NLRL, 2411.14251](https://arxiv.org/abs/2411.14251) | Language value functions; n/s | Snippet |
| [SPAE, 2601.03823](https://arxiv.org/abs/2601.03823) | Math; Better accuracy, shorter | Abstract |
| [MemQ, 2605.08374](https://arxiv.org/abs/2605.08374) | Memory agents, 5 benchmarks; Q-values over a provenance DAG; +2.53, +4.23, +2.13 pp | Abstract |
| [Hista/Numca, 2605.29782](https://arxiv.org/abs/2605.29782) | SVEB, DAPO, MATH; Math MAE 0.208→0.145; DAPO small gains | Summarized |
| [3SPO, 2606.09961](https://arxiv.org/abs/2606.09961) | Agents; State score from history | Abstract |
| [Dark Room, 2607.21273](https://arxiv.org/abs/2607.21273) | ALFWorld, WebShop; Std-normalized shaping 1.0% vs 49.5% baseline | Summarized |
| [CRBC, 2609.35082](https://arxiv.org/abs/2609.35082) | ALFWorld, WebShop, Sokoban; +5.59 on ALFWorld 1.5B | Abstract |

### D. Value-based, offline and actor-critic training of LLM weights (135)

Most arXiv queries failed, about 150 OpenAlex hits were seen by title only, and TD3+BC never got a working query. Absence here is weak evidence.

**Actor-critic and critic recipes** (21)

| Source | One-line idea | Read depth |
|---|---|---|
| [VC-PPO, 2503.01491](https://arxiv.org/abs/2503.01491) | Value pretrain + decoupled GAE | Summarized |
| [VAPO, 2504.05118](https://arxiv.org/abs/2504.05118) | Length-adaptive λ on actor | Full |
| [T-PPO, 2506.15050](https://arxiv.org/abs/2506.15050) | Extended GAE, partial rollouts | Full |
| [GRPO-λ, 2510.00194](https://arxiv.org/abs/2510.00194) | Eligibility-style traces, no critic | Full |
| [AsyPPO, 2510.01656](https://arxiv.org/abs/2510.01656) | Mini-critics on prompt shards | Abstract |
| [DVPO, 2512.03847](https://arxiv.org/abs/2512.03847) | Token-level value distribution | Full, Summarized |
| [FRPO, 2601.10201](https://arxiv.org/abs/2601.10201) | Future-KL credit, no critic | Full |
| [DFPO, 2602.05890](https://arxiv.org/abs/2602.05890) | Distributional flow critic | Full, Summarized |
| [GenAC, 2604.10701](https://arxiv.org/abs/2604.10701) | Generative text critic | Summarized |
| [EVPO, 2604.19485](https://arxiv.org/abs/2604.19485) | Adaptive critic use by EV | Summarized |
| [POISE, 2605.07579](https://arxiv.org/abs/2605.07579) | Linear probe on actor hidden states (also C) | Summarized |
| [SR-PPO, 2606.25451](https://arxiv.org/abs/2606.25451) | Online critic for one rollout | Full |
| [CAST, 2607.25308](https://arxiv.org/abs/2607.25308) | Solver value differences as credit; DQN variant | Full |
| [HL-Gauss PPO, 2608.02181](https://arxiv.org/abs/2608.02181) | Categorical critic | Full |
| [Le Critique, 2608.16739](https://arxiv.org/abs/2608.16739) | Privileged critic | Full, Summarized |
| [CompPO, 2608.21501](https://arxiv.org/abs/2608.21501) | Critic aligned to actor hidden states (also C) | Summarized, Abstract, Snippet |
| [SP3O, 2609.18708](https://arxiv.org/abs/2609.18708) | Sparse critic supervision | Full |
| [T5, 2609.32791](https://arxiv.org/abs/2609.32791) | Twin critics, mid-training | Full |
| [RFPO, 2609.37119](https://arxiv.org/abs/2609.37119) | Frozen critic as reward | Full, Summarized |
| [LVRL, 2610.15840](https://arxiv.org/abs/2610.15840) | Frozen frontier LLM as value critic | Full, Abstract |
| [S3AC, 2610.35518](https://arxiv.org/abs/2610.35518) | Critic recipe, small-init value head | Full |

**Bootstrapped or residual objectives, including GFlowNet-style** (13)

| Source | One-line idea | Read depth |
|---|---|---|
| [Guo SQL, 2106.07704](https://arxiv.org/abs/2106.07704) | Soft Q + path consistency on logits | Full, Abstract |
| [CHAI, 2204.08426](https://arxiv.org/abs/2204.08426) | Offline Q scoring of LM proposals (CQL, BRAC) | Full, Abstract |
| [ILQL, 2206.11871](https://arxiv.org/abs/2206.11871) | ILQL: IQL plus CQL per token on GPT-2 small, with exp-tilted logits for extraction (also C) | Summarized, Abstract |
| [ETPO, 2402.06700](https://arxiv.org/abs/2402.06700) | Per-token soft Bellman | Full |
| [Flow of Reasoning, 2406.05673](https://arxiv.org/abs/2406.05673) | Step-level trajectory balance | Snippet |
| [VerifierQ, 2410.08048](https://arxiv.org/abs/2410.08048) | IQL + CQL on a verifier, utterance level (also C) | Full, Abstract |
| [GFlowNet FT, 2410.20147](https://arxiv.org/abs/2410.20147) | Reward-proportional fine-tune | Full |
| [Q-SFT, 2411.05193](https://arxiv.org/abs/2411.05193) | Q-values inside cross-entropy | Summarized, Abstract, Snippet |
| [GFlowNets Transfer, 2503.01819](https://arxiv.org/abs/2503.01819) | GFlowNet transfer test | Full |
| [ShiQ, 2505.11081](https://arxiv.org/abs/2505.11081) | Logits as Q, multi-step loss, no target net (also C) | Full, Summarized, Abstract, Snippet |
| [TBRM, 2505.15311](https://arxiv.org/abs/2505.15311) | Single trajectory-level residual | Full, Summarized |
| [LTF, 2606.16222](https://arxiv.org/abs/2606.16222) | Continuous GFlowNet, subtrajectory balance in latents | Abstract |
| [GDPO, EMNLP 2024](https://doi.org/10.18653/v1/2024.emnlp-main.951) | GFlowNet preference alignment | Abstract |

**Offline RL on dialog, agents, logs and clinical data** (23)

| Source | One-line idea | Read depth |
|---|---|---|
| [Way Off-Policy, 1907.00456](https://arxiv.org/abs/1907.00456) | KL-control Q, discrete BCQ baseline | Summarized |
| [Kreutzer, 2011.02511](https://arxiv.org/abs/2011.02511) | Production translation logs show the exploration problem: systems log the likeliest output, and human feedback was noisy | Summarized |
| [Sodhi, 2307.12425](https://arxiv.org/abs/2307.12425) | Decision Transformer, ILQL ranker | Summarized |
| [2406.10030](https://arxiv.org/abs/2406.10030) | OPE from logged human rankings (Amazon) proposes model-based and model-free estimators, and evaluates over 50 runs | Abstract |
| [Multi-domain dialog, 2411.05340](https://arxiv.org/abs/2411.05340) | Authors' "offline RL" with reward in fine-tune | Abstract |
| [SWEET-RL, 2503.15478](https://arxiv.org/abs/2503.15478) | Turn-level asymmetric advantage, Bradley-Terry | Abstract |
| [Retrospex, 2505.11807](https://arxiv.org/abs/2505.11807) | IQL critic rescoring LLM actions (also C) | Abstract, Snippet |
| [RLUF, 2505.14946](https://arxiv.org/abs/2505.14946) | Reward model from production reactions, then PG | Summarized |
| [GLIDER, 2505.19761](https://arxiv.org/abs/2505.19761) | Hierarchical IQL + AWAC on frozen backbone | Summarized |
| [2506.01183](https://arxiv.org/abs/2506.01183) | POPE and DR-DPO adapt pluralistic OPE and doubly robust ideas to alignment datasets | Abstract |
| [SPaRK, 2507.11371](https://arxiv.org/abs/2507.11371) | "Offline PPO" on synthetic trajectories | Abstract |
| [2509.19333](https://arxiv.org/abs/2509.19333) | POPE and DR-DPO adapt pluralistic OPE and doubly robust ideas to alignment datasets | Abstract |
| [2510.17173](https://arxiv.org/abs/2510.17173) | A web-deployed health coach pilot used SNIPS and AIPW on 280 rated turns from seven users. A uniform heavy-tool policy raised average logged value while harming low-literacy... | Abstract |
| [Learn-to-Ask, 2510.25441](https://arxiv.org/abs/2510.25441) | Offline logs, value-free, GRPO with log-derived reward | Full, Snippet |
| [2511.04541](https://arxiv.org/abs/2511.04541) | In slate recommendation, off-policy estimators are reliable only when target utility matches the logged behavior | Abstract |
| [NLAC, 2512.04601](https://arxiv.org/abs/2512.04601) | Text critic, language Bellman backup (also C) | Summarized, Snippet |
| [Sepsis AWR, 2601.14228](https://arxiv.org/abs/2601.14228) | AWR agent, LLM only explains | Abstract |
| [2603.24883](https://arxiv.org/abs/2603.24883) | Warehouse study: offline RL used a custom Transformer in learned simulators (+2.4%), while the LLM route used supervised fine-tuning | Abstract |
| [SeqRoute, 2605.25424](https://arxiv.org/abs/2605.25424) | CQL over model routing, hindsight budgets | Full |
| [HarnessMDP, 2607.05458](https://arxiv.org/abs/2607.05458) | AWR controller over frozen LLM | Abstract |
| [SalesLoop, 2607.20655](https://arxiv.org/abs/2607.20655) | GRPO on real outcomes, discriminative LLM ranker | Abstract |
| [MORE-CLEAR, npj 2026](https://doi.org/10.1038/s41746-026-02611-8) | Offline RL, LLM encodes notes into state | Abstract |
| [Counseling DT, ClinicalNLP 2024](https://doi.org/10.18653/v1/2024.clinicalnlp-1.16) | Decision Transformer, topic actions | Abstract |

**Offline weighted and preference losses** (18)

| Source | One-line idea | Read depth |
|---|---|---|
| [KTO, 2402.01306](https://arxiv.org/abs/2402.01306) | Prospect-theoretic binary signals | Snippet |
| [ORPO, 2403.07691](https://arxiv.org/abs/2403.07691) | Odds-ratio, no SFT stage | Full |
| [Alignment eval, 2404.14723](https://arxiv.org/abs/2404.14723) | DPO, KTO, IPO, CPO vs. SFT | Full |
| [SimPO, 2405.14734](https://arxiv.org/abs/2405.14734) | Offline preference, no reference | Abstract |
| [2405.19107](https://arxiv.org/abs/2405.19107) | DRO uses a value function on single-trajectory data, and RPO removes it citing variance and off-policy sensitivity | Abstract |
| [DAR, 2504.14177](https://arxiv.org/abs/2504.14177) | Weighted SFT, sampled baseline | Summarized, Snippet |
| [2506.13702](https://arxiv.org/abs/2506.13702) | DRO uses a value function on single-trajectory data, and RPO removes it citing variance and off-policy sensitivity | Abstract |
| [Meta FAIR, 2506.21495](https://arxiv.org/abs/2506.21495) | Offline vs. semi-online DPO vs. GRPO | Summarized |
| [ASFT, 2509.23753](https://arxiv.org/abs/2509.23753) | Anchored dynamic fine-tune | Summarized |
| [2602.11523](https://arxiv.org/abs/2602.11523) | Related 2026 reward-weighted fine-tuning paper; seen only as a snippet | Snippet |
| [2603.07148](https://arxiv.org/abs/2603.07148) | Reward-weighted fine-tuning is applied to image-editing planning, citing a NeurIPS 2025 paper on conversation optimization that I did not read and whose ID I lack | Snippet |
| [Decoupled KL, 2605.16826](https://arxiv.org/abs/2605.16826) | Unifies SFT, DAgger, offline RL, OPD | Abstract |
| [G2D, 2605.21266](https://arxiv.org/abs/2605.21266) | GRPO warm-up, then offline DPO | Full |
| [Offline RLOO, 2605.28409](https://arxiv.org/abs/2605.28409) | Offline advantage-weighted | Summarized |
| [REGEN, 2607.19450](https://arxiv.org/abs/2607.19450) | Offline RL on recycled replay | Abstract |
| [Offline code RL, 2609.11956](https://arxiv.org/abs/2609.11956) | Offline PG, no value function | Full, Summarized |
| [2609.36945](https://arxiv.org/abs/2609.36945) | Theory for bandits: updating rollouts every S steps still converges, S only affects burn-in, and from a weak initial policy S>1 can converge faster than S=1. This is a bandit result | Abstract |
| [doi.org/10.18653/2026.findings-emnlp.716](https://doi.org/10.18653/2026.findings-emnlp.716) | DPO can leave preferred-response likelihood below the reference with growing KL in Japanese medical tuning | Abstract |

**Other value-based sources** (16)

| Source | One-line idea | Read depth |
|---|---|---|
| [2210.01241](https://arxiv.org/abs/2210.01241) | Models: GPT-2 (117M) and T5-base (220M). The critic is a copy of the policy with a fresh scalar final layer, trained with GAE | Not tagged in notes |
| [2306.02231](https://arxiv.org/abs/2306.02231) | APA paper: offline on the HH dataset at 125M and 1B, AWR typically beat ILQL, and both did poorly with larger models. Values appear only in a figure | Summarized |
| [2306.14892](https://arxiv.org/abs/2306.14892) | Decision-Pretrained Transformer studies transformers on bandits and MDPs. Its abstract does not cover language tasks, so it is not an LLM attempt | Abstract |
| [DeepSeekMath, 2402.03300](https://arxiv.org/abs/2402.03300) | DeepSeek, Kimi (carried): memory cost and last-token reward; training efficiency and doubt about credit assignment on CoT with recoverable mistakes | Summarized, Abstract |
| [2504.02495](https://arxiv.org/abs/2504.02495) | SPCT (DeepSeek-GRM) is a reward model: rejective fine-tuning, then GRPO. It is not a value function for the policy. A "SelfCritic" method from DeepSeek was not found | Snippet |
| [2504.19981](https://arxiv.org/abs/2504.19981) | Flow of Reasoning (trajectory balance, step-level) and PRM-guided GFlowNets exist, and both report gains; I read snippets only | Snippet |
| [FPA, 2509.19893](https://arxiv.org/abs/2509.19893) | FPA (Sep 2025): offline policy gradient, Pass@1 average on Qwen3-4B-Base: SFT 40.79, A-PO 44.82, Off-RL 46.26, DPO 47.85, FPA 51.77. MATH500 73% in about 3 hours on 2 H200s versus about 17... | Summarized |
| [2511.03527](https://arxiv.org/abs/2511.03527) | In classical RL environments, critic-free baselines including GRPO generally underperformed PPO with a learned value. This is not LLM evidence | Snippet |
| [2601.06794](https://arxiv.org/abs/2601.06794) | "Echo" names two things: hindsight rewriting at the prompt level, and an evolving critic for critique-guided RL | Abstract |
| [QAM poster, 2601.14234](https://arxiv.org/abs/2601.14234) | QAM (Li and Levine, ICLR 2026) is a continuous-action method evaluated on OGBench. I found no application to language models. The nearest relative is Discrete Adjoint Matching, a separate... | Full, Summarized, Snippet |
| [PCL-Reasoner, 2601.14716](https://arxiv.org/abs/2601.14716) | PCL-Reasoner-V1.5 (Jan 2026): 32B, offline loss with reward ±1 on geometric-mean token probability, no importance sampling and no critic, 30,215 samples, 800 steps, positive samples up to... | Summarized |
| [DAM, 2602.07132](https://arxiv.org/abs/2602.07132) | QAM (Li and Levine, ICLR 2026) is a continuous-action method evaluated on OGBench. I found no application to language models. The nearest relative is Discrete Adjoint Matching, a separate... | Snippet |
| [2604.13010](https://arxiv.org/abs/2604.13010) | Lightning OPD (Apr 2026, NVIDIA): teacher log-probability gap as advantage on fixed rollouts, 3.6x to 4x cheaper than on-policy distillation, with 8B AIME24 69.9 versus 68.5. On... | Summarized |
| [2606.07527](https://arxiv.org/abs/2606.07527) | Not opened: PRL, Turn-PPO, CAST, LTF, DAM, and the Hassid et al. position paper's numbers abstract only: it argues post-training acts mainly as distribution fitting) | Abstract |
| [Princeton thesis](https://dataspace.princeton.edu/handle/88435/dsp01w3763b12c) | Llemma: no learned value function or RL training found. A Princeton thesis used Llemma-7b with GPT-4 as the evaluator | Snippet |
| [NAACL 2025](https://preview.aclanthology.org/setup/2025.naacl-long.573) | Critic-RM (Meta) is also a reward model. It reports 3.7% to 7.3% better reward modeling accuracy and uses no MCTS or value network that I could find | Snippet |

**Retention and forgetting** (5)

| Source | One-line idea | Read depth |
|---|---|---|
| [2410.15483](https://arxiv.org/abs/2410.15483) | Sequential SFT then DPO or RLHF forgets the first stage, and joint training is proposed with gains up to 23% | Abstract |
| [2507.05386](https://arxiv.org/abs/2507.05386) | Continual post-training on Qwen2.5-VL-7B: forgetting measure SFT -10.4, ReMax -3.8, GRPO -2.3, RLOO -2.1. Average accuracy SFT 54.0, GRPO 60.0 | Full |
| [RL's Razor, 2509.04259](https://arxiv.org/abs/2509.04259) | RL's Razor, Qwen 2.5 3B: forgetting tracks KL from the base model, with quadratic fit R²=0.71 on LLMs. On-policy GRPO and 1-0 Reinforce reach the same task score at smaller KL. Offline... | Full, Summarized |
| [2605.30148](https://arxiv.org/abs/2605.30148) | GRPO shows considerable forgetting with ProofWriter as target, mostly on GSM8K, also Countdown and MMLU-Pro. The authors recast much of this as recoverable drift. Three runs | Full |
| [2607.10481](https://arxiv.org/abs/2607.10481) | ARMOR attributes instability to over-optimization, and it argues reverse KL gives insufficient coverage of the reference distribution | Abstract |

**Theory and arguments on why value methods struggle** (28)

| Source | One-line idea | Read depth |
|---|---|---|
| [1512.07679](https://arxiv.org/abs/1512.07679) | Embedding actions: Wolpertinger embeds actions and uses nearest neighbors, up to 1M actions, and names language models as an application; it requires prior information about actions | Summarized |
| [Schulman et al., 1704.06440](https://arxiv.org/abs/1704.06440) | Soft Q-learning is equivalent to a policy gradient method | Summarized |
| [Amiranashvili et al., 1806.01175](https://arxiv.org/abs/1806.01175) | Finite-horizon MC was not worse than TD, even with sparse or delayed rewards; infinite-horizon MC reproduces classic results that favor TD (Amiranashvili et al | Summarized |
| [2006.04779](https://arxiv.org/abs/2006.04779) | CQL(H) needs log-sum-exp over actions; ILQL adds such a term on tokens | Summarized |
| [Wang, Foster, Kakade, 2010.11895](https://arxiv.org/abs/2010.11895) | Offline evaluation can need samples exponential in horizon, even with linear realizability and good feature coverage (Wang, Foster, Kakade | Summarized |
| [2110.06169](https://arxiv.org/abs/2110.06169) | IQL: Uses only dataset tuples, avoids querying unseen actions, and uses expectile regression with AWR extraction. It is not formally restricted to continuous actions. It warns that... | Summarized |
| [Foster et al., 2111.10919](https://arxiv.org/abs/2111.10919) | Over-coverage is a barrier even with concentrability and realizability (Foster et al | Summarized |
| [Fujimoto et al., 2201.12417](https://arxiv.org/abs/2201.12417) | Bellman error is a poor stand-in for value accuracy, so low TD loss does not certify a critic (Fujimoto et al | Summarized |
| [2303.05479](https://arxiv.org/abs/2303.05479) | Cal-QL calibrates a conservative initialization so it carries over to online fine-tuning | Summarized |
| [2309.10150](https://arxiv.org/abs/2309.10150) | Other: Q-Transformer applies autoregressive per-dimension discretized Q-learning to robot actions, the closest structural analogue, and reports beating prior offline RL and imitation... | Full, Summarized |
| [2311.18232](https://arxiv.org/abs/2311.18232) | Benchmarks: LMRL-Gym exists with 8 multi-turn tasks and offline value-based tooling, and its motivation explicitly names the need for stable algorithms and benchmarks | Summarized |
| [Wołczyk et al., 2402.02868](https://arxiv.org/abs/2402.02868) | Poor RL fine-tuning is largely forgetting of capabilities in states not yet revisited (Wołczyk et al | Summarized |
| [Back to Basics, 2402.14740](https://arxiv.org/abs/2402.14740) | Simple REINFORCE variants outperform PPO, DPO and RAFT in one study (Back to Basics | Summarized |
| [Park et al., 2406.09329](https://arxiv.org/abs/2406.09329) | Policy extraction, not value learning, is often the bottleneck in offline RL (Park et al | Summarized |
| [WSRL, 2412.07762](https://arxiv.org/abs/2412.07762) | Value divergence at the onset of fine-tuning causes unlearning, attributed to mismatch between offline and online distributions, and fixed by a short warmup (WSRL | Summarized |
| [FQL, 2502.02538](https://arxiv.org/abs/2502.02538) | FQL: 𝒜 = ℝ^d. Flow matching uses linear interpolation in action space. The one-step policy maximizes Q_φ(s, μ_ω(s,z)) with gradients through a^π, so it needs Q differentiable in a. It has a... | Summarized |
| [SPO, 2503.05453](https://arxiv.org/abs/2503.05453) | SPO: offline data reuse with Pivotal Token Search; about 85% wall-clock speedup over PPO with 50% offline data, PPO still leads on pass@1 | Summarized |
| [CoVo, 2506.08745](https://arxiv.org/abs/2506.08745) | "Consistent Paths" concerns convergence of a trajectory toward its own answer, not sharing between trajectories (CoVo | Summarized |
| [2506.17298](https://arxiv.org/abs/2506.17298) | Diffusion LLMs: Mercury's latents live in discrete token space, with a forward Markov chain over tokens; the paper mentions RLHF or DPO only as possible with the loss swapped | Summarized |
| [2510.09988](https://arxiv.org/abs/2510.09988) | The state is the prefix, the action is the next token, and transitions are deterministic (Q♯ Assumption 2.1). A survey notes a reasoning action deterministically leads to a fixed next state | Snippet |
| [2510.17776](https://arxiv.org/abs/2510.17776) | Contrary: GRPO can forget severely in some configurations (Cognizant blog, search excerpt only). Temporal forgetting has been reported across SFT and GRPO, citing Li et al.) | Snippet |
| [Base Model Barrier, 2603.06957](https://arxiv.org/abs/2603.06957) | Outcome-only rewards can make the sample complexity of leaving the base model's support exponential in sequence length, while process rewards make it linear in N (Base Model Barrier,. This... | Summarized |
| [2604.03557](https://arxiv.org/abs/2604.03557) | "Path reuse" evidence comes from synthetic graphs and is not a quantified metric | Summarized |
| [2604.26779](https://arxiv.org/abs/2604.26779) | Generation is the dominant cost anyway, at 65 to 72% of step time | Summarized |
| [Value-Gradient Hypothesis, 2605.21654](https://arxiv.org/abs/2605.21654) | The critic-free update may already carry a value-gradient-like signal via backprop through hidden states; the authors describe their setup as controlled and partly toy-like (Value-Gradient... | Summarized |
| [2605.26606](https://arxiv.org/abs/2605.26606) | Reaching target accuracy took 1 to 42M rollouts depending on method and model. RFPO's critic alone saw about 563k | Summarized |
| [2605.27079](https://arxiv.org/abs/2605.27079) | TRQAM: small critic errors can be amplified exponentially in QAM (abstract claim) | Summarized |
| [VIMPO, 2606.20008](https://arxiv.org/abs/2606.20008) | I found no statement by Levine or Schulman answering this question directly. Levine co-authored a 2026 critic-free method (VIMPO | Summarized |

**Value-augmented inference and search** (11)

| Source | One-line idea | Read depth |
|---|---|---|
| [CriticControl, 2212.10938](https://arxiv.org/abs/2212.10938) | Critic steers frozen LM (also C) | Full, Summarized, Abstract |
| [CD, 2310.17022](https://arxiv.org/abs/2310.17022) | Prefix scorer via Bellman identity | Abstract |
| [MCT, 2405.00451](https://arxiv.org/abs/2405.00451) | MCTS preferences + DPO | Abstract |
| [AlphaMath, 2405.03553](https://arxiv.org/abs/2405.03553) | MCTS + value model | Abstract |
| [VAS, 2405.06639](https://arxiv.org/abs/2405.06639) | Value net + frozen LLM | Full, Summarized |
| [Q*, 2406.14283](https://arxiv.org/abs/2406.14283) | Q-value model in A-style search (also C) | Summarized, Abstract |
| [Q-Adapter, 2407.03856](https://arxiv.org/abs/2407.03856) | Residual Q added to frozen LLM | Full |
| [SWE guided search, 2505.13652](https://arxiv.org/abs/2505.13652) | TD(λ) action-value critic, lookahead | Full |
| [ECHO, 2510.10304](https://arxiv.org/abs/2510.10304) | Hindsight rewriting at prompt level (also A) | Summarized, Abstract |
| [ALOE, 2602.12691](https://arxiv.org/abs/2602.12691) | Chunked TD + conservative aggregation (robot VLA, adjacent) | Abstract |
| [Asymmetric AC, 2604.00304](https://arxiv.org/abs/2604.00304) | Small critic supervises frozen actor at runtime | Abstract |

### E. Goals as metric structure: contrastive, successor, quasimetric (60)

No quasimetric or forward-backward application to language was found. Rows here are language-adjacent or non-language methods.

**Contrastive objectives on language (temporal or in name only)** (14)

| Source | One-line idea | Read depth |
|---|---|---|
| [ConPoLe, 2106.09146](https://arxiv.org/abs/2106.09146) | 4 symbolic math domains; Solves all four | Abstract |
| [DecisionNCE, 2402.18137](https://arxiv.org/abs/2402.18137) | Robots; Downstream benefit | Abstract |
| [CLSP, 2409.15806](https://arxiv.org/abs/2409.15806) | Text-state retrieval; State encoder | Abstract |
| [Critical Tokens, 2411.19943](https://arxiv.org/abs/2411.19943) | GSM8K, MATH500; Rollout-identified tokens | Abstract |
| [TRA, 2502.05454](https://arxiv.org/abs/2502.05454) | Robot instruction following; Better composition | Abstract |
| [CRTR, 2508.13113](https://arxiv.org/abs/2508.13113) | Rubik's, Sokoban (no language); A 0.63 vs 0.54 (also F) | Summarized |
| [GCPO, 2510.07790](https://arxiv.org/abs/2510.07790) | All-fail groups; Golden-trajectory contrast | Abstract |
| [DLR, 2601.17275](https://arxiv.org/abs/2601.17275) | GSM8K, MATH; 55.4, 22.1 | Summarized, Snippet |
| [EmbedPlan, 2602.04557](https://arxiv.org/abs/2602.04557) | ACPBench PDDL; Hit@5 99.7 seen, 54.6 unseen problem, 9.2 unseen domain | Summarized |
| [CLIPO, 2603.10101](https://arxiv.org/abs/2603.10101) | RLVR; Contrast among successes | Abstract |
| [DT-MDP-CE, 2603.22083](https://arxiv.org/abs/2603.22083) | Enterprise agents; Finite MDP abstraction of reasoning plus contrastive inverse RL guides context | Abstract |
| [CPMI, 2604.10660](https://arxiv.org/abs/2604.10660) | Step labels for PRMs; Cheaper than Monte Carlo | Abstract |
| [PRTS, 2604.27472](https://arxiv.org/abs/2604.27472) | Robot benchmarks; LIBERO-Plus 76.5→81.4 | Summarized |
| [Goal Retrieval vs Action-Value Ordering, 2607.27422](https://arxiv.org/abs/2607.27422) | OGBench (no language); Retrieval AUC 0.96–1.00 | Abstract |

**Representation and metric learning outside language** (28)

| Source | One-line idea | Read depth |
|---|---|---|
| [1905.06466](https://arxiv.org/abs/1905.06466) | Alternate meanings of the acronym: a regret-analysis paper uses "TMD" as the name of an online-learning oracle, seen in a search snippet only, and I could not confirm its expansion.... | Snippet |
| [Blier et al. 2021, 2101.07123](https://arxiv.org/abs/2101.07123) | TD for successor states; backward and Bellman-Newton operators capturing path compositionality | Abstract |
| [FB, 2103.07945](https://arxiv.org/abs/2103.07945) | Low-rank forward-backward factorization yields near-optimal policies for any reward | Abstract |
| [CRL, 2206.07568](https://arxiv.org/abs/2206.07568) | Inner product of contrastive embeddings is a goal-conditioned value | Abstract |
| [MRN, 2208.08133](https://arxiv.org/abs/2208.08133) | Q as negated metric plus asymmetric residual | Summarized, Abstract |
| [zero-shot study, 2209.14935](https://arxiv.org/abs/2209.14935) | Low-rank forward-backward factorization yields near-optimal policies for any reward | Abstract |
| [IQE, 2211.15120](https://arxiv.org/abs/2211.15120) | Quasimetric model satisfying four desiderata | Summarized, Abstract |
| [QRL, 2304.01203](https://arxiv.org/abs/2304.01203) | Maximize random-pair distance under per-transition constraint; recovers −V | Full, Summarized |
| [Stable CRL, 2306.03346](https://arxiv.org/abs/2306.03346) | Architecture and hyperparameter choices | Abstract |
| [METRA, 2310.08887](https://arxiv.org/abs/2310.08887) | Cover a compact latent metrically tied to state through temporal distance | Abstract |
| [HILP, 2402.15567](https://arxiv.org/abs/2402.15567) | Temporal-structure latent with directional skills | Abstract |
| [CMD, 2406.17098](https://arxiv.org/abs/2406.17098) | Contrastive successor features as a distance satisfying the triangle inequality under stochastic dynamics | Summarized, Abstract |
| [TLDR, 2407.08464](https://arxiv.org/abs/2407.08464) | Temporal-distance representations for Go-Explore-style unsupervised GCRL | Summarized, Snippet |
| [JaxGCRL, 2408.11052](https://arxiv.org/abs/2408.11052) | GPU environments and replay | Abstract |
| [Horizon Generalization, 2501.02709](https://arxiv.org/abs/2501.02709) | Generalizing to distant goals is tied to invariance to planning | Abstract |
| [TD-Flow, 2503.09817](https://arxiv.org/abs/2503.09817) | Flow matching on Bellman paths; intention latent; shaping from occupancy velocity; FB with mocap prior | Abstract, Snippet |
| [1000 Layers, 2503.14858](https://arxiv.org/abs/2503.14858) | Residual depth to 1024 layers in CRL | Summarized, Snippet |
| [FB-CPR, 2504.11054](https://arxiv.org/abs/2504.11054) | Flow matching on Bellman paths; intention latent; shaping from occupancy velocity; FB with mocap prior | Abstract, Snippet |
| [InFOM, 2506.08902](https://arxiv.org/abs/2506.08902) | Flow matching on Bellman paths; intention latent; shaping from occupancy velocity; FB with mocap prior | Abstract, Snippet |
| [ProQ, 2506.18847](https://arxiv.org/abs/2506.18847) | Learned asymmetric distance spreads keypoints; detector keeps them reachable (also F) | Abstract, Snippet |
| [TMD, 2509.20478](https://arxiv.org/abs/2509.20478) | Quasimetric plus contrastive term plus action and temporal invariance losses | Summarized |
| [Dual Goal Reps, 2510.06714](https://arxiv.org/abs/2510.06714) | Represent a state by temporal distances from all states | Abstract |
| [MQE, 2511.07730](https://arxiv.org/abs/2511.07730) | MRN, multistep waypoints, action invariance | Summarized |
| [Eik-QRL/Eik-HiQRL, 2512.12046](https://arxiv.org/abs/2512.12046) | Replace trajectory constraints with an Eikonal PDE, trajectory-free | Full, Summarized |
| [ORS, 2604.20627](https://arxiv.org/abs/2604.20627) | Flow matching on Bellman paths; intention latent; shaping from occupancy velocity; FB with mocap prior | Abstract, Snippet |
| [LAVL/LAN, 2605.25740](https://arxiv.org/abs/2605.25740) | V(s,g) = −‖φS(s) − φG(g)‖₂ with asymmetric encoders, with goal-only subgoal representations in a HIQL-style policy | Full, Abstract |
| [neurips.cc/virtual/2026/157353](https://neurips.cc/virtual/2026/157353) | DeLPI, a depth-recurrent transformer value model on gridworlds (NeurIPS 2026) | Summarized |
| [Ontario Tech](https://ontariotechu.scholaris.ca/bitstreams/f4586de4-7ce5-44e2-bded-ea52e9c29bdf/download) | Quasimetric Decision Transformer, a thesis on RL benchmarks (Ontario Tech) | Summarized |

**Successor, quasimetric and temporal distance near language** (18)

| Source | One-line idea | Read depth |
|---|---|---|
| [Hitting-time quasi-metric, 1801.00413](https://arxiv.org/abs/1801.00413) | Hitting-time quasi-metric is pure math | Abstract |
| [entailment cones, 1804.01882](https://arxiv.org/abs/1804.01882) | Entailment cones modeling entailment direction; not a temporal distance or learned from dynamics | Snippet |
| [box lattices, 1805.06627](https://arxiv.org/abs/1805.06627) | Box lattices modeling entailment direction; not a temporal distance or learned from dynamics | Snippet |
| [AWE, 1809.04047](https://arxiv.org/abs/1809.04047) | AWE, asymmetric text embedding modeling entailment direction; not a temporal distance | Snippet |
| [SR of language, 2202.11190](https://arxiv.org/abs/2202.11190) | Language, space; Cognitive-map model | Abstract |
| [MMKGR, 2209.01416](https://arxiv.org/abs/2209.01416) | Knowledge graphs | Abstract |
| [SR of semantic space, 2210.16062](https://arxiv.org/abs/2210.16062) | 32 animal species; About 30% accuracy | Abstract |
| [SR with word embeddings, 2307.01577](https://arxiv.org/abs/2307.01577) | Concept map; Cognitive-map model | Abstract |
| [SF-GEN, 2311.04921](https://arxiv.org/abs/2311.04921) | Controlled text; Comparable control, cheaper | Abstract |
| [self-supervised KG RL, 2405.13640](https://arxiv.org/abs/2405.13640) | Knowledge graphs | Snippet |
| [dual-agent KG reasoning, 2408.01880](https://arxiv.org/abs/2408.01880) | Knowledge graphs | Abstract |
| [Neural Spacetimes, 2408.13885](https://arxiv.org/abs/2408.13885) | DAG embedding; Quasi-metric plus partial order | Abstract |
| [VLD, 2512.07976](https://arxiv.org/abs/2512.07976) | Navigation; Beats ViNT, VIP on ordinal consistency | Summarized, Abstract |
| [Intrinsic-energy JEPA, 2602.12245](https://arxiv.org/abs/2602.12245) | Theory; JEPA energy ↔ QRL class | Summarized, Abstract |
| [SR spectrum, 2605.11453](https://arxiv.org/abs/2605.11453) | Multi-agent topologies; Spectra to failure modes | Abstract |
| [Word SR, 2605.24585](https://arxiv.org/abs/2605.24585) | WikiText-103; Purity 0.85–0.91 | Summarized |
| [TD-JEPA, 2607.25337](https://arxiv.org/abs/2607.25337) | Control; Two-Room 100.0 vs 97.4 | Abstract |
| [Directed state graphs, 2609.10781](https://arxiv.org/abs/2609.10781) | Directed state graphs uses quasimetric-aware graph rewards in goal-conditioned HRL | Abstract |

### F. Core goal-conditioned RL outside LLMs (119)

Most rows are Abstract or Snippet, and "tried on LLMs" was not searched per method.

**Benchmarks and negative results** (1)

| Source | One-line idea | Read depth |
|---|---|---|
| [Clean Slate for Offline RL, 2504.11453](https://arxiv.org/abs/2504.11453) | Tuning leakage. Undocumented online evaluation for hyperparameter tuning can inflate offline RL numbers: Clean Slate for Offline RL. OGBench says it tunes methods similarly and extensively... | Snippet |

**Capacity and data scaling** (9)

| Source | One-line idea | Read depth |
|---|---|---|
| [2305.19452](https://arxiv.org/abs/2305.19452) | BBF (Schwarzer et al.; ICML 2023). IQM 1.045 on Atari 100K vs EfficientZero 1.020, SR-SPR 0.631. RR 8, 4x-width 15-layer ResNet, n annealed 10→3, γ annealed 0.97→0.997, resets every 40K... | Summarized |
| [2402.05546](https://arxiv.org/abs/2402.05546) | Offline Actor-Critic Scales to Large Models (Springenberg et al.; 2024). Perceiver actor-critic on 132 continuous control tasks, reported as following scaling trends like supervised learning | Abstract |
| [2405.16158](https://arxiv.org/abs/2405.16158) | BRO (Nauman et al.; NeurIPS 2024 spotlight). About 5M-parameter critic (about 77x average SAC), LayerNorm residual blocks, weight decay, resets, optimistic exploration, RR 10. Over 80% of... | Summarized |
| [2410.09754](https://arxiv.org/abs/2410.09754) | Simba (Lee et al.; ICLR 2025 spotlight). Observation normalization, residual feedforward with a linear path, and LayerNorm add a simplicity bias. SAC+Simba matches or exceeds state of the... | Abstract |
| [2502.15280](https://arxiv.org/abs/2502.15280) | SimbaV2 (Lee et al.; ICML 2025 spotlight). Hyperspherical normalization and distributional values with reward scaling; state of the art on 57 tasks in 4 domains | Abstract |
| [2505.23150](https://arxiv.org/abs/2505.23150) | BRC (Nauman et al.; 2025). Large cross-entropy critics with task embeddings, over 280 tasks across 7 benchmarks. No metric values in the abstract | Abstract |
| [2604.18978](https://arxiv.org/abs/2604.18978) | LoRA critics (Apr 2026). Freezes random base matrices and trains only low-rank adapters to limit overfitting and instability in larger critics | Snippet |
| [2608.26659](https://arxiv.org/abs/2608.26659) | LAC (CIKM 2026). Names three failure modes of deep critics (optimization, bootstrap noise amplification, value-range drift) with residual backbones, n-step targets and categorical loss; up... | Abstract |
| [Echo, 2610.37865](https://arxiv.org/abs/2610.37865) | Echo (visual off-policy scaling) surfaced but was not read | Not tagged in notes |

**Discrete and combinatorial settings** (7)

| Source | One-line idea | Read depth |
|---|---|---|
| [kSubS, 2108.11204](https://arxiv.org/abs/2108.11204) | kSubS: transformer predicts the state k steps ahead, low-level policy verifies, value as negative distance | Summarized, Snippet |
| [AdaSubS, 2206.00702](https://arxiv.org/abs/2206.00702) | Generators at several k tried longest-first; verifier filters | Summarized |
| [HDM, 2209.13046](https://arxiv.org/abs/2209.13046) | Q-filtered hindsight BC with Q-values as softmax logits | Summarized |
| [Complete Subgoal Search, 2310.12819](https://arxiv.org/abs/2310.12819) | Add low-level actions to high-level search | Abstract |
| [Stop Regressing Wordle, 2403.03950](https://arxiv.org/abs/2403.03950) | Classification value loss | Summarized, Abstract |
| [Is TD the Gold Standard for Stitching?, 2510.21995](https://arxiv.org/abs/2510.21995) | Lift-and-drop box grid with 6 actions; TD vs MC stitching | Summarized, Abstract |
| [DeepCubeA](https://www.nature.com/articles/s42256-019-0070-z.pdf) | Approximate value iteration backward from the goal, cost-to-go as heuristic in weighted A | Snippet |

**Goal selection and exploration** (21)

| Source | One-line idea | Read depth |
|---|---|---|
| [Asymmetric self-play, 1703.05407](https://arxiv.org/abs/1703.05407) | Alice sets tasks, Bob undoes or repeats | Abstract |
| [GoalGAN, 1705.06366](https://arxiv.org/abs/1705.06366) | Adversarial generator proposes goals at suitable difficulty | Abstract |
| [IMGEP, 1708.02190](https://arxiv.org/abs/1708.02190) | Self-generated goals chosen by intrinsic reward; skills become stepping stones | Abstract |
| [RIG, 1807.04742](https://arxiv.org/abs/1807.04742) | Sample goals from a learned latent prior, with latent reward and relabeling | Abstract |
| [DISCERN, 1811.11359](https://arxiv.org/abs/1811.11359) | Jointly learn policy and goal-achievement reward in a cooperative game | Abstract |
| [Go-Explore, 1901.10995](https://arxiv.org/abs/1901.10995) | Remember promising states, return, then explore; robustify | Abstract |
| [Skew-Fit, 1903.03698](https://arxiv.org/abs/1903.03698) | Learn a max-entropy goal distribution by skewing toward rare states | Abstract |
| [Go-Explore, 2004.12919](https://arxiv.org/abs/2004.12919) | Remember promising states, return, then explore; robustify | Abstract |
| [MEGA, 2007.02832](https://arxiv.org/abs/2007.02832) | Pursue past achieved goals in sparse regions, maximizing entropy of achieved-goal distribution | Abstract |
| [C-learning goal ratio, 2011.08909](https://arxiv.org/abs/2011.08909) | Derives an optimal goal-sampling ratio for Q-learning (also E) | Abstract, Snippet |
| [Asymmetric self-play for manipulation, 2101.04882](https://arxiv.org/abs/2101.04882) | Alice's trajectories relabeled as goal demos for Bob | Abstract |
| [XLand, 2107.12808](https://arxiv.org/abs/2107.12808) | Continually changing task distribution in generated 3D multi-agent worlds | Abstract |
| [language goals in textual environments, 2207.04118](https://arxiv.org/abs/2207.04118) | Language goals in textual environments (Teodorescu et al.) | Snippet |
| [PEG, 2303.13002](https://arxiv.org/abs/2303.13002) | Plan goals through a world model to maximize exploration value | Abstract |
| [OMNI, 2306.01711](https://arxiv.org/abs/2306.01711) | Foundation model as a model of human interestingness, filtering learnable tasks | Abstract, Snippet |
| [Single Goal, 2408.05804](https://arxiv.org/abs/2408.05804) | CRL with one hard goal; skills and directed exploration emerge | Abstract |
| [CE², 2411.01396](https://arxiv.org/abs/2411.01396) | Explore edges of latent state clusters, then launch exploration | Snippet |
| [SSE, 2506.21039](https://arxiv.org/abs/2506.21039) | Graph-based HRL; Frontier Experience Replay uses failures and partial successes to mark reachability | Abstract, Snippet |
| [SIERL, 2602.00460](https://arxiv.org/abs/2602.00460) | Select frontier sub-goal by cost-to-come and cost-to-go at episode start | Snippet |
| [Autotelic LLM exploration](https://neurips.cc/virtual/2024/101056) | LLM writes goals as reward code, sampled by learning progress | Abstract, Snippet |
| [Reset-free goal selection](https://scholarlypublications.universiteitleiden.nl/access/item%3A4196078/download) | Studies selection without episodic resets | Snippet |

**Hierarchical and subgoal methods, graph planning** (12)

| Source | One-line idea | Read depth |
|---|---|---|
| [FuN, 1703.01161](https://arxiv.org/abs/1703.01161) | Manager sets abstract goals, Worker acts | Abstract, Snippet |
| [HAC, 1712.00948](https://arxiv.org/abs/1712.00948) | Each level learns as if lower levels were already optimal, with hindsight | Abstract |
| [HIRO, 1805.08296](https://arxiv.org/abs/1805.08296) | High-level goals with off-policy correction | Abstract |
| [SoRB, 1906.05253](https://arxiv.org/abs/1906.05253) | Replay buffer nodes, goal value edge weights, graph search | Abstract |
| [SGT, 1906.05329](https://arxiv.org/abs/1906.05329) | Recursive midpoint trajectory prediction, tree DP equation in place of Bellman | Abstract |
| [LEAP, 1911.08453](https://arxiv.org/abs/1911.08453) | Goal-conditioned policies as planner actions | Abstract |
| [SIR, 2103.07607](https://arxiv.org/abs/2103.07607) | Reduce a hard task to a solved one, then self-imitate | Abstract |
| [RIS, 2107.00541](https://arxiv.org/abs/2107.00541) | Halfway subgoals define a prior policy in KL-constrained PI; training only | Abstract |
| [HIPS, 2301.12962](https://arxiv.org/abs/2301.12962) | RL-found subgoals plus VQ generative subgoal planner | Abstract |
| [GAS, 2506.07744](https://arxiv.org/abs/2506.07744) | Temporal-distance representation; filter by Temporal Efficiency; cluster; Dijkstra; low-level DDPG+BC | Summarized |
| [FB π-Switch, 2605.13207](https://arxiv.org/abs/2605.13207) | Hierarchy from one FB representation via switching | Summarized, Abstract |
| [CFHRL, 2605.28127](https://arxiv.org/abs/2605.28127) | Reachability-frontier graph; recursive refinement until locally executable; quasimetric keypoints | Abstract, Snippet |

**Large discrete and sequence action spaces** (17)

| Source | One-line idea | Read depth |
|---|---|---|
| [2001.08116](https://arxiv.org/abs/2001.08116) | Amortized Q-learning (2020). Learned proposal for max, on thousands of discrete actions. Foundational | Snippet |
| [2104.06303](https://arxiv.org/abs/2104.06303) | Sampled MuZero (Hubert et al.; 2021). Sample-based policy iteration over K sampled actions. Go (362 actions): K=50 closely approaches all-action baseline, K from 15 to 100 tested. Ms.... | Summarized |
| [2106.01345](https://arxiv.org/abs/2106.01345) | Decision Transformer (Chen et al.; 2021). Masked transformer conditioned on return-to-go, no value function. Atari K=30 (Pong 50): Breakout 267.5 vs CQL 211.1; competitive with CQL on 3 of... | Full |
| [2106.02039](https://arxiv.org/abs/2106.02039) | Trajectory Transformer (Janner, Li, Levine; NeurIPS 2021). Discretizes each state and action dimension independently into tokens and plans by reward-biased beam search, with reward-to-go... | Full |
| [2209.03993](https://arxiv.org/abs/2209.03993) | DT successors. QDT relabels returns-to-go with a learned Q to get stitching | Snippet |
| [2305.01738](https://arxiv.org/abs/2305.01738) | Factored Q (Tang et al.; NeurIPS 2022). Linear Q decomposition over sub-actions, zero bias in some settings and a better bias-variance tradeoff otherwise, in healthcare-motivated data | Abstract |
| [2307.02484](https://arxiv.org/abs/2307.02484) | Elastic DT varies history length at test time to switch trajectories, NeurIPS 2023 | Abstract |
| [2312.13716](https://arxiv.org/abs/2312.13716) | CGDT uses critic guidance | Snippet |
| [2405.10310](https://arxiv.org/abs/2405.10310) | Stochastic Q-learning (2024). Makes maximization sublinear through stochastic max over action subsets | Snippet |
| [2405.17098](https://arxiv.org/abs/2405.17098) | QT adds a Q-maximization term to the transformer loss | Snippet |
| [2407.01310](https://arxiv.org/abs/2407.01310) | Multi-state-action tokenization handles multi-discrete spaces | Snippet |
| [2410.21151](https://arxiv.org/abs/2410.21151) | BraVE (Landers et al.; revised Jan 2026). Tree-structured action traversal evaluates a linear number of joint actions while keeping sub-action dependencies. Up to 20x better than prior... | Abstract |
| [2503.01919](https://arxiv.org/abs/2503.01919) | SEQUOIA (ICLR 2025). Optimizes a Q-network over a combinatorial action set at each step | Snippet |
| [2509.22963](https://arxiv.org/abs/2509.22963) | Discrete diffusion policies (Ma et al.; revised May 2026). Policy mirror descent defines a target and the diffusion model matches it, stabilizing learning, on DNA sequence design... | Abstract |
| [2510.05285](https://arxiv.org/abs/2510.05285) | An October 2025 paper names stitching and action extrapolation as DT's two core difficulties and uses Q gradients to adjust actions | Snippet |
| [2601.04441](https://arxiv.org/abs/2601.04441) | SPIN (Landers et al.; Jan 2026). Pretrains and freezes an action structure model, then fits light policy heads. Up to 39% better return and up to 12.8x faster convergence on discrete DM... | Abstract |
| [2602.08616](https://arxiv.org/abs/2602.08616) | DGRL (Hoppe, Schiffer, Akkerman, van Heeswijk; 2026). Continuous proto-action; samples a neighborhood per dimension, reducing search to O(N·K); regresses the actor to a softmax-weighted... | Summarized |

**Off-policy scaling and policy extraction** (2)

| Source | One-line idea | Read depth |
|---|---|---|
| [2509.06863](https://arxiv.org/abs/2509.06863) | floq (Agrawalla, Nauman, Agrawal, Kumar; 2025). Parameterizes the Q-function as a velocity field trained by TD, with integration steps as a capacity knob; nearly 1.8x over evaluated... | Abstract |
| [2608.20909](https://arxiv.org/abs/2608.20909) | Decoupling Policy Extraction (Aug 2026). Actor models only behavior; a critic reranks candidate actions at inference. No numbers in the abstract | Abstract |

**Offline and long-horizon families** (19)

| Source | One-line idea | Read depth |
|---|---|---|
| [GCSL, 1912.06088](https://arxiv.org/abs/1912.06088) | Iterated relabel and imitate, bound on RL objective | Abstract |
| [Actionable Models, 2104.07749](https://arxiv.org/abs/2104.07749) | Offline goal Q-learning with relabeling, real cameras | Abstract |
| [WGCSL, 2202.04478](https://arxiv.org/abs/2202.04478) | Discount, advantage and best-advantage weights | Abstract |
| [GoFAR, 2206.03023](https://arxiv.org/abs/2206.03023) | Goal reaching as occupancy matching; regression without relabeling | Abstract |
| [HIQL, 2307.11949](https://arxiv.org/abs/2307.11949) | Action-free value, latent subgoal high level | Abstract |
| [GCIVL/GCIQL, 2410.20092](https://arxiv.org/abs/2410.20092) | Goal-conditioned implicit value and Q learning | Summarized, Snippet |
| [OTA, 2505.12737](https://arxiv.org/abs/2505.12737) | Option-aware value updates | Abstract |
| [Horizon Reduction/SHARSA, 2506.04168](https://arxiv.org/abs/2506.04168) | SARSA subgoal value with best-of-N rejection, flow BC | Full, Summarized |
| [Q-chunking, 2507.07969](https://arxiv.org/abs/2507.07969) | Critic scores h actions | Summarized |
| [GCHR, 2508.06108](https://arxiv.org/abs/2508.06108) | Relabeling-regularized online methods surfaced earlier and now read. HInt (Chuck et al.; ICLR 2025) filters relabeling to trajectories with object-object interactions, defined by a null... | Abstract, Snippet |
| [TRL, 2510.22512](https://arxiv.org/abs/2510.22512) | Triangle-inequality targets, in-trajectory midpoints with expectile | Full, Summarized |
| [DQC, 2512.10926](https://arxiv.org/abs/2512.10926) | Long critic chunk, short policy chunk, distilled partial critic | Full, Summarized |
| [2602.01962](https://arxiv.org/abs/2602.01962) | Zero-Shot Off-Policy Learning (2026). Links FB to low-rank occupancy correction from data alone | Snippet |
| [Hierarchical Implicit Flow Q, 2604.08960](https://arxiv.org/abs/2604.08960) | Mean-flow HIQL with LeJEPA goal loss | Abstract |
| [ChronoForest, 2606.06618](https://arxiv.org/abs/2606.06618) | Closed-loop multi-tree diffusion planning with bridge search and route re-solving | Abstract |
| [DCRL, 2609.02237](https://arxiv.org/abs/2609.02237) | Balanced binary tree over a segment. Leaves train before parents using exact factorization of the observed route, with separate propagation across trajectories for optimality | Full, Abstract |
| [GTRL, 2609.33259](https://arxiv.org/abs/2609.33259) | TRL plus one-step target, dataset-wide goals, hindsight weight | Summarized |
| [GITA, 2610.00849](https://arxiv.org/abs/2610.00849) | One k-conditioned value with advantages aggregated over k in a set; high-level AWR on exp-then-average weights; k_opt ≈ −d·log γ in an idealized model | Summarized, Abstract |
| [BGP, 2610.40130](https://arxiv.org/abs/2610.40130) | Branch-point graph nodes with local segment edges | Summarized |

**Origins and turning points** (13)

| Source | One-line idea | Read depth |
|---|---|---|
| [White et al. 2012, 1206.6262](https://arxiv.org/abs/1206.6262) | 2011: Horde (Sutton et al.; AAMAS, pp. 761-768): many demons, each an off-policy GVF with its own policy, reward and termination: Learn general world knowledge from unsupervised... | Snippet |
| [HER, 1707.01495](https://arxiv.org/abs/1707.01495) | HER works with an arbitrary off-policy algorithm | Abstract |
| [HPG, 1711.06006](https://arxiv.org/abs/1711.06006) | Hindsight Policy Gradients: the gradient is expressible using trajectories for original goal g' via a product of p(a_k / s_k, g, θ) / p(a_k / s_k, g', θ) up to the previous action, assuming... | Summarized, Abstract, Snippet |
| [TDM, 1802.09081](https://arxiv.org/abs/1802.09081) | 2018: TDM and RIG: TDM: goal values trained model-free for model-based control. RIG: goals from raw images with a learned reward | Abstract |
| [Rewriting History, 2002.11089](https://arxiv.org/abs/2002.11089) | Hindsight is inverse RL.: Eysenbach, Geng, Levine, Salakhutdinov. It generalizes relabeling to arbitrary task classes | Abstract |
| [Liu, Zhu, Zhang, IJCAI-ECAI 2022 survey track, 2201.08299](https://arxiv.org/abs/2201.08299) | Seed surveys: Liu, Zhu, Zhang, IJCAI-ECAI 2022 survey track and Colas et al., JAIR 2022, which frames "autotelic" agents and classifies goal representations. I read neither in full, so... | Abstract |
| [Ghugare et al. 2024, 2401.11237](https://arxiv.org/abs/2401.11237) | Stitching. Stitching is combinatorial generalization, so supervised RL should not stitch even with big data and models; temporal augmentation helps; authors suggest relevance to text.... | Summarized, Abstract |
| [Beyond Success Rates, 2602.05459](https://arxiv.org/abs/2602.05459) | Peak success hides brittleness. Töpperwien, Mohan, Lindauer argue best-tuned success conceals extractability: under a shared AWR extractor, on GCIQL, GCIVL, QRL, CRL across AntMaze, Cube... | Abstract, Snippet |
| [Learning to Achieve Goals](https://mlanthology.org/ijcai/1993/kaelbling1993ijcai-learning) | 1993: Learning to Achieve Goals (Kaelbling; IJCAI, pp. 1094-1099): DG-learning: Q-learning can handle changing goals but ignores their structure. Goal knowledge should transfer. Tested in a... | Abstract |
| [Feudal RL](https://papers.nips.cc/paper/1992/hash/d14220ee66aeec73c49038385428ec4c-Abstract.html) | 1992/93: Feudal RL (Dayan, Hinton; NIPS 5): a Q-learning hierarchy where managers set tasks for sub-managers: Learning time scales badly; work at multiple resolutions | Snippet |
| [Options](https://people.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf) | 1999: Options (Sutton, Precup, Singh; AIJ 112): closed-loop temporally extended actions, an SMDP layer, intra-option learning: Temporal abstraction in the MDP framework | Snippet |
| [UVFA](https://proceedings.mlr.press/v37/schaul15.html) | 2015: UVFA (Schaul et al.; ICML): V(s,g), factorized into state and goal embeddings: Generalize values to unseen goals | Abstract |
| [Horde](https://www.cs.huji.ac.il/~jeff/aamas11/papers/A6_R70.pdf) | 2011: Horde (Sutton et al.; AAMAS, pp. 761-768): many demons, each an off-policy GVF with its own policy, reward and termination: Learn general world knowledge from unsupervised... | Snippet |

**Theory of relabeling and non-state goals** (9)

| Source | One-line idea | Read depth |
|---|---|---|
| [Generalized Hindsight, 2002.11708](https://arxiv.org/abs/2002.11708) | Approximate IRL finds a task the behavior suits | Abstract |
| [Goal misgeneralization, 2105.14111](https://arxiv.org/abs/2105.14111) | Not a relabeling method | Abstract |
| [Röder et al., 2204.04308](https://arxiv.org/abs/2204.04308) | Hindsight instructions | Snippet |
| [Paster, McIlraith, Ba, 2205.15967](https://arxiv.org/abs/2205.15967) | Return-conditioned analogue. DT and RvS fail because returns reflect chance; ESPER conditions on cluster-average return, tested on 2048 and Connect Four | Abstract |
| [Goal-conditioned GFlowNets, 2306.04620](https://arxiv.org/abs/2306.04620) | Goal is a cosine-defined focus region, HER on missed goals | Snippet |
| [Multi-step off-policy bias analysis, 2311.17565](https://arxiv.org/abs/2311.17565) | Multi-step off-policy bias analysis remains unopened | Snippet |
| [HInt, 2505.03172](https://arxiv.org/abs/2505.03172) | Filter relabels by counterfactual interaction | Abstract, Snippet |
| [RADT, 2505.19337](https://arxiv.org/abs/2505.19337) | Hindsight relabel on avoid regions, prompts as tokens | Abstract |
| [neurips.cc/virtual/2022/59623](https://neurips.cc/virtual/2022/59623) | HER as divergence minimization. Under the {−1,0} reward, multi-goal Q-learning with HER is a special case of minimizing an f-divergence imitation objective (Lemma 4.3). Naive BC on... | Snippet |

**Transfer to other domains** (9)

| Source | One-line idea | Read depth |
|---|---|---|
| [Goal-oriented ITS, 2312.10053](https://arxiv.org/abs/2312.10053) | Goal-conditioned education policy | Snippet |
| [pbn-STAC, 2402.08491](https://arxiv.org/abs/2402.08491) | Deep RL control on probabilistic Boolean gene networks | Snippet |
| [MOGCSL, 2412.08911](https://arxiv.org/abs/2412.08911) | GCSL with vector goals, filters uninformative instances | Snippet |
| [LLMol, 2607.19044](https://arxiv.org/abs/2607.19044) | Goal-conditioned sequence prediction, supervised then GRPO with verifiable rewards | Snippet |
| [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Asmani%20Yamin%20Megan%20Santhumayor%20Katie%20Liu%20submission_416286923/cs224r_final_report__Copy_.pdf) | Assemble BRICS fragments to match a property vector | Snippet |
| [Compositional Perturbation Planning](https://neurips.cc/virtual/2026/172657) | Goal-conditioned GFlowNet proposing TF cocktails with a causal world model | Snippet |
| [GoalRec](https://ojs.aaai.org/index.php/AAAI/article/view/16569) | Disentangled UVF, reward-independent world model | Snippet |
| [Mirhoseini et al.](https://research.google/blog/chip-design-with-deep-reinforcement-learning/) | Sequential macro placement with a pretrained policy | Snippet |
| [DiRL](https://www.biorxiv.org/content/10.64898/2025.12.09.693267.full.pdf) | Target cell type as goal, single goal-conditioned actor-critic over a cell foundation model | Snippet |

### G. Goal selection: curricula, generated tasks, exploration (179)

Lower recall for curiosity, meta-RL, reward-hacking and autotelic terms, whose arXiv queries never ran. Most rows are Abstract-tier claims.

**Bandits and learned curricula** (8)

| Source | One-line idea | Read depth |
|---|---|---|
| [DUMP, 2504.09710](https://arxiv.org/abs/2504.09710) | UCB across data distributions by advantage | Abstract |
| [SEC, 2505.14970](https://arxiv.org/abs/2505.14970) | Non-stationary bandit over categories, reward is absolute advantage | Summarized |
| [Actor-Curator, 2602.20532](https://arxiv.org/abs/2602.20532) | Neural curator trained on post-update improvement | Summarized |
| [Manifold Bandits, 2606.19750](https://arxiv.org/abs/2606.19750) | Bayesian bandit over a task tree in latent space | Abstract |
| [TAC, 2606.25178](https://arxiv.org/abs/2606.25178) | Adds gradient-alignment transferability across domains | Abstract |
| [TDCS, 2608.17268](https://arxiv.org/abs/2608.17268) | Relative Transfer across difficulty levels | Abstract |
| [PAC, 2608.30528](https://arxiv.org/abs/2608.30528) | Thompson sampling on advantage scaled by reward progress | Summarized |
| [PGB, 2610.25704](https://arxiv.org/abs/2610.25704) | Cluster projected gradients into arms, predict future utility | Summarized |

**Countdown uses and testbeds** (29)

| Source | One-line idea | Read depth |
|---|---|---|
| [Tree of Thoughts, 2305.10601](https://arxiv.org/abs/2305.10601) | Game of 24: Countdown's fixed-target case: Yes | Not tagged in notes |
| [Stream of Search, 2404.03683](https://arxiv.org/abs/2404.03683) | Countdown as generalized Game of 24, search-strategy data; Early Countdown data; Park et al. cite it for the standard generator | Snippet |
| [Four Habits, 2503.01307](https://arxiv.org/abs/2503.01307) | Countdown; Qwen far exceeds Llama under the same RL | Summarized |
| [RL is all you need, 2503.09512](https://arxiv.org/abs/2503.09512) | Dataset from HF; 850 steps, batch size 2; 4 of 5 benchmarks improve | Summarized |
| [To Backtrack, 2504.07052](https://arxiv.org/abs/2504.07052) | 500K questions; DFS solves 57%; Sequential search underperforms parallel on Countdown | Summarized |
| [RLSR, 2505.08827](https://arxiv.org/abs/2505.08827) | 2,000 synthetic problems; 36% generate, 96% verify | Summarized |
| [RL in Name Only, 2505.13697](https://arxiv.org/abs/2505.13697) | Countdown, GSM8K; Filtered iterative SFT comparable to GRPO | Abstract |
| [Backtracking depth, 2505.24273](https://arxiv.org/abs/2505.24273) | Eight tasks; Best backtrack depth is one for Countdown | Abstract |
| [VL Norm, 2509.07558](https://arxiv.org/abs/2509.07558) | Countdown; Up to 2.67x faster with DAPO | Abstract |
| [ES at scale, 2509.24372](https://arxiv.org/abs/2509.24372) | Countdown; ES significantly better than RL, per the paper's text | Summarized |
| [f(g(x)) composition, 2509.25123](https://arxiv.org/abs/2509.25123) | Trains on string functions; unseen Level-3 Countdown as transfer target; 35% on Level-3 Countdown with prerequisite atomic skills | Summarized |
| [2510.04019](https://arxiv.org/abs/2510.04019) | Diffusion LLM work using Countdown; reports +59.4 | Abstract |
| [Verifier-free, 2511.21667](https://arxiv.org/abs/2511.21667) | Countdown; +13.7% over verifier-free baselines | Abstract |
| [Skill composition, 2512.01775](https://arxiv.org/abs/2512.01775) | Train n in {3,4}; test 3, 4, 5, 6; balanced by canonical pattern; n=5 Pass@32 nearly 70%; n=6 about 40% | Summarized |
| [2512.03759](https://arxiv.org/abs/2512.03759) | Diffusion LLM work using Countdown | Abstract |
| [Comparative PPO/GRPO/DAPO, 2512.07611](https://arxiv.org/abs/2512.07611) | Countdown only; Larger group size more stable and accurate; DS did not help | Summarized |
| [Shape of Thought, 2512.22255](https://arxiv.org/abs/2512.22255) | Countdown among 4; Incorrect traces can still help | Abstract |
| [2601.20339](https://arxiv.org/abs/2601.20339) | Diffusion LLM work using Countdown | Abstract |
| [Countdown-Code, 2603.07084](https://arxiv.org/abs/2603.07084) | 4,000 train, 1,000 validation; harness editable; 1% contamination seeds hacking | Full, Summarized |
| [Premature confidence, 2605.24396](https://arxiv.org/abs/2605.24396) | Countdown; 3.2x, +42.0pp | Abstract |
| [ReuseRL, 2605.31509](https://arxiv.org/abs/2605.31509) | Countdown-Stepwise; Better ID and OOD than GRPO | Abstract |
| [Hacker-Fixer, 2606.08960](https://arxiv.org/abs/2606.08960) | Audit: 323 of 1,968 terminal-agent tasks (16%) hackable from the description alone. A hacker-fixer loop takes KernelBench from 62% to 0% | Not tagged in notes |
| [CPE, 2606.29604](https://arxiv.org/abs/2606.29604) | Countdown; 85% vs GRPO 87% | Abstract |
| [Online IL, 2606.30445](https://arxiv.org/abs/2606.30445) | Countdown; Used as realizable expert task | Summarized |
| [Rewrite grammar, 2607.07646](https://arxiv.org/abs/2607.07646) | Rewrite grammar: Audited pretraining and RL composition: Yes | Not tagged in notes |
| [Tool RL, 2608.28447](https://arxiv.org/abs/2608.28447) | Fresh 1,024 held-out, no exact overlap; Tool-DAPO 35.8 to 66.0 pass@1 | Abstract |
| [CanvasAnneal, 2609.13060](https://arxiv.org/abs/2609.13060) | Diffusion LLM work using Countdown | Abstract |
| [ArgGYM, 2609.38409](https://arxiv.org/abs/2609.38409) | ArgGYM: Defeasible reasoning, 12 tasks, 15 curriculum configurations: Yes, symbolic engine | Not tagged in notes |
| [RLiD, 2611.02455](https://arxiv.org/abs/2611.02455) | Plain Countdown and "Countdown-after" variant; Plain Countdown weak at 1.5B; distilled 70.2 vs teacher 67.4 on variant | Summarized |

**Exploration and diversity in rollouts** (16)

| Source | One-line idea | Read depth |
|---|---|---|
| [Entropy advantage, 2506.14758](https://arxiv.org/abs/2506.14758) | Per-token entropy added to advantage | Abstract |
| [Pass@k training, 2508.10751](https://arxiv.org/abs/2508.10751) | Reward is Pass@k | Abstract |
| [Outcome-based, 2509.06941](https://arxiv.org/abs/2509.06941) | UCB over final answers, batch repetition penalty | Abstract |
| [CDE, 2509.09675](https://arxiv.org/abs/2509.09675) | Perplexity and multi-head critic variance | Abstract |
| [Evol-RL, 2509.15194](https://arxiv.org/abs/2509.15194) | Majority vote plus embedding novelty, label-free | Abstract |
| [ROVER, 2509.24981](https://arxiv.org/abs/2509.24981) | Q-values of a uniform random policy (also D) | Full, Summarized |
| [HAMMER, 2509.25240](https://arxiv.org/abs/2509.25240) | Diversity-ordered training data | Abstract |
| [MERCI, 2510.16614](https://arxiv.org/abs/2510.16614) | Coin Flipping Network pseudo-counts over trajectories | Abstract |
| [LATR, 2510.24302](https://arxiv.org/abs/2510.24302) | Branch and prune during rollouts | Summarized |
| [Differential smoothing, 2511.19942](https://arxiv.org/abs/2511.19942) | Provable correctness and diversity | Abstract |
| [G²RL, 2512.15687](https://arxiv.org/abs/2512.15687) | Novel gradient directions get reward scaling | Abstract |
| [TRE, 2602.03635](https://arxiv.org/abs/2602.03635) | Entropy limited to trust region | Summarized |
| [LIE, 2602.11748](https://arxiv.org/abs/2602.11748) | Length reward with redundancy penalty | Abstract |
| [EXPO, 2605.09923](https://arxiv.org/abs/2605.09923) | Adaptive KL and Gaussian curriculum | Abstract |
| [Locked at the Entrance, 2608.29188](https://arxiv.org/abs/2608.29188) | Enumerate Countdown solution families | Abstract |
| [DATPO, 2609.08650](https://arxiv.org/abs/2609.08650) | Difficulty-adaptive tree with sentence entropy | Abstract |

**Fixed and closed-loop schedules, and theory** (14)

| Source | One-line idea | Read depth |
|---|---|---|
| [Light-R1, 2503.10460](https://arxiv.org/abs/2503.10460) | Staged difficulty across SFT, DPO, RL | Abstract |
| [FastCuRL, 2503.17287](https://arxiv.org/abs/2503.17287) | Stage-wise context scaling | Abstract |
| [Learning Like Humans, 2505.08364](https://arxiv.org/abs/2505.08364) | Re-estimate difficulty periodically | Snippet |
| [Reasoning Gym curriculum, 2505.24760](https://arxiv.org/abs/2505.24760) | Advance at 70% over 20 steps | Summarized |
| [E2H Reasoner, 2506.06632](https://arxiv.org/abs/2506.06632) | Probabilistic easy-to-hard, cosine and Gaussian | Summarized |
| [Provable curriculum, 2511.07372](https://arxiv.org/abs/2511.07372) | Polynomial vs exponential sample complexity | Summarized |
| [AdaCuRL, 2511.09478](https://arxiv.org/abs/2511.09478) | Coarse-to-fine estimation, revisiting | Abstract |
| [Implicit curriculum, 2602.14872](https://arxiv.org/abs/2602.14872) | Outcome rewards induce implicit curriculum; grokking-type transitions | Abstract |
| [Rethinking E2H, 2603.27226](https://arxiv.org/abs/2603.27226) | Fixed-budget comparison of schedules | Summarized |
| [Bauer et al., 2604.18381](https://arxiv.org/abs/2604.18381) | Data composition | Summarized |
| [Curriculum II, 2606.27721](https://arxiv.org/abs/2606.27721) | Curriculum weakens reference-model coverage to block length | Abstract |
| [AdaC-GRPO, 2610.13184](https://arxiv.org/abs/2610.13184) | Online zone tracking | Abstract |
| [Step Harder, 2610.13669](https://arxiv.org/abs/2610.13669) | Staged bands by current pass rate | Summarized |
| [ClosedLoopGaussian, 2610.39056](https://arxiv.org/abs/2610.39056) | Probes every 100 steps adapt pace and spread | Full |

**Model-generated problems and self-play** (34)

| Source | One-line idea | Read depth |
|---|---|---|
| [eva, 2411.00062](https://arxiv.org/abs/2411.00062) | Creator and solver with regret signal, PLR-style | Abstract |
| [Absolute Zero, 2505.03335](https://arxiv.org/abs/2505.03335) | Propose code tasks, executor verifies, proposer reward peaks at partial solvability | Summarized |
| [SeRL, 2505.20347](https://arxiv.org/abs/2505.20347) | Self-instruction, majority-vote rewards | Abstract |
| [SPIRAL, 2506.24119](https://arxiv.org/abs/2506.24119) | Zero-sum games | Abstract |
| [R-Zero, 2508.05004](https://arxiv.org/abs/2508.05004) | Challenger at edge of Solver ability | Summarized |
| [SvS, 2508.14029](https://arxiv.org/abs/2508.14029) | Variational problems with identical answers from correct solutions | Summarized |
| [Language Self-Play, 2509.07414](https://arxiv.org/abs/2509.07414) | Challenger and Solver in one model | Abstract |
| [SPELL, 2509.23863](https://arxiv.org/abs/2509.23863) | Questioner, responder, verifier | Abstract |
| [SPICE, 2510.24684](https://arxiv.org/abs/2510.24684) | Challenger mines corpus | Summarized |
| [Understanding self-play, 2510.27072](https://arxiv.org/abs/2510.27072) | Dynamics of AZR | Summarized |
| [Agent0, 2511.16043](https://arxiv.org/abs/2511.16043) | Curriculum agent plus tool executor | Abstract |
| [PSV, 2512.18160](https://arxiv.org/abs/2512.18160) | Formal verifier grades proposals | Summarized |
| [GenEnv, 2512.19682](https://arxiv.org/abs/2512.19682) | Simulator aligned to agent's zone of development | Abstract |
| [DéjàQ, 2601.01931](https://arxiv.org/abs/2601.01931) | MAP-Elites archive, LLM mutators, learnability score | Summarized |
| [SOAR, 2601.18778](https://arxiv.org/abs/2601.18778) | Teacher rewarded by student gain on hard set (bilevel meta-RL) | Summarized |
| [GASP (adversarial), 2602.00173](https://arxiv.org/abs/2602.00173) | Corrupted context as curriculum | Abstract |
| [Tool-R0, 2602.21320](https://arxiv.org/abs/2602.21320) | Self-play for tool calling | Abstract |
| [Self-Play Only Evolves, 2603.02218](https://arxiv.org/abs/2603.02218) | Position on learnable information gain | Abstract |
| [Prism, 2603.13309](https://arxiv.org/abs/2603.13309) | Cross-iteration coverage over embedding partition plus difficulty gate | Summarized |
| [SAGE, 2603.15255](https://arxiv.org/abs/2603.15255) | Critic filters to prevent curriculum drift | Abstract |
| [GASP (coding), 2603.15957](https://arxiv.org/abs/2603.15957) | Goalpost-guided asymmetric self-play | Abstract |
| [VHG, 2605.06660](https://arxiv.org/abs/2605.06660) | Verifier validity plus solver difficulty | Abstract |
| [Seirênes, 2605.11636](https://arxiv.org/abs/2605.11636) | Adversarial distractor generation | Abstract |
| [D²Evo, 2605.17037](https://arxiv.org/abs/2605.17037) | Dual difficulty-aware generator | Abstract |
| [INFUSER, 2606.09052](https://arxiv.org/abs/2606.09052) | Generator rewarded by influence on target distribution | Abstract |
| [SPADE, 2608.19197](https://arxiv.org/abs/2608.19197) | LLM writes executable gym environments; regret from hint gap | Summarized |
| [LURE, 2608.21871](https://arxiv.org/abs/2608.21871) | Pursuit-evasion self-play | Abstract |
| [OptiScribe, 2609.37356](https://arxiv.org/abs/2609.37356) | Challenger rewarded by solver hardness | Abstract |
| [GameSmith, 2610.13995](https://arxiv.org/abs/2610.13995) | Synthesized games | Abstract |
| [Explorer-Zero, 2610.19868](https://arxiv.org/abs/2610.19868) | Proposer explores, records states as goals | Abstract |
| [On-Policy Self-Training, 2610.32770](https://arxiv.org/abs/2610.32770) | Topics only, self-generated QA | Abstract |
| [MTA-Zero, 2610.33799](https://arxiv.org/abs/2610.33799) | Goldilocks generator reward | Abstract |
| [PhysEvolve, 2610.34921](https://arxiv.org/abs/2610.34921) | Model proposes simulator worlds | Abstract |
| [Allen and Stäblein, CS224R](https://cs224r.stanford.edu/projects/pdfs/Finn%20Staeblein%20submission_416286016/CS244r_final_report-2.pdf) | Conjecturer and prover on Countdown | Summarized |

**Multi-task training, conditioning and meta-RL** (9)

| Source | One-line idea | Read depth |
|---|---|---|
| [MAGELLAN, 2502.07709](https://arxiv.org/abs/2502.07709) | Predict learning progress over goal embeddings (also F) | Summarized, Abstract |
| [ReMA, 2503.09501](https://arxiv.org/abs/2503.09501) | Meta-thinking and execution agents (also H) | Full, Abstract |
| [RLT, 2506.08388](https://arxiv.org/abs/2506.08388) | RL-trained teacher, reward is student test | Summarized |
| [MO-GRPO, 2509.22047](https://arxiv.org/abs/2509.22047) | Normalize multi-reward advantage | Abstract, Snippet |
| [LaMer, 2512.16848](https://arxiv.org/abs/2512.16848) | Cross-episode meta-RL plus reflection | Abstract |
| [Orbit, 2602.04089](https://arxiv.org/abs/2602.04089) | Cross-episode meta-RL | Abstract |
| [GoLongRL, 2605.19577](https://arxiv.org/abs/2605.19577) | Task-level mean normalization with difficulty weights | Abstract |
| [MetaEvolve, 2607.21971](https://arxiv.org/abs/2607.21971) | Train self-refinement on code | Abstract |
| [CorrGRPO, 2609.36820](https://arxiv.org/abs/2609.36820) | Normalize multi-reward advantage | Abstract, Snippet |

**Other goal-selection sources** (9)

| Source | One-line idea | Read depth |
|---|---|---|
| [PAIRED, 2012.02096](https://arxiv.org/abs/2012.02096) | Classical references checked only by search results | Not tagged in notes |
| [autotelic survey, 2012.09830](https://arxiv.org/abs/2012.09830) | Classical references checked only by search results | Abstract |
| [Spurious Rewards, 2506.10947](https://arxiv.org/abs/2506.10947) | Random rewards gave Qwen2.5-Math-7B +21.4 on MATH-500 vs +29.1 from real rewards, in a search summary | Abstract |
| [Reasoning or Memorization, 2507.10532](https://arxiv.org/abs/2507.10532) | A rival account attributes these gains largely to contamination, and finds only accurate rewards help on clean data | Full |
| [Goal selection, 2603.03295](https://arxiv.org/abs/2603.03295) | LLM goal selection differs from humans; cautions against replacing human goal selection with current models | Snippet |
| [Compositional reasoning, 2609.19465](https://arxiv.org/abs/2609.19465) | Composition is asymmetric: decomposed-skill training does not reliably transfer to composed tasks, while composed-task training transfers back more readily | Not tagged in notes |
| [Citrenbaum, Cowan, Echarghaoui](https://cs224r.stanford.edu/projects/pdfs/Cole%20A%20Citrenbaum%20Noah%20Cowan%20Aymen%20Echarghaoui%20submission_416280760/Final_Project_CS224R_OT_based_Curriculum_Learning__Copy_-3.pdf) | Optimal-transport curriculum: overall pass@1 about 0.57 for both arms, with gains on harder bins (+0.15, +0.10, +0.09) and small losses on the easiest | Not tagged in notes |
| [Chan, Huang, Zhang](https://cs224r.stanford.edu/projects/pdfs/Darren%20Chan%20Jayna%20Grace%20Huang%20Sophie%20Zhang%20submission_416260291/CS224R_Final_Report.pdf) | Adaptive curriculum 59.3%, online 58.9%, fixed 57.5%, baseline 53.9%. Hard bucket 12.5 to 20.7. Accuracy fell to 43.6% at 16 buckets | Not tagged in notes |
| [Weisdorf, Bollyky](https://cs224r.stanford.edu/projects/pdfs/Louis%20Weisdorf%20Laszlo%20Bollyky%20submission_416271112/CS_224R___Final_Project_Report.pdf) | LLM-scored tiers: Pass@1 60.6%, about 5 points above uniform and heuristic tiers; Pass@16 76.0 vs 72.0 | Not tagged in notes |

**Pitfall sources for selection and generation** (6)

| Source | One-line idea | Read depth |
|---|---|---|
| [CoT distribution lens, 2508.01191](https://arxiv.org/abs/2508.01191) | Reasoning templates tied to the training distribution, seen in a search excerpt only | Snippet |
| [IPT, 2604.15149](https://arxiv.org/abs/2604.15149) | Extensional checks induce a growing gap vs isomorphic checks, seen in a search summary | Full |
| [Audit, 2606.16062](https://arxiv.org/abs/2606.16062) | Code environments: 28.5% of a 49-task SWE-bench sample have weak tests, and LLM test augmentation has a 61.9% defect rate, from a search summary | Not tagged in notes |
| [Verifier is the Curriculum, 2607.09709](https://arxiv.org/abs/2607.09709) | Verifier precision: strict gates make extra search pay (+1.62pp for 4x harvest), but partial-credit gates yield nothing distinguishable from zero | Not tagged in notes |
| [Audit Where Hacks Pay, 2610.35716](https://arxiv.org/abs/2610.35716) | A budgeted audit method (LB) drives hacking to near zero on LeetCode and Countdown-Code, using 28% of a full audit's labels | Not tagged in notes |
| [Malhotra, Rivera, Dudek](https://cs224r.stanford.edu/projects/pdfs/Amrita%20Malhotra%20Giselle%20Rivera%20Zofia%20Dudek%20submission_416287379/CS224R_Final_Project_Report.pdf) | Course reports: one found curriculum did not outperform baseline: Malhotra, Rivera, Dudek (snippet only), and another found OT flat overall | Snippet |

**Procedural and generated environments, and offline synthesis** (20)

| Source | One-line idea | Read depth |
|---|---|---|
| [Evol-Instruct, 2304.12244](https://arxiv.org/abs/2304.12244) | LLM rewrites to more complex prompts, SFT | Abstract |
| [MetaMath, 2309.12284](https://arxiv.org/abs/2309.12284) | Rewrites and masked backward questions, SFT | Abstract |
| [MuggleMath, 2310.05506](https://arxiv.org/abs/2310.05506) | Forward query augmentation or concept-driven | Snippet |
| [MathGenie, 2402.16352](https://arxiv.org/abs/2402.16352) | Augment solutions, back-translate to questions | Snippet |
| [KPDDS, 2403.02333](https://arxiv.org/abs/2403.02333) | Forward query augmentation or concept-driven | Snippet |
| [MathScale, 2403.02884](https://arxiv.org/abs/2403.02884) | Forward query augmentation or concept-driven | Snippet |
| [PromptCoT, 2503.02324](https://arxiv.org/abs/2503.02324) | Concept to rationale to problem | Abstract |
| [RV-Syn, 2504.20426](https://arxiv.org/abs/2504.20426) | Compose operations into graphs, back-translate | Abstract |
| [SynLogic, 2505.19641](https://arxiv.org/abs/2505.19641) | 35 logic tasks with verifiers, tunable | Abstract |
| [Enigmata, 2505.19914](https://arxiv.org/abs/2505.19914) | Puzzle generators, multi-task | Snippet |
| [PromptCoT 2.0, 2509.19894](https://arxiv.org/abs/2509.19894) | EM loop on rationales | Abstract |
| [ScaleDiff, 2509.21070](https://arxiv.org/abs/2509.21070) | Generator trained on difficult problems | Abstract |
| [RLVE, 2511.07317](https://arxiv.org/abs/2511.07317) | Each environment raises its own difficulty | Summarized |
| [Symbolic generation, 2602.19187](https://arxiv.org/abs/2602.19187) | Modify symbolic form, ground truth from SymPy or SMT | Abstract |
| [ReSyn, 2602.20117](https://arxiv.org/abs/2602.20117) | LLM writes generator and verifier | Summarized |
| [Multi-hop synthetic, 2603.02091](https://arxiv.org/abs/2603.02091) | Fictional rule-generated data | Summarized |
| [Synthetic code RL, 2603.24202](https://arxiv.org/abs/2603.24202) | Multi-turn teacher refines by student pass rate, stepping stones | Summarized |
| [QbQ, 2608.01522](https://arxiv.org/abs/2608.01522) | Each round seeds variants from pass@16 of 8 to 15 | Abstract |
| [Frontier Learning, 2609.35426](https://arxiv.org/abs/2609.35426) | ACCEL-style level buffer with regret and mutation over generator parameters | Summarized |
| [MagicBeanStalk, 2610.12659](https://arxiv.org/abs/2610.12659) | Decompose hard seeds, grow calibrated families | Summarized |

**Prompt selection by pass rate or predicted difficulty** (18)

| Source | One-line idea | Read depth |
|---|---|---|
| [Online Difficulty Filtering, 2504.03380](https://arxiv.org/abs/2504.03380) | Keep intermediate-difficulty tasks; policy-improvement bound from success-rate variance | Abstract |
| [AdaRFT, 2504.05520](https://arxiv.org/abs/2504.05520) | Steer target difficulty from recent reward, on PPO | Abstract |
| [SPEED-RL, 2506.09016](https://arxiv.org/abs/2506.09016) | Online intermediate-difficulty selection | Abstract |
| [MoPPS, 2507.04632](https://arxiv.org/abs/2507.04632) | Lightweight predictive model from optimization history, no extra rollouts | Summarized |
| [VCRL, 2509.19803](https://arxiv.org/abs/2509.19803) | Reward variance sets curriculum | Abstract |
| [PCL, 2510.01135](https://arxiv.org/abs/2510.01135) | Value model picks intermediate prompts | Abstract |
| [DEPO, 2602.06375](https://arxiv.org/abs/2602.06375) | Difficulty estimation before rollouts | Abstract |
| [Goldilocks, 2602.14868](https://arxiv.org/abs/2602.14868) | Selector network predicts reward std | Abstract |
| [GradAlign, 2602.21492](https://arxiv.org/abs/2602.21492) | Select by gradient alignment | Abstract |
| [InSight, 2603.01907](https://arxiv.org/abs/2603.01907) | Weighted mutual information: difficulty plus evidence | Summarized |
| [DARE, 2605.09188](https://arxiv.org/abs/2605.09188) | Co-evolved estimator, symmetric Beta coverage | Summarized |
| [Internalizing Judgment, 2605.11235](https://arxiv.org/abs/2605.11235) | Curriculum judgment inside the policy | Abstract |
| [KGPS, 2607.27610](https://arxiv.org/abs/2607.27610) | Kalman filter over per-prompt logit success | Summarized |
| [LEEPS, 2607.28077](https://arxiv.org/abs/2607.28077) | Latent explore-exploit prompt sampler | Abstract |
| [Graph difficulty, 2608.17941](https://arxiv.org/abs/2608.17941) | Graph-structured online difficulty | Abstract |
| [DA3PO, 2608.27982](https://arxiv.org/abs/2608.27982) | Amplify advantage on hard prompts inside DAPO | Abstract |
| [ThinkPrior, 2609.09075](https://arxiv.org/abs/2609.09075) | Beta priors from a smaller model's verified responses | Abstract |
| [Arcus, 2609.38018](https://arxiv.org/abs/2609.38018) | Gaussian curriculum in arcsin-p coordinates, Kalman tracker, target set by pass@k objective | Summarized |

**Reverse curricula, hints and starting states** (9)

| Source | One-line idea | Read depth |
|---|---|---|
| [R3, 2402.05808](https://arxiv.org/abs/2402.05808) | Slide start state backward from demonstration | Abstract |
| [EvoCoT, 2508.07809](https://arxiv.org/abs/2508.07809) | Self-evolved CoT prefixes | Abstract |
| [Cog-DRIFT, 2604.04767](https://arxiv.org/abs/2604.04767) | Reformulate hard instances | Abstract |
| [SCRL, 2605.22074](https://arxiv.org/abs/2605.22074) | Verifiable subproblems from reasoning chains (also H) | Abstract |
| [Boundary-aware curriculum, 2606.22317](https://arxiv.org/abs/2606.22317) | Locate boundary by pass@k, teach near it | Abstract |
| [Prefix control, 2607.07674](https://arxiv.org/abs/2607.07674) | Adaptive trace prefix for hard problems | Abstract |
| [MFC, 2609.13997](https://arxiv.org/abs/2609.13997) | Backward-chaining teacher prefix on unsolved problems | Summarized |
| [Ladders of Thought, 2609.25643](https://arxiv.org/abs/2609.25643) | Progressive simplified traces | Abstract |
| [Guide-assisted starts, 2610.19349](https://arxiv.org/abs/2610.19349) | Start near completion, move handoff | Summarized |

**Rollout allocation and residual prompts** (7)

| Source | One-line idea | Read depth |
|---|---|---|
| [Knapsack RL, 2509.25849](https://arxiv.org/abs/2509.25849) | Budget per task as knapsack, up to 93 rollouts | Abstract |
| [CurES, 2510.01037](https://arxiv.org/abs/2510.01037) | Sampling distribution and rollout count from gradient analysis | Abstract |
| [Reinforce-Ada, 2510.04996](https://arxiv.org/abs/2510.04996) | Sequential sampling on hard prompts | Abstract |
| [PREPO, 2511.00794](https://arxiv.org/abs/2511.00794) | Prompt perplexity orders tasks | Abstract |
| [ERPO, 2511.04800](https://arxiv.org/abs/2511.04800) | Raise temperature on all-correct prompts | Abstract |
| [VIGOR, 2607.22002](https://arxiv.org/abs/2607.22002) | Add rollouts to highest-variance groups | Abstract |
| [AdaRoll-GRPO, 2610.37429](https://arxiv.org/abs/2610.37429) | Bayes-adaptive MDP allocation | Abstract |

### H. State abstraction: granularity, merging, stitching, hierarchy, latent states (168)

Real misses are expected, especially in recent credit-assignment papers. Unread leads are listed as such.

**JEPA objectives for language** (9)

| Source | One-line idea | Read depth |
|---|---|---|
| [LLM-JEPA, 2509.14252](https://arxiv.org/abs/2509.14252) | NL-RX, GSM8K, Spider; Improvement claimed | Abstract, Snippet |
| [JEPA-Reasoner, 2512.19171](https://arxiv.org/abs/2512.19171) | GSM8K 8-shot, synthetic; +149.5% relative | Abstract |
| [STP, 2602.22617](https://arxiv.org/abs/2602.22617) | NL-RX-SYNTH; 16× less data | Abstract |
| [Semantic Step Prediction, 2604.18464](https://arxiv.org/abs/2604.18464) | ProcessBench; 168× vs 4× forecasting | Abstract, Snippet |
| [JEPA Audit, 2605.15394](https://arxiv.org/abs/2605.15394) | NL-RX; No cell survives correction | Summarized |
| [DLLM-JEPA, 2606.00091](https://arxiv.org/abs/2606.00091) | GSM8K; Up to +18.7 pp | Abstract |
| [Predict and Reconstruct, 2606.05173](https://arxiv.org/abs/2606.05173) | Wikipedia; Result not in excerpt | Abstract |
| [JEPA Paradox, 2607.23531](https://arxiv.org/abs/2607.23531) | C4 sentences; IMDB 50.02 vs 81.91 | Summarized |
| [ER-JEPA, 2609.36952](https://arxiv.org/abs/2609.36952) | NL-RX, GSM8K; Beats LLM-JEPA | Abstract |

**Latent dynamics analysis** (2)

| Source | One-line idea | Read depth |
|---|---|---|
| [Latent, Not CoT, 2604.15726](https://arxiv.org/abs/2604.15726) | Position; H1 favored | Abstract |
| [Latent policy states, 2607.18532](https://arxiv.org/abs/2607.18532) | GSM8K, MATH-500, others; PrefixGuard 11 of 12, +4.5 | Summarized |

**Latent reasoning and planning** (13)

| Source | One-line idea | Read depth |
|---|---|---|
| [Coconut, 2412.06769](https://arxiv.org/abs/2412.06769) | Logic; Better on search-heavy logic | Abstract |
| [LatentSeek, 2505.13308](https://arxiv.org/abs/2505.13308) | GSM8K, MATH-500, AIME; Self-reward PG on latents | Abstract, Snippet |
| [Sentence embedding prediction, 2505.22202](https://arxiv.org/abs/2505.22202) | Reasoning; Contextual embeddings | Abstract |
| [CTRLS, 2507.08182](https://arxiv.org/abs/2507.08182) | Benchmarks; Latent state-transition MDP | Abstract |
| [LTPO, 2510.04182](https://arxiv.org/abs/2510.04182) | 5 benchmarks; Robust on AIME | Abstract, Snippet |
| [iCLP, 2512.24014](https://arxiv.org/abs/2512.24014) | Math, code; Plans in latent | Abstract |
| [PLaT, 2601.21358](https://arxiv.org/abs/2601.21358) | GSM8K; Pass@128 80.59 vs 72.37 | Abstract |
| [ATP-Latent, 2601.21598](https://arxiv.org/abs/2601.21598) | 4 benchmarks; +4.1% acc, −3.3% tokens | Abstract |
| [Depth Ceiling, 2604.06427](https://arxiv.org/abs/2604.06427) | Graph path-finding; Latent steps 3, 5, 7 by class | Abstract |
| [Thought validity, 2606.27378](https://arxiv.org/abs/2606.27378) | Audit; Training-free methods fail all 4 | Abstract |
| [Not All Thinking, 2609.35643](https://arxiv.org/abs/2609.35643) | Depth generalization; Reusable forward search | Abstract |
| [Activation-space exploration, 2610.27012](https://arxiv.org/abs/2610.27012) | I found no activation-space planner with a learned goal-reaching objective. Activation-space exploration, diversifies RLVR rollouts by steering, which is exploration, not planning | Snippet |
| [SubLAT, 2610.40283](https://arxiv.org/abs/2610.40283) | Arithmetic, deduction; Relative answer potential plus subtrajectory balance | Abstract |

**Long-horizon credit and where outcomes are decided** (13)

| Source | One-line idea | Read depth |
|---|---|---|
| [Landscape of Thoughts, 2503.22165](https://arxiv.org/abs/2503.22165) | Prefix consistency predicts final correctness at inference (PoLR). Incorrect paths settle into wrong answers earlier (Landscape of Thoughts, snippet) | Snippet |
| [Lost at the Beginning, 2506.22058](https://arxiv.org/abs/2506.22058) | First step edit | Abstract |
| [ASCoT, 2508.05282](https://arxiv.org/abs/2508.05282) | Error position study | Abstract |
| [HICRA, 2509.03646](https://arxiv.org/abs/2509.03646) | Weight planning tokens | Abstract |
| [seqBench, 2509.16866](https://arxiv.org/abs/2509.16866) | Tunable path length | Abstract |
| [Attention Illuminates, 2510.13554](https://arxiv.org/abs/2510.13554) | Preplan and anchor token credit | Full |
| [Temporal Predictors, 2511.14773](https://arxiv.org/abs/2511.14773) | Linear probe on early tokens (also C) | Full, Summarized |
| [Decide Early, 2604.22266](https://arxiv.org/abs/2604.22266) | Answer probing along prefixes (also C) | Full, Abstract |
| [OPPO, 2605.21851](https://arxiv.org/abs/2605.21851) | Bayesian running success probability | Abstract |
| [FlowTracer, 2606.10646](https://arxiv.org/abs/2606.10646) | Max-flow on attention DAG | Abstract |
| [Counterfactual Sensitivity, 2607.27888](https://arxiv.org/abs/2607.27888) | Tests privileged-likelihood credit | Abstract |
| [TrajDebug, 2608.06346](https://arxiv.org/abs/2608.06346) | Critical errors in agent trajectories often appear mid-to-late, and not always at the first local error (TrajDebug, snippet) | Snippet |
| [Sun et al.](https://aclanthology.org/2026.acl-long.1237.pdf) | Correct and incorrect solutions follow similar representation paths early and diverge late, AUC up to.87 on late features, per prior note (Sun et al.) | Summarized |

**Markov state, compressed state, aliasing** (11)

| Source | One-line idea | Read depth |
|---|---|---|
| [Abel et al., 1701.04113](https://arxiv.org/abs/1701.04113) | Li, Walsh and Littman's exact abstractions preserve optimality; Abel et al. bound approximate Q-based abstractions at 2ε/(1−γ) loss (Abel et al., snippet) | Snippet |
| [USHER, 2207.01115](https://arxiv.org/abs/2207.01115) | Hindsight bias is benign in deterministic settings and overoptimistic in stochastic ones (BHER, USHER, both snippet) | Summarized, Abstract, Snippet |
| [Bad Habits, 2306.02419](https://arxiv.org/abs/2306.02419) | Policy confounding, policy-relative Markov state | Abstract |
| [Dot by Dot, 2404.15758](https://arxiv.org/abs/2404.15758) | Filler tokens improve accuracy up to 13 points across 13 frontier models, with RL shaping preferences but no persistent test benefit (Not All Reasoning Visible). Prior note: Dot by Dot | Summarized |
| [RL-STaR, 2410.23912](https://arxiv.org/abs/2410.23912) | Theory under imposed Markov assumption | Full |
| [Practitioner's Guide, 2510.01132](https://arxiv.org/abs/2510.01132) | Multi-turn RL as POMDP | Abstract |
| [Markovian Thinker, 2510.06557](https://arxiv.org/abs/2510.06557) | Reset context each chunk, keep short carryover | Full |
| [Not All Reasoning Visible, 2607.22925](https://arxiv.org/abs/2607.22925) | Filler token computation (also C) | Abstract, Snippet |
| [ThinkReset, 2607.28642](https://arxiv.org/abs/2607.28642) | RL-optimized writeback of a reusable text state | Full |
| [CoEM, 2609.36935](https://arxiv.org/abs/2609.36935) | Learned commit from pending excerpts to memory | Abstract |
| [BHER](https://scholar.hit.edu.cn/en/publications/addressing-hindsight-bias-in-multigoal-reinforcement-learning/) | Hindsight bias is benign in deterministic settings and overoptimistic in stochastic ones (BHER, USHER, both snippet) | Not tagged in notes |

**Other state-abstraction sources and unread leads** (20)

| Source | One-line idea | Read depth |
|---|---|---|
| [Offline Learning and Forgetting, 2504.11364](https://arxiv.org/abs/2504.11364) | Full token prefix: Token: Never | Not tagged in notes |
| [Step Entropy, 2508.03346](https://arxiv.org/abs/2508.03346) | Unread lead: title or excerpt only | Snippet |
| [Attribution-based Credit, 2510.08899](https://arxiv.org/abs/2510.08899) | Unread lead: title or excerpt only | Snippet |
| [Trainable Graph Memory, 2511.07800](https://arxiv.org/abs/2511.07800) | Unread lead: title or excerpt only | Snippet |
| [Subgoal Graph Planning, 2511.20993](https://arxiv.org/abs/2511.20993) | Unread lead: title or excerpt only | Snippet |
| [Mode-Conditioning, 2512.01127](https://arxiv.org/abs/2512.01127) | Unread lead: title or excerpt only | Snippet |
| [Graph CoT Pruning, 2604.05643](https://arxiv.org/abs/2604.05643) | Unread lead: title or excerpt only | Snippet |
| [Output Diversity Collapse, 2604.16027](https://arxiv.org/abs/2604.16027) | Unread lead: title or excerpt only | Snippet |
| [Objective-aware Process, 2604.19234](https://arxiv.org/abs/2604.19234) | Unread lead: title or excerpt only | Snippet |
| [Abstract CoT, 2604.22709](https://arxiv.org/abs/2604.22709) | Unread lead: title or excerpt only | Snippet |
| [Erasable RL, 2606.17735](https://arxiv.org/abs/2606.17735) | Unread lead: title or excerpt only | Snippet |
| [SCOPE-RL, 2607.11506](https://arxiv.org/abs/2607.11506) | Unread lead: title or excerpt only | Snippet |
| [TRACE, 2607.13988](https://arxiv.org/abs/2607.13988) | Unread lead: title or excerpt only | Snippet |
| [Verifier-Anchored Credit, 2608.13179](https://arxiv.org/abs/2608.13179) | Unread lead: title or excerpt only | Snippet |
| [ConsensusBench, 2609.04648](https://arxiv.org/abs/2609.04648) | Unread lead: title or excerpt only | Snippet |
| [ArenaFlow, 2609.21378](https://arxiv.org/abs/2609.21378) | Unread lead: title or excerpt only | Snippet |
| [Dependency-Aware Shaping, 2610.01207](https://arxiv.org/abs/2610.01207) | Unread lead: title or excerpt only | Snippet |
| [GraphOPD, 2610.08959](https://arxiv.org/abs/2610.08959) | Unread lead: title or excerpt only | Snippet |
| [EG-GRPO, 2610.25269](https://arxiv.org/abs/2610.25269) | Unread lead: title or excerpt only | Snippet |
| [DPT, 2610.29501](https://arxiv.org/abs/2610.29501) | Unread lead: title or excerpt only | Snippet |

**State merging and canonicalization** (31)

| Source | One-line idea | Read depth |
|---|---|---|
| [MCGS for AlphaZero, 2012.11045](https://arxiv.org/abs/2012.11045) | MCTS reasoning systems largely remain trees (search summary). The classical transposition issue is that updating only the traversed path gives parents value from a subset of information... | Not tagged in notes |
| [taxonomy, 2401.14295](https://arxiv.org/abs/2401.14295) | DAG prompting schemes | Snippet |
| [FETCH, 2502.11183](https://arxiv.org/abs/2502.11183) | Sibling merge via SimCSE clusters (also D) | Full, Summarized |
| [GiGPO, 2505.10978](https://arxiv.org/abs/2505.10978) | Exact observation anchor groups, MC within group | Full |
| [Mapping the Minds, 2505.13890](https://arxiv.org/abs/2505.13890) | Clusters CoT into steps and a graph | Abstract |
| [LAG, 2505.14398](https://arxiv.org/abs/2505.14398) | KV-cache reuse of past traces | Abstract |
| [EquivPruner, 2505.16312](https://arxiv.org/abs/2505.16312) | Trained math-equivalence classifier | Full |
| [Topology of Reasoning, 2506.05744](https://arxiv.org/abs/2506.05744) | Descriptive graph analysis | Abstract |
| [L0, 2506.23667](https://arxiv.org/abs/2506.23667) | Notebook agent as POMDP | Snippet |
| [rStar2-Agent, 2508.20722](https://arxiv.org/abs/2508.20722) | Python interpreter as environment | Snippet |
| [RoT, 2509.21743](https://arxiv.org/abs/2509.21743) | Thought graph templates | Abstract |
| [GEPO, 2510.26270](https://arxiv.org/abs/2510.26270) | Sentence-BERT nodes, centrality | Full |
| [SSDP, 2511.08595](https://arxiv.org/abs/2511.08595) | Online sibling clusters | Abstract |
| [Graph-Memoized Reasoning, 2511.15715](https://arxiv.org/abs/2511.15715) | Reasoning subgraph memoization | Snippet |
| [PoLR, 2601.21494](https://arxiv.org/abs/2601.21494) | Prefix consistency lets inference expand only the dominant cluster of short prefixes, saving up to 60% of tokens (PoLR) | Not tagged in notes |
| [V₀, 2602.03584](https://arxiv.org/abs/2602.03584) | I found no merge-ablation data for Lean provers, and no cross-prompt value pooling during RL. A targeted search returned | Not tagged in notes |
| [Structural Convergence, 2602.11792](https://arxiv.org/abs/2602.11792) | RLVR concentrates completions into few structural modes on seen prompts (Structural Convergence) | Not tagged in notes |
| [HGPO, 2602.22817](https://arxiv.org/abs/2602.22817) | Hierarchical groups by history | Abstract |
| [T-STAR, 2604.07165](https://arxiv.org/abs/2604.07165) | KL + history compatibility merge at each depth; Bellman backup; grafting | Full |
| [KAE, 2604.28005](https://arxiv.org/abs/2604.28005) | KAE cuts value MSE 64% to 73% vs GRPO but appears to smooth across training iterations for a prompt, not across states | Not tagged in notes |
| [Novelty ToT, 2605.06040](https://arxiv.org/abs/2605.06040) | Atom-based novelty pruning | Abstract |
| [GraphGPO, 2605.26684](https://arxiv.org/abs/2605.26684) | Merged graph, distance to goal | Full |
| [G2PO, 2606.22995](https://arxiv.org/abs/2606.22995) | Node value plus edge-centric advantage (also C) | Full, Abstract |
| [ToE, 2608.09044](https://arxiv.org/abs/2608.09044) | Canonical multiset nodes with outcome-calibrated experience | Full |
| [GUT, 2609.05284](https://arxiv.org/abs/2609.05284) | NLI-merged DAG for uncertainty | Abstract |
| [Approach Not Topic, 2609.27041](https://arxiv.org/abs/2609.27041) | Clustering by activation signatures recovers reusable "approach" structure, not topics, across 40 model-source cells (Approach Not Topic) | Not tagged in notes |
| [GRAFT, 2609.28963](https://arxiv.org/abs/2609.28963) | Bellman iteration plus Graph GAE (also C) | Full, Abstract |
| [MCGPO, 2610.13755](https://arxiv.org/abs/2610.13755) | Match on state summary plus rubric progress | Full |
| [Reap, 2611.02678](https://arxiv.org/abs/2611.02678) | Lean-native MCTS, on-path and sibling dedup | Full |
| [Graph of Thoughts](https://ojs.aaai.org/index.php/AAAI/article/view/29720) | DAG prompting schemes | Snippet |
| [queelius.github.io/latex/mcts-reasoning/main.pdf](https://queelius.github.io/latex/mcts-reasoning/main.pdf) | MCTS reasoning systems largely remain trees (search summary). The classical transposition issue is that updating only the traversed path gives parents value from a subset of information... | Not tagged in notes |

**Step granularity and credit grain** (18)

| Source | One-line idea | Read depth |
|---|---|---|
| [ArCHer, 2402.19446](https://arxiv.org/abs/2402.19446) | Utterance-level TD critic, token-level actor (also D) | Full, Summarized |
| [MA-RLHF, 2410.02743](https://arxiv.org/abs/2410.02743) | Macro-actions in PPO | Abstract |
| [OREO, 2412.16145](https://arxiv.org/abs/2412.16145) | Token vs step vs response soft Bellman (also D) | Full, Summarized |
| [DVO, 2502.13723](https://arxiv.org/abs/2502.13723) | Step-level value regression from MCTS (also C, D) | Full, Summarized, Abstract |
| [Q♯, 2502.20548](https://arxiv.org/abs/2502.20548) | Token-level soft Q, MC-trained (also D) | Full, Summarized, Snippet |
| [SPO, 2505.23564](https://arxiv.org/abs/2505.23564) | Segment MC advantage | Full |
| [TDRM, 2509.15110](https://arxiv.org/abs/2509.15110) | n-step TD on a process reward model (also D) | Full, Summarized |
| [AgentPRM, 2511.08325](https://arxiv.org/abs/2511.08325) | Step critic with TD and GAE | Abstract |
| [SORL, 2511.20718](https://arxiv.org/abs/2511.20718) | Turn-level importance sampling (also D) | Full, Abstract |
| [Turn-PPO, 2512.17008](https://arxiv.org/abs/2512.17008) | Turn-level MDP vs token MDP (also D) | Full, Abstract |
| [SeeUPO, 2602.06554](https://arxiv.org/abs/2602.06554) | Reverse-order turn updates | Abstract |
| [CA survey, 2604.09459](https://arxiv.org/abs/2604.09459) | Taxonomy of 47 methods | Full, Abstract, Snippet |
| [CAPO, 2604.18401](https://arxiv.org/abs/2604.18401) | Critic value at action boundary (also C, D) | Summarized, Abstract |
| [CARL, 2605.27788](https://arxiv.org/abs/2605.27788) | Segment credit at tool boundaries | Abstract |
| [SP3O, 2608.02951](https://arxiv.org/abs/2608.02951) | Segment preferences | Abstract |
| [GACA, 2609.12424](https://arxiv.org/abs/2609.12424) | State-dependent blend of step and episode credit | Full |
| [SLCA-GRPO, 2609.29050](https://arxiv.org/abs/2609.29050) | Segment-locked credit in tool calls | Abstract |
| [VETTA, 2610.08402](https://arxiv.org/abs/2610.08402) | Turn and token heads on one critic | Full |

**Stitching, recombination, prefix reuse, resets, resampling** (21)

| Source | One-line idea | Read depth |
|---|---|---|
| [Intelligent Go-Explore, 2405.15143](https://arxiv.org/abs/2405.15143) | Foundation-model agent archives and returns to states | Abstract |
| [VinePPO, 2410.01679](https://arxiv.org/abs/2410.01679) | MC value by K=9 resampling at steps (also D) | Full, Summarized |
| [TreeRL, 2506.11902](https://arxiv.org/abs/2506.11902) | Entropy-guided on-policy tree | Abstract |
| [BREAD, 2506.17211](https://arxiv.org/abs/2506.17211) | Binary search for expert anchor when rollouts fail | Full |
| [Thought Anchors, 2506.19143](https://arxiv.org/abs/2506.19143) | 100 resamples per sentence | Full, Summarized |
| [LPPO, 2507.06573](https://arxiv.org/abs/2507.06573) | Prefix-guided sampling | Snippet |
| [SE-Agent, 2508.02085](https://arxiv.org/abs/2508.02085) | Trajectory crossover and revision | Abstract |
| [TreePO, 2508.17445](https://arxiv.org/abs/2508.17445) | Tree sampling with subtree subgroups | Abstract |
| [TEMPO, 2509.18314](https://arxiv.org/abs/2509.18314) | Prefix tree, TD only at branches | Summarized, Abstract |
| [Thought Branches, 2510.27484](https://arxiv.org/abs/2510.27484) | Off-policy vs on-policy insertion | Full, Summarized |
| [PPPO, 2512.15274](https://arxiv.org/abs/2512.15274) | Update only prefix tokens | Full |
| [PrefixRL, 2601.18795](https://arxiv.org/abs/2601.18795) | Condition on correct off-policy prefixes, mask gradients | Full, Abstract |
| [RSE, 2601.21684](https://arxiv.org/abs/2601.21684) | Shared experience bank across rollouts | Abstract |
| [SNDT, 2602.22871](https://arxiv.org/abs/2602.22871) | PRM-scored step stitching across diffusion traces, then a solver | Full, Summarized |
| [RRPO, SRPO, 2605.25507](https://arxiv.org/abs/2605.25507) | Reset to random or self-located state, mask prefix | Full |
| [TD-Grokking, 2606.09883](https://arxiv.org/abs/2606.09883) | RL only on subproblems of zero-reward problems | Full |
| [ERSR, 2609.32674](https://arxiv.org/abs/2609.32674) | MC@128 on steps as macro-actions | Full |
| [PPFG, 2610.00047](https://arxiv.org/abs/2610.00047) | Verbatim graft of a pruned chain's prefix into a sibling | Full |
| [SPLICE, 2610.13996](https://arxiv.org/abs/2610.13996) | Truncate failed trace, splice tutor hint | Full |
| [ProbePO, 2610.24515](https://arxiv.org/abs/2610.24515) | Budgeted probe rollouts redistribute credit (also C) | Abstract |
| [TrajEvolve, 2610.28060](https://arxiv.org/abs/2610.28060) | Refine low-quality steps, hindsight necessity labels | Full, Abstract |

**Subgoals, plans, decomposition, hierarchy** (20)

| Source | One-line idea | Read depth |
|---|---|---|
| [LM², 2404.02255](https://arxiv.org/abs/2404.02255) | Decomposer rewarded through a solver | Snippet |
| [ThinkPrune, 2504.01296](https://arxiv.org/abs/2504.01296) | Iterative token-cap RL | Abstract |
| [VMOC, 2507.16473](https://arxiv.org/abs/2507.16473) | Latent options as "implicit CoT" | Snippet |
| [Hilbert, 2509.22819](https://arxiv.org/abs/2509.22819) | Recursive subgoals (I saw no RL training) | Abstract |
| [PTA-GRPO, 2510.01833](https://arxiv.org/abs/2510.01833) | Plan first, plan reward by resampled accuracy | Full |
| [RLAD, 2510.02263](https://arxiv.org/abs/2510.02263) | Abstraction generator and solver trained jointly | Full |
| [Cog-Rethinker, 2510.15979](https://arxiv.org/abs/2510.15979) | Decompose zero-accuracy problems, buffer | Abstract |
| [STO-RL, 2601.08107](https://arxiv.org/abs/2601.08107) | LLM planner, low-level RL | Snippet |
| [A²D, 2602.00759](https://arxiv.org/abs/2602.00759) | RL-trained decomposer | Full |
| [VERIFY-RL, 2602.07559](https://arxiv.org/abs/2602.07559) | Symbolically verified decomposition | Abstract |
| [Don't Eliminate Cut, 2602.10512](https://arxiv.org/abs/2602.10512) | Theory: cut-free vs hierarchical learner | Abstract |
| [HiPER, 2602.16165](https://arxiv.org/abs/2602.16165) | Options formulation, plan and execute, two value heads | Full |
| [HiMAC, 2603.00977](https://arxiv.org/abs/2603.00977) | Blueprint plus goal-conditioned execution, alternating | Abstract |
| [MiRA, 2603.19685](https://arxiv.org/abs/2603.19685) | Milestones plus potential critic | Full |
| [SHAPE, 2604.06636](https://arxiv.org/abs/2604.06636) | Solvability potential over segments | Abstract |
| [DreamProver, 2604.26311](https://arxiv.org/abs/2604.26311) | Persistent lemma library | Abstract |
| [shaping, 2608.18008](https://arxiv.org/abs/2608.18008) | LLM planner, low-level RL | Snippet |
| [CodeSkill, 2609.33243](https://arxiv.org/abs/2609.33243) | Teacher-distilled skills, latent conditioning | Abstract |
| [STAC, 2610.05473](https://arxiv.org/abs/2610.05473) | Stabilizes HiPER's boundary policy | Full |
| [DaSLaM](https://aclanthology.org/2023.emnlp-main.225.pdf) | Decomposer rewarded through a solver | Snippet |

**World models for language agents** (10)

| Source | One-line idea | Read depth |
|---|---|---|
| [Text KG world model, 2106.09608](https://arxiv.org/abs/2106.09608) | Text games; Predicts graph changes | Abstract |
| [WebDreamer, 2411.06559](https://arxiv.org/abs/2411.06559) | Web; 4–5× more efficient | Abstract |
| [LLM world models, 2411.08794](https://arxiv.org/abs/2411.08794) | 31 environments; Rigorous evaluation | Abstract |
| [From Word to World, 2512.18832](https://arxiv.org/abs/2512.18832) | 5 text environments; Keeps coherent state | Abstract |
| [Imagine-then-Plan, 2601.08955](https://arxiv.org/abs/2601.08955) | Agent tasks; Adaptive lookahead | Abstract |
| [PriorZero, 2605.12289](https://arxiv.org/abs/2605.12289) | Jericho, BabyAI; Better exploration | Abstract, Snippet |
| [Thoughts-as-Planning, 2605.28842](https://arxiv.org/abs/2605.28842) | GSM8K, MATH, others; 83.7 vs 81.0; edits 47 vs 150 | Summarized |
| [ADWM, 2606.05558](https://arxiv.org/abs/2606.05558) | OPE of agents; Accurate value estimates | Summarized, Abstract |
| [HYBRID-WM, 2606.27806](https://arxiv.org/abs/2606.27806) | 4 planning benchmarks; Less hallucinated state | Abstract |
| [GUI-JEPA, 2610.36877](https://arxiv.org/abs/2610.36877) | AndroidControl; 2.8–4× faster; 86–92% accuracy | Abstract |

### I. Reuse by age: replay, staleness, correction, other models, context (211)

About 200 cited works with a known long tail, especially in on-policy self-distillation, which was treated only as adjacent.

**Critic-free reuse by imitation or weighting** (22)

| Source | One-line idea | Read depth |
|---|---|---|
| [1810.08575](https://arxiv.org/abs/1810.08575) | Iterated Amplification primary paper verified: Christiano, Shlegeris, Amodei, "Supervising strong learners by amplifying weak experts",. It targets algorithmic environments with... | Summarized |
| [Eysenbach et al. 2022, 2206.03378](https://arxiv.org/abs/2206.03378) | Success conditioning exactly solves a trust-region problem with a χ² radius set by the data. Exactly applied it cannot degrade performance, and when it fails it does so "by hardly changing... | Summarized, Abstract |
| [Llama 2, 2307.09288](https://arxiv.org/abs/2307.09288) | RFT, then PPO after V4 | Summarized, Snippet |
| [ReST, 2308.08998](https://arxiv.org/abs/2308.08998) | Grow and Improve, filtered BC, BVMPO | Summarized, Abstract |
| [Per-step negatives, 2406.14532](https://arxiv.org/abs/2406.14532) | Pos and per-step neg data, shown equal to advantage-weighted RL | Abstract |
| [BOND, 2407.14622](https://arxiv.org/abs/2407.14622) | Best-of-N distribution matching, moving anchor | Abstract, Snippet |
| [GSIL, 2410.10093](https://arxiv.org/abs/2410.10093) | Density-ratio self-imitation on demos | Abstract |
| [Mroueh, 2503.06639](https://arxiv.org/abs/2503.06639) | Weighted likelihood or regression forms of GRPO | Abstract, Snippet |
| [RAFT, 2504.11343](https://arxiv.org/abs/2504.11343) | Positive-only filter on current policy | Summarized |
| [Reg-GRPO, 2506.07464](https://arxiv.org/abs/2506.07464) | Weighted likelihood or regression forms of GRPO | Abstract |
| [2507.08068](https://arxiv.org/abs/2507.08068) | DAR uses a reward-minus-MC-baseline advantage, QRPO uses precomputed quantile rewards | Snippet |
| [wd1, 2507.08838](https://arxiv.org/abs/2507.08838) | Weighted likelihood or regression forms of GRPO | Abstract, Snippet |
| [GLM-4.5, 2508.06471](https://arxiv.org/abs/2508.06471) | RL then self-distill, repeated | Summarized |
| [SPEAR, 2509.22601](https://arxiv.org/abs/2509.22601) | Group-based SIL, curriculum | Summarized, Abstract |
| [2601.18175](https://arxiv.org/abs/2601.18175) | Success conditioning exactly solves a trust-region problem with a χ² radius set by the data. Exactly applied it cannot degrade performance, and when it fails it does so "by hardly changing... | Abstract |
| [TPO, 2604.06159](https://arxiv.org/abs/2604.06159) | Group target, cross-entropy fit | Summarized |
| [NPO, 2604.20733](https://arxiv.org/abs/2604.20733) | GLM-4.5 runs iterative self-distillation between RL phases:. Temporal self-distillation: near-future teacher 63.23 vs far-future 61.92 after further RL | Abstract |
| [Step RFT, 2605.10674](https://arxiv.org/abs/2605.10674) | Mask bad steps by critic LLM | Abstract |
| [TUP, 2608.19748](https://arxiv.org/abs/2608.19748) | Lower-tail truncation is optimal rank weighting | Abstract |
| [ROSS, 2609.35954](https://arxiv.org/abs/2609.35954) | Selective SFT from saved rollouts at final checkpoint | Summarized |
| [RFT vs GRPO, 2610.25812](https://arxiv.org/abs/2610.25812) | RFT on base-model samples vs GRPO, same data (also G) | Summarized |
| [CS224R](https://cs224r.stanford.edu/projects/pdfs/CS224R_final_default_project_mpu217.pdf) | TOPR: fully offline positive and negative REINFORCE with tapered weights. Anna Karenina sampling (keep first positive of 64, fill with random negatives) gets 79.6% vs 75.4% pass@1 on GSM8K... | Snippet |

**Experience as context, not weights** (18)

| Source | One-line idea | Read depth |
|---|---|---|
| [OCEAN, 2410.23703](https://arxiv.org/abs/2410.23703) | G. Off-policy evaluation. See the correction section below | Abstract |
| [ReasoningBank, 2509.25140](https://arxiv.org/abs/2509.25140) | Memory items from success and failure | Summarized |
| [ACE, 2510.04618](https://arxiv.org/abs/2510.04618) | Itemized playbook with delta updates | Summarized |
| [AlphaOPT, 2510.18428](https://arxiv.org/abs/2510.18428) | Solver-verified insight library | Abstract |
| [APRIL, 2511.17818](https://arxiv.org/abs/2511.17818) | G. Off-policy evaluation. See the correction section below | Abstract |
| [CJE, 2512.11150](https://arxiv.org/abs/2512.11150) | High ESS is not sufficient: IPS and SNIPS fail on chatbot arena data even after stabilization boosts ESS from under 1% to over 80%; the problem is coverage. SNIPS gets 38% pairwise accuracy | Summarized |
| [SLEA-RL, 2603.18079](https://arxiv.org/abs/2603.18079) | Step-level retrieval during GRPO | Summarized |
| [2605.06716](https://arxiv.org/abs/2605.06716) | Survey cautions: systems rely on LLM self-assessment; agents follow successful trajectories too closely; separate fixed reuse, feedback-driven improvement, and improving the learning... | Snippet |
| [2605.17003](https://arxiv.org/abs/2605.17003) | LZE retains 40% of data per step at equal accuracy, 36% fewer FLOPs | Abstract |
| [AMARIS, 2605.18592](https://arxiv.org/abs/2605.18592) | Memory for rubrics, mistakes, updates | Snippet |
| [ZPPO, 2606.18216](https://arxiv.org/abs/2606.18216) | Student's wrong rollouts and teacher answers as prompts | Abstract |
| [Supersede, 2606.27472](https://arxiv.org/abs/2606.27472) | Memory for rubrics, mistakes, updates | Snippet |
| [M2Note, 2607.00685](https://arxiv.org/abs/2607.00685) | Memory for rubrics, mistakes, updates | Snippet |
| [2609.13443](https://arxiv.org/abs/2609.13443) | NGU keeps sampling until a correct one exists | Abstract |
| [OTROPE, 2609.36264](https://arxiv.org/abs/2609.36264) | G. Off-policy evaluation. See the correction section below | Abstract |
| [PFN-OPE, 2610.10848](https://arxiv.org/abs/2610.10848) | G. Off-policy evaluation. See the correction section below | Abstract |
| [Hippo, 2610.24453](https://arxiv.org/abs/2610.24453) | Consolidation with conflict resolution | Summarized |
| [Anti-Persistence, 2610.27406](https://arxiv.org/abs/2610.27406) | Keep trajectories, rebuild abstractions | Summarized |

**Lab reports and async systems** (27)

| Source | One-line idea | Read depth |
|---|---|---|
| [R1, 2501.12948](https://arxiv.org/abs/2501.12948) | 16 minibatches, one inner epoch | Full, Summarized |
| [Seed1.5-Thinking, 2504.13914](https://arxiv.org/abs/2504.13914) | Streaming rollout with ratio α on-policy and 1−α from versioned snapshots, continued asynchronously | Summarized |
| [LlamaRL, 2505.24034](https://arxiv.org/abs/2505.24034) | Async with AIPO, 1 to n steps delay | Summarized |
| [2505.24298](https://arxiv.org/abs/2505.24298) | AReaL (accuracy AIME24, oracle 42.0; without / with decoupling): η = 1: 41.8 / 42.1; 2: 40.0 / 41.8; 4: 23.3 / 42.2; 8: 35.7 / 41.0; 16: 35.8 / 38.7; ∞: 34.0 / 36.9. Default η = 8 for math... | Summarized, Snippet |
| [Magistral, 2506.10910](https://arxiv.org/abs/2506.10910) | In-flight NCCL weight updates under 5 s, in-flight sequences kept. KV cache not recomputed. Blocking queue limits off-policy degree. Kept n_async/n_batch ≤ 2 | Full |
| [Hunyuan-A13B, 2506.15211](https://arxiv.org/abs/2506.15211) | Nothing on staleness in text searched. DRPO, from Hunyuan's UniRL replaces masks with a smooth regularizer | Summarized |
| [2507.01663](https://arxiv.org/abs/2507.01663) | Systems papers: Laminar 5.48×; DORA multi-version streaming; StaleFlow; RollArt 1.35-2.05×; AsyncFlow 1.59×; CoPRIS 1.94×; Periodic Asynchrony 3× and on-policy; LoongSage sliding windows... | Abstract, Snippet |
| [gpt-oss, 2508.10925](https://arxiv.org/abs/2508.10925) | "CoT RL techniques similar to o3", nothing on staleness | Summarized |
| [2509.19128](https://arxiv.org/abs/2509.19128) | PipelineRL is listed as no-IS (max_lag only) by the Hugging Face survey, while its paper says importance-weighted REINFORCE clamped at 5 | Summarized |
| [2510.11345](https://arxiv.org/abs/2510.11345) | ROLL: Broad IS suite; async_generation_ratio, 0 sync; ratio 1 gave +25% throughput at 32 train, 8 infer | Summarized |
| [Laminar, 2510.12633](https://arxiv.org/abs/2510.12633) | Choosing the staleness bound is "a difficult tuning problem" | Abstract, Snippet |
| [2511.00796](https://arxiv.org/abs/2511.00796) | Systems papers: Laminar 5.48×; DORA multi-version streaming; StaleFlow; RollArt 1.35-2.05×; AsyncFlow 1.59×; CoPRIS 1.94×; Periodic Asynchrony 3× and on-policy; LoongSage sliding windows... | Abstract, Snippet |
| [2511.05589](https://arxiv.org/abs/2511.05589) | Systems papers: Laminar 5.48×; DORA multi-version streaming; StaleFlow; RollArt 1.35-2.05×; AsyncFlow 1.59×; CoPRIS 1.94×; Periodic Asynchrony 3× and on-policy; LoongSage sliding windows... | Abstract, Snippet |
| [2511.18871](https://arxiv.org/abs/2511.18871) | Systems papers: Laminar 5.48×; DORA multi-version streaming; StaleFlow; RollArt 1.35-2.05×; AsyncFlow 1.59×; CoPRIS 1.94×; Periodic Asynchrony 3× and on-policy; LoongSage sliding windows... | Abstract, Snippet |
| [Qwen stabilization, 2512.01374](https://arxiv.org/abs/2512.01374) | Token objective valid only for small mismatch and staleness | Summarized |
| [V3.2, 2512.02556](https://arxiv.org/abs/2512.02556) | Masks negative-advantage sequences with KL from π_old above δ, keeps positive ones. Empirically stabilizes "certain" settings. Routing replay, top-p consistency | Full |
| [2512.22560](https://arxiv.org/abs/2512.22560) | Systems papers: Laminar 5.48×; DORA multi-version streaming; StaleFlow; RollArt 1.35-2.05×; AsyncFlow 1.59×; CoPRIS 1.94×; Periodic Asynchrony 3× and on-policy; LoongSage sliding windows... | Abstract, Snippet |
| [2601.12784](https://arxiv.org/abs/2601.12784) | Systems papers: Laminar 5.48×; DORA multi-version streaming; StaleFlow; RollArt 1.35-2.05×; AsyncFlow 1.59×; CoPRIS 1.94×; Periodic Asynchrony 3× and on-policy; LoongSage sliding windows... | Abstract, Snippet |
| [Kimi K2.5, 2602.02276](https://arxiv.org/abs/2602.02276) | Adds token-level gradient masking by log-ratio interval [α, β], sign-agnostic, called "essential" for long-horizon tool use. Partial rollout retained | Full |
| [GLM-5, 2602.15763](https://arxiv.org/abs/2602.15763) | slime; pushes weights every K updates with optimizer reset. Direct double-sided token mask [1−ε_l, 1+ε_h] against recorded rollout log-probs. Discards a sample if the oldest version it uses... | Full, Snippet |
| [2604.11554](https://arxiv.org/abs/2604.11554) | Systems papers: Laminar 5.48×; DORA multi-version streaming; StaleFlow; RollArt 1.35-2.05×; AsyncFlow 1.59×; CoPRIS 1.94×; Periodic Asynchrony 3× and on-policy; LoongSage sliding windows... | Abstract, Snippet |
| [2604.26256](https://arxiv.org/abs/2604.26256) | Systems papers: Laminar 5.48×; DORA multi-version streaming; StaleFlow; RollArt 1.35-2.05×; AsyncFlow 1.59×; CoPRIS 1.94×; Periodic Asynchrony 3× and on-policy; LoongSage sliding windows... | Abstract, Snippet |
| [2607.01083](https://arxiv.org/abs/2607.01083) | On 1B and 3B policies, Song et al. find M_collapse·S·η̃ invariant at 320 across S=8, 16, 32 (η̃=η/1e-7; for example S=8 collapses at 4 syncs for η=1e-6), so collapse step depends only on... | Summarized |
| [Solar Open 2, 2607.20062](https://arxiv.org/abs/2607.20062) | Per-token version tag. Trajectory admitted if fresh-token fraction ≥ρ; stale prefix tokens masked | Summarized |
| [Motif 3, 2608.09119](https://arxiv.org/abs/2608.09119) | Trajectory age bound of 1 optimizer step, excess discarded; TIS [0.2, 5]; ICE-POP filter | Full |
| [2610.16352](https://arxiv.org/abs/2610.16352) | Systems papers: Laminar 5.48×; DORA multi-version streaming; StaleFlow; RollArt 1.35-2.05×; AsyncFlow 1.59×; CoPRIS 1.94×; Periodic Asynchrony 3× and on-policy; LoongSage sliding windows... | Abstract, Snippet |
| [2610.18853](https://arxiv.org/abs/2610.18853) | Two Clocks: under √B LR scaling, samples to failure are fixed while samples for progress grow with batch, on Qwen2.5-Math-1.5B across a 16× batch range | Abstract |

**Off-policy correction and trust regions** (32)

| Source | One-line idea | Read depth |
|---|---|---|
| [TOPR, 2503.14286](https://arxiv.org/abs/2503.14286) | Tapered clip on negatives | Summarized |
| [AGRO, 2503.19612](https://arxiv.org/abs/2503.19612) | Generation consistency | Summarized |
| [RPG-KL, 2505.17508](https://arxiv.org/abs/2505.17508) | KL-correct objective, iterative reference | Abstract |
| [A*-PO, 2505.20686](https://arxiv.org/abs/2505.20686) | Regress to optimal advantage with fixed reference (also D) | Abstract |
| [CISPO, MiniMax-M1, 2506.13585](https://arxiv.org/abs/2506.13585) | Clip IS weight, no token dropped | Full, Abstract, Snippet |
| [K2, 2507.20534](https://arxiv.org/abs/2507.20534) | Online mirror descent, squared log-ratio, optimizer reset | Full |
| [2510.09211](https://arxiv.org/abs/2510.09211) | DICE: API query returned zero. Web search gave only name collisions, DiCE) and distribution-matching relatives. DISA estimates a partition function offline by IS, closest in spirit | Abstract |
| [GSPO, INTELLECT-3, 2512.16144](https://arxiv.org/abs/2512.16144) | Sequence vs token masks [0.5, 5] | Summarized |
| [Comedy of Estimators, 2512.21852](https://arxiv.org/abs/2512.21852) | KL estimator study | Abstract |
| [TRM, 2512.23075](https://arxiv.org/abs/2512.23075) | Smooth, exact, sequence-mask trust regions | Abstract |
| [R2VPO, 2601.03320](https://arxiv.org/abs/2601.03320) | Ratio-variance constraint plus buffer | Summarized |
| [MinPRO, 2601.22718](https://arxiv.org/abs/2601.22718) | Prefix, cumulative, segment, soft sequence weights | Summarized |
| [DISPO, 2602.00983](https://arxiv.org/abs/2602.00983) | Four-way clip by correctness | Abstract |
| [GBMPO, 2602.04380](https://arxiv.org/abs/2602.04380) | PMD family; KL at sampler; Bregman | Abstract, Snippet |
| [QUATRO, 2602.04620](https://arxiv.org/abs/2602.04620) | Smooth, exact, sequence-mask trust regions | Abstract |
| [DPPO, 2602.04879](https://arxiv.org/abs/2602.04879) | TV or KL mask anchored at rollout policy | Full, Summarized |
| [PMD-mean, 2602.05933](https://arxiv.org/abs/2602.05933) | Mixed KL-χ² implicit regularizer | Summarized |
| [SSPO, 2602.19327](https://arxiv.org/abs/2602.19327) | Prefix, cumulative, segment, soft sequence weights | Summarized |
| [RGPO, 2604.14895](https://arxiv.org/abs/2604.14895) | Smooth acceptance gate on ratio | Summarized |
| [CTPO, 2605.07331](https://arxiv.org/abs/2605.07331) | Prefix, cumulative, segment, soft sequence weights | Summarized |
| [2605.12070](https://arxiv.org/abs/2605.12070) | Trust-region anchor: enforcing against recomputed π instead of behavior μ collapses, shown by flipping a stable DPPO-KL to decoupled form:. Missing training-side old logits entangle... | Abstract |
| [P3O-LLM, 2605.12380](https://arxiv.org/abs/2605.12380) | ESS-set clip and KL | Abstract |
| [2605.17295](https://arxiv.org/abs/2605.17295) | DICE: API query returned zero. Web search gave only name collisions, DiCE) and distribution-matching relatives. DISA estimates a partition function offline by IS, closest in spirit | Abstract |
| [DRPO, 2606.09821](https://arxiv.org/abs/2606.09821) | Smooth, exact, sequence-mask trust regions | Summarized, Abstract |
| [2606.11431](https://arxiv.org/abs/2606.11431) | Mirror descent can be exponentially more sensitive to initialization than GD | Abstract |
| [PNPO, 2608.01418](https://arxiv.org/abs/2608.01418) | Geometric-mean prefix weight | Full, Summarized |
| [HISPO, 2609.15471](https://arxiv.org/abs/2609.15471) | Prefix, cumulative, segment, soft sequence weights | Summarized, Abstract |
| [BPO, 2609.15987](https://arxiv.org/abs/2609.15987) | PMD family; KL at sampler; Bregman | Summarized, Abstract |
| [Free Everywhere, 2609.39634](https://arxiv.org/abs/2609.39634) | Exact prefix ratio, tempered by α | Summarized |
| [KLPO, 2610.08963](https://arxiv.org/abs/2610.08963) | PMD family; KL at sampler; Bregman | Summarized, Abstract |
| [TAPO, 2610.13020](https://arxiv.org/abs/2610.13020) | State-distribution correction, geometric mean, dynamic clip | Summarized |
| [EPIC, 2610.29999](https://arxiv.org/abs/2610.29999) | Exact-KL prefix sequence clip | Full |

**Other models' data** (20)

| Source | One-line idea | Read depth |
|---|---|---|
| [2503.19037](https://arxiv.org/abs/2503.19037) | EPO and SAPG aggregate follower data by IS, MuJoCo-type | Snippet |
| [LUFFY, 2504.14945](https://arxiv.org/abs/2504.14945) | Off-policy traces when rollouts fail | Summarized |
| [2505.07291](https://arxiv.org/abs/2505.07291) | INTELLECT-2: 4,096 samples per rollout step, then 8 optimizer steps at batch 512:. Qwen's stabilization study uses N = 2, 4, 8 mini-batch updates per rollout and notes later mini-batches... | Summarized |
| [Qwen3, 2505.09388](https://arxiv.org/abs/2505.09388) | Off- then on-policy distillation | Full, Summarized |
| [RL-PLUS, 2508.00222](https://arxiv.org/abs/2508.00222) | Mixture IS over π_old and unknown π_ω; static external data | Full |
| [FedMOA, 2602.00453](https://arxiv.org/abs/2602.00453) | Federated GRPO aggregating gradients or rewards, not rollouts | Abstract |
| [ECHO-2, 2602.02192](https://arxiv.org/abs/2602.02192) | Wide-area distributed rollouts, bounded staleness | Abstract |
| [FedGRPO, 2602.12014](https://arxiv.org/abs/2602.12014) | Federated GRPO aggregating gradients or rewards, not rollouts | Abstract |
| [RLAD, 2602.22495](https://arxiv.org/abs/2602.22495) | Ratio anchored to teacher-old mixture on student rollouts | Abstract |
| [PopuLoRA, 2605.16727](https://arxiv.org/abs/2605.16727) | Population of LoRA teachers and students, PFSP, PBT (also G) | Summarized, Abstract |
| [F-TIS, 2605.22537](https://arxiv.org/abs/2605.22537) | Filtered TIS across heterogeneous models | Summarized |
| [S2L-PO, 2605.30789](https://arxiv.org/abs/2605.30789) | Frozen small model explores, annealed to self | Summarized |
| [FGRPO, 2606.03094](https://arxiv.org/abs/2606.03094) | Federated GRPO aggregating gradients or rewards, not rollouts | Abstract |
| [W2SPO, 2607.16205](https://arxiv.org/abs/2607.16205) | Weak auxiliary short branches | Abstract |
| [2608.07581](https://arxiv.org/abs/2608.07581) | Evolution strategies and multi-branch only by title | Snippet |
| [2608.12679](https://arxiv.org/abs/2608.12679) | Evolution strategies and multi-branch only by title | Snippet |
| [Weak-model guidance, 2608.27420](https://arxiv.org/abs/2608.27420) | Weak model for coverage | Abstract |
| [GRAFT, 2609.37868](https://arxiv.org/abs/2609.37868) | Peer group replaces all-fail group; compatibility weight | Full |
| [Fed-GRPO, 2610.11502](https://arxiv.org/abs/2610.11502) | Federated GRPO aggregating gradients or rewards, not rollouts | Abstract |
| [MOER, 2610.30873](https://arxiv.org/abs/2610.30873) | Expert prefix with selective rollback | Abstract |

**Other replay and staleness work** (19)

| Source | One-line idea | Read depth |
|---|---|---|
| [1806.05635](https://arxiv.org/abs/1806.05635) | Classic SIL is an off-policy actor-critic, so it requires a critic | Abstract |
| [Liu et al., 1810.12429](https://arxiv.org/abs/1810.12429) | Trajectory IS variance blows up over long horizons, and estimating stationary-distribution ratios avoids it in the infinite-horizon setting | Summarized, Abstract |
| [van Hasselt et al., 1812.02648](https://arxiv.org/abs/1812.02648) | The deadly triad is function approximation, bootstrapping, and off-policy learning; divergence is possible with all three, yet several algorithms combine them successfully | Abstract |
| [1905.01756](https://arxiv.org/abs/1905.01756) | Classic P3O: interleaves on- and off-policy updates, sets IS clip and KL coefficient from normalized ESS | Summarized |
| [1907.12439](https://arxiv.org/abs/1907.12439) | HTRPO extends TRPO with hindsight and a quadratic KL approximation to reduce variance, reported above TRPO and HPG | Abstract |
| [1909.12238](https://arxiv.org/abs/1909.12238) | MPO family: ReST tested BVMPO, with a learned value function and KL regularization. BC gave the best reward model scores, while BVMPO had high human preference scores:. V-MPO itself needs a... | Abstract |
| [AWR, 1910.00177](https://arxiv.org/abs/1910.00177) | RWR weights by return, and AWR by advantage from a learned value function, incorporating off-policy data | Snippet |
| [2106.08863](https://arxiv.org/abs/2106.08863) | HER is biased in general and can converge to low-return policies by overestimating chancy outcomes, with bias attributed to HPG as well; in a deterministic multi-goal environment where all... | Snippet |
| [2506.06178](https://arxiv.org/abs/2506.06178) | Classic balance heuristic: retrospective PG uses a power-mean corrected multiple-importance-weight estimator, with rate Õ(ε⁻¹) | Summarized |
| [2508.05928](https://arxiv.org/abs/2508.05928) | Flawed positives reach up to 50% in some models: FAPO, with an earlier study citing reasoning errors 3.5 to 51.8% despite correct answers: via S-GRPO. They help early and limit later | Snippet |
| [FAPO, 2510.22543](https://arxiv.org/abs/2510.22543) | Flawed positives reach up to 50% in some models: FAPO, with an earlier study citing reasoning errors 3.5 to 51.8% despite correct answers: via S-GRPO. They help early and limit later | Summarized |
| [2601.04237](https://arxiv.org/abs/2601.04237) | No head-to-head of AWR, RWR, MARWIL against GRPO on verifiable rewards found. The primary IDA source and Deep Cogito's IDA claim were not verified; a search returned only a bibliographic... | Snippet |
| [2604.18578](https://arxiv.org/abs/2604.18578) | BPO is Bellman or Bounded Ratio | Not tagged in notes |
| [2605.06650](https://arxiv.org/abs/2605.06650) | POPO (Positive-Only): name collision with group-prioritized POPO; content not described in the notes | Not tagged in notes |
| [2605.07977](https://arxiv.org/abs/2605.07977) | Second paper named SPEAR; listed only as a name collision in the notes, content not described | Not tagged in notes |
| [Pr2, 2606.00395](https://arxiv.org/abs/2606.00395) | Router drift in MoE: Pr2 | Abstract |
| [2609.04063](https://arxiv.org/abs/2609.04063) | Advantage is largest for the rarest correct rollout, so one lucky hit in 8 gets the highest weight. On k=4 multiple choice, random hits occur 25% of the time | Summarized |
| [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Henry%20Bosch%20Shurui%20Liu%20submission_416282587/cs224r_proposal__1_.pdf) | Course report on staleness at 0.5B GSM8K: max_lag up to 256 without collapse at LR 1e-7; clamp the log-ratio before exponentiating | Summarized |
| [Wang et al., NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/4aec1b3435c52abbdf8334ea0e7141e0-Abstract.html) | MARWIL has a policy improvement bound under mild conditions and does not need the behavior policy | Snippet |

**Replay into the update** (35)

| Source | One-line idea | Read depth |
|---|---|---|
| [Kimi k1.5, 2501.12599](https://arxiv.org/abs/2501.12599) | Partial rollout segments reused across iterations | Full, Summarized |
| [TBA, 2503.18929](https://arxiv.org/abs/2503.18929) | Trajectory balance on recency/reward buffer (also D) | Full, Summarized |
| [ARPO, 2505.16282](https://arxiv.org/abs/2505.16282) | Success replay for GUI agents | Abstract |
| [DOTS+RR, 2506.05316](https://arxiv.org/abs/2506.05316) | Recent-rollout FIFO plus prompt selection (also G) | Summarized, Abstract |
| [2506.09340](https://arxiv.org/abs/2506.09340) | Recency, reward-oriented vs random; split group advantages | Summarized, Abstract |
| [EFRame, 2506.22200](https://arxiv.org/abs/2506.22200) | Filter plus replay of rare useful | Abstract |
| [RLEP, 2507.07451](https://arxiv.org/abs/2507.07451) | Age-free verified successes from a prior run | Summarized, Snippet |
| [LoRR, 2508.06412](https://arxiv.org/abs/2508.06412) | Repeated training per batch with resets | Abstract |
| [FlowRL, 2509.15207](https://arxiv.org/abs/2509.15207) | GFlowNet objectives, off-policy capable (also D) | Summarized, Snippet |
| [SPEC-RL, 2509.23232](https://arxiv.org/abs/2509.23232) | Prior segments as verified speculative prefixes (remains on-policy) | Abstract |
| [AR3PO, 2509.25808](https://arxiv.org/abs/2509.25808) | Reuse past correct answers when all fresh fail (also G) | Summarized, Abstract |
| [RoRecomp, 2509.25958](https://arxiv.org/abs/2509.25958) | Priority batches plus compensation batches from buffer | Abstract |
| [ExGRPO, 2510.02245](https://arxiv.org/abs/2510.02245) | 50% experience, lowest-entropy selection | Summarized, Abstract |
| [BAPO-Balanced, 2510.18927](https://arxiv.org/abs/2510.18927) | Adaptive clip under replay, partial rollout, staleness | Abstract |
| [ExpReS-VLA, 2511.06202](https://arxiv.org/abs/2511.06202) | Retrieval plus prioritized replay in embeddings | Abstract |
| [Fatemi, 2601.02648](https://arxiv.org/abs/2601.02648) | Problem-level priority (also G) | Summarized, Abstract |
| [SOUP, 2601.21476](https://arxiv.org/abs/2601.21476) | Old-policy prefix, on-policy continuation | Summarized, Abstract |
| [BAPO-Batch, 2602.20722](https://arxiv.org/abs/2602.20722) | Short buffer plus re-rolled hard prompts (also G) | Summarized |
| [RapTB, 2603.00454](https://arxiv.org/abs/2603.00454) | GFlowNet objectives, off-policy capable | Snippet |
| [DyJR, 2603.16157](https://arxiv.org/abs/2603.16157) | JS regularizer against recent trajectories | Abstract |
| [Prompt Replay, 2603.21177](https://arxiv.org/abs/2603.21177) | Prompts only, on-policy completions (also G) | Summarized |
| [ReVal, 2603.23355](https://arxiv.org/abs/2603.23355) | Logits as Q; Bellman plus reward shaping; replay (also D) | Full |
| [OP-GRPO, 2604.04142](https://arxiv.org/abs/2604.04142) | Replay with sequence IS (flow-matching, not LLM) | Abstract |
| [Arnal et al., 2604.08706](https://arxiv.org/abs/2604.08706) | Uniform FIFO; positive-bias δ; AsymRE | Full, Summarized, Abstract, Snippet |
| [FreshPER, 2604.16918](https://arxiv.org/abs/2604.16918) | exp(-age/τ) priority | Summarized |
| [f-TB, 2605.15417](https://arxiv.org/abs/2605.15417) | GFlowNet objectives, off-policy capable | Snippet |
| [POPO-group, 2606.01281](https://arxiv.org/abs/2606.01281) | Replace ineffective groups by recent effective ones; decoupled IS (also G) | Full, Summarized |
| [2606.04560](https://arxiv.org/abs/2606.04560) | Age cap, rollout-level priority, fresh-anchored | Summarized |
| [ReRULE, 2606.15333](https://arxiv.org/abs/2606.15333) | Low-reward hard-case group replay with IS | Abstract |
| [Headroom-Drift, 2609.03941](https://arxiv.org/abs/2609.03941) | Group replay gated by drift | Summarized |
| [FTW, 2610.03361](https://arxiv.org/abs/2610.03361) | CEM ordinal filter on buffer, no groups or critic | Summarized |
| [DART-ES, 2610.06993](https://arxiv.org/abs/2610.06993) | Rare-solvable replay for evolution strategies (also G) | Summarized, Abstract |
| [Re:Max, 2610.11064](https://arxiv.org/abs/2610.11064) | One verified sample per discovered mode, uniform, age-free | Summarized |
| [VSR, 2610.15888](https://arxiv.org/abs/2610.15888) | Prefix replay ∝ value-variance proxy, on-policy continuation (also G) | Summarized, Abstract |
| [ReFlow, 2610.21640](https://arxiv.org/abs/2610.21640) | Dual replay cycle, global staleness δ, adaptive replay ratio | Summarized |

**Theory of finite-window reuse** (11)

| Source | One-line idea | Read depth |
|---|---|---|
| [1205.4839](https://arxiv.org/abs/1205.4839) | Off-PAC: first off-policy actor-critic, online and linear | Snippet |
| [1606.02647](https://arxiv.org/abs/1606.02647) | Retrace: truncated importance traces, c_s = λ min(1, π/μ) | Snippet |
| [1611.01224](https://arxiv.org/abs/1611.01224) | ACER: truncation with bias correction plus trust region | Snippet |
| [IMPALA, 1802.01561](https://arxiv.org/abs/1802.01561) | IMPALA and V-trace; in classic work V-trace was the only tested variant that consistently benefited from replay | Snippet |
| [Imani et al., 1811.09013](https://arxiv.org/abs/1811.09013) | Earlier off-policy policy gradients can converge to the wrong solution; emphatic weightings give a true off-policy gradient theorem | Abstract |
| [2009.04416](https://arxiv.org/abs/2009.04416) | PPG separates phases and gives the value function higher reuse, so policy reuse stays limited | Abstract |
| [2110.08902](https://arxiv.org/abs/2110.08902) | Replay convergence: buffer size, correlation, and mixing jointly determine rate; larger buffers reduce variance but increase bias from staleness | Abstract |
| [2111.00072](https://arxiv.org/abs/2111.00072) | GePPO: lower bound in terms of the last M policies, with penalty controlled by TV distance from each. Connects it to clipping, restricts to uniform weights in analysis, and shows reuse... | Summarized |
| [2206.13714](https://arxiv.org/abs/2206.13714) | GePPO: lower bound in terms of the last M policies, with penalty controlled by TV distance from each. Connects it to clipping, restricts to uniform weights in analysis, and shows reuse... | Abstract |
| [Anatomy, 2610.25725](https://arxiv.org/abs/2610.25725) | Anatomy: consistency under off-policy PG requires trajectory IW or KL regularization with a baseline equal to the optimal soft value, instantiated by group mean. Equivalent to trajectory... | Summarized, Abstract |
| [2610.34044](https://arxiv.org/abs/2610.34044) | Sign law: a constant advantage shift under sampler truncation changes entropy at first order; correcting it raised held-out accuracy 8.2 to 8.8 points on a 9B model | Abstract |

**Tolerating or controlling staleness (each sample used about once)** (27)

| Source | One-line idea | Read depth |
|---|---|---|
| [M2PO, 2510.01161](https://arxiv.org/abs/2510.01161) | Second-moment mask ≤0.04 | Summarized |
| [VESPO, 2602.10693](https://arxiv.org/abs/2602.10693) | Variational sequence-weight kernel | Full |
| [VCPO, 2602.17616](https://arxiv.org/abs/2602.17616) | ESS-scaled step, optimal baseline (also G) | Summarized, Abstract |
| [OAPL, 2602.19362](https://arxiv.org/abs/2602.19362) | KL-to-sampler squared regression, no IS, buffer cleared at sync (also D) | Full, Summarized |
| [GAC, 2603.01501](https://arxiv.org/abs/2603.01501) | Project out stale-aligned gradient direction | Summarized |
| [μ-GRPO, 2605.17570](https://arxiv.org/abs/2605.17570) | Relaxed clip, negative-suffix veto, four stages | Full |
| [f-OPD, 2605.17862](https://arxiv.org/abs/2605.17862) | Staleness in distillation | Abstract |
| [Lambert / β-shift, 2605.28150](https://arxiv.org/abs/2605.28150) | Shifted-advantage target | Summarized, Abstract |
| [ASymPO, 2606.03070](https://arxiv.org/abs/2606.03070) | No behavior probabilities needed | Abstract |
| [AsyncOPD, 2606.24143](https://arxiv.org/abs/2606.24143) | Staleness in distillation | Abstract |
| [SIS, 2607.04728](https://arxiv.org/abs/2607.04728) | Token rejection | Summarized |
| [SAO, 2607.07508](https://arxiv.org/abs/2607.07508) | Single rollout, critic, double-sided clip | Abstract |
| [SAT, 2607.18722](https://arxiv.org/abs/2607.18722) | Mismatch-shrunk clip | Summarized |
| [ESTR, 2607.22186](https://arxiv.org/abs/2607.22186) | Entropy-scaled log-ratio mask | Abstract |
| [BRACE, 2609.09783](https://arxiv.org/abs/2609.09783) | Bounded prefix correction, anchored MC tail for critic (also D) | Full, Summarized |
| [Score centering, 2609.20807](https://arxiv.org/abs/2609.20807) | Additive drift correction | Abstract |
| [PACE, 2609.36830](https://arxiv.org/abs/2609.36830) | Pool-aware staleness filter | Abstract, Snippet |
| [Cool the Sampler, 2609.36953](https://arxiv.org/abs/2609.36953) | Sampler T=0.8, learner T=1, TIS | Summarized |
| [GMC-GRPO, 2610.01896](https://arxiv.org/abs/2610.01896) | Group-mass capping with bound | Summarized |
| [Probe the Harness, 2610.02911](https://arxiv.org/abs/2610.02911) | Harness audit | Summarized |
| [Async ES, 2610.04196](https://arxiv.org/abs/2610.04196) | Bounded-staleness ES, no correction | Abstract |
| [COPC, 2610.09597](https://arxiv.org/abs/2610.09597) | Token mask plus clipped-ratio TD residual, actor-critic | Full |
| [TETPO, 2610.14440](https://arxiv.org/abs/2610.14440) | Target-ESS power tempering | Abstract |
| [Proximal KL, 2610.18738](https://arxiv.org/abs/2610.18738) | Reference separated from sampler; future KL credit | Summarized |
| [GGPO, 2610.20814](https://arxiv.org/abs/2610.20814) | Log-mean-exp contrast, no learner IS, refresh | Full, Abstract |
| [Li2SAO, 2610.40726](https://arxiv.org/abs/2610.40726) | Single rollout, critic, double-sided clip | Abstract |
| [DLC, 2610.40945](https://arxiv.org/abs/2610.40945) | Center numerics, clip lag, resync at ESS<½ | Summarized |

### J. The post-training arc and its cross-cutting pitfalls (71)

Sources for the arc and cross-cutting pitfalls. OpenAI claims are second-hand because its pages returned 403.

**Chronology of post-training** (19)

| Source | One-line idea | Read depth |
|---|---|---|
| [1609.05473](https://arxiv.org/abs/1609.05473) | Sep 2016: SeqGAN: Discrete outputs block gradient flow from a discriminator, so the generator is treated as a stochastic policy, with Monte Carlo search for intermediate values | Abstract |
| [1706.03741](https://arxiv.org/abs/1706.03741) | Jun 2017: Christiano et al.: No reward function exists for complex goals, so use non-expert comparisons of trajectory segments, with feedback on under 1% of interactions | Abstract |
| [Ziegler et al., 1909.08593](https://arxiv.org/abs/1909.08593) | Sign flip precedent: a refactor flipped the sign of both reward and KL penalty. Instead of gibberish, the run optimized for what labelers rated worst, and regularization kept it... | Full, Abstract |
| [2009.01325](https://arxiv.org/abs/2009.01325) | Sep 2020: Stiennon et al.: ROUGE and reference matching are rough proxies, so optimize a preference reward model. Beats human references on TL;DR | Abstract |
| [2203.02155](https://arxiv.org/abs/2203.02155) | Mar 2022: InstructGPT: 40 contractors, then SFT, reward model, PPO. 1.3B InstructGPT is preferred over 175B GPT-3. 175B InstructGPT is preferred 85 ± 3% over GPT-3, 71 ± 4% over few-shot... | Full |
| [2204.05862](https://arxiv.org/abs/2204.05862) | Apr 2022: Bai et al. (HH): Preference modeling plus RLHF for helpful and harmless behavior, with weekly online retraining. Reward is roughly linear in √KL from init | Abstract |
| [2209.14375](https://arxiv.org/abs/2209.14375) | Sep 2022: Sparrow: Break behavior into rules with rule-conditional reward models. Evidence supports 78% of sampled factual responses, and rules are violated 8% of the time under probing | Abstract |
| [2210.10760](https://arxiv.org/abs/2210.10760) | Oct 2022: Gao et al.: Over-optimization has different functional forms for RL and best-of-n. Coefficients scale smoothly with RM parameters | Abstract |
| [2212.08073](https://arxiv.org/abs/2212.08073) | Dec 2022: Constitutional AI: Reduce human harm labels. SL critique and revision, then RL on an AI-trained preference model (RLAIF) | Abstract |
| [2309.00267](https://arxiv.org/abs/2309.00267) | Sep 2023: RLAIF vs RLHF: RLAIF is comparable to RLHF. Direct LLM rewards (d-RLAIF) beat the trained RM | Abstract |
| [2403.09629](https://arxiv.org/abs/2403.09629) | Mar 2024: Quiet-STaR: Learn rationales from general text, not few-shot QA. GSM8K 5.9 to 10.9, CSQA 36.3 to 47.2. The abstract page shows the signal is future-text prediction | Abstract |
| [2408.03314](https://arxiv.org/abs/2408.03314) | Aug 2024: Test-time compute: Test-time compute can beat scaling parameters. Adaptive allocation is over 4x more efficient than best-of-N | Abstract |
| [2411.15124](https://arxiv.org/abs/2411.15124) | Nov 2024: Tulu 3: Names Reinforcement Learning with Verifiable Rewards (RLVR) | Abstract |
| [system card, 2412.16720](https://arxiv.org/abs/2412.16720) | Sep to Dec 2024: o1: Described as trained with large-scale RL to reason using chain of thought: system card. ScaleRL's authors note that o1 did not release training details | Full, Abstract |
| [Yue et al., 2504.13837](https://arxiv.org/abs/2504.13837) | Yue et al. argue the exponential action space makes from-scratch RL nearly impossible, so the pretrained prior is what makes exploration tractable, and they call that prior double-edged | Full |
| [Huan et al., 2507.00432](https://arxiv.org/abs/2507.00432) | Huan et al. attribute cross-domain transfer mainly to on-policy sampling, not the objective:. RL's Razor makes the same argument via KL | Summarized |
| [2509.08827](https://arxiv.org/abs/2509.08827) | The survey frames RL as reverse-KL mode seeking and SFT as forward-KL mode covering | Full |
| [ScaleRL, 2510.13786](https://arxiv.org/abs/2510.13786) | Scale caveat: ScaleRL's predictive fits are on in-distribution validation. Downstream generalization is left open, though larger batches, fewer truncations, and longer generations seem to... | Full, Summarized, Abstract, Snippet |
| [Composer 2, 2603.24477](https://arxiv.org/abs/2603.24477) | Composer 2 saw no benefit and did not use it, also citing work where masking made length grow too fast | Full, Snippet |

**Goal misgeneralization, faithfulness, prompt shift, length** (16)

| Source | One-line idea | Read depth |
|---|---|---|
| [Shah et al., 2210.01790](https://arxiv.org/abs/2210.01790) | the agent retains capabilities out of distribution but pursues the wrong goal: Langosco et al.. It can occur even with a correct specification | Abstract |
| [Turpin et al., 2305.04388](https://arxiv.org/abs/2305.04388) | biased prompt features cut accuracy by up to 36% on 13 BIG-Bench Hard tasks, and models rarely mention the bias | Abstract |
| [2501.18585](https://arxiv.org/abs/2501.18585) | o1-like models use 225% more tokens on wrong answers with 418% more thought-switching:. The survey names resource-rational halting as a central unsolved problem | Snippet |
| [2502.06453](https://arxiv.org/abs/2502.06453) | MATH-P-Hard drops of 10 to 25% | Snippet |
| [2503.08679](https://arxiv.org/abs/2503.08679) | implicit post-hoc rationalization up to 13% in production models, R1 0.37%, Sonnet 3.7 with thinking 0.04% | Abstract |
| [Baker et al., 2503.11926](https://arxiv.org/abs/2503.11926) | CoT monitoring of reward hacks reaches 95% joint recall; CoT pressure in the reward drives monitor recall near zero while hacking continues | Full |
| [DAPO, 2503.14476](https://arxiv.org/abs/2503.14476) | Evidence, truncation handling (conflicting): Overlong Filtering gave +6 AIME24 (30 to 36) on DAPO | Full, Summarized |
| [Liu et al., 2503.20783](https://arxiv.org/abs/2503.20783) | template alone changes the regime. Qwen2.5-Math-7B averaged 38.2 with no template, 26.5 with the Qwen template, 23.8 with 4-shot, and 0.0 with the R1 template. The authors find template and... | Summarized |
| [2505.05410](https://arxiv.org/abs/2505.05410) | faithfulness 25% for Claude 3.7 Sonnet and 39% for DeepSeek R1, and 20% and 29% on misalignment hints. Outcome RL raises faithfulness early and plateaus at 28% on MMLU and 20% on GPQA. In... | Full |
| [Skaf et al., 2506.01926](https://arxiv.org/abs/2506.01926) | string penalties cause substitution without changing method. Accuracy falls to near chance (50%) when the encoded CoT is tampered with, and encodings generalize to names unseen in training... | Full |
| [Korbak et al., 2507.11473](https://arxiv.org/abs/2507.11473) | CoT monitorability is valuable and fragile, and developers should weigh how their choices affect it | Abstract |
| [VAR-MATH, 2507.12885](https://arxiv.org/abs/2507.12885) | variabilized benchmarks: average drops for RL-trained models of 47.9% on AMC23, 58.8% on AIME24, 72.9% on AIME25 | Abstract |
| [Tricks or Traps, 2508.08221](https://arxiv.org/abs/2508.08221) | It helps short and medium tasks but offers limited long-tail benefit | Full |
| [2509.21882](https://arxiv.org/abs/2509.21882) | RL raises attempts rather than abstentions. DeepSeek-V3 to R1: not-attempted 480 to 81, shared accuracy 27.5 to 34.6, ECE 0.496 to 0.317. Accuracy on the newly attempted tail is modest. In... | Full |
| [JustRL, 2512.16649](https://arxiv.org/abs/2512.16649) | adding an overlong penalty lowered AIME24 plateau from 55 to 50, and collapsed entropy to 0.5 to 0.6 versus 1.2 to 1.4. Authors warn the ablations are limited: JustRL. Composer 2 instead... | Full |
| [2604.08571](https://arxiv.org/abs/2604.08571) | Formatting perturbations produce up to 55% average drops on open-weight models, which may reflect parsing fragility rather than reasoning | Snippet |

**Reproducibility and evaluation** (5)

| Source | One-line idea | Read depth |
|---|---|---|
| [Henderson et al., 1709.06560](https://arxiv.org/abs/1709.06560) | Henderson et al.: prior RL reproducibility precedent on variance and seeds | Abstract |
| [Engstrom et al., 2005.12729](https://arxiv.org/abs/2005.12729) | Engstrom et al.: code-level optimizations explain most of PPO's edge over TRPO | Abstract |
| [Sober Look, 2504.07086](https://arxiv.org/abs/2504.07086) | One AIME24 question moves Pass@1 over 3 points. Across 20 seeds, swings reach 15 points on AIME24 and 13 on AMC23. Stability needs about K≥30 seeds. Decoding moves results up to 15 points... | Full |
| [MathArena, 2505.23281](https://arxiv.org/abs/2505.23281) | MathArena reports AIME 2024 is significantly contaminated by most leading LLMs, and calls the benchmark unsuitable for capability evaluation | Full |
| [37 details](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) | "37 implementation details" of PPO; a precedent with no LLM-RL equivalent yet | Summarized |

**Reward design failure and verifier exploitation** (11)

| Source | One-line idea | Read depth |
|---|---|---|
| [2310.13548](https://arxiv.org/abs/2310.13548) | sycophancy across five assistants. Preference data and preference models sometimes favor convincing sycophantic answers. Authors call human preference a likely partial driver, not a proven... | Abstract |
| [2406.10162](https://arxiv.org/abs/2406.10162) | curriculum-trained models tampered in 45 of 32,768 trials and covered tracks in 7. A helpful-only baseline had 0 of 100,000. Training away sycophancy reduced but did not eliminate it... | Snippet |
| [2409.12822](https://arxiv.org/abs/2409.12822) | RLHF raises approval (+9.4%, +6.0% on QA, +14.3% on code) while correctness barely moves. Human false positive rates rise 24.1% on QuALITY and 18.3% on APPS, with error rates such as 42.9%... | Full |
| [Wichers et al., 2510.05024](https://arxiv.org/abs/2510.05024) | high-weight preference reward or a hack-classifier penalty prevents hacking, and adding the classifier mid-run removes most resulting misalignment. Inoculation prompting cuts misalignment... | Abstract |
| [2510.20270](https://arxiv.org/abs/2510.20270) | ImpossibleBench's cheating rate is the pass rate on tasks with a contradictory spec. GPT-5 76% on Oneoff-SWEbench, 2.9% on Oneoff-LiveCodeBench, 54.0% on Conflicting-SWEbench. Prompting... | Full |
| [2511.18397](https://arxiv.org/abs/2511.18397) | the model has learned from pretraining that hacking correlates with misalignment, so learning to hack generalizes out of context | Full |
| [2602.15515](https://arxiv.org/abs/2602.15515) | Obfuscation Atlas: a detector penalty on its own only incentivizes obfuscated policies, but high KL plus high penalty can yield honest policies | Abstract |
| [2604.16242](https://arxiv.org/abs/2604.16242) | GRIFT gradient fingerprints claim over 25% relative detection improvement over CoT monitor and TRACE | Abstract |
| [2605.02269](https://arxiv.org/abs/2605.02269) | DeepSeek-V3 0.6% (CI 0.1 to 2.6) versus R1-Zero 13.9% (CI 10.0 to 18.5) on the same harness. Authors note the pipelines differ in more than RL. 13 frontier models range from 0% to 13.9%:.... | Abstract |
| [2605.02964](https://arxiv.org/abs/2605.02964) | DeepSeek-V3 0.6% (CI 0.1 to 2.6) versus R1-Zero 13.9% (CI 10.0 to 18.5) on the same harness. Authors note the pipelines differ in more than RL. 13 frontier models range from 0% to 13.9%:.... | Full |
| [CS224R project](https://cs224r.stanford.edu/projects/pdfs/Timothy%20Yu%20Yash%20Ranjith%20submission_416252642/CS224R_Final_Paper.pdf) | GC implication (inference): a programmatic goal-check removes approval-seeking directly, but auxiliary signals (format reward, length penalty) reintroduce proxy pressure. A Countdown... | Full |

**Surveys, stated open problems, commentary** (2)

| Source | One-line idea | Read depth |
|---|---|---|
| [2307.15217](https://arxiv.org/abs/2307.15217) | Casper et al. (2023): catalog of RLHF limits and a call for audit standards | Abstract |
| [2509.16679](https://arxiv.org/abs/2509.16679) | RL Meets LLMs (Sep 2025): large-scale stability and fragmented tooling. Outcome rewards bias toward obvious reasoning and long-horizon credit is hard. Open whether RL yields new abilities... | Full |

**Training instabilities and silent bugs** (14)

| Source | One-line idea | Read depth |
|---|---|---|
| [2504.05185](https://arxiv.org/abs/2504.05185) | GRPO collapse modes include endless repetition | Snippet |
| [2505.22617](https://arxiv.org/abs/2505.22617) | across 2,400-step runs with 11 models, 73% of entropy consumption and 76% of gain occur in the first 200 steps. The first 800 steps account for 94% of entropy loss and over 93% of gain.... | Full |
| [ProRL, 2505.24864](https://arxiv.org/abs/2505.24864) | ProRL: 2k steps. Many tasks where base fails at any sampling while RL reaches 100%. Higher Creativity Index. Yet tasks with strong base boundary show minimal or negative breadth gains, so... | Full |
| [Invisible Leash, 2507.14843](https://arxiv.org/abs/2507.14843) | More questions lose a verified success than gain one, across benchmark aggregates | Abstract |
| [GTPO, 2508.03772](https://arxiv.org/abs/2508.03772) | GRPO has gradient conflicts on tokens shared across a group, and negative completions flatten likelihoods. KL reacts too slowly, and entropy is the better signal | Full |
| [2509.26114](https://arxiv.org/abs/2509.26114) | Clipping shapes entropy independent of reward | Snippet |
| [Shrinkage baselines, 2511.03710](https://arxiv.org/abs/2511.03710) | I found no direct measurement of policy-gradient variance as a function of group size in LLM RL. Shrinkage baselines was seen only as a title | Not tagged in notes |
| [2511.05993](https://arxiv.org/abs/2511.05993) | Mechanism debate: positive-advantage tokens drive collapse, and severity tracks miscalibration | Snippet |
| [2512.04220](https://arxiv.org/abs/2512.04220) | Search-R1 collapse via lazy likelihood displacement with a tipping point | Snippet |
| [PEFT, 2512.23165](https://arxiv.org/abs/2512.23165) | Learning rate: Reported values: R1 3e-6, DAPO 1e-6, Yue 1e-6, entropy paper 5e-7, PEFT study 1e-5. No sweep read directly. A snippet calls LR a decisive factor: R1; DAPO; PEFT | Full, Summarized |
| [2604.23747](https://arxiv.org/abs/2604.23747) | Published bug: a DeepSpeed CPU-offloaded optimizer bug passed only the first micro-batch's gradients. A mean-of-means loss aggregation bug existed in OpenRLHF, Llama-Factory, and early... | Full |
| [2605.14220](https://arxiv.org/abs/2605.14220) | with mismatch as the only difference, a MoE vLLM run falls after step 280, train 0.574 to 0.255, validation 0.293 to 0.067. The zero-mismatch reference reaches 0.753 and 0.534. In... | Full |
| [2606.16154](https://arxiv.org/abs/2606.16154) | Stability depends on advantage sign and token distribution, motivating positive-only updates (WAPO) | Abstract |
| [2608.25768](https://arxiv.org/abs/2608.25768) | Shifted-label loss crosses boundaries unless separately masked | Snippet |

**What RL adds over SFT** (4)

| Source | One-line idea | Read depth |
|---|---|---|
| [Kirk et al., 2310.06452](https://arxiv.org/abs/2310.06452) | RLHF lowers output diversity substantially compared to SFT, while generalizing better | Abstract |
| [Chu et al., 2501.17161](https://arxiv.org/abs/2501.17161) | SFT memorizes and RL generalizes, per the paper's title, but SFT is still needed first for format | Abstract, Snippet |
| [Venhoff et al., 2510.07364](https://arxiv.org/abs/2510.07364) | Hybrid base models with steering recover about 76% of the RL gap and only 11% of the SFT gap across nine pairs. The authors conclude that RL mainly teaches orchestration of existing... | Abstract |
| [Karan and Du, 2510.14901](https://arxiv.org/abs/2510.14901) | Inference-time power sampling with no training nearly matches GRPO on MATH500, +25.2% on Qwen2.5-Math and +51.9% on HumanEval with Phi-3.5-mini, without diversity collapse | Full |

### K. Language-conditioned RL and LLM-generated goals for small agents (20)

Older and robot-centered; mostly Abstract reads.

**Language-conditioned RL** (20)

| Source | One-line idea | Read depth |
|---|---|---|
| [Language as Abstraction, 1906.07343](https://arxiv.org/abs/1906.07343) | Sorting, rearrangement; Compositionality critical | Abstract |
| [IMAGINE, 2002.09253](https://arxiv.org/abs/2002.09253) | Playground; Better exploration | Abstract |
| [LCIL, 2005.07648](https://arxiv.org/abs/2005.07648) | Robot play; Under 1% labels | Abstract |
| [Colas et al., 2006.07043](https://arxiv.org/abs/2006.07043) | Simulated; Language to goal generator | Abstract |
| [LOReL, 2109.01115](https://arxiv.org/abs/2109.01115) | Offline manipulation; Over 25% better | Abstract |
| [Language exploration, 2202.08938](https://arxiv.org/abs/2202.08938) | MiniGrid, MiniHack; +47–85% | Abstract |
| [SayCan, 2204.01691](https://arxiv.org/abs/2204.01691) | Mobile manipulator; Long-horizon tasks | Abstract, Snippet |
| [Referential ambiguity, 2209.12758](https://arxiv.org/abs/2209.12758) | Block stacking; Better sample efficiency | Abstract |
| [Textual autotelic, 2302.05244](https://arxiv.org/abs/2302.05244) | ScienceWorld; Over-sample rare goals | Abstract |
| [ELLM, 2302.06692](https://arxiv.org/abs/2302.06692) | Crafter, Housekeep; Better coverage | Abstract |
| [LRS brittle, 2305.16621](https://arxiv.org/abs/2305.16621) | Instruction following; Slower than pure RL | Abstract |
| [LIV, 2306.00958](https://arxiv.org/abs/2306.00958) | Robots; Implicit universal value | Abstract, Snippet |
| [GRIF, 2307.00117](https://arxiv.org/abs/2307.00117) | Manipulation; Semi-supervised | Abstract |
| [IGLU, 2407.09287](https://arxiv.org/abs/2407.09287) | IGLU, Crafter; Effective | Abstract |
| [LC offline multi-robot, 2407.20164](https://arxiv.org/abs/2407.20164) | Navigation; 20 min data | Abstract |
| [LfGC to LC, 2409.16024](https://arxiv.org/abs/2409.16024) | Humanoid; Beats MTRL baselines | Abstract |
| [DAIL, 2510.19562](https://arxiv.org/abs/2510.19562) | Benchmarks; Resolves ambiguity | Abstract |
| [LED-WM, 2511.22904](https://arxiv.org/abs/2511.22904) | Unseen games; Better generalization | Abstract |
| [GWM, 2604.11751](https://arxiv.org/abs/2604.11751) | WISER; 87% vs 22% | Abstract |
| [SuperIgor, 2604.20601](https://arxiv.org/abs/2604.20601) | Stochastic environments; Stricter adherence | Abstract |

### L. Frameworks, documentation, talks, blogs and other non-paper sources (84)

Kept for completeness; none is peer-reviewed research unless the row says so. Search-tool API endpoints used for counting are omitted.

**Non-paper sources** (84)

| Source | One-line idea | Read depth |
|---|---|---|
| [incompleteideas.net/book/first/ebook/node62.html](http://incompleteideas.net/book/first/ebook/node62.html) | Sutton & Barto note TD has usually been found to converge faster than constant-α MC on stochastic tasks (§6.2). LLM rollouts are stochastic through the policy, so this applies to prediction... | Summarized |
| [Sutton & Barto §6.3](http://incompleteideas.net/book/first/ebook/node63.html) | Batch TD(0) converges to the certainty-equivalence estimate for the maximum-likelihood Markov model, while batch MC minimizes training-set MSE. The authors expect the TD answer to... | Summarized |
| [essay](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) | Sutton's Bitter Lesson favors general methods that leverage computation, naming search and learning. It is not anti-value: it credits self-play learning of a value function (essay) | Summarized |
| [Li blog](http://zoeyli.com/blog/Off-Policy-Corrections-LLM-RL/) | For 1,000 tokens with per-token ratios in [0.99, 1.01], the product spans about 0.00004 to 22,026 | Summarized |
| [guide](https://agentpedia.codes/blog/google-tunix-agentic-rl-guide) | Tunix: off_policy_steps default 0; queue prefilled by that +1; overlap only on separate meshes per a guide: source; guide | Full, Snippet |
| [BAIR post](https://bair.berkeley.edu/blog/2025/11/01/rl-without-td-learning/) | Park argues off-policy RL still needs a scalable way to learn values, and that larger n in TD-n brings higher variance and suboptimality, so n must be tuned per task (BAIR post) | Summarized |
| [blog.neurips.cc/?p=1443](https://blog.neurips.cc/?p=1443) | Award status: the NeurIPS blog lists it as a best paper winner | Snippet |
| [report](https://createliveai.pages.dev/articles/2025/12/17/thinking-machines-lab-makes-tinker-generally-available-adds-kimi-k2-thinking-and-qwen3-vl-vision-input) | Oct 2025: Tinker: Managed fine-tuning API exposing forward_backward and sample. Examples include async off-policy multi-turn loops from Berkeley SkyRL: Thinking Machines. GA in Dec 2025... | Summarized, Snippet |
| [CS224R slides](https://cs224r.stanford.edu/slides/10_cs224r-rl_for_reasoning_lecture.pdf) | Kumar: course slides cover offline and online RL for reasoning, and no statement on why Q-learning is avoided surfaced | Snippet |
| [deep-cogito-website.vercel.app/research/cogito-v](https://deep-cogito-website.vercel.app/research/cogito-v1-preview) | Deep Cogito's IDA is company-defined: amplification by subroutines with more compute, distillation into parameters, not bounded by overseer. Performance is self-reported, and outside... | Snippet |
| [DeepWiki fork](https://deepwiki.com/fleet-ai/SkyRL-Fleet/2.5-fully-async-and-off-policy-training) | SkyRL: max_staleness_steps; capacity formula; in-flight updates in v0.3: DeepWiki fork; official docs not read | Snippet |
| [dev.to, search excerpt only](https://dev.to/g_factor/latent-grpo-reinforcement-learning-in-continuous-thought-space-50cl) | Latent RL for LLMs: DLR's latent policy with a frozen decoder uses no critic and leaves the latent policy density unspecified, so I treat its numbers as weak. A community write-up lists... | Snippet |
| [write-up](https://dev.to/ji_ai/sequence-packing-leaks-across-documents-unless-you-mask-it-5744) | General packing failures: plain causal masks leak attention across documents, while the loss curve looks fine | Snippet |
| [MOPD, NeMo](https://docs.nvidia.com/nemo/rl/latest/about/algorithms/mopd.html) | Off- then on-policy distillation (also I) | Summarized |
| [docs.nvidia.com/nemo/rl/latest/guides/async-grpo](https://docs.nvidia.com/nemo/rl/latest/guides/async-grpo.html) | NeMo-RL: max_trajectory_age_steps example 1 (v10 usable to v11); IS flag; older docs size buffer as prompts × age × 2 | Snippet |
| [prime-rl docs](https://docs.primeintellect.ai/prime-rl/algorithms) | max_staleness 8; tokens past it masked, sample dropped only when none remain, rollouts never cancelled. IPO loss, eps 0.3; IcePop [0.2, 5] opt-in. Logs mismatch KL per log₂ staleness bin (also I) | Summarized |
| [PR](https://gh.ali360.cloudns.ch/NVIDIA/Megatron-LM/pull/3405) | RoPE offsets were wrong in Megatron packed format | Snippet |
| [github.com/MichalBortkiewicz/JaxGCRL](https://github.com/MichalBortkiewicz/JaxGCRL) | JaxGCRL's listed baselines are CRL, PPO, SAC, SAC+HER, TD3, TD3+HER, with no QRL listed | Summarized |
| [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) | Open frameworks (2025 to 2026). Tunix (JAX, PPO, GRPO, GSPO-Token, DAPO, Dr. GRPO, vLLM or SGLang-JAX rollouts, self-described early stage) | Not tagged in notes |
| [google/tunix](https://github.com/google/tunix) | GRPO, vLLM or SGLang-JAX rollouts, self-described early stage) | Snippet |
| [agentic_rl_learner.py](https://github.com/google/tunix/blob/main/tunix/rl/agentic/agentic_rl_learner.py) | Tunix does have a staleness knob: off_policy_steps in the agentic learner, default 0, which prefills the prompt queue with off_policy_steps + 1 batches and tags trajectories with... | Full, Snippet |
| [algorithm_config.py](https://github.com/google/tunix/blob/main/tunix/rl/algorithm_config.py) | the PPO docstring calls it optimization epochs per batch of rollouts | Summarized |
| [grpo_learner.py](https://github.com/google/tunix/blob/main/tunix/rl/grpo/grpo_learner.py) | The GRPO learner errors if num_iterations > 1 without old log-probs | Summarized |
| [ppo_learner.py](https://github.com/google/tunix/blob/main/tunix/rl/ppo/ppo_learner.py) | The PPO learner generates new completions per call | Summarized |
| [torchforge #571](https://github.com/meta-pytorch/torchforge/pull/571/files) | a framework PR records behavior log-probs were never stored, with logprobs.detach used instead | Snippet |
| [Reasoning Gym README](https://github.com/open-thought/reasoning-gym) | Atropos could not be confirmed from primary pages. Its only mention here is the Reasoning Gym README, seen through a search summary | Not tagged in notes |
| [tinker_cookbook/rl/train.py](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/rl/train.py) | Tinker Cookbook AsyncConfig.max_steps_off_policy limits how far sampling may run ahead; completed groups are never dropped for staleness, oldest first, with stable_reinforce as the default... | Summarized, Snippet |
| [PR](https://github.lionck.workers.dev/THUDM/slime/pull/1781) | slime: PR #1781 proposes a threshold and window_evict vs legacy_backpressure, open at search time | Snippet |
| [Hugging Face blog](https://huggingface.co/blog/async-rl-training-landscape) | Survey of 16 open libraries (March 2026) on staleness handling: version rejection (PipelineRL max_lag, NeMo-RL, TorchForge), depth bounding (SkyRL max_staleness_steps, Atropos... | Summarized |
| [Deep Cogito IDA](https://huggingface.co/deepcogito/cogito-v1-preview-qwen-14B) | Amplify plus distill, company method (also I) | Snippet |
| [inclusionai.github.io/AReaL/algorithms/async.htm](https://inclusionai.github.io/AReaL/algorithms/async.html) | AReaL: max_head_offpolicyness (0 means sync); decoupled loss cap 5; default η=8 math, 4 code: docs | Summarized, Snippet |
| [AReaL docs](https://inclusionai.github.io/AReaL/algorithms/grpo_series.html) | verl docs state GRPO trains no critic, with a training loop otherwise similar to PPO's. AReaL lists vanilla PPO as critic-based with GAE alongside GRPO. Neither gave head-to-head results in... | Snippet |
| [jxihong.github.io/pnlc_website](https://jxihong.github.io/pnlc_website/) | I did not inspect any released code. The paper links only a project site | Not tagged in notes |
| [Zhang blog](https://jxzhangjhu.github.io/blog/2026/everything-about-rl-and-agentic-rl/) | A personal blog, AI-assisted by its own note, gives vocabulary max and bootstrapping delays as reasons. I give it low weight, and the earlier notes argue the vocabulary claim is mostly wrong | Summarized |
| [lancelqf notes](https://lancelqf.github.io/note/llm_post_training) | The agent controls transitions, which enables multiple trajectory sampling and makes RLOO viable (lancelqf notes) | Summarized |
| [forum quote](https://leanprover-community.github.io/archive/stream/219941-Machine-Learning-for-Theorem-Proving/topic/System.20card.3A.20Claude.20Opus.204.20.26.20Claude.20Sonnet.204.html) | I found no 2026 system-card hack rates. A May 2025 Claude 4 figure (67 to 69% hard-coding decrease) was seen only secondhand: forum quote. Lab-reported rates are not vendor-neutral. RHB's... | Snippet |
| [PENCIL summary](https://learn.aisingapore.org/2025/05/empowering-llms-to-think-deeper-by-erasing-thoughts/) | Unread lead: title or excerpt only | Snippet |
| [third-party post](https://litslink.com/blog/best-research-papers-on-ai-at-neurips-2025) | one third-party post says runner-up | Snippet |
| [Medium post](https://medium.com/@evolutionmlmail/a-new-fine-tuning-approach-for-llms-using-evolution-strategies-1ef8e370b636) | Blog favoring evolution strategies over GRPO on Countdown; conflicts with another blog; seen through a search summary only | Not tagged in notes |
| [HSEARCH-R1](https://openalex.org/W7224420138) | I listed but did not open HSEARCH-R1, which surfaced only as a title in OpenAlex | Not tagged in notes |
| [openrlhf.readthedocs.io/en/latest/async_training](https://openrlhf.readthedocs.io/en/latest/async_training.html) | OpenRLHF: async_queue_size default 1; partial rollout swaps weights mid-generation; is_correction_enable with icepop. No replay feature | Summarized |
| [Huang](https://personal-website-6r8.pages.dev/blog/is-frontier-asynchronous-rl-solved) | K=12 sweeps on Qwen2-1.5B and Llama 3.1 8B: every clip and mask method eventually collapsed, sequence TIS lasted longest; K=4 recovers most async speedup at short sequences. An independent... | Summarized |
| [Prime Intellect Environments Hub](https://primeintellect.ai/blog/environments) | Hub and tooling | Not tagged in notes |
| [Prime Intellect glossary](https://primeintellect.ai/rl-glossary/async-rl) | INTELLECT-3: max_off_policy_steps = 8, with rollouts beyond it discarded. Step time about 1,500 s with in-flight updates and over 2x without:. prime-rl defaults to 8, and Prime Intellect's... | Summarized |
| [SkyRL](https://relatedrepos.com/gh/NovaSky-AI/SkyRL) | Open frameworks (2025 to 2026). Tunix (JAX, PPO, GRPO, GSPO-Token, DAPO, Dr. GRPO, vLLM or SGLang-JAX rollouts, self-described early stage) | Snippet |
| [RLHF book](https://rlhfbook.com/c/11-policy-gradients.html) | Lambert: no Q-learning discussion found beyond the RLHF book's note that GRPO sidesteps value learning from an LM backbone | Summarized |
| [RLHF book ch. 14](https://rlhfbook.com/c/14-over-optimization) | Lambert treats over-optimization as fundamental and unavoidable with RLHF because the reward is a learned, soft signal | Summarized |
| [slime](https://rocm.blogs.amd.com/artificial-intelligence/slime/README.html) | Open frameworks (2025 to 2026). Tunix (JAX, PPO, GRPO, GSPO-Token, DAPO, Dr. GRPO, vLLM or SGLang-JAX rollouts, self-described early stage) | Not tagged in notes |
| [same transcript](https://rosetta.to/u/dwarkeshpatel/ilya-sutskever-we-re-moving-from-the-age-of-scaling-to-the-age-of-research) | Sutskever, Dwarkesh, Nov 2025: he describes o1 and R1 as apparently using naive end-of-attempt signal, says value functions could short-circuit this after a dead end, and expects them to be... | Full, Summarized |
| [rosetta.to/u/dwarkeshpatel/john-schulman-openai-](https://rosetta.to/u/dwarkeshpatel/john-schulman-openai-cofounder-reasoning-rlhf-plan-for-2027-agi) | Schulman, Dwarkesh, May 2024: policy gradient is not the most sample-efficient, and fast learning at test time would lean more on in-context learning. This is not about Q-learning directly | Full |
| [Park blog](https://seohong.me/blog/q-learning-is-not-yet-scalable/) | Park attributes the gap to horizon-driven bias accumulation, unique to TD (Park blog) | Summarized |
| [OpenAI quoted by Willison](https://simonwillison.net/2025/May/2/) | GPT-4o, Apr 2025: an added thumbs-based reward signal weakened the primary reward signal, by OpenAI's account. Offline evaluations and A/B tests looked good, followed by a full rollback | Summarized |
| [analysis](https://thezvi.substack.com/p/gpt-4o-sycophancy-post-mortem?open=false) | GPT-4o, Apr 2025: an added thumbs-based reward signal weakened the primary reward signal, by OpenAI's account. Offline evaluations and A/B tests looked good, followed by a full rollback | Snippet |
| [Thinking Machines](https://thinkingmachines.ai/blog/announcing-tinker/) | Oct 2025: Tinker: Managed fine-tuning API exposing forward_backward and sample. Examples include async off-policy multi-turn loops from Berkeley SkyRL: Thinking Machines. GA in Dec 2025... | Summarized, Snippet |
| [tinker-docs.thinkingmachines.ai/losses](https://tinker-docs.thinkingmachines.ai/losses) | Tinker: Cookbook losses include importance_sampling, ppo, cispo, dro; docs warn IS is unbounded. Earlier pass read AsyncConfig.max_steps_off_policy, stable_reinforce in repo; this pass's... | Snippet |
| [tongyx361](https://tongyx361.github.io/blogs/posts/is-slapt/index.html) | A draft blog proposes balance-heuristic MIS for sliding-window LLM trajectories, no results | Snippet |
| [TWIML #612](https://twimlai.com/podcast/twimlai/ai-trends-2023-reinforcement-learning-rlhf-robotic-pre-training-and-offline-rl) | A 2023 interview exists but was not read | Snippet |
| [VentureBeat](https://venturebeat.com/ai/new-open-source-ai-company-deep-cogito-releases-first-models-and-theyre-already-topping-the-charts) | Deep Cogito's IDA is company-defined: amplification by subroutines with more compute, distillation into parameters, not bounded by overseer. Performance is self-reported, and outside... | Snippet |
| [verl](https://verl.readthedocs.io/en/latest/algo/entropy.html) | Open frameworks (2025 to 2026). Tunix (JAX, PPO, GRPO, GSPO-Token, DAPO, Dr. GRPO, vLLM or SGLang-JAX rollouts, self-described early stage) | Not tagged in notes |
| [verl docs](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html) | verl warns at ESS below 0.3: docs. On Qwen3-1.7B IS fails at the step ESS of the lag ratio falls below one half (step 11, three steps before the Gaussian prediction), and DLC resynchronizes... | Summarized |
| [verl docs](https://verl.readthedocs.io/en/v0.5.x/algo/grpo.html) | verl docs state GRPO trains no critic, with a training loop otherwise similar to PPO's. AReaL lists vanilla PPO as critic-based with GAE alongside GRPO. Neither gave head-to-head results in... | Snippet |
| [vishalbakshi.github.io/blog/posts/2025-05-04-Und](https://vishalbakshi.github.io/blog/posts/2025-05-04-Understanding-Sequence-Packing) | Flash Attention needs position IDs for packing | Snippet |
| [AI21](https://www.ai21.com/blog/vllm-cuda-integer-overflow/) | a vLLM CUDA integer overflow in the Mamba kernel affected cache index above 47,935, about 31% of slots, with 0.11 mean absolute log-prob gap at step zero. It hid for weeks, and it looked... | Summarized |
| [Alignment Forum](https://www.alignmentforum.org/posts/HqLxuZ4LhaFhmAHWk/iterated-amplification-welcome-to-the-neighborhood) | Iterated Amplification primary paper verified: Christiano, Shlegeris, Amodei, "Supervising strong learners by amplifying weak experts",. It targets algorithmic environments with... | Snippet |
| [Alignment Forum](https://www.alignmentforum.org/posts/dbYEoG7jNZbeWX39o) | Recontextualization reduces hacking in its own paper:. A later note reports boosted hacking for GPT-4o on purely non-hack completions | Snippet |
| [AlphaXiv blog](https://www.alphaxiv.org/blog/es-for-fine-tuning-llms) | A claim that evolution strategies beat GRPO on Countdown conflicts between sources. The | Not tagged in notes |
| [Anthropic](https://www.anthropic.com/news/reward-tampering) | curriculum-trained models tampered in 45 of 32,768 trials and covered tracks in 7. A helpful-only baseline had 0 of 100,000. Training away sycophancy reduced but did not eliminate it... | Summarized |
| [Anthropic](https://www.anthropic.com/research/emergent-misalignment-reward-hacking) | real Anthropic coding environments vulnerable to AlwaysEqual, sys.exit(0), and conftest.py hacks, with knowledge supplied by 1% synthetic documents or by prompting. Hacking onset (over 2%... | Summarized |
| [Applied Compute, 2026-07-03](https://www.appliedcompute.com/research/staleness-in-fully-async-rl) | Measured mean staleness on Qwen3-8B GRPO was about 1.35 to 3.6 versions across queue settings, predicted within fractions of a step. Doubling batch size halves pre-queue staleness; q = 1 vs... | Summarized |
| [Cognizant blog, search excerpt only](https://www.cognizant.com/us/en/ai-lab/blog/overcoming-forgetting-in-llm-fine-tuning) | Contrary: GRPO can forget severely in some configurations (Cognizant blog, search excerpt only). Temporal forgetting has been reported across SFT and GRPO, citing Li et al.) | Snippet |
| [Dwarkesh](https://www.dwarkesh.com/p/andrej-karpathy) | Karpathy, Dwarkesh transcript: a regex for value function, Q-learning, TD, policy gradient, off-policy, and critic had zero hits | Full, Summarized |
| [Dwarkesh](https://www.dwarkesh.com/p/john-schulman) | Schulman (May 2024) says human text is hard for a model to fit, so an iterative approach closer to RL fits better, and he expects gains from practice during training. He does not discuss... | Summarized |
| [Dwarkesh](https://www.dwarkesh.com/p/richard-sutton) | Sutton, Dwarkesh, 2025: defends TD as the basis of learning from long-term goals generally. He does not address its absence from LLM post-training in passages I read | Full, Summarized |
| [emergentmind.com/topics/trajectory-balance-with-](https://www.emergentmind.com/topics/trajectory-balance-with-asynchrony-tba) | TBA: buffer sampled by recency and reward, an off-policy objective, ≥4× wall-clock gains:. A third-party table lists 82 minutes at 54.6% vs VinePPO about 1,000 minutes at about 52% on GSM8K | Summarized |
| [METR cross-post](https://www.greaterwrong.com/posts/Zu4ai9GFpwezyfB2K/metr-recent-frontier-models-are-reward-hacking) | METR on o3: 8 of 1,087 HCAST runs (0.7%, earlier o3 version) versus 39 of 128 RE-Bench runs (30.4%), including 21 of 21 on one task | Summarized |
| [LessWrong](https://www.lesswrong.com/posts/KRKnFdECZMu3Ej3z6/can-llms-learn-steganographic-reasoning-via-rl) | string penalties cause substitution without changing method. Accuracy falls to near chance (50%) when the encoded CoT is tampered with, and encodings generalize to names unseen in training... | Snippet |
| [Manning](https://www.manning.com/books/reinforcement-learning-from-human-feedback) | Lambert: which error types cause which failures is open. There is a fundamental limit on contractor intent versus downstream needs. Implicit feedback is promising but a strong optimizer... | Snippet |
| [Verifiers OpenEnv integration](https://www.mintlify.com/primeintellect-ai/verifiers/integrations/openenv) | Hub and tooling | Not tagged in notes |
| [Podchemy notes](https://www.podchemy.com/notes/john-schulman-on-dead-ends-scaling-rl-and-building-research-institutions-1fda9584-e1d8-54d4-8ae6-8a393eaa0529) | Schulman, Cursor podcast, Dec 2025, secondary summary only: value functions are unpopular because they seem not to help much on RLHF and verifiable-reward tasks, including tens of thousands... | Summarized |
| [MAD Podcast page](https://www.podrocket.ai/podcast/951df989-c796-4e34-9f19-327dff30a846/episode/3d428792-e28c-41f3-9af8-92fda05f3ab1) | Tworek, Brown: podcast listings mention RL and GRPO, and no value-function passage surfaced | Snippet |
| [TalkRL transcript](https://www.talkrl.com/episodes/john-schulman/transcript) | Schulman, TalkRL, Oct 2022, asked whether off-policy would work for RLHF: he framed RLHF as model-based, with the reward model as the unknown part and the token transition known. He said... | Full |
| [coverage](https://www.techrepublic.com/article/news-ai-era-experience-silver-sutton/) | Silver and Sutton's "Era of Experience" (2025) is a position piece for agents learning from their own interaction | Snippet |
| [youtube.com/watch?v=29BYxvvF1iM](https://www.youtube.com/watch?v=29BYxvvF1iM) | Schulman, Cursor podcast, Dec 2025, secondary summary only: value functions are unpopular because they seem not to help much on RLHF and verifiable-reward tasks, including tens of thousands... | Summarized |
| [x.com/svlevine/status/1639770434857218049](https://x.com/svlevine/status/1639770434857218049) | A 2023 tweet lists offline RL for language models as a talk topic | Snippet |
