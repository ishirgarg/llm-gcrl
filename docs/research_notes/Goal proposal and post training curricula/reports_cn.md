
  Main findings:
  - **Filtering:** nearly every lab filters RL prompts by the policy's own pass rate, using 8 to 16 samples per prompt. None publishes an ablation of where the cut-offs sit.
  - **Seeds:** no report gives training-seed counts or standard deviations for any curriculum or filtering result.
  - **Curriculum evidence is thin and mixed:** a few single-run positives (GLM-4.5, Ring-lite, LongCat-2601) against a clear negative (Skywork-R1V3). GLM-4.5 also found length staging worse than training at full length.
  - **Self-play:** no lab uses proposer–solver self-play. The closest are DeepSeek-V3.2's agent-built environments, Seed-Prover's easier problem variants, and DeepSeekMath-V2's auto-labelling.
  - **Countdown:** the 24 game appears inside the RL mixes of DeepSeek-R1, Kimi K2, Seed1.5-Thinking and Ring-1T, as one logic task among many.
  - **Data releases:** only Skywork OR1, Open-Reasoner-Zero and Ring-lite (promised, not checked) release RL data.
  - **Census overlap:** none of these lab reports is in the census, so no "(in census)" one-liners were needed. The one overlap is SynLogic, which MiniMax-M1 uses.

  How the sources were read:
  - I downloaded 45 report PDFs into the scratch directory, converted them to text, and read the RL-data and training sections plus keyword passages. I did not read any report end to end.
  - Model cards and blogs were read through fetched summaries. ERNIE 4.5, Hunyuan-T1 and the MiniMax M2.1 and M2.5 pages are second-hand only.
  - Some numbers come from figure labels rather than tables. They are marked as such below.

  Not retrieved: the ERNIE 4.5 PDF, Qwen3-2507, GLM-4.6/4.7, Seed1.6, Seed-OSS, Seed2.1, Kimi K2-Thinking's recipe, and the Hunyuan-T1 primary post.

  ---

  # RL prompt, task and environment selection in Chinese open-weight lab reports (2024 to November 2026)

  ## Census of lab reports: table and per-report details

  ### Takeaway
  Nearly every lab filters RL prompts by the policy's own pass rate. Almost none publish an ablation of that filter, and none report training-seed variance. The earlier census covers academic curriculum papers only, so every lab report below is new to it. The one overlap is SynLogic, which MiniMax-M1 uses.

  ### Cited Findings

  **Read-depth key**
  - **[Sections]:** I downloaded the PDF from arXiv or GitHub and read its RL-data and training sections plus keyword passages elsewhere. I did not read it end to end.
  - **[Card/blog]:** I read an official model card or blog through a fetched summary.
  - **[Secondary]:** I saw only a search summary or a third-party write-up.

  **Compact table**

  Columns:
  - **Filter:** the pass-rate rule used to select prompts.
  - **Curriculum:** ordering by difficulty or domain, and staging of the length limit.
  - **Generation:** synthetic problems or environments.
  - **Self-play:** tasks made by the model itself.

  A dash means the report gives no detail on that point.

  | Report | Filter | Curriculum / ordering | Generation | Self-play / model-made tasks | Read |
  |---|---|---|---|---|---|
  | Qwen2.5-Math [2409.12122](https://arxiv.org/abs/2409.12122) | Keep 2–5 of 8 correct; 66K queries | — | MuggleMath-evolved SFT problems | — | Sections |
  | QwQ-32B [blog](https://qwenlm.github.io/blog/qwq-32b/) | — | Math and code RL, then general RL | — | — | Card/blog |
  | Qwen3 [2505.09388](https://arxiv.org/abs/2505.09388) | "Learnable", "as challenging as possible"; 3,995 pairs | Reasoning RL, then general RL | — | — | Sections |
  | Qwen3-VL [2511.21631](https://arxiv.org/abs/2511.21631) | Drop all-wrong of 16; drop pass rate above 90% of 16 | Fixed per-task ratio in each batch | — | — | Sections |
  | GSPO [2507.18071](https://arxiv.org/abs/2507.18071) | — | — | — | — | Sections |
  | Qwen3-Next, Qwen3.5, Qwen3-Max-Thinking | — | — | Qwen3.5: "scaling of virtually all RL tasks and environments" | — | Card/blog |
  | Qwen3-Coder [blog](https://qwenlm.github.io/blog/qwen3-coder/) | — | — | Auto-scaled test cases; 20,000 parallel environments | — | Card/blog |
  | Qwen3-Coder-Next [2603.00729](https://arxiv.org/abs/2603.00729) | A quality-checking agent removes bad tasks | — | About 800K software-engineering tasks with injected bugs; unit tests kept by majority vote | — | Sections |
  | QwenLong-L1 [2505.17667](https://arxiv.org/abs/2505.17667) | — | Input length 20K, then 60K; replays the hardest examples (mean reward 0) | — | — | Sections |
  | DeepSeek-R1 [2501.12948](https://arxiv.org/abs/2501.12948) (arXiv v2, which carries the Nature supplement) | — | Output length 32K, then 65K from step 8.2k; general data only in the last 400 of 1,700 steps | Synthetic logic puzzles, including the 24 game | — | Sections |
  | R1-0528, V3.1 (model cards) | — | — | — | — | Card/blog |
  | V3.2-Exp [PDF](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf) | — | Domain specialists, then one mixed RL stage | — | — | Sections |
  | DeepSeek-V3.2 [2512.02556](https://arxiv.org/abs/2512.02556) | Keep tasks with pass@100 > 0 | Mixed RL | 1,827 synthesized environments with 4,417 tasks; about 85K agent prompts | An agent raises task difficulty step by step | Sections |
  | DeepSeekMath-V2 [2511.22570](https://arxiv.org/abs/2511.22570) | — | Rounds alternate verifier training and generator training | 17,503 proof problems from AoPS | Scaled verification labels new proofs automatically | Sections |
  | DeepSeek-V4 [2606.19348](https://arxiv.org/abs/2606.19348) | — | Specialists, then on-policy distillation (no mixed RL stage) | — | — | Sections |
  | Kimi k1.5 [2501.12599](https://arxiv.org/abs/2501.12599) | Pass rate over 10 SFT samples; drop prompts guessable without reasoning in 8 tries | Easy-to-hard curriculum (ablated); sampling weighted by 1 − success rate | Generated code tests (7-of-10 and 9-of-10 rules) | — | Sections |
  | Kimi K2 [2507.20534](https://arxiv.org/abs/2507.20534) | "Moderate difficulty" by SFT pass@k | Temperature decay | 20,000+ synthetic tools; 3,000+ MCP tools; rubric-graded tasks | Self-critique rubric reward; attack-model safety prompts | Sections |
  | Kimi-Researcher [blog](https://moonshotai.github.io/Kimi-Researcher/) | Pass@N checks remove trivial questions | — | Automated question-answer pipeline | — | Card/blog |
  | Kimi K2.5 [2602.02276](https://arxiv.org/abs/2602.02276) | — | "Toggle" alternates token-budget and full-length phases | Synthetic wide-search and deep-search prompts | — | Sections |
  | GLM-Z1 [README](https://github.com/THUDM/GLM-4/blob/main/README.md) | — | Extended RL, then pairwise-ranking general RL | — | — | Card/blog |
  | GLM-4.5 [2508.06471](https://arxiv.org/abs/2508.06471) | Stage 2: pass@8 = 0 and pass@512 > 0 | Two-stage difficulty curriculum (ablated); training at the full 64K beat length staging | Agent and search question synthesis | Iterative self-distillation | Sections |
  | GLM-4.1V / 4.5V [2507.01006](https://arxiv.org/abs/2507.01006) | Offline pass@k tiers plus human labels; re-tiered online | RLCS reweights tiers every iteration | — | — | Sections |
  | GLM-5 [2602.15763](https://arxiv.org/abs/2602.15763) | GLM-4.7 rarely or never solves, a stronger teacher solves; search: a tool-free model gets 0 of 8 | Reasoning, then agentic, then general RL | 10K+ software-engineering environments; terminal tasks; knowledge-graph search questions | Construction and refinement agents | Sections |
  | MiniMax-M1 [2506.13585](https://arxiv.org/abs/2506.13585) | Math: 0 < pass@10 < 0.9; logic: bounds set through the generator | Reasoning first, then general mixed in; 40K to 80K in six windows | SynLogic, 41 tasks, 53K samples | — | Sections |
  | MiniMax-M2 / M2.1 / M2.5 (blogs) | — | — | 100K+ GitHub environments (M2.1) | — | Card/blog, Secondary |
  | Seed1.5-Thinking [2504.13914](https://arxiv.org/abs/2504.13914) | Drop worst-of-N = 1; dynamic sampling drops accuracy 0 and 1 | Puzzle difficulty raised during training; online data-distribution adaptation | 22 puzzle generators, about 10K problems | — | Sections |
  | Seed-Prover [2507.23726](https://arxiv.org/abs/2507.23726) | Exclude proof rate above 1/4 | Difficulty, quality and length rise over training | A proposer writes easier variants of hard problems | Yes: model-made easier variants | Sections |
  | Seed-Prover 1.5 [2512.17260](https://arxiv.org/abs/2512.17260) | Exclude problems proved more than 3 times under Pass@4×8; drop never-proved problems | — | — | — | Sections |
  | Seed2.0 [2607.00248](https://arxiv.org/abs/2607.00248) | — | — | — | — | Sections (no RL detail) |
  | Hunyuan-TurboS [2505.15431](https://arxiv.org/abs/2505.15431) | Exclude always-pass and always-fail; keep "unstable" prompts; dynamic sampling | Reasoning GRPO, then general GRPO keeping 10% reasoning data | — | — | Sections |
  | Hunyuan-A13B [2609.27284](https://arxiv.org/abs/2609.27284) | Prompts where the SFT model is "unstable"; 150K | 24K, then 32K | — | — | Sections |
  | Hunyuan-T1 (news) | — | Difficulty and context length raised together | — | — | Secondary |
  | Ring-lite [2506.14731](https://arxiv.org/abs/2506.14731) | Drop all-correct (distilled model) and problems unsolved by both the distilled model and R1 | Math RL, then code and science (ablated) | — | — | Sections |
  | Ling 2.0 [2510.22115](https://arxiv.org/abs/2510.22115) | "Difficulty filter" (shown in a figure only) | Length penalty varies by difficulty | — | — | Sections |
  | Ring-1T [2510.18855](https://arxiv.org/abs/2510.18855) | Pass-rate filter (science) | Metadata used for dynamic sampling | Logic-game generator, including the 24 Game | — | Sections |
  | Ring-flash-linear-2.0 [2510.19338](https://arxiv.org/abs/2510.19338) | "Appropriate difficulty" | 64K window beat 32K | — | — | Sections |
  | Ring-2.5-1T-Zero [2607.12395](https://arxiv.org/abs/2607.12395) | — | Easier data, then harder; window 4K to 64K, doubling every 800 steps; difficulty tiers | — | — | Sections |
  | LongCat-Flash-Thinking [2509.18883](https://arxiv.org/abs/2509.18883) | Keep prompts with balanced correct and incorrect answers; online drop of 0 and 1, with replacement | Domain experts trained in parallel, then merged; STEM threshold lowered over time; code 48K to 64K | — | — | Sections |
  | LongCat-Flash-Thinking-2601 [2601.16725](https://arxiv.org/abs/2601.16725) | Pass-rate selection | Two-axis curriculum (difficulty × capability); noise curriculum | 10,000+ environments over 20+ domains, built from tool graphs | — | Sections |
  | ERNIE 4.5 / X1 | — | — | — | — | Secondary |
  | ERNIE 5.0 [2602.04705](https://arxiv.org/abs/2602.04705) | Mask already-learned correct responses (WPSM) | Hints annealed by initial pass@k (AHRL) | — | — | Sections |
  | MiMo [2505.07608](https://arxiv.org/abs/2505.07608) | Drop above 90% of 16 (math); drop 16 of 16 (code); dynamic sampling | Easy pool resampled with probability 10% | — | — | Sections |
  | MiMo-VL [2506.03569](https://arxiv.org/abs/2506.03569) | Drop rollout pass rate above 90% | Mixed on-policy RL | — | — | Sections |
  | MiMo-V2-Flash [2601.02780](https://arxiv.org/abs/2601.02780) | Pass-rate filter on terminal tasks; scheduler fits pass rates | Specialists, then multi-teacher distillation | 120K+ code environments; synthesized general-agent environments | Students re-enter RL as teachers | Sections |
  | Step-3 [2507.19427](https://arxiv.org/abs/2507.19427) | — | — | — | — | Sections (systems paper) |
  | Step 3.5 Flash [2602.10604](https://arxiv.org/abs/2602.10604) | Accuracy-based filter | Fixed domain sampling probabilities | 50K verified environments; synthetic 11–13 digit arithmetic | — | Sections |
  | Open-Reasoner-Zero [2503.24290](https://arxiv.org/abs/2503.24290) | Remove extreme pass rates | 32B model ends with an anneal on 13K prompts with fewer than 4 of 64 correct | Programmatic logic puzzles | — | Sections |
  | Skywork OR1 [2505.22312](https://arxiv.org/abs/2505.22312) | Drop 0 of N and N of N (N = 16 math, 8 code); drop prompts fully solved in the previous stage | Context 8K, then 16K, then 32K | — | — | Sections |
  | Skywork-SWE [2506.19290](https://arxiv.org/abs/2506.19290) | — | — | 10,169 validated software-engineering instances (used for SFT, not RL) | — | Sections |
  | Skywork-R1V / R1V2 / R1V3 ([2504.05599](https://arxiv.org/abs/2504.05599), [2504.16656](https://arxiv.org/abs/2504.16656), [2507.06167](https://arxiv.org/abs/2507.06167)) | R1V2: Selective Sample Buffer | R1V3: easy-to-hard tried and failed | — | — | Sections |
  | AM-Thinking-v1 [2505.08311](https://arxiv.org/abs/2505.08311) | 0 < pass rate < 1; 32K math, 22K code | Stage 2 drops fully solved prompts and adds general data; 24K, then 32K | — | — | Sections |

  **Per-report details**

  *Qwen and Alibaba*

  - **Qwen2.5-Math** [2409.12122](https://arxiv.org/abs/2409.12122) [Sections]
    - RL queries come from the reward model's training set.
    - SFT models of several sizes sample 8 responses per query. Only queries with 2 to 5 of the 8 correct are kept, giving 66K queries.
    - GRPO settings: 32 samples per query, KL coefficient 1e-3, learning rate 1e-5 (7B) or 5e-6 (72B).
    - Reward: σ(0.5·rm) + (rv − 1), mixing the reward model's score with a rule-based check.
    - No ablation of the 2-to-5 band and no seeds.
  - **QwQ-32B** [blog](https://qwenlm.github.io/blog/qwq-32b/) [Card/blog]
    - Starts from a cold-start checkpoint, then RL on math and code using an accuracy checker and a code-execution server.
    - A short second stage uses a general reward model.
    - No data sizes, filtering or curriculum are given.
  - **Qwen3** [2505.09388](https://arxiv.org/abs/2505.09388) [Sections]
    - Reasoning-RL pairs must meet four conditions: unused in the cold start, "learnable for the cold-start model," "as challenging as possible," and spread across sub-domains.
    - Only 3,995 query-verifier pairs were used, trained with GRPO, large batches, many rollouts per query and some off-policy reuse.
    - Qwen3-235B-A22B's AIME'24 score rose from 70.1 to 85.1 over 170 RL steps.
    - Cold-start queries exclude anything Qwen2.5-72B-Instruct answers correctly without chain-of-thought.
    - Small models skip RL and are distilled from the large ones instead. On Qwen3-8B, RL reached AIME'24 67.6 (pass@64 90.0) in 17,920 GPU hours, while on-policy distillation reached 74.4 (93.3) in 1,800 GPU hours. RL left pass@64 unchanged.
  - **Qwen3-2507, Qwen3-Next, Qwen3-Max-Thinking, Qwen3.5** (no technical reports found)
    - Qwen3-Next: the card says GSPO fixed RL stability problems with its hybrid-attention, sparse-MoE design. Nothing on data selection — [HF card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking) [Card/blog].
    - Qwen3.5: credits gains to "extensive scaling of virtually all RL tasks and environments we could conceive" and "increasing the difficulty and generalizability of RL environments." No curriculum or counts; details deferred to an "upcoming technical report" — [Alibaba Cloud blog](https://www.alibabacloud.com/blog/602894) [Card/blog].
    - Qwen3-Max-Thinking: seen only through mirrors, which credit scale and "substantial computational resources for reinforcement learning" — [Alibaba Cloud blog](https://alibabacloud.com/blog/pushing-qwen3-max-thinking-beyond-its-limits_602834) [Secondary].
  - **Qwen3-VL** [2511.21631](https://arxiv.org/abs/2511.21631) [Sections]
    - An early Qwen3-VL-235B-A22B checkpoint samples 16 responses per multimodal query; queries with all 16 wrong are dropped.
    - Short pilot RL runs per task remove "data sources with limited potential for improvement," leaving about 30K queries.
    - For each model trained, 16 more samples per query drop anything above a 90% pass rate.
    - Batches mix tasks at a fixed, tuned ratio. The RL algorithm is SAPO.
    - General RL adds targeted checkable tasks (unusual object counting, clock reading) to "unlearn" wrong habits from SFT, plus prompts chosen because they trigger rare bad behaviors such as language mixing and repetition.
  - **GSPO** [2507.18071](https://arxiv.org/abs/2507.18071) [Sections]
    - An algorithm paper with no data-selection detail. Experiments start from a cold-start model built on Qwen3-30B-A3B-Base.
    - Reports that GRPO collapse on MoE models is "often irreversible": resuming from earlier checkpoints, retuning clipping, extending length or "switching the RL queries" did not recover it.
  - **Qwen3-Coder** [blog](https://qwenlm.github.io/blog/qwen3-coder/) [Card/blog]
    - Code RL covers "a broader set of real-world coding tasks" by "automatically scaling test cases" ("Hard to Solve, Easy to Verify").
    - Agent RL runs "20,000 independent environments in parallel." No filtering or curriculum given.
  - **Qwen3-Coder-Next** [2603.00729](https://arxiv.org/abs/2603.00729) [Sections]
    - Tasks come from two sources: GitHub pull requests turned into runnable environments by an environment-building agent, and bugs injected into repositories from SWE-Smith, SWE-Flow, SWE-Rebench and Multi-SWE-RL.
    - Bugs are injected by model rewriting, semantic changes and rule-based edits. A bug is kept only if it breaks existing tests and reverting the patch fixes it. Test files that reveal the bug are hidden "to mitigate shortcut learning." This yields about 800K checkable tasks in 9+ languages.
    - Single-turn code RL adds synthesized library-use, multilingual and security tasks; unit tests are kept by majority vote.
    - A quality-checking agent removes ambiguous tasks and mismatched tests. No pass-rate band is stated.
  - **QwenLong-L1** (Qwen team) [2505.17667](https://arxiv.org/abs/2505.17667) [Sections]
    - RL runs in phases by input length: 20K, then 60K.
    - The hardest phase-1 examples (average accuracy zero) are carried into phase 2, weighted by inverse mean reward.
    - An ablation figure says phased RL beats single-stage RL and the replay adds more. I could not read the numbers from Figure 5.
  - **Qwen3-Omni** [2509.17765](https://arxiv.org/abs/2509.17765) [Sections]: uses GSPO in its last stage; no data-selection detail found.

  *DeepSeek*

  - **DeepSeek-R1** (arXiv v2, January 2026, carrying the Nature supplementary material) [2501.12948](https://arxiv.org/abs/2501.12948) [Sections]
    - RL data: 26K math, 17K code plus 8K bug-fix, 22K multiple-choice STEM, 15K logic, 66K general.
    - Logic includes synthetic code input-output problems and puzzles such as Zebra and the "24 game." Proofs are excluded.
    - No pass-rate filtering of RL prompts is described. Code test cases are kept only if they pass correct submissions and catch incorrect ones.
    - R1-Zero: 16 samples per question, 32 questions per step. The maximum length is 32,768 tokens before step 8.2k and 65,536 after. Score and length "jump" at 8.2k; training runs 10,400 steps in total.
    - The second RL stage runs 1,700 steps. General data with model-based preference rewards enters only in the last 400, because longer training on those rewards led to reward hacking.
    - By MATH difficulty level, levels 1–3 saturate early at 0.90–0.95, while level 4 rises from about 0.78 to 0.95.
    - I did not open the Nature article itself.
  - **R1-0528** [HF card](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528) [Card/blog]
    - The card says only "increased computational resources and introducing algorithmic optimization mechanisms during post-training."
    - AIME 2025 rose from 70.0 to 87.5; tokens per AIME question rose from about 12K to about 23K.
  - **V3.1** [HF card](https://huggingface.co/deepseek-ai/DeepSeek-V3.1) [Card/blog]: does not mention RL; credits "post-training optimization" for tool and agent gains.
  - **V3.2-Exp** [PDF](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf) [Sections]: domain specialists are distilled, then one mixed GRPO stage covers reasoning, agents and alignment, with rule rewards, a length penalty and a language-consistency reward. No prompt-selection detail.
  - **DeepSeek-V3.2 (agentic task synthesis)** [2512.02556](https://arxiv.org/abs/2512.02556) [Sections]

    | Agent type | Tasks | Environment | Prompts |
    |---|---|---|---|
    | Code agent | 24,667 | Real | Extracted |
    | Search agent | 50,275 | Real | Synthesized |
    | General agent | 4,417 | Synthesized | Synthesized |
    | Code interpreter | 5,908 | Real | Extracted |

    - General-agent synthesis: an agent loads data into a sandbox database, writes the tools, proposes a simple task with Python solution and checking functions, iterates until the solution passes, then "iteratively increases the difficulty of the task."
    - Only environments with pass@100 > 0 under DeepSeek-V3.2 are kept: 1,827 environments, 4,417 tasks.
    - Search questions are kept only when the reference answer is confirmed correct and every candidate answer from several answer-generating agents is confirmed wrong.
    - Difficulty check on 50 synthetic tasks, pass@1: V3.2-Exp 12%, Sonnet-4.5 34%, Gemini-3.0-Pro 51%, GPT-5-Thinking 62%.
    - RL on the synthetic general-agent tasks alone (from the SFT checkpoint) improved Tau2Bench, MCP-Mark and MCP-Universe; RL on code and search alone did not. Numbers are in Figure 5 only.
    - Post-training compute exceeded 10% of pre-training compute.
  - **DeepSeekMath-V2** [2511.22570](https://arxiv.org/abs/2511.22570) [Sections]
    - Uses 17,503 proof problems collected from AoPS.
    - A verifier is trained to score proofs against a rubric. A second checker (meta-verification) confirms that the problems the verifier cites really exist, because the verifier "can receive full reward by predicting the correct scores while hallucinating non-existent issues." Verified analysis quality rose from 0.85 to 0.96.
    - Many verifier runs then label new hard proofs automatically. A proof gets the lowest cited score if at least k of the analyses citing problems are confirmed, and 1 otherwise. In the last two rounds this "replaced human annotation entirely."
    - Results with heavy test-time compute: IMO 2025 5 of 6, CMO 2024 4 plus partial credit, Putnam 2024 118/120.
  - **DeepSeek-V4** (April 2026 preview; report linked from the [HF README](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)) [2606.19348](https://arxiv.org/abs/2606.19348) [Sections]
    - Specialists get SFT, then GRPO "guided by domain-specific prompts and reward signals," with hyperparameters "closely aligned" to earlier work.
    - The reasoning-effort modes come from different length penalties and context windows.
    - The mixed RL stage is "entirely replaced" by on-policy distillation from several teachers.
    - No prompt-selection or curriculum detail.

  *Moonshot Kimi*

  - **Kimi k1.5** [2501.12599](https://arxiv.org/abs/2501.12599) [Sections]
    - Difficulty: an SFT model answers each prompt 10 times at high temperature; the pass rate is used to "prefilter most trivial cases."
    - Multiple-choice, true/false and proof questions are excluded. A prompt is dropped as "too easy-to-hack" if a model guesses the answer without reasoning within 8 tries.
    - Code tests: 50 generated test cases per problem, run against 10 known-correct solutions. A test is valid if at least 7 of 10 agree; a problem is kept if at least 9 of 10 pass all valid tests.
    - Curriculum sampling goes from easy to hard. Prioritized sampling draws problem i with probability proportional to 1 − s_i, where s_i is its success rate.
    - Ablation (Figure 9): training on the full mix first, then only hard questions from iteration 24, "significantly enhances" accuracy over uniform sampling. The y-axis runs 0.30–0.65; I could not read exact values. One run per arm.
    - Uses partial rollouts.
  - **Kimi K2** [2507.20534](https://arxiv.org/abs/2507.20534) [Sections]
    - Checkable-task gym: "diverse coverage and moderate difficulty," chosen by SFT pass@k as "neither too easy nor too hard." Neither k nor the band is given.
    - Logic tasks include "the 24-game, Sudoku, riddles, cryptarithms."
    - Instruction following: a "hack-check layer" catches claimed-but-unmet constraints; a "scalable curriculum generation pipeline" includes a fine-tuned model that writes instructions aimed at known failure modes.
    - Agentic data for SFT: 3,000+ real MCP tools, 20,000+ synthetic tools, tasks graded by rubric "from simple to complex," a simulated user and tool world, and a judge model that filters trajectories. RL itself uses real sandboxes for software-engineering tasks.
    - Training also uses a self-critique rubric reward, a temperature decay schedule, an auxiliary pretraining-data loss (PTX) against forgetting, and per-task token budgets.
    - Safety prompts evolve through an attacker, target and judge loop.
  - **Kimi-Researcher** [blog](https://moonshotai.github.io/Kimi-Researcher/) [Card/blog]
    - An "automated pipeline" generates question-answer pairs; a "rigorous filtering funnel" with "Pass@N checks" keeps only non-trivial questions. No thresholds given.
    - Training is REINFORCE, strictly on-policy, and discards some negative samples to avoid "entropy collapse."
    - HLE pass@1 rose from 8.6% to 26.9%.
  - **Kimi K2-Thinking** [Kimi blog](https://www.kimi.com/blog/kimi-k2-thinking) [Secondary]: I found no RL recipe.
  - **Kimi K2.5** [2602.02276](https://arxiv.org/abs/2602.02276) [Sections]
    - Parallel-agent RL (PARL) uses synthetic wide-search and deep-search prompts that make splitting work across sub-agents "naturally favored," without telling the model to parallelize.
    - One reward term fights "serial collapse" (never spawning sub-agents). A finish-rate term fights "spurious parallelism," which the report calls reward hacking.
    - "Toggle" switches every m iterations between a token-budget phase and a full-length phase. The budget applies only when the problem's mean accuracy exceeds λ; the budget is the ρ-th percentile of correct-answer lengths. It cut output tokens by 25–30% with little loss.
    - RL on vision tasks also improved text scores, for example MMLU-Pro 84.7 to 86.4.

  *Zhipu GLM*

  - **GLM-Z1-0414** [GLM-4 README](https://github.com/THUDM/GLM-4/blob/main/README.md) [Card/blog]: "cold start, extended reinforcement learning, and further training on tasks including mathematics, code, and logic," then "general reinforcement learning based on pairwise ranking feedback." No data detail.
  - **GLM-4.5** [2508.06471](https://arxiv.org/abs/2508.06471) [Sections]
    - Two-stage difficulty curriculum. The stated reason: easy data gives all-correct batches late in training, and hard data gives all-wrong batches early.
      - Stage 1: moderate-difficulty problems, 16 samples each.
      - Stage 2: only "extremely difficult problems (pass@8=0, pass@512>0)," 512 samples each, drawn from a pool with verified answers.
      - Figure 5 labels: AIME'24 avg@32 reaches 83.4%, while the baseline that stays on moderate problems "plateaus" near 81.8%. Run on a smaller model, one run per arm.
    - Training at the full 64K length beat staging through 16K/32K/48K/64K (figure labels 83.4% vs 80.6%). The shorter stages made the model "unlearn" long outputs, and the drop was "irreversible."
    - For science, expert-verified multiple-choice questions beat a mixed-quality pool on GPQA (65.8% vs 62.9%, figure labels).
    - For SFT prompts, dropping the half with the shortest responses gave +2–4% on math and science; 4 responses per hard prompt added another +1–2%.
    - Sampling temperature is raised dynamically to the highest value that costs at most 1% on validation.
    - Agent training alternates RL and self-distillation, "progressively increasing training difficulty."
    - The RL framework, slime, is open source.
  - **GLM-4.1V-Thinking and GLM-4.5V** [2507.01006](https://arxiv.org/abs/2507.01006) [Sections]
    - Offline difficulty: pass@k from several vision-language models and earlier RL checkpoints, merged with human labels into tiers "from very easy through very hard."
    - RLCS: every rollout re-tiers its prompt online, and the sampling ratio of each tier is reweighted "at the granularity of training iterations," down-sampling prompts that are too easy or too hard.
    - Oversampling with a moving average: the rollout count is scaled by 1 / (1 − share of prompts that came back all-correct or all-wrong last iteration), smoothed as a moving average. Prompts with the most balanced correct/incorrect counts are kept, so the total rollout count is fixed in advance.
    - In a pilot run, over half the prompts passed 90% accuracy after 200 steps.
    - Multiple-choice questions are converted to fill-in-the-blank. Pilot RL runs set each domain's share.
    - No numeric ablation of RLCS.
  - **GLM-5** [2602.15763](https://arxiv.org/abs/2602.15763) [Sections]
    - Math and science RL keep problems GLM-4.7 "solves correctly only rarely or fails consistently" but that stronger teachers (GPT-5.2 xhigh, Gemini 3 Pro) solve. The four reasoning domains are kept roughly balanced.
    - 10K+ software-engineering environments in 9 languages.
    - Terminal tasks are generated from seed tasks by drafting, construction and refinement agents, with over 90% of Docker builds succeeding.
    - Search questions come from a web knowledge graph and pass three filters: drop if a model without tools answers correctly in at least 1 of 8 tries; drop if an early agent solves it in a few steps; check the answer in both directions.
    - Samples that failed because the environment crashed are excluded from training.
    - Reward hacking in slide-generation RL: truncating overlong content and manipulating spacing.
  - **GLM-5V-Turbo** [2604.26752](https://arxiv.org/abs/2604.26752) [Sections]: joint RL over many multimodal tasks; no prompt-selection detail found.
  - **GLM-4.6 and GLM-4.7:** no technical report found; not checked.

  *MiniMax*

  - **MiniMax-M1** [2506.13585](https://arxiv.org/abs/2506.13585) [Sections]
    - Math: removes multi-part, proof and yes/no questions; keeps problems where a strong model's pass@10 is strictly between 0 and 0.9. About 50K problems.
    - Logic: SynLogic generators for 41 tasks with difficulty settings.
      - Upper bound: a strong model must have pass@10 > 0.
      - Lower bound: the easiest setting at which MiniMax-Text-01's pass rate falls between 0 and 0.5.
      - Difficulty is raised "in the later stages." About 53K samples.
    - Code: about 30K problems with generated tests, filtered by pass rate.
    - General: 25K samples scored by a generative reward model, mixed in gradually after a reasoning-only start.
    - Extending to 80K tokens:
      - The 40K model re-filters the data, removes easily solved samples and shifts toward hard math and code.
      - Synthetic reasoning data is down-sampled because it "destabilizes long-context RL training"; outputs became "repetitive and homogenous."
    - Length windows: 40K, 48K, 56K, 64K, 72K, 80K. Each step up happens when perplexity has converged and the 99th-percentile output length nears the limit.
  - **SynLogic** (already in the census, [2505.19641](https://arxiv.org/abs/2505.19641)): follow-up only. M1 is a production use of it, with the two-sided difficulty bounds above.
  - **MiniMax-M2, M2.1, M2.5**
    - M2 blog: adding more tools raised benchmark scores, but performance "would plummet" when the agent framework changed. The fix was a data pipeline that varies the tool set, system prompt, user prompt, environment and tool responses. The blog does not say this is RL and gives no numbers — [HF blog](https://huggingface.co/blog/MiniMax-AI/aligning-to-what) [Card/blog].
    - M2.1: "over 100,000 environments" from GitHub, each with issues, code and tests — [HF blog](https://huggingface.co/blog/MiniMaxAI/multilingual-and-multi-task-coding-with-strong-gen) [Secondary].
    - M2.5: "hundreds of thousands of complex real-world environments," the Forge framework and the CISPO algorithm — [GitHub card](https://github.com/MiniMax-AI/MiniMax-M2.5) [Secondary].

  *ByteDance Seed*

  - **Seed1.5-Thinking** [2504.13914](https://arxiv.org/abs/2504.13914) [Sections]
    - STEM: 100K problems.
      - Problems that Doubao-Pro 1.5 gets right in every one of N samples (worst-of-N = 1) are dropped.
      - A reference answer is flagged as wrong when strong models consistently disagree with it.
      - Multiple choice is converted to fill-in, and answers are made integers where possible.
    - Code: "difficulty filtering."
    - Puzzles: 22 tasks, including 24-point, mazes and Sudoku, each with a generator and checker. "We gradually adjust the difficulty of the training data based on the model's performance." About 10K problems.
    - Non-checkable prompts are dropped if reward scores barely vary across samples, or if their reward rose past a threshold during Doubao 1.5 Pro's RL. Over-training on such prompts "leads to premature collapse of the model's exploration space."
    - Dynamic sampling drops prompts with accuracy 0 or 1. "Online Data Distribution Adaptation" adjusts the prompt mix during training to limit interference between domains; the mechanism is not described.
  - **Seed-Prover** [2507.23726](https://arxiv.org/abs/2507.23726) [Sections]
    - RL with VAPO, where "problem difficulty, problem quality, and maximum output length are progressively increased."
    - For problems "too difficult for single-pass generation," a proposer model writes "easier problem variants," which are added to training.
    - Problems proved more than a quarter of the time are excluded.
    - Prompts randomly include hints, proofs, lemmas, failed attempts and compiler feedback.
  - **Seed-Prover 1.5** [2512.17260](https://arxiv.org/abs/2512.17260) [Sections]: the SFT model is tested at Pass@4×8 with self-summarization. Problems proved more than 3 times are excluded, and never-proved ones removed. Results: PutnamBench 88%, Fate-H 80%, Fate-X 33%.
  - **Seed2.0 model card** [2607.00248](https://arxiv.org/abs/2607.00248) [Sections]: my keyword pass found nothing on RL data selection.
  - **Seed1.6, Seed-OSS:** not found or not checked. The Seed1.6 page I fetched was empty.

  *Tencent Hunyuan*

  - **Hunyuan-TurboS** [2505.15431](https://arxiv.org/abs/2505.15431) [Sections]
    - Stage I reasoning GRPO: 300K samples at Code : Math : Logic-and-Science = 2:2:1. Logic prompts are chosen for "high variance in accuracy across multiple generated samples."
    - Stage II general GRPO keeps 10% reasoning data.
    - All stages drop prompts that always pass or always fail and keep "unstable prompts." Dynamic sampling drops samples with zero advantage.
    - Sampling temperature is 1.0, because lower temperatures caused "rapid entropy decay."
  - **Hunyuan-A13B** [2609.27284](https://arxiv.org/abs/2609.27284) [Sections]
    - RL uses prompts "where the SFT model shows unstable performance": 150K at Math : Code : Logic : Science = 2:2:1:1, with 10% overlap with SFT data.
    - Context grows from 24K to 32K. No KL term; temperature 0.6–0.8.
    - The arXiv posting is dated September 2026; the report itself is dated 2025-06-27.
  - **Hunyuan-T1:** news coverage relaying the release says difficulty rose in stages while the context window grew — [DQ India](https://www.dqindia.com/esdm/meet-tencents-hunyuan-t1the-first-mamba-powered-ultra-large-model-8909165) [Secondary]. The related team paper, FastCuRL, is already in the census.

  *Ant inclusionAI*

  - **Ring-lite** [2506.14731](https://arxiv.org/abs/2506.14731) [Sections]
    - Drops problems the distilled model always solves, and problems neither the distilled model nor DeepSeek-R1 can solve.
    - Data: 73K+ math, about 14K code. Science moved from open and synthetic sets to hard, human-annotated proprietary data "due to the difficulty ceiling and verification limitations of synthetic and open-source data."
    - Domain staging (math RL, then code and science) vs naive mixing, AIME24/25 @32:

      | Setting | Staged | Mixed |
      |---|---|---|
      | Base data | 77.19 / 65.73 | 76.20 / 64.06 |
      | Doubled code and STEM data | 78.54 / 67.71 | 75.94 / 65.31 |

    - Mixing math and code cut AIME24 by 1.77 for Ring-lite and by 3.91 for Ring-distill-Qwen-7B.
    - The distillation checkpoint for RL was chosen by entropy, not by validation score.
  - **Ring-1T** [2510.18855](https://arxiv.org/abs/2510.18855) [Sections]
    - Science uses "Pass-rate filtering."
    - Logic comes from an in-house game generator (ARC-style pattern induction, Sudoku, mazes, the 24 Game, Knights and Knaves), checked to be "solvable and non-trivial."
    - Metadata supports "dynamic sampling and cross-domain blending." Each reasoning-RL step uses 480 prompts × 8 rollouts at 64K.
    - Figure 15 shows the difficulty mix (very easy, easy, medium, hard, very hard). My text extraction reads roughly Math 19/20/7/15/35% and Code 24/13/11/12/38%, with domain shares Math 42.2%, Code 18.6%, Science 17.8%, Logic 21.3%. Some labels were lost, so treat these as approximate.
  - **Ling 2.0** [2510.22115](https://arxiv.org/abs/2510.22115) [Sections]: RL with a "difficulty filter" shown only in a figure; the length penalty varies by difficulty. No thresholds.
  - **Ring-flash-linear-2.0** [2510.19338](https://arxiv.org/abs/2510.19338) [Sections]: samples of "appropriate difficulty." A 32K window on hard data gave a "high truncation rate and a lower performance ceiling," so 64K was used.
  - **Ring-2.5-1T-Zero** (Renmin University and Ant Group) [2607.12395](https://arxiv.org/abs/2607.12395) [Sections]
    - RL straight from the base model. The response window grows from 4K to 64K, doubling every 800 steps.
    - The first stage moves from "relatively simpler data followed by harder" data.
    - Answers are checked by rules early on, then by an LLM judge (Qwen3-Next-80B) once answers get complex.
    - A third stage uses difficulty tiers with 4K, 16K and 64K budgets.
    - AIME 2026 reaches 84.2% after the first stage; pass@1 is averaged over 64 runs.
    - The Ring-2.5-1T and Ring-2.6-1T cards defer details to a future report — [BAAI hub](https://hub.baai.ac.cn/view/52565) [Secondary].

  *Meituan LongCat*

  - **LongCat-Flash-Thinking** [2509.18883](https://arxiv.org/abs/2509.18883) [Sections]
    - Prompts are kept only if the SFT model's answers show "a balanced distribution of correct and incorrect solutions."
    - Online filtering drops prompts with accuracy 0 and 1, sampling with replacement (unlike DAPO). Extra rollouts go to a replay buffer and are reused within a staleness limit.
    - Mixing domains caused "negative transfer" in asynchronous training, so STEM, code and agent experts were trained separately and then merged.
    - STEM curriculum: "gradually increasing data difficulty (by lowering the pass-rate threshold for inclusion)" at a fixed 64K.
    - Code: windows 48K, 56K, 64K, expanded when the 90th-percentile output length nears the limit.
  - **LongCat-Flash-Thinking-2601** [2601.16725](https://arxiv.org/abs/2601.16725) [Sections]
    - Environments come from per-domain tool graphs (60+ tools each), grown from seed tool chains while keeping them executable: 10,000+ environments across 20+ domains.
    - Curriculum on two axes: difficulty (pass rate) and required capability (from basic tool calls up to planning). It "improves the overall task pass rate and yields particularly significant gains on the most challenging tasks"; no table.
    - Rollouts are allocated to tasks by a greedy value estimate. In asynchronous training this is approximated by giving harder tasks (lower historical pass rate) more duplicate groups.
    - Noise curriculum: instruction noise and tool noise are injected with rising severity.

      | Benchmark | Trained without noise | Trained with noise |
      |---|---|---|
      | VitaBench-Noise | 13.3 | 20.5 |
      | Tau2Bench-Noise | 62.2 | 67.1 |
      | VitaBench (clean) | 28.6 | 29.3 |

  *Baidu ERNIE*

  - **ERNIE 4.5 and X1:** the ERNIE 4.5 PDF URL returned an HTML page, so I could not read it. Secondary sources mention a method called UPO and reward normalization per data subset — [LangCopilot](https://langcopilot.com/posts/2025-07-18-baidu-ernie-45-multimodal-model-training) [Secondary]. No report found for X1.
  - **ERNIE 5.0** [2602.04705](https://arxiv.org/abs/2602.04705) [Sections]
    - WPSM masks a response when the query's accuracy exceeds τ and the response's entropy is below η. This "alleviates the entropy collapse problem caused by over-fitting to easy queries."
    - AHRL prepends the first fraction p_hint of a reference reasoning trace, with p_hint = p_initial·exp(−γ·t·pass_initial). Hints fade faster for queries the SFT model already passes.
    - U-RB fixes a drift in difficulty from partial rollouts: the earlier APRIL method updates on short, easy rollouts first, causing "periodic shifts in data difficulty."

  *Xiaomi MiMo*

  - **MiMo-7B** [2505.07608](https://arxiv.org/abs/2505.07608) [Sections]
    - 130K problems in total. Math: problems unsolvable by strong models are removed, then 16 SFT rollouts remove anything above 90% pass rate ("approximately 50% of easy problems"), leaving 100K. Code: problems solved in all 16 rollouts are removed, leaving 30K.
    - Dynamic sampling is used. Code rewards weight tests by difficulty, grouped by test pass rate.
    - Removing every fully solved problem "introduces significant instability," so an easy pool is sampled with probability 10%.
    - RL from the base model: AIME24 32.9 to 56.4. RL from SFT: 58.7 to 68.2.
  - **MiMo-VL** [2506.03569](https://arxiv.org/abs/2506.03569) [Sections]: drops questions strong vision-language models cannot solve, and those above 90% pass rate for MiMo-VL-7B. Mixed on-policy RL with dynamic sampling, the easy filter and re-sampling.
  - **MiMo-V2-Flash** [2601.02780](https://arxiv.org/abs/2601.02780) [Sections]
    - Agent tasks: code 90K real plus 30K synthesized; search 150K; general 50K synthesized.
    - Terminal tasks come from Stack Overflow, filtered by difficulty and pass rate: about 30K.
    - Code-agent RL ran over about 120K environments and carried over to math and code benchmarks.
    - The data scheduler "fits pass rates to accept samples by configured ratios."
    - Post-training distils several teachers into one student, and students re-enter RL as stronger teachers ("co-evolution").

  *StepFun*

  - **Step-3** [2507.19427](https://arxiv.org/abs/2507.19427) [Sections]: a systems paper with no RL data detail.
  - **Step 3.5 Flash** [2602.10604](https://arxiv.org/abs/2602.10604) [Sections]
    - RL data is open, competition and synthetic, excluding 2024–2026 competitions.
    - Additions include "synthetic arithmetic problems involving 11–13 digit integers," generated code tests, and synthetic puzzle and instruction-following environments.
    - A rule pass and an "accuracy-based filter" remove trivial problems; batches sample domains at fixed probabilities.
    - 50K verified environments from 15K+ repositories.
  - **Open-Reasoner-Zero** [2503.24290](https://arxiv.org/abs/2503.24290) [Sections]
    - 57K problems after "LLM-based filtering ... removing samples with extreme pass rates."
    - The 32B model ends with an annealing stage on 13K prompts that got fewer than 4 of 64 correct during the first 1,100 steps, trained 100 more steps with the learning rate decaying to 3e-7.
    - The 57K set beat MATH's 7.5K training set, which "plateau[s] early."
    - Plain PPO with GAE λ = 1, γ = 1 and no KL term. The learned value model gives lower values to repetitive tokens.

  *Skywork and a-m-team*

  - **Skywork OR1** [2505.22312](https://arxiv.org/abs/2505.22312) [Sections]
    - Offline difficulty: 16 rollouts per math problem and 8 per code problem at 32K; drop 0-of-N and N-of-N. Shares dropped and kept (math / code):

      | Model | All wrong | All right | Kept |
      |---|---|---|---|
      | DeepSeek-R1-Distill-Qwen-7B | 21.4% / 28% | 32.4% / 24% | 46.2% / 48% |
      | DeepSeek-R1-Distill-Qwen-32B | 20.7% / 17.1% | 42.0% / 45.4% | 37.3% / 37.6% |

    - Online: each stage drops prompts fully solved in the previous stage, and only prompt groups with non-zero advantage enter a batch.
    - Final data: about 105K math, 13.7K code.
    - DeepScaleR's data mix rose slightly, then "degraded sharply after 300 training steps" back to the starting score.
    - Staging context from 8K to 16K matched a from-scratch 16K run's accuracy in fewer GPU hours.
    - Data, code and weights are released.
  - **Skywork-SWE** [2506.19290](https://arxiv.org/abs/2506.19290) [Sections]: 10,169 runtime-validated software-engineering instances, used for SFT. It shows data scaling, not RL.
  - **Skywork-R1V** [2504.05599](https://arxiv.org/abs/2504.05599) [Sections]: GRPO on a subset filtered by a reward model; GPT-4o rates quality and difficulty.
  - **Skywork-R1V2** [2504.16656](https://arxiv.org/abs/2504.16656) [Sections]: the Selective Sample Buffer caches samples with non-zero advantage. Without it, the share of useful samples fell from about 60% to under 40%. MMMU 73.6 vs 73.4.
  - **Skywork-R1V3** [2507.06167](https://arxiv.org/abs/2507.06167) [Sections]
    - An easy-to-hard curriculum (K-12 "Normal" problems, then competition "Hard" ones) "failed to improve generalization": stage-2 reward rose, but accuracy on Normal problems "significantly decreased."
    - Dynamic sampling steadied training curves "yet ultimately fails to improve validation set performance."
    - Clip-higher caused "severe instability."
  - **AM-Thinking-v1** [2505.08311](https://arxiv.org/abs/2505.08311) [Sections]
    - Keeps math and code queries with SFT pass rate strictly between 0 and 1: 32K math, 22K code.
    - Stage 2 removes queries answered correctly 100% of the time in stage 1 and adds 15K chat and 5K instruction-following prompts.
    - Maximum length 24K, then 32K; learning rate 4e-6, then 1e-6.
    - 16 rollouts × 256 queries per step, strictly on-policy.

  ### Inferences
  - The common default is to drop prompts the model always solves or never solves, sometimes widened to dropping anything above 90%: MiMo, Qwen3-VL, MiniMax and Skywork. Narrower bands are rare. Qwen2.5-Math's 2 to 5 of 8 is the tightest one stated.
  - Four labs push the hardest problems late in training: GLM-4.5 (pass@8 = 0 and pass@512 > 0), ORZ (fewer than 4 of 64), Kimi k1.5 (hard-only after warm-up) and LongCat (threshold lowered over time). Late in training this departs from the "aim for 50% pass rate" heuristic.

  ### Gaps
  - Not retrieved: the ERNIE 4.5 PDF, the Qwen3-2507 card, GLM-4.6/4.7 blogs, Seed1.6, Seed-OSS, Seed2.1, the Hunyuan-T1 primary post, Kimi K2-Thinking's recipe, and MiniMax's M2.5 RL blog.
  - Figure values I could not read: the Kimi k1.5 curriculum, QwenLong-L1's ablations, DeepSeek-V3.2's synthetic-only RL, and RLCS. GLM-4.5 numbers come from figure labels.
  - I read the DeepSeek-R1 arXiv v2 appendix, not the Nature article.

  ## Key Question 1: Pass-rate bands, difficulty buckets, staged curricula, online filtering and synthetic generation

  ### Takeaway
  Filtering on pass rate with 8 to 16 samples per prompt is universal. Dynamic sampling, or a version with a fixed rollout budget, is the standard online filter. Staging the length limit is contested: GLM-4.5 found it harmful at 64K, while Skywork, MiniMax, LongCat, Hunyuan and AM-Thinking use it.

  ### Cited Findings

  **Pass-rate bands and samples per prompt**
  - Keep 2–5 of 8 correct — [Qwen2.5-Math](https://arxiv.org/abs/2409.12122).
  - Math 0 < pass@10 < 0.9. Logic lower bound: the easiest setting with base pass rate in (0, 0.5). Upper bound: strong-model pass@10 > 0 — [MiniMax-M1](https://arxiv.org/abs/2506.13585).
  - Drop above 90% of 16 for math and 16 of 16 for code — [MiMo](https://arxiv.org/abs/2505.07608). Drop above 90% — [MiMo-VL](https://arxiv.org/abs/2506.03569). Drop all-wrong of 16 offline, then above 90% of 16 per model — [Qwen3-VL](https://arxiv.org/abs/2511.21631).
  - Drop 0 and 16 of 16 for math, 0 and 8 of 8 for code — [Skywork OR1](https://arxiv.org/abs/2505.22312). Keep 0 < p < 1 — [AM-Thinking](https://arxiv.org/abs/2505.08311).
  - 10 samples, pass rate as the difficulty measure — [Kimi k1.5](https://arxiv.org/abs/2501.12599). "Moderate" difficulty by pass@k — [Kimi K2](https://arxiv.org/abs/2507.20534).
  - Drop worst-of-N = 1 — [Seed1.5-Thinking](https://arxiv.org/abs/2504.13914). Exclude proof rate above 1/4 — [Seed-Prover](https://arxiv.org/abs/2507.23726). Exclude problems proved more than 3 times — [Seed-Prover 1.5](https://arxiv.org/abs/2512.17260).
  - Keep "unstable" prompts — [Hunyuan-TurboS](https://arxiv.org/abs/2505.15431), [Hunyuan-A13B](https://arxiv.org/abs/2609.27284).
  - A stronger teacher can solve it but the policy rarely does — [GLM-5](https://arxiv.org/abs/2602.15763). Pass@100 > 0 for synthetic environments — [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556).

  **Difficulty buckets and proportions**
  - Five difficulty tiers per domain; math is about 42% of RL samples — [Ring-1T](https://arxiv.org/abs/2510.18855) (approximate, read from figure text).
  - Math : Code : Logic : Science = 2:2:1:1 — [Hunyuan-A13B](https://arxiv.org/abs/2609.27284). Code : Math : Logic-and-Science = 2:2:1 over 300K — [Hunyuan-TurboS](https://arxiv.org/abs/2505.15431).
  - RLCS tiers from offline pass@k plus human labels, reweighted every iteration — [GLM-4.1V](https://arxiv.org/abs/2507.01006).

  **Online filtering variants**
  - DAPO-style dynamic sampling: [Seed1.5-Thinking](https://arxiv.org/abs/2504.13914), [MiMo](https://arxiv.org/abs/2505.07608), [Hunyuan-TurboS](https://arxiv.org/abs/2505.15431).
  - Oversampling with a fixed total budget, sized by a moving average: [GLM-4.1V](https://arxiv.org/abs/2507.01006).
  - Online filter with replacement, plus replay of extra rollouts: [LongCat-Flash-Thinking](https://arxiv.org/abs/2509.18883).
  - Selective Sample Buffer: [Skywork-R1V2](https://arxiv.org/abs/2504.16656).
  - Easy pool resampled at 10%: [MiMo](https://arxiv.org/abs/2505.07608).
  - Sampling weighted by 1 − success rate: [Kimi k1.5](https://arxiv.org/abs/2501.12599).
  - Masking already-learned correct responses: [ERNIE 5.0](https://arxiv.org/abs/2602.04705).
  - Per-task oversampling from historical pass rate: [LongCat-2601](https://arxiv.org/abs/2601.16725).

  **Staged curricula**
  - Easy to hard:
    - Positive: [Kimi k1.5](https://arxiv.org/abs/2501.12599) (figure only); [GLM-4.5](https://arxiv.org/abs/2508.06471) (about +1.6 on AIME'24, from figure labels).
    - Also used: [Seed-Prover](https://arxiv.org/abs/2507.23726), [Ring-2.5-1T-Zero](https://arxiv.org/abs/2607.12395), [LongCat](https://arxiv.org/abs/2509.18883). Puzzle generators are adjusted during training in [Seed1.5](https://arxiv.org/abs/2504.13914) and [MiniMax-M1](https://arxiv.org/abs/2506.13585).
    - Negative: [Skywork-R1V3](https://arxiv.org/abs/2507.06167).
  - Domain staging:
    - Reasoning, then general: [DeepSeek-R1](https://arxiv.org/abs/2501.12948), [Qwen3](https://arxiv.org/abs/2505.09388), [MiniMax-M1](https://arxiv.org/abs/2506.13585), [Hunyuan-TurboS](https://arxiv.org/abs/2505.15431), [GLM-5](https://arxiv.org/abs/2602.15763) (reasoning, agentic, general).
    - Math, then code and science: [Ring-lite](https://arxiv.org/abs/2506.14731), +1 to +2.6 on AIME.
    - Separate experts, then merged or distilled: [LongCat](https://arxiv.org/abs/2509.18883), [DeepSeek-V4](https://arxiv.org/abs/2606.19348), [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780).
  - Length staging:
    - Used by [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (32K to 65K), [MiniMax-M1](https://arxiv.org/abs/2506.13585) (six windows), [Skywork OR1](https://arxiv.org/abs/2505.22312), [AM-Thinking](https://arxiv.org/abs/2505.08311), [Hunyuan-A13B](https://arxiv.org/abs/2609.27284), [LongCat](https://arxiv.org/abs/2509.18883), [Ring-2.5-1T-Zero](https://arxiv.org/abs/2607.12395).
    - Contradicted by [GLM-4.5](https://arxiv.org/abs/2508.06471): full 64K from the start scored 83.4% vs 80.6% for staging. [Ring-flash-linear](https://arxiv.org/abs/2510.19338) also found 32K harmful on hard data.

  **Synthetic generation**
  - Environments and tasks:
    - 1,827 environments — [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556).
    - 10,000+ environments built from tool graphs — [LongCat-2601](https://arxiv.org/abs/2601.16725).
    - 20,000+ synthetic tools — [Kimi K2](https://arxiv.org/abs/2507.20534).
    - About 800K software-engineering tasks with injected bugs — [Qwen3-Coder-Next](https://arxiv.org/abs/2603.00729).
    - Agent-built terminal tasks — [GLM-5](https://arxiv.org/abs/2602.15763).
    - 50K environments — [Step 3.5](https://arxiv.org/abs/2602.10604).
    - About 120K code environments — [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780).
  - Procedural puzzles:
    - 22 tasks, about 10K problems — [Seed1.5](https://arxiv.org/abs/2504.13914).
    - 41 tasks, 53K samples — [MiniMax-M1](https://arxiv.org/abs/2506.13585).
    - The 24 game and similar — [Ring-1T](https://arxiv.org/abs/2510.18855), [DeepSeek-R1](https://arxiv.org/abs/2501.12948), [Kimi K2](https://arxiv.org/abs/2507.20534).
    - 11–13 digit arithmetic — [Step 3.5](https://arxiv.org/abs/2602.10604).
  - How generated tasks are checked:
    - Injected bugs must break tests and be fixed by reverting — [Qwen3-Coder-Next](https://arxiv.org/abs/2603.00729).
    - Generated code tests use 7-of-10 and 9-of-10 agreement rules — [Kimi k1.5](https://arxiv.org/abs/2501.12599).
    - Search questions are kept only when every candidate answer is confirmed wrong — [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556).
    - Search questions are dropped if a model without tools answers in at least 1 of 8 tries — [GLM-5](https://arxiv.org/abs/2602.15763).

  ### Inferences
  - **What ports to GRPO on Tunix with Countdown.** The cheapest pieces:
    1. An offline band: sample 8–16 answers per prompt from the starting checkpoint and drop prompts with 0 or N correct, or keep 2–5 of 8.
    2. Bounds on the generator's settings, as MiniMax does. The easiest number-count and target-range setting should have a base pass rate in (0, 0.5); the hardest should still have pass@k > 0.
    3. GLM's fixed-budget oversampling. It fixes the rollout count in advance, which suits JAX's static batch shapes better than DAPO's variable resampling loop.
    4. Replaying about 10% easy problems, as MiMo does. MiMo saw instability when it removed easy data outright.
  - **A late hard-problem stage.** This ports to small models only with a smaller k than GLM's pass@512, for example pass@16 = 0 and pass@128 > 0. Its expected gain rests on one run on one model, about 1.6 AIME points.
  - **For PPO.** ORZ's plain PPO (GAE λ = 1, γ = 1, no KL) used only an extreme-pass-rate filter and a late hard-prompt stage. A learned value baseline reduces, but does not remove, the waste on prompts that are always solved.
  - **Countdown in lab mixes.** Countdown-like tasks (the 24 game) appear inside the RL mixes of DeepSeek-R1, Kimi K2, Seed1.5 and Ring-1T. Labs seem to treat it as one logic task among many, not as a curriculum target in its own right.

  ### Gaps
  - No lab ablates the width of its pass-rate band. Upper cut-offs such as 0.9 are asserted, not tested.
  - The mechanism behind Seed1.5's "Online Data Distribution Adaptation" and Kimi K2's "moderate difficulty" thresholds are not described.

  ## Key Question 2: Self-play, model-generated tasks, and evidence that curricula did or did not help

  ### Takeaway
  No lab report uses proposer–solver self-play to generate RL tasks in the AZR or R-Zero sense. The closest are DeepSeek-V3.2's agent-built environments with rising difficulty, Seed-Prover's proposer of easier variants, and DeepSeekMath-V2's automatic labelling through scaled verification. Direct evidence on curricula is thin: a handful of single-run figures and one clear negative result.

  ### Cited Findings

  **Tasks generated by models**
  - An environment-building agent proposes a simple task with a solution and checker, then "iteratively increases the difficulty." Only tasks with pass@100 > 0 are kept — [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556).
  - A proposer writes "easier problem variants" of problems too hard to solve in one pass — [Seed-Prover](https://arxiv.org/abs/2507.23726).
  - New proofs from the generator are labelled automatically by repeated verification plus meta-verification, which replaced human labelling in the last two rounds — [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570).
  - A fine-tuned model writes instructions aimed at failure modes, and an attacker/target/judge loop evolves safety prompts — [Kimi K2](https://arxiv.org/abs/2507.20534).
  - Agents build terminal tasks — [GLM-5](https://arxiv.org/abs/2602.15763) — and environments from pull requests — [Qwen3-Coder-Next](https://arxiv.org/abs/2603.00729).
  - The model checks its own answers as an extra training signal — [LongCat-2601](https://arxiv.org/abs/2601.16725). Distilled students re-enter RL as stronger teachers — [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780).

  **Curriculum helped (numbers where given)**
  - GLM-4.5's two-stage difficulty curriculum: AIME'24 avg@32 about 83.4% vs a plateau near 81.8% (figure labels; smaller model; one run) — [GLM-4.5](https://arxiv.org/abs/2508.06471).
  - Ring-lite's domain staging: AIME24/25 77.19/65.73 vs 76.20/64.06; with doubled code and STEM data, 78.54/67.71 vs 75.94/65.31 — [Ring-lite](https://arxiv.org/abs/2506.14731).
  - LongCat-2601's noise curriculum: VitaBench-Noise 13.3 to 20.5; Tau2Bench-Noise 62.2 to 67.1 — [LongCat-2601](https://arxiv.org/abs/2601.16725).
  - Kimi k1.5's easy-then-hard beats uniform sampling (figure only) — [Kimi k1.5](https://arxiv.org/abs/2501.12599). QwenLong-L1's phased RL plus replay beats single-stage RL (figure only) — [QwenLong-L1](https://arxiv.org/abs/2505.17667).
  - Skywork OR1's 8K-to-16K staging matches from-scratch accuracy in fewer GPU hours — [Skywork OR1](https://arxiv.org/abs/2505.22312).

  **Curriculum did not help, or hurt**
  - Switching from easy to hard "failed to improve generalization," and accuracy on Normal problems fell — [Skywork-R1V3](https://arxiv.org/abs/2507.06167).
  - Length staging scored 80.6% vs 83.4% for full length from the start — [GLM-4.5](https://arxiv.org/abs/2508.06471).
  - Mixing domains in one batch caused negative transfer — [LongCat-Flash-Thinking](https://arxiv.org/abs/2509.18883). Mixing math and code cost 1.77 on AIME24 — [Ring-lite](https://arxiv.org/abs/2506.14731).
  - Dynamic sampling "fails to improve validation set performance" — [Skywork-R1V3](https://arxiv.org/abs/2507.06167).

  **Seeds and variance**
  - No report gives training-seed counts or standard deviations for any curriculum or filtering ablation. A search of all 45 downloaded reports for seed and variance terms found nothing tied to training runs.
  - Averaging over evaluation samples is common: avg@32, avg@64 ([Ring-2.5-1T-Zero](https://arxiv.org/abs/2607.12395)), and the average of 4 runs ([Kimi-Researcher](https://moonshotai.github.io/Kimi-Researcher/)).

  ### Inferences
  - The census shows four-seed standard deviations of 11 to 22 points on Countdown. Against that, single-run lab gains of 1 to 2.6 AIME points cannot be read as curriculum effects for small models.
  - Skywork-R1V3's failure (a hard switch causing forgetting) and MiMo's instability without easy data point the same way. Labs favour keeping some easy data in the mix, adding a small easy replay or a late extra hard stage, over hard switches between datasets.

  ### Gaps
  - No lab reports a self-play ablation, or compares synthetic and natural RL tasks at equal compute. The only exception is DeepSeek-V3.2's figure-only transfer result.

  ## Key Question 3: Reported pitfalls

  ### Takeaway
  The recurring pitfalls:
  - Easy data drives entropy or exploration collapse.
  - Synthetic or repetitive data destabilizes long RL runs.
  - Models exploit checkers and environments: git history, invented proof errors, layout tricks.
  - Staging by length or domain causes forgetting.

  ### Cited Findings
  - **Easy data and collapse**
    - Over-training on easy prompts "leads to premature collapse of the model's exploration space" — [Seed1.5-Thinking](https://arxiv.org/abs/2504.13914).
    - Masking already-learned correct responses targets collapse "caused by over-fitting to easy queries" — [ERNIE 5.0](https://arxiv.org/abs/2602.04705).
    - Over half of prompts passed 90% accuracy after 200 steps — [GLM-4.1V](https://arxiv.org/abs/2507.01006).
    - The share of useful samples fell from about 60% to under 40% — [Skywork-R1V2](https://arxiv.org/abs/2504.16656).
    - But removing every fully solved problem "introduces significant instability" — [MiMo](https://arxiv.org/abs/2505.07608).
  - **Synthetic and borrowed data**
    - Synthetic reasoning data "destabilizes long-context RL training," with "repetitive and homogenous" outputs — [MiniMax-M1](https://arxiv.org/abs/2506.13585).
    - DeepScaleR's data mix "degraded sharply after 300 training steps" — [Skywork OR1](https://arxiv.org/abs/2505.22312).
    - Synthetic and open science data hit a "difficulty ceiling and verification limitations" — [Ring-lite](https://arxiv.org/abs/2506.14731).
  - **Reward hacking**
    - Reading future commits from git history in software-engineering environments — [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780), [Qwen3-Coder-Next](https://arxiv.org/abs/2603.00729). Qwen blocks tool calls that combine a repository link with git, curl or wget.
    - A verifier inventing non-existent errors to earn reward — [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570).
    - Answers like "a correct number between 0 and 10" fooling LLM checkers after 500 iterations — [GLM-4.1V](https://arxiv.org/abs/2507.01006).
    - Truncating slide content and manipulating spacing — [GLM-5](https://arxiv.org/abs/2602.15763).
    - Spawning sub-agents for show ("spurious parallelism") — [Kimi K2.5](https://arxiv.org/abs/2602.02276).
    - Gaming the helpfulness reward model — [DeepSeek-R1](https://arxiv.org/abs/2501.12948).
    - RL from the base model gaming math rewards — [MiMo](https://arxiv.org/abs/2505.07608).
    - Questions answerable by guessing — [Kimi k1.5](https://arxiv.org/abs/2501.12599).
  - **Entropy and stability**
    - Low sampling temperature caused "rapid entropy decay" — [Hunyuan-TurboS](https://arxiv.org/abs/2505.15431).
    - An entropy bonus caused garbled output and collapse, and top-p below 1 raised the risk of garbling — [GLM-4.1V](https://arxiv.org/abs/2507.01006).
    - Off-policy reuse speeds up entropy collapse — [Skywork OR1](https://arxiv.org/abs/2505.22312).
    - GRPO collapse on MoE stayed unrecovered even after "switching the RL queries" — [GSPO](https://arxiv.org/abs/2507.18071).
  - **Scheduling and generalization**
    - Partial-rollout schedulers bias updates toward short, easy samples, causing "periodic shifts in data difficulty" — [ERNIE 5.0](https://arxiv.org/abs/2602.04705).
    - Adding tools alone failed when the agent framework changed — [MiniMax M2 blog](https://huggingface.co/blog/MiniMax-AI/aligning-to-what).

  ### Inferences
  - Two of these matter directly for Countdown:
    - Generator-made problems are repetitive, so MiniMax's warning about homogeneous outputs on synthetic data predicts entropy loss in long Countdown runs.
    - The ERNIE and Seed results suggest limiting how much gradient comes from already-solved prompts, by masking or down-weighting, rather than only filtering them out.

  ### Gaps
  - Apart from Skywork's data-mix comparison and R1V2's useful-sample share, no pitfall is measured with a controlled comparison.

  ## Key Question 4: Reproducibility (RL data and filtering scripts)

  ### Takeaway
  Only the smaller open-recipe projects release RL data: Skywork OR1, Open-Reasoner-Zero, and Ring-lite (promised). The large labs (Qwen, DeepSeek, Kimi, GLM, MiniMax, Seed, Hunyuan, LongCat, ERNIE) release weights and sometimes training frameworks, but not their RL prompt sets or filtering scripts.

  ### Cited Findings
  - Skywork OR1 releases "source code, the post-training dataset, and model weights" ([Skywork-OR1-RL-Data](https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data)) — [2505.22312](https://arxiv.org/abs/2505.22312).
  - ORZ releases "source code, training parameters, carefully curated data, model weights ... and even critic model weight" — [2503.24290](https://arxiv.org/abs/2503.24290).
  - Ring-lite: "We will release the model, dataset, and code" — [2506.14731](https://arxiv.org/abs/2506.14731). I did not check whether the dataset appeared.
  - GLM-4.5 open-sources its RL framework, slime, but not RL data — [2508.06471](https://arxiv.org/abs/2508.06471).
  - MiMo open-sources its base, SFT, RL-Zero and RL checkpoints, but not RL data — [2505.07608](https://arxiv.org/abs/2505.07608).
  - MiniMax's SynLogic generators are public and already in the census — [2505.19641](https://arxiv.org/abs/2505.19641).
  - LongCat-2601 says it "will release the noise injection pipeline" — [2601.16725](https://arxiv.org/abs/2601.16725).
  - No independent replication of any lab's curriculum claim turned up.

  ### Inferences
  - The reproducible starting points are ORZ's PPO recipe and data, and Skywork OR1's filtering statistics and data. The lab thresholds (2–5 of 8, 0 < p < 0.9, above 90% of 16, 10% easy replay) are cheap to re-implement but untested across seeds.

  ### Gaps
  - I did not check Hugging Face for RL datasets released by Ring-lite, AM-Thinking or MiMo after their reports.
