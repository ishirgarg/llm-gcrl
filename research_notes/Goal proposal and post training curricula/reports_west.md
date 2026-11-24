
  **Key findings:**
  - **Filtering:** almost every detailed report filters prompts by pass rate under the starting policy, using 5 to 16 samples. Most drop all-solved prompts and usually anything above roughly 50 to 75%.
  - **All-fail prompts:** reports disagree on keeping them. Magistral, INTELLECT-2 and Light-R1 drop them; Polaris, Falcon-H1R and Nemotron 3 keep them.
  - **Self-play:** no lab report trains a problem proposer or uses solver self-play. The closest are Nemotron 3 Super's mining of jailbreak prompts against an early checkpoint, and ZAYA1's closed-loop difficulty controller over 400 RLVE generators.
  - **Ablations:** the few with numbers show small gains. AceReason's Hard set beat the full set by 2.6 on AIME24. Falcon-H1R and Magistral give domain-ordering tables, and BroRL gives a rollout-scaling table.
  - **Context-length staging:** evidence conflicts. AceReason and DeepScaleR report it helps; K2-Think and Polaris report it hurts when starting below the model's existing length.
  - **Seeds:** no report gives variance over RL training seeds.
  - **Stale filters:** six reports describe re-profiling or re-filtering as the policy improves.
  - **Reference resets:** no ablation isolates ProRL's resets, and I found no third-party one.

  ---

  # How Western and other non-Chinese open-weight reports and open reasoning recipes select, filter, order and generate RL prompts (through 7 November 2026)

  ## Report census: what each report does, with read depth

  ### Takeaway
  Nearly every report that gives details filters prompts by pass rate under the starting policy, using 5 to 16 samples. Several also schedule difficulty or context length in stages. None of the lab reports trains a proposer or uses solver self-play for RL. "Generation" here means procedural generators (Reasoning Gym, SynLogic, RLVE), LLM-rewritten problems or tests, or adversarial prompt mining. Eleven of the requested reports give no curriculum detail at all.

  ### Cited Findings
  **Read-depth tags**
  - **[Sections]**: I downloaded the arXiv PDF and read its RL, data, and ablation sections in full. I did not read the pretraining sections.
  - **[Blog]**: I fetched the primary blog or model page and extracted the details from it.
  - **[Secondary]**: I saw only search-engine summaries of the primary page. This applies to DeepScaleR, DeepCoder and DeepSWE, whose Notion pages returned no text when fetched.

  **Census-overlap check.** The earlier census has only Light-R1 among these reports, at abstract depth. RLVE and Reasoning Gym appear there as methods. All the other rows below are new.

  **Compact table.** "PR" means pass rate under the policy named. "k/n" means k successes out of n samples.

  | Report | Filtering (signal, samples, band) | Curriculum / ordering | Generation | Self-play | Read |
  |---|---|---|---|---|---|
  | Tülu 3 RLVR, [2411.15124](https://arxiv.org/abs/2411.15124) | None by difficulty. 405B dropped GSM8K (saturated) and IFEval and kept MATH only | None. Prompts reshuffled between about 13 epochs | Persona-driven IF constraint prompts | No | Sections |
  | OLMo 2, [2501.00656](https://arxiv.org/abs/2501.00656) | None by difficulty | 13B: mixed RLVR, then GSM8K-only, then MATH-only passes | No | No | Sections |
  | OLMo 3 / 3.1 Think, OlmoRL, [2512.13961](https://arxiv.org/abs/2512.13961) | Offline: drop PR > 62.5% (more than 5/8) from the starting checkpoint. Online: zero-std filter plus active sampling. Chat: drop F1 < 0.1 or > 0.8 over 8 samples. RL-Zero: drop 8/8 | Roughly equal domain mix. Hard OMEGA subtasks downsampled 50%. 3.1 extends RL from 750 to 2300 steps | Code: rewrite, solve, synthesize tests, keep solutions passing > 80% | No | Sections |
  | AceReason-Nemotron 1.0, [2505.16400](https://arxiv.org/abs/2505.16400) | Math: R1 majority-correct over 8, drop answers under 2K tokens. Later stages drop PR > 6/16. Code: drop R1 0/8; epoch-wise drop of easy problems | Math 8K→16K→24K, then code 24K→32K, then math 32K. Harder prompts in late stages | No | No | Sections |
  | AceReason-Nemotron 1.1, [2506.13284](https://arxiv.org/abs/2506.13284) | Stages 3 and 4 keep about 2,500 hard problems and drop all-correct ones. Code drops all-pass after each epoch | Same 6-stage math/code length cascade. Stage 1 uses easy prompts | No | No | Sections |
  | Llama-Nemotron (LN-Ultra), [2505.00949](https://arxiv.org/abs/2505.00949) | Drop PR ≥ 0.75 over 8 samples from LN-Super | Gaussian target over precomputed PR, shifted from easy to hard across batches. Ablation vs random (plot only) | Synthetic IF prompts with 1 to 10 instructions | No | Sections |
  | Nemotron Nano 2, [2508.14444](https://arxiv.org/abs/2508.14444) | No detail | No detail (GRPO for IF and RLHF, iterative DPO for tools) | No | No | Sections |
  | Nemotron 3 Nano, [2512.20848](https://arxiv.org/abs/2512.20848) | Drop PR = 100% from the SFT checkpoint | Per-domain Gaussian PR target whose mean falls linearly. Re-profile and rebuild the curriculum when progress plateaus. All environments trained jointly | Synthetic JSON-schema tasks | No | Sections |
  | Nemotron 3 Super, [2604.12374](https://arxiv.org/abs/2604.12374) | Same as Nano | Same as Nano, over 21 environments and 37 datasets, then separate SWE-RL and RLHF stages | PAIR-style iterative jailbreak prompts mined against an early checkpoint | Adversarial prompt mining only | Sections |
  | Nemotron-Cascade, [2512.13607](https://arxiv.org/abs/2512.13607) | Math: drop 0% and 100% each epoch, re-add hard ones at 10% and easy at 1%. Code: drop 8/8 by AceReason-7B and 0/8 by R1-0528. SWE: keep under 4/8 above similarity 0.5 but at least 1/8 for R1 | Domain cascade RLHF→IF→math→code→SWE. Math lengths 24K→32K→40K. IF in 2 stages of rising difficulty | No | No | Sections |
  | ProRL, [2505.24864](https://arxiv.org/abs/2505.24864) | DAPO dynamic sampling (drop accuracy 0 or 1), n = 16 | 8 runs with hard resets of reference and optimizer. Data added mid-run. Rollouts 16→32→16, context 8K→16K | 37K Reasoning Gym procedural instances over 96 tasks, Countdown included | No | Sections |
  | ProRL v2, [NVIDIA blog](https://developer.nvidia.com/blog/scaling-llm-reinforcement-learning-with-prolonged-training-using-prorl-v2) | Dynamic sampling | Periodic reference resets, scheduled cosine length penalty, more than 3,000 steps | Reuses ProRL tasks | No | Secondary |
  | BroRL, [2510.01180](https://arxiv.org/abs/2510.01180) | Dynamic sampling. Usable-sample rate 41% at N = 16 vs 62% at N = 512 | Continues ProRL v2 after a plateau with N = 512 rollouts per prompt | No | No | Sections |
  | OpenReasoning-Nemotron, [secondary](https://good23hfaccelerating.pages.dev/blog/nvidia/openreasoning-nemotron) | None: SFT only | None | 5M R1-0528 traces | No | Secondary |
  | Phi-4-reasoning(-plus), [2504.21318](https://arxiv.org/abs/2504.21318) | "Teachable" seeds at the edge of ability, judged by weak-model agreement with strong-model plurality answers | Plus: GRPO on 6,400 math problems from a 72,401 pool, 64 per step | Seeds rewritten into verifiable problems | No | Sections |
  | Phi-4-mini-reasoning, [2504.21233](https://arxiv.org/abs/2504.21233) | Drop group accuracy above about 50%. Keep prompts with uniform response lengths. Oversample hard prompts and balance positives with negatives | Temperature anneal 1.0→0.6 over the first 50% of steps | No | No | Sections |
  | Phi-4-mini-flash-reasoning, [2507.06607](https://arxiv.org/abs/2507.06607) | No RL (SFT plus DPO) | — | — | — | Sections |
  | Magistral, [2506.10910](https://arxiv.org/abs/2506.10910) | Two passes over 16 samples: Mistral Large 2, then an RL-trained 24B re-grades. Drop never-solved and mostly-solved. Drop majority-disagrees-with-label. 699K→38K | Staged harder splits. Length budget 16K→24K→32K | Code tests regenerated and corrected by solution agreement | No | Sections |
  | Llama 4, [Meta blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) | Removed more than 50% "easy" SFT data (95% for Behemoth) using Llama judges. Continuous online filtering to medium-to-hard. Behemoth: pass@k hard-prompt mining, zero-advantage filtering | Behemoth: curriculum of increasing prompt hardness | No | No | Blog |
  | gpt-oss, [2508.10925](https://arxiv.org/abs/2508.10925) | No detail | No detail ("CoT RL techniques similar to o3") | No | No | Sections |
  | Gemma 3, [2503.19786](https://arxiv.org/abs/2503.19786) / Gemma 4, [2607.02770](https://arxiv.org/abs/2607.02770) | Safety, PII and dedup filters only | No detail (BOND/WARM/WARP RL; Gemma 4 "similar approach" plus thinking) | No | No | Sections |
  | INTELLECT-2, [2505.07291](https://arxiv.org/abs/2505.07291) | Offline: keep base PR@8 in [1/8, 4/8] from R1-Distill-7B. Online: resample until the batch has no zero-advantage groups | None beyond filtering | No | No | Sections |
  | INTELLECT-3, [2512.16144](https://arxiv.org/abs/2512.16144) | Solve rate per environment from Qwen3-4B (8 or 16 samples). Online filter. PR = 1 prompts never resampled | Easy, normal and hard pools with per-step draw counts. Hand-tuned domain mix | SynLogic generators (29 tasks), SYNTHETIC-2 code | No | Sections |
  | SYNTHETIC-1, [blog](https://www.primeintellect.ai/blog/synthetic-1-release) | No difficulty labels | — | 2M R1 traces. Synthetic code-output prediction tasks | No | Blog |
  | SYNTHETIC-2, [blog](https://www.primeintellect.ai/blog/synthetic-2) | Pass@k annotations from Qwen3-32B, R1-0528-Qwen3-8B and Qwen3-4B (k not stated) | — | 20+ verifiable task types, some programmatic | No | Blog |
  | Arcee Trinity Large, [2602.17004](https://arxiv.org/abs/2602.17004) | No detail ("short RL stage" with prime-rl and verifiers) | No detail | No | No | Sections |
  | DeepScaleR, [model card via search](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview) | No difficulty filter reported | Context 8K (to step about 1040), 16K (to about 1520), then 24K | No | No | Secondary |
  | DeepCoder, [Together blog via search](https://together.ai/blog/deepcoder) | Offline difficulty filter on a subset. At least 5 tests per problem, verified by a reference solution | Context 16K→32K | No | No | Secondary |
  | DeepSWE, [Together blog via search](https://together.ai/blog/deepswe) | 4.5K R2E-Gym tasks, SWE-Bench-Verified repos removed | No detail | No | No | Secondary |
  | Polaris, [blog](https://hkunlp.github.io/blog/2025/Polaris/) | Drop 8/8, keep 0/8 (mirrored J shape). After each stage, drop accuracy > 0.9 using running n = 8 estimates | Temperature raised per stage (Qwen3-4B 1.4→1.45→1.5). Length staging rejected | No | No | Blog |
  | Open-Reasoner-Zero, [2503.24290](https://arxiv.org/abs/2503.24290) | LLM-based removal of "extreme pass rates" (band not given) | 32B annealing stage on 13K prompts with fewer than 4/64 correct during the first 1,100 steps | Programmatic logic puzzles | No | Sections |
  | Light-R1 (in census), [2503.10460](https://arxiv.org/abs/2503.10460) | Adds: RL keeps PR in [0.25, 0.625] from Light-R1-7B-DS. Zero-PR prompts re-checked with a model verifier | Adds: SFT curriculum precedes RL | No | No | Sections |
  | OpenThoughts, [2506.04178](https://arxiv.org/abs/2506.04178) | No RL ("did not explore datasets for RL") | — | — | — | Sections |
  | K2-Think, [2509.07604](https://arxiv.org/abs/2509.07604) | Uses Guru-92K filtering as-is | 16K→32K length staging tested and rejected | No | No | Sections |
  | Falcon-H1R, [2601.02346](https://arxiv.org/abs/2601.02346) | 8 samples from SFT. Drop 8/8. Undersample 0/8 and drop 0/8 with majority-vote frequency ≥ 4. Online backfill with cache | Single math-only stage, chosen by a domain-ordering ablation | No | No | Sections |
  | Apriel-Nemotron-15B-Thinker, [2508.10948](https://arxiv.org/abs/2508.10948) | Math: keep at least 1 correct and at least 3 incorrect of 8 (18K of about 100K) | None | No | No | Sections |
  | Apriel-1.5 / 1.6, [2510.01141](https://arxiv.org/abs/2510.01141), [1.6 blog](https://huggingface.co/blog/ServiceNow-AI/apriel-1p6-15b-thinker) | 1.5 has no RL. 1.6 "multi-stage RL", no detail | — | — | — | Sections / Secondary |
  | Hermes 4, [2508.18255](https://arxiv.org/abs/2508.18255) | Rejection sampling only. Its IF environment has an adaptive online curriculum that was not used for training | — | About 1,000 InternBootcamp tasks, dynamic schema tasks | No | Sections |
  | Command A, [2504.00698](https://arxiv.org/abs/2504.00698) / Command A Reasoning, [changelog](https://docs.cohere.com/v1/changelog/2025-08-21-command-a-reasoning) | No RL difficulty detail. Reasoning variant has no RL description | — | Synthetic math from seed prompts with LLM-judge correctness | No | Sections / Secondary |
  | SmolLM3, [blog](https://www.huggingface.co/blog/smollm3) | No RL (APO preference optimization) | — | — | — | Secondary |
  | Open-R1, [Update #3](https://huggingface.co/blog/open-r1/update-3) | README mentions pass-rate filtering. Details not seen | — | — | — | Secondary |
  | IBM Granite 4.2, [secondary](https://unite.ai/ibms-granite-4-2-models-learn-to-think-and-act-inside-environments/) | No detail seen | Multi-stage, one capability per stage; agentic RL block for 8B and 30B | — | — | Secondary |
  | Ministral 3, [2601.08584](https://arxiv.org/abs/2601.08584) | Drop very easy and very hard STEM problems (details in an unread reference) | STEM RL, then general rubric RL. Length 32K→80K | LLM-generated grading rubrics | No | Sections |
  | ZAYA1-8B (Zyphra, 2026), [2605.05365](https://arxiv.org/abs/2605.05365) | Warmup keeps prior PR ≤ 0.75. Re-filter with the current policy between stages | RLVE-Gym stage: IRT logistic model plus Thompson sampling, target p = 0.5 with ε-greedy 0.5 ± 0.25. Least-sampled environments get the highest weight | 400 RLVE generators, synthetic code environments | No | Sections |
  | Motif-2-12.7B-Reasoning (Korea), [2512.11463](https://arxiv.org/abs/2512.11463) | n = 5 from the pre-RL checkpoint. Keep math PR in (0, 0.8]. Guru prefilter 0 < p ≤ 10/16. Stratified by sub-domain | Not seen | No | No | Sections |

  ### Inferences
  - Pass-rate band filtering under the starting policy is the shared default. The differences are where the upper cut sits (from "only 8/8 removed" to "above 4/8 removed") and whether all-fail prompts are kept.
  - No report here uses a learned proposer or solver self-play. The closest are Nemotron 3 Super's PAIR attack-mining and ZAYA1's closed-loop difficulty controller over parameterized generators.

  ### Gaps
  - DeepScaleR, DeepCoder and DeepSWE details come from search summaries because the Notion pages returned no text.
  - I did not read the ProRL v2 blog, the Granite 4.2 blog, or the Apriel-1.6 model card directly.
  - I found no technical report for Command A Reasoning, K2 Think V2, Apriel 2.0, or a later Arcee Trinity-Large-Thinking RL recipe.

  ## Per-report details (proposed method, signal, results, seeds, pitfalls, replication, portability)

  ### Takeaway
  The most informative reports for curriculum design are AceReason 1.0 and 1.1, Llama-Nemotron and Nemotron 3, Nemotron-Cascade, Magistral, Falcon-H1R, OLMo 3, INTELLECT-2 and 3, Polaris, ZAYA1, and ProRL with BroRL. Each gives thresholds and at least one ablation or a stated pitfall. None reports multiple training seeds.

  ### Cited Findings
  **AI2**
  - **Tülu 3 RLVR**: PPO on about 30,000 prompts from GSM8K, MATH and IFEval-style constraints. There is no difficulty filtering. Prompts are reshuffled across about 13 epochs, and the best checkpoint is picked every 40 to 100 steps — [2411.15124](https://arxiv.org/abs/2411.15124).
    - The value function is initialized from a general reward model. Adding RM scores to verifiable rewards hurt — [2411.15124](https://arxiv.org/abs/2411.15124).
    - The 405B model dropped GSM8K (saturated) and IFEval ("did not help much") and trained on MATH only. MATH rose by more than 5 points in 25 steps over 75 steps total — [2411.15124](https://arxiv.org/abs/2411.15124).
    - Pitfall: IFEval over-optimization at low KL — [2411.15124](https://arxiv.org/abs/2411.15124).
    - Seeds: SFT seed variance is reported. RL seed variance is not.
    - Portable: this is a PPO-on-verifiable-reward baseline with value init from a reward model, with no curriculum.
  - **OLMo 2**: the 7B and 13B models were trained with PPO, the 1B and 32B with GRPO (16 samples, KL 0.1) — [2501.00656](https://arxiv.org/abs/2501.00656).
    - The 13B model underperformed on GSM8K and MATH after mixed RLVR. Two more passes followed, first GSM8K-only, then MATH-only, re-initializing the value function from the RM each time — [2501.00656](https://arxiv.org/abs/2501.00656).
    - Hyperparameter search used "1 random seed initially … up to 4" at each stage. No variance is reported — [2501.00656](https://arxiv.org/abs/2501.00656).
  - **OLMo 3 Think and OlmoRL**: GRPO without std normalization, plus token-level loss, clip-higher, truncated importance sampling, no KL, and zero-gradient filtering. Active sampling refills the batch with non-zero-advantage groups from an asynchronous actor pool — [2512.13961](https://arxiv.org/abs/2512.13961).
    - Offline filter: 8 rollouts per prompt from the starting checkpoint, at the RL temperature (1.0, top-p 1.0). Drop prompts with pass rate above 62.5% — [2512.13961](https://arxiv.org/abs/2512.13961).
    - The 7B model used the offline filter. The 32B model reused the 7B DPO-filtered data and relied on active sampling "due to compute and time constraints" — [2512.13961](https://arxiv.org/abs/2512.13961).
    - Dolci-Think-RL has about 105K prompts: math (ORZ, DAPO, AceReason, KlearReasoner, OMEGA), code (AceCoder, Klear, Nemotron, SYNTHETIC-2), IF, and chat. Domains are mixed roughly equally, with more math and IF — [2512.13961](https://arxiv.org/abs/2512.13961).
    - Eight OMEGA subtasks the model "especially struggled with" were downsampled by 50% — [2512.13961](https://arxiv.org/abs/2512.13961).
    - Chat prompts with mean F1 below 0.1 or above 0.8 over 8 samples were dropped — [2512.13961](https://arxiv.org/abs/2512.13961).
    - Code prompts went through a rewrite, solve, and test-synthesis pipeline that keeps solutions passing more than 80% of generated tests — [2512.13961](https://arxiv.org/abs/2512.13961).
    - Data mixing was decided from per-dataset runs over 500 to 1,000 steps on an intermediate SFT checkpoint — [2512.13961](https://arxiv.org/abs/2512.13961).
    - Puzzle and length-control verifiers were tried and "not useful" — [2512.13961](https://arxiv.org/abs/2512.13961).
    - **RL-Zero**: Dolci RL-Zero math has 13.3K prompts, after semantic-cluster dedup and removal of prompts solved 8/8 by the base model — [2512.13961](https://arxiv.org/abs/2512.13961).
    - A spurious-reward negative control (random binary rewards) showed no benchmark gains, which the authors use to argue the evals are decontaminated — [2512.13961](https://arxiv.org/abs/2512.13961).
    - Active-sampling ablation: a full batch was kept and loss variance was "greatly reduced". This is shown as a plot only — [2512.13961](https://arxiv.org/abs/2512.13961).
    - **Olmo 3.1 Think 32B** continued the same RL run from 750 to 2,300 steps (21 more days on 224 GPUs). Gains: +4 AIME, +4 ZebraLogic, +4 IFEval, +20 IFBench. AlpacaEval dropped 5 points, and the run was "not yet fully saturated" — [2512.13961](https://arxiv.org/abs/2512.13961).
    - Pitfall: a 7B-derived offline filter was reused for 32B, so it was stale by construction. Active sampling compensates.
    - Replication: the 7B run was re-run on new infrastructure with "similar performance" in 6 days instead of 15 — [2512.13961](https://arxiv.org/abs/2512.13961). [Frontier Learning, 2609.35426](https://arxiv.org/abs/2609.35426) in the census uses Olmo3-7B as a backbone.
    - Portable: the drop-above-5/8 offline filter at the training temperature plus active sampling maps directly onto GRPO in Tunix. RL-Zero's 8/8 removal plus a spurious-reward control suits Qwen3 base models.

  **NVIDIA**
  - **AceReason-Nemotron 1.0** (DeepSeek-R1-Distill-Qwen-7B and 14B) — [2505.16400](https://arxiv.org/abs/2505.16400):
    - Math pool of 49K from DeepScaleR and NuminaMath. Kept if R1 reaches a correct majority within 8 attempts. Questions R1 needs fewer than 2,000 tokens for are dropped, and the 2K to 4K band is downsampled.
    - Strict on-policy (one gradient step per rollout batch) to prevent entropy collapse.
    - Math lengths 8K→16K→24K→32K. The 24K and 32K stages drop pass rate above 6/16.
    - Ablation at the 24K stage, 7B, difficulty from 16 attempts, AIME24/25 avg@64 (start 62.2/50.2):
      - Full 49K: 63.3/51.1
      - Easy, 10K (drop more than 14/16): 64.4/50.8
      - Medium, 4.6K (drop more than 10/16): 65.3/51.9
      - Hard, 2.2K (drop more than 6/16): 65.9/52.5
    - Length-staging ablation: 8K→16K→24K beat 16K→24K and direct 24K. Direct 24K gave "minimal" gains.
    - Code: 8,520 problems, difficulty 0 to 8 from R1 over 8 attempts, 8/8 failures dropped. Stage 1 uses levels up to 5 (7B) or 7 (14B). Stage 2 uses epoch-wise easy-problem removal with temperature 0.6→1.0 and rollouts 8→16.
    - Math RL alone raised 7B LiveCodeBench v5 by +6.8 to 44.4%.
    - Pitfall: false-negative tests stall training. False-positive tests from DeepCoder's set caused a mid-training drop in test accuracy.
    - Seeds: none. Evaluation is avg@k.
  - **AceReason-Nemotron 1.1** (Qwen2.5-Math-7B with a stronger SFT) — [2506.13284](https://arxiv.org/abs/2506.13284):
    - Same 6-stage cascade. Stage 1 (8K) uses easy prompts (R1 responses of 2K to 4K tokens). Stage 2 raises the hard share. Stages 3 and 4 keep about 2,500 hard prompts. Code Stage II drops prompts every rollout passes after each epoch.
    - Stage 1 shows a dip and then a recovery with no net gain, but skipping it is "suboptimal" (Section 4.5.4, plot).
    - Rule: tune training temperature so that temperature-adjusted entropy stays near 0.3. At Stage 2, 0.85 beat 0.6 and 1.0 (AIME24 67.6 vs 64.6 and 65.3).
    - Final 7B: AIME24 72.6, AIME25 64.8, vs 69.0 and 53.6 for 1.0-7B.
  - **Llama-Nemotron (LN-Ultra, 253B)** — [2505.00949](https://arxiv.org/abs/2505.00949):
    - GRPO with 72 prompts × 16 samples, temperature 1, about 140K H100-hours, on science/reasoning.
    - Prompts with LN-Super pass rate ≥ 0.75 (8 samples) were discarded.
    - "Progressive batching": each batch's target pass-rate distribution is a Gaussian whose center moves from high to low pass rate. Spare capacity is filled from the largest remaining pools, and samples are shuffled within a batch.
    - The curriculum-vs-random ablation (Figure 6, GPQA-Diamond avg@4) is plotted only. The authors say the curriculum "stabilizes the training process and achieves higher accuracy".
    - IF RL uses synthetic prompts with 1 to 10 instructions, RLOO, under 120 steps.
  - **Nemotron Nano 2** describes GRPO for IF and RLHF and iterative on-policy DPO for WorkBench tools. It gives no prompt-selection detail — [2508.14444](https://arxiv.org/abs/2508.14444).
  - **Nemotron 3 Nano** (30B-A3B) — [2512.20848](https://arxiv.org/abs/2512.20848):
    - All environments trained jointly, because "single environment training often results in un-recoverable degradation of other benchmarks".
    - Prompts with 100% SFT pass rate are removed.
    - Per-domain Gaussian pass-rate targets, with the mean falling linearly over training and fixed domain ratios per batch.
    - "Once training progress plateaus, we re-profile the tasks using the best RL checkpoint and construct a new curriculum."
    - Curriculum vs random on an intermediate SFT checkpoint (Figure 7, plot only): random "biases the model toward easier tasks".
    - Data and environments are released ([HF blog](https://huggingface.co/blog/nvidia/nemotron-3-nano-efficient-open-intelligent-models): 10+ environments, more than 900K tasks).
  - **Nemotron 3 Super** (2026) — [2604.12374](https://arxiv.org/abs/2604.12374):
    - Same filter and curriculum over 21 environments and 37 datasets.
    - SWE-RL is a separate stage for throughput reasons.
    - Jailbreak environment prompts come from an iterative PAIR attack on an early SFT checkpoint, keeping high-success attacks.
    - 1 to 2% of prompts are put in "low-effort" mode with a length-aware reward.
  - **Nemotron-Cascade** (8B and 14B) — [2512.13607](https://arxiv.org/abs/2512.13607):
    - Domain-sequential RL: RLHF→IF→math→code→SWE. The paper argues RL is resistant to forgetting, but catastrophic forgetting "may still occur when the reward of a new domain sharply conflicts" with a previous one. Overlapping prompts are removed (for example math from RLHF), and order runs from general to specialized.
    - Reversing RLHF and IF "observed much worse results".
    - Math: AceReason-Math with simple problems removed (18K). Lengths 24K (compression, overlong filtering on), 32K (overlong filtering off), 40K. Hard AIME problems went from 30% to 40% in the 40K stage.
    - Epoch-wise dynamic filtering drops 0% and 100% problems each epoch. Hard ones are re-added with 10% probability and easy ones with 1% ("the policy may forget how to solve them"). About 90% of samples carry signal, which the authors call "a more efficient alternative to batch-based dynamic sampling".
    - Code (9.8K): drop problems AceReason-7B solves 8/8 and R1-0528 solves 0/8.
    - 14B-Thinking: LiveCodeBench v5 77.5. The R1-0528 teacher's 74.8 is per a [secondary summary](https://liner.com/review/nemotroncascade-scaling-cascaded-reinforcement-learning-for-generalpurpose-reasoning-models).
    - Models and data released ([abstract](https://arxiv.org/abs/2512.13607)).
  - **ProRL** (Nemotron-Research-Reasoning-Qwen-1.5B, from R1-Distill-1.5B) — [2505.24864](https://arxiv.org/abs/2505.24864):
    - 136K problems across math, code, STEM, Reasoning Gym logic (37K procedurally generated over 96 tasks, including Countdown), and IF.
    - DAPO dynamic sampling, clip 0.2/0.4, n = 16, temperature 1.2, KL penalty kept, about 16K GPU-hours.
    - When validation "stagnates or degrades", the reference policy and optimizer are hard-reset. Training ran as 8 runs: reset; IF data added; a no-EOS penalty when repetition grew; rollouts raised to 32 with two more resets; then a 16K context.
    - Gains vs R1-Distill-1.5B: +15.7% math, +14.4% code, +25.9% STEM, +22.0% IF, +54.8% Reasoning Gym.
    - Gains are largest where the base model is weakest.
    - Stated limitation: resets add complexity and "may lead to inconsistent results". No reset-vs-no-reset ablation is reported, and I found no third-party one.
  - **ProRL v2** (more than 3,000 steps): REINFORCE++-style normalization, clip-higher, dynamic sampling, periodic reference resets, and a scheduled cosine length penalty — [NVIDIA blog via search](https://developer.nvidia.com/blog/scaling-llm-reinforcement-learning-with-prolonged-training-using-prorl-v2), [NeMo RL guide](https://docs.nvidia.com/nemo/rl/nightly/guides/prorlv2.html).
  - **BroRL** — [2510.01180](https://arxiv.org/abs/2510.01180):
    - The ProRL v2 checkpoint had plateaued at 3,000 steps.
    - Continuing with N = 16 (512 prompts per step) gave Math 62.08 then 62.02, and Reasoning Gym 62.10 then 61.45 after 535 more steps (133.8 hours).
    - N = 512 (128 prompts per step) reached Math 63.03, Code 54.20, Reasoning Gym 63.09 in 191 steps (173.8 hours). It passed ProRL's final numbers at 98.1 hours.
    - Dynamic-sampling usable rate: 41% (N = 16) vs 62% (N = 512).
    - The authors call the improvement "modest but statistically significant".
  - **OpenReasoning-Nemotron** is SFT on 5M R1-0528 traces with no RL. The dataset release is unconfirmed — [secondary](https://good23hfaccelerating.pages.dev/blog/nvidia/openreasoning-nemotron).

  **Microsoft**
  - **Phi-4-reasoning** — [2504.21318](https://arxiv.org/abs/2504.21318):
    - Seeds are kept "at the edge of Phi-4's current abilities". Difficulty comes from the agreement rate of weaker models (Phi-4, GPT-4o) with a strong model's plurality answer, plus rubric-scored step counts.
    - **Plus**: math-only GRPO, from a 72,401-problem pool, 64 per iteration, about 6,400 problems used, G = 8, β = 0.001.
    - Ninety steps gave more than +10% on AIME, with no further gains. Responses are clipped at 31K.
    - Variance: AIME 2025 pass@1 over 50 runs. "DeepSeek-R1-Distill-Llama-70B ranges from 30% to 70%", so single-run comparisons are unreliable.
  - **Phi-4-mini-reasoning** (3.8B) — [2504.21233](https://arxiv.org/abs/2504.21233):
    - Prompts are kept only if their responses have uniform lengths.
    - Hard prompts are oversampled. All positives are kept, with an equal number of negatives.
    - Prompts with group accuracy above a threshold "e.g., 50%" are dropped.
    - Temperature anneals 1.0→0.6 over the first half of training.
    - DAPO "does not perform well": cons@16 on AIME degraded. For hard tasks the group had to grow to 128 to get one positive.
    - Stage table: SFT stages 43.3 → DPO 50.0 → RL 57.5 (AIME). MATH-500 89.3 → 93.6 → 94.6.
  - **Phi-4-mini-flash-reasoning** has no RL stage ("leave RL for future works") — [2507.06607](https://arxiv.org/abs/2507.06607).

  **Mistral, Meta, OpenAI, Google**
  - **Magistral** — [2506.10910](https://arxiv.org/abs/2506.10910):
    - Math 699K → 501K (format filter) → 38K (difficulty filter).
    - Difficulty pass 1: Mistral Large 2, 16 samples, drop never-solved and high-success. A 24B model RL-trained on that set then re-grades the full pool with 16 samples. Prompts whose majority answer disagrees with the label are dropped.
    - Why two passes: a single weak-model pass "would have … discard[ed] many genuinely difficult problems by incorrectly classifying them as unsolvable".
    - Code: 35K problems, with tests corrected by solution agreement.
    - Pure RL on Mistral Medium 3 used staged harder splits ("removing completely solved problems") and length budgets 16K→24K→32K. AIME24 rose from 26.8 to 73.6.
    - Cross-domain, 24B, from a 32.2/22.7 start (AIME24 / LCB v5):
      - Math-only: 62.5 / 38.3
      - Code-only: 49.7 / 42.7
    - Group advantage normalization showed no significant difference vs minibatch or none.
  - **Llama 4** — [Meta blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/):
    - More than 50% of data tagged easy was removed by Llama judges (95% for Behemoth) before lightweight SFT, because "SFT and DPO can over-constrain the model, restricting exploration during the online RL stage".
    - "Continuous online RL" alternates training with filtering that keeps "medium-to-hard" prompts.
    - Behemoth: hard prompts sampled by pass@k with the policy, a curriculum "of increasing prompt hardness", and dynamic removal of zero-advantage prompts.
    - No numbers on the filter's effect.
  - **gpt-oss** gives no curriculum detail: "similar CoT RL techniques as OpenAI o3" over coding, math and science — [2508.10925](https://arxiv.org/abs/2508.10925).
  - **Gemma 3** names BOND/WARM/WARP-based RL with math ground-truth and code-execution rewards, plus data filtering for safety and dedup. There is no difficulty selection — [2503.19786](https://arxiv.org/abs/2503.19786). **Gemma 4** says "similar post-training approach as in Gemma 3" plus thinking mode — [2607.02770](https://arxiv.org/abs/2607.02770).
  - **Ministral 3** (2026): GRPO in two stages, STEM then rubric-based general RL. STEM samples are filtered to remove "very easy/hard problems". The generation limit was raised from 32K to 80K because many outputs were truncated — [2601.08584](https://arxiv.org/abs/2601.08584).

  **Prime Intellect**
  - **INTELLECT-2** (QwQ-32B) — [2505.07291](https://arxiv.org/abs/2505.07291):
    - 285K NuminaMath-1.5 and SYNTHETIC-1 problems.
    - An ablation on R1-Distill-Qwen-7B over DeepScaleR showed reward "barely improved" without filtering. Keeping base pass@8 between 1/8 and 4/8 made rewards improve significantly (Figure 8, plot only). Note that the Figure 8 caption says "online filtering" while the subfigures say offline.
    - Online: sample until the batch has no zero-advantage groups.
    - Results vs QwQ-32B: AIME24 78.8 vs 76.6, AIME25 64.9 vs 64.8, LCB 67.8 vs 66.1, IFEval 81.5 vs 83.4.
    - The authors note that QwQ was "already extensively trained with RL", which made generalized gains hard.
    - Training-to-inference compute was about 1:4. Filtering shifts compute further toward inference.
    - Partial replication: prime-rl at 1, 2 and 4 steps of asynchrony matched synchronous DeepScaleR reward curves (Figure 7).
  - **INTELLECT-3** (GLM-4.5-Air base, 106B-A12B) — [2512.16144](https://arxiv.org/abs/2512.16144):
    - Environments: math 21.2K (Skywork-OR1, AceReason, DAPO, ORZ-Hard), code 8.6K (SYNTHETIC-2), science 29.3K (MegaScience), logic 11.6K (SynLogic, 29 tasks), DeepDive 2.2K, and SWE.
    - Each environment is annotated with a Qwen3-4B solve rate over 8 or 16 generations. These are used "to filter out too easy samples at various stages".
    - Online: easy, normal and hard pools, a per-step draw count from each, an online filter for all-fail and all-pass, and prompts at pass rate 1 never resampled.
    - Batch 256 × 16, 65K context.
    - Pitfall: GSPO collapsed under async-8, so masked importance sampling was used.
    - Released: environments on the Environments Hub, prime-rl.
  - **SYNTHETIC-1**: 2M R1 traces (777K math, 144K code, 70K SWE, 313K STEM, 61K synthetic code-output prediction). No difficulty labels — [blog](https://www.primeintellect.ai/blog/synthetic-1-release).
  - **SYNTHETIC-2**: more than 20 verifiable task types annotated with pass@k "as a proxy for difficulty" from Qwen3-32B, R1-0528-Qwen3-8B and Qwen3-4B. The page states k nowhere and gives no thresholds — [blog](https://www.primeintellect.ai/blog/synthetic-2).
  - **Arcee Trinity Large**: "a short RL stage using prime-rl … environments follow the verifiers API", with no selection detail — [2602.17004](https://arxiv.org/abs/2602.17004).

  **Recipe projects**
  - **DeepScaleR** (R1-Distill-1.5B) — [model card via search](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview), [DeepCoder blog via search](https://together.ai/blog/deepcoder):
    - About 40K AIME (1984 to 2023), AMC, Omni-MATH and STILL problems.
    - Context 8K→16K→24K, with AIME24 "33→38→43%". Sources disagree on the intermediate values.
    - Final AIME24 43.1 (avg of 16).
    - A community reproduction reports 40.4 vs 43.1 ([secondary](https://good23hfaccelerating.pages.dev/junnyu/DeepScaleR-1.5B-Preview-Reproduce)).
    - Light-R1 could not replicate the recipe at 14B ("encountered challenges in replicating similar results … after weeks of investigation") — [2503.10460](https://arxiv.org/abs/2503.10460).
  - **DeepCoder-14B**: about 24K problems (TACO-Verified, SYNTHETIC-1, LCB v5 from May 2023 to July 2024), at least 5 tests each, verified by a solution. "Offline difficulty filtering" on a subset. Context 16K→32K, with overlong masking; LCB 60.6 at 64K evaluation — [secondary](https://together.ai/blog/deepcoder). AceReason found DeepCoder's tests still admitted incorrect solutions — [2505.16400](https://arxiv.org/abs/2505.16400).
  - **DeepSWE** (Qwen3-32B): 4.5K R2E-Gym tasks with SWE-Bench-Verified repositories removed. Pass@1 23→42% in 200 steps, 59% with test-time scaling. No difficulty curriculum reported — [secondary](https://together.ai/blog/deepswe).
  - **Polaris** (Qwen3-4B, R1-Distill-7B) — [blog](https://hkunlp.github.io/blog/2025/Polaris/):
    - Pass rate from 8 rollouts at temperature 0.6. The 7B shows a J shape (mostly 8/8), the 1.5B a mirrored J.
    - Ablation (plots only): removing 8/8 (40K → 26K) improved results. Keeping only ≤ 4/8 (19K) "hindered training", as did no filtering.
    - Accuracy per sample is updated online. "At the end of each training phase, we remove samples with Accuracy > 0.9".
    - Diversity-guided temperature schedule.
    - Starting at 24K was "irreversible[ly]" worse than starting at 40K.
    - Result: Qwen3-4B AIME24/25 from 73.8/65.6 to 81.2/79.4 (avg@32).
    - Released: 53K dataset and code.
  - **Open-Reasoner-Zero** (vanilla PPO, GAE λ = γ = 1, no KL) — [2503.24290](https://arxiv.org/abs/2503.24290):
    - 57K data (AIME up to 2023, MATH, Numina, Tulu3 MATH, OpenR1, AoPS, plus programmatic logic puzzles). An LLM filter removes "extreme pass rates".
    - Ablations: ORZ-57K kept improving while MATH-7.5K plateaued (plot). English-only beat English plus Chinese (plot).
    - 32B annealing: 13K prompts with fewer than 4/64 correct during the first 1,100 steps, then 100 steps with LR decay.
  - **Light-R1** (in census): RL on R1-Distill-14B keeps prompts with pass rate in [0.25, 0.625] under Light-R1-7B-DS. Over half of the pass-rate-0 prompts were "either unverifiable … or incorrect", so zero-pass prompts were re-checked with a model verifier. No seeds — [2503.10460](https://arxiv.org/abs/2503.10460).
  - **OpenThoughts**: SFT only. "We did not explore datasets for reinforcement learning" — [2506.04178](https://arxiv.org/abs/2506.04178).

  **Others**
  - **K2-Think** (Qwen2.5-32B, Guru 92K) — [2509.07604](https://arxiv.org/abs/2509.07604):
    - RL from base gave about 40% AIME24 improvement. RL from SFT gave about 5%, with "early plateauing and even degradation".
    - 16K→32K staging "failed to match even the baseline SFT model". The authors suspect cutting length below the SFT length disrupts reasoning.
    - Evaluation averages 16 runs. Training seeds are not reported.
  - **Falcon-H1R-7B** — [2601.02346](https://arxiv.org/abs/2601.02346):
    - 8 rollouts from SFT. Drop 8/8. Most 0/8 problems with truncated solutions dropped. 0/8 problems where the majority answer appears in at least 4 of 8 samples (likely a wrong label) dropped. The resulting distribution is a mirrored J.
    - Zero-advantage handling: backfill beat reject and duplicate. A bounded cache of surplus prompts cuts generation calls by about 30%.
    - Domain ablation (AIME25 / LCB v6 / GPQA-D):
      - SFT: 79.6 / 64.6 / 60.4
      - Math-only: 83.1 / 68.6 / 61.3
      - Code-only: 79.2 / 70.8 / 59.7
      - Science-only (LLM judge): 77.7 / 63.7 / 60.9
      - Math→Code: 82.1 / 69.6 / 62.2
      - Mixed: 79.7 / 67.1 / 61.4
    - The code pool's difficulty distribution "revealed a significant shift" after math RL, so it was re-profiled.
    - Final recipe: a single math-only stage.
  - **Apriel-Nemotron-15B-Thinker**: math kept 18K of about 100K prompts with at least 1 correct and at least 3 incorrect out of 8 SFT samples. G = 8, KL 0.001 — [2508.10948](https://arxiv.org/abs/2508.10948). Apriel-1.5 had no RL — [2510.01141](https://arxiv.org/abs/2510.01141).
  - **Hermes 4**: no RL. Atropos environments were used only for rejection sampling. The IF environment "implements an adaptive online curriculum" that was not used — [2508.18255](https://arxiv.org/abs/2508.18255).
  - **Command A**: math RL experts with verifiable rewards. Synthetic problems come from curated seed prompts with LLM-judge correctness, and "choices of prompt seeds, correctness validation, and final dataset filtering have a substantial impact" — [2504.00698](https://arxiv.org/abs/2504.00698). No public RL recipe for Command A Reasoning ([changelog](https://docs.cohere.com/v1/changelog/2025-08-21-command-a-reasoning)).
  - **ZAYA1-8B** (Zyphra, 2026) — [2605.05365](https://arxiv.org/abs/2605.05365):
    - RL cascade: 232-step warmup on 84.6K prompts with prior pass rate ≤ 0.75. Then 400 steps over 400 RLVE-Gym generators. Then math, code and test-time-compute RL.
    - RLVE controller:
      - Pass rate is modeled as a logistic function of difficulty, as in IRT.
      - A Thompson-sampled posterior over (μ, s) per environment.
      - Difficulty is picked at p_target = 0.5 ("maximum Fisher information"), with ε-greedy to 0.5 ± 0.25.
      - d moves +1 if the group pass rate exceeds 0.7, and −1 if it is 0. Updates are constrained to the current d "to prevent stale difficulties".
      - Least-sampled environments get the highest weight.
      - An initial calibration places every environment at pass rate 0.5.
    - Between stages, data is re-filtered with the current policy, "progressively raising the difficulty floor".
    - Plateaus were traced to three causes: prompts too easy, prompts impossible under the rollout budget, and verifier or data artifacts.
    - "We do not report per-stage ablations."
  - **Motif-2-12.7B-Reasoning**: n = 5 rollouts from the pre-RL checkpoint. Math kept in pass-rate band (0, 0.8] after a Guru prefilter of 0 < p ≤ 10/16. Stratified by four sub-domains, because combinatorics was 50% of the pool — [2512.11463](https://arxiv.org/abs/2512.11463).
  - **SmolLM3** (no RL, APO only) — [blog via search](https://www.huggingface.co/blog/smollm3). **Granite 4.2**: multi-stage GRPO in NeMo RL and NeMo Gym, details unread — [secondary](https://unite.ai/ibms-granite-4-2-models-learn-to-think-and-act-inside-environments/). **Open-R1**: the README supports pass-rate filtering, details unread — [secondary](https://huggingface.co/blog/open-r1/update-3).

  ### Inferences
  - These results come from different base models, budgets and benchmarks. Treat the cross-report comparisons in later sections as directional.

  ### Gaps
  - No report gives RL training-seed variance. A grep of all downloaded texts for seed phrases found seed mentions only for SFT (Tülu 3), hyperparameter search (OLMo 2), merging (Command A), or evaluation sampling (Phi-4, K2-Think, OpenThoughts).

  ## Key Question 1: Pass-rate bands, sample counts, difficulty buckets and online filtering

  ### Takeaway
  Bands cluster around "drop all-pass, and drop most prompts above about 50 to 75%, under the current policy", estimated with 5 to 16 samples. Whether to keep all-fail prompts is the main disagreement. The "goldilocks" camp drops them (Magistral, INTELLECT-2, Light-R1). The "mirrored J" camp keeps most of them (Polaris, Falcon-H1R, Nemotron 3).

  ### Cited Findings
  **Upper and lower cuts with sample counts**

  | Report | n | Policy used | Keep |
  |---|---|---|---|
  | [OLMo 3 Think 7B](https://arxiv.org/abs/2512.13961) | 8 | Starting DPO checkpoint, T = 1.0 | PR ≤ 5/8 (drop > 62.5%) |
  | [OLMo 3 RL-Zero](https://arxiv.org/abs/2512.13961) | 8 | Base | PR < 8/8 |
  | [AceReason 1.0](https://arxiv.org/abs/2505.16400) | 16 | 7B policy, late stages | PR ≤ 6/16 |
  | [Llama-Nemotron](https://arxiv.org/abs/2505.00949) | 8 | LN-Super | PR < 0.75 |
  | [Nemotron 3 Nano / Super](https://arxiv.org/abs/2512.20848) | Not stated | SFT | PR < 100% |
  | [INTELLECT-2](https://arxiv.org/abs/2505.07291) | 8 | R1-Distill-7B | 1/8 ≤ PR ≤ 4/8 |
  | [Light-R1](https://arxiv.org/abs/2503.10460) | Not stated | Light-R1-7B-DS | 0.25 ≤ PR ≤ 0.625 |
  | [Magistral](https://arxiv.org/abs/2506.10910) | 16 | Large 2, then an RL-trained 24B | 0 < PR < "high" |
  | [Apriel-Nemotron](https://arxiv.org/abs/2508.10948) | 8 | SFT | 1/8 ≤ PR ≤ 5/8 |
  | [Falcon-H1R](https://arxiv.org/abs/2601.02346) | 8 | SFT, T = 0.6 | PR < 8/8; 0/8 undersampled and label-checked |
  | [Polaris](https://hkunlp.github.io/blog/2025/Polaris/) | 8 | Target model, T = 0.6 | PR < 8/8; running drop > 0.9 per stage |
  | [Motif-2](https://arxiv.org/abs/2512.11463) | 5 | Pre-RL checkpoint | 0 < PR ≤ 0.8 |
  | [ZAYA1 warmup](https://arxiv.org/abs/2605.05365) | Not stated | Prior policy | PR ≤ 0.75 |
  | [Nemotron-Cascade code](https://arxiv.org/abs/2512.13607) | 8 + 8 | AceReason-7B and R1-0528 | Not 8/8 by the small model; at least 1/8 by R1 |
  | [AceReason code](https://arxiv.org/abs/2505.16400) | 8 | R1-671B | At least 1/8 by R1; staged by level |

  **Difficulty buckets and pools**
  - Easy, Medium and Hard sets defined by solves out of 16: more than 14, more than 10, and more than 6 removed respectively — [AceReason 1.0](https://arxiv.org/abs/2505.16400).
  - Code levels 0 to 8 from R1 solves, used to stage 7B and 14B training — [AceReason 1.0](https://arxiv.org/abs/2505.16400).
  - Easy, normal and hard pools by observed solve rate, with per-step draw counts — [INTELLECT-3](https://arxiv.org/abs/2512.16144).
  - AIME problems bucketed as easy 80 to 100%, medium 30 to 80%, and hard 0 to 30% for analysis — [Nemotron-Cascade](https://arxiv.org/abs/2512.13607).

  **Online filtering variants**
  - Batch-refill to a full non-zero-advantage batch:
    - Active sampling, in contrast to DAPO's 3x oversampling — [OLMo 3](https://arxiv.org/abs/2512.13961).
    - Sample until full — [INTELLECT-2](https://arxiv.org/abs/2505.07291).
    - Backfill with a bounded cache, about 30% fewer generation calls — [Falcon-H1R](https://arxiv.org/abs/2601.02346).
    - Zero-advantage removal during training — [Llama 4](https://ai.meta.com/blog/llama-4-multimodal-intelligence/).
  - Epoch-level removal with stochastic re-admission (hard 10%, easy 1%) — [Nemotron-Cascade](https://arxiv.org/abs/2512.13607).
  - Epoch-level removal of all-pass prompts — [AceReason code](https://arxiv.org/abs/2505.16400), [AceReason 1.1](https://arxiv.org/abs/2506.13284).
  - End-of-stage removal at accuracy above 0.9 — [Polaris](https://hkunlp.github.io/blog/2025/Polaris/).
  - Never resample prompts at pass rate 1 — [INTELLECT-3](https://arxiv.org/abs/2512.16144).
  - Rollout-side alternative: larger N cuts the zero-advantage waste. The usable fraction went from 41% to 62% going from 16 to 512 rollouts — [BroRL](https://arxiv.org/abs/2510.01180).

  ### Inferences
  - The upper cut ranges from 4/8 to 7/8. The one direct ablation (AceReason, 16 samples) favors the strictest cut (≤ 6/16) by 0.6 to 2.6 points at a 7B scale with a strong SFT start. Polaris reports the opposite at 7B from a distilled start: keeping only ≤ 4/8 hurt. The likely reconciling factor is pool size. Polaris's strict filter left 19K prompts, while AceReason's hard set was used for one late stage. This is my inference, not a tested claim.
  - For Countdown with a procedural generator, the lower-cut question is easier. All-fail instances are cheap to regenerate at lower difficulty, so the reasons to keep them (scarce hard data, as for Polaris and Falcon) weaken.

  ### Gaps
  - No report tests the sample count used for estimation (for example 4 vs 8 vs 16) against the downstream result.
  - Nemotron 3 does not state the profiling sample count or the Gaussian width.

  ## Key Question 2: Staged curricula across difficulty, domains and lengths, with ablation numbers

  ### Takeaway
  Measured curriculum gains in these reports are small (about 1 to 3 points) or shown only as plots. Domain ordering and length staging have conflicting evidence. The clearest numeric results are AceReason's difficulty table, Falcon-H1R's and Magistral's domain tables, and BroRL's rollout-scaling table.

  ### Cited Findings
  **Difficulty curricula**
  - AceReason 24K stage (AIME24/25): Hard 65.9/52.5 vs Full 63.3/51.1 vs start 62.2/50.2 — [2505.16400](https://arxiv.org/abs/2505.16400).
  - Gaussian progressive batching vs random, LN-Ultra, GPQA-D: plot only. The curriculum "stabilizes the training process and achieves higher accuracy" — [2505.00949](https://arxiv.org/abs/2505.00949).
  - Gaussian per-domain curriculum vs random, Nemotron 3 Nano: plot only. Random "biases the model toward easier tasks" — [2512.20848](https://arxiv.org/abs/2512.20848).
  - Llama 4 Behemoth uses a curriculum of increasing hardness. No ablation is given — [blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/).
  - ORZ's hard-prompt annealing stage (13K, fewer than 4/64) is not ablated — [2503.24290](https://arxiv.org/abs/2503.24290).
  - Polaris (plots only): removing 8/8 helps, while keeping ≤ 4/8 or no filter hinders — [blog](https://hkunlp.github.io/blog/2025/Polaris/).

  **Domain ordering**
  - Falcon-H1R (AIME25/LCB v6/GPQA-D): Math→Code 82.1/69.6/62.2 had the best average. Mixed 79.7/67.1/61.4 was worst among math-including runs. Math-only 83.1/68.6/61.3 was chosen for breadth — [2601.02346](https://arxiv.org/abs/2601.02346).
  - Magistral, transfer from one domain: math-only RL raised LCB by +15.6, and code-only raised AIME24 by +17.5 — [2506.10910](https://arxiv.org/abs/2506.10910).
  - AceReason: math→code→math was "slightly more effective and efficient" than math 8K→32K followed by code. Math RL alone raised LCB v5 by +6.8 (7B) — [2505.16400](https://arxiv.org/abs/2505.16400).
  - Nemotron-Cascade: sequential general→specialized ordering. RLHF→IF beat IF→RLHF ("much worse") — [2512.13607](https://arxiv.org/abs/2512.13607).
  - Contradiction: Nemotron 3 Nano and Super report that "single environment training often results in un-recoverable degradation" and train all environments jointly — [2512.20848](https://arxiv.org/abs/2512.20848), [2604.12374](https://arxiv.org/abs/2604.12374).
  - OLMo 2 13B needed extra GSM8K-only and MATH-only passes after mixed training underperformed — [2501.00656](https://arxiv.org/abs/2501.00656).

  **Length staging**
  - Positive:
    - 8K→16K→24K beat 16K→24K and direct 24K — [AceReason 1.0](https://arxiv.org/abs/2505.16400).
    - Skipping the 8K stage is "suboptimal" — [AceReason 1.1](https://arxiv.org/abs/2506.13284).
    - DeepScaleR reports 33→38→43 (sources disagree on intermediates) — [secondary](https://together.ai/blog/deepcoder).
    - Magistral uses 16K→24K→32K — [2506.10910](https://arxiv.org/abs/2506.10910).
    - Nemotron-Cascade uses 24K→32K→40K, with hard AIME 30→40% at 40K — [2512.13607](https://arxiv.org/abs/2512.13607).
  - Negative:
    - 16K→32K "failed to match even the baseline SFT model" — [K2-Think](https://arxiv.org/abs/2509.07604).
    - 24K→40K underperformed a direct 40K start on Qwen3-4B — [Polaris](https://hkunlp.github.io/blog/2025/Polaris/).
    - The difference is the starting point. Both negative cases start from models already producing long chains (an SFT at 32K, Qwen3-4B at 32K+).
  - ProRL kept 8K "sufficient" for most of training, unlike DeepScaleR — [2505.24864](https://arxiv.org/abs/2505.24864).

  **Prolonged training and rollout scaling**
  - Olmo 3.1 went from 750 to 2,300 steps: +4 AIME, +20 IFBench, −5 AlpacaEval — [2512.13961](https://arxiv.org/abs/2512.13961).
  - BroRL's continued-training table is in the per-report section — [2510.01180](https://arxiv.org/abs/2510.01180).
  - RL from SFT vs base on K2-Think: about 5% vs about 40% AIME24 gain — [2509.07604](https://arxiv.org/abs/2509.07604).

  ### Inferences
  - The domain-ordering results conflict partly because the regimes differ. Falcon-H1R and Magistral are short math/code runs where mixing gave no benefit. Nemotron 3 runs more than 20 environments, including chat and safety, where sequential training caused regressions.
  - For a single-task Countdown setup, the relevant evidence is the difficulty-curriculum material, not domain ordering.

  ### Gaps
  - No report gives a multi-seed curriculum-vs-random comparison. The Gaussian-curriculum ablations (Llama-Nemotron, Nemotron 3) are plots without numbers or variance.

  ## Key Question 3: Synthetic problem and environment generation, and self-play

  ### Takeaway
  Generation in these reports is mostly offline and open-loop: procedural generators, LLM-rewritten problems, synthesized tests, and rubrics. Only ZAYA1 closes the loop by setting generator difficulty from the policy's pass rate. Only Nemotron 3 Super adversarially mines prompts against a checkpoint. No report trains a problem proposer.

  ### Cited Findings
  - **Procedural generators as RL data**:
    - Reasoning Gym, 37K instances over 96 tasks including Countdown — [ProRL](https://arxiv.org/abs/2505.24864).
    - SynLogic, 11.6K over 29 tasks — [INTELLECT-3](https://arxiv.org/abs/2512.16144).
    - RLVE-Gym, 400 adaptive generators — [ZAYA1](https://arxiv.org/abs/2605.05365).
    - Programmatic logic and counterfactual puzzles — [ORZ](https://arxiv.org/abs/2503.24290).
    - Programmatic SYNTHETIC-2 tasks — [blog](https://www.primeintellect.ai/blog/synthetic-2).
  - **Closed-loop difficulty over generators**: the ZAYA1 IRT/Thompson controller targets p = 0.5 per environment, with stale-difficulty protection and environment-balancing weights — [2605.05365](https://arxiv.org/abs/2605.05365). It changes RLVE's scheduler with "a tighter bound on the difficulty d" and by allowing regressions — [2605.05365](https://arxiv.org/abs/2605.05365).
  - **LLM-generated tasks and checks**:
    - Code test synthesis, keeping solutions with more than 80% test pass — [OLMo 3](https://arxiv.org/abs/2512.13961).
    - Tests regenerated or corrected by agreement — [Magistral](https://arxiv.org/abs/2506.10910).
    - Seed rewriting into verifiable problems — [Phi-4-reasoning](https://arxiv.org/abs/2504.21318).
    - Synthetic math from seed prompts — [Command A](https://arxiv.org/abs/2504.00698).
    - Persona IF constraints — [Tülu 3](https://arxiv.org/abs/2411.15124).
    - 1 to 10-instruction IF prompts — [Llama-Nemotron](https://arxiv.org/abs/2505.00949).
    - JSON-schema and document pairs — [Nemotron 3 Nano](https://arxiv.org/abs/2512.20848).
    - Atomic rubrics for an LLM judge — [Ministral 3](https://arxiv.org/abs/2601.08584).
  - **Adversarial mining**: iterative PAIR attacks on an early SFT checkpoint seed the jailbreak RL environment — [Nemotron 3 Super](https://arxiv.org/abs/2604.12374).
  - **Environment ecosystems** (released): NeMo Gym ([Nemotron 3 Nano blog](https://huggingface.co/blog/nvidia/nemotron-3-nano-efficient-open-intelligent-models)), the Environments Hub and verifiers ([INTELLECT-3](https://arxiv.org/abs/2512.16144)), and Atropos ([Hermes 4](https://arxiv.org/abs/2508.18255)).

  ### Inferences
  - For goal-proposal research, these reports supply infrastructure and difficulty controllers, not proposer-learning evidence. The census rows for SPADE, Frontier Learning and RLVE remain the relevant generation-in-the-loop results.

  ### Gaps
  - No report compares procedural-generator RL to fixed-pool RL at matched compute. ProRL and INTELLECT-3 mix them without ablation.

  ## Key Question 4: Reported pitfalls, including stale filters and reference resets

  ### Takeaway
  Three pitfalls recur. Filters go stale as the policy improves. All-fail prompts are often broken labels or tests. Prolonged training plateaus or needs resets. Several reports describe a concrete fix for each.

  ### Cited Findings
  **Stale filters, with fixes**
  - A weak grader discards genuinely hard problems as unsolvable. Fix: re-grade with an RL-improved model — [Magistral](https://arxiv.org/abs/2506.10910).
  - The code pool's difficulty "revealed a significant shift" after math RL. Fix: re-profile — [Falcon-H1R](https://arxiv.org/abs/2601.02346).
  - Re-profile and rebuild the curriculum at plateaus — [Nemotron 3 Nano](https://arxiv.org/abs/2512.20848).
  - Re-filter between stages, "progressively raising the difficulty floor" — [ZAYA1](https://arxiv.org/abs/2605.05365).
  - Drop accuracy above 0.9 at the end of each stage, to stop drift toward a J shape — [Polaris](https://hkunlp.github.io/blog/2025/Polaris/).
  - Epoch-wise filtering with re-admission, because "the policy may forget how to solve them" — [Nemotron-Cascade](https://arxiv.org/abs/2512.13607).
  - The 32B model reused a 7B-derived filter, with active sampling compensating — [OLMo 3](https://arxiv.org/abs/2512.13961).
  - Online pass-rate updates are restricted to the current difficulty "to prevent stale difficulties" — [ZAYA1](https://arxiv.org/abs/2605.05365).

  **Broken all-fail prompts and noisy verifiers**
  - More than half of pass-rate-0 prompts were unverifiable or wrong — [Light-R1](https://arxiv.org/abs/2503.10460).
  - Majority-disagrees-with-label removal — [Magistral](https://arxiv.org/abs/2506.10910), and majority frequency ≥ 4/8 removal — [Falcon-H1R](https://arxiv.org/abs/2601.02346).
  - R1-unsolvable problems "exhibit ambiguity or OCR-related errors" — [AceReason 1.0](https://arxiv.org/abs/2505.16400).
  - False-negative code tests stall training. False-positive (weak) tests cause a mid-training drop — [AceReason 1.0](https://arxiv.org/abs/2505.16400).
  - Rule-based math gives "non-negligible" false negatives, so an LLM judge re-checks — [INTELLECT-3](https://arxiv.org/abs/2512.16144).
  - Plateaus trace to too-easy, impossible, or verifier-artifact prompts — [ZAYA1](https://arxiv.org/abs/2605.05365).

  **Prolonged training**
  - Hard resets of reference and optimizer when validation stagnates. The authors flag complexity and possible "inconsistent results" — [ProRL](https://arxiv.org/abs/2505.24864).
  - Periodic reference resets plus a scheduled length penalty — [ProRL v2](https://developer.nvidia.com/blog/scaling-llm-reinforcement-learning-with-prolonged-training-using-prorl-v2).
  - ProRL v2 plateaued at 3,000 steps. More steps at N = 16 degraded Reasoning Gym from 62.10 to 61.45 — [BroRL](https://arxiv.org/abs/2510.01180).
  - Phi-4-reasoning-plus saw no gain after about 90 steps from a strong SFT start — [2504.21318](https://arxiv.org/abs/2504.21318).
  - K2-Think plateaued early from SFT — [2509.07604](https://arxiv.org/abs/2509.07604).

  **Other**
  - SFT and DPO "over-constrain" exploration for online RL — [Llama 4](https://ai.meta.com/blog/llama-4-multimodal-intelligence/).
  - DAPO degraded cons@16 for a 3.8B model, and intra-group length variance destabilized training — [Phi-4-mini-reasoning](https://arxiv.org/abs/2504.21233).
  - GSPO collapse under high off-policyness — [INTELLECT-3](https://arxiv.org/abs/2512.16144).
  - Chinese-language data reduced stability — [ORZ](https://arxiv.org/abs/2503.24290).
  - IFEval over-optimization at low KL — [Tülu 3](https://arxiv.org/abs/2411.15124).
  - Science RL with an LLM judge gave no GPQA gain — [Falcon-H1R](https://arxiv.org/abs/2601.02346).

  ### Inferences
  - ProRL's resets matter only when a KL penalty is on. Reports that drop KL (OLMo 3, Polaris, DeepCoder, Nemotron-Cascade code) do not need them. For runs without KL, BroRL's evidence suggests widening rollouts at a plateau is the more direct lever.

  ### Gaps
  - No ablation isolates the effect of reference resets, in ProRL or in the third-party work I searched.

  ## Key Question 5: Reproducibility (data, filtering code, configs) and replication status

  ### Takeaway
  Data and training code are released for most of the detailed reports. Filtering code and per-prompt pass-rate annotations are released less often. Independent replication is rare and mostly indirect, through other labs reusing datasets and recipes.

  ### Cited Findings
  - Released datasets and/or RL code:
    - OLMo 3: Dolci-Think-RL, Dolci RL-Zero, Open Instruct, and W&B logs — [2512.13961](https://arxiv.org/abs/2512.13961).
    - Nemotron 3 Nano: RL datasets, NeMo Gym, NeMo RL — [2512.20848](https://arxiv.org/abs/2512.20848).
    - Nemotron-Cascade: models and data — [2512.13607](https://arxiv.org/abs/2512.13607).
    - INTELLECT-3: prime-rl and all environments — [2512.16144](https://arxiv.org/abs/2512.16144).
    - Polaris: 53K data and code — [blog](https://hkunlp.github.io/blog/2025/Polaris/).
    - DeepScaleR: scripts and W&B logs — [secondary](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview).
    - AceReason 1.1: data on Hugging Face — [2506.13284](https://arxiv.org/abs/2506.13284).
  - Reuse as indirect replication:
    - OLMo 3 trains on ORZ, DAPO, AceReason-Math, Polaris (Instruct) and SYNTHETIC-2 prompts — [2512.13961](https://arxiv.org/abs/2512.13961).
    - INTELLECT-3 reuses AceReason, DAPO, ORZ-Hard and Skywork-OR1 — [2512.16144](https://arxiv.org/abs/2512.16144).
    - Nemotron-Cascade reuses the AceReason recipe — [2512.13607](https://arxiv.org/abs/2512.13607).
    - Falcon-H1R adopts Polaris's mirrored-J target — [2601.02346](https://arxiv.org/abs/2601.02346).
    - ZAYA1 adopts RLVE with a modified scheduler — [2605.05365](https://arxiv.org/abs/2605.05365).
  - Failed or contradicting replications:
    - Light-R1 could not reproduce the DeepScaleR recipe at 14B — [2503.10460](https://arxiv.org/abs/2503.10460).
    - K2-Think and Polaris contradict the benefit of length staging from short budgets — [2509.07604](https://arxiv.org/abs/2509.07604), [blog](https://hkunlp.github.io/blog/2025/Polaris/).
    - INTELLECT-2's asynchronous runs matched DeepScaleR's reward curves — [2505.07291](https://arxiv.org/abs/2505.07291).
    - A community DeepScaleR reproduction gave 40.4 vs 43.1 — [secondary](https://good23hfaccelerating.pages.dev/junnyu/DeepScaleR-1.5B-Preview-Reproduce).

  ### Inferences
  - Pass-rate annotations depend on the model and temperature. Released annotations (SYNTHETIC-2, INTELLECT-3 environments, Guru's Qwen-30B rates) need re-estimation for a Qwen3-0.6B to 4B policy, as Motif-2 did after using Guru's rates only as a prefilter.

  ### Gaps
  - I did not verify that the filtering scripts themselves (as opposed to filtered datasets) are in the OLMo 3, Nemotron or Polaris repositories.

  ## Key Question 6: What is portable to GRPO or PPO on Tunix with vLLM, Countdown and small Qwen3

  ### Takeaway
  The most portable pieces are a pass-rate filter at the training temperature, batch refill to a full non-zero-advantage batch, epoch-wise re-filtering with small re-admission probabilities, and, because Countdown has a difficulty knob, a ZAYA1-style closed-loop difficulty controller. Length staging and domain ordering have mixed or irrelevant evidence for this setup.

  ### Cited Findings
  - **Offline filter**:
    - 8 samples per prompt at the RL temperature from the starting checkpoint, dropping pass rate above 62.5% — [OLMo 3](https://arxiv.org/abs/2512.13961).
    - Or the band 1/8 to 4/8 — [INTELLECT-2](https://arxiv.org/abs/2505.07291).
    - OLMo 3 explicitly matched the sampling temperature to RL training — [2512.13961](https://arxiv.org/abs/2512.13961).
  - **Online refill**: active sampling — [OLMo 3](https://arxiv.org/abs/2512.13961). Backfill with a bounded, periodically refreshed cache, about 30% fewer generations — [Falcon-H1R](https://arxiv.org/abs/2601.02346).
  - **Epoch-wise filtering with re-admission** (hard 10%, easy 1%) — [Nemotron-Cascade](https://arxiv.org/abs/2512.13607).
  - **Gaussian scheduled target over pass rate**, mean falling linearly, re-profiled at plateaus — [Nemotron 3 Nano](https://arxiv.org/abs/2512.20848).
  - **Closed-loop difficulty for parameterized generators**: logistic pass-rate model, Thompson posterior, p_target = 0.5 ± 0.25, move up when the group pass rate exceeds 0.7, move down at 0 — [ZAYA1](https://arxiv.org/abs/2605.05365).
  - **PPO-specific**:
    - Value initialized from a general RM helped — [Tülu 3](https://arxiv.org/abs/2411.15124).
    - Vanilla PPO with GAE λ = γ = 1 and no KL was stable at scale — [ORZ](https://arxiv.org/abs/2503.24290).
    - ORZ still removed extreme pass rates — [2503.24290](https://arxiv.org/abs/2503.24290).
  - **Small-model cautions**:
    - DAPO-style oversampling failed at 3.8B. Length-uniform prompt selection and temperature annealing helped — [Phi-4-mini-reasoning](https://arxiv.org/abs/2504.21233).
    - Gains concentrate where the base model is weak — [ProRL](https://arxiv.org/abs/2505.24864).
    - Countdown is in ProRL's training mix, but per-task gains are not broken out in the sections I read — [2505.24864](https://arxiv.org/abs/2505.24864).

  ### Inferences
  - For GRPO on Countdown with Qwen3-0.6B to 4B:
    - Filter or generate so groups of 8 to 16 have mixed outcomes.
    - Refill batches instead of shrinking them.
    - Raise the number count or target range when the group pass rate exceeds about 0.7.
    - Lower them at 0.
    - Re-estimate after each stage, since filters go stale.
  - For PPO with a learned critic, all-fail groups still produce nonzero advantages. The zero-advantage argument behind refill does not apply directly, though compute waste on all-pass prompts still does. ORZ is the only PPO report here that filters, and it does not ablate the filter.
  - Countdown solutions are short, so length staging (AceReason, DeepScaleR) is probably irrelevant unless Qwen3 thinking mode is on. Then K2-Think and Polaris suggest not cutting below the model's natural length.

  ### Gaps
  - No report in this set trains a sub-4B Qwen3 model with a curriculum ablation on a puzzle task. The census rows (InSight, KGPS, Frontier Learning, E2H) remain the relevant small-model Countdown evidence.
