"""WebShop self-play (tools/webshop_selfplay.py) on Tunix, installed by tools/tunix_run.py when WEBSHOP_ARGS is set
(scripts/tunix/webshop.sh). Single-host mode with sequence packing only.

Tunix's GRPO pipeline keeps everything it already does for the other tasks: model loading, LoRA, the merged-weight
sync to vLLM, sequence packing and the clipped policy loss. Only the source of each step's training batch changes:
instead of generating completions for the dataset's prompts, a step runs one self-play iteration (evaluation when
due, exploration, practice, hindsight relabeling, imitation) with Tunix's own vLLM engine against the WebShop server
(tools/webshop_remote.py, $WEBSHOP_SOCKET), and trains on its per-turn samples:
  - a policy-gradient sample's advantage is its trajectory's group-normalised reward; an imitation sample's is the
    imitation coefficient (with the ratio at 1 its gradient is coef * the gradient of the log-likelihood);
  - the PPO reference is the trainer's log-probs before the update (Tunix's anchor policy), which is also the right
    reference for relabeled samples, whose rollout log-probs were under another instruction;
  - the samples are shuffled and returned as one batch, which the packer splits into --minibatches minibatches, one
    optimizer step each (one batch per step keeps Tunix's two-slot data queue from blocking the rollout thread);
  - samples whose prompt exceeds rollout_config.max_prompt_length (hindsight or imitation samples rebuilt under a
    longer instruction) are dropped and counted.
The dataset here (create_dataset) only paces Tunix's loop: one placeholder prompt per step, plus one for the final
evaluation, which trains nothing.
"""
import argparse
import os
import shlex
import time

import jax.numpy as jnp
import numpy as np
from tunix.rl import rl_cluster
from tunix.rl import utils as rl_utils
from tunix.rl.common import TrainExample
from tunix.rl.grpo import grpo_learner

from webshop_remote import RemoteWebShop
from webshop_selfplay import SelfPlay, add_selfplay_args

FLASH_BLOCK = 256  # model_config.flash_attention_block_size (configs/tunix/grpo.yaml): padded lengths must divide by it


def parse_args():
    parser = argparse.ArgumentParser()
    add_selfplay_args(parser)
    parser.add_argument('--minibatches', type=int, required=True, help='optimizer steps per self-play iteration')
    parser.add_argument('--reference-micro-batch', type=int, required=True, help='rows per reference log-prob pass')
    return parser.parse_args(shlex.split(os.environ['WEBSHOP_ARGS']))


def create_dataset():
    """One placeholder prompt per step: iterations + 1 steps (the last one only runs the final evaluation)."""
    import grain
    return grain.MapDataset.source([{'prompts': 'webshop self-play step'}] * (parse_args().iterations + 1))


def train_example(engine, samples, rng, reference_micro_batch):
    """Samples as one shuffled batch of left-padded prompts and right-padded completions, with the trainer's reference
    log-probs. Completions are padded to the rollout cap and prompts to the shortest width that keeps the total a
    multiple of the flash-attention block, so the reference pass compiles once per width bucket, not once per step."""
    config = engine.get_rollout_config(rl_cluster.Mode.TRAIN)
    pad, completion_width = engine.rollout.pad_id(), config.max_tokens_to_generate
    fitting = [s for s in samples if s.mask.index(True) <= config.max_prompt_length]
    dropped = len(samples) - len(fitting)
    samples = rng.sample(fitting, len(fitting))
    if not samples:
        return None, {'train/dropped_long_samples': dropped}
    starts = [sample.mask.index(True) for sample in samples]  # a sample is a prompt followed by the trained response
    prompt_width = -(-(max(starts) + completion_width) // FLASH_BLOCK) * FLASH_BLOCK - completion_width
    prompts, completions, advantages = [], [], []
    for sample, start in zip(samples, starts):
        prompt, completion = sample.ids[:start], sample.ids[start:]
        prompts.append([pad] * (prompt_width - len(prompt)) + prompt)
        completions.append(completion + [pad] * (completion_width - len(completion)))
        advantages.append(sample.imitation_coef if sample.imitation_coef > 0 else sample.advantage)
    prompt_ids, completion_ids = np.array(prompts, np.int32), np.array(completions, np.int32)
    # Pad the row count to whole micro-batches (repeating row 0) so the log-prob pass keeps one compiled shape.
    rows = np.arange(-(-len(samples) // reference_micro_batch) * reference_micro_batch) % len(samples)
    logps = np.asarray(engine.get_actor_per_token_logps(
        jnp.asarray(prompt_ids[rows]), jnp.asarray(completion_ids[rows]), pad_id=pad, eos_id=engine.rollout.eos_id(),
        micro_batch_size=reference_micro_batch))[:len(samples)]

    pairs = [(logps[i, :sum(s.mask)], np.array([lp for lp, m in zip(s.behaviour_logprobs, s.mask) if m]))
             for i, s in enumerate(samples) if s.behaviour_logprobs is not None and s.imitation_coef == 0]
    reference = np.concatenate([r for r, _ in pairs]) if pairs else np.zeros(0)
    behaviour = np.concatenate([b for _, b in pairs]) if pairs else np.zeros(0)
    finite = np.isfinite(reference) & np.isfinite(behaviour)
    example = TrainExample(
        prompt_ids=jnp.asarray(prompt_ids), prompt_mask=jnp.asarray(prompt_ids != pad),
        completion_ids=jnp.asarray(completion_ids), completion_mask=jnp.asarray(completion_ids != pad),
        advantages=jnp.asarray(np.array(advantages, np.float32)), ref_per_token_logps=None,
        old_per_token_logps=jnp.asarray(logps))
    metrics = {'train/rollout_logprob_gap': float(np.abs(reference - behaviour)[finite].mean()) if finite.any() else 0.0,
               'train/nonfinite_reference_logprobs': float((~np.isfinite(reference)).mean()) if pairs else 0.0,
               'train/nonfinite_rollout_logprobs': float((~np.isfinite(behaviour)).mean()) if pairs else 0.0,
               'train/prompt_width': prompt_width, 'train/dropped_long_samples': dropped}
    return example, metrics


def install():
    args = parse_args()
    if os.environ.get('PACK') != '1' or os.environ.get('SINGLE_HOST') != '1':
        raise ValueError('webshop_tunix needs sequence packing (PACK=1) and single-host mode (HOST_MODE=single)')
    state = {'iteration': 0, 'last_step': None}
    orig_process = grpo_learner.GRPOLearner._process_accumulated_batches  # pylint: disable=protected-access

    def process_selfplay(self, micro_batches, micro_batch_sizes, mode):
        if mode != rl_cluster.Mode.TRAIN:
            return orig_process(self, micro_batches, micro_batch_sizes, mode)
        if not micro_batches:  # Tunix's end-of-step flush of an already processed batch
            return []
        if 'selfplay' not in state:  # needs the learner's vLLM engine, which exists only now
            llm = self.rl_engine.rollout._sampler.llm  # pylint: disable=protected-access
            state['selfplay'] = SelfPlay(args, RemoteWebShop(os.environ['WEBSHOP_SOCKET']), llm)
        selfplay, iteration = state['selfplay'], state['iteration']
        metrics = {'iteration': iteration}
        if state['last_step'] is not None:  # the previous step's training and weight sync ran in between
            metrics['time/previous_step'] = time.time() - state['last_step']
        state['last_step'] = time.time()
        state['iteration'] += 1
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            metrics.update(selfplay.evaluate(iteration))
        if iteration == args.iterations:
            selfplay.log(metrics)
            return []
        samples, collected = selfplay.collect(iteration)
        metrics.update(collected)
        example = None
        if samples:
            start = time.time()
            example, trained = train_example(self.rl_engine, samples, selfplay.rng, args.reference_micro_batch)
            metrics.update(trained)
            metrics['time/reference_logps'] = time.time() - start
        selfplay.log(metrics)
        return [] if example is None else [example]

    grpo_learner.GRPOLearner._process_accumulated_batches = process_selfplay  # pylint: disable=protected-access

    # Tunix ends an optimizer update every mini_batch_size * num_generations packed sequences; a self-play step has a
    # variable number of (already shuffled) samples, split here into --minibatches updates.
    orig_pack = rl_utils.pack_sequences

    def pack_per_minibatch(item_iterator, max_token_budget, sequences_per_update, **kwargs):  # pylint: disable=unused-argument
        for item_list in item_iterator:
            for example in item_list:
                for rows in np.array_split(np.arange(example.prompt_ids.shape[0]), args.minibatches):
                    if len(rows):
                        minibatch = rl_utils.get_batch_slice(example, slice(rows[0], rows[-1] + 1))
                        yield from orig_pack(iter([[minibatch]]), max_token_budget, sequences_per_update=len(rows),
                                             **kwargs)

    rl_utils.pack_sequences = pack_per_minibatch
