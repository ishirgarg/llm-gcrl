"""Unsupervised goal-reaching RL on WebShop: one policy explores and buys things, its purchases become goals, and the
same policy practises reaching them.

Each iteration:
  1. explore: the policy (explorer instruction) shops freely and buys something; each purchase becomes a goal
     (product type, visible attributes, chosen options, price ceiling) that it satisfies exactly.
  2. select: practice goals are drawn from the archive of all achieved goals (Skew-Fit / MEGA weighting).
  3. practise: the policy (goal as instruction) attempts each goal group_size times, scored by WebShop's reward.
  4. learn: GRPO on the attempts; hindsight relabeling of weak groups to a purchase one member actually made;
     imitation of the explorer's trajectory for goals no attempt fully reached (Alice behavioural cloning).
--goal-source human replaces steps 1-2 with WebShop's human training goals (the supervised reference).
Evaluation uses held-out human goals and goals built from uniformly random catalogue products (how much of the store
the agent can reach), neither of which enters training.

SelfPlay runs steps 1-3 and builds the training samples; the backend trains on them. main() here is the GPU backend
(vLLM rollouts with a LoRA adapter, tools/lora_policy.py); tools/webshop_tunix.py is the TPU backend (Tunix).

Usage: python tools/webshop_selfplay.py --help (scripts/gpu/webshop_selfplay.sh sets every flag).
"""
import argparse
import json
import os
import random
import shutil
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_rollout import ChatFormat, Sample, Trajectory, run_episodes  # noqa: E402
from goal_archive import GoalArchive  # noqa: E402
from webshop_env import parse_action  # noqa: E402

# A one-line thought before the action: without it Qwen3-1.7B (thinking off) mostly repeats the first listed action.
SYSTEM_PROMPT = ('You are an agent using an online shopping website. Each turn you see the current page and the '
                 "actions available on it. Reply with two lines: first 'Thought:' and one short sentence about what to "
                 "do next, then 'Action:' followed by exactly one action, either search[your query] or click[element] "
                 'with the element copied exactly from the available actions.')
EXPLORER_INSTRUCTION = ('There is no specific task. Explore the store: search for any kind of product you like, look '
                        'at a few products, then buy one of them (choose its options first if it has any).')
BUY_ACTION = 'click[buy now]'


def add_selfplay_args(parser):
    """Flags of the self-play loop itself, shared by every backend."""
    add = parser.add_argument
    add('--run-dir', required=True)
    add('--seed', type=int, required=True)
    add('--iterations', type=int, required=True)
    add('--goal-source', choices=['selfplay', 'human'], required=True)
    add('--explore-episodes', type=int, required=True)
    add('--goals-per-iteration', type=int, required=True)
    add('--group-size', type=int, required=True)
    add('--max-goal-attributes', type=int, required=True)
    add('--novelty-hint', type=int, required=True, help='list the most-bought product types in the explorer prompt')
    add('--skew-alpha', type=float, required=True)
    add('--achievability', type=int, required=True)
    add('--her', type=int, required=True)
    add('--her-max-group-mean', type=float, required=True, help='relabel only groups whose mean reward is below this')
    add('--her-coef', type=float, required=True, help="scale of the relabeled samples' advantages")
    add('--imitation-coef', type=float, required=True, help='0 disables imitation of the explorer (ABC)')
    add('--max-turns', type=int, required=True)
    add('--max-context', type=int, required=True, help='prompt + response tokens per turn')
    add('--max-action-tokens', type=int, required=True)
    add('--max-observation-chars', type=int, required=True)
    add('--temperature', type=float, required=True)
    add('--tis-cap', type=float, required=True,
        help='truncation of the per-token importance weight min(pi_trainer / pi_rollout, cap) (TIS)')
    add('--eval-every', type=int, required=True)
    add('--eval-goals', type=int, required=True, help='human dev goals (indices 500+) per evaluation')
    add('--random-product-goals', type=int, required=True,
        help='evaluation goals built from uniformly random products; their products never become training goals')


def parse_gpu_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_selfplay_args(parser)
    add = parser.add_argument
    add('--webshop-dir', required=True)
    add('--num-products', type=int, required=True, help='1000 (small catalogue) or 0 for the full catalogue')
    add('--model', required=True)
    add('--dtype', required=True, help='float16 on GPUs without bf16 (e.g. Turing), else bfloat16')
    add('--trainer-device', required=True)
    add('--vllm-memory', type=float, required=True)
    add('--lora-rank', type=int, required=True)
    add('--lora-alpha', type=float, required=True)
    add('--learning-rate', type=float, required=True)
    add('--minibatches', type=int, required=True)
    add('--clip-eps', type=float, required=True)
    add('--dual-clip', type=float, required=True, help='bound on the loss of negative-advantage tokens (dual-clip PPO)')
    add('--max-grad-norm', type=float, required=True)
    add('--micro-batch-tokens', type=int, required=True)
    return parser.parse_args()


class SelfPlay:
    """The self-play loop over a WebShop (local, or tools/webshop_remote.py) and a vLLM engine."""

    def __init__(self, args, webshop, llm):
        from vllm import SamplingParams
        self.args, self.webshop, self.llm = args, webshop, llm
        self.rng = random.Random(args.seed)
        if os.path.exists(os.path.join(args.run_dir, 'metrics.jsonl')):
            raise FileExistsError(f'{args.run_dir} already holds a run; runs are not resumable, pick a new name')
        os.makedirs(os.path.join(args.run_dir, 'samples'))
        self.chat = ChatFormat(llm.get_tokenizer(), SYSTEM_PROMPT, args.max_observation_chars)
        # logprobs=1 rather than 0 (just the sampled token): TPU vLLM returns non-finite values for 0, as Tunix notes.
        self.sampling = SamplingParams(temperature=args.temperature, max_tokens=args.max_action_tokens, logprobs=1)
        self.greedy = SamplingParams(temperature=0.0, max_tokens=args.max_action_tokens, logprobs=1)
        self.lora_request = None  # a LoRA backend points this at its latest adapter
        self.archive = GoalArchive(args.skew_alpha, bool(args.achievability))
        self.explorer_demos = {}  # id(goal) -> turns of the explorer trajectory whose purchase defined it
        self.human_train = webshop.human_goals(1500, webshop.num_human_goals())
        self.human_dev = webshop.human_goals(500, 500 + args.eval_goals)
        if len(self.human_dev) < args.eval_goals or len(self.human_train) < args.goals_per_iteration:
            raise ValueError(f'{webshop.num_human_goals()} human goals are too few for the standard splits '
                             '(dev 500+, train 1500+); use the full catalogue')
        # A fixed seed, not args.seed: runs with different training seeds evaluate on the same goals.
        self.product_goals = webshop.random_product_goals(args.random_product_goals, args.max_goal_attributes, 1)
        self.heldout_asins = {g['asin'] for g in self.product_goals}
        self.metrics_file = open(os.path.join(args.run_dir, 'metrics.jsonl'), 'a')

    def rollout(self, instructions, sampling, force_final_action):
        trajectories = [Trajectory(instruction, self.webshop.new_episode()) for instruction in instructions]
        return run_episodes(self.llm, sampling, self.lora_request, self.chat, trajectories, parse_action,
                            self.args.max_turns, self.args.max_context, force_final_action)

    def explorer_instruction(self):
        if not self.args.novelty_hint or not self.archive.goals:
            return EXPLORER_INSTRUCTION
        common = sorted(self.archive.goals, key=lambda k: -len(self.archive.goals[k]))[:5]
        return EXPLORER_INSTRUCTION + ' Product types already explored a lot (prefer something else): ' + \
            ', '.join(common) + '.'

    def goal_from_purchase(self, purchase):
        return self.webshop.goal_from_purchase(purchase, self.rng.randint(1, self.args.max_goal_attributes),
                                               self.rng.getrandbits(32))

    def explore(self, count):
        """Explorer episodes and the goals their purchases define (None where no goal could be built)."""
        trajectories = self.rollout([self.explorer_instruction()] * count, self.sampling, BUY_ACTION)
        goals = [None if t.episode.purchase is None else self.goal_from_purchase(t.episode.purchase)
                 for t in trajectories]
        return trajectories, goals

    def score(self, trajectory, goal):
        purchase = trajectory.episode.purchase
        return 0.0 if purchase is None else self.webshop.score(purchase, goal)

    def policy_gradient_samples(self, group, goal, rewards, relabeled):
        """One sample per sampled turn, carrying its trajectory's group-normalised advantage (times --her-coef if
        relabeled). Groups with no reward variance carry no signal and are dropped.

        relabeled: the goal is not the one the group was sampled under. The samples keep the rollout logprobs (under
        the original goal), so the trainer's importance weight min(pi(y | new goal) / pi_rollout(y | goal), cap) also
        corrects for the change of goal.
        """
        if len(set(rewards)) < 2:
            return []
        mean, std = statistics.mean(rewards), statistics.pstdev(rewards)
        scale = self.args.her_coef if relabeled else 1.0
        samples = []
        for trajectory, reward in zip(group, rewards):
            advantage = scale * (reward - mean) / (std + 1e-6)
            for ids, mask, behaviour in self.chat.samples(goal['instruction_text'], trajectory.turns,
                                                          include_forced=False):
                samples.append(Sample(ids, mask, behaviour, advantage, 0.0, relabeled))
        return samples

    def hindsight_goal(self, group):
        """A goal built from one purchase made in the group (shared by the whole group), or None."""
        purchases = [t.episode.purchase for t in group
                     if t.episode.purchase is not None and t.episode.purchase['asin'] not in self.heldout_asins]
        return self.goal_from_purchase(self.rng.choice(purchases)) if purchases else None

    def imitation_samples(self, explorer_turns, goal):
        return [Sample(ids, mask, behaviour, 0.0, self.args.imitation_coef, True)
                for ids, mask, behaviour in self.chat.samples(goal['instruction_text'], explorer_turns,
                                                              include_forced=True)]

    def evaluate(self, iteration):
        start = time.time()
        human = self.rollout([g['instruction_text'] for g in self.human_dev], self.greedy, None)
        human_scores = [self.score(t, g) for t, g in zip(human, self.human_dev)]
        self.dump(iteration, 'eval_human', human[:6], self.human_dev[:6], human_scores[:6])
        products = self.rollout([g['instruction_text'] for g in self.product_goals], self.greedy, None)
        product_scores = [self.score(t, g) for t, g in zip(products, self.product_goals)]
        self.dump(iteration, 'eval_random_product', products[:6], self.product_goals[:6], product_scores[:6])
        return {'eval/human_score': statistics.mean(human_scores),
                'eval/human_success': statistics.mean(s == 1.0 for s in human_scores),
                'eval/human_purchase_rate': statistics.mean(t.episode.purchase is not None for t in human),
                'eval/random_product_score': statistics.mean(product_scores),
                'eval/random_product_success': statistics.mean(s == 1.0 for s in product_scores),
                'time/eval': time.time() - start}

    def dump(self, iteration, name, trajectories, goals, scores):
        path = os.path.join(self.args.run_dir, 'samples', f'iter{iteration:04d}_{name}.txt')
        with open(path, 'w') as f:
            for trajectory, goal, score in zip(trajectories, goals, scores):
                f.write(f'=== instruction: {trajectory.instruction}\n')
                if goal is not None:
                    f.write(f"goal: query={goal['query']!r} attributes={goal['attributes']} "
                            f"options={goal['goal_options']} price<{goal['price_upper']}\n")
                for i, turn in enumerate(trajectory.turns):
                    raw = self.chat.tokenizer.decode(turn.response_ids, skip_special_tokens=True).strip()
                    tag = 'forced' if turn.forced else ('valid' if turn.valid else 'INVALID')
                    f.write(f'--- turn {i} page:\n{turn.observation[:600]}\n>>> {raw!r} [{tag}]\n')
                purchase = trajectory.episode.purchase
                if purchase is not None:
                    f.write(f"PURCHASED {purchase['asin']} {purchase['title'][:100]!r} options={purchase['options']} "
                            f"price={purchase['price']:.2f}\n")
                f.write(f'score={score}\n\n')

    def collect(self, iteration):
        """One iteration's exploration and practice: (training samples, metrics)."""
        args, metrics = self.args, {}
        start = time.time()
        if args.goal_source == 'selfplay':
            explorers, goals = self.explore(args.explore_episodes)
            known_bins = set(self.archive.goals)
            for trajectory, goal in zip(explorers, goals):
                if goal is not None and goal['asin'] not in self.heldout_asins:
                    self.archive.add(goal['query'], goal)
                    if args.imitation_coef > 0:
                        self.explorer_demos[id(goal)] = trajectory.turns
            self.dump(iteration, 'explore', explorers[:6], goals[:6], [None] * 6)
            metrics.update({'explore/purchase_rate': statistics.mean(t.episode.purchase is not None for t in explorers),
                            'explore/forced_purchase_rate': statistics.mean(any(x.forced for x in t.turns)
                                                                            for t in explorers),
                            'explore/goal_rate': statistics.mean(g is not None for g in goals),
                            'explore/distinct_bins': len({g['query'] for g in goals if g is not None}),
                            'explore/heldout_product_goals': sum(g is not None and g['asin'] in self.heldout_asins
                                                                 for g in goals),
                            'archive/new_bins': len(set(self.archive.goals) - known_bins),
                            'archive/goals': self.archive.num_goals(), 'archive/bins': len(self.archive.goals),
                            'archive/entropy': self.archive.entropy()})
            practice = self.archive.sample(args.goals_per_iteration, self.rng)
        else:
            practice = [(g['query'], g) for g in self.rng.sample(self.human_train, args.goals_per_iteration)]
        metrics['time/explore'] = time.time() - start

        start = time.time()
        instructions = [goal['instruction_text'] for _, goal in practice for _ in range(args.group_size)]
        attempts = self.rollout(instructions, self.sampling, None)
        groups = [attempts[i * args.group_size:(i + 1) * args.group_size] for i in range(len(practice))]
        metrics['time/practice'] = time.time() - start

        samples, all_rewards, relabeled, imitated, her_rewards = [], [], 0, 0, []
        for (key, goal), group in zip(practice, groups):
            rewards = [self.score(t, goal) for t in group]
            all_rewards += rewards
            self.archive.record(key, sum(r == 1.0 for r in rewards), len(rewards))
            samples += self.policy_gradient_samples(group, goal, rewards, relabeled=False)
            if args.her and statistics.mean(rewards) < args.her_max_group_mean:
                hindsight = self.hindsight_goal(group)
                if hindsight is not None:
                    hindsight_rewards = [self.score(t, hindsight) for t in group]
                    her_samples = self.policy_gradient_samples(group, hindsight, hindsight_rewards, relabeled=True)
                    relabeled += bool(her_samples)
                    her_rewards += hindsight_rewards
                    samples += her_samples
            if args.imitation_coef > 0 and max(rewards) < 1.0 and id(goal) in self.explorer_demos:
                samples += self.imitation_samples(self.explorer_demos[id(goal)], goal)
                imitated += 1
        self.dump(iteration, 'practice', [g[0] for g in groups[:6]], [g for _, g in practice[:6]],
                  [self.score(g[0], goal) for g, (_, goal) in zip(groups[:6], practice[:6])])
        turns = [turn for t in attempts for turn in t.turns if not turn.forced]
        metrics.update({'practice/score': statistics.mean(all_rewards),
                        'practice/success': statistics.mean(r == 1.0 for r in all_rewards),
                        'practice/purchase_rate': statistics.mean(t.episode.purchase is not None for t in attempts),
                        'practice/invalid_action_rate': statistics.mean(not turn.valid for turn in turns),
                        'practice/turns': statistics.mean(len(t.turns) for t in attempts),
                        'practice/truncated': statistics.mean(t.truncated for t in attempts),
                        'learn/samples': len(samples), 'learn/her_groups': relabeled, 'learn/imitation': imitated,
                        'learn/her_reward': statistics.mean(her_rewards) if her_rewards else 0.0})
        return samples, metrics

    def log(self, metrics):
        print(json.dumps(metrics), flush=True)
        self.metrics_file.write(json.dumps(metrics) + '\n')
        self.metrics_file.flush()


def main():
    args = parse_gpu_args()
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    from lora_policy import LoraPolicy
    from webshop_env import WebShop
    llm = LLM(model=args.model, dtype=args.dtype, enable_lora=True, max_lora_rank=args.lora_rank, max_loras=1,
              gpu_memory_utilization=args.vllm_memory, max_model_len=args.max_context, enable_prefix_caching=True,
              seed=args.seed)
    # WebShop seed 0 for every run (it draws prices and human goals' price ceilings): one environment for all.
    selfplay = SelfPlay(args, WebShop(args.webshop_dir, args.num_products or None, 0), llm)
    policy = LoraPolicy(args.model, args.trainer_device, args.dtype, args.lora_rank, args.lora_alpha,
                        args.learning_rate, args.clip_eps, args.dual_clip, args.max_grad_norm, args.micro_batch_tokens,
                        args.tis_cap)
    adapters = os.path.join(args.run_dir, 'adapters')
    for iteration in range(args.iterations + 1):
        metrics = {'iteration': iteration}
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            metrics.update(selfplay.evaluate(iteration))
        if iteration == args.iterations:
            selfplay.log(metrics)
            break
        samples, collected = selfplay.collect(iteration)
        metrics.update(collected)
        start = time.time()
        if samples:
            metrics.update({f'train/{k}': v for k, v in policy.update(samples, args.minibatches, selfplay.rng).items()})
            path = os.path.join(adapters, f'iter{iteration:04d}')
            policy.save(path)
            selfplay.lora_request = LoRARequest(f'iter{iteration}', iteration + 1, path)
            stale = os.path.join(adapters, f'iter{iteration - 2:04d}')  # keep the current adapter and the one before
            if os.path.exists(stale):
                shutil.rmtree(stale)
        metrics['time/train'] = time.time() - start
        selfplay.log(metrics)


if __name__ == '__main__':
    main()
