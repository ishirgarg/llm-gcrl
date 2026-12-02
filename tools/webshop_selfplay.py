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
Evaluation uses held-out human goals (dev split, periodically; test split, once at the end) and goals built from
uniformly random catalogue products (how much of the store the agent can reach); no evaluation goal is trained on, and
the random products never become training goals.

SelfPlay runs steps 1-3 and builds the training samples; the backend trains on them. main() here is the GPU backend
(vLLM rollouts with a LoRA adapter, tools/lora_policy.py); tools/webshop_tunix.py is the TPU backend (Tunix).

Usage: python tools/webshop_selfplay.py --help (scripts/gpu/webshop_selfplay.sh sets every flag).
"""
import argparse
import hashlib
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


def code_sha1():
    """Hash of the code and launch configs (tools/, scripts/, configs/), saved with each run: the remote checkouts are
    copies, not git repositories."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    digest = hashlib.sha1()
    for directory in ('tools', 'scripts', 'configs'):
        for root, _, names in sorted(os.walk(os.path.join(repo, directory))):
            for name in sorted(names):
                if name.endswith(('.py', '.sh', '.yaml')) and not name.startswith('.'):  # not macOS ._ files
                    with open(os.path.join(root, name), 'rb') as f:
                        digest.update(os.path.relpath(os.path.join(root, name), repo).encode() + f.read())
    return digest.hexdigest()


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
    add('--achievability-window', type=int, required=True,
        help="practice attempts per bin behind its estimated success rate (the policy improves; old ones go stale)")
    add('--her', type=int, required=True)
    add('--her-max-group-mean', type=float, required=True, help='relabel only groups whose mean reward is below this')
    add('--her-coef', type=float, required=True, help="scale of the relabeled samples' advantages")
    add('--imitation-coef', type=float, required=True, help='0 disables imitation of the explorer (ABC)')
    add('--max-turns', type=int, required=True)
    add('--max-context', type=int, required=True, help='prompt + response tokens per turn')
    add('--max-action-tokens', type=int, required=True)
    add('--max-observation-chars', type=int, required=True)
    add('--tis-cap', type=float, required=True,
        help='truncation of the per-token importance weight min(pi_trainer / pi_rollout, cap) (TIS)')
    add('--eval-every', type=int, required=True)
    add('--eval-goals', type=int, required=True, help='human dev goals (indices 500-1500) per evaluation')
    add('--test-goals', type=int, required=True, help='human test goals (indices 0-500), evaluated once at the end')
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
    add('--learning-rate', type=float, required=True, help='peak, after warmup')
    add('--final-learning-rate', type=float, required=True, help='end of the cosine decay')
    add('--warmup-updates', type=int, required=True)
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
        # Every check and every goal set comes before anything is written, so a rejected run leaves no directory.
        # WebShop's baseline splits: test 0-500, dev 500-1500, train 1500+.
        if not (0 < args.eval_goals <= 1000 and 0 < args.test_goals <= 500 and args.random_product_goals > 0):
            raise ValueError('need 1-1000 dev goals, 1-500 test goals and at least one random-product goal')
        if args.group_size < 2 or not -1 <= args.skew_alpha <= 0 or args.achievability_window < 1:
            raise ValueError('need a group size of at least 2 (GRPO), skew alpha in [-1, 0] and an achievability '
                             'window of at least one attempt')
        if os.path.exists(os.path.join(args.run_dir, 'samples')):
            raise FileExistsError(f'{args.run_dir} already holds a run; runs are not resumable, pick a new name')
        # A fixed seed, not args.seed: runs with different training seeds evaluate on the same goals.
        self.product_goals = webshop.random_product_goals(args.random_product_goals, args.max_goal_attributes, 1)
        self.human_test = webshop.human_goals(0, args.test_goals)
        self.human_test_templated = webshop.templated_human_goals(0, args.test_goals, 1)
        self.human_dev = webshop.human_goals(500, 500 + args.eval_goals)
        # No arm trains on a goal for an evaluated product: WebShop splits human goals by instruction, so other
        # instructions for a dev or test product can sit in the train split.
        self.heldout_asins = {g['asin'] for g in self.product_goals + self.human_dev + self.human_test}
        self.human_train = [g for g in webshop.human_goals(1500, webshop.num_human_goals())
                            if g['asin'] not in self.heldout_asins]
        if len(self.human_dev) < args.eval_goals or len(self.human_train) < args.goals_per_iteration:
            raise ValueError(f'{webshop.num_human_goals()} human goals are too few for the standard splits; '
                             'use the full catalogue')
        self.chat = ChatFormat(llm.get_tokenizer(), SYSTEM_PROMPT, args.max_observation_chars)
        # Temperature 1, where every vLLM log-prob mode (raw or temperature-processed) equals the trainer's, so the
        # importance weights compare like with like. logprobs=1 rather than 0 (just the sampled token): TPU vLLM
        # returns non-finite values for 0, as Tunix notes.
        self.sampling = SamplingParams(temperature=1.0, max_tokens=args.max_action_tokens, logprobs=1)
        self.greedy = SamplingParams(temperature=0.0, max_tokens=args.max_action_tokens, logprobs=1)
        self.lora_request = None  # a LoRA backend points this at its latest adapter
        self.archive = GoalArchive(args.skew_alpha, bool(args.achievability), args.achievability_window)
        self.explorer_demos = {}  # id(goal) -> turns of the explorer trajectory whose purchase defined it
        os.makedirs(os.path.join(args.run_dir, 'samples'))
        with open(os.path.join(args.run_dir, 'args.json'), 'w') as f:
            json.dump(dict(vars(args), code_sha1=code_sha1()), f, indent=1)
        self.metrics_file = open(os.path.join(args.run_dir, 'metrics.jsonl'), 'a')

    def rollout(self, instructions, sampling, force_final_action):
        trajectories = [Trajectory(instruction, self.webshop.new_episode()) for instruction in instructions]
        return run_episodes(self.llm, sampling, self.lora_request, self.chat, trajectories, parse_action,
                            self.args.max_turns, self.args.max_context, force_final_action)

    def cap_hits(self, prefix, trajectories):
        """How often each cap bound: episodes stopped because a prompt would not fit the context, episodes that used
        every sampled turn, and responses cut off at the token limit before their end token."""
        sampled = [turn for t in trajectories for turn in t.turns if not turn.forced]
        return {f'{prefix}truncated': statistics.mean(t.truncated for t in trajectories),
                f'{prefix}turn_limit': statistics.mean(sum(not turn.forced for turn in t.turns) >= self.args.max_turns
                                                       for t in trajectories),
                f'{prefix}response_cut': statistics.mean(turn.response_ids[-1] != self.chat.end_id for turn in sampled)}

    def explorer_instruction(self):
        if not self.args.novelty_hint or not self.archive.goals:
            return EXPLORER_INSTRUCTION
        common = sorted(self.archive.goals, key=lambda k: -len(self.archive.goals[k]))[:5]
        return EXPLORER_INSTRUCTION + ' Product types already explored a lot (prefer something else): ' + \
            ', '.join(common) + '.'

    def goal_from_purchase(self, purchase):
        # Two draws whatever --max-goal-attributes is, so the rest of the run's random stream does not depend on it.
        num_attributes = 1 + self.rng.getrandbits(32) % self.args.max_goal_attributes
        return self.webshop.goal_from_purchase(purchase, num_attributes, self.rng.getrandbits(32))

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
        """One sample per sampled turn, carrying its trajectory's advantage: reward minus the group mean (Dr. GRPO, as
        in the Countdown recipe; dividing by the group std would blow tiny partial-credit differences up to full
        size), times --her-coef if relabeled. Groups with no reward variance carry no signal and are dropped.

        relabeled: the goal is not the one the group was sampled under. The samples keep the rollout logprobs (under
        the original goal), so the trainer's importance weight min(pi(y | new goal) / pi_rollout(y | goal), cap) also
        corrects for the change of goal.
        """
        if len(set(rewards)) < 2:
            return []
        mean = statistics.mean(rewards)
        scale = self.args.her_coef if relabeled else 1.0
        samples = []
        for trajectory, reward in zip(group, rewards):
            advantage = scale * (reward - mean)
            for ids, mask, behaviour in self.chat.samples(goal['instruction_text'], trajectory.turns,
                                                          only_valid=False):
                samples.append(Sample(ids, mask, behaviour, advantage, 0.0, relabeled))
        return samples

    def hindsight_group(self, group, goal):
        """The members that bought something and a new goal built from one of their purchases, or None.

        Members that bought nothing are left out: against a goal built from a purchase they score 0, which would
        teach that buying anything beats not buying rather than which product the goal asks for. Purchases of the
        original goal's product are not relabeled to: that would mostly repeat the original group's signal.
        """
        buyers = [t for t in group if t.episode.purchase is not None]
        for trajectory in self.rng.sample(buyers, len(buyers)):
            purchase = trajectory.episode.purchase
            excluded = purchase['asin'] in self.heldout_asins or purchase['asin'] == goal['asin']
            new_goal = None if excluded else self.goal_from_purchase(purchase)
            if new_goal is not None:
                return buyers, new_goal
        return None

    def imitation_samples(self, explorer_turns, goal):
        return [Sample(ids, mask, behaviour, 0.0, self.args.imitation_coef, True)
                for ids, mask, behaviour in self.chat.samples(goal['instruction_text'], explorer_turns,
                                                              only_valid=True)]

    def evaluate(self, iteration, final):
        """Greedy rollouts on the dev and random-product goals; at the end of the run (final) also on the test goals, in
        their human wording and in the self-play template. Per-goal scores are saved for paired comparisons."""
        start = time.time()
        goal_sets = [('human', self.human_dev), ('random_product', self.product_goals)]
        if final:
            goal_sets += [('test_human', self.human_test), ('test_templated', self.human_test_templated)]
        metrics = {}
        for name, goals in goal_sets:
            trajectories = self.rollout([g['instruction_text'] for g in goals], self.greedy, None)
            scores = [self.score(t, g) for t, g in zip(trajectories, goals)]
            self.dump(iteration, f'eval_{name}', trajectories[:6], goals[:6], scores[:6])
            scores_path = os.path.join(self.args.run_dir, 'samples', f'iter{iteration:04d}_eval_{name}_scores.json')
            with open(scores_path, 'w') as f:
                json.dump([dict(asin=g['asin'], human_index=g.get('human_index'), score=score)
                           for g, score in zip(goals, scores)], f)
            metrics.update({f'eval/{name}_score': statistics.mean(scores),
                            f'eval/{name}_success': statistics.mean(s == 1.0 for s in scores),
                            f'eval/{name}_purchase_rate': statistics.mean(t.episode.purchase is not None
                                                                          for t in trajectories),
                            **self.cap_hits(f'eval/{name}_', trajectories)})
        metrics['time/eval'] = time.time() - start
        return metrics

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
                    # Demos only from explorers whose buying turn (the last) is itself cloned: forced and cut-off
                    # responses are not, and a demo without its purchase would teach browsing without buying.
                    buy = trajectory.turns[-1]
                    if args.imitation_coef > 0 and not buy.forced and buy.response_ids[-1] == self.chat.end_id:
                        self.explorer_demos[id(goal)] = trajectory.turns
            self.dump(iteration, 'explore', explorers[:6], goals[:6], [None] * 6)
            metrics.update({'explore/purchase_rate': statistics.mean(t.episode.purchase is not None for t in explorers),
                            'explore/forced_purchase_rate': statistics.mean(any(x.forced for x in t.turns)
                                                                            for t in explorers),
                            'explore/goal_rate': statistics.mean(g is not None for g in goals),
                            **self.cap_hits('explore/', explorers),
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

        group_rewards = [[self.score(t, goal) for t in group] for (_, goal), group in zip(practice, groups)]
        best = {}  # id(goal) -> best reward over all its groups this iteration (a goal can be drawn twice)
        for (_, goal), rewards in zip(practice, group_rewards):
            best[id(goal)] = max(best.get(id(goal), 0.0), *rewards)
        samples, all_rewards, relabeled, her_rewards, imitated = [], [], 0, [], set()
        for (key, goal), group, rewards in zip(practice, groups, group_rewards):
            all_rewards += rewards
            self.archive.record(key, [r == 1.0 for r in rewards])
            samples += self.policy_gradient_samples(group, goal, rewards, relabeled=False)
            if args.her and statistics.mean(rewards) < args.her_max_group_mean:
                hindsight = self.hindsight_group(group, goal)
                if hindsight is not None:
                    buyers, hindsight_goal = hindsight
                    hindsight_rewards = [self.score(t, hindsight_goal) for t in buyers]
                    her_samples = self.policy_gradient_samples(buyers, hindsight_goal, hindsight_rewards,
                                                               relabeled=True)
                    if her_samples:
                        relabeled += 1
                        her_rewards += hindsight_rewards
                        samples += her_samples
            # A goal drawn twice in one iteration is still imitated once, and only if no attempt reached it.
            if (args.imitation_coef > 0 and best[id(goal)] < 1.0 and id(goal) in self.explorer_demos
                    and id(goal) not in imitated):
                demo = self.imitation_samples(self.explorer_demos[id(goal)], goal)
                if demo:
                    imitated.add(id(goal))
                    samples += demo
        self.dump(iteration, 'practice', [g[0] for g in groups[:6]], [g for _, g in practice[:6]],
                  [self.score(g[0], goal) for g, (_, goal) in zip(groups[:6], practice[:6])])
        turns = [turn for t in attempts for turn in t.turns if not turn.forced]
        metrics.update({'practice/score': statistics.mean(all_rewards),
                        'practice/success': statistics.mean(r == 1.0 for r in all_rewards),
                        'practice/purchase_rate': statistics.mean(t.episode.purchase is not None for t in attempts),
                        'practice/invalid_action_rate': statistics.mean(not turn.valid for turn in turns),
                        'practice/turns': statistics.mean(len(t.turns) for t in attempts),
                        **self.cap_hits('practice/', attempts),
                        'learn/samples': len(samples), 'learn/her_groups': relabeled, 'learn/imitation': len(imitated),
                        'learn/her_reward': statistics.mean(her_rewards) if her_rewards else 0.0})
        return samples, metrics

    def log(self, metrics):
        print(json.dumps(metrics), flush=True)
        self.metrics_file.write(json.dumps(metrics) + '\n')
        self.metrics_file.flush()


def main():
    args = parse_gpu_args()
    import torch
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    from lora_policy import LoraPolicy
    from webshop_env import WebShop
    torch.manual_seed(args.seed)  # the LoRA initialisation
    llm = LLM(model=args.model, dtype=args.dtype, enable_lora=True, max_lora_rank=args.lora_rank, max_loras=1,
              gpu_memory_utilization=args.vllm_memory, max_model_len=args.max_context, enable_prefix_caching=True,
              seed=args.seed)
    # WebShop seed 0 for every run (it draws prices and human goals' price ceilings): one environment for all.
    selfplay = SelfPlay(args, WebShop(args.webshop_dir, args.num_products or None, 0), llm)
    policy = LoraPolicy(args.model, args.trainer_device, args.dtype, args.lora_rank, args.lora_alpha,
                        args.learning_rate, args.final_learning_rate, args.warmup_updates,
                        args.iterations * args.minibatches, args.clip_eps, args.dual_clip, args.max_grad_norm,
                        args.micro_batch_tokens, args.tis_cap)
    adapters = os.path.join(args.run_dir, 'adapters')
    for iteration in range(args.iterations + 1):
        metrics = {'iteration': iteration}
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            metrics.update(selfplay.evaluate(iteration, final=iteration == args.iterations))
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
