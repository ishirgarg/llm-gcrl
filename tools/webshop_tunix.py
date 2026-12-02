"""Unsupervised goal-reaching RL on WebShop with Tunix's agentic GRPO learner: one policy explores the store and buys
things, its purchases become goals, and the same policy practises reaching them. tools/tunix_run.py installs this when
WEBSHOP_ARGS is set; launch with scripts/tunix/webshop.sh.

Each iteration (one Tunix step):
  1. evaluate, every --eval-every iterations: one episode per held-out goal, human (dev split; after the last
     iteration also the test split, in human and in templated wording) and built from uniformly random products;
  2. explore: episodes under the explorer instruction; each purchase becomes a goal (product type, visible attributes,
     chosen options, price ceiling) in the archive;
  3. practise: goals drawn from the archive (Skew-Fit / MEGA weighting), each attempted by a group of episodes;
  4. learn: GRPO on the groups (Dr. GRPO advantages, groups without reward variance dropped), plus optionally hindsight
     relabeling of weak groups to a purchase one member made, and imitation of the explorer episode behind goals no
     attempt reached.
--goal-source human practises WebShop's human training goals instead (the supervised reference). No arm trains on an
evaluated product.

The agent is Qwen3 with thinking and its native tool calls, run by Tunix's agentic stack: ToolAgent keeps the chat,
Tunix's Qwen chat parser renders it, and the trajectory engine turns an episode into one sequence trained on its
assistant tokens. Every token's loss is weighted by the truncated importance weight min(pi_trainer / pi_vllm, cap)
(TIS); for a relabeled episode the same weight also corrects for its change of instruction. Imitated episodes are
cloned with weight 1.
"""
import argparse
import asyncio
import collections
import dataclasses
import hashlib
import json
import os
import random
import shlex
import statistics
import time

import flax
import jax.numpy as jnp
import numpy as np
from tunix.rl import function_registry
from tunix.rl import packing
from tunix.rl import rl_cluster
from tunix.rl import utils as rl_utils
from tunix.rl.agentic import agentic_grpo_learner
from tunix.rl.agentic import agentic_rl_learner
from tunix.rl.agentic import utils as agentic_utils
from tunix.rl.agentic.agents import tool_agent
from tunix.rl.agentic.environments import base_environment
from tunix.rl.agentic.parser.chat_template_parser import parser as chat_template_parser
from tunix.rl.agentic.parser.tool_parser import qwen_parser

from goal_archive import GoalArchive
from webshop_remote import RemoteWebShop

SYSTEM_PROMPT = ('You are an agent shopping on a website, on your own: there is no user to talk to, so never answer in '
                 'text or ask questions. Each turn, think, then call exactly one tool: search, only when the page has a '
                 "search box, or click, with the element copied exactly from the page's clickable elements. The "
                 "episode ends when you click 'buy now' on a product page.")
EXPLORER_INSTRUCTION = ('There is no specific task. Explore the store: search for any kind of product you like, look '
                        'at a few products, then buy one of them (choose its options first if it has any).')
TOOLS = [
    {'type': 'function', 'function': {
        'name': 'search', 'description': 'Search the store. Only possible when the page has a search box.',
        'parameters': {'type': 'object', 'properties': {'query': {'type': 'string', 'description': 'What to search for.'}},
                       'required': ['query']}}},
    {'type': 'function', 'function': {
        'name': 'click', 'description': 'Click one of the clickable elements of the current page.',
        'parameters': {'type': 'object', 'properties': {
            'element': {'type': 'string', 'description': "The element's text, copied exactly from the page's list."}},
            'required': ['element']}}},
]
ARGUMENT = {'search': 'query', 'click': 'element'}
BUY_ACTION = 'click[buy now]'
SAMPLED, RELABELED, IMITATED = 0.0, 1.0, 2.0  # row_kind: sampled under its instruction, relabeled (HER), imitated


def parse_args():
    parser = argparse.ArgumentParser()
    add = parser.add_argument
    add('--run-dir', required=True)
    add('--seed', type=int, required=True)
    add('--goal-source', choices=['selfplay', 'human'], required=True)
    add('--minibatches', type=int, required=True, help='optimizer updates per iteration')
    add('--explore-episodes', type=int, required=True)
    add('--goals-per-iteration', type=int, required=True, help='each practised by a group of num_generations episodes')
    add('--max-goal-attributes', type=int, required=True)
    add('--novelty-hint', type=int, required=True, help='list the most-bought product types in the explorer prompt')
    add('--skew-alpha', type=float, required=True)
    add('--achievability', type=int, required=True)
    add('--achievability-window', type=int, required=True,
        help="practice attempts per bin behind its estimated success rate (the policy improves; old ones go stale)")
    add('--her', type=int, required=True)
    add('--her-max-group-mean', type=float, required=True, help='relabel only groups whose mean reward is below this')
    add('--her-coef', type=float, required=True, help="scale of the relabeled episodes' advantages")
    add('--imitation-coef', type=float, required=True, help='0 disables imitation of the explorer (ABC)')
    add('--max-turns', type=int, required=True)
    add('--max-turn-tokens', type=int, required=True, help='generated tokens per turn (thinking and tool call)')
    add('--max-page-chars', type=int, required=True)
    add('--eval-every', type=int, required=True)
    add('--eval-goals', type=int, required=True, help='human dev goals (indices 500-1500) per evaluation')
    add('--test-goals', type=int, required=True, help='human test goals (indices 0-500), evaluated after training')
    add('--random-product-goals', type=int, required=True,
        help='evaluation goals built from uniformly random products; their products never become training goals')
    return parser.parse_args(shlex.split(os.environ['WEBSHOP_ARGS']))


def create_dataset(size):
    """Tunix's data module: placeholders that only pace its loop. Batches of --minibatches of them, one per iteration
    (Tunix makes one optimizer update per placeholder); the learner builds each iteration's episodes itself."""
    import grain  # pylint: disable=import-outside-toplevel
    return grain.MapDataset.source([{'prompts': 'webshop self-play'}] * size)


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


def system_prompt(tokenizer):
    """SYSTEM_PROMPT with the tools section of the model's chat template (Qwen3: '# Tools', then the schemas)."""
    rendered = tokenizer.apply_chat_template([{'role': 'system', 'content': SYSTEM_PROMPT}], tools=TOOLS,
                                             add_generation_prompt=False, tokenize=False)
    start, end = '<|im_start|>system\n', '<|im_end|>\n'
    if not (rendered.startswith(start) and rendered.endswith(end)):
        raise ValueError(f'unexpected system message from the chat template: {rendered!r}')
    return rendered[len(start):-len(end)]


class AnswerToolParser(qwen_parser.QwenToolParser):
    """Qwen tool calls, read only from the answer after the reasoning (a call mentioned while thinking is not made)."""

    def parse(self, model_response):
        _, thinking_end, answer = model_response.rpartition('</think>')
        return super().parse(answer if thinking_end else '')


class WebShopAgent(tool_agent.ToolAgent):
    """Tunix's ToolAgent with the system prompt as given (system_prompt() already lists the tools, as Qwen3's chat
    template does) instead of ToolAgent's own tools prompt, and tool calls read only after the reasoning."""

    def __init__(self, system_prompt):
        super().__init__(system_prompt=system_prompt)
        self.tool_parser = AnswerToolParser()

    def _init_messages(self, system_prompt):
        self._messages = [{'role': 'system', 'content': system_prompt}]


class QwenChatParser(chat_template_parser.QwenChatTemplateParser):
    """Tunix's Qwen chat parser with thinking, with two fixes for multi-turn tool use:
    - it strips only chat delimiters from message text, not tool-call tags (Tunix also strips those, which erases the
      system prompt's tool instructions and the model's own past calls from the next prompt);
    - a response cut off at the token limit gets the <|im_end|> the next prompt closes it with (untrained), so the
      trained sequence is the one the model saw."""

    def __init__(self, tokenizer):
        super().__init__(tokenizer, enable_thinking=True)
        self._tokens_to_sanitize = {'<|im_start|>', self.tokens.eot_token}
        (self.eot_id,) = tokenizer.encode(self.tokens.eot_token, add_special_tokens=False)

    def update_assistant_end_tokens(self, tokens):
        tokens = np.asarray(tokens, np.int32)
        if tokens[-1] == self.eot_id:
            return tokens, 0
        return np.append(tokens, np.int32(self.eot_id)), 1


class WebShopEnv(base_environment.BaseTaskEnv):
    """One WebShop browser session (tools/webshop_remote.py). The first observation is the instruction and the start
    page; each turn's tool call is a search or a click, answered with the page it leads to. Buying ends the episode
    with WebShop's score against the task's goal as reward (0 for exploration, which has no goal). An explorer still
    on a product page at the turn limit buys that product (not a sampled action, so never trained)."""

    def __init__(self, task, shop, max_turns, max_page_chars, **kwargs):
        super().__init__(task, max_steps=max_turns, **kwargs)
        self.shop, self.max_page_chars = shop, max_page_chars
        self.session, self.valid_turns, self.forced_purchase = None, [], False

    def _actions(self):
        """What the agent can do on the current page: whether it can search, and the clickable elements."""
        actions = self.session.available_actions()
        clicks = [action[len('click['):-1] for action in actions if action.startswith('click[')]
        lines = ['The page has a search box.'] if any(action.startswith('search[') for action in actions) else []
        lines.append('Clickable elements:\n' + '\n'.join(clicks) if clicks else 'Nothing on the page is clickable.')
        return '\n'.join(lines)

    def _page(self):
        return self.session.observation[:self.max_page_chars] + '\n\n' + self._actions()

    def _initial_observation(self):
        self.session = self.shop.new_session()
        return f"{self.task['instruction']}\n\n{self._page()}"

    def _step_impl(self, action):
        # action: ToolAgent's calls [{'id', 'function': {'name', 'arguments'}}], or its stand-in 'finish' call when
        # the response made none, which gets a user message (there is no call to respond to).
        no_call = action[0]['function']['name'] == 'finish'
        command = self._command(action[0]['function']) if len(action) == 1 else None
        valid = command is not None and self.session.step(command)
        self.valid_turns.append(valid)
        if valid:
            output = self._page()
        else:  # the page did not change: repeat what can be done on it, which may be many turns back
            error = ('No tool call. Call exactly one tool: search or click.' if no_call else
                     'Several tool calls: call exactly one tool per turn. Nothing was done.' if len(action) > 1 else
                     'Invalid call: nothing happened. Search only on a page with a search box; click only an '
                     "element copied exactly from the page's list.")
            output = f'{error}\n\n{self._actions()}'
        if (self.task['kind'] == 'explore' and self.session.purchase is None and self.step_count >= self.max_steps
                and BUY_ACTION in self.session.available_actions()):
            self.forced_purchase = self.session.step(BUY_ACTION)
        purchase = self.session.purchase
        reward = self.shop.score(purchase, self.task['goal']) if purchase and self.task['goal'] else 0.0
        observation = output if no_call else {'tool_outputs': {action[0]['id']: output}}
        return base_environment.EnvStepResult(observation, reward, purchase is not None, {})

    @staticmethod
    def _command(function):
        """The WebShop action string of a tool call, None if it is malformed (unknown tool, wrong arguments)."""
        name, arguments = function['name'], function['arguments']
        if name not in ARGUMENT:
            return None
        try:
            arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
        except json.JSONDecodeError:
            return None
        if not isinstance(arguments, dict) or set(arguments) != {ARGUMENT[name]}:
            return None
        argument = arguments[ARGUMENT[name]]
        return f'{name}[{argument}]' if isinstance(argument, str) and argument.strip() else None

    def close(self):
        if self.session is not None:
            self.session.close()


@flax.struct.dataclass(frozen=True)
class SelfPlayExample(agentic_rl_learner.TrainExample):
    row_kind: np.ndarray | None = None  # per token: SAMPLED, RELABELED or IMITATED (carried through packing)


@dataclasses.dataclass
class Episode:
    trajectory: dict  # Tunix's trajectory engine output ('Token' mode)
    env: WebShopEnv

    @property
    def purchase(self):
        return self.env.session.purchase

    @property
    def reward(self):
        """WebShop's score of the purchase against the task's goal (0 without either)."""
        return self.trajectory['trajectory_reward']


class SelfPlayLearner(agentic_grpo_learner.GRPOLearner):
    """Tunix's agentic GRPO learner running self-play iterations: its rollout producer runs each iteration's episodes
    (evaluation, exploration, practice) and turns them into one training example, shuffled and split into --minibatches
    updates; the trainer computes the TIS weights on the packed sequences."""

    def __init__(self, rl_engine, algo_config, reward_fns, chat_parser):
        if (reward_fns or algo_config.beta != 0.0 or algo_config.sampler_is != 'token'
                or rl_engine.cluster_config.training_config.max_seq_token_per_tpu is None):
            raise ValueError('WebShop self-play scores episodes itself (no reward_functions), has no KL term (beta 0), '
                             'and needs TIS (sampler_is=token) and sequence packing (its TIS weights and minibatches '
                             'are computed on packed sequences)')
        self.args = args = parse_args()
        # Evaluation (rollouts in Mode.EVAL) samples with the model's recommended settings, as its
        # generation_config.json states them (KeyError if it does not).
        with open(os.path.join(rl_engine.tokenizer.name_or_path, 'generation_config.json')) as f:
            recommended = json.load(f)
        train_config = rl_engine.cluster_config.rollout_config
        rl_engine.cluster_config = dataclasses.replace(rl_engine.cluster_config, rollout_config={
            rl_cluster.Mode.TRAIN: train_config,
            rl_cluster.Mode.EVAL: dataclasses.replace(train_config, temperature=recommended['temperature'],
                                                      top_p=recommended['top_p'], top_k=recommended['top_k'])})
        super().__init__(rl_engine=rl_engine, algo_config=algo_config, chat_parser=QwenChatParser(chat_parser.tokenizer))
        self.system_prompt = system_prompt(self.tokenizer)
        self.shop = RemoteWebShop(os.environ['WEBSHOP_SOCKET'])
        self.rng = random.Random(args.seed)
        # Every check and every goal set comes before samples/ is created (the marker of a used run name).
        # WebShop's baseline splits: test 0-500, dev 500-1500, train 1500+.
        if not (0 < args.eval_goals <= 1000 and 0 < args.test_goals <= 500 and args.random_product_goals > 0):
            raise ValueError('need 1-1000 dev goals, 1-500 test goals and at least one random-product goal')
        if not -1 <= args.skew_alpha <= 0 or args.achievability_window < 1:
            raise ValueError('need skew alpha in [-1, 0] and an achievability window of at least one attempt')
        # A fixed seed, not args.seed: runs with different training seeds evaluate on the same goals.
        self.product_goals = self.shop.random_product_goals(args.random_product_goals, args.max_goal_attributes, 1)
        self.human_test = self.shop.human_goals(0, args.test_goals)
        self.human_test_templated = self.shop.templated_human_goals(0, args.test_goals, 1)
        self.human_dev = self.shop.human_goals(500, 500 + args.eval_goals)
        # WebShop splits human goals by instruction, so other instructions for a dev or test product can sit in the
        # train split.
        self.heldout_asins = {g['asin'] for g in self.product_goals + self.human_dev + self.human_test}
        self.human_train = [g for g in self.shop.human_goals(1500, self.shop.num_human_goals())
                            if g['asin'] not in self.heldout_asins]
        if len(self.human_dev) < args.eval_goals or len(self.human_train) < args.goals_per_iteration:
            raise ValueError(f'{self.shop.num_human_goals()} human goals are too few for the standard splits; '
                             'use the full catalogue')
        self.archive = GoalArchive(args.skew_alpha, bool(args.achievability), args.achievability_window)
        self.explorer_demos = {}  # id(goal) -> the explorer Episode whose purchase defined it
        self.train_stats = collections.Counter()  # TIS statistics of the iteration being trained, over its chunks
        os.makedirs(os.path.join(args.run_dir, 'samples'))  # raises if the run exists: runs are not resumable
        with open(os.path.join(args.run_dir, 'args.json'), 'w') as f:
            json.dump(dict(vars(args), algo_config=dataclasses.asdict(algo_config), code_sha1=code_sha1()), f,
                      indent=1, default=str)
        self.metrics_file = open(os.path.join(args.run_dir, 'metrics.jsonl'), 'a')

    # ----- rollouts

    def _model_call(self, chat_lists, env, max_generation_steps):
        prompt = self.chat_parser.parse(chat_lists, add_generation_prompt=True, is_first_msg=True)
        mode = rl_cluster.Mode.EVAL if env.task['kind'] == 'eval' else rl_cluster.Mode.TRAIN
        return self.rl_engine.generate(prompts=[prompt], mode=mode,
                                       max_generation_steps=min(max_generation_steps, self.args.max_turn_tokens))

    async def _episodes(self, tasks):
        """One episode per task, run by Tunix's rollout orchestrator; Episodes in task order."""
        orchestrator = self._build_orchestrator()
        envs = [WebShopEnv(task, self.shop, self.args.max_turns, self.args.max_page_chars, group_id=i, pair_index=0)
                for i, task in enumerate(tasks)]
        producer = asyncio.create_task(orchestrator.run_producers_from_stream(
            [(WebShopAgent(self.system_prompt), env) for env in envs], group_size=1,
            group_key_fn=lambda _, env, __: env.extra_kwargs['group_id'], collect_mode='Token'))
        await asyncio.sleep(0)  # the producer sets up the orchestrator's queue when it first runs (as Tunix does)
        trajectories = {}
        async for batch in orchestrator.yield_batches(batch_size=1):
            for item in batch:
                trajectories[item.prompt_id] = item.traj
        await producer
        return [Episode(trajectories[i], env) for i, env in enumerate(envs)]

    @staticmethod
    def _responses(episode):
        """The token span [start, end) of each response in the episode's conversation tokens, in turn order."""
        edges = np.diff(np.concatenate([[0], episode.trajectory['conversation_masks'], [0]]))
        return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))

    def _response_cut(self, episode):
        """Per response: whether it was cut off at the token limit (QwenChatParser appended its <|im_end|>, untrained)."""
        tokens = episode.trajectory['conversation_tokens']
        return [bool(tokens[end - 1] != self.chat_parser.eot_id) for _, end in self._responses(episode)]

    def _clonable(self, episode):
        """Per response: whether imitation may clone it, a valid action in a response that was not cut off."""
        valid = episode.env.valid_turns  # one per environment step; a last response without a step is not clonable
        return [i < len(valid) and valid[i] and not cut for i, cut in enumerate(self._response_cut(episode))]

    def _retokenized(self, episode):
        """Whether the episode's trained tokens differ from its chat tokenized afresh. Each turn's prompt is the chat
        rendered as text, so a response sampled as a token sequence the tokenizer would not produce reached the next
        turns re-tokenized; the TIS weights then compare log-probs under slightly different contexts."""
        row = self._row(episode, None, 0.0, SAMPLED)
        trained = np.concatenate([row['prompt'], row['completion']])
        text = self.chat_parser.parse(episode.trajectory['conversation_text'], is_first_msg=True)
        return not np.array_equal(self.tokenizer.encode(text, add_special_tokens=False)[:len(trained)], trained)

    def _cap_hits(self, prefix, episodes):
        """How often each cap bound: episodes stopped by the token budget or the turn limit (without buying), and
        responses cut off at the per-turn token limit."""
        return {f'{prefix}truncated': statistics.mean(e.trajectory['status'] == 'MAX_CONTEXT_LIMIT_REACHED'
                                                      for e in episodes),
                f'{prefix}turn_limit': statistics.mean(len(e.env.valid_turns) >= self.args.max_turns
                                                       and (e.purchase is None or e.env.forced_purchase)
                                                       for e in episodes),
                f'{prefix}response_cut': statistics.mean(cut for e in episodes for cut in self._response_cut(e))}

    # ----- goals

    def _goal_from_purchase(self, purchase):
        # Two draws whatever --max-goal-attributes is, so the rest of the run's random stream does not depend on it.
        num_attributes = 1 + self.rng.getrandbits(32) % self.args.max_goal_attributes
        return self.shop.goal_from_purchase(purchase, num_attributes, self.rng.getrandbits(32))

    def _explorer_instruction(self):
        if not self.args.novelty_hint or not self.archive.goals:
            return EXPLORER_INSTRUCTION
        common = sorted(self.archive.goals, key=lambda k: -len(self.archive.goals[k]))[:5]
        return EXPLORER_INSTRUCTION + ' Product types already explored a lot (prefer something else): ' + \
            ', '.join(common) + '.'

    # ----- training rows

    def _prompt(self, episode, instruction):
        """The episode's first prompt with its instruction replaced (Tunix tokenizes it the same way at reset)."""
        system, user = episode.trajectory['conversation_text'][:2]
        page = user['content'].removeprefix(episode.env.task['instruction'])
        messages = [system, dict(user, content=instruction + page)]
        tokens, _ = agentic_utils.tokenize_and_generate_masks(messages, tokenizer=self.tokenizer,
                                                              parser=self.chat_parser, contains_first_msg=True,
                                                              contains_generation_msg=True)
        return np.asarray(tokens, np.int32)

    def _row(self, episode, prompt, advantage, kind):
        """A training row: the episode's tokens up to its last trained one, behind the given prompt. An imitated row
        trains only its clonable responses."""
        trajectory = episode.trajectory
        if prompt is None:  # as sampled; vLLM's tokenization, left-padded
            prompt = np.asarray(trajectory['prompt_tokens'])
            prompt = prompt[np.argmax(prompt != self.rl_engine.rollout.pad_id()):]
        mask = np.array(trajectory['conversation_masks'])
        if kind == IMITATED:
            for (start, end), clonable in zip(self._responses(episode), self._clonable(episode)):
                mask[start:end] *= clonable
        end = np.flatnonzero(mask)[-1] + 1
        return dict(prompt=prompt, completion=np.asarray(trajectory['conversation_tokens'])[:end], mask=mask[:end],
                    rollout_logps=np.asarray(trajectory['old_logprobs'], np.float32)[:end], advantage=advantage,
                    kind=kind)

    def _group_rows(self, episodes, rewards, scale, instruction):
        """Dr. GRPO rows of one group (reward minus the group mean, times scale); none without reward variance.
        instruction: None for the one the episodes were sampled under, else the relabeled one."""
        if len(set(rewards)) < 2:
            return []
        advantages = function_registry.get_advantage_estimator(self.algo_config.advantage_estimator)(
            rewards=np.asarray(rewards, np.float32), num_generations=len(rewards))
        return [self._row(e, None if instruction is None else self._prompt(e, instruction), scale * float(a),
                          SAMPLED if instruction is None else RELABELED)
                for e, a in zip(episodes, advantages)]

    def _hindsight_rows(self, group, goal):
        """Rows of the group's buyers relabeled to a goal built from one of their purchases (none if no purchase gives
        a new goal). Members that bought nothing are left out: against a goal built from a purchase they score 0, which
        would teach that buying anything beats not buying rather than which product the goal asks for. Purchases of
        the original goal's product are not relabeled to: that would mostly repeat the original group's signal."""
        buyers = [e for e in group if e.purchase is not None]
        for episode in self.rng.sample(buyers, len(buyers)):
            asin = episode.purchase['asin']
            new_goal = None if asin in self.heldout_asins or asin == goal['asin'] else \
                self._goal_from_purchase(episode.purchase)
            if new_goal is not None:
                rewards = [self.shop.score(e.purchase, new_goal) for e in buyers]
                return self._group_rows(buyers, rewards, self.args.her_coef, new_goal['instruction_text']), rewards
        return [], []

    def _example(self, rows):
        """The rows, shuffled, as one training example padded to its longest prompt and completion."""
        rows = self.rng.sample(rows, len(rows))
        pad = self.rl_engine.rollout.pad_id()
        prompt_width, width = max(len(r['prompt']) for r in rows), max(len(r['completion']) for r in rows)
        if prompt_width > self.rl_engine.get_rollout_config(rl_cluster.Mode.TRAIN).max_prompt_length:
            raise ValueError('a prompt is longer than rollout_config.max_prompt_length')
        prompts = np.stack([agentic_utils.left_pad(r['prompt'], prompt_width, pad) for r in rows])
        right = lambda key, value, dtype: np.stack([agentic_utils.right_pad(r[key], width, value, dtype) for r in rows])
        return SelfPlayExample(
            prompt_ids=prompts, prompt_mask=prompts != pad, completion_ids=right('completion', pad, np.int32),
            completion_mask=right('mask', 0, np.float32), advantages=np.array([r['advantage'] for r in rows], np.float32),
            ref_per_token_logps=None, old_per_token_logps=right('rollout_logps', 0.0, np.float32),
            row_kind=np.stack([np.full(width, r['kind'], np.float32) for r in rows]))

    def _compute_packed_logps(self, example):
        """The trainer's log-probs before the update (Tunix's anchor policy) as old log-probs, and TIS weights
        min(exp(trainer - rollout log-prob), cap) per token; 1 on imitated tokens, cloned whatever their likelihood."""
        trainer = np.asarray(self.rl_engine.get_actor_per_token_logps(
            prompt_tokens=jnp.asarray(example.prompt_ids), completion_tokens=jnp.asarray(example.completion_ids),
            pad_id=self.rl_engine.rollout.pad_id(), eos_id=self.rl_engine.rollout.eos_id(),
            micro_batch_size=self.rl_engine.cluster_config.training_config.compute_logps_micro_batch_size,
            segment_ids=jnp.asarray(example.segment_ids), segment_positions=jnp.asarray(example.segment_positions)))
        mask, kind = np.asarray(example.completion_mask) > 0, np.asarray(example.row_kind)
        log_ratio = np.clip(trainer - np.asarray(example.old_per_token_logps), -20.0, 20.0)
        cap = self.algo_config.sampler_is_threshold
        weights = np.where(kind == IMITATED, 1.0, np.minimum(np.exp(log_ratio), cap)) * mask
        stats = self.train_stats
        for name, code in (('sampled', SAMPLED), ('relabeled', RELABELED)):
            tokens = mask & (kind == code)
            stats[f'{name}_tokens'] += int(tokens.sum())
            stats[f'{name}_weight'] += float(weights[tokens].sum())
            stats[f'{name}_clipped'] += int((log_ratio[tokens] > np.log(cap)).sum())
        # Trainer vs vLLM numerics: sampled tokens only (relabeled ones also differ by their instruction).
        stats['sampled_gap'] += float(np.abs(log_ratio[mask & (kind == SAMPLED)]).sum())
        return example.replace(old_per_token_logps=jnp.asarray(trainer), sampler_is_weights=jnp.asarray(weights))

    def _train_metrics(self):
        stats, self.train_stats = self.train_stats, collections.Counter()
        metrics = {}
        for name in ('sampled', 'relabeled'):
            if stats[f'{name}_tokens']:
                metrics[f'train/is_weight_{name}'] = stats[f'{name}_weight'] / stats[f'{name}_tokens']
                metrics[f'train/is_clipped_{name}'] = stats[f'{name}_clipped'] / stats[f'{name}_tokens']
        if stats['sampled_tokens']:
            metrics['train/rollout_logprob_gap'] = stats['sampled_gap'] / stats['sampled_tokens']
        return metrics

    # ----- the self-play loop

    async def _producer(self, orchestrator, prompt_queue, train_data_queue):
        """Runs one self-play iteration per batch Tunix puts in prompt_queue (after its weight sync), and the final
        evaluation when it signals the end."""
        del orchestrator  # each phase runs its own: an orchestrator serves one stream of episodes
        loop = asyncio.get_running_loop()
        iteration, metrics, put_time = 0, None, None
        try:
            while True:
                batch = await loop.run_in_executor(None, prompt_queue.get)
                if metrics is not None:  # the previous iteration's training (and weight sync) has finished
                    self._log(dict(metrics, **self._train_metrics(), **{'time/train': time.time() - put_time}))
                if batch is None:
                    self._log({'iteration': iteration, **await self._evaluate(iteration, final=True)})
                    return
                example, metrics = await self._iteration(iteration)
                train_data_queue.put(example)
                put_time, iteration = time.time(), iteration + 1
        finally:
            train_data_queue.put(None)
            prompt_queue.put(None)

    async def _iteration(self, iteration):
        """Evaluation when due, exploration and practice: (the training example, metrics)."""
        args, metrics = self.args, {'iteration': iteration}
        if iteration % args.eval_every == 0:
            metrics.update(await self._evaluate(iteration, final=False))
        if args.goal_source == 'selfplay':
            metrics.update(await self._explore(iteration))
            practice = self.archive.sample(args.goals_per_iteration, self.rng)
        else:
            practice = [(g['query'], g) for g in self.rng.sample(self.human_train, args.goals_per_iteration)]

        start = time.time()
        group_size = self.algo_config.num_generations
        attempts = await self._episodes([dict(kind='practice', instruction=goal['instruction_text'], goal=goal)
                                         for _, goal in practice for _ in range(group_size)])
        groups = [attempts[i * group_size:(i + 1) * group_size] for i in range(len(practice))]
        metrics['time/practice'] = time.time() - start

        group_rewards = [[e.reward for e in group] for group in groups]
        best = {}  # id(goal) -> best reward over all its groups this iteration (a goal can be drawn twice)
        for (_, goal), rewards in zip(practice, group_rewards):
            best[id(goal)] = max(best.get(id(goal), 0.0), *rewards)
        rows, her_groups, her_rewards, imitated = [], 0, [], set()
        for (key, goal), group, rewards in zip(practice, groups, group_rewards):
            self.archive.record(key, [r == 1.0 for r in rewards])
            rows += self._group_rows(group, rewards, 1.0, None)
            if args.her and statistics.mean(rewards) < args.her_max_group_mean:
                relabeled, relabeled_rewards = self._hindsight_rows(group, goal)
                if relabeled:
                    rows += relabeled
                    her_groups += 1
                    her_rewards += relabeled_rewards
            # A goal drawn twice in one iteration is still imitated once, and only if no attempt reached it.
            demo = self.explorer_demos.get(id(goal))
            if args.imitation_coef > 0 and best[id(goal)] < 1.0 and demo is not None and id(goal) not in imitated:
                imitated.add(id(goal))
                rows.append(self._row(demo, self._prompt(demo, goal['instruction_text']), args.imitation_coef,
                                      IMITATED))
        self._dump(iteration, 'practice', [g[0] for g in groups[:6]], [g for _, g in practice[:6]])
        all_rewards = [r for rewards in group_rewards for r in rewards]
        metrics.update({'practice/score': statistics.mean(all_rewards),
                        'practice/success': statistics.mean(r == 1.0 for r in all_rewards),
                        'practice/purchase_rate': statistics.mean(e.purchase is not None for e in attempts),
                        'practice/invalid_turn_rate': statistics.mean(not v for e in attempts for v in e.env.valid_turns),
                        'practice/turns': statistics.mean(len(e.env.valid_turns) for e in attempts),
                        'practice/retokenized': statistics.mean(self._retokenized(e) for e in attempts),
                        **self._cap_hits('practice/', attempts),
                        'learn/rows': len(rows), 'learn/her_groups': her_groups, 'learn/imitation': len(imitated),
                        'learn/her_reward': statistics.mean(her_rewards) if her_rewards else 0.0})
        if len(rows) < args.minibatches:
            raise RuntimeError(f'iteration {iteration}: {len(rows)} training rows for {args.minibatches} minibatches')
        return self._example(rows), metrics

    async def _explore(self, iteration):
        """Explorer episodes; their purchases become goals in the archive. Returns metrics."""
        start = time.time()
        explorers = await self._episodes([dict(kind='explore', instruction=self._explorer_instruction(), goal=None)
                                          for _ in range(self.args.explore_episodes)])
        goals = [None if e.purchase is None else self._goal_from_purchase(e.purchase) for e in explorers]
        known_bins = set(self.archive.goals)
        for episode, goal in zip(explorers, goals):
            if goal is not None and goal['asin'] not in self.heldout_asins:
                self.archive.add(goal['query'], goal)
                # Demos only from explorers whose buying turn (the last) is cloned: a forced purchase is not in the
                # episode, and a demo without its purchase would teach browsing without buying.
                if self.args.imitation_coef > 0 and not episode.env.forced_purchase and self._clonable(episode)[-1]:
                    # Kept for the run: without its pages (only the first prompt is rebuilt), it is mostly tokens.
                    trajectory = dict(episode.trajectory, conversation_text=episode.trajectory['conversation_text'][:2])
                    self.explorer_demos[id(goal)] = Episode(trajectory, episode.env)
        self._dump(iteration, 'explore', explorers[:6], goals[:6])
        return {'explore/purchase_rate': statistics.mean(e.purchase is not None for e in explorers),
                'explore/forced_purchase_rate': statistics.mean(e.env.forced_purchase for e in explorers),
                'explore/goal_rate': statistics.mean(g is not None for g in goals),
                **self._cap_hits('explore/', explorers),
                'explore/distinct_bins': len({g['query'] for g in goals if g is not None}),
                'explore/heldout_product_goals': sum(g is not None and g['asin'] in self.heldout_asins for g in goals),
                'archive/new_bins': len(set(self.archive.goals) - known_bins),
                'archive/goals': self.archive.num_goals(), 'archive/bins': len(self.archive.goals),
                'archive/entropy': self.archive.entropy(), 'time/explore': time.time() - start}

    async def _evaluate(self, iteration, final):
        """One episode per held-out goal (dev and random-product goals; after training also the test goals, in their
        human wording and in the self-play template). Per-goal scores are saved for paired comparisons."""
        start = time.time()
        goal_sets = [('human', self.human_dev), ('random_product', self.product_goals)]
        if final:
            goal_sets += [('test_human', self.human_test), ('test_templated', self.human_test_templated)]
        episodes = await self._episodes([dict(kind='eval', instruction=goal['instruction_text'], goal=goal)
                                         for _, goals in goal_sets for goal in goals])
        metrics, offset = {}, 0
        for name, goals in goal_sets:
            group, offset = episodes[offset:offset + len(goals)], offset + len(goals)
            scores = [e.reward for e in group]
            self._dump(iteration, f'eval_{name}', group[:6], goals[:6])
            with open(os.path.join(self.args.run_dir, 'samples', f'iter{iteration:04d}_eval_{name}_scores.json'),
                      'w') as f:
                json.dump([dict(asin=g['asin'], human_index=g.get('human_index'), score=s) for g, s in zip(goals, scores)],
                          f)
            metrics.update({f'eval/{name}_score': statistics.mean(scores),
                            f'eval/{name}_success': statistics.mean(s == 1.0 for s in scores),
                            f'eval/{name}_purchase_rate': statistics.mean(e.purchase is not None for e in group),
                            **self._cap_hits(f'eval/{name}_', group)})
        metrics['time/eval'] = time.time() - start
        return metrics

    def _dump(self, iteration, name, episodes, goals):
        with open(os.path.join(self.args.run_dir, 'samples', f'iter{iteration:04d}_{name}.txt'), 'w') as f:
            for episode, goal in zip(episodes, goals):
                if goal is not None:
                    f.write(f"=== goal: query={goal['query']!r} attributes={goal['attributes']} "
                            f"options={goal['goal_options']} price<{goal['price_upper']}\n")
                for message in episode.trajectory['conversation_text'][1:]:  # after the system prompt
                    content = message['content']
                    content = content if len(content) <= 1500 else f'{content[:500]} [...] {content[-800:]}'
                    f.write(f"--- {message['role']}:\n{content}\n")
                if episode.purchase is not None:
                    f.write(f"PURCHASED {episode.purchase['asin']} {episode.purchase['title'][:100]!r} "
                            f"options={episode.purchase['options']} price={episode.purchase['price']:.2f}"
                            f"{' (forced)' if episode.env.forced_purchase else ''}\n")
                f.write(f'reward={episode.reward}\n\n')

    def _log(self, metrics):
        print(json.dumps(metrics), flush=True)
        self.metrics_file.write(json.dumps(metrics) + '\n')
        self.metrics_file.flush()


def install():
    """Routes Tunix's agentic GRPO CLI (training_mode agentic_grpo) to SelfPlayLearner, carries row kinds through
    sequence packing, and splits each iteration's example into --minibatches updates."""
    minibatches = parse_args().minibatches
    agentic_grpo_learner.GRPOLearner = SelfPlayLearner  # grpo_main imports it when training starts
    packing.PER_TOKEN_FIELDS += ('row_kind',)
    pack_sequences = rl_utils.pack_sequences

    def pack_minibatches(item_iterator, max_token_budget, sequences_per_update, **kwargs):
        del sequences_per_update  # an iteration's row count varies; each of its minibatches is one update
        for (example,) in item_iterator:
            for rows in np.array_split(np.arange(example.completion_ids.shape[0]), minibatches):
                minibatch = rl_utils.get_batch_slice(example, slice(rows[0], rows[-1] + 1))
                yield from pack_sequences(iter([[minibatch]]), max_token_budget, sequences_per_update=len(rows),
                                          **kwargs)

    rl_utils.pack_sequences = pack_minibatches
