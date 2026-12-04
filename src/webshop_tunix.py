"""Goal-conditioned RL on WebShop with LLM-described goals (experiments/exp2_described_goals/SPEC.md), on Tunix's
agentic GRPO learner. src/tunix_run.py installs this; launch with scripts/webshop.sh.

The policy practises goals drawn uniformly from an archive that starts with one open goal. A frozen LLM
(src/described_goals.py) judges each attempt (reward 1 or 0) and describes what the attempt accomplished, which
becomes a new goal. Each iteration (one Tunix step):
  1. evaluate, every --eval-every iterations: one episode per human dev goal (after the last iteration also the test
     goals), scored by WebShop's reward, the only use of WebShop's goals and reward;
  2. practise: goals drawn from the archive, each attempted by a group of episodes; each finished episode is judged and
     described while the rest still run;
  3. learn: Dr. GRPO on the groups with reward variance; with --goal-deletion zero_variance a group without variance
     deletes its goal; the described goals join the archive.

The agent is Qwen3 with thinking and its native tool calls, run by Tunix's agentic stack: ToolAgent keeps the chat,
Tunix's Qwen chat parser renders it, and the trajectory engine turns an episode into one sequence trained on its
assistant tokens, weighted per token by Tunix's truncated importance weight min(pi_trainer / pi_vllm, cap) (TIS).
"""
import argparse
import asyncio
import dataclasses
import gzip
import hashlib
import json
import os
import random
import shlex
import statistics
import time

import numpy as np
from tunix.rl import function_registry
from tunix.rl import rl_cluster
from tunix.rl import utils as rl_utils
from tunix.rl.agentic import agentic_grpo_learner
from tunix.rl.agentic import agentic_rl_learner
from tunix.rl.agentic import utils as agentic_utils
from tunix.rl.agentic.agents import tool_agent
from tunix.rl.agentic.environments import base_environment
from tunix.rl.agentic.parser.chat_template_parser import parser as chat_template_parser
from tunix.rl.agentic.parser.tool_parser import qwen_parser

from described_goals import DescriberJudge, GoalArchive, Record, after_thinking, recommended_sampling
from webshop_remote import RemoteWebShop

SYSTEM_PROMPT = ('You are an agent on a shopping website. You act on your own: there is no user to talk to. Each turn, '
                 'think, then call exactly one tool.')
TOOLS = [
    {'type': 'function', 'function': {
        'name': 'search', 'description': "Submit text to the page's search box. Only possible when the page has one.",
        'parameters': {'type': 'object', 'properties': {'query': {'type': 'string', 'description': 'The text to submit.'}},
                       'required': ['query']}}},
    {'type': 'function', 'function': {
        'name': 'click', 'description': "Click one of the page's clickable elements, copied exactly from the page's list.",
        'parameters': {'type': 'object', 'properties': {
            'element': {'type': 'string', 'description': "The element's text, copied exactly from the page's list."}},
            'required': ['element']}}},
]
ARGUMENT = {'search': 'query', 'click': 'element'}
DUMPED_GROUPS = 8  # practice groups per iteration whose first episode goes to the sample dump
MAX_SKIPPED_IN_A_ROW = 10  # iterations with too few rows to train on before the run stops


def parse_args():
    parser = argparse.ArgumentParser()
    add = parser.add_argument
    add('--run-dir', required=True)
    add('--seed', type=int, required=True)
    add('--minibatches', type=int, required=True, help='optimizer updates per iteration')
    add('--goals-per-iteration', type=int, required=True, help='each practised by a group of num_generations episodes')
    add('--goal-deletion', choices=['none', 'zero_variance'], required=True)
    add('--judge-sees-source', type=int, required=True, help="show the judge the goal's source trajectory")
    add('--judge-urls', required=True, help='comma-separated vLLM replicas serving the describer and judge')
    add('--judge-max-tokens', type=int, required=True, help='generated tokens per describer or judge call')
    add('--max-turns', type=int, required=True)
    add('--max-turn-tokens', type=int, required=True, help='generated tokens per turn (thinking and tool call)')
    add('--max-page-chars', type=int, required=True)
    add('--eval-every', type=int, required=True)
    add('--eval-goals', type=int, required=True, help='human dev goals (indices 500-1500) per evaluation')
    add('--test-goals', type=int, required=True, help='human test goals (indices 0-500), evaluated after training')
    return parser.parse_args(shlex.split(os.environ['WEBSHOP_ARGS']))


def create_dataset(size):
    """Tunix's data module: placeholders that only pace its loop. Batches of --minibatches of them, one per iteration
    (Tunix makes one optimizer update per placeholder); the learner builds each iteration's episodes itself."""
    import grain  # pylint: disable=import-outside-toplevel
    return grain.MapDataset.source([{'prompts': 'webshop'}] * size)


def code_sha1():
    """Hash of the code and launch configs (src/, scripts/, configs/), saved with each run: the remote checkouts are
    copies, not git repositories."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    digest = hashlib.sha1()
    for directory in ('src', 'scripts', 'configs'):
        for root, _, names in sorted(os.walk(os.path.join(repo, directory))):
            for name in sorted(names):
                if name.endswith(('.py', '.sh', '.yaml')) and not name.startswith('.'):  # not macOS ._ files
                    with open(os.path.join(root, name), 'rb') as f:
                        digest.update(os.path.relpath(os.path.join(root, name), repo).encode() + f.read())
    return digest.hexdigest()


def first_user_message(instruction, start_page):
    return f'{instruction}\n\n{start_page}'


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
        return super().parse(after_thinking(model_response))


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
    """One WebShop browser session (src/webshop_remote.py). The first observation is the instruction and the start
    page; each turn's tool call is a search or a click, answered with the page it leads to. Buying ends the episode,
    with WebShop's score against the task's goal as reward if it has one (evaluation). `record` keeps what the
    episode showed, for the describer and judge."""

    def __init__(self, task, shop, max_turns, max_page_chars, **kwargs):
        super().__init__(task, max_steps=max_turns, **kwargs)
        self.shop, self.max_page_chars = shop, max_page_chars
        self.session, self.valid_turns, self.record = None, [], None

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
        self.record = Record(self._page(), [])
        return first_user_message(self.task['instruction'], self.record.start)

    def _step_impl(self, action):
        # action: ToolAgent's calls [{'id', 'function': {'name', 'arguments'}}], or its stand-in 'finish' call when
        # the response made none, which gets a user message (there is no call to respond to).
        name, arguments = action[0]['function']['name'], action[0]['function']['arguments']
        no_call, command = name == 'finish', None
        if no_call:
            shown, error = 'none (no valid tool call)', 'No tool call. Call exactly one tool: search or click.'
        elif len(action) > 1:
            shown, error = 'several tool calls', 'Several tool calls: call exactly one tool per turn. Nothing was done.'
        else:
            if isinstance(arguments, str):  # ToolAgent passes dict arguments as JSON, any other value as parsed
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    pass
            if isinstance(arguments, dict):
                shown = f"{name}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in arguments.items())})"
                key = ARGUMENT.get(name)  # None for an unknown tool
                if list(arguments) == [key] and isinstance(arguments[key], str) and arguments[key].strip():
                    command = f'{name}[{arguments[key]}]'
            else:
                shown = f'{name}({arguments if isinstance(arguments, str) else json.dumps(arguments)})'
            error = ('Invalid call: nothing happened. Search only on a page with a search box; click only an element '
                     "copied exactly from the page's list.")
        valid = command is not None and self.session.step(command)
        self.valid_turns.append(valid)
        # An invalid turn leaves the page as it was: repeat what can be done on it, which may be many turns back.
        output = self._page() if valid else f'{error}\n\n{self._actions()}'
        self.record.steps.append((shown, output))
        purchase = self.session.purchase
        reward = self.shop.score(purchase, self.task['goal']) if purchase and self.task['goal'] else 0.0
        observation = output if no_call else {'tool_outputs': {action[0]['id']: output}}
        return base_environment.EnvStepResult(observation, reward, purchase is not None, {})

    def close(self):
        if self.session is not None:
            self.session.close()


@dataclasses.dataclass
class Episode:
    trajectory: dict  # Tunix's trajectory engine output ('Token' mode)
    env: WebShopEnv

    @property
    def purchase(self):
        return self.env.session.purchase

    @property
    def score(self):
        """WebShop's score of the purchase against the task's goal (0 without either)."""
        return self.trajectory['trajectory_reward']


class DescribedGoalsLearner(agentic_grpo_learner.GRPOLearner):
    """Tunix's agentic GRPO learner running described-goal iterations: its rollout producer runs each iteration's
    episodes and turns the judged groups into one training example, split into --minibatches updates."""

    def __init__(self, rl_engine, algo_config, reward_fns, chat_parser):
        if (reward_fns or algo_config.beta != 0.0 or algo_config.sampler_is != 'token'
                or rl_engine.cluster_config.training_config.max_seq_token_per_tpu is None):
            raise ValueError('the learner scores episodes itself (no reward_functions), has no KL term (beta 0), and '
                             'needs TIS (sampler_is=token) and sequence packing (minibatches are split before packing)')
        self.args = args = parse_args()
        # Evaluation (rollouts in Mode.EVAL) samples with the model's recommended settings.
        train_config = rl_engine.cluster_config.rollout_config
        rl_engine.cluster_config = dataclasses.replace(rl_engine.cluster_config, rollout_config={
            rl_cluster.Mode.TRAIN: train_config,
            rl_cluster.Mode.EVAL: dataclasses.replace(train_config,
                                                      **recommended_sampling(rl_engine.tokenizer.name_or_path))})
        super().__init__(rl_engine=rl_engine, algo_config=algo_config, chat_parser=QwenChatParser(chat_parser.tokenizer))
        self.system_prompt = system_prompt(self.tokenizer)
        self.shop = RemoteWebShop(os.environ['WEBSHOP_SOCKET'])
        self.rng = random.Random(args.seed)
        # Every check comes before samples/ is created (the marker of a used run name).
        # WebShop's baseline splits: test 0-500, dev 500-1500, train 1500+.
        if not (0 < args.eval_goals <= 1000 and 0 < args.test_goals <= 500):
            raise ValueError('need 1-1000 dev goals and 1-500 test goals')
        self.human_test = self.shop.human_goals(0, args.test_goals)
        self.human_dev = self.shop.human_goals(500, 500 + args.eval_goals)
        self.describer_judge = DescriberJudge(args.judge_urls.split(','), args.judge_max_tokens)
        self.archive = GoalArchive(args.goal_deletion == 'zero_variance')
        os.makedirs(os.path.join(args.run_dir, 'samples'))  # raises if the run exists: runs are not resumable
        with open(os.path.join(args.run_dir, 'args.json'), 'w') as f:
            json.dump(dict(vars(args), algo_config=dataclasses.asdict(algo_config), code_sha1=code_sha1(),
                           judge_model=self.describer_judge.model, judge_prompt_budget=self.describer_judge.prompt_budget,
                           judge_sampling=self.describer_judge.sampling), f, indent=1, default=str)
        self.metrics_file = open(os.path.join(args.run_dir, 'metrics.jsonl'), 'a')

    # ----- rollouts

    def _model_call(self, chat_lists, env, max_generation_steps):
        prompt = self.chat_parser.parse(chat_lists, add_generation_prompt=True, is_first_msg=True)
        mode = rl_cluster.Mode.EVAL if env.task['kind'] == 'eval' else rl_cluster.Mode.TRAIN
        return self.rl_engine.generate(prompts=[prompt], mode=mode,
                                       max_generation_steps=min(max_generation_steps, self.args.max_turn_tokens))

    async def _episodes(self, tasks, on_finished):
        """One episode per task, run by Tunix's rollout orchestrator; Episodes in task order. on_finished(index,
        Episode) is called as each one ends."""
        orchestrator = self._build_orchestrator()
        envs = [WebShopEnv(task, self.shop, self.args.max_turns, self.args.max_page_chars, group_id=i, pair_index=0)
                for i, task in enumerate(tasks)]
        producer = asyncio.create_task(orchestrator.run_producers_from_stream(
            [(WebShopAgent(self.system_prompt), env) for env in envs], group_size=1,
            group_key_fn=lambda _, env, __: env.extra_kwargs['group_id'], collect_mode='Token'))
        await asyncio.sleep(0)  # the producer sets up the orchestrator's queue when it first runs (as Tunix does)
        episodes = {}
        async for batch in orchestrator.yield_batches(batch_size=1):
            for item in batch:
                episodes[item.prompt_id] = Episode(item.traj, envs[item.prompt_id])
                if on_finished:
                    on_finished(item.prompt_id, episodes[item.prompt_id])
        await producer
        return [episodes[i] for i in range(len(envs))]

    def _response_cut(self, episode):
        """Per response: whether it was cut off at the token limit (QwenChatParser appended its <|im_end|>, untrained)."""
        tokens = episode.trajectory['conversation_tokens']
        ends = np.flatnonzero(np.diff(np.concatenate([[0], episode.trajectory['conversation_masks'], [0]])) == -1)
        return [bool(tokens[end - 1] != self.chat_parser.eot_id) for end in ends]

    def _fits_first_prompt(self, goal_text, start_page):
        """Whether an episode with this instruction has a first prompt within rollout_config.max_prompt_length."""
        prompt = self.chat_parser.parse([{'role': 'system', 'content': self.system_prompt},
                                         {'role': 'user', 'content': first_user_message(goal_text, start_page)}],
                                        add_generation_prompt=True, is_first_msg=True)
        return (len(self.tokenizer.encode(prompt, add_special_tokens=False))
                <= self.rl_engine.get_rollout_config(rl_cluster.Mode.TRAIN).max_prompt_length)

    def _retokenized(self, episode):
        """Whether the episode's trained tokens differ from its chat tokenized afresh. Each turn's prompt is the chat
        rendered as text, so a response sampled as a token sequence the tokenizer would not produce reached the next
        turns re-tokenized; the TIS weights then compare log-probs under slightly different contexts."""
        row = self._row(episode, 0.0)
        trained = np.concatenate([row['prompt'], row['completion']])
        text = self.chat_parser.parse(episode.trajectory['conversation_text'], is_first_msg=True)
        return not np.array_equal(self.tokenizer.encode(text, add_special_tokens=False)[:len(trained)], trained)

    def _cap_hits(self, prefix, episodes):
        """How often each cap bound: episodes stopped by the token budget or the turn limit (without buying), and
        responses cut off at the per-turn token limit."""
        return {f'{prefix}truncated': statistics.mean(e.trajectory['status'] == 'MAX_CONTEXT_LIMIT_REACHED'
                                                      for e in episodes),
                f'{prefix}turn_limit': statistics.mean(len(e.env.valid_turns) >= self.args.max_turns
                                                       and e.purchase is None for e in episodes),
                f'{prefix}response_cut': statistics.mean(cut for e in episodes for cut in self._response_cut(e))}

    # ----- training rows

    def _row(self, episode, advantage):
        """A training row: the episode's tokens up to its last trained one, behind its first prompt as sampled."""
        trajectory = episode.trajectory
        prompt = np.asarray(trajectory['prompt_tokens'])
        prompt = prompt[np.argmax(prompt != self.rl_engine.rollout.pad_id()):]  # vLLM's tokenization, left-padded
        mask = np.asarray(trajectory['conversation_masks'])
        end = np.flatnonzero(mask)[-1] + 1
        return dict(prompt=prompt, completion=np.asarray(trajectory['conversation_tokens'])[:end], mask=mask[:end],
                    rollout_logps=np.asarray(trajectory['old_logprobs'], np.float32)[:end], advantage=advantage)

    def _group_rows(self, episodes, rewards):
        """Dr. GRPO rows of one group (reward minus the group mean); none without reward variance."""
        if len(set(rewards)) < 2:
            return []
        advantages = function_registry.get_advantage_estimator(self.algo_config.advantage_estimator)(
            rewards=np.asarray(rewards, np.float32), num_generations=len(rewards))
        return [self._row(e, float(a)) for e, a in zip(episodes, advantages)]

    def _example(self, rows):
        """The rows, shuffled, as one training example padded to its longest prompt and completion."""
        rows = self.rng.sample(rows, len(rows))
        pad = self.rl_engine.rollout.pad_id()
        prompt_width, width = max(len(r['prompt']) for r in rows), max(len(r['completion']) for r in rows)
        prompts = np.stack([agentic_utils.left_pad(r['prompt'], prompt_width, pad) for r in rows])
        right = lambda key, value, dtype: np.stack([agentic_utils.right_pad(r[key], width, value, dtype) for r in rows])
        return agentic_rl_learner.TrainExample(
            prompt_ids=prompts, prompt_mask=prompts != pad, completion_ids=right('completion', pad, np.int32),
            completion_mask=right('mask', 0, np.float32), advantages=np.array([r['advantage'] for r in rows], np.float32),
            ref_per_token_logps=None, old_per_token_logps=right('rollout_logps', 0.0, np.float32))

    # ----- the loop

    async def _producer(self, orchestrator, prompt_queue, train_data_queue):
        """Runs one iteration per batch Tunix puts in prompt_queue (after its weight sync), and the final evaluation
        when it signals the end. An iteration with too few rows to train on is logged untrained and the next one runs
        in its place, so every run makes the same number of updates."""
        del orchestrator  # each phase runs its own: an orchestrator serves one stream of episodes
        loop = asyncio.get_running_loop()
        iteration, metrics, put_time = 0, None, None
        try:
            while True:
                batch = await loop.run_in_executor(None, prompt_queue.get)
                if metrics is not None:  # the previous iteration's training (and weight sync) has finished
                    self._log(dict(metrics, **{'time/train': time.time() - put_time}))
                if batch is None:
                    self._log({'iteration': iteration, **await self._evaluate(iteration, final=True)})
                    return
                example, skipped = None, 0
                while example is None:
                    if skipped == MAX_SKIPPED_IN_A_ROW:
                        raise RuntimeError(f'{skipped} iterations in a row had too few rows to train on')
                    example, metrics = await self._iteration(iteration)
                    iteration += 1
                    if example is None:
                        self._log(metrics)
                        skipped += 1
                train_data_queue.put(example)
                put_time = time.time()
        finally:
            train_data_queue.put(None)
            prompt_queue.put(None)

    async def _iteration(self, iteration):
        """Evaluation when due, then practice: (the training example, or None if too few rows; metrics)."""
        args, metrics = self.args, {'iteration': iteration}
        if iteration % args.eval_every == 0:
            metrics.update(await self._evaluate(iteration, final=False))
        goals = self.archive.sample(args.goals_per_iteration, self.rng)
        group_size = self.algo_config.num_generations
        calls = {}  # episode index -> (judgment, description) tasks, started as the episode ends

        def judge_and_describe(index, episode):
            goal = goals[index // group_size]
            source = goal.source_record if args.judge_sees_source else None
            calls[index] = (asyncio.create_task(self.describer_judge.judge(goal.text, episode.env.record, source)),
                            asyncio.create_task(self.describer_judge.describe(episode.env.record)))

        start = time.time()
        attempts = await self._episodes([dict(kind='practice', instruction=goal.text, goal=None)
                                         for goal in goals for _ in range(group_size)], judge_and_describe)
        rollouts_end = time.time()
        judgments = await asyncio.gather(*(calls[i][0] for i in range(len(attempts))))
        descriptions = await asyncio.gather(*(calls[i][1] for i in range(len(attempts))))
        metrics['time/practice'] = time.time() - start

        rewards = [0 if j.value is None else j.value for j in judgments]
        rows = []
        for g, goal in enumerate(goals):
            group = slice(g * group_size, (g + 1) * group_size)
            rows += self._group_rows(attempts[group], rewards[group])
            self.archive.count_group(goal, rewards[group], iteration)
        deleted = sum(goal.deleted == iteration for goal in self.archive.goals)
        # A goal whose first prompt would exceed rollout_config.max_prompt_length is dropped like an unparsed one:
        # vLLM would still run its episodes, but their rows could not be trained on.
        too_long = {i for i, d in enumerate(descriptions)
                    if d.value is not None and not self._fits_first_prompt(d.value, attempts[i].env.record.start)}
        added = [self.archive.add(d.value, (iteration, i), attempts[i].env.record)
                 for i, d in enumerate(descriptions) if d.value is not None and i not in too_long]
        self._save_archive(added)
        self._dump_practice(iteration, goals, attempts, judgments, descriptions)

        skipped = len(rows) < args.minibatches
        metrics.update({
            'archive/live': len(self.archive.live()), 'archive/added': len(added), 'archive/deleted': deleted,
            'archive/total_ever': len(self.archive.goals),
            'archive/seed_draws': sum(goal.source_record is None for goal in goals),
            'describe/parse_failure': statistics.mean(d.value is None for d in descriptions),
            'describe/too_long': len(too_long) / len(descriptions),
            'describe/cut_off': statistics.mean(d.cut_off for d in descriptions),
            'describe/prompt_cut_rate': statistics.mean(d.prompt_cut for d in descriptions),
            'describe/goal_chars': statistics.mean(len(goal.text) for goal in added) if added else 0.0,
            'describe/distinct_goals': len({goal.text for goal in added}),
            'describe/time': max(0.0, max(d.finished for d in descriptions) - rollouts_end),
            'judge/parse_failure': statistics.mean(j.value is None for j in judgments),
            'judge/cut_off': statistics.mean(j.cut_off for j in judgments),
            'judge/prompt_cut_rate': statistics.mean(j.prompt_cut for j in judgments),
            **dict(zip(('judge/latency_p50', 'judge/latency_p90'),
                       np.percentile([j.latency for j in judgments], [50, 90]).tolist())),
            'judge/time': max(0.0, max(j.finished for j in judgments) - rollouts_end),
            'practice/success': statistics.mean(rewards),
            'practice/purchase_rate': statistics.mean(e.purchase is not None for e in attempts),
            'practice/invalid_turn_rate': statistics.mean(not v for e in attempts for v in e.env.valid_turns),
            'practice/turns': statistics.mean(len(e.env.valid_turns) for e in attempts),
            'practice/retokenized': statistics.mean(self._retokenized(e) for e in attempts),
            **self._cap_hits('practice/', attempts),
            # A group with reward variance trains all its episodes.
            'learn/rows': len(rows), 'learn/groups_with_variance': len(rows) // group_size,
            'learn/skipped_update': int(skipped)})
        return (None if skipped else self._example(rows)), metrics

    async def _evaluate(self, iteration, final):
        """One episode per human dev goal (after training also the test goals), scored by WebShop's reward. Per-goal
        scores are saved for paired comparisons."""
        start = time.time()
        goal_sets = [('human', self.human_dev)] + ([('test_human', self.human_test)] if final else [])
        episodes = await self._episodes([dict(kind='eval', instruction=goal['instruction_text'], goal=goal)
                                         for _, goals in goal_sets for goal in goals], None)
        metrics, offset = {}, 0
        for name, goals in goal_sets:
            group, offset = episodes[offset:offset + len(goals)], offset + len(goals)
            scores = [e.score for e in group]
            self._dump_eval(iteration, name, group[:6])
            with open(os.path.join(self.args.run_dir, 'samples', f'iter{iteration:04d}_eval_{name}_scores.json'),
                      'w') as f:
                json.dump([dict(asin=g['asin'], human_index=g['human_index'], score=s) for g, s in zip(goals, scores)], f)
            metrics.update({f'eval/{name}_score': statistics.mean(scores),
                            f'eval/{name}_success': statistics.mean(s == 1.0 for s in scores),
                            f'eval/{name}_purchase_rate': statistics.mean(e.purchase is not None for e in group),
                            **self._cap_hits(f'eval/{name}_', group)})
        metrics['time/eval'] = time.time() - start
        return metrics

    # ----- outputs

    def _save_archive(self, new_goals):
        """archive.jsonl: every goal so far without its source record (rewritten each iteration);
        archive_sources.jsonl.gz: the new goals' source records (appended)."""
        path = os.path.join(self.args.run_dir, 'archive.jsonl')
        with open(path + '.tmp', 'w') as f:  # replaced whole, so a run stopped while writing keeps the last one
            f.writelines(json.dumps({k: v for k, v in vars(goal).items() if k != 'source_record'}) + '\n'
                         for goal in self.archive.goals)
        os.replace(path + '.tmp', path)
        with gzip.open(os.path.join(self.args.run_dir, 'archive_sources.jsonl.gz'), 'at') as f:
            f.writelines(json.dumps(dict(id=goal.id, source=goal.source_record.render())) + '\n' for goal in new_goals)

    def _dump_practice(self, iteration, goals, attempts, judgments, descriptions):
        group_size = self.algo_config.num_generations
        with open(os.path.join(self.args.run_dir, 'samples', f'iter{iteration:04d}_practice.txt'), 'w') as f:
            for g, goal in enumerate(goals[:DUMPED_GROUPS]):
                i = g * group_size
                judgment, description = judgments[i], descriptions[i]
                f.write(f'=== goal {goal.id} (from {goal.source_episode}): {goal.text}\n\n'
                        f'{attempts[i].env.record.render()}\n\n'
                        f'--- judge: {judgment.value} (cut off: {judgment.cut_off}, prompt cut: {judgment.prompt_cut})\n'
                        f'{judgment.text[-1500:]}\n\n'
                        f'--- described goal: {description.value}\n\n')

    def _dump_eval(self, iteration, name, episodes):
        with open(os.path.join(self.args.run_dir, 'samples', f'iter{iteration:04d}_eval_{name}.txt'), 'w') as f:
            for episode in episodes:
                for message in episode.trajectory['conversation_text'][1:]:  # after the system prompt
                    content = message['content']
                    content = content if len(content) <= 1500 else f'{content[:500]} [...] {content[-800:]}'
                    f.write(f"--- {message['role']}:\n{content}\n")
                if episode.purchase is not None:
                    f.write(f"PURCHASED {episode.purchase['asin']} {episode.purchase['title'][:100]!r} "
                            f"options={episode.purchase['options']} price={episode.purchase['price']:.2f}\n")
                f.write(f'score={episode.score}\n\n')

    def _log(self, metrics):
        print(json.dumps(metrics), flush=True)
        self.metrics_file.write(json.dumps(metrics) + '\n')
        self.metrics_file.flush()


def install():
    """Routes Tunix's agentic GRPO CLI (training_mode agentic_grpo) to DescribedGoalsLearner, and splits each
    iteration's example into --minibatches updates."""
    minibatches = parse_args().minibatches
    agentic_grpo_learner.GRPOLearner = DescribedGoalsLearner  # grpo_main imports it when training starts
    pack_sequences = rl_utils.pack_sequences

    def pack_minibatches(item_iterator, max_token_budget, sequences_per_update, **kwargs):
        del sequences_per_update  # an iteration's row count varies; each of its minibatches is one update
        for (example,) in item_iterator:
            for rows in np.array_split(np.arange(example.completion_ids.shape[0]), minibatches):
                minibatch = rl_utils.get_batch_slice(example, slice(rows[0], rows[-1] + 1))
                yield from pack_sequences(iter([[minibatch]]), max_token_budget, sequences_per_update=len(rows),
                                          **kwargs)

    rl_utils.pack_sequences = pack_minibatches
