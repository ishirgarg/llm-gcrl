"""Goals written by an LLM from the policy's own trajectories, and an LLM judge of attempts at them
(experiments/exp2_described_goals/SPEC.md). Both roles are one frozen model served by vLLM on other hosts
(scripts/judge_server.sh). They see only the actions taken and the observations returned: never the policy's
reasoning, its instruction, or anything that says what the environment is.
"""
import asyncio
import dataclasses
import json
import os
import re
import time
import urllib.request

import aiohttp
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

OPEN_GOAL = 'There is no specific task: do whatever you like.'

DESCRIBE_PROMPT = """Below is a record of an agent acting in an environment: the observations it received and the \
actions it took.

Write the task this agent accomplished, as an instruction that could have been given to it before it started. \
Another agent starting from the same initial observation will be given your instruction, and its attempt will be \
checked against it. Describe the end result the agent reached, not the steps it took to get there. Do not refer to \
this record (for example "the item it clicked"): the instruction must make sense on its own.

Record:
{record}

Give the instruction between <goal> and </goal>."""

JUDGE_PROMPT = """Below are a task and a record of an agent's attempt at it in an environment: the observations it \
received and the actions it took.

Decide whether the task was accomplished by the end of the attempt. Judge only from what the record shows.

Task: {goal}
{reference}
Attempt:
{record}

Answer <verdict>YES</verdict> or <verdict>NO</verdict>."""

REFERENCE = """
For reference, here is a record of another attempt that accomplished this task:
{record}
"""

RETRIES = 3  # per call, each on another replica; then the run stops (a missing judgment is never taken as a 0)
RETRY_PAUSE = 30  # seconds before a retry, to ride out a replica restart or a network blip
CALL_TIMEOUT = 1800  # seconds per call, including time queued on the server
STARTUP_TIMEOUT = 3600  # seconds to wait for every replica to come up


@dataclasses.dataclass
class Record:
    """What an episode showed: the first observation (without the instruction), then each step's action and the
    observation it led to."""
    start: str
    steps: list  # (action, observation)

    def render(self, omitted=0):
        """The record as text, leaving out the first `omitted` steps."""
        parts = [f'Initial observation:\n{self.start}']
        if omitted:
            parts.append(f'[{omitted} earlier steps omitted]')
        parts += [f'Step {number}\nAction: {action}\nObservation:\n{observation}'
                  for number, (action, observation) in enumerate(self.steps[omitted:], omitted + 1)]
        parts.append(f'The episode ended after step {len(self.steps)}.')
        return '\n\n'.join(parts)


@dataclasses.dataclass
class Goal:
    id: int
    text: str
    source_episode: tuple | None  # (iteration, index) of the practice episode it describes; None for the open goal
    source_record: Record | None
    created: int
    attempts: int = 0
    successes: int = 0
    deleted: int | None = None  # iteration


class GoalArchive:
    """Every goal ever added, starting from the open goal. Practice goals are drawn uniformly from the live ones; with
    delete_zero_variance, a practice group whose rewards are all equal deletes its goal (never the open goal)."""

    def __init__(self, delete_zero_variance):
        self.delete_zero_variance = delete_zero_variance
        self.goals = [Goal(0, OPEN_GOAL, None, None, 0)]

    def live(self):
        return [goal for goal in self.goals if goal.deleted is None]

    def sample(self, count, rng):
        return rng.choices(self.live(), k=count)

    def add(self, text, source_episode, source_record):
        self.goals.append(Goal(len(self.goals), text, source_episode, source_record, created=source_episode[0]))
        return self.goals[-1]

    def count_group(self, goal, rewards, iteration):
        goal.attempts += len(rewards)
        goal.successes += sum(rewards)
        if self.delete_zero_variance and goal.source_record is not None and len(set(rewards)) == 1:
            goal.deleted = iteration


def recommended_sampling(model_dir):
    """A model's recommended sampling settings, as its generation_config.json states them (KeyError if it does not)."""
    with open(os.path.join(model_dir, 'generation_config.json')) as f:
        config = json.load(f)
    return {key: config[key] for key in ('temperature', 'top_p', 'top_k')}


def after_thinking(text):
    """A Qwen3 response's answer after its reasoning; empty if the reasoning never ended."""
    _, thinking_end, answer = text.rpartition('</think>')
    return answer if thinking_end else ''


def parse_answer(text, tag):
    """The text inside the last <tag>...</tag> after the reasoning, or None if there is none or it is empty."""
    found = re.findall(rf'<{tag}>(.*?)</{tag}>', after_thinking(text), re.DOTALL)
    return (found[-1].strip() or None) if found else None


def parse_verdict(text):
    """1 for YES, 0 for NO, None otherwise."""
    return {'YES': 1, 'NO': 0}.get((parse_answer(text, 'verdict') or '').upper())


def fit_prompt(tokenizer, budget, make_prompt, records):
    """The chat prompt (thinking on) for make_prompt(*rendered records) within `budget` tokens, dropping whole steps
    from the start of the longest record that has any left until it fits; and whether any were dropped."""
    omitted = [0] * len(records)
    while True:
        rendered = [record.render(k) for record, k in zip(records, omitted)]
        prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': make_prompt(*rendered)}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=True)
        if len(tokenizer.encode(prompt)) <= budget:
            return prompt, any(omitted)
        cuttable = [i for i, record in enumerate(records) if omitted[i] < len(record.steps)]
        if not cuttable:
            raise ValueError(f'a prompt exceeds {budget} tokens with every step omitted')
        omitted[max(cuttable, key=lambda i: len(rendered[i]))] += 1


@dataclasses.dataclass
class Output:
    value: object  # the goal text or the verdict (1 / 0); None if the output has none
    text: str
    cut_off: bool  # stopped at the token limit
    prompt_cut: bool  # steps were left out to fit the prompt budget
    latency: float
    finished: float  # time.time()


class DescriberJudge:
    """The describer and judge: one model served by vLLM replicas, called through the OpenAI-compatible completions
    endpoint, each call on the replica with the fewest calls in flight."""

    def __init__(self, urls, max_tokens):
        self.urls, self.max_tokens = urls, max_tokens
        models = [self._wait_for_model(url) for url in urls]
        if len({m['id'] for m in models}) != 1 or len({m['max_model_len'] for m in models}) != 1:
            raise ValueError(f'the replicas serve different models: {models}')
        self.model = models[0]['id']
        self.prompt_budget = models[0]['max_model_len'] - max_tokens
        path = snapshot_download(self.model, allow_patterns=['*.json', '*.txt'])  # tokenizer and generation config
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.sampling = recommended_sampling(path)
        self.in_flight = dict.fromkeys(urls, 0)
        self.session = None  # created in the event loop that makes the calls

    @staticmethod
    def _wait_for_model(url):
        print(f'waiting for the describer/judge at {url}', flush=True)
        deadline = time.time() + STARTUP_TIMEOUT
        while True:
            try:
                with urllib.request.urlopen(f'{url}/v1/models', timeout=30) as response:
                    (model,) = json.load(response)['data']
                    return model
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(10)

    async def describe(self, record):
        prompt, cut = fit_prompt(self.tokenizer, self.prompt_budget, lambda r: DESCRIBE_PROMPT.format(record=r),
                                 [record])
        return await self._call(prompt, cut, lambda text: parse_answer(text, 'goal'))

    async def judge(self, goal, record, source):
        """Whether `record` accomplishes the goal (text), shown with a source record that did if one is given."""
        if source is None:
            make = lambda r: JUDGE_PROMPT.format(goal=goal, reference='', record=r)
            records = [record]
        else:
            make = lambda r, s: JUDGE_PROMPT.format(goal=goal, reference=REFERENCE.format(record=s), record=r)
            records = [record, source]
        prompt, cut = fit_prompt(self.tokenizer, self.prompt_budget, make, records)
        return await self._call(prompt, cut, parse_verdict)

    async def _call(self, prompt, prompt_cut, parse):
        if self.session is None:
            self.session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                                 timeout=aiohttp.ClientTimeout(total=CALL_TIMEOUT, sock_connect=60))
        payload = dict(model=self.model, prompt=prompt, max_tokens=self.max_tokens, **self.sampling)
        start, failed = time.time(), set()
        for attempt in range(RETRIES + 1):
            if attempt:
                await asyncio.sleep(RETRY_PAUSE)
            url = min([u for u in self.urls if u not in failed] or self.urls, key=self.in_flight.get)
            self.in_flight[url] += 1
            try:
                async with self.session.post(f'{url}/v1/completions', json=payload) as response:
                    response.raise_for_status()
                    (choice,) = (await response.json())['choices']
                break
            except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                if attempt == RETRIES:
                    raise RuntimeError(f'{RETRIES + 1} calls to the describer/judge failed') from error
                failed.add(url)
            finally:
                self.in_flight[url] -= 1
        cut_off = choice['finish_reason'] == 'length'
        return Output(None if cut_off else parse(choice['text']), choice['text'], cut_off, prompt_cut,
                      time.time() - start, time.time())
