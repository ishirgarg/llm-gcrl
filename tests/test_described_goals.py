"""Tests for the described goals' record, prompts, parsing and archive (src/described_goals.py). Run in the TPU venv
(the Qwen3 tokenizer):
  python -m pytest tests/test_described_goals.py
"""
import asyncio
import os
import random
import sys

import aiohttp
import pytest
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import described_goals  # noqa: E402
from described_goals import (DESCRIBE_PROMPT, JUDGE_PROMPT, REFERENCE, DescriberJudge, GoalArchive,  # noqa: E402
                             Record, fit_prompt, parse_answer, parse_verdict)


def test_prompts_do_not_say_what_the_environment_is():
    prompts = [DESCRIBE_PROMPT.format(record=''), JUDGE_PROMPT.format(goal='', reference=REFERENCE.format(record=''),
                                                                      record='')]
    for prompt in prompts:
        for word in ('shop', 'website', 'product', 'buy', 'purchase', 'store'):
            assert word not in prompt.lower()


def test_answers_are_read_after_the_reasoning_only():
    assert parse_answer('<think>\n<goal>a</goal>\n</think>\n\n<goal> b </goal> or <goal>c</goal>', 'goal') == 'c'
    assert parse_answer('<think>\n<goal>a</goal>\n</think>\n\nno tag', 'goal') is None
    assert parse_answer('<think>\ncut off <goal>a</goal>', 'goal') is None
    assert parse_answer('</think><goal>unclosed', 'goal') is None
    assert parse_answer('</think><goal>  </goal>', 'goal') is None
    assert parse_verdict('<think>x</think>\n<verdict>YES</verdict>') == 1
    assert parse_verdict('<think>x</think>\n<verdict> no </verdict>') == 0
    assert parse_verdict('<think>x</think>\n<verdict>maybe</verdict>') is None
    assert parse_verdict('<think>x <verdict>YES</verdict>') is None


def test_archive_draws_live_goals_and_never_deletes_the_open_goal():
    archive, rng = GoalArchive(delete_zero_variance=True), random.Random(0)
    (seed,) = archive.goals
    archive.count_group(seed, [1] * 8, 0)
    a = archive.add('goal a', (0, 0), Record('start', []))
    b = archive.add('goal b', (0, 1), Record('start', []))
    archive.count_group(a, [0, 1, 0, 0, 0, 0, 0, 0], 1)
    archive.count_group(b, [0] * 8, 1)
    assert (seed.deleted, a.deleted, b.deleted) == (None, None, 1)
    assert (a.attempts, a.successes, seed.successes) == (8, 1, 8)
    assert set(g.id for g in archive.sample(200, rng)) == {seed.id, a.id}
    keeping = GoalArchive(delete_zero_variance=False)
    c = keeping.add('goal c', (0, 0), Record('start', []))
    keeping.count_group(c, [1] * 8, 1)
    assert c.deleted is None


@pytest.fixture(scope='module')
def tokenizer():
    return AutoTokenizer.from_pretrained('Qwen/Qwen3-1.7B')


def test_prompts_are_cut_by_whole_steps_from_the_start(tokenizer):
    record = Record('start page', [(f'click(element="{i}")', f'page {i} ' + 'word ' * 200) for i in range(10)])
    make = lambda r: DESCRIBE_PROMPT.format(record=r)
    whole, cut = fit_prompt(tokenizer, 10 ** 6, make, [record])
    assert not cut and '<think>' not in whole and whole.endswith('<|im_start|>assistant\n')
    budget = len(tokenizer.encode(whole)) - 500
    prompt, cut = fit_prompt(tokenizer, budget, make, [record])
    assert cut and len(tokenizer.encode(prompt)) <= budget
    assert 'Initial observation:\nstart page\n\n[3 earlier steps omitted]\n\nStep 4\n' in prompt
    assert 'Step 10\n' in prompt and 'The episode ended after step 10.' in prompt
    short = Record('start page', record.steps[:2])
    make = lambda r, s: JUDGE_PROMPT.format(goal='g', reference=REFERENCE.format(record=s), record=r)
    prompt, cut = fit_prompt(tokenizer, budget, make, [short, record])  # the longer record is cut
    assert cut and prompt.count('earlier steps omitted') == 1 and 'Step 2\n' in prompt
    prompt, _ = fit_prompt(tokenizer, budget - 1500, make, [short, record])  # cut down past the short record
    assert '[10 earlier steps omitted]' in prompt and prompt.count('earlier steps omitted') == 2
    with pytest.raises(ValueError):
        fit_prompt(tokenizer, 50, make, [short, record])


class FakeSession:
    """aiohttp's session.post for replicas at http://dead* (connection refused) and http://live*."""

    def __init__(self, finish_reason):
        self.finish_reason, self.posted = finish_reason, []

    def post(self, url, json):
        self.posted.append(url)
        session = self

        class Response:
            async def __aenter__(self):
                if url.startswith('http://dead'):
                    raise aiohttp.ClientConnectionError('refused')
                return self

            async def __aexit__(self, *exc):
                pass

            def raise_for_status(self):
                pass

            async def json(self):
                return {'choices': [{'text': '<think>x</think>\n<verdict>YES</verdict>',
                                     'finish_reason': session.finish_reason}]}

        return Response()


def client(urls, finish_reason):
    describer_judge = DescriberJudge.__new__(DescriberJudge)  # without waiting for servers
    describer_judge.urls, describer_judge.model, describer_judge.max_tokens, describer_judge.sampling = urls, 'm', 9, {}
    describer_judge.in_flight, describer_judge.session = dict.fromkeys(urls, 0), FakeSession(finish_reason)
    return describer_judge


def test_calls_retry_on_other_replicas_and_cut_off_outputs_have_no_value(monkeypatch):
    monkeypatch.setattr(described_goals, 'RETRY_PAUSE', 0)
    describer_judge = client(['http://dead1', 'http://dead2', 'http://live'], 'stop')
    output = asyncio.run(describer_judge._call('prompt', False, parse_verdict))
    assert output.value == 1 and not output.cut_off
    assert describer_judge.session.posted == [f'{url}/v1/completions' for url in ('http://dead1', 'http://dead2',
                                                                                  'http://live')]
    assert not any(describer_judge.in_flight.values())
    output = asyncio.run(client(['http://live'], 'length')._call('prompt', False, parse_verdict))
    assert output.value is None and output.cut_off
    describer_judge = client(['http://dead1', 'http://dead2'], 'stop')
    with pytest.raises(RuntimeError):  # a missing judgment stops the run
        asyncio.run(describer_judge._call('prompt', False, parse_verdict))
    assert len(describer_judge.session.posted) == 4
