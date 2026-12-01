"""Tests for the WebShop wrapper and multi-turn token bookkeeping. Run on the GPU box (needs WebShop data and the
1000-product index, CPU only):  WEBSHOP_DIR=... python -m pytest tests/test_webshop_agent.py
"""
import os
import random
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
from agent_rollout import ChatFormat, Trajectory, run_episodes  # noqa: E402
from webshop_env import WebShop, parse_action  # noqa: E402
from webshop_remote import RemoteWebShop  # noqa: E402


@pytest.fixture(scope='module')
def webshop():
    return WebShop(os.environ['WEBSHOP_DIR'], 1000, seed=0)


def test_goal_from_purchase_scores_one(webshop):
    rng = random.Random(0)
    built = 0
    for asin, product in list(webshop.products.items())[:300]:
        options = {name: rng.choice(values) for name, values in product['options'].items() if rng.random() < 0.7}
        purchase = dict(asin=asin, options=options, price=webshop.prices[asin])
        goal = webshop.goal_from_purchase(purchase, rng.randint(1, 3), rng.getrandbits(32))
        if goal is None:
            continue
        built += 1
        assert webshop.score(purchase, goal) == 1.0, goal
        assert product['Title'].lower() not in goal['instruction_text']
    assert built > 100


def test_scripted_purchase_and_invalid_actions(webshop):
    episode = webshop.new_episode()
    page = episode.observation
    assert not episode.step('click[buy now]') and not episode.step('nonsense') and episode.observation == page
    assert episode.step('search[shirt]')
    product = next(a for a in episode.available_actions() if re.fullmatch(r'click\[b0\w{8}\]', a))
    assert episode.step(product)
    assert 'click[buy now]' in episode.available_actions()
    option = next((a for a in episode.available_actions()
                   if a[6:-1] in sum(webshop.products[product[6:-1].upper()]['options'].values(), [])), None)
    if option is not None:
        assert episode.step(option) and '(selected)' in episode.observation
    assert episode.step('click[buy now]') and episode.done
    assert episode.purchase['asin'] == product[6:-1].upper()
    assert (option is None) == (episode.purchase['options'] == {})
    episode.close()


def test_random_product_goals_vary_only_attribute_counts(webshop):
    for one, two in zip(webshop.random_product_goals(20, 1, 5), webshop.random_product_goals(20, 2, 5)):
        assert (one['asin'], one['goal_options'], one['price_upper']) == (two['asin'], two['goal_options'],
                                                                          two['price_upper'])
        assert one['attributes'][0] in two['attributes']
        assert one['instruction_text'].replace(' and '.join(one['attributes']), '') == \
            two['instruction_text'].replace(' and '.join(two['attributes']), '')


def test_templated_human_goals_keep_the_constraints(webshop):
    for human, templated in zip(webshop.human_goals(0, 50), webshop.templated_human_goals(0, 50, 1)):
        assert {k: v for k, v in human.items() if k != 'instruction_text'} == \
            {k: v for k, v in templated.items() if k != 'instruction_text'}
        assert all(a in templated['instruction_text'] for a in human['attributes'])


def test_special_and_garbled_searches_are_invalid(webshop):
    episode = webshop.new_episode()
    for action in ['search[<r> shirt]', 'search[<a> cotton]', 'search[<c>]', 'search[<your query>]',
                   'search[red shirt] then click[b0abc]']:
        assert not episode.step(action)
    episode.close()


def test_human_goals_score_their_own_product(webshop):
    for goal in webshop.human_goals(0, len(webshop.server.goals)):
        options = {f'option{i}': value for i, value in enumerate(goal['goal_options'])}
        purchase = dict(asin=goal['asin'], options=options, price=webshop.prices[goal['asin']])
        assert webshop.score(purchase, goal) > 0.0


class ScriptedLLM:
    """Stands in for vLLM: returns scripted responses, records every prompt and generation. Like vLLM with
    logprobs=1, each step's dict holds the sampled token and a more likely top-1 token."""

    def __init__(self, tokenizer, responses):
        self.tokenizer, self.responses, self.prompts, self.generated = tokenizer, list(responses), [], []

    def generate(self, prompts, sampling, lora_request, use_tqdm):
        outputs = []
        for prompt in prompts:
            self.prompts.append(list(prompt['prompt_token_ids']))
            text, stopped = self.responses.pop(0)
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            ids += [self.tokenizer.convert_tokens_to_ids('<|im_end|>')] if stopped else []
            self.generated.append((ids, [-0.1 * (k + 1) for k in range(len(ids))]))
            logprobs = [{0: SimpleNamespace(logprob=-0.01), token: SimpleNamespace(logprob=-0.1 * (k + 1))}
                        for k, token in enumerate(ids)]
            outputs.append(SimpleNamespace(outputs=[SimpleNamespace(token_ids=ids, text=text, logprobs=logprobs)]))
        return outputs


def test_rebuilt_samples_match_what_the_model_saw(webshop):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-1.7B')
    chat = ChatFormat(tokenizer, 'system prompt', max_observation_chars=2000)
    # Valid; invalid (no such element); valid but cut off without an end-of-turn token (max_tokens reached).
    llm = ScriptedLLM(tokenizer, [('Action: search[shirt]', True), ('Action: click[nonsense]', True),
                                  ('Action: click[next >]', False)])
    trajectory = Trajectory('buy a shirt', webshop.new_episode())
    sampling = SimpleNamespace(max_tokens=16)
    run_episodes(llm, sampling, None, chat, [trajectory], parse_action, max_turns=3, max_context=100000,
                 force_final_action=None)
    assert [t.valid for t in trajectory.turns] == [True, False, True]
    samples = chat.samples('buy a shirt', trajectory.turns, only_valid=False)
    assert len(samples) == len(llm.prompts) == 3
    for (ids, mask, logprobs), prompt, (generated, generated_logprobs) in zip(samples, llm.prompts, llm.generated):
        assert ids == prompt + generated and len(logprobs) == len(ids)
        assert sum(mask) == len(generated) and all(mask[len(prompt):])
        assert [lp for lp, m in zip(logprobs, mask) if m] == generated_logprobs  # the sampled token's, in order
    assert 'invalid' in tokenizer.decode(llm.prompts[2]) and 'search[shirt]' in tokenizer.decode(llm.prompts[1])
    # Imitation keeps only valid responses that ended with their end token.
    assert len(chat.samples('buy a shirt', trajectory.turns, only_valid=True)) == 1
    relabeled = chat.samples('buy a hat', trajectory.turns, only_valid=False)
    assert all(r[0][-len(t.response_ids):] == t.response_ids for r, t in zip(relabeled, trajectory.turns))
    assert 'buy a hat' in tokenizer.decode(relabeled[0][0])


def test_forced_and_truncated_turns_are_not_trained(webshop):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-1.7B')
    chat = ChatFormat(tokenizer, 'system prompt', max_observation_chars=2000)
    # max_turns=1 applies the final action as a forced turn after one sampled turn; then a context that fits only the
    # first prompt truncates the second turn.
    forced = Trajectory('buy a shirt', webshop.new_episode())
    run_episodes(ScriptedLLM(tokenizer, [('Action: search[shirt]', True)]), SimpleNamespace(max_tokens=16), None,
                 chat, [forced], parse_action, max_turns=1, max_context=100000,
                 force_final_action='click[back to search]')
    assert [t.forced for t in forced.turns] == [False, True]
    [(ids, _, _)] = chat.samples('x', forced.turns, False)
    assert ids[-len(forced.turns[0].response_ids):] == forced.turns[0].response_ids
    episode = webshop.new_episode()
    first = chat.prompt('buy a shirt', [], episode.observation, episode.available_actions())
    truncated = Trajectory('buy a shirt', episode)
    run_episodes(ScriptedLLM(tokenizer, [('Action: search[shirt]', True)]), SimpleNamespace(max_tokens=16), None,
                 chat, [truncated], parse_action, max_turns=5, max_context=len(first) + 16, force_final_action=None)
    assert truncated.truncated and len(truncated.turns) == 1


def test_parse_action_takes_only_the_action_line():
    assert parse_action('Thought: pick a size before I click[buy now].\nAction: click[large]') == 'click[large]'
    assert parse_action('Thought: not click[buy now] yet.\nAction: click [large]') is None
    assert parse_action('Thought: not click[buy now] yet, first') is None  # cut off before its action
    assert parse_action('Thought: my next action: click[buy now], once the size is') is None
    assert parse_action('Action: click[large]\nNext action: click[buy now]') == 'click[large]'
    assert parse_action('Action: unclick[buy now]') is None
    assert parse_action('Action: search[boots traction: vibram]') == 'search[boots traction: vibram]'


def test_remote_webshop_matches_local(webshop, tmp_path, monkeypatch):
    monkeypatch.setenv('WEBSHOP_AUTHKEY', os.urandom(16).hex())
    socket_path = str(tmp_path / 'webshop.sock')
    server = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__), '..', 'tools', 'webshop_remote.py'),
                               os.environ['WEBSHOP_DIR'], '1000', '0', socket_path], stdout=subprocess.PIPE, text=True)
    try:
        while server.stdout.readline().strip() != 'READY':
            assert server.poll() is None, 'WebShop server exited before it was ready'
        remote = RemoteWebShop(socket_path)
        local_episode, remote_episode = webshop.new_episode(), remote.new_episode()
        for action in ['search[shirt]', 'click[nonsense]']:
            assert local_episode.step(action) == remote_episode.step(action)
            assert local_episode.observation == remote_episode.observation
            assert local_episode.available_actions() == remote_episode.available_actions()
        product = next(a for a in remote_episode.available_actions() if re.fullmatch(r'click\[b0\w{8}\]', a))
        assert remote_episode.step(product) and remote_episode.step('click[buy now]') and remote_episode.done
        purchase = remote_episode.purchase
        goal = remote.goal_from_purchase(purchase, 2, 7)
        assert goal == webshop.goal_from_purchase(purchase, 2, 7)
        assert goal is None or remote.score(purchase, goal) == 1.0
        assert remote.random_product_goals(3, 2, 5) == webshop.random_product_goals(3, 2, 5)
        remote_episode.close()
        with pytest.raises(RuntimeError, match='KeyError'):
            remote_episode.close()  # already closed: the server's error reaches the client
    finally:
        server.kill()
