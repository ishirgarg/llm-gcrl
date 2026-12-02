"""Tests for the WebShop agent on Tunix (tools/webshop_tunix.py). Run in the TPU venv (Tunix, the Qwen3 tokenizer):
  JAX_PLATFORMS=cpu python -m pytest tests/test_webshop_agent.py
"""
import asyncio
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from transformers import AutoTokenizer
from tunix.generate.tokenizer_adapter import TokenizerAdapter
from tunix.rl.agentic.trajectory.trajectory_collect_engine import TrajectoryCollectEngine
from tunix.rl.rollout.base_rollout import RolloutOutput

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
from webshop_tunix import (ARGUMENT, BUY_ACTION, IMITATED, SAMPLED, SYSTEM_PROMPT, TOOLS, Episode,  # noqa: E402
                           QwenChatParser, SelfPlayLearner, WebShopAgent, WebShopEnv, system_prompt)


@pytest.fixture(scope='module')
def tokenizer():
    return TokenizerAdapter(AutoTokenizer.from_pretrained('Qwen/Qwen3-1.7B'))


def call(name, argument):
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": {ARGUMENT[name]: argument}})}\n</tool_call>'


def response(thought, answer):
    return f'<think>\n{thought}\n</think>\n\n{answer}'


class FakeSession:
    """A store with one product: search 'red shoes', open b0001, pick 'large', buy."""

    def __init__(self):
        self.observation, self.actions, self.purchase = 'start page', ['search[<your query>]'], None

    def available_actions(self):
        return self.actions

    def step(self, action):
        if action == 'search[red shoes]' and self.actions[0].startswith('search['):
            self.observation, self.actions = 'results', ['click[b0001]', 'click[back to search]']
        elif action in self.actions and action != BUY_ACTION:
            self.observation, self.actions = 'item page', ['click[large]', BUY_ACTION]
        elif action == BUY_ACTION and action in self.actions:
            self.purchase = {'asin': 'b0001'}
        else:
            return False
        return True

    def close(self):
        pass


class FakeShop:
    def new_session(self):
        return FakeSession()

    def score(self, purchase, goal):
        return 1.0 if purchase['asin'] == goal['asin'] else 0.25


def env(kind, max_turns=5):
    goal = None if kind == 'explore' else {'asin': 'b0001'}
    return WebShopEnv(dict(kind=kind, instruction='i need red shoes', goal=goal), FakeShop(), max_turns, 2000,
                      group_id=0, pair_index=0)


def agent_turn(agent, environment, text):
    """One turn as Tunix's trajectory engine runs it: the agent parses the response, the env steps on its action."""
    observation, reward, done, info = environment.step(agent.update_from_model(text).action)
    agent.update_from_env(observation, reward, done, info)
    return reward, done


def test_parser_renders_an_episode_as_qwen3s_chat_template(tokenizer):
    parser = QwenChatParser(tokenizer)
    agent, environment = WebShopAgent(system_prompt(tokenizer)), env('practice')
    observation, _ = environment.reset()
    agent.update_from_env(observation, 0.0, False, {})
    agent_turn(agent, environment, response('Search first.', call('search', 'red shoes')))
    agent_turn(agent, environment, response('No call.', 'I will look at the results.'))
    agent_turn(agent, environment, response('Open it.', call('click', 'b0001')))
    ours = parser.parse(agent.chat_completions, add_generation_prompt=True, is_first_msg=True)
    messages = [dict(role='system', content=SYSTEM_PROMPT)] + agent.chat_completions[1:]
    theirs = tokenizer.apply_chat_template(messages, tools=TOOLS, add_generation_prompt=True, tokenize=False,
                                           enable_thinking=True)
    # Qwen3's template drops the reasoning of turns before the last user message (the no-call feedback); Tunix keeps
    # every turn as generated, as the trained sequence does.
    for dropped in ('Search first.', 'No call.'):
        ours = ours.replace(f'<think>\n{dropped}\n</think>\n\n', '')
    assert ours == theirs
    assert theirs.count('<tool_call>') == 4  # twice in the system prompt's tool instructions, and both calls


def test_parser_closes_a_cut_off_response(tokenizer):
    parser = QwenChatParser(tokenizer)
    complete = np.array(tokenizer.encode('<think>\nok\n</think>\n\nhi<|im_end|>', add_special_tokens=False))
    tokens, appended = parser.update_assistant_end_tokens(complete)
    assert appended == 0 and list(tokens) == list(complete)
    tokens, appended = parser.update_assistant_end_tokens(complete[:-1])
    assert appended == 1 and list(tokens) == list(complete)


def test_tool_calls_are_read_after_the_reasoning_only():
    agent = WebShopAgent('system')
    agent.update_from_model(f"<think>\nmaybe {call('click', 'b0001')}\n</think>\n\n{call('search', 'red shoes')}")
    (only,) = agent.trajectory.steps[-1].action.action
    assert only['function']['name'] == 'search'
    agent.update_from_model(f"<think>\ncut off while thinking {call('search', 'red shoes')}")
    assert agent.trajectory.steps[-1].action.action[0]['function']['name'] == 'finish'  # Tunix's stand-in: no call


def test_episode_turns_and_reward():
    agent, environment = WebShopAgent('system'), env('practice', max_turns=10)
    observation, _ = environment.reset()
    assert observation.startswith('i need red shoes\n\nstart page') and 'search box' in observation
    agent.update_from_env(observation, 0.0, False, {})
    assert agent_turn(agent, environment, response('a', 'Would you like me to search?')) == (0.0, False)
    assert agent.chat_completions[-1]['role'] == 'user'  # no call to respond to
    agent_turn(agent, environment, response('b', call('click', 'b0001')))  # not on this page
    agent_turn(agent, environment, response('c', call('search', 'red shoes') + call('search', 'shoes')))
    agent_turn(agent, environment, response('d', call('search', 'red shoes')))
    assert agent.chat_completions[-1]['role'] == 'tool' and 'b0001' in agent.chat_completions[-1]['content']
    assert environment.valid_turns == [False, False, False, True]
    agent_turn(agent, environment, response('e', call('click', 'b0001')))
    assert agent_turn(agent, environment, response('f', call('click', 'buy now'))) == (1.0, True)


def test_explorer_buys_at_the_turn_limit_but_practice_does_not():
    for kind, last in (('explore', call('click', 'large')), ('practice', call('click', 'large')),
                       ('explore', 'Shall I buy it?')):  # the purchase also follows a last turn without a call
        agent, environment = WebShopAgent('system'), env(kind, max_turns=3)
        agent.update_from_env(environment.reset()[0], 0.0, False, {})
        agent_turn(agent, environment, response('a', call('search', 'red shoes')))
        agent_turn(agent, environment, response('b', call('click', 'b0001')))
        _, done = agent_turn(agent, environment, response('c', last))
        assert done is True  # the turn limit
        bought = kind == 'explore'
        assert (environment.session.purchase is not None) == bought == environment.forced_purchase


def test_trained_sequence_is_what_the_model_saw_and_rows_train_the_right_turns(tokenizer):
    """An episode through Tunix's trajectory engine with scripted responses (valid, invalid, cut off at the token
    limit, valid): every turn's prompt is the start of the trained sequence; rows end at the last trained token; an
    imitated row trains only valid, complete responses; a relabeled prompt is the first prompt under the new
    instruction."""
    parser = QwenChatParser(tokenizer)
    responses = [(response('a', call('search', 'red shoes')), True), (response('b', call('click', 'nope')), True),
                 ('<think>\ncut off before', False), (response('c', call('click', 'b0001')), True)]
    prompts = []

    def model_call(chat, env, max_generation_steps):  # as SelfPlayLearner._model_call, with scripted responses
        prompt = tokenizer.encode(parser.parse(chat, add_generation_prompt=True, is_first_msg=True),
                                  add_special_tokens=False)
        prompts.append(prompt)
        text, stopped = responses.pop(0)
        ids = np.array(tokenizer.encode(text, add_special_tokens=False) + [parser.eot_id] * stopped, np.int32)
        return RolloutOutput(text=[tokenizer.decode(ids)], logits=None, tokens=[ids],
                             left_padded_prompt_tokens=np.array([prompt]), logprobs=[np.full(len(ids), -0.5)])

    agent, environment = WebShopAgent(system_prompt(tokenizer)), env('practice', max_turns=4)
    engine = TrajectoryCollectEngine(agent, environment, model_call=model_call, tokenizer=tokenizer,
                                     chat_parser=parser, max_response_length=100000)
    trajectory = asyncio.run(engine.collect('Token'))
    episode = Episode(trajectory, environment)
    sequence = list(trajectory['prompt_tokens']) + list(trajectory['conversation_tokens'])
    for prompt in prompts:
        assert sequence[:len(prompt)] == prompt
    learner = SelfPlayLearner.__new__(SelfPlayLearner)  # the row-building methods use only these
    learner.tokenizer, learner.chat_parser = tokenizer, parser
    learner.rl_engine = SimpleNamespace(rollout=SimpleNamespace(pad_id=tokenizer.pad_id))
    assert environment.valid_turns == [True, False, False, True]
    assert learner._response_cut(episode) == [False, False, True, False]
    assert learner._clonable(episode) == [True, False, False, True]
    assert not learner._retokenized(episode)

    row = learner._row(episode, None, 0.5, SAMPLED)
    assert list(row['prompt']) == prompts[0] and row['mask'][-1] == 1
    assert list(row['completion']) == sequence[len(prompts[0]):len(prompts[0]) + len(row['completion'])]
    assert row['completion'][-1] == parser.eot_id  # the last response, complete
    imitated = learner._row(episode, None, 0.1, IMITATED)
    responses_trained = [bool(imitated['mask'][start:end].any()) for start, end in learner._responses(episode)]
    assert responses_trained == [True, False, False, True]

    relabeled = learner._prompt(episode, 'i want blue boots')
    first = parser.parse([trajectory['conversation_text'][0],
                          dict(trajectory['conversation_text'][1],
                               content=trajectory['conversation_text'][1]['content'].replace('i need red shoes',
                                                                                             'i want blue boots'))],
                         add_generation_prompt=True, is_first_msg=True)
    assert list(relabeled) == tokenizer.encode(first, add_special_tokens=False)
