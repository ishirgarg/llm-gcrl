"""Tests for the WebShop environment (tools/webshop_env.py) and its socket server (tools/webshop_remote.py). Run in
the WebShop env (WebShop's dependencies, its data and the 1000-product index), CPU only:
  WEBSHOP_DIR=... python -m pytest tests/test_webshop_env.py
"""
import os
import random
import re
import subprocess
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
from webshop_env import WebShop  # noqa: E402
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
    session = webshop.new_session()
    page = session.observation
    assert not session.step('click[buy now]') and not session.step('nonsense') and session.observation == page
    assert session.step('search[shirt]')
    product = next(a for a in session.available_actions() if re.fullmatch(r'click\[b0\w{8}\]', a))
    assert session.step(product)
    assert 'click[buy now]' in session.available_actions()
    option = next((a for a in session.available_actions()
                   if a[6:-1] in sum(webshop.products[product[6:-1].upper()]['options'].values(), [])), None)
    if option is not None:
        assert session.step(option) and '(selected)' in session.observation
    assert session.step('click[buy now]')
    assert session.purchase['asin'] == product[6:-1].upper()
    assert (option is None) == (session.purchase['options'] == {})
    session.close()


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
    session = webshop.new_session()
    for action in ['search[<r> shirt]', 'search[<a> cotton]', 'search[<c>]', 'search[<your query>]',
                   'search[red shirt] then click[b0abc]']:
        assert not session.step(action)
    session.close()


def test_human_goals_score_their_own_product(webshop):
    for goal in webshop.human_goals(0, len(webshop.server.goals)):
        options = {f'option{i}': value for i, value in enumerate(goal['goal_options'])}
        purchase = dict(asin=goal['asin'], options=options, price=webshop.prices[goal['asin']])
        assert webshop.score(purchase, goal) > 0.0


def test_remote_webshop_matches_local_and_serves_threads(webshop, tmp_path, monkeypatch):
    monkeypatch.setenv('WEBSHOP_AUTHKEY', os.urandom(16).hex())
    socket_path = str(tmp_path / 'webshop.sock')
    server = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__), '..', 'tools', 'webshop_remote.py'),
                               os.environ['WEBSHOP_DIR'], '1000', '0', socket_path], stdout=subprocess.PIPE, text=True)
    try:
        while server.stdout.readline().strip() != 'READY':
            assert server.poll() is None, 'WebShop server exited before it was ready'
        remote = RemoteWebShop(socket_path)
        local_session, remote_session = webshop.new_session(), remote.new_session()
        for action in ['search[shirt]', 'click[nonsense]']:
            assert local_session.step(action) == remote_session.step(action)
            assert local_session.observation == remote_session.observation
            assert local_session.available_actions() == remote_session.available_actions()
        product = next(a for a in remote_session.available_actions() if re.fullmatch(r'click\[b0\w{8}\]', a))
        assert remote_session.step(product) and remote_session.step('click[buy now]')
        purchase = remote_session.purchase
        goal = remote.goal_from_purchase(purchase, 2, 7)
        assert goal == webshop.goal_from_purchase(purchase, 2, 7)
        assert goal is None or remote.score(purchase, goal) == 1.0
        assert remote.random_product_goals(3, 2, 5) == webshop.random_product_goals(3, 2, 5)
        remote_session.close()
        with pytest.raises(RuntimeError, match='KeyError'):
            remote_session.close()  # already closed: the server's error reaches the client

        # Concurrent sessions (as the trainer's rollout threads run them) share the one connection.
        pages = {}

        def browse(query):
            session = remote.new_session()
            session.step(f'search[{query}]')
            pages[query] = session.observation
            session.close()

        queries = ['shirt', 'shoes', 'lamp', 'socks', 'tea', 'mug', 'desk', 'hat']
        threads = [threading.Thread(target=browse, args=(q,)) for q in queries]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for query in queries:
            local = webshop.new_session()
            local.step(f'search[{query}]')
            assert pages[query] == local.observation
            local.close()
    finally:
        server.kill()
