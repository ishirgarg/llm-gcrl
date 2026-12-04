"""Tests for the WebShop environment (src/webshop_env.py) and its socket server (src/webshop_remote.py). Run in
the WebShop env (WebShop's dependencies, its data and the 1000-product index), CPU only:
  WEBSHOP_DIR=... python -m pytest tests/test_webshop_env.py
"""
import os
import re
import subprocess
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from webshop_env import WebShop  # noqa: E402
from webshop_remote import RemoteWebShop  # noqa: E402


@pytest.fixture(scope='module')
def webshop():
    return WebShop(os.environ['WEBSHOP_DIR'], 1000, seed=0)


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
    # The page after a purchase has no stats: no score, MTurk code or hidden record of the product and goal.
    assert session.observation.startswith('Thank you for shopping with us!')
    for hidden in ('score', 'mturk', 'purchased', 'target', 'reward', 'asin', product[6:-1]):
        assert hidden.lower() not in session.observation.lower(), hidden
    session.close()


def test_special_and_garbled_searches_are_invalid(webshop):
    session = webshop.new_session()
    for action in ['search[<r> shirt]', 'search[<a> cotton]', 'search[<c>]', 'search[<your query>]',
                   'search[red shirt] then click[b0abc]']:
        assert not session.step(action)
    session.close()


def test_human_goals_score_their_own_product(webshop):
    for goal in webshop.human_goals(0, len(webshop.server.goals)):
        options = {f'option{i}': value for i, value in enumerate(goal['goal_options'])}
        purchase = dict(asin=goal['asin'], options=options, price=webshop.server.product_prices[goal['asin']])
        assert webshop.score(purchase, goal) > 0.0


def test_remote_webshop_matches_local_and_serves_threads(webshop, tmp_path, monkeypatch):
    monkeypatch.setenv('WEBSHOP_AUTHKEY', os.urandom(16).hex())
    socket_path = str(tmp_path / 'webshop.sock')
    server = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__), '..', 'src', 'webshop_remote.py'),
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
        goal = webshop.human_goals(0, 1)[0]
        assert remote.human_goals(0, 1) == [goal]
        assert remote.score(remote_session.purchase, goal) == webshop.score(remote_session.purchase, goal)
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
