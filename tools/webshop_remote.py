"""WebShop (tools/webshop_env.py) in its own process, served on a local Unix socket, for trainers whose environment
cannot install WebShop's dependencies (Java, pyserini, spaCy), e.g. the TPU venv.

Usage (in the WebShop env): python tools/webshop_remote.py <webshop_dir> <num_products, 0 = full> <seed> <socket>
It prints READY once the catalogue is loaded. RemoteWebShop(socket) then has the same interface as
webshop_env.WebShop. Both sides read the connection key (hex) from $WEBSHOP_AUTHKEY.
"""
import os
import sys
import traceback
from multiprocessing.connection import Client, Listener


class Server:
    """WebShop's methods, with episodes kept server-side and addressed by id."""

    def __init__(self, webshop):
        self.webshop = webshop
        self.episodes = {}

    def new_episode(self):
        episode = self.webshop.new_episode()
        self.episodes[episode.session_id] = episode
        return episode.session_id, episode.observation, episode.available_actions()

    def step(self, episode_id, action):
        episode = self.episodes[episode_id]
        valid = episode.step(action)
        return valid, episode.observation, episode.available_actions(), episode.purchase

    def close(self, episode_id):
        self.episodes.pop(episode_id).close()

    def __getattr__(self, name):  # goal_from_purchase, score, human_goals, num_human_goals, random_product_goals
        return getattr(self.webshop, name)


def serve(webshop_dir, num_products, seed, socket_path):
    from webshop_env import WebShop
    server = Server(WebShop(webshop_dir, num_products or None, seed))
    with Listener(socket_path, family='AF_UNIX', authkey=bytes.fromhex(os.environ['WEBSHOP_AUTHKEY'])) as listener:
        print('READY', flush=True)
        with listener.accept() as connection:
            while True:
                try:
                    method, args = connection.recv()
                except EOFError:  # the trainer exited
                    return
                try:
                    connection.send((True, getattr(server, method)(*args)))
                except Exception:  # pylint: disable=broad-except
                    connection.send((False, traceback.format_exc()))


class RemoteWebShop:
    def __init__(self, socket_path):
        self.connection = Client(socket_path, family='AF_UNIX', authkey=bytes.fromhex(os.environ['WEBSHOP_AUTHKEY']))

    def call(self, method, *args):
        self.connection.send((method, args))
        ok, value = self.connection.recv()
        if not ok:
            raise RuntimeError(f'WebShop server failed in {method}:\n{value}')
        return value

    def new_episode(self):
        return RemoteEpisode(self, *self.call('new_episode'))

    def __getattr__(self, name):  # goal_from_purchase, score, human_goals, num_human_goals, random_product_goals
        return lambda *args: self.call(name, *args)


class RemoteEpisode:
    """The interface of webshop_env.Episode, with the page state cached from the last server reply."""

    def __init__(self, shop, episode_id, observation, actions):
        self.shop, self.episode_id = shop, episode_id
        self.observation, self.actions, self.purchase = observation, actions, None

    def available_actions(self):
        return self.actions

    def step(self, action):
        valid, self.observation, self.actions, self.purchase = self.shop.call('step', self.episode_id, action)
        return valid

    @property
    def done(self):
        return self.purchase is not None

    def close(self):
        self.shop.call('close', self.episode_id)


if __name__ == '__main__':
    serve(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
