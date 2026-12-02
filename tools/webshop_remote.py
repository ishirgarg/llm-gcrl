"""WebShop (tools/webshop_env.py) in its own process, served on a local Unix socket, for trainers whose environment
cannot install WebShop's dependencies (Java, pyserini, spaCy), e.g. the TPU venv.

Usage (in the WebShop env): python tools/webshop_remote.py <webshop_dir> <num_products, 0 = full> <seed> <socket>
It prints READY once the catalogue is loaded. RemoteWebShop(socket) then has the same interface as
webshop_env.WebShop. Both sides read the connection key (hex) from $WEBSHOP_AUTHKEY.
"""
import os
import sys
import threading
import traceback
from multiprocessing.connection import Client, Listener


class Server:
    """WebShop's methods, with browser sessions kept server-side and addressed by id."""

    def __init__(self, webshop):
        self.webshop = webshop
        self.sessions = {}

    def new_session(self):
        session = self.webshop.new_session()
        self.sessions[session.session_id] = session
        return session.session_id, session.observation, session.available_actions()

    def step(self, session_id, action):
        session = self.sessions[session_id]
        valid = session.step(action)
        return valid, session.observation, session.available_actions(), session.purchase

    def close(self, session_id):
        self.sessions.pop(session_id).close()

    def __getattr__(self, name):  # the rest of WebShop's methods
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
    """Thread-safe: concurrent sessions share the one connection, one call at a time."""

    def __init__(self, socket_path):
        self.connection = Client(socket_path, family='AF_UNIX', authkey=bytes.fromhex(os.environ['WEBSHOP_AUTHKEY']))
        self.lock = threading.Lock()

    def call(self, method, *args):
        with self.lock:
            self.connection.send((method, args))
            ok, value = self.connection.recv()
        if not ok:
            raise RuntimeError(f'WebShop server failed in {method}:\n{value}')
        return value

    def new_session(self):
        return RemoteSession(self, *self.call('new_session'))

    def __getattr__(self, name):  # the rest of WebShop's methods
        return lambda *args: self.call(name, *args)


class RemoteSession:
    """The interface of webshop_env.Session, with the page state cached from the last server reply."""

    def __init__(self, shop, session_id, observation, actions):
        self.shop, self.session_id = shop, session_id
        self.observation, self.actions, self.purchase = observation, actions, None

    def available_actions(self):
        return self.actions

    def step(self, action):
        valid, self.observation, self.actions, self.purchase = self.shop.call('step', self.session_id, action)
        return valid

    def close(self):
        self.shop.call('close', self.session_id)


if __name__ == '__main__':
    serve(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
