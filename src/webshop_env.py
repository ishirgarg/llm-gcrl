"""WebShop text environment. It runs in its own process with WebShop's dependencies (bs4, thefuzz, pyserini, Java),
served to the trainer by src/webshop_remote.py.

One WebShop SimServer (products, search index, human goals) is shared by many browser sessions. Pages are rendered
as text without WebShop's own instruction line (the caller decides which instruction the agent sees) or the stats of
a purchase (its score and hidden records). Purchases are scored with WebShop's unmodified reward function.
"""
import gc
import os
import random
import re
import sys
import uuid

# Greedy so option values containing ']' (e.g. "[2 pack] black") parse whole, as in WebShop's own parser.
ACTION_PATTERN = re.compile(r'\b(search|click)\[(.+)\]', re.IGNORECASE)


def import_webshop(webshop_dir, num_products):
    """Import WebShop's engine with data paths for the chosen catalogue size (1000 products or the full set)."""
    sys.path.insert(0, webshop_dir)
    from web_agent_site.engine import engine
    data_dir = os.path.join(webshop_dir, 'data')
    suffix = '_1000' if num_products == 1000 else ''
    engine.DEFAULT_ATTR_PATH = os.path.join(data_dir, f'items_ins_v2{suffix}.json')
    return os.path.join(data_dir, f'items_shuffle{suffix}.json')


class paused_gc:
    """Loading the full catalogue creates tens of millions of objects; with the cyclic GC running, each collection
    rescans all of them and loading slows to a crawl. Objects that survive are frozen out of future collections."""

    def __enter__(self):
        gc.disable()

    def __exit__(self, *exc):
        gc.freeze()
        gc.enable()


class WebShop:
    def __init__(self, webshop_dir, num_products, seed):
        file_path = import_webshop(webshop_dir, num_products)
        from web_agent_site.envs.web_agent_text_env import SimServer
        from web_agent_site.engine.goal import get_reward
        self.get_reward = get_reward
        # SimServer draws product prices and goal price ceilings from the global RNG before its own seeded shuffle.
        random.seed(seed)
        with paused_gc():
            self.server = SimServer('http://127.0.0.1:3000', file_path, num_products=num_products, human_goals=True)
        self.products = self.server.product_item_dict

    def human_goals(self, start, stop):
        """Human goals by index in WebShop's fixed shuffle (baseline splits: test 0-500, dev 500-1500, train 1500+)."""
        return [dict(goal, human_index=i) for i, goal in enumerate(self.server.goals[start:stop], start)]

    def new_session(self):
        return Session(self.server)

    def score(self, purchase, goal):
        """WebShop reward of a purchase against a goal, in [0, 1]; 1 means every constraint is met."""
        product = self.products[purchase['asin']]
        return self.get_reward(product, goal, price=purchase['price'], options=purchase['options'])


class Session:
    """One browser session. Actions are 'search[query]' or 'click[element]'; invalid actions leave the page as is."""

    def __init__(self, server):
        from web_agent_site.envs.web_agent_text_env import SimBrowser
        self.server = server
        self.browser = SimBrowser(server)
        self.session_id = uuid.uuid4().hex
        # The server attaches a random goal of its own to the session; it is never used for scoring.
        self.browser.get(f'{server.base_url}/{self.session_id}', session_id=self.session_id)
        self.purchase = None
        self._parse()

    def _parse(self):
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(self.browser.page_source, 'html.parser')
        # The instruction line, and the stats on the page after a purchase: its score, an MTurk code, and a hidden
        # record of the product and of the server's own random goal (WebShop's text rendering keeps hidden elements).
        for element in soup.select('#instruction-text, #stats'):
            element.decompose()
        self.has_search_bar = soup.find(id='search_input') is not None
        # Page content (products, options) before navigation buttons: small models favour the first listed action.
        clickables = [a.get_text().strip().lower() for a in soup.find_all(class_='product-link')]
        # Stripped like the agent's argument in step(): WebShop renders 'S/' as the value 's | '.
        clickables += [o.get('value').strip() for o in soup.select('input[type="radio"]')]
        clickables += [b.get_text().strip().lower() for b in soup.find_all(class_='btn')]
        self.clickables = [c for c in dict.fromkeys(clickables) if c and c != 'search']
        self.observation = self._render(soup)

    def _render(self, soup):
        from web_agent_site.envs.web_agent_text_env import tag_visible
        selected = set(self.server.user_sessions[self.session_id]['options'].values())
        lines = []
        for text in soup.find_all(string=True):
            if not tag_visible(text) or not text.strip():
                continue
            text, parent = text.strip(), text.parent
            if parent.name == 'button':
                lines.append(f'[button] {text}')
            elif parent.name == 'label':
                lines.append(f"[option{' (selected)' if text in selected else ''}] {text}")
            elif 'product-link' in (parent.get('class') or []):
                lines.append(f'[product] {text}')
            else:
                lines.append(text)
        return '\n'.join(lines)

    def available_actions(self):
        actions = ['search[<your query>]'] if self.has_search_bar else []
        return actions + [f'click[{c}]' for c in self.clickables]

    def step(self, action):
        """Apply an action string; returns True if it was valid. Clicking 'buy now' makes the purchase."""
        match = ACTION_PATTERN.fullmatch(action.strip())
        if match is None:
            return False
        kind, argument = match.group(1).lower(), match.group(2).strip().lower()
        # A real search never starts with '<' (WebShop's hidden listings <r>, <a>, <c>, <q>, which crash on some
        # inputs, or the copied placeholder '<your query>') or holds ']' ('search[a] then click[b]' parses, greedily,
        # as one garbled query).
        searchable = argument and not argument.startswith('<') and ']' not in argument
        if kind == 'search' and self.has_search_bar and searchable:
            self.browser.search(argument)
        elif kind == 'click' and argument in self.clickables:
            session = self.server.user_sessions[self.session_id]
            if argument == 'buy now':
                self.purchase = dict(asin=session['asin'], options=dict(session['options']),
                                     price=self.server.product_prices[session['asin']],
                                     title=self.server.product_item_dict[session['asin']]['Title'])
            self.browser.click(argument, self._text_to_clickable())
        else:
            return False
        self._parse()
        return True

    def _text_to_clickable(self):
        # The server reads attributes (class, name) of the clicked element, so it needs the real soup tags.
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(self.browser.page_source, 'html.parser')
        mapping = {b.get_text().strip().lower(): b for b in soup.find_all(class_='btn') + soup.find_all(class_='product-link')}
        mapping.update({o.get('value').strip(): o for o in soup.select('input[type="radio"]')})
        return mapping

    def close(self):
        self.server.user_sessions.pop(self.session_id, None)

