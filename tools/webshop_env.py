"""WebShop text environment for multi-turn agents, with goals that can be built from any purchase.

One WebShop SimServer (products, search index, human goals) is shared by many browser sessions. Pages are rendered
as text without WebShop's own instruction line, so the caller decides which instruction (human or self-generated)
the agent sees. Purchases are scored with WebShop's unmodified reward function. Randomness comes in as integer seeds,
so the same calls work through tools/webshop_remote.py.

WebShop's own dependencies (bs4, thefuzz, pyserini, Java) are imported only by the classes that need them: trainers
whose env lacks them import this module for parse_action and reach WebShop through tools/webshop_remote.py.
"""
import gc
import os
import random
import re
import sys
import uuid

# Greedy so option values containing ']' (e.g. "[2 pack] black") parse whole, as in WebShop's own parser.
ACTION_PATTERN = re.compile(r'\b(search|click)\[(.+)\]', re.IGNORECASE)
ACTION_MARKER = re.compile(r'^\W*action\s*:', re.IGNORECASE | re.MULTILINE)  # 'Action:' starting a line
# Labels of WebShop's buttons: a click names only a text, and WebShop resolves these before options.
NAVIGATION_LABELS = {'search', 'back to search', '< prev', 'next >', 'description', 'features', 'reviews',
                     'attributes', 'buy now'}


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
        from web_agent_site.engine.goal import PRICE_RANGE, get_reward
        from thefuzz.utils import full_process
        self.get_reward, self.price_range, self.fuzzy_normalize = get_reward, PRICE_RANGE, full_process
        # SimServer draws product prices and goal price ceilings from the global RNG before its own seeded shuffle.
        random.seed(seed)
        with paused_gc():
            self.server = SimServer('http://127.0.0.1:3000', file_path, num_products=num_products, human_goals=True)
        self.products = self.server.product_item_dict
        self.prices = self.server.product_prices

    def human_goals(self, start, stop):
        """Human goals by index in WebShop's fixed shuffle (baseline splits: test 0-500, dev 500-1500, train 1500+)."""
        return [dict(goal, human_index=i) for i, goal in enumerate(self.server.goals[start:stop], start)]

    def num_human_goals(self):
        return len(self.server.goals)

    def random_product_goals(self, count, max_attributes, seed):
        """Goals from uniformly random products (with random options), skipping products with no visible attribute.
        Products and options come from their own RNG, so the products do not depend on max_attributes. Products with
        an option value that a click cannot select (one shared by two option groups, equal to a button label, or
        spanning lines) are skipped: such goals can be unreachable."""
        product_rng, goal_rng = random.Random(seed), random.Random(seed + 1)
        asins, goals = sorted(self.products), []
        while len(goals) < count:
            product = self.products[product_rng.choice(asins)]
            values = [value.strip().lower() for group in product['options'].values() for value in group]
            if len(set(values)) < len(values) or any(v in NAVIGATION_LABELS or len(v.splitlines()) > 1 for v in values):
                continue
            options = {name: product_rng.choice(values) for name, values in product['options'].items()}
            purchase = dict(asin=product['asin'], options=options, price=self.prices[product['asin']])
            # Two draws per goal whatever max_attributes is, so only the attribute counts depend on it.
            num_attributes, goal_seed = 1 + goal_rng.getrandbits(32) % max_attributes, goal_rng.getrandbits(32)
            goal = self.goal_from_purchase(purchase, num_attributes, goal_seed)
            if goal is not None:
                goals.append(goal)
        return goals

    def new_episode(self):
        return Episode(self.server)

    def score(self, purchase, goal):
        """WebShop reward of a purchase against a goal, in [0, 1]; 1 means every constraint is met."""
        product = self.products[purchase['asin']]
        return self.get_reward(product, goal, price=purchase['price'], options=purchase['options'])

    def goal_from_purchase(self, purchase, num_attributes, seed):
        """A WebShop-format goal that the purchase satisfies exactly, or None if the product has no visible attribute.

        Attributes are restricted to ones whose text appears on the product's pages, so an agent can check them, and
        the reward's substring fallback guarantees the purchase itself scores 1.
        """
        product = self.products[purchase['asin']]
        # Newlines between fields, so an attribute cannot match across two of them.
        page_text = '\n'.join([product['Title'], *product['BulletPoints'], product['Description']]).lower()
        visible = sorted({a for a in product['Attributes']
                          if a != 'DUMMY_ATTR' and re.search(rf'\b{re.escape(a)}\b', page_text)})  # whole words
        if not visible:
            return None
        # The attributes get their own RNG, so the price ceiling and wording do not depend on num_attributes.
        attributes = random.Random(seed).sample(visible, min(num_attributes, len(visible)))
        rng = random.Random(seed + 1)
        # WebShop's fuzzy option match (thefuzz, ASCII-only) scores 0 on values with no ASCII alphanumeric characters,
        # so they cannot be goals.
        options = {name: value for name, value in purchase['options'].items()
                   if self.fuzzy_normalize(value, force_ascii=True)}
        # The price ceiling is drawn the way WebShop draws it for human goals.
        ceilings = [p for p in self.price_range if p > purchase['price']][:4]
        price_upper = max(rng.sample(ceilings, 2)) if len(ceilings) >= 2 else 1000000
        goal = dict(
            asin=product['asin'], category=product['category'], query=product['query'], name=product['name'],
            product_category=product['product_category'], attributes=attributes,
            # A list of option values, as in human goals: WebShop scores dict-valued options as (name, value) tuples.
            goal_options=list(options.values()), price_upper=price_upper,
        )
        option_phrases = [f'{name}: {value.strip()}' for name, value in options.items()]  # as the page shows it
        goal['instruction_text'] = instruction_from_goal(goal, option_phrases, rng)
        return goal

    def templated_human_goals(self, start, stop, seed):
        """Human goals with their instruction rewritten by the self-play template (same constraints, same scoring), so
        policies trained on templated and on human instructions can be compared in one phrasing. Human goals list
        option values without names; a value is phrased 'name: value' when exactly one of the product's options has
        it, as self-play goals are."""
        rng, goals = random.Random(seed), []
        for goal in self.human_goals(start, stop):
            product_options = self.products[goal['asin']]['options']
            phrases = []
            for value in goal['goal_options']:
                names = [name for name, values in product_options.items() if value.lower() in map(str.lower, values)]
                phrases.append(f'{names[0]}: {value}' if len(names) == 1 else value)
            goals.append(dict(goal, instruction_text=instruction_from_goal(goal, phrases, rng)))
        return goals


OPENERS = ['i am looking for', 'i need', 'i want to buy', 'find me', "i'm searching for", 'i would like']


def instruction_from_goal(goal, option_phrases, rng):
    """Templated instruction naming the product type by its search query, never by the product title.

    option_phrases: how each of the goal's options is stated (e.g. 'size: large').
    """
    text = f"{rng.choice(OPENERS)} {goal['query']}"
    if goal['attributes']:
        text += f" that is {' and '.join(goal['attributes'])}"
    if option_phrases:
        text += ' with ' + ', and '.join(option_phrases)
    if goal['price_upper'] < 1000000:
        text += f", and price lower than {goal['price_upper']:.2f} dollars"
    return text


class Episode:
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
        instruction = soup.find(id='instruction-text')
        if instruction is not None:
            instruction.decompose()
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
        """Apply an action string; returns True if it was valid. Clicking 'buy now' ends the episode."""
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

    @property
    def done(self):
        return self.purchase is not None

    def close(self):
        self.server.user_sessions.pop(self.session_id, None)


def parse_action(text):
    """The well-formed action on the line after a response's last 'Action:' marker, the format the system prompt asks
    for; None if there is none. Actions mentioned anywhere else (e.g. in the thought) are never taken."""
    markers = list(ACTION_MARKER.finditer(text))
    rest = text[markers[-1].end():].strip() if markers else ''
    match = ACTION_PATTERN.search(rest.splitlines()[0]) if rest else None
    return None if match is None else match.group(0)
