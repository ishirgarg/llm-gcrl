"""Tunix's GRPO learner requires a reward function; WebShop self-play (tools/webshop_tunix.py) scores its own
rollouts and never calls it."""


def webshop_self_scored(prompts, completions, **kwargs):
    raise RuntimeError('WebShop self-play scores its own rollouts; Tunix should never compute rewards for it')
