"""Archive of achieved goals with Skew-Fit / MEGA-style selection of practice goals.

Goals are grouped into discrete bins (a caller-supplied key, e.g. the product type). Skew-Fit samples each achieved
goal with weight q(bin)^alpha, alpha in [-1, 0], where q is the bin's share of achieved goals, so a bin holding N
goals is drawn with weight N^(1 + alpha): alpha = 0 is uniform over goals, alpha = -1 uniform over bins. MEGA's achievability filter becomes a weight
4 p (1 - p) on the solver's estimated success rate p in the bin, so bins that are mastered or currently
impossible are practised less. p is estimated from the bin's most recent attempts only: the solver keeps improving.
"""
import math
from collections import defaultdict, deque


class GoalArchive:
    def __init__(self, alpha, achievability, achievability_window):
        self.alpha = alpha
        self.achievability = achievability  # weight bins by 4 p (1 - p) of the solver's success rate
        self.goals = defaultdict(list)
        self.outcomes = defaultdict(lambda: deque(maxlen=achievability_window))  # 1 per success, 0 per failure

    def add(self, key, goal):
        self.goals[key].append(goal)

    def record(self, key, outcomes):
        """Practice outcomes of one group in rollout order (True = success)."""
        self.outcomes[key].extend(outcomes)

    def success_rate(self, key):
        """Posterior mean of the solver's recent success rate under a uniform Beta(1, 1) prior."""
        outcomes = self.outcomes[key]
        return (1 + sum(outcomes)) / (2 + len(outcomes))

    def bin_weights(self):
        weights = {}
        for key, goals in self.goals.items():
            weight = len(goals) ** (1 + self.alpha)
            if self.achievability:
                p = self.success_rate(key)
                weight *= 4 * p * (1 - p)
            weights[key] = weight
        return weights

    def sample(self, count, rng):
        """count goals: a bin by weight, then a goal uniformly within it."""
        if not self.goals:
            raise ValueError('the goal archive is empty: no exploration episode has produced a goal yet')
        weights = self.bin_weights()
        keys = list(weights)
        chosen = rng.choices(keys, weights=[weights[k] for k in keys], k=count)
        return [(key, rng.choice(self.goals[key])) for key in chosen]

    def entropy(self):
        """Entropy (nats) of the achieved-goal distribution over bins: what Skew-Fit tries to raise."""
        total = sum(len(g) for g in self.goals.values())
        return -sum(len(g) / total * math.log(len(g) / total) for g in self.goals.values())

    def num_goals(self):
        return sum(len(g) for g in self.goals.values())
