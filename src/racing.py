"""Racing selection for the EvoPress final selection stage (FastEvo, Route 1, inexact).

The final stage scores the parent and the stage-1 survivors on the same ~32K calibration tokens,
which arrive as ~30 documents. We score documents one at a time; after each document an offspring
is dropped once its running paired KL gap to the parent, d = KL(offspring) - KL(parent), exceeds
z standard errors (token-weighted, after at least `min_docs` documents). When every offspring has
been dropped the parent wins and the stage stops early. Otherwise the winner is the lowest KL on the
documents scored, exactly as in the full evaluation.

Same rule as analysis/simulate_racing.py.
"""

import math
from typing import Sequence

import numpy as np


def weighted_mean_se(diffs: Sequence[float], weights: Sequence[float]):
    w = np.asarray(weights, float)
    x = np.asarray(diffs, float)
    if np.sum(w) == 0:
        return 0.0, math.inf
    m = float(np.sum(w * x) / np.sum(w))
    if np.count_nonzero(w) < 2:
        return m, math.inf
    var = np.sum(w * (x - m) ** 2) / np.sum(w)
    n_eff = np.sum(w) ** 2 / np.sum(w**2)
    return m, math.sqrt(var / max(n_eff - 1, 1))


def clearly_worse(offspring_kl, parent_kl, tokens, z: float, min_docs: int) -> bool:
    if len(tokens) < min_docs:
        return False
    m, se = weighted_mean_se([a - b for a, b in zip(offspring_kl, parent_kl)], tokens)
    return m > z * se


def weighted_kl(doc_kl, tokens) -> float:
    return sum(k * t for k, t in zip(doc_kl, tokens)) / sum(tokens)
