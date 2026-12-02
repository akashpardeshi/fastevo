"""FastEvo Route 2: exploration-focused variants of the EvoPress (1+lambda) search.

All three keep EvoPress's local level-switch mutations, so the Route 1 evaluation speedups (prefix
cache, refresh period, halving) still apply. Each uses its own RNG, so default runs keep the upstream
random stream untouched.

* (mu+lambda): upstream's --population_size mu with --survivors_per_selection ... mu. Nothing here;
  the main script only guards incompatible options.
* Simulated annealing (SimulatedAnnealing): in the final stage the best offspring replaces the parent
  if it is better, or else with probability exp(-delta / T), T cooling geometrically from t0 to t1.
  Because the walk may leave a good parent behind, an archive of accepted parents is kept and the best
  few are re-scored on a larger minibatch at the end.
* CEM over the mutation distribution (CEMMutation): a per-unit drop probability q, updated toward the
  units dropped by each generation's stage-1 survivors. A mutation then drops a kept unit with weight
  q + eps and restores a dropped unit with weight (1 - q) + eps (uniform when q is uniform), i.e. the
  cross-entropy method on where to mutate rather than on whole configurations.
"""

import math
import random
from typing import Dict, List

UNITS = ("attn", "mlp")


class SimulatedAnnealing:
    def __init__(self, t0: float, t1: float, generations: int, seed: int, archive_size: int = 4):
        assert t0 > 0 and t1 > 0
        self.t0, self.t1, self.generations = t0, t1, max(generations, 1)
        self.rng = random.Random(seed + 7919)
        self.archive: List[tuple] = []  # (fitness when accepted, gen, config)
        self.archive_size = archive_size

    def temperature(self, gen: int) -> float:
        frac = min(gen / max(self.generations - 1, 1), 1.0)
        return self.t0 * (self.t1 / self.t0) ** frac

    def accept(self, parent_fit: float, child_fit: float, gen: int) -> str:
        """'better', 'worse' (accepted anyway) or 'reject'. child_fit = inf (raced out) is rejected."""
        if not math.isfinite(child_fit):
            return "reject"
        if child_fit < parent_fit:
            return "better"
        if self.rng.random() < math.exp(-(child_fit - parent_fit) / self.temperature(gen)):
            return "worse"
        return "reject"

    def remember(self, config: Dict[str, List[bool]], fitness: float, gen: int):
        if any(c == config for _, _, c in self.archive):
            return
        self.archive.append((fitness, gen, {k: list(v) for k, v in config.items()}))
        self.archive.sort(key=lambda e: e[0])
        del self.archive[self.archive_size :]

    def finalists(self, current) -> List[Dict[str, List[bool]]]:
        out = [{k: list(v) for k, v in current.items()}]
        for _, _, c in self.archive:
            if c not in out:
                out.append(c)
        return out


class CEMMutation:
    def __init__(self, num_blocks: int, frac_dropped: float, alpha: float, eps: float, seed: int):
        self.q = {u: [frac_dropped] * num_blocks for u in UNITS}
        self.alpha, self.eps = alpha, eps
        self.rng = random.Random(seed + 104729)

    def update(self, elites: List[Dict[str, List[bool]]]):
        if not elites:
            return
        for u in UNITS:
            for i in range(len(self.q[u])):
                freq = sum(e[u][i] for e in elites) / len(elites)
                self.q[u][i] = (1 - self.alpha) * self.q[u][i] + self.alpha * freq

    def _pick(self, idx: List[int], weights: List[float]) -> int:
        return self.rng.choices(idx, weights=weights, k=1)[0]

    def pick_drop(self, state: Dict[str, List[bool]], unit: str) -> int:
        """Index of a currently kept unit to drop."""
        idx = [i for i, d in enumerate(state[unit]) if not d]
        return self._pick(idx, [self.q[unit][i] + self.eps for i in idx])

    def pick_restore(self, state: Dict[str, List[bool]], unit: str) -> int:
        """Index of a currently dropped unit to restore."""
        idx = [i for i, d in enumerate(state[unit]) if d]
        return self._pick(idx, [1.0 - self.q[unit][i] + self.eps for i in idx])

    def entropy(self) -> float:
        """Mean binary entropy of q (bits); 1 = undecided, 0 = converged."""
        h = []
        for u in UNITS:
            for p in self.q[u]:
                p = min(max(p, 1e-9), 1 - 1e-9)
                h.append(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)))
        return sum(h) / len(h)
