"""CPU-only logic test for fixed-token (refresh-period) selection, with and without racing.

    python tests/test_refresh_logic.py

A fake cache returns KL = sum of per-unit costs of the dropped units + per-document noise, so the
correct fitness of every candidate is known in closed form. Checks:
  1. without racing, fitnesses equal the token-weighted closed form and the best candidate wins
  2. the parent's cache is reused while it is unchanged and rebuilt when it changes
  3. racing keeps the correct winner when gaps are large, and stops early when the parent dominates
"""

import copy
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evo_drop_search as eds  # noqa: E402

N = 8
random.seed(0)
UNIT_COST = {(t, i): random.uniform(0.0, 1.0) for t in ("attn", "mlp") for i in range(N)}
LOADED = {}


def kl_of(state, doc):
    base = sum(UNIT_COST[(t, i)] for t in ("attn", "mlp") for i in range(N) if state[t][i])
    return base + 0.01 * math.sin(7 * doc + base)  # small doc-dependent noise


class FakeCache:
    def __init__(self):
        self.entries = None
        self.builds = 0
        self.peak_cache_bytes = 0

    def begin(self):
        self.entries = []
        self.builds += 1

    def build_one(self, x, targets, d):
        self.entries.append(d)
        return kl_of(LOADED["state"], d)

    def kl_one(self, start, d, targets):
        assert self.entries is not None and start >= 0
        return kl_of(LOADED["state"], d)

    def clear(self):
        self.entries = None


def fake_load_states(model, layers, state, two):
    LOADED["state"] = copy.deepcopy(state)


class FakeTensor:
    def __init__(self, n):
        self.shape = (1, n)


def make_stage(num_docs=10):
    sc = eds.StageCache.__new__(eds.StageCache)
    sc.cache = FakeCache()
    sc.minibatch = [FakeTensor(random.randint(200, 2000)) for _ in range(num_docs)]
    sc.targets = [None] * num_docs
    sc.tokens = [x.shape[1] for x in sc.minibatch]
    sc.ref = None
    sc.ref_doc_kl = None
    return sc


def rand_state(k=2):
    s = {"attn": [False] * N, "mlp": [False] * N}
    for t in ("attn", "mlp"):
        for i in random.sample(range(N), k):
            s[t][i] = True
    return s


def closed_form(state, tokens):
    return sum(kl_of(state, d) * t for d, t in enumerate(tokens)) / sum(tokens)


def unique_children(parent, n):
    kids = []
    while len(kids) < n:
        c = rand_state()
        if c != parent and c not in kids:
            kids.append(c)
    return kids


def main():
    eds.load_states = fake_load_states
    ok = True
    layers = [None] * N

    # 1. no racing: exact closed-form fitness, best wins
    sc = make_stage()
    parent = rand_state()
    cands = unique_children(parent, 5) + [parent]
    surv, fit = eds.fixed_token_selection(None, layers, cands, 1, sc, parent, False, None)
    best = min(cands, key=lambda c: closed_form(c, sc.tokens))
    ok &= surv[0] == best and abs(fit[0] - closed_form(best, sc.tokens)) < 1e-12
    print(f"[1] winner correct and fitness exact: {surv[0] == best}")

    # 2. reuse while the parent is unchanged, rebuild when it changes
    builds = sc.cache.builds
    eds.fixed_token_selection(None, layers, unique_children(parent, 4) + [parent], 1, sc, parent, False, None)
    reused = sc.cache.builds == builds
    new_parent = unique_children(parent, 1)[0]
    eds.fixed_token_selection(None, layers, unique_children(new_parent, 4) + [new_parent], 1, sc, new_parent, False, None)
    rebuilt = sc.cache.builds == builds + 1
    ok &= reused and rebuilt
    print(f"[2] cache reused for same parent: {reused}; rebuilt after parent change: {rebuilt}")

    # 3. racing: correct winner over many random trials; early stop when parent dominates
    wrong, early = 0, 0
    for _ in range(200):
        sc = make_stage(30)
        parent = rand_state()
        cands = unique_children(parent, 2) + [parent]
        stops_before = eds.SEARCH_STATS["race_early_stops"]
        surv, _ = eds.fixed_token_selection(None, layers, cands, 1, sc, parent, False, (2.5, 4))
        best = min(cands, key=lambda c: closed_form(c, sc.tokens))
        wrong += surv[0] != best
        early += eds.SEARCH_STATS["race_early_stops"] > stops_before
    ok &= wrong == 0 and early > 0
    print(f"[3] racing: wrong winners {wrong}/200 (gaps >> noise here), early stops {early}/200")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
