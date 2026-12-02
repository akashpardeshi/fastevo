"""CPU-only logic test for fixed-token (refresh-period) selection, with and without racing.

    python tests/test_refresh_logic.py

A fake cache returns KL = sum of per-unit costs of the dropped units + per-document noise, so the
correct fitness of every candidate is known in closed form. Checks:
  1. without racing, fitnesses equal the token-weighted closed form and the best candidate wins
  2. the parent's cache is reused while it is unchanged and rebuilt when it changes
  3. racing keeps the correct winner when gaps are large, and stops early when the parent dominates
  4. stage-1 halving (parent not a candidate), on the refresh path and the plain prefix-cache path:
     with keep >= #offspring it changes nothing; with keep < #offspring it cuts after min_tokens and
     still returns the correct best 2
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

    def release(self, d):
        pass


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

    # 4. halving on stage 1 (parent not among candidates)
    wrong_r = wrong_p = 0
    for t in range(100):
        sc = make_stage(6)
        parent = rand_state()
        cands = unique_children(parent, 32)
        surv_full, fit_full = eds.fixed_token_selection(None, layers, cands, 2, sc, parent, False, None)
        surv_same, fit_same = eds.fixed_token_selection(None, layers, cands, 2, sc, parent, False, None, (32, 256))
        if t == 0:
            ok &= surv_same == surv_full and fit_same == fit_full
            print(f"[4a] keep=32 identical to no halving: {surv_same == surv_full and fit_same == fit_full}")
        cuts = eds.SEARCH_STATS["halving_cuts"]
        surv_h, fit_h = eds.fixed_token_selection(None, layers, cands, 2, sc, parent, False, None, (8, 256))
        ok &= eds.SEARCH_STATS["halving_cuts"] == cuts + 1
        wrong_r += surv_h != surv_full or any(abs(a - b) > 1e-12 for a, b in zip(fit_h, fit_full))
        # plain prefix-cache path: same minibatch, fresh fake cache
        pc = FakeCache()
        fits = eds.halving_selection(None, layers, cands, sc.minibatch, sc.targets, pc, parent, False, (8, 256))
        best2 = sorted(range(len(cands)), key=lambda i: fits[i])[:2]
        wrong_p += [cands[i] for i in best2] != surv_full
        ok &= sum(f != math.inf for f in fits) == 8
    ok &= wrong_r == 0 and wrong_p == 0
    print(f"[4b] halving keep=8: wrong survivors refresh path {wrong_r}/100, plain path {wrong_p}/100; "
          f"dropped {eds.SEARCH_STATS['halving_dropped']} offspring")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
