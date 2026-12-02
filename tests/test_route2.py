"""CPU-only checks for src/route2.py.

    python tests/test_route2.py
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.route2 import CEMMutation, SimulatedAnnealing  # noqa: E402

N, K = 32, 8


def state(dropped_attn, dropped_mlp):
    return {"attn": [i in dropped_attn for i in range(N)], "mlp": [i in dropped_mlp for i in range(N)]}


def main():
    ok = True

    # --- simulated annealing ---
    sa = SimulatedAnnealing(t0=0.01, t1=1e-4, generations=128, seed=0)
    t_ok = abs(sa.temperature(0) - 0.01) < 1e-12 and abs(sa.temperature(127) - 1e-4) < 1e-12
    t_ok &= all(sa.temperature(g) > sa.temperature(g + 1) for g in range(127))
    print(f"[sa1] geometric cooling from t0 to t1: {t_ok}")
    ok &= t_ok

    better = sa.accept(0.5, 0.49, 0) == "better"
    raced = sa.accept(0.5, math.inf, 0) == "reject"
    print(f"[sa2] better child accepted: {better}; raced-out child rejected: {raced}")
    ok &= better and raced

    # acceptance rate of a worse child matches exp(-delta/T)
    delta, trials = 0.01, 20000
    for gen in (0, 64):
        T = sa.temperature(gen)
        rate = sum(sa.accept(0.5, 0.5 + delta, gen) == "worse" for _ in range(trials)) / trials
        expect = math.exp(-delta / T)
        good = abs(rate - expect) < 4 * math.sqrt(expect * (1 - expect) / trials) + 1e-3
        print(f"[sa3] gen {gen}: T={T:.2e} accept-worse rate {rate:.3f} vs exp(-d/T) {expect:.3f}: {good}")
        ok &= good

    sa2 = SimulatedAnnealing(t0=0.01, t1=1e-4, generations=10, seed=0, archive_size=2)
    a, b, c = state({0}, {1}), state({2}, {3}), state({4}, {5})
    sa2.remember(a, 0.30, 0)
    sa2.remember(b, 0.20, 1)
    sa2.remember(a, 0.10, 2)  # duplicate config: ignored
    sa2.remember(c, 0.25, 3)
    fin = sa2.finalists(c)
    arch_ok = [f for f, _, _ in sa2.archive] == [0.20, 0.25] and fin[0] == c and b in fin and len(fin) == 2
    print(f"[sa4] archive keeps the best distinct parents, finalists = current + archive: {arch_ok}")
    ok &= arch_ok

    # --- CEM mutation ---
    cem = CEMMutation(N, K / N, alpha=0.5, eps=0.05, seed=0)
    s = state(set(range(K)), set(range(K, 2 * K)))
    valid = all(not s["attn"][cem.pick_drop(s, "attn")] for _ in range(200))
    valid &= all(s["attn"][cem.pick_restore(s, "attn")] for _ in range(200))
    print(f"[cem1] picks a kept unit to drop and a dropped unit to restore: {valid}")
    ok &= valid

    counts = [0] * N
    for _ in range(24000):
        counts[cem.pick_drop(s, "attn")] += 1
    kept = [i for i in range(N) if not s["attn"][i]]
    uniform = max(counts[i] for i in kept) / min(counts[i] for i in kept) < 1.25
    print(f"[cem2] uniform q -> (near) uniform mutation over kept units: {uniform}")
    ok &= uniform

    elite = state({20, 21, 22, 23, 24, 25, 26, 27}, set(range(K)))
    h0 = cem.entropy()
    for _ in range(6):
        cem.update([elite])
    moved = all(cem.q["attn"][i] > 0.9 for i in range(20, 28)) and all(cem.q["attn"][i] < 0.05 for i in range(8))
    lower = cem.entropy() < h0
    counts = [0] * N
    for _ in range(5000):
        counts[cem.pick_drop(s, "attn")] += 1
    biased = sum(counts[20:28]) / 5000 > 0.6  # units the elites drop get dropped more
    print(f"[cem3] q moves toward elites: {moved}; entropy falls: {lower}; drops biased to elite units: {biased}")
    ok &= moved and lower and biased

    still_explores = min(counts[i] for i in kept) > 0
    print(f"[cem4] eps floor keeps every kept unit reachable: {still_explores}")
    ok &= still_explores

    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
