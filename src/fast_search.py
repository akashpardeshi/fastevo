"""FastEvo selection for the quantization and unstructured-sparsity searches (Route 1).

The same machinery as the depth-pruning search (evo_drop_search.py), written against a small `Space`
interface so it does not depend on how a configuration is represented or loaded:

  - exact prefix caching: run the parent once per minibatch, start each offspring at its first block
    whose compression level differs (fitness bitwise identical to compute_kl_div);
  - refresh period K: keep each stage's minibatch (and the parent's cache) for K generations;
  - racing (final stage): drop an offspring once its paired KL gap to the parent exceeds z standard errors;
  - successive halving (first stage): after >= min_tokens tokens keep only the `keep` best offspring.

Candidates are levels per linear layer (nested per group for quantization, flat for sparsity). A layer
name looks like "model.layers.{i}.self_attn.q_proj"; its decoder block i is the caching granularity.
"""

import copy
import math
import os
import random
from typing import Callable, List, Optional

import numpy as np
import torch

from src.metrics import FAST_TRANSFER, compute_kl_div, targets_to_device
from src.prefix_cache import PrefixCache
from src.racing import clearly_worse, weighted_kl

SEARCH_STATS = {
    "tokens_forwarded": 0,
    "block_token_forwards": 0,
    "candidate_evals": 0,
    "blocks_skipped": 0,
    "cache_build_passes": 0,
    "race_dropped": 0,
    "race_early_stops": 0,
    "race_docs_seen": 0,
    "race_docs_total": 0,
    "refresh_resamples": 0,
    "refresh_ref_rebuilds": 0,
    "refresh_ref_reuses": 0,
    "halving_dropped": 0,
    "halving_cuts": 0,
}


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def set_rng_state(s: dict):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])


def save_checkpoint(path: str, state: dict):
    """Search state at the top of a generation (atomic: a crash mid-write keeps the previous one)."""
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_checkpoint(path: Optional[str]) -> Optional[dict]:
    if not path or not os.path.exists(path):
        return None
    return torch.load(path, weights_only=False)


def open_log(path: Optional[str], resume: Optional[dict]):
    """Open the JSONL log. On resume keep the records of generations before the checkpoint and append."""
    if not path:
        return None
    if resume is None or not os.path.exists(path):
        return open(path, "w")
    import json
    keep = []
    for line in open(path):
        rec = json.loads(line)
        if rec.get("event") in ("generation", "final") and rec.get("gen", 0) >= resume["generation"]:
            continue
        keep.append(line)
    f = open(path, "w")
    f.writelines(keep)
    return f


def block_index(layer_name: str) -> int:
    parts = layer_name.split(".")
    return int(parts[parts.index("layers") + 1])


class Space:
    """How to load a candidate and where it first differs from another one."""

    def __init__(self, model, layer_names: List[str], load_fn: Callable, flatten: Callable = lambda c: c):
        self.model = model
        self.load = load_fn  # load_fn(candidate): make the model compute this configuration
        self.flatten = flatten  # candidate -> flat list of levels, aligned with layer_names
        self.block_of = [block_index(n) for n in layer_names]
        self.num_layers = len(PrefixCache(model).layers)
        self.gpu_cache_gb = 8.0  # caches larger than this keep block inputs on CPU (set from --gpu_cache_gb)

    def cache_device(self, num_tokens: int):
        gb = num_tokens * self.num_layers * self.model.config.hidden_size * 2 / 1e9
        return "cpu" if gb > self.gpu_cache_gb else None

    def first_block(self, candidate, reference) -> Optional[int]:
        diff = [b for b, x, y in zip(self.block_of, self.flatten(candidate), self.flatten(reference)) if x != y]
        return min(diff) if diff else None

    def start(self, candidate, reference) -> int:
        """Block to start the forward at. An offspring identical to the parent (possible in the sparsity
        search, whose mutation may undo itself) recomputes only the last block: still exact."""
        s = self.first_block(candidate, reference)
        return self.num_layers - 1 if s is None else s


def sample_minibatch(calibration_data, target_logits, num_tokens: int):
    """Random selection minibatch with exactly num_tokens tokens (upstream sampling, KL fitness)."""
    minibatch, ids, targets = [], [], []
    tokens_used = 0
    while tokens_used < num_tokens:
        i = random.randint(0, len(calibration_data) - 1)
        if i in ids:
            continue
        ids.append(i)
        if tokens_used + calibration_data[i].shape[1] > num_tokens:
            minibatch.append(calibration_data[i][:, : num_tokens - tokens_used])
            targets.append(target_logits[i][:, : num_tokens - tokens_used])
            tokens_used = num_tokens
        else:
            minibatch.append(calibration_data[i])
            targets.append(target_logits[i])
            tokens_used += calibration_data[i].shape[1]
    return minibatch, targets, tokens_used


def _count(tok, n_blocks):
    SEARCH_STATS["tokens_forwarded"] += tok
    SEARCH_STATS["block_token_forwards"] += tok * n_blocks


def exact_selection(space: Space, candidates, minibatch, targets, tokens_used, pc: PrefixCache, reference):
    """Exact prefix caching: same fitness values as running compute_kl_div on every candidate."""
    L = space.num_layers
    fitnesses = [None] * len(candidates)
    ref_idx = next((i for i, c in enumerate(candidates) if c == reference), None)
    pc.store_device = space.cache_device(tokens_used)  # whole minibatch is cached at once
    space.load(reference)
    if ref_idx is not None:  # final stage: the parent's full pass builds the cache and is its fitness
        fitnesses[ref_idx] = pc.build(minibatch, targets)
        SEARCH_STATS["candidate_evals"] += 1
        _count(tokens_used, L)
    else:  # extra pass only to build the cache
        pc.build(minibatch)
        SEARCH_STATS["cache_build_passes"] += 1
        SEARCH_STATS["block_token_forwards"] += tokens_used * L
    for i, c in enumerate(candidates):
        if i == ref_idx:
            continue
        s = space.start(c, reference)
        space.load(c)
        fitnesses[i] = pc.kl_from(s, targets)
        SEARCH_STATS["candidate_evals"] += 1
        SEARCH_STATS["blocks_skipped"] += s
        _count(tokens_used, L - s)
    pc.clear()
    return fitnesses


def race_selection(space: Space, candidates, ref_idx, minibatch, targets, pc: PrefixCache, z, min_docs):
    """Racing final stage, document by document. Dropped offspring get +inf."""
    L = space.num_layers
    reference = candidates[ref_idx]
    offspring = [i for i in range(len(candidates)) if i != ref_idx]
    starts = {i: space.start(candidates[i], reference) for i in offspring}
    doc_kl = {i: [] for i in range(len(candidates))}
    tokens = []
    active = set(offspring)
    pc.store_device = None  # one document at a time: fits on the GPU
    pc.begin()
    for d, input_ids in enumerate(minibatch):
        if not active:
            break
        tok = input_ids.shape[1]
        tokens.append(tok - 1)  # predicted tokens, as weighted by compute_kl_div
        space.load(reference)
        doc_kl[ref_idx].append(pc.build_one(input_ids, targets, d))
        _count(tok, L)
        for i in sorted(active):
            space.load(candidates[i])
            doc_kl[i].append(pc.kl_one(starts[i], d, targets))
            _count(tok, L - starts[i])
        pc.release(d)
        for i in list(active):
            if clearly_worse(doc_kl[i], doc_kl[ref_idx], tokens, z, min_docs):
                active.discard(i)
                SEARCH_STATS["race_dropped"] += 1
    pc.clear()
    SEARCH_STATS["candidate_evals"] += len(candidates)
    SEARCH_STATS["blocks_skipped"] += sum(starts.values())
    SEARCH_STATS["race_docs_seen"] += len(tokens)
    SEARCH_STATS["race_docs_total"] += len(minibatch)
    if not active and len(tokens) < len(minibatch):
        SEARCH_STATS["race_early_stops"] += 1
    fitnesses = [math.inf] * len(candidates)
    for i in [ref_idx, *active]:
        fitnesses[i] = weighted_kl(doc_kl[i], tokens)
    return fitnesses


def halve(active, doc_kl, tokens, halving, halved):
    """Once >= min_tokens predicted tokens are scored, keep the `keep` offspring with the lowest KL."""
    if halving is None or halved:
        return active, halved
    keep, min_tokens = halving
    if sum(tokens) < max(min_tokens, 1):
        return active, False
    if len(active) > keep:
        ranked = sorted(active, key=lambda i: weighted_kl(doc_kl[i], tokens))
        SEARCH_STATS["halving_dropped"] += len(active) - keep
        active = set(ranked[:keep])
    SEARCH_STATS["halving_cuts"] += 1
    return active, True


def halving_selection(space: Space, candidates, minibatch, targets, pc: PrefixCache, reference, halving):
    """First stage (parent not a candidate) with successive halving. Cut offspring get +inf."""
    L = space.num_layers
    starts = [space.start(c, reference) for c in candidates]
    doc_kl = {i: [] for i in range(len(candidates))}
    tokens = []
    active, halved = set(range(len(candidates))), False
    pc.store_device = None  # one document at a time: fits on the GPU
    pc.begin()
    for d, input_ids in enumerate(minibatch):
        tok = input_ids.shape[1]
        tokens.append(tok - 1)
        space.load(reference)
        pc.build_one(input_ids, targets, d)  # cache only: the parent is not a candidate here
        SEARCH_STATS["block_token_forwards"] += tok * L
        for i in sorted(active):
            space.load(candidates[i])
            doc_kl[i].append(pc.kl_one(starts[i], d, targets))
            _count(tok, L - starts[i])
        pc.release(d)
        active, halved = halve(active, doc_kl, tokens, halving, halved)
    pc.clear()
    SEARCH_STATS["cache_build_passes"] += 1
    SEARCH_STATS["candidate_evals"] += len(candidates)
    SEARCH_STATS["blocks_skipped"] += sum(starts)
    fitnesses = [math.inf] * len(candidates)
    for i in active:
        fitnesses[i] = weighted_kl(doc_kl[i], tokens)
    return fitnesses


class StageCache:
    """Refresh-period state of one selection stage: a fixed minibatch (resampled every K generations) and
    a persistent prefix cache of the parent on it, with the parent's per-document KL."""

    def __init__(self, model, store_device=None):
        self.cache = PrefixCache(model)
        self.cache.store_device = store_device
        self.minibatch = None
        self.targets = None
        self.tokens = None
        self.ref = None
        self.ref_doc_kl = None

    def refresh(self, calibration_data, target_logits, num_tokens):
        self.minibatch, self.targets, _ = sample_minibatch(calibration_data, target_logits, num_tokens)
        self.tokens = [x.shape[1] - 1 for x in self.minibatch]
        self.invalidate()

    def invalidate(self):
        self.ref = None
        self.ref_doc_kl = None
        self.cache.clear()


def pairwise_worse(K: np.ndarray, w: np.ndarray, z: float) -> np.ndarray:
    """K: (n, docs) per-document KL of n candidates on the same documents, w: tokens per document.
    worse[i, j] is True when i's token-weighted paired KL gap to j exceeds z standard errors
    (same statistic as racing.clearly_worse, for every pair at once)."""
    if np.count_nonzero(w) < 2:  # one document: no variance estimate, nothing is clearly worse
        return np.zeros((len(K), len(K)), bool)
    D = K[:, None, :] - K[None, :, :]
    W = w.sum()
    m = (D * w).sum(-1) / W
    var = (w * (D - m[..., None]) ** 2).sum(-1) / W
    n_eff = W**2 / (w**2).sum()
    se = np.sqrt(var / max(n_eff - 1, 1))
    return m > z * se


def leader_race(active, doc_kl, tokens, keep, z, min_docs):
    """Drop every active candidate that is clearly worse than at least `keep` other active candidates.
    Such a candidate cannot be among the `keep` best. The parent is a candidate like any other."""
    if len(tokens) < min_docs or len(active) <= keep:
        return active
    ids = sorted(active)
    K = np.array([doc_kl[i] for i in ids])
    worse = pairwise_worse(K, np.asarray(tokens, float), z)
    beaten_by = worse.sum(1)
    out = {i for i, b in zip(ids, beaten_by) if b < keep}
    if len(out) < keep:  # never drop below `keep`: keep the best by running mean
        means = K @ np.asarray(tokens, float)
        out = {ids[j] for j in np.argsort(means)[:keep]}
    SEARCH_STATS["race_dropped"] += len(active) - len(out)
    return out


DUMP = {"path": None, "calls": 0}


def fixed_token_selection(space: Space, candidates, sc: StageCache, reference, race=None, halving=None,
                          keep=1, race_rule="parent"):
    """Selection on a stage's fixed minibatch, reusing the parent's cache and per-document KL.
    Documents are the outer loop: each document's target logits go to the GPU once for all candidates.
    race_rule "parent": final stage only, drop offspring clearly worse than the parent.
    race_rule "leader": any stage it is given for, drop candidates (parent included) clearly worse than
    `keep` others; the stage stops as soon as only `keep` remain."""
    L = space.num_layers
    tokens = sc.tokens
    ref_idx = next((i for i, c in enumerate(candidates) if c == reference), None)
    if sc.ref != reference or sc.ref_doc_kl is None:
        space.load(reference)
        sc.cache.begin()
        sc.ref_doc_kl = [sc.cache.build_one(x, sc.targets, d) for d, x in enumerate(sc.minibatch)]
        sc.ref = copy.deepcopy(reference)
        _count(sum(t + 1 for t in tokens), L)
        SEARCH_STATS["refresh_ref_rebuilds"] += 1
    else:
        SEARCH_STATS["refresh_ref_reuses"] += 1

    fitnesses = [math.inf] * len(candidates)
    offspring = [i for i in range(len(candidates)) if i != ref_idx]
    starts = {i: space.start(candidates[i], reference) for i in offspring}
    SEARCH_STATS["candidate_evals"] += len(candidates)
    SEARCH_STATS["blocks_skipped"] += sum(starts.values())

    leader = race is not None and race_rule == "leader"
    racing = race is not None and not leader and ref_idx is not None
    halving = halving if ref_idx is None else None
    doc_kl = {i: [] for i in offspring}
    if ref_idx is not None:
        doc_kl[ref_idx] = []
    active, halved = set(doc_kl), False
    seen = 0
    for d in range(len(sc.minibatch)):
        if not (active - {ref_idx}) or (leader and len(active) <= keep and d > 0):
            break
        seen = d + 1
        target = None
        if FAST_TRANSFER["enabled"]:
            target = targets_to_device(sc.targets, d, d + 1, sc.cache.device)
        if ref_idx is not None:
            doc_kl[ref_idx].append(sc.ref_doc_kl[d])
        for i in sorted(active - {ref_idx}):
            space.load(candidates[i])
            doc_kl[i].append(sc.cache.kl_one(starts[i], d, sc.targets, target))
            _count(tokens[d] + 1, L - starts[i])
        del target
        if racing:
            z, min_docs = race
            for i in list(active - {ref_idx}):
                if clearly_worse(doc_kl[i], sc.ref_doc_kl[: d + 1], tokens[: d + 1], z, min_docs):
                    active.discard(i)
                    SEARCH_STATS["race_dropped"] += 1
        if leader:
            active = leader_race(active, doc_kl, tokens[: d + 1], keep, *race)
        active, halved = halve(active, doc_kl, tokens[: d + 1], halving, halved)
    if race is not None:
        SEARCH_STATS["race_docs_seen"] += seen
        SEARCH_STATS["race_docs_total"] += len(sc.minibatch)
        if seen < len(sc.minibatch):
            SEARCH_STATS["race_early_stops"] += 1
    if DUMP["path"] is not None:
        import json
        with open(DUMP["path"], "a") as f:
            f.write(json.dumps({"call": DUMP["calls"], "n": len(candidates), "keep": keep, "ref_idx": ref_idx,
                                "tokens": tokens[:seen], "starts": [starts.get(i, None) for i in range(len(candidates))],
                                "doc_kl": [doc_kl.get(i, []) for i in range(len(candidates))]}) + "\n")
        DUMP["calls"] += 1
    for i in active:
        fitnesses[i] = weighted_kl(doc_kl[i], tokens[: len(doc_kl[i])])
    return fitnesses


def selection(
    space: Space,
    candidates,
    num_survive: int,
    calibration_data,
    num_tokens: int,
    target_logits,
    prefix_cache: Optional[PrefixCache] = None,
    reference=None,
    race=None,
    halving=None,
    stage_cache: Optional[StageCache] = None,
    race_rule: str = "parent",
):
    """Drop-in for the upstream selection() with KL fitness. With no FastEvo option this is the upstream
    loop (sample a minibatch, load and score every candidate)."""
    if stage_cache is not None:
        fitnesses = fixed_token_selection(space, candidates, stage_cache, reference, race, halving, num_survive, race_rule)
    else:
        minibatch, targets, tokens_used = sample_minibatch(calibration_data, target_logits, num_tokens)
        ref_in = reference is not None and reference in candidates
        assert race_rule == "parent" or race is None, "--race_rule leader needs --refresh_every"
        if race is not None and prefix_cache is not None and ref_in:
            assert num_survive == 1, "racing: final stage with one survivor"
            fitnesses = race_selection(
                space, candidates, candidates.index(reference), minibatch, targets, prefix_cache, *race
            )
        elif halving is not None and prefix_cache is not None and reference is not None and not ref_in:
            assert halving[0] >= num_survive, "--halve_keep must be >= the stage's survivors"
            fitnesses = halving_selection(space, candidates, minibatch, targets, prefix_cache, reference, halving)
        elif prefix_cache is not None and reference is not None:
            fitnesses = exact_selection(space, candidates, minibatch, targets, tokens_used, prefix_cache, reference)
        else:
            fitnesses = []
            for c in candidates:
                space.load(c)
                fitnesses.append(compute_kl_div(space.model, minibatch, targets))
                SEARCH_STATS["candidate_evals"] += 1
                _count(tokens_used, space.num_layers)
    best_ids = np.argsort(fitnesses)[:num_survive]
    return [candidates[i] for i in best_ids], [fitnesses[i] for i in best_ids]


def add_fastevo_args(parser):
    g = parser.add_argument_group("FastEvo (Route 1)")
    g.add_argument("--fast_eval", action="store_true", help="Pinned target logits, no CPU-side concat (exact).")
    g.add_argument("--weight_cache_gb", type=float, default=0.0,
                   help="Keep compressed weights in CPU memory (LRU, this many GB) instead of torch.load (exact).")
    g.add_argument("--weight_gpu_gb", type=float, default=0.0,
                   help="With --weight_cache_gb: also keep this many GB of recently used weights on the GPU (exact).")
    g.add_argument("--prefix_cache", action="store_true", help="Exact prefix caching.")
    g.add_argument("--refresh_every", type=int, default=1, help="Keep each stage's minibatch for K generations.")
    g.add_argument("--gpu_cache_gb", type=float, default=8.0,
                   help="With --refresh_every: stages whose persistent cache exceeds this are stored on CPU.")
    g.add_argument("--race_z", type=float, default=None, help="Racing in the final stage (z threshold).")
    g.add_argument("--race_min_docs", type=int, default=4)
    g.add_argument("--race_rule", choices=["parent", "leader"], default="parent",
                   help="parent: final stage, drop offspring clearly worse than the parent. leader: drop any "
                        "candidate clearly worse than `survivors` others (needs --refresh_every).")
    g.add_argument("--race_stages", type=int, nargs="+", default=None,
                   help="1-based stages to race in (default: every stage after the first).")
    g.add_argument("--no_empty_cache", action="store_true",
                   help="Skip torch.cuda.empty_cache() per document (exact; use expandable segments).")
    g.add_argument("--dump_doc_kl", type=str, default=None,
                   help="Append every candidate's per-document KL of each refresh-period selection (JSONL).")
    g.add_argument("--halve_keep", type=int, default=None, help="First stage: keep this many after the cut.")
    g.add_argument("--halve_min_tokens", type=int, default=1024)
    g.add_argument("--log_jsonl", type=str, default=None, help="Per-generation timing / stats log.")
    g.add_argument("--checkpoint", type=str, default=None,
                   help="Save the search state every generation here and resume from it if it exists.")
    g.add_argument("--no_eval", action="store_true", help="Skip test-set evaluation during the search.")
    g.add_argument("--save_config", type=str, default=None, help="Where to write the final configuration.")
    return g


def check_fastevo_args(args):
    for flag in ("refresh_every", "race_z", "halve_keep"):
        v = getattr(args, flag)
        if (flag == "refresh_every" and v > 1) or (flag != "refresh_every" and v is not None):
            assert args.prefix_cache, f"--{flag} requires --prefix_cache"
    assert args.fitness_fn == "kl" or not args.prefix_cache, "FastEvo options need --fitness_fn kl"
