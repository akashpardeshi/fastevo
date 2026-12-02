import argparse
import random
import os
import copy
import json
import math
import time
import numpy as np
from tqdm import trange
from typing import List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    import wandb

    has_wandb = True
except ModuleNotFoundError:
    has_wandb = False

from src.data_utils import get_data
from src.common_utils import fix_seed
from src.model_utils import (
    get_layers,
    get_attn_layer_name,
    get_mlp_layer_name,
    make_dummy_forward,
    dummy_initialize,
    restore_forward,
)
from src.metrics import compute_perplexity, compute_kl_div, FAST_TRANSFER
from src.prefix_cache import PrefixCache, first_changed_block
from src.racing import clearly_worse, weighted_kl
from src.route2 import CEMMutation, SimulatedAnnealing

# Search cost counters (FastEvo instrumentation). Only fitness evaluations made by
# the search itself are counted; periodic test-set evaluation is excluded.
#   block_token_forwards: sum over forward passes of tokens x decoder blocks actually executed
#   blocks_skipped: decoder blocks skipped thanks to the prefix cache (summed over candidates)
#   cache_build_passes: extra reference passes run only to fill the cache
SEARCH_STATS = {
    "tokens_forwarded": 0,
    "candidate_evals": 0,
    "block_token_forwards": 0,
    "blocks_skipped": 0,
    "cache_build_passes": 0,
    # racing (--race_z): offspring dropped early, final stages stopped early, documents scored / available
    "race_dropped": 0,
    "race_early_stops": 0,
    "race_docs_seen": 0,
    "race_docs_total": 0,
    # refresh period (--refresh_every): minibatch resamples, parent cache rebuilds / reuses
    "refresh_resamples": 0,
    "refresh_ref_rebuilds": 0,
    "refresh_ref_reuses": 0,
    # stage-1 halving (--halve_keep): offspring cut after the first scored tokens, cuts made
    "halving_dropped": 0,
    "halving_cuts": 0,
    # Route 2 simulated annealing (--sa_t0): final-stage outcomes
    "sa_better": 0,
    "sa_worse_accepted": 0,
    "sa_rejected": 0,
}


def get_layer_drop_config(removed_state) -> List[str]:
    num_blocks = len(removed_state["attn"])
    drop_config = ["none"] * num_blocks
    for i in range(num_blocks):
        if removed_state["attn"][i] and removed_state["mlp"][i]:
            drop_config[i] = "attn+mlp"
        elif removed_state["attn"][i]:
            drop_config[i] = "attn"
        elif removed_state["mlp"][i]:
            drop_config[i] = "mlp"
    return drop_config


def get_legal_mask(legal_to_drop_path, num_blocks):
    if legal_to_drop_path is None:
        legal_to_drop = {"attn": [True] * num_blocks, "mlp": [True] * num_blocks}
        return legal_to_drop

    with open(legal_to_drop_path, "r") as file:
        lines = file.readlines()
    lines = [line.strip() for line in lines]

    assert (
        len(lines) == num_blocks
    ), "Number of blocks in model and legal_to_drop file do not match (If two_consecutive is set, number of blocks should be half of the model)"

    legal_to_drop = {"attn": [False] * len(lines), "mlp": [False] * len(lines)}
    for i in range(len(lines)):
        if lines[i] == "attn+mlp":
            legal_to_drop["attn"][i] = True
            legal_to_drop["mlp"][i] = True
        elif lines[i] == "attn":
            legal_to_drop["attn"][i] = True
        elif lines[i] == "mlp":
            legal_to_drop["mlp"][i] = True
    return legal_to_drop


# check if only blocks are dropped that are allowed to be dropped
def is_valid_state(removed_state, legal_to_drop):
    for subblock_type in ["attn", "mlp"]:
        for i in range(len(legal_to_drop[subblock_type])):
            if not legal_to_drop[subblock_type][i] and removed_state[subblock_type][i]:
                return False
    return True


def load_states(model, layers, removed_state, drop_two_consecutive):
    removed_state = copy.deepcopy(removed_state)
    if drop_two_consecutive:  # decompress: duplicate every entry
        removed_state["attn"] = [removed_state["attn"][i // 2] for i in range(2 * len(removed_state["attn"]))]
        removed_state["mlp"] = [removed_state["mlp"][i // 2] for i in range(2 * len(removed_state["mlp"]))]

    for subblock_type in ["attn", "mlp"]:
        for j in range(len(removed_state[subblock_type])):
            if subblock_type == "attn":
                subblock = getattr(layers[j], get_attn_layer_name(model))
            else:
                subblock = getattr(layers[j], get_mlp_layer_name(model))
            if removed_state[subblock_type][j]:
                make_dummy_forward(subblock, subblock_type)
            else:
                restore_forward(subblock)


def compute_fitness(model, data, fitness_fn, invert_fitness, target_logits: Optional[torch.Tensor] = None) -> float:
    sign = 1
    if invert_fitness:
        sign = -1

    if fitness_fn == "ppl":
        return sign * compute_perplexity(model, data)
    else:
        return sign * compute_kl_div(model, data, target_logits)


def race_selection(
    model, layers, candidates, ref_idx, minibatch, targets, prefix_cache, drop_two_consecutive, z, min_docs
):
    """Racing final stage (see src/racing.py). Returns fitnesses; dropped offspring get +inf."""
    num_layers = len(layers)
    reference = candidates[ref_idx]
    offspring = [i for i in range(len(candidates)) if i != ref_idx]
    starts = {i: first_changed_block(candidates[i], reference, drop_two_consecutive) for i in offspring}
    doc_kl = {i: [] for i in range(len(candidates))}
    tokens = []
    active = set(offspring)
    prefix_cache.begin()
    for d, input_ids in enumerate(minibatch):
        if not active:
            break
        tok = input_ids.shape[1]
        tokens.append(tok - 1)  # predicted tokens: matches compute_kl_div's token weighting
        load_states(model, layers, reference, drop_two_consecutive)
        doc_kl[ref_idx].append(prefix_cache.build_one(input_ids, targets, d))
        SEARCH_STATS["tokens_forwarded"] += tok
        SEARCH_STATS["block_token_forwards"] += tok * num_layers
        for i in sorted(active):
            load_states(model, layers, candidates[i], drop_two_consecutive)
            doc_kl[i].append(prefix_cache.kl_one(starts[i], d, targets))
            SEARCH_STATS["tokens_forwarded"] += tok
            SEARCH_STATS["block_token_forwards"] += tok * (num_layers - starts[i])
        prefix_cache.release(d)
        for i in list(active):
            if clearly_worse(doc_kl[i], doc_kl[ref_idx], tokens, z, min_docs):
                active.discard(i)
                SEARCH_STATS["race_dropped"] += 1
    prefix_cache.clear()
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
    """Stage-1 successive halving: once >= min_tokens predicted tokens are scored, keep the `keep`
    offspring with the lowest running KL. Returns (active, halved)."""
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


def halving_selection(model, layers, candidates, minibatch, targets, prefix_cache, reference, drop_two_consecutive, halving):
    """Stage 1 (parent not a candidate) with successive halving, document by document.
    Returns fitnesses; offspring cut by halving get +inf."""
    num_layers = len(layers)
    starts = [first_changed_block(c, reference, drop_two_consecutive) for c in candidates]
    assert all(s is not None for s in starts), "duplicate of reference among candidates"
    doc_kl = {i: [] for i in range(len(candidates))}
    tokens = []
    active, halved = set(range(len(candidates))), False
    prefix_cache.begin()
    for d, input_ids in enumerate(minibatch):
        tok = input_ids.shape[1]
        tokens.append(tok - 1)  # predicted tokens: matches compute_kl_div's token weighting
        load_states(model, layers, reference, drop_two_consecutive)
        prefix_cache.build_one(input_ids, targets, d)  # cache only; the parent is not a candidate here
        SEARCH_STATS["block_token_forwards"] += tok * num_layers
        for i in sorted(active):
            load_states(model, layers, candidates[i], drop_two_consecutive)
            doc_kl[i].append(prefix_cache.kl_one(starts[i], d, targets))
            SEARCH_STATS["tokens_forwarded"] += tok
            SEARCH_STATS["block_token_forwards"] += tok * (num_layers - starts[i])
        prefix_cache.release(d)
        active, halved = halve(active, doc_kl, tokens, halving, halved)
    prefix_cache.clear()
    SEARCH_STATS["cache_build_passes"] += 1
    SEARCH_STATS["candidate_evals"] += len(candidates)
    SEARCH_STATS["blocks_skipped"] += sum(starts)
    fitnesses = [math.inf] * len(candidates)
    for i in active:
        fitnesses[i] = weighted_kl(doc_kl[i], tokens)
    return fitnesses


def sample_minibatch(calibration_data, target_logits, num_tokens: int, fitness_fn: str):
    """Random selection minibatch with exactly num_tokens tokens (upstream sampling, unchanged)."""
    calibration_minibatch = []
    minibatch_ids = []
    target_logits_minibatch = []
    tokens_used = 0
    while tokens_used < num_tokens:  # generate minibatch with exactly num_tokens tokens
        minibatch_id = random.randint(0, len(calibration_data) - 1)
        if minibatch_id in minibatch_ids:  # avoid duplicates
            continue
        minibatch_ids.append(minibatch_id)
        if tokens_used + calibration_data[minibatch_id].shape[1] > num_tokens:
            calibration_minibatch.append(calibration_data[minibatch_id][:, : num_tokens - tokens_used])
            if fitness_fn == "kl":
                target_logits_minibatch.append(target_logits[minibatch_id][:, : num_tokens - tokens_used])
            tokens_used = num_tokens
        else:
            calibration_minibatch.append(calibration_data[minibatch_id])
            if fitness_fn == "kl":
                target_logits_minibatch.append(target_logits[minibatch_id])
            tokens_used += calibration_data[minibatch_id].shape[1]

    if len(target_logits_minibatch) == 0:
        target_logits_minibatch = None
    return calibration_minibatch, target_logits_minibatch, tokens_used


class StageCache:
    """Refresh-period state of one selection stage (--refresh_every K > 1).

    Holds the stage's fixed minibatch (resampled every K generations) and a persistent prefix cache of
    the reference (parent) on it, with the reference's per-document KL. While both the minibatch and the
    parent are unchanged, the parent is never re-run: its fitness is looked up and offspring start from
    the cached block inputs.
    """

    def __init__(self, model):
        self.cache = PrefixCache(model)
        self.minibatch = None
        self.targets = None
        self.tokens = None
        self.ref = None  # configuration the cache was built for
        self.ref_doc_kl = None

    def refresh(self, calibration_data, target_logits, num_tokens, fitness_fn):
        self.minibatch, self.targets, _ = sample_minibatch(calibration_data, target_logits, num_tokens, fitness_fn)
        self.tokens = [x.shape[1] - 1 for x in self.minibatch]  # predicted tokens, as in compute_kl_div
        self.invalidate()

    def invalidate(self):
        self.ref = None
        self.ref_doc_kl = None
        self.cache.clear()


def fixed_token_selection(
    model, layers, candidates, num_survive, stage_cache, reference, drop_two_consecutive, race, halving=None
):
    """Selection on a stage's fixed minibatch, reusing the parent's cache and per-document KL.
    Fitness = token-weighted mean of per-document KL. With race=(z, min_docs) and the parent among the
    candidates, offspring are raced against the stored parent KL document by document."""
    sc = stage_cache
    num_layers = len(layers)
    tokens = sc.tokens
    num_tok = sum(t + 1 for t in tokens)  # forwarded tokens (weights are predicted tokens)
    ref_idx = next((i for i, c in enumerate(candidates) if c == reference), None)

    if sc.ref != reference or sc.ref_doc_kl is None:
        load_states(model, layers, reference, drop_two_consecutive)
        sc.cache.begin()
        sc.ref_doc_kl = [sc.cache.build_one(x, sc.targets, d) for d, x in enumerate(sc.minibatch)]
        sc.ref = copy.deepcopy(reference)
        SEARCH_STATS["tokens_forwarded"] += num_tok
        SEARCH_STATS["block_token_forwards"] += num_tok * num_layers
        SEARCH_STATS["refresh_ref_rebuilds"] += 1
    else:
        SEARCH_STATS["refresh_ref_reuses"] += 1

    fitnesses = [math.inf] * len(candidates)
    if ref_idx is not None:
        fitnesses[ref_idx] = weighted_kl(sc.ref_doc_kl, tokens)
        SEARCH_STATS["candidate_evals"] += 1
    offspring = [i for i in range(len(candidates)) if i != ref_idx]
    starts = {i: first_changed_block(candidates[i], reference, drop_two_consecutive) for i in offspring}
    assert all(s is not None for s in starts.values()), "duplicate of reference among candidates"
    SEARCH_STATS["candidate_evals"] += len(offspring)
    SEARCH_STATS["blocks_skipped"] += sum(starts.values())

    racing = race is not None and ref_idx is not None
    halving = halving if ref_idx is None else None  # halving is for stage 1 (parent not a candidate)
    doc_kl = {i: [] for i in offspring}
    active, halved = set(offspring), False
    for d in range(len(sc.minibatch)):
        if not active:
            break
        for i in sorted(active):
            load_states(model, layers, candidates[i], drop_two_consecutive)
            doc_kl[i].append(sc.cache.kl_one(starts[i], d, sc.targets))
            SEARCH_STATS["tokens_forwarded"] += tokens[d] + 1
            SEARCH_STATS["block_token_forwards"] += (tokens[d] + 1) * (num_layers - starts[i])
        if racing:
            z, min_docs = race
            for i in list(active):
                if clearly_worse(doc_kl[i], sc.ref_doc_kl[: d + 1], tokens[: d + 1], z, min_docs):
                    active.discard(i)
                    SEARCH_STATS["race_dropped"] += 1
        active, halved = halve(active, doc_kl, tokens[: d + 1], halving, halved)
    if racing:
        seen = max((len(v) for v in doc_kl.values()), default=0)
        SEARCH_STATS["race_docs_seen"] += seen
        SEARCH_STATS["race_docs_total"] += len(sc.minibatch)
        if not active and seen < len(sc.minibatch):
            SEARCH_STATS["race_early_stops"] += 1
    for i in active:  # survivors of the race / halving (or all offspring) have scored every document
        fitnesses[i] = weighted_kl(doc_kl[i], tokens)
    best_ids = np.argsort(fitnesses)[:num_survive]
    return [candidates[i] for i in best_ids], [fitnesses[i] for i in best_ids]


def selection(
    model,
    layers,
    candidates,
    num_survive: int,
    calibration_data,
    num_tokens: int,
    drop_two_consecutive: bool,
    invert_fitness: bool,
    fitness_fn: str = "ppl",
    target_logits: Optional[List[torch.Tensor]] = None,
    prefix_cache: Optional[PrefixCache] = None,
    reference=None,
    detail_log=None,
    race=None,
    stage_cache: Optional[StageCache] = None,
    halving=None,
):
    if stage_cache is not None and reference is not None:
        assert fitness_fn == "kl" and not invert_fitness, "refresh period: KL fitness, minimization"
        return fixed_token_selection(
            model, layers, candidates, num_survive, stage_cache, reference, drop_two_consecutive, race, halving
        )
    calibration_minibatch, target_logits_minibatch, tokens_used = sample_minibatch(
        calibration_data, target_logits, num_tokens, fitness_fn
    )
    num_layers = len(layers)
    if race is not None and prefix_cache is not None and reference is not None and reference in candidates:
        assert fitness_fn == "kl" and not invert_fitness, "racing: KL, minimization"
        assert num_survive in (1, len(candidates)), "racing: 1 survivor (or all, ranked, for annealing)"
        fitnesses = race_selection(
            model, layers, candidates, candidates.index(reference), calibration_minibatch,
            target_logits_minibatch, prefix_cache, drop_two_consecutive, *race,
        )
        best_ids = np.argsort(fitnesses)[:num_survive]
        return [candidates[i] for i in best_ids], [fitnesses[i] for i in best_ids]
    if halving is not None and prefix_cache is not None and reference is not None and reference not in candidates:
        assert fitness_fn == "kl" and not invert_fitness, "halving: KL, minimization"
        assert halving[0] >= num_survive, "--halve_keep must be >= the stage's survivors"
        fitnesses = halving_selection(
            model, layers, candidates, calibration_minibatch, target_logits_minibatch, prefix_cache, reference,
            drop_two_consecutive, halving,
        )
        best_ids = np.argsort(fitnesses)[:num_survive]
        return [candidates[i] for i in best_ids], [fitnesses[i] for i in best_ids]
    if prefix_cache is not None and reference is not None:
        # Exact prefix caching: run the reference (current parent) once, start offspring at their first changed block.
        assert fitness_fn == "kl", "prefix cache implemented for KL fitness"
        sign = -1 if invert_fitness else 1
        fitnesses = [None] * len(candidates)
        ref_idx = next((i for i, c in enumerate(candidates) if c == reference), None)
        load_states(model, layers, reference, drop_two_consecutive)
        details = [None] * len(candidates)  # per-candidate chunk KLs (only if detail_log)
        prefix_cache.record_chunks = detail_log is not None
        if ref_idx is not None:  # reference is a candidate (final stage): its full pass builds the cache
            fitnesses[ref_idx] = sign * prefix_cache.build(calibration_minibatch, target_logits_minibatch)
            details[ref_idx] = {"start": None, "chunks": prefix_cache.last_chunks}
            SEARCH_STATS["tokens_forwarded"] += tokens_used
            SEARCH_STATS["candidate_evals"] += 1
        else:  # extra pass only to build the cache (overhead)
            prefix_cache.build(calibration_minibatch)
            SEARCH_STATS["cache_build_passes"] += 1
        SEARCH_STATS["block_token_forwards"] += tokens_used * num_layers
        for i, candidate in enumerate(candidates):
            if i == ref_idx:
                continue
            start = first_changed_block(candidate, reference, drop_two_consecutive)
            assert start is not None, "duplicate of reference among candidates"
            load_states(model, layers, candidate, drop_two_consecutive)
            fitnesses[i] = sign * prefix_cache.kl_from(start, target_logits_minibatch)
            details[i] = {"start": start, "chunks": prefix_cache.last_chunks}
            SEARCH_STATS["tokens_forwarded"] += tokens_used
            SEARCH_STATS["candidate_evals"] += 1
            SEARCH_STATS["block_token_forwards"] += tokens_used * (num_layers - start)
            SEARCH_STATS["blocks_skipped"] += start
        prefix_cache.clear()
    else:
        fitnesses = []
        for candidate in candidates:
            load_states(model, layers, candidate, drop_two_consecutive)
            fitness = compute_fitness(model, calibration_minibatch, fitness_fn, invert_fitness, target_logits_minibatch)
            fitnesses.append(fitness)
            SEARCH_STATS["tokens_forwarded"] += tokens_used
            SEARCH_STATS["candidate_evals"] += 1
            SEARCH_STATS["block_token_forwards"] += tokens_used * num_layers
    # Keep only best
    best_ids = np.argsort(fitnesses)[:num_survive]
    if detail_log is not None and prefix_cache is not None and reference is not None:
        detail_log(
            {
                "num_tokens": num_tokens,
                "ref_idx": ref_idx,
                "fitness": [float(f) for f in fitnesses],
                "survivors": [int(i) for i in best_ids],
                "candidates": details,
                # dropped units per candidate as 0/1 strings over blocks (1 = dropped), for offline surrogate studies
                "configs": [
                    {"attn": "".join("1" if x else "0" for x in c["attn"]), "mlp": "".join("1" if x else "0" for x in c["mlp"])}
                    for c in candidates
                ],
            }
        )
    return [candidates[i] for i in best_ids], [fitnesses[i] for i in best_ids]


def parse_args():
    parser = argparse.ArgumentParser()
    # Model params
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="The name or path to the model being pruned",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="The name or path to the tokenizer. By default use model tokenizer.",
    )
    # Data params
    parser.add_argument(
        "--calibration_data",
        type=str,
        required=True,
        help="The name or dataset or path used for calibration.",
    )
    parser.add_argument("--calibration_tokens", type=int, required=True, help="Number of tokens for calibration.")
    parser.add_argument(
        "--calibration_sequence_length", type=int, required=True, help="Length of calibration sequences."
    )
    parser.add_argument(
        "--eval_datasets",
        nargs="+",
        type=str,
        default=["fineweb_edu", "wikitext2", "c4"],
        help="Datasets used for evaluation",
    )
    parser.add_argument("--no_eval", action="store_true", help="Whether to skip evaluation")
    parser.add_argument("--eval_every", default=1, type=int, help="Eval every # generations.")
    parser.add_argument("--eval_tokens", default=524288, type=int, help="Number of tokens for evaluation.")
    parser.add_argument("--eval_sequence_length", default=None, type=int, help="Length of evaluation sequences.")
    # Sparsification params
    parser.add_argument("--sparsity", type=float, required=True, help="Fraction of layers to drop.")
    # Logging params
    parser.add_argument("--log_wandb", default=False, action="store_true", help="Whether to log to W&B")
    # Evolutionary Search params
    parser.add_argument("--fitness_fn", choices=["ppl", "kl"], default="kl", help="Fitness function.")
    parser.add_argument("--generations", required=True, type=int, help="Number of generations in evolutionary search")
    parser.add_argument("--offspring", type=int, required=True, help="Number of offspring generated in each generation")
    parser.add_argument("--population_size", type=int, default=1, help="Population size in evolutionary search")
    parser.add_argument(
        "--initially_generated",
        type=int,
        required=True,
        help="Number of search points generated in the beginning; fittest are selected for the initial population",
    )
    parser.add_argument(
        "--initial_tokens",
        type=int,
        required=True,
        help="Number of calibration tokens used for the initial generation",
    )
    parser.add_argument(
        "--survivors_per_selection",
        type=int,
        nargs="+",
        required=True,
        help="Number of survivors after each stage of selection",
    )
    parser.add_argument(
        "--tokens_per_selection",
        type=int,
        nargs="+",
        required=True,
        help="Number of calibration tokens at each stage of selection",
    )
    # Evolutionary Search ablation params
    parser.add_argument(
        "--invert_fitness", action="store_true", help="Whether to invert the fitness function (search for worst)"
    )
    parser.add_argument("--max_mutations", type=int, default=3, help="Maximum number of mutations in offspring")
    parser.add_argument(
        "--legal_to_drop_path",
        type=str,
        default=None,
        help="Path to legal_to_drop file. A block can only be dropped if it is dropped in legal_to_drop configuration.",
    )
    parser.add_argument("--drop_entire_block", action="store_true", help="Whether to drop entire block (attn+mlp).")
    parser.add_argument(
        "--drop_two_consecutive",
        action="store_true",
        help="Only drop pairs of consecutive blocks (first and second, third and fourth,...). Can only be set when entire blocks are dropped.",
    )
    # Misc params
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "float32", "bfloat16"],
        help="dtype to load the model.",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default=None,
        choices=["eager", "sdpa", "flash_attention_2"],
        help="Attention implementation: eager, sdpa, or flash_attention_2",
    )
    parser.add_argument("--use_fast_tokenizer", action="store_true", help="Whether to use fast tokenizer.")
    parser.add_argument("--seed", default=0, type=int, help="Random seed.")
    # Save params
    parser.add_argument("--save_dir", type=str, help="Where to save sparse model.")
    parser.add_argument("--drop_config_dir", type=str, help="Where to save layer drop config.")
    parser.add_argument(
        "--prefix_cache",
        action="store_true",
        help="FastEvo: exact prefix caching of the parent's block inputs during selection.",
    )
    parser.add_argument(
        "--fast_eval",
        action="store_true",
        help="FastEvo: pinned target logits and no CPU-side copy when moving them to GPU (exact).",
    )
    parser.add_argument(
        "--race_z",
        type=float,
        default=None,
        help="FastEvo racing (inexact): in the final selection stage, drop an offspring once its paired KL gap "
        "to the parent exceeds race_z standard errors. Requires --prefix_cache.",
    )
    parser.add_argument(
        "--refresh_every",
        type=int,
        default=1,
        help="FastEvo refresh period K (inexact if > 1): each selection stage keeps its minibatch for K generations "
        "and reuses the parent's cached activations and fitness while the parent is unchanged. 1 = upstream.",
    )
    parser.add_argument("--race_min_docs", type=int, default=4, help="Documents scored before racing may drop.")
    parser.add_argument(
        "--halve_keep",
        type=int,
        default=None,
        help="FastEvo stage-1 halving (inexact): in stages without the parent, score every offspring on the first "
        "documents (>= --halve_min_tokens predicted tokens), then only the halve_keep best on the rest. "
        "Requires --prefix_cache.",
    )
    parser.add_argument("--halve_min_tokens", type=int, default=256, help="Predicted tokens scored before halving.")
    # Route 2 (src/route2.py)
    parser.add_argument(
        "--sa_t0",
        type=float,
        default=None,
        help="FastEvo Route 2 simulated annealing: initial temperature (KL units). Off if unset.",
    )
    parser.add_argument("--sa_t1", type=float, default=2e-4, help="Annealing: final temperature (geometric cooling).")
    parser.add_argument("--sa_archive", type=int, default=4, help="Annealing: accepted parents re-scored at the end.")
    parser.add_argument(
        "--sa_final_tokens", type=int, default=65536, help="Annealing: tokens for the final re-scoring of finalists."
    )
    parser.add_argument(
        "--cem_alpha",
        type=float,
        default=None,
        help="FastEvo Route 2 CEM mutation: learning rate of the per-unit drop probabilities. Off if unset.",
    )
    parser.add_argument("--cem_eps", type=float, default=0.05, help="CEM mutation: weight floor (exploration).")
    parser.add_argument(
        "--log_selection_details",
        type=str,
        default=None,
        help="JSONL file with per-candidate, per-chunk KL of every selection stage (needs --prefix_cache).",
    )
    parser.add_argument(
        "--log_jsonl",
        type=str,
        default=None,
        help="Write one JSON record per generation (search time, tokens forwarded, fitness, eval ppl, parent).",
    )

    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    # Sanity checks
    assert len(args.survivors_per_selection) == len(
        args.tokens_per_selection
    ), "Lists for selection survivors and tokens must have same length"
    assert args.survivors_per_selection[-1] == args.population_size, "Last stage should have population_size survivor"
    if args.drop_two_consecutive:
        assert args.drop_entire_block, "Can't drop two consecutive without dropping entire block"
        assert args.legal_to_drop_path == None, "Not implemented"
    # Get device and dtype
    assert torch.cuda.is_available()
    print(args.generations)
    device = f"cuda"
    dtype = getattr(torch, args.dtype)
    # Fix seed
    fix_seed(args.seed)
    # Init W&B logger
    if args.log_wandb:
        assert has_wandb, "`wandb` not installed, try pip install `wandb`"
        wandb.init(config=args)
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        device_map="auto",
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
        attn_implementation=args.attn_implementation,
        trust_remote_code=True,
    )
    print(model.config.model_type)
    print(model)
    model.config.use_cache = False  # do not use cache
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name or args.model_name_or_path, use_fast=args.use_fast_tokenizer
    )
    # Load calibration data
    args.calibration_sequence_length = args.calibration_sequence_length or model.config.max_position_embeddings
    calibration_data = get_data(
        args.calibration_data,
        args.calibration_tokens,
        args.calibration_sequence_length,
        tokenizer,
        train=True,
    )
    # Load evaluation data
    args.sequence_length = args.eval_sequence_length or model.config.max_position_embeddings
    eval_datasets = []
    for eval_dataset_name in args.eval_datasets:
        eval_datasets.append(
            get_data(
                eval_dataset_name,
                args.eval_tokens,  # ignored for WikiText2 and C4
                args.eval_sequence_length,
                tokenizer,
                train=False,
            )
        )

    log_file = None
    if args.log_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_jsonl)), exist_ok=True)
        log_file = open(args.log_jsonl, "w")

    def write_record(record):
        if log_file is not None:
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()

    t_setup = time.perf_counter()
    target_logits = []
    if args.fitness_fn == "kl":
        # Compute target logits (calibration)
        for i in trange(0, len(calibration_data), desc="Computing target logits (calib)", leave=False):
            with torch.no_grad():
                target_logits.append(model(calibration_data[i].to(device)).logits.cpu())

    layers = get_layers(model)
    blocks_to_remove = int(args.sparsity * len(layers))
    print(f"Removing {blocks_to_remove} blocks")
    total_blocks = len(layers)

    if args.drop_two_consecutive:
        assert total_blocks % 2 == 0 and blocks_to_remove % 2 == 0, "Number of total and removed blocks must be even"
        total_blocks = total_blocks // 2  # view two consecutive blocks as one block
        blocks_to_remove = blocks_to_remove // 2

    for layer in layers:
        dummy_initialize(getattr(layer, get_attn_layer_name(model)))
        dummy_initialize(getattr(layer, get_mlp_layer_name(model)))

    legal_mask = get_legal_mask(
        args.legal_to_drop_path, total_blocks
    )  # mask of blocks that can be dropped (all blocks by default)

    if args.fast_eval:
        FAST_TRANSFER["enabled"] = True
        target_logits = [t.pin_memory() for t in target_logits]

    torch.cuda.synchronize()
    setup_time = time.perf_counter() - t_setup  # one-time cost: target logits (+ pinning)
    write_record({"event": "setup", "target_logits_time_s": setup_time, "args": vars(args)})

    prefix_cache = PrefixCache(model) if args.prefix_cache else None
    stage_caches = None
    if args.refresh_every > 1:
        assert args.prefix_cache, "--refresh_every requires --prefix_cache"
        assert not args.log_selection_details, "--log_selection_details is for exact runs"
        stage_caches = [StageCache(model) for _ in args.survivors_per_selection]
    race = None
    if args.race_z is not None:
        assert args.prefix_cache, "--race_z requires --prefix_cache"
        assert not args.log_selection_details, "--log_selection_details is for exact runs"
        race = (args.race_z, args.race_min_docs)
    if args.population_size > 1:
        assert args.race_z is None, "racing compares offspring to a single parent; use --population_size 1"
    sa = None
    if args.sa_t0 is not None:
        assert args.population_size == 1, "annealing replaces a single parent"
        sa = SimulatedAnnealing(args.sa_t0, args.sa_t1, args.generations, args.seed, args.sa_archive)
    cem = None
    if args.cem_alpha is not None:
        assert not args.drop_two_consecutive, "CEM mutation: per-block units only"
    halving = None
    if args.halve_keep is not None:
        assert args.prefix_cache, "--halve_keep requires --prefix_cache"
        assert not args.log_selection_details, "--log_selection_details is for exact runs"
        halving = (args.halve_keep, args.halve_min_tokens)
    detail_file = None
    if args.log_selection_details:
        assert args.prefix_cache, "--log_selection_details requires --prefix_cache"
        detail_file = open(args.log_selection_details, "w")

    def memory_stats():
        stats = {"peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
        if prefix_cache is not None:
            stats["peak_cache_gb"] = prefix_cache.peak_cache_bytes / 1e9
        if stage_caches is not None:  # persistent per-stage caches coexist, so their peaks add up
            stats["peak_cache_gb"] = sum(sc.cache.peak_cache_bytes for sc in stage_caches) / 1e9
        return stats

    # search_time excludes periodic test-set evaluation (eval_time is tracked separately)
    stage_times = []  # one entry per selection stage run (used to name stages)
    STAGE_STATS = {}  # per-stage cumulative time / skipped blocks / block-token forwards

    if args.cem_alpha is not None:
        cem = CEMMutation(total_blocks, blocks_to_remove / total_blocks, args.cem_alpha, args.cem_eps, args.seed)

    torch.cuda.reset_peak_memory_stats()
    t_search_start = time.perf_counter()
    eval_time = 0.0

    initial_population_candidates = (
        []
    )  # store initially generated search points (only take fittest for first population)

    while len(initial_population_candidates) < args.initially_generated:
        removed_state = {"attn": [False] * total_blocks, "mlp": [False] * total_blocks}

        attn_legal_ind = [i for i in range(total_blocks) if legal_mask["attn"][i]]
        attn_remove_ind = random.sample(attn_legal_ind, blocks_to_remove)
        for ind in attn_remove_ind:
            removed_state["attn"][ind] = True

        mlp_legal_ind = [i for i in range(total_blocks) if legal_mask["mlp"][i]]
        mlp_remove_ind = random.sample(mlp_legal_ind, blocks_to_remove)
        for ind in mlp_remove_ind:
            removed_state["mlp"][ind] = True

        if args.drop_entire_block:
            removed_state["mlp"] = copy.deepcopy(removed_state["attn"])

        if removed_state in initial_population_candidates:  # avoid duplicates
            continue
        if not is_valid_state(removed_state, legal_mask):
            continue

        initial_population_candidates.append(removed_state)

    population, train_fitnesses = selection(
        model=model,
        layers=layers,
        candidates=initial_population_candidates,
        num_survive=args.population_size,
        calibration_data=calibration_data,
        invert_fitness=args.invert_fitness,
        drop_two_consecutive=args.drop_two_consecutive,
        num_tokens=args.initial_tokens,
        fitness_fn=args.fitness_fn,
        target_logits=target_logits,
    )

    log_dict = {}

    for gen_id in range(args.generations):
        print(f"Generation {gen_id + 1}/{args.generations}")
        print(f"Train fitness {train_fitnesses[0]:.2e}")

        for parent in population:
            print(f"Parent: attn: {[int(ele) for ele in parent['attn']]} mlp: {[int(ele) for ele in parent['mlp']]}")

        load_states(model, layers, population[0], args.drop_two_consecutive)
        log_dict = {"train_fitness": train_fitnesses[0]}
        search_time = time.perf_counter() - t_search_start - eval_time
        # Evaluate current search point
        if gen_id % args.eval_every == 0 and not args.no_eval:
            t_eval = time.perf_counter()
            for eval_dataset_name, eval_dataset in zip(args.eval_datasets, eval_datasets):
                ppl_eval = compute_perplexity(model, eval_dataset)
                print(f"{eval_dataset_name}: {ppl_eval:.2f}")
                log_dict[f"ppl_eval/{eval_dataset_name}"] = ppl_eval

            full_train_ppl = compute_perplexity(model, calibration_data)
            print(f"full train ppl: {full_train_ppl:.2e}")
            log_dict["full_train_ppl"] = full_train_ppl
            eval_time += time.perf_counter() - t_eval

        # Record state at the start of generation gen_id (= result after gen_id generations)
        write_record(
            {
                "event": "generation",
                "gen": gen_id,
                "search_time_s": search_time,
                "eval_time_s": eval_time,
                **SEARCH_STATS,
                **STAGE_STATS,
                **memory_stats(),
                **log_dict,
                **({"sa_temperature": sa.temperature(gen_id)} if sa is not None else {}),
                **({"cem_entropy": cem.entropy()} if cem is not None else {}),
                "parent": get_layer_drop_config(population[0]),
            }
        )

        if args.log_wandb:
            wandb.log(log_dict)

        offspring_list = []

        # Generate offspring by Mutation
        while len(offspring_list) < args.offspring:
            offspring = copy.deepcopy(random.choice(population))

            # Mutation
            num_flips = min(
                random.randint(1, args.max_mutations), random.randint(1, args.max_mutations)
            )  # bias towards lower values
            for _ in range(num_flips):
                remove_type = random.randint(0, 1)  # 0 remove attention, 1 remove mlp
                if remove_type == 0:
                    subblock_type = "attn"
                else:
                    subblock_type = "mlp"

                if cem is not None:  # learned (CEM) choice of which units to swap
                    remove_ind = cem.pick_drop(offspring, subblock_type)
                    add_ind = cem.pick_restore(offspring, subblock_type)
                else:
                    remove_ind = random.randint(0, total_blocks - 1)
                    while offspring[subblock_type][remove_ind]:
                        remove_ind = random.randint(0, total_blocks - 1)

                    add_ind = random.randint(0, total_blocks - 1)
                    while not offspring[subblock_type][add_ind]:
                        add_ind = random.randint(0, total_blocks - 1)

                offspring[subblock_type][remove_ind] = True
                offspring[subblock_type][add_ind] = False

            if args.drop_entire_block:
                offspring["mlp"] = copy.deepcopy(offspring["attn"])

            if offspring in offspring_list or offspring in population:  # avoid duplicates
                continue

            if not is_valid_state(offspring, legal_mask):
                continue

            offspring_list.append(offspring)

        # Selection in multiple steps
        reference = population[0]  # current parent: the configuration whose block inputs get cached
        num_stages = len(args.survivors_per_selection)
        for stage_pos, (num_survive, num_tokens) in enumerate(zip(args.survivors_per_selection, args.tokens_per_selection)):
            is_final = stage_pos == num_stages - 1
            if num_survive == args.survivors_per_selection[-1]:
                for i in range(
                    len(population)
                ):  # Elitist EA: Add search points in current generation to final selection step
                    if population[i] not in offspring_list:
                        offspring_list.append(population[i])

            stage_idx = len(stage_times) % len(args.survivors_per_selection)
            stage = f"stage{stage_idx + 1}"
            skipped_before, block_tok_before = SEARCH_STATS["blocks_skipped"], SEARCH_STATS["block_token_forwards"]
            t_stage = time.perf_counter()
            stage_cache = None
            if stage_caches is not None:
                stage_cache = stage_caches[stage_idx]
                if gen_id % args.refresh_every == 0:  # resample this stage's fixed minibatch
                    stage_cache.refresh(calibration_data, target_logits, num_tokens, args.fitness_fn)
                    SEARCH_STATS["refresh_resamples"] += 1
            offspring_list, train_fitnesses = selection(
                model=model,
                layers=layers,
                candidates=offspring_list,
                num_survive=len(offspring_list) if (sa is not None and is_final) else num_survive,
                calibration_data=calibration_data,
                drop_two_consecutive=args.drop_two_consecutive,
                invert_fitness=args.invert_fitness,
                num_tokens=num_tokens,
                fitness_fn=args.fitness_fn,
                target_logits=target_logits,
                prefix_cache=prefix_cache,
                reference=reference,
                race=race,
                stage_cache=stage_cache,
                halving=halving,
                detail_log=(
                    (lambda rec, g=gen_id, st=stage: detail_file.write(json.dumps({"gen": g, "stage": st, **rec}) + "\n"))
                    if detail_file is not None
                    else None
                ),
            )
            stage_times.append(stage)
            STAGE_STATS[f"{stage}_time_s"] = STAGE_STATS.get(f"{stage}_time_s", 0.0) + time.perf_counter() - t_stage
            STAGE_STATS[f"{stage}_blocks_skipped"] = (
                STAGE_STATS.get(f"{stage}_blocks_skipped", 0) + SEARCH_STATS["blocks_skipped"] - skipped_before
            )
            STAGE_STATS[f"{stage}_block_token_forwards"] = (
                STAGE_STATS.get(f"{stage}_block_token_forwards", 0)
                + SEARCH_STATS["block_token_forwards"]
                - block_tok_before
            )
            if cem is not None and stage_pos == 0:
                cem.update(offspring_list)  # stage-1 survivors are the elites

        if sa is not None:
            # offspring_list holds every final-stage candidate ranked by fitness; decide parent vs. best offspring
            parent_pos = next(i for i, c in enumerate(offspring_list) if c == reference)
            child_pos = next((i for i, c in enumerate(offspring_list) if c != reference), None)
            parent_fit = train_fitnesses[parent_pos]
            outcome = "reject" if child_pos is None else sa.accept(parent_fit, train_fitnesses[child_pos], gen_id)
            SEARCH_STATS[{"better": "sa_better", "worse": "sa_worse_accepted", "reject": "sa_rejected"}[outcome]] += 1
            keep = parent_pos if outcome == "reject" else child_pos
            offspring_list, train_fitnesses = [offspring_list[keep]], [train_fitnesses[keep]]
            sa.remember(offspring_list[0], train_fitnesses[0], gen_id)

        population = offspring_list

        layer_drop_config = get_layer_drop_config(population[0])
        if args.drop_config_dir:
            os.makedirs(args.drop_config_dir, exist_ok=True)
            with open(os.path.join(args.drop_config_dir, "layer_drop_config.txt"), "w") as f:
                for line in layer_drop_config:
                    f.write(line + "\n")

    if sa is not None:
        finalists = sa.finalists(population[0])
        if len(finalists) > 1:
            population, train_fitnesses = selection(
                model=model,
                layers=layers,
                candidates=finalists,
                num_survive=1,
                calibration_data=calibration_data,
                drop_two_consecutive=args.drop_two_consecutive,
                invert_fitness=args.invert_fitness,
                num_tokens=args.sa_final_tokens,
                fitness_fn=args.fitness_fn,
                target_logits=target_logits,
            )
            SEARCH_STATS["sa_final_from_archive"] = int(population[0] != finalists[0])
        layer_drop_config = get_layer_drop_config(population[0])
        if args.drop_config_dir:
            with open(os.path.join(args.drop_config_dir, "layer_drop_config.txt"), "w") as f:
                for line in layer_drop_config:
                    f.write(line + "\n")

    final_search_time = time.perf_counter() - t_search_start - eval_time
    # FastEvo fix: evaluate/save the selected configuration. Upstream relied on the parent being the last
    # candidate loaded during selection, which is not true with the prefix cache (and is stale upstream
    # whenever the parent changes in the final generation).
    load_states(model, layers, population[0], args.drop_two_consecutive)

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        # Save model
        torch.save(model, os.path.join(args.save_dir, "final_model.pth"))
        # Save layer drop config
        with open(os.path.join(args.save_dir, "layer_drop_config.txt"), "w") as f:
            for line in layer_drop_config:
                f.write(line + "\n")

    print("Final configuration:")
    for line in layer_drop_config:
        print(line)

    # Final evaluation
    for eval_dataset_name, eval_dataset in zip(args.eval_datasets, eval_datasets):
        ppl_eval = compute_perplexity(model, eval_dataset)
        print(f"{eval_dataset_name}: {ppl_eval:.2f}")
        log_dict[f"ppl_eval/{eval_dataset_name}"] = ppl_eval

    full_train_ppl = compute_perplexity(model, calibration_data)
    print(f"full train ppl: {full_train_ppl:.2e}")
    log_dict["full_train_ppl"] = full_train_ppl
    if args.log_wandb:
        wandb.log(log_dict)
    write_record(
        {
            "event": "final",
            "gen": args.generations,
            "search_time_s": final_search_time,
            **SEARCH_STATS,
            **memory_stats(),
            **log_dict,
            "parent": layer_drop_config,
        }
    )
    if log_file is not None:
        log_file.close()
    if detail_file is not None:
        detail_file.close()


if __name__ == "__main__":
    main()
