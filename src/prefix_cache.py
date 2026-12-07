"""Exact prefix caching for EvoPress fitness evaluation (FastEvo, Route 1).

An offspring differs from its parent only at a few units, so every decoder block before the first
changed one sees exactly the parent's activations. We run the parent once on a selection minibatch,
store the input of every decoder block, and start each offspring's forward pass at its first changed
block. The ops executed are the same as in a full forward, so fitness values are bitwise identical
and the search follows the same trajectory.

Supports the depth-pruning search (evo_drop_search.py, units are attention / MLP sub-blocks whose forward
is swapped for a dummy) and, through src/fast_search.py, the quantization and unstructured-sparsity
searches (units are linear layers whose weights are swapped). Blocks are the caching granularity.
"""

from typing import Dict, List, Optional

import torch

from src.metrics import kl_accumulate, maybe_empty_cache, targets_to_device
from src.model_utils import get_layers


class _StopForward(Exception):
    pass


def first_changed_block(candidate: Dict[str, List[bool]], reference: Dict[str, List[bool]], drop_two_consecutive: bool):
    """Index of the first decoder block whose state differs from the reference (None if identical)."""
    for i, (a_c, m_c, a_r, m_r) in enumerate(
        zip(candidate["attn"], candidate["mlp"], reference["attn"], reference["mlp"])
    ):
        if a_c != a_r or m_c != m_r:
            return 2 * i if drop_two_consecutive else i
    return None


class PrefixCache:
    def __init__(self, model):
        self.model = model
        self.layers = get_layers(model)
        self.num_layers = len(self.layers)
        self.device = next(model.parameters()).device
        self.entries = None  # per sequence: (list of block inputs, layer kwargs)
        self.peak_cache_bytes = 0
        self.record_chunks = False  # if True, per-sequence lists of (chunk KL, tokens) go to last_chunks
        self.last_chunks = None
        # Where block inputs are stored. None = the model's device. "cpu" keeps GPU memory flat for stages whose
        # cache would not fit (quantization / sparsity final stages); values are unchanged, only copied.
        self.store_device = None

    def clear(self):
        self.entries = None

    @torch.no_grad()
    def _layer0_inputs(self, input_ids: torch.Tensor):
        """Embeddings and the exact kwargs the model passes to its decoder blocks."""
        captured = {}

        def hook(module, args, kwargs):
            captured["hidden_states"] = args[0] if args else kwargs["hidden_states"]
            captured["kwargs"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
            raise _StopForward()

        handle = self.layers[0].register_forward_pre_hook(hook, with_kwargs=True)
        try:
            self.model(input_ids)
        except _StopForward:
            pass
        finally:
            handle.remove()
        return captured["hidden_states"], captured["kwargs"]

    @torch.no_grad()
    def _run(self, hidden_states, layer_kwargs, start: int, store: Optional[list] = None):
        for k in range(start, self.num_layers):
            if store is not None:
                store[k] = hidden_states if self.store_device is None else hidden_states.to(self.store_device)
            hidden_states = self.layers[k](hidden_states, **layer_kwargs)[0]
        # Same tail as MistralForCausalLM / LlamaForCausalLM.forward
        hidden_states = self.model.model.norm(hidden_states)
        return self.model.lm_head(hidden_states).float()

    def _fetch(self, t: torch.Tensor) -> torch.Tensor:
        return t if t.device == self.device else t.to(self.device, non_blocking=True)

    @torch.no_grad()
    def build(self, minibatch: List[torch.Tensor], target_logits: Optional[List[torch.Tensor]] = None):
        """Run the currently loaded (reference) configuration on the minibatch and cache block inputs.
        If target_logits is given, also returns its KL fitness (computed exactly like compute_kl_div)."""
        self.entries = []
        state = (0, 0)
        self.last_chunks = [] if self.record_chunks and target_logits is not None else None
        for i, input_ids in enumerate(minibatch):
            maybe_empty_cache()
            hidden_states, layer_kwargs = self._layer0_inputs(input_ids.to(self.device))
            store = [None] * self.num_layers
            lm_logits = self._run(hidden_states, layer_kwargs, 0, store)
            self.entries.append((store, layer_kwargs))
            if target_logits is not None:
                chunk_log = None
                if self.last_chunks is not None:
                    chunk_log = []
                    self.last_chunks.append(chunk_log)
                state = kl_accumulate(
                    lm_logits, targets_to_device(target_logits, i, i + 1, self.device), state, chunk_log
                )
            del lm_logits
        cache_bytes = sum(t.numel() * t.element_size() for store, _ in self.entries for t in store)
        self.peak_cache_bytes = max(self.peak_cache_bytes, cache_bytes)
        return state[0].item() if target_logits is not None else None

    @torch.no_grad()
    def kl_from(self, start: int, target_logits: List[torch.Tensor]) -> float:
        """KL fitness of the currently loaded configuration, starting the forward at block `start`.
        The caller guarantees blocks < start are identical to the configuration used in build()."""
        assert self.entries is not None, "build() must be called first"
        state = (0, 0)
        self.last_chunks = [] if self.record_chunks else None
        for i, (store, layer_kwargs) in enumerate(self.entries):
            maybe_empty_cache()
            lm_logits = self._run(self._fetch(store[start]), layer_kwargs, start)
            chunk_log = None
            if self.last_chunks is not None:
                chunk_log = []
                self.last_chunks.append(chunk_log)
            state = kl_accumulate(
                lm_logits, targets_to_device(target_logits, i, i + 1, self.device), state, chunk_log
            )
            del lm_logits
        return state[0].item()

    # --- Document-at-a-time API (used by racing selection) -------------------------------------------
    def begin(self):
        self.entries = []

    def _track_peak(self):
        cache_bytes = sum(t.numel() * t.element_size() for e in self.entries if e is not None for t in e[0])
        self.peak_cache_bytes = max(self.peak_cache_bytes, cache_bytes)

    @torch.no_grad()
    def build_one(self, input_ids: torch.Tensor, target_logits: List[torch.Tensor], i: int, target=None) -> float:
        """Run the loaded reference config on document i, cache its block inputs, return its mean KL.
        `target`: document i's target logits already on the GPU (fetched once and shared by all candidates)."""
        maybe_empty_cache()
        hidden_states, layer_kwargs = self._layer0_inputs(input_ids.to(self.device))
        store = [None] * self.num_layers
        lm_logits = self._run(hidden_states, layer_kwargs, 0, store)
        assert len(self.entries) == i
        self.entries.append((store, layer_kwargs))
        self._track_peak()
        # float(): a 1-token document has nothing to predict and kl_accumulate leaves the int 0 untouched
        if target is None:
            target = targets_to_device(target_logits, i, i + 1, self.device)
        return float(kl_accumulate(lm_logits, target, (0, 0))[0])

    @torch.no_grad()
    def kl_one(self, start: int, i: int, target_logits: List[torch.Tensor], target=None) -> float:
        """Mean KL of the loaded config on document i, starting the forward at block `start`."""
        maybe_empty_cache()
        store, layer_kwargs = self.entries[i]
        lm_logits = self._run(self._fetch(store[start]), layer_kwargs, start)
        # float(): a 1-token document has nothing to predict and kl_accumulate leaves the int 0 untouched
        if target is None:
            target = targets_to_device(target_logits, i, i + 1, self.device)
        return float(kl_accumulate(lm_logits, target, (0, 0))[0])

    def release(self, i: int):
        """Free document i's cached activations once every candidate is done with it."""
        self.entries[i] = None

    def num_tokens(self) -> int:
        return sum(store[0].shape[1] for store, _ in self.entries)
