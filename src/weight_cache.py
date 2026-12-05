"""In-memory cache of the compressed-weight database (FastEvo, Route 1, exact).

The quantization and unstructured-sparsity searches keep one file per (layer, level) on disk and
`load_layers` reads every changed layer with torch.load whenever the loaded candidate changes. The
search revisits the same (layer, level) files constantly, so we keep them in CPU memory (LRU, bounded
by bytes) and copy them into the existing GPU parameter in place. Values are identical to torch.load
followed by .to(dtype): only where the bytes come from changes.
"""

from collections import OrderedDict

import torch


class WeightCache:
    def __init__(self, max_gb: float, pin: bool = True):
        self.max_bytes = int(max_gb * 1e9)
        self.pin = pin
        self.entries = OrderedDict()  # path -> CPU tensor
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, path: str) -> torch.Tensor:
        t = self.entries.get(path)
        if t is not None:
            self.entries.move_to_end(path)
            self.hits += 1
            return t
        self.misses += 1
        t = torch.load(path, map_location="cpu")
        if self.pin:
            t = t.pin_memory()
        size = t.numel() * t.element_size()
        while self.entries and self.bytes + size > self.max_bytes:
            _, old = self.entries.popitem(last=False)
            self.bytes -= old.numel() * old.element_size()
            self.evictions += 1
        if size <= self.max_bytes:
            self.entries[path] = t
            self.bytes += size
        return t

    def load_into(self, param: torch.nn.Parameter, path: str):
        """Same values as `param.data = torch.load(path, map_location=dev).to(param.dtype)`."""
        param.data.copy_(self.get(path), non_blocking=self.pin)

    def stats(self) -> dict:
        return {
            "wcache_hits": self.hits,
            "wcache_misses": self.misses,
            "wcache_evictions": self.evictions,
            "wcache_gb": self.bytes / 1e9,
        }
