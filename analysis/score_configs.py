"""Score saved search results on one common set: KL to the dense model on all calibration tokens.

Each search's logged train_fitness is measured on that run's own sampled documents, so it cannot rank
results of different runs. This scores every config.txt on the full calibration set (FineWeb-Edu train
half, shuffled with a fixed seed: the same tokens for every run), for picking the best of several
restarts without touching evaluation data. Also prints calibration perplexity, which must match the
run's logged ppl_train (a check that the configuration was loaded correctly).

usage: python analysis/score_configs.py DB_DIR OUT.jsonl RUN_DIR [RUN_DIR ...]
"""

import json
import os
import sys

import torch
from tqdm import trange
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, ".")
from src.data_utils import get_data  # noqa: E402
from src.metrics import compute_kl_div, compute_perplexity, FAST_TRANSFER  # noqa: E402

MODEL = "mistralai/Mistral-7B-v0.3"


def main(db, out, run_dirs):
    FAST_TRANSFER["enabled"] = True
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", low_cpu_mem_usage=True,
                                                 torch_dtype=torch.float16, attn_implementation="sdpa")
    model.config.use_cache = False
    tok = AutoTokenizer.from_pretrained(MODEL, use_fast=False)
    data = get_data("fineweb_edu", 524288, 8192, tok, train=True)
    with torch.no_grad():
        targets = [model(data[i].to("cuda")).logits.cpu() for i in trange(len(data), desc="targets")]
    with open(out, "a") as f:
        for d in run_dirs:
            config = dict(l.rsplit(": ", 1) for l in open(os.path.join(d, "config.txt")).read().splitlines())
            for name, level in config.items():
                w = model.get_submodule(name).weight
                w.data = torch.load(os.path.join(db, name, f"{int(level)}.pth"), map_location=w.device).to(w.dtype)
            rec = {"run": d, "calib_kl": compute_kl_div(model, data, targets),
                   "calib_ppl": compute_perplexity(model, data)}
            final = [json.loads(l) for l in open(os.path.join(d, "log.jsonl")) if '"event": "final"' in l]
            if final:
                rec["logged_ppl_train"] = final[-1].get("ppl_train")
            print(rec, flush=True)
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
