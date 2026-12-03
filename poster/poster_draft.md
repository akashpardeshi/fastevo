# Poster draft: FastEvo (Route 1 content + slots for Route 2)

Numbers as of 20:20, Dec 2. Items marked **[update]** change when the remaining queue runs finish
(3× generations seed 1 at ~21:25, seed 2 at ~22:35). Figures are in `poster/figures/`.

---

## Fixes needed in the current template text

| Template says | What we actually have |
|---|---|
| Banner: "prefix caching, **surrogate filtering**, and simulated annealing gave a large speed increase" | Route 1 never built a surrogate filter. It used prefix caching, pinned target logits, a refresh period, racing and successive halving. Check with Guy and Faith which Route 2 claim is true before keeping "simulated annealing ... speed increase". |
| Contribution 2: "Surrogate filter" | Replace with "Cheap, mostly-exact evaluation" (text below). |
| "Llama-3-8B and Mistral-7B-v0.3 ... **5 seeds** per run" | Route 1 used Mistral-7B-v0.3 only, with 3 seeds (2–3 at 50%), on an RTX 5090. |
| "scored by WikiText-2 and C4 perplexity" | We also report the FineWeb-Edu held-out test split. Calibration data is FineWeb-Edu. |
| Problem bullet: "Llama-3-8B ... 24.39 vs. 188.01" | Fine to keep, but say it is from the EvoPress paper. |

---

## Banner (one sentence)

> Making EvoPress's candidate scoring cheaper makes depth-pruning search **3–3.5× faster** at the same
> quality. Spending the saved time on more search finds **better pruned models than EvoPress in the same
> wall-clock time**, because the search's own randomness, not scoring noise, limits it.

(Add a Route 2 clause if those results support one.)

---

## Column 1

### The problem
Keep the template text. Tighten the last bullet to:
- **EvoPress is slow.** One depth-pruning search on Mistral-7B takes 21–36 min on an RTX 5090, and almost
  all of it is forward passes that score candidates.
- **Our goal:** the same (or a better) compressed model with less search time.

### Our idea
Keep the template's "Strategy" paragraph (Route 1 = cheaper scoring, Route 2 = different search). Add:

> **Question we ask:** Is EvoPress limited by *how precisely* it scores candidates, or by *how much* it
> searches? If scoring precision matters less than it costs, a cheaper, noisier scorer plus more search
> should win at the same compute.

### Contributions
1. **Exact speedups (Route 1).** Two changes leave the search bit-identical:
   - **Prefix caching:** an offspring differs from its parent at a few layers, so we start its forward
     pass at the first changed layer from the parent's cached hidden states.
   - **Pinned target logits:** the dense model's outputs are computed once and kept on the GPU.

   Together they give **1.9×**.
2. **Approximate but safe speedups (Route 1).** We keep the stage-1 minibatch for K=8 generations so the
   caches stay valid. Then:
   - **Racing** stops scoring a candidate once it is clearly behind (z = 2.5).
   - **Successive halving** drops 20 of 32 offspring after 1024 tokens.

   Together with the exact speedups this gives **3.0–3.5×** with no loss in quality.
3. **Exploration-focused search (Route 2):** *[Guy and Faith: SA / CEM / (μ+λ) text]*
4. **Equal-time comparison:** given EvoPress's time budget, FastEvo searches longer or restarts, and
   beats EvoPress at 37.5% sparsity.

---

## Column 2: Method and speed (Route 1)

### Where the speedups act
**Figure:** `fig1_method.pdf`
Caption: *Where each speedup acts in the EvoPress (1+λ) loop. Aqua = exact (identical search); blue =
approximate (changes how much data scores each candidate).*

### Speed at every sparsity
**Figure:** `fig3_sparsity.pdf`. Use `fig2_time_breakdown.pdf` instead if space is tight; it tells the
25% story in one bar chart.
Caption: *Search time vs. calibration perplexity, Mistral-7B-v0.3, one point per seed. FastEvo sits far
to the left at the same height at every sparsity.*

Table (replaces the template's Baseline A/B table):

| Depth sparsity | EvoPress | Exact only | FastEvo | Speedup |
|---|---|---|---|---|
| 12.5% | 20.7 min | 11.2 min | 6.6 min | **3.0×** |
| 25% | 32.5 min | 17.3 min | 10.3 min | **3.2×** |
| 37.5% | 35.7 min | 18.8 min | 10.9 min | **3.2×** |
| 50% | 33.1 min | 17.0 min | 9.5 min | **3.5×** |

Calibration perplexity is equal to or better than exact EvoPress at every sparsity.

### What broke, and why (optional; fig4 if space allows)
> Halving after only 256 tokens failed at 50% (perplexity 55.9 vs. 42–48). It failed only when combined
> with the K=8 refresh: the same first document then decides every cut for 8 generations, so cut
> mistakes are correlated rather than random. Waiting for 1024 tokens before the cut fixes it.

**Figure:** `fig4_ablation_50.pdf`

---

## Column 3: Key result and takeaways

### Key result: better models in the same time
**Figure:** `fig5_equal_time.pdf`
Caption: *FineWeb-Edu test perplexity (lower is better). Each FastEvo variant uses EvoPress's time
budget: either 3 independent runs, keeping the one with the best calibration perplexity, or one run with
3× the generations. Selection never looks at test data.*

Key-result box (replaces "Ours 75.5 accuracy..."):
> **At 37.5% depth sparsity, in the same ~34 min, FastEvo reaches 16.5 FineWeb-Edu test perplexity vs.
> 17.7 for EvoPress (mean of 3 runs).** Both of FastEvo's best-of-3 runs score better than all three
> EvoPress runs. **[update]**

Supporting numbers (37.5%, test perplexity, lower is better):

| | Time | FineWeb-Edu | C4 | WikiText-2 |
|---|---|---|---|---|
| EvoPress, 1 run (3 seeds) | 36 min | 17.74 | 21.78 | 18.08 |
| FastEvo, best of 3 (2 trials) | 33 min | **16.52** | **20.41** | 19.02 |
| FastEvo, 3× generations (1 run) **[update]** | 33 min | **16.46** | **20.36** | 18.01 |

### Why it works (the ML insight)
> Two EvoPress runs that differ only in random seed end up 1.8 perplexity apart at 37.5%. That is larger
> than any error our cheaper scoring introduces. So EvoPress's precise scoring is *not* an upper bound on
> quality: the search's own randomness dominates, and compute is better spent on more search than on
> scoring each candidate precisely. Exact EvoPress has also not converged at 37.5% and 50%: its parent
> still changes in the last quarter of the run.

### Takeaways
- **For practitioners:** turn on the exact speedups (free 1.9×). With refresh + racing + halving
  (≥1024 tokens) you get 3–3.5×. Spend the saved time on restarts.
- **Limitations, stated honestly:**
  - At **50%** sparsity the equal-time result is a tie (FineWeb-Edu 45.7 best-of-3 vs. 46.3 EvoPress;
    run-to-run spread is ±3).
  - Gains are on the calibration distribution (FineWeb-Edu, C4). On **WikiText-2** we do not beat
    EvoPress, so a stronger search partly overfits the calibration objective.
  - Results cover depth pruning on one model only.
- **Next:** the same changes apply to EvoPress's unstructured-sparsity and quantization searches.
- **Code:** github.com/akashpardeshi/fastevo (branch `fastevo`) *[confirm the repo is public or add a
  QR code]*

---

## Space for Route 2 (Guy and Faith)
Suggested: one section in column 2 or 3, "Exploration-focused search", with one figure (e.g. perplexity
vs. search time for SA / CEM / (μ+λ) vs. EvoPress) and a 2-line takeaway. If Route 2 also reports
perplexity vs. time, it could share the axes with fig5, which would make the two routes directly
comparable on the poster.
