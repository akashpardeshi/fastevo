# Poster draft: FastEvo (61 × 85 cm, portrait)

Route 1 text and figures below; Route 2 gets its own block (placeholder at the end).
All numbers: Mistral-7B-v0.3, depth pruning (dropping whole attention/MLP blocks), RTX 5090,
calibration on FineWeb-Edu, mean of 3 seeds unless noted. "Perplexity" = held-out test perplexity.

Numbers marked ⟳ may still move tonight as the last runs finish (37.5% / 50% equal-time panel).

---

## Banner (replaces "Our method scores 75.5 …")

> **FastEvo runs EvoPress's search 3–3.5× faster and finds equally good models. With EvoPress's own
> time budget, the extra search finds better ones: 16.5 vs. 17.7 FineWeb-Edu perplexity at 37.5% depth sparsity.**

Shorter alternative if it has to fit one line:
> **3× faster EvoPress search, same quality and better models in the same time.**

---

## Left column

### The problem

Dynamic compression gives each layer of an LLM its own compression level (here: keep or drop
each block). Choosing the levels is a combinatorial search, and per-layer scores don't add up:
EvoPress showed that removing *more* blocks can give *lower* perplexity. So every candidate must be
scored as a whole model.

- **EvoPress** (Sieberling et al., ICML'25) does this with a (1+λ) evolutionary search: 32 offspring
  per generation, each scored by KL divergence to the dense model on calibration text.
- **Cost:** 20–36 min per search on a 7B model, almost all of it forward passes to score candidates.
- **Question:** where does that time go, and what is it worth spending on?

### Our idea (one sentence)

> Most of a candidate's forward pass repeats work already done for its parent, and most of the
> calibration tokens are spent on candidates that are clearly losing. Skip both, then spend the
> saved time on more search.

### Method → **fig1_method** (full column width)

Two kinds of speedup, placed in the (1+λ) loop:

**Exact** (the search produces identical models, 1.9× faster):
- **Prefix caching:** an offspring differs from its parent in a few blocks, so every block before the
  first change gives the parent's activations. Cache them and start the forward pass there.
- **Fast evaluation:** keep the dense model's target logits pinned in memory instead of copying them
  from CPU for every candidate.

**Approximate** (changes which candidates are scored, and on how much data):
- **Refresh period K = 8:** reuse each stage's calibration minibatch for 8 generations, so the
  parent's activations and score are cached until the parent changes.
- **Racing:** in the final stage, stop scoring an offspring once it is 2.5 standard errors worse
  than the parent (paired on the same documents, after ≥ 4 documents).
- **Stage-1 halving:** score all 32 offspring on the first ≥ 1024 tokens, keep the best 12, finish
  only those.

### Where the time goes → **fig2_time_breakdown**

Caption: *25% depth sparsity. EvoPress 32.5 min → exact speedups 17.3 min (1.9×) → + refresh and
racing 11.1 min → + halving 10.3 min (3.2×), with the same test perplexity (10.27 FineWeb-Edu).*

---

## Right column

### Faster at every sparsity → **fig3_sparsity**

| Depth sparsity | EvoPress | FastEvo | Speedup | Calib. perplexity, EvoPress → FastEvo |
|---|---|---|---|---|
| 12.5% | 20.7 min | 6.6 min | 3.1× | 7.51 → 7.51 |
| 25% | 32.5 min | 10.3 min | 3.2× | 10.10 → 10.08 |
| 37.5% | 35.7 min | 11.1 min | 3.2× | 17.07 → 16.66 |
| 50% | 33.1 min | 9.6 min | 3.5× | 43.67 → 43.83 |

(EvoPress column for time = original code; perplexity = mean of 3 exact runs, which give the same
models as the original code.)

### What we learned: approximations interact → **fig4_ablation_50** (could be cut if space is tight)

At 50%, halving and racing each give *exactly* the same models as EvoPress on their own. Together
with refresh they failed (calibration perplexity 55 vs. 42–48): with a fixed minibatch, the *same*
first document decides every halving cut for 8 generations, so the errors line up instead of
averaging out. Waiting for ≥ 1024 tokens before the cut fixes it at no extra cost overall.

### Key result: better models in the same time → **fig5_equal_time** (largest figure on the poster)

The ML question: is EvoPress's time better spent scoring candidates precisely, or searching more?

- Run-to-run variation of EvoPress is **larger than its evaluation noise**: 3 seeds at 37.5% end
  at 17.0, 17.4 and 18.8 test perplexity. So an exact search is not an upper bound; a different
  search trajectory matters more.
- EvoPress is **not converged** at 37.5% and 50%: its parent still changes in the last quarter of
  the run (2–8 times), often right before the final generation.
- So we give FastEvo EvoPress's time budget (~33 min) two ways: **best of 3 runs** (picked on
  calibration perplexity, never test data) or **one run with 3× the generations**.

| 37.5% depth sparsity | Time | Calib. | FineWeb-Edu | C4 | WikiText-2 |
|---|---|---|---|---|---|
| EvoPress, mean of 3 (best) | 36 min | 17.07 (16.50) | 17.74 (17.02) | 21.78 (20.61) | 18.08 (16.84) |
| FastEvo, best of 3 (mean of 2 picks) ⟳ | 33 min | 16.05 | 16.52 | 20.41 | 19.02 |
| FastEvo, 3× generations ⟳ | 33 min | **15.99** | **16.46** | 20.36 | 18.01 |

At 50% it is a tie, and the poster should say so: FineWeb-Edu 45.7 (best of 3, 2 picks) and 46.4
(3× generations, 1 run) vs. 46.3 for EvoPress; C4 is slightly worse (58.3 / 56.8 vs. 56.2). ⟳
(The two 37.5% best-of-3 picks land on the same test perplexity, 16.52, so they draw as one diamond.)

### Takeaways

- **3–3.5× faster EvoPress** on Mistral-7B with no loss in model quality; 1.9× of it is exact.
- **Search, not precision, is the bottleneck.** In the same time, more generations or restarts beat
  one precise run at 37.5% sparsity, on calibration and FineWeb-Edu / C4 test perplexity.
- **Approximations must be tested together.** Each was harmless alone; one pair failed at 50%.
- **Limitations:** depth pruning and one model only; best-of-3 and 3× runs have only 1–2 seeds; no
  gain at 50% so far, and FastEvo doesn't win on WikiText-2.
- **Next:** the same changes apply to EvoPress's unstructured-sparsity and quantization searches
  (same loop, same scoring), and to Llama-3-8B.

---

## Route 2 block (Guy / Faith)

Suggested framing so the two routes read as one story: *Route 1 makes each candidate cheaper;
Route 2 asks whether a different search finds better candidates.* If Route 2's methods ran with the
same evaluator, a single line comparing them to "FastEvo, 3× generations" at equal time would tie
the poster together.

---

## Layout suggestion (2 columns, ~28 cm each)

| Left column | Right column |
|---|---|
| Problem | **Key result: fig5** + table |
| Idea | Faster at every sparsity: fig3 (or the table only) |
| Method: fig1 | Takeaways |
| Time breakdown: fig2 | Route 2 block |
| Ablation: fig4 (optional) | References |

If space is tight, drop fig4 (keep one sentence) and replace fig3 with its table.

### References
- O. Sieberling, D. Kuznedelev, E. Kurtic, D. Alistarh. *EvoPress: Accurate dynamic model
  compression via evolutionary search.* ICML 2025.
- L. Yin et al. *Outlier weighed layerwise sparsity (OWL).* ICML 2024.
