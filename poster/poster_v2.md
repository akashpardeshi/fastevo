# FastEvo: Search More, Score Less
**Making evolutionary LLM compression 3× faster, and using the time to find better models**

> EvoPress decides which layers of an LLM to drop by trying thousands of candidates. We make each try
> 3× cheaper, and find that spending the savings on **more search** beats scoring each try carefully.

---

## 1. Picking which blocks to drop is a huge search
- **Depth pruning** removes whole transformer blocks. Dropping 12 of Mistral-7B's 32 blocks leaves
  **2 × 10⁸** choices.
- **Scoring blocks one at a time fails.** Removing *more* blocks can give *lower* perplexity (EvoPress
  paper).
- **EvoPress** evolves whole configurations instead. It works, but one search takes **~35 min** on an
  RTX 5090, almost all of it forward passes to score candidates.

## 2. Where the time goes, and how we cut it  ·  [fig1_method]
**Exact: same search, same answer. 1.9× faster.**
- *Reuse the parent.* A child differs from its parent in a few blocks, so we start its forward pass at
  the first changed block.
- *Compute the full model's outputs once* instead of every generation.

**Approximate: different path, same quality. 3–3.5× faster in total.**
- *Stop early:* drop a candidate as soon as it is clearly losing.
- *Triage:* score all 32 children briefly and finish only the best 12.
- *Keep the batch:* reuse the same calibration batch for 8 generations so the caches stay valid.

## 3. 3× faster at every sparsity, same quality  ·  [fig3_sparsity]
| Blocks dropped | EvoPress | FastEvo | Speedup |
|---|---|---|---|
| 12.5% | 20.7 min | 6.6 min | **3.0×** |
| 25% | 32.5 min | 10.3 min | **3.2×** |
| 37.5% | 35.7 min | 10.9 min | **3.2×** |
| 50% | 33.1 min | 9.5 min | **3.5×** |

**When shortcuts collide** (optional · [fig4_ablation_50]). Each shortcut is safe alone. Together, at
50%, they broke: one document decided every triage for 8 generations, so mistakes repeated instead of
averaging out. Waiting for 1024 tokens before triaging fixed it.

## 4. Search more, score less  ·  [fig5_equal_time]
Two EvoPress runs that differ only in random seed end up **1.8 perplexity apart**, more than our cheap
scoring costs. So we give FastEvo EvoPress's time budget and spend it on search: either 3 runs,
keeping the best on calibration data, or 1 run that is 3× longer.

> **Same 34 minutes, better model:** at 37.5% sparsity, FineWeb-Edu test perplexity is **16.5 for
> FastEvo vs. 17.7 for EvoPress**.

## 5. Takeaways
- **The search's randomness, not noisy scoring, limits EvoPress.** Cheaper scoring plus more search wins.
- **Limits:**
  - At 50% sparsity it is a tie.
  - On WikiText-2 we do not beat EvoPress. A stronger search partly fits the calibration data.
- **Next:** EvoPress uses the same search for quantization and unstructured sparsity, and these tricks
  should carry over with about a day of porting each.

<sub>Mistral-7B-v0.3, calibrated on FineWeb-Edu, 3 seeds per setting, one RTX 5090. Code:
github.com/akashpardeshi/fastevo</sub>

---
*[Route 2 section: Guy and Faith]*
