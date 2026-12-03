# FastEvo: Improving Search for Dynamic LLM Compression
Guy Gong, Faith Odunsi, Akash Pardeshi · MIT EECS / CSAIL

> **Dynamic compression picks a compression level for every layer by search. We make EvoPress's search
> 3× faster (Route 1). Spending the saved time shows the search gets stuck in local optima, so we
> replace it with simulated annealing (Route 2).**

---

## 1. Compressing each layer differently means searching
- **Dynamic compression** gives each layer its own level: drop it or keep it (**depth pruning**), how
  sparse to make it (**unstructured sparsity**), or how many bits to use (**quantization**).
- **Scoring layers one at a time fails.** Errors don't add up: a model with *more* blocks removed can
  have *lower* perplexity (EvoPress paper).
- **EvoPress** searches over whole configurations, scoring each by its KL divergence to the original model
  on calibration data. The same search serves all three compression types.
- **Two weaknesses:**
  - **Slow.** Every candidate costs forward passes through a 7B model.
  - **Greedy.** One parent and the smallest possible mutation, justified by the claim that the search
    landscape is smooth. The authors never test that claim.

## 2. Two routes
| | **Route 1: score faster** | **Route 2: search wider** |
|---|---|---|
| Keeps | EvoPress's search | EvoPress's scoring |
| Changes | how each candidate is scored | the search algorithm |
| Methods | caching, early stopping, triage | simulated annealing, CEM, (μ+λ) |
| Evaluated on | depth pruning | depth pruning, sparsity, quantization |

---

## 3. Route 1: score candidates faster  ·  [fig1_method]
Scoring works the same way for all three compression types. We evaluated on depth pruning of
Mistral-7B-v0.3 because of time; the other two types are future work.

**Exact: same search, same answer. 1.9× faster.**
- *Reuse the parent.* A child differs from its parent in a few layers, so its forward pass starts at the
  first changed layer.
- *Compute the original model's outputs once*, not every generation.

**Approximate: different path, same quality. 3–3.5× faster in total.**
- *Stop early:* drop a candidate once it is clearly losing.
- *Triage:* score all 32 children briefly and finish only the best 12.
- *Keep the batch:* reuse the calibration batch for 8 generations so the caches stay valid.

[fig3_sparsity] or this table:

| Depth sparsity | EvoPress | FastEvo | Speedup |
|---|---|---|---|
| 12.5% | 20.7 min | 6.6 min | **3.0×** |
| 25% | 32.5 min | 10.3 min | **3.2×** |
| 37.5% | 35.7 min | 10.9 min | **3.2×** |
| 50% | 33.1 min | 9.5 min | **3.5×** |

Calibration perplexity is the same or better at every sparsity.

## 4. What the saved time reveals: the search gets stuck  ·  [fig5_equal_time]
We gave FastEvo EvoPress's full time budget (~34 min) at 37.5% depth sparsity and spent it two ways:

| Same 34 min spent on... | FineWeb-Edu test perplexity |
|---|---|
| EvoPress, 1 run (3 seeds) | 17.0 – 18.8 (mean 17.7) |
| **3 FastEvo runs, keep the best on calibration data** | **16.5 (2 of 2 trials)** |
| 1 FastEvo run, 3× longer | 16.5 or 17.8, depending on the seed |

Three observations point to a landscape with **many local optima**:
1. **Restarting beats searching longer.** Taking the best of 3 restarts wins reliably. Running one search
   3× longer depends on the seed: calibration perplexity went 16.02 → 15.99 for one seed and 16.78 →
   16.77 for another.
2. **Searching longer stays put; restarting lands somewhere new**  ·  [fig6_local_optima]. Continuing a
   run 3× longer changes only 2–6 of the 64 attention and MLP blocks. Different seeds end 4–20 blocks
   apart (median 8–14), and no two reach the same configuration.
3. **The seed matters more than scoring precision.** EvoPress's own runs spread 1.8 perplexity apart,
   more than our cheaper scoring costs.

> A hill-climber that only takes small steps cannot leave a local optimum. **Route 2** therefore tries
> search methods that can.

---

## 5. Route 2: search wider  *[Guy and Faith]*
*Simulated annealing (plus CEM and (μ+λ)) on depth pruning, unstructured sparsity and quantization:
method sketch, main figure, headline result.*

---

## 6. Future work: combine the routes
- **Fast scoring inside simulated annealing.** Annealing also scores neighbors that differ in a few layers,
  so the exact speedups (reusing the parent, computing outputs once) apply directly. Early stopping needs
  to be adapted to annealing's random acceptance rule.
- **Route 1 for sparsity and quantization.** The scoring code is shared, so porting should take about a
  day per type.

## 7. Takeaways
- **Search is the bottleneck in dynamic compression.** We make each search 3× faster with no loss in
  quality.
- **EvoPress's landscape is not as easy as assumed.** Restarts beat longer runs, and seeds land on
  different configurations, which motivates exploration (Route 2).
- **Limits:**
  - At 50% depth sparsity, equal-time FastEvo only ties EvoPress.
  - On WikiText-2 (data unlike the calibration set) it does not beat EvoPress.
  - Route 1 is tested on one model.

<sub>Route 1: Mistral-7B-v0.3, calibration on FineWeb-Edu, 3 seeds per setting, one RTX 5090.
Code: github.com/akashpardeshi/fastevo</sub>
