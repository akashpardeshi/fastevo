# Poster figures (Route 1)

Regenerate with `../.venv/bin/python analysis/make_poster_figures.py` (run from the repo root). Sized for one
~28 cm column of the 61 x 85 cm portrait poster (`COL_CM` in the script); PDFs are vector, PNGs are 300 dpi.
Colours are the same method in every figure: gray = original EvoPress, aqua = exact speedups,
orange = early halving cut, blue = recommended setting.

Suggested captions:

1. **fig1_method**: Where each speedup acts in the EvoPress (1+λ) loop. Exact speedups (aqua) give
   bit-identical searches; approximate ones (blue) change which candidates are scored and on how much data.
2. **fig2_time_breakdown**: Search time at 25% depth sparsity, Mistral-7B, mean of 3 seeds. The exact
   speedups alone halve the time; the full recommended setting is 3.2× faster than EvoPress.
3. **fig3_sparsity**: Search time vs. perplexity on the full calibration set, one point per seed. At every
   sparsity the fast settings sit far to the left at the same height. The one failure (early halving cut at
   50%) is fixed by waiting for ≥1024 tokens before the cut.
4. **fig4_ablation_50**: At 50% sparsity, halving and racing are each harmless on their own; halving fails
   only together with refresh (the same first document decides every cut for 8 generations).
5. **fig5_equal_time**: Test perplexity when FastEvo gets EvoPress's time budget. Best of 3 restarts
   (picked on calibration data) beats EvoPress at 37.5%; running 3× longer depends on the seed.
6. **fig6_local_optima**: How far apart the final configurations of two runs are. Continuing a run 3×
   longer changes 2–6 of 64 blocks; different seeds end 4–20 apart. Searching longer stays put;
   restarting lands somewhere new, which motivates Route 2.
