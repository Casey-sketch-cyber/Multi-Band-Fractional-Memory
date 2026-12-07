# F6 caption

Post hoc diagnostic of normalized tap weights for ECB-TGL and ECB-Free. Dashed curves show each method’s initialization. Solid curves show the per-tap median across 15 fold–seed checkpoints selected by inner validation for each method. Shading shows the 10th–90th percentiles. The ECB-TGL panels clip weights below $10^{-8}$. Median weights fall below this threshold at lags of 19, 27, and 34 frames in Bands 1, 2, and 3, respectively. The profiles characterize the fitted parameterizations.

## Reproduction

`collect_kernel_profiles.py` uses the archived PR #17 diagnostic source and checks the selected checkpoint hashes against `kernel_shape_manifest.json` and `kernel_shape_fit.csv`. Initial weights come from the same model constructors used for training. It writes only per-method, per-band tap aggregates.

From the repository root, render the full-width artwork with:

```bash
python fractional_motion_repair/figures/f6/plot_kernel_shapes.py \
  --profiles fractional_motion_repair/results/revision/kernel_shape_profiles.csv \
  --out-dir submission_mathematics/figures
```

Each row uses a shared logarithmic y-axis with a separate range. The median is computed independently at each lag.
