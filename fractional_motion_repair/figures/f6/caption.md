# F6 caption

Post hoc diagnostic of initial and inner-validation-selected ECB-TGL and ECB-Free kernels on logarithmic weight scales shared within each row, with solid lines and shading showing the mean and 10th–90th percentiles across 15 fold–seed checkpoints per method. The profiles characterize the fitted parameterizations.

## Reproduction

`collect_kernel_profiles.py` uses the archived PR #17 diagnostic source and checks the selected checkpoint hashes against `kernel_shape_manifest.json` and `kernel_shape_fit.csv`. Initial weights come from the same model constructors used for training. It writes only per-method, per-band tap aggregates.

From the repository root, render the full-width artwork with:

```bash
python fractional_motion_repair/figures/f6/plot_kernel_shapes.py \
  --profiles fractional_motion_repair/results/revision/kernel_shape_profiles.csv \
  --out-dir submission_mathematics/figures
```

Each row shares a logarithmic y-axis across bands. The two rows use distinct y-axis ranges to preserve the weight detail within each parameterization. The shaded regions summarize checkpoint variation.
