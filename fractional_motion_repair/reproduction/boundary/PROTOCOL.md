# Study protocol for monotone boundary correction

## Question and scope

Given a fixed predictor, how much of the discrepancy between its hidden endpoints and two local forecasts should be propagated into a missing run? Fit a nonincreasing gain by minimizing the sharp worst-case increase of unsquared position error under separate no-increase constraints. Use the fitted profile unchanged on other choreography groups or performers.

The primary algorithm and comparison arms were specified before the new numerical runs. This is method development. The AIST++ partitions had already informed development of other predictors. The LaFAN1 study is restricted to development subjects 1–4. There is no claim of independent confirmation, population-level confidence on four performers, or pointwise protection of unseen motion.

## Fitting and scoring

1. Use the official AIST++ 3D keypoints in provider order after sorting filenames. Exclude the 45 listed sequences. Reproduce all five genre-stratified group splits. A group is a genre and choreography number. Preserve one calibration subset separate from the training and evaluation subsets for each fold. The split manifests fix the group assignments for 1363 sequences.
2. Use the official LaFAN1 archive with the checksum in the loader. Process the 64 sequences from the four development subjects. The loader checks the archive directory but never decodes held-out subject 5. For rotation i, evaluate on subject i, select and calibrate on subject i mod 4 + 1, train on the other two subjects. Refit the full procedure separately on each dataset.
3. Use training seeds 20261201–20261203. AIST++ uses 60 previously trained predictors, comprising SAITS, the patch Transformer, BiGRU and a frame Transformer on each split and seed. The fresh-run command retrains them with the same settings. LaFAN1 uses 24 new fits of the first two architectures. Use 128-frame inputs, AdamW with learning rate 0.0003, weight decay 0.0001, batch size 16, global clip 1, mixed precision, patience ten, improvement threshold 0.000001 and at most 300 epochs. Select the checkpoint on the fixed mixed mask. The imputer's weights then stay fixed.
4. Use four limb durations (60, 72, 84 and 96 frames) and two whole-body durations (32 and 48). Other evaluation masks use limb durations 24, 36 and 48, and a mixture of independent and block missingness. The list in code orders the seven limb durations first, the two whole-body durations next and the mixture last. Add the zero-based position in this list to 20281201 for calibration and 20281301 for evaluation. The two phases use disjoint sequences within every split. Generate masks by batches of 32 in sequence and window order, retaining the last batch. Include the last possible window even when the length is not a multiple of 128.
5. For each split and seed estimate the velocity multiplier from eligible calibration junctions, clipped to [0,1]. For each predictor accumulate two statistics for every condition and depth, plus the statistics for each condition's eligible junctions. The primary quadratic gives half the weight to each task family and equal weight to conditions within a family. Each position stratum and each junction stratum has its own upper bound. Use bounded pool-adjacent-violators to compute one shared curve. Store and hash the fit before reading that split's evaluation windows.
6. Use the intact predictor as the primary comparator. Other arms are a bridge between residuals of visible pre-overwrite outputs, full displacement, displacement at the hidden endpoints only, a fitted constant, a fitted exponential, independent depths, ordered gains without stratum constraints, and a fully refitted zero-velocity variant. Interpolation controls are linear and PCHIP. The model and setting do not change in response to evaluation results.
7. Compute MPJPE over missing points per window. Average windows within sequence. Average velocity, acceleration, bone and junction errors over their eligible terms within each sequence. The centered hip in LaFAN1 is a known zero and excluded from missing-position scoring. Average seeds and durations within sequence, then sequences with equal weight. Report limb and whole-body tasks separately. A positive percentage is a reduction relative to the named comparator. AIST++ percentile intervals use 10,000 paired draws of 197 choreography groups with replacement, seed 20261114. Report the four LaFAN1 rotations separately and as pooled sequence means.

## Additional checks

* Evaluate the independent columns of the constrained and unconstrained profiles for calibration loss increases, counting increases above 1e-11. Check feasibility, the two-statistic and known-error bounds, the improvement bound for every tail, and a first-order upper bound on the benefit of optimizing the original loss. Check the linear subproblem by a separate linear program.
* Compare with a direct residual network from pcrsaits 1.1.0 on all 15 AIST++ SAITS checkpoints. Treat coordinates as sensor series with no seasonal branch. Keep complete windows separate. Use the same six calibration masks and reserve every fifth sorted calibration group starting at the first for stopping. Fit on the rest and retain the lowest validation loss. Use the same frozen base outputs and masks for comparison. Check their agreement with the primary evaluation.
* Benchmark 32 calibration windows, first AIST++ split and seed, at limb 96 and whole-body 48. Exclude input loading and transfer, alternate method order, discard ten warm-up pairs and retain 50 timed pairs. Report event times as a property of that implementation and device.

## Provenance

This English protocol summarizes three original development records. The implementation and manifests identify those records by their SHA-256 values. These identifiers document provenance and do not imply an external registration. Independent runs record their own input hashes, runtime and the hash of this English document.

| Document | SHA-256 |
|---|---|
| Primary design | 105afec3138a5dd9468933818921394222852a8bcb718c9a8f99e84bebeb969a |
| External comparison | fa74912d2295ad700527d8e724d07362f0f399fda0c0e205147678955e430e77 |
| Calibration checks | 0487a5f99db2733d3bb6802c29cc74dabd4760e030d4ba5e86b28e537e314b31 |

## Additional transfer check

The regional comparison was specified after computation began and before evaluation of any outer split. It uses the previously defined regions and does not select or refit any profile. Within each dataset, model, split, seed, task and distance range, subtract the original error from the corrected error. Count increases greater than 1e-11, decreases greater than 1e-11 in magnitude, and ties within this absolute tolerance. Exclude unsupported comparisons. Count junctions separately. These are overlapping descriptive units. An exact-depth calibration bound is not a guarantee about any of these regional means. The separate comparison note has SHA-256 `4571dcbcb8e978abcfb1ab3e90adfa04c007f67f08209997d2659d1705901d00`.

## Additional reporting of training variation

We specified this display after seeing AIST++ and some LaFAN1 training histories, before evaluating held-out development subjects. In the performer table we retain the pooled positional reduction and add the range of the three paired single-seed reductions. Each has its own uncorrected denominator. All fitted models remain in the comparison. A separate program replays the selection and stopping rules, checks actual update counts and validates the saved weights by hash. The reporting note has SHA-256 `21b52f0d5829eee8a037a3e059805e73cdfa92cb21067bacec17c6ced2fb75f9`.
