# Monotone boundary correction for skeletal motion imputation

This archive contains the method, aggregate results, checks and figure scripts. Run the examples from the directory containing `fractional_motion_repair`. The files are organized by what a reader needs to reproduce. Python 3.12 is recommended.

## 1. Fit a correction without a neural training pipeline

The file `fractional_motion_repair/reproduction/boundary/numpy_mbc.py` is a standalone NumPy implementation. Run it directly for a synthetic example, or put it next to your Python script. It fits and applies the same rule without loading any weights. The experiment used the PyTorch and NumPy routines in `src`.

Each calibration window contains a sequence identifier, complete reference coordinates, a Boolean visibility mask, and the frozen prediction on that masked input. Coordinates are arrays of shape (frames, joints, coordinates). Masks have shape (frames, joints) and mark visible positions with True. The identifier joins windows from the same sequence for weighting. Within each condition every calibration sequence must contain at least one eligible junction. Use a complete reference only for fitting. Keep training and calibration inputs separate from evaluation sequences. Normalize the coordinates consistently. A centered root excluded from scoring is treated as visible at zero.

```python
from numpy_mbc import Profile, Window, calibrate
from dataclasses import asdict
import json

# lists_of_windows maps each condition to a list of Window instances.
# For example, Window(sequence_id, reference, visible, frozen_output).
fitted = calibrate(lists_of_windows, positive_condition_weights)
saved = json.dumps(asdict(fitted))
restored = Profile(**json.loads(saved))
corrected = restored.apply(observations, visibility, prediction)
```

Here `observations` may contain NaN in hidden positions and `prediction` may contain NaN in visible positions. The gain list starts with a zero sentinel. Depths outside the list and unanchored gaps receive zero change. For the paper, use four limb conditions with weight 1/8 each and two whole-body conditions with weight 1/4 each. Every fitted curve is specific to the imputer, checkpoint and calibration set used to construct it. Do not assume that an imported curve protects other data.

### Replay the worked example

With NumPy and PyTorch installed, run the following command.

```sh
python fractional_motion_repair/reproduction/boundary/example.py
```

It computes the four gains in Figure 1 and applies them to the eight missing frames. The gains are 0.8, 0.3, 0.3 and 0.1. The first and last corrected coordinates are 2.7 and 5.3. The program also checks invariance to arbitrary values in unused input slots.

The batched PyTorch methods in `fractional_motion_repair/src/boundary_correction.py` can be used without the training pipeline. For these methods the predictor and observation tensors have dimensions batch, frames, joints and coordinates. The Boolean observation mask has the first three dimensions, with True for a visible position. Use the same Cartesian frame, centering and scale for both tensors. For a sequence of T frames, pass a gain vector of length T with entry zero fixed to 0. Unsupported depths also receive 0. The correction function keeps the observed positions exactly. The velocity coefficient and the positive-depth gains must be estimated on calibration data before application.

## 2. Verify the numerical results without downloading motion data

The following steps use NumPy, pandas and Matplotlib. The scripts were tested with Python 3.12, NumPy 2.5.3, pandas 3.1.1 and Matplotlib 3.11.2. The last command regenerates the analytic figure. The original mechanism figure is provided as editable vector artwork.

```sh
KIT=fractional_motion_repair/reproduction/boundary
python "$KIT/verify_tables.py"
python "$KIT/check_transfer.py"
python "$KIT/check_gain_limits.py"
python "$KIT/render_results.py" --output regenerated
python fractional_motion_repair/figures/boundary/plot_envelope.py --output regenerated/figures
```

The verifier checks SHA-256 values and dimensions, reconstructs the primary averages from the split and duration tables, and rechecks relative changes. It also verifies model pairing for PCR, the order constraints, the upper limits on gains, the first-order optimality condition and the lower bound for each tail of the fitted quadratic. It does not reconstruct sequence-level bootstrap intervals. Recreating those intervals requires the raw data and a rerun.

`check_gain_limits.py` checks the sharp bounds for each gain, the stopping depth and the example where clipping the ordered solution loses the entire reduction. It tests 2048 generated problems under two sets of condition weights. The final step compares the fitted and clipped profiles from aggregate coefficients. The clipping comparison is descriptive and concerns the calibration objective only. It does not require making new predictions. Use `--synthetic-only` to skip reading aggregate results.

Files in `fractional_motion_repair/results/revision` have the prefix `boundary_`.

| File ending | Contents |
|---|---|
| inputs.json | Aggregate dimensions, split sizes, window counts and cache fingerprints |
| scores.csv | Per-condition and task means, including numbers of sequences supporting each depth range |
| effects.csv | Paired contrasts of MBC with named comparators and conditional AIST++ bootstrap intervals |
| splits.csv | Split, seed and task means. The interpolation methods each have seed 0 |
| transfer.csv | Counts of increases, ties and decreases relative to the original in each split, seed, task and region comparison |
| reconstruction.json | Independent reconstruction of score tables, calibration optimizers and grouped interval endpoints on the data host |
| fits.csv | Predictor identity, selected epoch, first gain, support, velocity coefficient and improvement bounds |
| profiles.csv | Gains, caps, pooled quadratic and linear terms for depths 1 through 127 |
| diagnostics.csv | Independent replay of the seven gain profiles on calibration windows |
| stopping.json | Reconstructed stopping epochs and checkpoint hashes for LaFAN1 models and the adapted PCR network |
| training.csv | Training summaries for the LaFAN1 rotations |
| training_archive.json | Archived AIST++ training provenance, selected epochs and checkpoint hashes for the 60 fixed predictors |
| timing.csv | Paired timing experiment in milliseconds per 32 windows |
| pcr_training.csv and pcr_effects.csv | Matched comparison with the adapted PCR-SAITS model |
| manifest.json, diagnostics_manifest.json and pcr_manifest.json | Content hashes and provenance for each computation |
| implementation_checks.json, theory_checks.json and fixed_field_checks.json | Synthetic checks of extremal examples, ordered optimization and transport |
| paired_length_checks.json and metric_checks.json | Synthetic checks of both known lengths, the scoring code and invariance |
| shift_law_checks.json | Upper bound and extremal examples with a fixed marginal distribution of proposed shifts |
| gain_checks.json | Verification of the support and gain bounds, including the cost of clipping after pooling |
| joint_checks.json | Exact envelope when the baseline error and the shift marginal are retained together |
| portable_checks.json | Synthetic agreement of the standalone and research implementations |

For each LaFAN1 subject and imputer, the positional reduction uses means pooled across the three seeds. The bracketed minimum and maximum come from paired reductions for each seed separately. They describe training variation. None of the fits are dropped. The transfer counts use a tolerance of 1e−11 in the original normalized units. A positive change in raw error counts as an increase. The all_depth_bins rows sum the six separate distance ranges, excluding junctions. Units reuse trajectories and are descriptive. They are not independent observations. Each task includes sequences with support in every constituent duration.

The verification command also reports the size of regional increases as a percentage of the matching original error. This descriptive calculation uses the split tables and shows how MBC performed in the same comparisons. It does not alter calibration or the threshold for counting losses. The interior check sums the two lower bounds from depths 2 and 17 onward, retaining the original weights and dividing by the full baseline calibration error. It matches the gain at depth 17 to both task-level observations for the same fit.

The numerical CSV files contain decimal values without paper rounding. A positive percentage is a reduction. `monotone` identifies MBC, `ordered` removes the stratum caps, and `observed_bridge` interpolates discrepancies at the visible anchors before overwriting the network output. L and W use the durations listed in the accompanying protocol. Errors within each dataset are in the units defined in the manuscript. A blank estimate or interval denotes unavailable support or a quantity excluded by design. The figure code uses medians and interquartile ranges across fits for the gain curves. Depth-wise reductions use their own supports and denominators and should not be added to recover the overall percentage.

## 3. Test the implementation

Use a dedicated environment. The training system ran Python 3.12.3 with PyTorch 2.6.0+cu124, NumPy 2.5.4, SciPy 1.18.1 and PyPOTS 1.5. Install PyTorch for the intended hardware first. The theory and regression checks work on CPU. The synthetic pipeline also checks package versions and uses the same code paths that record training, freeze the fits, score the ten masks and replay the calibration examples. It takes a single epoch on generated sinusoids and cannot be used as motion evidence.

```sh
SRC=fractional_motion_repair/src
python "$SRC/check_boundary_correction.py"
python "$SRC/check_boundary_theory.py"
python fractional_motion_repair/reproduction/boundary/check_fixed_fields.py
python fractional_motion_repair/reproduction/boundary/check_paired_lengths.py
python fractional_motion_repair/reproduction/boundary/check_metrics.py
python fractional_motion_repair/reproduction/boundary/check_portable.py
python fractional_motion_repair/reproduction/boundary/check_shift_law.py
python fractional_motion_repair/reproduction/boundary/check_joint_information.py
python "$SRC/reproduce_boundary.py" --smoke
```

The first script enumerates candidate partitions for small bounded regressions and all 512 binary masks of a nine-frame sequence. The second checks extremal moment constructions, tail bounds and a linear-programming comparison. The third checks the two fixed-field constructions in 2048 generated cases. The fourth checks the paired-length envelope, angular feasibility and pairwise optimality in 512 generated cases. This optional envelope plays no role in fitting. The fifth computes all 11 metrics independently on both skeletons. It checks sequence weights, rigid changes of coordinates and invariance to unused inputs. The sixth compares the standalone NumPy implementation with the research pipeline on 16 fitted profiles and 512 different visibility masks. The seventh checks the marginal-distribution envelope on 2048 vector examples and 128 linear programs. Each linear program optimizes the weights assigned to error vectors at three fixed shifts, preserving their marginal masses. The eighth checks the joint envelope with a fixed baseline error on another 2048 examples and 128 finite programs, including the change in the positive zero and the limiting witnesses. The finite sets of allowed errors need not attain a supremum taken over unbounded errors. Small floating-point differences are expected.

## 4. Refit and evaluate independently

A full run needs CUDA, local working space, and the providers' original data. Two RTX A6000 devices ran separate partitions in the reported experiments. The commands below process partitions serially on one visible GPU. When using two devices, give each process a disjoint list of zero-based AIST++ folds or one-based LaFAN1 subjects via `--folds`. Wait for all core results before aggregation. Use an empty run directory and keep its absolute path fixed. Do not launch competing writers for the same partition.

1. Review the [AIST Dance Video Database terms](https://aistdancedb.ongaaccel.jp/terms_of_use/) and complete the provider’s application before using the data. Obtain the AIST++ annotations from [the project](https://google.github.io/aistplusplus_dataset/). Keep the 3D keypoint pickle files, the original 2D archive and the supplied ignore list. Load pickle files only from the trusted provider. The cache builder checks the accompanying 2D data. The study consumes only the normalized 3D positions and metadata.
2. Obtain the pinned [LaFAN1 archive](https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/94084601bacdf9cc3764b5c73daaeccae6035fac/lafan1/lafan1.zip) under [Ubisoft's terms](https://github.com/ubisoft/ubisoft-laforge-animation-dataset). Its SHA-256 is `ea918082b500a5d158e9d3aa39039df04cd42e25f5c02fe8f7e88e8e9365a977`. Use the ZIP directly. The builder reads motion only for subjects 1–4.
3. Set `AIST3D`, `AIST2D`, `IGNORE` and `LAFANZIP` to the four local paths. In a Bash shell run the following commands.

```bash
set -eu
SRC=fractional_motion_repair/src
RUN="$PWD/refit"
mkdir -p "$RUN/packages" "$RUN/tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TMPDIR="$RUN/tmp" PYTHONDONTWRITEBYTECODE=1
python "$SRC/build_raw_cache.py" --raw-3d-dir "$AIST3D" --keypoints2d-zip "$AIST2D" --output-dir "$RUN/aist-cache"
python "$SRC/build_lafan1_cache.py" --archive "$LAFANZIP" --output-dir "$RUN/lafan-cache"
python fractional_motion_repair/reproduction/boundary/check_cache.py --aist "$RUN/aist-cache" --lafan "$RUN/lafan-cache" --output "$RUN/boundary_inputs.json"
aist=(--dataset aist --cache "$RUN/aist-cache" --ignore-list "$IGNORE" --runs "$RUN")
lafan=(--dataset lafan --cache "$RUN/lafan-cache" --runs "$RUN")
python "$SRC/reproduce_boundary.py" "${aist[@]}" --stage core
python "$SRC/reproduce_boundary.py" "${lafan[@]}" --stage core
python "$SRC/aggregate_boundary.py" --runs "$RUN" --output "$RUN/publication"
python "$SRC/reproduce_boundary.py" "${aist[@]}" --stage diagnostics
python "$SRC/reproduce_boundary.py" "${lafan[@]}" --stage diagnostics
python "$SRC/boundary_diagnostics.py" --runs "$RUN" --publish "$RUN/verified"
python -m pip download --only-binary=:all: --no-deps --dest "$RUN/packages" pcrsaits==1.1.0
python "$SRC/reproduce_boundary.py" "${aist[@]}" --stage pcr --wheel "$RUN/packages/pcrsaits-1.1.0-py3-none-any.whl"
python "$SRC/aggregate_pcr.py" --runs "$RUN" --output "$RUN/secondary"
KIT=fractional_motion_repair/reproduction/boundary
python "$KIT/check_transfer.py" --data "$RUN/publication" --output "$RUN/publication/boundary_transfer.csv"
python "$KIT/check_run_tables.py" --runs "$RUN" --output "$RUN/publication/boundary_reconstruction.json"
python "$KIT/check_stopping.py" --runs "$RUN" --output "$RUN/publication/boundary_stopping.json"
mkdir "$RUN/combined"
cp "$RUN"/{publication,verified,secondary}/boundary_* "$RUN/combined/"
python fractional_motion_repair/reproduction/boundary/render_results.py --data "$RUN/combined" --output "$RUN/typeset"
```

The cache check summarizes the normalized data before training. It counts only AIST++ sequences retained in the five evaluation partitions and rejects any LaFAN1 cache other than the four-subject development roster. The three final checks read completed outputs. The first recomputes changes from paired split rows. The second uses NumPy to reconstruct the position and motion-quality tables from per-sequence sums and counts. It repeats sampled groups directly to verify the bootstrap limits, checks gain profiles against extrema over contiguous intervals and saves only summaries and hashes. It can also run with `--primary-only` before the PCR comparison or `--fits-only aist` after all AIST++ calibration profiles are frozen. The third check replays checkpoint selection and stopping decisions from the histories and verifies the corresponding hashes. Sequence data stay on the data host.

These commands use the independent-refit entry point. It retrains the AIST++ networks, which were already available as frozen checkpoints in the original computation. It also rebuilds the LaFAN1 predictors. It checks the supplied fold manifests and data provenance, records the local device and input hashes, and labels the run `independent_refit`. It injects the locally trained models into the same fitting and scoring functions. The original archive entry points in `boundary_experiment.py`, `boundary_diagnostics.py` and `boundary_pcr.py` retain checks for the original environment and are provided for inspection. The development-record hashes are listed in `PROTOCOL.md`. Independent refitting can change the selected epoch, the weights and the exact numbers. Runtime and bitwise identity depend on hardware and software.

Inspect an incomplete transaction before retrying. A complete calibration or evaluation with matching inputs can be reused. Incomplete training folders and incomplete evaluation intents intentionally stop automatic reuse. Preserve those records and use a new directory for an independent attempt.

## Data and software availability

The original software notice is included in `fractional_motion_repair/LICENSE` in the extracted archive. Dataset terms remain separate. For a repository checkout, the notice is in the root of the research code directory.

The archive supplies source, checksums, split membership, aggregate results and figures. Obtain the datasets directly under the providers' conditions. No motion samples, trained parameters, per-sequence predictions or third-party wheels are distributed. PCR-SAITS is obtained separately from [PyPI](https://pypi.org/project/pcrsaits/1.1.0/) and its wheel is checked before import.
