"""Matched PCR-SAITS adaptation, for the six single-gap conditions only.

The package is loaded from an unmodified, SHA-256 checked PyPI wheel. The
domain adaptation, batch size and holdout are specified in BoundaryComparison.md.
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from boundary_correction import correction_basis
from boundary_data import aist_inputs, frozen_predictor, require, setup_device
from boundary_evaluation import ARMS, METRICS, PRIMARY, WindowGrid, metrics, predict
from boundary_experiment import initialize_dependencies
from bridge_ablation import TRAINING_SEEDS
from kernel_test import digest, file_record, now, read_json, verify_file, write_json
from pilot import choreography_group, linear_interpolate, make_mask, seed_everything

WHEEL_SHA = "45b0454f61c255d458b1d1734d97f176a4fc18e7070036e9e7181da4cf3d9dbb"
ADDENDUM_SHA = "fa74912d2295ad700527d8e724d07362f0f399fda0c0e205147678955e430e77"
BATCH_SIZE = 16384


def load_pcr(wheel: Path):
    require(digest(wheel) == WHEEL_SHA, "Unrecognized PCR wheel")
    sys.path.insert(0, str(wheel.resolve()))
    import pcrsaits.model as vendor
    from pcrsaits.public import _PUBLIC_VARIANT
    require(Path(vendor.__file__).is_relative_to(wheel.resolve())
            and _PUBLIC_VARIANT == "pcrsaitsv14_no_seasonal_branch", "Wrong PCR source or variant")
    return vendor.PCRResidualNet


def features(original, masked, observed):
    """Vectorize the public PCR sensor features independently in each window."""
    missing = ~observed
    runs = missing[:, 0].int() + (observed[:, :-1] & missing[:, 1:]).sum(1)
    require((runs <= 1).all() and observed.any(dim=1).all(), "Expected a single bounded-length gap")
    local = linear_interpolate(masked.double(), observed[..., None]).float()[missing].flatten()
    base = original[missing].flatten().float()
    length = missing.sum(dim=1, keepdim=True).expand_as(missing)[missing]
    scaled = length.repeat_interleave(3).float().div(48.).clamp_max(1.)
    zero, one = torch.zeros_like(base), torch.ones_like(base)
    return torch.stack((base, local, zero, base - local, base, one, zero, scaled, zero, one), 1)


def validate_features():
    from pcrsaits.features import build_example_arrays, build_correction_rows
    gen = torch.Generator().manual_seed(836)
    count, worst = 0, 0.
    for condition in PRIMARY:
        truth = torch.randn(3, 128, 17, 3, generator=gen)
        q = torch.randn(truth.shape, generator=gen)
        mask = make_mask(len(q), 128, 17, condition, gen).bool()
        original = torch.where(mask, truth, q)
        masked = torch.where(mask, truth, 0.)
        fast = features(original, masked, mask[..., 0]).numpy()
        ref, deploy = [], []
        for j in range(len(q)):
            y = truth[j].reshape(128, -1).numpy()
            base = original[j].reshape(y.shape).numpy()
            missing = (~mask[j]).expand_as(q[j]).reshape(y.shape).numpy()
            visible = np.where(missing, np.nan, y)
            kwargs = dict(base_imputed_values=base, gap_len=missing * missing.sum(0),
                          feature_names=[f"PT08.motion{f}" for f in range(y.shape[1])],
                          use_local_branch=True, use_seasonal_branch=False, use_domain_tags=True)
            train = build_example_arrays(original_values=y, masked_values=visible, target_mask=missing, **kwargs)
            infer, coords = build_correction_rows(original_masked_values=visible, correction_mask=missing, **kwargs)
            np.testing.assert_array_equal(coords, np.argwhere(missing))
            np.testing.assert_array_equal(train[1], (y - base)[missing])
            ref.append(train[0])
            deploy.append(np.stack(infer))
        for expected in (np.concatenate(ref), np.concatenate(deploy)):
            np.testing.assert_allclose(fast, expected, rtol=0, atol=1e-6)
            worst = max(worst, float(np.abs(fast - expected).max()))
        count += len(fast)
    return dict(rows=count, max_error=worst)


@torch.no_grad()
def examples(grid, net):
    require(grid.calibration, "Use calibration examples only")
    labels = [choreography_group(name)[1] for name in grid.names]
    stop_groups = set(sorted(set(labels))[::5])
    stops = torch.tensor([key in stop_groups for key in labels], device=grid.target.device)
    pieces = []
    for condition in PRIMARY:
        for span, target, mask, observed in grid.samples(condition):
            inputs, q, _ = predict(net, target, mask, observed)
            rows = features(q, inputs, observed)
            response = (target - q)[~observed].flatten().float()
            flags = stops[grid.index[span]].repeat_interleave((~observed).sum((1, 2)) * 3)
            pieces.append(torch.cat((rows, response[:, None], flags[:, None].float()), dim=1))
    data = torch.cat(pieces)
    require(torch.isfinite(data).all(), "Invalid PCR feature")
    stop = data[:, -1].bool()
    require(0 < stop.sum() < len(stop), "No group holdout")
    return data[~stop, :-1], data[stop, :-1], len(stop_groups)


def fit(model, train, validation, *, epochs=100):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, state, history, selected = math.inf, None, [], 0

    def loss(batch):
        delta, mask = model(batch[:, :10], direct_residual=True)
        return F.smooth_l1_loss(delta * mask, batch[:, 10:11])

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train), device=train.device)
        for idx in order.split(BATCH_SIZE):
            opt.zero_grad(set_to_none=True)
            obj = loss(train[idx])
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            value = float(sum(loss(x).double() * len(x) for x in validation.split(BATCH_SIZE)) / len(validation))
        require(math.isfinite(value), "Nonfinite PCR validation loss")
        history.append(value)
        if value < best:
            best, selected, state = value, epoch, copy.deepcopy(model.state_dict())
        if epoch - selected >= 10:
            break
    model.load_state_dict(state)
    return history, selected


@torch.inference_mode()
def evaluate(grid, net, model, fit_info, reference):
    require(not grid.calibration and grid.evidence() == reference["grid"], "Mismatched evaluation stream")
    gains = torch.tensor(fit_info["curves"]["monotone"], dtype=torch.float64, device=grid.target.device)
    rows, worst = [], 0.
    for condition in PRIMARY:
        totals = np.zeros((len(grid.names), 3, len(METRICS)))
        support = np.zeros((len(grid.names), len(METRICS)), dtype=np.int64)
        for span, target, mask, observed in grid.samples(condition):
            inputs, q, _ = predict(net, target, mask, observed)
            x = features(q, inputs, observed)
            delta, active = model(x, direct_residual=True)
            pcr = q.clone()
            pcr[~observed] = (x[:, 0] + (delta * active).flatten()).reshape(-1, 3).double()
            depth, pos, vel = correction_basis(q, inputs, observed)
            mbc = q + gains[depth][..., None] * (pos + fit_info["velocity_factor"] * vel)
            values, counts = metrics(torch.stack([q, mbc, pcr]), target.double(), observed, depth)
            np.add.at(totals, grid.index[span], values.transpose(0, 1).cpu().numpy())
            np.add.at(support, grid.index[span], counts.cpu().numpy())
        ref = next(c for c in reference["cells"] if c["condition"] == condition)
        require(ref["names"] == grid.names and ref["metrics"] == list(METRICS)
                and ref["arms"] == list(ARMS) and np.array_equal(support, ref["support"]),
                "Different evaluation support")
        base = np.asarray(ref["totals"])[:, [ARMS.index("original"), ARMS.index("monotone")]]
        distance = np.abs(totals[:, :2] - base) / np.maximum(1, support[:, None])
        worst = max(worst, float(distance.max()))
        require(worst < 1e-6 and (support[:, :5] > 0).all(), "Failed matched prediction check")
        rows.append((totals[:, :, :5] / support[:, None, :5]).tolist())
    return {"conditions": list(PRIMARY), "names": grid.names, "metrics": METRICS[:5],
            "arms": ["original", "monotone", "pcr"], "values": rows, "max_mismatch": worst}


def run(args, fold, device, factory, feature_check):
    cache, split, archived = aist_inputs(args.input, fold)
    parent = args.runs / "aist" / f"fold{fold}"
    complete = read_json(parent / "complete.json")
    freeze = read_json(verify_file(complete["freeze"]))
    folder = args.runs / "pcr" / f"fold{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    training = WindowGrid(cache, split["val"], device, calibration=True)
    frozen = {}
    for seed in TRAINING_SEEDS:
        key = f"saits-{seed}"
        path = folder / (key + ".json")
        calibration = read_json(verify_file(freeze["calibrations"][key]))
        require(calibration["grid"] == training.evidence(), "Different calibration inputs")
        binding = {"fold": fold, "seed": seed, "base_sha256": calibration["checkpoint_sha256"],
                   "calibration_sha256": freeze["calibrations"][key]["sha256"], "pcr_wheel": WHEEL_SHA,
                   "script_sha256": digest(Path(__file__)), "plan_sha256": ADDENDUM_SHA,
                   "feature_check": feature_check}
        if path.exists():
            require(read_json(path)["binding"] == binding, "PCR changed on resume")
        else:
            before = time.perf_counter()
            seed_everything(seed)
            net, sha, _ = frozen_predictor("saits", seed, fold, device, parent, archived)
            require(sha == binding["base_sha256"], "Unmatched source checkpoint")
            samples, holdout, groups = examples(training, net)
            seed_everything(seed)
            model = factory(10).to(device)
            history, epoch = fit(model, samples, holdout)
            weights = folder / (key + ".pt")
            torch.save(model.state_dict(), weights)
            write_json(path, {"binding": binding, "train_rows": len(samples), "holdout_rows": len(holdout),
                              "holdout_groups": groups, "history": history, "epoch": epoch,
                              "parameters": sum(p.numel() for p in model.parameters()),
                              "seconds": time.perf_counter() - before, "weights": file_record(weights),
                              "completed": now()}, exclusive=True)
            print(now(), "PCR fitted", fold, seed, epoch, len(history), flush=True)
            del samples, holdout, net, model
        frozen[key] = file_record(path)
    del training
    target = folder / "frozen.json"
    if not target.exists():
        write_json(target, {"fits": frozen}, exclusive=True)
    require(read_json(target)["fits"] == frozen, "PCR freeze changed")
    grid = WindowGrid(cache, split["test"], device, calibration=False)
    for seed in TRAINING_SEEDS:
        key = f"saits-{seed}"
        path = folder / (key + "-result.json")
        if path.exists():
            require(read_json(path)["freeze"] == digest(target), "PCR evaluation changed")
            continue
        record = read_json(verify_file(frozen[key]))
        seed_everything(seed)
        net, sha, _ = frozen_predictor("saits", seed, fold, device, parent, archived)
        require(sha == record["binding"]["base_sha256"], "Different backbone on evaluation")
        model = factory(10).to(device)
        model.load_state_dict(torch.load(verify_file(record["weights"]), map_location=device, weights_only=True))
        model.eval()
        calibration = read_json(verify_file(freeze["calibrations"][key]))
        reference = read_json(verify_file(complete["results"][key]))
        write_json(folder / (key + ".intent.json"), {"freeze": digest(target), "start": now()}, exclusive=True)
        result = evaluate(grid, net, model, calibration["fit"], reference)
        write_json(path, {"result": result, "freeze": digest(target), "completed": now()}, exclusive=True)
        print(now(), "PCR verified", fold, seed, result["max_mismatch"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--check-only", action="store_true")
    options = parser.parse_args()
    require(digest(options.plan) == ADDENDUM_SHA, "PCR study plan changed")
    initialize_dependencies(options.runs / "pcr-cache")
    network = load_pcr(options.wheel)
    test = validate_features()
    print("PCR agreement with released train/deploy features", test, flush=True)
    if not options.check_only:
        require(options.input and options.folds and set(options.folds) <= set(range(5)), "Missing PCR inputs")
        hardware = setup_device()
        for split_id in options.folds:
            run(options, split_id, hardware, network, test)
