"""Reconstruct the reported scores from completed run receipts on the data host.

Uses no training modules or primary aggregation code. Sequence identities and
individual scores are used only in memory. The saved record contains counts,
maximum discrepancies and content digests. The bootstrap repeats entire groups
by index and sums them directly, independent of the count-matrix implementation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


METRICS = ("mpjpe", "junction", "velocity", "acceleration", "bone", "depth_1", "depth_2",
           "depth_3_4", "depth_5_8", "depth_9_16", "depth_17_plus")
GROUPS = {"L": ("limb60", "limb72", "limb84", "limb96"), "W": ("temporal32", "temporal48")}
SEEDS = (20261201, 20261202, 20261203)
CONDITIONS = ("limb24","limb36","limb48",*GROUPS["L"],*GROUPS["W"],"mixed")


def need(truth, info):
    if not truth:
        raise ValueError(info)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(root, manifest, stem):
    path = root/f"boundary_{stem}.csv"
    meta = manifest["tables"][path.name]
    need(sha(path) == meta["sha256"], "Table was changed")
    with path.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    need(len(rows) == meta["rows"], "Table length changed")
    return rows


class Checks:
    def __init__(self):
        self.calls = self.empty = self.intervals = self.pairs = 0
        self.largest = self.interval_gap = self.pcr_gap = 0.

    def compare(self, reference, observed, name, *, interval=False):
        self.calls += 1
        if reference == "":
            need(np.isnan(observed), f"Missing published value in {name}")
            self.empty += 1
        else:
            diff = abs(float(reference)-float(observed))
            if interval:
                self.intervals += 1
                self.interval_gap = max(diff, self.interval_gap)
            else:
                self.largest = max(diff, self.largest)
            need(diff <= (5e-9 if interval else 1e-10), (name, reference, observed))

    def means(self, row, values, check_support):
        need(len(values) == int(row["n"]), "Wrong sample count")
        for i,k in enumerate(METRICS):
            vals = values[:, i]
            live = vals[np.isfinite(vals)]
            if check_support and i >= 5:
                need(len(live) == int(row[k+"_n"]), "Depth support mismatch")
            self.compare(row[k], live.mean() if live.size else np.nan, k)

    def pair(self, row, before, after, draws):
        need(len(before) == len(after) == int(row["n"]), "Wrong paired sample size")
        need(np.count_nonzero(after < before) == int(row["improved_sequences"]),
             ("Different paired count", row["arm"], row["metric"], row["scope"]))
        a, b = before.mean(), after.mean()
        for k,v in [("baseline", a), ("corrected", b), ("absolute_gain", a-b),
                    ("percent_gain", (1-b/a)*100)]:
            self.compare(row[k], v, k)
        if draws is None:
            need(row["lower"] == row["upper"] == "", "Unexpected interval")
        else:
            low, high = np.quantile(100*(1-draws[1]/draws[0]), [.025, .975])
            self.compare(row["lower"], low, "lower", interval=True)
            self.compare(row["upper"], high, "upper", interval=True)
        self.pairs += 1


def sum_groups(names, lookup):
    """Unstratified draws over group IDs, retaining each occurrence of the group."""
    assignment = {}
    for i,name in enumerate(names):
        fields = name.split("_")
        choreography = next((v for v in fields if v.startswith("ch") and v[2:].isdigit()), name)
        assignment.setdefault(fields[0]+"_"+choreography, []).append(i)
    need(len(assignment) == 197, "Unexpected number of clusters")
    labels = sorted(lookup)
    raw = np.column_stack([lookup[k] for k in labels])
    grouped = np.array([raw[assignment[k]].sum(axis=0) for k in sorted(assignment)])
    n = len(grouped)
    draws = np.random.default_rng(20261114).choice(n, size=(10000, n), replace=True)
    sums = np.empty((len(draws), len(labels)))
    for first in range(0, len(draws), 64):
        idx = draws[first:first+64]
        sums[first:first+len(idx)] = grouped[idx].sum(axis=1)
    return {k:v for k,v in zip(labels, sums.T, strict=True)}


def pools(raw):
    """Combine the three seeds, then require support in each duration."""
    grouped = {}
    for (model, arm, condition, seed), values in raw.items():
        grouped.setdefault((model, arm, condition), {})[seed] = values
    averaged = {}
    for key, seeds in grouped.items():
        expected = (0,) if key[0] == "interpolation" else SEEDS
        need(set(seeds) == set(expected), "Unexpected set of seeds")
        averaged[key] = sum(seeds[k] for k in expected)/len(expected)
    for model, arm in {(k[0], k[1]) for k in averaged}:
        for scope, conditions in GROUPS.items():
            averaged[model,arm,scope] = sum(averaged[model,arm,c] for c in conditions)/len(conditions)
    return averaged


def compare_effects(checked, tables, names, pooled, clustered):
    for scope in GROUPS:
        vectors = {(m,a,k):v[:,i] for (m,a,c),v in pooled.items() if c == scope
                   for i,k in enumerate(METRICS[:5])}
        draws = sum_groups(names, vectors) if clustered else {}
        for row in tables:
            if row["scope"] != scope:
                continue
            before = row["comparator"],row["arm"],row["metric"]
            after = row["backbone"],"monotone",row["metric"]
            pair = (draws[before], draws[after]) if clustered else None
            checked.pair(row, vectors[before], vectors[after], pair)


def by_fold(root, dataset, f, manifest):
    folder = root/dataset/f"fold{f}"
    done = folder/"complete.json"
    frozen = folder/"frozen.json"
    need(sha(done) == manifest["complete_sha256"] and sha(frozen) == manifest["freeze_sha256"],
         "Mismatched completed split")
    need(read(done)["freeze"]["sha256"] == sha(frozen), "Different frozen file")
    paths = manifest["results_sha256"]
    need(set(paths) == set(read(done)["results"]), "Missing split output")
    roster = counts = None
    values = {}
    for key, digest in sorted(paths.items()):
        file = folder/"evaluation"/(key+".json")
        need(sha(file) == digest, "Run record has changed")
        obj = read(file)
        need(obj["freeze_sha256"] == sha(frozen), "Result tied to wrong freeze")
        need(obj["grid"] == manifest["evaluation"], "Evaluation roster changed")
        method, seed = obj["method"], obj["seed"]
        need(f"{method}-{seed}" == key and len(obj["cells"])==10, "Wrong model or masks")
        for j,cell in enumerate(obj["cells"]):
            names = cell["names"]
            if roster is None:
                roster = names
                counts = {}
            need(names == roster and tuple(cell["metrics"]) == METRICS, "Unpaired roster or metric")
            cond = cell["condition"]
            need(cond == CONDITIONS[j], "Mask order")
            denom = np.asarray(cell["support"])
            need(np.array_equal(counts.setdefault(cond,denom),denom), "Support changed across methods")
            need((denom[:,:5] > 0).all() and denom[:,0].sum() == obj["grid"]["windows"], "Empty support")
            for ai, arm in enumerate(cell["arms"]):
                numer = np.array([row[ai] for row in cell["totals"]],dtype=float)
                need(numer.shape == denom.shape and np.isfinite(numer).all() and np.all(numer>=0),
                     "Invalid numerators")
                values[method,arm,cond,seed] = numer/np.where(denom > 0, denom, np.nan)
    need(len(roster) == len(set(roster)) and
         hashlib.sha256("\n".join(roster).encode()).hexdigest() == manifest["evaluation"]["roster_sha256"],
         "Invalid roster identity")
    return roster, values


def interval_solution(a, b, caps):
    """Numerical cross-check using extrema of bounded interval minimizers."""
    n = len(a)
    if not n:
        return np.array([])
    levels = np.full((n,n), -np.inf)
    for i in range(n):
        mean = np.cumsum(b[i:])/(2*np.cumsum(a[i:]))
        levels[i,i:] = np.clip(mean,0,np.minimum.accumulate(caps[i:]))
    right = np.maximum.accumulate(levels[:,::-1],axis=1)[:,::-1]
    return np.array([right[:i+1,i].min() for i in range(n)])


def verify_profiles(root, data):
    """Rebuild all bounds and solve using all contiguous interval levels."""
    folds = range(5) if data == "aist" else range(1,5)
    stats, groups = {}, {}
    def collect(k, value):
        stats.setdefault(k,[]).append(float(value))
    for f in folds:
        directory = root/data/f"fold{f}"
        entries = read(directory/"frozen.json")["calibrations"]
        need(len(entries)==(12 if data=="aist" else 6), "Incomplete profile set")
        for key, entry in entries.items():
            file = directory/"calibration"/(key+".json")
            need(sha(file)==entry["sha256"], "Profile changed since it was frozen")
            record=read(file)
            fit = record["fit"]
            tensor = np.asarray(fit["protected"])
            observed = np.asarray(fit["changes"])
            w = np.asarray(fit["curves"]["monotone"])
            need(tensor.shape == (6,2,2,128) and observed.shape == (6,2,128) and
                 w.shape==(128,) and w[0] == 0, "Unexpected coefficient axes")
            def combine(v):
                return (v[:4,0].mean(axis=0)+v[4:,0].mean(axis=0))*.5
            obj = combine(tensor)
            np.testing.assert_allclose(obj,fit["objective"],rtol=1e-12,atol=1e-13)
            a,b = tensor[:,:,0,:],tensor[:,:,1,:]
            top = np.ones_like(a)
            np.divide(b,a,out=top,where=a!=0)
            top[b<0] = 0
            caps = np.clip(top.min(axis=(0,1)),0,1)
            stop = next((j for j in range(1,len(w)) if obj[0,j] == 0), len(w))
            caps[0] = 0
            caps[stop:] = 0
            np.testing.assert_allclose(caps,fit["curves"]["caps"],rtol=0,atol=1e-13)
            alternative = np.zeros_like(w)
            alternative[1:stop] = interval_solution(obj[0,1:stop], obj[1,1:stop],caps[1:stop])
            gap = np.max(np.abs(w-alternative))
            upper = (a*w-b)*w
            need(gap<1e-10 and (w>=0).all() and (w<=caps+1e-12).all() and
                 (np.diff(w[1:])<=1e-12).all(), "Wrong optimizer")
            need((observed<=upper+1e-11).all() and upper.max()<=1e-11, "Stratum increase")
            gain = -combine(observed)
            two = -combine(upper)
            lower = obj[0]*w*w
            for start in range(1,128):
                need(gain[start:].sum()+1e-11>=two[start:].sum() and
                     two[start:].sum()+1e-11>=lower[start:].sum(), "Tail inequality")
            need(abs(fit["certified_reduction"]-lower.sum())<1e-11 and
                 abs(fit["observed_reduction"]-gain.sum())<1e-11, "Different calibration gain")
            collect("solver_difference",gap)
            collect("largest_increase",max(0.,observed.max()))
            collect("nonzero_depths",np.count_nonzero(w))
            collect("first_gain",w[1])
            collect("gain",gain.sum())
            collect("quadratic_guarantee",two.sum())
            collect("energy_guarantee",lower.sum())
            collect("eta",fit["velocity_factor"])
            collect("max_violation",max(0.,upper.max()))
            groups.setdefault(record["method"],[]).append(gain.sum())
    return {"profiles":len(stats["first_gain"]), "statistics_min_median_max":{
        k:[min(v),float(np.median(v)),max(v)] for k,v in stats.items()},
        "mean_calibration_gain_by_model":{k:float(np.mean(v)) for k,v in groups.items()}}


def run(root, *, with_pcr):
    pub = root/"publication"
    manifest_path = pub/"boundary_manifest.json"
    main = read(manifest_path)
    need(main["subject5_accessed"] is False and main["aist_bootstrap_seed"] == 20261114
         and main["aist_cluster_bootstraps"] == 10000, "Unexpected experiment")
    profiles = {k:verify_profiles(root,k) for k in ("aist","lafan")}
    checked = Checks()
    scores, split_rows, effects = (table(pub, main, k) for k in ("scores","splits","effects"))
    need((len(scores),len(split_rows),len(effects)) == (768,1716,800), "Incomplete primary data")
    sources = {"boundary_manifest.json":sha(manifest_path)}
    if with_pcr:
        sec = root/"secondary"
        pcr = read(sec/"boundary_pcr_manifest.json")
        sources["boundary_pcr_manifest.json"] = sha(sec/"boundary_pcr_manifest.json")
        results = {(r["fold"],r["seed"]):r["sha256"] for r in pcr["records"]}
        need(len(results) == 15, "Incomplete PCR archive")
    partitions = {(r["dataset"],r["fold"]):r for r in main["splits"]}
    need(len(partitions)==9, "Missing or duplicate partitions")
    split_count = score_count = 0
    for data, folds, expected in [("aist",range(5),1363),("lafan",range(1,5),64)]:
        names, all_scores, extra = [], {}, {}
        for f in folds:
            subset, raw = by_fold(root, data, f, partitions[data,f])
            names.extend(subset)
            for key, values in raw.items():
                all_scores.setdefault(key,[]).append(values)
            for row in split_rows:
                if row["dataset"] == data and int(row["fold"]) == f:
                    m, a, s = row["backbone"],row["arm"],int(row["seed"])
                    conditions = GROUPS[row["scope"]]
                    v = sum(raw[m,a,k,s] for k in conditions)/len(conditions)
                    checked.means(row,v,False)
                    split_count += 1
            if with_pcr and data == "aist":
                for seed in SEEDS:
                    path = root/"pcr"/f"fold{f}"/f"saits-{seed}-result.json"
                    need(sha(path) == results[f,seed], "PCR digest")
                    block = read(path)["result"]
                    need(block["names"] == subset and list(METRICS[:5]) == block["metrics"]
                         and tuple(block["conditions"]) == GROUPS["L"]+GROUPS["W"], "Wrong PCR pairing")
                    for j,cond in enumerate(block["conditions"]):
                        for i,a in enumerate(block["arms"]):
                            v = np.asarray(block["values"][j])[:,i,:]
                            if a in ("original","monotone"):
                                gap = float(np.abs(v-raw["saits",a,cond,seed][:,:5]).max())
                                need(gap < 1e-6, "Original imputation not matched")
                                checked.pcr_gap = max(checked.pcr_gap,gap)
                            extra.setdefault(("saits",a,cond,seed),[]).append(v)
        need(len(set(names)) == len(names) == expected, "Missing evaluation sequences")
        pooled = pools({key:np.concatenate(v,axis=0) for key,v in all_scores.items()})
        for row in scores:
            if row["dataset"] == data:
                v = pooled[row["backbone"],row["arm"],row["scope"]]
                checked.means(row,v,True)
                score_count += 1
        selected = [r for r in effects if r["dataset"]==data]
        compare_effects(checked, selected, names, pooled, data=="aist")
        print("Reconstructed",data,len(names),"sequences",len(selected),"contrasts",flush=True)
        if extra:
            pcr_scores = pools({k:np.concatenate(v,axis=0) for k,v in extra.items()})
            compare_effects(checked,table(sec,pcr,"pcr_effects"),names,pcr_scores,True)
    need((score_count,split_count)==(768,1716) and checked.pairs == 800+20*with_pcr,
         "Incomplete comparison")
    # Four AIST++ encoders, each against nine own variants, two interpolants
    # and three other original encoders, over two tasks and five metrics.
    need(checked.intervals == 2*(560+20*with_pcr), "Missing bootstrap limits")
    return {"role":"aggregate_reconstruction","with_pcr":with_pcr,"calibration_profiles":profiles,
            "script_sha256":sha(Path(__file__)),"manifest_sha256":sources,"scores":score_count,
            "split_rows":split_count,"pairs":checked.pairs,"quantile_endpoints":checked.intervals,
            "scalar_checks":checked.calls,"empty_scores":checked.empty,
            "largest_absolute_difference":float(checked.largest),
            "largest_interval_difference":float(checked.interval_gap),
            "max_sequence_pcr_pairing_difference":checked.pcr_gap if with_pcr else None,
            "bootstraps":10000,"seed":20261114,"group_count":197,"subject5_accessed":False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--primary-only",action="store_true")
    parser.add_argument("--fits-only",choices=("aist","lafan"))
    args = parser.parse_args()
    summary = (verify_profiles(args.runs,args.fits_only) if args.fits_only else
               run(args.runs,with_pcr=not args.primary_only))
    text = json.dumps(summary,indent=2,allow_nan=False)
    print(text)
    if args.output:
        with args.output.open("x",encoding="utf-8",newline="\n") as dst:
            dst.write(text+"\n")
