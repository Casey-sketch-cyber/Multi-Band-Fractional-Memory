"""Create standalone archives for journal upload from the reviewed source tree.

The code-only mode builds a dependency check package without any real score
tables. It is for local verification and cannot produce a submission archive.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "fractional_motion_repair"
SOURCE = RESEARCH / "src"
ART = RESEARCH / "figures/boundary"
KIT = RESEARCH / "reproduction/boundary"
RESULTS = RESEARCH / "results/revision"
PAPER = ROOT / "submission_mathematics"
MODULES = ("boundary_experiment", "boundary_pcr", "boundary_diagnostics", "check_boundary_theory",
           "check_boundary_correction", "aggregate_boundary", "aggregate_pcr", "build_lafan1_cache",
           "build_raw_cache", "reproduce_boundary")
FIGURES = ("mechanism", "envelope", "gains", "depth")
CSV_NAMES = ("scores", "effects", "splits", "fits", "profiles", "timing", "training",
             "diagnostics", "pcr_training", "pcr_effects", "transfer")
JSON_NAMES = ("manifest", "diagnostics_manifest", "pcr_manifest", "implementation_checks",
              "theory_checks", "fixed_field_checks", "paired_length_checks", "metric_checks", "training_archive",
              "reconstruction", "portable_checks", "inputs", "shift_law_checks", "joint_checks",
              "stopping", "gain_checks")
DRAFT = re.compile(r"\\todo\b|NEEDS EVIDENCE|SYNTHETIC LAYOUT ONLY|\\textcolor\{red\}|TBD\b|FIXME")
FORBIDDEN = re.compile(rb"(?i)(?:-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|"
                       rb"gh[pousr]_[A-Za-z0-9_]{25,}|/mnt/[de]/projects/|[A-Z]:[\\/]CodexData[\\/]|"
                       rb"UserKnownHostsFile=|HostKeyAlias=|(?:\d{1,3}\.){3}\d{1,3}:\d{2,5}\b)")


def require(truth, msg):
    if not truth:
        raise ValueError(msg)


def source_closure():
    local = {p.stem for p in SOURCE.glob("*.py")}
    included = set()
    todo = list(MODULES)
    while todo:
        name = todo.pop()
        if name in included:
            continue
        included.add(name)
        node = ast.parse((SOURCE / (name + ".py")).read_text(encoding="utf-8-sig"))
        for n in ast.walk(node):
            names = []
            if isinstance(n, ast.ImportFrom):
                names = [n.module or ""]
            elif isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            todo.extend(k.split(".")[0] for k in names if k.split(".")[0] in local)
    return [SOURCE / f"{m}.py" for m in sorted(included)]


def package(dest, payload, *, checksums=True):
    entries = {}
    for name, path in sorted(payload.items()):
        require(".." not in Path(name).parts and not Path(name).is_absolute() and "\\" not in name, name)
        require(path.is_file() and not path.is_symlink() and path.stat().st_size > 0, name)
        allowed = {".tex", ".cls", ".bst", ".sty", ".bib", ".bbl", ".png", ".eps", ".pdf", ".svg",
                   ".pptx", ".py", ".md", ".json", ".csv", ".txt"}
        require(path == RESEARCH / "LICENSE" or path.suffix.lower() in allowed, name)
        data = path.read_bytes()
        if path.suffix.lower() in {".tex", ".bib", ".bbl", ".py", ".json", ".csv", ".md", ".txt", ".svg"}:
            require(not FORBIDDEN.search(data), "Check local identifiers in " + name)
        if path.suffix.lower() in {".tex", ".bib", ".bbl"} and not name.startswith("Definitions/"):
            require(not DRAFT.search(data.decode("utf-8")), "Draft marker in " + name)
        entries[name] = data
    if checksums:
        entries["SHA256SUMS.txt"] = "".join(
            f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in entries.items()
        ).encode("utf-8")
    with zipfile.ZipFile(dest, "w") as archive:
        for name, data in entries.items():
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 15, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            info.create_system = 3
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(dest) as archive:
        require(archive.testzip() is None and set(archive.namelist()) == set(entries), dest)
        for name, data in entries.items():
            require(archive.read(name) == data, name)
    print(dest.name, len(entries), "files", dest.stat().st_size, "bytes")


def supplement(dest, code_only):
    files = source_closure() + [KIT / name for name in
                               ("PROTOCOL.md", "example.py", "check_fixed_fields.py", "check_paired_lengths.py",
                                "check_metrics.py", "verify_tables.py", "render_results.py",
                                "check_transfer.py", "check_run_tables.py", "numpy_mbc.py", "check_portable.py",
                                "check_cache.py", "check_shift_law.py", "check_joint_information.py",
                                "check_stopping.py", "check_gain_limits.py")]
    files.extend([ART / "plot_envelope.py", *(RESULTS / f"splits/primary/fold{f}.json" for f in range(5))])
    if not code_only:
        files.extend(RESULTS / f"boundary_{n}.csv" for n in CSV_NAMES)
        files.extend(RESULTS / f"boundary_{n}.json" for n in JSON_NAMES)
    payload = {p.relative_to(ROOT).as_posix(): p for p in files}
    payload["README.md"] = KIT / "README.md"
    payload["fractional_motion_repair/LICENSE"] = RESEARCH / "LICENSE"
    payload["fractional_motion_repair/figures/boundary/mbc_mechanism.svg"] = PAPER / "figures/mbc_mechanism.svg"
    package(dest / ("Code_Check_Only.zip" if code_only else "Supplementary_Materials.zip"), payload)


def citation_order(path):
    """The numeric MDPI style numbers references by first use, including nested tables."""
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"(?<!\\)%[^\n]*", "", text)
    for match in re.finditer(r"\\input\{(sections/[\w_]+)\}|\\cite\{([^}]+)\}", text):
        include, keys = match.groups()
        if include:
            yield from citation_order(PAPER / (include + ".tex"))
        else:
            yield from (key.strip() for key in keys.split(","))


def manuscript(dest, compiled):
    files = [PAPER / "manuscript.tex", PAPER / "references.bib"]
    todo = [files[0]]
    while todo:
        f = todo.pop()
        source = f.read_text(encoding="utf-8")
        for inc in re.findall(r"\\input\{(sections/[\w_]+)\}", source):
            path = PAPER / (inc + ".tex")
            if path not in files:
                files.append(path)
                todo.append(path)
    files.extend(sorted((PAPER / "Definitions").glob("*.*")))
    for fig in FIGURES:
        files.append(PAPER / f"figures/mbc_{fig}.pdf")
    payload = {p.relative_to(PAPER).as_posix(): p for p in files}
    for name, file in payload.items():
        require(file.read_bytes() == (compiled / name).read_bytes(), "Stale build input " + name)
    log = (compiled / "manuscript.log").read_text(encoding="utf8", errors="replace")
    reject = ("Overfull", "There were undefined", "undefined references", "multiply defined",
              "Missing character:", "Rerun to get", "pdfTeX warning (dest)", "destination with the same identifier")
    require("Output written on manuscript.pdf" in log and not any(k in log for k in reject),
            "Review the typesetting log")
    bibliography = compiled / "manuscript.bbl"
    entries = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^{}]+)\}", bibliography.read_text(encoding="utf8"))
    ordered_keys = list(dict.fromkeys(citation_order(PAPER / "manuscript.tex")))
    citations = set(ordered_keys)
    database = set(re.findall(r"@\w+\{([^,\s]+),", (PAPER / "references.bib").read_text(encoding="utf8")))
    require(database == citations == set(entries) and len(entries) == len(database),
            f"References differ. Missing {database-set(entries)}, unused {database-citations}")
    require(entries == ordered_keys, "Stale BBL order. Rerun BibTeX and compile the manuscript twice.")
    payload["manuscript.bbl"] = bibliography
    package(dest / "Mathematics_LaTeX.zip", payload, checksums=False)
    graphics = {f"Figure_{i}_{name}.{ext}": PAPER / f"figures/mbc_{name}.{ext}"
                for i, name in enumerate(FIGURES, 1) for ext in ("pdf", "png")}
    graphics.update({f"Figure_1_mechanism.{ext}": PAPER / f"figures/mbc_mechanism.{ext}" for ext in ("pptx", "svg")})
    package(dest / "Figures.zip", graphics)
    pdf = compiled / "manuscript.pdf"
    require(pdf.read_bytes()[:5] == b"%PDF-", "Invalid manuscript PDF")
    (dest / "Mathematics_Manuscript.pdf").write_bytes(pdf.read_bytes())
    print("References verified", len(entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compiled", type=Path)
    parser.add_argument("--code-only", action="store_true")
    args = parser.parse_args()
    if not args.code_only and args.compiled is None:
        parser.error("Provide --compiled or --code-only")
    args.out.mkdir(parents=True, exist_ok=True)
    supplement(args.out, args.code_only)
    if not args.code_only:
        manuscript(args.out, args.compiled)
