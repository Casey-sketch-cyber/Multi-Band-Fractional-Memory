# Mathematics submission files

The current source uses the [MDPI ACS LaTeX distribution](https://www.mdpi.com/authors/latex). The official archive was downloaded on 15 December 2026 from [MDPI](https://res.mdpi.com/data/MDPI_template_ACS.zip?v=20260911). SHA-256 of the downloaded archive is `de5e6c4b0f9c815c873912566f05a1177ad3333f3ae652bdf5a82ada7871133b`. Its class declares version 7.0a dated 15 December 2026. The ten files in its Definitions directory are preserved verbatim. The PDF rendering of the identical EPS logo, already held by the project, avoids requiring an EPS converter.

Use the submit option and numeric citations. The manuscript preamble suppresses the placeholder DOI in the submission copy and gives appendix anchors distinct names. For top floats the preamble also disables the automatic negative skip after a table in class 7.0a. Repeated skips in the submission source can otherwise make consecutive lines overlap. The appendix tables use fixed placement and end before the references. The publisher class and its bibliography style have not been patched on disk.

Run the following in this directory with a writable build cache.

```text
pdflatex -interaction=nonstopmode -halt-on-error manuscript
bibtex manuscript
pdflatex -interaction=nonstopmode -halt-on-error manuscript
pdflatex -interaction=nonstopmode -halt-on-error manuscript
```

XeLaTeX with BibTeX works with the same source and is an alternative on Windows. The local pdfTeX 1.40.29 build also crashed on the publisher's unmodified template. The checked Windows build uses pdfTeX 1.40.28 with regenerated formats. The failure appears specific to that local toolchain. For the manuscript citing [MBC revision c986ccfa5c16](https://github.com/ZTL-SZPU/MBC/tree/c986ccfa5c160ecfd99895a28e08f9bdc6fd7383), both engines produced 34 pages after extraction of the LaTeX archive. With the same pdfLaTeX environment and build date, the regenerated PDF matched the delivered PDF byte for byte. The file contains four figures, twelve tables, one algorithm and 35 references. The pdfLaTeX log reports a package warning for soulutf8 and two font substitutions for wasy. XeLaTeX also reports that it ignores inputenc.

Rerun BibTeX after a change to the order of citations, even when the bibliography database is unchanged. In this revision eight entries changed number. The packager checks that the BBL follows the order of first citation across the included sections. A translated reading copy should use that same BBL order. Keep author notes and translations outside the journal upload archives.

Only the figures named in the current source belong in the author package. Earlier project images are preserved separately from the package.

## Rebuild the journal files

The top-level LaTeX file reads sections and publication tables from `sections`. Figure 1 is the worked scalar example. Figure 2 plots the analytic envelopes. Figures 3 and 4 use the fitted profiles and pooled errors. Both numerical figures and the numerical tables can be regenerated using the [reproduction guide](../fractional_motion_repair/reproduction/boundary/README.md). No motion files are required to render the release tables.

To check a build and create upload archives, run this from the repository root. Use an output directory separate from the source. The argument after `--compiled` must contain the up-to-date LaTeX inputs and final PDF, BBL and log from the same build.

```text
python fractional_motion_repair/scripts/package_boundary.py --compiled submission_mathematics --out journal-files
```

The script compares all included LaTeX inputs byte for byte, checks the bibliography and typesetting log, and verifies the archives after writing. It exports the manuscript PDF, the LaTeX sources including the BBL, a separate figure archive, and the supplementary code and aggregate evidence. Author declarations and the cover letter require author review before submission.
