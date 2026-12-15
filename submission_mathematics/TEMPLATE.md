# Mathematics submission files

The current source uses the [MDPI ACS LaTeX distribution](https://www.mdpi.com/authors/latex). The official archive was downloaded on 15 December 2026 from [MDPI](https://res.mdpi.com/data/MDPI_template_ACS.zip?v=20260911). SHA-256 of the downloaded archive is `de5e6c4b0f9c815c873912566f05a1177ad3333f3ae652bdf5a82ada7871133b`. Its class declares version 7.0a dated 15 December 2026. The ten files in its Definitions directory are preserved verbatim. The PDF rendering of the identical EPS logo, already held by the project, avoids requiring an EPS converter.

Use the submit option and numeric citations. The manuscript preamble suppresses the placeholder DOI in the submission copy and gives appendix anchors distinct names. The publisher class and its bibliography style have not been patched on disk.

Run the following in this directory with a writable build cache.

```text
pdflatex -interaction=nonstopmode -halt-on-error manuscript
bibtex manuscript
pdflatex -interaction=nonstopmode -halt-on-error manuscript
pdflatex -interaction=nonstopmode -halt-on-error manuscript
```

XeLaTeX with BibTeX works with the same source and is an alternative on Windows. The local pdfTeX 1.40.29 build also crashed on the publisher's unmodified template. The checked Windows build uses pdfTeX 1.40.28 with regenerated formats. This is a local toolchain observation, not a general compatibility requirement.

Only the figures named in the current source belong in the author package. Earlier project images are preserved separately from the package.
