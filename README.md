# Measuring New Work in Public Job-Title and Task Data

Code, derived results and paper sources for the working paper "Measuring New Work in Public Job-Title and Task Data" by Marek Kolodziej (version 10.4, 2026).

- Paper (SSRN): https://ssrn.com/abstract=7805142 (DOI 10.2139/ssrn.7805142)
- Working-paper PDF: [`working-paper/measuring_new_work.pdf`](working-paper/measuring_new_work.pdf), a copy for convenience; the canonical version is on SSRN (abstract 7805142).
- Archive (Zenodo): https://doi.org/10.5281/zenodo.25017520 (version 10.4.1; all versions: https://doi.org/10.5281/zenodo.25017519)

## How to cite

Kolodziej, Marek (2026). "Measuring New Work in Public Job-Title and Task Data." Working paper. Code and data: https://github.com/mkolod/new-work. See `CITATION.cff`.

## Repository map

- `new_work/paper/`: paper and supplement LaTeX sources, `make_tables.py` (tables from the stored results), tables and bibliography
- `new_work/popsci/`: plain-language version
- `new_work/analysis/`: analysis scripts, the stored results (`findings*.yaml`, JSON, CSV) and `METHODS.md` where present
- `new_work/figures/`: figures used in the paper
- `src/ailabor/`: the Python package (ingest, build, analysis modules this paper uses)
- `config/`: preregistered settings and data-source definitions; `preregistration/`: the frozen analysis plan
- `R/`: R cross-checks; `tests/`: unit, estimator and cross-check tests (tests/crosscheck, tests/estimators, tests/unit)
- `WITHHELD.json`: files left out of every commit, with checksums

## Requirements and setup

Python 3.12 with [uv](https://docs.astral.sh/uv/); R 4.x with renv for the R cross-checks; [tectonic](https://tectonic-typesetting.github.io/) for the PDFs.

```bash
uv sync --locked --extra dev
```

## Reproduce

```bash
uv run pytest tests -q                       # tests that need raw data skip when it is absent
cd new_work/paper && uv run python make_tables.py  # tables from the stored results
tectonic -X compile paper.tex && tectonic -X compile supplement.tex
cd ../popsci && tectonic -X compile popsci.tex
```

The full analysis needs the raw source data (see Data); `config/sources.yaml` lists each source and its URL.

## Data

Raw data are not redistributed here. Each source is listed in `config/sources.yaml` with its URL and terms; the ingest
modules in `src/ailabor/ingest/` fetch or read them into `data/` (not tracked). The stored results in `new_work/analysis/` are
derived aggregates. Data follow each source's own terms.

## Withheld files

25 paths are left out of every commit (internal review material). `WITHHELD.json` lists each path and its sha256.

## Licence

Code under the MIT License; paper text, figures, tables and documentation under CC BY 4.0. Both are in `LICENSE`.

## AI assistance

AI disclosure: the author used an AI assistant (Claude, Anthropic) for coding and drafting and reviewed all content, for which the author is responsible.
Some external reviews of drafts were obtained with ChatGPT (OpenAI).
