# Graph-path partial alignment: reproduction code

Code and a small offline example for graph-path partial-alignment diagnostics,
controlled experiments and natural-tissue analyses. The package keeps numerical
implementations, scientific parameter configurations, paper workflows and tests.
Internal manuscript editing, review records and unrelated exploratory code are
excluded.

## Quick start

Use Python **3.10**. Core dependency versions are in `requirements.txt`; optional
input, PASTE2, figure and development profiles are in `pyproject.toml`.

```text
python -m pip install -c code/configs/reproduction_constraints.txt -e ".[dev,inputs,paste2,figures]"
python reproduce.py list
python -B reproduce.py demo --output <new_replay_directory>
python -B reproduce.py test --all-dependencies --work-dir <new_test_directory>
```

The offline demo requires only the recorded NumPy runtime and the standard library.
It verifies the supplied projected inputs, recomputes two saved-result analyses,
and matches five reference outputs. It does not launch a new fit. The example is
about 3 MB and excludes original counts, gene names, spatial coordinates and
native graph-row identifiers. Outputs go to a new `results/offline_replay/` folder.
Use `--output` to select another unused directory for a repeat run.

Choose output and test-work directories outside this source tree to keep a
reviewed package unchanged while running it. Explicit output options route
runtime caches to that external work area; an absolute `PAPER2_CACHE_ROOT`
overrides the inferred cache root. Run the quality gate with
`python -B code/scripts/check_project.py --output-root <external_quality_root>`.
Commands without explicit output/cache locations retain their source-local
working defaults. See the [runtime isolation instructions](docs/reproduction.md#external-outputs-and-runtime-caches).

## Layout

```text
reproduce.py             Single entrypoint for replay, checks and paper tasks
code/src/                Reusable implementations and licensed PASTE2 source
code/scripts/            Preparation, fitting, scoring, plotting and portable adapters
code/configs/            Scientific parameters, input identities and task registry
code/tests/              Numerical, input and portability tests
data/README.md           Public dataset sources and preparation instructions
examples/offline_replay/ Small self-contained saved-result verification
results/README.md        Output conventions; generated results are ignored
docs/                    Reproduction and third-party attribution
```

## Full experiments and datasets

Five data families are used: DLPFC, MERFISH, MOSTA, serial Xenium and Mouse Brain
Visium. `code/configs/data_sources.json` identifies the exact provider containers,
structural references, native density rasters and atlas display resources, with
separate scientific roles, byte sizes and SHA-256 hashes. Obtain them separately;
internal acquisition or review records are not required. See `data/README.md`.

```text
python reproduce.py check-data --data-root <prepared_resource_root> --sha256
python reproduce.py show endpoint_scale
python reproduce.py init endpoint_scale
python reproduce.py run-stage endpoint_scale prepare --describe
```

Task listing and description do not execute experiments. `init` records a new
configuration-derived execution plan, `run-stage` executes one explicit stage,
and `seal` records actual file identities. Initialization makes no historical
approval, independent-review or preregistration claim. A full task requires its
declared original/derived inputs and environment. Frozen tasks accept separate
provider, prepared-resource and output roots. Direct tasks state their own input
arguments and use an isolated working copy for project-relative outputs.
Select a PASTE2 interpreter explicitly with `--python`; no other environment is
borrowed automatically. See [reproduction instructions](docs/reproduction.md).

Saved-result replay, input checks, unit tests, new fitting and complete
clean-environment reproduction are distinct validation scopes. Packaging checks
and the small example do not certify a full new run of every paper experiment.
The public stage recipes include independent DLPFC, Xenium and MOSTA checks,
the exposure stationarity/bilinear audits and the MERFISH verification producer.
Use the documented selected-run options when retaining failed attempts.

## Supplementary verification and tables

```text
python reproduce.py run exact_theory_tables -- --output-root <new_work_root>
python reproduce.py run supplement_data_tables -- --resource-root <completed_results> --output-root <new_work_root>
```

The first command recomputes the complete S4/S5 exact constructions with the
included parameters. The second generates D1–D23 CSVs, an offline HTML index and
input/output checksums from completed scientific outputs. It reads no manuscript
or previously typeset data table. Timing/RSS columns remain observations of their
recorded machine. `--tables` selects a subset; `--run-map` binds fresh scientific
runs at other relative locations.

Explicit tasks also cover Br8100 fixed image-domain geometry and footprint,
native observation/endpoint reach, solver workload, Xenium spatial controls,
median-error decomposition, displacement and sampling, and MOSTA regional mass
and vote readouts. Use `show <task>` for arguments and prerequisites. These local
postprocessing tasks do not fit missing plans. See the detailed
[reproduction instructions](docs/reproduction.md).

## Attribution and distribution

PASTE2 retains its original BSD 3-Clause license. Public data remain subject to
provider terms. Original project-code licensing and author/citation metadata will
be assigned by the authors before public release; no identities or grant details
have been inferred. See [third-party notes](docs/third_party.md).

Before preparing a distribution, run `python reproduce.py check-package`. The
local check covers the intended file scope, the exact reviewed example and known
sensitive patterns; review new files and generated outputs before distribution.
`MANIFEST.sha256` records the reviewed distribution bytes (excluding itself).
