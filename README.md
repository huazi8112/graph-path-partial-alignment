# Path-domain sensitivity of support identifiability in fixed-mass partial Gromov–Wasserstein tissue alignment

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Archived software 0.1.0](https://img.shields.io/badge/Archived_software-0.1.0-3B6E63)](https://doi.org/10.5281/zenodo.25039721)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25039721.svg)](https://doi.org/10.5281/zenodo.25039721)

Research code, fixed configurations, numerical checks, and figure- and table-generation workflows accompanying the paper above.

> **Authors:** Linyu Zhang, Yuhan Sun, Xinlin Wu, and Haohua Wang.
>
> **Software archive:** [Version 0.1.0 on Zenodo](https://doi.org/10.5281/zenodo.25039721).

[Graphical abstract](#graphical-abstract) · [Overview](#overview) · [Quick start](#quick-start) · [Data](#data) · [Reproduction](#reproduction) · [Citation](#citation) · [License](#license)

## Graphical abstract

![Graphical abstract: path-domain interventions connect exact support-identifiability theory, controlled certification, and natural-tissue diagnostics.](docs/assets/graphical_abstract.png)

Path-domain interventions connect exact theory, controlled certification, and natural-tissue diagnostics. The MERFISH comparison contrasts two feasible plans from different initializations, rather than successive points on one optimization trajectory.

## Overview

When two tissue sections overlap only partially, agreement between their shared geometries does not by itself guarantee that a fixed-mass partial Gromov–Wasserstein (GW) objective recovers the shared support. Shortest-path distances can depend on private tissue through which paths are allowed to pass, even when the candidate endpoints and shared induced geometry remain fixed.

This study examines that dependence through three complementary components:

- **Exact theory over the full soft feasible domain.** Constructive results establish a unique private-support global optimum and an exact switch between two hard optima, with no fractional optimum at the switching threshold.
- **Controlled certification and benchmarks.** Feasible competitors, exact certificates where available, and solver records distinguish exclusion of a designated reference plan from numerical failure to attain a lower-loss feasible reference. The controlled analyses include 120 geometric comparisons and a 48-case benchmark.
- **Natural-tissue diagnostics.** MERFISH, DLPFC, MOSTA, and serial Xenium analyses examine objective values alongside feasibility, Frank–Wolfe gaps, variation across starts, common coverage, and reference error. In the MERFISH example, the comparison concerns two feasible plans obtained from different initializations.

The repository provides the implementations and verification workflows for these analyses. It also includes a small offline example for checking saved-result scoring without downloading the external datasets.

## Quick start

### 1. Install the declared environment

Use **Python 3.10**. From the repository root, install the pinned dependency profiles needed for input preparation, tests, the PASTE2 baseline, and figures:

```bash
git clone https://github.com/huazi8112/graph-path-partial-alignment.git
cd graph-path-partial-alignment
python -m pip install -c code/configs/reproduction_constraints.txt -e ".[dev,inputs,paste2,figures]"
python reproduce.py list
```

Core dependencies and optional profiles are declared in [pyproject.toml](pyproject.toml); fixed dependency constraints are in [reproduction_constraints.txt](code/configs/reproduction_constraints.txt). No original provider data are downloaded by these commands.

### 2. Run the offline saved-result example

Choose a new output directory outside the source checkout:

```bash
python -B reproduce.py demo --output <new_replay_directory>
```

The example requires only NumPy and the Python standard library. It verifies the included projected inputs, recomputes two saved-result analyses, and checks five reference outputs. It does not fit new transport plans. Its approximately 3 MB of inputs exclude original count matrices, gene names, spatial coordinates, and native graph row identifiers; see the [offline example README](examples/offline_replay/README_REPLAY.md).

### 3. Run tests and package checks

```bash
python reproduce.py check-package
python -B reproduce.py test --all-dependencies --work-dir <new_test_directory>
```

The package check validates the file inventory and known privacy patterns. The tests check implementation behavior; running them is distinct from reproducing every experiment in the paper.

## Data

The workflow declares **42 external input files** across five data families:

| Data family | Principal inputs and role |
| --- | --- |
| DLPFC Visium | Six sections: 151509, 151510, 151669, 151670, 151673, and 151674; spatial and image metadata |
| MERFISH | S2R3 and S2R2 coordinate/count containers, density rasters, and structural references |
| MOSTA | E9.5 and E10.5 annotated inputs for temporal-pair diagnostics |
| Serial Xenium | Two breast-tumor sections, versioned annotations, and structural references |
| Mouse Brain Visium | Two public sections used in controlled geometric comparisons |

Original provider inputs are obtained separately under their provider terms. They are not bundled in this repository or the small software archive. [data/README.md](data/README.md) explains acquisition and preparation; [data_sources.json](code/configs/data_sources.json) records provider locations, input roles, expected sizes, and SHA-256 identities.

After obtaining and preparing the required resources, verify their identities:

```bash
python reproduce.py check-data --data-root <prepared_resource_root> --sha256
```

## Reproduction

The [reproduction guide](docs/reproduction.md) provides task-specific prerequisites, stage order, resource bindings, expected outputs, and validation scope. The registered workflows are listed in [reproduction_tasks.json](code/configs/reproduction_tasks.json).

### Inspect and prepare a workflow

For example, inspect the endpoint-scale workflow before running its stages:

```bash
python reproduce.py show endpoint_scale
python reproduce.py init endpoint_scale --output-root <new_work_root>
python reproduce.py run-stage endpoint_scale prepare --output-root <new_work_root> --describe
```

`--describe` inspects the preparation command without executing it. Complete runs require the declared external inputs and dependencies. Frozen workflows accept provider, resource, and output roots; direct tasks document their own input arguments. The CLI's `--python` option selects the appropriate interpreter when a task requires the PASTE2 dependency profile.

### Rebuild numerical tables

```bash
python reproduce.py run exact_theory_tables -- --output-root <new_work_root>
python reproduce.py run supplement_data_tables -- --resource-root <completed_results> --output-root <new_work_root>
```

`exact_theory_tables` reconstructs the Table S4–S5 examples from the included parameters. `supplement_data_tables` exports Data Tables D1–D23 from completed workflow outputs, rather than reading values from manuscript files or pre-typeset tables. Its `--tables` and `--run-map` options select exports and bind nondefault result locations. Timing and sampled peak-memory values remain observations of the machine on which a run was executed.

Additional tasks cover path-domain geometry, endpoint coverage, solver records, DLPFC molecular and displacement readouts, MOSTA regional capacities, and Xenium sampling, coverage, spatial controls, and exposed-reference scoring. See the [complete task guide](docs/reproduction.md) for the corresponding commands.

### Keep outputs separate from source

Use new output and test directories outside the checkout. `PAPER2_CACHE_ROOT` controls runtime caches; the [runtime-cache instructions](docs/reproduction.md#external-outputs-and-runtime-caches) describe the supported layout. Code-quality checks also support an external output root:

```bash
python -B code/scripts/check_project.py --output-root <external_quality_root>
```

Saved-result replay, input-identity checks, numerical tests, new fitting, and complete experiment reproduction establish different things. The task guide identifies which operations each workflow performs.

## Repository structure

```text
reproduce.py                 Command-line entry point
code/src/                    Reusable implementations and attributed third-party code
code/scripts/                Preparation, execution, verification, and plotting scripts
code/configs/                Fixed parameters, dependency constraints, and input manifests
code/tests/                  Numerical and engineering checks
data/README.md               External-data acquisition and preparation instructions
examples/offline_replay/     Small saved-result verification example
results/README.md            Output conventions
docs/                        Reproduction and attribution guides; graphical abstract
MANIFEST.sha256              SHA-256 inventory of the current distributed files
```

## Version and archive

The published software archive is **version 0.1.0**, corresponding to Git commit [`a5a18e98329357d2ffde6f21cc4a2c6106f0429a`](https://github.com/huazi8112/graph-path-partial-alignment/tree/a5a18e98329357d2ffde6f21cc4a2c6106f0429a), at [DOI: 10.5281/zenodo.25039721](https://doi.org/10.5281/zenodo.25039721).

The expanded README, graphical abstract, and package-check support for this reviewed image are subsequent repository updates. They are not part of that archived 0.1.0 snapshot. The scientific implementations, fixed experiment configurations, and offline example remain unchanged by this update. To obtain the exact archived code, use the DOI or the linked commit.

`MANIFEST.sha256` describes the current repository files, excluding itself. It does not replace the archive's own version identity.

## Citation

If you use this software, cite the versioned software archive:

```bibtex
@software{graph_path_partial_alignment_2026,
  author  = {Zhang, Linyu and Sun, Yuhan and Wu, Xinlin and Wang, Haohua},
  title   = {Graph-path partial alignment: reproduction code},
  year    = {2026},
  version = {0.1.0},
  doi     = {10.5281/zenodo.25039721},
  url     = {https://doi.org/10.5281/zenodo.25039721}
}
```

The software DOI identifies the code archive. It is not a publication DOI for the accompanying paper.

## License

The original project code retains its existing status: no public reuse license has been assigned, and this documentation update grants no additional redistribution or reuse permission. See [LICENSE](LICENSE).

The bundled PASTE2 implementation retains its separate [BSD-3-Clause license](code/src/third_party/paste2/LICENSE). Public datasets remain subject to their provider terms. See [third-party attribution](docs/third_party.md) for the included third-party components.
