# Reproduction workflows

Use Python 3.10. Work from a separate copy of this source tree; keep the reviewed
submission tree clean. Full scientific workflows use the manifest's relative data
layout in the working copy. Original observations and saved results are not part
of the code distribution. External public inputs and their roles are described
in `data/README.md` and `code/configs/data_sources.json`.

## Environment

```text
python -m pip install -c code/configs/reproduction_constraints.txt -e ".[dev,inputs,paste2,figures]"
```

The combined constraint file fixes 56 runtime package versions. They were
installed together in an isolated Windows Python 3.10.11 virtual environment;
`pip check` and the complete strict paper test suite passed without another
environment's library paths. Project wheel construction used setuptools 65.5.0
and wheel 0.45.1. Run whole-repository type checks in this combined profile.
`paste2_requirements.txt` retains
the historical native-runtime record separately; its Pillow 12.3.0 record differs
from the selected figure-profile Pillow 10.3.0. Scientific runtime versions and
vendored PASTE2 sources are checked explicitly when called. There is no automatic
search for another local environment or installation of missing libraries.

| Profile | Role |
|---|---|
| Core dependencies | NumPy/SciPy/POT numerical routines and small replay |
| inputs | HDF5/AnnData preparation and scikit-learn-based annotation metrics |
| paste2 | Fixed vendored PASTE2 and native feature preparation |
| figures | Matplotlib/Pillow and local PDF/source/geometry QA |
| dev | pytest, Black, isort, Flake8 and mypy |

Use the combined profile for the complete workflow. The `--python` launcher option
selects an already prepared interpreter explicitly. Figure preparation can also
receive `--inputs-python`; that option does not discover another environment.
No network operation is needed when the declared inputs and dependencies are
already available. Dependency preparation is explicit: scientific task entrypoints
do not install missing libraries or search other environments automatically.

## Start with the small offline replay

```text
python reproduce.py demo --output <new_replay_directory>
python reproduce.py test --all-dependencies --work-dir <new_test_directory>
```

The example verifies 178 sealed members and five numerical outputs. Its 52 NPZs
contain only three 6x6 float64 cost matrices apiece. It contains no original count,
gene-name, coordinate or native-row arrays. It recomputes saved-result analyses
and launches no new alignment fits. Default core-only tests explicitly mark
missing native dependencies as skips; `--all-dependencies` rejects missing native
libraries. A passing unit suite is distinct from fitting every paper experiment.

## External outputs and runtime caches

Use an explicit external output/work location to keep the reviewed source tree
unchanged during execution:

```text
python -B reproduce.py test --all-dependencies --work-dir <external_test_directory>
python -B reproduce.py run exact_theory_tables -- --output-root <external_work_root>
python -B code/scripts/check_project.py --output-root <external_quality_root>
```

`PAPER2_CACHE_ROOT`, when set, must be an absolute directory path and takes
precedence over inferred cache locations. It controls process-local temporary,
Matplotlib, formatter, type-checker and XDG cache directories; child processes
inherit the choice. With no explicit cache override, `--output-root O` uses
`O/.local`, while test `--work-dir W` uses `W/runtime`. An explicit `--output U`
or `--run-directory U` uses `U.parent/.local/U.name` without pre-creating U.
The same output-option inference applies to direct script calls made with
`python -B`. Frozen tasks also carry their selected output root into children.
Direct library imports with no output arguments can use `PAPER2_CACHE_ROOT`.

These are output/cache locations, not replacements for the scientific source or
provider root. Without an explicit output/cache choice, existing commands retain
their source-local working defaults. Runs intentionally made inside the source
tree produce their normal working artifacts and require a separate clean release
copy. Do not add generated caches or results to `MANIFEST.sha256` to make a
package check pass.

The quality command writes its report under `--output-root`. Tests use a short,
unique directory under the selected runtime TEMP; the report records that path.
Caches follow the priority above. On Windows, `Check-Project.ps1` defaults to `python`
from the active Python 3.10 environment; `-PythonPath` selects another prepared
Python 3.10 interpreter explicitly. Its `-OutputRoot` option forwards the same
quality output root. `Run-ProjectTool.ps1 -Tool list` and `-Tool check-package`
expose the corresponding Python launcher commands.

## Public preparation

In the examples below, W is an isolated working copy and P is an existing provider
tree with the exact manifest-relative paths. Replace placeholders with actual
paths. Direct fitting tasks retain project-relative outputs and, unless they
explicitly accept an external resource argument, expect the data layout under W.
Preparation commands and frozen tasks can read P without copying all originals.
For `endpoint_baselines` and `controlled_noise`, pass `--resource-root P` to the
`prepare` stage. This selects raw HDF5 inputs only; prepared graphs, plans, seals
and outputs stay under W. Their raw input identities are checked against the
public manifest, and downstream bindings refer to the actual fresh parent inputs.

```text
python reproduce.py check-data --data-root P --sha256
python reproduce.py run prepare_dlpfc -- --prepare-authorized --resource-root P --output-root W
python reproduce.py run prepare_mouse -- --resource-root P --output-root W
python reproduce.py run prepare_dlpfc_frames -- --resource-root P --output W/runs/quality/dlpfc_native_frame_001
python reproduce.py run prepare_xenium -- --resource-root P --intake W/runs/quality/xenium_serial_input_intake_001
python reproduce.py run verify_mosta_inputs -- --resource-root P --output-root W --
```

DLPFC and Mouse 300 preparation allocate their new numbered research directories
and perform independent readback. The nested 600 input preparer receives these
fresh parent directories explicitly. Same-slice Mouse mother/pilot preparation
has separate tasks; these are not interchangeable with serial-section Mouse 300.

```text
python reproduce.py run prepare_real_600 -- --run W/runs/research/p11_real_alignment_001 --resource-root P --dlpfc-inputs W/runs/research/p08_dlpfc_reference_001 --mouse-inputs W/runs/research/p08_natural_pair_inputs_001
```

Initialize `historical_real_baselines` first when using its allocated run as the
`--run` target. Do not overwrite failed attempts; retain their logs and start a
new isolated namespace or explicitly select the intended parent/configuration.
Default configurations bind particular logical run names, never the latest
folder found by date.

MERFISH count admission, exact native density inputs and structural references
are distinct preparation steps:

```text
python reproduce.py init admit_merfish
python reproduce.py run admit_merfish -- --run-directory W/runs/quality/merfish_expression_acquisition_001 --resource-root P --prepared-root W
python reproduce.py run prepare_merfish_frames -- --resource-root P --prepared-root W
python reproduce.py init merfish_density
python reproduce.py run-stage merfish_density run
python reproduce.py init merfish_molecular
python reproduce.py run-stage merfish_molecular run
```

To newly fit all 63 sensitivity configurations, run `merfish_common` (12 fits),
then `merfish_native` (2 fits), `merfish_control_audit`, and
`merfish_sensitivity` (49 further fits) in the same unused working copy. The last
stage reuses 14 controls from those first two tasks; running it against historical
controls is 49 new fits, not 63. Reference scoring follows prediction freezing.

Run `merfish_complete_verification` after the common predictions are frozen. It
independently checks feasibility and objectives and produces the posthoc
objective-reference attribution used by the uncertainty calculations and figures.
`merfish_landmark_bounds` consumes this verification, and
`merfish_landmark_uncertainty` then computes and independently verifies the sharp
witnesses. Their run directories are explicit registry bindings. When retaining
a failed attempt, select the successful verification with `--verification-run`
and the successful bounds with `--source-run` in the corresponding direct task
arguments; do not rename a failed run or substitute its output silently.

Default density preparation preserves the exact public predictor rasters used in
the adopted experiment. Structural references are decoded only after prediction
freezing. The separately selectable reconstructed-raster profile has a documented
roundoff sensitivity; it does not silently replace the adopted input identity.

## Initialization, execution and seals

```text
python reproduce.py list
python reproduce.py show endpoint_scale
python reproduce.py init endpoint_scale
python reproduce.py run-stage endpoint_scale prepare --describe
python reproduce.py run-stage endpoint_scale prepare --resource-root W --provider-root P
```

`init` exclusively creates current configuration/source-backed execution plans.
Legacy protocol/review filenames contain this clearly labeled current plan;
`review_status=not_performed_by_initializer` and no historical approval or
preregistration is asserted. A file seal identifies bytes. It certifies neither
convergence nor scientific validity. `seal --extend` first verifies every old
member and never silently rebinds an altered old file.

Execute named stages in the order below, after their stated prerequisites.
`--describe` plans without running the scientific stage. Frozen stages support
`--resource-root`, `--provider-root` and `--output-root`; the provider root exposes
only manifest-declared inputs, not its old experiment results. Direct stages
support resource forwarding only when explicitly declared. Their external output
root is rejected: use an isolated source copy. Script-specific input options can
always be passed through `run <task> -- <arguments>`.

| Task | Environment | Stage order | Prerequisites |
|---|---|---|---|
| `fixed_paths` | inputs,figures | prepare -> screen -> verify -> seal | All public provider inputs at their identity-bound paths.; prepare_dlpfc_frames output, prepare_xenium intake, MOSTA public source metadata. |
| `technical_exposure` | paste2 | prepare -> fit_core -> fit_native -> score -> audit_stationarity -> audit_bilinear -> verify -> seal | technical_baselines; technical_native |
| `technical_baselines` | paste2 | prepare -> fit_core -> fit_native -> score -> summarize -> seal | fixed_paths |
| `technical_native` | paste2 | run -> seal | technical_baselines |
| `endpoint_scale` | paste2 | prepare -> predict -> score -> verify -> seal | fixed_paths; technical_baselines |
| `endpoint_baselines` | paste2 | prepare -> run -> score -> seal | endpoint_scale |
| `controlled_noise` | paste2 | prepare -> run -> score -> verify -> hard_witness -> seal | endpoint_baselines |
| `merfish_common` | paste2 | run | admit_merfish; merfish_molecular; merfish_density |
| `merfish_native` | paste2 | run | merfish_common |
| `merfish_sensitivity` | paste2 | run -> seal | merfish_common; merfish_native; merfish_control_audit |
| `merfish_landmark_uncertainty` | core | run -> verify -> seal | merfish_landmark_bounds |
| `historical_real_baselines` | paste2 | run -> extend600 -> repair_pot |  |
| `mosta` | inputs | direct: fit and score in one command | verify_mosta_inputs; exact MOSTA provider inputs |
| `dlpfc_paths` | paste2 | prepare -> predict -> score -> summarize -> verify -> seal | endpoint_scale |
| `dlpfc_expression` | inputs | run -> verify -> seal | dlpfc_paths |
| `dlpfc_expression_decomposition` | inputs | run -> seal | dlpfc_expression |
| `xenium_paths` | inputs | run -> verify -> seal | prepare_xenium |
| `xenium_controls` | inputs | fit_common -> score_common -> audit_roi_geometry -> fit_roi -> score_roi -> fit_components -> score_components -> verify -> seal | xenium_paths |
| `xenium_features` | core | run -> seal | xenium_controls |
| `xenium_witness` | core | verify -> seal | xenium_objectives |
| `admit_merfish` | core | prepare |  |
| `support_geometry` | core | run -> seal |  |
| `merfish_complete_verification` | core | run -> seal | merfish_common |
| `merfish_landmark_bounds` | core | run -> seal | merfish_common; merfish_complete_verification |
| `xenium_objectives` | core | run | xenium_paths; xenium_controls |
| `merfish_density` | core | run | prepare_merfish_frames |
| `merfish_molecular` | core | run | merfish_density; admit_merfish |
| `merfish_control_audit` | core | run -> seal | merfish_common; merfish_native |
| `br5595_regions` | paste2 | prepare -> fit -> score -> seal | Exact public 151669/151670 HDF5 inputs; references are opened only after prediction sealing. |
| `dlpfc_displacement` | core | run | dlpfc_paths |
| `xenium_native_exposure` | core | run | xenium_paths; xenium_controls |
| `xenium_exposed_scores` | core | run | xenium_native_exposure; xenium_controls |
| `mosta_verification` | inputs | verify -> seal | mosta; selected fresh MOSTA run |

`mosta` is a direct task, rather than an initialized stage sequence:

```text
python reproduce.py run mosta -- --resource-root P --output-root W
python reproduce.py run mosta -- --resource-root P --output-root W --verify-inputs-only
```

The first command uses the bundled fixed configuration and allocates a new
numbered `mosta_path_diagnostic` result under W, fits the fixed arms, freezes
predictions and scores the regional readouts. The second checks the declared
provider identities and coordinate input schema without fitting. Its accepted
options are `--resource-root`, `--output-root` and `--verify-inputs-only`; it does
not accept `--config`, `init` or `run-stage`.

The separate `mosta_verification` task independently checks all saved starts,
direct residual losses and annotation projections without refitting. Initialize
its new audit directory, then run its `verify` and `seal` stages. The default
source is `runs/research/mosta_path_diagnostic_001`. To verify a different selected
run, use the explicit source and initialized output, for example:

```text
python reproduce.py init mosta_verification
python reproduce.py run mosta_verification -- --resource-root W --output-root W -- --mosta-run runs/research/mosta_path_diagnostic_002 --output W/runs/quality/mosta_independent_verification_001
python reproduce.py seal mosta_verification
```

The DLPFC regional/expression and Xenium path `verify` stages also run independent
numerical checks. If adding these checks to an already sealed run, use the public
`seal TASK --extend` command afterward. Extension verifies every previously
sealed member before adding new verification files.

Resource/budget checks and negative outcomes remain part of the run. A HOLD,
failed solve, timeout, nonconverged endpoint or unresolved stationarity must retain
its actual status. A subprocess exit code alone does not certify convergence or
a global optimum. Do not alter budgets, seeds or acceptance tolerances to force a
historical number to appear.

## All seventeen figures

```text
python reproduce.py run all_figures -- --resource-root <completed_scientific_results> --provider-root P --output-root <new_figures> --plan
python reproduce.py run all_figures -- --resource-root <completed_scientific_results> --provider-root P --output-root <new_figures>
```

The dispatcher derives workflow, native-tissue and native-Xenium coverage inputs
as needed, executes checked child processes and retains a batch receipt. It does
not fit missing scientific models. Those producer stages must have completed
first. S2/S3 share one exact mathematical export; S9/S10/S12 share one native
context preparation. Use `--figures f1 s4` to select figures. Fresh MOSTA runs use
`mosta_path_diagnostic_001`; a saved adopted-resource tree may require explicit
`--mosta-run runs/research/mosta_path_diagnostic_002`.
The dispatcher also accepts `--merfish-verification-run` to bind F4/S7/S8/S13 to
the selected independent MERFISH verification. Its default is
`runs/quality/merfish_complete_verification_001`; select another successful run
explicitly when preserving an earlier failed attempt.

Individual main/supplementary tasks are also registered. `supplementary_figures`
selects all 13 supplementary figures through the same dispatcher. New numerical
routes read raw public context, selected plans and scientific tables; previous
artwork, manuscript files, long captions and figure source ZIPs are not
prerequisites. Their numerical input bindings and automated QA remain separate
from manual panel inspection. Preserve WARNINGs for documented schematic axes
and candidate bounding-box overlaps rather than converting them to unsupported
visual PASS claims.

F1 now distinguishes original H5 row identities from retained graph indices, so
endpoint markers use the actual selected graph observations. S11 uses a
single-column legend to keep its full text at the required glyph size. These
are documented display corrections; they do not change reported model scores.
Canonical manuscript files are outside the code distribution.

## Supplementary numerical checks and D1–D23

Invoke these direct tasks with `python reproduce.py run TASK --` followed by the
arguments below. They do not use `init` or `run-stage`. `R` is a completed
scientific-result root, `P` the identity-bound provider root, and `O` a selected
output root. `U` is a new, unused output directory.

| Task | Arguments | Numerical scope |
|---|---|---|
| `exact_theory_tables` | `--output-root O` | All 20 exact constructions and complete S4/S5 |
| `bilateral_soft_certificates` | `--resource-root R --output-root O` | All 32 source-domain curve settings: eight windows, source quantiles 0.5/0.625/0.75/1.0, fixed target quantile 0.5 |
| `br8100_image_geometry` | `--resource-root R --provider-root P --output U` | Fixed image-domain parameters and graph paths |
| `br8100_geometry_check` | `--resource-root R --output U` | Independent saved-distance checks |
| `br8100_footprint` | `--resource-root R --output U` | Every hires pixel center |
| `native_spot_coverage` | `--resource-root R --provider-root P --output U` | Full native observation envelopes |
| `endpoint_reach` | `--resource-root R --output U` | Fixed technical endpoints versus native observations |
| `audit_solver_records` | `--resource-root R --output U` | Scores, starts, workload and iteration caps |
| `xenium_spatial_controls` | `--resource-root R --output-root O` | Four blocks of 48 endpoints; 24 block permutations and 511 within-block permutations |
| `xenium_median_errors` | `--resource-root R --output-root O` | Feature error relative to the donor median |
| `xenium_displacement` | `--resource-root R --output-root O` | Matched and objective-selected starts |
| `xenium_sampling` | `--resource-root R --output-root O` | Native kNN/FPS geometry and fixed 30 µm reach |
| `mosta_regions` | `--resource-root R --output-root O` | Regional votes, same-name mass, independent marginals and capacity bounds |
| `supplement_data_tables` | `--resource-root R --output-root O` | All 23 data tables and a portable offline index |

The Br8100 image tasks use the exact adopted exploratory, image-only contour
parameters: 250 vertices in public-image pixel frames. No original image,
private prompt or review attachment is bundled. The parameters do not assert
anatomical homology or independent natural validation. Images are obtained
separately under provider terms; original-code licensing remains an author
decision, as stated in the main README.

Use each script's `--help` for explicit `--frame-run`, `--geometry-run`,
`--phase-run` and `--endpoint-run` bindings. Their defaults name relative
scientific runs; bind the corresponding fresh runs when replaying.
`mosta_regions` defaults to a fresh `mosta_path_diagnostic_001` result. The adopted
saved tree uses `--mosta-run runs/research/mosta_path_diagnostic_002`.

The table exporter preserves every method row and explicit missing values. D6
recomputes errors on fixed common covered known identities, retaining recorded
time/RSS. D19–D21 keep all 63 sensitivity configurations, D22 all 432 controlled
rows, and D23 all 120 exact diagnoses. Generated `table_index.json` identifies
producer tasks, schemas, scientific inputs and their checksums. The HTML index
links only to files in its own output directory. These tasks use scientific
stage outputs, without manuscript text, old typeset tables or private evidence
archives as computational inputs.

`--run-map FILE` accepts a JSON object mapping aliases to POSIX paths relative
to `R`, for example `{"xenium_displacement": "runs/quality/xenium_prediction_displacement_002"}`.
Aliases are `technical_scores`, `technical_fixed`, `endpoint_scale`,
`endpoint_baselines`, `sensitivity`, `regional`, `expression`, `displacement`,
`decomposition`, `xenium_paths`, `xenium_controls`, `xenium_features`,
`xenium_displacement` and `controlled`. `--tables` selects the requested tables;
missing required scientific inputs fail explicitly.

Historical hashes in `public_input_source_identities.json` remain separate
from current-source checks. Archived drawing references in
`workflow_deepst_trial.json` are historical; supported F1 reconstruction does
not require those old artifacts. Two unregistered P08/P10 pilot CLIs retain
helpers used by current baselines. If their original protocol records are
absent, they stop before allocating outputs and point to the supported registry.
They are not extra paper reproduction prerequisites.

## Local validation scope and distribution

The most recent local reconstruction used one isolated Python 3.10 environment
and one fresh working tree, starting from all 42 identity-bound provider files.
It newly prepared the declared inputs, fitted the adopted controlled, endpoint,
MERFISH, DLPFC, MOSTA and Xenium configurations, and generated all 17 figures
and D1-D23. Saved adopted results were read only after new predictions were
frozen, as comparison oracles. Scientific arrays and scores were checked
separately from actual CPU-time and sampled-RSS measurements. Stage-specific
source identities record the engineering repairs made during reconstruction.
The provider boundary includes published preprocessed HDF5 inputs and the
declared native density rasters; this is not a raw-sequencing reanalysis.
The earlier validation records below retain their original, narrower scope.

The local repair verified exact public preparation arrays, an isolated full
synthetic run, the 8-section/192-partition path screen, the full native MERFISH
registration/molecular chain, the critical fixed-budget FGW case, all seven
held-out regional baselines, scientific readout/decomposition generation and
all 17 figure reconstructions. Follow-up local validation newly executed all
432 controlled slots, 14 endpoint technical baselines and 63 MERFISH sensitivity
configurations (14 new controls followed by 49 additional fits). Selected plans,
native representations and scientific scores matched the adopted results exactly;
independent objective, feasibility and reference-score checks retained their
original tolerances. Optimizer return and stationarity are recorded separately.

The large batches used explicitly identified Python 3.10 runtimes and prepared
inputs. A later isolated installation also rebuilt real DLPFC H5 inputs and ran
the full 12 common plus 2 native MERFISH configurations, including fresh GLM-PCA,
with identical numerical results. Two analytic figures (S2/S3) were also generated
from numerical constructions and checked through actual Pillow, SVG and PyMuPDF
I/O, numerical references and panel inspection. Fixed density initialization was
reused as declared. This does not certify every historical experiment or a continuous
raw-to-paper run on another machine. Figure reconstruction and new fitting
retain separate provenance.

The supplementary-coverage validation subsequently recomputed all 20 exact
theory cases and generated complete S4/S5 tables. Its 21 scientific CSVs comprise
eight geometry/coverage/solver tables (473 rows, matching scientific fields) and
13 Xenium/MOSTA tables (9,324 rows, byte-identical). The native-frame/geometry
outputs retained 38 exact arrays, and sampling retained 50 exact witness arrays.
All D1–D23 headers, 731 data rows, cell precision, missing markers and row order
matched the adopted tables. That source version passed 350 owned-code
interface/format/import/lint/type checks and 553 strict tests, with no failures,
errors or skips. The counts describe that verified source version; later
engineering-only validation has its own recorded source and test identities.
This supplementary pass was postprocessing, without new model fitting.

Before sharing a clean source copy, regenerate its reviewed MANIFEST.sha256 and
run `python reproduce.py check-package`. The checker fails on changed/missing/
unlisted files and scans known sensitive patterns and distribution structure.
It is not an absolute proof that arbitrary content contains no secrets. Review
new comments, configuration and outputs manually too. Do not put local runtimes,
private manuscripts, acquisition/review records or full experiment outputs into
the source distribution. No remote publication or Git state is implied by a
verified local directory. Original-code licensing and author/citation metadata
remain author decisions, as already stated in the main README.
