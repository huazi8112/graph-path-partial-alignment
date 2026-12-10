# Public inputs and scientific roles

The distribution contains code, configuration, input identities and the small
projected-cost replay under `examples/`. Obtain the full public inputs separately.
No original observations, private acquisition records, internal review documents,
local environments or manuscript files are distributed.

| Tissue family | Provider | Principal inputs |
|---|---|---|
| DLPFC | [Zenodo 6334774](https://zenodo.org/records/6334774) and the recorded HumanPilot image/spatial sources | Six HDF5 sections, four H&E images, official position/scalefactor metadata and the adopted public layer-reference table |
| MERFISH | [Zenodo 8384019](https://zenodo.org/records/8384019) and pinned STalign Git blobs | Two original centroid/count containers; exact native density rasters; provider-ordered structural landmarks; separate atlas display resources |
| MOSTA | [MOSTA catalogue](https://db.cngb.org/stomics/mosta/download/) | E9.5_E1S1 and E10.5_E1S1 H5AD files |
| Serial Xenium | [STalign example](https://jef.works/STalign/notebooks/xenium-xenium-alignment.html) and the recorded SpatialData sandbox | Two cell CSVs, two public landmark NPY files and the exact sandbox ZIP |
| Mouse Brain Visium | Recorded 10x Genomics serial sagittal-anterior section 1 and section 2 sources | HDF5 count containers and adopted spatial metadata; section 2 combines the two declared acquisition origins |

There are **42** exact public input identities, **2,349,740,737 bytes** (approximately
**2.19 GiB**), in `code/configs/data_sources.json`. These comprise 36 original/provider
containers, two MERFISH structural-reference files, two exact native-density
rasters and two display-only atlas resources. Public access and redistribution
permission are separate; provider terms apply. URLs were transcribed from retained
source evidence and were not rechecked online during this local repair.

Use each exact relative path, byte size and SHA-256 in the manifest. The two
MERFISH predictor CSV containers remain the allowlisted count/centroid inputs.
Provider-transferred structure labels and ontology names serve atlas display only.
Landmarks are evaluation references, opened after prediction freezing; they are
not independent cell-identity truth or new anatomical annotations.

The default MERFISH frame preparation uses the exact provider density NPZ files
that were used in the adopted computation. It also verifies their numerical
bridge to the admitted original centroids. `--native-density-source reconstruct`
selects a separate coordinate-reconstruction profile. Its approximately 1e-14
raster differences can change iterative optimizer endpoints; it is not asserted
to be bit-identical to the exact-provider profile. Keep these input profiles
separate when comparing results. Additional immutable blob identities and their
scientific roles are in `code/configs/merfish_frame_sources.json`. A Git blob API
URL identifies content: retrieve the raw bytes, or decode the API response's
base64 content, before checking the declared file hash.

## Local layout and preparation

Use an isolated working copy for reproduction. For a full project-relative
workflow, put provider files at the declared relative paths in that working copy.
Preparation commands that accept `--resource-root` can instead read an existing
provider tree without copying original observations. Frozen tasks additionally
accept `--provider-root`: only manifest-declared provider paths are read there;
old experiment results in that tree cannot serve as implicit fallback inputs.
Direct fitting tasks retain their documented project-relative layout.

```text
python reproduce.py check-data --data-root <provider_root> --sha256
python reproduce.py list
python reproduce.py show endpoint_scale
```

Follow `docs/reproduction.md` for preparation and stage order. HDF5 row order,
barcodes, coordinates, feature selection, capacity normalization and evaluation
roles are checked when new derived inputs are generated. Scientific preparation
produces new input bindings and file seals rather than requiring historical
approval or download receipts.

`check-package` audits a clean distribution, including its manifest. Perform
experiments in a working copy; retain generated data, logs and results there or
in an explicitly selected output tree. Generated working files and caches are
excluded from the reviewed source distribution and from its upload inventory.
