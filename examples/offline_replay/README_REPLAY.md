# Standalone replay of the Revision 019 S10 addendum

Extract this ZIP and run from its directory with Python 3.10 and NumPy 1.26.4.

```text
python -I -B verify_s10_minimal.py --output replay
```

The output directory must be unused. This package contains the normalized distance and expression cost matrices consumed by the 52-panel FGW witness audit, the constructed reference matchings, and the sealed numerical records required by the POT restart audit. It contains no source gene-count arrays, gene-name arrays, spatial coordinate arrays or native graph-row identifiers from the projected case files.

Read the paired hashes in `projection_binding.json` to distinguish the original NPZ and reference files from their replay copies. Within each original NPZ, the three retained NPY members are preserved byte for byte, including dtype and values. The reference matching edges are retained as integer endpoint indices. The original analysis scripts run without modification. The feature-weight audit generates a different input-hash table because it reads the projected files. Its numeric panel and summary outputs, and all three initialization outputs, are checked against the frozen original results.

The replay reads existing plans and numerical certificates. The archive supports local technical review. Its final public distribution remains subject to the authors' release and attribution decision.
