# merfish landmark uncertainty

Recompute the saved-plan localization analysis with exact rational geometry and the declared precision. Validate source and input seals before scoring; do not refit couplings or select parameters by the evaluation result. Report all declared radii/cases, including reversals. This public procedure is not a historical review or preregistration record.

```json
{
  "run": "runs/research/merfish_complete_baselines_001",
  "track": "supplied_100",
  "prior": "geometry_positive",
  "radii": [
    0,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048
  ],
  "sqrt_bits": 48
}
```
