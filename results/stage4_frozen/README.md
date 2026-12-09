# Frozen correspondence refinement on three standard benchmarks

The three epoch-30 location and target covariance networks were trained on TUM-RSVI recordings 1–3 and selected on recordings 4–5. All three benchmarks use those checkpoints without adaptation. Each component comparison starts from the same unmodified AffineLoMa-B correspondences and pose or homography. The budget is at most 500. AUC entries are percentages.

| Input to the common refit | MegaDepth-1500 pose AUC 5° / 10° / 20° | ScanNet-1500 pose AUC 5° / 10° / 20° | HPatches held-out corner AUC 3 / 5 / 10 px |
|---|---|---|---|
| Original target, equal weights | 66.77 / 78.83 / 87.44 | 31.69 / 53.95 / 71.07 | 71.93 / 81.66 / 89.87 |
| Revised target, equal weights | 68.41 / 79.96 / 88.16 | 31.86 / 54.08 / 71.24 | 71.49 / 81.39 / 89.67 |
| Original target, predicted covariance | 68.36 / 80.41 / 88.44 | 32.20 / 54.28 / 71.33 | 71.43 / 81.16 / 89.45 |
| Revised target, predicted covariance | 68.95 / 80.83 / 88.75 | 32.67 / 54.63 / 71.53 | 70.81 / 80.76 / 89.18 |
| Revised target, shuffled covariance | 67.63 / 79.54 / 87.86 | 31.77 / 53.68 / 70.77 | 70.78 / 80.91 / 89.39 |

MegaDepth uses the five published overlap strata across two scenes. Learning improves AUC@5° in all five strata. The change from the five-point parent at 53.13% to the equal-weight refit at 66.77% is a solver effect. The additional 2.18 percentage points come from learned coordinates and covariance. All five variants share 59 failed starts among 7,500 trials. The native RoMa v2 benchmark preset obtains 63.32% using its released solver. A competitive comparison with the same final optimizer requires the corresponding dense observations.

ScanNet uses 100 scenes and five trials per pair. The replay recovered the original source and destination arrays exactly before taking their local affine matrices. The same 7,500 archived sparse raw five-point starts are used in all five variants. All 7,500 fits succeeded. Weighted RoMa v2 Fast previously scored 34.76% with 5,000 points at initialization and a 500-observation refit.

HPatches follows the 108-scene convention, reserving 24 scenes for development and reporting 84 held-out scenes (420 pairs) as the primary result. All five variants start at the same 3 px PoseLib estimate and use the same robust update. Each variant's target coordinates determine its residuals and three-pixel inlier mask. The short image side is 480 pixels for scoring. The frozen Student raised illumination AUC@3 from 78.54 to 80.00% but lowered viewpoint AUC from 66.13 to 62.65%. The parent PoseLib start without the additional refit obtained 73.15% overall. Native RoMa v2 Precise scored 74.30%. XFeat and LightGlue have their archived development-selected PoseLib thresholds of 2 and 3 px and short-side-480 inputs.

The main CSV for each benchmark includes the archived competitors and protocol labels where applicable. The HPatches file includes all three sample populations and illumination/viewpoint subsets. The compressed per-trial and per-pair files retain failures; their AUC denominators include every scheduled item. CPU fit times and network component times are distinct from end-to-end latency. The accuracy figure shows differences from the equal-weight refit.

Rebuild tables from the existing outputs with the command below. The ScanNet and HPatches runs used RTX 5090 in the main worktree, services autoresearch-stage4-scannet-covariance-v1 and autoresearch-stage4-hpatches-covariance-v1.

```bash
PYTHONPATH=scripts/registration:scripts/registration/recent artifacts/modern-env/bin/python scripts/stage4/frozen_tables.py
```
