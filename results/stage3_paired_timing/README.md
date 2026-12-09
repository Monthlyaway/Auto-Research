# TUM-RSVI paired deployment timing

The validation-selected three-seed location and covariance ensemble uses AffineLoMa-B. Its checkpoints for seeds 47, 89 and 131 all come from epoch 30. RoMa v2 Fast provides a forward match and conditional target precision. Both use at most 500 correspondences, the same raw five-point RANSAC initialization protocol and the same covariance-weighted angular rolling-shutter optimizer. Each method initializes from its own observed matches. Source covariance is zero for both.

| Population | Method | AUC@5° | AUC@10° | AUC@20° | Median ms | P90 ms | Failed |
|---|---|---:|---:|---:|---:|---:|---:|
| Live deployment, 100 pairs | Student | 60.90 | 76.19 | 85.87 | 284.03 | 383.21 | 0 |
| Live deployment, 100 pairs | RoMa v2 Fast | 62.12 | 78.58 | 87.70 | 121.29 | 195.28 | 0 |
| Held-out evaluation, 1,000 pairs | Student | 57.96 | 74.51 | 84.73 | | | 0 |
| Held-out evaluation, 1,000 pairs | RoMa v2 Fast | 58.45 | 76.67 | 86.92 | | | 0 |

Each AUC is a percentage averaged over the ten recording–stride cells, following the existing TUM protocol. The live pairs are a predetermined subset of the 1,000. The summary CSV also gives the pooled AUC, which uses one recall curve across the whole population. The complete holdout compares the same five independent recordings. The Student minus Fast AUC@5° difference is −0.50 percentage points with a paired recording bootstrap percentile interval of [−2.53, +1.48]. The sparse parent with identity target covariance reaches 42.01% under the identical geometry. Coordinate revision alone reaches 46.28%, learned weighting alone 52.82%, and shuffling the weights across corrected points 47.88%.

The Intel Core i9-14900K and RTX 4090 D ran both models in the same Python process. Both models were resident. Two unmeasured predictions per method used the same excluded pair. Each measured prediction began by reading both image files and applying fisheye rectification. Within every ten-pair cell the Student ran first five times and Fast ran first five times. Every stage boundary synchronized CUDA. Each method contributed one measured run per image pair. Dataset loading uses the normal filesystem page cache. AffineLoMa’s released filename path includes lossless PNG serialization and its own image reads in matching time. Pose scoring and saving results happened after the timed interval.

Fast finished first on all 100 pairs. Median paired time saved was 159.71 ms. The largest measured stage difference was in the front end, with median matching cost of 196.01 ms for AffineLoMa and 56.15 ms for RoMa v2 Fast. Final effective support ranged from 17 to 500 for the Student and was 500 for Fast. Both median supports were 500.

The pinned list is derived from results/rsvi_deployed_latency/pairs.csv.gz. The training recordings are 1–3, validation recordings 4–5, and test recordings 6–10. Each fresh prediction on the subset was checked against its archived pose and angle. The result directory contains the manifest, all measurements and full holdout scores, stage medians and P90s, order, inlier counts, prediction validity, host configuration, and checkpoint hashes. The two columns of the figure use the live timing subset and full-holdout accuracy as labeled.

On Edge-04 use the existing strong-baselines-v1 worktree and its weights. Run the deployment script through the shared experiment lock, then run the report in the main worktree with the resulting outputs/stage3-paired-timing directory. The recorded service was autoresearch-stage3-paired-timing-v1.

```bash
bash scripts/stage3/run_paired_deployment.sh
PYTHONPATH=scripts/registration/recent:scripts/registration artifacts/modern-env/bin/python scripts/stage3/paired_report.py
```
