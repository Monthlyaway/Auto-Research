# MegaDepth-1500

All five configurations use the same released 1,500 ordered pairs, covering two scenes and five overlap strata. Each row in the main table pools 7,500 trials. AUC is reported as a fraction in the CSV files. The RoMa v2 benchmark preset obtained 63.32%, 77.12%, and 86.67% AUC at 5°, 10°, and 20°. The release README reports 62.8%, 76.8%, and 86.5%. The separately evaluated Precise configuration obtained 62.00%, 76.28%, and 86.15%. [Upstream implementation](https://github.com/Parskatt/RoMaV2)

The Stage 2 TUM-trained hard-gated Student is the sparse refinement checkpoint in this table. At the fixed 500-proposal budget it scored 51.14% AUC@5°, compared with 53.13% for unchanged proposals and 54.30% for coordinate revision alone. Removing proposals according to the learned gate reduced the measured outdoor pose accuracy. The epoch-30 location and covariance Student on TUM has a separate checkpoint and evaluation.

The full upstream dense configuration resamples 5,000 correspondences from each predicted field in each of five trials. The controlled dense subset uses 500 points from that trial's sample. The sparse parent uses the same native image pair and fixed candidate coordinates in all five trials. Refiners receive the same 500-proposal subset. Each sparse trial changes the correspondence order. The solver, intrinsics scaling, 1200-pixel long-side coordinates and 0.5-pixel threshold follow the released MegaDepth evaluator. Each failed trial counts as 90°.

The four dense presets and sparse family were run on RTX 5090. Timing columns are separately measured components. CPU solves used a worker pool concurrent with matching. The Stage 3 same-process deployment latency measurement is recorded separately on TUM-RSVI.

Regenerate the tables from the saved five output folders with the command below.

```bash
PYTHONPATH=scripts/registration/recent artifacts/modern-env/bin/python scripts/stage3/mega_report.py
```
