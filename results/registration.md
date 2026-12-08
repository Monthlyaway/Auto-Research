# Planar registration

The first 24 HPatches development scenes contain 120 pairs. PoseLib's development-selected reprojection thresholds are 3 px for SuperPoint + LightGlue and 2 px for XFeat. All numbers use the same short-side-480 images and the same matches for each front end. The AUC columns are percentages. The cost column measures median CPU time for fitting and refinement after matching. Times were collected during parallel development jobs.

| Matcher | Intervention | AUC at 1 / 3 / 5 px | Δ AUC at 1 px | Viewpoint Δ at 1 px | Median ms | Interpretation |
|---|---|---|---:|---:|---:|---|
| LightGlue | PoseLib baseline | 41.64 / 72.72 / 81.62 | — | — | 4.5 | Anchor |
| LightGlue | Global ECC | 27.25 / 55.96 / 66.77 | −14.39 | −4.23 | 96.8 | Global intensity alignment often degrades the fit |
| LightGlue | Track normalized local patches after warping | 44.90 / 72.32 / 80.15 | +3.26 | +6.67 | 18.0 | Helps strict viewpoint accuracy, loses at 5 px |
| LightGlue | Label-assisted best of the three | 51.62 / 78.08 / 84.85 | +9.98 | +11.60 | — | Pair-dependent estimator selection has headroom |
| XFeat | PoseLib baseline | 45.70 / 70.84 / 78.59 | — | — | 12.9 | Anchor |
| XFeat | Global ECC | 26.44 / 55.03 / 65.83 | −19.26 | +1.47 | 112.8 | Particularly sensitive to illumination changes |
| XFeat | Track normalized local patches after warping | 45.27 / 72.41 / 80.11 | −0.43 | +13.73 | 27.2 | Illumination decline offsets viewpoint gain |
| XFeat | Label-assisted best of the three | 54.93 / 77.45 / 83.39 | +9.23 | +17.65 | — | Combined score hides a large viewpoint opportunity |

For LightGlue the paired scene-bootstrap 95% interval for the local-patch gain is [−3.18, +8.58] percentage points overall and [+2.20, +11.18] on viewpoint scenes. For XFeat the viewpoint interval is [+8.62, +18.60]. Fifty-five of the 60 illumination pairs have exact identity ground truth. The per-pair oracle uses the smallest true corner error among the three estimates. Its result measures the opportunity, and requires labels. The stronger direct comparator and real-video transfer remain to be established.

![Development recall by matcher and condition](dev_recall.png)

## Reproduction

Run from the repository root in Python 3.11. Install the dependencies in scripts/registration/requirements.txt with a PyTorch wheel suitable for the device. These development runs used torch 2.7.0+cu128 and torchvision 0.22.0+cu128 on the CPU of 5090gpu-edge-11. Set HTTPS_PROXY to the server proxy for downloads.

```bash
bash scripts/registration/fetch.sh
export OPENBLAS_NUM_THREADS=1
for matcher in xfeat lightglue; do
    threads=4
    threshold=3
    if [[ $matcher == xfeat ]]; then
        threads=3
        threshold=2
    fi
    python scripts/registration/matches.py --matcher "$matcher" --split dev --device cpu --threads "$threads"
    python scripts/registration/evaluate.py --matcher "$matcher" --split dev --device cpu --output "results/${matcher}_dev_thresholds.csv"
    python scripts/registration/evaluate.py --matcher "$matcher" --split dev --device cpu --threshold "$threshold" --methods base ecc patch --output "results/${matcher}_dev.csv"
done
python scripts/registration/report.py results/lightglue_dev.csv results/xfeat_dev.csv --plot results/dev_recall.png
```

## RTX 5090 replication

The development models and thresholds above were kept fixed. PyTorch 2.7.0+cu128 allocated and summed 4,096 CUDA float values on device 0 (compute capability 12.0, driver 570.153.02). Matching ran on the RTX 5090, while robust estimation and the pixel refinements ran on the Intel Core Ultra 7 265K. The two CUDA front ends ran sequentially. CPU figures came from the original development runs with concurrent jobs. Timings include extraction of both images and matching, exclude decoding, and synchronize CUDA before recording elapsed time. The reference extraction time is charged to every pair. Treat these as observed medians under the recorded conditions.

| Matcher and device | Median front end, ms | Baseline AUC at 1 / 3 / 5 px | Local patch AUC at 1 / 3 / 5 px | ECC AUC at 1 / 3 / 5 px |
|---|---:|---|---|---|
| XFeat, CPU | 99.43 | 45.70 / 70.84 / 78.59 | 45.27 / 72.41 / 80.11 | 26.44 / 55.03 / 65.83 |
| XFeat, RTX 5090 | 5.27 | 45.62 / 71.00 / 78.61 | 45.20 / 71.95 / 79.83 | 26.46 / 55.01 / 65.69 |
| SuperPoint + LightGlue, CPU | 1049.48 | 41.64 / 72.72 / 81.62 | 44.90 / 72.32 / 80.15 | 27.25 / 55.96 / 66.77 |
| SuperPoint + LightGlue, RTX 5090 | 10.37 | 41.57 / 72.51 / 81.49 | 45.61 / 73.21 / 80.93 | 27.26 / 55.93 / 66.73 |

Repeat the match and fixed-threshold evaluation commands above with `--device cuda` and the output paths `results/${matcher}_cuda_dev.csv`. The `front_ms` and `ms` columns contain separate per-pair front-end and post-matching measurements.
