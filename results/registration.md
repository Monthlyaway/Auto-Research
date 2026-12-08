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

## Development and frozen confirmation plan

The next fixed comparison uses the scene split committed in 70aff91. Methods and thresholds were chosen on the 24 development scenes. Both matchers will run on all remaining 84 scenes (420 pairs). The primary method chooses a motion family using the mean capped residual in 6 × 6 spatial cells, then uses joint photometric and sparse geometric refinement when the full homography wins. Its comparators are the original fit, lower-order selection alone, direct local normalized cross correlation, and the joint objective without model selection. Fix the 1 px AUC as primary, keep the 3 and 5 px AUCs, and report viewpoint scenes explicitly. The bootstrap resamples scenes. This is a test of within-benchmark transfer. It supplies no evidence of external transfer or novelty on its own.

| LightGlue with RTX 5090 extraction, 120 development pairs | AUC at 1 / 3 / 5 px | Δ at 1 px | Median post-matching ms | Decision |
|---|---|---:|---:|---|
| PoseLib | 41.57 / 72.51 / 81.49 | — | 4.3 | Anchor |
| Robust local NCC | 44.68 / 73.42 / 81.66 | +3.11 | 34.7 | Closest direct objective comparator |
| NCC with robust original-match residual | 47.11 / 74.66 / 82.45 | +5.54 | 34.5 | Retain |
| Nested motion families | 46.37 / 73.80 / 82.26 | +4.80 | 5.4 | Gain concentrated in illumination scenes |
| Nested families and joint objective | 50.30 / 75.28 / 82.82 | +8.73 | 32.5 | Freeze for confirmation |
| Re-match rectified image with XFeat | 44.51 / 72.75 / 81.28 | +2.94 | 35.9 | Baseline for target resampling |
| Four quarter-pixel lattice offsets | 47.49 / 74.38 / 82.51 | +5.92 | 89.3 | Higher cost |
| Four larger offsets | 38.10 / 67.68 / 77.44 | −3.47 | 121.1 | Worse across thresholds |

For the nested-family result, removing the explicit identity candidate produced the same scores to two decimal places. Translation can still express identity and much of the development gain occurs on static cameras. Refitting with sparse correspondences and robust image blocks adds about 4.4 points on the viewpoint subset. The full primary method gains 4.06 points there at 1 px and 0.14 at 5 px.

### Relationship to prior work

Woodford's least-squares NCC already normalizes intensities per patch, differentiates the normalization, and robustifies the summed residual per patch with a Geman–McClure kernel. The paper evaluates homographies and compares regular blocks with sparse oriented edgelets. Its reference pipeline initializes a homography with SIFT and robust estimation before photometric refinement. Our NCC comparator implements its objective with textured regular blocks, a forward additive update and a 10-step cap. This is a reimplementation of the objective, distinct from a reproduction of the MATLAB configuration or its reported scores. Our joint variant retains a robust sparse reprojection loss throughout optimization. The nested choice uses spatially aggregated sparse residuals. Novelty of either addition is unestablished. [Paper](https://arxiv.org/abs/1810.04320) · [Reference homography pipeline](https://github.com/ojwoodford/image-align/blob/master/geometry/homography_align_images.m)

Cao et al. already re-sample a learned correlation volume using the current homography, regress iterative corner updates, and use motion aggregation for scenes with moving objects. Patch2Pix already refines coarse matches to pixel-level coordinates using trained proposal refinement. Our rectification experiment re-runs a frozen sparse extractor under known pixel shifts and explicitly undoes the shifts. The measured development gain compared with a single re-match is 2.98 AUC points at 1 px, with higher computation. Neither the general use of aligned features nor pixel-level rematching supports a novelty claim. [Iterative Deep Homography Estimation](https://openaccess.thecvf.com/content/CVPR2022/html/Cao_Iterative_Deep_Homography_Estimation_CVPR_2022_paper.html) · [Patch2Pix](https://arxiv.org/abs/2012.01909)

Use evaluate.py with the fixed threshold above and methods `base ncc joint order order_joint`. Reproduce the lattice experiment with `python scripts/registration/rectify.py --matcher lightglue --threshold 3 --split dev --output results/lightglue_rectify_dev.csv`.

## HPatches frozen results

The preselected method and all four controls completed 420 pairs for each matcher. The original CPU and CUDA development CSVs remain separate. AUC improvements use unrounded per-pair scores.

| Matcher | Method | Overall AUC at 1 / 3 / 5 px | Viewpoint AUC at 1 px | Median post-matching ms |
|---|---|---|---:|---:|
| LightGlue | PoseLib | 37.50 / 68.91 / 79.43 | 32.46 | 4.4 |
| LightGlue | Local NCC | 43.05 / 71.02 / 80.54 | 39.09 | 36.4 |
| LightGlue | Joint objective | 42.92 / 71.64 / 80.97 | 38.30 | 37.0 |
| LightGlue | Nested families | 42.89 / 70.78 / 80.56 | 32.04 | 5.2 |
| LightGlue | Frozen nested families + joint objective | 46.77 / 72.97 / 81.78 | 37.52 | 31.9 |
| XFeat | PoseLib | 38.54 / 64.98 / 74.65 | 20.54 | 12.3 |
| XFeat | Local NCC | 41.84 / 68.82 / 78.19 | 36.10 | 48.6 |
| XFeat | Joint objective | 42.92 / 68.72 / 77.81 | 33.39 | 49.3 |
| XFeat | Nested families | 41.90 / 66.27 / 75.50 | 20.41 | 14.1 |
| XFeat | Frozen nested families + joint objective | 47.51 / 70.48 / 78.93 | 32.70 | 44.3 |

The frozen method improved 1 px AUC over PoseLib by 9.28 points for LightGlue [6.74, 11.82] and 8.97 for XFeat [6.49, 11.48], using 95% paired intervals over 84 scenes. Against local NCC the gains were 3.73 [1.03, 6.52] and 5.67 [2.55, 8.71]. The advantage over local NCC was concentrated in the illumination scenes. On the 44 viewpoint scenes, the differences against NCC were −1.58 [−3.97, 0.57] and −3.40 [−5.92, −1.16]. This limits the case for the added complexity when viewpoint change drives the task. GPU front-end medians were 11.74 ms for LightGlue and 5.31 ms for XFeat. CPU post-matching costs are shown separately.

![Frozen recall curves by matcher and condition](heldout_recall.png)

To reproduce, generate both CUDA match caches with `--split test`. Run evaluate.py with the method list in the frozen plan and `--split test`, retaining thresholds 3 and 2. Pass the resulting fixed-threshold CSVs to report.py.
