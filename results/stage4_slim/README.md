# SLiM-scale MegaDepth training and controlled comparisons

## Frozen training schedule

The release at Band-127/SLiM commit `8b34762c836e80f142d013d7e83e63d05efca1e3` ships 368 training subsets from 153 physical scenes. After its positive-overlap filter, the source contains 8,862,673 eligible entries, 8,858,208 distinct directed image pairs and 6,105,188 unordered pairs. The paper describes 38,300 pairs. In the released sampler, each subset contributes 100 draws with replacement per epoch. The public epoch-18 checkpoint stores global step 116,546, consistent with 19 × ceil(36,800 / 6).

We preserved every training subset. Our seed-66 schedule draws 36,800 times per epoch for 19 epochs, totaling 699,200 scheduled draws across 512,949 distinct directed pairs. The independent validation list has 4,400 directed pairs from 44 overlap subsets in 16 other scenes. It uses up to 100 unique entries per subset with seed 20261209. All official training scenes, both MegaDepth-1500 scenes and all eight scenes in the release's additional test list were excluded from validation. The 69,581 image/depth assets are the union across the full schedule and validation. Per-epoch counts and checksums are in `summary.json`. Actual consumed draws and optimizer steps are written after completed gradient updates to the run's `progress.json`.

Our network is the location and covariance refiner initialized from scratch on a frozen AffineLoMa-B front end. The network consumes patches from the long-side-1024 grayscale padded canvas. DaD and DeDoDe retain their own internal feature resolutions. Depth supervision calls the authors' warp function on both original Cornell depth maps, camera matrices and relative poses. The refiner uses a conditional Student-t likelihood for recoverable displacements and an acceptability loss on depth-valid matches. Each update accumulates six sampled pairs on one RTX 5090, with two pairs in the last batch of each epoch. AdamW uses LR 0.001 and decay 0.01 from the released checkpoint. The paper lists decay 0.1. The source multiplies global step by the global batch size in its warmup condition, so 18,400 warmup units correspond to about 3,067 optimizer updates at batch six. Checkpoint selection maximizes independent validation pose AUC at 5° with earliest ties. The published SLiM checkpoint is used only for its baseline.

Archive SHA-256 and input checksums are in `summary.json` and `training-config.json`. From the main repository, run `scripts/stage4/slim_index_fetch.py`, extract `data/megadepth/*` from the resulting 7z archive, then run `slim_plan.py`. The asset services run `slim_bulk_images.py`, `slim_images.py` and `slim_depth_stream.py`. For exact replay, copy the committed `startup-order.json` into the plan directory. Start or resume the same run with `bash scripts/stage4/run_slim_refiner.sh`. The common data and checkpoint root is `/data/edge/nfs/ycy/auto-research/slim-megadepth`. Large assets stay there. The 5090 trainer service is `autoresearch-stage4-slim-refiner-v5`, with log `outputs/stage4-slim-refiner-v5.log`. The training-only cache uses lossless native descriptor tensors. Fresh inference is used for end-to-end comparisons. The earlier synthetic and TUM checkpoints are separate comparisons.

The first optimizer batch used six distinct pre-drawn pairs from scene 0559 that had both images and depths available. Its original positions were 1143, 2559, 3505, 4675, 6415 and 6668 (zero-based). The six were selected before optimization in their original rank order. The remaining 36,794 first-epoch ranks keep their original ordering. This is an ordering deviation from a fully shuffled epoch, and does not alter any draw's multiplicity or pair-specific proposal seed. The first update used six labeled pairs, 2,153 depth-consistent points and 1,934 positives. All twenty parameter tensors had nonzero Adam first moments. The checkpoint audit is reproducible with `scripts/stage4/slim_progress.py`. `autoresearch-stage4-slim-selected-bench-v1` waits for all 19 epochs and the validation-selected checkpoint before running the three held-out evaluations.

## HPatches

RTX 4090 D, Core i9-14900K, driver 575.57.08, Torch 2.7.1+cu126, OpenCV 4.12.0. Both methods read both original images for each measured pair, use the same short-side-480 grayscale input, subsample at most 1,000 valid correspondences with a fixed pair seed, and solve with OpenCV RANSAC at 3 px. One pair warmed each method and subsequent method order alternated. Elapsed time includes read/resize, matcher-specific preprocessing, correspondence extraction, subsampling and homography solution. Both methods succeeded on every pair.

| Method | Pairs | Corner AUC at 3 / 5 / 10 px (%) | End-to-end median / P90 (ms) |
|---|---:|---:|---:|
| SLiM official checkpoint | 540 | 58.17 / 67.33 / 75.92 | 48.33 / 62.53 |
| AffineLoMa-B | 540 | 61.10 / 74.33 / 85.50 | 162.94 / 170.93 |
| SLiM official checkpoint, held-out only | 420 | 58.99 / 68.34 / 77.21 | 48.60 / 61.37 |
| AffineLoMa-B, held-out only | 420 | 60.31 / 74.15 / 85.96 | 163.21 / 170.93 |

SLiM reports 69.4 / 78.2 / 86.3 in its HPatches table. Our comparison matches the sequence count, short-edge size and maximum budget. Our seeded subsampling, grayscale AffineLoMa input, valid-region masking, OpenCV solver and threshold are explicit local choices. The released repository has no HPatches evaluator. Our SLiM run obtains 11.23 percentage points less AUC at 3 px than its published value. The paired records, all split scores, run configuration and latency figure are in this directory. The measuring code is `scripts/stage4/slim_hpatches.py`. Edge-04 installs SLiM dependencies in its per-experiment `artifacts/slim-overlay`, including the upstream oflex extension built with CUDA 12.9 and the cp312 Torch 2.7 CUDA wheels for mamba-ssm 2.2.5 and causal-conv1d 1.6.0.

## Matched-budget dense MegaDepth control

Each row uses the same 1,500 pairs and five trials, 500 sampled observations, each method's unmodified initial pose and the common central refit. Within each preset the source and target coordinates and initial poses are identical. RoMa v2 supplies its own conditional target precision for the weighted rows. The paired errors and summary are in `megadepth-dense-refit-trials.csv.gz` and `megadepth-dense-refit.csv`.

| RoMa v2 configuration | Target weight | AUC at 5° / 10° / 20° (%) |
|---|---|---:|
| Fast | Equal | 64.66 / 76.98 / 85.49 |
| Fast | Native | 65.73 / 77.72 / 85.90 |
| Fast | Shuffled native | 64.75 / 77.06 / 85.59 |
| MegaDepth benchmark preset | Equal | 67.65 / 80.02 / 88.20 |
| MegaDepth benchmark preset | Native | 68.60 / 80.71 / 88.63 |
| MegaDepth benchmark preset | Shuffled native | 67.63 / 79.98 / 88.19 |

The existing TUM-trained sparse ensemble scored 68.95 / 80.83 / 88.75 with the same budget and central refit, using AffineLoMa observations. Its AUC at 5° exceeds the weighted dense benchmark preset by 0.36 percentage points. These are frozen baseline comparisons.

## Sources

- [SLiM paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Choo_Scalable_Feature_Matching_via_State_Space_Modeling_and_Sparse_Correlation_CVPR_2026_paper.pdf)
- [SLiM release](https://github.com/Band-127/SLiM/tree/8b34762c836e80f142d013d7e83e63d05efca1e3)
- [RoMa v2 evaluation](https://github.com/Parskatt/RoMaV2)
