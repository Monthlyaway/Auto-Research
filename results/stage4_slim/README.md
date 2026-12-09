# SLiM-scale MegaDepth training and controlled comparisons

## Frozen training schedule

The release at Band-127/SLiM commit `8b34762c836e80f142d013d7e83e63d05efca1e3` ships 368 training subsets from 153 physical scenes. After its positive-overlap filter, the source contains 8,862,673 eligible entries, 8,858,208 distinct directed image pairs and 6,105,188 unordered pairs. The paper describes 38,300 pairs. In the released sampler, each subset contributes 100 draws with replacement per epoch. The public epoch-18 checkpoint stores global step 116,546, consistent with 19 × ceil(36,800 / 6).

We preserved every training subset. Our seed-66 schedule draws 36,800 times per epoch for 19 epochs, totaling 699,200 scheduled draws across 512,949 distinct directed pairs. The independent validation list has 4,400 directed pairs from 44 overlap subsets in 16 other scenes. It uses up to 100 unique entries per subset with seed 20261209. All official training scenes, both MegaDepth-1500 scenes and all eight scenes in the release's additional test list were excluded from validation. The 69,581 image/depth assets are the union across the full schedule and validation. Per-epoch counts and checksums are in `summary.json`. Actual consumed draws and optimizer steps are written after completed gradient updates to the run's `progress.json`.

Our network is the location and covariance refiner initialized from scratch on a frozen AffineLoMa-B front end. The network consumes patches from the long-side-1024 grayscale padded canvas. DaD and DeDoDe retain their own internal feature resolutions. Depth supervision calls the authors' warp function on both original Cornell depth maps, camera matrices and relative poses. The refiner uses a conditional Student-t likelihood for recoverable displacements and an acceptability loss on depth-valid matches. Each update accumulates six sampled pairs on one RTX 5090, with two pairs in the last batch of each epoch. AdamW uses LR 0.001 and decay 0.01 from the released checkpoint. The paper lists decay 0.1. The source multiplies global step by the global batch size in its warmup condition, so 18,400 warmup units correspond to about 3,067 optimizer updates at batch six. Checkpoint selection maximizes independent validation pose AUC at 5° with earliest ties. The published SLiM checkpoint is used only for its baseline.

Archive SHA-256 and input checksums are in `summary.json` and `training-config.json`. From the main repository, run `scripts/stage4/slim_index_fetch.py`, extract `data/megadepth/*` from the resulting 7z archive, then run `slim_plan.py`. The asset services run `slim_bulk_images.py`, `slim_images.py` and `slim_depth_stream.py`. For exact replay, copy the committed `startup-order.json` into the plan directory. Start or resume the same run with `bash scripts/stage4/run_slim_refiner.sh`. The common data and checkpoint root is `/data/edge/nfs/ycy/auto-research/slim-megadepth`. Large assets stay there. The 5090 trainer service is `autoresearch-stage4-slim-refiner-v5`, with log `outputs/stage4-slim-refiner-v5.log`. The training-only cache uses lossless native descriptor tensors. Fresh inference is used for end-to-end comparisons. The earlier synthetic and TUM checkpoints are separate comparisons.

The first optimizer batch used six distinct pre-drawn pairs from scene 0559 that had both images and depths available. Its original positions were 1143, 2559, 3505, 4675, 6415 and 6668 (zero-based). The six were selected before optimization in their original rank order. The remaining 36,794 first-epoch ranks keep their original ordering. This is an ordering deviation from a fully shuffled epoch, and does not alter any draw's multiplicity or pair-specific proposal seed. The first update used six labeled pairs, 2,153 depth-consistent points and 1,934 positives. All twenty parameter tensors had nonzero Adam first moments. The checkpoint audit is reproducible with `scripts/stage4/slim_progress.py`. `autoresearch-stage4-slim-selected-bench-v1` waits for all 19 epochs and the validation-selected checkpoint before running the three held-out evaluations.

## Training input provenance and resumed progress

The CPU-only 5090 service `autoresearch-stage4-slim-training-curve-v1` reads each observed `last.pt` and retains its SHA-256, cumulative losses, supervision counts and optimizer step in `refiner-affineloma-seed66/checkpoint-metrics` on the shared volume. The first recorded loss interval covers updates 1–250. Subsequent interval means come from differences of saved epoch totals. Run `scripts/stage4/slim_training_curve.py plot` to regenerate the loss figure and interval table. Completed epoch validations add pose AUC to the figure.

The original 5090 trainer crossed steps 50, 100, 150 and 200 in epoch 1. Step 200 contains 1,200 supervised draws from 152 training scenes, 421,225 depth-consistent parent matches and 374,129 positives. These counts come from the optimizer checkpoint. The frozen draw array, the recorded first-batch permutation, the per-pair seeds, six-pair updates and 19-epoch schedule govern the run. Asset availability controls the order in which files are fetched. The trainer consumes their original scheduled ranks.

On Edge-04, the two user services `autoresearch-stage4-edge-depth-priority-v1` and `autoresearch-stage4-edge-image-priority-v1` read the shared persisted cursor and look ahead 384 draws (64 batches). Scripts and JSONL logs are under `~/.local/state/auto-research/stage4-edge-{depth,image}-prefetch.*`. The identically named scripts in `scripts/stage4` are copies of the deployed versions. They run on CPU. The frozen feature tensors come from the 5090. The dataset index, camera matrices, poses, depth warp, grayscale decoding, long-edge resize and padding use the training configuration above.

Existing D2-Net images are reused. For missing views the Edge image worker requests the exact named Cornell MegaDepth v1 undistorted JPEG from the Kaggle mirror. It checks the original pixel dimensions against both the HDF5 depth grid and twice the principal point of the indexed intrinsics (one-pixel tolerance), then records the source member and JPEG SHA-256 in the cache. The depth worker checks the mirror byte-for-byte on the existing Cornell reference `0559/dense0/depths/3355457523_4511495200_o.h5`. The two JPEG releases can have different compression. The operator's four comparison images gave 99th-percentile optical flow displacements of 0.043–0.068 px after resizing to long edge 1024. This is a four-image measurement. File-specific source identifiers matter for replay. The D2-Net extractor and the Edge image worker publish completed images with create-if-absent links, preserving the input used for cached features.

An independent check on two training views each from 0240 and 0559 used OpenCV Farnebäck flow over the entire resized image with the parameters in `scripts/stage4/slim_jpeg_control.py`. Per-image P99 ranged from 0.124 to 0.165 px, and mean absolute intensity differences ranged from 1.09 to 1.67 on the 0–255 scale. `jpeg-control.csv` identifies the images, checksums and individual measurements. Both controls characterize JPEG differences on their respective samples. Neither estimates downstream pose error.

The six draws at epoch-1 cursor positions 6 through 11 include one pair each from `0036`, `0237`, `0326`, `0027`, `0240` and `0478`. Both `0240` views use D2-Net. The other ten views use the Cornell mirror. Run `scripts/stage4/slim_batch_audit.py` for the two filenames per pair, original dimensions and digests of the original image, resized pixels, HDF5 and frozen features. The result is saved to `batch-000002.json`.

At step 200 the per-file API began returning sustained HTTP 429 responses. The two existing Edge services now use HTTP byte ranges against the same four version-1 Kaggle bundles, with member names, uncompressed sizes and CRC32 checked against their ZIP64 directories. The indices contain all 69,581 required depth members and all corresponding image members. The 5090 service `autoresearch-stage4-slim-mirror-index-v2` uses the system Python to index the bundles and refresh their temporary read URLs. The URLs stay outside Git. An existing HDF5 from 0086 and an original JPEG from 0036 matched the range reader byte-for-byte. The previously missing 0086 image reached the shared cache through this path. Idle prefetch capacity covers validation assets from the frozen disjoint validation list. The original trainer owns feature production on cache misses and the Edge depth worker owns new HDF5 files. Earlier bulk depth and GPU feature workers have been retired.

The two existing Edge workers also prepare the frozen validation list while training is active. Each worker interleaves one missing validation asset after eight missing train assets when possible. This changes fetch priority only. The 64-batch training window, training process, checkpoint cadence and sampling plan remain as recorded above.

The 5090 later waited for the 0080 image `3580038249_4439375af3_o.jpg` at cursor 9,685. Edge verified the original 945 × 1,280 image dimensions against the HDF5 and camera calibration, then published the resized image. The trainer completed that six-pair batch at step 1,615. All twelve views came from the Cornell mirror. Their JPEG source hashes, dimensions, depth hashes, resized pixel hashes, frozen 5090 feature hashes and original schedule ranks are in `batch-001615.json`. Reproduce the audit with `scripts/stage4/slim_batch_audit.py --step 1615`. The optimizer audit also checks the train array and first-epoch order against the hashes stored in the checkpoint and records the digest of its consumed schedule prefix.

After checkpoint selection, the queued 5090 benchmark times three pipelines on each official image pair. These are frozen AffineLoMa with the initial geometric solver, the same parent with equal-weight refitting, and the selected network with learned targets and covariance. The order cycles through all six permutations after a separate warm-up per pipeline. Each timed arm reads the originals and computes matches independently. It records timings for reading, matching, the optional refiner and solving, and verifies exact equality of source and target candidates across arms. Additional coordinate-only, covariance-only and shuffled-covariance arms use the same candidates for accuracy. The report includes median and P90 latency, all failed trials, and separate HPatches summaries for the 540 published pairs and the 420 pairs from held-out scenes.

The evaluation maps LoMa's edge-origin pixel coordinates to the chart used by each released evaluator. RoMa v2's ScanNet-1500 evaluator subtracts 0.5 after scaling both views to short edge 480. Its MegaDepth-1500 evaluator scales to long edge 1,200 and passes the coordinates directly to the solver. LoMa's HPatches evaluator subtracts 0.5 before applying the reference homography. We apply these conversions equally to all arms after computing image patches and learned displacements. The earlier HPatches SLiM comparison below used the local convention that passed both matchers' returned coordinates directly to OpenCV.

## Independent validation controls

The Edge-04 user service `autoresearch-stage4-validation-control-v1` evaluates all 4,400 validation pairs from 16 independent scenes. It runs `scripts/stage4/slim_validation_control.py` in the Edge experiment workspace. Its log is `outputs/stage4-validation-control.log`. Pair-indexed results, code and weight hashes and a final aggregate are written under `slim-megadepth/validation-control-edge04`. Each pair can run when both images and depths are available. The 4090 D produces its own feature cache. The 5090 trainer continues selecting epochs using its own validation run.

All control arms share the same at-most-500 raw correspondences, seed, OpenCV essential-matrix initialization and calibration. The parent is scored both before and after the equal-weight refit. The three oracle arms use the released depth warp to replace recoverable targets, retain only recoverable targets, or do both. A target is recoverable when it passes the depth-consistency check and lies within 5 resized pixels of the original target. This uses reference pose and depths. It measures how much of the validation pose error could be recovered by accurate coordinates or rejection. Only the full set contributes an aggregate, including failures.

The 5090 CPU service `autoresearch-stage4-validation-report-v1` waits for the Edge aggregate and runs `scripts/stage4/slim_results.py validation-controls`. It checks every image-pair ID, retains 90-degree failure penalties, recomputes all five arms, and estimates paired AUC@5 differences with a percentile bootstrap over 16 whole scenes (2,000 resamples, seed 20261209). The archive includes per-pair errors, per-scene scores and full-set differences.

## SLiM pose baselines

We checked every image pair against the public test indices on MegaDepth-1500 and ScanNet-1500 and reconstructed AUC from all 7,500 trial errors per row. Both runs use the released MegaDepth-trained checkpoint. The ScanNet numbers measure outdoor-to-indoor transfer. For native preprocessing and solving we used the authors' resize, mask, camera scale and 0.275 px RANSAC path in FP32. For the common protocol we used the Stage 4 coordinate frame, FP16 matching and RoMa v2's five-point estimator at 0.5 px. These rows differ in both matching and solving. Within each protocol, the 500-point arm subsamples the same matches as its all-points arm.

| Data | Protocol | Budget | Pose AUC at 5° / 10° / 20° (%) | Failed trials / 7,500 |
|---|---|---:|---|---:|
| MegaDepth | SLiM native preprocessing and solver | All | 54.28 / 69.82 / 81.36 | 39 |
| MegaDepth | SLiM native preprocessing and solver | 500 | 52.21 / 68.08 / 80.03 | 52 |
| MegaDepth | Common | All | 46.48 / 62.76 / 75.36 | 40 |
| MegaDepth | Common | 500 | 45.36 / 61.48 / 74.33 | 65 |
| ScanNet | SLiM native preprocessing and solver | All | 13.40 / 27.43 / 41.83 | 2 |
| ScanNet | SLiM native preprocessing and solver | 500 | 12.02 / 25.30 / 39.45 | 8 |
| ScanNet | Common | All | 13.58 / 28.16 / 43.03 | 3 |
| ScanNet | Common | 500 | 12.64 / 26.27 / 40.96 | 6 |

The native-preprocessing rows use the local five-trial aggregation with every pair and shuffle retained. The released Lightning module constructs one identifier per image pair while its pose evaluator emits five errors per image pair. Our archive preserves all five trials explicitly. The `pose-{native,common}` CSV files and configurations allow recomputation with `scripts/stage4/slim_results.py`.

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
