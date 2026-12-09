# Recent released baselines

## Reproduction on CA-Homo

The released models processed all 4,200 Coordinate-v2 image pairs on the RTX 4090 D. The 33 videos are grouped into the existing five categories. We average pairs within each category and weight categories equally. For the release-style score, each of the six annotated correspondences receives the smaller of two errors, forward at the source point or backward at the annotated target. A deployed forward map cannot make this choice. The directed columns always evaluate the source-to-target prediction. Our extraction resizes decoded JPEGs to 640 × 360. Frame extraction and JPEG encoding can differ across implementations.

| Model | Paper CA-Homo PME | Full release-style, px | Full directed, px | Dev directed, 300 | Held-out directed, 2,586 | RTX 4090 D median ms |
|---|---:|---:|---:|---:|---:|---:|
| CamFlow, released 24 bases | 0.32 / 0.33 | 0.32600 | 0.42108 | 0.40162 | 0.41823 | 39.48 |
| DMHomo HEM | 0.31 | 0.31490 | 0.40660 | 0.38924 | 0.40056 | 33.97 |
| RealSH ICCV release | 0.34 | 0.34519 | 0.42508 | 0.41355 | 0.43157 | 12.25 |
| Earlier frozen HomoGAN + residual and weighted tracks | — | — | — | 0.290 | 0.35812 | 41.33 |

The three release timings cover GPU input construction and synchronized model inference from resized BGR arrays, with batch size one. The previous pipeline time includes resizing and the CPU correction. The native HomoGAN forward-only time in our previous table used the RTX 5090. Edge-04 ran the releases sequentially under `autoresearch-modern-ca-v1`, with logs under `~/ycy/auto-research/strong-baselines-v1/outputs/`, evaluation revision `42f24e4`. Raw results preserve unique pair keys, split membership and timing. The separate RealSH annotation archive has the same SHA-256 as the Coordinate-v2 archive, and all 4,200 member arrays matched byte-for-byte. DMHomo's published evaluation script initializes each category with a zero. Reinstating those five entries changes 0.31490 to 0.31447.

On the same 23 held-out videos, the previously frozen HomoGAN correction had 0.04244 px lower directed error than released DMHomo (95% paired video interval 0.01096 to 0.06768, 19 of 23 videos). Differences against CamFlow and RealSH were 0.06011 [0.02512, 0.09872] and 0.07344 [0.02500, 0.11651] px. These comparisons concern six Coordinate-v2 points per pair. Foreground motion, dense camera flow and external annotations need separate evaluation. The predecessor's score under the published bidirectional rule is still unmeasured.

## What the releases already do

- **RealSH and DMHomo.** RealSH alternates dominant-plane motion estimation with realistic pair generation and label-preserving training. The TPAMI extension covers small and large baselines and refines training imagery with diffusion. DMHomo trains a conditional diffusion generator and a HomoGAN-derived estimator with motion and outlier supervision. Its estimator already predicts both directions. Our intervention acts on those estimated fields, or updates them with tracks from the observed images. The current numerical table uses the released RealSH ICCV checkpoint. [RealSH](https://arxiv.org/abs/2307.15353) · [TPAMI extension](https://doi.org/10.1109/TPAMI.2026.3669995) · [DMHomo](https://doi.org/10.1145/3652207)
- **CamFlow and CamFlow+.** CamFlow learns a hybrid basis and a probabilistic motion objective. CamFlow+ adds depth-dependent translation using intrinsics and depth-aware regularization. Its paper reports GHOF PME 0.51 and GHOF-Cam EPE 0.50 with in-domain training, versus 1.23 and 1.10 for zero-shot CamFlow. In the ICCV reference evaluator, the output named EPE uses masked flow and the full image denominator, and the output named PME compares against the homography field on the upper half image. We will verify which numerical columns match each reference output. The CamFlow+ S8 release lists its checkpoint and 12 bases as pending. [CamFlow](https://arxiv.org/abs/2507.22480) · [CamFlow+](https://arxiv.org/abs/2606.05915) · [S8 instructions](https://github.com/lhaippp/CamFlowPlus)
- **Local matching and refinement.** LoMa scales the data, descriptors and keypoint matching network. Its later affine extension learns the complete local 2 × 2 transform and evaluates affine accuracy on HPatches after filtering by ground-truth point error. RoMa v2 uses DINOv3, a dense matching stage, learned local refinement, bidirectional estimates, overlaps and precision matrices. Woodford directly optimizes robust patch-normalized photometric residuals for homographies. Our earlier HPatches variant selects a motion family from correspondences and retains a sparse reprojection term during NCC alignment. The earlier held-out gains over local NCC were concentrated on illumination scenes. [LoMa](https://arxiv.org/abs/2604.04931) · [Affine LoMa](https://arxiv.org/abs/2611.18170) · [RoMa v2](https://arxiv.org/abs/2511.15706) · [Direct NCC](https://arxiv.org/abs/1810.04320)

## Frozen HPatches comparisons

Each modern matcher uses its public path API, including distinct internal detector/descriptor resizes for LoMa. The fixed-information run saves short-side-480 grayscale pixels as lossless PNG. The native run passes original RGB images and maps results into the same 480-scale coordinate system for scoring. LoMa-B defaults to 2,048 keypoints. RoMa v2 uses the released precise setting and samples 4,096 correspondences. Each pair gets a fixed seed. The score is AUC of mean four-corner error. PoseLib thresholds are chosen independently for each input/matcher configuration to maximize mean 1/3/5 px AUC over 120 development pairs. The frozen comparisons use base, local NCC, joint, order and order_joint on all 420 previously reserved pairs.

LoMa-B selects 3 px on both input protocols. Its baseline development AUC at 1/3/5 px was 49.61/75.62/83.56 for gray and 50.02/76.68/84.58 for native RGB. GPU front-end median was 160.92 ms and 159.97 ms respectively on the 4090 D, including the model's internal file reads. These times are not directly comparable to earlier front ends timed from memory.

## Running the releases

From the repository root, install the previous registration environment and fetch frames and HPatches using the existing registration scripts. Camera source imports also require timm, accelerate, easydict, kornia, h5py, imageio, einops and the dependencies specified by the pinned model. The tested Edge-04 environment uses Python 3.12, torch 2.7.1+cu126 and torchvision 0.22.1+cu126. The separate HPatches environment adds einops 0.8.1, rich 14.2.0 and tyro 1.0.17 and uses RoMa's torch local-correlation fallback if the fused kernel is absent.

```bash
r=scripts/registration
bash "$r/recent/fetch_releases.sh"
.venv/bin/python "$r/recent/assets.py" camflow dmhomo
mkdir -p outputs
bash "$r/recent/run_ca.sh"
.venv/bin/python "$r/recent/camera.py" --model camflow --dataset ghof --output outputs/ghof-camflow.csv
.hp-env/bin/python "$r/recent/hpatches.py" --matcher loma_b --split dev
.hp-env/bin/python "$r/recent/hpatches.py" --matcher loma_b --split dev --native
.venv/bin/python "$r/evaluate.py" --matcher loma_b --device cuda --split dev --methods base --output results/loma_b_dev_thresholds.csv
```

Use `romav2_precise` for RoMa v2. Results for the original-image variant use the matcher suffix `_native` in the evaluator. The HPatches service `autoresearch-loma-dev-v1` stores its log in `outputs/loma-dev.log`. The next service `autoresearch-modern-dev-v1` runs both RoMa configurations and a 300-pair camera-motion development probe sequentially under `outputs/modern-dev.log`. Both run in the same isolated strong-baselines directory on Edge-04.

## Motion correction probe

We freeze an equal-weight average of the released forward field and the inverted backward field, using three fixed-point iterations with bilinear interpolation. A forward-only comparator and the inverse alone isolate the source of gain. A second control uses 17 × 17 initialized bidirectional LK, the existing cycle/patch gates and rank-weighted robust projective residual fit on top of each initial field. All methods retain the released dense camera-motion field. The tracking update has eight image-coordinate tangent modes. Development evaluates directed and published minimum-direction errors separately.

RoMa v2 precise also selects 3 px for both protocols. Development baseline AUC at 1/3/5 px was 54.86/78.83/85.46 for gray and 54.34/78.66/85.48 for native RGB. All four thresholds were fixed before computing their corresponding 420-pair test scores. Three pixels is at the edge of the original six-value grid, which limits the optimality claim for all four releases.

| 300 development pairs | Directed released → symmetric → tracks | Minimum-direction released → symmetric → tracks | Per-pair label oracle, directed |
|---|---:|---:|---:|
| CamFlow | 0.402 → 0.420 → 0.326 | 0.319 → 0.414 → 0.281 | 0.297 |
| DMHomo | 0.389 → 0.360 → 0.335 | 0.287 → 0.354 → 0.262 | 0.278 |

Equal-weight fusion reduced disagreement by construction but raised published PME with both models. One large-foreground CamFlow development pair had 0.75 px forward error and 26.44 px inverse error. Equal weighting raised its error to 13.08 px. Tracking alone reached 0.30 px. We select the tracks-only correction for both models before any correction is scored on the 23 reserved videos or GHOF-Cam. Primary CA comparison is the release-style minimum-direction PME across the same 2,586 held-out pairs, with directed PME, all 4,200 protocol scores, extra cost, and controls reported separately. For GHOF we use CamFlow and the identical correction at the image resolution, including the existing 17 px window. Hypothesis is reduced masked-flow EPE, with upper-half homography-reference PME as a separate outcome. All 254 examples are external confirmation. We freeze the same correction for exact-motion DAVIS validation with no change to the earlier generation or scoring protocol.

### HPatches held-out results

All four runs cover the same 420 pairs from 84 scenes. AUC uses mean four-corner error in short-side-480 coordinates. Brackets are paired scene-bootstrap 95% intervals on the AUC change, in percentage points. The measured front-end cost is the RTX 4090 D median per pair. The last column gives median CPU time for PoseLib alone and for the complete fit including order selection and joint refinement, on the 5090 host.

| Released front end | Base → order_joint AUC@1 | All, change [95% CI] | Viewpoint, change [95% CI] | Front end, ms | Fit, ms |
|---|---:|---:|---:|---:|---:|
| LoMa-B, gray 480 | 46.05 → 50.99 | +4.94 [3.23, 6.82] | +0.00 [−1.68, 1.58] | 161.21 | 9.07 → 31.26 |
| LoMa-B, native RGB | 46.07 → 51.27 | +5.20 [3.48, 7.07] | +0.31 [−1.47, 2.01] | 160.79 | 8.86 → 28.39 |
| RoMa v2 precise, gray 480 | 47.78 → 51.21 | +3.42 [2.10, 4.70] | +0.72 [−0.88, 2.28] | 428.40 | 23.50 → 47.07 |
| RoMa v2 precise, native RGB | 48.65 → 51.91 | +3.26 [1.96, 4.46] | +1.14 [−0.59, 2.74] | 423.34 | 23.45 → 46.62 |

Order selection alone accounts for +4.77 and +2.58 points overall on the two native RGB models. The illumination sequences frequently have identity ground truth. Evidence for improvement on genuine viewpoint change is inconclusive. Standalone local NCC lowered overall AUC on native RoMa v2 by 3.91 points [−6.69, −1.25]. All five method outputs are retained per pair. To regenerate recall curves and the split-specific 1/3/5 px tables, run `scripts/registration/report.py` with the four held-out CSVs and `--plot results/recent_hpatches.png`.

### RoMa v2 directional uncertainty

RoMa v2 already uses two endpoint covariances for Sampson-error relative-pose refinement and for uncertainty-aware MSAC on HyperSim. We evaluate that information in a homography model. Starting from the frozen native RGB PoseLib fit, we propagate source covariance through the local projective Jacobian, add target covariance and use the inverse to weight reprojection residuals. The square model-grid to image-coordinate conversion agrees with the release's precision rescaling. On 120 development pairs, uniform refitting changed AUC@1 by −1.46 points, scalar precision by +0.84, full precision by +1.42, and equal spatial-cell weights with full precision by +0.03. Full precision plus order selection gave +3.89 overall and +1.72 on viewpoint sequences. Freeze the full precision refit as the primary test of uncertainty, with scalar, uniform, cell balancing and order-plus-full controls on the native RGB 420-pair split. Other interventions have already been evaluated on this split. Its viewpoint result for this family is a follow-up and needs independent replication. [RoMa v2, §4.8 and supplement](https://arxiv.org/abs/2511.15706)

On the follow-up held-out split, full covariance changed overall AUC@1 from 48.65 to 48.98 (+0.33 [−0.78, +1.47]). Viewpoint AUC moved from 38.75 to 38.32 (−0.43 [−2.37, +1.51]). Scalar weights reached 49.71 overall, uniform refitting 47.29 and order plus full precision 51.12. Covariance-aware homography refinement has insufficient evidence of a gain over released correspondences with PoseLib, and we deprioritize this intervention.

## Frozen transfer of the track update

Both Edge-04 CA-Homo jobs completed all 4,200 pairs. Each released branch reproduced the earlier independent run with zero per-pair difference in both error columns. The tracks-only update was frozen at revision `68991da`. Changes below use 5,000 paired bootstrap draws, stratified by category and clustered by video for CA-Homo. GHOF-Cam lacks recording IDs, so its intervals resample items within each category and may understate uncertainty. The CA timing includes both directions, and GHOF timing includes the forward update.

| Data and outcome | Released → tracks, px | Change [95% interval], px | Median pair time, ms |
|---|---:|---:|---:|
| CA-Homo, 2,586 held-out, CamFlow bidirectional PME | 0.32522 → 0.30628 | −0.01894 [−0.03154, −0.00749] | 39.83 → 63.32, 4090 D |
| CA-Homo, 2,586 held-out, DMHomo bidirectional PME | 0.32265 → 0.30680 | −0.01585 [−0.02484, −0.00703] | 34.51 → 58.04, 4090 D |
| CA-Homo, held-out, CamFlow directed | 0.41823 → 0.36631 | −0.05192 [−0.06776, −0.03805] | Same run |
| CA-Homo, held-out, DMHomo directed | 0.40056 → 0.35536 | −0.04521 [−0.05799, −0.03397] | Same run |
| GHOF-Cam, 254 external, CamFlow masked-flow EPE | 1.09570 → 0.94003 | −0.15567 [−0.17026, −0.14132] | 37.96 → 61.62, 5090 |
| GHOF, same 254, upper-half homography PME | 1.22585 → 1.09211 | −0.13375 [−0.15584, −0.11264] | Same run |
| GHOF-Cam, per-item valid-pixel denominator | 1.48336 → 1.29417 | −0.18919 [−0.20680, −0.17155] | Same run |

On the complete CA-Homo protocol the release-style PME moves from 0.32600 to 0.29903 for CamFlow and from 0.31490 to 0.29256 for DMHomo. The held-out small-foreground category worsens by 0.0123 and 0.0077 px respectively on the bidirectional metric. On GHOF-Cam, masked EPE improves in all five conditions. The low-light category remains at 2.0775 px and its upper-half PME increases from 2.6944 to 2.7031. The ICCV zero-shot category means reproduce the published tables to two decimals. CamFlow+ reports **0.64 EPE and 0.64 PME for GHOF-fine-tuned CamFlow**, 0.50/0.51 for CamFlow+, and zero-shot RAFT and Sea-RAFT at 0.89 EPE. These stronger comparators motivate in-domain training and an optical-flow comparison. [CamFlow+ Tables II and III](https://arxiv.org/abs/2606.05915)

The ICCV implementation trains its ReLU mask output as a log variance in the stage-4 Laplace loss. Larger raw values in this release represent greater uncertainty. Our frozen heuristic gives higher weight to larger mask ranks. We retain the exact verified outputs, describe this as an empirical rank weighting and include a reversed-rank comparison. DMHomo uses a sigmoid mask in its own release. The learned model receives the raw rank and can learn its sign.

### Known background motion on external imagery

For 30 DAVIS validation videos, exact projective warps of 300 real images provide dense background truth. Applying separate foreground motion raises the corrected CamFlow error from 0.02254 to 0.43243 px. The per-pair basis oracle still reaches 0.01885 px with a moving foreground. This isolates residual motion selection as a remaining failure on this constructed task. Scene texture, inpainting and reflected borders influence transfer to natural video.

| Initial model | Whole image moves together, base → tracks | Independently moving foreground, base → tracks | Moving-foreground change [95% video interval] |
|---|---:|---:|---:|
| CamFlow | 0.14188 → 0.02254 | 0.65773 → 0.43243 | −0.22530 [−0.27960, −0.17559] |
| DMHomo | 0.10797 → 0.01113 | 0.55463 → 0.39061 | −0.16401 [−0.19665, −0.13472] |
| HomoGAN, saved basis | 0.13598 → 0.01559 | 0.67151 → 0.48100 | −0.19052 [−0.23152, −0.15438] |

At the single-pass HomoGAN student's completed first epoch, errors were 0.12301 and 0.63721 px. The foreground improvement over its saved-basis initialization was 0.03431 [0.02112, 0.05038] px, versus 0.19052 for its track teacher. The newer releases and the gyro-supervised comparisons take priority over further distillation.

Use `scripts/registration/recent/transfer_report.py` with `ca`, `ghof` or `davis` and the corresponding per-pair CSV. GHOF also accepts `--plot results/ghof_camflow.png`. The CA job on Edge-04 was `autoresearch-ca-confirm-modern-v1`. The 5090 jobs were `autoresearch-ghof-confirm-v1` and `autoresearch-davis-confirm-v1`.

## How much of the dense camera-motion benchmark is planar?

We evaluated three generic flow releases, with SEA-RAFT at two input scales. Each emits dense flow before any evaluation labels are loaded by the scorer. PoseLib fits a homography to its 8-pixel-spaced source grid with a fixed 1 px inlier threshold. All 254 image pairs enter every method. Both outputs use the identical official GHOF-Cam static mask and GHOF upper-half labels at original resolution. SEA-RAFT and WAFT load complete public checkpoints. The 4090 D timings cover RGB tensors already on the GPU through copying flow to CPU; the full plane column includes fitting and rendering on the CPU. Each model was evaluated serially on Edge-04. The baseline timings in other datasets use the boundaries stated above.

| Model | Dense → plane, masked EPE | Change [paired 95%] | Dense → plane, upper-half PME | Dense → plane, median ms |
|---|---:|---:|---:|---:|
| RAFT-Large, torchvision C_T_SKHT_V2, 12 updates | 0.7180 → 0.4899 | −0.2281 [−0.4423, −0.0175] | 1.6805 → 0.6794 | 37.37 → 86.10 |
| SEA-RAFT M, published Spring config at half scale, 4 updates | 1.0545 → 0.5543 | −0.5002 [−0.8915, −0.1349] | 1.6508 → 0.7374 | 12.01 → 58.93 |
| Same SEA-RAFT weights, native scale | 0.9743 → 0.4619 | −0.5124 [−1.0045, −0.0814] | 1.6749 → 0.6177 | 33.66 → 82.96 |
| WAFT A1, recommended tar-c-t checkpoint, native, 5 updates | 0.9880 → 0.8410 | −0.1470 [−0.5873, +0.3011] | 1.9963 → 1.2972 | 145.98 → 186.87 |

The native SEA-RAFT fit has lower masked EPE than the 0.50 reported for CamFlow+ and higher upper-half PME than its 0.51. We have no CamFlow+ per-pair predictions or paired interval against that method. Our SEA-RAFT and RAFT dense outputs differ from the paper's 0.89 entries; the CamFlow+ paper does not identify their exact inference settings and checkpoints in the table. The authors' newer WAFT model uses high-resolution feature warping and a different training corpus. The absolute ranking depends on both model and benchmark. On native SEA-RAFT the plane reduces Dark EPE from 2.990 to 0.789 but increases regular-scene EPE from 0.256 to 0.341. Different datasets are needed to distinguish suppression of flow noise and foregrounds from loss of real parallax. [SEA-RAFT](https://arxiv.org/abs/2405.14793) · [WAFT](https://arxiv.org/abs/2506.21526) · [CamFlow+](https://arxiv.org/abs/2606.05915)

The original GHOF paper describes human-assisted optical-flow annotation, inspection of warped images, motion-boundary editing, and selection of 5–8 correspondences for a separate homography. The dense flow and homography fields therefore have distinct construction. We fitted a diagnostic homography directly to dense valid label vectors on the same 8-pixel grid. Its masked EPE is 0.00486 in Fog, 0.08069 in Snow, 0.20491 in Dark, 0.30569 in Rain and 0.30609 in regular scenes. This fit uses test labels solely to measure geometric complexity. The two provided label fields themselves differ by 0.2380–0.6910 masked EPE across conditions. GHOF's original paper describes separate 254-pair clean and 276-pair challenging/synthetic-effect portions. All our GHOF-Cam numbers concern the released 254 pairs. [GyroFlow+, §4.1.3 and Fig. 10](https://doi.org/10.1007/s11263-023-01978-5)

Exact decoded frame hashes link the 254 test pairs into only 33 connected components. There are 3 components in regular, 4 in fog, 7 in dark, 9 in rain and 10 in snow. Distinct components may still belong to one recording. The intervals in this section resample components within condition, giving equal category weight. Under this stronger dependence correction the earlier CamFlow track update changes masked EPE by −0.1557 [−0.1909, −0.1179]. Individual-pair intervals in the earlier section are narrower. Rebuild this audit with `ghof_audit.py --output results/ghof_label_geometry.csv` and `flow_report.py` in `scripts/registration/recent`. Edge-04 jobs were `autoresearch-ghof-flow-v1`, `autoresearch-ghof-flow-v3` and `autoresearch-ghof-waft-v1`, with log `outputs/ghof-flow.log`. The final matched configurations use PoseLib 2.0.5 and WAFT uses timm 1.0.22. The transfer run `autoresearch-flow-transfer-v1` applies the same native SEA-RAFT and grid fit to CA-Homo and DAVIS.

### Transfer of the same SEA-RAFT homography fit

We applied the estimate frozen in `58cc149` to 33 real CA-Homo videos and both DAVIS warp conditions. Image pairs and scoring points are identical across methods within each dataset. CA uses 640 × 360 RGB inputs and two independently predicted directions. Its category-macro metric samples six labeled points per pair. DAVIS scores known projective motion at visible background points on 300 validation images, including when the foreground moves independently. It does not score the camera-induced component on that moving foreground. Timings below are medians on the RTX 4090 D and include rendering the projected field. Intervals are paired, clustered by video.

| Dataset and task | Dense → plane error (px) | Change [95% interval] (px) | Dense → plane time (ms) |
|---|---:|---:|---:|
| CA-Homo, full 4,200, bidirectional PME | 0.31372 → 1.18804 | +0.87432 [0.53985, 1.29114] | 35.39 → 80.11 |
| CA-Homo, 2,586 held-out, bidirectional PME | 0.30891 → 1.29699 | +0.98808 [0.61488, 1.46129] | 35.38 → 77.96 |
| CA-Homo, same held-out, directed error | 0.38465 → 1.52493 | +1.14028 [0.74053, 1.64628] | Same run |
| DAVIS, shared motion, background EPE | 0.07134 → 0.05319 | −0.01815 [−0.02035, −0.01598] | 17.80 → 32.56 across conditions |
| DAVIS, independent foreground, background EPE | 0.07831 → 0.19806 | +0.11975 [−0.02081, 0.33352] | Same run |

Projection raised held-out CA-Homo PME in each category. Low texture had the largest increase, 0.5543 → 2.9926 px. Comparing the corrected specialist models to unprojected SEA-RAFT on the same pairs, CamFlow changed PME by −0.00263 [−0.08629, +0.06950] and DMHomo by −0.00211 [−0.08987, +0.07169]. The paired data support a gain over each specialist's own released checkpoint and leave their gain over raw SEA-RAFT unresolved. The GHOF result therefore motivates testing actual camera-induced motion in a dataset with independent pose and depth. Rebuild the transfer tables with `transfer_report.py ca results/ca_sea_4090d.csv` and `transfer_report.py davis results/davis_sea_4090d.csv`.

### What does the actual gyro teacher score?

We applied the released per-stripe gyroscope homographies directly on all 254 GHOF-Cam pairs. With five equally weighted categories, the physical teacher obtains 0.64367 masked EPE and 0.53147 upper-half PME. The zero-shot SEA-RAFT plane achieves 0.46192 and 0.61765. The target discrepancy is particularly large in regular scenes, where gyro EPE is 0.87579 and PME is 0.32699. Learning to reproduce the rotation sensor can therefore improve validation against that sensor while losing on the intended camera-flow metric. Compare downstream predictions at checkpoints selected on training-domain validation only. `gyro_reference.py` recreates `ghof_gyro_sensor.csv`. The gyro reference uses synchronized sensor readings at test time.

The 9,568-pair training archive has SHA-256 `d141f1797fe0d125e39e016b9e62bb0e51f5baf47d469b61991fbaec15de4a21` on both hosts. The frozen split removed 27 pairs sharing an exact decoded image with the benchmark and 18 additional pairs sharing an image with validation. It retains 8,523 train pairs and 1,000 validation pairs. The source archive provides three files per pair and omits recording IDs. The 4090 D full fine-tune has 2,659,857 trainable parameters and measures initial validation sensor EPE of 0.67503 px. The job `autoresearch-camflow-gyro-full-v1` stores optimizer checkpoints, the parameter configuration and training curves in `outputs/camflow-gyro-adapt-v1` on Edge-04. Its parent launch, both SHA checks and the service name are recorded in `outputs/edge-gyro-launch.log` on the 5090.

### Same-scene overlap after exact-frame exclusion

An input-only retrieval audit found geometrically matching training images for 70 of 254 benchmark source frames, even after the exact-frame exclusions. Their seven frame-connected benchmark groups cover 79 pairs, including 34 Fog, 29 Dark and 16 Rain pairs. The image panel shows the most strongly supported retrieval per group. Several groups show the same road from the same viewpoint, and in some cases the same moving vehicle. Shared scene appearance alone does not establish shared camera displacement. GHOF-Final also needs its own overlap audit before interpreting transfer.

For each source image, we retrieved the eight highest normalized thumbnail correlations among distinct retained training pairs, considering both endpoints at 48 × 36. We matched full-resolution SIFT descriptors with the 0.75 ratio test, retained one best match per target feature and used a 2 px homography RANSAC. A verified neighbor requires at least 30 inliers, an inlier fraction of at least 45%, and an inlier convex hull covering at least 10% in each image. Stricter thresholding may miss transferred views. In validation, 50 of 1,000 queries have correlation above 0.98, mean absolute grayscale difference below 5 and source standard deviation above 10. We keep all declared training and metric protocols. Before obtaining the trained models' benchmark predictions, we freeze a secondary comparison on the remaining 175 test pairs from 26 groups, with equal category weights. These are pairs without a verified group match under this retrieval procedure. External CA-Homo and real mocap evaluations provide further tests of generalization.

Reproduce the image audit with `gyro_overlap.py --split results/camflow_gyro_adapt/split.json --output results/ghof_train_nearest.csv --local results/ghof_train_geometry.csv`. Then run `gyro_overlap.py --local results/ghof_train_geometry.csv --groups results/ghof_scene_overlap.csv --plot results/ghof_training_neighbors.jpg`.

![Test and retained training views from the seven geometrically matched groups](ghof_training_neighbors.jpg)

### How much can correspondence weights recover on gyro validation?

On the 1,000 fixed validation pairs the released CamFlow obtains 0.67540 px upper-half gyro EPE on the 16-pixel evaluation grid. Fixed track refinement gives 0.64196 px. Reversing the rank order yields 0.64196 px too. An audit of all 9,568 cached examples found identical confidence ranks at **all retained LK points** in 8,298/8,523 training pairs and 990/1,000 validation pairs. A tied rank is 0.5 for each track. The constant factor still affects regularization relative to the unit-weight control.

Giving every track in every validation pair its own bounded positive weight and taking 60 Adam steps against that pair's gyro target reduces EPE to **0.20780 px**. It improves on the fixed weights on all 1,000 pairs. Directly fitting eight coefficients to the target with IRLS gives 0.07525 px. Both diagnostics use the validation answer during fitting. The former quantifies recoverable error using the deployed robust solver and bounded gains; its finite optimization budget may leave headroom. Seed 23 of the shared image-features predictor completed its 40 epochs on the 5090. Its best upper-half validation EPE was 0.54572 px at epoch 39. Mask ranks alone provide little basis for this improvement. The independent GHOF-Cam metric measures a different physical quantity and will determine transfer.

Run `gyro_oracle.py --output results/ghof_gyro_validation_oracle.csv` and `gyro_rank_audit.py --output results/ghof_train_track_ranks.csv` in the recent registration script directory from the repository root. The CPU solver processes eight examples at a time. The basis, weight limits, number of updates and target grid are fixed in the scripts.

### GHOF-Final paired image degradation

The official GHOF-Final file contains 276 image pairs. Exact hashes of its full ground-truth arrays matched 241 distinct GHOF-Cam entries, with bytewise equality verified for the dense flow and the gyro homographies. Of the 241 matches, 176 have changes to both images, 56 have changes to one image and 9 have byte-identical images. The 35 remaining Final entries lack a unique matching clean label. Across the 241 matched pairs, the direct gyro predictor has exactly the same per-pair EPE on clean and Final inputs. Pooling all 276 as independent scenes would confound image-degradation effects with the benchmark composition.

GyroFlow+ already warps image features with gyro rotation, learns a foreground-sensitive fusion map across decoder scales, then predicts flow and a homography head. Its public pretrained checkpoint receives gyro data at inference. The comparison includes that checkpoint, the gyro-only control, RGB-only SEA-RAFT and SEA's RGB-only homography. Report official full-image endpoint error and PCK at 1 and 5 px per category. On paired frames additionally reuse the clean static mask to localize the change. Compute category-macro paired differences with shared-frame group resampling. Keep CPU/GPU runtimes separate. [GyroFlow+ paper](https://doi.org/10.1007/s11263-023-01978-5) · [Released inference code](https://github.com/lhaippp/GyroFlowPlus/blob/f2c9fab07272a7717a6576e0bde0a0cc3e672ea2/test.py)

From the repository root, run `bash scripts/registration/recent/fetch_ghof_final.sh`, then use `ghof_final_report.py --audit` to generate the binding manifest. Run `ghof_final.py --device cpu --output outputs/ghof-final-sea-cpu.csv`, adding `--model sensor_gyro` with a separate output for the sensor control. For the paired gyro/image baseline use `CUDA_VISIBLE_DEVICES="" gyroflow_reference.py --device cpu --output outputs/ghof-gyroflow-cpu.csv` with the same experiment Python and script directory. It strictly loads the step-418600 checkpoint, uses the original channel order, full bidirectional forward, replicated image padding and original unpadded gyro input. The upstream model chooses a device for its bases from global CUDA availability. On the 5090 host the full CPU jobs are `autoresearch-ghof-final-sea-cpu-v1` and `autoresearch-gyroflow-reference-cpu-v1`.

### Completed gyro weight training and independent transfer

All four runs completed 40 epochs on the RTX 5090. Three learned per-track predictors used seeds 23, 47 and 89. The one-parameter control learned global correction strength. Each checkpoint was selected only on the 1,000-pair gyro validation split. Replaying the selected weights on CPU recovered every best validation mean to within 1e−6 px.

| Method | Gyro validation EPE | GHOF-Cam masked EPE, 254 | Scene-screened masked EPE, 175 | Median 5090 ms |
|---|---:|---:|---:|---:|
| Released CamFlow | 0.67540 | 1.09570 | 1.63585 | 42.67 |
| Frozen rank | 0.64196 | 0.94003 | 1.44008 | 59.16 |
| Uniform tracks | 0.64192 | 0.92663 | 1.41718 | 59.42 |
| Learned global strength | 0.64552 | 0.95707 | 1.46939 | 59.17 |
| Learned per track, seed 23 | 0.54572 | 1.01059 | 1.48239 | 59.38 |
| Learned per track, seed 47 | 0.55914 | 1.02463 | 1.55072 | 59.25 |
| Learned per track, seed 89 | 0.55397 | 1.02266 | 1.52882 | 59.26 |
| Native SEA-RAFT, 1 px plane | — | 0.46192 | 0.53544 | 82.96 on 4090 D |

Learning per-track weights reduced the rotation-proxy validation error for all three seeds. All three increased mean downstream masked EPE against the frozen rank baseline. Seed 23 had the best gyro validation score. Its downstream difference against frozen ranks was +0.07056 px [−0.01179, +0.29748] on all pairs and +0.04231 [−0.03561, +0.26876] on the 175-pair scene-screened subset. Its secondary upper-half PME on all pairs changed by −0.00355 [−0.10228, +0.30141]. Relative to the strong SEA-RAFT plane, its masked EPE was higher by +0.54868 [+0.28990, +0.96620] on all pairs. More accurate imitation of this gyro teacher did not establish a downstream improvement. The point-oracle result on validation does not justify further compute on this training target.

[Per-pair benchmark predictions](gyro_tracks/ghof_5090.csv) · [All comparisons and paired intervals](gyro_tracks/ghof_summary.csv) · [Training curves](gyro_tracks/curves.png) · [Checkpoint hashes](gyro_tracks/checkpoints.sha256) · [Per-example validation replay](ghof_gyro_validation_learned.csv)

| GHOF method | Clean 254 full EPE | Final 276 full EPE | Same 241 labels, Final − clean EPE [95%] | CPU median ms |
|---|---:|---:|---:|---:|
| Native SEA-RAFT | 1.2612 | 1.8487 | +0.4970 [0.1990, 0.9464] | 2,177.5 |
| SEA-RAFT plane | 1.8793 | 1.8917 | +0.1118 [0.0725, 0.1673] | 2,240.8 |
| Released GyroFlow+ flow, with gyro | 1.0776 | 1.3336 | +0.2113 [0.1620, 0.2550] | 1,177.8 |
| Same network's homography head | 2.0251 | 1.8927 | +0.0110 [0.0027, 0.0181] | Same pass |
| Gyro only | 2.0548 | 1.9139 | 0.0000 [0.0000, 0.0000] | Unmeasured |

On all 530 records pooled within each condition, the released GyroFlow+ flow head has 1.21275 EPE and 95.765% PCK@5, close to the paper's 1.19 and 95.82%. On matched pairs the camera-mask degradation is +0.47912 px for dense SEA-RAFT, +0.10576 for its plane and +0.16961 for GyroFlow+. SEA-RAFT's largest mean full-flow increase is in fog, +1.56619 px [0.14976, 3.80291]. The best full-image EPE among these measured methods is the sensor-assisted flow head on both splits. The best static-mask clean EPE is the SEA-RAFT plane. Its clean all-image EPE increases by 0.61809 relative to dense SEA-RAFT. The benchmark target changes the ranking.

The repeated 254 clean SEA-RAFT static-mask scores had median absolute CPU/4090 D differences of 0.00022 px for dense and 0.00012 for plane, with maxima 0.02248 and 0.00653. CPU timings include network inference through host-accessible predictions, with the plane additionally including CPU fitting and rendering. The modern model used four threads, GyroFlow+ three, and they ran alongside other CPU jobs on the Core Ultra 7 265K. These timings describe this run. Rebuild the summary and figure using `ghof_final_report.py --files results/ghof_final/{sea_cpu,gyroflowplus_cpu,sensor}.csv --output results/ghof_final/comparison.csv --plot results/ghof_final/degradation.png`. [Per-method and paired results](ghof_final/comparison.csv) · [Change by image condition](ghof_final/degradation.png)

### Affine-LoMa development diagnostic

We retained the frozen native LoMa-B point matches and passed the exact local derivative of the annotated homography at each source keypoint to a diagnostic homography refit. The 120 development pairs include 60 viewpoint pairs. PoseLib point-only AUC@1 was 50.02 overall and 45.26 on viewpoint changes. A point-only robust linear refit achieved 48.82 and 42.46. With exact local derivatives and 64 px leverage the same refit achieved 60.43 and 60.71. At 4 px and 16 px leverage, viewpoint AUC@1 was 42.55 and 43.95. This is sensitivity to a label-provided local Jacobian. Learned derivatives may have too much error at the leverage needed to realize the gain.

Baráth and Hajder already derive homography constraints from local affines. ALoMa learns local affines and its release evaluates a Jacobian error after filtering matches by GT reprojection error. Our incremental question is whether the released affines can recover final four-corner accuracy using only a point-RANSAC consensus during inference. The synthetic exact-map check recovered all four corners to less than 1e−9 px. Run `affine_fit.py --cache outputs/matches/loma_b_native/cuda --output results/loma_affine_oracle_dev.csv`. The native RGB AffineLoMa-B matcher additionally stores per-match derivatives transformed to the common 480 px coordinate frame. The checkpoint SHA-256 is `ebdc34a2eaeb9514d254b25e491724411d9afb1fb9f5a22e2e2bac7cef97a2c2`. The 4090 D development service is `autoresearch-affine-loma-dev-v1`. [ALoMa](https://arxiv.org/abs/2611.18170) · [Released matcher](https://github.com/davnords/LoMa)

The released AffineLoMa-B ran on all 120 native-RGB development pairs. Its point-only consensus scored 50.08 AUC@1 overall and 44.90 on the 60 viewpoint pairs. Changing only the affine evidence at 64 px leverage gives the following comparison.

| Evidence at the same AffineLoMa-B keypoints | All AUC@1 | Viewpoint AUC@1 | All AUC@3 |
|---|---:|---:|---:|
| Point consensus | 50.08 | 44.90 | 76.66 |
| Point refit | 48.91 | 42.22 | 76.20 |
| Released affine predictions, 4 px | 48.99 | 42.34 | 76.02 |
| Released affine predictions, 16 px | 49.35 | 42.87 | 75.34 |
| Released affine predictions, 64 px | 38.28 | 29.76 | 71.36 |
| Exact annotated derivative, 64 px | 60.47 | 60.74 | 83.39 |

The released affines lost 11.80 points overall at the leverage that helped the oracle most. None of the tested leverages improved the point baseline. We closed this refit at development. The matcher took a median 165.7 ms on the RTX 4090 D. The base fit took 9.14 ms and the 64 px predicted-affine fit took 11.56 ms on the 5090 host CPU. Both fits consume the same cached correspondences. [Per-pair corners and fit timing](loma_predicted_affine_dev.csv)

### Camera geometry and flow selection on four real TUM recordings

All nine outputs were scored at identical coordinates, timestamps and pair counts. At the primary three-frame gap, the 892 pairs span four development recordings. The table averages EPE within each sequence, then gives each sequence equal weight. Timings are the range of per-sequence median times. The intervals and all three frame gaps are in the score table.

| Method | Inputs for prediction | Camera EPE (px) | Median time by sequence |
|---|---|---:|---|
| CamFlow | RGB | 3.522 | 43.2–49.9 ms, 4090 D |
| CamFlow with local tracks | RGB | 3.497 | 62.4–66.8 ms, 4090 D |
| Native SEA-RAFT | RGB | 3.109 | 21.7–21.8 ms, 4090 D |
| SEA-RAFT homography | RGB | 2.376 | 60.2–70.3 ms, 4090 D |
| DA3-Large-1.1 camera projection | RGB | 2.999 | 55.7–56.7 ms, 5090 |
| DA3 depth with pose fitted to SEA-RAFT | RGB | 2.419 | 80.0–82.7 ms, 5090 |
| Sensor depth with pose fitted to SEA-RAFT | RGB and source depth | 2.169 | 24.2–26.8 ms, 4090 D |

Fitting DA3's pose to SEA-RAFT improved all four DA3 sequence scores, by 0.253–0.813 px. Its EPE exceeded the SEA-RAFT homography by 0.044 px on the four-sequence macro average. On walking_rpy the homography reached 2.561 versus 3.360 for DA3/SEA. On structure_texture_near, DA3/SEA reached 2.101 versus 2.674 for the homography. The confirmation comparison on eight separately frozen sequences uses the same settings. [Three-gap score table](tum_dev_summary.csv) · [Per-pair predictions and device timing](tum_dev_pairs.csv.gz) · [Three-frame comparison](tum_dev_comparison.png)

In a separate CPU replay on all 892 three-frame pairs, dense and homography EPE were 3.109 and 2.375. Choosing between them with access to each pair's measured errors achieved 2.146, and choosing per pixel achieved 2.020. The tested SEA-RAFT log-scale thresholds reached 2.661–3.109, all above the homography. Even the fixed half blend scored 2.565. The learned synthetic-to-real experiment tests independently whether image evidence can realize any of that 0.355 px per-pixel opportunity over the homography. [Thresholds and oracles](tum_selection_dev.csv) · [Errors by sequence](tum_selection_dev.png)

### Camera motion on all 250 MOVi-E validation scenes

All 3,000 adjacent-frame pairs were scored. On instance-zero background, the independently rendered optical flow and the camera/depth reconstruction differed by 0.0005 px. They differed by 7.8074 px on initially tossed objects. Their independently measured mean camera displacement on the tossed pixels was only 0.7036 px, so even always predicting zero there scores better than the SEA homography there. Zero scores 1.4860 over all valid points.

| Flow source or choice | All EPE | Background EPE | Tossed-object EPE |
|---|---:|---:|---:|
| SEA-RAFT | 0.6293 | 0.1381 | 6.8609 |
| SEA-RAFT homography | 0.4886 | 0.3655 | 0.8984 |
| Exact rendered optical flow | 0.5391 | 0.0005 | 7.8074 |
| Use homography on annotated tossed objects, dense elsewhere | 0.3196 | 0.1381 | 0.8984 |
| Lower camera error per annotated instance | 0.1880 | 0.1065 | 0.8390 |
| Lower camera error per sampled pixel | 0.1657 | 0.0833 | 0.8232 |

The answer-aware instance choice recovers 0.3005 px over the homography [0.2108, 0.4037] under a paired bootstrap over scenes. It recovers 93% of the 0.3229 px available to per-pixel selection within the same two candidates. This diagnostic requires the instance masks and the true camera field. The actual spatial predictor receives two RGB inputs and quantities derived from SEA. Both the learned scalar and the independent depth-model comparison are necessary controls. All 250 scenes contributed tossed-object pixels. Each scene was weighted equally after first averaging eligible frame-pair means. [Per-scene measurements](movi_camera_dev_scenes.csv) · [Confidence intervals](movi_camera_dev_summary.csv) · [All points and tossed-object results](movi_camera_dev.png)

### Five-epoch CamFlow gyro fine-tune on Edge-04

The released 24-basis CamFlow trained for 2,665 optimizer updates with 8,523 training and 1,000 validation pairs. Upper-half validation gyro EPE was 0.67503 initially, 0.65114 at the selected fourth epoch, and 0.65730 at the fifth. The recorded optimizer intervals total 0.816 hours on the 4090 D, excluding validation, setup and recovery. The original service encountered a libpng CRC error in a data-loader worker during epoch 5. The complete training ZIP matched its original SHA-256, and independent decoding reproduced all 1,400 stored frame hashes for 700 pairs starting at the checkpoint. Service `autoresearch-camflow-gyro-resume-v1` restored step 2,432, epoch offset 4,800, model and Adam state. The remaining updates used the original permutation, crops and effective batch of 16 with synchronous data loading. The curve contains one row for every update. The complete latest checkpoint and the best checkpoint have matching SHA-256 on both hosts.

| Inference on the 254 GHOF-Cam pairs | Masked EPE (px) | Change from released CamFlow, 95% interval |
|---|---:|---:|
| Released CamFlow | 1.09570 | reference |
| Released CamFlow with fixed tracks | 0.94003 | −0.15567 [−0.19092, −0.11785] |
| Fine-tuned CamFlow, epoch 4 | 0.68143 | −0.41427 [−0.67121, −0.20998] |
| Fine-tuned CamFlow with the same tracks | 0.56327 | −0.53244 [−0.79814, −0.31230] |
| Native SEA-RAFT homography | 0.46192 | −0.63379 [−0.98630, −0.35840] |

The same plain fine-tune on 175 pairs outside detected scene-overlap components improved over released CamFlow by 0.75238 px [0.53389, 1.67245]. The transfer from sensor supervision depends on which parameters are learned. Fine-tuning the released model improved its own benchmark score, while the previously trained per-track weights lost against fixed ranks. The fine-tuned model with fixed tracks remained 0.10135 px above SEA-RAFT's homography [−0.0033, +0.3183] on the 254 pairs. The experiment used one fine-tuning seed. [All checkpoint comparisons](camflow_gyro_adapt/ghof_summary.csv) · [Training and validation](camflow_gyro_adapt/curves.png) · [Checkpoint hashes](camflow_gyro_adapt/checkpoints.sha256)

On the independent CA-Homo benchmark the gyro fine-tune finished all 4,200 pairs, including 2,586 held-out pairs in 23 videos. Held-out bidirectional PME increased from 0.3252 to 0.3830 for plain CamFlow, a paired difference of +0.0578 [0.0340, 0.0856]. With local tracks applied to both checkpoints, PME increased from 0.3063 to 0.3451, +0.0388 [0.0168, 0.0665]. The directed errors increased by 0.0539 and 0.0405 px respectively. Native SEA-RAFT had 0.3089 PME. The trained plain and track-corrected variants took median 43.8 and 70.0 ms on the 4090 D. GHOF improvement under gyro supervision did not transfer to this real-video dataset. [Matched CA results and video bootstrap](camflow_gyro_adapt/ca_summary.csv) · [All 4,200 paired predictions](camflow_gyro_adapt/ca_4090d.csv.gz)

### Uncertainty-based routing on CA-Homo

The CPU replay covered all 1,614 development pairs. Native SEA-RAFT scored 0.28670 category-macro bidirectional PME and its one-plane fit scored 0.79856. A threshold of 1 on SEA's published log-scale statistic reached 0.28221. The other four thresholds ranged from 0.28672 to 0.42254. Choosing using per-pair errors reached 0.23356, and the per-point choice reached 0.20700. The best scanned threshold recovered 0.00449 of the 0.07970 px per-point gap. Together with the TUM result this gives little justification for tuning this threshold further. CPU and GPU fits vary slightly in this projection-sensitive metric. [Full uncertainty table](ca_selection_dev.csv) · [Per-category plot](ca_selection_dev.png)

### How much of the synthetic camera error comes from geometry?

With released source depth and intrinsics, fitting a relative pose to the same SEA vectors reaches 0.1200 px on the 250 validation scenes, versus 0.4886 for the image homography. The paired reduction is 0.3685 px [0.2721, 0.4785]. On tossed-object pixels this depth/pose estimate reaches 0.1179 px. Substituting rendered optical flow reduces full camera EPE further to 0.0662. Substituting the actual camera-only correspondences gives 3.63e−7 px, a check on camera convention and the implementation. A single homography fitted by least squares to the exact camera-only field attains 0.3409 px. These measurements use exact depth during inference. They motivate the RGB-only comparison with both released DA3 camera estimators.

Using only annotated instance-zero background correspondences in the same EPnP RANSAC + LM solver caused six catastrophic estimates in five scenes. On those pairs the clipping of a nonpositive predicted projection denominator to 1e−8 produced EPE above 1,000 px. The full mean was 4.35e7 px, median pair error 0.0464 px, and 332/3,000 pairs exceeded 10 px. The output preserves all these values. With an identity-initialized camera pose and five Cauchy-weighted Gauss–Newton updates, the same background-only observations reach **0.0798 px** across scenes. On all pixels the local solver scored 0.1294 versus 0.1200 for EPnP; the paired difference of +0.0094 [−0.0163, +0.0271] gives no evidence of an overall solver gain. Background selection here uses an instance label. It isolates how solver initialization and the choice of fit points interact under small camera motion. CamFlow+ already models parallax explicitly with depth-conditioned camera-motion bases. [Source and methods](../scripts/registration/recent/tum_protocol.md) · [Full scene-level outcomes](movi_camera_dev_scenes.csv) · [Camera-flow summary and uncertainties](movi_camera_dev_summary.csv) · [CamFlow+](https://arxiv.org/abs/2606.05915)

The bounded global convex optimum on 3,672 synthetic training pairs assigns 0.92207 weight to the plane. Its validation EPE is 0.47368 px, versus 0.50439 for a half blend and 0.48858 for the plane alone. With access to the exact target at each pixel, the best continuous blend attains 0.13411 px, below the binary point choice at 0.16570. Exact depth with observed flow still scores lower, at 0.12003. The global optimum provides an optimization-independent control for the spatial network. [Global coefficient and training score](movi_blend/global.json) · [Validation control and oracle errors by scene](movi_blend/validation-scenes.csv.gz)

### Frozen camera geometry comparison on eight held-out TUM recordings

The primary three-frame metric covers 2,313 frame pairs, with equal weight for each recording. All methods below use the same scoring pixels and timestamps. The DA3 geometry methods saw only the two RGB frames. The source-depth PnP row used the Kinect depth at inference.

| Method | Gap 1 (4,620 pairs) | Gap 3 (2,313 pairs) | Gap 10 (828 pairs) | Per-sequence median time at gap 3 |
|---|---:|---:|---:|---|
| Native SEA-RAFT | 2.029 | 3.393 | 7.366 | 21.6–21.8 ms, 4090 D |
| SEA-RAFT homography | 1.791 | 3.081 | 8.487 | 59.9–70.9 ms, 4090 D |
| Direct DA3-Large-1.1 | 2.768 | 3.187 | 4.320 | 55.2–55.7 ms, 5090 |
| DA3 depth and intrinsics, SEA-RAFT pose fit | 1.843 | 2.499 | 4.522 | 79.6–83.4 ms, 5090 |
| Sensor depth and intrinsics, SEA-RAFT pose fit | 1.720 | 2.202 | 4.141 | 24.7–27.1 ms, 4090 D |

At gap 3 the RGB-only depth/pose fit reduced EPE by 0.6884 px [0.3700, 0.9820] against direct DA3, 0.8939 px [0.0838, 1.8392] against dense SEA and 0.5823 px [0.2485, 0.9426] against its homography. It beat each comparator in 7/8 recordings. Sensor-depth PnP scored lower in all eight. The departures at the other gaps matter. The homography led the estimated-depth pose fit at gap 1, and direct DA3 led it at gap 10. These are paired bootstrap intervals over eight recordings drawn from TUM Freiburg 3; the retained rows cover visibility diagnostics and all failures. Pose recovery from depth and correspondences is established. Separate released models and a frozen camera-displacement measurement establish the comparison. [Paired comparisons](tum_confirm_test/paired_comparisons.csv) · [Per-sequence EPE and device-specific times](tum_confirm_test/by_sequence.csv) · [Per-pair measurements](tum_confirm_test/pair_predictions.csv.gz)

Released CamFlow scored 4.3224 px on the same 2,313 confirmation pairs, and its fixed track correction scored 4.2908. The DA3-depth/SEA pose fit improved upon each in all eight recordings, by 1.8235 [1.0894, 2.5278] and 1.7920 [1.0664, 2.5014] px respectively. CamFlow and its corrected variant took 42.8–43.1 and 56.5–63.0 ms across the sequence medians on the 4090 D. Every previously reported paired estimate was reproduced after adding these rows. [Per-recording effects](tum_confirm_test/sequence_effects.png)

The two static-camera controls tell a different story. The TUM authors describe a sensor held in place by hand. Zero displacement scored 3.4766 px on the 345 three-frame pairs. A plane fitted to the *target* camera field scored 0.0566 px, versus 0.9051 on the eight confirmation recordings. SEA's image-estimated homography achieved 0.9524 px on the controls, followed by corrected CamFlow at 0.9574 and CamFlow at 0.9635. RGB-only depth and pose fitting scored 1.0927 and direct DA3 scored 2.2039. The fit lost to the SEA plane on both controls. The near-planarity of their measured displacements and the result at a one-frame gap limit the scope of the confirmation gain. [Control scores](tum_confirm_control/by_sequence.csv) · [Paired differences](tum_confirm_control/paired_comparisons.csv) · [TUM recording descriptions](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)

### Classical correspondence control

The classical baseline retains forward/backward-consistent pyramidal LK tracks, then fits either a homography using RGB or a calibrated pose using measured source depth. All 14 recordings finished at all three gaps. At the primary gap the following sequence-macro errors are in original pixels.

| Split | Frame pairs | LK plane | SEA plane | LK + sensor depth | SEA + sensor depth | DA3 depth + SEA |
|---|---:|---:|---:|---:|---:|---:|
| Development, four recordings | 892 | 2.651 | 2.376 | 2.761 | 2.169 | 2.419 |
| Confirmation, eight recordings | 2,313 | 4.389 | 3.081 | 2.620 | 2.202 | 2.499 |
| Hand-held static controls, two recordings | 345 | 0.954 | 0.952 | 1.159 | 0.949 | 1.093 |

On the eight confirmation recordings the classical plane exceeded the SEA plane by 1.308 px [0.280, 2.555]. The static-control difference was 0.002 px. LK retained a median of 339 correspondences per confirmation pair. The plane and sensor-depth pose fits returned zero on two and nine pairs respectively. Their median processing times were 12.28 and 10.02 ms on the 5090 host's Core Ultra 7 265K CPU with OpenCV set to one thread, including track extraction. They were timed concurrently with separate system services. [All three-gap confirmation scores](tum_sparse/test.csv) · [Development scores](tum_sparse/dev.csv) · [Static controls](tum_sparse/control.csv) · [All per-pair track counts, errors and times](tum_sparse/pairs.csv.gz)

The three-frame result varies with how accurately a single plane can represent the target. For an exploratory diagnostic, use thirds of the development distribution of the target-fitted plane's EPE (cutoffs 0.169 and 0.640 px). On confirmation pairs with target-plane error above 0.640 px, DA3 depth with the SEA pose fit reduced EPE versus the SEA homography by 0.957 px [0.585, 1.437], over 1,465 pairs from seven recordings. In the middle group (651 pairs, eight recordings) the gain was 0.091 [−0.050, 0.239]. In the lowest group (197 pairs, eight recordings) it was −0.142 [−0.299, −0.009]. The strata use target labels after inference, and their sequence composition differs. This explains where the observed gain occurs and leaves open how to choose a model from RGB alone. [Per-recording strata](tum_parallax/strata.csv) · [All gaps](tum_parallax/summary.csv) · [Plot](tum_parallax/strata.png)

### RGB geometry on 250 MOVi-E validation scenes

The official DA3-Large-1.1 ray decoder scored 1.0137 px and the default camera decoder 1.2746 on all 3,000 frame pairs. Fitting pose to SEA observations changed the ranking. With the camera decoder's geometry the fit attained **0.2863 px**, versus **0.3804** for the ray variant, **0.4886** for the SEA homography and **0.6293** for dense SEA. The camera-based fit reduced error relative to its direct network output on 247/250 scenes, by 0.9883 px [0.9359, 1.0420]. Against the SEA plane its mean gain was 0.2023 [0.1060, 0.3102], but it won only 110/250 scenes. The mean gain is concentrated in larger errors. The exact-depth/SEA fit scored 0.1200; both RGB fits retain a substantial depth-related gap. On tossed objects the camera-based fit achieved 0.7675 versus 0.8984 for the plane. Background EPE was 0.2243 versus 0.3655.

No pose fit reported a fallback. On the 4090 D direct and refitted camera-decoder latency were 77.6 and 88.9 ms per pair; direct and refitted ray-decoder latency were 99.4 and 110.9 ms. All results are validation-only and use the frozen settings. The external comparison is being repeated across the 999 official test scenes with the separately trained interpolation model. [All pair errors and timings](movi_depth_validation/pairs.csv.gz) · [Scene-paired intervals and win counts](movi_depth_validation/comparisons.csv) · [Subset plot](movi_depth_validation/depth.png)

### Frozen RGB geometry transfer to GHOF-Cam

On the published static-mask EPE metric, fitting the pose to SEA reduced direct DA3 from 4.1593 to 1.8771 px on all 254 frame pairs. It still lost by **1.4152 px [0.9847, 1.7116]** to the SEA homography at **0.4619** and by 0.7814 [0.2380, 1.1704] to released CamFlow at 1.0957. On upper-half homography PME, the direct and fitted DA3 scores were 4.2727 and 1.6740. The metrics give equal weight to the five conditions. The paired intervals resample 33 available sequence components within conditions. No PnP fit reported a fallback. Direct inference and the complete refit/field evaluation took medians of 78.9 and 146.8 ms on the 4090 D, excluding label scoring. The frozen estimator's gains on the captured TUM three-frame target and synthetic MOVi-E do not carry over to GHOF-Cam. [Published-metric comparison](da3_ghof/comparisons.csv) · [All pairs and timings](da3_ghof/pairs_4090d.csv.gz)

The released gyroscope sequence isolates one possible source of the GHOF mismatch. Using the middle scanline band's homography on the entire image gave 0.6970 masked EPE. The original row-dependent sensor field gave 0.6437, an improvement of 0.0533 [0.0213, 0.0954]. But a single homography fitted to the complete sensor field already achieved 0.6453. Relative to that plane, preserving all bands reduced error by only 0.0016 px. Its full-image mean vector departure from the native sensor field was 0.0738 px across pairs. These are sensor-assisted comparisons. The observed row-dependent residual is small beside the RGB depth fit's 1.4152 px loss to the image-estimated homography. [Paired sensor comparisons](ghof_sensor_bands/summary.csv) · [Per-pair band counts and errors](ghof_sensor_bands/bands.csv) · [GyroFlow+ sensor construction](https://github.com/lhaippp/GyroFlowPlus)

### MOVi-E spatial blend training

Three independently initialized 8,041-parameter convolutional models learned where to interpolate dense SEA-RAFT and the SEA homography. Each saw the same 3,672 training pairs from 306 scenes. A single-parameter control learned one global mixture with the identical optimizer and schedule. Each final AdamW checkpoint contains 4,590 updates from 30 epochs. Best validation EPE on 250 other scenes was 0.25329, 0.26140 and 0.24560 px at seeds 23, 47 and 89. The learned scalar attained 0.47134, the training-optimal fixed scalar 0.47368, and DA3 geometry with SEA pose fitting 0.28630. Seed 89 was selected on validation. Optimization plus validation from cached features took 16.1–16.8 s per spatial seed on the 5090 and 13.4 s for the scalar. These timings exclude feature extraction and scene loading. All eight best/final checkpoint hashes matched after copying to Edge-04. The official 999-scene evaluation remains independent of this selection. [Complete configurations and training scene IDs](movi_blend/configs.json) · [Checkpoint hashes and optimizer state counts](movi_blend/checkpoints.json) · [Training curves](movi_blend/curves.png) · [Every epoch](movi_blend/curves.csv)

### Frozen geometry transfer to CA-Homo

On all 4,200 Coordinate-v2 pairs, bidirectional category-macro PME was 2.0259 px for direct DA3, 1.2890 after fitting pose to SEA, and 0.3137 for dense SEA. On the 23 held-out videos (2,586 pairs), the corresponding scores were 1.9561, 1.3732 and 0.3089. The refit improved over direct DA3 by 0.5829 [0.1737, 0.9854] px and lost to dense SEA by 1.0643 [0.7791, 1.4495]. Released DMHomo, CamFlow and RealSH also beat the refit at 0.3226, 0.3252 and 0.3506. Forward-only error on the held-out pairs was 2.5240, 1.7953 and 0.3846 for direct DA3, its refit and dense SEA. No pose fit returned a fallback in either direction. Median full bidirectional time on the 4090 D was 113.1 ms for direct DA3 and 179.0 ms for its refit. These labeled point correspondences and the masked GHOF-Cam results constrain any claim from the TUM camera-only displacement target. [Paired video intervals and both metrics](da3_ca/comparisons.csv) · [Every pair, direction-failure flag and timing](da3_ca/pairs_4090d.csv.gz)

### Pose-prior experiment on the four TUM development recordings

At gaps 1, 3 and 10 the identical five robust pose increments, initialized by direct DA3, scored 1.889, 2.412 and 3.837 px. Identity initialization gave 1.916, 2.586 and 8.110. The existing EPnP/LM fit scored 1.941, 2.419 and 5.770. On the primary 892 three-frame pairs the prior's change versus EPnP was −0.007 [−0.127, 0.127] px. On 320 ten-frame pairs it improved over EPnP by 1.932 [0.038, 3.827] px. Direct DA3 already scores 4.112 there. These four development recordings motivate retaining the prior for longer gaps without changing the earlier three-frame conclusion. Median 5090 times across all pairs were 78.8 ms for the prior and 79.1 ms for identity. [Development comparison](tum_pose_prior_dev/summary.csv) · [Paired outcomes and 5090 timing](tum_pose_prior_dev/pairs_5090.csv.gz) · [Three-frame per-sequence plot](tum_pose_prior_dev/sequence.png)

On the same validation clips, a binary threshold fitted to every valid training vector chose the plane above 1.654 px disagreement and scored 0.44632 px. Fitting 13 separate convex blend weights in fixed magnitude bins reached 0.42614. The spatial model scored 0.24561 in a CPU replay, improving on the stronger one-feature control by 0.18052 [0.11128, 0.26240] across 250 validation scenes and winning in 213. Background EPE for the spatial model was 0.13048 against 0.13813 for dense SEA. On tossed objects it scored 0.93464 against 0.89843 for the plane. This localizes much of the benefit to preserving accurate dense background flow while suppressing foreground flow. It leaves open which additional inputs or spatial cues account for the improvement. [Training-only threshold and weights](movi_disagreement/fit.json) · [Scene-clustered validation intervals](movi_disagreement/validation_cpu_summary.csv) · [All validation scene scores](movi_disagreement/validation_cpu_scenes.csv.gz)

### Geometry interventions and target-aware choice

On TUM development, replacing the two DA3 intrinsics with their mean changed three-frame EPE from 2.4194 to 2.3872. Substituting the published Kinect calibration improved all four recordings and gave 2.3422 [paired gain 0.0458, 0.1087]. Permuting depth over pixels gave 2.5503, with a wide paired interval for its change [−0.3200, 0.4713]. On walking_rpy the permutation actually improved EPE from 3.360 to 2.815. The calibrated constant-depth fit gave 2.4556 overall and calibrated sensor depth 2.1707. This development set supports a small calibration effect, with substantial uncertainty in the overall spatial-depth perturbation. [All variants and paired comparisons](tum_calibration/comparisons.csv) · [Every recording](tum_calibration/sequences.csv) · [Per-pair predictions and estimated focal lengths](tum_calibration/pairs_5090.csv.gz)

A second MOVi-E oracle held the two candidates fixed to DA3-depth/SEA pose and dense SEA. The re-extracted rigid fields reproduced the archived errors on all 3,000 validation pairs. Choosing by grayscale warp residual attained 0.5628 px, substantially worse than the rigid candidate's 0.2863. Using the released tossed-object mask to switch from dense to rigid gave 0.3250. A target-aware binary choice per instance reached 0.1977, per pixel 0.1690 and continuous per-pixel blending 0.1498. The continuous oracle improved all 250 scenes by a mean of 0.1365 [0.1248, 0.1513]. The same continuous oracle with the less expensive plane and dense candidates already reached 0.1341, which limits the evidence for adding the depth network to this fusion model. [Oracle and realizable selectors](movi_rigid_oracle/comparisons.csv) · [Each frame and spatial subset](movi_rigid_oracle/pairs.csv.gz) · [Comparison plot](movi_rigid_oracle/choices.png)

### Oracle coefficients in CamFlow's released basis

On all 250 MOVi-E validation scenes, the minimum mean EPE attainable by arbitrary per-pair coefficients in the released 24-map basis is numerically bracketed between **0.20096 and 0.20273 px**. Least squares yielded 0.23047. All 3,000 pairs had numerical rank 24. Directly minimizing EPE therefore matters even with access to the target. The trained spatial blend scored 0.24561, an average of 0.04288 [0.0203, 0.0680] above the attained fit. It already beat the basis's lower bound in 84/250 scenes. This measures both where a more flexible field helps and how much opportunity remains for a supervised specialist with fixed bases. On the four TUM development recordings the corresponding bracket was **0.28575–0.28769 px** versus released CamFlow's 3.5222. The componentwise least-squares estimate scored 0.30314. The target-aware coefficients require the camera displacement and spatial support at inference. The bounds apply to CamFlow's original fixed bases at the scoring grid, and do not constrain its track correction or CamFlow+'s depth-dependent maps. [Primal and dual bounds for 3,892 pairs](camflow_basis/bounds.csv.gz) · [Sequence-paired comparisons](camflow_basis/summary.csv) · [Per-scene plot](camflow_basis/subspace.png)

### Fixed temporal filtering on MOVi-E validation

The centered five-pair median reduced dense SEA camera error from 0.6293 to 0.4219 px across 250 scenes. The past-only version scored 0.5652 and a spatial 5 × 5 median 0.5922. The single-pair learned predictor already scored 0.2456. Filtering that predictor with the centered temporal median gave 0.2362, a reduction of 0.0094 [0.0049, 0.0144] px with 199 scene wins. On tossed pixels the learned output improved from 0.9346 to 0.7844, while background EPE increased from 0.1305 to 0.1359. The filter needs up to two additional future pairs and took about 0.21 ms per output pair on the 5090 host CPU after flow and the learned estimates were available. The same temporal median applied to the target field itself scored 0.0544, indicating how slowly camera displacement varies in these Kubric clips. Filtering the dense-minus-plane residual reached 0.4500 with neighboring observations and 0.4530 under the fixed time permutation. These validation controls support a modest temporal improvement under this rendering and frame budget. [Paired scene intervals and compute](movi_temporal_validation/summary.csv) · [Per-pair measurements](movi_temporal_validation/pairs.csv.gz) · [Spatial subsets](movi_temporal_validation/temporal.png)

### Epipolar direction versus depth on MOVi-E

Switching from dense SEA to the plane beyond a 1 px epipolar residual gave 0.4310 px validation EPE when the fundamental matrix was fitted from SEA. Supplying the true Kubric camera poses and intrinsics to the identical rule gave 0.2426, a paired reduction of 0.1884 [0.1635, 0.2164]. The paired difference against the single-pair RGB learned predictor at 0.2456 was −0.0030 [−0.0270, +0.0179]. Projecting each endpoint orthogonally onto its **true** line still gave 0.4135. This transformation retains any component of independent object motion along the line. The 3,000 independent true-field checks passed at 1e−5 px line distance. Two USAC fits yielded no usable model and received the predetermined plane fallback. Fitting the image-derived matrix took a median of 1.16 ms on the 5090 host CPU with cached flow. This identifies a pose-estimation gap, but even with true pose the tested hard and soft rules give similar mean performance to the learned single-pair RGB predictor. [Paired scene effects](movi_epipolar/comparisons.csv) · [Each frame, fallback and fit time](movi_epipolar/pairs.csv.gz) · [Tossed and background subsets](movi_epipolar/epipolar.png)

The published MOVi-E generator uses constant-velocity translation and a fixed look-at point. The true foreground camera motion can be small even when the optical flow is large. Adding zero as an allowed candidate to the dense/plane pixel oracle reduced EPE from 0.13411 to 0.10160 px on all 250 scenes. The gain was 0.3654 px on tossed-object pixels and 0.0100 on background. Merely choosing between zero and the original segment reached 0.11606. These fits use the target for each pixel. A supervision-matched training run tests whether RGB features recover the extra freedom and whether it persists on a separate camera schedule. [Every scene](movi_zero_oracle/scenes.csv.gz) · [Paired intervals](movi_zero_oracle/summary.csv) · [Generator](https://github.com/google-research/kubric/tree/main/challenges/movi#movi-e)

### Frozen transfer of the MOVi-E spatial model to captured camera motion

The validation-selected MOVi-E checkpoint achieved **2.7975 px** mean three-frame camera EPE on 2,313 pairs in eight held-out TUM recordings. Its frozen SEA homography scored 3.0810, the training-only disagreement bins 2.9680 and the learned scalar 2.9453. The spatial model's paired improvement over the plane was 0.2836 [0.1098, 0.4925] px with wins on six recordings. The stronger DA3-depth/SEA-pose estimator reached **2.4989 px** and beat the spatial model by 0.2986 [0.1158, 0.4958]. Against dense SEA the spatial model improved the macro mean by 0.5953 px but won three recordings and the interval included zero. On the two static-camera control recordings the spatial model scored 0.9833, the plane 0.9524 and DA3/SEA 1.0927. Median spatial-pipeline time was 71.6 ms on the 5090 for the held-out recordings. The plane replay agreed with the original 4090 D plane within 0.0002 px in the macro mean. The two-frame synthetic training effect transfers relative to scalar and plane controls, with an advantage for depth-based geometry on these real moving-camera recordings. [Paired effects for all seeds](movi_tum/summary.csv) · [Frame-level results and 5090 timing](movi_tum/pairs_5090.csv.gz)

### RGB-only fits to CamFlow's released displacement basis

| Fixed fit to the same SEA observations | MOVi-E validation, 250 scenes | TUM development, 4 recordings |
|---|---:|---:|
| SEA homography | 0.4886 | 2.3753 |
| First eight released maps | 0.3927 | 2.2306 |
| All 24 released maps | 0.3111 | 2.2375 |
| 24 maps fitted using true camera displacement | 0.2027 | 0.2877 |

The 24-map model improved over the eight-map model on MOVi-E by 0.0816 px [0.0474, 0.1209] in scene-average EPE. The additional maps changed TUM EPE by +0.0069 [−0.0650, +0.0788]. The eight-map fit improved over the homography on all four TUM recordings, while the synthetic-trained spatial predictor beat the 24-map model on 230 of 250 MOVi-E scenes. The TUM oracle-to-observation gap remains 1.9498 px with the full basis. The fits used eight CPU Cauchy reweightings per input pair and shared cached SEA observations on MOVi-E. The eight fixed maps are therefore included as a training-free control for real-video validation. [Sequence-paired comparisons](rgb_basis_dev/summary.csv) · [All 3,892 pairs](rgb_basis_dev/pairs.csv.gz) · [Error by scene](rgb_basis_dev/basis_fit.png)

### Sensitivity to the motion coordinate origin

On the same interior points in each of the 3,000 MOVi-E validation pairs, translating both candidates and the target by eight pixels in four directions increased the original spatial model's mean EPE from 0.2417 to 0.3378 px. The paired increase was 0.0961 [0.0831, 0.1093] and 244/250 scenes worsened. Its output deviated from the expected translated prediction by 0.1927 px overall, 0.8442 px on tossed pixels and 0.0827 px on background. Both input candidates reproduced their translated counterparts to numerical precision. This experiment modifies the cached vector fields and their absolute-motion channels. An end-to-end RGB translation changes the optical flow network's observations as well. [Per-direction paired scene measurements](movi_reframe_cached/scene_directions.csv.gz) · [Intervals](movi_reframe_cached/summary.csv) · [Moving and background effects](movi_reframe_cached/translation.png)

### Official 999-scene MOVi-E confirmation and frame-disjoint sensitivity

| Frozen predictor | Official test camera EPE (px) | Background | Tossed objects |
|---|---:|---:|---:|
| Dense SEA-RAFT | 0.5965 | 0.1311 | 6.9886 |
| SEA homography | 0.3716 | 0.2846 | 0.7347 |
| Training-optimal global blend | 0.3660 | 0.2688 | 0.9599 |
| DA3 camera decoder with SEA pose fit | 0.2802 | 0.2092 | 0.7300 |
| Spatial blend, validation-selected seed 89 | **0.2229** | **0.1286** | 0.7619 |

All 11,988 official test pairs entered both the learned-model and geometry evaluations. The learned readout reduced EPE relative to DA3/SEA by **0.0573 px [0.0348, 0.0777]** and won on 819/999 scenes. Seeds 23 and 47 scored 0.2322 and 0.2397. Excluding the single scene identified by the frame-hash audit gave 0.2074 for the selected model and 0.2656 for DA3/SEA, a difference of −0.0582 [−0.0775, −0.0364]. Background points account for much of the gain, and DA3/SEA retained lower tossed-object error. The comparison uses 5090-computed SEA features with a CPU replay of the frozen blend. DA3/SEA took 89.0 ms median on the 4090 D. [Matched methods and subsets](movi_depth_test/scenes.csv.gz) · [Official and frame-disjoint intervals](movi_depth_test/sensitivity.csv) · [4090 D timings](movi_depth_test/timing.csv) · [Camera EPE plot](movi_depth_test/depth.png)

Direct camera-decoder DA3 had a scene-median EPE of 1.247 px but an official mean of 14,105 px. Three pairs in scene 858 contributed errors above 55 million px to the score, with both frames having RGB values only 0 or 1. Our projection clips its denominator at 1e−8. These finite extreme errors are retained in the mean and in the frame-level file. On the other 998 scenes direct DA3 scored 1.274 px. The ray-decoder direct and refitted scores on all scenes were 1.216 and 0.373 px. The direct-model mean alone would severely distort the contrast with the learned readout. [All pair errors](movi_depth_test/pairs.csv.gz) · [Decoded-frame overlap](movi_split_audit.json)

### MonST3R two-image geometry on four TUM development recordings

At a three-frame gap, MonST3R PairViewer had a **4.03 px median pair EPE** and a **6,890.38 px recording-macro mean**. One sitting_xyz pair (256→259) had 8.23 million px EPE. The camera-field wrapper clips the projected depth denominator at 1e−8. The registered score retains all 892 pairs. In a post hoc sensitivity check excluding the one pair over 1,000 px, the macro mean was 6.333 px versus 2.420 for DA3/SEA on the same remaining pairs. At gap ten all 320 pair scores were below 1,000 px, with macro EPE 8.216 for MonST3R, 5.770 for DA3/SEA and 4.112 for direct DA3. At gaps one, three and ten, the release returned identical poses on 11, 2 and 2 pairs. Median 5090 inference plus pair solve took 136, 142 and 145 ms. These results compare two images using the released PairViewer. The paper also evaluates trajectories after video optimization. [EPE by recording and gap](tum_monst3r_dev/summary.csv) · [Per-pair errors and 5090 latencies](tum_monst3r_dev/pairs_5090.csv.gz) · [Two-view solver](https://github.com/Junyi42/monst3r/blob/574cc77ad278bad582f470e5382624e01f8769a7/dust3r/cloud_opt/pair_viewer.py)

### Which inputs and output candidates carry the MOVi-E gain?

| Validation-selected readout | Official 999-scene camera EPE (px) | Change vs original spatial model (px), scene-bootstrap 95% interval |
|---|---:|---:|
| Full spatial, dense/plane | 0.22285 | Reference |
| Motion channels and spatial convolutions | 0.22822 | +0.00536 [−0.00175, +0.01453] |
| Full features, pointwise convolutions | 0.25613 | +0.03327 [+0.02048, +0.04912] |
| Appearance and position, spatial convolutions | 0.30296 | +0.08011 [+0.06789, +0.09281] |
| Centered flow inputs, dense/plane | 0.22671 | +0.00386 [−0.00236, +0.01031] |
| Full spatial, dense/plane/zero | **0.20245** | **−0.02041 [−0.02754, −0.01446]** |

The three-way readout improved 681/999 scenes over the selected two-way model. Its background EPE was 0.11957 versus 0.12860. On tossed objects it improved from 0.76194 to 0.57932. All three seeds beat the two-way model on the official mean, at 0.2110, 0.2091 and 0.20245 px. Seed 89 was selected on validation. Relative to DA3/SEA at 0.28016, it improved by 0.07771 [0.05984, 0.09347] and won 862 scenes. With 8,475 trainable parameters the three-way readout needed 17.6 s at seed 89 for 30 epochs of cached-feature training and validation on the 5090. The global three-way mixture gave 0.37066. MOVi-E has a fixed look-at camera schedule, which favors the added zero vector. The spatial motion-only result also suggests that local motion context accounts for much of the two-way model's gain. All 23 training checkpoints passed their 4,590-update optimizer audit. The synthetic test split was reused across these declared variants. [Training configurations](movi_ablations/configs.json) · [Checkpoint hashes and all seeds](movi_ablations/checkpoints.csv) · [Test scores and intervals](movi_ablations/summary.csv) · [Training curves and test effects](movi_ablations/ablation.png)

Independent CPU SEA extraction and CPU spatial-89 inference gave 0.22292 on the official test set. The 5090 SEA/CPU readout gave 0.22286 and the CUDA/CUDA pipeline 0.22285. The CPU pipeline beat the training-only disagreement bins by 0.11534 [0.08767, 0.14630] px. Applying the centered five-pair median to the CPU spatial estimates gave 0.22572, a change of +0.00280 [−0.00383, +0.01168] despite improvements on 798 scenes. It reduced tossed-object EPE by 0.09034 and increased background EPE by 0.00955. Its validation improvement did not reproduce in the primary test mean. [CPU-extracted comparisons](movi_disagreement/test_cpu_summary.csv) · [CUDA-extracted comparisons](movi_disagreement/test_cuda_summary.csv) · [Full CUDA replay](movi_blend/test_summary.csv) · [Temporal comparisons](movi_temporal_test/summary.csv) · [Temporal subsets](movi_temporal_test/temporal.png)

With centered flow inputs the mean four-direction cached translation deviation fell from 0.19273 px to 0.00000024 px, and EPE remained 0.23822 before and after translation on the common interior. This checks the expected invariance at the readout input. Actual image translation also changes upstream matching and photometric features. [Centered readout intervention](movi_reframe_centered/summary.csv)

### CamFlow with matched synthetic supervision

The released CamFlow coefficient predictor completed ten epochs on the same 306 MOVi-E training scenes and the same exact camera displacement targets used for the readout models. On the 4090 D, each epoch took 459 Adam updates at effective batch eight. The feature extractor and uncertainty head were frozen. Validation selected epoch eight (3,672 updates, 0.49084 px). The independent 999-scene test gave 0.54637 px for the released weights and **0.41709** after fine-tuning, a paired reduction of 0.12927 [0.1053, 0.1533]. With the same training data, the SEA-based three-way readout scored **0.20245** and beat the fine-tuned CamFlow predictor in 896 scenes. The target and training scene budget were matched. The systems use different pretrained feature extractors, input representations, and optimizers. Checkpoint SHA-256 values matched on both hosts. The initial all-test evaluation exceeded its file-descriptor limit opening 999 scene arrays. Bounded memory-map caching and the original local Python dependency path allowed full evaluation from the saved weights in Edge-04 service `autoresearch-movi-camflow-test-v3`. [Configuration](movi_camflow_matched/config.json) · [Checkpoint and optimizer audit](movi_camflow_matched/weights.json) · [Paired comparisons and frame-disjoint sensitivity](movi_camflow_matched/summary.csv) · [Curves and test scores](movi_camflow_matched/matched.png)

### Source-only disparity and rolling-shutter calibration on TUM development

With fixed SEA observations and the CA-Homo 11-parameter projective solver, aligned Depth Anything V2 Small disparity gave **2.1338 px** three-frame EPE. Constant and shuffled disparity both gave 2.2315, and the original homography gave 2.3756. The matched flat-to-disparity gain was 0.0976 [0.0108, 0.1692], with wins in three of four development recordings. When fitting the true field instead of SEA, disparity reduced error from 0.4381 to 0.1368; exact measured inverse depth reconstructed it to below 2e−10 px on every pair. With observed SEA and measured depth, the same unconstrained solver gave 2.3634. Particularly on walking_rpy, measured depth can explain independent foreground motion with incorrect camera coefficients. This comparison exposes the gap between the representational benefit and what survives correspondence contamination. Median extraction took 63.9 ms for SEA plus its initial plane, 20.9 ms for single-image depth on the 4090 D and 5.3 ms for the CPU disparity iterations, excluding the additional grid initialization. [Paired scores](tum_relative_depth_dev/summary.csv) · [All four recordings](tum_relative_depth_dev/sequences.csv) · [Per-pair errors and timing](tum_relative_depth_dev/pairs_4090d.csv.gz)

A row-dependent pose timestamp lowered static-scene track residuals on a different recording from the one used to select the readout. Of nine durations, +24 ms from top to bottom gave the lowest mean per-pair median error on 264 pairs in structure_texture_near (1.9831 → 1.9035 px). On 107 pairs in nostructure_texture_far the same duration reduced error from **1.5887 to 1.2357 px**, by 0.3530 [0.2191, 0.4983] using circular 12-pair block resampling. The effect was 0.5966 px in the outer rows and 0.0478 in the middle rows. The zero-duration implementation reproduced the original projection on matched tracks. This calibration tests RGB track consistency within two static scenes and uses the observed destination row. Sensor depth timing and exposure remain additional sources of error. All primary model comparisons above retain their original timestamps. [Per-recording and row effects](tum_row_time/summary.csv) · [Readout sweep](tum_row_time/readout.png) · [Per-pair trace](tum_row_time/pairs.csv.gz)

On actual RGB translations of the second frame in all 3,000 validation pairs, the original readout's common-support EPE rose **0.24172 → 0.34118**. Centered inputs gave **0.23822 → 0.24132**, a change of +0.00309 [−0.00255, +0.00807]. The respective deviations from a perfectly shifted prediction were 0.22740 and 0.06816 px. The homography itself deviated by 0.06981 px after recomputing SEA and robust fitting. This image-level result verifies that the constant-shift sensitivity largely survives full-image inference and is substantially reduced by readout centering. The comparison uses reflected padding and the four fixed ±8 px shifts. [RGB translation experiment](movi_reframe_rgb/summary.csv) · [Per-direction and region audit](movi_reframe_rgb/scene_directions.csv.gz)

Replacing the zero candidate by the spatial mean of the observed plane kept most target-aware headroom on MOVi-E validation. Its per-pixel oracle reached 0.10528 px versus 0.10160 for zero and 0.13411 for the original two-candidate segment. The corresponding three-seed centered training selected seed 89 on validation and reached 0.21628 px on the official test set. It beat the original two-way model by 0.00657 [0.00110, 0.01137], a smaller synthetic gain than the uncentered zero candidate. [Oracle intervals](movi_plane_mean_oracle/summary.csv) · [All trained readouts](movi_ablations/summary.csv)

### Single-image disparity and synthetic readouts on held-out TUM recordings

| Frozen model | Eight moving-camera recordings, 2,313 pairs (px) | Two static-camera controls, 345 pairs (px) |
|---|---:|---:|
| SEA homography | 3.0812 | 0.9524 |
| Projective fit, constant disparity | 2.6801 | 0.9558 |
| Same solver, predicted DA-V2 Small disparity | **2.3610** | 1.0594 |
| DA3-Large-1.1 depth and SEA pose fit | 2.4989 | 1.0927 |
| MOVi-E spatial two-way readout | 2.7975 | 0.9833 |
| MOVi-E spatial three-way with zero | 2.8382 | 1.0019 |
| Centered three-way with plane mean | 2.9060 | 0.9647 |
| Motion channels alone, two-way | 2.7441 | 0.9805 |

Relative disparity reduced the three-frame, recording-macro EPE by 0.3192 px [0.1570, 0.5066] against the matched flat fit, winning on all eight moving-camera recordings. Permuting the predicted disparity gave 2.6801. Relative to DA3/SEA, the reduction was 0.1379 [−0.0146, 0.3386] with five recording wins. Six recordings favored measured over predicted disparity within the projective model, while walking_xyz and walking_halfsphere favored predicted disparity by 0.62 and 0.68 px. The static-camera controls favored the simpler flat fit on both recordings. Median runtime components on the 4090 D were 63.75 ms for SEA plus plane, 20.74 ms for disparity, and 6.76 ms for disparity iterations, excluding their separate initialization. All 2,313 predicted-disparity fits finished without fallback. The confirmation sequences had been scored for earlier models when the disparity comparison was specified. [Moving-camera effects and intervals](tum_relative_depth_test/summary.csv) · [Per-recording EPE](tum_relative_depth_test/sequences.csv) · [Static-camera control](tum_relative_depth_control/summary.csv)

The two third-candidate variants improved the MOVi-E test score, but their gains did not transfer to the moving-camera TUM recordings. Adding zero changed EPE by +0.0407 [−0.0103, 0.1024] against the original two-way model. The centered plane-mean variant changed it by +0.1085 [−0.0143, 0.2550]. All tested MOVi-E readouts fell behind DA3/SEA on seven of eight recordings. Median batch-one times for the selected readouts here were 69–70 ms on the 5090. Each transfer run replayed the archived spatial-89 predictions and checked timestamps and pixel counts. [Three-candidate paired comparisons](movi_plane_mean_tum/summary.csv) · [Centered and motion-only comparisons](movi_variants_tum/summary.csv) · [Recording-level effects](movi_variants_tum/transfer.png)

### Foreground contamination and exposure timing on captured camera motion

On four development recordings, removing predicted person pixels from the observed tracks reduced the measured-depth projective model's full-field EPE from 2.3634 to 2.1645 px. On walking_rpy the change was 3.3396 → 2.5109, versus 3.3646 for equal-count random exclusion. On sitting_xyz exclusion increased error by 0.0333 px. The two static scenes had empty masks. Predicted-disparity EPE changed by −0.0013 [−0.0159, 0.0121] on average. Prediction used source-frame DeepLabV3 at 16.3 ms median on the 4090 D. All unmasked results reproduced the previous run and the random masks retained exactly the same fit counts as their semantic counterparts for each depth source. [Recording effects and mask coverage](tum_person_dev/sequences.csv) · [Paired interactions](tum_person_dev/summary.csv)

Reprojecting the eight held-out recordings at the 24 ms row readout changed their reference displacement by **1.0804 px**, averaged across pairs and then recordings. The mean was 1.6832 px in the outer rows and 0.5981 in the middle. Both target definitions shared 8,062,605 of 8,065,938 original points (99.96%). Five in-image points missed the 0.001 px convergence tolerance after six target-row iterations. These numbers measure how much the target itself moves. Model errors under both exposure assumptions require identical predictions and common scoring pixels. [All splits and support counts](tum_row_targets/summary.csv) · [Movement by recording and row](tum_row_targets/target_shift.png)

### Batch-one compute on the same 3,000 MOVi-E validation pairs

| System | Camera EPE (px) | Median RTX 5090 wall time (ms) | 95th percentile (ms) |
|---|---:|---:|---:|
| Fine-tuned CamFlow, forward coefficients and sampled basis | 0.4909 | **12.73** | 14.87 |
| Same CamFlow weights, complete released forward API | 0.4909 | 41.90 | 47.84 |
| SEA-RAFT plus learned dense/plane/zero readout | **0.2151** | 17.21 | 22.14 |

Each timing starts from two decoded 256 × 256 BGR arrays and ends with the same 4,096 native-pixel vectors on the CPU. Model order was randomized per pair after eight warmup pairs. The efficient CamFlow path computes the forward coefficients once and evaluates their basis only on the scoring grid. The full API also computes the backward direction and other release outputs. Their maximum component difference across the complete validation set was 0.000008 px. The SEA-based pipeline took an additional 4.48 ms in median wall time compared with forward-only CamFlow. The first timing job encountered a 0.00243 px mismatch caused by converting normalized gray frames to float32 before resizing in just one path. The reported run performed both resizes before conversion and reran all pairs with the same tolerance. [Per-pair wall times and EPE](movi_latency_5090/pairs_5090.csv.gz) · [Timings, split and checkpoint hashes](movi_latency_5090/config.json) · [Latency distributions](movi_latency_5090/latency.png)

### Which real-video comparisons survive changes in fit support and exposure?

Across the eight held-out TUM recordings, using the predicted person mask changed full-field measured-depth EPE from 2.4937 to 2.3460 px, a change of −0.1476 [−0.3985, 0.0411]. Predicted-disparity EPE moved from 2.3610 to 2.3546, a change of −0.0064 [−0.0907, 0.0817]. The paired difference between these two exclusion effects was −0.1412 [−0.3161, −0.0129]. Measured depth gained 0.692 px on walking_halfsphere and 0.663 on walking_xyz, and lost 0.154 px on sitting_halfsphere. Blanket person exclusion increased flat-model error. On the static-camera control recordings, removing people improved the predicted-depth model by 0.1111 px and measured depth by 0.2484. The semantic inference cost 16.38 ms median on the 4090 D on the eight moving-camera recordings. This result concerns an established semantic motion prior, the choice of depth representation, and whether the person is moving. [Held-out sequences and fit costs](tum_person_test/sequences.csv) · [Paired interactions](tum_person_test/summary.csv) · [Static-camera controls](tum_person_control/summary.csv)

With identical predicted fields and exactly the same 8,062,605 evaluation points on the eight held-out recordings, changing from the published frame timestamps to a calibrated 24 ms row readout changed DA-V2 disparity EPE from 2.3605 to 2.2469 px. DA3/SEA changed from 2.4982 to 2.4826. The paired difference favoring disparity was 0.1377 [−0.0146, 0.3385] with published timing and 0.2357 [0.0697, 0.4526] with row timing. The change in the difference was 0.0980 [0.0789, 0.1179]. The gain over the matched flat solver persisted under both exposure assumptions. These sensitivity results preserve the original primary evaluation and depend on a readout fitted from static-scene tracks. Independent evidence for row timing comes from a second static-scene recording. The eight recorded sequences share the same Freiburg camera setup. [Paired target effects](tum_row_rescore_test/contrasts.csv) · [Per-scene re-scoring](tum_row_rescore_test/sequences.csv) · [Replay discrepancies](tum_row_rescore_test/replay.csv) · [Static-camera controls](tum_row_rescore_control/summary.csv)

### How much can a disparity field add to a learned camera-motion readout?

On all 250 MOVi-E validation scenes, the target-assisted pointwise convex hull of dense SEA, its homography, and a projective disparity field reached **0.09404 px**. The matched flat-fit third vertex reached 0.11937, adding zero gave 0.10160, and the original segment gave 0.13411. Against zero, disparity improved the overall oracle by 0.00756 [0.00377, 0.01124] and background by 0.00577, but increased tossed-object oracle error from 0.27096 to 0.33446. Replacing the plane entirely by the disparity field raised the two-candidate oracle to 0.19369. Including all three predictions therefore has a measurable potential benefit, with opposite effects across regions. Candidate estimation took 36.5 ms as the median of per-scene median times on the 4090 D, given cached SEA. All 3,000 fits returned finite projective predictions without fallback. The service `autoresearch-movi-disparity-train-v1` starts three-seed supervised training after validating this comparison and exercising checkpoint restart. [Paired oracle differences](movi_disparity_oracle/summary.csv) · [Region-specific lower bounds](movi_disparity_oracle/oracle.png) · [Recorded input and software configurations](movi_disparity_oracle/config.json)

### Transfer of the disparity-supervised readout to two captured benchmarks

| Frozen evaluation | Comparator | Comparator → disparity readout, px | Paired change, 95% interval | Median run time |
|---|---|---:|---:|---:|
| TUM eight moving-camera recordings, 2,313 pairs | RGB disparity fit alone | 2.3610 → 2.6775 | +0.3165 [0.1198, 0.5388] | 126.7 ms, 4090 D |
| Same TUM pairs | Original MOVi-E spatial readout | 2.7975 → 2.6775 | −0.1200 [−0.2374, −0.0084] | Same run |
| TUM two static-camera controls, 345 pairs | RGB disparity fit alone | 1.0594 → 0.9618 | −0.0976 [−0.1916, −0.0037] | 100.2 ms, 4090 D |
| GHOF-Cam 254 pairs, static-mask EPE | SEA homography | 0.4619 → 0.4597 | −0.0022 [−0.0385, 0.0336] | 219.1 ms, 5090 |
| Same GHOF-Cam pairs, upper-half PME | SEA homography | 0.6176 → 0.6324 | +0.0148 [−0.0008, 0.0346] | Same run |

Seeds 23, 47 and 89 each completed 4,590 AdamW updates on 3,672 labeled training pairs. Their best MOVi-E validation EPEs were 0.19135, 0.19336 and 0.18865. The MOVi-E validation-selected seed 89 entered both captured benchmarks. On moving-camera TUM, the readout beat its simpler two-candidate predecessor on six recordings, while using the disparity fit alone gave lower error on seven. Both static-camera controls favored the learned combination over disparity alone. The transfer entry point initially missed its parent module path. Correcting the import and resuming the service retained every optimizer update. The test pair IDs, timestamps, masks and standalone-disparity predictions agree with the earlier 4090 D run. The capture-domain comparisons reused recordings evaluated in earlier experiments. [Training curves and transfer plot](movi_disparity_tum/transfer.png) · [Checkpoint hashes](movi_disparity_tum/checkpoints.csv) · [Per-recording effects](movi_disparity_tum/summary.csv)

GHOF-Cam uses the same frozen spatial weights with bilinear interpolation between weight-grid positions. The disparity, zero and original spatial readouts scored 0.4597, 0.7354 and 0.5465 masked EPE. Released CamFlow scored 1.0957 and the gyro-fine-tuned release 0.6814 on these pairs. The earlier SEA plane was already stronger than both, and the new readout tied it within uncertainty despite roughly 137 ms additional median pipeline cost. With target-assisted selection of continuous weights at each pixel, the disparity hull reached 0.3058 and the zero hull 0.2414. Both have room for better selection, but the zero hull's potentially lower EPE coexists with the highest error from its learned weights. Intervals resample the 33 shared-frame components within five conditions. [Per-category effects](ghof_movi_transfer/transfer.png) · [Complete contrasts](ghof_movi_transfer/summary.csv) · [5090 timings](ghof_movi_transfer/timings_5090.csv) · [Cross-device replay](ghof_movi_transfer/replay.csv)

### Fixed CamFlow basis and row-time compensation on TUM

Fitting the first eight released CamFlow basis maps to observed SEA vectors gave 2.6856 px on the eight moving-camera recordings. Fitting all 24 gave 2.6559, a change of −0.0297 [−0.0623, 0.0100] px. Both fits reduced error relative to the SEA homography at 3.0810. The 24-map fit beat it on seven recordings, by 0.4251 [0.2126, 0.6672] px in the macro mean. DA3/SEA had lower EPE at 2.4989. On the two static-camera controls the homography scored 0.9524, the eight-map fit 0.9558 and the 24-map fit 1.0030. These fits use CPU SEA observations and eight Cauchy reweightings; this run did not instrument standalone latency. [Held-out sequences](rgb_basis_test/scenes.csv) · [All held-out contrasts](rgb_basis_test/summary.csv) · [Static controls](rgb_basis_control/scenes.csv)

On the four development recordings, using mocap rotation and known row timing to compensate observed flow before refitting reduced global-time projective camera EPE from 2.3361 to 2.1561. All four improved, by 0.1800 [0.1042, 0.2558] px in the macro mean. Using the full ground-truth row-minus-global displacement gave 2.1594. Reversing the full correction gave 2.9692 and permuting it within each pair gave 2.3446. The rotation-only correction differed from the full correction by 0.0739 px, compared with a mean 1.0374 px full correction. This diagnostic restricts fitting and scoring to the same 2,951,980 points selected with evaluation geometry. The independently measured RGB estimator fits all observations, giving a different uncorrected baseline. The new service `autoresearch-tum-rgb-row-dev-v1` on the 5090 uses adjacent RGB frames to estimate the correction while preserving the full observation grid during fitting. [Paired effects](tum_row_compensation_dev/summary.csv) · [All 892 development pairs](tum_row_compensation_dev/pairs_5090.csv.gz) · [Effects by recording](tum_row_compensation_dev/compensation.png)

### Disparity supervision on the official MOVi-E test split

| Predictor | Camera EPE, 999 scenes (px) | Selected readout minus predictor, scene-paired 95% interval (px) |
|---|---:|---:|
| Fine-tuned CamFlow, identical 3,672 labeled training pairs | 0.41709 | −0.23462 [−0.27681, −0.19609] |
| DA3-Large-1.1 and SEA pose fit | 0.28016 | −0.09769 [−0.11175, −0.08193] |
| Projective disparity fit | 0.25129 | −0.06882 [−0.08472, −0.05263] |
| Original spatial model, dense/plane | 0.22285 | −0.04039 [−0.05334, −0.02970] |
| Spatial model, dense/plane/zero | 0.20245 | −0.01998 [−0.02790, −0.01296] |
| Spatial model, dense/plane/disparity | **0.18247** | Reference |

All three disparity readout seeds produced similar test EPE at 0.18312, 0.18296 and 0.18247. Relative to the validation-selected zero-triangle model, the disparity model reduced background EPE by 0.01861 px [0.01183, 0.02617] and won on 806/999 scenes there. Its tossed-object EPE increased by 0.01575 [−0.00270, 0.03464]. Removing the single test scene with an audited shared near-black frame gave 0.16701 versus 0.18705 for the zero model. All 11,988 projective disparity fits succeeded. Their median incremental extraction cost given cached SEA was 34.59 ms on the 4090 D, measured as the median of scene medians. Aggregate test values for earlier model variants were known when the new candidate was specified. The captured TUM and GHOF-Cam comparisons above show the limits of transferring the synthetic advantage. [All three seeds and paired effects](movi_disparity_test/summary.csv) · [Per-scene and region effects](movi_disparity_test/disparity.png) · [Device and cache manifest](movi_disparity_test/cache_config.json)

### RGB-only recovery of the row-time effect on development recordings

Using the observed central velocities near both endpoints, the full-grid disparity fit reduced global-time camera EPE from 2.13383 to 1.98848 px on 892 pairs. The gain was 0.14535 [0.09230, 0.19666], with all four recordings improving. Estimating each endpoint velocity only from a neighbor within the scored pair gave 2.09833. Scaling the two-frame flow by its rolling-shutter exposure interval gave 2.13394. Reversing the estimated central correction gave 2.46589. Extracting the temporal offsets added a median 71.4 ms including adjacent-frame reads and LK, with observations decoded on the RTX 5090 host. The full measured projective pipeline medians were 139.2 ms for the raw model and 242.0 ms for the central estimate, which also refits its homography initialization. The input uses up to six RGB frames and a camera-specific readout. [Per-recording effects](tum_rgb_row_dev/correction.png) · [Paired intervals](tum_rgb_row_dev/summary.csv) · [Timings](tum_rgb_row_dev/timings_5090.csv)

The authors' RePoseD ICCV 2025 calibrated release passed a synthetic pose, scale and shift check to 1e−7, followed by the four-setting TUM smoke with actual cached DA-V2 Large depths and matches. The foreground-independent 5090-host CPU unit `autoresearch-reposed-large-dev-v1` runs both shift settings using SP+LightGlue and SEA on the complete development partition. Its measured output is dense camera EPE and it retains the two angular pose errors. The isolated Python 3.12 environment uses the public demo wheel because the same-version PyPI wheel omits its monodepth API. [Evaluation protocol and differences](../scripts/registration/recent/tum_protocol.md) · [Public project](https://kocurvik.github.io/reposed/)

### Spatial selection against a supervision-matched global mixture

The model with three global logits assigned 90.29% weight to the projective disparity fit, 8.13% to the plane and 1.58% to dense SEA. It completed 4,590 AdamW updates on 306 training scenes. Epoch 30 achieved its lowest validation EPE of 0.26949. On 999 MOVi-E test scenes the fixed mixture scored 0.25060 px and the spatial readout scored 0.18247, a reduction of 0.06813 [0.05346, 0.08249] with 843 scene wins. Global mixing changed EPE by only −0.00069 [−0.00346, +0.00225] relative to the disparity fit. On the eight TUM moving-camera recordings the spatial model instead increased EPE from 2.36742 to 2.67746, a change of +0.31004 [+0.12124, +0.52381]. Both static-camera controls favored the spatial predictor. The measured training and validation time for the global model was 7.25 s on cached features on the 4090 D. The matched ablation identifies a domain-dependent effect of predicting spatial weights. [Paired contrasts](movi_disparity_global/summary.csv) · [Training curve](movi_disparity_global/curve.csv) · [Learned weights and hashes](movi_disparity_global/checkpoint.json) · [Effect by domain](movi_disparity_global/comparison.png)

### Neighbor-based readout correction on the eight confirmation recordings

With the 24 ms readout and the frozen central velocity estimator, camera EPE changed from 2.36094 to 2.34378 px on 2,313 pairs. Six recordings improved, but the sequence-paired change was −0.01716 [−0.14962, +0.16235]. The correction increased error by 0.550 px on structure_notexture_near and 0.175 px on cabinet, the two recordings with the largest estimated corrections. All eight recordings favored the central estimate over the inward one-sided estimate by 0.10497 [0.05861, 0.16472] on average. Reversing its sign gave 2.75501 px. On the two static-camera controls the original and central results were 1.05940 and 1.01623. Median full pipeline time on the 5090 increased from 139.9 to 236.3 ms on the primary split, including RGB reads and CPU tracking. The development improvement did not establish an average gain for this extra computation on moving-camera confirmation. [Effects by recording](tum_rgb_row_test/correction.png) · [Paired comparisons](tum_rgb_row_test/summary.csv) · [Hardware timing](tum_rgb_row_test/timings_5090.csv) · [Static controls](tum_rgb_row_control/summary.csv)

### CamFlow+ depth bases with coefficients fitted to observed motion

With 892 TUM development pairs, adding the official generator's three sharp depth-translation maps to the eight fixed ICCV maps reduced the attained target-aware EPE from 0.42803 to 0.13711 px. Adding the nine blurred-scale maps reduced it further to 0.13519. Fitting those same subspaces to observed SEA flow gave 2.23069, 2.13359 and 2.14085 px respectively. The pyramid increased observed-fit error on all four recordings compared with the sharp maps, by 0.00726 [0.00107, 0.01727] on average. The projective solver on identical inverse metric depth scored 2.13541. The official map generator took 1.99 ms median on the 5090 after depth prediction. Sharp and pyramid coefficient fitting took 3.23 and 5.77 ms on its host CPU. These results isolate the released translation maps using external depth, eight available fixed maps and observed-flow coefficients. The complete S8 network also learns coefficients, depth and a residual; its required checkpoint and 12 fixed maps remain unavailable from the linked release. [Per-recording observed and target-assisted fits](tum_camflowplus_basis_dev/basis.png) · [Matched contrasts](tum_camflowplus_basis_dev/summary.csv) · [Exact code hash and device](tum_camflowplus_basis_dev/config.json)

### Released pose solvers with shared RGB matches and metric depth

On the 892 development pairs, predicted DA-V2 Indoor Large depth and SuperPoint + LightGlue matches gave 2.10250 px recording-macro camera EPE with OpenCV PnP. The difference from the SEA relative-disparity fit was −0.03133 [−0.11415, +0.05513] across four recordings. Using the same Large depth and SEA matches, PnP scored 2.13275, calibrated MADPose 2.14918, shared-focal MADPose 2.17129 and scale-only RePoseD 2.49216. All 16 combinations used the same pair IDs, timestamps and scoring support. With SEA, median CPU solve times on the 5090 host were 4.02 ms for PnP, 608.53 ms for calibrated MADPose and 150.54 ms for scale-only RePoseD. Input extraction was timed separately.

Allowing two depth shifts in RePoseD produced nonpositive target depth on valid scoring pixels for 47 SEA pairs and 62 LightGlue pairs. Our existing dense projection clips the denominator to 1e−8 in these cases, yielding very large EPE. Restricting to the other pairs gave 2.59403 px for SEA and 2.56845 for LightGlue, versus 2.14678 and 2.17118 for relative disparity on those respective subsets. The full results preserve these failures, pose angle diagnostics and fallbacks. This comparison measures dense camera displacement on captured video. The RePoseD paper evaluates relative pose with angular errors. [Scores and sensitivity](tum_pose_solvers_dev/scores.csv) · [Paired effects](tum_pose_solvers_dev/contrasts.csv) · [Pair error distributions](tum_pose_solvers_dev/error_cdf.png)

### Candidate headroom under captured supervision

At 2,953,850 measured points from 892 development pairs, the disparity fit scored 2.13383 px and the frozen synthetic readout scored 2.19054. With the target available, choosing one whole-image candidate per pair reached 2.04539, projecting each target onto the dense–disparity segment reached 1.99054, and projecting it into the three-field convex hull reached 1.83837. The hull improvement over disparity was 0.29547 [0.18820, 0.41850] px across four recordings. All four favored the hull, and all four favored raw disparity over the frozen model. The oracle uses the measured answer at each valid pixel. Its gap motivates the captured-supervision experiment, whose checkpoints are selected by holding out whole development recordings. The cached disparity EPE replayed the earlier 4090 D run within 0.00235 px on every pair. [Per-recording headroom](tum_candidate_oracle_dev/headroom.png) · [Paired contrasts](tum_candidate_oracle_dev/summary.csv) · [Frame and support checks](tum_candidate_oracle_dev/manifest.json)

### Row exposure and marker calibration on an independent RGB-D sensor

On Bonn's separate held-out static scene, the 24 ms readout selected previously on TUM reduced mean per-pair median track error from 5.15187 to 4.99143 px on 2,438 pairs. The reduction was 0.16043 [0.11120, 0.21119] px under paired circular 12-pair blocks. It was 0.33391 px in the outer rows and 0.05745 in the middle. The Bonn calibration scene favored the largest duration tested, +32 ms. That duration gave 4.95440 on the second scene. An optimum at the search boundary limits inference about the sensor's physical duration. These numbers describe static-scene reprojection residuals with measured depth, verified tracks and mocap.

On the 2,397 common pairs used for the separate hand-eye experiment, the official marker-frame convention achieved 5.14454 px, versus 25.46 using the raw poses. The rigid correction fitted on the first half of the other recording reached 5.00870, reducing error by 0.13584 [0.03444, 0.23575]. Scale alone increased it by 0.01063. Substantial residual error persists after either correction. The dynamic comparisons retain the published transform and timestamps. All 26 extracted recordings matched the aggregate archive's image inventory. For static, 211 otherwise time-eligible gap-three pairs lacked their associated source depth. The camera and shutter audits were rerun after the original missing-frame and empty-track failures. [Timing effects by physical image row](bonn_static/readout.png) · [Paired effects and block intervals](bonn_static/contrasts.csv) · [Published convention and timestamp alternatives](bonn_static/timing.csv) · [Archive inventory and support](bonn_static/inventory.csv)

### Captured-supervision training and independent TUM recordings

| Frozen evaluation on eight moving-camera recordings | Recording-macro EPE (px) | Change from fine-tuned ensemble to comparator, expressed as fine-tuned minus comparator (px) |
|---|---:|---:|
| MOVi-E spatial readout | 2.67746 | −0.24600 [−0.40936, −0.10556] |
| TUM-trained global logits | 2.49131 | −0.05985 [−0.10659, −0.01692] |
| TUM fine-tuned spatial ensemble | 2.43146 | Reference |
| TUM from-scratch spatial ensemble | 2.40838 | +0.02309 [−0.00997, +0.05496] |
| Raw disparity fit | **2.36094** | +0.07053 [+0.01312, +0.13204] |
| Target-aware three-field pixel hull | 1.97801 | Oracle |

Nine final models completed training using 892 measured camera-field pairs from four development recordings. The four-fold, 30-epoch recording-held-out curves selected fine-tuning epochs 8, 7 and 8 for seeds 23, 47 and 89. Their individual moving-camera EPEs were 2.43112, 2.43312 and 2.43045. No decoded RGB frame hash was shared between training, the 2,313-pair confirmation split and the 345-pair control split. Fine-tuning recovered about 78% of the synthetic model's excess error over its disparity candidate on moving cameras. The disparity fit remained better on five of eight recordings. On both static-camera control recordings the fine-tuned ensemble improved over disparity, giving 1.00663 versus 1.05940, while the original synthetic model gave 0.96180. The direction's strongest result remains synthetic-domain performance. Enlarging this selector does not follow from the captured data. [All seeds, paired effects and controls](tum_adapt/contrasts.csv) · [Cross-validation curves and recording-level changes](tum_adapt/adaptation.png) · [Checkpoints, optimizer updates and measured 5090 training time](tum_adapt/selection.csv)

### Physical camera identity in the released ECCV 2026 rolling-shutter benchmark

The released 7-AC example reads cam0 for TUM-RSVI. The sensor paper identifies the left camera as global shutter and the right camera as rolling shutter. The calibration places cam1 to the right of cam0. Independent temporal tracks and the external trajectory provide a physical check on the two original image streams. [Pinned loader](https://github.com/danini/rolling_shutter_made_practical/blob/d8340562be6a84a879e13ae61548f96cbdf807dd/rs_overlay/tests/datasets/tum_rs.py) · [7-AC paper](https://arxiv.org/abs/2606.26863) · [Schubert et al.](https://arxiv.org/abs/1911.01015)

| Recording | Paired times | Global cam0, zero / center / row (px) | Rolling cam1, zero / center / row (px) | Paired row-vs-center interaction, 95% interval (px) |
|---|---:|---:|---:|---:|
| 1, development | 150 | 1.865 / 5.866 / 6.012 | 5.982 / 3.109 / 1.731 | −1.523 [−2.229, −0.943] |
| 2, independent | 74 | 1.947 / 6.479 / 6.320 | 6.858 / 2.758 / 1.494 | −1.104 [−1.843, −0.503] |

Each entry averages the within-pair median Sampson distance at fixed physical-row timestamps, using rectified pixel units. A single middle-row timestamp isolates the mean timing shift. Reversing the row order raised cam1 error to 5.223 and 4.920 px. Intervals resample circular blocks of 12 successive eligible pairs within each recording. These are predictions from a known trajectory. Pose-estimation accuracy requires a separate paired benchmark. The released code establishes its own stream choice. The inputs used in the paper's reported run remain unverified. [Pair data and plot](rsvi_timing_pilot/) · [Protocol](../scripts/registration/recent/rsvi_protocol.md)

### Sensor-assisted fusion on the GHOF-Cam metric

On all 254 images in the five clean categories, the SEA plane reproduced the earlier per-image scores exactly. A robust mixture weight fitted on withheld optical-flow grid points reduced masked EPE from 0.46188 to 0.45486, a change of −0.00702 [−0.01294, −0.00175] over 33 shared-frame components. Median 5090 pipeline time increased from 85.3 to 142.3 ms. A fixed half mixture reached 0.48753. Injecting only the non-homographic gyro field reached 0.46465. GyroFlow+ dense and its homography projection reached 0.77522 and 0.60261 on identical masks. The score averages masked pixel error over the full image, then averages images within each category.

A target-informed scalar weight reached 0.39115; the pixel-wise convex segment reached 0.31168. A single observable track-based weight captures about 10% of the available scalar-weight reduction. The remaining gain depends on information that the current proxy does not predict. [Metrics, intervals, category plot and exact replay](ghof_sensor_mix/)

### Temporal evidence in frozen Depth Anything 3

Across 892 TUM development pairs, giving DA3 six real views reduced direct endpoint error from 2.99863 to 2.47920 px, a recording-macro change of −0.51943 [−0.64716, −0.40649]. Repeating the two endpoints into six slots gave 3.20409. All four recordings improved with real neighbors. With a common SEA-track PnP fit, the change was −0.08243, from 2.41941 to 2.33698. Its median RTX 5090 time rose from 79.6 to 157.9 ms. The projective disparity fit remained strongest at 2.13383. The two-view replay exactly matched both archived baselines. The frozen confirmation repeats the same endpoint order and neighborhood offsets on eight moving-camera recordings and two static controls. [Development data and figure](tum_da3_context_dev/)

### Released 7-AC and inertial controls on physical rolling-shutter pairs

The original CLI on cam0, recording 1 stride 10, gives pose AUC@5° of 0.867 for 7-AC, 0.722 for GS-5PC, 0.667 for Dai-20 and 0.853 for Dai-44. All 400 independent solver outputs reproduce the CLI's inlier counts and both pose errors within its four-decimal output precision. Each method used the same 500 cached correspondences. We used the runnable MSAC protocol. The paper describes MAGSAC. The two score functions have separate jobs and outputs. [Public example](https://github.com/danini/rolling_shutter_made_practical/blob/d8340562be6a84a879e13ae61548f96cbdf807dd/examples/run_real_data.py)

| Rolling cam1, physical reference time | GS-5PC | RS-7AC | RS-44PC | Gyro row correction + GS | Row correction + gyro rotation and fitted translation | Change from RS-7AC [paired 95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Recording 1, stride 10 | .459 | .505 | .522 | .694 | .863 | +.358 [.285, .440] |
| Recording 1, stride 20 | .657 | .718 | .715 | .743 | .897 | +.180 [.133, .226] |
| Recording 2, stride 10 | .294 | .312 | .321 | .633 | .697 | +.384 [.315, .456] |
| Recording 2, stride 20 | .308 | .328 | .329 | .641 | .697 | +.369 [.281, .453] |

The additional input is the calibrated raw 200 Hz gyroscope. No training or mocap enters its prediction. The fixed-rotation fit without row correction on recording 2 gives .323 and .310. The zero-readout cam0 control reproduces the GS estimates. On cam1, 7-AC returned all four velocity vectors exactly zero on 79–89 of the 100 pairs per cell. Median per-pair CPU time on Edge-04 ranged from 144.6 to 154.9 ms for 7-AC and 8.2 to 8.4 ms for the gyro row correction plus translation fit. Both consume the same RTX 5090 RoMa predictions, approximately 0.51 s per pair. Gyro integration over the recording is a one-time preprocessing cost excluded from those solve times.

The public pair sampler covers only 13.5–14.7% of recording 1 and 20.4–22.3% of recording 2 in these cells. The 12-pair block intervals describe these segments. Sequence 1 was used for method development; sequence 2 tested the fixed choice. Sequences 3–10 provide a further registered test. Gyro-aided rolling-shutter geometry and relative pose have substantial prior art. The measured contribution here is the public stream audit and the paired estimate of the information lost by treating the physical rolling images as global shutter. [Pose outputs and figure](rsvi_pose_pilot/) · [Prior gyro-aided pose solver](https://arxiv.org/abs/1904.06770)

### Sintel paired-render transfer of MOVi-E training

All 1,041 adjacent pairs in 23 animations have corrected camera/depth targets and both released renderings. On support common to three geometry conventions, the animation-macro fraction within 1 px of rendered observed flow was .761 for optical-axis depth, .698 for radial range and .142 for the reversed camera transform. Moving objects make observed flow differ from the camera target. We used the preregistered optical-axis convention for evaluation. SEA Spring-M's training schedule includes Sintel, while each learned fusion was fitted on MOVi-E. [Sintel geometry release](https://sintel.is.tue.mpg.de/depth) · [Protocol](../scripts/registration/recent/sintel_protocol.md)

| Method | Clean camera EPE | Final camera EPE | Clean-to-final vector change | RTX 4090 D median, clean |
|---|---:|---:|---:|---:|
| SEA homography | 3.935 | 4.118 | 1.672 px | 74.3 ms |
| MOVi spatial-89 | 3.997 | 4.260 | 1.809 px | 76.3 ms |
| Disagreement threshold | 3.858 | 4.050 | 1.703 px | shared SEA front end |
| Frozen disparity-89 | 3.540 | 3.937 | 2.121 px | 157.7 ms |
| CamFlow | 9.277 | 10.253 | 5.402 px | 50.6 ms |

The primary spatial model reduced clean EPE by 0.873 px where observed and camera flow differed by at most 1 px. It increased EPE by 1.696 px on the larger-discrepancy subgroup. The effect recurred on the final render (−0.316 and +1.306 px). Empty frame subgroups are omitted from their respective means. The later frozen disparity-89 achieved the lowest overall mean on each render, but improved over the homography on only 12/23 clean and 11/23 final animations. Its paired animation intervals include zero (clean −0.395 [−1.027, +0.083], final −0.182 [−0.775, +0.242]). Fixed disagreement thresholding improved modestly across 17/23 animations on each render. Changing appearance alone moves the disparity model's predicted vectors more than the homography's. [Frame scores, paired contrasts, geometry audit and plot](sintel_transfer/)

### Held-out large metric depth and relative pose solvers

All four frozen methods covered all 2,313 gap-three pairs on eight moving-camera recordings. Large metric depth with SEA tracks and PnP reached 2.22542 px, versus 2.36094 for the source-disparity fit (−0.13552 [−0.22661, −0.04769], seven of eight recordings). The same depth with SuperPoint/LightGlue and PnP reached 2.28886 (−0.07208 [−0.20834, +0.07518]). Calibrated MADPose obtained 2.37949 and 2.41079 respectively. No solver fell back or projected a scored point behind the camera. The SEA PnP median was 176.3 ms for the 5090 depth/matching front end and 4.3 ms for CPU fitting. Calibrated MADPose used the same inputs and 522.8 ms median CPU solve time. The source-disparity anchor used a smaller relative-depth encoder, so the PnP gain includes changes in both depth and solver. [Held-out poses, timing and intervals](tum_pose_solvers_test/)

On the two separate static-camera recordings (345 pairs), SEA metric PnP reached 0.92795 px, SP/LightGlue metric PnP 0.98243, calibrated MADPose with SEA 1.02437, and calibrated MADPose with SP/LightGlue 1.26739. The disparity anchor was 1.05940. With only two recordings, the per-recording values are more informative than the bootstrap interval. [Static controls](tum_pose_solvers_control/)

### RGB evidence around a rolling exposure

On recording 3, the first independent test for the visual correction, rotation estimated from neighboring frames raised physical cam1 pose AUC@5° from .153 to .328 at stride 10 and from .364 to .641 at stride 20. The paired gains over released RS-7AC were +.176 [.081, .251] and +.278 [.217, .340]. Both methods use the same 500 original RoMa matches and all 100 pairs per stride. The visual method can read the preceding and following RGB frames at each endpoint, up to six images total. Applying its correction in reverse gave .084/.191. Estimating a single angular rate from the two endpoints gave .119/.345. Correcting by local image-plane track velocity gave .315/.728. Calibrated gyroscope rotation with a fitted translation gave .640/.722.

The stricter angular metric matters. At stride 10, AUC@20° was .576 with neighbor rotation and .585 with RS-7AC. At stride 20 it was .843 and .768. Median Edge-04 CPU time for the neighbor method was 143/147 ms at the two strides, versus 191/155 ms for RS-7AC, in addition to shared RTX 4090 D matching. On synchronized global-shutter cam0, zero row duration reproduced GS exactly. Recordings 1–2 supplied development data for this visual follow-up. These intervals resample 12-pair temporal blocks within one release-selected segment per stride. The registered remaining recordings and a released three-frame learned rectifier provide separate replication and comparison. [Independent pair predictions, scores and plot](rsvi_visual_seq3/) · [Development results](rsvi_visual_dev/) · [Frozen protocol](../scripts/registration/recent/rsvi_protocol.md)

### Frozen multiview depth confirmation

Across all eight moving-camera TUM recordings and 2,313 held-out image pairs, six genuine views improved DA3 direct camera EPE from 3.18723 to 2.67919 px. The recording-paired change was −0.50804 [−0.59342, −0.44152]. Repeating the endpoints into six slots gave 3.32330. With the common SEA-track PnP solver, two versus six genuine views gave 2.49886 versus 2.32508, a change of −0.17378 [−0.32547, −0.06480]. All eight recordings improved in both comparisons. The six-view PnP advantage over the disparity anchor was smaller and uncertain, −0.03585 [−0.09486, +0.01672]. The separately evaluated two-view Large metric-depth PnP reached 2.22542 on this split. Median 5090 time for DA3 direct rose from 55.1 to 133.1 ms, and for the PnP path from 80.4 to 158.7 ms. Both two-view paths reproduced the frozen per-pair results exactly.

On 345 pairs from the two static-camera controls, genuine neighbors changed direct EPE from 2.20390 to 1.62781 and PnP EPE from 1.09267 to 1.00340. The dependence on real temporal evidence replicated across both control recordings. [Moving-camera controls and intervals](tum_da3_context_test/) · [Static-camera results](tum_da3_context_control/) · [Metric depth comparator](tum_pose_solvers_test/)

### RoMa local warp derivatives at fixed HPatches matches

The released rolling-shutter extractor uses the sampled source coordinate to index the full concatenated forward/backward warp. On 420 held-out HPatches pairs, correcting the index and inverting the target-grid derivative for backward samples reduced the mean pair-median Jacobian error on 3 px inliers from .215 to .023. The same change occurred in both sampling directions. The annotated reference is the derivative of the ground-truth homography at the matched source location.

With the same 500 points and 16 px affine-refit radius, corner AUC@1 px rose from 43.25 to 44.34 (+1.10 percentage points [.34, 1.89], 84-scene bootstrap). The initial point-only homography scored 45.76, above even the true-derivative refit at 45.06. Correct local derivatives therefore fix a measurable release error while the tested HPatches refit still degrades the point-only estimate. Median 5090 time was 294 ms for matching and 3.88 ms for both derivative alternatives together. The next check holds the TUM-RSVI correspondences fixed and measures the downstream released 7-AC relative pose directly. [Scores, directional derivatives and intervals](rsvi_affine_hpatches/)

### Dynamic Bonn cross-sensor transfer

On all 24 independent Bonn dynamic recordings, the MOVi-E-trained disparity-89 reduced the recording-macro camera EPE of its own RGB disparity anchor from 3.22786 to 2.80054 px over 4,254 gap-three pairs. The paired change was −0.42732 [−0.85807, −0.09811], with 17/24 recordings improved. Its visible-support change was −0.31074 [−0.66605, −0.06780] over 4,248 pairs with valid target-depth support. The simple SEA homography reached 2.79725 overall, versus 3.12750 for DA3/SEA PnP and 4.01012 for released CamFlow. Disparity-89 improved over the homography in 19/24 recordings, yet its mean difference was +0.00329 [−0.05096, +0.07067]. Median inference times on the 4090 D were 116.5 ms and 59.0 ms respectively. The static-scene calibration residual limits interpretation of small differences against these motion-capture-derived targets. [Paired results, per-recording plot and timings](bonn_dynamic/) · [Calibration residuals](bonn_static/)

### Stronger rolling-shutter comparators on the development recordings

The 7-AC paper specifies unit-weight affine LM and MAGSAC. The released example uses point-only nonminimal refinement and MSAC. We ran the released native affine-LM dispatch with the stated weight and scoring on the same 500 RoMa ACs. On cam1, recording 1 strides 10/20 yielded .524/.721 pose AUC@5°, and recording 2 yielded .314/.323. For the public example the same cells gave .505/.718 and .312/.328. The matcher weights, rotation/translation target and sample budgets are fixed throughout. The authors' exact training-free evaluation inputs remain unverified.

DFRSC, a released CVPR 2024 three-frame rectifier, is a stronger comparator for temporal RGB. With native-size BS-RSC EMA inference at both endpoints followed by new RoMa matches and ordinary GS, it achieved .610/.767 on recording 1 and .658/.720 on recording 2. Our sparse neighbor-rotation correction achieved .594/.757 and .615/.633. Running 7-AC on DFRSC images reached .672/.828 and .702/.757. Across all four cells the learned rectifier plus 7-AC outperformed the sparse visual approach. Median feature-extraction times on the 5090 were 676 ms for the two restored endpoints plus matching and 498 ms for original RGB RoMa. Edge-04 CPU solving took another 34 ms for DFRSC+GS or 159 ms for DFRSC+7-AC. Both sequences were development data for the sparse visual approach. [Complete paired development results](rsvi_dfrsc_development/) · [DFRSC](https://github.com/ljzycmd/DFRSC)

Replacing RoMa with native AffineLoMa-B on recording 1 gave raw MAGSAC/affine-LM AUC@5° of .365/.599, sparse neighbor rotation .561/.687, local image velocity .609/.747 and gyro translation fit .835/.897. The actual retained count was 500 in each cam1 pair here, with 197 ms median extraction time on the 4090 D. This is a second matcher on a development recording. [Paired scores and measured match counts](rsvi_loma_development/)

### TUM-trained ensembles on an independent sensor

All nine TUM-trained checkpoints completed Bonn evaluation over 4,254 pairs. The fine-tuned ensemble reached 3.03022 px recording-macro camera EPE. This improved over its raw disparity anchor of 3.22786 by −0.19764 [−0.39361, −0.05016], but increased error versus its synthetic initialization (2.80054) by +0.22968 [+0.04437, +0.47001]. Both anchors replayed exactly on every Bonn pair. Fine-tuning had improved over that same initialization on TUM by 0.24600 px. Its benefit changes sign on the independent capture system. From-scratch and global TUM ensembles reached 3.11072 and 3.12348. Per-seed values, recorded checkpoints and the static-scene camera audit accompany the full result. [All checkpoints on Bonn](bonn_adapt/) · [Training and held-out TUM results](tum_adapt/)

### Two-image angular readout refinement on physical rolling-shutter images

The 7-AC release jointly fits central pose, angular and translational readout motion. Schubert et al. estimate keyframe velocities in multiframe direct odometry. Here the candidate takes the same two RoMa images as the released solver and starts from its MSAC pose. It estimates two angular readout vectors using the original sensor rows, an exact rotation at each observation and a bounded robust epipolar fit. It assumes negligible translation within each exposure. The gyro-rate row is a separate sensor-assisted control. [Baráth](https://arxiv.org/abs/2606.26863) · [Schubert et al.](https://arxiv.org/abs/1808.00558)

| Physical cam1 AUC@5°, equal weight by recording and stride | Released 7-AC, MAGSAC/affine LM | Same solver, physical row offsets | Two-image angular fit | DFRSC + 7-AC, up to six images |
|---|---:|---:|---:|---:|
| Development 1–2, published pairs | .471 | .475 | .728 | .740 |
| Development 1–2, disjoint time-distributed pairs | .097 | — | .315 | — |
| Independent recording 3, published pairs | .255 | .262 | .595 | .571 |

On recording 3, the two-image fit raised AUC@5° from .154 to .587 at stride 10 and from .357 to .603 at stride 20. Shuffling sensor rows reduced its scores to .160/.373. DFRSC+7-AC reached .469/.674, beating the fit at the longer stride. At AUC@20° the two-image fit and DFRSC+7-AC averaged .867 and .870. Median per-pair time on Edge-04 was 798 ms for the two-image pipeline, including its original 7-AC initialization and 53 ms refinement, versus 712 ms for weighted 7-AC and 1,025 ms for DFRSC+7-AC. Each cell has 100 pairs. Across development pairs the frozen Large indoor depth prior gave .287 with PnP and .288 with row-aware 3D fitting. It does not support the improvement seen with free-depth epipolar geometry. The disjoint time sample was substantially harder than the release-selected segment on both development recordings. Additional recordings and independent matcher confirmations remain in progress. [Development and depth controls](rsvi_two_frame_dev/) · [Disjoint time sample](rsvi_two_frame_duration_dev/) · [First independent recording](rsvi_two_frame_seq3/)

### Transfer across current matchers and angular motion components

| TUM-RSVI cam1 on recordings 1–2 | 7-AC MAGSAC/affine LM | Central pose refit | Physical-row fit | Change vs affine LM | Additional CPU fit |
|---|---:|---:|---:|---:|---:|
| Released RoMa, 500 points | .471 | .465 | .728 | +.257 | 37 ms |
| RoMa v2 precise, 500 points | .471 | .461 | .693 | +.222 | 26 ms |
| AffineLoMa-B, up to 500 points | .394 | .451 | .373 | −.021 | 92 ms |

Scores are equal-weight recording/stride pose AUC@5°. On RoMa v2 the physical fit improved all four development cells. Median feature time on the RTX 5090 was 345 ms and the summed matching, 7-AC initialization and physical fit took 534 ms. On AffineLoMa-B, matching took 198 ms on the 4090 D and the corresponding median pipeline time was 487 ms. The minimum LoMa count was 434 on cam1. These device-specific measurements include recorded component times and concurrent CPU load. In follow-up recording 3, LoMa physical fits scored .337/.232 against affine LM .184/.358. This matcher exhibited both positive and negative changes on the two strides, unlike the original dense matcher. All images, central pose targets and per-matcher point sets were matched within each comparison. [RoMa v2 development](rsvi_romav2_two_frame_dev/) · [AffineLoMa development](rsvi_loma_two_frame_dev/) · [AffineLoMa independent recording 3](rsvi_loma_two_frame_seq3/)

On recordings 1–5, which supplied the angular-mode hypothesis, the common-only fit scored .397, differential-only .644, six-variable physical .695 and the six-variable fit with a stronger common prior .668. The pose-only fit scored .363. Across the ten recording/stride cells the median ratio of the leading common to differential singular value was .106 after removing the central-pose directions. The full fit's gyro agreement was .946 for differential motion and .280 for common motion, using within-cell median direction cosines followed by equal recording and stride weights. Even though differential motion carries more signal, setting the common component to zero reduced AUC on all five development recordings. [Per-recording spectra, mode fits and runtime](rsvi_modes_development/)

On all ten TUM-RSVI recordings, 1,864 synchronized, independently tracked camera pairs passed the timing diagnostic. On cam1 the mean pair-median Sampson distance, averaged equally across recordings, was 5.432 px at the first-row timestamp, 2.763 at a uniform middle-row time and 1.691 under the manufacturer's physical scan. All ten recordings improved from uniform center to physical rows, with mean change −1.072 px and recording-bootstrap interval [−1.479, −0.689]. Reversing the scan yielded 4.336 px. Cam0 scored 1.634 at the global frame timestamp and 5.243 under the rolling schedule. On recordings 3–10 the paired camera interaction for changing uniform center to physical rows was −0.830 px [−1.229, −0.452]. The physical cameras are 0.109 m apart and track distinct image points. This mocap diagnostic establishes sensitivity of geometric consistency to exposure time. [Every recording and matched time pair](rsvi_timing_complete/)

On the two development recordings, replacing only the released original RoMa warp derivative changed physical-cam1 MAGSAC/affine-LM AUC@5° from .4707 to .4724. Camera and feature identities were verified across 800 pairs spanning both shutters. Every five-point model and inlier count replayed exactly; the maximum absolute ordered point replay error was zero. This downstream effect is small relative to the large directly measured HPatches derivative correction. [Controlled pose replay](rsvi_branch_development/)

At the same source points and original 7-AC start, the bidirectionally checked patch update changed the LoMa physical fit from .373 to .398 on development recordings 1–2. Reversing its accepted displacements yielded .244. The four cam1 cells averaged 59.8% of matches accepted, 0.86 px mean movement among accepted tracks (cell medians), and 50 ms additional CPU processing. On the same recordings this intervention changed native RoMa .728 to .703 and RoMa v2 .693 to .670. The small improvement on LoMa left it close to its .394 unmodified affine-LM baseline. The five-point-initialized physical fit on original RoMa reached .709 versus .728 for the 7-AC start, with median summed component times of 579 and 693 ms respectively. [LoMa localization evidence](rsvi_loma_localization_dev/) · [Frozen controls](../scripts/registration/recent/rsvi_protocol.md)

### Where the matcher difference enters the angular pose fit

With the same AffineLoMa source points, point order, match count and initial central pose, replacing only target coordinates by the forward RoMa v2 field raised development AUC@5° from .373 to .695. All four recording/stride cells improved. Performing the same replacement in the central pose-only model changed .451 to .461. Accepting only displacements within 5 px and overlap at least .5 produced .565 in the angular model. Reversing those accepted displacements produced .174. The median accepted fraction by cell ranged from 93.1% to 96.2%. Using the native bidirectional dense sample with the same sparse initializer yielded .693. These are 400 cam1 pairs across two recordings. The diagnostic uses both models, with median 198 ms for the 4090 D sparse matcher, 324 ms for the 5090 dense query and 28 ms CPU refinement after initialization. Those stages spanned machines; their sum is a component-cost estimate. The independently replayed sparse estimates matched the earlier run to within 1e-7 in every pose entry. [Fixed-source measurements and plot](rsvi_target_swap_dev/)

On independent recording 3, the native RoMa v2 pipeline raised AUC@5° from .276 to .595, @10° from .484 to .770 and @20° from .678 to .879. Both strides improved, with 200 scored cam1 pairs in total. Matching took 434 ms on the 4090 D, physical refinement another 30 ms, and the median summed pipeline time was 649 ms. This is independent replication of the native dense method. The sparse-source swap has its own registered confirmation on recordings 3–10. [RoMa v2 independent scores](rsvi_romav2_two_frame_seq3/)
### Controls for the rolling-shutter localization gap

On TUM-RSVI development recordings 1–2, rejecting the sparse matches that disagreed with the dense teacher raised AffineLoMa angular-pose AUC@5° from .373 to .524. A random subset of the same size scored .374. Relocating the accepted targets to the dense coordinates raised the score to .750. The image-only forward/backward LK confidence gate reached .502 with original targets and .537 with LK coordinates. Adding the derivative of physical scan time to point normalization raised the unfiltered sparse score to .470. Affine tangents at 8 px changed that to .472. All values use the same sparse source points and initializer before each intervention. The gate and correction training experiment uses recordings 1–3 for gradients, 4–5 for checkpoint selection and 6–10 for testing. [Per-pair controls and timings](rsvi_affine_subset_dev/)

On the same 400 development pairs using the original RoMa matcher, supplying both endpoint displacements from mocap and the central baseline scale changed angular-only pose AUC@5° from .728 to .781. The per-recording changes were +.007 and +.097. Projecting the displacement onto the baseline reproduced the angular-only score to within one millionth. Shuffling the translation row times alone reduced AUC to .457. This measures headroom with privileged motion. The median true-pose geometric residual increased on one of the four cells despite improved central pose there. [Geometric diagnostics and pose scores](rsvi_translation_oracle_dev/)

On the first static Bonn recording, static_close_far, both matchers used the same 200 frame pairs. With RoMa v2 the physical-row estimate reached .585 at AUC@5°, versus .353 for released MAGSAC with affine LM, .361 for the central pose refit and .361 with permuted scan rows. With AffineLoMa the values were .304, .256, .335 and .335. The RoMa v2 matches took a median 351 ms on the 5090 and AffineLoMa 193 ms on the 4090 D. CPU physical fits took 24 and 50 ms respectively after initialization. This is one static-scene diagnostic from the external sensor. The registered primary external comparison covers the 24 dynamic recordings. [Bonn pair identities, scores and device-specific cost](bonn_rs_first_static/)

### Constant angular velocity between the two exposures

On TUM-RSVI recordings 1–2, the SOFT2-RS monocular motion equation gave .465 pose AUC@5° with the symmetric point-to-line loss. Keeping rotation constant across matches gave .466. With identical Cauchy loss and all 500 RoMa correspondences, the single angular velocity gave .465, while independent endpoint velocities gave .728. Median CPU fit times after initialization were 4.3, 13.0 and 36.9 ms for symmetric constant-rate, robust constant-rate and independent-endpoint fits respectively. On the time-distributed sample, the three scores were .101, .099 and .315. With RoMa v2 on release pairs they were .461, .460 and .693. Each comparison covers 400 image pairs. The two endpoints are about 0.5 or 1.0 s apart, much longer than the 30 ms readout. A constant interframe rate puts a strong constraint on motion within either image. The stereo odometry system in the paper was evaluated on consecutive driving frames. Its full pipeline and native feature selection have no public implementation. [RoMa release pairs](rsvi_constant_release_dev/) · [Disjoint time sample](rsvi_constant_duration_dev/) · [RoMa v2](rsvi_constant_romav2_dev/) · [Cvišić et al., equations 4–6](https://lamor.fer.hr/images/50050805/2025-cvisic-rssoft-ecmr.pdf)

The second static Bonn scene contributed 200 further pairs. On this scene RoMa v2 changed from .244 with affine LM and .262 with pose-only to .301 with the physical fit. AffineLoMa moved from .144 and .220 to .083. The dense physical fit gained less on this recording than on static_close_far. The sparse physical fit underperformed pose-only on both recordings. [Both static recordings, paired pose results and GPU timings](bonn_rs_static_both/)

### Frozen two-image result on all eight confirmation recordings

All 1,600 selected cam1 pairs on TUM-RSVI recordings 3–10 had central pose truth and a valid endpoint fit. Each comparison uses the same 500 original RoMa correspondences. We average AUC over strides 10 and 20 within each recording and then average the eight recordings. Intervals use 5,000 paired recording bootstrap draws.

| Pose estimate on physical cam1 | AUC@5° | AUC@10° | AUC@20° | Interpretation |
|---|---:|---:|---:|---|
| Released 7-AC with paper-style MAGSAC and affine LM | .264 | .444 | .635 | Strong released rolling-camera comparator |
| Same affine LM with the physical row times | .293 | .482 | .675 | Timing alone recovers part of the gap |
| Central pose only, same initializer and robust fit | .282 | .474 | .674 | Control for post-refinement |
| Two independent endpoint rotations, permuted rows | .282 | .473 | .673 | Control for parameter count |
| Two independent endpoint rotations, physical rows | **.576** | **.738** | **.842** | Eight recording-level wins over affine LM |

The endpoint fit improves AUC@5° over affine LM by +.312 [+.236, +.388], over physical-time affine LM by +.283 [+.176, +.379], and over the reimplemented SOFT2-RS constant-rate equation with symmetric residuals by +.290 [+.198, +.377]. Median translation-axis error across pairs falls from 5.03° with affine LM to 1.47°; median rotation error changes from .79° to .68°. On the synchronized global camera, the false rolling assumption reduces .868 pose-only AUC@5° to .660. The physical cam1 fit does lose on individual cells, notably recording 8 at stride 10, with .301 versus .671 for physical-time affine LM. Recordings 3–7 used 4090 D features with median 546 ms matching and 52 ms CPU refinement after initialization. Recordings 8–10 used 5090 features with 479 ms matching and 70 ms CPU refinement. The latter CPU work also ran on Edge-04. Median summed times were 788 and 824 ms for those groups. The two devices processed different recordings under different CPU loads. [Pair-level evaluation and shutter controls](rsvi_two_frame_confirm/) · [Constant-rate controls](rsvi_constant_release_confirm/)

On the five recordings reserved for the angular-mode follow-up, differential rotation alone yielded .485 and the complete fit .519. Estimating only common rotation gave .304. A stronger prior on the common component gave .523 with a change of +.004 [−.028, +.030] from the complete fit. The median leading sensitivity ratio of common to differential modes was .208 across the ten recording/stride cells; the full-fit gyro direction cosines averaged .211 and .853 respectively. [Conditioning and angular-mode controls](rsvi_modes_confirm/)

Supplying mocap-derived endpoint translations and the central baseline scale lifted cam1 AUC@5° from .576 to .634 on the eight confirmation recordings, +.057 [+.036, +.081] with eight wins. Parallel-only translation reproduced the angular-only result within one millionth, while permuting the translation timestamps reduced AUC to .276. Known motion gives measurable extra headroom above the RGB result. [Translation diagnostics, exact replay and oracle](rsvi_translation_oracle_confirm/)

RoMa v2 precise also completed all 1,600 cam1 confirmation pairs. With 500 correspondences and the same 7-AC initializer, independent endpoint rotations improved AUC@5/10/20° from .277/.461/.656 for paper-style 7-AC to .586/.765/.870. The @5° change was +.309 [+.226, +.389], positive on all eight recordings. The reimplemented constant-rate symmetric fit scored .285, the robust constant-rate fit .281, and permuted times .282. On cam0, a false rolling assumption reduced .872 to .661. Median v2 matching / CPU refinement cost was 434 / 34 ms on the 600 pairs matched on Edge-04 and 345 / 55 ms on the 1,000 pairs matched on the 5090. The summed median pipeline costs including initialization were 658 and 616 ms. This completes the matched-budget comparison. The separate 5,000-match native evaluation uses the public five-point procedure and five random permutations. [Second dense matcher on all eight recordings](rsvi_romav2_confirm/) · [Constant-rate contrasts](rsvi_constant_romav2_confirm/)

An exploratory stratification compares the measured endpoint gyroscope rotations over the readout, expressing both in the target basis with the estimated central rotation. With development-set tertile boundaries, RoMa v2 gained −.049, +.156 and +.376 AUC@5° over affine LM on confirmation pairs with low, intermediate and high endpoint differences. These bins contain 102, 349 and 1,149 pairs, spanning six, six and eight recordings. Original RoMa gave −.024, +.166 and +.382. The mix of recordings and strides differs between bins. Most confirmation pairs have larger endpoint differences than typical development pairs. These are explanatory strata using an external sensor, not deployed routing decisions. [Measured motion differences, bin cutoffs and recording counts](rsvi_gyro_strata/)

### Estimating transverse motion from RGB

On all eight TUM-RSVI confirmation recordings, the four extra RGB-estimated translation components recovered 4.5% of the original RoMa motion-capture oracle gain at AUC@5°. Angular-only scored .5762, estimated translation .5788 (change +.0026 [−.0094, +.0195], three of eight recordings improved), and motion-capture translation .6335. The prespecified half-width prior scored .5830 (+.0067 [+.0020, +.0128], 11.8% of the oracle gain). RoMa v2 moved from .5856 to .6007 with the main prior (+.0151 [−.0037, +.0368]) and .5991 with the half-width prior (+.0135 [+.0042, +.0243]). Each matcher used the same 1,600 image pairs. For original RoMa, the main prior reduced AUC@20° by .0062. These results retain angular-only as the principal estimator.

Direction agreed with mocap more often for larger displacements. Among the 567 original-RoMa endpoints with transverse motion between .05 and .20 central-baseline lengths, the median direction cosine was .910 with physical times and −.032 after permuting translation times. The median estimated magnitude was .025 against .071 measured. Median Edge-04 CPU fitting times for original RoMa rose from 52 to 67 ms on the 4090 D match group and 70 to 107 ms on the 5090 match group. With RoMa v2 they rose from 33 to 85 ms and 55 to 83 ms. [Original RoMa estimates and oracle](rsvi_transverse_release_confirm/) · [RoMa v2 estimates](rsvi_transverse_romav2_confirm/)

### Five-point initialization and local affine evidence

Starting from the released five-point MSAC pose, the physical fit scored .551 AUC@5° against .251 for its unchanged start and .260 for its pose-only refit. It improved over paper-style 7-AC with affine LM by +.287 [+.209, +.367] on the same 1,600 original RoMa pairs. Changing the initializer from 7-AC to five-point cost .025 AUC [−.035, −.016]. Median summed pipeline time fell from 788 to 638 ms in the 4090 D match group and from 823 to 623 ms in the 5090 group. On the synchronized global camera the five-point initialization reached .793 with pose-only refinement, against .868 starting from 7-AC. [Initializers, compute and per-recording accuracy](rsvi_gs_init_confirm/)

On 1,400 cam1 pairs across the seven prespecified recordings for the gradient test, differentiating the distorted scan time with respect to both endpoint pixels raised RoMa v2 physical AUC@5° from .5842 to .6029 (+.0187 [+.0121, +.0245], seven recording-level wins). Including the 8 px affine tangent reduced it to .5933, seven losses against the point-only derivative. The finite-difference checks had maximum absolute discrepancy below 6e−13. [Gradient, radius and shuffle controls](rsvi_tangent_romav2_confirm/)

### Sparse patch student training

All three seeds completed 30 epochs on 299,110 examples drawn from 600 image pairs on recordings 1–3. The 159,195-parameter model's teacher-accepted training EPE moved from .567 to .242 px (seed 47), .592 to .244 (89), and .591 to .244 (131). The RTX 5090 took 46.3–46.6 s of summed optimizer time per run after loading the data. All 90 checkpoints contain optimizer and scheduler state. The registered selection metric is physical pose AUC on recordings 4–5. [Training curves, data fingerprint and checkpoint hashes](rsvi_student_training/)

### Two-view foundation pose and depth-based baselines on TUM-RSVI

Across the two development recordings (400 cam1 pairs), direct DA3-Large-1.1 reached .2152 AUC@5°. The released RePoseD scale-only and scale-plus-shift solvers reached .4548 and .4579 using DA3's two depths and RoMa v2 matches. Paper-style 7-AC scored .4706. Starting the frozen physical fit from direct DA3, either RePoseD pose or 7-AC gave .6931 to four decimal places. Central pose-only refinement gave .4608–.4609. All 500 matched locations per image pair had valid depths and all solvers returned a pose. DA3 alone took 64 ms median on the 5090. The median sum of components was 441 ms for the DA3-start physical fit and 534 ms for the 7-AC-start fit, with Edge-04 CPU optimization. These comparisons use the RePoseD author wheel with a different depth frontend from the public MoGe demo. [Paired results, controls and costs](rsvi_da3_dev/)

### Depth and epipolar initializers on the eight confirmation recordings

| Two-image method, RoMa v2 for correspondence-based rows | Direct pose AUC@5° | Central pose refit | Exposure-aware refit |
|---|---:|---:|---:|
| DA3-Large-1.1 camera head | .1707 | .2833 | .5896 |
| RePoseD scale, joint DA3 depths | .2923 | .2829 | .5877 |
| RePoseD scale and shifts, joint DA3 depths | .2923 | .2824 | .5870 |
| 7-AC | .2765 (paper-style affine LM) | .2824 | .5856 |

All 1,600 pairs on cam1 recordings 3–10 have central-time ground truth. For the RePoseD scale-and-shifts start, exposure-aware refinement improved on direct estimation by +.2947 [.2056, .3780] and on central refitting by +.3046 [.2114, .3884]. Every recording improved in both comparisons. Six RePoseD scale-and-shifts estimates failed and counted at 180°. Changing the exposure-aware fit's start from example 7-AC to direct DA3 changed AUC by +.0040 [−.0009, .0122]. DA3 costs a median 64 ms/pair on the 5090. In the subset with 5090 matches, replacing 7-AC initialization with DA3 changed summed median pipeline cost from 616 to 456 ms. For 4090 D matches and DA3 on the 5090 the corresponding costs were 658 and 537 ms. Solving was on Edge CPU, and these are sums of measured components per pair. [All poses, split scores, timing and configurations](rsvi_da3_confirm/)

### Match density and short exposures

On the two development recordings, native RoMa v2 five-point followed by a physical fit on 5,000 matches scored .205/.325/.429/.296/.234 at frame gaps 1/2/5/10/20 (first shuffle). Giving those same matches total weight 500 raised scores to .354/.461/.556/.485/.351, with a gain at every gap in each recording. A nested 500-point fit scored .349/.450/.550/.486/.339. At gap 5 its median fit cost was 32 ms versus 161 ms for the normalized full field on Edge CPU. In the public five-trial baseline, explicit far-point cheirality recovered all 33 failed adjacent-pair trials out of 640, changing adjacent AUC from .100 to .103. The eight other recordings are reserved for confirmation. [Density mechanism](rsvi_density_dev/) · [Exact public five-point call](rsvi_native_gap_dev/) · [Explicit cheirality distance](rsvi_far_gap_dev/)

### OpenLORIS office development traversal

| Color frame gap | Median baseline | MAGSAC five-point | Central fit, 5,000 | Exposure-aware, 5,000 at weight 500 | Calibrated upright planar solver |
|---:|---:|---:|---:|---:|---:|
| 1 | 7 mm | .111 | .112 | .076 | .226 |
| 5 | 37 mm | .349 | .385 | .438 | .401 |
| 15 | 112 mm | .474 | .469 | .592 | .425 |
| 30 | 223 mm | .558 | .567 | .629 | .431 |

These are nominal-timestamp AUC@5° values on 64 common time anchors per gap from office1-1, a slow wheeled trajectory with independent OptiTrack poses. The 500-point exposure-aware fit scored .085/.413/.576/.625; permuting its time rows gave .102/.366/.464/.564. The calibrated planar baseline uses the known platform vertical and PoseLib's two-point solver. At gap 1 no selected pair moved 2 cm. At gap 15 the full normalized fit took 133 ms on Edge CPU after the median 329 ms 5090 matching pass and 23 ms far-five-point initializer. The six remaining traversals have a frozen confirmation protocol. Published color timestamps do not identify a calibrated center-row time in the archive. [All predictions, shifted timestamps and baseline strata](openloris_office_dev/) · [Frozen sensor protocol](../scripts/registration/recent/rsvi_protocol.md)

### Dynamic Bonn RGB-D, 24 external recordings

The frozen RoMa v2 two-image fit returned poses for all 4,800 selected pairs. Against 7-AC MAGSAC/affine LM it raised macro AUC@5° from .1050 to .1214, +.0163 [.0035, .0299], winning 14 of 24 recordings. At AUC@10° the scores were .230 and .246, and at AUC@20° they were .396 and .391, respectively. Permuting rows reduced AUC@5° to .1018. The cell-average median translation-axis error increased from 15.4° to 17.7° while strict AUC improved. Median summed component cost was 558 ms for 7-AC and 571 ms for the physical fit, including 350 ms of matching on the 5090 and CPU solving on Edge-04. This is a modest strict-threshold transfer compared with the TUM-RSVI gain. Both static diagnostic recordings are separate. [All dynamic recording scores and paired intervals](bonn_rs_dynamic_dense/) · [Static diagnostics](bonn_rs_static_both/)

### Full-compute 7-AC and a second sampling of the recordings

Restoring the pinned 7-AC binding defaults gave original RoMa AUC@5° of .2302 over the 1,600 cam1 confirmation pairs. The 1,000-iteration public example settings with affine LM scored .2638. The paired difference for the larger budget was −.0336 [−.0567, −.0112]. The fraction of outputs with all four readout vectors exactly zero fell from 92.9% to 82.4%. Unconditionally accepting a further call to the released 17-parameter BA on the returned inliers reduced AUC to .0359. Giving the reference solver more hypotheses and accepting its last local fit did not close the gap to the two-image angular fit (.5762). The default-budget median trial count reached 5,000. [Full-compute confirmation](rsvi_full_7ac_confirm/) · [Development](rsvi_full_7ac_dev/) · [Dai 20- and 44-point implementations on the same images](rsvi_dai_confirm/)

On a separate time-distributed sample from recordings 3–10, original RoMa with physical angular fitting scored .4699 against .2013 for affine 7-AC and .2417 for the symmetric point-to-line SOFT2-RS motion equation. The respective paired gains were +.2686 [.1272, .4039] and +.2282 [.0882, .3642], seven wins in eight recordings. This is transfer across sampling on the same recordings. Adding RGB-estimated transverse motion changed .4699 to .4663, while motion-capture transverse motion reached .5000. The registered stronger shrinkage gave .4741 with its gain interval crossing zero. [Time-distributed pose and constant-motion controls](rsvi_constant_duration_confirm/) · [Translation estimated from RGB and from motion capture](rsvi_transverse_duration_confirm/)

### Rolling-shutter pose on the same 1,600 cam1 pairs

| Pipeline | Input frames (max) | AUC@5° | AUC@10° | AUC@20° |
|---|---:|---:|---:|---:|
| RoMa + Dai 20-point | 2 | .3431 | .5423 | .7210 |
| RoMa + 7-AC affine LM | 2 | .2638 | .4435 | .6354 |
| RoMa + DFRSC + 7-AC | 6 | .5666 | .7432 | .8528 |
| RoMa + two-image angular fit | 2 | .5762 | .7376 | .8421 |
| RoMa v2 + 7-AC affine LM | 2 | .2765 | .4612 | .6558 |
| RoMa v2 + RePoseD scale and shifts | 2 | .2923 | .4796 | .6758 |
| RoMa v2 + two-image angular fit | 2 | .5856 | .7645 | .8696 |

The table weights the eight held-out recordings and the two strides equally. Each cell uses the release metric, the maximum of rotation error and unsigned translation-axis error, against the physical midpoint pose. The public 7-AC example loader selects cam0, the global-shutter sensor. The camera used for the paper's reported scores has not been independently verified. These numbers use the right rolling-shutter camera, cam1. SOFT2-RS comparisons in the full table cover its monocular motion equation. The published system also uses stereo and temporal odometry.

Using original RoMa, the two-image fit beat affine 7-AC at AUC@5° by 31.25 percentage points (95% paired recording bootstrap 23.57 to 38.78). DFRSC restores each endpoint with its neighboring frames before matching. Against that temporal pipeline, the difference was +0.96 points at 5° (−7.32 to +8.31), −0.56 at 10° (−6.49 to +4.34), and −1.06 at 20° (−4.20 to +1.61). Five of eight recordings favored the two-image fit at 5°. On the 1,000 common pairs with both frontends timed on the 4090 D and solving on Edge CPU, the median sum of measured stages was 788 ms for the two-image fit and 947 ms for DFRSC + 7-AC. The intervals leave the performance ordering between the two pipelines unresolved. [Comparison table, paired intervals and figure](rolling_pose_main/) · [DFRSC pair-level evidence](rsvi_dfrsc_confirm/)

### Can image-space validation select the pose model?

On the 24 Bonn dynamic recordings the frozen spatial holdout selected between a central and a row-aware fit. At gap 10 it moved AUC@5° from .0929 to .0968 (gain .0038, 95% recording interval −.0004 to .0085). At gap 20 it moved .1498 to .1539 (gain .0041, −.0021 to .0111). Choosing per pair with access to the true pose would give .1321 and .2063. Spatial validation added a median 80 ms per pair at either gap. On TUM development at gap 10 it reduced .486 to .466, and on the first OpenLORIS traversal it improved the adjacent-frame score while reducing the gap-15 score. The small, uncertain strict-threshold benefit on dynamic Bonn leaves the simpler per-pair fit as the primary comparison. [Dynamic Bonn contrasts and oracle](bonn_gate_dynamic/) · [Bonn static diagnostics](bonn_gate_static/) · [TUM development](rsvi_gate_native_dev/) · [OpenLORIS development](openloris_gate_dev/)

AffineLoMa-B supplied a third matcher on these same 1,600 pairs. Its 7-AC affine LM scored .2676/.4536/.6514 at 5/10/20°, compared with .2876/.5147/.7032 for the physical fit. The @5° gain was +.0200 [−.0666, .0946], with six of eight recording-level wins. Central-only fitting and permuted rows scored .2767 and .2756 at 5°. The median pipeline costs were 406 ms for 7-AC affine LM and 534 ms for physical fitting with Edge-04 matching and solving. The large gain observed with the two dense frontends did not reproduce with raw sparse match coordinates. [Sparse pair predictions and controls](rsvi_affineloma_confirm/) · [Three-matcher comparison](rolling_pose_main/)

### Released Patch2Pix on the sparse proposals

On TUM-RSVI recordings 6–10 (1,000 pairs), raw AffineLoMa coordinates with the physical fit scored .2633 at 5°. Unfiltered Patch2Pix endpoint updates gave .2769, fixed-source affine transport gave .2771, and confidence-filtered endpoint updates gave .4378. The filtered gain over raw sparse was +.1745 [.1115, .2244], positive in all five recordings. Direct RoMa v2 with physical fitting reached .5477. The release moved both endpoints by a median of about 2.6 native pixels. With the confidence threshold at .5, the median accepted count was 367 and 20 pairs used the registered fallback. Refinement cost 38 ms on a 5090 after sparse matching on the 4090 D. This comparison identifies a strong published competitor for the trained student and motivates separating rejection from coordinate changes. [Held-out poses and costs](rsvi_patch2pix_confirm/) · [Development and teacher/LK controls](rsvi_patch2pix_dev/)

The transfer to HPatches used 420 pairs from 84 held-out scenes, native imagery and the same deterministic nested 500 sparse proposals for every refiner. Corner AUC@1 px was 43.78% for raw points, 38.14% for unfiltered Patch2Pix, 36.43% for its confidence-filtered updates, and 31.02% for gated LK. Keeping every AffineLoMa match gave 46.09%, and native RoMa v2 gave 48.65%. The unfiltered Patch2Pix change was −5.64 percentage points [−8.32, −3.15] by scene bootstrap. LK decreased median point transfer error from 0.80 to 0.71 px while reducing corner accuracy. On the 5090, Patch2Pix added 31 ms to the 148 ms AffineLoMa frontend. The native dense reference ran on the 4090 D. [All held-out homographies, scene strata and costs](rsvi_hp_controls_test/) · [Development checks](rsvi_hp_controls_dev/)

On the OpenLORIS office1-1 development traversal, the calibrated planar solver's AUC@5° at gaps 1/5/15/30 was .226/.401/.425/.431. Adding a fitted yaw displacement at each readout gave .111/.470/.517/.526. The unconstrained 5,000-point normalized-weight fit gave .076/.438/.592/.629. Planar readout helped the intermediate and longer gaps relative to the planar start but increased error on the nearly stationary adjacent pairs. The six traversal confirmation uses the predeclared settings. [Planar hypotheses, repeated central-fit and shuffled-row controls](openloris_planar_dev/)

### Frozen pose model on the reference synthetic generator

The released C++ benchmark produced all four official methods on all 31 settings, with 50 trials per setting. The refits started from the exact returned 7-AC pose on the same noisy, shuffled correspondences. AUC@5° for 7-AC versus the angular fit was .570/.384 with zero readout, .304/.374 at the default readout scale .5, and .090/.173 at scale 1. Paired scene-bootstrap intervals for the corresponding changes were [−.282, −.090], [.006, .132], and [.009, .160]. At scale 4 even the angular fit reached only .056. Both rotational and translational readout increase together in this sweep. At zero outliers and default motion, the corresponding values were .299/.790. The full sweep includes noise, correspondence count, failure rates and velocity errors. The five sweeps repeat their default cell with the same scene seeds. [Published synthetic sweeps and paired predictions](rsvi_synthetic_release/)

### Independent homography transfer of the trained sparse model

Using TUM pose-validation checkpoints 5/15/5 for seeds 47/89/131, the three-model ensemble scored 42.28% corner AUC@1 px on the 420 held-out HPatches pairs. The same 500 raw proposals scored 43.78% (change −1.49 points, 95% scene interval −3.12 to +0.09), all AffineLoMa correspondences scored 46.09%, and native RoMa v2 scored 48.65%. On the fixed 500 with displacement alone, the median of pair-median point errors dropped from .802 to .634 px while corner AUC fell to 42.09%. Adding the learned gate reduced median point error to .496 px on the retained points but gave no downstream gain. The ensemble gained 4.14 points [1.71, 6.69] over joint Patch2Pix on the same proposals and cost a median extra 22 ms on the 5090 including patch extraction/transfer. Independent point accuracy and global registration accuracy diverged on this benchmark. [Held-out homographies](rsvi_hp_student_test/) · [Development scenes](rsvi_hp_student_dev/)

### Independent OpenLORIS office traversals

Office1-2 through office1-7 contributed 64 fixed pairs per traversal at each gap, 1,536 pairs total. Each traversal has equal weight. Primary poses use the nominal OptiTrack timestamp. The six traversals share a building, rig and wheeled platform. The first traversal supplied development evidence.

| AUC@5° | 1 frame | 5 frames | 15 frames | 30 frames |
|---|---:|---:|---:|---:|
| Central fit, 5,000 RoMa v2 matches | .061 | .279 | .401 | .449 |
| Generic angular fit, same matches | .047 | .249 | .379 | .419 |
| Upright planar fit, nested 500 | .086 | .290 | .330 | .338 |
| Upright planar with two readout yaws, same 500 | .077 | .318 | .420 | .396 |

At five frames the generic fit lost 2.92 points against its central parent (95% paired traversal bootstrap −5.15 to −0.23). The calibrated planar readout model gained 2.86 points over its planar parent at that gap (+0.25 to +5.66) and 3.94 points over the dense central fit (+0.2 to +7.5). At 15 frames it gained 9.00 points over its planar parent (+4.52 to +15.79) and 9.13 over the same solver with shuffled row times (+4.57 to +16.0). Against the dense central fit the 15-frame gain was 1.96 points (−2.5 to +7.4). At 30 frames the dense central fit scored highest of the four. Spatial cross-validation on the nested 500 changed the central fit by −0.67, −1.91, +0.63 and +2.18 points across the four gaps. Those results retain the nominal motion reference and each pair failure. [Cross-dataset table and figure](rolling_pose_external/) · [Generic fits and sensitivity to reference time](openloris_office_confirm/) · [Planar fits and shuffled rows](openloris_planar_confirm/) · [Spatial cross-validation](openloris_gate_confirm/)

### Sparse localization headroom on eight held-out recordings

Across 1,600 TUM-RSVI cam1 pairs, keeping the sparse source points and pose start fixed while replacing only their targets with the RoMa v2 warp raised AUC@5° from .2876 to .6056. The change was +31.8 percentage points (95% paired recording interval +26.5 to +35.8), with eight of eight recording wins. Reversing the same gated displacement reduced AUC to .132. With the physical fit, teacher rejection alone reached .487 and teacher rejection plus relocalization reached .686. Random subsets of the same size gave .306 and .606 respectively. On the matched central fit, replacing all sparse targets changed .277 to .283. The extra dense forward pass supplies the target coordinates and confidence for the teacher conditions. [Fixed-coordinate comparisons](rsvi_target_swap_confirm/) · [Selection, random subset and LK controls](rsvi_target_subset_confirm/)

On a single RTX 4090 D workstation, 100 preselected TUM test pairs were decoded, matched and solved afresh for every pipeline in randomized within-pair order. Median/p90 end-to-end times were 399/435 ms for AffineLoMa + affine LM, 483/548 ms for its angular fit, 449/516 ms with LK, 496/569 ms with confident Patch2Pix, 458/522 ms with student seed 47, 462/530 ms with the three-model student and 672/769 ms with precise RoMa v2. All 600 sparse predictions reproduced their archived input coordinates exactly. All 100 dense replays produced 500 matches, with different sampled coordinates from the archived 5090 predictions. Computing the metric anew on these 100 pairs gave .607 for the student ensemble, .497 for Patch2Pix and .593 for the dense baseline. The primary accuracy comparison uses 1,000 pairs. [Device, exact replay checks, times and scores](rsvi_deployed_latency/)

### Student accuracy and cost on unseen TUM recordings

Training used 299,110 proposals from recordings 1–3. Recording-level pose AUC on 4–5 selected epoch 5, 15 and 5 for seeds 47, 89 and 131. The table uses all 1,000 cam1 pairs from recordings 6–10, equal weighting of recordings and strides. End-to-end timing used the separately selected 100-pair replay on the RTX 4090 D.

| Pipeline | AUC@5° | AUC@10° | AUC@20° | Median / p90 ms |
|---|---:|---:|---:|---:|
| AffineLoMa-B + 7-AC affine LM | .258 | .435 | .631 | 399 / 435 |
| AffineLoMa-B + angular fit | .263 | .488 | .681 | 483 / 548 |
| Sparse + gated LK updates | .318 | .529 | .697 | 449 / 516 |
| Sparse + confident Patch2Pix | .438 | .636 | .772 | 496 / 569 |
| Sparse + student (seed 47) | .582 | .749 | .849 | 458 / 522 |
| Sparse + student (three seeds) | .584 | .748 | .846 | 462 / 530 |
| RoMa v2 precise + angular fit | .548 | .735 | .849 | 672 / 769 |
| Dense teacher rejection and relocalization at sparse sources | .653 | .807 | .888 | — |

The ensemble gained 14.66 AUC@5° points over Patch2Pix (95% paired recording bootstrap +12.10 to +17.22, 5/5 wins) and 32.11 over sparse coordinates (+24.87 to +38.64, 5/5). Versus precise RoMa v2 the difference was +3.67 points (−0.33 to +7.66, 3/5), and −0.32 points at 20° (−2.14 to +1.50). Individual seed scores at 5° ranged from .554 to .592. Learned correction alone gave .383 and filtering alone .481. Using both gave .584 with a median of 405 accepted points and 17 registered fallbacks. HPatches corner AUC remains a negative transfer result. [Main comparison and paired intervals](rsvi_student_main/) · [Test coordinates and pose predictions](rsvi_student_holdout/) · [Training curves and checkpoints](rsvi_student_training/) · [Independent HPatches evaluation](rsvi_hp_student_test/)

### External ScanNet-1500 pose replication

On 100 scenes, 1,500 pairs and five RANSAC trials per pair, frozen RoMa v2 scored 33.64/56.29/73.71% pose AUC at 5/10/20°. The release README reports 34.0/56.5/73.9%. With the same 5,000-match starts, a central fit on a nested 500 scored 35.27/57.64/74.95%. Adding independent angular terms with the vertical image coordinate reduced it to 13.40/33.76/57.50%. At 5° the paired difference against the central fit was −21.87 points (95% scene bootstrap −24.30 to −19.53). Jointly shuffling the putative readout times gave 35.25%. Three failed native trials enter each identical-start mean with the public failure sentinel. This reconstruction-based benchmark supplies no per-frame calibrated readout. [Full dense trials and contrasts](scannet1500_dense/) · [Release settings and reference numbers](https://github.com/Parskatt/romav2/tree/95c9968145c8906b7b59383258e9f73b02853d89)
