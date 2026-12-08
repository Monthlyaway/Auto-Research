# Background alignment in real video

The CA-Unsupervised benchmark measures registration error at six annotated correspondences per image pair at 640 × 360. Its five categories cover regular scenes (RE), low texture (LT), low light (LL), small foreground (SF) and large foreground (LF). We selected two videos per category by hash, then 30 pairs per video by hash, for a 300-pair development sample. The remaining 23 videos form the independent confirmation set. The original task estimates motion from two frames. Frame extraction follows the released video decoder and JPEG encoding procedure. All decisions below use only the ten development videos.

Start with a capable task-trained model. Hong et al. learn a coplanarity mask with an adversarial loss and predict eight background motion coefficients. Their fine-tuned HomoGAN checkpoint reports 0.39 px on their benchmark. We ran the authors' weights and forward computation on our sample. The checkpoint stores the training QR basis in a buffer as well as regenerating an output basis at runtime. The regenerated basis differs from the saved basis by at most 0.0391 per element with the installed Torch. For the first development run we used the saved basis consistently. Our forward-only inference path agrees with the full released forward after that basis choice to within 0.000001 px on the checked pair. Runtime excludes decoding, and separate costs for refinement use the same device and data throughout. The original output basis is a necessary control. [Reference implementation and reported results](https://github.com/megvii-research/HomoGAN)

| Development intervention | Baseline error, px | Method error, px ↓ | Difference | Interpretation |
|---|---:|---:|---:|---|
| Pick the best of nine geometric fits using labels | LightGlue + PoseLib 0.769 | 0.342 | −0.427 | Motion fits from different spatial regions can cover different annotated surfaces |
| Exclude closest 20% of sparse matches by monocular disparity | 0.769 | 0.695 | −0.074 | Aggressive exclusion of 65% increases error to 1.083 |
| Extend projection with a disparity term, evaluate at 25th percentile | 0.769 | 1.007 | +0.238 | Fitting a single background depth is unreliable |
| Fit RAFT-Large flow with PoseLib, 0.5 px threshold, regular grid | — | 1.498 | — | Flow on a uniform grid is a weak fit for the annotated surface |
| Fit the same RAFT flow at Shi–Tomasi corners | 1.498 | 0.428 | −1.070 | Where flow is sampled substantially changes accuracy |
| HomoGAN, released fine-tuned weights with saved basis | — | 0.339 | — | Strong task-trained anchor |
| Robust RAFT corner residuals anchored to HomoGAN | 0.339 | 0.321 | −0.018 | Gains are smaller against the task-trained model |
| Horizontal flip ensemble | 0.339 | 0.325 | −0.015 | Same-model two-pass control |
| Average the forward and inverted backward prediction | 0.339 | 0.334 | −0.005 | Small development effect |
| Predict residual after warping the target, then compose | 0.339 | 0.311 | −0.029 | Improves four categories and worsens large foreground |

The exploratory sparse, depth and standalone RAFT rows follow the BasesHomo six-point convention, including ambiguous-direction scoring on legacy integer pairs. HomoGAN and its updates follow HomoGAN's directed six-point convention on every pair. Both protocols aggregate by averaging error within category and giving each category equal weight. The difference concerns 531 of 25,200 points in the full Coordinate-v2 archive. Use identical directed scoring for comparisons to the task-trained model. The on-disk tables retain every pair.

Feng et al. already use a depth prior to find a dominant plane, enhance features on it and estimate homography from multiscale correlations. The rank mask and continuous disparity fit above are diagnostic controls. The public repository presently supplies a README. [HDDP paper](https://doi.org/10.1109/ICASSP48485.2024.10446158) · [Repository](https://github.com/Fengxixiaom/HDDP)

### Reproduction

Use the pinned registration environment, run fetch.sh for the sparse matchers and fetch_ca.sh for the videos, annotations and weights. Set OPENBLAS_NUM_THREADS=1 and run the following commands from the repository root.

```bash
r=scripts/registration
python "$r/ca_explore.py" --split dev --per-video 30 --output results/ca_dev_oracle.csv
python "$r/ca_depth.py" --split dev --per-video 30 --output results/ca_depth_dev.csv
python "$r/ca_flow.py" --split dev --per-video 30 --output results/ca_flow_dev.csv
python "$r/ca_homogan.py" --split dev --per-video 30 --output results/ca_homogan_dev.csv
python "$r/ca_update.py" --split dev --per-video 30 --output results/ca_update_dev.csv
python "$r/ca_probe.py" --split dev --per-video 30 --output results/ca_probe_dev.csv
python "$r/ca_report.py" results/ca_probe_dev.csv
```

## Frozen 23-video confirmation

We now freeze a residual pass and a coplanarity-weighted geometric correction. First warp the second image by the initial eight-coefficient field. Run the same frozen HomoGAN on the aligned pair, then compose and project the residual back into the original eight-dimensional motion basis. Track up to 2,000 Shi–Tomasi corners between the original two images with 17 × 17 Lucas–Kanade windows, initialized from the first estimate. Retain tracks with a return error under 0.35 px and mean patch difference below 22. Update the coefficients by robust IRLS with a 0.75 px scale and a uniform-field prior weight of 0.05. Weight tracks by the square of their within-pair coplanarity-mask rank plus 0.1. All constants and the selection of this combination use the development videos.

| HomoGAN development control | Macro error, px ↓ | Difference from saved-basis anchor |
|---|---:|---:|
| Stock output QR basis | 0.340 | +0.000 |
| Saved QR basis | 0.339 | — |
| Local tracks | 0.300 | −0.040 |
| Local tracks with predicted coplanarity weights | 0.296 | −0.043 |
| One residual pass | 0.311 | −0.029 |
| Residual pass and local tracks | 0.296 | −0.043 |
| Residual pass and coplanarity-weighted tracks | 0.290 | −0.049 |

The confirmation set uses every available annotated pair from the other 23 videos. The primary comparison is the final row against stock HomoGAN with paired differences by video, stratified by the five benchmark categories. Report the controls as specified above and retain the directed six-point metric, category macro mean and additional end-to-end cost. No method uses test annotations to choose a motion estimate. HomoGAN's public checkpoint selection is external to our scene split. The benchmark's revised annotations used descriptor-based pre-matching, which matters when interpreting gains from local image alignment.

```bash
r=scripts/registration
python "$r/ca_tracks.py" --split dev --per-video 30 --output results/ca_tracks_dev.csv
python "$r/ca_combined.py" --split dev --per-video 30 --output results/ca_combined_dev.csv
python "$r/ca_homogan.py" --split test --output results/ca_homogan_heldout.csv
python "$r/ca_combined.py" --split test --output results/ca_combined_heldout.csv
python "$r/ca_report.py" results/ca_combined_heldout.csv --baseline native
```

### Held-out measurements

The frozen pipeline reduced the category-macro error from 0.39590 to 0.35812 px (9.54%). The paired video-bootstrap 95% interval for the reduction was [0.026, 0.053] px. It improved the mean error of 20 of 23 videos. Weighted tracks alone reached 0.35890 px. The residual pass contributed 0.00077 px beyond that control. In low light it reduced error further (0.615 to 0.589 px), whereas in the large-foreground category it increased error (0.340 to 0.345 px).

| Method | Macro six-point error, px ↓ | Reduction from stock, px | Median component time on RTX 5090, ms |
|---|---:|---:|---:|
| Stock HomoGAN, runtime QR basis | 0.39590 | — | 8.52 forward-only for the shared base computation |
| Saved-basis HomoGAN | 0.39577 | 0.00013 | Same forward pass |
| Local tracks | 0.36178 | 0.03412 | +8.61 |
| Coplanarity-weighted tracks | 0.35890 | 0.03700 | +29.96 |
| Residual pass | 0.37532 | 0.02058 | +11.98 |
| Residual and weighted tracks | 0.35812 | 0.03778 | +41.70 |
| Label-assisted choice among seven outputs | 0.328 | 0.068 | Diagnostic only |

The component experiment cached the base predictions and generated the mask with a separate full forward. The single-call implementation reuses features. The timing below includes processing decoded BGR images, both network calls, tracking and robust fitting. Disk decoding and model initialization are excluded. Each of the 23 video processes includes a cold first inference.

![Error by scene category and improvement by component](ca_heldout.png)

### Replication and annotation sensitivity

Both machines reran inference from images with code revision `616a8f7cac90d72baeeca3e5bcd4c2e3d54f8cdf`. Each produced 5,172 unique pair/method rows covering the same 2,586 pairs. The primary host reproduced both saved-basis methods' Coordinate-v2 errors exactly. Across hosts the aggregate scores agreed within 0.0002 px (category-macro means in the table below). Individual pair/method v2 errors differed by up to 0.0706 px, with mean absolute difference 0.000315 px.

| Host and device | Saved-basis baseline → method, v2 px | Same predictions, original manual labels, px | End-to-end median / p95, ms | First pair of each video, median ms |
|---|---:|---:|---:|---:|
| 5090gpu-edge-11, RTX 5090, Core Ultra 7 265K | 0.39577 → 0.35812 | 1.76386 → 1.75399 | 42.34 / 48.77 | 195.57 |
| 4090gpu-edge-04, RTX 4090 D, i9-14900K | 0.39589 → 0.35816 | 1.76386 → 1.75401 | 41.33 / 47.19 | 150.48 |

The original manual points have integer coordinates and ambiguous direction. Applying the legacy minimum of forward and reverse errors to each point yields a 0.00987 px reduction on the 5090 (0.56%, bootstrap interval [0.00367, 0.01755], 18/23 videos improve). This comparison changes both point annotations and the scoring convention. The larger 9.54% reduction applies to Coordinate-v2. The two hosts share data and algorithms and test numerical reproducibility on the same videos.

The Edge-04 checkout is `~/ycy/auto-research/ca-frozen-4090d-v1`. The run used Python 3.12, torch 2.7.1+cu126, torchvision 0.22.1+cu126, OpenCV 4.12, and timm 0.6.13. A three-pair smoke test preceded the full persistent service. The 5090 used Python 3.11 and torch 2.7.0+cu128. Individual rows and device timings are in `ca_replication_4090d.csv` and `ca_replication_5090.csv`. Per-video files and `run.json` remain in each host's output directory. Restart at the recorded revision with the same directory to reuse verified shards.

```bash
# Edge-04, from the standalone checkout at revision 616a8f7
mkdir -p logs
systemd-run --user --unit=autoresearch-ca-frozen-4090d-v1 --collect \
  --working-directory="$PWD" --setenv=OPENBLAS_NUM_THREADS=1 \
  -p "StandardOutput=append:$PWD/logs/replicate.log" -p StandardError=inherit \
  "$PWD/.venv/bin/python" scripts/registration/ca_replicate.py \
  --split test --directory outputs/replication-616a8f7
# With the committed evidence on either host
python scripts/registration/ca_report.py results/ca_replication_5090.csv --baseline base --column legacy_px
python scripts/registration/ca_figure.py results/ca_combined_heldout.csv results/ca_heldout.png
```

### How consistent are the two sets of six correspondences?

The release states that Coordinate-v2 uses traditional descriptors for pre-matching. To quantify the dependence on annotations, we fit a transform to five labeled point pairs and predict the sixth, repeat for every point and take the median of the per-image-pair mean errors. These fits use labels and serve as diagnostics of label geometry. They use the directed coordinates as stored in both archives. [Dataset release history](https://github.com/JirongZhang/DeepHomography)

| Leave-one-point-out model on 2,586 frozen pairs | Original manual, px | Coordinate-v2, px |
|---|---:|---:|
| Translation | 1.896 | 0.799 |
| Affine | 2.621 | 0.819 |
| Projective | 5.502 | 0.564 |

The direction of the result repeated the development sample, where the projective errors were 5.357 and 0.551 px. Fitting and scoring all six points in the same projective model yields 0.725 and 0.081 px on the confirmation pairs. Point placement, degeneracy, annotation precision and scene geometry all affect this comparison. It cannot identify which image-only model is closer to physical background motion. The separately scored manual, v2 and independent-image experiments address different parts of that question. Reproduce with `python scripts/registration/ca_label_audit.py --split test --output results/ca_label_audit_heldout.csv` and the development command with `--split dev --per-video 30`.
