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
