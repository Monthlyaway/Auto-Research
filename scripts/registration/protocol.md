# Pairwise planar registration

The first question is whether a learned matcher leaves recoverable geometric error after robust fitting. The primary metric is area under the recall curve for mean four-corner transfer error at 1 pixel. Also report 3 and 5 pixels, and illumination and viewpoint sequences separately. The target task takes exactly two images. Each method sees the same short-side-480 grayscale images. HPatches labels include nominally static cameras and approximate planar alignment. Inspection of these effects and an external benchmark are necessary before claiming generality.

Use the 108-sequence Glue Factory subset. Sort scene names by the hash specified in common.py within each of the illumination and viewpoint groups. Reserve the first 12 of each group for development. Keep the remaining 84 scenes together for a frozen comparison. Each sequence contributes the five pairs anchored on frame 1. Each comparison reuses identical cached matches. Tune PoseLib's reprojection threshold from 0.5, 1, 1.5, 2, 2.5, 3 px on development using the mean of the three AUCs. Count failed estimates as misses. Resample whole scenes for paired uncertainty. Report costs per pair and timing hardware.

Candidate diagnostics will evaluate the label-assisted choice of a baseline or a local texture alignment and test actual pair-only refinements. Use SuperPoint + LightGlue with 1,024 features and XFeat with 4,096 features. Include direct alignment by enhanced correlation coefficient (ECC) and scrutinize any apparent gain against it. Retain the original resolutions in the archive for later independent tests of selective high-resolution inference.

- HPatches, Balntas et al., CVPR 2017. [Project](https://github.com/hpatches/hpatches-dataset)
- LightGlue, Lindenberger et al., ICCV 2023. [Paper](https://arxiv.org/abs/2306.13643)
- XFeat, Potje et al., CVPR 2024. [Paper](https://arxiv.org/abs/2404.19174)
- Evaluation settings and reference results. [Glue Factory](https://github.com/cvg/glue-factory)
- PoseLib robust homography with nonlinear refinement. [Implementation](https://github.com/PoseLib/PoseLib)
- Enhanced correlation coefficient alignment, Evangelidis and Psarakis, TPAMI 2008. [Paper](https://doi.org/10.1109/TPAMI.2008.113)
