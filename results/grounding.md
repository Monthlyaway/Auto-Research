# GroundingME

GroundingME evaluates two outcomes on a single referring expression and image. When the target exists, success requires a sufficiently accurate box. When it is absent, success requires returning an empty prediction. We use the pinned public data, Qwen3-VL-8B-Instruct weights and released evaluation script. [Benchmark](https://github.com/lirang04/GroundingME) · [Paper](https://arxiv.org/abs/2512.17495)

## Reference protocol

The manifest groups identical image bytes, then merges near-duplicates transitively when their 63-bit perceptual hashes differ in at most five bits and log aspect ratios differ by less than 0.03. Hashing the group ID assigns all expressions in a group together. The 1,005 examples form 879 groups, with 244 development examples and 761 held out. Perceptual matching can miss related images. All intervention choices use the development split. The complete released set also receives reference predictions for comparison with the benchmark.

Use Python 3.11 with the package versions in `scripts/grounding/requirements.txt` and CUDA 12.8 torch wheels on the 5090. Set HTTP_PROXY and HTTPS_PROXY as required by the host for fetching. The evaluator fetch is pinned by Git revision and SHA-256 and the model shards by revision and LFS digest.

```bash
p=artifacts/ground-env/bin/python
"$p" scripts/grounding/fetch.py
"$p" scripts/grounding/prepare.py
"$p" scripts/grounding/reference.py --ids 5 510 491
"$p" scripts/grounding/reference.py
```

The reference run uses the released prompt, JPEG round trip, greedy decoding, model-default image processing and a 20,480 generated-token limit. Transformers runs locally in BF16 with SDPA. The released code calls an OpenAI-compatible serving endpoint. We retain responses, coordinate interpretation, EOS, visual and output token counts, wall time and peak GPU allocation per example. Restart uses completed JSON files in `outputs/groundingme/qwen3-vl-8b-reference-v1`. The official metric accepts the better of absolute coordinates and normalized coordinates per example, using ground truth to select. We also record normalized-only IoU and explicit nulls because the upstream fallback returns a zero box for parse failures. Accuracy thresholds are 0.5, 0.75 and 0.9.

## Text-only control on the development split

A word-unigram/bigram TF–IDF logistic regression can rank rejection examples using only the expression. The external model uses all 163,792 official FineCops-Ref training expressions (31,795 image IDs). The in-domain diagnostic produces out-of-fold scores on the 244 GroundingME development examples using stratified five-fold cross-validation grouped by image. It never learns from the example being scored or its image group. Hyperparameters are fixed. The 59 rejection examples have median description length 55 words, versus 46 for Discriminative, 54 for Spatial and 15 for Limited.

| Evaluation, positive class = absent | External text classifier AUROC | Development out-of-fold text classifier AUROC |
|---|---:|---:|
| GroundingME development, all 244 | 0.677 | 0.941 |
| GroundingME development, 59 Rejection and 43 Discriminative | 0.562 | 0.778 |
| FineCops-Ref validation, positives and negative text (18,455) | 0.804 | — |
| FineCops-Ref test, positives and negative text (19,419) | 0.664 | — |
| FineCops-Ref test, positives and edited negative images (18,112) | 0.579 | — |

The last comparison pools positives and negatives with different expression frequencies. A paired control must compare the same expression across original and edited images. The development-only AUROCs quantify a language shortcut and provide no estimate of end-to-end grounding gain.

The GroundingME authors explicitly limit their human rejection study to Discriminative and Rejection to mitigate style cues. Their negative-mixture SFT raises Qwen3-VL-8B rejection from 0% to 27.9% while reducing positive grounding accuracy. FineCops-Ref supplies both edited descriptions and edited images and provides a baseline based on probabilities of generated coordinate tokens. RC-GRPO trains explicit refusal behavior with a penalty for false rejection. Our planned comparison keeps the grounder's original box and examines what independent visual evidence is available for changing the accept/reject decision. [GroundingME](https://arxiv.org/abs/2512.17495) · [FineCops-Ref and evaluation code](https://github.com/liujunzhuo/FineCops-Ref) · [RC-GRPO](https://arxiv.org/abs/2608.04698)

Reproduce the controls with `scripts/grounding/fetch_finecops.sh` and `python scripts/grounding/language_control.py` (scikit-learn 1.7.2). The latter only requires the three annotation JSON files. Per-example scores and folds are in `groundingme_text_dev.csv`. The 5090 reference service is `autoresearch-groundingme-qwen3vl8b-v1` and writes to `outputs/grounding_reference.log`. Three development smoke cases (IDs 5, 491, 510) generated 86, 31 and 31 tokens respectively and all reached EOS. The 7680×7680 input had 16,384 visual tokens and 21,655.5 MiB peak tensor allocation.

## Verification experiment

Measure rejection headroom with an oracle that changes only ground-truth absent cases to explicit null and otherwise preserves the reference box. Compare four readouts from the same frozen Qwen weights on development images. First score confidence in the emitted numeric coordinate tokens at native resolution. The FineCops-Ref code averages probabilities in the coordinate span. Our implementation restricts the average to tokens containing digits. Next compare a global existence question, the same question with uniform gray input, and a question about the predicted box drawn in red. A final control reverses question polarity and asks whether any detail contradicts the boxed candidate. Record yes/no log odds, probability mass, visual-token counts and wall time. Binary questions use a 1,024-visual-token ceiling. We will select operating points using development ACC@0.5 and keep those points fixed on the held-out groups. A second benchmark has 8,507 image edits whose paired original and edited examples use exactly the same expression. The paired ranking diagnostic can detect reliance on the image after controlling for text.

## Completed 8B reference

| GroundingME split | N | ACC@0.5 | ACC@0.75 | ACC@0.9 | Positive ACC@0.5 | Rejection correct |
|---|---:|---:|---:|---:|---:|---:|
| Complete release | 1,005 | 31.44 | 27.36 | 20.70 | 39.30 | 0 / 201 |
| Development | 244 | 25.41 | 22.13 | 15.98 | 33.51 | 0 / 59 |
| Held out by image group | 761 | 33.38 | 29.04 | 22.21 | 41.03 | 0 / 142 |

The local complete-set ACC@0.5 is within 0.45 points of the authors' 31.0. Discriminative, Spatial, Limited and Rejection scored 61.27, 26.33, 37.33 and 0.00 versus the published 61.3, 26.3, 36.0 and 0.0. Under normalized coordinates alone the complete ACC@0.5 also equals 31.44. A perfect absence decision preserving all positive predictions could add 20.00 points on the complete set, or 18.66 on the held-out set.

The model emitted 10 explicit nulls, all on Limited examples with an existing target. The official JSON path read 991 responses, with 14 requiring numeric fallback. No fallback produced a zero box. The 5090 median latency was 1.243 s, p95 was 7.140 s, peak tensor allocation was 21,655.5 MiB and cumulative timed inference was 0.723 GPU-hours. One Spatial response reached 20,480 generated tokens without EOS and took 437.49 s. All 1,005 records, including that response, enter the accuracy calculation. Predictions, run configuration and complete summaries are checked in alongside this report. [Published Table 3](https://arxiv.org/abs/2512.17495)

Threshold selection uses one scalar per method, choosing the cutoff with the highest development ACC@0.5 and breaking ties by fewest rejections. Predictions already parsed as null are preserved. The primary visual method is selected among global existence, marked-region existence, marked-region contradiction, their equal-weight polarity average, global existence minus blank-image evidence, and numeric coordinate confidence. Blank-image and both text classifiers are controls. For an absent score, higher values trigger a null. Report change in ACC, absent boxes recovered and correct positive boxes lost, both overall and in the Discriminative/Rejection subset. Resample image groups for paired intervals.

### Frozen thresholds on 761 held-out expressions

The primary verifier asks two opposite-polarity questions about the generated box. At the operating point selected on 244 development examples, the two questions recover 27 of the 142 absent targets and suppress 30 previously correct positive boxes. Development ACC@0.5 rose 3.69 points. Held-out ACC@0.5 fell 0.39 points, with a group-bootstrap 95% interval of [−2.45, +1.57]. The two additional queries take a median 388 ms (p95 658 ms) on the RTX 5090 among the 753 valid marked regions. Timings include preprocessing and both forward passes.

| Frozen rule | ACC@0.5 (%) | Change, points [95% interval] | Absent recovered / correct positive lost | Discriminative + Rejection ACC (%) |
|---|---:|---:|---:|---:|
| Original Qwen3-VL-8B | 33.38 | — | 0 / 0 | 33.33 |
| Global existence question | 27.20 | −6.18 [−9.82, −2.70] | 65 / 112 | 37.62 |
| Uniform gray image | 24.18 | −9.20 [−14.47, −4.04] | 141 / 211 | 47.52 |
| Box questions, selected on development | 32.98 | −0.39 [−2.45, +1.57] | 27 / 30 | 37.29 |
| External FineCops text classifier | 33.11 | −0.26 [−4.31, +3.89] | 113 / 115 | 51.49 |
| Text classifier trained on development | 37.84 | +4.47 [0.00, +8.89] | 137 / 103 | 48.51 |

The selected box questions score 4.86 points below the development-trained text control on paired held-out examples [−8.87, −0.88]. The text control changes the rejection decisions of a grounder that has already processed the image. Its gain shows sensitivity to expression style. The especially large gains for text on the 303 Discriminative/Rejection examples make that restricted metric sensitive to false rejection rates and the relative frequencies of the two categories. We retain the full ACC@0.5 as primary and keep a separate identical-expression, changed-image test of visual sensitivity.

The two-input FineCops diagnostic fixes the public 8,507 positive/edited pairs that have identical description text (2,958 original images). For each pair, evaluate the unchanged global question on both images, count paired rankings with half weight for a tie, and apply the frozen GroundingME global threshold to both. Report positive accuracy, negative accuracy and fraction correct on both images. Percentile intervals resample the original image with all of its edits. Preserve each official image at its available dimensions and record both sizes. The ranking score of any deterministic text-only rule is exactly 0.5 under this design. Editing artifacts can also affect scores.

Rebuild the held-out decisions with `operating_points.py --split test --text outputs/groundingme/language-all-v1/all.csv --output results/groundingme_verify_test`. Full raw verifier responses and timing are in `groundingme_verification.jsonl`; the per-rule acceptance decisions are in `groundingme_verify_test_decisions.csv`. The test service was `autoresearch-ground-verification-test-v1`, log `outputs/ground-verification-test.log`.

![Development and held-out change for the frozen rejection rules](groundingme_rejection_transfer.png)

### Matched text and edited images on FineCops-Ref

On all 8,507 identical-expression pairs from 2,958 source images, Qwen3-VL-8B gave the annotated original the higher Yes-minus-No score on 87.79% [86.98%, 88.55%], counting ties as one half. At the threshold selected on GroundingME it accepted 60.28% of originals, rejected 84.98% of edits and got both decisions right on 46.91% [45.40%, 48.38%]. The median cost was 118.4 ms per pair on the RTX 5090. The CI resamples original images with all their associated questions and edits. Every edited image had the same dimensions as its corresponding original.

| Edit | Pairs | Original ranks higher (%) | Both decisions correct (%) |
|---|---:|---:|---:|
| Horizontal flip | 1,555 | 85.40 | 43.09 |
| Object order | 307 | 85.02 | 45.60 |
| Object identity | 4,171 | 88.54 | 46.92 |
| Attribute | 1,844 | 87.66 | 49.57 |
| Attribute swap | 630 | 90.40 | 49.21 |

Changing the image while keeping the expression fixed produces a substantial score change. Binary rejection at a threshold calibrated on another benchmark is a harder task. The image-ranking result alone cannot distinguish relevant object evidence from the traces of image editing. In particular the rendering process, JPEG recompression and reflections can be detected from pixels. [Per-pair scores and timings](finecops_global_5090.csv) · [Source-clustered intervals](finecops_global_5090_summary.csv) · [Plot by edit type](finecops_paired_5090.png) · [Model and prompt configuration](finecops_paired_config.json)

### Frozen evaluation on independently photographed spatial configurations

What'sUp Controlled A and B provide four photographs per object configuration, each with a different correct spatial relation. There are 412 images in A with on/under and left/right relations and 408 in B with front/behind and left/right relations. Use all 820 and the original four captions. Independent image/question scoring with the FineCops global verifier and joint multiple-choice scoring with the same Qwen checkpoint each provide a baseline. Test a horizontal reflection of each image with the corresponding left/right words swapped in every caption. Keep vertical and depth relations intact. Average the original and reflected margins (or letter logits) with equal weight. Compare against each corresponding original-view score, giving primary importance to the one-pass multiple-choice comparator. Deterministically shuffle the four caption positions separately per image, using the same order for both views. This removes file-order leakage from releases that store the correct option first.

Before running these predictions we fix accuracy on individual images, both opposing relations within each object pair, and all four configurations. Ties use the first maximum in the randomly permuted prompt order. Estimate paired uncertainty by resampling the object configurations. Report A and B separately, runtime per view, and all starting scores. The authors already propose balanced image sets, pair and set metrics and caption marginalization. Reflection and score ensembling are standard test-time augmentation. The task-specific question is whether the symmetry corrects actual relation errors over a strong single-image prompt on these photographs. [What'sUp evaluation and marginalization](https://github.com/amitakamath/whatsup_vlms) · [FineCops-Ref and its specialist/MLLM follow-up](https://github.com/liujunzhuo/FineCops-Ref)

The FineCops flip audit compared decoded pixels for all 1,555 released edits. Each edit was closer to the horizontal reflection than to the original by mean absolute RGB difference. Across these edits, 1,385 expressions contained a standalone “left” or “right”. Qwen ranked the original higher on 88.09% of this group and made both threshold decisions correctly on 47.00%. For the remaining 170 expressions those rates were 63.53% and 11.18%. This lexical split is descriptive. It cannot establish whether a paraphrase preserves the labeled relation or whether the model used a relation cue. Recompression changes the pixels between each edit and the mathematically reflected original (mean absolute difference about 4.48 on the 0–255 scale). The independently photographed What'sUp comparison addresses a different source of evidence. [Full pixel and wording audit](finecops_flip_pixels.csv)

### Predicting the source of a FineCops image

To test whether edit provenance alone can identify an original/edited pair, train a logistic classifier that receives no expression, box, or object label. Split by a SHA-256 hash of original image ID with salt `finecops-source-v1/`, even hash in training and odd in held-out. Score the original as positive. Use two feature sets separately. The JPEG header comparator has the luminance quantizer mean, DC quantizer and chroma subsampling. The pixel-only comparator measures the mean absolute adjacent difference inside 8-pixel blocks and its log ratio at block boundaries for each axis of Y, Cb and Cr. This captures visible compression and broad frequency statistics after decoding. Train standardized logistic regression with C=1 for each on exactly the image-source labels. Report held-out pair rankings and both decisions at training logit zero, alongside Qwen's stored scores on identical pairs and its previously frozen GroundingME threshold. Source classification uses real/edit labels from other images in this released benchmark. Success would measure the availability of a provenance shortcut. Qwen's actual dependence on that shortcut requires a pixel intervention.

### Controlled reflection and JPEG recoding

Use all 1,555 FineCops horizontal flips with identical expression text. Starting from each decoded original, cross orientation (original or exact horizontal reflection) and JPEG recoding (none or one pass using that edit's own quantization tables and chroma subsampling). Every image is decoded to RGB before the verifier. Also retain the released edited file and quantify its pixel MAE relative to the recoded mirror. Repeat the frozen global Yes/No prompt for all new images. Use the stored original and released margins; repeat the original in a two-pair smoke check. The primary contrast ranks original against mirror using pristine images, and independently compares the two recoded views with identical codec settings. Additional contrasts measure how recoding alone changes the yes margin at fixed orientation, including effects for explicitly stated left/right words. Use paired bootstrap by source image. The 5090 service is `autoresearch-finecops-codec-flip-v1`.

The input-format audit found that all 307 object-order edits are PNG data stored with a `.jpg` suffix. All other edits and all paired originals are JPEG. The first feature extractor stopped on a PNG before training. The complete-run header control represents its unavailable JPEG fields with −1 and retains every pair. The pixel control decodes every format identically.

The source-only classifier trained on 4,356 pairs from 1,508 original images. On the other 4,151 pairs from 1,450 original images, twelve decoded-pixel statistics ranked the original higher **97.71% [97.06, 98.29]** of the time. Qwen with the expression reached **88.11% [87.01, 89.22]** on the same images. The paired difference was **9.60 percentage points [8.37, 10.85]**. The three JPEG metadata features reached 95.69%. Correctly classifying both images at the fixed operating points gave 87.57% for pixels, 92.58% for headers and 47.12% for Qwen. Header and pixel classifiers were trained on in-benchmark provenance labels. Qwen's threshold came from GroundingME. Only the rank metric avoids this threshold difference.

The type breakdown identifies an important exception. On the 149 held-out order edits the pixel statistic ranked the original higher 77.18% of the time and Qwen achieved 86.24%. The linear header classifier ranked it higher just 0.67% of the time using the stated missing-value encoding. For each remaining edit type the pixel classifier exceeded 97%. As a result, even the identical-expression/changed-image rank metric admits a high-scoring image-source shortcut. These classifier results measure shortcut availability. The controlled codec/flip experiment tests how much Qwen's own margins actually depend on recoding. [Features and training inputs](finecops_source/features.csv.gz) · [Learned coefficients](finecops_source/models.json) · [Image-clustered results](finecops_source/summary.csv) · [Comparisons on identical pairs](finecops_source/vs_qwen.csv) · [Plot by edit type](finecops_source/source_control.png)

### Independent two-image, two-caption control on BiVLC

BiVLC already trained image and text detectors specifically to measure provenance shortcuts. Its Table 5 gives 100% synthetic-image detection and up to 26.42% correct groups for the detection-based systems, while Table 3 gives 76.47% group accuracy for VQAScore-XXL. JPEG quality biases and the effects of repeated compression are also established in generated-image detection. A novelty claim about detecting synthetic images from compression would be unsupported. Our FineCops result measures a shortcut on a one-sided identical-expression rejection test. BiVLC gives the generated image a corresponding positive caption of its own, allowing a separate test of retrieval in both directions. [BiVLC and prior detector comparisons](https://arxiv.org/abs/2406.09952) · [Fake or JPEG?](https://arxiv.org/abs/2403.17608)

Use all 2,933 official test instances at revision `618ad54047c6bc3807226ce15de6b5ca027c4255`. Score both images with each caption independently using the same Qwen3-VL-8B Yes-minus-No readout, a caption-verification question, and 1,024 maximum visual tokens. Scores are comparable within the same instance. Report strict two-caption I2T, two-image T2I and four-way group retrieval, with a tie counted as failure. Separately freeze the image-source classifiers trained on FineCops and the text-only TF–IDF classifier trained on FineCops training expressions. Its negative absence logit is a proxy for an original caption. Combine them by the predicted probability that image and caption have the same binary source. This uses no joint visual-semantic feature. Report source ranking and full group accuracy separately. Include intervals clustered by original image hash and preserve all four logits. Use `fetch_bivlc.sh` then `bivlc.py --mode source` or `--mode qwen`. The CPU and 5090 services are `autoresearch-bivlc-source-v1` and `autoresearch-bivlc-qwen-v1`.

The frozen FineCops source models processed all 2,933 BiVLC instances from 1,161 distinct original-image hashes. The JPEG header model ranked the original image higher in every instance. The decoded-pixel model reached **97.72% [96.78, 98.49]** source ranking and the text score reached 62.38% [60.48, 64.22]. Combining independent image and text source probabilities produced only **15.79%** correct four-way groups with headers and **14.12%** with decoded pixels. With headers, I2T was 60.86% and T2I was 15.96%. Thus the FineCops provenance ranking transfers between two releases, but largely fails as a complete bidirectional matching system. BiVLC's own trained detectors already documented this distinction. Our new measurements use external FineCops training and three header or twelve decoded pixel features. [Scores by perturbation type](bivlc/summary.csv) · [All individual source logits and pairwise scores](bivlc/source_scores.jsonl.gz) · [Frozen model hashes](bivlc/source_config.json)


### What'sUp completion on all 820 photographs

| Controlled split and scoring rule | Image accuracy, original → averaged views | Both opposing relations | All four photographs | Median 5090 ms/image, original → averaged |
|---|---:|---:|---:|---:|
| A, four-way letter | 99.51 → 99.51% | 99.51 → 99.51% | 99.03 → 99.03% | 226 → 443 |
| B, four-way letter | 94.36 → 98.04% | 90.69 → 96.08% | 81.37 → 92.16% | 231 → 453 |
| A, four independent Yes/No margins | 99.03 → 99.03% | 99.03 → 99.03% | 98.06 → 98.06% | 887 → 1,766 |
| B, four independent Yes/No margins | 99.26 → 99.51% | 98.53 → 99.02% | 97.06 → 98.04% | 892 → 1,785 |

Reflection averaging gained 15 net correct four-way choices on B. All 204 left/right answers were correct from the original image. Front/behind improved from 181/204 to 196/204. The primary paired image gain was 3.68 percentage points [1.47, 5.88] and the four-image-set gain was 10.78 points [2.94, 18.63], resampling the 102 object configurations. The independent verification comparator already scored 405/408 on a single view. The remaining headroom over this comparator is three photographs. The reflected prompt changes option wording as well as image orientation. [Complete scores and paired intervals](whatsup/summary.csv) · [Counts by relation axis](whatsup/by_axis.csv) · [All option logits, hashes and timings](whatsup/scores.jsonl.gz) · [Reflection effects](whatsup/reflection.png)

Three of the 1,555 JPEG flips and their original images are single-channel grayscale. The recoding check stopped at the first of these after 277 color pairs. The corrected encoder uses the released edit's color mode alongside its quantization tables and sampling, then converts the output to RGB for Qwen. A CPU audit recoded both views for every pair, verified all 1,555 headers and confirmed that both recoded RGB images were pixel-identical to the previous encoder for every one of the 1,552 color pairs. The resumed run retained the completed logits and both code hashes. [Resumed edit IDs](finecops_codec/resume_audit.json)

### Qwen reference on BiVLC

Four independent caption-verification scores per instance gave Qwen3-VL-8B 79.61% strict group accuracy [77.95, 81.25] across 2,933 instances and 1,161 original images. Both caption choices were correct on 87.18% of instances, and both image choices on 85.07%. Strict group accuracy was 53.89% on 475 additions, 66.30% on 359 swaps and 87.71% on 2,099 replacements. The median of the four query times summed per group was 558 ms on the 5090. In the public addition examples, adding an object or attribute can preserve the other caption's literal truth on the generated image. The benchmark asks for relative matching in both directions. An independent truth-verification prompt has no access to the competing caption and these results quantify the resulting performance gap on this release. [Source-clustered intervals](bivlc/summary.csv) · [All Qwen scores and timings](bivlc/qwen_scores.jsonl.gz) · [Prompt and model revision](bivlc/qwen_config.json) · [Official paired-task definition](https://huggingface.co/datasets/imirandam/BiVLC)

### Matched JPEG control on all FineCops reflections

For all 1,555 flips, an exact reflection followed by the released edit's JPEG settings reproduced its decoded pixels **and** its Qwen logit margin exactly. The original outranked the released edit on 85.40% of pairs with half credit for ties. Comparing uncompressed copies of both decoded orientations gave 81.54%, a drop of 3.86 points [2.55, 5.24]. Applying the same JPEG pass to both orientations gave 80.10%, a drop of 5.31 points [3.83, 6.81]. With an explicit directional word, the matched-codec rank was 83.21% on 1,385 pairs. Without one it was 54.71% [47.32, 62.35] on 170. Intervals resample the original image ID. Median extra verifier time was 122 ms per transformed image on the 5090. Unequal recoding explains a measured portion of the released rank advantage. The directional-word subset retains a substantial effect when recoding is matched. [All paired contrasts](finecops_codec/summary.csv) · [Per-image logits, timing and reconstruction error](finecops_codec/pairs.csv.gz) · [Effect by expression](finecops_codec/reflection_codec.png)
