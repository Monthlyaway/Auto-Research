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
