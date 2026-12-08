"""Evaluate four independent image-caption scores and separated provenance controls."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from edit_source_control import features

PROMPT = "Does this caption accurately describe the image? Answer Yes or No.\n"


def records(root):
    files = sorted(root.glob("test-*-of-00002.parquet"))
    if (
        len(files) != 2
        or sum(pq.ParquetFile(f).metadata.num_rows for f in files) != 2933
    ):
        raise ValueError("Incomplete BiVLC release")
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
            yield from batch.to_pylist()


def source_method(args):
    text = joblib.load(args.text)
    image_models = json.loads(args.image.read_text())

    def predict(imgs, captions):
        text_score = -text.decision_function(captions)
        values = [features(io.BytesIO(v)) for v in imgs]
        out = {"text_source": text_score.tolist()}
        for name, model in image_models.items():
            inp = np.array([[v[k] for k in model["columns"]] for v in values])
            img_score = ((inp - model["mean"]) / model["scale"]) @ model[
                "coef"
            ] + model["intercept"]
            out[name + "_source"] = img_score.tolist()

            # Image and caption source classifiers operate independently. The score is
            # the log probability that they predict the same source class.
            def logsig(x):
                return -np.logaddexp(0, -x)

            a = img_score[:, None]
            b = text_score[None, :]
            out[name] = np.logaddexp(
                logsig(a) + logsig(b), logsig(-a) + logsig(-b)
            ).tolist()
        return out

    return predict, dict(
        text_sha=sha256(args.text.read_bytes()).hexdigest(),
        image_sha=sha256(args.image.read_bytes()).hexdigest(),
    )


def verifier_method():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from verify import verify, answer_ids
    from reference import WEIGHTS, MODEL_REV

    proc = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    proc.image_processor.size = dict(
        proc.image_processor.size, longest_edge=1024 * 32 * 32
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        WEIGHTS,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    ids = answer_ids(proc.tokenizer)

    @torch.inference_mode()
    def predict(imgs, captions):
        scores = []
        times = []
        for encoded in imgs:
            with Image.open(io.BytesIO(encoded)) as f:
                im = f.convert("RGB")
            results = [verify(model, proc, im, PROMPT + c, ids) for c in captions]
            scores.append([r["yes_minus_no"] for r in results])
            times.append([r["ms"] for r in results])
        return dict(qwen=scores, ms=times)

    return predict, dict(
        model=MODEL_REV,
        prompt=PROMPT,
        max_visual_tokens=1024,
        ids=ids,
        torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name(),
    )


def run(args):
    predict, config = (
        source_method(args) if args.mode == "source" else verifier_method()
    )
    args.output.mkdir(exist_ok=True, parents=True)
    cfg = dict(
        **config,
        smoke=args.smoke,
        mode=args.mode,
        revision="618ad54047c6bc3807226ce15de6b5ca027c4255",
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    meta = args.output / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError(meta)
    meta.write_text(json.dumps(cfg, indent=2) + "\n")
    for idx, r in enumerate(records(args.data)):
        dst = args.output / f"{idx:04d}.json"
        if not dst.exists():
            imgs = [r[k]["bytes"] for k in ("image", "negative_image")]
            text = [r[k] for k in ("caption", "negative_caption")]
            row = dict(
                idx=idx,
                source_hash=sha256(imgs[0]).hexdigest(),
                generated_hash=sha256(imgs[1]).hexdigest(),
                type=r["type"],
                subtype=r["subtype"],
                **predict(imgs, text),
            )
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(dst)
        if (idx + 1) % 200 == 0:
            print(args.mode, idx + 1, flush=True)
        if args.smoke and idx == 1:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/bivlc"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["qwen", "source"], required=True)
    p.add_argument(
        "--text",
        type=Path,
        default=Path("outputs/groundingme/language-all-v1/finecops_text.joblib"),
    )
    p.add_argument(
        "--image", type=Path, default=Path("results/finecops_source/models.json")
    )
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
