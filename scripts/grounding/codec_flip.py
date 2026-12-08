"""Factor horizontal reflection and JPEG recoding for identical FineCops expressions."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps, JpegImagePlugin
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from paired_images import DATA, load_pairs
from reference import MODEL_REV, WEIGHTS
from verify import GLOBAL, answer_ids, verify


def recoded(image, quant, sampling, mode):
    buf = io.BytesIO()
    image.convert(mode).save(buf, format="JPEG", qtables=quant, subsampling=sampling)
    buf.seek(0)
    with Image.open(buf) as f:
        if (
            f.mode != mode
            or f.quantization != quant
            or JpegImagePlugin.get_sampling(f) != sampling
        ):
            raise ValueError("JPEG parameter mismatch")
        return f.convert("RGB")


def run(args):
    pairs = [(p, r) for p, r in load_pairs() if r["negative_type"] == "flip"]
    if len(pairs) != 1555:
        raise ValueError(len(pairs))
    proc = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    proc.image_processor.size = dict(
        proc.image_processor.size, longest_edge=1024 * 32 * 32
    )
    ids = answer_ids(proc.tokenizer)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        WEIGHTS,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    args.output.mkdir(exist_ok=True, parents=True)
    cfg = dict(
        model=MODEL_REV,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        smoke=args.smoke,
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        prompt=GLOBAL,
        answer_ids=ids,
        max_visual_tokens=1024,
        original_scores="finecops-global-v1",
    )
    spec = args.output / "config.json"
    if spec.exists() and json.loads(spec.read_text()) != cfg:
        raise ValueError(spec)
    spec.write_text(json.dumps(cfg, indent=2) + "\n")
    with ZipFile(DATA / "gqa_images.zip") as z:
        for n, (p, r) in enumerate(pairs[:2] if args.smoke else pairs):
            path = args.output / (str(r["id"]) + ".json")
            if path.exists():
                continue
            old = json.loads((args.original / (str(r["id"]) + ".json")).read_text())
            if old["source_image"] != p["image_id"] or old["edit_id"] != r["id"]:
                raise ValueError(r["id"])
            with Image.open(
                io.BytesIO(z.read("images/" + p["image_id"] + ".jpg"))
            ) as f:
                original = f.convert("RGB")
            with Image.open(DATA / "edits" / (r["image_id"] + ".jpg")) as f:
                mode = f.mode
                quant = f.quantization
                sampling = JpegImagePlugin.get_sampling(f)
                edit = f.convert("RGB")
            mirror = ImageOps.mirror(original)
            compressed = recoded(original, quant, sampling, mode)
            compressed_mirror = recoded(mirror, quant, sampling, mode)
            row = dict(
                edit_id=r["id"],
                source_image=p["image_id"],
                original=old["original"],
                released=old["edited"],
                codec_mirror_mae=float(
                    np.abs(
                        np.asarray(compressed_mirror, dtype=np.int16)
                        - np.asarray(edit, dtype=np.int16)
                    ).mean()
                ),
            )
            for label, img in [
                ("mirror", mirror),
                ("compressed", compressed),
                ("compressed_mirror", compressed_mirror),
            ]:
                row[label] = verify(model, proc, img, GLOBAL + p["expression"], ids)
            if args.smoke:
                row["original_repeat"] = verify(
                    model, proc, original, GLOBAL + p["expression"], ids
                )
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(path)
            if (n + 1) % 100 == 0 or n == 0:
                print(n + 1, r["id"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--original", type=Path, default=Path("outputs/finecops-global-v1"))
    p.add_argument("--smoke", action="store_true")
    with torch.inference_mode():
        run(p.parse_args())
