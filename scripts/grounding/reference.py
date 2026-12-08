"""Run the released GroundingME prompt on the pinned Qwen3-VL-8B-Instruct.

Per-example JSON files are committed atomically so that a run can resume.
The inference function receives only the image and referring expression.
"""

import argparse
import csv
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch
import transformers
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from prepare import example, MANIFEST
from fetch import MODEL_REV, DATA_REV, EVALUATOR, EVAL_SHA

WEIGHTS = Path("checkpoints/qwen3-vl-8b")
RUN = Path("outputs/groundingme/qwen3-vl-8b-reference-v1")


def reference_code():
    if sha256(EVALUATOR.read_bytes()).hexdigest() != EVAL_SHA:
        raise ValueError("Unexpected GroundingME evaluator revision")
    spec = importlib.util.spec_from_file_location("groundingme_upstream", EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_image(raw):
    # The HTTP reference sends a PIL default-quality JPEG, even for PNG input.
    with Image.open(io.BytesIO(raw)) as source:
        buffer = io.BytesIO()
        source.convert("RGB").save(buffer, format="JPEG")
    with Image.open(io.BytesIO(buffer.getvalue())) as img:
        return img.convert("RGB")


def predict(model, processor, img, prompt):
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    torch.cuda.synchronize()
    start = perf_counter()
    inputs = processor.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")
    torch.cuda.reset_peak_memory_stats()
    tokens = model.generate(
        **inputs, do_sample=False, max_new_tokens=20480, use_cache=True
    )
    answer = tokens[0, inputs.input_ids.shape[1] :]
    response = processor.decode(
        answer, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    torch.cuda.synchronize()
    return dict(
        response=response,
        prompt_tokens=inputs.input_ids.shape[1],
        visual_tokens=int(inputs.image_grid_thw.prod().item() // 4),
        output_tokens=len(answer),
        eos=int(answer[-1]) in model.generation_config.eos_token_id,
        inference_ms=round((perf_counter() - start) * 1000, 3),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
    )


def score(upstream, pred, sample):
    bbox = upstream.parse_bbox(pred["response"])
    gt = [0, 0, 0, 0] if sample["subtask_l1"] == "Rejection" else sample["bbox"]
    norm = upstream.normalize_bbox(bbox, sample["width"], sample["height"])
    ious = [upstream.compute_iou(gt, xy) for xy in (bbox, norm)]
    # Official scoring chooses the coordinate convention by per-example GT IoU.
    return dict(
        raw_bbox=bbox,
        official_iou=max(ious),
        normalized_iou=ious[1],
        explicit_null='"bbox_2d":null' in "".join(pred["response"].split()),
    )


def run(args):
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    if args.ids:
        wanted = set(args.ids)
        rows = [r for r in rows if int(r["id"]) in wanted]
        if len(rows) != len(wanted):
            raise ValueError("Unknown sample ID")
    upstream = reference_code()
    config = dict(
        model_revision=MODEL_REV,
        data_revision=DATA_REV,
        evaluator_sha256=EVAL_SHA,
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(0),
        dtype="bfloat16",
        attention="sdpa",
        jpeg="PIL-default",
        max_new_tokens=20480,
        manifest_sha256=sha256(MANIFEST.read_bytes()).hexdigest(),
    )
    RUN.mkdir(parents=True, exist_ok=True)
    metadata = RUN / "config.json"
    if metadata.exists() and json.loads(metadata.read_text()) != config:
        raise ValueError("Conflicting run metadata")
    metadata.write_text(json.dumps(config, indent=2) + "\n")
    rows = [r for r in rows if not (RUN / f"{r['id']}.json").exists()]
    if not rows:
        print("All requested predictions are saved", flush=True)
        return
    torch.set_num_threads(4)
    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        WEIGHTS,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    for n, r in enumerate(rows):
        sample = example(r)
        image = prepare_image(sample["image"]["bytes"])
        prompt = upstream.PROMPT_TEMPLATE.format(description=sample["description"])
        pred = predict(model, processor, image, prompt)
        scores = score(upstream, pred, sample)
        result = dict(
            id=int(r["id"]), split=r["split"], category=r["category"], **pred, **scores
        )
        dest = RUN / f"{r['id']}.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
        tmp.replace(dest)
        if n < 3 or (n + 1) % 20 == 0:
            print(
                f"{n + 1}/{len(rows)} id={r['id']} visual={pred['visual_tokens']} "
                f"generated={pred['output_tokens']} ms={pred['inference_ms']:.0f}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ids", type=int, nargs="+", help="Short smoke test on the given IDs."
    )
    with torch.inference_mode():
        run(parser.parse_args())
