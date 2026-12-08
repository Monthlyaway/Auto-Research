"""Inspect whether Qwen can verify an existing candidate or reject a description.

Every score depends only on the image, the expression and the frozen prediction.
"""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
import transformers
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from fetch import MODEL_REV
from prepare import MANIFEST, example
from reference import RUN, WEIGHTS, prepare_image, reference_code

OUT = Path("outputs/groundingme/verification-v1")
GLOBAL = "Does at least one object in this image match every stated detail in the following description? Answer Yes or No.\n"
REGION = "The red outline marks a candidate object. Does this candidate match every stated detail in the description? Answer Yes or No.\n"
MISMATCH = "The red outline marks a candidate object. Does any stated detail of the following description contradict what is visible about this candidate? Answer Yes or No.\n"


def encode(processor, img, prompt):
    msg = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    return processor.apply_chat_template(
        msg,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")


def answer_ids(tokenizer):
    ids = []
    for word in ("Yes", "No"):
        variants = [
            tokenizer.encode(s, add_special_tokens=False)
            for s in (
                word,
                word.upper(),
                word.lower(),
                " " + word,
                " " + word.lower(),
                " " + word.upper(),
            )
        ]
        ids.append(sorted({v[0] for v in variants if len(v) == 1}))
    return ids


def verify(model, processor, img, prompt, ids):
    torch.cuda.synchronize()
    start = perf_counter()
    inp = encode(processor, img, prompt)
    logits = model(**inp, logits_to_keep=1, use_cache=False).logits[0, -1].float()
    yes, no = [torch.logsumexp(logits[v], dim=0) for v in ids]
    margin = float(yes - no)
    mass = float(torch.logaddexp(yes, no) - torch.logsumexp(logits, dim=0))
    torch.cuda.synchronize()
    return dict(
        yes_minus_no=margin,
        log_answer_mass=mass,
        visual_tokens=int(inp.image_grid_thw.prod() // 4),
        ms=(perf_counter() - start) * 1000,
    )


def marked(img, raw):
    xy = np.array(raw, dtype=float)
    if xy.shape != (4,) or not np.isfinite(xy).all():
        return None
    xy = np.clip(xy / (1 if np.all(xy <= 1) else 999), 0, 1) * np.array(
        [img.width - 1, img.height - 1] * 2
    )
    if min(xy[2:] - xy[:2]) <= 0:
        return None
    result = img.copy()
    ImageDraw.Draw(result).rectangle(
        tuple(xy), outline=(230, 35, 30), width=max(2, round(min(img.size) / 450))
    )
    return result


def coordinate_confidence(model, processor, img, prompt, response):
    # Score the generated coordinate values under their original autoregressive context.
    match = re.search(r'"bbox_2d"\s*:\s*\[([^\]]+)\]', response)
    if not match:
        return None
    tok = processor.tokenizer(
        response, add_special_tokens=False, return_offsets_mapping=True
    )
    positions = [
        j
        for j, (lo, hi) in enumerate(tok.offset_mapping)
        if lo >= match.start(1)
        and hi <= match.end(1)
        and any(c.isdigit() for c in response[lo:hi])
    ]
    if not positions:
        return None
    start = perf_counter()
    inp = encode(processor, img, prompt)
    prefix = inp.input_ids.shape[1]
    response_ids = torch.tensor(tok.input_ids, device="cuda", dtype=inp.input_ids.dtype)
    last = positions[-1] + 1
    inp["input_ids"] = torch.cat((inp.input_ids, response_ids[None, :last]), dim=1)
    inp["attention_mask"] = torch.ones_like(inp.input_ids)
    if "mm_token_type_ids" in inp:
        inp["mm_token_type_ids"] = torch.cat(
            (inp.mm_token_type_ids, torch.zeros_like(response_ids[None, :last])), dim=1
        )
    chosen = torch.tensor(positions, device="cuda", dtype=torch.long)
    logits = (
        model(**inp, logits_to_keep=chosen + prefix - 1, use_cache=False)
        .logits[0]
        .float()
    )
    lp = logits.log_softmax(dim=-1)
    lp = lp.gather(1, response_ids[chosen, None]).squeeze(1)
    return dict(
        mean_probability=float(lp.exp().mean()),
        mean_log_probability=float(lp.mean()),
        greedy_agreement=float(
            (logits.argmax(-1) == response_ids[chosen]).float().mean()
        ),
        tokens=len(positions),
        ms=(perf_counter() - start) * 1000,
    )


def run(args):
    rows = list(csv.DictReader(MANIFEST.open()))
    rows = [
        r
        for r in rows
        if r["split"] == args.split and (not args.ids or int(r["id"]) in args.ids)
    ]
    if args.ids and len(rows) != len(set(args.ids)):
        raise ValueError("IDs must be in the specified split")
    OUT.mkdir(parents=True, exist_ok=True)
    config = dict(
        model=MODEL_REV,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        verifier_max_visual_tokens=1024,
        reference_sha=sha256((RUN / "config.json").read_bytes()).hexdigest(),
        source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    spec = OUT / "config.json"
    if spec.exists() and json.loads(spec.read_text()) != config:
        raise ValueError("Verifier configuration mismatch")
    spec.write_text(json.dumps(config, indent=2) + "\n")
    rows = [r for r in rows if not (OUT / f"{r['id']}.json").exists()]
    if not rows:
        return
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    native = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    processor.image_processor.size = dict(
        processor.image_processor.size, longest_edge=1024 * 32 * 32
    )
    ids = answer_ids(processor.tokenizer)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        WEIGHTS,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    upstream = reference_code()
    for n, r in enumerate(rows):
        base = json.loads((RUN / f"{r['id']}.json").read_text())
        sample = example(r)
        img = prepare_image(sample["image"]["bytes"])
        expr = sample["description"]
        focus = marked(img, base["raw_bbox"])
        global_score = verify(model, processor, img, GLOBAL + expr, ids)
        queries = [("global", global_score)]
        if focus is not None:
            queries.extend(
                (name, verify(model, processor, focus, template + expr, ids))
                for name, template in [("region", REGION), ("mismatch", MISMATCH)]
            )
        # A uniform image retains the prompt, size and visual-token budget.
        blank = Image.new("RGB", img.size, (127, 127, 127))
        queries.append(("blank", verify(model, processor, blank, GLOBAL + expr, ids)))
        coords = coordinate_confidence(
            model,
            native,
            img,
            upstream.PROMPT_TEMPLATE.format(description=expr),
            base["response"],
        )
        result = dict(
            id=int(r["id"]), split=r["split"], coordinate=coords, **dict(queries)
        )
        path = OUT / f"{r['id']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
        tmp.replace(path)
        if n < 3 or (n + 1) % 20 == 0:
            print(
                f"{n + 1}/{len(rows)} id={r['id']} global={global_score['yes_minus_no']:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--ids", type=int, nargs="+")
    with torch.inference_mode():
        run(p.parse_args())
