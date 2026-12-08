"""Compare caption scores under a joint image/caption reflection on What'sUp."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from reference import MODEL_REV, WEIGHTS
from verify import GLOBAL, answer_ids, encode, verify


def mirror_caption(caption):
    return re.sub(
        r"\b(left|right)\b", lambda m: {"left": "right", "right": "left"}[m[0]], caption
    )


def records(folder, split):
    cols = (
        ["image", "caption_options", "gold_index"]
        if split == "A"
        else ["image_options", "caption_options", "TARGET"]
    )
    table = pq.ParquetFile(folder / (split + ".parquet"))
    if table.metadata.num_rows != {"A": 412, "B": 408}[split]:
        raise ValueError(split)
    for batch in table.iter_batches(batch_size=4, columns=cols):
        for row in batch.to_pylist():
            im = row[cols[0]]
            caps = row["caption_options"]
            if len(set(caps)) != 4 or {mirror_caption(c) for c in caps} != set(caps):
                raise ValueError(caps)
            gold = int(row[cols[2]])
            if not 0 <= gold < 4:
                raise ValueError(gold)
            yield im, caps, gold


def choices(model, processor, image, options, letter_ids):
    prompt = (
        "Which caption is true of the image? Reply with the letter only.\n"
        + "\n".join(f"{letter}. {caption}" for letter, caption in zip("ABCD", options))
    )
    torch.cuda.synchronize()
    start = perf_counter()
    inputs = encode(processor, image, prompt)
    logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1].float()
    scores = (
        torch.stack([torch.logsumexp(logits[ids], 0) for ids in letter_ids])
        .cpu()
        .tolist()
    )
    return scores, (perf_counter() - start) * 1000


def run(args):
    if not args.audit:
        processor = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
        processor.image_processor.size = dict(
            processor.image_processor.size, longest_edge=1024 * 32 * 32
        )
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            WEIGHTS,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()
        yn = answer_ids(processor.tokenizer)
        letters = []
        for letter in "ABCD":
            ids = [
                processor.tokenizer.encode(s, add_special_tokens=False)
                for s in (letter, " " + letter)
            ]
            letters.append(sorted({t[0] for t in ids if len(t) == 1}))
        if any(not ids for ids in letters):
            raise ValueError(letters)
        args.output.mkdir(exist_ok=True, parents=True)
        cfg = dict(
            model=MODEL_REV,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
            letters=letters,
            yes_no=yn,
            token_cap=1024,
            smoke=args.smoke,
            seed=2309,
        )
        path = args.output / "config.json"
        if path.exists() and json.loads(path.read_text()) != cfg:
            raise ValueError(path)
        path.write_text(json.dumps(cfg, indent=2) + "\n")
    for split in ["A", "B"]:
        groups = {}
        for idx, (encoded, captions, gold) in enumerate(records(args.data, split)):
            key = tuple(sorted(captions))
            group = groups.setdefault(key, set())
            if captions[gold] in group:
                raise ValueError(("Repeated ground truth in group", split, key))
            group.add(captions[gold])
            if args.audit or (args.smoke and idx > 0):
                continue
            dest = args.output / f"{split}-{idx:04d}.json"
            if dest.exists():
                continue
            with Image.open(io.BytesIO(encoded["bytes"])) as source:
                im = source.convert("RGB")
            order = np.random.default_rng([2309, ord(split), idx]).permutation(4)
            options = [captions[k] for k in order]
            row = dict(
                split=split,
                idx=idx,
                image_sha=sha256(encoded["bytes"]).hexdigest(),
                captions=options,
                target=options.index(captions[gold]),
            )
            for tag, view, opts in [
                ("original", im, options),
                (
                    "reflected",
                    ImageOps.mirror(im),
                    [mirror_caption(c) for c in options],
                ),
            ]:
                independent = [
                    verify(model, processor, view, GLOBAL + c, yn) for c in opts
                ]
                multiple, ms = choices(model, processor, view, opts, letters)
                row[tag] = dict(
                    independent=[d["yes_minus_no"] for d in independent],
                    independent_ms=sum(d["ms"] for d in independent),
                    multiple=multiple,
                    multiple_ms=ms,
                )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(dest)
            if idx % 50 == 0:
                print(split, idx, flush=True)
        if any(len(g) != 4 for g in groups.values()):
            raise ValueError(("Incomplete grouping", split))
        print(split, len(groups), "object configurations", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/whatsup"))
    p.add_argument("--output", type=Path, default=Path("outputs/whatsup-v1"))
    p.add_argument("--audit", action="store_true")
    p.add_argument("--smoke", action="store_true")
    with torch.inference_mode():
        run(p.parse_args())
