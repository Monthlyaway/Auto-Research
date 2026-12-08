"""Test visual existence evidence with unchanged descriptions and edited FineCops images."""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import numpy as np
from PIL import Image

DATA = Path("data/finecops")


def load_pairs():
    records = json.loads((DATA / "test_expression_all.json").read_text())
    pairs = []
    for r in records.values():
        if r.get("negative_cate") != "image":
            continue
        pos = records[str(r["positive_id"])]
        if r["expression"] != pos["expression"]:
            continue
        pairs.append((pos, r))
    if len(pairs) != 8507 or len({r["id"] for _, r in pairs}) != len(pairs):
        raise ValueError("Expected 8,507 identical-expression edited pairs")
    return sorted(pairs, key=lambda pair: int(pair[1]["id"]))


def extract_edits(pairs):
    needed = {r["image_id"] + ".jpg" for _, r in pairs}
    folder = DATA / "edits"
    folder.mkdir(exist_ok=True)
    remain = {n for n in needed if not (folder / n).is_file()}
    if remain:
        with tarfile.open(DATA / "neg_images.tgz", "r|gz") as archive:
            for member in archive:
                name = Path(member.name).name
                if member.isfile() and name in remain:
                    tmp = (folder / name).with_suffix(".tmp")
                    tmp.write_bytes(archive.extractfile(member).read())
                    tmp.replace(folder / name)
                    remain.remove(name)
        if remain:
            raise ValueError(f"Missing {len(remain)} edited images")
    return folder


def bindings(args):
    pairs = load_pairs()
    folder = extract_edits(pairs)
    with ZipFile(DATA / "gqa_images.zip") as z:
        ids = {
            Path(n).stem: n
            for n in z.namelist()
            if n.startswith("images/") and n.endswith(".jpg")
        }
        if any(p["image_id"] not in ids for p, _ in pairs):
            raise ValueError("Some original images unavailable")
        if args.audit:
            from collections import Counter

            print(
                len(pairs),
                "pairs",
                len({p["image_id"] for p, _ in pairs}),
                "originals",
                Counter(r["negative_type"] for _, r in pairs),
            )
            return
        from verify import GLOBAL, verify, answer_ids
        from reference import WEIGHTS, MODEL_REV
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        spec = dict(
            model=MODEL_REV,
            max_visual_tokens=1024,
            prompt=GLOBAL,
            dtype="bfloat16",
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            verifier_sha=sha256(
                Path(__file__).with_name("verify.py").read_bytes()
            ).hexdigest(),
        )
        config = out / "config.json"
        if config.exists() and json.loads(config.read_text()) != spec:
            raise ValueError("Incompatible verifier run")
        config.write_text(json.dumps(spec, indent=2) + "\n")
        processor = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
        processor.image_processor.size = dict(
            processor.image_processor.size, longest_edge=1024 * 32 * 32
        )
        token_ids = answer_ids(processor.tokenizer)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            WEIGHTS,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()
        with torch.inference_mode():
            for n, (p, r) in enumerate(pairs[: args.limit]):
                path = out / (str(r["id"]) + ".json")
                if path.exists():
                    continue
                with Image.open(io.BytesIO(z.read(ids[p["image_id"]]))) as im:
                    original = im.convert("RGB")
                with Image.open(folder / (r["image_id"] + ".jpg")) as im:
                    edited = im.convert("RGB")
                query = GLOBAL + p["expression"]
                a = verify(model, processor, original, query, token_ids)
                b = verify(model, processor, edited, query, token_ids)
                row = dict(
                    edit_id=r["id"],
                    positive_id=p["id"],
                    source_image=p["image_id"],
                    edit_type=r["negative_type"],
                    original_size=original.size,
                    edited_size=edited.size,
                    original=a,
                    edited=b,
                )
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
                tmp.replace(path)
                if n < 2 or (n + 1) % 100 == 0:
                    print(
                        n + 1, r["id"], a["yes_minus_no"], b["yes_minus_no"], flush=True
                    )


def report(args):
    pairs = load_pairs()
    threshold = json.loads(Path(args.thresholds).read_text())["thresholds"]["global"]
    rows = []
    for p, r in pairs:
        d = json.loads((Path(args.output) / (str(r["id"]) + ".json")).read_text())
        if (d["source_image"], d["edit_id"], d["positive_id"]) != (
            p["image_id"],
            r["id"],
            p["id"],
        ):
            raise ValueError(r["id"])
        a, b = [d[k]["yes_minus_no"] for k in ("original", "edited")]
        present_a = True if threshold is None else -a < threshold
        absent_b = False if threshold is None else -b >= threshold
        rows.append(
            dict(
                edit_id=r["id"],
                source_image=p["image_id"],
                edit_type=r["negative_type"],
                original_yes=a,
                edited_yes=b,
                rank=float(a > b) + 0.5 * (a == b),
                positive_correct=int(present_a),
                negative_correct=int(absent_b),
                pair_correct=int(present_a and absent_b),
                same_size=int(d["original_size"] == d["edited_size"]),
                original_ms=d["original"]["ms"],
                edited_ms=d["edited"]["ms"],
            )
        )
    with Path(args.report).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    summaries = []
    for name in ["all", *sorted({r["edit_type"] for r in rows})]:
        x = [r for r in rows if name == "all" or r["edit_type"] == name]
        rng = np.random.default_rng(20261209)
        _, group = np.unique([r["source_image"] for r in x], return_inverse=True)
        count = np.bincount(group)
        metrics = ["rank", "pair_correct", "positive_correct", "negative_correct"]
        sums = np.stack(
            [np.bincount(group, weights=[r[c] for r in x]) for c in metrics], axis=1
        )
        draws = []
        for _ in range(50):
            idx = rng.integers(len(count), size=(100, len(count)))
            draws.append(sums[idx].sum(1) / count[idx].sum(1)[:, None])
        limits = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
        for j, metric in enumerate(metrics):
            summaries.append(
                dict(
                    edit_type=name,
                    metric=metric,
                    n=len(x),
                    sources=len(count),
                    mean=sums[:, j].sum() / len(x),
                    lo=limits[0, j],
                    hi=limits[1, j],
                )
            )
        print(name, len(x), len(count), sums.sum(0) / len(x))
    dst = Path(args.report)
    with dst.with_name(dst.stem + "_summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=summaries[0])
        w.writeheader()
        w.writerows(summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--audit", action="store_true")
    p.add_argument("--output", default="outputs/finecops-global-v1")
    p.add_argument("--limit", type=int)
    p.add_argument("--report")
    p.add_argument("--thresholds", default="results/groundingme_thresholds.json")
    args = p.parse_args()
    if args.report:
        report(args)
    else:
        bindings(args)
