"""Test image-source shortcuts on identical-expression original/edited FineCops pairs."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from paired_images import DATA, load_pairs


def features(stream):
    with Image.open(stream) as im:
        if im.format == "JPEG":
            quant = np.array(im.quantization[0])
            encoded = dict(
                q_mean=float(quant.mean()),
                q_dc=quant[0],
                sampling=JpegImagePlugin.get_sampling(im),
            )
        elif im.format == "PNG":
            encoded = dict(q_mean=-1, q_dc=-1, sampling=-1)
        else:
            raise ValueError(im.format)
        color = np.asarray(im.convert("YCbCr"), dtype=np.float32)
    pixel = {}
    for i, channel in enumerate(["y", "cb", "cr"]):
        v = color[:, :, i]
        for axis in (0, 1):
            dif = np.abs(np.diff(v, axis=axis))
            profile = dif.mean(axis=1 - axis)
            p = np.arange(len(profile))
            block = profile[p % 8 == 7].mean()
            inner = profile[p % 8 != 7].mean()
            pixel[f"{channel}_{axis}_edge"] = float(inner)
            pixel[f"{channel}_{axis}_block"] = float(
                np.log((block + 0.1) / (inner + 0.1))
            )
    return encoded | pixel


def generate(path):
    rows = []
    originals = {}
    with ZipFile(DATA / "gqa_images.zip") as z:
        for pos, edit in load_pairs():
            src = pos["image_id"]
            if src not in originals:
                originals[src] = features(io.BytesIO(z.read("images/" + src + ".jpg")))
            edited = features(DATA / "edits" / (edit["image_id"] + ".jpg"))
            for source, vec in [(1, originals[src]), (0, edited)]:
                rows.append(
                    dict(
                        edit_id=edit["id"],
                        source_image=src,
                        edit_type=edit["negative_type"],
                        original=source,
                        **vec,
                    )
                )
    pd.DataFrame(rows).to_csv(
        path, index=False, compression={"method": "gzip", "mtime": 0}
    )


def run(args):
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / "features.csv.gz"
    if not path.exists():
        generate(path)
    d = pd.read_csv(path, dtype={"source_image": str})
    qa = pd.read_csv("results/finecops_global_5090.csv", dtype={"source_image": str})
    if (
        len(d) != 17014
        or d.source_image.nunique() != 2958
        or d.duplicated(["edit_id", "original"]).any()
    ):
        raise ValueError("Missing paired images")
    d["split"] = [
        "train"
        if int(sha256(("finecops-source-v1/" + s).encode()).hexdigest(), 16) % 2 == 0
        else "test"
        for s in d.source_image
    ]
    tr = d[d.split == "train"]
    ev = d[d.split == "test"].copy()
    if set(tr.source_image) & set(ev.source_image):
        raise ValueError("Original image leakage")
    files = {}
    for tag, columns in [
        ("jpeg", ["q_mean", "q_dc", "sampling"]),
        ("rgb", [k for k in d if k.startswith(("y_", "cb_", "cr_"))]),
    ]:
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=1, random_state=23, max_iter=300)
        )
        model.fit(tr[columns], tr.original)
        ev[tag] = model.decision_function(ev[columns])
        scale, lr = model.steps[0][1], model.steps[1][1]
        files[tag] = dict(
            columns=columns,
            mean=scale.mean_.tolist(),
            scale=scale.scale_.tolist(),
            coef=lr.coef_[0].tolist(),
            intercept=float(lr.intercept_[0]),
        )
    (args.output / "models.json").write_text(json.dumps(files, indent=2) + "\n")
    rows = []
    for tag in ["jpeg", "rgb", "qwen"]:
        if tag == "qwen":
            scored = qa[qa.edit_id.isin(ev.edit_id)].copy()
            scored = scored.rename(columns={"pair_correct": "both"})
        else:
            scored = ev.pivot(
                index=["edit_id", "source_image", "edit_type"],
                columns="original",
                values=tag,
            ).reset_index()
            scored["rank"] = (scored[1] > scored[0]).astype(float) + 0.5 * (
                scored[1] == scored[0]
            )
            scored["both"] = (scored[1] >= 0) & (scored[0] < 0)
        if len(scored) * 2 != len(ev):
            raise ValueError(tag)
        for typ in ["all", *sorted(scored.edit_type.unique())]:
            g = scored if typ == "all" else scored[scored.edit_type == typ]
            s = g.groupby("source_image").agg(
                rank=("rank", "sum"), both=("both", "sum"), n=("rank", "size")
            )
            rng = np.random.default_rng(2309)
            idx = rng.integers(len(s), size=(5000, len(s)))
            for metric in ["rank", "both"]:
                vals = s[metric].to_numpy()
                sim = vals[idx].sum(1) / s.n.to_numpy()[idx].sum(1)
                lo, hi = np.percentile(sim, [2.5, 97.5])
                rows.append(
                    dict(
                        model=tag,
                        type=typ,
                        metric=metric,
                        pairs=len(g),
                        images=len(s),
                        mean=vals.sum() / len(g),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(args.output / "summary.csv", index=False)
    ev.to_csv(
        args.output / "heldout.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(pd.DataFrame(rows).query('type=="all"').round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
