"""Check FineCops flip construction and whether the unchanged text names laterality."""

import argparse
import io
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from paired_images import DATA, load_pairs


def run(args):
    scores = pd.read_csv(args.scores).set_index("edit_id")
    rows = []
    with ZipFile(DATA / "gqa_images.zip") as z:
        for pos, edit in load_pairs():
            if edit["negative_type"] != "flip":
                continue
            with Image.open(
                io.BytesIO(z.read("images/" + pos["image_id"] + ".jpg"))
            ) as f:
                a = np.asarray(f.convert("RGB"), dtype=np.int16)
            with Image.open(DATA / "edits" / (edit["image_id"] + ".jpg")) as f:
                b = np.asarray(f.convert("RGB"), dtype=np.int16)
            if a.shape != b.shape:
                raise ValueError(edit["id"])
            # This lexical diagnostic does not determine whether the relation is logically expressed.
            direct = bool(re.search(r"\b(left|right)\b", pos["expression"], re.I))
            metadata = pos["tuple"][edit["flip_index"]]
            if len(metadata) != 3:
                raise ValueError(metadata)
            rank = scores.loc[edit["id"]]
            rows.append(
                dict(
                    edit_id=edit["id"],
                    source_image=pos["image_id"],
                    direct_word=direct,
                    flipped_relation=metadata[1],
                    original_mae=np.abs(a - b).mean(),
                    mirrored_mae=np.abs(a[:, ::-1] - b).mean(),
                    rank=rank["rank"],
                    both=rank["pair_correct"],
                    original_yes=rank.original_yes,
                    edited_yes=rank.edited_yes,
                )
            )
    d = pd.DataFrame(rows)
    if len(d) != 1555 or d.edit_id.duplicated().any():
        raise ValueError("Incomplete flip audit")
    d.to_csv(args.output, index=False)
    for label, group in d.groupby("direct_word"):
        print(
            label,
            len(group),
            group.source_image.nunique(),
            group[["rank", "both", "original_mae", "mirrored_mae"]]
            .mean()
            .round(4)
            .to_dict(),
        )
    print(
        "Closer to mirror",
        sum(d.mirrored_mae < d.original_mae),
        "max mirror MAE",
        d.mirrored_mae.max(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--scores", type=Path, default=Path("results/finecops_global_5090.csv")
    )
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
