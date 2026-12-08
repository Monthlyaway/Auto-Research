"""Input-only audit for images of the same scene across GHOF partitions."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def thumbnails(args):
    if args.cache.exists():
        with np.load(args.cache) as d:
            return d["train"], d["test"]
    train = np.empty((9568, 2, 36, 48), np.uint8)
    with ZipFile(args.archive) as z:
        for i in range(len(train)):
            for j in range(2):
                raw = z.read(f"GHOF-Trainset/sample_{i}/img{j + 1}.png")
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                train[i, j] = cv2.resize(image, (48, 36), interpolation=cv2.INTER_AREA)
    test = np.stack(
        [
            [
                cv2.resize(
                    cv2.cvtColor(r[k], cv2.COLOR_BGR2GRAY),
                    (48, 36),
                    interpolation=cv2.INTER_AREA,
                )
                for k in ("img1", "img2")
            ]
            for r in np.load(args.benchmark, allow_pickle=True)
        ]
    )
    tmp = args.cache.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, train=train, test=test)
    tmp.replace(args.cache)
    return train, test


def descriptor(x):
    # L2-normalized thumbnails preserve layout across global exposure variation.
    x = x.reshape(len(x), -1).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0)


def audit(train, test, split, path):
    train_ids = np.asarray(split["train"])
    ref = descriptor(train[train_ids].reshape(-1, 36, 48))
    with path.open("w") as f:
        writer = None
        for name, ids, data in [
            ("validation", split["validation"], train),
            ("external", range(len(test)), test),
        ]:
            for j in range(0, len(ids), 64):
                chunk = np.asarray(ids[j : j + 64])
                queries = data[chunk, 0]
                score = descriptor(queries) @ ref.T
                for i, image, scores in zip(chunk, queries, score):
                    nearest = int(scores.argmax())
                    k, endpoint = train_ids[nearest // 2], nearest % 2
                    delta = image.astype(float) - train[k, endpoint]
                    row = dict(
                        split=name,
                        id=i,
                        train_id=k,
                        train_endpoint=endpoint + 1,
                        correlation=float(scores[nearest]),
                        raw_mae=np.abs(delta).mean(),
                        source_std=float(image.std()),
                        train_std=float(train[k, endpoint].std()),
                    )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)


def local_matches(args, train, test, split):
    """Verify thumbnail retrieval with distributed, geometrically consistent local matches."""
    ids = np.asarray(split["train"])
    desc = descriptor(train[ids].reshape(-1, 36, 48))
    scores = descriptor(test[:, 0]) @ desc.T
    bench = np.load(args.benchmark, allow_pickle=True)
    detector = cv2.SIFT_create(nfeatures=1200)
    matcher = cv2.BFMatcher()

    def sift(image):
        keypoints, features = detector.detectAndCompute(image, None)
        return np.float32([k.pt for k in keypoints]).reshape(-1, 2), features

    with ZipFile(args.archive) as z, args.local.open("w") as f:

        @lru_cache(maxsize=128)
        def get_train(i, end):
            raw = z.read(f"GHOF-Trainset/sample_{i}/img{end}.png")
            return sift(
                cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            )

        writer = None
        for i, (score, item) in enumerate(zip(scores, bench)):
            # One best endpoint per training pair, then the eight highest-scoring pairs.
            pair_scores = score.reshape(-1, 2)
            candidates = np.argsort(-pair_scores.max(1), kind="stable")[:8]
            xy0, feat0 = sift(cv2.cvtColor(item["img1"], cv2.COLOR_BGR2GRAY))
            for idx in candidates:
                k = int(ids[idx])
                end = int(pair_scores[idx].argmax()) + 1
                xy1, feat1 = get_train(k, end)
                count, inliers, coverage = 0, 0, 0.0
                if feat0 is not None and feat1 is not None and len(feat1) >= 2:
                    matches = [
                        m
                        for m, n in matcher.knnMatch(feat0, feat1, k=2)
                        if m.distance < 0.75 * n.distance
                    ]
                    matches.sort(key=lambda m: m.distance)
                    unique = {}
                    for m in matches:
                        unique.setdefault(m.trainIdx, m)
                    keep = list(unique.values())
                    count = len(keep)
                    if count >= 8:
                        a = xy0[[m.queryIdx for m in keep]]
                        b = xy1[[m.trainIdx for m in keep]]
                        cv2.setRNGSeed(23)
                        h, mask = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
                        if h is not None:
                            good = mask.ravel().astype(bool)
                            inliers = int(good.sum())
                            if inliers >= 3:
                                area = min(
                                    cv2.contourArea(cv2.convexHull(u[good]))
                                    for u in (a, b)
                                )
                                coverage = area / np.prod(item["img1"].shape[:2])
                row = dict(
                    sample=i,
                    category=item["split"],
                    train_id=k,
                    train_endpoint=end,
                    correlation=pair_scores[idx, end - 1],
                    matches=count,
                    inliers=inliers,
                    coverage=coverage,
                    verified=int(
                        inliers >= 30 and inliers >= 0.45 * count and coverage >= 0.10
                    ),
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            if i % 25 == 0:
                f.flush()
                print("Geometric verification", i, flush=True)


def confirmed_groups(args):
    import matplotlib.pyplot as plt

    with args.local.open() as f:
        matches = list(csv.DictReader(f))
    with args.meta.open() as f:
        meta = {int(r["sample"]): r for r in csv.DictReader(f)}
    if len(matches) != 254 * 8 or len(meta) != 254:
        raise ValueError("Incomplete retrieval or dependency groups")
    pairs = {}
    for r in matches:
        if int(r["verified"]):
            i = int(r["sample"])
            if i not in pairs or int(r["inliers"]) > int(pairs[i]["inliers"]):
                pairs[i] = r
    groups = {meta[i]["component"] for i in pairs}
    with args.groups.open("w") as f:
        w = csv.writer(f)
        w.writerow(
            ["sample", "category", "component", "local_match", "matched_component"]
        )
        for i, r in sorted(meta.items()):
            w.writerow(
                [
                    i,
                    r["category"],
                    r["component"],
                    int(i in pairs),
                    int(r["component"] in groups),
                ]
            )
    if args.plot:
        data = np.load(args.benchmark, allow_pickle=True)
        fig, axes = plt.subplots(
            len(groups),
            2,
            figsize=(6.4, 2.05 * len(groups)),
            layout="constrained",
            squeeze=False,
        )
        with ZipFile(args.archive) as z:
            for ax, g in zip(axes, sorted(groups, key=int)):
                i = max(
                    (i for i in pairs if meta[i]["component"] == g),
                    key=lambda i: int(pairs[i]["inliers"]),
                )
                m = pairs[i]
                k, end = int(m["train_id"]), int(m["train_endpoint"])
                raw = z.read(f"GHOF-Trainset/sample_{k}/img{end}.png")
                tr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                for panel, im, title in zip(
                    ax,
                    (data[i]["img1"], tr),
                    (
                        f"{meta[i]['category']} · test {i}",
                        f"Train {k}/{end} · {m['inliers']} inliers",
                    ),
                ):
                    panel.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                    panel.set_title(title, fontsize=10)
                    panel.axis("off")
        fig.savefig(args.plot, dpi=125)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", default="data/modern/ghof_train/GHOF-Trainset.zip")
    p.add_argument("--benchmark", default="data/modern/camflow/GHOF-Cam.npy")
    p.add_argument("--cache", type=Path, default=Path("outputs/ghof-thumbnails.npz"))
    p.add_argument("--split", type=Path)
    p.add_argument("--meta", type=Path, default=Path("results/ghof_label_geometry.csv"))
    p.add_argument("--groups", type=Path)
    p.add_argument("--plot", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--local",
        type=Path,
        help="Verify the top eight train neighbors for each benchmark source frame",
    )
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.groups:
        confirmed_groups(args)
    else:
        train, test = thumbnails(args)
        if args.split and args.output:
            audit(train, test, json.loads(args.split.read_text()), args.output)
        if args.split and args.local:
            local_matches(args, train, test, json.loads(args.split.read_text()))
