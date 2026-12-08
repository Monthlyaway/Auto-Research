"""Factor camera-displacement error into correspondence, pose and planarity on MOVi-E."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from tfrecord.reader import example_loader

from movi_camera import FIELDS, X, Y, XY, camera, decode, example, image, metrics
from tum import fit_plane, fit_pose


def run(args):
    manifest = json.loads((args.data / "validation-manifest.json").read_text())
    if len(manifest) != 64:
        raise ValueError("Missing validation shards")
    args.output.mkdir(exist_ok=True, parents=True)
    for item in manifest[:1] if args.smoke else manifest:
        path = args.data / Path(item["name"]).name
        dest = args.output / (path.name + ".csv")
        if dest.exists():
            continue
        tmp = dest.with_suffix(".partial.csv")
        with tmp.open("w") as f:
            writer = None
            for record in example_loader(str(path), None, description=FIELDS):
                scene = record["metadata/video_name"].decode()
                focal, _, _, rays = camera(record)
                K = np.array([[focal, 0, 127.5], [0, focal, 127.5], [0, 0, 1.0]])
                with np.load(args.cache / (scene + ".npz")) as cache:
                    dense = cache["dense"].transpose(0, 2, 3, 1).reshape(12, -1, 2)
                    cached_truth = (
                        cache["truth"].transpose(0, 2, 3, 1).reshape(12, -1, 2)
                    )
                for n, (i, j, truth, valid, flow, moving, bg, _) in enumerate(
                    example(record)
                ):
                    if not np.allclose(truth, cached_truth[n], rtol=1e-6, atol=1e-5):
                        raise ValueError(("Misaligned cache", scene, i))
                    radius = decode(
                        image(record, i, "depth")[Y, X].ravel(),
                        record["metadata/depth_range"],
                    )
                    xyz = rays * radius[:, None] * [1, -1, -1]
                    usable = np.isfinite(xyz).all(1) & (xyz[:, 2] > 0)
                    fields = [
                        (
                            "label_plane",
                            fit_plane(XY.astype(float), truth, valid),
                            False,
                        )
                    ]
                    for name, field, mask in [
                        ("depth_sea_pnp", dense[n], usable),
                        ("depth_sea_bg_pnp", dense[n], usable & bg),
                        ("depth_rendered_pnp", flow, usable),
                        ("depth_target_pnp", truth, usable),
                    ]:
                        pred, failed = fit_pose(xyz, field, K, mask, pixels=XY)
                        fields.append((name, pred, failed))
                    for name, pred, failed in fields:
                        if not np.isfinite(pred[valid]).all():
                            raise ValueError((scene, i, name))
                        row = dict(
                            scene=scene,
                            frame=i,
                            target=j,
                            method=name,
                            fallback=failed,
                            **metrics(pred, truth, valid, moving, bg),
                        )
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
                    if args.smoke:
                        break
                if args.smoke:
                    break
            if writer is None:
                raise ValueError(path)
        tmp.replace(dest)
        print(path.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/movi_e/256x256/1.0.0"))
    p.add_argument(
        "--cache", type=Path, default=Path("outputs/movi-learn-cache-v1/validation")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
