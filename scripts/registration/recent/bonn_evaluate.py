"""Apply frozen RGB-only camera models to independently captured Bonn videos."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from bonn_geometry import pairs, rgb
from confirmation import write_rows
from fetch_bonn import DYNAMIC
from flow_baselines import predictor as optical_flow
from flow_transfer import predictions
from tum import model_function, X, Y


def flow_estimator():
    model = optical_flow("sea_native")

    def predict(imgs):
        flows, times = predictions(model, imgs)
        for label, f, ms in zip(("sea_native", "sea_native_plane"), flows, times):
            yield label, f[Y, X].reshape(-1, 2), ms, False

    return predict


def rows(folder, seq, predict, smoke):
    count = 0
    for i, j, ta, tb, td0, td1, paths, _, truth, valid, vis in pairs(folder):
        imgs = [rgb(path) for path in paths]
        for label, f, ms, fail in predict(imgs):
            err = np.linalg.norm(f - truth, axis=1)
            if not np.isfinite(err[valid]).all():
                raise ValueError((seq, i, label))
            yield dict(
                sequence=seq,
                source=i,
                target=j,
                source_time=ta,
                target_time=tb,
                source_depth_time=td0,
                target_depth_time=td1,
                points=valid.sum(),
                visible_points=vis.sum(),
                method=label,
                epe=err[valid].mean(),
                visible_epe=err[vis].mean() if vis.any() else "",
                motion_px=np.linalg.norm(truth[valid], axis=1).mean(),
                ms=ms,
                fallback=fail,
            )
        count += 1
        if smoke and count == 2:
            return
    if count == 0:
        raise ValueError(("No eligible frame pairs", folder))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model", choices=["da3_sea", "sea_native", "camflow", "disparity"], required=True
    )
    p.add_argument("--data", type=Path, default=Path("data/bonn"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--sequences", nargs="+", choices=DYNAMIC, default=DYNAMIC)
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    a.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        if a.model == "sea_native":
            estimate = flow_estimator()
        elif a.model == "disparity":
            from movi_disparity_transfer import estimator

            runs = Path("outputs/movi-disparity-models")
            estimate = estimator(runs / (runs / "selected.txt").read_text().strip())
        else:
            net = model_function(a.model)

            def estimate(imgs):
                return net(imgs, None)

        for seq in a.sequences:
            dest = a.output / (seq + ".csv")
            folder = a.data / ("rgbd_bonn_" + seq)
            if not (folder / ".ready").is_file():
                raise FileNotFoundError(folder)
            if not dest.exists():
                write_rows(dest, rows(folder, seq, estimate, a.smoke))
            print(a.model, seq, flush=True)
            if a.smoke:
                break
