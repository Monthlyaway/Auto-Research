"""Compare learned correspondence with forward/backward LK on the same TUM geometry."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from tum import SPLITS, evaluation_pairs, K, PIXELS, depth_image, records
from tum_timing import tracks
from confirmation import write_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import robust
from common import warp


def fields(points, obs, xyz, depth):
    zero = np.zeros((len(xyz), 2))
    t = perf_counter()
    H = robust(points, obs, 1.0) if len(points) >= 4 else None
    yield (
        "lk_plane",
        zero if H is None else warp(PIXELS, H) - PIXELS,
        H is None,
        (perf_counter() - t) * 1000,
    )
    t = perf_counter()
    z = (
        cv2.remap(
            depth, points[:, None].astype(np.float32), None, cv2.INTER_NEAREST
        ).ravel()
        if len(points)
        else np.array([])
    )
    good = (z >= 0.4) & (z <= 6)
    if good.sum() >= 6:
        p = points[good].astype(np.float64)
        tr = (np.column_stack((p, np.ones(len(p)))) @ np.linalg.inv(K).T) * z[
            good, None
        ]
        q = obs[good].astype(np.float64)
        cv2.setRNGSeed(23)
        ok, r, tvec, ids = cv2.solvePnPRansac(
            tr,
            q,
            K,
            None,
            iterationsCount=500,
            reprojectionError=1.5,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if ok and ids is not None and len(ids) >= 6:
            ids = ids.ravel()
            r, tvec = cv2.solvePnPRefineLM(tr[ids], q[ids], K, None, r, tvec)
            dst = (xyz @ cv2.Rodrigues(r)[0].T + tvec.ravel()) @ K.T
            f = dst[:, :2] / dst[:, 2:].clip(min=1e-8) - PIXELS
            yield "lk_sensor_pnp", f, False, (perf_counter() - t) * 1000
            return
    yield "lk_sensor_pnp", zero, True, (perf_counter() - t) * 1000


def rows(folder, seq, args):
    _, _, depths, _, _, _ = records(folder)
    for n, (gap, i, j, t0, t1, paths, xyz, truth, valid, vis) in enumerate(
        evaluation_pairs(folder)
    ):
        images = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in paths]
        depth = depth_image(folder / depths[i])
        start = perf_counter()
        tr = tracks(*images)
        points, obs = tr if tr is not None else (np.empty((0, 2)), np.empty((0, 2)))
        ms = (perf_counter() - start) * 1000
        for method, field, failed, extra in fields(points, obs, xyz, depth):
            err = np.linalg.norm(field - truth, axis=1)
            if not np.isfinite(err[valid]).all():
                raise ValueError((seq, i, j, method))
            yield dict(
                sequence=seq,
                gap=gap,
                source=i,
                target=j,
                source_time=t0,
                target_time=t1,
                method=method,
                points=valid.sum(),
                visible_points=vis.sum(),
                motion_px=np.linalg.norm(truth[valid], axis=1).mean(),
                epe=err[valid].mean(),
                visible_epe=err[vis].mean() if vis.any() else "",
                ms=ms + extra,
                fallback=failed,
                retained_tracks=len(points),
            )
        if args.smoke and n == 1:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    for seq in SPLITS[args.split]:
        path = args.output / (seq + ".csv")
        if not path.exists():
            write_rows(
                path, rows(args.data / ("rgbd_dataset_freiburg3_" + seq), seq, args)
            )
        print(seq, flush=True)
        if args.smoke:
            break
