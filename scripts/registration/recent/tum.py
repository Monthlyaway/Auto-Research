"""Evaluate camera-induced flow with independent RGB-D and motion-capture geometry."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

K = np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1.0]])
SPLITS = dict(
    dev=[
        "sitting_xyz",
        "walking_rpy",
        "structure_texture_near",
        "nostructure_texture_far",
    ],
    test=[
        "sitting_rpy",
        "sitting_halfsphere",
        "walking_xyz",
        "walking_halfsphere",
        "structure_texture_far",
        "structure_notexture_near",
        "cabinet",
        "long_office_household",
    ],
    control=["walking_static", "sitting_static"],
)
Y, X = np.mgrid[4:480:8, 4:640:8]
PIXELS = np.stack((X, Y), -1).reshape(-1, 2).astype(np.float64)
RAYS = np.column_stack([PIXELS, np.ones(len(PIXELS))]) @ np.linalg.inv(K).T


def projection(xyz):
    return (
        xyz[:, :2] / xyz[:, 2:3].clip(min=1e-8) * np.array([K[0, 0], K[1, 1]])
        + K[:2, 2]
    )


def nearest(stamps, t):
    j = np.searchsorted(stamps, t)
    a = np.clip(j - 1, 0, len(stamps) - 1)
    b = np.clip(j, 0, len(stamps) - 1)
    return np.where(abs(t - stamps[a]) <= abs(stamps[b] - t), a, b)


def records(root, pose_offset=0.0):
    rgb = np.loadtxt(root / "rgb.txt", dtype=str)
    depth = np.loadtxt(root / "depth.txt", dtype=str)
    pose = np.loadtxt(root / "groundtruth.txt")
    # Remove repeated timestamps and sort chronologically before interpolation.
    stamps, idx = np.unique(pose[:, 0], return_index=True)
    pose = pose[idx]
    t = rgb[:, 0].astype(float)
    if np.any(np.diff(t) <= 0):
        raise ValueError(root)
    dts = depth[:, 0].astype(float)
    if np.any(np.diff(dts) <= 0):
        raise ValueError(root)
    d = nearest(dts, t)
    pose_t = t + pose_offset
    p = np.searchsorted(stamps, pose_t, side="right").clip(1, len(pose) - 1)
    valid = (
        (pose_t >= stamps[0])
        & (pose_t <= stamps[-1])
        & ((stamps[p] - stamps[p - 1]) <= 0.04)
    )
    valid_depth = abs(dts[d] - t) <= 0.02
    rot = Slerp(stamps, Rotation.from_quat(pose[:, 4:8]))(
        np.clip(pose_t, stamps[0], stamps[-1])
    ).as_matrix()
    tr = np.stack([np.interp(pose_t, stamps, pose[:, j]) for j in (1, 2, 3)], axis=-1)
    poses = np.tile(np.eye(4), (len(t), 1, 1))
    poses[:, :3, :3] = rot
    poses[:, :3, 3] = tr
    return t, rgb[:, 1], depth[d, 1], poses, valid, valid_depth


def depth_image(path):
    data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if data is None or data.shape != (480, 640) or data.dtype != np.uint16:
        raise ValueError(path)
    return data.astype(np.float32) / 5000


def geometry(d0, d1, relative):
    z = d0[Y, X].ravel()
    xyz = RAYS * z[:, None]
    target = xyz @ relative[:3, :3].T + relative[:3, 3]
    uv = projection(target)
    valid = (
        (z >= 0.4)
        & (z <= 6)
        & (target[:, 2] > 0)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < 640)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < 480)
    )
    x, y = np.rint(np.clip(uv, [0, 0], [639, 479])).astype(int).T
    visible = valid & (
        abs(d1[y, x] - target[:, 2]) <= np.maximum(0.04, 0.02 * target[:, 2])
    )
    return xyz, uv - PIXELS, valid, visible


def fit_plane(xy, flow, keep):
    H, _ = cv2.findHomography(xy[keep], (xy + flow)[keep], method=0)
    if H is None:
        return np.zeros_like(flow)
    return cv2.perspectiveTransform(xy[None], H)[0] - xy


def fit_pose(xyz, flow, intrinsic=K, keep=None, pixels=PIXELS):
    if keep is None:
        keep = (xyz[:, 2] >= 0.4) & (xyz[:, 2] <= 6)
    keep = keep & np.isfinite(xyz).all(1) & np.isfinite(flow).all(1)
    if keep.sum() < 6:
        return np.zeros_like(flow), True
    u = pixels + flow
    cv2.setRNGSeed(23)
    ok, r, t, inliers = cv2.solvePnPRansac(
        xyz[keep],
        u[keep],
        intrinsic,
        None,
        iterationsCount=500,
        reprojectionError=1.5,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 6:
        return np.zeros_like(flow), True
    ix = inliers.ravel()
    r, t = cv2.solvePnPRefineLM(xyz[keep][ix], u[keep][ix], intrinsic, None, r, t)
    transformed = xyz @ cv2.Rodrigues(r)[0].T + t.ravel()
    homogeneous = transformed @ intrinsic.T
    return homogeneous[:, :2] / homogeneous[:, 2:].clip(min=1e-8) - pixels, False


def model_function(name):
    if name == "labels":
        return None
    if name == "monst3r_pair":
        from tum_monst3r import predictor

        return predictor(PIXELS)
    if name in ("da3_sea", "da3_local"):
        from tum_da3 import predictor

        return predictor(PIXELS, X, Y, fit_pose, local_update=name == "da3_local")
    if name == "camflow":
        import torch
        from camera import load, batch
        from confirmation import basis_at, track_field

        model, params = load("camflow")
        basis = basis_at(480, 640)

        def predict(images, xyz):
            torch.cuda.synchronize()
            t = perf_counter()
            out = model(batch(images, params.crop_size, name))
            dense = out["flow_f"][0].cpu().numpy()
            base_ms = (perf_counter() - t) * 1000
            yield "camflow", dense[Y, X].reshape(-1, 2), base_ms, False
            t = perf_counter()
            corrected = track_field(images, out, basis)[0].numpy()
            yield (
                "camflow_tracks",
                corrected[Y, X].reshape(-1, 2),
                base_ms + (perf_counter() - t) * 1000,
                False,
            )

        return predict
    from flow_baselines import predictor
    from flow_transfer import predictions

    model = predictor(name)

    def predict(images, xyz):
        fields, times = predictions(model, images)
        dense = fields[0][Y, X].reshape(-1, 2)
        yield name, dense, times[0], False
        yield name + "_plane", fields[1][Y, X].reshape(-1, 2), times[1], False
        t = perf_counter()
        flow, fail = fit_pose(xyz, dense)
        yield name + "_sensor_pnp", flow, times[0] + (perf_counter() - t) * 1000, fail

    return predict


def evaluation_pairs(folder, gaps=(1, 3, 10)):
    times, rgbs, depths, poses, valid_poses, valid_depth = records(folder)
    for gap in gaps:
        for i in range(0, len(times) - gap, gap + 1):
            j = i + gap
            if not (valid_poses[i] and valid_poses[j] and valid_depth[i]):
                continue
            d0 = depth_image(folder / depths[i])
            d1 = (
                depth_image(folder / depths[j]) if valid_depth[j] else np.zeros_like(d0)
            )
            relative = np.linalg.solve(poses[j], poses[i])
            xyz, truth, valid, vis = geometry(d0, d1, relative)
            if valid.sum() < 8:
                continue
            yield (
                gap,
                i,
                j,
                times[i],
                times[j],
                [folder / rgbs[k] for k in (i, j)],
                xyz,
                truth,
                valid,
                vis,
            )


def rows(folder, name, predict, limit):
    for n, pair in enumerate(evaluation_pairs(folder), start=1):
        gap, i, j, t0, t1, paths, xyz, truth, valid, vis = pair
        if predict is None:
            pred = [
                ("zero", np.zeros_like(truth), 0.0, False),
                ("label_plane", fit_plane(PIXELS, truth, valid), 0.0, False),
            ]
        else:
            imgs = [cv2.imread(str(path)) for path in paths]
            if any(im is None or im.shape != (480, 640, 3) for im in imgs):
                raise ValueError((folder, i, j))
            pred = predict(imgs, xyz)
        for method, p, ms, fail in pred:
            err = np.linalg.norm(p - truth, axis=-1)
            if not np.isfinite(err[valid]).all():
                raise ValueError((name, i, j, method))
            yield dict(
                sequence=name,
                gap=gap,
                source=i,
                target=j,
                source_time=t0,
                target_time=t1,
                method=method,
                points=int(valid.sum()),
                visible_points=int(vis.sum()),
                epe=float(err[valid].mean()),
                visible_epe=float(err[vis].mean()) if np.any(vis) else "",
                motion_px=np.linalg.norm(truth[valid], axis=-1).mean(),
                ms=ms,
                fallback=fail,
            )
        if limit and n >= limit:
            return
        if n % 200 == 0:
            print(name, gap, n, flush=True)


def run(args):
    predict = model_function(args.model)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.sequences or SPLITS[args.split]:
        if name not in SPLITS[args.split]:
            raise ValueError(name)
        folder = Path(args.data) / ("rgbd_dataset_freiburg3_" + name)
        if not (folder / ".ready").exists():
            raise FileNotFoundError(folder)
        file = out / (name + ".csv")
        if file.exists():
            continue
        tmp = file.with_suffix(".partial.csv")
        with tmp.open("w") as f:
            writer = None
            for row in rows(folder, name, predict, args.limit):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            if writer is None:
                raise ValueError("No eligible pairs")
        tmp.replace(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/tum-fr3")
    p.add_argument(
        "--model",
        choices=[
            "labels",
            "sea_native",
            "camflow",
            "waft",
            "raft",
            "da3_sea",
            "da3_local",
            "monst3r_pair",
        ],
        required=True,
    )
    p.add_argument("--split", choices=list(SPLITS), required=True)
    p.add_argument("--sequences", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.model == "labels":
        run(args)
    else:
        import torch

        torch.set_num_threads(3)
        with torch.inference_mode():
            run(args)
