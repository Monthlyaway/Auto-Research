"""RGB-only camera flow from released DA3 geometry and an optical-flow pose fit."""

import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch


def paired_points(pred, pixels, x, y, image_size):
    depth = pred["depth"][0, 0].float().cpu().numpy().squeeze()
    h, w = depth.shape
    z = cv2.resize(depth, image_size, interpolation=cv2.INTER_LINEAR)[y, x].ravel()
    intrinsic = pred["intrinsics"][0].double().cpu().numpy()
    # Invert the upstream InputProcessor's row-wise intrinsics scaling.
    intrinsic[:, 0] *= image_size[0] / w
    intrinsic[:, 1] *= image_size[1] / h
    rays = (
        np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(intrinsic[0]).T
    )
    xyz = rays * z[:, None]
    extr = pred["extrinsics"][0].double().cpu().numpy()
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[:, :3] = extr[:, :3]
    relative = poses[1] @ np.linalg.inv(poses[0])
    target = xyz @ relative[:3, :3].T + relative[:3, 3]
    return xyz, intrinsic, target


def load_geometry():
    sys.path.insert(
        0, str(Path("artifacts/recent/Depth-Anything-3/source/src").resolve())
    )
    from depth_anything_3.cfg import create_object
    from depth_anything_3.utils.io.input_processor import InputProcessor
    from omegaconf import OmegaConf
    from safetensors import safe_open
    from safetensors.torch import load_file

    root = Path("checkpoints/da3-large-1.1")
    cfg = json.loads((root / "config.json").read_text())
    net = create_object(OmegaConf.create(cfg["config"]))
    path = root / "model.safetensors"
    state = load_file(path)
    with safe_open(path, framework="pt") as tensors:
        for alias, source in tensors.metadata().items():
            state[alias] = state[source]
    net.load_state_dict(
        {k.removeprefix("model."): v for k, v in state.items()}, strict=True
    )
    del state
    net.cuda().eval()
    return net, InputProcessor()


def predictor(
    pixels, x, y, fit_pose, use_ray_pose=False, local_update=False, return_inputs=False
):
    from flow_baselines import predictor as flow_model

    net, process = load_geometry()
    sea = flow_model("sea_native")
    torch.backends.cudnn.benchmark = False

    def predict(images, _sensor_xyz):
        torch.cuda.synchronize()
        start = perf_counter()
        rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images]
        inputs, _, _ = process(rgb, num_workers=1, process_res=504)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if use_ray_pose:
                torch.manual_seed(23)
            pred = net(inputs[None].cuda(), use_ray_pose=use_ray_pose)
        xyz, pair_intrinsics, target = paired_points(
            pred, pixels, x, y, rgb[0].shape[1::-1]
        )
        intrinsic = pair_intrinsics[1]
        uv = target @ intrinsic.T
        direct = uv[:, :2] / uv[:, 2:].clip(min=1e-8) - pixels
        da3_ms = (perf_counter() - start) * 1000
        prefix = "da3_ray" if use_ray_pose else "da3"
        if not local_update and not return_inputs:
            yield prefix + "_large_1_1", direct, da3_ms, False
        start = perf_counter()
        imgs = [torch.from_numpy(im).permute(2, 0, 1)[None].cuda() for im in rgb]
        flow = sea(*imgs)[0].permute(1, 2, 0).cpu().numpy()[y, x].reshape(-1, 2)
        if return_inputs:
            yield (
                xyz,
                pair_intrinsics[0],
                intrinsic,
                flow,
                direct,
                da3_ms + (perf_counter() - start) * 1000,
            )
            return
        if local_update:
            from pose_increment import refine

            inference_ms = da3_ms + (perf_counter() - start) * 1000
            for label, points in [("identity", xyz), ("prior", target)]:
                start = perf_counter()
                field = refine(points, flow, intrinsic, points[:, 2] > 1e-6, pixels)
                yield (
                    "da3_sea_local_" + label,
                    field,
                    inference_ms + (perf_counter() - start) * 1000,
                    False,
                )
            return
        refit, fail = fit_pose(xyz, flow, intrinsic, xyz[:, 2] > 1e-6, pixels=pixels)
        yield prefix + "_sea_pnp", refit, da3_ms + (perf_counter() - start) * 1000, fail

    return predict
