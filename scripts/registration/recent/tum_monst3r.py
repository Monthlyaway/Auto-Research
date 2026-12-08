"""Use MonST3R's released two-image PairViewer to predict camera displacement."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch


def camera_field(depth, intrinsics, c2w, shape, pixels):
    h, w = depth.shape
    oh, ow = shape
    if ow * h != oh * w:
        raise ValueError("Unexpected crop in the TUM image")
    scale = np.array([w / ow, h / oh])
    small = (pixels + 0.5) * scale - 0.5
    z = cv2.resize(depth, (ow, oh), interpolation=cv2.INTER_LINEAR)[
        pixels[:, 1].astype(int), pixels[:, 0].astype(int)
    ]
    xyz = (
        np.column_stack((small, np.ones(len(small)))) @ np.linalg.inv(intrinsics[0]).T
    ) * z[:, None]
    relative = np.linalg.solve(c2w[1], c2w[0])
    uvw = (xyz @ relative[:3, :3].T + relative[:3, 3]) @ intrinsics[1].T
    return (uvw[:, :2] / uvw[:, 2:].clip(min=1e-8) - small) / scale


def predictor(pixels):
    from dust3r.model import AsymmetricCroCo3DStereo
    from dust3r.utils.image import crop_img, ImgNorm
    from dust3r.cloud_opt import PairViewer
    from safetensors.torch import load_model
    import json

    path = Path("checkpoints/monst3r")
    cfg = json.loads((path / "config.json").read_text())
    model = AsymmetricCroCo3DStereo(**cfg)
    # Both DPT heads register the same projections by name and in a ModuleList.
    load_model(model, str(path / "model.safetensors"), strict=True)
    model.cuda().eval()

    def predict(images, _sensor_xyz):
        torch.cuda.synchronize()
        start = perf_counter()
        if any(im.shape != (480, 640, 3) for im in images):
            raise ValueError("Expected TUM RGB")
        rgb = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in images]
        pair = torch.stack([ImgNorm(crop_img(im, 512)) for im in rgb]).cuda()
        if pair.shape[-2:] != (384, 512):
            raise ValueError(pair.shape)
        a = {"img": pair, "instance": ["0", "1"]}
        b = {"img": pair.flip(0), "instance": ["1", "0"]}
        pred1, pred2 = model(a, b)
        pred1, pred2 = [
            {k: v.float().cpu() for k, v in result.items()} for result in (pred1, pred2)
        ]
        cv2.setRNGSeed(23)
        scene = PairViewer(
            dict(idx=[0, 1]), dict(idx=[1, 0]), pred1, pred2, verbose=False
        )
        depth = scene.depth[0].detach().numpy()
        intr = scene.get_intrinsics().detach().double().numpy()
        c2w = scene.get_im_poses().detach().double().numpy()
        field = camera_field(depth, intr, c2w, images[0].shape[:2], pixels)
        # The upstream pair solver returns identity when its selected PnP call fails.
        identity = np.array_equal(c2w[0], c2w[1])
        yield "monst3r_pair", field, (perf_counter() - start) * 1000, identity

    return predict
