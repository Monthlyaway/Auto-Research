"""Cache DA3 pair pose and depth at frozen RoMa v2 matches without using pose truth."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
import torch

from rsvi_gap_matches import digest, write_config
from rsvi_roma import TumRS, setup_view
from tum_da3 import load_geometry


def relative_pose(extrinsics):
    transforms = np.tile(np.eye(4), (2, 1, 1))
    transforms[:, :3] = extrinsics
    relative = transforms[1] @ np.linalg.inv(transforms[0])
    return np.vstack((relative[:3, :3], relative[:3, 3]))


def sample_depth(depth, pixels, size):
    # Inverse of the two resize steps in the DA3 default input processor.
    # Use pixel centers for image interpolation and handle borders like resize.
    h, w = depth.shape
    uv = ((pixels + .5) * [w/size[0], h/size[1]] - .5).astype(np.float32)
    return cv2.remap(depth, uv[:, None], None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).ravel()


def run(a):
    view = a.output / "views/cam1"
    archive = setup_view(a.data, view, "cam1", a.sequence)
    model, processor = load_geometry()
    model_path = Path("checkpoints/da3-large-1.1/model.safetensors")
    meta = dict(weights_sha=digest(model_path), hf_revision="0e109ae307c5982f319a67cf6f9f99ccdc0ec97c",
                model_cfg_sha=digest(model_path.with_name("config.json")), source_sha=digest(Path(__file__)),
                loader_sha=digest(Path(load_geometry.__code__.co_filename)), gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), opencv=cv2.__version__, decoder="camera", resize=504,
                autocast="bfloat16", archive=archive["sha256"], input_method="upper_bound_resize")
    for gap in (10, 20):
        tag = f"seq{a.sequence}/cam1/stride{gap}"
        folder = a.output/tag
        folder.mkdir(parents=True, exist_ok=True)
        ds = TumRS(str(view), sequences=[a.sequence], strides=[gap], max_pairs=100)
        size = (ds.width, ds.height)
        cache = a.matches/tag/"acs.h5"
        with h5py.File(cache) as source:
            cfg = json.loads(source.attrs["config"])
            assert source.attrs["complete"] and len(ds) == len(cfg["pairs"]) == 100
            write_config(folder/"config.json", dict(**meta, matcher=cfg, matches_sha=digest(cache),
                        size=list(size), k=ds.K_undist.tolist(), kd=ds.K_dist.tolist(), dist=ds.dist.tolist()))
            for i, pair in enumerate(ds.data[:1] if a.smoke else ds.data):
                dst = folder/f"{i:03d}.npz"
                if dst.exists():
                    continue
                entry = source["acs"][str(i)]
                ids = [pair["id1"], pair["id2"]]
                assert ids == [entry.attrs["id1"],entry.attrs["id2"]] == cfg["pairs"][i]
                ac = entry[:,:4]
                assert ac.shape == (500, 4)
                xy = ac.reshape(-1, 2, 2) * ds.K_undist.diagonal()[:2] + ds.K_undist[:2, 2]
                rgb = [cv2.cvtColor(ds._load_and_undistort(pair[key]), cv2.COLOR_GRAY2RGB)
                       for key in ("img_path1", "img_path2")]
                torch.cuda.synchronize()
                begin = perf_counter()
                images, _, _ = processor(rgb,num_workers=1,process_res=504)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(images[None].cuda(), use_ray_pose=False)
                direct = relative_pose(pred["extrinsics"][0].double().cpu().numpy())
                depths = pred["depth"][0].float().cpu().numpy()
                torch.cuda.synchronize()
                da3_ms = 1000*(perf_counter()-begin)
                assert depths.ndim == 3 and depths.shape[0] == 2
                tic = perf_counter()
                samples = np.stack([sample_depth(d, xy[:,j], size) for j,d in enumerate(depths)], axis=1)
                sample_ms = 1000*(perf_counter()-tic)
                tmp = dst.with_suffix(".partial")
                with tmp.open("wb") as stream:
                    np.savez_compressed(stream, ids=ids, xy=xy, z=samples, direct=direct,
                        da3_ms=da3_ms, sample_ms=sample_ms, match_ms=entry.attrs["ms"])
                tmp.replace(dst)
                if i % 25 == 0:
                    print(tag, i, direct.shape, depths.shape, round(da3_ms, 1), flush=True)
        if a.smoke:
            return
        assert len(list(folder.glob("???.npz"))) == 100
        (folder/"complete").write_text("100\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--matches",type=Path,default=Path("outputs/rsvi-romav2"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-da3"))
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(p.parse_args())
