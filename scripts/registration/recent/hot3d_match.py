"""Match paired Aria RGB/SLAM streams using the released HOT3D fisheye projection."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import tarfile
from time import perf_counter

import cv2
import numpy as np
import torch

from hand_tracking_toolkit.camera_distortion import ArctanProjection, OVR624Distortion
from openloris_office import digest, freeze
from rsvi_romav2 import RoMaV2

SIZE, FOCAL, CENTER = 640, 440., 319.5
GAPS = (1, 5, 20)
STREAMS = ("214-1", "1201-1")
STARTS = np.rint(np.linspace(0, 129, 16)).astype(int).tolist()


def sensor(pixels, calibration):
    rays = (np.asarray(pixels, dtype=float)-CENTER)/FOCAL
    rays = np.concatenate([rays, np.ones_like(rays[..., :1])], axis=-1)
    assert calibration["projection_model_type"] == "CameraModelType.FISHEYE624"
    params = calibration["projection_params"]
    if len(params) == 15:
        focal = np.array([params[0], params[0]])
        center, coeffs = params[1:3], params[3:]
    else:
        assert len(params) == 16
        focal, center, coeffs = params[:2], params[2:4], params[4:]
    return OVR624Distortion(*coeffs).evaluate(ArctanProjection.project(rays))*focal + center


@lru_cache(maxsize=4)
def maps(calib_json):
    y, x = np.mgrid[:SIZE, :SIZE]
    projection = sensor(np.stack((x, y), axis=-1), json.loads(calib_json))
    return projection.astype(np.float32)


def match_clip(net, clip, folder, options):
    src = Path("data/hot3d-clips")/Path(clip["path"]).name
    assert src.stat().st_size == clip["size"] and digest(src) == clip["sha256"]
    folder.mkdir(parents=True, exist_ok=True)
    freeze(folder/"config.json", dict(clip=clip, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
        code=digest(Path(__file__)), toolkit=digest(Path(ArctanProjection.project.__code__.co_filename)),
        matcher=digest(Path(RoMaV2.match.__code__.co_filename)), weights=options, preset="precise",
        budget=5000, size=SIZE, focal=FOCAL, principal=CENTER, streams=STREAMS, gaps=GAPS, anchors=STARTS))
    with tarfile.open(src, "r:") as tar:
        def read(frame, field):
            return tar.extractfile(f"{frame:06d}.{field}").read()

        @lru_cache(maxsize=7)
        def frame_data(frame, stream):
            calib = json.loads(read(frame,"cameras.json"))[stream]["calibration"]
            info = json.loads(read(frame,"info.json"))
            assert info["sequence_id"] == clip["sequence"] and info["participant_id"] == clip["participant"]
            raw = cv2.imdecode(np.frombuffer(read(frame,f"image_{stream}.jpg"), np.uint8), cv2.IMREAD_COLOR)
            assert raw.shape[:2] == (calib["image_height"], calib["image_width"])
            uv = maps(json.dumps(calib,sort_keys=True))
            img = cv2.remap(raw, uv, None, cv2.INTER_LINEAR)
            return cv2.cvtColor(img,cv2.COLOR_BGR2RGB), calib, info["image_timestamps_ns"][stream]

        for camera_index, stream in enumerate(STREAMS):
            for i in STARTS:
                for gap in GAPS:
                    dst = folder/f"{stream}_{i:03d}_{gap:02d}.npz"
                    if dst.exists():
                        continue
                    frames = (i, i+gap)
                    left, right = [frame_data(f, stream) for f in frames]
                    seed = clip["clip"]*10000 + i*40 + gap + camera_index*20000000
                    torch.manual_seed(seed)
                    torch.cuda.synchronize()
                    clock = perf_counter()
                    result = net.match(left[0], right[0])
                    samples, _, _, _ = net.sample(result,5000)
                    p, q = [v.cpu().numpy()-.5 for v in net.to_pixel_coordinates(samples,SIZE,SIZE,SIZE,SIZE)]
                    torch.cuda.synchronize()
                    ms = 1000*(perf_counter()-clock)
                    axes = []
                    for v, (_, c, _) in zip((p,q),(left,right),strict=True):
                        wh = np.array([c["image_width"],c["image_height"]])
                        axes.append((sensor(v,c)+.5)/wh-.5)
                    idx = np.sort(np.random.default_rng(seed+719).choice(5000,500,replace=False))
                    tmp = dst.with_suffix(".partial")
                    with tmp.open("wb") as f:
                        np.savez_compressed(f,p=p,q=q,rows=np.stack(axes,axis=1),idx=idx,seed=seed,ms=ms,
                                            frames=frames,stamps=[left[2],right[2]],stream=stream,clip=clip["clip"])
                    tmp.replace(dst)
                    del result
            print(clip["sequence"],stream,flush=True)
    assert len(list(folder.glob("*.npz"))) == 96
    (folder/"complete").write_text("96\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--clip",type=int,required=True)
    a=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    hub=Path("checkpoints/modern/hub")
    torch.hub.set_dir(str(hub.resolve()))
    records=json.loads(Path("results/hot3d_selection/clips.json").read_text())
    rec,=[r for r in records["clips"] if r["clip"]==a.clip]
    with torch.inference_mode():
        net=RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
        match_clip(net,rec,Path("outputs/hot3d-matches")/rec["sequence"],digest(hub/"checkpoints/romav2.0.1.pt"))
