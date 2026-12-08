"""Freeze common source times over frame gaps and cache native RoMa v2 samples."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from rsvi_roma import TumRS, setup_view
from rsvi_romav2 import RoMaV2
from tum_rs import _load_cam_csv, _load_mocap

GAPS = (1, 2, 5, 10, 20)


def write_config(path, obj):
    payload = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != payload:
        raise ValueError(f"Configuration changed at {path}")
    tmp = path.with_suffix(".partial")
    tmp.write_text(payload)
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def select(a):
    seq = a.sequence
    sensor = a.data/f"dataset-seq{seq}/mav0"
    parent = a.output/f"seq{seq}"
    parent.mkdir(parents=True, exist_ok=True)
    archive = setup_view(a.data, a.output/"views/cam1", "cam1", seq)
    frames = _load_cam_csv(sensor/"cam1/data.csv")
    stamps = np.array([t for t, name in frames], dtype=np.int64)
    assert np.all(np.diff(stamps) > 0)
    mocap = _load_mocap(str(sensor/"mocap0/data.csv"))
    ok = (stamps >= mocap[0][0]) & (stamps <= mocap[0][-1])
    starts = np.arange(len(stamps) - max(GAPS))
    for gap in (0, *GAPS):
        starts = starts[ok[starts + gap]]
    assert len(starts) >= 64
    selected = [int(b[(len(b)-1)//2]) for b in np.array_split(starts, 64)]
    pairs = []
    for i in selected:
        for gap in GAPS:
            ts, filenames = zip(frames[i], frames[i+gap], strict=True)
            for stamp, name in zip(ts, filenames, strict=True):
                assert name == f"{stamp}.png" and (sensor/"cam1/data"/name).is_file()
            pairs.append(dict(source_ns=ts[0], target_ns=ts[1], source_idx=i, target_idx=i+gap, gap=gap))
    assert len({(p["source_ns"],p["target_ns"]) for p in pairs}) == 64*len(GAPS)
    write_config(parent/"selection.json", dict(sequence=seq,camera="cam1",pairs=pairs,available=len(starts),
                archive=archive["sha256"], calibration=digest(a.data/"calibration.yaml"),
                mocap=digest(sensor/"mocap0/data.csv"), image_index=digest(sensor/"cam1/data.csv"),
                source_sha=digest(Path(__file__))))
    print(seq, len(starts), len(selected), len(pairs), flush=True)


def match(a):
    seq = a.sequence
    out = a.output/f"seq{seq}"
    manifest = json.loads((out/"selection.json").read_text())
    camera_path = a.data/f"dataset-seq{seq}/mav0/cam1/data"
    ds = TumRS(str(a.output/"views/cam1"), sequences=[seq], strides=[1], max_pairs=1)
    torch.set_float32_matmul_precision("highest")
    hub = Path("checkpoints/modern/hub").resolve()
    torch.hub.set_dir(str(hub))
    model = RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
    cfg = dict(code_sha=digest(Path(__file__)), weights=digest(hub/"checkpoints/romav2.0.1.pt"),
               selection_sha=digest(out/"selection.json"), gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
               opencv=cv2.__version__, budget=5000, seed_base=91023, setting="precise",
               revision="95c9968145c8906b7b59383258e9f73b02853d89", k=ds.K_undist.tolist(), k_dist=ds.K_dist.tolist(),
               distortion=ds.dist.tolist(), camera_from_body=ds.T_cam_imu.tolist(), size=[ds.width,ds.height])
    write_config(out/"match-config.json", cfg)
    for i, pair in enumerate(manifest["pairs"][:1] if a.smoke else manifest["pairs"]):
        dest = out/f"{i:03d}.npz"
        if dest.exists():
            continue
        stamps = [pair[key] for key in ("source_ns","target_ns")]
        images = [cv2.cvtColor(ds._load_and_undistort(str(camera_path/f"{t}.png")), cv2.COLOR_GRAY2RGB) for t in stamps]
        seed = cfg["seed_base"] + seq*10000+i
        torch.manual_seed(seed)
        torch.cuda.synchronize()
        tick = perf_counter()
        prediction = model.match(*images)
        xy, overlap, _, _ = model.sample(prediction, 5000)
        torch.cuda.synchronize()
        ms = 1000*(perf_counter()-tick)
        points = xy.cpu().numpy()
        assert points.shape == (5000,4) and np.isfinite(points).all()
        tmp = dest.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez_compressed(f, points=points, overlap=overlap.cpu().numpy(), stamps=np.array(stamps,dtype=np.int64),
                                seed=seed, match_ms=ms)
        tmp.replace(dest)
        if i%25==0:
            print(seq, i, pair["gap"], round(ms,1), flush=True)
    if not a.smoke:
        assert len(list(out.glob("???.npz"))) == 320
        (out/"match.complete").write_text("320\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["select","match"])
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-native-gaps"))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        if a.stage=="select":
            select(a)
        else:
            match(a)
