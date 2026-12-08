"""Cache the released RoMa affine extractor for synchronized physical camera streams."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import h5py
import numpy as np
import torch
import yaml

RELEASE = Path("artifacts/recent/rs-practical/rolling_shutter_made_practical-d8340562be6a84a879e13ae61548f96cbdf807dd")
TESTS = RELEASE.resolve() / "external/superansac/tests"
sys.path[:0] = [str(TESTS/"datasets"), str(TESTS/"essential_matrix")]
from tum_rs import TumRS
from rs_ac_extractor import extract_affine_correspondences_roma


def setup_view(root, stage, cam, seq):
    """Present each physical sensor to the unmodified, cam0-only release loader."""
    folder = root.resolve() / f"dataset-seq{seq}"
    manifest = json.loads((folder/"manifest.json").read_text())
    assert manifest["images"][f"mav0/{cam}/data"] == manifest["images"]["mav0/cam0/data"]
    for src, name in [(folder/"mav0"/cam,"cam0"), (folder/"mav0/mocap0","mocap0")]:
        dest = stage/f"euroc/dataset-seq{seq}/mav0"/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_symlink():
            dest.symlink_to(src, target_is_directory=True)
        assert dest.resolve(strict=True) == src
    cal = root/"calibration.yaml"
    cfg = yaml.safe_load(cal.read_text())
    assert cfg == yaml.safe_load((folder/"dso/camchain.yaml").read_text())
    cpath = stage/"calibration/camchain-calibration-equidistant4_camimu_dataset-calib-imu1.yaml"
    cpath.parent.mkdir(exist_ok=True)
    expected = cal.read_text() if cam == "cam0" else yaml.safe_dump({"cam0": cfg[cam]})
    if cpath.exists() and cpath.read_text() != expected:
        raise ValueError(cpath)
    cpath.write_text(expected)
    return manifest


class SinglePair:
    """Current romatch returns a singleton batch for two input paths."""
    def __init__(self, model):
        self.model = model

    def match(self, *args, **kwargs):
        warp, certainty = self.model.match(*args, **kwargs)
        if warp.ndim == 4:
            if warp.shape[0] != 1 or certainty.shape[0] != 1:
                raise ValueError((warp.shape, certainty.shape))
            warp, certainty = warp[0], certainty[0]
        if warp.ndim != 3 or warp.shape[-1] != 4 or certainty.shape != warp.shape[:2]:
            raise ValueError((warp.shape, certainty.shape))
        return warp, certainty

    def sample(self, *args, **kwargs):
        return self.model.sample(*args, **kwargs)


def run(a):
    from romatch import roma_outdoor
    hub = Path("checkpoints/modern/hub").resolve()
    torch.hub.set_dir(str(hub))
    for name in ["dinov2_vitl14_pretrain.pth", "roma_outdoor.pth"]:
        if not (hub/"checkpoints"/name).is_file():
            raise FileNotFoundError(name)
    model = SinglePair(roma_outdoor(device="cuda", use_custom_corr=False))
    for seq in a.sequences:
        for cam in a.cameras:
            view = a.output/"views"/cam
            manifest = setup_view(a.data, view, cam, seq)
            for stride in (10,20):
                ds = TumRS(str(view), sequences=[seq], strides=[stride], max_pairs=100)
                if len(ds) != 100:
                    raise ValueError((seq, cam, stride, len(ds)))
                folder = a.output/f"seq{seq}"/cam/f"stride{stride}"
                folder.mkdir(parents=True, exist_ok=True)
                file = folder/"acs.h5"
                cfg = dict(seq=seq,camera=cam,stride=stride,archive=manifest["sha256"],
                           source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                           extractor=hashlib.sha256((TESTS/"essential_matrix/rs_ac_extractor.py").read_bytes()).hexdigest(),
                           torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                           custom_correlation=False,romatch="0.1.2",symmetric=True,seed_base=912,
                           pairs=[[d["id1"],d["id2"]] for d in ds.data])
                with h5py.File(file, "a") as f:
                    cfg_json = json.dumps(cfg,sort_keys=True)
                    if f.attrs.get("config",cfg_json) != cfg_json:
                        raise ValueError(file)
                    f.attrs["config"] = cfg_json
                    grp = f.require_group("acs")
                    for i in range(1 if a.smoke else len(ds)):
                        key = str(i)
                        if key in grp:
                            continue
                        data = ds[i]
                        seed = 912 + seq*10000 + stride*100 + i
                        torch.manual_seed(seed)
                        torch.cuda.synchronize()
                        start = perf_counter()
                        arr = extract_affine_correspondences_roma(
                            data["img1_np"],data["img2_np"],data["K1"],data["K2"],
                            height=ds.height,width=ds.width,roma_model=model,num_samples=500,device="cuda")
                        torch.cuda.synchronize()
                        ms = (perf_counter()-start)*1000
                        if arr.shape!=(500,12) or not np.isfinite(arr).all():
                            raise ValueError((seq,cam,i,arr.shape))
                        if "partial" in f:
                            del f["partial"]
                        entry = f.create_dataset("partial",data=arr,compression="gzip",shuffle=True)
                        entry.attrs.update({"id1":data["id1"],"id2":data["id2"],"ms":ms,"seed":seed})
                        f.move("partial","acs/"+key)
                        f.flush()
                        if i%20 == 0:
                            print(seq,cam,stride,i,round(ms),flush=True)
                    f.attrs["complete"] = len(grp) == len(ds)
                if a.smoke:
                    return


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-roma"))
    p.add_argument("--sequences",nargs="+",type=int,required=True)
    p.add_argument("--cameras",nargs="+",choices=("cam0","cam1"),default=["cam0","cam1"])
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(p.parse_args())
