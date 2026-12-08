"""Replace only the released RoMa Jacobian on the archived TUM-RSVI point samples."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
import torch

from rsvi_affines import MatchedJacobians
from rsvi_roma import TumRS, extract_affine_correspondences_roma, setup_view


def run(a):
    from romatch import roma_outdoor
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    matcher = MatchedJacobians(roma_outdoor(device="cuda", use_custom_corr=False))
    for cam in ("cam0", "cam1"):
        view = a.output / "views" / cam
        setup_view(a.data, view, cam, a.sequence)
        for stride in (10, 20):
            tag = f"seq{a.sequence}/{cam}/stride{stride}"
            ds = TumRS(str(view), sequences=[a.sequence], strides=[stride], max_pairs=100)
            output = a.output / tag / "acs.h5"
            output.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(a.cache / tag / "acs.h5", "r") as src, h5py.File(output, "a") as dest:
                assert src.attrs["complete"] and len(src["acs"]) == len(ds) == 100
                original = json.loads(src.attrs["config"])
                assert torch.cuda.get_device_name() == original["gpu"]
                cfg = {**original, "jacobian":"branch-aware", "base_cache_sha":sha256((a.cache/tag/"acs.h5").read_bytes()).hexdigest(),
                       "code_sha":sha256(Path(__file__).read_bytes()).hexdigest(),
                       "jacobian_source_sha":sha256(Path(MatchedJacobians.corrected.__code__.co_filename).read_bytes()).hexdigest()}
                serialized = json.dumps(cfg, sort_keys=True)
                if dest.attrs.get("config", serialized) != serialized:
                    raise ValueError(output)
                dest.attrs["config"] = serialized
                group = dest.require_group("acs")
                for i in range(1 if a.smoke else len(ds)):
                    if str(i) in group:
                        continue
                    entry = src["acs"][str(i)]
                    data = ds[i]
                    assert [entry.attrs[k] for k in ("id1","id2")] == original["pairs"][i] == [data["id1"],data["id2"]]
                    archived = entry[:]
                    torch.manual_seed(int(entry.attrs["seed"]))
                    start = perf_counter()
                    replay = extract_affine_correspondences_roma(data["img1_np"],data["img2_np"],data["K1"],data["K2"],
                                      height=ds.height,width=ds.width,roma_model=matcher,num_samples=len(archived),device="cuda")
                    # Reject a different sample, including a different order. Preserve archived
                    # points exactly even if the replay incurs roundoff.
                    np.testing.assert_allclose(replay[:,:6], archived[:,:6], rtol=0, atol=2e-6)
                    np.testing.assert_allclose(replay[:,6:], archived[:,6:], rtol=1e-4, atol=2e-4)
                    _, branch, forward, fallback = matcher.corrected(ds.width, ds.height)
                    focal = ds.K_undist.diagonal()[:2]
                    normalized = branch*focal[None,None,:]/focal[None,:,None]
                    new = archived.copy()
                    new[:,[6,9,7,10]] = normalized.reshape(-1,4)
                    np.testing.assert_array_equal(new[:,:6], archived[:,:6])
                    assert np.isfinite(new).all()
                    if "partial" in dest:
                        del dest["partial"]
                    part = dest.create_dataset("partial", data=new, compression="gzip", shuffle=True)
                    part.attrs.update(dict(entry.attrs))
                    part.attrs["baseline_ms"] = entry.attrs["ms"]
                    part.attrs["ms"] = (perf_counter()-start)*1e3
                    part.attrs["max_point_replay"] = np.max(np.abs(replay[:,:6]-archived[:,:6]))
                    part.attrs["max_affine_replay"] = np.max(np.abs(replay[:,6:]-archived[:,6:]))
                    part.attrs["forward_count"] = forward.sum()
                    part.attrs["inverse_fallbacks"] = fallback.sum()
                    dest.move("partial","acs/"+str(i))
                    dest.flush()
                    if i % 25 == 0:
                        print(tag,i,forward.sum(),part.attrs["max_point_replay"],flush=True)
                dest.attrs["complete"] = len(group) == len(ds)
            if a.smoke:
                return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sequence", type=int, required=True)
    p.add_argument("--data", type=Path, default=Path("data/tum-rsvi"))
    p.add_argument("--cache", type=Path, default=Path("outputs/rsvi-roma"))
    p.add_argument("--output", type=Path, default=Path("outputs/rsvi-branch"))
    p.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(p.parse_args())
