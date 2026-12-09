"""Apply released Patch2Pix external proposal refinement to fixed AffineLoMa pixels."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import h5py
import numpy as np
import torch
from torchvision.transforms.functional import normalize, to_tensor

from openloris_office import digest, freeze
from rsvi_roma import TumRS, setup_view

REV="0777495b2cff1e876b16cba7f1f7cfcde400bef5"
SHA="1147668415bf343a2d7c9a52eea3fa22aee7c6fbb5bd6ae0839caded51f45ffd"


def load(weights):
    source=Path("artifacts/recent/patch2pix")/("patch2pix-"+REV)
    sys.path.insert(0,str(source.resolve()))
    from networks.patch2pix import Patch2Pix
    from networks.resnet import ResNet
    assert digest(weights)==SHA
    with torch.serialization.safe_globals([argparse.Namespace]):
        ckpt=torch.load(weights,map_location="cpu",weights_only=True)
    reg=ckpt["regressor_config"]
    reg.panc=1
    cfg=argparse.Namespace(training=False,device=torch.device("cuda"),regr_batch=1200,backbone=ckpt["backbone"],
            feat_idx=ckpt["feat_idx"],weights_dict=ckpt["state_dict"],regressor_config=reg,change_stride=True)
    # The reference loads ImageNet weights immediately before overwriting every
    # learned parameter. Verify the full replacement and skip that network fetch.
    with patch.object(ResNet,"load_pretrained_",lambda self:None):
        net=Patch2Pix(cfg).eval()
    missing,unexpected=net.load_state_dict(ckpt["state_dict"],strict=False)
    assert not unexpected and all(k.endswith("num_batches_tracked") for k in missing), (missing,unexpected)
    assert set(dict(net.named_parameters()))<=set(ckpt["state_dict"])
    return net


def extract(a):
    net=load(a.weights)
    view=a.output/"views/cam1"
    setup_view(a.data,view,"cam1",a.sequence)
    for gap in (10,20):
        ds=TumRS(str(view),sequences=[a.sequence],strides=[gap],max_pairs=100)
        k=ds.K_undist
        focal=k.diagonal()[:2]
        tag=f"seq{a.sequence}/cam1/stride{gap}"
        folder=a.output/tag
        folder.mkdir(parents=True,exist_ok=True)
        with h5py.File(a.cache/tag/"acs.h5") as cache:
            parent=json.loads(cache.attrs["config"])
            assert cache.attrs["complete"] and len(parent["pairs"])==100
            freeze(folder/"config.json",dict(source=digest(Path(__file__)),extractor=parent,patch2pix=REV,weight_sha=SHA,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),native_size=[ds.width,ds.height],k=k.tolist(),
                refiner_source=digest(Path(net.refine_matches.__code__.co_filename)),confidence_threshold=.5))
            for i,ids in enumerate(parent["pairs"][:1] if a.smoke else parent["pairs"]):
                dst=folder/f"{i:03d}.npz"
                if dst.exists():continue
                data=ds[i]
                e=cache["acs"][str(i)]
                assert ids==[data["id1"],data["id2"]]==[e.attrs["id1"],e.attrs["id2"]]
                ac=e[:]
                original=np.concatenate([ac[:,j:j+2]*focal+k[:2,2] for j in (0,2)],axis=1).astype(np.float32)
                torch.cuda.synchronize()
                then=perf_counter()
                ims=[normalize(to_tensor(cv2.cvtColor(data[name],cv2.COLOR_GRAY2RGB)),[.485,.456,.406],[.229,.224,.225]).unsqueeze(0).cuda() for name in ("img1_np","img2_np")]
                fine,prob,coarse=net.refine_matches(*ims,original,0.)
                torch.cuda.synchronize()
                ms=1000*(perf_counter()-then)
                np.testing.assert_array_equal(coarse,original)
                prob=prob.reshape(-1)
                assert fine.shape==original.shape and len(fine)==len(prob) and np.isfinite(fine).all() and np.all((prob>=0)&(prob<=1))
                tmp=dst.with_suffix(".partial")
                with tmp.open("wb") as f: np.savez_compressed(f,ids=ids,original=original,refined=fine,probability=prob,ms=ms)
                tmp.replace(dst)
                if i%25==0: print(tag,i,len(fine),round(ms,1),flush=True)
        if a.smoke:return
        assert len(list(folder.glob("???.npz")))==100
        (folder/"complete").write_text("100\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--cache",type=Path,default=Path("outputs/rsvi-loma"))
    p.add_argument("--weights",type=Path,default=Path("checkpoints/modern/patch2pix/model.pth"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-patch2pix"))
    p.add_argument("--smoke",action="store_true")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.inference_mode():extract(p.parse_args())
