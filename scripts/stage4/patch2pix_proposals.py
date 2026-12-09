"""Prepare original release crops and complete XFeat candidate pools, incrementally by scene."""
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch

from patch2pix_assets import STORE,RELEASE,TEST,VAL,atomic_json

sys.path.insert(0,str(Path("artifacts/upstream/xfeat").resolve()))
from modules.xfeat import XFeat

CACHE=Path("outputs/stage4-megadepth-training-cache")
LIST=Path("data/patch2pix/release.npy")
SIZE=(480,320)
EXPECTED={"train":58755,"validation":906}


def partitions():
    data=LIST.read_bytes()
    assert sha256(data).hexdigest()==RELEASE
    groups=np.load(io.BytesIO(data),allow_pickle=True).item()
    rows={s:[] for s in EXPECTED}
    for scene,group in sorted(groups.items()):
        if scene not in TEST:
            split="validation" if scene in VAL else "train"
            rows[split].extend((scene,i,pair) for i,pair in enumerate(group["pairs"]))
    assert {s:len(values) for s,values in rows.items()}==EXPECTED
    return rows


def prepared_image(name,crop,k):
    dest=CACHE/"images"/Path(name).with_suffix(".png")
    if not dest.is_file():
        src=STORE/"images"/name
        with Image.open(src) as image:
            image=image.convert("RGB")
            width,height=image.size
            # Crop amounts from the release are floating-point; upstream truncates them.
            cw,ch=width-int(crop[0]),height-int(crop[1])
            assert cw>0 and ch>0
            image=image.crop((0,0,cw,ch)).resize(SIZE,Image.Resampling.BICUBIC)
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix(".partial")
            image.save(tmp,format="PNG",compress_level=1)
            tmp.replace(dest)
        with (dest.with_suffix(".size.partial")).open("w") as f:
            json.dump([width,height,cw,ch],f)
        dest.with_suffix(".size.partial").replace(dest.with_suffix(".size"))
    if not dest.with_suffix(".size").exists():
        # Recover an interruption between the image and metadata renames.
        with Image.open(STORE/"images"/name) as image:
            w,h=image.size
        dest.with_suffix(".size").write_text(json.dumps([w,h,w-int(crop[0]),h-int(crop[1])]))
    w,h,cw,ch=json.loads(dest.with_suffix(".size").read_text())
    return dest,np.diag([SIZE[0]/cw,SIZE[1]/ch,1.])@k


def pair_file(scene,index):
    return CACHE/"pools"/scene/f"{index:04d}.npz"


@torch.inference_mode()
def prepare():
    groups=partitions()
    CACHE.mkdir(exist_ok=True,parents=True)
    weight=Path("artifacts/upstream/xfeat/weights/xfeat.pt")
    cfg=dict(release=RELEASE,source=sha256(Path(__file__).read_bytes()).hexdigest(),
             xfeat=sha256(weight.read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
             width=SIZE[0],height=SIZE[1],train_pairs=EXPECTED["train"],validation_pairs=EXPECTED["validation"],
             parent="XFeat, released RGB frontend and MNN, up to 4096 keypoints per image; all proposals saved",
             chart="Patch2Pix crop top-left, bottom/right truncation, bicubic resize, K scaled by post-crop dimensions")
    conf=CACHE/"config.json"
    if conf.exists():
        assert json.loads(conf.read_text())==cfg
    else:
        atomic_json(conf,cfg)
    net=XFeat(top_k=4096).eval()
    @lru_cache(maxsize=128)
    def image_features(name):
        # Match upstream parse_input (RGB, float32 in [0,1]); keep a bounded GPU LRU.
        image=cv2.cvtColor(cv2.imread(str(name)),cv2.COLOR_BGR2RGB)
        value=net.detectAndCompute(net.parse_input(image),top_k=4096)[0]
        return value["keypoints"],value["descriptors"]
    pending={s:[r for r in rows if not pair_file(*r[:2]).exists()] for s,rows in groups.items()}
    while any(pending.values()):
        available={str(p.relative_to(STORE/"images")) for p in (STORE/"images").glob("*/images/*") if p.suffix!=".partial"}
        changed=0
        for split in ("validation","train"):
            missing=[]
            for scene,index,pair in pending[split]:
                if pair.im1 not in available or pair.im2 not in available:
                    missing.append((scene,index,pair))
                    continue
                f1,k1=prepared_image(pair.im1,pair.crop1,pair.K1)
                f2,k2=prepared_image(pair.im2,pair.crop2,pair.K2)
                p,a=image_features(f1)
                q,b=image_features(f2)
                if len(p) and len(q):
                    ia,ib=net.match(a,b,min_cossim=-1)
                    xy=torch.cat((p[ia],q[ib]),-1).cpu().numpy()
                else:
                    xy=np.empty((0,4),np.float32)
                assert np.isfinite(xy).all()
                dst=pair_file(scene,index)
                dst.parent.mkdir(exist_ok=True,parents=True)
                with dst.with_suffix(".partial").open("wb") as f:
                    np.savez_compressed(f,xy=xy.astype(np.float32),K1=k1,K2=k2,R=pair.R,t=pair.t,
                                        im1=pair.im1,im2=pair.im2,overlap=pair.overlap)
                dst.with_suffix(".partial").replace(dst)
                changed+=1
            pending[split]=missing
        ready={s:EXPECTED[s]-len(v) for s,v in pending.items()}
        atomic_json(CACHE/"progress.json",dict(original_images=len(available),ready=ready))
        if changed:
            print(ready,"original_images",len(available),flush=True)
        if any(pending.values()):
            if (STORE/"images.complete").exists() and not changed:
                raise RuntimeError("Released images missing after archive extraction")
            time.sleep(10)
    (CACHE/"complete").write_text(str(sum(EXPECTED.values()))+"\n")


if __name__=="__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    prepare()
