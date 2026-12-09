"""Cache ScanNet-1500 released matchers and TUM-trained sparse predictions."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision.transforms.functional import normalize,to_tensor

from openloris_office import digest,freeze
from rsvi_hp_student import student_models
from rsvi_loma import AffineLoMaB,LoMa
from rsvi_patch2pix import load as load_p2p, SHA
from rsvi_patch_data import encode_patches
from rsvi_romav2 import RoMaV2

ROOT=Path("data/scannet1500")
OUT=Path("outputs/scannet1500-matches")


def sparse_updates(files,p,q,jac,nets,p2p):
    torch.cuda.synchronize()
    tic=perf_counter()
    images=[cv2.imread(str(f),cv2.IMREAD_GRAYSCALE) for f in files]
    patches=torch.from_numpy(encode_patches(images,(p,q),jac)).cuda()
    aff=torch.from_numpy(jac.astype(np.float32)).cuda()
    values=[]
    for net in nets.values():
        if len(p):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                d,s=net(patches,aff)
            values.append(torch.cat((d,torch.sigmoid(s)[:,None]),1).cpu().numpy())
        else:values.append(np.empty((0,3),np.float32))
    pred=np.mean(values,axis=0)
    torch.cuda.synchronize()
    student_ms=1000*(perf_counter()-tic)
    tic=perf_counter()
    tensors=[]
    for f in files:
        with Image.open(f) as im:
            tensors.append(normalize(to_tensor(im.convert("RGB")),[.485,.456,.406],[.229,.224,.225]).unsqueeze(0).cuda())
    proposal=np.column_stack((p,q)).astype(np.float32)
    fine,pr,coarse=p2p.refine_matches(*tensors,proposal,0.)
    torch.cuda.synchronize()
    cost=1000*(perf_counter()-tic)
    np.testing.assert_array_equal(proposal,coarse)
    return dict(student=pred,student_ms=student_ms,patch2pix=fine,probability=pr.reshape(-1),patch2pix_ms=cost)


def run(a):
    with np.load(ROOT/"test.npz") as f:names=f["name"]
    assert len(names)==1500
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    torch.set_float32_matmul_precision("highest")
    meta=dict(archive=json.loads((ROOT/"manifest.json").read_text()),family=a.family,
              gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),code=digest(Path(__file__)))
    if a.family=="romav2":
        model=RoMaV2().eval()
        model.apply_setting("scannet1500")
        meta.update(setting="scannet1500",budget=5000,hash=digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt")),
                    revision="95c9968145c8906b7b59383258e9f73b02853d89")
    else:
        model=LoMa(AffineLoMaB()).eval()
        selection=json.loads(Path("outputs/rsvi-student-eval/selection.json").read_text())
        nets,hashes=student_models(selection)
        p2p=load_p2p(Path("checkpoints/modern/patch2pix/model.pth"))
        meta.update(selection=selection,students=hashes,patch2pix=SHA,detector=2048,
                    revision="ecc947d44ddc9d50387e887bbedc743d65ffac00")
    out=OUT/a.family
    out.mkdir(parents=True,exist_ok=True)
    freeze(out/"config.json",meta)
    for i,key in enumerate(names):
        dst=out/f"{i:04d}.npz"
        if dst.exists():
            if a.smoke:return
            continue
        scene,sub,f1,f2=map(int,key)
        assert sub==0
        directory=ROOT/"scans_test"/f"scene0{scene}_00"
        files=[directory/"color"/f"{j}.jpg" for j in (f1,f2)]
        size=[]
        for f in files:
            with Image.open(f) as image:size.append(image.size)
        k=np.loadtxt(directory/"intrinsic/intrinsic_color.txt")[:3,:3]
        seed=19547+i
        torch.manual_seed(seed)
        corr={}
        torch.cuda.synchronize()
        tic=perf_counter()
        if a.family=="romav2":
            result=model.match(*map(str,files))
            matches,_,_,_=model.sample(result,5000)
            scales=[480/min(v) for v in size]
            scaled=[(w*s,h*s) for (w,h),s in zip(size,scales,strict=True)]
            p,q=[v.cpu().numpy()-.5 for v in model.to_pixel_coordinates(matches,scaled[0][1],scaled[0][0],
                                                                      scaled[1][1],scaled[1][0])]
            del result
        else:
            p,q,jac=model.match(*map(str,files),return_affine=True)
            scales=[1.,1.]
        torch.cuda.synchronize()
        match_ms=(perf_counter()-tic)*1000
        ids=np.sort(np.random.default_rng(seed+557).choice(len(p),min(len(p),500),replace=False))
        if a.family=="affineloma":
            corr=sparse_updates(files,p[ids],q[ids],jac[ids],nets,p2p)
        assert p.shape==q.shape and np.isfinite([p,q]).all()
        tmp=dst.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez_compressed(f,key=key,p=p,q=q,k=k,size=size,scales=scales,idx=ids,seed=seed,match_ms=match_ms,**corr)
        tmp.replace(dst)
        if i%100==0:print(a.family,i,len(p),round(match_ms,1),flush=True)
        if a.smoke:return
    assert len(list(out.glob("????.npz")))==1500
    (out/"complete").write_text("1500\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=["affineloma","romav2"])
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():run(p.parse_args())
