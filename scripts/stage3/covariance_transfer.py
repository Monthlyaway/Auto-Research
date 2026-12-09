"""Apply frozen TUM location/scale checkpoints in the native image coordinate chart."""
import json
from pathlib import Path

import numpy as np
import torch

from openloris_office import digest
from rsvi_patch_data import encode_patches
from train_uncertainty import LocationScale, ROOT, predict_covariance


def frozen_models():
    config=json.loads(Path("results/stage3_paired_timing/config.json").read_text())
    selection=json.loads(Path("outputs/stage3-uncertainty-pose/selection.json").read_text())
    models=[]
    for seed in (47,89,131):
        epoch=selection[str(seed)]
        path=ROOT/f"seed{seed}/epoch-{epoch:02d}.pt"
        assert digest(path)==config["weights"][f"seed{seed}-epoch{epoch:02d}"]
        state=torch.load(path,map_location="cpu",weights_only=False)
        assert state["config"]["train"]==[1,2,3] and state["config"]["validation"]==[4,5]
        model=LocationScale().to(device="cuda",memory_format=torch.channels_last).eval()
        model.load_state_dict(state["model"])
        models.append(model)
    return models,config["weights"]


@torch.inference_mode()
def predict(models,images,p,q,jac):
    if len(p)==0:
        return np.empty((0,2),np.float32),np.empty((0,2,2),np.float32)
    patch=torch.from_numpy(encode_patches(images,(p,q),jac)).cuda()
    aff=torch.from_numpy(jac.astype(np.float32)).cuda()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        outputs=[predict_covariance(model(patch,aff)) for model in models]
    shifts=np.stack([d.cpu().numpy() for d,_ in outputs])
    delta=shifts.mean(0)
    centered=shifts-delta
    cov=np.mean([c.cpu().numpy() for _,c in outputs],0)+np.einsum("sni,snj->nij",centered,centered)/len(outputs)
    assert np.isfinite(delta).all() and (np.linalg.eigvalsh(cov)>0).all()
    return delta,cov
