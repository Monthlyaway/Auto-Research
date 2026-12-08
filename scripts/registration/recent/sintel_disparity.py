"""Transfer the frozen projective disparity candidates to the two Sintel renders."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from ca_depth import WEIGHTS
from confirmation import write_rows
from flow_baselines import predictor
from movi_transfer import load_model
from sintel_evaluate import rows
from sintel_geometry import paired_frames, X, Y, XY
from tum_disparity_cache import camera_inputs


def run(a):
    runs=Path("outputs/movi-disparity-models")
    original=runs/(runs/"selected.txt").read_text().strip()
    global_run=Path("outputs/movi-disparity-global/disparity_global-23")
    models={p.name:load_model(p,"cuda") for p in (original,global_run)}
    cfg=dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), smoke=a.smoke,
             source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
             inputs_sha=sha256(Path(camera_inputs.__code__.co_filename).read_bytes()).hexdigest(),
             weights={p.name:sha256((p/"best.pt").read_bytes()).hexdigest() for p in (original,global_run)},
             manifests={k:json.loads((a.data/k/"manifest.json").read_text()) for k in ("images","flow","geometry")})
    a.output.mkdir(exist_ok=True,parents=True)
    meta=a.output/"config.json"
    if meta.exists() and json.loads(meta.read_text())!=cfg:
        raise ValueError(meta)
    meta.write_text(json.dumps(cfg,indent=2)+"\n")
    sea=predictor("sea_uncertainty")
    proc=AutoImageProcessor.from_pretrained(WEIGHTS,local_files_only=True,use_fast=False)
    depth=AutoModelForDepthEstimation.from_pretrained(WEIGHTS,local_files_only=True).cuda().eval()

    def apply(images):
        tic=perf_counter()
        f,rd,rp,anchor,fail=camera_inputs(images,sea,proc,depth,points=XY,x=X,y=Y)
        x,d,p=[torch.from_numpy(v)[None].cuda() for v in (f,rd,rp)]
        torch.cuda.synchronize()
        front=(perf_counter()-tic)*1000
        def grid(v):
            return v.reshape(2,-1).T
        preds={"disparity":(grid(anchor),front,fail),
               "dense_replay":(grid(anchor+rd),front,False),
               "plane_replay":(grid(anchor+rp),front,False)}
        for label,m in models.items():
            tic=perf_counter()
            result=m(x,d,p)[0].cpu().numpy()
            preds[label]=(grid(anchor+result),front+(perf_counter()-tic)*1000,fail)
        return preds
    # Reuse the identical clean/final support, vector-change and EPE code.
    a.depth="z"
    a.model="disparity"
    for seq,files in paired_frames(a.data):
        dest=a.output/(seq+".csv")
        if not dest.exists():
            write_rows(dest,rows(a,seq,files,apply))
        print(seq,flush=True)
        if a.smoke:
            break


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data/sintel"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(p.parse_args())
