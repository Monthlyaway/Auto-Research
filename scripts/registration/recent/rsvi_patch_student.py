"""Distill target localization and hard-correspondence rejection into a sparse patch model."""
import argparse
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class PatchStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Conv2d(2,16,3,stride=2,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv2d(16,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
            nn.Conv2d(24,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU())
        self.joint=nn.Sequential(nn.Conv2d(128,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.Flatten())
        self.readout=nn.Sequential(nn.Linear(32*6*6+4,96),nn.SiLU(),nn.Linear(96,3))

    def forward(self,patch,jac):
        n=len(patch)
        x=patch.float().reshape(n*2,2,24,24)/255.
        x=(x-x.mean(dim=(-2,-1),keepdim=True))/(x.std(dim=(-2,-1),keepdim=True,unbiased=False)+.05)
        h=self.encoder(x.contiguous(memory_format=torch.channels_last)).reshape(n,2,32,6,6)
        left,right=h[:,0],h[:,1]
        joint=self.joint(torch.cat((left,right,left-right,left*right),dim=1))
        output=self.readout(torch.cat((joint,torch.asinh(jac.reshape(-1,4))),dim=1)).float()
        return 5*torch.tanh(output[:,:2]),output[:,2]


def atomic_save(path,obj):
    tmp=path.with_suffix(".partial")
    torch.save(obj,tmp)
    os.replace(tmp,path)


def read_training(a):
    chunks={k:[] for k in ("patches","jac","delta","gate")}
    identity=sha256()
    scenes=(1,) if a.smoke else (1,2,3)
    for seq in scenes:
        for gap in ((10,) if a.smoke else (10,20)):
            tag=f"seq{seq}/cam1/stride{gap}"
            cfg=json.loads((a.input/tag/"config.json").read_text())
            teacher=json.loads((a.teacher/tag/"config.json").read_text())
            assert cfg["extractor"]==teacher["sparse"]
            identity.update(json.dumps([cfg,teacher],sort_keys=True).encode())
            for i,ids in enumerate(cfg["extractor"]["pairs"][:3] if a.smoke else cfg["extractor"]["pairs"]):
                files=[root/tag/f"{i:03d}.npz" for root in (a.input,a.teacher)]
                with np.load(files[0]) as sparse,np.load(files[1]) as dense:
                    assert list(sparse["ids"])==list(dense["ids"])==ids
                    np.testing.assert_array_equal(sparse["xy"],dense["sparse_original"])
                    delta=(dense["sparse_target"]-sparse["xy"][:,2:])*cfg["focal"]
                    gate=(np.linalg.norm(delta,axis=1)<=5)&(dense["sparse_overlap"]>=.5)
                    values=(sparse["patches"],sparse["jac"],delta.astype(np.float32),gate)
                    for key,value in zip(chunks,values,strict=True):
                        assert np.isfinite(value).all()
                        chunks[key].append(value)
                        identity.update(value.tobytes())
    tensors=[torch.from_numpy(np.concatenate(values)).cuda() for values in chunks.values()]
    return tensors,identity.hexdigest()


def write_curves(path,curves):
    tmp=path.with_suffix(".partial")
    with tmp.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=curves[0])
        writer.writeheader()
        writer.writerows(curves)
    tmp.replace(path)


def train(a):
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    (patches,jac,labels,gate),content_sha=read_training(a)
    n=len(gate)
    npos=int(gate.sum())
    assert 0<npos<n
    epochs=2 if a.smoke else 30
    batch=512
    model=PatchStudent().to(device="cuda",memory_format=torch.channels_last)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs)
    rng=torch.Generator(device="cuda").manual_seed(a.seed+183)
    out=a.output/f"seed{a.seed}"
    out.mkdir(parents=True,exist_ok=True)
    params=dict(seed=a.seed,epochs=epochs,batch=batch,input_sha=content_sha,examples=n,positives=npos,
                train_recordings=[1] if a.smoke else [1,2,3],validation_recordings=[4,5],test_recordings=[6,7,8,9,10],
                smoke=a.smoke,source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(),weights=sum(p.numel() for p in model.parameters()),optimizer="AdamW",
                weight_decay=.01,lr=.001,lr_schedule="cosine",precision="bf16 convolutions, fp32 loss",deterministic=True)
    config=out/"config.json"
    if config.exists() and json.loads(config.read_text())!=params:raise ValueError(config)
    config.write_text(json.dumps(params,indent=2)+"\n")
    previous=sorted(out.glob("epoch-??.pt"))
    curves=[]
    if previous:
        state=torch.load(previous[-1],map_location="cpu",weights_only=False)
        assert state["params"]==params
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        rng.set_state(state["permutation_rng"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        curves=state["curves"]
        assert len(curves)==state["epoch"]
        write_curves(out/"curves.csv",curves)
    for epoch in range(len(curves)+1,epochs+1):
        model.train()
        order=torch.randperm(n,generator=rng,device="cuda")
        sums=torch.zeros(7,device="cuda",dtype=torch.float64)
        tic=perf_counter()
        lr=optimizer.param_groups[0]["lr"]
        for idx in order.split(batch):
            good=gate[idx]
            target=labels[idx]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                delta,logits=model(patches[idx],jac[idx])
            gap=F.smooth_l1_loss(delta,target,reduction="none",beta=1.).mean(dim=1)
            regression=(gap*good).sum()/good.sum().clamp_min(1)
            weights=torch.where(good,.5*n/npos,.5*n/(n-npos))
            classification=(F.binary_cross_entropy_with_logits(logits,good.float(),reduction="none")*weights).mean()
            loss=regression+classification
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                pred=logits>=0
                sums+=torch.stack((regression*len(idx),classification*len(idx),(pred&good).sum(),((~pred)&(~good)).sum(),
                    (torch.linalg.vector_norm(delta-target,dim=1)*good).sum(),good.sum(),(~good).sum())).double()
        torch.cuda.synchronize()
        reg,cls,tp,tn,epe,pos,neg=sums.cpu().tolist()
        if not all(math.isfinite(v) for v in (reg,cls,epe)):raise FloatingPointError(epoch)
        scheduler.step()
        curves.append(dict(epoch=epoch,lr=lr,loss=reg/n+cls/n,regression=reg/n,classification=cls/n,
                    accepted_epe=epe/pos,positive_recall=tp/pos,negative_recall=tn/neg,seconds=perf_counter()-tic))
        atomic_save(out/f"epoch-{epoch:02d}.pt",dict(params=params,epoch=epoch,model=model.state_dict(),
                    optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),curves=curves,
                    permutation_rng=rng.get_state(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
        write_curves(out/"curves.csv",curves)
        print(a.seed,epoch,round(curves[-1]["loss"],4),round(epe/pos,4),round(curves[-1]["seconds"],2),flush=True)
    (out/"complete").write_text(str(epochs)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",required=True,type=int)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--input",type=Path,default=Path("outputs/rsvi-student-input"))
    p.add_argument("--teacher",type=Path,default=Path("outputs/rsvi-target-swap"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-student-train"))
    a=p.parse_args()
    torch.set_num_threads(2)
    train(a)
