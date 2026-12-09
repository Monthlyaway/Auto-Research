"""Distill local displacement, acceptability and precision at pixel-centered XFeat proposals."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from openloris_office import digest, freeze
from rsvi_patch_student import atomic_save, write_curves
from train_uncertainty import objective
from xfeat_data import ROOT

TRAIN=Path("outputs/stage3-xfeat-student")
SEEDS=(47,89,131)


class LocalCorrelation(nn.Module):
    """Match native-scale patches on a two-pixel grid, then estimate subpixel residuals."""
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(1,16,5,stride=2,padding=2),nn.GroupNorm(4,16),nn.SiLU(),
                                   nn.Conv2d(16,24,3,padding=1),nn.GroupNorm(4,24),nn.SiLU())
        self.context=nn.Sequential(nn.Conv2d(48,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
                                   nn.AdaptiveAvgPool2d((2,2)),nn.Flatten())
        grid=torch.arange(-2,3)
        y,x=torch.meshgrid(grid,grid,indexing="ij")
        self.register_buffer("offsets",2*torch.stack((x,y),-1).reshape(25,2).float())
        self.readout=nn.Sequential(nn.Linear(25+96,80),nn.SiLU(),nn.Linear(80,31))

    def forward(self,patch):
        n=len(patch)
        x=patch[:,[0,2]].float().reshape(n*2,1,24,24)/255
        x=(x-x.mean((-2,-1),keepdim=True))/(x.std((-2,-1),keepdim=True,unbiased=False)+.05)
        left,right=self.encoder(x.contiguous(memory_format=torch.channels_last)).reshape(n,2,24,12,12).unbind(1)
        a,b=[F.normalize(v.float(),dim=1) for v in (left,right)]
        src=a[:,:,3:9,3:9]
        scores=torch.stack([(src*b[:,:,3+dy:9+dy,3+dx:9+dx]).sum(1).mean((-2,-1))
                            for dy in range(-2,3) for dx in range(-2,3)],dim=1)
        ctx=self.context(torch.cat((left,right),1))
        out=self.readout(torch.cat((ctx,scores),1)).float()
        grid_logits=out[:,:25]+12*scores
        delta=grid_logits.softmax(1)@self.offsets + 1.5*torch.tanh(out[:,25:27])
        scale=.05+F.softplus(out[:,28:30].clamp(-9,9))
        return (delta.float(),out[:,27],scale,.95*torch.tanh(out[:,30])),grid_logits


def examples(smoke):
    identity=sha256()
    patches,targets,gates=[],[],[]
    for seq in ((1,) if smoke else (1,2,3)):
        for gap in ((10,) if smoke else (10,20)):
            cell=ROOT/f"seq{seq}/cam1/stride{gap}"
            config=json.loads((cell/"config.json").read_text())
            assert int((cell/"complete").read_text())==len(config["pairs"])==100 and config["teacher"]
            identity.update((cell/"config.json").read_bytes())
            for i,ids in enumerate(config["pairs"][:3] if smoke else config["pairs"]):
                with np.load(cell/f"{i:03d}.npz") as z:
                    assert z["ids"].tolist()==ids
                    d=z["target"]-z["q"]
                    ok=(z["overlap"]>=.5)&(np.linalg.norm(d,axis=1)<=5)
                    patches.append(z["patches"]); targets.append(d); gates.append(ok)
                    for v in (patches[-1],d,ok):identity.update(v.tobytes())
    return [torch.from_numpy(np.concatenate(v)).cuda() for v in (patches,targets,gates)],identity.hexdigest()


def train(args):
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    model=LocalCorrelation().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    epochs=2 if args.smoke else 30
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    rng=torch.Generator(device="cuda").manual_seed(args.seed+183)
    (patches,targets,good),identity=examples(args.smoke)
    positives=int(good.sum())
    dest=(TRAIN if not args.smoke else TRAIN.with_name(TRAIN.name+"-smoke"))/f"seed{args.seed}"
    dest.mkdir(parents=True,exist_ok=True)
    cfg=dict(seed=args.seed,train=[1] if args.smoke else [1,2,3],validation=[4,5],test=list(range(6,11)),
             epochs=epochs,selection="maximum mean validation recording/stride AUC5 at epochs 5,10,15,20,25,30; earliest tie",
             decode="predict displacement and covariance, retain sigmoid(logit)>=.5, minimum 12 else raw points with identity target covariance",
             loss="conditional Student-t NLL + equal-class BCE + 0.25 * nearest-grid cross entropy",
             examples=len(good),positives=positives,input_sha=identity,source=digest(Path(__file__)),
             objective_source=digest(Path(objective.__code__.co_filename)),batch=256,adamw_lr=.001,weight_decay=.01,
             gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),parameters=sum(p.numel() for p in model.parameters()))
    freeze(dest/"config.json",cfg)
    curves=[]
    previous=sorted(dest.glob("epoch-??.pt"))
    if previous:
        state=torch.load(previous[-1],map_location="cpu",weights_only=False)
        assert state["config"]==cfg
        model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"]);rng.set_state(state["rng"])
        curves=state["curves"]
        write_curves(dest/"curves.csv",curves)
    for epoch in range(len(curves)+1,epochs+1):
        tic=perf_counter()
        sums=torch.zeros(4,dtype=torch.float64,device="cuda")
        for idx in torch.randperm(len(good),generator=rng,device="cuda").split(256):
            ok,d=good[idx],targets[idx]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred,logits=model(patches[idx])
            nll,_=objective(pred,d,ok)
            weights=torch.where(ok,.5*len(good)/positives,.5*len(good)/(len(good)-positives))
            gate=F.binary_cross_entropy_with_logits(pred[1],ok.float(),weight=weights)
            grid_ids=(d[:,None]-model.offsets[None]).square().sum(2).argmin(1)
            grid=(F.cross_entropy(logits,grid_ids,reduction="none")*ok).sum()/ok.sum().clamp_min(1)
            loss=nll+gate+.25*grid
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                epe=(torch.linalg.vector_norm(pred[0]-d,dim=1)*ok).sum()
                sums+=torch.stack((nll*ok.sum(),gate*len(ok),grid*ok.sum(),epe)).double()
        nll,gate,grid,epe=sums.tolist()
        row=dict(epoch=epoch,nll=nll/positives,gate_bce=gate/len(good),grid_ce=grid/positives,epe=epe/positives,
                 lr=opt.param_groups[0]["lr"],seconds=perf_counter()-tic)
        assert np.isfinite(list(row.values())).all()
        curves.append(row);sched.step()
        atomic_save(dest/f"epoch-{epoch:02d}.pt",dict(config=cfg,model=model.state_dict(),optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),rng=rng.get_state(),curves=curves))
        write_curves(dest/"curves.csv",curves)
        print(args.seed,epoch,row,flush=True)
    (dest/"complete").write_text(f"{epochs}\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=SEEDS,required=True)
    parser.add_argument("--smoke",action="store_true")
    torch.set_num_threads(2)
    train(parser.parse_args())
