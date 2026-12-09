"""Train a sparse conditional location and covariance model on TUM train recordings."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from openloris_office import digest, freeze
from rsvi_patch_student import PatchStudent, atomic_save, read_training, write_curves

ROOT = Path("outputs/stage3-uncertainty")
SEEDS = (47, 89, 131)


class LocationScale(PatchStudent):
    def __init__(self):
        super().__init__()
        self.readout[-1] = nn.Linear(96, 6)

    def forward(self, patch, jac):
        n = len(patch)
        x = patch.float().reshape(2*n, 2, 24, 24)/255
        x = (x-x.mean((-2,-1), keepdim=True))/(x.std((-2,-1), keepdim=True, unbiased=False)+.05)
        h = self.encoder(x.contiguous(memory_format=torch.channels_last)).reshape(n,2,32,6,6)
        left, right = h.unbind(1)
        h = self.joint(torch.cat((left,right,left-right,left*right),1))
        out = self.readout(torch.cat((h,torch.asinh(jac.reshape(n,4))),1)).float()
        delta = 5*torch.tanh(out[:,:2])
        scale = .05 + F.softplus(out[:,3:5].clamp(-9,9))
        correlation = .95*torch.tanh(out[:,5])
        return delta, out[:,2], scale, correlation


def objective(prediction, target, good):
    delta, logits, scale, rho = prediction
    u, v = ((delta-target)/scale).unbind(1)
    det = 1-rho.square()
    mahalanobis = (u.square()-2*rho*u*v+v.square()).clamp_min(0)/det
    # Bivariate Student-t with three degrees of freedom. Constants cancel in training.
    likelihood = (scale.log().sum(1)+.5*det.log()+2.5*torch.log1p(mahalanobis/3))
    localization = (likelihood*good).sum()/good.sum().clamp_min(1)
    probability = F.binary_cross_entropy_with_logits(logits, good.float())
    return localization, probability


def predict_covariance(prediction):
    delta, logits, s, rho = prediction
    sx, sy = s.unbind(1)
    cross = rho*sx*sy
    cov = torch.stack((sx.square(),cross,cross,sy.square()),1).reshape(-1,2,2)
    # Expected inlier precision, with a finite floor for every proposal.
    return delta, cov/logits.sigmoid().clamp_min(.05)[:,None,None]


def train(a):
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs, identity = read_training(a)
    patches, jac, labels, gate = inputs
    n = len(labels)
    epochs = 2 if a.smoke else 30
    out = a.output/f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    model = LocationScale().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    generator = torch.Generator(device=device).manual_seed(a.seed+183)
    config = dict(seed=a.seed, epochs=epochs, batch=512, examples=n, positives=int(gate.sum()),
                  input_sha=identity, source=digest(Path(__file__)),
                  input_code=digest(Path(read_training.__code__.co_filename)),
                  train=[1] if a.smoke else [1,2,3], validation=[4,5], test=[6,7,8,9,10],
                  selection="maximize mean validation recording/stride pose AUC5 over epochs 5,10,15,20,25,30; earliest tie",
                  estimator="raw five-point start; all corrected targets, zero source covariance, normalized learned target covariance",
                  parameters=sum(p.numel() for p in model.parameters()), torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), precision="autocast bfloat16, fp32 likelihood",
                  optimizer="AdamW lr=.001 wd=.01 cosine; natural-prior BCE + conditional Student-t df=3")
    freeze(out/"config.json",config)
    curves = []
    previous = sorted(out.glob("epoch-??.pt"))
    if previous:
        state = torch.load(previous[-1],map_location="cpu",weights_only=False)
        assert state["config"] == config
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["permutation_rng"])
        curves = state["curves"]
        write_curves(out/"curves.csv",curves)
    for epoch in range(len(curves)+1,epochs+1):
        tic = perf_counter()
        sums = torch.zeros(3,device=device,dtype=torch.float64)
        lr = optimizer.param_groups[0]["lr"]
        for idx in torch.randperm(n,generator=generator,device=device).split(512):
            with torch.autocast(device,dtype=torch.bfloat16):
                prediction = model(patches[idx],jac[idx])
            loc,prob = objective(prediction,labels[idx],gate[idx])
            optimizer.zero_grad(set_to_none=True)
            (loc+prob).backward()
            optimizer.step()
            with torch.no_grad():
                epe = (torch.linalg.vector_norm(prediction[0]-labels[idx],dim=1)*gate[idx]).sum()
                sums += torch.stack((loc*gate[idx].sum(),prob*len(idx),epe)).double()
        nll,bce,epe = sums.tolist()
        row = dict(epoch=epoch,lr=lr,conditional_nll=nll/config["positives"],bce=bce/n,
                   accepted_epe=epe/config["positives"],seconds=perf_counter()-tic)
        assert all(math.isfinite(x) for x in row.values())
        curves.append(row)
        scheduler.step()
        atomic_save(out/f"epoch-{epoch:02d}.pt",dict(config=config,model=model.state_dict(),
                    optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                    permutation_rng=generator.get_state(),curves=curves))
        write_curves(out/"curves.csv",curves)
        print(a.seed,json.dumps(row),flush=True)
    (out/"complete").write_text(f"{epochs}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--input",type=Path,default=Path("outputs/rsvi-student-input"))
    p.add_argument("--teacher",type=Path,default=Path("outputs/rsvi-target-swap"))
    p.add_argument("--output",type=Path,default=ROOT)
    torch.set_num_threads(2)
    train(p.parse_args())
