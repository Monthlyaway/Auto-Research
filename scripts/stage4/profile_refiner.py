"""Replay actual ordered batches in isolation from the production checkpoint and cursor."""
import argparse
from contextlib import contextmanager, ExitStack
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
from time import perf_counter, sleep
from unittest.mock import patch

import cv2
import numpy as np
import torch

import slim_refiner as base
from slim_plan import STORE, PLAN, save_json
from train_uncertainty import objective
from rsvi_patch_student import atomic_save

ROOT = Path("outputs/stage4-train-profile").resolve()
SOURCE = ROOT/"step-3200.pt"
REMOTE = STORE/"profile-3200"
CACHE = STORE/"features/c5cc9b9fff1d797fef3a"
WARM = 8
STEPS = 96
BATCH = 6


def filehash(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def jsonl(path, value):
    with path.open("a") as f:
        f.write(json.dumps(value, allow_nan=False)+"\n")


class Meter:
    def __init__(self):
        self.times = Counter()

    @contextmanager
    def span(self, name):
        t = perf_counter()
        yield
        self.times[name] += perf_counter()-t


def source_paths(row):
    image, depth = row[:2]
    return (base.output_path(image), STORE/"depth"/depth, (CACHE/image).with_suffix(".npz"))


def plan():
    dst = ROOT/"manifest.json"
    if dst.exists():
        return json.loads(dst.read_text())
    images = json.loads((PLAN/"images.json").read_text())
    train = np.load(PLAN/"train.npy",mmap_mode="r")
    startup = json.loads((PLAN/"startup-order.json").read_text())["first_batch_original_positions"]
    order = np.r_[startup,np.delete(np.arange(train.shape[1]),startup)]
    ckpt = torch.load(SOURCE,map_location="cpu",weights_only=False)
    assert ckpt["progress"][:3] == (0,19200,3200)
    assert sha256(train[0,order].tobytes()).hexdigest() == ckpt["config"]["startup"]["actual_epoch1_sha256"]
    uses = order[19200:19200+STEPS*BATCH]
    draws = [dict(ids=train[0,r].tolist(),seed=int(66+r)) for r in uses]
    val = np.load(PLAN/"validation.npy")
    scenes = np.array([images[a][0].split("/")[0] for a,b in val])
    # Entire real training window is contiguous. The validation cost probe spans all 16 scenes.
    vi = np.concatenate([np.random.default_rng(66).choice(np.flatnonzero(scenes==s),6,replace=False)
                         for s in sorted(set(scenes))]).tolist()
    vals = [dict(index=i,ids=val[i].tolist(),seed=76701+i) for i in vi]
    exists = {}
    for item in draws+vals:
        for idx in item["ids"]:
            imp, dp, fp = source_paths(images[idx])
            if str(idx) not in exists:
                exists[str(idx)] = dict(image=imp.is_file(),depth=dp.is_file(),feature=fp.is_file())
    result = dict(draws=draws,validation=vals,assets=exists,checkpoint=filehash(SOURCE),warm=WARM,
                  scenes=len({images[j][0].split("/")[0] for d in draws for j in d["ids"]}),
                  cache=str(CACHE),git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    save_json(dst,result)
    return result


class WaitSampler:
    def __init__(self):
        self.end = threading.Event()
        self.polls = self.blocked = 0
        self.waits = Counter()
        self.thread = threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def run(self):
        while not self.end.is_set():
            state = Path("/proc/thread-self/stat")  # main thread lives at /proc/<pid>/stat
            fields = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()
            self.polls += 1
            if fields[0]=="D":
                self.blocked += 1
                self.waits[Path(f"/proc/{os.getpid()}/wchan").read_text().strip()] += 1
            self.end.wait(.025)

    def finish(self):
        self.end.set()
        self.thread.join()
        return dict(polls=self.polls,main_d_polls=self.blocked,wchan=dict(self.waits))


class OriginalReader:
    def __init__(self, data, manifest, arm, meter):
        self.data, self.meter = data, meter
        self.features = {data.images[int(i)][0]:v["feature"] for i,v in manifest["assets"].items()}
        self.shadow = REMOTE/arm/"features"
        self.mode = arm

    def install(self, stack):
        original = self.data.parent.features
        def features(image,name):
            with self.meter.span("features_read_extract_h2d"):
                return original(image,name)
        def path(name):
            shared=(CACHE/name).with_suffix(".npz")
            private=(self.shadow/name).with_suffix(".npz")
            return shared if self.features[name] else private
        stack.enter_context(patch.object(self.data.parent,"cache_path",path))
        stack.enter_context(patch.object(self.data.parent,"features",features))
        for owner,attr,tag in ((base,"read_view","view_read_decode_depth_h2d"),(base,"encode_patches","patch_cpu"),
                               (base,"WARP","warp_host"),(self.data.parent,"match_cached","frozen_match_inclusive")):
            func=getattr(owner,attr)
            def timed(*args,_fn=func,_tag=tag,**kwargs):
                with self.meter.span(_tag):
                    return _fn(*args,**kwargs)
            stack.enter_context(patch.object(owner,attr,timed))

    def prefetch(self, items, training):
        pass

    def pair(self,item,training):
        return self.data.pair(item["ids"],item["seed"],training)


def validate(reader, net, items, folder):
    meter = reader.meter
    times=[]
    net.eval()
    for i,item in enumerate(items):
        start=perf_counter()
        reader.prefetch(items[i:i+12],False)
        with torch.no_grad():
            s=reader.pair(item,False)
            p,q=s["p"],s["q"]
            error=90.
            if len(p)>=7:
                delta,cov=base.predict_covariance(base.predict(net,s))
                seed=item["seed"]
                order=np.random.RandomState(seed).permutation(len(p))
                ks=s["K"]
                cv2.setRNGSeed(seed)
                try:
                    pose=base.estimate_pose_cv2_ransac(p[order],q[order],*ks,.5/sum(np.abs(k[:2,:2]).mean() for k in ks))
                except (cv2.error,AssertionError):
                    pose=None
                if pose is not None:
                    inv=[np.linalg.inv(k[:2,:2]) for k in ks]
                    rays=[np.column_stack(((xy-k[:2,2])@ki.T,np.ones(len(p)))) for xy,k,ki in zip((p,q+delta.cpu().numpy()),ks,inv)]
                    r,t=base.central((pose[0],pose[1][:,0]),*rays,inv,cov.cpu().numpy().astype(float))
                    angle=max(base.compute_pose_error(s["T"][:3,:3],s["T"][:3,3],r,t))
                    error=float(angle) if np.isfinite(angle) else 90.
            save_json(folder/f"val-{i:03}.json",dict(index=item["index"],error=error,n=len(p)))
            torch.cuda.synchronize()
        times.append(perf_counter()-start)
    return times


def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(66)
    m=plan()
    data=base.Examples()
    assert data.parent.cache == CACHE
    folder=ROOT/args.name
    folder.mkdir(parents=True,exist_ok=False)
    REMOTE.mkdir(parents=True,exist_ok=True)
    ckpt=torch.load(SOURCE,map_location="cpu",weights_only=False)
    net=base.LocationScale().cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(ckpt["model"])
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    opt.load_state_dict(ckpt["optimizer"])
    meter=Meter()
    if args.mode=="original":
        reader=OriginalReader(data,m,args.name,meter)
    else:
        from profile_nvme import RollingReader
        reader=RollingReader(data,m,args.name,meter)
    draws=m["draws"]
    rec=[]
    with ExitStack() as stack:
        reader.install(stack)
        sampler=None
        for step in range(STEPS):
            if step==WARM:
                sampler=WaitSampler()
            meter.times.clear()
            start=perf_counter()
            begin=step*BATCH
            reader.prefetch(draws[begin:begin+BATCH*3],True)
            lr=.001*min(1.,.01+.99*(3200+step)*BATCH/18400)
            opt.param_groups[0]["lr"]=lr
            opt.zero_grad(set_to_none=True)
            losses=[]; counts=[]
            for item in draws[begin:begin+BATCH]:
                with meter.span("sample_inclusive"):
                    sample=reader.pair(item,True)
                known=sample["known"]
                if not known.any():
                    losses.append(None); counts.append(0);continue
                with meter.span("forward_loss_backward"):
                    pred=base.predict(net,sample)
                    good=sample["good"][known]
                    loc,gate=objective(tuple(v[known] for v in pred),sample["target"][known],good)
                    loss=loc+gate
                    if not loss.isfinite():
                        raise FloatingPointError("training loss")
                    (loss/BATCH).backward()
                    # Same synchronizations for bookkeeping as the original trainer.
                    losses.append([float(loc.detach()),float(gate.detach())])
                    counts.append([int(known.sum()),int(good.sum())])
            with meter.span("optimizer_sync"):
                torch.nn.utils.clip_grad_norm_(net.parameters(),.8,error_if_nonfinite=True)
                opt.step()
                torch.cuda.synchronize()
            checkpoint_seconds=0.
            if (step+3201)%50==0:
                cp=perf_counter()
                dst=REMOTE/(args.name+"-last.pt")
                atomic_save(dst,dict(config=ckpt["config"],model=net.state_dict(),optimizer=opt.state_dict(),
                                     progress=(0,19200+begin+BATCH,3201+step),curves=[],totals=ckpt["totals"]))
                checkpoint_seconds=perf_counter()-cp
            record=dict(step=step+1,seconds=perf_counter()-start,stages=dict(meter.times),checkpoint_seconds=checkpoint_seconds,
                        losses=losses,counts=counts)
            jsonl(folder/"steps.jsonl",record);rec.append(record)
            if (step+1)%16==0:print(args.name,step+1,"steps",flush=True)
        waits=sampler.finish()
        atomic_save(folder/"final.pt",dict(model=net.state_dict(),optimizer=opt.state_dict()))
        val=validate(reader,net,m["validation"],folder) if not args.no_validation else []
    stats={}
    if hasattr(reader,"stats"):
        stats=reader.stats
    save_json(folder/"summary.json",dict(mode=args.mode,arm=args.name,steps=STEPS,warmup=WARM,waits=waits,
              validation_seconds=val,io=stats,checkpoint_sha256=m["checkpoint"],
              end_to_end_samples_per_second=(STEPS-WARM)*BATCH/sum(r["seconds"] for r in rec[WARM:])))
    print("complete",args.name,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("original","nvme"),required=True)
    parser.add_argument("--name",required=True)
    parser.add_argument("--no-validation",action="store_true")
    run(parser.parse_args())
