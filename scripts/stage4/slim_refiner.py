"""Train and select the sparse affine-patch refiner on the complete frozen SLiM schedule."""
import json
from pathlib import Path
import runpy
import socket
import subprocess
import time

import cv2
import h5py
import numpy as np
import torch

from slim_plan import PLAN, STORE, save_json
from slim_images import output_path
from openloris_office import digest, freeze
from rsvi_patch_data import encode_patches
from rsvi_patch_student import atomic_save
from train_uncertainty import LocationScale, objective, predict_covariance
from mega_uncertainty import central
from mega_pose import compute_pose_error, estimate_pose_cv2_ransac
from rsvi_pose_report import auc
from loma_gray import GrayLoMa
from slim_feature_cache import CachedGrayLoMa

OUT = STORE / "refiner-affineloma-seed66"
SOURCE = Path("artifacts/recent/SLiM/source")
WARP = runpy.run_path(str(SOURCE / "src/utils/geometry.py"))["warp_kpts"]
BATCH = 6
BUDGET = 500
SEED = 66


def wait_for(path):
    if path.is_file():
        return
    print("waiting for scheduled asset", path, flush=True)
    while not path.is_file():
        time.sleep(10)


def read_view(row, depth):
    path, depth_key, K, T = row
    image_file = output_path(path)
    wait_for(image_file)
    with np.load(image_file, allow_pickle=False) as z:
        gray = cv2.imdecode(z["png"], cv2.IMREAD_GRAYSCALE)
        original_hw = z["hw"]
    h,w = gray.shape
    scale = original_hw[::-1] / np.array([w,h])
    assert max(h,w)==1024
    padded = cv2.copyMakeBorder(gray, 0, 1024-h, 0, 1024-w, cv2.BORDER_CONSTANT, value=0)
    d = None
    if depth:
        dfile = STORE / "depth" / depth_key
        wait_for(dfile)
        with h5py.File(dfile, "r") as hf:
            d = torch.from_numpy(hf["depth"][:]).float().cuda()[None]
        assert min(d.shape[-2:])>0 and max(d.shape[-2:])<=2000
    return padded, np.array([w,h]), scale, np.asarray(K), np.asarray(T), d


class Examples:
    def __init__(self):
        self.images = json.loads((PLAN/"images.json").read_text())
        torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
        self.parent = CachedGrayLoMa().eval().requires_grad_(False)

    @torch.no_grad()
    def pair(self, ids, seed, training):
        a,b = (read_view(self.images[int(i)], training) for i in ids)
        torch.manual_seed(seed)
        p,q,jac = self.parent.match_cached((a[0],b[0]),[self.images[int(i)][0] for i in ids])
        valid = np.isfinite(jac).all((1,2))
        for points,view in zip((p,q),(a,b),strict=True):
            valid &= ((points>=0)&(points<view[1])).all(1)
        idx = np.flatnonzero(valid)
        if len(idx)>BUDGET:
            idx=np.sort(np.random.default_rng(seed+557).choice(idx,BUDGET,replace=False))
        p,q,jac = [v[idx].astype(np.float32) for v in (p,q,jac)]
        patches = np.concatenate([encode_patches((a[0],b[0]),(p[s:s+256],q[s:s+256]),jac[s:s+256])
                                  for s in range(0,len(p),256)]) if len(p) else np.empty((0,4,24,24),np.uint8)
        T = b[4] @ np.linalg.inv(a[4])
        Ks = [np.diag([1/v[2][0],1/v[2][1],1.]) @ v[3] for v in (a,b)]
        result = dict(p=p,q=q,patch=torch.from_numpy(patches).cuda(),
                      jac=torch.from_numpy(jac).cuda(),K=Ks,T=T)
        if training:
            def batch(v):
                return torch.as_tensor(v,device="cuda",dtype=torch.float32)[None]
            # Official warp in original pixel coordinates, remove padded image region before supervision.
            if len(p):
                valid,gt = WARP(batch(p*a[2]),a[5],b[5],batch(T),batch(a[3]),batch(b[3]))
                delta = gt[0]/batch(b[2])[0] - batch(q)[0]
                valid = valid[0] & torch.isfinite(delta).all(1)
                good = valid & (delta.norm(dim=1)<=5)
                result.update(target=delta.nan_to_num().clamp(-10000,10000),known=valid,good=good)
            else:
                result.update(known=torch.empty(0,dtype=torch.bool,device="cuda"))
        return result


def predict(model, sample):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return model(sample["patch"], sample["jac"])


@torch.no_grad()
def validation(epoch, model, data, pairs):
    root = OUT / f"val-{epoch:02d}"
    root.mkdir(exist_ok=True)
    model.eval()
    errors = []
    for i,ids in enumerate(pairs):
        dst = root/f"{i:04d}.json"
        if not dst.exists():
            sample = data.pair(ids,76701+i,False)
            p,q = sample["p"],sample["q"]
            angle,valid = 90.,False
            ks = sample["K"]
            kinv = [np.linalg.inv(k[:2,:2]) for k in ks]
            if len(p)>=7:
                delta,cov = predict_covariance(predict(model,sample))
                order = np.random.RandomState(76701+i).permutation(len(p))
                cv2.setRNGSeed(76701+i)
                th = .5/sum(np.abs(k[:2,:2]).mean() for k in ks)
                try:
                    start=estimate_pose_cv2_ransac(p[order],q[order],*ks,th)
                except (cv2.error,AssertionError):
                    start=None
                if start is not None:
                    rays=[np.column_stack(((pts-k[:2,2])@inv.T,np.ones(len(pts))))
                          for pts,k,inv in zip((p,q+delta.cpu().numpy()),ks,kinv,strict=True)]
                    R,t=central((start[0],start[1][:,0]),*rays,kinv,cov.cpu().numpy().astype(float))
                    T=sample["T"]
                    angle=float(max(compute_pose_error(T[:3,:3],T[:3,3],R,t)))
                    valid=np.isfinite(angle)
                    if not valid:
                        angle=90.
            save_json(dst,dict(ids=ids.tolist(),points=len(p),error=angle,valid=bool(valid)))
        record=json.loads(dst.read_text())
        assert record["ids"]==ids.tolist()
        errors.append(record["error"])
    return {f"auc{k}":float(100*auc(errors,k)) for k in (5,10,20)}


def train():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    train_pairs=np.load(PLAN/"train.npy",mmap_mode="r")
    val_pairs=np.load(PLAN/"validation.npy")
    plan=json.loads((PLAN/"summary.json").read_text())
    assert train_pairs.shape==(19,36800,2) and val_pairs.shape==(4400,2)
    from hashlib import sha256
    assert sha256(train_pairs.tobytes()).hexdigest()==plan["plan_sha256"]
    assert sha256(val_pairs.tobytes()).hexdigest()==plan["validation_sha256"]
    startup=json.loads((PLAN/"startup-order.json").read_text())
    first=startup["first_batch_original_positions"]
    first_epoch_order=np.r_[first,np.delete(np.arange(train_pairs.shape[1]),first)]
    np.testing.assert_array_equal(np.sort(first_epoch_order),np.arange(train_pairs.shape[1]))
    assert sha256(train_pairs[0,first_epoch_order].tobytes()).hexdigest()==startup["actual_epoch1_sha256"]
    cfg=dict(startup=startup,plan=plan["plan_sha256"],validation=plan["validation_sha256"],seed=SEED,parent="frozen AffineLoMa-B",
             model="LocationScale initialized from scratch",train_pairs_per_epoch=36800,epochs=19,microbatch=1,
             accumulation=BATCH,last_batch=2,proposal_budget=BUDGET,sampling="uniform without replacement within valid parent matches",
             chart="SLiM grayscale long side 1024, bottom/right zero padding, native DaD and 784-square DeDoDe descriptor resize from the same grayscale canvas",
             train_target="native Cornell depth with official warp_kpts, no target label for missing/inconsistent depth; positive if <=5 resized px",
             loss="per-pair conditional Student-t df=3 plus natural-prior BCE, summed over six sampled pairs",
             select="largest independent validation Pose AUC@5 after each epoch; earliest tie",
             validation_protocol="raw 500-point OpenCV essential start, 0.5 px at 1024, identical Stage 4 covariance-aware central refit",
             adamw=dict(lr=.001,weight_decay=.01,clip=.8,warmup_samples=18400,milestones=[6,10,14,16],gamma=.5),
             parent_adapter=digest(Path(GrayLoMa.detect_and_describe.__wrapped__.__code__.co_filename)),model_source=digest(Path(LocationScale.forward.__code__.co_filename)),trainer=digest(Path(__file__)),
             supervision=digest(Path(WARP.__code__.co_filename)),frontend_weights={name:digest(Path("checkpoints/modern/hub/checkpoints")/name)
                        for name in ("affine_loma_B.pth","dad.pth","dinov2_vitl14_pretrain.pth")},torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
             feature_cache="lossless per-image native tensors; training and validation only",
             hostname=socket.gethostname(),git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    if (OUT/"config.json").exists():
        stored=json.loads((OUT/"config.json").read_text())
        cfg["git"]=stored["git"]  # unrelated later repository commits do not affect this run
    freeze(OUT/"config.json",cfg)
    model=LocationScale().cuda().to(memory_format=torch.channels_last)
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    data=Examples()
    latest=OUT/"last.pt"
    epoch,cursor,steps,examples,labeled_pairs=0,0,0,0,0
    totals=np.zeros(5,dtype=np.float64)
    curves=[]
    if latest.exists():
        state=torch.load(latest,map_location="cpu",weights_only=False)
        assert state["config"]==cfg
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        epoch,cursor,steps,examples,labeled_pairs=state["progress"]
        totals=state["totals"].copy()
        curves=state["curves"]

    def save():
        state=dict(config=cfg,model=model.state_dict(),optimizer=optim.state_dict(),
                   progress=(epoch,cursor,steps,examples,labeled_pairs),totals=totals,curves=curves)
        atomic_save(latest,state)
        save_json(OUT/"progress.json",dict(epoch_index=epoch,consumed_in_epoch=cursor,optimizer_steps=steps,
                  draws_consumed=examples,supervised_pairs=labeled_pairs,curve=curves))

    save()
    print("full run",OUT,"cursor",epoch,cursor,"GPU",cfg["gpu"],flush=True)
    while epoch<len(train_pairs):
        model.train()
        while cursor<len(train_pairs[epoch]):
            size=min(BATCH,len(train_pairs[epoch])-cursor)
            lr=.001*min(1.,.01+.99*steps*BATCH/18400)*.5**sum(epoch>=m for m in (6,10,14,16))
            for group in optim.param_groups:
                group["lr"]=lr
            optim.zero_grad(set_to_none=True)
            for offset in range(size):
                rank=cursor+offset
                original_rank=int(first_epoch_order[rank]) if epoch==0 else rank
                item=data.pair(train_pairs[epoch,original_rank],SEED+epoch*train_pairs.shape[1]+original_rank,True)
                known=item["known"]
                if not bool(known.any()):
                    continue
                pred=predict(model,item)
                pred=tuple(v[known] for v in pred)
                good=item["good"][known]
                location,gate=objective(pred,item["target"][known],good)
                loss=location+gate
                if not bool(loss.isfinite()):
                    raise FloatingPointError(f"nonfinite loss at {epoch}/{cursor+offset}")
                (loss/size).backward()
                totals+=np.array([float(location.detach()),float(gate.detach()),int(known.sum()),int(good.sum()),1])
                labeled_pairs+=1
            torch.nn.utils.clip_grad_norm_(model.parameters(),.8,error_if_nonfinite=True)
            optim.step()
            cursor+=size
            examples+=size
            steps+=1
            if steps%50==0 or steps==1 or cursor==len(train_pairs[epoch]):
                save()
                print("optimization",steps,"draws",examples,"epoch",epoch+1,"cursor",cursor,"lr",lr,flush=True)
        checkpoint=OUT/f"epoch-{epoch+1:02d}.pt"
        if not checkpoint.exists():
            atomic_save(checkpoint,dict(model=model.state_dict(),epoch=epoch+1,config=cfg))
        scores=validation(epoch+1,model,data,val_pairs)
        curves.append(dict(epoch=epoch+1,optimizer_steps=steps,draws=examples,lr=optim.param_groups[0]["lr"],
              location=totals[0]/max(1,totals[4]),gate_bce=totals[1]/max(1,totals[4]),
              known=int(totals[2]),positives=int(totals[3]),supervised_pairs=int(totals[4]),**scores))
        save_json(OUT/"curves.json",curves)
        chosen=max(curves,key=lambda r:r["auc5"])
        save_json(OUT/"selection.json",dict(epoch=chosen["epoch"],auc5=chosen["auc5"],
                    checkpoint_sha256=digest(OUT/f"epoch-{chosen['epoch']:02d}.pt"),validation=plan["validation_sha256"]))
        epoch+=1
        cursor=0
        totals.fill(0)
        save()
    assert steps==116546 and examples==699200
    (OUT/"complete").write_text(f"{steps} {examples}\n")


if __name__=="__main__":
    train()
