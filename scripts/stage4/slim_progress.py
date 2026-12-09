"""Audit the consumed training schedule against the on-disk optimizer and frozen source lists."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch

from slim_plan import PLAN,STORE,save_json

RUN=STORE/"refiner-affineloma-seed66"
RESULTS=Path("results/stage4_slim")


def audit():
    src=RUN/"last.pt"
    with src.open("rb") as f:
        ckpt=torch.load(f,map_location="cpu",weights_only=False)
        f.seek(0)
        sha=sha256(f.read()).hexdigest()
    epoch,cursor,steps,examples,labeled=ckpt["progress"]
    cfg=ckpt["config"]
    plan=np.load(PLAN/"train.npy",mmap_mode="r")
    slots=np.arange(plan.shape[1])
    prefix=cfg["startup"]["first_batch_original_positions"]
    order=np.r_[prefix,np.delete(slots,prefix)]
    plan_sha=sha256(plan.tobytes()).hexdigest()
    first_epoch_sha=sha256(plan[0,order].tobytes()).hexdigest()
    assert plan_sha==cfg["plan"] and first_epoch_sha==cfg["startup"]["actual_epoch1_sha256"]
    parts=[a[order] if e==0 else a for e,a in enumerate(plan[:epoch])]
    if cursor:
        parts.append(plan[epoch,order[:cursor]] if epoch==0 else plan[epoch,:cursor])
    actual=np.concatenate(parts,axis=0) if parts else np.empty((0,2),dtype=plan.dtype)
    assert len(actual)==examples==epoch*len(slots)+cursor
    assert steps==epoch*((len(slots)+5)//6)+(cursor+5)//6
    rows=json.loads((PLAN/"images.json").read_text())
    trace=np.sort(actual,axis=1)
    states=list(ckpt["optimizer"]["state"].values())
    adam_steps=[int(s["step"]) for s in states]
    used=np.unique(actual)
    scenes=[r[0].split("/")[0] for r in rows]
    assert all(scenes[i]==scenes[j] for i,j in actual)
    statistics=dict(epoch_index=epoch,epoch_cursor=cursor,optimization_steps=steps,consumed_draws=examples,
        consumed_directed_unique=len(np.unique(actual,axis=0)),consumed_unordered_unique=len(np.unique(trace,axis=0)),
        consumed_scenes=len({scenes[i] for i in used}),consumed_views=len(used),labeled_pairs=labeled,
        plan_sha256=plan_sha,epoch1_order_sha256=first_epoch_sha,scheduled_prefix_sha256=sha256(actual.tobytes()).hexdigest(),
        adam_step_min=min(adam_steps,default=0),adam_step_max=max(adam_steps,default=0),
        partial_epoch_depth_valid=int(ckpt["totals"][2]),partial_epoch_positive=int(ckpt["totals"][3]),
        optimizer_state_tensors=len(states),tensors_with_nonzero_adam_mean=sum(bool(x["exp_avg"].abs().sum()) for x in states),
        checkpoint_sha256=sha,train_git=cfg["git"],planned_optimization_steps=116546)
    assert all(torch.isfinite(x[field]).all() for x in states for field in ("exp_avg","exp_avg_sq"))
    assert all(0<s<=steps for s in adam_steps)
    if steps==1:
        assert all(float(x["step"])==1 for x in states)
    save_json(RESULTS/"training-progress.json",statistics)
    print(json.dumps(statistics),flush=True)


if __name__=="__main__":
    audit()
