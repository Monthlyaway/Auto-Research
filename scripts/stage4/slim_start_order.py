"""Freeze a single availability-dependent first batch, preserving every original sampled pair."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

from slim_plan import PLAN,STORE,save_json


def freeze_order():
    dst=PLAN/"startup-order.json"
    if dst.exists():
        return
    original=np.load(PLAN/"train.npy",mmap_mode="r")[0]
    images=json.loads((PLAN/"images.json").read_text())
    gray={p.relative_to(STORE/"gray1024").with_suffix("").as_posix() for p in (STORE/"gray1024").glob("*/images/*.npz")}
    depth={p.relative_to(STORE/"depth").as_posix() for p in (STORE/"depth").glob("*/dense*/depths/*.h5")}
    available=np.array([Path(im).with_suffix("").as_posix() in gray and d in depth for im,d,_,_ in images])
    candidates=np.flatnonzero(available[original].all(1))
    # Priority within ready pairs is the original shuffled rank. Exact unordered duplicates cannot fill the batch twice.
    chosen=[]
    used=set()
    for i in candidates:
        pair=tuple(sorted(original[i].tolist()))
        if pair not in used:
            used.add(pair)
            chosen.append(int(i))
            if len(chosen)==6:
                break
    assert len(chosen)==6
    order=np.r_[chosen,np.delete(np.arange(len(original)),chosen)]
    np.testing.assert_array_equal(np.sort(order),np.arange(len(original)))
    save_json(dst,dict(original_epoch1_sha256=sha256(original.tobytes()).hexdigest(),
             actual_epoch1_sha256=sha256(original[order].tobytes()).hexdigest(),
             first_batch_original_positions=chosen,first_batch_files=[[images[i][0] for i in original[j]] for j in chosen],
             eligible_at_freeze=len(candidates),all_other_epochs_unchanged=True,
             criterion="first six distinct ready, already-drawn unordered pairs in original rank order before optimization; remaining ranks in original order"))
    print(dst.read_text(),flush=True)


if __name__=="__main__":
    freeze_order()
