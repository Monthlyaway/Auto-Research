"""Freeze the SLiM release pool, independent development scenes, and 19 full epoch draws."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from slim_index_fetch import STORE

INDEX = STORE / "data/megadepth/index"
PLAN = STORE / "plan"
TEST = {"0015", "0022"}
SEED = 66
EPOCHS = 19
DRAWS = 100


def scene(name):
    return name.split("_")[0]


def listed(split):
    return (INDEX / "trainvaltest_list" / f"{split}_list.txt").read_text().splitlines()


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def main():
    PLAN.mkdir(parents=True, exist_ok=True)
    src = INDEX / "scene_info_0.1_0.7"
    train = listed("train")
    excluded = {scene(n) for n in train + listed("test") + listed("val")} | TEST
    val = sorted(p.stem for p in src.glob("*.npz") if scene(p.stem) not in excluded)
    assert len(train) == len(set(train)) == 368 and not ({scene(n) for n in train} & TEST)
    assert val and not ({scene(n) for n in val} & {scene(n) for n in train})
    names = train + val
    images, lookup, pools, summary = [], {}, [], []
    for sid, name in enumerate(names):
        d = np.load(src / (name + ".npz"), allow_pickle=True)
        eligible = [p for p, overlap, _ in d["pair_infos"] if overlap > 0]
        if not eligible:
            raise ValueError(f"empty released subset {name}")
        pairs = np.array(eligible, dtype=np.int64)
        ids = np.unique(pairs)
        ix = np.full(len(d["image_paths"]), -1, dtype=np.int32)
        for i in ids:
            image = "/".join(Path(d["image_paths"][i]).parts[-3:])
            depth = "/".join(Path(d["depth_paths"][i]).parts[-4:])
            assert image.split("/")[0] == depth.split("/")[0] == scene(name)
            K = np.asarray(d["intrinsics"][i], dtype=np.float64).reshape(3, 3)
            T = np.asarray(d["poses"][i], dtype=np.float64).reshape(4, 4)
            assert np.isfinite(K).all() and np.isfinite(T).all()
            item = [image, depth, K.tolist(), T.tolist()]
            # Multiple dense reconstructions may use different camera coordinates.
            ident = (image, depth)
            if ident not in lookup:
                lookup[ident] = len(images)
                images.append(item)
            index = lookup[ident]
            assert images[index] == item
            ix[i] = index
        mapped = ix[pairs]
        pools.append(mapped)
        # Encode identities by image paths, so overlapping reconstruction IDs cannot inflate uniqueness.
        summary.append(dict(name=name, role="train" if sid < len(train) else "validation",
                            eligible=len(pairs), referenced_images=len(ids)))
    table = {s: i for i, s in enumerate(sorted({r[0] for r in images}))}
    by_path = np.array([table[r[0]] for r in images], dtype=np.int64)

    def counts(indices):
        a = by_path[indices]
        ab = a[:, 0] * len(table) + a[:, 1]
        lo, hi = np.minimum(a[:,0], a[:,1]), np.maximum(a[:,0], a[:,1])
        return dict(entries=len(a), directed=len(np.unique(ab)), unordered=len(np.unique(lo*len(table)+hi)))

    flat = np.concatenate(pools)
    ends = np.cumsum([0] + [len(p) for p in pools])
    rng = torch.Generator().manual_seed(SEED)
    selections = []
    for epoch in range(EPOCHS):
        sample = torch.cat([torch.randint(int(lo),int(hi),(DRAWS,),generator=rng)
                            for lo,hi in zip(ends[:len(train)],ends[1:len(train)+1])])
        sample = sample[torch.randperm(len(sample),generator=rng)].numpy()
        selections.append(flat[sample])
    draws = np.stack(selections)
    # Fixed validation with equal subgroup representation and no repeated pair within a group.
    val_rng = np.random.default_rng(20261209)
    validation = np.concatenate([p[val_rng.choice(len(p), min(DRAWS,len(p)), replace=False)]
                                 for p in pools[len(train):]])
    # Only assets actually needed by the pre-drawn untruncated schedule/validation are transferred.
    used = np.unique(np.concatenate([draws.ravel(), validation.ravel()]))
    for role,col in [("images",0),("depths",1)]:
        files = sorted({images[i][col] for i in used})
        tmp = STORE / f"required-{role}.partial"
        tmp.write_text("\n".join(files)+"\n")
        tmp.replace(STORE / f"required-{role}.txt")
    train_counts = counts(flat[:ends[len(train)]])
    summary_data = dict(source_archive=json.loads((STORE/"index-archive.json").read_text()), seed=SEED,
          train_subsets=len(train), train_scenes=len({scene(n) for n in train}), train_pool=train_counts,
          val_subsets=len(val), val_scenes=sorted({scene(n) for n in val}), val_pool=counts(flat[ends[len(train)]:]),
          official_test=sorted(TEST), other_published_test_scenes=sorted({scene(n) for n in listed("test")}),
          epochs=EPOCHS, draws_per_subset=DRAWS, per_epoch=[counts(x) for x in draws],
          scheduled=counts(draws.reshape(-1,2)), validation=counts(validation), scheduled_images=len(used),
          train_list_sha256=sha256((INDEX/"trainvaltest_list/train_list.txt").read_bytes()).hexdigest(),
          plan_sha256=sha256(draws.tobytes()).hexdigest(), validation_sha256=sha256(validation.tobytes()).hexdigest())
    save_json(PLAN/"subsets.json",summary)
    save_json(PLAN/"images.json",images)
    np.save(PLAN/"train.npy",draws,allow_pickle=False)
    np.save(PLAN/"validation.npy",validation,allow_pickle=False)
    save_json(PLAN/"summary.json",summary_data)
    print(json.dumps({k:v for k,v in summary_data.items() if k!="per_epoch"}),flush=True)


if __name__=="__main__":
    main()
