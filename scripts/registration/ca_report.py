"""Category-macro geometric error and paired video bootstrap."""
import argparse
import csv
from collections import defaultdict

import numpy as np

from ca_data import GROUPS


def collect(file, column="error_px"):
    pairs=defaultdict(dict)
    with open(file) as f:
        for row in csv.DictReader(f):
            key=(row["group"],row["video"],row["pair"])
            if row["method"] in pairs[key]:
                raise ValueError("Duplicate prediction")
            pairs[key][row["method"]]=float(row[column])
    keys=sorted(pairs)
    methods=sorted(pairs[keys[0]])
    if any(set(p)!=set(methods) for p in pairs.values()):
        raise ValueError("Missing predictions")
    errors=np.array([[pairs[k][m] for m in methods] for k in keys])
    return keys,methods,errors


def summarize(file,baseline,bootstrap=2500,column="error_px"):
    keys,methods,err=collect(file,column)
    err=np.column_stack([err,err.min(axis=1)])
    methods+=["oracle"]
    groups=np.array([k[0] for k in keys])
    videos=np.array([k[1] for k in keys])
    mean_by_group=np.array([err[groups==g].mean(axis=0) for g in GROUPS])
    rates=mean_by_group.mean(axis=0)
    print("Method          " + " ".join(f"{g:>7}" for g in GROUPS)+"   Macro   Delta   95% paired interval")
    rng=np.random.default_rng(20261208)
    resampled=[]
    for g in GROUPS:
        video_ids=np.unique(videos[groups==g])
        sums=np.array([err[videos==v].sum(axis=0) for v in video_ids])
        counts=np.array([(videos==v).sum() for v in video_ids])
        take=rng.integers(0,len(video_ids),(bootstrap,len(video_ids)))
        resampled.append(sums[take].sum(axis=1)/counts[take].sum(axis=1,keepdims=True))
    means=np.mean(resampled,axis=0)
    k=methods.index(baseline)
    for j,m in enumerate(methods):
        interval=np.percentile(means[:,j]-means[:,k],[2.5,97.5])
        vals=" ".join(f"{x:7.3f}" for x in mean_by_group[:,j])
        print(f"{m:15} {vals} {rates[j]:7.3f} {rates[j]-rates[k]:+7.3f}  [{interval[0]:+.3f}, {interval[1]:+.3f}]")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("--baseline",default="base")
    p.add_argument("--column",default="error_px")
    args=p.parse_args()
    summarize(args.file,args.baseline,column=args.column)
