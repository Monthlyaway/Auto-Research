"""Replay the unmodified public benchmark CLI on one complete original cam0 cache."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np

from rsvi_solve import METHODS, release
from rsvi_roma import setup_view


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-reference-cli"))
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    view=a.output/"views/cam0"
    setup_view(Path("data/tum-rsvi"),view,"cam0",1)
    view=str(view.resolve())
    src=Path("outputs/rsvi-roma/seq1/cam0/stride10/acs.h5")
    cache=a.output/"reference-cache.h5"
    opts=dict(sequences=[1],strides=[10],max_pairs=100,features="RoMa",num_features=4096,
              ratio_threshold=.9,roma_samples=500,dataset_root=view)
    with h5py.File(src,"r") as f, h5py.File(cache,"w") as g:
        assert f.attrs["complete"] and len(f["acs"])==100 and json.loads(f.attrs["config"])["camera"]=="cam0"
        f.copy("acs",g)
        g.attrs["fingerprint"]=release._cache_fingerprint(SimpleNamespace(**opts))
        g.attrs["n_pairs"]=100
    # NumPy 2.4 removed its deprecated trapezoidal integration spelling.
    if not hasattr(np,"trapz"):
        np.trapz=np.trapezoid
    sys.argv=[release.__file__,"--dataset","tum_rs","--dataset_root",view,"--sequences","1",
              "--strides","10","--max_pairs","100","--features","RoMa","--methods",*METHODS,
              "--workers","4","--scoring","MSAC","--sampler","PROSAC","--threshold","1.0",
              "--max_iterations","1000","--ac_cache",str(cache),"--output",str(a.output/"pairs.csv")]
    release.main()
