"""Change only the two exposure timestamps passed to the released 7-AC solver."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np

from rsvi_roma import TumRS, setup_view


def run(a):
    camera="cam1"
    view=a.output/"views"/camera
    setup_view(a.data,view,camera,a.sequence)
    for gap in [10,20]:
        tag=f"seq{a.sequence}/{camera}/stride{gap}"
        ds=TumRS(str(view),sequences=[a.sequence],strides=[gap],max_pairs=100)
        folder=a.output/tag
        folder.mkdir(parents=True,exist_ok=True)
        with h5py.File(a.cache/tag/"acs.h5","r") as orig, h5py.File(folder/"acs.h5","a") as new:
            assert orig.attrs["complete"] and len(orig["acs"])==100
            cfg={**json.loads(orig.attrs["config"]),"row_model":"fisheye raw y centered at 511.5, divided by 1024",
                 "timestamp_source_sha":sha256(Path(__file__).read_bytes()).hexdigest()}
            encoded=json.dumps(cfg,sort_keys=True)
            if new.attrs.get("config",encoded)!=encoded:
                raise ValueError(folder)
            new.attrs["config"]=encoded
            group=new.require_group("acs")
            for i in range(1 if a.smoke else 100):
                key=str(i)
                if key in group:
                    continue
                row=orig["acs"][key]
                ac=row[:]
                old=ac[:,4:6].copy()
                tic=perf_counter()
                for j in range(2):
                    raw=cv2.fisheye.distortPoints(ac[:,2*j:2*j+2][:,None].copy(),ds.K_dist,ds.dist)
                    ac[:,4+j]=(raw[:,0,1]-511.5)/1024
                elapsed=(perf_counter()-tic)*1e3
                assert np.isfinite(ac).all()
                if "partial" in new:
                    del new["partial"]
                entry=new.create_dataset("partial",data=ac,compression="gzip",shuffle=True)
                entry.attrs.update(dict(row.attrs))
                entry.attrs["ms"]=row.attrs["ms"]+elapsed
                entry.attrs["row_ms"]=elapsed
                entry.attrs["mean_abs_row_change_px"]=np.abs(ac[:,4:6]-old).mean()*1024
                new.move("partial","acs/"+key)
                new.flush()
            new.attrs["complete"]=len(group)==100
        if a.smoke:
            return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--cache",type=Path,default=Path("outputs/rsvi-roma"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-physical-rows"))
    cv2.setNumThreads(1)
    run(p.parse_args())
