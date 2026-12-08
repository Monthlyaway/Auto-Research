"""List the public image files needed by the unchanged release pair selector."""
import argparse
from pathlib import Path
from rsvi_roma import TumRS, setup_view

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    names=set()
    for cam in ("cam0","cam1"):
        view=a.data/"views"/cam
        setup_view(a.data,view,cam,a.sequence)
        for gap in (10,20):
            ds=TumRS(str(view),sequences=[a.sequence],strides=[gap],max_pairs=100)
            assert len(ds)==100
            for pair in ds.data:
                for key in ("id1","id2"):
                    seq,stamp=pair[key].split("_")
                    assert seq==f"seq{a.sequence}" and stamp.isdecimal()
                    names.add(f"dataset-seq{a.sequence}/mav0/{cam}/data/{stamp}.png")
    a.output.write_text("\n".join(sorted(names))+"\n")
