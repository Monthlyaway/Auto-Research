"""Bounded NVMe staging with ordered CPU decode and pinned asynchronous device copies."""
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import threading
from tempfile import NamedTemporaryFile
from time import perf_counter
from unittest.mock import patch

import cv2
import h5py
import numpy as np
import torch

import slim_refiner as base
from slim_plan import STORE


class LocalFiles:
    """One loader per key. Open file descriptors stay valid across LRU eviction."""
    def __init__(self, root, limit):
        root.mkdir(exist_ok=True, parents=True)
        self.root, self.limit = root, limit
        self.order = OrderedDict()
        self.bytes = 0
        self.lock = threading.Lock()
        self.lanes = [threading.Lock() for _ in range(32)]
        self.stats = Counter()
        for p in sorted(root.rglob("*"),key=lambda p:p.stat().st_mtime_ns):
            if p.is_file() and not p.name.startswith("."):
                self.order[p] = p.stat().st_size
                self.bytes += self.order[p]

    @contextmanager
    def open(self, shared):
        dst = self.root/shared.relative_to(STORE)
        with self.lanes[hash(dst)%len(self.lanes)]:
            with self.lock:
                if dst in self.order:
                    stream = dst.open("rb")
                    self.order.move_to_end(dst)
                    self.stats["nvme_hits"] += 1
                else:
                    stream = None
            if stream is None:
                dst.parent.mkdir(exist_ok=True,parents=True)
                base.wait_for(shared)
                start = perf_counter()
                with NamedTemporaryFile(dir=dst.parent,prefix=".copy-",delete=False) as tmp:
                    tmp_path=Path(tmp.name)
                    try:
                        with shared.open("rb") as src:
                            shutil.copyfileobj(src,tmp,1024**2)
                    except BaseException:
                        tmp_path.unlink(missing_ok=True)
                        raise
                size=tmp_path.stat().st_size
                if size != shared.stat().st_size:
                    tmp_path.unlink()
                    raise OSError(f"Incomplete copy of {shared}")
                with self.lock:
                    os.replace(tmp_path,dst)
                    stream=dst.open("rb")
                    self.bytes+=size
                    self.order[dst]=size
                    self.stats["copied_bytes"] += size
                    self.stats["copied_files"] += 1
                    self.stats["copy_worker_seconds"] += perf_counter()-start
                    while self.bytes > self.limit and len(self.order)>1:
                        path,count=self.order.popitem(last=False)
                        path.unlink()
                        self.bytes-=count
        try:
            yield stream
        finally:
            stream.close()


class RollingReader:
    def __init__(self, data, manifest, name, meter):
        self.data, self.meter = data, meter
        self.local_root = Path("outputs/stage4-train-profile").resolve()
        self.files=LocalFiles(self.local_root/"rolling",6*1024**3)
        self.private=self.local_root/name/"extracted"
        self.pool=ThreadPoolExecutor(5,thread_name_prefix="stage4-load")
        self.writer=ThreadPoolExecutor(1,thread_name_prefix="stage4-archive")
        self.upload=torch.cuda.Stream()
        self.host={}
        self.device={}
        self.views={}
        self.eligible={int(i):v["feature"] for i,v in manifest["assets"].items()}
        self.archived=OrderedDict()
        self.stats=Counter()
        self.mutex=threading.Lock()
        self.name=name
        self.shared_cache=data.parent.cache

    def store_stat(self,key,seconds):
        with self.mutex:
            self.stats[key]+=seconds

    def load(self,idx,training):
        row=self.data.images[idx]
        t=perf_counter()
        with self.files.open(base.output_path(row[0])) as f:
            start=perf_counter()
            with np.load(f) as z:
                gray=cv2.imdecode(z["png"],cv2.IMREAD_GRAYSCALE)
                hw=z["hw"]
        h,w=gray.shape
        canvas=cv2.copyMakeBorder(gray,0,1024-h,0,1024-w,cv2.BORDER_CONSTANT,value=0)
        self.store_stat("image_decode_worker_s",perf_counter()-start)
        depth=None
        if training:
            with self.files.open(STORE/"depth"/row[1]) as f:
                start=perf_counter()
                with h5py.File(f,"r") as hf:
                    depth=torch.from_numpy(hf["depth"][:]).float().pin_memory()
                self.store_stat("hdf5_decode_pin_worker_s",perf_counter()-start)
        features=None
        if self.eligible[idx]:
            with self.files.open((self.shared_cache/row[0]).with_suffix(".npz")) as f:
                start=perf_counter()
                with np.load(f) as z:
                    coords=torch.from_numpy(z["xy"]).pin_memory()
                    desc=torch.from_numpy(z["desc"]).pin_memory()
                    if str(z["dtype"])=="torch.bfloat16":
                        desc=desc.view(torch.bfloat16)
                    features=coords,desc,*map(int,z["hw"])
                self.store_stat("feature_unpack_pin_worker_s",perf_counter()-start)
        self.store_stat("load_worker_s",perf_counter()-t)
        return (canvas,np.array([w,h]),hw[::-1]/np.array([w,h]),np.asarray(row[2]),np.asarray(row[3])),depth,features

    def prefetch(self,items,training):
        for item in items:
            for idx in item["ids"]:
                key=(idx,training)
                if key not in self.host and key not in self.device:
                    self.host[key]=self.pool.submit(self.load,*key)

    def prepare(self,key,block):
        if key in self.device:
            return
        f=self.host[key]
        if not block and not f.done():
            return
        with self.meter.span("prefetch_ready_wait"):
            view,depth,features=f.result()
        del self.host[key]
        with self.meter.span("h2d_enqueue"):
            with torch.cuda.stream(self.upload):
                start=torch.cuda.Event(enable_timing=True)
                end=torch.cuda.Event(enable_timing=True)
                start.record()
                if depth is not None:
                    depth=depth.cuda(non_blocking=True)[None]
                if features is not None:
                    xy,desc,h,w=features
                    features=xy.cuda(non_blocking=True),desc.cuda(non_blocking=True),h,w
                end.record()
        self.device[key]=((*view,depth),features,start,end)

    def install(self,stack):
        stack.callback(self.close)
        original=self.data.parent.features
        private=lambda name:(self.private/name).with_suffix(".npz")
        stack.enter_context(patch.object(self.data.parent,"cache_path",private))
        def features(image,name):
            ready=self.views[name][1]
            if ready is not None:
                return ready
            dest=private(name)
            new=not dest.is_file()
            with self.meter.span("feature_miss_compute_and_persist"):
                outputs=original(image,name)
            if new:
                archive=STORE/"profile-3200"/self.name/"features"/dest.relative_to(self.private)
                def copy():
                    archive.parent.mkdir(parents=True,exist_ok=True)
                    tmp=archive.with_suffix(".partial")
                    shutil.copyfile(dest,tmp)
                    tmp.replace(archive)
                self.archived[name]=self.writer.submit(copy)
                if len(self.archived)>24:
                    self.archived.popitem(last=False)[1].result()
            return outputs
        stack.enter_context(patch.object(self.data.parent,"features",features))
        stack.enter_context(patch.object(base,"read_view",lambda row,depth:self.views[row[0]][0]))
        for owner,attr,tag in ((base,"encode_patches","patch_cpu"),(base,"WARP","warp_host"),
                              (self.data.parent,"match_cached","frozen_match_inclusive")):
            func=getattr(owner,attr)
            def timed(*args,_fn=func,_tag=tag,**kwargs):
                with self.meter.span(_tag):
                    return _fn(*args,**kwargs)
            stack.enter_context(patch.object(owner,attr,timed))

    def pair(self,item,training):
        wanted=[(idx,training) for idx in item["ids"]]
        for key in wanted:
            if key not in self.device and key not in self.host:
                self.host[key]=self.pool.submit(self.load,*key)
            self.prepare(key,True)
        for key in list(self.host)[:4]:
            self.prepare(key,False)
        stream=torch.cuda.current_stream()
        views={}
        events=[]
        for idx,role in dict.fromkeys(wanted):
            view,feat,start,end=self.device.pop((idx,role))
            stream.wait_event(end)
            if view[-1] is not None:
                view[-1].record_stream(stream)
            if feat is not None:
                for x in feat[:2]:
                    x.record_stream(stream)
            views[self.data.images[idx][0]]=(view,feat)
            events.append((start,end))
        self.views=views
        result=self.data.pair(item["ids"],item["seed"],training)
        self.views={}
        # match_cached's CPU observations have already synchronized the transfer.
        self.meter.times["pinned_view_h2d_device"]+=sum(s.elapsed_time(e)*.001 for s,e in events)
        return result

    def close(self):
        self.pool.shutdown(wait=True)
        self.writer.shutdown(wait=True)
        for future in self.archived.values():
            future.result()
        self.stats.update(self.files.stats)
        self.stats["nvme_resident_bytes"]=self.files.bytes
