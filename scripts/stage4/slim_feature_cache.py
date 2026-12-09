"""Precompute exact frozen LoMa image features for the complete official training/validation plan."""
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from loma_gray import GrayLoMa
from loma import AffineLoMaB
from openloris_office import digest,freeze
from slim_plan import STORE,save_json


class CachedGrayLoMa(GrayLoMa):
    def __init__(self):
        super().__init__(AffineLoMaB())
        self.paths=None
        sources=[Path("artifacts/recent/LoMa/source/src/loma")/p for p in
                 ("loma.py","detector/dad.py","detector/utils.py","descriptor/dedode.py")]
        weights=Path("checkpoints/modern/hub/checkpoints")
        identity=dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
            adapter=digest(Path(GrayLoMa.detect_and_describe.__wrapped__.__code__.co_filename)),
            implementation={str(p):digest(p) for p in sources},
            weights={p:digest(weights/p) for p in ("affine_loma_B.pth","dad.pth","dinov2_vitl14_pretrain.pth")},
            input="D2Net CV2 grayscale resized to 1024, padded bottom and right; same native detector and descriptor",
            storage="lossless native output dtypes",num_keypoints=self.cfg.num_keypoints)
        key=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
        self.cache=STORE/"features"/key
        self.cache.mkdir(exist_ok=True,parents=True)
        freeze(self.cache/"config.json",identity)

    def cache_path(self, name):
        return (self.cache/name).with_suffix(".npz")

    @torch.inference_mode()
    def features(self,image,name):
        path=self.cache_path(name)
        if path.exists():
            with np.load(path) as f:
                coords=torch.from_numpy(f["xy"]).cuda()
                desc=torch.from_numpy(f["desc"]).cuda()
                if str(f["dtype"])=="torch.bfloat16":
                    desc=desc.view(torch.bfloat16)
                return coords,desc,*map(int,f["hw"])
        xy,desc,h,w=super().detect_and_describe(image)
        desc_cpu=desc.cpu()
        if desc_cpu.dtype==torch.bfloat16:
            desc_cpu=desc_cpu.view(torch.uint16)
        path.parent.mkdir(exist_ok=True,parents=True)
        # Different workers can reach the same immutable image at once.
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=path.parent,suffix=".partial",delete=False) as f:
            np.savez(f,xy=xy.cpu().numpy(),desc=desc_cpu.numpy(),dtype=str(desc.dtype),hw=[h,w])
            tmp=Path(f.name)
        tmp.replace(path)
        return xy,desc,h,w

    def match_cached(self,images,names):
        self.paths=iter(names)
        try:
            return self.match(*images,return_affine=True)
        finally:
            self.paths=None

    def detect_and_describe(self,image,num_keypoints=None):
        if self.paths is None:
            return super().detect_and_describe(image,num_keypoints)
        assert num_keypoints in (None,self.cfg.num_keypoints)
        return self.features(image,next(self.paths))


@torch.inference_mode()
def build():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    model=CachedGrayLoMa().eval()
    required=set((STORE/"required-images.txt").read_text().splitlines())
    root=STORE/"gray1024"
    lookup={Path(key).with_suffix(".npz").as_posix():key for key in required}
    assert len(lookup)==len(required)
    seen=set()
    while len(seen)<len(required):
        # Scandir on the DSM mount is much cheaper than 70k remote stat calls per poll.
        for path in root.glob("*/images/*.npz"):
            name=lookup.get(path.relative_to(root).as_posix())
            if name is None or name in seen:
                continue
            if not model.cache_path(name).exists():
                with np.load(path) as z:
                    gray=cv2.imdecode(z["png"],cv2.IMREAD_GRAYSCALE)
                h,w=gray.shape
                canvas=cv2.copyMakeBorder(gray,0,1024-h,0,1024-w,cv2.BORDER_CONSTANT,value=0)
                model.features(canvas,name)
            seen.add(name)
            if len(seen)%200==0:
                print("native feature maps",len(seen),"/",len(required),flush=True)
        save_json(model.cache/"progress.json",dict(completed=len(seen),required=len(required)))
        if len(seen)<len(required):
            time.sleep(20)
    (model.cache/"complete").write_text(f"{len(seen)}\n")


if __name__=="__main__":
    build()
