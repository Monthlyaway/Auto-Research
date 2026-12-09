"""Expose LoMa's native detector and 784-square descriptor resizing for in-memory grayscale views."""
import numpy as np
from PIL import Image
import torch

from loma import LoMa


class GrayLoMa(LoMa):
    @torch.inference_mode()
    def detect_and_describe(self, image, num_keypoints=None):
        if not isinstance(image,np.ndarray):
            return super().detect_and_describe(image,num_keypoints)
        assert image.ndim==2 and image.dtype==np.uint8
        h,w=image.shape
        detector=self._detector
        size=detector.resize
        if detector.keep_aspect_ratio:
            scale=size/max(h,w)
            det_size=(max(8,int(w*scale)//8*8),max(8,int(h*scale)//8*8))
        else:
            det_size=(size,size)
        view=Image.fromarray(image).convert("RGB")
        def tensor(resolution):
            a=np.array(view.resize(resolution))
            return torch.from_numpy(a).permute(2,0,1)[None].cuda().float()/255
        kpts=detector.detect(tensor(det_size),num_keypoints=num_keypoints or self.cfg.num_keypoints)["keypoints"]
        desc=self._descriptor.describe_keypoints(tensor((784,784)),kpts)["descriptions"]
        return kpts,desc,h,w
