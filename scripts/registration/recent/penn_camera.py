"""Decode the public sensor models and trajectory conventions of PennCOSYVIO."""
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.spatial.transform import Rotation, Slerp

ROOT=Path("data/penncosyvio")
SIZE=640
CENTER=(SIZE-1)/2
GAPS=(5,15,30)
OFFSETS=(-1/60,0.,1/60)
SEQUENCES=("as","af","bs","bf")
SENSORS=("tango_bottom","c2")
WH=np.array([1920,1080])


class Camera:
    def __init__(self,name):
        self.name=name
        self.principal=np.array([981.87,524.94])-1.
        self.fx=np.array([1959.84,1959.39])
        self.dist=np.array([.21253,-.46023,0.,0.])
        if name=="c2":
            o=loadmat(ROOT/"tools/intrinsic_calibration/cc.mat",simplify_cells=True)["cc"][1]
            assert (o["width"],o["height"])==tuple(WH)
            self.principal=np.array([o["yc"],o["xc"]])-1.
            self.affine=np.array([[1.,o["e"]],[o["d"],o["c"]]])
            self.radii=np.linspace(0.,np.linalg.norm(WH/2),32769)
            self.ss=o["ss"]
            self.radial=self.radii/-np.polynomial.polynomial.polyval(self.radii,self.ss)
            assert np.all(np.diff(self.radial)>0)
        else:
            assert name=="tango_bottom"
        # Fit an isotropic pinhole to the largest centered square with a 1% margin.
        line=np.linspace(-CENTER,CENTER,129)
        c=np.full_like(line,CENTER)
        boundary=np.vstack([np.column_stack(pair) for pair in ((line,c),(line,-c),(c,line),(-c,line))])
        lo,hi=150.,2500.
        for _ in range(28):
            f=.5*(lo+hi)
            uv=self.raw(boundary/f)
            if ((uv>=1)&(uv<=WH-2)).all():hi=f
            else:lo=f
        self.focal=float(np.ceil(hi*1.01))
        y,x=np.mgrid[:SIZE,:SIZE]
        self.map=self.project(np.stack((x,y),axis=-1)).astype(np.float32)
        assert ((self.map>=0)&(self.map<WH-1)).all()
        self.extrinsic=np.eye(4)
        index=2 if name=="c2" else 4
        data=np.loadtxt(ROOT/"tools/misc/extrinsic_calibration.txt")
        row,=data[data[:,0]==index]
        self.extrinsic[:3,:3]=Rotation.from_rotvec(row[1:4]*row[4]).as_matrix()
        self.extrinsic[:3,3]=row[5:]*.001
        if name=="c2":np.testing.assert_allclose(self.extrinsic,np.eye(4))
        else:
            # Independent publisher matrix, printed to four translation decimals.
            published=[[.9986085337,.0027720771,-.0526622452,-.0684],
                       [-.0079486091,.9951207697,-.0983436495,.0841],
                       [.0521326778,.0986253992,.9937581268,.0440]]
            np.testing.assert_allclose(self.extrinsic[:3,:],published,atol=5e-5,rtol=0)

    def raw(self,rays):
        radius=np.linalg.norm(rays,axis=-1)
        if self.name=="c2":
            rho=np.interp(radius,self.radial,self.radii,right=self.radii[-1]*3)
            delta=rays*(rho/np.maximum(radius,1e-15))[...,None]
            return delta@self.affine.T+self.principal
        r2=radius**2
        return self.principal+self.fx*rays*(1+self.dist[0]*r2+self.dist[1]*r2**2)[...,None]

    def project(self,uv):
        return self.raw((uv-CENTER)/self.focal)

    def roundtrip_error(self):
        uv=np.stack(np.meshgrid(*([np.linspace(0,SIZE-1,23)]*2)),axis=-1).reshape(-1,2)
        raw=self.project(uv)
        if self.name=="c2":
            xy=(raw-self.principal)@np.linalg.inv(self.affine).T
            r=np.linalg.norm(xy,axis=-1)
            rays=xy/-np.polynomial.polynomial.polyval(r,self.ss)[:,None]
        else:
            k=np.diag([*self.fx,1.])
            k[:2,2]=self.principal
            rays=cv2.undistortPoints(raw[:,None],k,self.dist)[:,0]
        return float(np.max(np.abs(rays*self.focal+CENTER-uv)))


def pose_times(seq):
    return ROOT/"data/ground_truth"/seq/"pose.txt"


def select(times,gt):
    assert (np.diff(times)>0).all() and (np.diff(gt)>0).all()
    source=np.arange(len(times)-max(GAPS))
    valid=np.ones(len(source),bool)
    for gap in (0,*GAPS):
        for shift in OFFSETS:
            stamp=times[source+gap]+shift
            r=np.searchsorted(gt,stamp)
            valid&=(r>0)&(r<len(gt))
            r=r.clip(1,len(gt)-1)
            valid&=(gt[r]-gt[r-1]<=.05)
    eligible=source[valid]
    assert len(eligible)>=96
    return eligible[np.rint(np.linspace(0,len(eligible)-1,96)).astype(int)],len(eligible)


def camera_poses(seq,times,camera):
    d=np.loadtxt(pose_times(seq))
    gt=d[:,0]
    mats=d[:,1:].reshape(-1,3,4)
    assert times.min()>=gt[0] and times.max()<=gt[-1]
    pred=np.tile(np.eye(4),(len(times),1,1))
    pred[:,:3,:3]=Slerp(gt,Rotation.from_matrix(mats[:,:,:3]))(times).as_matrix()
    pred[:,:3,3]=np.column_stack([np.interp(times,gt,mats[:,j,3]) for j in range(3)])
    return pred@np.linalg.inv(camera.extrinsic)
