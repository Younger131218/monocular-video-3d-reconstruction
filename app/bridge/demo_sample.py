"""Deterministic synthetic camera, depth and RGB observations for offline validation."""
from pathlib import Path
import numpy as np


def generate(path):
    n,h,w=36,112,160
    y,x=np.indices((h,w),dtype='f')
    K=np.array([[152.,0,(w-1)/2],[0,152.,(h-1)/2],[0,0,1]],'f')
    rx,ry=(x-K[0,2])/152.,(y-K[1,2])/152.
    cameras=np.tile(np.eye(4,dtype='f'),(n,1,1))
    images=np.empty((n,3,h,w),'f')
    depth=np.empty((n,h,w),'f')
    for i,camera in enumerate(cameras):
        cx,cy=.85*np.sin(i*.15),.08*np.cos(i*.23)
        camera[:2,3]=cx,cy
        wall=np.full((h,w),3.6,'f')
        ground=(.72-cy)/np.maximum(ry,1.e-5)
        z=np.minimum(wall,ground)
        panel=(np.abs(cx+2.6*rx)<.56)&(np.abs(cy+2.6*ry)<.48)
        z[panel]=2.6
        u,v=cx+z*rx,cy+z*ry
        checks=((np.floor(u*5)+np.floor(v*5))%2)[:,:,None]
        rgb=np.where(checks,[.76,.82,.87],[.59,.66,.74])
        rgb[z==ground]=[.49,.51,.42]
        rgb[panel]=np.where(checks[panel],[.13,.46,.5],[.26,.64,.67])
        rgb[panel & (abs(v)<.075)]=[.94,.66,.25]
        images[i]=rgb.transpose(2,0,1)
        depth[i]=z
    names=np.array([f'video_{i:06d}.png' for i in range(n)])
    np.savez_compressed(path,images=images,depth=depth,frames=names,camera_to_world=cameras,
                        intrinsics=np.tile(K,(n,1,1)))


if __name__=='__main__':
    generate(Path(__file__).with_name('demo.npz'))
