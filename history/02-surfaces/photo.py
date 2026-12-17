from floorfit import *
@lru_cache(72)
def getdepth(i):
 with np.load(root/'hiclean'/f'{i:03}.npz') as v:
    return v['z']
def warp(cam,xyz):
 v=cv.transform(xyz,np.c_[R[cam],-R[cam]@C[cam]].astype('f'))
 a,b,z=cv.split(v);a=cv.divide(a,z);b=cv.divide(b,z)
 r=K[0,0].astype('f')*(1+D[0].astype('f')*(a*a+b*b))
 return a*r+359.5,b*r+639.5,z
def blend(X,N,source=high,quality=0,scale=15,top=6,fill=None,vis=True):
 # choose candidate frames on a coarse visibility grid. Interpolate weights across triangles.
 h,w=X.shape[:2];sx=max(round(w/scale),5);sy=max(round(h/scale),5)
 mini=cv.resize(X,(sx,sy))
 if np.ndim(N)>1:nn=cv.resize(N,(sx,sy))
 else:nn=np.array(N,dtype='f')
 cand=[]
 for i in source:
    u,v,z=warp(i,mini)
    margin=np.minimum(np.minimum(u,719-u),np.minimum(v,1279-v))
    inview=(margin>1)&(z>.09)&(z<5)
    if not inview.any():continue
    ray=C[i].astype('f')-mini
    d2=np.sum(ray*ray,2)
    incidence=np.maximum((nn*ray).sum(2)/np.sqrt(d2),0)
    wt=(np.clip(margin/76,0,1)**1.8)*incidence**1.4/(.02+d2)
    wt[~inview]=0
    if wt.max()<.001: continue
    if vis:
        depth=cv.remap(getdepth(i),(u+.5)*.5625-.5,(v+.5)*.5625-.5,cv.INTER_NEAREST)
        bias=depth-z
        reject=((bias<-.029-z*.03)&(depth>.1))
        reject=cv.dilate(reject.astype('uint8'),np.ones((3,3),'uint8'))
        wt*=np.where(depth==0,.79,np.where(reject,.001,1.))
    cand.append((i,wt))
 if not cand:
    return np.broadcast_to(np.array([117,119,120],np.uint8),(h,w,3)).copy(),np.zeros((h,w),'f')
 values=np.stack([a[1] for a in cand])
 idx=values.argsort(axis=0)[-top:]
 levels=np.take_along_axis(values,idx,axis=0)
 floor=levels[0] if len(cand)>top else np.zeros_like(levels[0])
 best=levels[-1]
 weights=(np.maximum((values-.75*floor)/np.maximum(best,.00001),0)**(2.65 if quality else 1.75)).astype('f')
 total=np.zeros((h,w),'f')
 dst=np.zeros((h,w,3),'f')
 for ci in np.flatnonzero(weights.max((1,2))>.00025):
    i=cand[ci][0];wt0=weights[ci]
    y,x=np.where(wt0>.00015)
    x0,x1=max(0,int((x.min()-1)*w/sx)),min(w,int((x.max()+2)*w/sx)+1)
    y0,y1=max(0,int((y.min()-1)*h/sy)),min(h,int((y.max()+2)*h/sy)+1)
    sl=np.s_[y0:y1,x0:x1]
    u,v,z=warp(i,X[sl])
    wt=cv.resize(wt0,(w,h),interpolation=cv.INTER_LINEAR)[sl]
    wt*=np.clip(np.minimum(np.minimum(u,719-u),np.minimum(v,1279-v))/18,0,1)
    if not np.any(wt>.00001): continue
    col=cv.remap(pic(i),u,v,cv.INTER_LINEAR)
    dst[sl]+=col*wt[:,:,None]
    total[sl]+=wt
 res=dst/np.maximum(.000001,total[:,:,None])
 bad=total<.00001
 if bad.any():
    if fill is None:
        if bad.all():res[bad]=[122,121,117]
        else:res[bad]=res[tuple(ndi.distance_transform_edt(bad,return_indices=True,return_distances=False)[:,bad])]
    else:res[bad]=fill[bad]
 return np.clip(np.rint(res),0,255).astype('uint8'),cv.resize(best,(w,h))
def tile(x0,x1,y0,y1,pix=320):
 sx=round((x1-x0)*pix);sy=round((y1-y0)*pix)
 y,x=np.indices((sy,sx),dtype='f')
 x=x0+(x+.5)/pix;y=y1-(y+.5)/pix
 return np.stack([x,y,floor(x,y)],2).astype('f')
if __name__=='__main__':
 t=time.perf_counter()
 for i,x0 in enumerate([-5.8,-1.8,2.2]):
    X=tile(x0,x0+4,-.76,1.7,350)
    rgb,conf=blend(X,[0,0,1],scale=10,quality=1)
    print(i,time.perf_counter()-t,np.mean(conf==0),flush=True)
    cv.imwrite(f'test{i}.jpg',rgb,[cv.IMWRITE_JPEG_QUALITY,96])
