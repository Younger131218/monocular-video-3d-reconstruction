"""A small supervised confidence estimator. Inputs are local matching statistics, not RGB semantics."""
from pathlib import Path
import time, json
import numpy as np
import cv2 as cv
MODEL = Path(__file__).with_name('confidence.xml')
cv.setNumThreads(4)


def stereo(a,b,low,span,block=5):
    assert span%16 == 0 and span>0
    s=cv.StereoSGBM_create(minDisparity=low,numDisparities=span,blockSize=block,
        P1=8*block**2,P2=32*block**2,disp12MaxDiff=2,uniquenessRatio=6,
        speckleWindowSize=60,speckleRange=2,preFilterCap=31,mode=cv.STEREO_SGBM_MODE_SGBM_3WAY)
    d=s.compute(a,b).astype('f')/16
    return d,d>low-1


def stats(a,b,d,low,span):
    # Left-right agreement, photometric consistency, local texture and disparity roughness.
    h,w=d.shape
    y,x=np.indices((h,w),dtype='f')
    bx=x-d
    def warp(v): return cv.remap(v,bx,y,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    def box(v,n=5): return cv.blur(v,(n,n))
    rev,ok=stereo(b,a,1-low-span,span)
    lr=np.abs(d+warp(rev))
    lr[(warp(ok.astype('f'))<.99)|(bx<0)|(bx>w-1)]=10
    delta=np.abs(a.astype('f')-warp(b.astype('f')))
    tex=cv.absdiff(a,cv.blur(a,(5,5))).astype('f')
    z=np.abs(d-cv.medianBlur(d,5))
    feats=[lr/3,box(lr)/4,delta/60,box(delta)/50,box(tex)/35,
        z/2,box(z)/3, np.abs(d-box(d))/3]
    return np.clip(np.stack(feats,-1),0,1).astype('f')


def confidence(net,a,b,d,ok,low,span):
    feat=stats(a,b,d,low,span)
    sc=np.full(d.shape,-2.,'f')
    if np.any(ok):
        sc[ok]=net.predict(feat[ok])[1].ravel()
    return sc


def texture(rng,h,w):
    t=np.zeros((h,w),'f')
    for p,s in [(1,34),(3,32),(8,33),(27,28)]:
        g=rng.normal(0,s,(h//p+1,w//p+1)).astype('f')
        t+=cv.resize(g,(w,h),interpolation=cv.INTER_CUBIC)
    return np.clip(127+t,0,255).astype('uint8')


def synth(rng):
    h,w=192,320
    a=texture(rng,h,w)
    b=texture(rng,h,w)
    d=np.zeros((h,w),'f')
    for i in range(18):
        if i==0: x,y,s,t,di=0,0,w,h,int(rng.integers(2,9))
        else:
            x,y=rng.integers(0,[w-40,h-30])
            s,t=rng.integers([18,16],[95,90])
            s,t=min(w-x,s),min(h-y,t)
            di=int(9+2*i)
        tex=texture(rng,t,s)
        if rng.random()<.35: tex=(tex*.08+rng.integers(15,225)).astype('uint8')
        a[y:y+t,x:x+s]=tex
        d[y:y+t,x:x+s]=di
        k=max(0,di-x)
        if k<s:b[y:y+t,x-di+k:x-di+s]=tex[:,k:]
    b=np.clip(cv.GaussianBlur(b,(3,3),.65)*rng.uniform(.85,1.1)+rng.normal(0,4,b.shape),0,255).astype('uint8')
    return a,b,d
