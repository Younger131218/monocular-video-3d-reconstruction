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


def train():
    cv.setRNGSeed(42)
    rng=np.random.default_rng(497)
    inputs=[]; labels=[]
    for _ in range(18):
        a,b,gt=synth(rng)
        d,ok=stereo(a,b,0,48)
        feat=stats(a,b,d,0,48)
        for cls in [False,True]:
            ids=np.where((ok & ((np.abs(gt-d)<=2)==cls)).ravel())[0]
            if len(ids):
                inputs.append(feat.reshape(-1,8)[rng.choice(ids,1200)])
                labels.extend([.9 if cls else -.9]*1200)
    x=np.vstack(inputs); y=np.array(labels,'f')[:,None]
    idx=rng.permutation(len(y))
    net=cv.ml.ANN_MLP_create()
    net.setLayerSizes(np.array([8,12,6,1],np.int32))
    net.setActivationFunction(cv.ml.ANN_MLP_SIGMOID_SYM,1.,1.)
    net.setTrainMethod(cv.ml.ANN_MLP_RPROP)
    net.setTermCriteria((cv.TERM_CRITERIA_MAX_ITER|cv.TERM_CRITERIA_EPS,95,1e-6))
    assert net.train(x[idx],cv.ml.ROW_SAMPLE,y[idx])
    net.save(str(MODEL))
    print('Training samples',len(y))


def validate(out):
    # Test only. No training input or model tuning uses Middlebury ground truth.
    from skimage import data
    l,r,gt=data.stereo_motorcycle()
    a,b=[cv.cvtColor(i,cv.COLOR_RGB2GRAY) for i in (l,r)]
    net=cv.ml.ANN_MLP_load(str(MODEL))
    times=[]
    for i in range(7):
        t=time.perf_counter()
        d,ok=stereo(a,b,0,64)
        t1=time.perf_counter()
        sc=confidence(net,a,b,d,ok,0,64)
        t2=time.perf_counter()
        if i:times.append([t1-t,t2-t])
    def score(mask):
        ref=np.isfinite(gt)
        err=np.abs(d[ref&mask]-gt[ref&mask])
        return dict(coverage=float(len(err)/ref.sum()),bad2=float((err>2).mean()),mae=float(err.mean()),n=int(len(err)))
    results=dict(name='Middlebury motorcycle, via scikit-image, 741x500',n_gt=int(np.isfinite(gt).sum()),
          baseline=score(ok),ann=score(ok&(sc>0)),seconds_median_6=np.median(times,axis=0).tolist())
    print(json.dumps(results,indent=2))
    Path(out).write_text(json.dumps(results,indent=2),encoding='utf-8')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--train',action='store_true')
    p.add_argument('--test')
    args=p.parse_args()
    if args.train:train()
    if args.test:validate(args.test)
