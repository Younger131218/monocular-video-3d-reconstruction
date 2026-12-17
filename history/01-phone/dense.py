from pathlib import Path
import sys,time,json,numpy as np,cv2 as cv
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
cv.setNumThreads(1)
p=np.load('poses.npz');K,R,C,names,D=[p[k] for k in ['K','R','C','names','D']]
nb,cov=json.loads(Path('neigh.json').read_text())
def setup(w):
 h=round(w*16/9);k=K.copy();k[:2,2]+=.5;k[:2,:]*=w/720;k[:2,2]-=.5
 m=cv.initUndistortRectifyMap(K,D,None,k,(w,h),cv.CV_16SC2)
 return w,h,k,m
w,h,k,m=setup(324)
dest=Path('sweep');dest.mkdir(exist_ok=True)
@lru_cache(80)
def img(i):
    src=cv.imread('pool/'+names[i],0)
    im=cv.remap(cv.GaussianBlur(src,(5,5),.88),*m,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    q=im.astype('f')
    diff=q-cv.blur(q,(7,7));var=cv.blur(diff*diff,(7,7))
    norm=(128+diff*(54/np.sqrt(var+24.))).clip(12,244).astype('uint8')
    return im,norm
def one(i):
 out=dest/f'{i:03}.npz'
 if out.exists():return
 a,g=img(i)
 stuff=[]
 for j in nb[i][:4]:
    B=k@R[j]@R[i].T@np.linalg.inv(k)
    v=k@R[j]@(C[i]-C[j])
    stuff.append((B,B[:,2].copy(),v,*img(j)))
 # sample depths more closely for distant objects
 levels=np.r_[np.arange(.14,1.36,.0125),np.arange(1.375,2.41,.025),np.arange(2.45,3.81,.05)].astype('f')
 V=np.empty((len(levels),h,w),np.uint8)
 for n,iv in enumerate(levels):
    vals=[]
    for B,t,v,b,u in stuff:
        B[:,2]=t+iv*v
        warped=cv.warpPerspective(u,B,(w,h),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
        val=cv.absdiff(g,warped)
        val=cv.blur(val,(5,5))
        vals.append(val)
    l1=cv.min(vals[0],vals[1]);l2=cv.max(vals[0],vals[1])
    r1=cv.min(vals[2],vals[3]);r2=cv.max(vals[2],vals[3])
    cost=cv.add(cv.min(l1,r1),cv.min(cv.max(l1,r1),cv.min(l2,r2)))
    V[n]=cost
 # Winner plus local quadratic interpolation
 low=V.min(0); win=(V==low).argmax(0)
 yy,xx=np.indices(low.shape)
 lo=low.astype('f');j=win.clip(1,len(levels)-2)
 fm=V[j-1,yy,xx].astype('f')-lo;fp=V[j+1,yy,xx].astype('f')-lo
 delta=(fm-fp)*.5/np.maximum(1.,fm+fp)
 inv=levels[j]+delta*(levels[j+1]-levels[j-1])*.5
 dev=cv.absdiff(g,128);tex=cv.blur(dev,(5,5))
 d=1./inv;d[(win==0)|(win>=len(levels)-1)|(lo>82)|(tex<6)]=0
 np.savez(out,z=d,cost=low)
if __name__=='__main__':
 t=time.perf_counter()
 indices=list(map(int,sys.argv[1:])) if len(sys.argv)>1 else list(range(len(names)))
 with ThreadPoolExecutor(8) as tp:
    for a,_ in enumerate(tp.map(one,indices)):
        if (a+1)%24==0:print(a+1,round(time.perf_counter()-t,2),flush=True)
 print('total',len(indices),time.perf_counter()-t)
