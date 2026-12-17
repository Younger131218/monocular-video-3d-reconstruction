import numpy as np,cv2 as cv,time,sys,json
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
cv.setNumThreads(1)
fs=sorted(Path('pool').glob('*.jpg'))
Path('pairs').mkdir(exist_ok=True)
@lru_cache(55)
def read(i):
    p=Path('feat')/(fs[i].stem+'.npz')
    for _ in range(240):
        if p.exists():break
        time.sleep(.25)
    with np.load(p) as a:return a['k'][:,:2].copy(),a['d'].astype('f')
def pairpath(i,j):return Path(f'pairs/{i:04}_{j:04}.npz')
def pair(ij):
    i,j=sorted(ij);name=pairpath(i,j)
    if name.exists():return
    a,x=read(i);b,y=read(j)
    cv.setRNGSeed(i*10000+j)
    fl=cv.flann_Index(y,dict(algorithm=1,trees=2))
    m,ds=fl.knnSearch(x,2,params=dict(checks=28))
    rat=ds[:,0]/np.maximum(ds[:,1],1)
    k=np.where(rat<.79**2)[0]
    k=k[np.argsort(rat[k])];_,idx=np.unique(m[k,0],return_index=True)
    k=k[np.sort(idx)]
    p=np.stack([k,m[k,0]],axis=1).astype(np.uint32)
    F=None
    if len(k)>=18:
        F,mask=cv.findFundamentalMat(a[p[:,0]],b[p[:,1]],cv.USAC_MAGSAC,1.8,.999,3000)
    if F is not None:p=p[mask.ravel()>0]
    else:p=p[:0];F=np.zeros((3,3))
    if len(p):
        A,B=a[p[:,0]],b[p[:,1]]
        motion=float(np.median(np.linalg.norm(A-B,axis=1)))
        span=float(np.prod(A.std(0)/[200,380])**.5)
    else:motion=0;span=0
    np.savez(name,p=p,F=F,meta=[len(p),len(idx),motion,span])
    return len(p)
def work(pairs):
    t=time.perf_counter();res=[]
    with ThreadPoolExecutor(8) as pool:
        for i,n in enumerate(pool.map(pair,pairs)):
            if n is not None:res.append(n)
            if i%300==299:print(i+1,len(res),round(time.perf_counter()-t,2),flush=True)
    print(len(pairs),len(res),time.perf_counter()-t,np.percentile(res,[5,10,25,50,90]) if res else None,flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:work([(i,i+2) for i in range(0,len(fs)-2,2)])
    else:work(json.loads(Path(sys.argv[1]).read_text()))
