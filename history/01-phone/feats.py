import cv2 as c, numpy as np,time,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
c.setNumThreads(1)
folder=Path('feat');folder.mkdir(exist_ok=True)
files=sorted(Path('pool').glob('*.jpg'))
def go(f):
 out=folder/(f.stem+'.npz')
 if out.exists():return
 im=c.imread(str(f),0)
 sift=c.SIFT_create(nfeatures=3750,contrastThreshold=.020,edgeThreshold=13)
 k,d=sift.detectAndCompute(im,None)
 xy=np.array([[p.pt[0]+.5,p.pt[1]+.5,p.size,p.response] for p in k],'f')
 # retain strongest per near-identical location
 _,j=np.unique(np.rint(xy[:,:2]*2).astype('i'),axis=0,return_index=True)
 j=j[np.argsort(-xy[j,-1])][:2850]
 xy=xy[j];d=d[j];d=np.sqrt(d/(d.sum(axis=1,keepdims=True)+1.e-6))
 np.savez(out,k=xy,d=np.round(d*510).clip(0,255).astype('uint8'))
 return len(xy)
t=time.perf_counter();res=[]
with ThreadPoolExecutor(8) as pool:
 for i,n in enumerate(pool.map(go,files)):
    if n:res.append(n)
    if i%100==99:print(i+1,round(time.perf_counter()-t,2),flush=True)
print(len(files),time.perf_counter()-t,np.percentile(res,[10,50,90]))
