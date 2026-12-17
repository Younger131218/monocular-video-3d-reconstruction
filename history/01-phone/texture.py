from ortho import o,np,sys,cv
from pathlib import Path
from scipy.spatial import cKDTree
import time,struct,json
start=time.perf_counter()
P=np.load('allposes.npz');R,C,names,K,D=[P[a] for a in ('R','C','names','K','D')]
sel=np.load('highkeys.npy')
mesh=o.io.read_triangle_mesh('light.ply')
V=np.asarray(mesh.vertices).astype('f');T=np.asarray(mesh.triangles).astype('i')
N=np.asarray(mesh.vertex_normals).astype('f')
color=np.clip(np.asarray(mesh.vertex_colors)*255,0,255).astype('uint8')
mid=V[T].mean(1);norm=N[T].mean(1)
idx=np.argsort(mid[:,0]);x=mid[idx,0]
score=np.zeros(len(T),'f');ids=np.full(len(T),-1,'i')
# select one real source photograph for each face from the visible views
actual=sel[::2]
tw,th=405,720
k=K.copy();k[:2,2]+=.5;k[:2]*=tw/720;k[:2,2]-=.5
def project(p,i):
    mat=k@np.c_[R[i],-R[i]@C[i]]
    X=cv.transform(p.reshape(-1,1,3),mat.astype('f')).reshape(-1,3)
    return X[:,:2]/np.maximum(X[:,2:3],1.e-5),X[:,2]
for n,i in enumerate(actual):
    dep=np.load(f'high/{i:03}.npz')['z']
    ix=idx[np.searchsorted(x,C[i,0]-3.8):np.searchsorted(x,C[i,0]+3.8)]
    uv,z=project(mid[ix],i)
    ok=(z>.23)&(z<4.3)&(uv[:,0]>4)&(uv[:,1]>4)&(uv[:,0]<tw-5)&(uv[:,1]<th-5)
    ix=ix[ok];uv=uv[ok];z=z[ok]
    a,b=np.rint(uv).astype('i').T
    diff=np.abs(dep[b,a]-z)
    reach=.023+z*.035
    ray=C[i].astype('f')-mid[ix];dist=np.linalg.norm(ray,axis=1)
    obliq=(norm[ix]*ray).sum(1)/np.maximum(.001,dist)
    edge=np.minimum(np.minimum(a,tw-a)/28,np.minimum(b,th-b)/38).clip(0,1)
    quality=(np.maximum(.05,obliq)**1.3)*edge/(.36+dist)*(.03+np.exp(-((diff/reach)**2)))
    take=quality>score[ix]
    ids[ix[take]]=n;score[ix[take]]=quality[take]
    if n%50==0:print(n,time.perf_counter()-start,flush=True)
print('assigned',np.mean(ids>=0),np.percentile(score,[0,2,10,25,50,75,95]),time.perf_counter()-start,flush=True)
np.savez('assigned.npz',ids=ids,score=score,sel=actual)
