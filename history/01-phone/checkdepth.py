from dense import *
def roi(xyz):
 x,y,z=xyz.transpose(2,0,1)
 return (x>-5.94)&(x<6.36)&(y>-.95)&(y<2.18)&(z>-.066)&(z<1.85)
SAVE=Path(sys.argv[2] if len(sys.argv)>2 else 'clean');SAVE.mkdir(exist_ok=True)
src=Path(sys.argv[1]) if len(sys.argv)>1 else dest
zall=[];csts=[]
for i in range(len(names)):
    with np.load(src/f'{i:03}.npz') as f:zall.append(f['z']);csts.append(f['cost'])
h,w=zall[0].shape
_,_,k,m=setup(w)
yy,xx=np.indices((h,w),dtype='f')
dirs=np.stack([xx,yy,np.ones_like(xx)],2)@np.linalg.inv(k).astype('f').T
def clean(i):
 z=zall[i]
 r=R[i].astype('f')
 world=cv.transform(dirs,r.T)*z[...,None]+C[i].astype('f')
 ok=roi(world)&(z>.21)&(z<5.8)
 val=z.copy();votes=np.zeros((h,w),'uint8')
 for j in cov[i][:10]:
    a=k@R[j]
    t=np.c_[a,-a@C[j]]
    q=cv.transform(world,t.astype('f'))
    dx,dy,dp=cv.split(q)
    u=cv.divide(dx,dp);v=cv.divide(dy,dp)
    alt=cv.remap(zall[j],u,v,cv.INTER_NEAREST)
    good=(alt>.1)&(np.abs(alt-dp)<.012+.022*dp)
    weight=(R[i,2]@R[j,2]-(C[i]-C[j])@R[i,2]/np.maximum(dp,.15))
    val+=np.where(good,z+np.clip((alt-dp)*weight,-.04,.04),0)
    votes+=good
 ok&=(votes>=1)
 z=np.where(ok,val/(1+votes),0).astype('f')
 # remove isolated returns and keep small surfaces
 support=cv.boxFilter(ok.astype('f'),-1,(5,5))
 z[(support<.23)&(votes<3)]=0
 np.savez(SAVE/f'{i:03}.npz',z=z,votes=votes)
 return np.count_nonzero(z),np.count_nonzero(z*(votes>=2))
t=time.perf_counter()
with ThreadPoolExecutor(6) as pool:freq=np.array(list(pool.map(clean,range(len(names)))))
print('clean',time.perf_counter()-t,freq.sum(0),np.percentile(freq,[10,50,90],axis=0))
