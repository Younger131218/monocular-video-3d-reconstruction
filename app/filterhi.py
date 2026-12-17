from dense import *
sel=np.load('highkeys.npy');P=np.load('allposes.npz');R,C,names=[P[a] for a in ['R','C','names']]
path=Path('high')
out=Path('hiclean');out.mkdir(exist_ok=True)
w,h,k,m=setup(405)
yy,xx=np.indices((h,w),dtype='f')
dirs=np.stack([xx,yy,np.ones_like(xx)],2)@np.linalg.inv(k).astype('f').T
@lru_cache(90)
def depth(i):
 with np.load(path/f'{i:03}.npz') as v:
    z=v['z'].copy()
    return cv.medianBlur(z,3),v['cost']
def process(i):
 z,cost=depth(i)
 world=cv.transform(dirs,R[i].T.astype('f'))*z[...,None]+C[i].astype('f')
 x,y,alt=cv.split(world)
 ok=(x>-5.91)&(x<6.34)&(y>-.93)&(y<2.06)&(alt>-.05)&(alt<1.74)&(z>.25)&(z<4.5)&(cost<54)
 # prefer adjacent and repeated passes
 base=np.linalg.norm(C[sel]-C[i],axis=1)
 sim=R[sel,2]@R[i,2]
 dot=sim*1.05-base*.80
 dot[(base<.035)|(sim<.48)|(base>1.3)]=-100
 J=[j for j in np.argsort(-dot)[:14] if dot[j]>-1]
 votes=np.zeros((h,w),np.uint8);conflict=np.zeros_like(votes)
 total=z.copy();sumw=np.ones_like(z)
 for ind in J:
    j=sel[ind];zj,_=depth(j)
    a=k@R[j];t=np.c_[a,-a@C[j]]
    q=cv.transform(world,t.astype('f'))
    dx,dy,dp=cv.split(q)
    u=cv.divide(dx,dp);v=cv.divide(dy,dp)
    sample=cv.remap(zj,u,v,cv.INTER_NEAREST)
    delta=sample-dp
    tol=.009+.018*dp
    good=(sample>.1)&(np.abs(delta)<tol)
    conflict+=((delta>tol*2.5)&(dp>0))
    weight=np.where(good,1.-np.minimum(1,np.abs(delta)/np.maximum(.001,tol))**2,0)
    total+=weight*(z+delta);sumw+=weight
    votes+=good
 # cross-view depth consistency and local support
 ok&=((votes>=2)|((votes==1)&(conflict<=1)&(cost<=36)))&(conflict<=votes*2+1)
 support=cv.blur(ok.astype('f'),(7,7))
 ok&=(support>.29)|(votes>=4)
 z=np.where(ok,total/sumw,0).astype('f')
 # keep holes for unsupported areas
 smooth=cv.medianBlur(z,3)
 z[ok]=np.where(np.abs(smooth[ok]-z[ok])<.01+.02*z[ok],smooth[ok],z[ok])
 np.savez(out/f'{i:03}.npz',z=z,votes=votes)
 return np.count_nonzero(z),np.count_nonzero(z*(votes>=2))
t=time.perf_counter()
with ThreadPoolExecutor(7) as tp:counts=np.array(list(tp.map(process,sel)))
print('filtered',time.perf_counter()-t,counts.sum(0),np.percentile(counts,[10,50,90],axis=0))
