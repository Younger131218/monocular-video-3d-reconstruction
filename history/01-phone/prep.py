from scene import *
from concurrent.futures import ThreadPoolExecutor
R,C,names,ids,points,colors,K,D=grab()
A,c=align(C,R);p=(np.array(list(points.values()))-c)@A.T
# refine horizon by ground inliers, local upright coords
for i,th in enumerate([.045,.02,.012,.008,.005,.004]):
 n,b=np.histogram(p[:,2],bins=180,range=(-.7,-.26) if i==0 else (-.06,.06))
 z0=b[n.argmax()]+(b[1]-b[0])*.5
 q=p[(np.abs(p[:,2]-z0)<th)&(np.abs(p[:,1])<2)]
 mid=q.mean(0);z=unit(np.linalg.svd(q-mid,full_matrices=False)[2][-1]);z*=np.sign(z[2])
 y=unit(np.cross(z,[1.,0,0]));x=np.cross(y,z)
 c+=A.T@np.array([0,0,mid@z/z[2]]);A=np.stack([x,y,z])@A;p=(np.array(list(points.values()))-c)@A.T
print('floor',len(q),np.percentile((C-c)@A[2],[1,50,99]))
# align long tiled aisle
ca=(C-c)@A.T
sel=(ca[:,1]<-.20)&(np.abs(ca[:,0])<4.0)
slope=np.polyfit(ca[sel,0],ca[sel,1],1)[0];print('slope',slope)
x=unit(np.array([1.,slope,0]));A=np.stack([x,[-x[1],x[0],0],[0,0,1]])@A
R=R@A.T;C=(C-c)@A.T
pts={k:A@(v-c) for k,v in points.items()}
# camera pair selection by shared tracks and triangulation angles
nb=[];cov=[]
for i,U in enumerate(ids):
    quality=np.zeros(len(names));over=np.zeros(len(names))
    for j,V in enumerate(ids):
        if j==i:continue
        base=np.linalg.norm(C[i]-C[j]);cos=R[i,2]@R[j,2]
        if base<.035 or base>1.8 or cos<.32:continue
        common=U&V
        if len(common)<7:continue
        xyz=np.array([pts[k] for k in common])
        a=xyz-C[i];b=xyz-C[j]
        sine=np.linalg.norm(np.cross(a,b),axis=1)/np.maximum(1e-8,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
        angle=np.median(sine)
        # avoid near-zero parallax and very wide baselines
        geom=min(1.,(angle/.105)**1.8,(.235/max(angle,1e-5))**1.5)*min(1.,(.42/base)**1.6)
        quality[j]=geom*(len(common)**.5)*min(1,cos/.9)
        over[j]=min(1.,(angle/.043)**.65)*len(common)**.5
    use=[];qq=quality.copy()
    for l in range(4):
        j=int(qq.argmax())
        if qq[j]<=0:break
        use.append(j);v=(C[j]-C[i]);al=(C-C[i])@v/np.maximum(.00001,np.linalg.norm(C-C[i],axis=1)*np.linalg.norm(v))
        qq*=np.where(al>.82,.56,1);qq[j]=0
    nb.append(use)
    cov.append([j for j in np.argsort(-over)[:16] if over[j]>0])
print('pairs',np.percentile([len(v) for v in nb],[0,10,50]),np.percentile([np.linalg.norm(C[i]-C[j])for i,v in enumerate(nb) for j in v],[5,25,50,75,95]))
print('neighbors',nb[:5])
np.savez('poses.npz',R=R,C=C,names=names,K=K,D=D,A=A,origin=c)
np.savez('sparse.npz',P=np.array(list(pts.values())),rgb=np.array(list(colors.values())))
Path('neigh.json').write_text(json.dumps([nb,cov],default=int))
for i in [0,42,81,118,148,170,199,216,230,255]:print(i,names[i],np.round(C[i],2),np.round(R[i,2],2),nb[i])
