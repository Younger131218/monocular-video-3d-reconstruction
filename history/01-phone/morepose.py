from match import *
import pycolmap as pc
t=time.perf_counter()
sel=json.loads(Path('selected.json').read_text())
sel=np.array(sel)
newp={}
for i in range(len(fs)):
 if i not in sel:
    near=sel[np.argsort(np.abs(sel-i))[:3]]
    newp[i]=[int(j) for j in near if abs(j-i)<=9]
work(sorted({tuple(sorted((i,j))) for i,n in newp.items() for j in n}))
r=pc.Reconstruction('map2/0')
cam=r.camera(1)
reg=sorted([r.image(i) for i in r.reg_image_ids()],key=lambda v:v.name)
im={k:v for k,v in zip(sel,reg)}
pts={i:p.xyz.copy() for i,p in r.points3D.items()}
tr={i:{u:im[i].points2D[u].point3D_id for u in im[i].get_observation_point2D_idxs()} for i in sel}
p=np.load('poses.npz');A,c,K,D=[p[key]for key in ('A','origin','K','D')]
def solve(i):
    if i in im:return im[i].cam_from_world().matrix(),len(tr[i]),0.
    votes={}
    for j in newp[i]:
        with np.load(pairpath(min(i,j),max(i,j))) as f:pairs=f['p']
        if j<i:pairs=pairs[:,::-1]
        for a,b in pairs:
            if b in tr[j]:votes.setdefault(a,tr[j][b])
    if len(votes)<10:return None
    xy=read(i)[0][np.array(list(votes.keys()))];xyz=np.array([pts[k] for k in votes.values()])
    opt=pc.AbsolutePoseEstimationOptions()
    opt.ransac.max_error=2.5;opt.ransac.random_seed=52
    data=pc.estimate_and_refine_absolute_pose(xy,xyz,cam,opt)
    if data is None or data['num_inliers']<16:return None
    T=data['cam_from_world'].matrix()
    err=np.linalg.norm(cam.img_from_cam(xyz@T[:,:3].T+T[:,3])-xy,axis=1)
    return T,int(data['num_inliers']),float(np.median(err[data['inlier_mask']]))
with ThreadPoolExecutor(7) as pool:sol=list(pool.map(solve,range(len(fs))))
good=np.array([i for i,s in enumerate(sol) if s is not None])
scores=np.array([[s[1],s[2]] for s in sol if s is not None])
print('pose',len(good),np.percentile(scores,[0,1,50,90,99,100],axis=0))
T=np.stack([s[0] for s in sol if s is not None])
R=T[:,:,:3]@A.T
C=(-(T[:,:,:3].transpose(0,2,1)@T[:,:,3:])[:,:,0]-c)@A.T
print('C',np.percentile(C,[0,1,50,99,100],axis=0))
print('motion',np.percentile(np.linalg.norm(np.diff(C,axis=0),axis=1),[0,5,25,50,75,95,100]))
names=np.array([fs[i].name for i in good])
np.savez('allposes.npz',R=R,C=C,K=K,D=D,names=names,scores=scores,good=good)
print('time',time.perf_counter()-t)
