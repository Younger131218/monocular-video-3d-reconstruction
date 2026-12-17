"""Only for the synthetic fixtures in samples.py. Reference geometry never enters reconstruction."""
import numpy as np,json,csv
from pathlib import Path
from scipy.spatial import cKDTree
import cv2 as cv
import trimesh


def read(p):return json.loads(p.read_text(encoding='utf8'))


def aligned(folder,fixtures):
    pose=read(folder/'poses.json')
    actual=read(fixtures/'uav_truth.json')
    true=[];est=[]
    for e in pose:
        key=e['original']
        if key.startswith('frame_'):
            a=np.linspace(-.77,.77,72)[int(key[6:])]
            true.append([21*np.sin(a),-21*np.cos(a),14+2*np.cos(3*a)])
        else:true.append(actual[key])
        est.append(np.linalg.inv(e['T'])[:3,3])
    X=np.vstack(est);Y=np.vstack(true)
    x=X-X.mean(0);y=Y-Y.mean(0)
    u,s,v=np.linalg.svd(x.T@y)
    d=np.sign(np.linalg.det(u@v))
    rot=u@np.diag([1,1,d])@v
    scale=(s[0]+s[1]+s[2]*d)/(x*x).sum()
    mesh=trimesh.load(folder/'mesh.ply',process=False)
    mesh.vertices=(mesh.vertices-X.mean(0))@rot*scale+Y.mean(0)
    return mesh,float(np.sqrt(np.mean(np.sum((x@rot*scale-y)**2,axis=1))))


def score3d(folder,fixtures):
    mesh,rmse=aligned(folder,fixtures)
    p=np.asarray(mesh.vertices)
    roofs=[];boxes=read(fixtures/'boxes3d.json')
    dist=np.abs(p[:,2]);roof_flat=np.zeros(len(p),bool)
    for x0,y0,h,x1,y1 in boxes:
        inside=(p[:,0]>x0)&(p[:,0]<x1)&(p[:,1]>y0)&(p[:,1]<y1)
        dx=np.maximum(x0-p[:,0],p[:,0]-x1);dy=np.maximum(y0-p[:,1],p[:,1]-y1)
        dist[inside]=np.sqrt(np.minimum(dx[inside]**2,dy[inside]**2)+p[inside,2]**2)
        xx,yy=np.meshgrid(np.arange(x0+.1,x1,.2),np.arange(y0+.1,y1,.2))
        roofs.append(np.column_stack([xx.ravel(),yy.ravel(),np.full(xx.size,h)]))
    for x0,y0,h,x1,y1 in boxes:
        dx=np.maximum(x0-p[:,0],p[:,0]-x1);dy=np.maximum(y0-p[:,1],p[:,1]-y1)
        dz=np.maximum(0,np.maximum(-p[:,2],p[:,2]-h))
        dr=np.hypot(np.maximum(0,dx),np.maximum(0,dy))
        wall=np.hypot(np.where((dx<0)&(dy<0),np.minimum(-dx,-dy),dr),dz)
        roof=np.hypot(dr,p[:,2]-h)
        dist=np.minimum(dist,np.minimum(roof,wall))
    near=cKDTree(p).query(np.vstack(roofs))[0]
    return dict(camera_rmse_m=rmse,vertex_distance_median_m=float(np.median(dist)),vertex_distance_p90_m=float(np.percentile(dist,90)),
        roof_coverage_50cm=float(np.mean(near<.5)),vertices_near_50cm=float(np.mean(dist<.5)))


def score_sat(folder,fixtures):
    from scipy.optimize import linear_sum_assignment
    with (folder/'buildings.csv').open(encoding='utf-8-sig') as f:pred=np.array(list(csv.reader(f))[1:],float)
    gt=np.loadtxt(fixtures/'truth.csv',delimiter=',',skiprows=1)
    truth=(gt[:,1:3]+gt[:,3:5]-1)/2
    err=np.linalg.norm(pred[:,None,1:3]-truth[None,:,:],axis=2)
    i,j=linear_sum_assignment(err)
    good=err[i,j]<10
    height=np.abs(pred[i[good],3]-gt[j[good],5])
    im=cv.imdecode(np.fromfile(str(folder/'footprints.png'),dtype='uint8'),0)>0
    gtmask=np.zeros_like(im)
    for _,x,y,x2,y2,z in gt.astype(int):gtmask[y:y2,x:x2]=True
    return dict(match_within_10px=int(good.sum()),mask_iou=float((im&gtmask).sum()/(im|gtmask).sum()),height_mae_m=float(np.mean(height)) if len(height) else None)


if __name__=='__main__':
    import sys
    for name in sys.argv[2:]:
        d=Path(name)
        score=score_sat if (d/'buildings.csv').exists() else score3d
        res=score(d,Path(sys.argv[1]))
        print(d,res)
        (d/'fixture_score.json').write_text(json.dumps(res,indent=2))
