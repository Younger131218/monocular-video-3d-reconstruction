"""Small-scene projective TSDF fusion. Output coordinate system follows the selected pose backend."""
import numpy as np
import cv2 as cv


def make(maps,a,out,log):
    from skimage.measure import marching_cubes
    import trimesh
    if len(maps)<a.votes:raise ValueError('可用视图少于融合票数')
    bag=[]
    for path in maps:
        with np.load(path) as d:
            z,k,t=d['z'],d['K'],d['T']
            y,x=np.where((z>0)&np.isfinite(z))
            skip=max(1,len(y)//2400)
            y,x=y[::skip],x[::skip]
            if len(x):
                pix=np.stack([x,y,np.ones_like(x)],1)
                cam=(pix@np.linalg.inv(k).T)*z[y,x,None]
                bag.append((cam-t[:3,3])@t[:3,:3])
    if not bag:raise ValueError('无有效深度')
    b=np.vstack(bag)
    lo,hi=np.percentile(b,[1,99],axis=0)
    cell=np.max(hi-lo)/a.grid
    if not cell>0:raise ValueError('无有效范围')
    lo-=4*cell;hi+=4*cell
    shape=np.ceil((hi-lo)/cell).astype(int)
    xyz=np.indices(shape,dtype='f').reshape(3,-1).T.copy()
    xyz*=cell;xyz+=lo.astype('f')
    count=np.zeros(len(xyz),np.int32)
    values=np.zeros(len(xyz),'f');colors=np.zeros((len(xyz),3),'f')
    for path in maps:
        with np.load(path) as d:
            z,k,t,rgb=d['z'],d['K'],d['T'],d['rgb']
            proj=(k@t[:3,:]).astype('f')
            h,w=z.shape
            for i in range(0,len(xyz),400000):
                sl=slice(i,i+400000)
                q=cv.transform(xyz[sl].reshape(-1,1,3),proj).reshape(-1,3)
                dep=q[:,2]
                u,v=np.rint(q[:,:2]/np.maximum(1.e-6,dep[:,None])).astype('i').T
                idx=np.where((u>=0)&(u<w)&(v>=0)&(v<h)&(dep>0))[0]
                obs=z[v[idx],u[idx]]
                sdf=(obs-dep[idx])/(cell*3)
                keep=(obs>0)&(np.abs(sdf)<1)
                ids=idx[keep];ix=ids+i
                count[ix]+=1
                values[ix]+=sdf[keep]
                colors[ix]+=rgb[v[ids],u[ids]]
    vol=(values/np.maximum(count,1)).reshape(shape).astype('f')
    valid=(count>=a.votes).reshape(shape)
    if not valid.any():raise ValueError('各深度图缺乏重叠')
    # Mask cubes unless all eight corner samples have independent support.
    mask=valid.copy()
    for j in range(3):mask&=np.roll(mask,1,axis=j)
    mask[0,:,:]=False;mask[:,0,:]=False;mask[:,:,0]=False
    if not mask.any():raise ValueError('无完整体素，请降低 --grid 或检查相机解算。')
    verts,faces,_,_=marching_cubes(vol,0,mask=mask,allow_degenerate=False)
    ids=np.ravel_multi_index(tuple(np.rint(verts).astype(int).T),shape)
    color=np.rint(colors[ids]/np.maximum(count[ids,None],1)).clip(0,255).astype('uint8')
    mesh=trimesh.Trimesh(vertices=verts*cell+lo,faces=faces,vertex_colors=color,process=False)
    groups=trimesh.graph.connected_components(mesh.face_adjacency,min_len=20)
    if len(groups):
        mesh.update_faces(np.concatenate(groups));mesh.remove_unreferenced_vertices()
    mesh.export(str(out/'mesh.glb'))
    mesh.export(str(out/'mesh.ply'))
    log.update(vertices=len(mesh.vertices),faces=len(mesh.faces),voxel_size_local=float(cell),units='relative / local')
