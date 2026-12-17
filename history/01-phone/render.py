import sys,os,numpy as np,cv2 as cv,time
try:import open3d as o
except OSError:o=sys.modules['open3d.cpu.pybind']
def render(mesh,aim,yaw,pitch,width,w,h,cut=True,perspective=None):
 p=np.asarray(mesh.vertices)
 t=np.asarray(mesh.triangles)
 if cut: t=t[p[t[:,0],1]>-.51]
 scene=o.t.geometry.RaycastingScene(8)
 scene.add_triangles(o.core.Tensor(p.astype('f')),o.core.Tensor(t.astype('uint32')))
 a,b=np.deg2rad([yaw,pitch])
 u=np.array([np.cos(a),np.sin(a),0],'f');wz=np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)],'f')
 v=np.cross(wz,u)
 cam=np.array(aim,'f')+wz*(perspective if perspective else 12)
 palette=np.asarray(mesh.vertex_colors).astype('f')
 out=np.full((h,w,3),[241,244,246],np.uint8)
 for i in range(0,h,175):
    Y,X=np.indices((min(175,h-i),w),dtype='f')
    ofs=((X-w/2)[:,:,None]*u-(Y+i-h/2)[:,:,None]*v)*(width/w)
    if perspective:
        rays=np.concatenate([np.broadcast_to(cam,ofs.shape),ofs-wz*perspective],axis=2)
    else:rays=np.concatenate([cam+ofs,np.broadcast_to(-wz,ofs.shape)],axis=2)
    hit=scene.cast_rays(o.core.Tensor(rays.astype('f')),nthreads=8)
    ix=hit['primitive_ids'].numpy()
    mask=ix!=scene.INVALID_ID
    if not np.any(mask):continue
    tris=t[ix[mask]]
    q=hit['primitive_uvs'].numpy()[mask]
    cols=palette[tris]
    col=cols[:,0]+q[:,0:1]*(cols[:,1]-cols[:,0])+q[:,1:]*(cols[:,2]-cols[:,0])
    norm=hit['primitive_normals'].numpy()[mask]
    light=(.77+.27*np.abs(norm@np.array([-.33,-.46,.81],'f')))[:,None]
    out[i:i+175][mask]=np.clip((col*1.08-.025)*light*255,0,255).astype('uint8')
 return out[:,:,::-1].copy()
if __name__=='__main__':
 tag=sys.argv[1]
 m=o.io.read_triangle_mesh(tag+'.ply')
 print(m)
 modes=[([.18,.53,.34],-12,52,13.6,1800,760,True),([4.1,.84,.48],-28,32,4.85,1250,680,True),([-4.5,.76,.6],32,29,4.25,1250,680,True)]
 for i,args in enumerate(modes):
    a=render(m,*args)
    cv.imwrite(tag+'_r'+str(i)+'.jpg',a,[cv.IMWRITE_JPEG_QUALITY,95])
