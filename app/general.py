"""CPU reconstruction of other single-lens video clips. Does not use roof priors."""
import sys,time,json,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np, cv2 as cv
import sfm
from objwriter import Writer,bake_mesh
from base import o3
o=o3()
src=Path(sys.argv[1]);fps=float(sys.argv[2]);grid=int(sys.argv[3]);limit=int(sys.argv[4])
cap=cv.VideoCapture(str(src))
if not cap.isOpened():raise ValueError('Cannot decode video')
frames=int(cap.get(cv.CAP_PROP_FRAME_COUNT));rate=cap.get(cv.CAP_PROP_FPS) or 25;cap.release()
if frames>0:fps=min(fps,rate/max(1,math.ceil(frames/limit)))
a=SimpleNamespace(mode='video',source=src,res=1280,dense_res=720,fps=fps,diff=2.,focal=None,threads=8,features=4096,quick=False,ann=False,incremental=False,exhaustive=False,overlap=7)
out=Path('.');log={};t0=time.perf_counter()
def mark(phase):print(phase,round(time.perf_counter()-t0,1),'s',flush=True)
folder,files,size,scale=sfm.inputs(a,out,log)
a.exhaustive=len(files)<22
mark('decode')
views,pts=sfm.solve(a,out,folder,files,size,scale,log,mark)
print('Registered',len(views),'of',len(files),'mean reprojection error',round(float(log['reprojection_px']),3),flush=True)
if len(views)<4:raise RuntimeError('Need at least four registered views with parallax.')
(out/'depth').mkdir()
maps=sfm.depth_maps(a,out,folder,views,pts,log);mark('stereo')
cloud=np.array(list(pts.values()),dtype='f')
lo,hi=np.percentile(cloud,[2,98],axis=0)
span=float((hi-lo).max())
if not np.isfinite(span) or span<1e-7:raise RuntimeError('Insufficient baseline')
cell=span/grid
vol=o.pipelines.integration.ScalableTSDFVolume(voxel_length=cell,sdf_trunc=cell*4,color_type=o.pipelines.integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=3)
for file in maps:
 with np.load(file) as data:
    z,k,T,rgb=[data[q] for q in ['z','K','T','rgb']]
    h,w=z.shape
    if not (z>0).any():continue
    clip=float(np.percentile(z[z>0],98.5))
    # Open3D requires row-major storage, even for transposed stereo pairs.
    z=np.ascontiguousarray(np.where((z>0)&(z<clip)&np.isfinite(z),z,0),dtype='f')
    image=o.geometry.RGBDImage.create_from_color_and_depth(o.geometry.Image(np.ascontiguousarray(rgb,dtype='uint8')),o.geometry.Image(z),depth_scale=1.,depth_trunc=clip,convert_rgb_to_intensity=False)
    cam=o.camera.PinholeCameraIntrinsic(w,h,k[0,0],k[1,1],k[0,2],k[1,2])
    vol.integrate(image,cam,T)
mesh=vol.extract_triangle_mesh()
if not len(mesh.triangles):raise RuntimeError('No stable surface. Use a video with slower motion and overlap.')
labels,counts,_=mesh.cluster_connected_triangles()
mesh.remove_triangles_by_mask(np.asarray(counts)[np.asarray(labels)]<min(90,max(counts)))
mesh.remove_unreferenced_vertices()
if len(mesh.triangles)>370000:
 mesh=mesh.simplify_vertex_clustering(voxel_size=1.7*cell)
mesh.remove_degenerate_triangles();mesh.remove_unreferenced_vertices()
mesh=mesh.filter_smooth_taubin(2)
mesh.compute_vertex_normals()
v,n,c,f=[np.asarray(item) for item in (mesh.vertices,mesh.vertex_normals,mesh.vertex_colors,mesh.triangles)]
clean=np.isfinite(v).all(1)&np.isfinite(n).all(1)&(np.linalg.norm(n,axis=1)>.99)&np.isfinite(c).all(1)
f=f[clean[f].all(1)]
if len(f)<50:raise RuntimeError('Too few reliable surfaces')
mark('fuse')
w=Writer();bake_mesh(w,v,f,n,np.clip(c*255,0,255));w.close()
mark('export')
print(json.dumps({k:log[k] for k in ['frames_read','selected','registered','sparse_points','reprojection_px','depth_views']}))
