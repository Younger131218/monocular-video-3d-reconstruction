from dense import *
import sys,os
t=time.perf_counter()
try:import open3d as o
except OSError:o=sys.modules['open3d.cpu.pybind']
folder=Path('hiclean');size=.008
votes=2
sel=np.load('highkeys.npy');P=np.load('allposes.npz');R,C,names=[P[a] for a in ['R','C','names']]
h,w=np.load(folder/'000.npz')['z'].shape
_,_,k,m=setup(w)
vol=o.pipelines.integration.ScalableTSDFVolume(voxel_length=size,sdf_trunc=size*4,color_type=o.pipelines.integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=3)
kk=o.camera.PinholeCameraIntrinsic(w,h,k[0,0],k[1,1],k[0,2],k[1,2])
for i in sel:
    fname=names[i]
    with np.load(folder/f'{i:03}.npz') as v:
        z=v['z'].astype('f')
        z[v['votes']<votes]=0
    img=cv.imread('pool/'+fname)
    im=cv.remap(img,*m,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    color=o.geometry.Image(cv.cvtColor(im,cv.COLOR_BGR2RGB))
    depth=o.geometry.Image(z)
    rgbd=o.geometry.RGBDImage.create_from_color_and_depth(color,depth,depth_scale=1.,depth_trunc=6,convert_rgb_to_intensity=False)
    T=np.eye(4);T[:3,:3]=R[i];T[:3,3]=-R[i]@C[i]
    vol.integrate(rgbd,kk,T)
me=vol.extract_triangle_mesh()
print('unfiltered',me,time.perf_counter()-t,flush=True)

labels,counts,areas=me.cluster_connected_triangles()
print('connected',np.percentile(counts,[1,50,85,98,99.99]),np.sort(counts)[-16:])
me.remove_triangles_by_mask(np.array(counts)[np.asarray(labels)]<130)
me.remove_unreferenced_vertices()
me=me.filter_smooth_taubin(number_of_iterations=5)
me.compute_vertex_normals()

me=me.simplify_vertex_clustering(voxel_size=.014)
me.remove_unreferenced_vertices()
me=me.filter_smooth_taubin(2)
me.compute_vertex_normals()
np.savez('mesh.npz',p=np.asarray(me.vertices,dtype='f'),f=np.asarray(me.triangles),n=np.asarray(me.vertex_normals,dtype='f'),c=np.clip(np.nan_to_num(np.asarray(me.vertex_colors))*255,0,255).astype('uint8'))
print('Support mesh',me)
