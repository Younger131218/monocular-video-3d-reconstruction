from ortho import o,np,sys
import time,os
t=time.perf_counter()
from scipy.spatial import cKDTree
m=o.io.read_triangle_mesh('surface.ply')
print(m,time.perf_counter()-t,flush=True)
# Retain major connected observed surfaces; no global hole filling outside vicinity.
labels,counts,areas=m.cluster_connected_triangles()
keep=np.asarray(counts)[np.array(labels)]>=700
m.remove_triangles_by_mask(~keep);m.remove_unreferenced_vertices()
m.compute_vertex_normals()
print('large parts',m,time.perf_counter()-t,flush=True)
cloud=o.geometry.PointCloud()
cloud.points=m.vertices;cloud.colors=m.vertex_colors;cloud.normals=m.vertex_normals
cloud=cloud.voxel_down_sample(.0115)
cloud.normalize_normals()
print('voxelized',cloud,time.perf_counter()-t,flush=True)
o.io.write_point_cloud('scan.ply',cloud)
m2,den=o.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud,depth=10,scale=1.035,linear_fit=True,n_threads=9)
print('poisson',m2,np.percentile(den,[0,5,20,50,90]),time.perf_counter()-t,flush=True)
P=np.asarray(m2.vertices)
dist=cKDTree(np.asarray(cloud.points)).query(P,workers=8)[0]
# allow only local bridges across short cracks
m2.remove_vertices_by_mask((dist>.033)|(np.asarray(den)<6.8))
m2.remove_unreferenced_vertices()
labels,counts,areas=m2.cluster_connected_triangles()
m2.remove_triangles_by_mask(np.asarray(counts)[np.array(labels)]<170)
m2.remove_unreferenced_vertices()
m2.compute_vertex_normals()
print('trimmed',m2,time.perf_counter()-t,flush=True)
o.io.write_triangle_mesh('regular.ply',m2)
small=m2.simplify_vertex_clustering(voxel_size=.014)
small=small.filter_smooth_taubin(2)
small.compute_vertex_normals()
o.io.write_triangle_mesh('light.ply',small)
print('light',small,time.perf_counter()-t,flush=True)
