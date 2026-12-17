from pathlib import Path
import json,time,numpy as np,cv2 as cv,sys,os
from functools import lru_cache
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)
os.chdir(Path(__file__).resolve().parent)
root=Path('inputs')
out=Path('result')
if (root/'allposes.npz').is_file():
 poses=np.load(root/'allposes.npz')
 R,C,K,D,names=[poses[x] for x in ('R','C','K','D','names')]
 high=np.load(root/'highkeys.npy')
@lru_cache(1)
def o3():
 try:import open3d as o
 except OSError:o=sys.modules['open3d.cpu.pybind']
 return o
def load():
 if not Path('mesh.npz').exists():
    o=o3()
    m=o.io.read_triangle_mesh(str(root/'light.ply'));m.remove_unreferenced_vertices()
    np.savez('mesh.npz',p=np.array(m.vertices,dtype='f'),f=np.array(m.triangles),n=np.array(m.vertex_normals,dtype='f'),c=np.clip(np.asarray(m.vertex_colors)*255,0,255).astype('uint8'))
 x=np.load('mesh.npz');return x['p'],x['f'],x['n'],x['c']
def project(p,i):
 v=cv.transform(np.ascontiguousarray(p,dtype='f').reshape(-1,1,3),np.c_[R[i],-R[i]@C[i]].astype('f')).reshape(-1,3)
 z=v[:,2];uv=v[:,:2]/np.maximum(.01,z[:,None])
 uv*=(1+D[0]*np.sum(uv*uv,axis=1))[:,None]
 return uv*K[0,0].astype('f')+K[:2,2].astype('f'),z
@lru_cache(30)
def pic(i):
 return cv.imread(str(root/'pool'/names[i]))
if __name__=='__main__':
 p,f,n,c=load()
 print(p.shape,len(f))
 x,y,z=p.T
 for i in np.arange(-5.9,6.3,.5):
    w=(x>i)&(x<i+.5)&(y<-.45)&(z>.18)
    if not w.any():continue
    a,b=np.histogram(y[w],bins=np.arange(-1,-.44,.01))
    print('%.1f'%i,w.sum(),np.round(np.percentile(y[w],[10,50,90]),3),round(float(b[np.argmax(a)]),3),np.round(np.percentile(z[w],[5,95,99]),3))
 a,b=np.histogram(x[(y<-.5)&(z>.22)&(z<1.6)],bins=np.arange(-6,6.5,.01))
 from scipy.signal import find_peaks
 s=ndi.gaussian_filter1d(a.astype(float),2.2)
 j=find_peaks(s,distance=22)[0]
 print(list(zip(b[j].round(3).tolist(),np.round(s[j]).tolist())))
 for i in list(range(0,len(C),35)):
    print(i,names[i],np.round(C[i],2),np.round(R[i,2],2))
