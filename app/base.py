from pathlib import Path
import json,time,numpy as np,cv2 as cv,sys,os
from functools import lru_cache
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)

root=Path('.')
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
 x=np.load('mesh.npz');return x['p'],x['f'],x['n'],x['c']
def project(p,i):
 v=cv.transform(np.ascontiguousarray(p,dtype='f').reshape(-1,1,3),np.c_[R[i],-R[i]@C[i]].astype('f')).reshape(-1,3)
 z=v[:,2];uv=v[:,:2]/np.maximum(.01,z[:,None])
 uv*=(1+D[0]*np.sum(uv*uv,axis=1))[:,None]
 return uv*K[0,0].astype('f')+K[:2,2].astype('f'),z
@lru_cache(30)
def pic(i):
 return cv.imread(str(root/'pool'/names[i]))
