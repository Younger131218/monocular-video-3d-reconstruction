"""Optional GPS pairing for single-camera UAV sequences."""
import numpy as np
from PIL import Image


def gps_pairs(a,files,out):
    from scipy.spatial import cKDTree
    ids=list(files);n=len(ids)
    xy=[]
    def dms(v):return float(v[0])+float(v[1])/60+float(v[2])/3600
    try:
        for name in files.values():
            with Image.open(a.source/name) as im:gps=im.getexif().get_ifd(34853)
            xy.append([dms(gps[4])*(-1 if gps[3]=='W' else 1),dms(gps[2])*(-1 if gps[1]=='S' else 1)])
        xy=np.array(xy);xy[:,0]*=np.cos(np.deg2rad(xy[0,1]))
        if np.ptp(xy,axis=0).max()<1e-7:return None
        neighbors=cKDTree(xy).query(xy,k=min(a.nearby+1,n))[1]
    except (KeyError,AttributeError,ZeroDivisionError,TypeError,ValueError,IndexError):
        return None
    pairs={tuple(sorted([i,int(j)])) for i,row in enumerate(neighbors) for j in row if i!=j}
    pairs.update((i,i+1) for i in range(n-1))
    path=out/'pairs.txt'
    path.write_text(''.join(f'{ids[i]} {ids[j]}\n' for i,j in sorted(pairs)))
    return path
