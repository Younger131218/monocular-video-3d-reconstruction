import sys,struct,json,base64,zlib,os,csv
from pathlib import Path
import numpy as np
try: import open3d as o
except OSError:o=sys.modules['open3d.cpu.pybind']
out=Path('../../outputs/Phone-Roof')
src=Path('../phone/viewer.html').read_text(encoding='utf8')
m=o.io.read_triangle_mesh('light.ply')
m.remove_unreferenced_vertices();p=np.asarray(m.vertices);v=np.rint(p*4500)
assert v.min()>-32768 and v.max()<32768
t=np.asarray(m.triangles).astype('<u4');rgb=np.rint(np.asarray(m.vertex_colors)*255).clip(0,255).astype('uint8')
po=np.load('allposes.npz');c=po['C'].astype('<f4')
buf=struct.pack('<III',len(v),len(t),len(c))+v.astype('<i2').tobytes()+rgb.tobytes()
buf+=bytes((-len(buf))%4)+np.diff(t.ravel().astype('int64'),prepend=0).astype('<u4').tobytes()+c.tobytes()
data=base64.b64encode(zlib.compress(buf,6)).decode()
cover=base64.b64encode(Path('baked0.jpg').read_bytes()).decode()
(out/'Viewer.html').write_text(src.replace('__COVER__',cover).replace('__FACES__',f'{len(t):,}').replace('__DATA__',data),encoding='utf8')
sel=set(np.load('highkeys.npy').tolist())
keys=set(json.loads(Path('selected.json').read_text()))
with (out/'CameraPath.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f)
 w.writerow(['frame_0based','time_s','keyframe','depth_reference','x','y','z','look_x','look_y','look_z'])
 times=json.loads(Path('pool.json').read_text())['stats']
 for i,idx in enumerate(po['good']):
    w.writerow([times[idx][0],round(times[idx][1]/1000,4),int(idx in keys),int(i in sel),*np.round(po['C'][i],6),*np.round(po['R'][i,2],6)])
print('packed',len(data),len(v),len(t),len(c))
