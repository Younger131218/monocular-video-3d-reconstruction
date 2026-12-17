from pathlib import Path
import shutil,os
R=Path('PhoneOBJ')
a=R/'app';a.mkdir(exist_ok=True)
demo=R/'sample';demo.mkdir(exist_ok=True)
up=Path('../up/rebuild');ph=Path('../phone')
def put(name,s):(a/name).write_text(s,encoding='utf-8')
def read(p):return p.read_text(encoding='utf-8-sig')
for f in ['deck','machines','towers','params','lighting','photo','rect','fit','maps','ground','occlusion','walls','floorfit']:
 put(f+'.py',read(up/(f+'.py')))
for f in [*up.glob('*.jpg'),up/'surfaceZ.npy']:
 if f.stem in 'ortho eastskin westskin cab panel stone unit vent surfaceZ'.split():shutil.copyfile(f,demo/f.name)
b=read(up/'base.py').split("if __name__")[0]
b=b.replace("os.chdir(Path(__file__).resolve().parent)","").replace("Path('inputs')","Path('.')").replace("out=Path('result')","out=Path('result')")
b=b[:b.index(" if not Path('mesh.npz').exists()")]+b[b.index(" x=np.load('mesh.npz')"):]
put('base.py',b)
g=read(up/'geo.py').split('def yup')[0]
put('geo.py',g)
s=read(ph/'dense.py')
put('dense.py',s[:s.index("p=np.load(")]+"""K=np.load('allposes.npz')['K']
D=np.load('allposes.npz')['D']
"""+s[s.index('def setup(w)'):s.index('w,h,k,m=setup(324)')])
for f in ['refine','filterhi']:put(f+'.py',read(ph/(f+'.py')))
s=read(ph/'hifuse.py')
s=s.replace("folder=Path(sys.argv[1]);tag=sys.argv[2];size=float(sys.argv[3])","folder=Path('hiclean');size=.008").replace("votes=int(sys.argv[4]) if len(sys.argv)>4 else 1","votes=2").replace("o.io.write_triangle_mesh(tag+'_raw.ply',me)","")
s=s.split("o.io.write_triangle_mesh(tag+'.ply'")[0]+"""
me=me.simplify_vertex_clustering(voxel_size=.014)
me=me.filter_smooth_taubin(2)
me.compute_vertex_normals()
np.savez('mesh.npz',p=np.asarray(me.vertices,dtype='f'),f=np.asarray(me.triangles),n=np.asarray(me.vertex_normals,dtype='f'),c=np.clip(np.asarray(me.vertex_colors)*255,0,255).astype('uint8'))
print('Support mesh',me)
"""
put('hifuse.py',s)
shutil.copyfile('../rerun/allposes.npz',a/'roof_poses.npz')
put('extract.py',"""from pathlib import Path
import cv2 as cv,numpy as np,time,sys,shutil
cv.setNumThreads(3)
shutil.copyfile(Path(__file__).with_name('roof_poses.npz'),'allposes.npz')
p=np.load('allposes.npz'); selected={int(n.split('.')[0]):str(n) for n in p['names']}
cap=cv.VideoCapture(sys.argv[1])
if not cap.isOpened():raise ValueError('Cannot open phone video')
Path('pool').mkdir()
i=0
while cap.grab():
 if i in selected:
    ok,im=cap.retrieve()
    if not ok or im.shape[:2]!=(1920,1080):raise ValueError('Frame orientation/size mismatch')
    assert cv.imwrite('pool/'+selected.pop(i),cv.resize(im,(720,1280),interpolation=cv.INTER_AREA),[cv.IMWRITE_JPEG_QUALITY,95])
 if i%1800==0:print(i,'frames decoded',flush=True)
 i+=1
cap.release()
if selected:raise RuntimeError('Incomplete input video')
print('Poses',len(p['names']),'frames',i)
""")
s=read(Path('../bench/sfm.py')).replace('from PIL import Image','').replace('    from pairing import gps_pairs','    # fixed-lens video input only').replace("    rec.export_PLY(out/'sparse.ply')","")
s=s[:s.index("        if a.mode=='uav':")]+s[s.index("    ext=pc.FeatureExtractionOptions()"):]
s=s[:s.index("    path=gps_pairs")]+'''    if a.exhaustive:
        pc.match_exhaustive(db,matching_options=mt,device=dev)
        log['pairs']='all'
'''+s[s.index("    else:\n        pair=pc.Sequential"):]
s=s.replace('或使用 DA3 路径','或调整采集间隔')
put('sfm.py',s)
st=read(Path('../bench/stereo.py'));put('stereo.py',st[:st.index('def stats')]+st[st.index('def stats'):st.index('def train')] if 'def train' in st else st)
