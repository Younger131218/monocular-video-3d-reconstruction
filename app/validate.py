"""Read the emitted Wavefront data, validate referenced maps and check diffuse samples."""
from pathlib import Path
import json,sys,os
import cv2 as cv,numpy as np
def parse(folder):
    obj=folder/'roof.obj'
    lines=obj.read_text(encoding='ascii').splitlines()
    assert lines[1]=='mtllib roof.mtl'
    mats={};tex={};name=None
    for l in (folder/'roof.mtl').read_text(encoding='ascii').splitlines():
        if l.startswith('newmtl '):name=l.split()[1]
        if l.startswith('map_Kd '):
            fn=l.split(' ',1)[1]
            assert Path(fn).name==fn and fn.endswith('.png')
            im=cv.imdecode(np.fromfile(folder/fn,dtype='uint8'),cv.IMREAD_UNCHANGED)
            assert im.ndim==3 and im.shape[2]==3 and max(im.shape)<=4096 and im.std()>3
            tex[name]=im[:,:,::-1];mats[name]=[]
    def values(pref,d):
        data=[l[len(pref):] for l in lines if l.startswith(pref)]
        a=np.fromstring(' '.join(data),sep=' ',dtype='f').reshape(len(data),d)
        assert np.isfinite(a).all()
        return a
    v=values('v ',3);n=values('vn ',3);uv=values('vt ',2)
    assert len(v)==len(n)==len(uv) and uv.min()>=0 and uv.max()<=1 and np.max(abs(np.linalg.norm(n,axis=1)-1))<.0002
    groups={};cur=None
    for line in lines:
        if line.startswith('usemtl '):cur=line[7:];assert cur in mats
        elif line.startswith('g '):key=line[2:];groups[key]=[]
        elif line.startswith('f '):mats[cur].append(line[2:]);groups[key].append(len(mats[cur])-1)
    stats={}
    for key,lst in mats.items():
        f=np.fromstring(' '.join(lst).replace('/',' '),sep=' ',dtype=np.int32).reshape(len(lst),3,3)-1
        assert f.min()>=0 and f.max()<len(v) and (f==f[:,:,:1]).all()
        t=f[:,:,0].copy()
        a,b,c=v[t].transpose(1,0,2)
        cross=np.cross(b-a,c-a)
        assert np.min(np.linalg.norm(cross,axis=1))>1.e-13
        a,b,c=uv[t].astype('d').transpose(1,0,2)
        area=np.abs((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))
        assert np.min(area)>1.e-12,(key,'degenerate UV',int(np.count_nonzero(area<=1.e-12)))
        img=tex[key];p=uv[t].mean(1);x,y=(p*[img.shape[1],img.shape[0]]).astype('i').T
        rgb=img[-y.clip(0,len(img)-1)-1,x.clip(0,img.shape[1]-1)]
        stats[key]=dict(triangles=len(t),size=list(img.shape[:2][::-1]),median_rgb=np.median(rgb,0).astype(int).tolist(),median_chroma=float(np.median(np.ptp(rgb,axis=1))))
        if key=='finish':
            assert np.median(np.ptp(rgb,axis=1))<55 and np.mean(rgb>246)<.01
        mats[key]=t
    assert len(groups)>0 and sum(len(t) for t in mats.values())>0
    assert all(len(t)>0 for t in mats.values())
    if 'finish' in mats:assert sum(len(t) for t in mats.values())==176444
    return dict(vertices=len(v),triangles=sum(len(t) for t in mats.values()),sections=len(groups),maps=stats)
if __name__=='__main__':
 report=parse(Path(sys.argv[1]) if len(sys.argv)>1 else Path('result'))
 print(json.dumps(report,indent=2));print('OBJ/MTL and all referenced textures passed.')
