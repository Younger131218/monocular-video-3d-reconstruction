from base import *
import struct
o=o3()
file=Path(sys.argv[1]) if len(sys.argv)>1 else out/'Roof-V2.glb'
raw=file.read_bytes()
magic,version,length,n,j=struct.unpack('<4sIIII',raw[:20])
assert length==len(raw) and version==2 and magic==b'glTF'
doc=json.loads(raw[20:20+n])
buf=memoryview(raw)[28+n:]
assert len(buf)==doc['buffers'][0]['byteLength']
def getview(idx):
    v=doc['bufferViews'][idx];return buf[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']]
def get(idx):
    a=doc['accessors'][idx]
    x=np.frombuffer(getview(a['bufferView']),{5125:'<u4',5126:'<f4',5121:'uint8',5123:'<u2'}[a['componentType']]).reshape(a['count'],-1)
    assert np.isfinite(x).all()
    return x
ims=[cv.imdecode(np.frombuffer(getview(im['bufferView']),'uint8'),1) for im in doc['images']]
v=[];t=[];uvv=[];co=[];idx=[];groups=[];names=[]
for zmesh,mesh in enumerate(doc['meshes']):
 names.append(mesh.get('name','original'))
 for obj in mesh['primitives']:
    a=obj['attributes']
    points=get(a['POSITION'])
    tri=get(obj['indices']).reshape(-1,3)
    assert tri.max()<len(points)
    if 'V2' in str(file):assert np.max(abs(np.linalg.norm(get(a['NORMAL']),axis=1)-1))<.01
    t.append(tri.astype('i')+sum(len(x) for x in v))
    v.append(np.stack([points[:,0],-points[:,2],points[:,1]],1).copy())
    i=-1
    if 'TEXCOORD_0'in a:
        uv=get(a['TEXCOORD_0']);assert uv.min()>=0 and uv.max()<=1
        i=doc['materials'][obj['material']]['pbrMetallicRoughness']['baseColorTexture']['index']
        uvv.append(uv*np.array(ims[i].shape[1::-1],'f')-.5)
    else:uvv.append(np.full((len(points),2),-1.,'f'))
    idx.append(np.full(len(tri),i,'i'));groups.append(np.full(len(tri),zmesh,'i'))
    if 'COLOR_0' in a:
        col=get(a['COLOR_0'])[:,:3];col=col.astype('f')/np.iinfo(col.dtype).max
        co.append(np.where(col<.0031308,12.92*col,1.055*col**(1/2.4)-.055))
    else:co.append(np.ones_like(points))
V=np.vstack(v);T=np.vstack(t);UV=np.vstack(uvv);color=np.vstack(co);idx=np.concatenate(idx);groups=np.concatenate(groups)
print('validated',V.shape,T.shape,V.min(0),V.max(0),names,flush=True)
def render(aim,yaw,pitch,width,w,h,cut=(),perspective=None,ss=2):
 p=V;use=~np.isin(groups,[i for i,name in enumerate(names) if name[:2] in cut])
 if 'V2' not in str(file) and cut:use&=(p[T[:,0],1]>-.495)|(p[T[:,0],2]<.105)
 t=T[use];mats=idx[use]
 scene=o.t.geometry.RaycastingScene(6)
 scene.add_triangles(o.core.Tensor(p),o.core.Tensor(t.astype('uint32')))
 a,b=np.deg2rad([yaw,pitch])
 u=np.array([np.cos(a),np.sin(a),0],'f');wz=np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)],'f')
 v=np.cross(wz,u);cam=np.array(aim,'f')+wz*(perspective if perspective else 12)
 h*=ss;w*=ss
 out=np.full((h,w,3),[239,243,245],np.uint8)
 for i in range(0,h,96):
    Y,X=np.indices((min(96,h-i),w),dtype='f')
    ofs=((X+.5-w/2)[:,:,None]*u-(Y+i+.5-h/2)[:,:,None]*v)*(width/w)
    if perspective:rays=np.concatenate([np.broadcast_to(cam,ofs.shape),ofs-wz*perspective],axis=2)
    else:rays=np.concatenate([cam+ofs,np.broadcast_to(-wz,ofs.shape)],axis=2)
    hit=scene.cast_rays(o.core.Tensor(rays.astype('f')),nthreads=6)
    ix=hit['primitive_ids'].numpy()
    mask=ix!=scene.INVALID_ID
    if not np.any(mask):continue
    ids=ix[mask];tris=t[ids];q=hit['primitive_uvs'].numpy()[mask];tex=mats[ids]
    def mix(arr):
        a=arr[tris];return a[:,0]+q[:,0:1]*(a[:,1]-a[:,0])+q[:,1:]*(a[:,2]-a[:,0])
    xy=mix(UV);col=mix(color)*255
    for mat in np.unique(tex):
        if mat==-1:continue
        ok=tex==mat;uv=xy[ok];im=ims[mat]
        for k in range(0,len(uv),30000):
            sub=uv[k:k+30000];c=cv.remap(im,sub[:,None,:],None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
            col[np.flatnonzero(ok)[k:k+30000]]*=c[:,0,::-1]/255
    out[i:i+96][mask]=np.clip(col,0,255).astype('uint8')
 return cv.resize(out[:,:,::-1],(w//ss,h//ss),interpolation=cv.INTER_AREA)
modes={'base':([-2.071,-.142,.016],158,43,1.94,1500,800,(),2.45),
'corner':([-4.65,-.27,.781],139,19,3.46,1380,900,('09','10','11','12','13'),4.6),
'all':([.20,.60,.84],166,49,13.63,2000,904,(),None),
'detail':([-1.954,-.121,.025],-33,40,1.55,1240,712,('06',),2.25),
'side':([-3.23,-.185,.708],142,26,5.94,1240,712,(),7.80),
'view':([.19,.58,.61],172,65,13.19,2000,758,(),None),
'inside':([.18,.68,.76],-7,46,13.41,2000,755,('06','07','08'),None),
'ac':([1.16,.32,.33],-21,30,4.8,1550,780,('06',),5.8),
'west':([-4.04,1.07,.72],36,25,4.24,1330,840,('06','08'),5.9),
'east':([4.06,1.07,.72],-36,25,4.24,1330,840,('06','07'),5.9)}
for key in sys.argv[2:] or modes:
 t0=time.perf_counter();img=render(*modes[key])
 cv.imwrite(('old-' if 'V2' not in str(file) else '')+key+'-view.jpg',img,[cv.IMWRITE_JPEG_QUALITY,96]);print(key,round(time.perf_counter()-t0,1),flush=True)
