from pathlib import Path
from render import *
import json,struct
out=Path('../../outputs/Phone-Roof')
raw=(out/'Roof.glb').read_bytes()
magic,version,length,n,j=struct.unpack('<4sIIII',raw[:20])
assert length==len(raw) and version==2 and magic==b'glTF'
doc=json.loads(raw[20:20+n])
buf=memoryview(raw)[28+n:]
assert len(buf)==doc['buffers'][0]['byteLength']
def getview(idx):
    v=doc['bufferViews'][idx];return buf[v['byteOffset']:v['byteOffset']+v['byteLength']]
def get(idx):
    a=doc['accessors'][idx]
    x=np.frombuffer(getview(a['bufferView']),{5125:'<u4',5126:'<f4',5121:'uint8'}[a['componentType']]).reshape(a['count'],-1)
    assert np.isfinite(x).all()
    return x
im=cv.imdecode(np.frombuffer(getview(doc['images'][0]['bufferView']),'uint8'),1)
print('texture',im.shape,flush=True)
v=[];t=[];uvv=[];co=[]
for obj in doc['meshes'][0]['primitives']:
    a=obj['attributes']
    points=get(a['POSITION'])
    tri=get(obj['indices']).reshape(-1,3)
    assert tri.max()<len(points)
    t.append(tri.astype('i')+sum(len(x) for x in v))
    v.append(np.stack([points[:,0],-points[:,2],points[:,1]],1).copy())
    if 'TEXCOORD_0'in a:
        uv=get(a['TEXCOORD_0']);assert uv.min()>=0 and uv.max()<=1
        uvv.append(uv*8192-.5);co.append(np.zeros_like(points))
    else:
        uvv.append(np.full((len(points),2),-1.,'f'))
        col=get(a['COLOR_0'])[:,:3].astype('f')/255
        co.append(np.where(col<.0031308,12.92*col,1.055*col**(1/2.4)-.055)*255)
V=np.vstack(v);T=np.vstack(t);UV=np.vstack(uvv);color=np.vstack(co)
print('validated',V.shape,T.shape,V.min(0),V.max(0),flush=True)
def textured(aim,yaw,pitch,width,w,h,cut=True,perspective=None,extra=0.):
 p=V;t=T
 if cut:t=t[(p[t[:,0],1]>-.495)|(p[t[:,0],2]<.12)]
 scene=o.t.geometry.RaycastingScene(6)
 scene.add_triangles(o.core.Tensor(p),o.core.Tensor(t.astype('uint32')))
 a,b=np.deg2rad([yaw,pitch])
 u=np.array([np.cos(a),np.sin(a),0],'f');wz=np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)],'f')
 v=np.cross(wz,u);cam=np.array(aim,'f')+wz*(perspective if perspective else 12)
 out=np.full((h,w,3),[241,244,246],np.uint8)
 for i in range(0,h,120):
    Y,X=np.indices((min(120,h-i),w),dtype='f')
    ofs=((X-w/2)[:,:,None]*u-(Y+i-h/2)[:,:,None]*v)*(width/w)
    if perspective:rays=np.concatenate([np.broadcast_to(cam,ofs.shape),ofs-wz*perspective],axis=2)
    else:rays=np.concatenate([cam+ofs,np.broadcast_to(-wz,ofs.shape)],axis=2)
    hit=scene.cast_rays(o.core.Tensor(rays.astype('f')),nthreads=6)
    ix=hit['primitive_ids'].numpy()
    mask=ix!=scene.INVALID_ID
    if not np.any(mask):continue
    tris=t[ix[mask]];q=hit['primitive_uvs'].numpy()[mask]
    def mix(arr):
        a=arr[tris]
        return a[:,0]+q[:,0:1]*(a[:,1]-a[:,0])+q[:,1:]*(a[:,2]-a[:,0])
    xy=mix(UV);col=mix(color)
    ok=xy[:,0]>=0
    ids=np.rint(xy[ok]).astype('i')
    col[ok]=im[ids[:,1],ids[:,0],::-1]
    out[i:i+120][mask]=np.clip(col,0,255).astype('uint8')
 return out[:,:,::-1].copy()
modes=[([.17,.62,.49],-6,50,13.65,1900,612,True),([4.06,.79,.53],-32,24,4.9,1180,672,True),([-4.6,.83,.61],29,27,4.7,1180,672,True),([.13,.58,.51],180,67,13.5,1700,530,False),([1.63,.16,.4],-20,38,4.6,1200,720,True)]
for i,args in enumerate(modes):
 a=textured(*args)
 cv.imwrite('baked'+str(i)+'.jpg',a,[cv.IMWRITE_JPEG_QUALITY,95])
