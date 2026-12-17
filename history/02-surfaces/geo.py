from base import *
import struct
from collections import defaultdict
from math import pi,sin,cos
groups=defaultdict(lambda:defaultdict(list))
group='Deck'
def use(name):
 global group
 group=name
def unit(v):return v/np.maximum(1e-12,np.linalg.norm(v,axis=-1,keepdims=True))
def rgb(v):return np.asarray(v).astype('f')
def put(v,f,c=(255,255,255),uv=None,tex=None,n=None):
 v=np.asarray(v,dtype='f').reshape(-1,3);f=np.asarray(f,dtype='i').reshape(-1,3)
 cc=np.broadcast_to(np.asarray(c,dtype='f'),v.shape)
 groups[group][tex].append((v,f,cc,uv,n))
def face(v,c=(255,255,255),tex=None,uv=None):
 if tex and uv is None:uv=[[0,1],[1,1],[1,0],[0,0]]
 put(v,[[0,1,2],[0,2,3]],c,uv,tex)
# flat normal per plane; right handed local coordinates
corners=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*.5
order=np.array([[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7],[3,2,1,0]])
qtri=np.array([[0,1,2],[0,2,3]])
bi=(qtri[None]+4*np.arange(6)[:,None,None]).reshape(-1,3)
def block(center,dim,c,mat=None,shade=(.89,.74,.78,.84,1.07,.52)):
 v=(corners*dim)
 if mat is not None:v=v@mat
 v+=center
 cc=np.repeat(np.array(shade)[:,None]*rgb(c),4,axis=0)
 put(v[order],bi,cc)
def beam(a,b,width,height,c):
 a=np.array(a);b=np.array(b);ex=unit(b-a)
 ey=unit(np.cross([0,0,1] if abs(ex[2])<.995 else [0,1,0],ex))
 block((a+b)*.5,[np.linalg.norm(b-a),width,height],c,np.stack([ex,ey,np.cross(ex,ey)]))
def rod(a,b,r,c,k=9,r1=None,cap=True):
 a=np.array(a);b=np.array(b);d=unit(b-a)
 u=unit(np.cross(d,[0,0,1] if abs(d[2])<.95 else [1,0,0]));v=np.cross(d,u)
 t=(np.arange(k)*2*pi/k)[:,None]
 nr=u*np.cos(t)+v*np.sin(t);idx=np.arange(k);j=(idx+1)%k
 verts=np.concatenate([a+r*nr,b+(r if r1 is None else r1)*nr])
 faces=np.concatenate([np.stack([idx,j,j+k],1),np.stack([idx,j+k,idx+k],1)])
 col=rgb(c)*np.clip(.79+nr@np.array([-.15,-.22,.34])[:,None],.42,1.14)
 put(verts,faces,np.tile(col,(2,1)),n=np.tile(nr,(2,1)))
 if cap:
    g=np.arange(1,k-1);f=np.stack([g*0,g,g+1],1)
    put(verts,np.vstack([f[:,::-1],f+k]),np.repeat(rgb(c)[None,:]*np.array([[.59],[1.06]]),k,axis=0))
def ring(cx,cy,z,r,w,h,c,k=48):
 t=(np.arange(k)*pi*2/k)[:,None];d=np.hstack([np.cos(t),np.sin(t),t*0])
 a0=np.array([cx,cy,z-h/2])+d*(r-w);a1=a0+2*w*d;a2=a1+[0,0,h];a3=a0+[0,0,h]
 idx=np.arange(k);j=(idx+1)%k
 faces=np.vstack((np.stack([idx,j,j+k],1),np.stack([idx,j+k,idx+k],1)))
 for v,u,s in [(a0,a1,.55),(a1,a2,.83),(a2,a3,1.15),(a3,a0,.74)]:
    put(np.vstack([v,u]),faces,rgb(c)*s)
def yup(v):return np.stack((v[:,0],v[:,2],-v[:,1]),1).astype('<f4')
def export(path):
 doc={'asset':{'version':'2.0','generator':'Rooftop V2 | registered multi-view texture and fitted site geometry','extras':{'units':'relative, uncalibrated','source':'roof-input.mp4'}},'extensionsUsed':['KHR_materials_unlit'],'scene':0,'scenes':[{'nodes':[]}],'nodes':[],'meshes':[],'materials':[],'buffers':[{}],'bufferViews':[],'accessors':[],'images':[],'textures':[],'samplers':[{'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071}]}
 from lighting import scene_from,occlusion
 scene=scene_from(groups)
 data=bytearray();mats={}
 def view(raw,target=None):
    i=len(doc['bufferViews']);obj={'buffer':0,'byteOffset':len(data),'byteLength':len(raw)}
    if target:obj['target']=target
    doc['bufferViews'].append(obj);data.extend(raw);data.extend(bytes((-len(data))%4));return i
 def attr(a,typ,norm=False):
    i=len(doc['accessors'])
    obj={'bufferView':view(a.tobytes(),34963 if typ=='SCALAR' else 34962),'componentType':{'f':5126,'L':5125,'I':5125,'B':5121,'H':5123}[a.dtype.char],'count':int(len(a)),'type':typ}
    if norm:obj['normalized']=True
    if a.dtype.char=='f':
        obj['min']=a.min(0).tolist();obj['max']=a.max(0).tolist()
    doc['accessors'].append(obj);return i
 total=0
 for name,g in groups.items():
    nodeid=len(doc['nodes']);doc['nodes'].append({'name':name,'mesh':nodeid});doc['scenes'][0]['nodes'].append(nodeid)
    mesh={'name':name,'primitives':[]};doc['meshes'].append(mesh)
    for tex,pieces in g.items():
        if tex not in mats:
            mat={'name':Path(tex).stem if tex else 'Metal and concrete','pbrMetallicRoughness':{'metallicFactor':0.,'roughnessFactor':.92},'doubleSided':True,'extensions':{'KHR_materials_unlit':{}}}
            if tex:
                i=len(doc['images'])
                doc['images'].append({'name':Path(tex).stem,'bufferView':view(Path(tex).read_bytes()),'mimeType':'image/jpeg'})
                doc['textures'].append({'source':i,'sampler':0})
                mat['pbrMetallicRoughness']['baseColorTexture']={'index':i}
            mats[tex]=len(doc['materials']);doc['materials'].append(mat)
        v,f,c,uv,n=zip(*pieces)
        vs=np.vstack(v);idx=np.vstack([t+o for t,o in zip(f,np.cumsum([0]+[len(a)for a in v[:-1]]))]).astype('i')
        total+=len(idx)
        norm=np.zeros_like(vs)
        a,b,d=vs[idx].transpose(1,0,2);cr=np.cross(b-a,d-a)
        assert np.min(np.linalg.norm(cr,axis=1))>1e-12,(name,tex,'degenerate')
        for j in range(3):np.add.at(norm,idx[:,j],cr)
        pos=0
        for vv,nn in zip(v,n):
            if nn is not None:norm[pos:pos+len(vv)]=nn
            pos+=len(vv)
        norm=unit(norm)
        assert np.min(np.linalg.norm(norm,axis=1))>.98,(name,tex,'normals')
        att={'POSITION':attr(yup(vs),'VEC3'),'NORMAL':attr(yup(norm),'VEC3')}
        if tex:att['TEXCOORD_0']=attr(np.vstack(uv).astype('<f4'),'VEC2')
        col=np.vstack(c).clip(0,255)/255.*occlusion(scene,vs,norm,idx,name,tex)
        if not np.all(col==1):
            lin=np.where(col<=.04045,col/12.92,((col+.055)/1.055)**2.4)
            att['COLOR_0']=attr(np.c_[np.rint(lin*65535),np.full(len(vs),65535)].astype('<u2'),'VEC4',True)
        typ='<u4' if len(vs)>=65535 else '<u2'
        mesh['primitives'].append({'attributes':att,'indices':attr(idx.ravel().astype(typ),'SCALAR'),'material':mats[tex]})
 doc['buffers'][0]['byteLength']=len(data)
 j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
 path.write_bytes(struct.pack('<4sIIII',b'glTF',2,28+len(j)+len(data),len(j),0x4E4F534A)+j+struct.pack('<II',len(data),0x004e4942)+data)
 print(path,total,'triangles',len(doc['nodes']),'nodes',len(doc['images']),'textures',round(path.stat().st_size/1e6,2),'MB')
