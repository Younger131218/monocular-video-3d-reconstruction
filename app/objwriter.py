"""Wavefront with portable relative map_Kd paths. No vertex RGB extension."""
from pathlib import Path
import numpy as np, cv2 as cv, re
class Writer:
 def __init__(self):
    self.root=Path('result');self.root.mkdir()
    self.obj=open(self.root/'roof.obj','w',encoding='ascii',newline='\n')
    self.mtl=open(self.root/'roof.mtl','w',encoding='ascii',newline='\n')
    self.obj.write('# Wavefront OBJ | right handed | local relative scene coordinates\nmtllib roof.mtl\n')
    self.offset=1;self.nf=0;self.maps=set();self.parts=[]
 def texture(self,name,bgr):
    if name in self.maps:raise ValueError(name)
    self.maps.add(name);self.mtl.write(f'newmtl {name}\nKa 0.000 0.000 0.000\nKd 1.000 1.000 1.000\nKs 0.000 0.000 0.000\nNs 0.0\nd 1.0\nillum 1\nmap_Kd {name}.png\n\n')
    assert bgr.shape[2]==3 and max(bgr.shape[:2])<=4096
    cv.imencode('.png',bgr.clip(0,255).astype(np.uint8),[cv.IMWRITE_PNG_COMPRESSION,3])[1].tofile(str(self.root/(name+'.png')))
 def add(self,group,mat,v,t,n,uv):
    # Single common position/normal/UV index stream across all material groups.
    assert len(v)==len(uv)==len(n) and uv.shape[1]==2
    assert np.isfinite(uv).all() and uv.min()>=0 and uv.max()<=1
    assert t.min()>=0 and t.max()<len(v) and mat in self.maps
    tri_uv=uv[t].astype('d')
    ab=tri_uv[:,1]-tri_uv[:,0];ac=tri_uv[:,2]-tri_uv[:,0]
    assert np.all(np.abs(ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0])>1e-12),(group,mat,'collapsed UV')
    o=self.obj
    label='part_'+re.sub(r'[^A-Za-z0-9]+','_',group).strip('_')+'_'+mat
    self.parts.append(label)
    np.savetxt(o,v,fmt='v %.8f %.8f %.8f')
    np.savetxt(o,np.column_stack([uv[:,0],1-uv[:,1]]),fmt='vt %.9f %.9f')
    np.savetxt(o,n,fmt='vn %.7f %.7f %.7f')
    o.write('g '+label+'\nusemtl '+mat+'\ns off\n')
    np.savetxt(o,np.repeat(t.astype('int64')+self.offset,3,axis=1),fmt='f %d/%d/%d %d/%d/%d %d/%d/%d')
    self.nf+=len(t);self.offset+=len(v)
 def close(self):
    self.obj.close();self.mtl.close()
    print('OBJ faces',self.nf,'vertices',self.offset-1,'maps',len(self.maps),'segments',len(self.parts))
def plain_map(writer,parts):
 # The fitted parts have a small number of intrinsic colors. Bake them to
 # independent color ramps and put each triangle entirely inside one ramp.
 # All colors are sRGB, all samplers need only diffuse UV support.
 samples=np.vstack([cc[tt].mean(1) for _,vv,tt,nn,cc in parts])
 chroma=samples/np.maximum(samples.max(1,keepdims=True),1)
 from scipy.spatial import cKDTree
 candidates,count=np.unique(np.round(chroma*100).astype(int),axis=0,return_counts=True)
 if len(candidates)>64:
    centers=[candidates[count.argmax()]]
    d=np.full(len(candidates),1e6)
    for k in range(63):
        d=np.minimum(d,np.sum((candidates-centers[-1])**2,axis=1))
        centers.append(candidates[(d*count**.12).argmax()])
    candidates=np.array(centers)
 hues=candidates.astype('f')/100
 k=len(hues);ramp=np.arange(512,dtype='f')[None,:,None]*255/511
 rows=2048//k
 texture=np.zeros((2048,512,3),'uint8')
 tile=np.rint(hues[:,None,:]*ramp)[:,:,::-1]
 texture[:rows*k]=np.repeat(tile,rows,axis=0);texture[rows*k:]=tile[-1]
 writer.texture('finish',texture)
 tree=cKDTree(hues)
 for name,v,t,n,c in parts:
    cols=c[t];avg=cols.mean(1)
    keys=tree.query(avg/np.maximum(avg.max(1,keepdims=True),1))[1]
    # Long feature edges on a given face use the same hue. Use 2D UVs even on a constant face.
    u=(np.clip(cols.max(2),.6,254.4)*511/255+.5)/512
    va=np.argmin(u,1);vb=np.argmax(u,1)
    same=(va==vb);vb[same]=1
    vc=3-va-vb;ix=np.arange(len(t))
    u[ix,va]-=.00086;u[ix,vb]+=.00086
    y=np.broadcast_to((keys+.45)[:,None],u.shape).copy()
    y[ix,vc]+=.10
    uv=np.stack([u,y*rows/2048],axis=2).reshape(-1,2)
    flat=t.reshape(-1)
    # merge only vertices with equal coordinates AND attributes
    pairs=np.column_stack([flat,np.round(uv*1e8)]).astype('int64')
    _,keep,idx=np.unique(pairs,axis=0,return_index=True,return_inverse=True)
    writer.add(name,'finish',v[flat[keep]],idx.reshape(-1,3),n[flat[keep]],uv[keep])
def deck(writer,name,v,t,n,c,uv):
 # Split the 8K floor at a mesh column. Both halves use a shared overlap and
 # identical per-vertex color weights at their common boundary.
 img=cv.imread('ortho.jpg')
 assert len(v)==381*97 and img.shape[:2]==(2048,8192)
 u=uv[:381,0]*8192-.5;w=uv[::381,1]*2048-.5
 A=c.reshape(97,381,3)[:,:,::-1]/255
 mx=np.interp(np.arange(8192),u,np.arange(381)).astype('f')
 my=np.interp(np.arange(2048),w[::-1],np.arange(97)[::-1]).astype('f')
 for j in range(0,2048,128):
    x,y=np.meshgrid(mx,my[j:j+128]);scale=cv.remap(A,x,y,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    img[j:j+128]=np.rint(img[j:j+128]*scale).clip(0,255)
 mid=uv[190,0]*8192
 for mat,left,right,tk in [('deck_a',mid-4096+10,mid+10,t[(t%381).max(1)<=190]),('deck_b',mid-10,mid+4096-10,t[(t%381).min(1)>=190])]:
    off=round(left)
    arr=cv.copyMakeBorder(img,0,0,256,256,cv.BORDER_REPLICATE)[:,off+256:off+256+4096]
    writer.texture(mat,arr)
    ids,inv=np.unique(tk.ravel(),return_inverse=True)
    uv2=uv[ids].copy();uv2[:,0]=(uv2[:,0]*8192-off)/4096
    writer.add(name,mat,v[ids],inv.reshape(-1,3),n[ids],uv2)
class PhotoAtlas:
 def __init__(self):
    self.canvas=np.full((4096,4096,3),132,np.uint8)
    self.src={};self.blocks=[];self.gutter=12
 def record(self,name,tex,v,t,n,c,uv):
    if tex not in self.src:self.src[tex]=cv.imread(tex)
    im=self.src[tex];size=np.array(im.shape[1::-1])
    assert len(v)%4==0 and len(t)==len(v)//2
    # Each 4-vertex face has a separate rectangle, with colors and AO baked at native resolution.
    tgt=np.zeros_like(uv)
    self.blocks.append([name,v,t,n,tgt,[]])
    for base in range(0,len(v),4):
        sl=slice(base,base+4)
        p=uv[sl]*size
        a,b=[int(np.clip(round(np.linalg.norm(q-p[0])),8,800)) for q in p[[1,3]]]
        self.blocks[-1][-1].append((b,a,base,im,p,c[sl]))
 def commit(self,writer):
    rectangles=sorted([(block,j) for block in self.blocks for j in block[-1]],key=lambda kv:-kv[1][0])
    pad=self.gutter;x=y=h=0
    for block,(b,a,base,im,p,c) in rectangles:
        if x+a+pad*2>4096:x=0;y+=h;h=0
        if y+b+pad*2>4096:raise ValueError('photo atlas full')
        h=max(h,b+pad*2)
        vv,uu=np.indices((b,a),dtype='f');u=(uu+.5)/a;v=(vv+.5)/b
        wt=np.stack([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v],axis=2)
        xy=wt@p.astype('f')-.5
        photo=cv.remap(im,xy,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        shaded=np.rint(photo*(wt@c[:,::-1].astype('f')/255)).clip(0,255).astype('uint8')
        self.canvas[y:y+b+2*pad,x:x+a+2*pad]=cv.copyMakeBorder(shaded,pad,pad,pad,pad,cv.BORDER_REPLICATE)
        block[4][base:base+4]=(np.array([[0,0],[a,0],[a,b],[0,b]])+[x+pad,y+pad])/4096.
        x+=a+2*pad
    writer.texture('details',self.canvas)
    for name,v,t,n,uv,_ in self.blocks:writer.add(name,'details',v,t,n,uv)
def bake_mesh(writer,v,t,n,color):
 # Arbitrary videos have unrestricted colors. Bake per-face interpolation from the fused RGB mesh.
 cap=256*256
 for j,start in enumerate(range(0,len(t),cap)):
    ts=t[start:start+cap]
    count=len(ts);dim=16 if count>16384 else 32
    cols=4096//dim;rows=(count+cols-1)//cols
    atlas=np.zeros((rows*dim,4096,3),np.uint8)
    y,x=np.indices((dim,dim),dtype='f')
    w=np.stack([1-(x+y+1-dim*.5)/(dim*.5),(x+.5-dim*.25)/(dim*.5),(y+.5-dim*.25)/(dim*.5)],axis=2).clip(0,1)
    w=w/np.maximum(w.sum(2,keepdims=True),1e-8)
    for r in range(rows):
        vals=color[ts[r*cols:(r+1)*cols]][:,:,::-1].astype('f')
        val=(w.reshape(-1,3)[None]@vals).reshape(len(vals),dim,dim,3).transpose(1,0,2,3)
        atlas[r*dim:(r+1)*dim,:len(vals)*dim]=np.rint(val.reshape(dim,-1,3))
    key='video_%02d'%j;writer.texture(key,atlas)
    i=np.arange(count)
    uv=(np.stack([i%cols,i//cols],1)[:,None,:]+np.array([[.25,.25],[.75,.25],[.25,.75]]))/[cols,rows]
    writer.add('video',key,v[ts.ravel()],np.arange(count*3).reshape(-1,3),n[ts.ravel()],uv.reshape(-1,2))
