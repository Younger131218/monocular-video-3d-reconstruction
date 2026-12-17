import cv2 as cv,numpy as np,json,sys,struct,time
from pathlib import Path
try:import open3d as o
except OSError:o=sys.modules['open3d.cpu.pybind']
cv.setNumThreads(2)
def y_up(v):
    return np.stack([v[:,0],v[:,2],-v[:,1]],axis=1).astype('<f4')
def make_glb(mesh,path,texture=None):
    V=np.asarray(mesh.vertices).astype('f');T=np.asarray(mesh.triangles).astype('i')
    N=np.asarray(mesh.vertex_normals).astype('f');C=np.asarray(mesh.vertex_colors).astype('f').clip(0,1)
    doc={'asset':{'version':'2.0','generator':'Local multi-view reconstruction'},'extensionsUsed':['KHR_materials_unlit'],'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0,'name':'Rooftop | relative coordinates'}],
    'meshes':[{'primitives':[]}],'materials':[],'buffers':[{}],'bufferViews':[],'accessors':[]}
    data=bytearray()
    def view(raw):
        ind=len(doc['bufferViews'])
        doc['bufferViews'].append({'buffer':0,'byteOffset':len(data),'byteLength':len(raw)})
        data.extend(raw);data.extend(bytes((-len(data))%4))
        return ind
    def attr(a,typ,normalized=False):
        ii=len(doc['accessors'])
        obj={'bufferView':view(a.tobytes()),'componentType':{'f':5126,'L':5125,'I':5125,'B':5121}[a.dtype.char],'count':int(len(a)),'type':typ}
        if normalized:obj['normalized']=True
        if a.dtype.char=='f':
            obj['min']=a.min(0).tolist();obj['max']=a.max(0).tolist()
        doc['accessors'].append(obj)
        return ii
    def add(v,indices,uv=None):
        opts={'metallicFactor':0.,'roughnessFactor':1.}
        a={'POSITION':attr(y_up(V[v]),'VEC3'),'NORMAL':attr(y_up(N[v]),'VEC3')}
        if uv is not None:
            a['TEXCOORD_0']=attr(uv.astype('<f4'),'VEC2')
            opts['baseColorTexture']={'index':0}
        else:
            c=C[v]
            lin=np.where(c<.04045,c/12.92,((c+.055)/1.055)**2.4)
            a['COLOR_0']=attr(np.c_[np.rint(lin*255),np.full(len(lin),255)].astype('uint8'),'VEC4',True)
        mat={'pbrMetallicRoughness':opts,'doubleSided':True,'extensions':{'KHR_materials_unlit':{}}}
        doc['meshes'][0]['primitives'].append({'attributes':a,'indices':attr(indices.ravel().astype('<u4'),'SCALAR'),'material':len(doc['materials'])})
        doc['materials'].append(mat)
    def fallback(t):
        if len(t):
            vert,idx=np.unique(t.ravel(),return_inverse=True);add(vert,idx)
    if texture is None:fallback(T)
    else:
        use,vert,idx,uv,jpeg=texture
        doc['images']=[{'bufferView':view(jpeg),'mimeType':'image/jpeg'}]
        doc['textures']=[{'source':0,'sampler':0}]
        doc['samplers']=[{'magFilter':9729,'minFilter':9729,'wrapS':33071,'wrapT':33071}]
        add(vert,idx,uv);fallback(T[~use])
    doc['buffers'][0]['byteLength']=len(data)
    j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
    path.write_bytes(struct.pack('<4sIIII',b'glTF',2,28+len(j)+len(data),len(j),0x4E4F534A)+j+struct.pack('<II',len(data),0x004e4942)+data)
def bake(m):
    T=np.asarray(m.triangles);V=np.asarray(m.vertices)
    a=np.load('assigned.npz');ids,score,sel=[a[k] for k in ('ids','score','sel')]
    p=np.load('allposes.npz');K,R,C,names,D=[p[k] for k in ['K','R','C','names','D']]
    w,h=405,720;k=K.copy();k[:2,2]+=.5;k[:2]*=w/720;k[:2,2]-=.5
    remap=cv.initUndistortRectifyMap(K,D,None,k,(w,h),cv.CV_16SC2)
    use=score>.024
    # Work in camera groups to guard every triangle against texture seam overrun.
    ids2=ids.copy()
    for n,i in enumerate(sel):
        f=np.flatnonzero((ids==n)&use)
        if not len(f):continue
        verts=V[T[f]].reshape(-1,3)
        proj=cv.transform(verts.reshape(-1,1,3),np.c_[k@R[i],-k@R[i]@C[i]]).reshape(-1,3)
        uv=proj[:,:2]/np.maximum(proj[:,2:],1e-5)
        ok=((uv[:,0]>2)&(uv[:,1]>2)&(uv[:,0]<w-3)&(uv[:,1]<h-3)).reshape(-1,3).all(1)
        use[f[~ok]]=False
    packed=ids[use,None]*np.int64(len(V))+T[use].astype('int64')
    icon,idx=np.unique(packed.ravel(),return_inverse=True)
    v=icon%len(V);groups=icon//len(V)
    atlas=np.full((8192,8192,3),135,'uint8')
    uv=np.zeros((len(v),2),'f')
    fids=ids[use];tris=idx.reshape(-1,3)
    for n,i in enumerate(sel):
        ll,rr=np.searchsorted(groups,[n,n+1])
        if rr<=ll:continue
        xx=(n%20)*w;yy=(n//20)*h
        src=cv.imread('pool/'+names[i])
        im=cv.remap(src,*remap,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        q=(V[v[ll:rr]]-C[i])@(k@R[i]).T
        xy=q[:,:2]/q[:,2:]
        mask=np.zeros((h,w),'uint8')
        pix=np.rint(xy).astype('i')
        for tri in pix[tris[fids==n]-ll]:cv.fillConvexPoly(mask,tri,255)
        mask=cv.dilate(mask,np.ones((11,11),np.uint8))
        cv.copyTo(im,mask,atlas[yy:yy+h,xx:xx+w])
        uv[ll:rr]=(xy+[xx+.5,yy+.5])/8192
    jpeg=cv.imencode('.jpg',atlas,[cv.IMWRITE_JPEG_QUALITY,94])[1].tobytes()
    print('photo faces',use.sum(),'fallback',(~use).sum(),'texture MB',len(jpeg)/1e6,flush=True)
    return use,v,idx,uv,jpeg
if __name__=='__main__':
    t=time.perf_counter()
    out=Path.cwd()
    m=o.io.read_triangle_mesh('light.ply')
    make_glb(m,out/'Roof.glb',bake(m))
    print('glb seconds',time.perf_counter()-t,flush=True)
