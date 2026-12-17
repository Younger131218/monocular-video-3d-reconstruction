from base import *
def scene_from(groups):
 o=o3();scene=o.t.geometry.RaycastingScene(6)
 vv=[];ff=[];idx=0
 for g in groups.values():
    for pieces in g.values():
        for v,f,_,_,_ in pieces:
            vv.append(v);ff.append(f+idx);idx+=len(v)
 scene.add_triangles(o.core.Tensor(np.vstack(vv).astype('f')),o.core.Tensor(np.vstack(ff).astype('uint32')))
 return scene
def occlusion(scene,vs,norm,idx,name,tex):
 o=o3()
 # Shift origins just inside each local facet to prevent self hits on adjoining geometry.
 m=vs[idx].mean(1);acc=np.zeros_like(vs);cnt=np.zeros(len(vs),'f')
 for q in range(3):
    np.add.at(acc,idx[:,q],m);np.add.at(cnt,idx[:,q],1)
 origin=vs+.14*(acc/cnt[:,None]-vs)+norm*.00064
 # Fibonacci hemisphere, with distance falloff for ambient light
 n=48 if name[:2] in ['01','02'] else 28
 phi=np.arange(n,dtype='f')*2.3999632
 r=np.sqrt((np.arange(n,dtype='f')+.5)/n)
 hemi=np.stack([r*np.cos(phi),r*np.sin(phi),np.sqrt(1-r*r)],1)
 vec=np.zeros_like(norm);vec[:,0]=1;vec[np.abs(norm[:,0])>.85]=[0,1,0]
 u=np.cross(norm,vec);u/=np.linalg.norm(u,axis=1)[:,None];v=np.cross(norm,u)
 basis=np.stack([u,v,norm],1)
 scores=[]
 for a in range(0,len(vs),6000):
    j=slice(a,a+6000)
    ray=hemi@basis[j]
    rays=np.concatenate([np.broadcast_to(origin[j,None,:],ray.shape),ray],2)
    hit=scene.cast_rays(o.core.Tensor(rays.astype('f')),nthreads=7)['t_hit'].numpy()
    scores.append((.105/(.105+hit)).mean(1))
 w=np.concatenate(scores)
 strength=.39 if name[:2] in ['01','03','09','10','11','12','13'] else .28
 if name[:2]=='01':
    # soften away interiors of plinth and curb
    w=np.minimum(w,.60)
 if name[:2]=='02':strength=.16
 if tex and name[:2] in ['03','04','09','10']:strength=.21
 return (1-strength*np.maximum(w-.026,0))[:,None]
