"""Assemble the registered roof and write only OBJ, MTL and sRGB diffuse images."""
from deck import *
from machines import *
from towers import *
from lighting import scene_from,occlusion
from objwriter import Writer,PhotoAtlas,plain_map,deck
slab();plinths();outdoor();cabinet();caps();screens();tower(True);tower(False);ducts()
scene=scene_from(groups)
writer=Writer();photos=PhotoAtlas();parts=[]
for name,g in groups.items():
 for tex,pieces in g.items():
    v,f,c,uv,n=zip(*pieces)
    vs=np.vstack(v)
    idx=np.vstack([t+o for t,o in zip(f,np.cumsum([0]+[len(a) for a in v[:-1]]))]).astype('i')
    norm=np.zeros_like(vs)
    a,b,d=vs[idx].transpose(1,0,2);cr=np.cross(b-a,d-a)
    assert np.min(np.linalg.norm(cr,axis=1))>1e-12,(name,tex,'degenerate')
    for j in range(3):np.add.at(norm,idx[:,j],cr)
    pos=0
    for vv,nn in zip(v,n):
        if nn is not None:norm[pos:pos+len(vv)]=nn
        pos+=len(vv)
    norm=unit(norm)
    colors=np.vstack(c).clip(0,255)*occlusion(scene,vs,norm,idx,name,tex)
    ident=name.split('|')[0].strip()
    if tex is None:parts.append((ident,vs,idx,norm,colors))
    elif name.startswith('01'):deck(writer,ident,vs,idx,norm,colors,np.vstack(uv))
    else:photos.record(ident+'_'+Path(tex).stem,tex,vs,idx,norm,colors,np.vstack(uv))
photos.commit(writer);plain_map(writer,parts);writer.close()
assert writer.nf==176444
