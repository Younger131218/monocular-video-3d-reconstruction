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
