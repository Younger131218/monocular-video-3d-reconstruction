from pathlib import Path
import pycolmap as pc,numpy as np,cv2 as cv,sys,time,json
cv.setNumThreads(1)
def grab(root='map2/0'):
 r=pc.Reconstruction(root)
 views=sorted([r.image(i) for i in r.reg_image_ids()],key=lambda x:x.name)
 R=np.array([v.cam_from_world().rotation.matrix() for v in views]); C=np.array([v.projection_center() for v in views])
 names=[v.name for v in views]
 ids=[set(v.points2D[int(i)].point3D_id for i in v.get_observation_point2D_idxs()) for v in views]
 K=r.camera(1).calibration_matrix();K[:2,2]-=.5
 D=np.zeros(5);D[0]=r.camera(1).params[-1]
 points={i:p.xyz.copy() for i,p in r.points3D.items()}
 color={i:p.color.copy() for i,p in r.points3D.items()}
 return R,C,names,ids,points,color,K,D
def unit(v):return v/np.linalg.norm(v)
def align(C,R):
 c=np.median(C,0)
 z=unit(np.linalg.svd(C-c)[2][-1])
 if z@R[:,1].mean(0)>0:z=-z
 for _ in range(3):
    keep=np.abs((C-c)@z)<np.percentile(np.abs((C-c)@z),85)
    c=C[keep].mean(0);z1=unit(np.linalg.svd(C[keep]-c)[2][-1]);z=z1*np.sign(z@z1)
 x=unit(C[15]-C[0]);y=unit(np.cross(z,x));x=np.cross(y,z)
 return np.stack([x,y,z]),c
def chart(P,C,tag):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axs=plt.subplots(2,1,figsize=(13,8),gridspec_kw={'height_ratios':[2.5,1]})
 for a,j in zip(axs,[1,2]):
    a.scatter(P[:,0],P[:,j],c=P[:,2],s=.5,vmin=-1,vmax=1,cmap='viridis',alpha=.7)
    a.plot(C[:,0],C[:,j],c='brown',lw=.6);a.scatter(C[:,0],C[:,j],s=6,c=np.arange(len(C)),cmap='plasma')
    for k in range(0,len(C),12):a.text(C[k,0],C[k,j],str(k),color='crimson',fontsize=8)
    a.set_aspect('equal');a.set_xlim(C[:,0].min()-4,C[:,0].max()+4);a.set_ylim(C[:,j].min()-4,C[:,j].max()+4)
 fig.tight_layout();fig.savefig(tag+'.png',dpi=105)
if __name__=='__main__':
 R,C,names,ids,points,color,K,D=grab()
 A,c=align(C,R);p=(np.array(list(points.values()))-c)@A.T
 ca=(C-c)@A.T
 np.set_printoptions(precision=3,suppress=True)
 print('K',K,D)
 print('traj',np.percentile(ca,[0,5,50,95,100],axis=0),'cloud',np.percentile(p,[2,5,10,50,95,98],axis=0))
 print('motion',np.percentile(np.linalg.norm(np.diff(ca,axis=0),axis=1),[0,5,25,50,75,95,100]))
 print('ca+views',np.hstack([ca,R[:,2]@A.T])[::16])
 print('heights')
 n,b=np.histogram(p[:,2],bins=200,range=(-4,4));print([(round(b[i],2),int(n[i]))for i in np.argsort(-n)[:14]])
 print('colors',list(color.values())[:2])
 chart(p,ca,'check')
