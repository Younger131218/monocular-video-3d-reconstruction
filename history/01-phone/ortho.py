from pathlib import Path
import numpy as np,cv2 as cv,sys
try:import open3d as o
except OSError:o=sys.modules['open3d.cpu.pybind']
def quick(P,color,theta=0,alpha=55,bounds=(-6.25,6.55,-1,2.75),W=1700,radius=1):
 t,a=np.deg2rad([theta,alpha])
 R=np.array([[np.cos(t),np.sin(t),0],[np.sin(t)*np.sin(a),-np.cos(t)*np.sin(a),-np.cos(a)],[np.sin(t)*np.cos(a),-np.cos(t)*np.cos(a),np.sin(a)]],dtype='f')
 x,y,z=cv.transform(P.astype('f').reshape(-1,1,3),R).reshape(-1,3).T
 xmin,xmax,ymin,ymax=bounds
 H=round(W*(ymax-ymin)/(xmax-xmin))
 a=W/(xmax-xmin)
 u=np.rint((x-xmin)*a).astype(int);v=np.rint((y+ymax)*a).astype(int)
 keep=(u>=0)&(u<W)&(v>=0)&(v<H)
 flat=v[keep]*W+u[keep]
 depth=np.full(H*W,-100.,'f')
 np.maximum.at(depth,flat,z[keep])
 ch=depth[flat]<=z[keep]
 img=np.zeros((H*W,3),np.uint8)
 img[flat[ch]]=color[keep][ch]
 img=img.reshape(H,W,3)
 if radius:
    missing=depth.reshape(H,W)==-100
    img[missing]=cv.dilate(img,np.ones((radius*2+1,radius*2+1),'uint8'))[missing]
 img[img.max(axis=-1)==0]=[247,247,246]
 return img[:,:,::-1]
if __name__=='__main__':
 path=sys.argv[1]
 mesh=o.io.read_triangle_mesh(path+'.ply');P=np.asarray(mesh.vertices);color=np.clip(np.asarray(mesh.vertex_colors)*255,0,255).astype('uint8')
 print('bounds',np.percentile(P,[1,10,50,90,99],axis=0))
 a=quick(P,color,0,75,W=1550)
 b=quick(P,color,0,26,W=1550,bounds=(-6.25,6.55,-.6,2.8))
 cv.imwrite(path+'_ortho.jpg',np.vstack([a,b]))
