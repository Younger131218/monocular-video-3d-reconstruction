from photo import *
from scipy.signal import find_peaks
# Rectified profiles, independent of mesh
def screen(u,v,w=0):
    return np.stack([u,v,w+np.zeros_like(u)],-1).astype('f')
def samples(pts,I):
 j=pts.shape
 uv,z=project(pts.reshape(-1,3),I)
 d=((uv[:,0]>6)&(uv[:,0]<713)&(uv[:,1]>8)&(uv[:,1]<1271)&(z>.15))
 s=cv.remap(pic(I),uv.reshape(*j[:2],2),None,cv.INTER_LINEAR).astype('f')
 s[~d.reshape(j[:2])]=np.nan
 return s
def wall():
 # sample central strip of metal panels where horizontal edges dominate
 for xc in [-5.,-3.25,-2.06,-1.45,-.4,.22,1.38,2.61,3.22,4.27,5.52]:
    x,y=np.meshgrid(np.linspace(xc-.05,xc+.05,6,dtype='f'),np.arange(.01,2.03,.001,dtype='f'))
    pts=screen(x,np.full_like(x,-.78+.005*xc),y)
    res=[]
    for i in range(0,265,2):
        if abs(C[i,0]-xc)>3:continue
        uv,z=project(pts[::20,2],i)
        if np.sum((uv[:,0]>10)&(uv[:,0]<710)&(uv[:,1]>10)&(uv[:,1]<1270)&(z>.15))<28:continue
        v=samples(pts,i).mean((1,2))
        good=np.isfinite(v)
        v=v[good];spectrum=np.abs(np.fft.rfft((v-ndi.gaussian_filter1d(v,25))*np.hanning(len(v)),8192))
        peak=spectrum[115:260].argmax()+115
        res.append((spectrum[peak],round(8192/peak,2),i,round(np.nanmax(y[good]),2)))
    print('X',xc,[(float(d),i,float(y)) for _,d,i,y in sorted(res,reverse=True)[:6]])
def scans():
 for idx,(a,b,z,y0,y1) in enumerate([(-5.5,-3.34,.019,-.55,.05),(-3.34,-1.18,.021,-.55,.05),(-.94,2.9,.132,-.55,.05),(-.94,2.9,.385,-.55,.05),(-.94,2.9,.145,.40,1.05),(-.94,2.9,.40,.4,1.05)]):
    X=tile(a,b,y0,y1,460)
    X[:,:,2]+=z
    rgb,conf=blend(X,[0,0,1],source=high[::2],scale=10,quality=1)
    cv.imwrite(f'level{idx}.jpg',rgb)
    print(idx,flush=True)
if __name__=='__main__':
 wall()
 scans()
