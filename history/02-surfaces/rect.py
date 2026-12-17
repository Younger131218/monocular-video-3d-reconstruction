from fit import samples
from base import *
def plane(x0,dx,y0,dy,z0,z1,fac=400):
 u,v=np.meshgrid(np.linspace(0,1,round(np.hypot(dx,dy)*fac)),np.linspace(z1,z0,round((z1-z0)*fac)))
 return np.stack([x0+dx*u,y0+dy*u,v],2).astype('f')
def rect(X,i):
 s=samples(X,i)
 return np.nan_to_num(s).clip(0,255).astype('uint8')
if __name__=='__main__':
 tiles=[]
 for i,x0,y0 in [(13,-3.15,-.779),(28,-1.8,-.766),(80,2.94,-.747),(109,5.62,-.72),(191,.61,-.755),(220,-2.18,-.777)]:
    tiles.append(rect(plane(x0-.48,.96,y0,0,0,1.94,290),i))
 cv.imwrite('pitch.jpg',np.hstack(tiles))
 w1=plane(-5.78,0,-.78,3.,.0,1.95,300)
 w2=plane(6.22,0,-.78,3.,.0,1.95,300)
 for name,X,idx in [('left',w1,[219,221,484,485,714,719]),('right',w2,[83,87,365,375,595,612])]:
    imgs=[rect(X,i) for i in idx]
    cv.imwrite(name+'.jpg',np.vstack([cv.resize(row,(735,478))for row in [np.maximum.reduce(imgs[:2]),np.maximum.reduce(imgs[2:4]),np.maximum.reduce(imgs[4:])]]))
