from base import *
def create():
 p,_,n,c=load();x,y,z=p.T
 # estimate roof slab using lower percentile of upward points and a smooth regression
 ok=(n[:,2]>.81)&(z<.032)&(z>-.04)&(y>-.58)&(y<1.3)
 from scipy.stats import binned_statistic_2d
 gy=np.arange(-.72,1.56,.12);gx=np.arange(-6.12,6.60,.12)
 w=binned_statistic_2d(x[ok],y[ok],z[ok],bins=[gx,gy],statistic='median')[0]
 w[~np.isfinite(w)]=np.nan
 for i in range(3):
    sig=(2.9-i*.4,3.1)
    u=ndi.gaussian_filter(np.nan_to_num(w),sig)/np.maximum(.001,ndi.gaussian_filter(np.isfinite(w).astype('f'),sig))
    w[(w-u>.010)|(w-u<-.015)]=np.nan
 u=ndi.gaussian_filter(np.nan_to_num(w),(1.5,1.4))/np.maximum(.0001,ndi.gaussian_filter(np.isfinite(w).astype('f'),(1.5,1.4)))
 np.save('surfaceZ.npy',u.astype('f'))
if not Path('surfaceZ.npy').exists():create()
floorZ=np.load('surfaceZ.npy')
def floor(x,y):
 xx,yy=np.broadcast_arrays(x,y);q=np.array([(xx+6.06)/.12,(yy+.66)/.12])
 return ndi.map_coordinates(floorZ,q.reshape(2,-1),order=1,mode='nearest').reshape(xx.shape)
if __name__=='__main__':
 p,_,n,c=load();x,y,z=p.T
 print(floorZ[::4,:10:3].round(3))
 for l,r in [(-5.75,-4.5),(-4.5,-3.5),(-3.5,-2.5),(-2.5,-1.5),(-1.5,-.8),(-.8,.58),(.58,2.8),(2.8,3.85),(3.85,5.7)]:
    print(l,r)
    for lo,hi in [(-.55,-.10),(-.1,.42),(.42,.82)]:
        w=(x>l)&(x<r)&(y>lo)&(y<hi)&(n[:,2]>.82)&(z<.15)
        dz=z[w]-floor(x[w],y[w])
        print(lo,len(dz),np.round(np.percentile(dz,[10,50,75,86,95]),3) if len(dz)>0 else '-')
