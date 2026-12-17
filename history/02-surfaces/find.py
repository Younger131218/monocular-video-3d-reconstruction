from base import *
from scipy.signal import find_peaks
p,f,n,c=load();x,y,z=p.T
def peaks(w,d=.01):
 print('count',w.sum())
 if w.sum()<4:return
 for v in (x,y,z):
    s=v[w];a,b=np.histogram(s,bins=np.arange(min(s)-.05,max(s)+.06,d));density=ndi.gaussian_filter1d(a.astype(float),.78);j=find_peaks(density,distance=5,prominence=max(1,density.max()*.045))[0];print(np.round(np.percentile(s,[1,99]),3),' '.join('%.3f:%d'%(b[i]+d*.5,round(density[i])) for i in j))
for w in [(x>-.8)&(x<2.73)&(y>-.54)&(y<0)&(z>.195),(x>-.8)&(x<2.73)&(y>.33)&(y<.98)&(z>.21),(x>-1.95)&(x<-1.1)&(y>.8)&(z>.08),(x>-5.5)&(x<-3.03)&(y>1.0)&(z>.7),(x>3.54)&(x<5.8)&(y>1.0)&(z>.7),(x>3.5)&(x<5.73)&(y>.52)&(y<1.5)&(z>.04),(x>-5.52)&(x<-3.04)&(y>.5)&(y<1.45)&(z>.04),(x>-3.14)&(x<-2.58)&(y>1)&(z>.1),(x>2.8)&(x<3.58)&(y>1.)&(z>.1),(x>-.65)&(x<.60)&(y>.31)&(y<.96)&(z>.36)]:peaks(w)
def frames(ii,w):
 a=[]
 for i in ii:
    b=cv.resize(pic(i),(w,round(w*1280/720)),interpolation=3);cv.putText(b,str(i),(4,28),0,.78,(0,200,250),2,cv.LINE_AA);a.append(b)
 cv.imwrite('candidates.jpg',np.vstack([np.hstack(a[k:k+6])for k in range(0,len(a),6)]))
frames(list(range(620,760,10))+[i for i in range(200,240,10)],250)
