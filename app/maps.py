from base import *
from params import *
from rect import plane,rect
def save(name,b):
 cv.imwrite(name+'.jpg',b,[cv.IMWRITE_JPEG_QUALITY,97])
img=cv.imread('surface.jpg')
ny,nx=img.shape[:2];s=nx/(xmax-xmin)
def U(x):return int(round((x-xmin)*s))
def V(y):return int(round((ymax-y)*s))
# Neutralize only the areas directly under equipment and the backs of unseen surfaces.
def mat(a,b,c,d,patch=None,dark=.72,feather=.02):
 l=max(0,U(a));r=min(nx,U(b));t=max(0,V(d));bt=min(ny,V(c));dest=img[t:bt,l:r]
 y,x=np.indices(dest.shape[:2]);f=np.minimum(np.minimum(y,bt-t-1-y),np.minimum(x,r-l-1-x))
 m=np.minimum(1.,f/(s*feather))[:,:,None].astype('f')
 if patch is None:src=np.full_like(dest,[104,103,101])
 else:src=patch[y%len(patch),x%patch.shape[1]]
 dest[:]=dest*(1-m)+src*m*dark
# borrow adjacent texture for screened shadows
a=img[1266:1393,4025:5364].copy()
for y in [-.452,.401]:
 mat(-.815,2.716,y-.018,y+.46,a,.69,.029)
mat(-5.83,6.275,-.86,-.617,None,.84,.018)
mat(-5.85,-5.55,-.80,2.18,None,.93,.054);mat(5.995,6.28,-.8,2.18,None,.93,.043)
for x0,x1 in [(-5.2,-3.215),(3.64,5.52)]:mat(x0,x1,1.36,2.18,a,.55,.13)
mat(-3.26,3.695,1.19,2.18,a,.84,.14)
mat(-1.147,2.783,.837,1.45,a,.89,.115)
for x0,x1 in [(-5.188,-4.464),(-3.885,-3.25),(3.56,4.272),(4.91,5.524)]:
 src=img[V(.737):V(.737)+247,U(x0):U(x1)+1].copy()
 mat(x0,x1,1.04,1.78,src,.85,.099)
for x in [-2.938,3.212]:
 mat(x-.31,x+.344,.83,1.842,a,.76,.061)
# remove projected railing streaks around steps, retaining contact shadows
for x in [-4.213,4.585]:
 mat(x-.209,x+.209,.82,1.625,img[V(.765):V(.765)+163,U(x-.209):U(x-.209)+297].copy(),.77,.046)
save('ortho',img)
# Extract screened sheet metal and less occluded panel patches from rectified video.
def crop(name,x0,x1,y0,y1,newname):
 b=cv.imread(name+'.jpg');save(newname,b[y0:y1,x0:x1])
crop('hvac',1278,1748,76,192,'panel')
crop('unit2',22,178,30,440,'vent')
save('unit',rect(plane(-.362,.238,.517,0,.146,.614,1300),714))
# choose observed panel sections clear of ladders and stair rails
for key in ['west','east']:
 b=cv.imread(key+'.jpg')
 if key=='west':p=[(68,165),(304,397),(424,511),(889,974),(1006,1106)];q=[(74,151),(311,394),(439,510),(908,977),(1007,1093)]
 else:p=[(608,694),(732,804),(841,931),(963,1045)];q=[(745,841),(865,943),(995,1062)]
 im1=np.hstack([cv.resize(b[5:298,x:y],(114,325)) for x,y in p])
 im2=np.hstack([cv.resize(b[322:645,x:y],(114,325)) for x,y in q])
 im2=cv.resize(im2,(im1.shape[1],325))
 save(key+'skin',np.vstack([im1,im2]))
save('concrete',cv.imread('base.jpg')[14:85,36:630])
from photo import tile,blend
X=tile(-.94,2.9,-.55,.05,460)
X[:,:,2]+=.132
rgb,confidence=blend(X,[0,0,1],source=high[::2],scale=10,quality=1)
cv.imwrite('level2.jpg',rgb)
save('stone',cv.imread('level2.jpg')[188:225,129:670]);save('fullcheck',cv.resize(img,(1680,420),interpolation=cv.INTER_AREA))
