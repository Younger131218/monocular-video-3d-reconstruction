from photo import *
from params import *
# Very thin occluders leave a trace in a projection to the supporting plane.
# Recompute UV samples away from possible rebar sights using several independent camera poses.
def cleanat(cx,cy,h,res):
 l=round((cx-.355-xmin)*res);t=round((ymax-cy-.35)*res);size=round(.70*res)
 y,x=np.indices((size,size),dtype='f');x=xmin+(x+.5+l)/res;y=ymax-(y+.5+t)/res
 X=np.stack([x,y,floor(x,y)+dz(x,y)],2)
 center=np.array([cx,cy,float(floor(cx,cy))+h])
 keys=[]
 for i in high:
    dist=np.linalg.norm(C[i]-center)
    if dist>1.77:continue
    uv,depth=project(np.array([center]),i)
    if depth[0]>.15 and np.all(uv[0]>-10) and np.all(uv[0]<[729,1289]):
        keys.append((dist,i))
 # pick views with different baselines, depth check, reject occluded traces by weighted median
 views=[];cols=[];wts=[]
 for dist,i in sorted(keys):
    if any(np.linalg.norm(C[i]-C[j])<.085 for j in views):continue
    u,v,z=warp(i,X)
    mask=np.minimum(np.minimum(u,719-u),np.minimum(v,1279-v))
    wt=np.clip(mask/35,0,1)*np.float32(1/dist**2)
    if np.mean(mask>0)<.31:continue
    views.append(i)
    cols.append(cv.remap(pic(i),u,v,cv.INTER_LINEAR))
    wts.append(wt)
    if len(views)>=15:break
 base=cv.imread('floor.jpg')[t:t+size,l:l+size].copy()
 stack=np.stack(cols)
 valid=np.stack(wts)
 luma=stack.mean(3).astype('f')
 order=np.argsort(luma,axis=0)
 weights=np.take_along_axis(valid,order,axis=0)
 pos=np.argmax(np.cumsum(weights,axis=0)>=.51*np.sum(weights,axis=0,keepdims=True),axis=0)
 ids=np.take_along_axis(order,pos[None],axis=0)
 med=np.take_along_axis(stack,ids[:,:,:,None],axis=0)[0]
 # Retain broad stains and joints. Reject only thin dark inconsistencies across views.
 lum=cv.cvtColor(base,cv.COLOR_BGR2GRAY)
 local=cv.morphologyEx(lum,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))
 residual=(local.astype('f')-lum)
 delta=med.mean(2)-lum
 mask=(np.clip((residual-9.)/19.,0,1)*np.clip((delta-9.)/15.,0,1)*(np.sum(valid>0,0)>=4)).astype('f')
 mask*=np.clip((.307-np.maximum(abs(x-cx),abs(y-cy)))/.037,0,1)
 w=cv.GaussianBlur(cv.dilate(mask,np.ones((3,3),'uint8')),(0,0),.8)[:,:,None]
 data=np.clip(base*(1-w)+med*w,0,255).astype('uint8')
 print('coverage',cx,len(views),round(w.mean()*100,2),flush=True)
 return t,l,size,data
if __name__=='__main__':
 I=cv.imread('floor.jpg');res=I.shape[1]/(xmax-xmin)
 for pit in pits:
    t,l,size,part=cleanat(*pit,res);I[t:t+size,l:l+size]=part
 cv.imwrite('surface.jpg',I,[cv.IMWRITE_JPEG_QUALITY,98]);cv.imwrite('inspect.jpg',I[1290:1840,1770:3220])
