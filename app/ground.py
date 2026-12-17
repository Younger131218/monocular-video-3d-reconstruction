from photo import *
from params import *
t=time.perf_counter();W=8192;H=2048
resolution=W/(xmax-xmin)
floor_map=np.zeros((H,W,3),'uint8')
for idx in range(8):
 a=idx*1024;b=a+1024;l=max(0,a-64);r=min(W,b+64)
 X=tile(xmin+l/resolution,xmin+r/resolution,ymin,ymax,resolution)
 X[:,:,2]+=dz(X[:,:,0],X[:,:,1])
 subset=[i for i in high if xmin+l/resolution-3.15<C[i,0]<xmin+r/resolution+3.15 and i not in range(260,269)]
 rgb,conf=blend(X,[0,0,1],source=subset,quality=1,scale=16,top=5)
 # use low contrast colors where the floor is almost entirely hidden below equipment
 mask=((X[:,:,1]>.97)&(X[:,:,0]>-2.8)&(X[:,:,0]<3.3))|((X[:,:,0]>-.8)&(X[:,:,0]<2.7)&(((X[:,:,1]<-.033)&(X[:,:,1]>-.445))|((X[:,:,1]>.41)&(X[:,:,1]<.88))))
 fade=np.clip(1-conf/.33,0,1)*mask
 fade=cv.GaussianBlur(fade.astype('f'),(0,0),6)
 rgb=np.clip(rgb*(1-fade[:,:,None])+np.float32([98,94,91])*fade[:,:,None],0,255).astype('uint8')
 if l>0:
    ramp=np.linspace(0,1,128)[None,:,None]
    rgb[:,:128]=floor_map[:,l:l+128]*(1-ramp)+rgb[:,:128]*ramp
 floor_map[:,l:r]=rgb
 print('tile',idx,round(time.perf_counter()-t,1),flush=True)
cv.imwrite('floor.jpg',floor_map,[cv.IMWRITE_JPEG_QUALITY,97])
cv.imwrite('floorcrop.jpg',floor_map[1260:1870,1630:3310])
cv.imwrite('floorcheck.jpg',cv.resize(floor_map,(2048,512),interpolation=cv.INTER_AREA))
