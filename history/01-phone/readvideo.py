from pathlib import Path
import time,json,cv2 as c,numpy as np
c.setNumThreads(3)
t=time.perf_counter()
import os
cap=c.VideoCapture(os.environ.get('PHONE_INPUT','roof-input.mp4'))
if not cap.isOpened(): raise ValueError('video cannot open')
frame=0
Path('pool').mkdir(exist_ok=True)
stats=[];buf=[]
def pick():
    sharp,im,n,tm=max(buf,key=lambda a:a[0])
    buf.clear()
    filename=f'pool/{n:05}.jpg'
    c.imwrite(filename,c.resize(im,(720,1280),interpolation=c.INTER_AREA),[c.IMWRITE_JPEG_QUALITY,95])
    stats.append((n,tm,round(float(sharp),3)))
while cap.grab():
    if frame%4==0:
        yes,im=cap.retrieve()
        if yes:
            small=c.cvtColor(c.resize(im,(360,640),interpolation=c.INTER_AREA),c.COLOR_BGR2GRAY)
            sharp=c.Laplacian(small,c.CV_32F).var()
            buf.append((sharp,im,frame,cap.get(c.CAP_PROP_POS_MSEC)))
    frame+=1
    if frame%12==0 and buf:pick()
    if frame%1800==0:print(frame,time.perf_counter()-t,flush=True)
if buf:pick()
cap.release()
elapsed=time.perf_counter()-t
print(frame,len(stats),stats[-1],elapsed)
Path('pool.json').write_text(json.dumps(dict(frames=frame,seconds=elapsed,stats=stats)))
