from pathlib import Path
import cv2 as cv,numpy as np,time,sys,shutil
cv.setNumThreads(3)
shutil.copyfile(Path(__file__).with_name('roof_poses.npz'),'allposes.npz')
p=np.load('allposes.npz'); selected={int(n.split('.')[0]):str(n) for n in p['names']}
cap=cv.VideoCapture(sys.argv[1])
if not cap.isOpened():raise ValueError('Cannot open phone video')
Path('pool').mkdir()
i=0
while cap.grab():
 if i in selected:
    ok,im=cap.retrieve()
    if not ok or im.shape[:2]!=(1920,1080):raise ValueError('Frame orientation/size mismatch')
    assert cv.imwrite('pool/'+selected.pop(i),cv.resize(im,(720,1280),interpolation=cv.INTER_AREA),[cv.IMWRITE_JPEG_QUALITY,95])
 if i%1800==0:print(i,'frames decoded',flush=True)
 i+=1
cap.release()
if selected:raise RuntimeError('Incomplete input video')
print('Poses',len(p['names']),'frames',i)
