import cv2 as c,numpy as np,sys
from pathlib import Path
c.setNumThreads(2)
vid=c.VideoCapture('roof-input.mp4')
step=int(sys.argv[1]) if len(sys.argv)>1 else 6
begin=int(sys.argv[2]) if len(sys.argv)>2 else 0
end=int(sys.argv[3]) if len(sys.argv)>3 else 329
size=int(sys.argv[4]) if len(sys.argv)>4 else 144
shots=[]
files=sorted(Path('pool').glob('*.jpg'))
for sec in range(begin,end,step):
    if sec*2.5+1<len(files):
        im=c.imread(str(files[round(sec*2.5)]))
    else:
        vid.set(c.CAP_PROP_POS_FRAMES,int(30*sec));ok,im=vid.read()
        if not ok:continue
    im=c.resize(im,(size,round(size*16/9)),interpolation=c.INTER_AREA)
    c.rectangle(im,(0,0),(60,20),(0,0,0),-1)
    c.putText(im,'%d:%02d'%(sec//60,sec%60),(2,15),c.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,c.LINE_AA)
    shots.append(im)
while len(shots)%9:shots.append(np.zeros_like(im))
c.imwrite(f'sheet{begin}.jpg',np.vstack([np.hstack(shots[i:i+9]) for i in range(0,len(shots),9)]))
