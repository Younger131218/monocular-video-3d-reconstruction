from photo import *
from rect import plane
from pathlib import Path
items={'west':(-5.24,-3.285,1.562,.56,1.752),'east':(3.64,5.592,1.598,.56,1.752),'cab':(-1.95,-1.166,.993,.074,.63),'unit1':(-.378,-.07,.51,.13,.645),'unit2':(.197,.431,.495,.13,.64),'hvac':(.582,2.61,.455,.18,.445),'long':(-.76,.59,-.46,.00,.122),'base':(-.76,.59,.408,.00,.115)}
if __name__=='__main__':
 for name,(left,right,y,z0,z1) in items.items():
    X=plane(left,right-left,y,0,z0,z1,590 if name in ['east','west'] else 920)
    src=[i for i in high if abs(C[i,0]-(left+right)/2)<2.3 and C[i,1]<y-.045]
    img,q=blend(X,[0,-1,0],source=src,quality=1,top=4,scale=9)
    print(name,len(src),np.percentile(q,[5,50,95]),flush=True)
    cv.imwrite(name+'.jpg',img,[cv.IMWRITE_JPEG_QUALITY,97])
