"""Generate repeatable 3-D geometry tests, without downloading any imagery."""
from pathlib import Path
import json, csv
import cv2 as cv
import numpy as np
from stereo import texture


def render(dir,truth_only=False):
    rng=np.random.default_rng(58)
    W,H,f=800,560,720
    def tile(w,h):
        t=texture(rng,h,w)
        a=cv.cvtColor(t,cv.COLOR_GRAY2BGR)
        a=(a*.7+rng.integers(8,95,(1,1,3))).clip(0,255).astype('uint8')
        for k in range(15):
            c=tuple(map(int,rng.integers(20,226,3)))
            x,y=map(int,rng.integers(0,[w,h]))
            cv.rectangle(a,(x,y),(x+int(rng.integers(10,w//3)),y+int(rng.integers(10,h//3))),c,2)
        return a
    floor=tile(1800,1800)
    buildings=[]
    for j in range(-1,2):
        for i in range(-2,3):
            x,y=i*7+rng.uniform(-.7,.7),j*6+rng.uniform(-.5,.5)
            h=rng.uniform(2,6); w=rng.uniform(1.4,2.4); d=rng.uniform(1.4,2.3)
            base=np.array([[x-w,y-d,0],[x+w,y-d,0],[x+w,y+d,0],[x-w,y+d,0]])
            top=base+[0,0,h]
            faces=[(top,tile(180,180))]
            for k in range(4):
                l=(k+1)%4
                faces.append((np.array([base[k],base[l],top[l],top[k]]),tile(180,160)))
            buildings.append((x,y,faces))
    (dir/"boxes3d.json").write_text(json.dumps([[*faces[0][0][0],*faces[0][0][2,:2]] for _,_,faces in buildings]))
    if truth_only:return
    def view(C,target):
        z=target-C;z=z/np.linalg.norm(z)
        x=np.cross(z,[0,0,1]); x/=np.linalg.norm(x)
        R=np.array([x,np.cross(z,x),z])
        def place(img,pts,t):
            v=(pts-C)@R.T
            dest=(v[:,:2]*f/v[:,2:]+[W/2,H/2]).astype('f')
            h,w=t.shape[:2]
            M=cv.getPerspectiveTransform(np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),dest)
            cv.warpPerspective(t,M,(W,H),dst=img,borderMode=cv.BORDER_TRANSPARENT)
        img=np.zeros((H,W,3),'uint8')
        place(img,np.array([[-32,-32,0],[32,-32,0],[32,32,0],[-32,32,0]]),floor)
        for _,_,faces in sorted(buildings,key=lambda b:-(b[0]-C[0])**2-(b[1]-C[1])**2):
            for pts,t in faces:
                if np.dot(C-pts[0],np.cross(pts[1]-pts[0],pts[2]-pts[0]))>0:
                    place(img,pts,t)
        return cv.GaussianBlur(img,(3,3),.62)
    folder=dir/'uav';folder.mkdir()
    cameras={}
    for n,(x,y) in enumerate([(x,y) for y,order in [(-11,1),(-5,-1),(1,1)] for x in np.arange(-10,11,4)*order]):
        C=np.array([x,y,25.0+.8*np.cos(x)])
        img=view(C,np.array([x*.73,y+5,0]))
        name=f'{n:04}.jpg'; cv.imwrite(str(folder/name),img)
        cameras[name]=C.tolist()
    (dir/'uav_truth.json').write_text(json.dumps(cameras))
    v=cv.VideoWriter(str(dir/'orbit.avi'),cv.VideoWriter_fourcc(*'MJPG'),12,(W,H))
    if not v.isOpened():raise RuntimeError('MJPG not available')
    for n,a in enumerate(np.linspace(-.77,.77,72)):
        C=np.array([21*np.sin(a),-21*np.cos(a),14+2*np.cos(3*a)])
        v.write(view(C,np.array([0.,0.,2.])))
    v.release()


def sat(dir,seed=777,noise=4):
    # Synthetic affine special case of RPC00B. Coordinates are constructed, no real site.
    rng=np.random.default_rng(seed)
    w,h=540,400; m=40
    a=texture(rng,h,w+2*m);b=a.copy()
    gt=[]
    for r in range(4):
        for c in range(5):
            x=33+c*101+int(rng.integers(-8,8));y=23+r*98+int(rng.integers(-6,6))
            dx=int(rng.integers(37,60));dy=int(rng.integers(39,65));z=int(2*rng.integers(4,17))
            gt.append([len(gt)+1,x,y,x+dx,y+dy,z])
            roof=texture(rng,dy,dx)
            for im,sgn in [(a,-1),(b,1)]:
                x0=x+m+sgn*(z//2)
                im[y:y+dy,min(x0,x+m):max(x0,x+m)+dx]=70
                im[y:y+dy,x0:x0+dx]=roof
    b=np.clip(b*.93+rng.normal(0,noise,b.shape)+5,0,255).astype('uint8')
    for name,img in [('left',a),('right',b)]:
        cv.imwrite(str(dir/(name+'.png')),img)
    def rpc(sign):
        const=[1]+[0]*19
        row=[0,0,-1]+[0]*17
        col=[0,1,0,sign*20/(w/2)]+[0]*16
        return [0,0,h/2,w/2+m,0,0,100,h/2,w/2,h*.000005,w*.000005,40]+row+const+col+const
    cfg=dict(left='left.png',right='right.png',rpc_left=rpc(-1),rpc_right=rpc(1),
        grid=dict(lon0=-w*.000005,lat0=h*.000005,dlon=.00001,dlat=-.00001,width=w,height=h),
        z_min=96,z_max=136,z_step=1,base=100,min_area_m2=200)
    (dir/'pair.json').write_text(json.dumps(cfg,indent=2))
    with (dir/'truth.csv').open('w',newline='') as f:
        z=csv.writer(f);z.writerow(['id','x0','y0','x1_exclusive','y1_exclusive','height_m']);z.writerows(gt)


if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1]);folder.mkdir(parents=True,exist_ok=False)
    sat(folder);render(folder)
    print('Created',folder)
