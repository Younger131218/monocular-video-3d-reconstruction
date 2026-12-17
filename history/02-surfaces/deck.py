from geo import *
from params import *
from floorfit import floor
def texuv(v):
 p=np.asarray(v);return np.column_stack([(p[:,0]-xmin)/(xmax-xmin),(ymax-p[:,1])/(ymax-ymin)])
def top(v,c=(255,255,255)):
 face(v,c,'ortho.jpg',texuv(v))
def slab():
 use('01 Deck | continuous orthomosaic')
 xx=np.linspace(-5.784,6.213,381);yy=np.linspace(-.788,2.054,97)
 x,y=np.meshgrid(xx,yy)
 z=floor(x,y);u,v=x.ravel(),y.ravel()
 vert=np.stack([u,v,z.ravel()],1)
 a=np.arange(x.size).reshape(x.shape)[:-1,:-1].ravel()
 idx=np.stack([a,a+1,a+x.shape[1]+1,a+x.shape[1]],1);f=idx[:,qtri].reshape(-1,3)
 # fine cast contact shading at raised components and the curb
 factor=np.ones_like(u)
 def shade(cx,cy,dx,dy,depth,width):
    nonlocal factor
    dist=np.hypot(np.maximum(0,abs(u-cx)-dx),np.maximum(0,abs(v-cy)-dy))
    factor*=1-depth*np.exp(-dist/width)
 for cx,cy,h in pits:shade(cx,cy,.25,.25,.17,.018)
 for cx,cy,h in pads:shade(cx,cy,.054,.054,.19,.012)
 for y0 in [-.392,-.072,.461,.761]:shade(.94,y0,1.67,.057,.23,.027)
 for cx,cy,dx,dy in [(-4.25,1.84,.90,.30),(4.58,1.84,.90,.30),(-1.55,1.26,.395,.27)]:
    shade(cx,cy,dx,dy,.38,.12)
 shade(.18,-.70,6,.12,.22,.04)
 put(vert,f,factor[:,None]*[255,255,255],texuv(vert),'ortho.jpg')
 # skirt and underside
 for border in (vert[:len(xx)],vert[len(xx)-1::len(xx)],vert[-len(xx):][::-1],vert[::len(xx)][::-1]):
    w=border.copy();w[:,2]=-.067
    for i in range(len(w)-1):face([w[i],w[i+1],border[i+1],border[i]],[[66,70,73]]*2+[[115,119,119]]*2)
 face([[-5.784,-.788,-.067],[-5.784,2.054,-.067],[6.213,2.054,-.067],[6.213,-.788,-.067]],(75,80,83))
def plinths():
 use('02 Plinths | fitted rims and recesses')
 for i,(x,y,h) in enumerate(np.vstack([pits,pads])):
    z=float(floor(x,y))+h
    def square(size,z):return np.array([[x-size,y-size,z],[x+size,y-size,z],[x+size,y+size,z],[x-size,y+size,z]])
    radius=.256 if i<4 else .058
    outer=square(radius,z-.003);rim=square(radius-.003,z);bot=square(radius+.001,z-h-.018)
    inner=square(.16,z);corner=square(.157,z-.003)
    water=square(.157,max(z-.014,float(floor(x,y))+.0055))
    for a in range(4):
        b=(a+1)%4
        p=[bot[a],bot[b],outer[b],outer[a]]
        tex=texuv([square(radius-.012,z)[a],square(radius-.012,z)[b],rim[b],rim[a]])
        face(p,[[92,92,92],[92,92,92],[202,199,196],[202,199,196]],'ortho.jpg',tex)
        top([outer[a],outer[b],rim[b],rim[a]],(232,230,227))
        if i<4:
            top([rim[a],rim[b],inner[b],inner[a]])
            top([inner[a],inner[b],corner[b],corner[a]],(193,191,189))
            face([corner[a],corner[b],water[b],water[a]],[[122,111,95]]*2+[[59,55,47]]*2)
    top(water if i<4 else rim)
    if i<4:
        for j in range(4):
            for k in [-.153,0,.153]:
                dx,dy=np.array([k,.198])@np.linalg.matrix_power(np.array([[0,-1],[1,0]]),j)
                tx,ty=x+dx,y+dy
                length=.089+.006*sin((tx+ty)*314)
                rod([tx,ty,z-.001],[tx,ty,z+.0034],.0047,(85,63,45),7,.0022)
                rod([tx,ty,z],[tx+.0012*sin(91*ty),ty+.001*cos(92*tx),z+length],.0018,[144,80,51],8)
postx=[-5.74,-5.26,-4.69,-4.11,-3.52,-2.93,-2.35,-1.79,-1.19,-.625,-.06,.51,1.13,1.71,2.32,2.89,3.49,4.05,4.61,5.20,5.78,6.16]
def wall(name,origin,theta,posts):
 use(name)
 X=np.array([cos(theta),sin(theta),0]);Y=np.array([-sin(theta),cos(theta),0]);Z=np.array([0.,0.,1.]);rot=np.stack([X,Y,Z])
 def pt(s,d,z):return origin+X*s+Y*d+Z*z
 def B(s,d,z,l,w,h,c,sh=(.86,.68,.97,.76,1.16,.55)):
    block(pt(s,d,z),[l,w,h],c,rot,sh)
 lo=posts[0];hi=posts[-1];mid=(lo+hi)/2
 B(mid,.04,-.003,hi-lo+.094,.196,.062+(0 if theta<.1 and theta>0 else .001),[96,105,115])
 B(mid,.131,.024,hi-lo+.094,.017,.011+(0 if abs(theta)<.1 else .001),[130,139,148])
 B(mid,-.041,1.759,hi-lo+.078,.084,.038+(0 if abs(theta)<.1 else .001),[111,121,132])
 B(mid,-.051,1.733,hi-lo+.076,.074,.017,[55,62,72])
 B(mid,-.051,.060,hi-lo+.078,.061,.022,[65,75,86])
 for s in posts:
    if abs(theta)>1 and s>.7 and theta<0:continue
    if theta>1 and s<-.6:continue
    B(s,.002,.039,.087,.089,.022,[139,134,123])
    B(s,.002,.054,.079,.084,.008,[76,72,63])
    B(s,0,.906,.062,.073,1.704,[100,111,122])
    B(s,-.042,.904,.073,.017,1.692,[65,75,88])
    B(s-.029,.036,.90,.004,.003,1.68,[136,147,154])
    B(s+.030,.036,.90,.003,.003,1.68,[66,75,84])
    for sign in [-1,1]:
        for zz in [.071,1.722]:
            rod(pt(s+.021*sign,.036,zz),pt(s+.021*sign,.039,zz),.0037,[120,126,131],6)
 # swept blade with inclined web, lip, folded leading edge, open air gap
 yz=np.array([[-.083,-.020],[-.038,.011],[-.038,.018],[-.044,.018],[-.087,-.011],[-.088,-.019]])
 colors=np.array([[41,47,59],[96,104,119],[135,144,156],[69,78,94],[54,61,74],[36,44,57]])
 for a,b in zip(posts,posts[1:]):
    B(a+.031,-.055,.894,.004,.07,1.66,[53,61,73])
    B(b-.031,-.055,.894,.004,.07,1.66,[50,58,68])
    for j in range(31):
        z=.092+j*.05425
        light=(.95+.06*cos(5*a)+.04*sin(j*1.24+2*a)+.07*(j/30))
        core=yz[:,0,None]*Y+yz[:,1,None]*Z
        v1=pt(a+.029,0,z)+core;v2=pt(b-.029,0,z)+core
        # z cross section traverses CCW around local +X. Side normal = tangent cross axis.
        vv=np.stack([v1,np.roll(v1,-1,axis=0),np.roll(v2,-1,axis=0),v2],1)
        put(vv,bi,np.repeat(colors*light,4,axis=0))
        ft=np.array([[0,1,2],[0,2,3],[0,3,4],[0,4,5]])
        put(np.vstack([v1,v2]),np.vstack([ft[:,::-1],ft+6]),[52,58,66])
def screens():
 wall('06 Louvers | long run',np.array([0,-.698,0]),.005,postx)
 wall('07 Louvers | west return',np.array([-5.74,0,0]),-pi/2,[-2.012,-1.727,-1.127,-.515,.025,.721])
 wall('08 Louvers | east return',np.array([6.16,0,0]),pi/2,[-.668,.006,.594,1.194,1.818,2.009])
if __name__=='__main__':
 slab();plinths();screens();export(Path('try.glb'))
