from geo import *
from floorfit import floor
def front(x1,x2,y,z1,z2,tex,tint=255,uv=None):
 face([[x1,y,z1],[x2,y,z1],[x2,y,z2],[x1,y,z2]],(tint,)*3,tex,uv)
def stone(x,y,z,l,d):
 z0=-.034
 block([x,y,(z+z0)/2],[l,d,z-z0],[148,148,141])
 for s in [-1,1]:
    for j in range(3):
        x1=x-l/2+l*j/3;x2=x1+l/3
        yy=y+(d/2+.0002)*s
        aa=[[x1,yy,z0],[x2,yy,z0],[x2,yy,z],[x1,yy,z]]
        face(aa[::(-s)],[[96]*3,[96]*3,[222]*3,[222]*3],'stone.jpg')
        yy=y+d/2
        if s==1:face([[x1,yy-d,z+.0002],[x2,yy-d,z+.0002],[x2,yy,z+.0002],[x1,yy,z+.0002]],(249,251,255),'stone.jpg')
def fan(x,y,z,r):
 night=[27,33,39];steel=[44,50,58]
 rod([x,y,z],[x,y,z+.003],r,[63,72,78],48)
 ring(x,y,z+.003,r,.003,.005,[150,155,151])
 for j in range(5):
    a=j*pi*.4;shape=[]
    for angle,L in [(0,.17),(.27,.96),(.83,.92),(.59,.25)]:
        shape.append([x+r*L*cos(a+angle),y+r*L*sin(a+angle),z+.0046])
    face(shape,[[26,30,32],[33,40,44],[57,64,69],[31,36,37]])
 rod([x,y,z+.003],[x,y,z+.020],r*.205,[55,60,63],18,r*.18)
 for j in range(8):
    ring(x,y,z+.005+j*r*.049,r*(1.035-.031*j),.00096,.00158,night,40)
 for j in range(1,7):
    ring(x,y,z+.005+r*(.343+.008*j),r*(.81-j*.11),.00079,.0016,night,40)
 for j in range(8):
    a=pi*j/4+.15
    def f(q,h):return [x+cos(a)*q*r,y+sin(a)*q*r,z+r*h]
    rod(f(1.09,.01),f(.815,.404),.00185,steel,6,cap=False)
    rod(f(.815,.404),f(.068,.427),.00154,night,6,cap=False)
    rod(f(1.09,0),f(1.09,.031),.0033,steel,7)
 rod([x,y,z+r*.399],[x,y,z+r*.453],r*.115,steel,16)
def drycooler(x,y,z,w,dual,back,base):
 d=.337;top=z+.134
 shell=[179,193,194] if back else [172,183,183]
 for sx in [-1,1]:
    for sy in [-1,1]:
        x1=x+sx*(w/2-.026);y1=y+sy*(d/2-.018)
        block([x1,y1,(base+z)/2],[.039,.038,z-base+.010],shell)
        block([x1,y1,base+.003],[.051,.055,.006],[131,141,138])
        for j in range(5):
            for k in [-1,1]:
                z1=z-.023-.009*j
                beam([x1+.0197*sx,y1+k*.004,z1],[x1+.0197*sx,y1+k*.013,z1-.006],.0019,.0016,[72,87,88])
 block([x,y,z+.067],[w,d,.134],shell)
 block([x,y,top],[w+.006,d+.005,.004],[190,201,201])
 for sy in [1,-1]:
    yy=y+sy*(d/2+.00035)
    v=[[x-w/2,yy,z],[x+w/2,yy,z],[x+w/2,yy,top-.001],[x-w/2,yy,top-.001]]
    if (back and sy==-1) or (not back and sy==1):
        face(v if sy<0 else [v[1],v[0],v[3],v[2]],(253,254,255),'panel.jpg')
    else:
        for j in range(3):
            block([x,yy,z+.011+j*.004],[w-.01,.0014,.0025],[81,96,99])
 for side in [-1,1]:
    xi=x+side*(w/2)
    for i in range(4):
        block([xi,y,z+.015+.0050*i],[.0015,d-.012,.0028],[65,72,78])
    for yy in [y-.153,y+.153]:
        rod([xi,yy,top-.018],[xi+side*.0021,yy,top-.018],.002,[83,87,90],6)
 if dual:
    for dx in [-.121,.121]:fan(x+dx,y,top+.002,.105)
 else:fan(x,y,top+.002,.133)
 # insulation and condensate elbow at the connection end
 x1=x-w*.5;y1=y-.135
 rod([x1,y1,z+.012],[x1-.036,y1,z+.012],.006,[180,178,169],8)
 rod([x1-.036,y1,z+.012],[x1-.036,y1,base+.014],.006,[188,193,189],8)
def outdoor():
 use('03 HVAC | condenser rows')
 for y,z in [(-.391,.108),(-.071,.112),(.46,.118),(.762,.118)]:stone(.939,y,z,3.366,.112)
 for j,back in enumerate([False,True]):
    cy=[-.230,.621][j];bz=[.109,.118][j]
    for i,(cx,w) in enumerate([(.86,.416),(1.519,.438),(2.227,.519)]):
        drycooler(cx+(.027 if not back else 0),cy,.232+.009*j,w,i==2,back,bz)
 for x,w in [(-.223,.268),(.319,.211)]:
    for side in [-1,1]:
        block([x+side*(w/2-.015),.636,.133],[.025,.33,.026],[99,107,107])
    block([x,.636,.379],[w,.295,.475],[203,209,207])
    block([x,.636,.617],[w+.006,.301,.008],[204,210,207])
    front(x-w/2,x+w/2,.488,.145,.614,'unit.jpg' if x<0 else 'vent.jpg')
    for s in [-1,1]:
        xx=x+s*(w/2+.0004)
        face([[xx,.512,.165],[xx,.764,.165],[xx,.764,.60],[xx,.512,.60]][::s],(237,241,242),'vent.jpg')
    ring(x,.636,.623,w*.40,.003,.004,[77,83,80])
    rod([x,.636,.621],[x,.636,.624],w*.382,[50,59,63],32)
    for i in range(7):ring(x,.636,.626,(i+1)*w*.052,.001,.0016,[97,104,103],28)
 # insulated pipe & cross-tray
 dark=(44,51,54)
 for a,b in [((-.471,.43,.144),(2.621,.43,.144)),((2.621,.43,.144),(2.621,1.40,.144)),((-.471,.43,.144),(-.471,.636,.144)),((-.471,.636,.144),(-.33,.636,.144))]:
    rod(a,b,.024,dark,16)
 for x in np.arange(-.35,2.6,.47):rod([x,.43,.144],[x+.009,.43,.144],.026,[167,168,160],12)
 block([2.666,.362,.189],[.102,1.729,.039],[87,102,112])
 for y in [-.1,.645,1.09]:
    block([2.666,y,.074],[.022,.021,.198],[123,133,134])
    block([2.666,y,-.003],[.045,.046,.023],[91,100,100])
def cabinet():
 use('04 Electrical | cabinet bank')
 block([-1.557,1.19,.023],[.83,.423,.105],[163,160,152])
 block([-1.557,1.19,.076],[.794,.40,.017],[89,92,94])
 block([-1.557,1.19,.350],[.782,.39,.541],[185,187,184])
 for j in range(3):
    x=-1.948+j*.261
    uv=[[j/3,1],[(j+1)/3,1],[(j+1)/3,0],[j/3,0]]
    front(x+.002,x+.259,.994,.084,.621,'cab.jpg',255,uv)
    block([x+.234,.988,.373],[.006,.012,.043],[49,55,55])
    block([x,.994,.354],[.004,.004,.537],[84,86,84])
    block([x+.130,1.183,.624],[.260,.405,.010],[201,204,199])
 for s in [-1,1]:
    for i in range(6):block([-1.557+s*.392,1.20,.162+i*.012],[.002,.18,.003],[110,113,113])
def caps():
 use('05 Service | deck fittings')
 for x,y in [(-2.185,.304),(-4.158,.276),(-.62,.286),(1.576,.30),(2.312,.303),(3.952,.280)]:
    z=float(floor(x,y))
    block([x,y,z+.003],[.026,.028,.006],[67,70,72])
    rod([x,y,z],[x,y,z+.076],.009,[52,56,61],10)
    rod([x,y,z+.072],[x,y,z+.145],.006,[181,184,179],10)
    rod([x,y,z+.140],[x,y,z+.155],.008,[193,194,187],20,.030)
    ring(x,y,z+.155,.030,.0014,.0024,[196,196,186],24)
