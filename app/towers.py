from geo import *
from machines import front
steel=[76,87,102];rail=[150,158,164];alloy=[177,181,179];pipe=[113,124,132]
def steps(cx,start,end,landing,z1,w=0.305,secondary=False):
 # Measured slope and centerline from step returns. Surface step count inferred.
 rise=.051;count=8 if not secondary else 9; z0=.061
 color=[99,112,126] if secondary else steel
 for side in [-1,1]:
    x=cx+(w/2)*side
    block([x,start,.016],[.120,.143,.088],[162,159,149])
    block([x,start,.062],[.062,.087,.012],color)
    beam([x,start,z0],[x,end,z1-.013],.022,.045,color)
    for y in [start,end,landing]:
        zz=z0 if y==start else z1
        if y==landing and secondary:continue
        rod([x,y,zz-.02],[x,y,zz+.278],.0068,rail,8)
    for zh in [.145,.277]:
        rod([x,start,z0+zh],[x,end,z1+zh],.0064,rail,9)
        rod([x,end,z1+zh],[x,landing,z1+zh],.0064,rail,9)
    if secondary:
        rod([x,start,z0+.077],[x,end,z1+.077],.0057,rail,8)
    else:
        for y in np.arange(start+.051,end-.015,.051):
            zz=z0+(z1-z0)*(y-start)/(end-start)
            rod([x,y,zz-.011],[x,y,zz+.275],.0027,steel,6)
        for y in np.arange(end+.05,landing-.02,.05):rod([x,y,z1],[x,y,z1+.276],.0027,steel,6)
    block([x,end+.018,z1*.49],[.036,.042,z1*.99],color)
    block([x,end+.018,.016],[.104,.113,.081],[163,161,151])
 for j in range(count):
    t=(j+.70)/count;y=start+(end-start)*t;z=z0+(z1-z0)*t+.014
    block([cx,y,z],[w-.018,(end-start)/count+.006,.011],[151,153,155])
    block([cx,y-.5*(end-start)/count,z-.004],[w-.016,.006,.015],[106,116,125])
    for d in [-.011,.009]:block([cx,y+d,z+.0055],[w-.024,.0024,.0012],[88,92,93])
 block([cx,(end+landing)/2,z1-.012],[w+.034,landing-end+.027,.036],color)
 block([cx,(end+landing)/2,z1+.006],[w+.034,landing-end+.029,.005],[146,149,148])
def tower(west):
 if west:x1,x2,y,yend,cx=-5.14,-3.352,1.562,2.045,-4.222
 else:x1,x2,y,yend,cx=3.685,5.478,1.602,2.045,4.582
 s=1 if west else -1;L=x2-x1;mid=(x1+x2)/2;d=yend-y
 use('09 Tower | west facade and frame' if west else '10 Tower | east facade and frame')
 # Retain only visible depth, with a plain back at limit of video coverage.
 block([mid,y+d/2,1.185],[L,d,1.103],[97,103,105])
 block([mid,y+d/2,1.744],[L+.022,d+.014,.026],[165,169,169])
 block([mid,y+d/2,.603],[L+.011,d+.025,.065],[133,141,146])
 for j in range(9):
    x=x1+L*j/9;end=x1+L*(j+1)/9
    for k,(lo,hi) in enumerate([(.638,1.218),(1.227,1.732)]):
        n=5 if west else 4
        m=(j+2*k)%n
        u0=(m+.035)/n;u1=(m+.948)/n;v0=(1-k)*.5+.01;v1=v0+.48
        uv=[[u0,v1],[u1,v1],[u1,v0],[u0,v0]]
        front(x+.004,end-.004,y-.0007,lo,hi,('west' if west else 'east')+'skin.jpg',255,uv)
    block([x,y-.005,1.185],[.007,.012,1.115],[106,106,104])
    block([x+.004,y-.011,1.185],[.003,.002,1.115],[178,182,180])
 for z in [.634,1.221,1.736]:block([mid,y-.009,z],[L+.008,.015,.006],alloy)
 # shadowed sides with screen bracing
 for sign in [-1,1]:
    x=x1 if sign==-1 else x2
    if sign==s:
        block([x,y+d/2,1.194],[.005,d-.012,1.062],[36,41,48])
        for j in range(33):
            block([x+s*.003,y+d/2,.679+j*.032],[.002,d-.015,.003],[50,53,57])
        for p,q in [(.677,1.697),(1.697,.677)]:rod([x+s*.007,y,p],[x+s*.007,yend,q],.004,alloy,6)
    else:
        block([x,y+d/2,1.182],[.012,d,1.1],[175,178,176])
        for yy in np.linspace(y,yend,4):block([x,y*0+yy,1.188],[.018,.008,1.1],[115,122,129])
        block([x,y+d/2,1.221],[.019,d,.011],[109,118,124])
    for yy in [y,yend]:block([x,yy,1.187],[.024,.021,1.12],[149,152,150])
 for x in np.linspace(x1+.059,x2-.059,5):
    for yy in [y+.029,yend-.034]:
        block([x,yy,.052],[.12,.137,.152],[149,145,138])
        block([x,yy,.339],[.066,.062,.465],steel)
        block([x,yy,.134],[.091,.086,.016],[75,77,76])
    block([x,(yend+y)/2,.553],[.057,d+.01,.052],steel)
 # large low horizontal pipe + coupling rings
 rod([x1+.064,y+.166,.319],[x2-.057,y+.166,.319],.119,[89,99,107],24)
 for xx in [x1+.13,x2-.21,mid]:rod([xx,y+.166,.319],[xx+.023,y+.166,.319],.13,[128,132,133],24)
 for xx in [x1+.175,x2-.175]:
    block([xx,y+.166,.124],[.069,.11,.226],steel)
    block([xx,y+.166,.009],[.123,.149,.066],[164,164,162])
 # caged service ladder against the front skin
 lx=cx+.395*s;ly=y-.117
 for dx in [-.064,.064]:
    rod([lx+dx,ly,.068],[lx+dx,ly,1.81],.0053,alloy)
    for z in [.641,1.227,1.70]:
        rod([lx+dx,ly,z],[lx+dx,y,z],.005,alloy)
 for z in np.arange(.086,1.806,.082):rod([lx-.064,ly,z],[lx+.064,ly,z],.0034,alloy,7)
 for z in np.arange(.776,1.824,.169):
    ring(lx,ly-.019,z,.108,.0024,.008,alloy,32)
 for a in np.linspace(pi,2*pi,6):
    x=lx+.108*cos(a);yy=ly-.019+.108*sin(a);rod([x,yy,.776],[x,yy,1.794],.0026,alloy,6)
 use('11 Stairs | west' if west else '12 Stairs | east')
 steps(cx,.654 if west else .719,1.193 if west else 1.243,y,.61,.296)
 sec=-2.938 if west else 3.217
 steps(sec,.793 if west else .756,1.346,2.016,.59,.37,True)
 edge=x2 if west else x1
 block([(edge+sec)*.5,1.811,.577],[abs(edge-sec),.418,.035],steel)
 for x in [sec-.173*s,sec+.174*s]:
    block([x,1.961,.277],[.042,.044,.604],steel)
    rod([x,1.981,.584],[x,1.981,.869],.0066,rail,8)
 for z in [.665,.74,.856]:
    rod([sec+.185*s,2.012,z],[edge,2.012,z],.0054,rail,8)
 rod([edge,2.012,.592],[edge,2.012,.859],.0064,rail)
def ducts():
 use('13 Service | visible rear ductwork')
 # Short equipment connections stop at the back cut of the survey.
 for x1,x2 in [(-2.78,-1.956),(-1.16,.083),(2.47,3.026)]:
    block([(x1+x2)/2,1.198,.062],[x2-x1,.181,.085],[133,136,134])
    for x in np.arange(x1+.064,x2,.353):
        block([x,1.198,.009],[.037,.177,.066],steel)
        block([x,1.198,.067],[.014,.19,.091],[102,107,109])
 rod([-.608,1.205,.177],[.084,1.205,.177],.108,pipe,24)
 for x in [-.547,-.078]:rod([x,1.205,.177],[x+.024,1.205,.177],.122,alloy,24)
 rod([-.078,1.235,.185],[-.078,1.92,.185],.102,pipe,24)
 rod([-.078,1.90,.185],[.189,1.90,.185],.10,pipe,24)
 rod([-1.571,1.38,.461],[-1.571,1.915,.461],.197,pipe,36)
 for y in [1.45,1.812]:rod([-1.571,y,.461],[-1.571,y+.028,.461],.21,alloy,36)
 # Roof service cabinets visible in the rear of the run, unobserved backs capped.
 for x1,x2,y,z1 in [(.163,.811,1.779,1.141),(1.948,2.32,1.495,.644)]:
    mid=(x1+x2)*.5
    block([mid,(2.043+y)/2,z1*.5-.011],[x2-x1,2.043-y,z1+.047],[188,192,190])
    block([mid,(2.043+y)/2,z1+.021],[x2-x1+.022,2.075-y,.019],[177,185,185])
    block([mid,(2.043+y)/2,.069],[x2-x1+.018,2.062-y,.124],[120,125,121])
 for x in [.263,.381]:
    rod([x,1.705,.529],[x,1.705,1.363],.0063,steel)
    for z in [.59,.99,1.12]:rod([x,1.705,z],[x,1.78,z],.0051,steel)
    arc=[[x,1.762-.057*cos(a),1.363+.057*sin(a)]for a in np.linspace(0,pi,13)]
    for a,b in zip(arc,arc[1:]):rod(a,b,.0063,steel,8,cap=False)
    rod(arc[-1],[x,1.819,1.152],.0063,steel)
 for z in np.arange(.536,1.31,.084):rod([.263,1.705,z],[.381,1.705,z],.0047,steel,7)
 for x in [2.005,2.132]:block([x,1.493,.373],[.005,.007,.469],[105,108,107])
