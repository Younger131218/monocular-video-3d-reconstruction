import numpy as np
# World in original reconstruction units. Boxes and wall fit correspond to this site only.
pits=np.array([[-5.022,-.184,.0185],[-3.863,-.184,.0225],[-2.707,-.169,.023],[-1.551,-.160,.025]])
pads=np.array([(x,y,.024) for x,y0 in [(-4.596,-.183),(-4.310,-.180),(-2.273,-.166),(-1.985,-.164)] for y in (y0-.144,y0+.144)])
def dz(x,y):
    d=np.zeros(x.shape,'f')
    for cx,cy,h in pits:
        delta=np.maximum(np.abs(x-cx),np.abs(y-cy))
        d=np.where((delta<.256)&(delta>.157),h,d)
        d=np.where(delta<=.157,h-.014,d)
    for cx,cy,h in pads:
        delta=np.maximum(abs(x-cx),abs(y-cy))
        d=np.where(delta<.058,h,d)
    return d.astype('f')
xmin=-5.86
xmax=6.30
ymin=-.86
ymax=2.18
