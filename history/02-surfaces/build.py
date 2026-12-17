from deck import *
from machines import *
from towers import *
out.mkdir(parents=True,exist_ok=True)
start=time.perf_counter()
slab();plinths();outdoor();cabinet();caps();screens()
tower(True);tower(False);ducts()
export(out/'Roof-V2.glb')
print('assembly',round(time.perf_counter()-start,2))
