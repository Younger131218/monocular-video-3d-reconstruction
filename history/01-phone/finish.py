from pathlib import Path
import sys,time,subprocess,json,os
base=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve()
if not (out/'surface.ply').exists():sys.exit("Complete run_scene.py first")
if (out/'Roof.glb').exists():sys.exit("Roof.glb exists. Use a fresh output directory.")
env=dict(os.environ,OMP_NUM_THREADS='9',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1')
t=time.perf_counter();record={}
for name in ['smooth','texture','glb']:
    start=time.perf_counter()
    with (out/(name+'.log')).open('w',encoding='utf-8') as f:
        subprocess.run([sys.executable,'-u',str(base/(name+'.py'))],cwd=out,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    record[name]=round(time.perf_counter()-start,3)
    print(name,record[name])
record['post_total']=round(time.perf_counter()-t,3)
(out/'post.json').write_text(json.dumps(record,indent=2))
print(out/'Roof.glb')
