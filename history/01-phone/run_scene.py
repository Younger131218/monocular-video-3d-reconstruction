"""Re-run only for roof-input.mp4. This is a scene-specific benchmark."""
from pathlib import Path
import os,sys,subprocess,time,json,argparse
ap=argparse.ArgumentParser(description='Local CPU benchmark for roof-input.mp4')
ap.add_argument('video',type=Path)
ap.add_argument('output',type=Path)
a=ap.parse_args()
if not a.video.is_file():ap.error('Input not found')
if a.output.exists():ap.error('Use a fresh destination')
t=time.perf_counter()
base=Path(__file__).resolve().parent;out=a.output.resolve();out.mkdir(parents=True)
env=dict(os.environ,OMP_NUM_THREADS='9',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PHONE_INPUT=str(a.video.resolve()))
stages=[['readvideo'],['feats'],['match'],['selectkeys'],['mapping','map2'],['prep'],['morepose'],['refine'],['filterhi'],['hifuse','hiclean','surface','.008','2']]
log={}
for cmd in stages:
    start=time.perf_counter();name=cmd[0]
    print(name,'starting',flush=True)
    with (out/(name+'.log')).open('w',encoding='utf8') as f:
        r=subprocess.run([sys.executable,'-u',str(base/(name+'.py')),*cmd[1:]],cwd=out,env=env,stdout=f,stderr=subprocess.STDOUT)
    log[name]=round(time.perf_counter()-start,3)
    status=dict(stages=log,total_s=round(time.perf_counter()-t,3),stage_ok=r.returncode==0,finished=name=='hifuse' and r.returncode==0)
    (out/'benchmark.json').write_text(json.dumps(status,indent=2))
    print(status,flush=True)
    if r.returncode:sys.exit(r.returncode)
