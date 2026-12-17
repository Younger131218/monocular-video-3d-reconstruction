from pathlib import Path
import time,sys,subprocess,json,os
os.chdir(Path(__file__).resolve().parent)
os.environ.update(PYTHONUTF8='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1')
start=time.perf_counter();times={}
for f in ['ground','occlusion','walls','maps','build']:
 t=time.perf_counter();subprocess.run([sys.executable,f+'.py'],check=True);times[f]=round(time.perf_counter()-t,3);print(f,times[f],flush=True)
times['total']=round(time.perf_counter()-start,3);Path('timing.json').write_text(json.dumps(times));print(times)
