"""Portable CPU implementation. All outputs below an unused job directory."""
from pathlib import Path
import argparse,os,sys,time,json,subprocess,hashlib,shutil,datetime,traceback
APP=Path(__file__).resolve().parent
BASE=APP.parent
ROOF=os.environ.get("ROOF_VIDEO_SHA256","").lower()
def digest(f):
 with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('mode',choices=['sample','roof','video','check'])
 p.add_argument('input',nargs='?',type=Path)
 p.add_argument('--out',type=Path)
 p.add_argument('--keep-work',action='store_true')
 p.add_argument('--fps',type=float,default=2.5)
 p.add_argument('--grid',type=int,default=310)
 p.add_argument('--max-frames',type=int,default=360)
 a=p.parse_args()
 if a.mode=='check':
    import selftest
    selftest.check();return
 if a.mode in ['video','roof'] and (not a.input or not a.input.is_file()):p.error('Video not found. Drag a local MP4 onto the launcher or pass its path.')
 if a.mode=='sample' and a.input:p.error('sample uses the bundled roof assets only')
 if not 0<a.fps<=20 or not 64<=a.grid<=650 or not 8<=a.max_frames<=1500:p.error('Invalid options: 0 < fps <= 20, grid 64..650, max-frames 8..1500')
 src=a.input.resolve() if a.input else None
 t=time.perf_counter()
 if a.mode=='roof' and digest(src)!=ROOF:
    p.error('Set ROOF_VIDEO_SHA256 for the registered source only. For any other footage use video mode.')
 if a.mode=='roof' and not (APP/'roof_poses.npz').is_file():
    p.error('Local roof_poses.npz is not present. Use video mode for an independent reconstruction.')
 if a.mode=='sample' and not (BASE/'sample/surfaceZ.npy').is_file():
    p.error('No local sample assets. See docs/使用与复现.md for the synthetic video example.')
 job=(a.out if a.out else BASE/'runs'/(a.mode+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
 if job.exists():p.error('Output exists. Choose a new directory.')
 job.mkdir(parents=True)
 temp=job/'cache';temp.mkdir()
 logs=job/'logs';logs.mkdir()
 model=job/'model'
 os.environ.update(OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',PIP_NO_INDEX='1')
 status={'mode':a.mode,'input':src.name if src else 'bundled roof textures + surface heights','seconds':{},'ok':False}
 def run(stage,*args):
    start=time.perf_counter();print('>>',stage,flush=True)
    with open(logs/(stage+'.txt'),'w',encoding='utf-8') as log:
        # In the embedded runtime python311._pth includes app/. In a normal checkout
        # use the Python script's directory in sys.path to resolve sibling modules.
        isolation=['-I'] if (Path(sys.executable).parent/'python311._pth').is_file() else []
        proc=subprocess.Popen([sys.executable,*isolation,'-B','-u','-X','utf8',str(APP/(stage+'.py')),*map(str,args)],cwd=temp,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
        for line in proc.stdout:
            log.write(line);log.flush();print('   '+line.rstrip(),flush=True)
        code=proc.wait()
    status['seconds'][stage]=round(time.perf_counter()-start,3)
    if code:raise RuntimeError('Failed: '+stage+' (see '+str(logs)+')')
 try:
    if a.mode=='sample':
        for f in (BASE/'sample').iterdir():
            if f.suffix in ('.npy','.jpg'):shutil.copyfile(f,temp/f.name)
    if a.mode=='roof':
        run('extract',src)
        for s in ['refine','filterhi','hifuse','ground','occlusion','walls','maps']:run(s)
    if a.mode=='video':run('general',src,a.fps,a.grid,a.max_frames)
    else:run('build')
    run('validate')
    (temp/'result').rename(model)
    status['ok']=True
    if not a.keep_work:shutil.rmtree(temp)
    print('OBJ:',model/'roof.obj',flush=True)
 finally:
    status['elapsed_s']=round(time.perf_counter()-t,3)
    (logs/'timing.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Elapsed',status['elapsed_s'],'s',flush=True)
if __name__=='__main__':main()
