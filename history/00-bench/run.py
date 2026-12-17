"""Run in a new output directory. All timings include loading of Python dependencies except interpreter startup."""
from time import perf_counter
START=perf_counter()
import json,argparse,sys,os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description='快速建模小样验证，所有输入均只读')
    p.add_argument('mode',choices=['uav','video','sat'])
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--fps',type=float,default=3,help='每秒采样的时间窗数')
    p.add_argument('--diff',type=float,default=5)
    p.add_argument('--res',type=int,default=1600)
    p.add_argument('--dense-res',type=int,default=720)
    p.add_argument('--focal',type=float,help='原始焦距 px ，适合已去畸变的同镜头相片')
    p.add_argument('--threads',type=int,default=min(8,os.cpu_count() or 4))
    p.add_argument('--features',type=int,default=4096)
    p.add_argument('--overlap',type=int,default=6)
    p.add_argument('--nearby',type=int,default=0,help='UAV EXIF GPS nearest neighbors, otherwise sequential')
    p.add_argument('--exhaustive',action='store_true')
    p.add_argument('--incremental',action='store_true')
    p.add_argument('--quick',action='store_true')
    p.add_argument('--ann',action='store_true')
    p.add_argument('--cut',type=float,default=0.)
    p.add_argument('--grid',type=int,default=156,help='最长边体素数')
    p.add_argument('--votes',type=int,default=2)
    p.add_argument('--backend',choices=['stereo','da3','da3-direct'],default='stereo')
    p.add_argument('--weights',type=Path)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--ai-res',type=int,default=392)
    p.add_argument('--keep-depth',action='store_true')
    a=p.parse_args()
    if not a.source.exists():p.error('输入不存在')
    if a.out.exists():p.error('请使用不存在的输出目录，防止覆盖')
    if not 48<=a.grid<=320 or a.fps<=0 or a.batch<4 or a.votes<1:p.error('参数范围错误')
    if a.ann and (a.backend!='stereo' or a.mode=='sat'):p.error('--ann 仅用于双目影像或视频后端')
    if a.mode=='sat' and a.backend!='stereo':p.error('卫星请使用默认后端')
    if a.backend!='stereo' and (a.weights is None or not a.weights.is_dir()):p.error('请先提供 --weights 本地 DA3 权重目录')
    a.out.mkdir(parents=True); out=a.out
    log=dict(args=vars(a),python=sys.version.split()[0],seconds={},status='running')
    last=START
    def mark(name):
        nonlocal last
        now=perf_counter();log['seconds'][name]=round(now-last,4);last=now
        print(name,log['seconds'][name],flush=True)
    try:
        if a.mode=='sat':
            import satellite
            satellite.build(a,out,log,mark)
        else:
            import sfm
            folder,files,size,scale=sfm.inputs(a,out,log)
            mark('prepare')
            views=None
            if a.backend!='da3-direct':
                views,pts=sfm.solve(a,out,folder,files,size,scale,log,mark)
                mark('poses_export')
            (out/'depth').mkdir()
            if a.backend=='stereo':
                maps=sfm.depth_maps(a,out,folder,views,pts,log)
            else:
                import da3_adapter
                maps=da3_adapter.run(a,out,folder,files,views,log)
            mark('depth')
            import fuse
            fuse.make(maps,a,out,log)
            if not a.keep_depth:
                for path in maps:path.unlink()
                (out/'depth').rmdir()
            mark('fusion_export')
        log['status']='done'
    except Exception as err:
        log['status']='failed'; log['error']=str(err)
        raise
    finally:
        log['total_seconds']=round(perf_counter()-START,4)
        (out/'timing.json').write_text(json.dumps(log,indent=2,default=str,ensure_ascii=False),encoding='utf8')
        print(json.dumps({k:v for k,v in log.items() if k not in ['args','seconds']},ensure_ascii=False,default=str))


if __name__=='__main__':main()
