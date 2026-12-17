"""Optional Depth Anything 3 backend for locally staged model directories."""
import os
import numpy as np
import cv2 as cv
from sfm import read


def run(a,out,folder,files,views,log):
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from depth_anything_3.api import DepthAnything3
    if not torch.cuda.is_available():
        raise RuntimeError('此后端需要可用的 CUDA 和独立的 DA3 环境。')
    if views is None and len(files)>a.batch:
        raise ValueError('直接预测只做单窗。请减少输入帧数或改用 --backend da3 进行有位姿的分窗融合。')
    torch.cuda.reset_peak_memory_stats()
    model=DepthAnything3.from_pretrained(str(a.weights.resolve()),local_files_only=True).to('cuda').eval()
    entries=views if views is not None else [dict(name=name) for name in files]
    paths=[];n=len(entries);start=0
    while start<n:
        end=min(n,start+a.batch-(2 if start else 0))
        offset=max(0,end-a.batch)
        subset=entries[offset:end]
        imgs=[];kwargs={}
        for v in subset:
            im=read(folder/v['name'])
            if views is not None:im=cv.undistort(im,np.array(v['K']),np.array(v['D']))
            imgs.append(cv.cvtColor(im,cv.COLOR_BGR2RGB))
        if views is not None:
            kwargs=dict(extrinsics=np.array([v['T'] for v in subset],'f'),
                        intrinsics=np.array([v['K'] for v in subset],'f'),align_to_input_ext_scale=True)
        with torch.inference_mode():
            pred=model.inference(image=imgs,process_res=a.ai_res,**kwargs)
        for j in range(start-offset,len(subset)):
            z=pred.depth[j].astype('f').copy()
            good=np.isfinite(z)&(z>0)
            if pred.conf is not None:
                c=np.squeeze(pred.conf[j])
                good&=c>=np.nanpercentile(c,25)
            if pred.sky is not None:good&=np.squeeze(pred.sky[j])<.5
            z[~good]=0
            T=np.eye(4); T[:3]=pred.extrinsics[j][:3]
            path=out/'depth'/f'{offset+j:06}.npz'
            np.savez(path,z=z,K=pred.intrinsics[j],T=T,rgb=pred.processed_images[j])
            paths.append(path)
        del pred
        if end==n:break
        # Predict successive overlapping windows. Keep only new views.
        # Build the next window by reusing two earlier poses as context.
        start=end
    torch.cuda.synchronize()
    log.update(depth_views=len(paths),gpu_peak_allocated_mb=round(torch.cuda.max_memory_allocated()/2**20))
    return paths
