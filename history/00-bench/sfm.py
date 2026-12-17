"""Single fixed-lens input, with optional externally calibrated focal length."""
from pathlib import Path
import json,math,re,time
import numpy as np
import cv2 as cv
from PIL import Image
from stereo import MODEL,stereo,confidence


def read(p):
    a=cv.imdecode(np.fromfile(str(p),dtype='uint8'),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
    if a is None:raise ValueError(f'无法解码 {p}')
    return a


def resize(a,cap):
    h,w=a.shape[:2];s=min(1,cap/max(h,w))
    if s==1:return a
    return cv.resize(a,(round(w*s),round(h*s)),interpolation=cv.INTER_AREA)


def inputs(a,out,log):
    folder=out/'images';folder.mkdir()
    files={};dims=None
    def save(img,name):
        nonlocal dims
        if dims is None:dims=img.shape
        if img.shape!=dims:raise ValueError('只支持同一镜头、同分辨率的影像，请分组处理。')
        key=f'{len(files):06}.jpg'
        files[key]=name
        cv.imencode('.jpg',resize(img,a.res),[cv.IMWRITE_JPEG_QUALITY,94])[1].tofile(str(folder/key))
    if a.mode=='video':
        cap=cv.VideoCapture(str(a.source))
        if not cap.isOpened():raise ValueError('视频无法打开')
        fps=cap.get(cv.CAP_PROP_FPS) or 25
        step=max(1,round(fps/a.fps))
        n=0; buf=[];prev=None
        def pick():
            nonlocal prev
            _,img,small,index=max(buf,key=lambda x:x[0]);buf.clear()
            if prev is None or np.mean(cv.absdiff(small,prev))>=a.diff:
                save(img,f'frame_{index}');prev=small
        while cap.grab():
            if n%max(1,step//3)==0:
                ok,img=cap.retrieve()
                if not ok:raise ValueError(f'解码失败，第 {n} 帧')
                small=cv.cvtColor(resize(img,384),cv.COLOR_BGR2GRAY)
                buf.append((cv.Laplacian(small,cv.CV_32F).var(),img,small,n))
            n+=1
            if n%step==0 and buf:pick()
        if buf:pick()
        cap.release();log.update(frames_read=n,fps_input=fps)
    else:
        paths=[p for p in a.source.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.tif','.tiff','.bmp'}]
        for p in sorted(paths,key=lambda p:re.sub(r'\d+',lambda m:m.group().zfill(14),p.name.lower())):save(read(p),p.name)
    if len(files)<4:raise ValueError('需要至少四张有重叠、有视差的同镜头影像，视频可增加 --fps 或降低 --diff。')
    log['selected']=len(files)
    (out/'index.json').write_text(json.dumps(files,ensure_ascii=False,indent=1),encoding='utf8')
    h,w=read(folder/next(iter(files))).shape[:2]
    return folder,files,(w,h),w/dims[1]


def solve(a,out,folder,files,size,scale,log,mark):
    import pycolmap as pc
    pc.logging.minloglevel=2
    db=out/'colmap.db'
    reader=pc.ImageReaderOptions()
    w,h=size
    if a.focal:
        reader.camera_model='PINHOLE'
        reader.camera_params=','.join(map(str,[a.focal*scale,a.focal*scale,w/2,h/2]))
    else:
        reader.camera_model='SIMPLE_RADIAL'
        if a.mode=='uav':
            try:
                with Image.open(a.source/next(iter(files.values()))) as im:
                    mm=float(im.getexif().get_ifd(34665).get(41989,0))
                if mm>0:
                    reader.camera_params=f'{math.hypot(w,h)*mm/math.hypot(36,24)}, {w/2}, {h/2}, 0'
                    log['exif_f35_mm']=mm
            except Exception:pass
    ext=pc.FeatureExtractionOptions();ext.num_threads=a.threads
    ext.sift.max_num_features=a.features
    ext.sift.first_octave=0 if a.quick else -1
    dev=pc.Device.cpu
    pc.extract_features(db,folder,camera_mode=pc.CameraMode.SINGLE,reader_options=reader,extraction_options=ext,device=dev)
    mark('feature')
    mt=pc.FeatureMatchingOptions();mt.num_threads=a.threads
    n=len(files)
    from pairing import gps_pairs
    path=gps_pairs(a,files,out) if a.mode=='uav' and a.nearby>0 and not a.exhaustive else None
    if path:
        o=pc.ImportedPairingOptions();o.match_list_path=path
        pc.match_image_pairs(db,matching_options=mt,pairing_options=o,device=dev)
        log['pairs']='GPS + adjacent'
    elif (a.mode=='uav' and n<=36 and not a.nearby) or a.exhaustive:
        pc.match_exhaustive(db,matching_options=mt,device=dev)
        log['pairs']='all'
    else:
        pair=pc.SequentialPairingOptions()
        pair.overlap=a.overlap;pair.quadratic_overlap=True
        pc.match_sequential(db,matching_options=mt,pairing_options=pair,device=dev)
        log['pairs']='sequential + quadratic'
    mark('match')
    models=[]
    if not a.incremental:
        opt=pc.GlobalPipelineOptions(); opt.num_threads=a.threads;opt.random_seed=24
        opt.mapper.global_positioning.use_gpu=False
        opt.mapper.bundle_adjustment.ceres.use_gpu=False
        opt.mapper.bundle_adjustment.refine_focal_length=not bool(a.focal)
        dest=out/'global';dest.mkdir()
        try:models+=[('global',r) for r in pc.global_mapping(db,folder,dest,opt).values()]
        except RuntimeError as err:log['global_warning']=str(err)
        mark('global_sfm')
    if max([r.num_reg_images() for _,r in models]+[0])<.9*n:
        opt=pc.IncrementalPipelineOptions(); opt.num_threads=a.threads;opt.random_seed=24
        opt.mapper.init_min_tri_angle=5;opt.mapper.init_min_num_inliers=45
        opt.ba_refine_focal_length=not bool(a.focal);opt.min_model_size=3
        dest=out/'incremental';dest.mkdir()
        models+=[('incremental',r) for r in pc.incremental_mapping(db,folder,dest,opt).values()]
        mark('incremental_sfm')
    if not models:raise ValueError('未形成连通模型。检查焦距、重叠度，尝试加密选帧或 --exhaustive。')
    method,rec=max(models,key=lambda z:(z[1].num_reg_images(),z[1].num_points3D()))
    if rec.num_points3D()<20:raise ValueError('三维连接点太少')
    rec.export_PLY(out/'sparse.ply')
    views=[]
    for i in rec.reg_image_ids():
        v=rec.image(i);cam=v.camera
        K=cam.calibration_matrix();K[:2,2]-=.5
        dist=np.zeros(5)
        if cam.model_name=='SIMPLE_RADIAL':dist[0]=cam.params[-1]
        T=np.eye(4);T[:3]=v.cam_from_world().matrix()
        ids={v.points2D[int(idx)].point3D_id for idx in v.get_observation_point2D_idxs()}
        views.append(dict(name=v.name,original=files[v.name],K=K.tolist(),D=dist.tolist(),T=T.tolist(),ids=ids))
    views.sort(key=lambda v:v['name'])
    log.update(mapper=method,registered=len(views),sparse_points=rec.num_points3D(),
            reprojection_px=rec.compute_mean_reprojection_error())
    (out/'poses.json').write_text(json.dumps([{k:v for k,v in x.items() if k!='ids'} for x in views],indent=1,ensure_ascii=False),encoding='utf8')
    pts={k:p.xyz.copy() for k,p in rec.points3D.items()}
    return views,pts


def depth_maps(a,out,folder,views,pts,log):
    net=cv.ml.ANN_MLP_load(str(MODEL)) if a.ann else None
    kept=[];skips=[];raw=0;nvalid=0
    def load(v):
        im=read(folder/v['name']);new=resize(im,a.dense_res)
        k=np.array(v['K']);k[:2,:]*=new.shape[1]/im.shape[1]
        return new,k,np.array(v['D']),np.array(v['T'])
    for i,v in enumerate(views):
        A,K,D,T=load(v);h,w=A.shape[:2]
        if min(h,w)<120:raise ValueError('图像太小')
        R=T[:3,:3]; t=T[:3,3]
        pairs=[]
        for j in range(max(0,i-15),min(i+16,len(views))):
            if i==j:continue
            u=views[j];common=u['ids']&v['ids']
            if len(common)<20:continue
            xyz=np.array([pts[idx] for idx in sorted(common)[::max(1,len(common)//200)]])
            rel=np.array(u['T'])@np.linalg.inv(T)
            z=(xyz@R[2]+t[2]);b=np.linalg.norm(rel[:3,3])
            ratio=b/max(np.median(z),1.e-6)
            if ratio<.012 or ratio>.65:continue
            value=len(common)*min(1,ratio/.105,.24/ratio)
            pairs.append((value,j,rel,xyz))
        done=False
        for _,j,rel,xyz in sorted(pairs,reverse=True,key=lambda z:z[0])[:4]:
            B,Kb,Db,_=load(views[j])
            ra,rb,P,Q,_,_,_=cv.stereoRectify(K,D,Kb,Db,(w,h),rel[:3,:3],rel[:3,3],flags=cv.CALIB_ZERO_DISPARITY,alpha=-1)
            axis=int(abs(Q[1,3])>abs(Q[0,3]));mul=-Q[axis,3]
            Z=(xyz@R.T+t)@ra[2]
            if np.median(Z)<=0 or abs(mul)<1.e-6:continue
            q=mul/Z[Z>0]
            d1,d2=np.percentile(q,[2,98]);pad=max(12,(d2-d1)*.36)
            low=math.floor(d1-pad);span=max(32,int(math.ceil((d2+pad-low)/16))*16)
            if span+abs(low)>.94*(h if axis else w):continue
            def warp(img,k,dist,r,p):
                maps=cv.initUndistortRectifyMap(k,dist,r,p[:3,:3],(w,h),cv.CV_16SC2)
                return cv.remap(img,*maps,cv.INTER_LINEAR)
            color=warp(A,K,D,ra,P)
            grey=lambda x:cv.cvtColor(x,cv.COLOR_BGR2GRAY)
            l,r=grey(color),grey(warp(B,Kb,Db,rb,Q))
            if axis:l,r=l.T.copy(),r.T.copy()
            d,ok=stereo(l,r,low,span)
            ok&=(l>1)&(mul*d>0)&(d>=d1-pad*.9)&(d<=d2+pad*.9)
            raw_here=int(ok.sum())
            if net is not None:ok&=confidence(net,l,r,d,ok,low,span)>a.cut
            if axis:d,ok=d.T,ok.T
            if np.mean(ok)<.04:continue
            depth=np.zeros_like(d);depth[ok]=mul/d[ok]
            tw=np.eye(4);tw[:3]=ra@T[:3]
            path=out/'depth'/f'{i:06}.npz'
            np.savez(path,z=depth,K=P[:3,:3],T=tw,rgb=cv.cvtColor(color,cv.COLOR_BGR2RGB))
            kept.append(path); raw+=raw_here;nvalid+=int(ok.sum());done=True;break
        if not done:skips.append(v['name'])
    log.update(depth_views=len(kept),skipped_depth=skips,stereo_valid=raw,after_filter=nvalid)
    if len(kept)<2:raise ValueError('缺少足够的可用双目基线。可换视角、补帧或使用 DA3 路径。')
    return kept
