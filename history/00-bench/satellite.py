"""Small, bias-corrected RPC00B stereo AOIs or aligned DSM input. No arbitrary image-to-height conversion."""
import json,csv
from pathlib import Path
import numpy as np
import cv2 as cv


def rpc_project(params,lon,lat,height):
    # GeoTIFF 50844 follows RPC00B order. Pixel centers use 0-based sample, line.
    if len(params)!=92:raise ValueError('需要 GeoTIFF RPC00B 92 个参数')
    _,_,r0,c0,y0,x0,z0,rs,cs,ys,xs,zs=params[:12]
    L=(lon-x0)/xs;P=(lat-y0)/ys;H=(height-z0)/zs
    l2=L*L;p2=P*P;h2=H*H
    mon=(1,L,P,H,L*P,L*H,P*H,l2,p2,h2,L*P*H,L*l2,L*p2,L*h2,l2*P,P*p2,P*h2,l2*H,p2*H,H*h2)
    def poly(i):return sum(k*v for k,v in zip(params[i:i+20],mon) if k!=0)
    return c0+cs*poly(52)/poly(72),r0+rs*poly(12)/poly(32)


def load(path,params):
    from PIL import Image
    with Image.open(path) as im:
        if params is None:params=list(map(float,im.tag_v2[50844]))
        if im.width*im.height>64000000:raise ValueError('请先裁切小区并同步更新 RPC 偏移，或先用 CARS 得到 DSM。')
        im=np.asarray(im)
    if im.ndim==3:im=im[:,:,:3].mean(axis=2)
    l,h=np.percentile(im,[1,99])
    return np.clip((im.astype('f')-l)/(max(h-l,.01)),0,1).astype('f'),params


def sweep(s,root):
    from pyproj import Geod
    g=s['grid'];w,h=g['width'],g['height']
    if max(w,h)>2048 or min(w,h)<20:raise ValueError('小区每边 20~2048 像素，请分块')
    cols,rows=np.meshgrid(np.arange(w),np.arange(h))
    x=g['lon0']+cols*g['dlon'];y=g['lat0']+rows*g['dlat']
    if g['dlon']<=0 or g['dlat']>=0:raise ValueError('要求北向上的经纬度网格')
    geod=Geod(ellps='WGS84')
    midx=x[h//2,w//2];midy=y[h//2,w//2]
    sx=geod.inv(midx,midy,midx+g['dlon'],midy)[2]
    sy=geod.inv(midx,midy,midx,midy+g['dlat'])[2]
    pair=[load(root/s[key],s.get('rpc_'+key)) for key in ('left','right')]
    def ortho(t,height):
        im,params=pair[t]
        u,v=rpc_project(params,x,y,height)
        dx,dy=s.get(('shift_left','shift_right')[t],[0,0])
        u=u+dx;v=v+dy
        valid=(u>1)&(v>1)&(u<im.shape[1]-2)&(v<im.shape[0]-2)
        return cv.remap(im,u.astype('f'),v.astype('f'),cv.INTER_LINEAR),valid
    def box(m):return cv.blur(m,(7,7))
    heights=np.arange(s['z_min'],s['z_max']+1e-6,s['z_step'])
    if not 3<=len(heights)<=512:raise ValueError('请调整高程搜索范围与间隔')
    best=np.full((h,w),-2.,'f');z=np.full((h,w),np.nan,'f')
    for elev in heights:
        a,va=ortho(0,elev);b,vb=ortho(1,elev)
        m,n=box(a),box(b)
        cov=box(a*b)-m*n
        den=np.sqrt(np.maximum(0,(box(a*a)-m*m)*(box(b*b)-n*n)))
        val=cov/(den+1.e-7)
        ok=(box((va&vb).astype('f'))>.995)&(den>.0001)&(val>best)
        z[ok]=elev;best[ok]=val[ok]
    z[best<s.get('min_ncc',.54)]=np.nan
    return z,sx,sy,best


def extract(z,sx,sy,cfg,root,out,best=None):
    # Single flat ground reference or a registered, pixel-aligned terrain raster.
    if 'terrain' in cfg:
        dtm=np.load(root/cfg['terrain'])
        if dtm.shape!=z.shape:raise ValueError('DTM 和 DSM 需要同网格同单位')
    else:dtm=float(cfg['base'])
    agl=(z-dtm).astype('f')
    mask=(agl>=cfg.get('min_height_m',4)).astype('uint8')
    if best is not None and 'boxes' not in cfg and cfg.get('roof_ncc',.82)>0:
        # Run area fitting on well-correlated roof interiors. Drop weak matches at occlusions.
        mask[best<cfg.get('roof_ncc',.82)]=0
        mask=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((3,3),np.uint8))
        mask=cv.dilate(mask,np.ones((3,3),np.uint8))
    mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    mask=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((3,3),np.uint8))
    h,w=z.shape
    boxes=[]
    if 'boxes' in cfg:
        with (root/cfg['boxes']).open(encoding='utf-8-sig') as f:
            for entry in csv.DictReader(f):
                x,y,r,b=[int(entry[k]) for k in ['x0','y0','x1_exclusive','y1_exclusive']]
                if not (0<=x<r<=w and 0<=y<b<=h):raise ValueError('目标框越界')
                boxes.append((entry['id'],np.int32([[x,y],[r-1,y],[r-1,b-1],[x,b-1]])))
    else:
        contours,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours,key=lambda q:cv.boundingRect(q)[1]):
            area=cv.contourArea(c)
            if area*sx*sy<cfg.get('min_area_m2',80):continue
            rect=cv.minAreaRect(c);dx,dy=rect[1]
            if area/max(.01,dx*dy)<cfg.get('min_fill',.52):continue
            boxes.append((str(len(boxes)+1),np.rint(cv.boxPoints(rect)).astype('i')))
    rows=[];lines=['# local metres. X east Y north Z up. origin = top-left pixel center at Z=0']
    keep=np.zeros_like(mask)
    for id_,b in boxes:
        region=np.zeros_like(mask);cv.fillConvexPoly(region,b,1)
        inside=cv.erode(region,np.ones((5,5),np.uint8)).astype(bool)
        ok=inside&np.isfinite(agl)&(agl>=cfg.get('min_height_m',4))
        cover=ok.sum()/max(1,inside.sum())
        if cover<cfg.get('min_support',.45) or ok.sum()<9:continue
        top=float(np.median(z[ok]));height=float(np.median(agl[ok]));base=top-height
        spread=float(np.percentile(agl[ok],75)-np.percentile(agl[ok],25))
        verts=b*np.array([sx,-sy])
        if cv.contourArea(verts.astype('f'),oriented=True)<0:verts=verts[::-1]
        offset=8*len(rows)+1
        lines.append('o building_'+str(len(rows)+1))
        for level in [base,top]:
            lines.extend(f'v {x:.4f} {y:.4f} {level:.4f}' for x,y in verts)
        for face in [(3,2,1,0),(4,5,6,7)]+[(j,(j+1)%4,(j+1)%4+4,j+4) for j in range(4)]:
            lines.append('f '+' '.join(str(i+offset) for i in face))
        cv.fillConvexPoly(keep,b,255)
        rows.append([id_,*np.round(b.mean(axis=0),2),round(height,3),round(base,3),round(top,3),round(cover,4),round(spread,3)])
    (out/'buildings.obj').write_text('\n'.join(lines)+'\n')
    with (out/'buildings.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['id','center_col','center_row','height_m','ground_z_m','roof_z_m','roof_support','IQR_m'])
        writer.writerows(rows)
    cv.imencode('.png',keep)[1].tofile(str(out/'footprints.png'))
    return len(rows),len(boxes)


def build(a,out,log,mark):
    cv.setNumThreads(4)
    s=json.loads(a.source.read_text(encoding='utf-8-sig'));root=a.source.parent
    best=None
    if 'dsm' in s:
        import tifffile
        path=root/s['dsm']
        z=(np.load(path) if path.suffix.lower()=='.npy' else tifffile.imread(path)).astype('f')
        if z.ndim!=2:raise ValueError('需要单波段 DSM')
        if 'nodata' in s:z[z==s['nodata']]=np.nan
        sx,sy=s['gsd_m']
        mark('read_dsm')
    else:
        z,sx,sy,best=sweep(s,root)
        np.save(out/'ncc.npy',best)
        mark('rpc_sweep')
    if not np.isfinite(z).any():raise ValueError('没有有效高程。请检查 RPC、范围、坐标和图像重叠。')
    np.save(out/'dsm.npy',z)
    n,det=extract(z,sx,sy,s,root,out,best)
    log.update(buildings=n,candidates=det,grid_m=[sx,sy],valid_fraction=float(np.isfinite(z).mean()),
        grid_definition=s.get('grid','local grid'),units='m')
    mark('buildings_export')
    if not n:raise ValueError('未提取出足够可靠的楼体，请检查地面高程、足迹和阈值。')
