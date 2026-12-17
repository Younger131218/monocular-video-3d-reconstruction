from match import *
import pycolmap as pc,os
start=time.perf_counter()
pc.logging.minloglevel=1
pc.logging.logtostderr=True
sel=json.loads(Path('selected.json').read_text())
folder=Path('pool')
dest=Path(sys.argv[1]);dest.mkdir(exist_ok=False)
dbpath=dest/'scene.db'
imopts=pc.ImageReaderOptions()
imopts.camera_model='SIMPLE_RADIAL'
imopts.camera_params='690,360,640,0'
pc.Database.open(dbpath).close()
pc.import_images(dbpath,folder,pc.CameraMode.SINGLE,[fs[i].name for i in sel],imopts)
db=pc.Database.open(dbpath)
cam=db.read_all_cameras()[0];cam.has_prior_focal_length=True;db.update_camera(cam)
print(cam,db.num_images(), flush=True)
images={i:db.read_image_with_name(fs[i].name).image_id for i in sel}
kp={}
with pc.DatabaseTransaction(db):
    for i in sel:
        kp[i]=np.load(Path('feat')/(fs[i].stem+'.npz'))['k'][:,:2].copy()
        db.write_keypoints(images[i],kp[i])
def verify(ij):
    i,j=ij
    with np.load(pairpath(i,j)) as f:
        n,r,d,s=f['meta']
        far=j-i>26
        if n< (42 if far else 28) or n<r*(.245 if far else .17) or s<.24:return None
        p=f['p']
    opt=pc.TwoViewGeometryOptions()
    opt.min_num_inliers=25;opt.ransac.max_error=2.1;opt.ransac.min_num_trials=32;opt.ransac.max_num_trials=600
    opt.compute_relative_pose=True;opt.ransac.random_seed=42
    g=pc.estimate_calibrated_two_view_geometry(cam,kp[i],cam,kp[j],p,opt)
    if len(g.inlier_matches)<(36 if far else 23) or g.cam2_from_cam1 is None:return None
    return i,j,p,g
pairs=sorted(set(tuple(z)for k in ['local','loop'] for z in json.loads(Path(k+'.json').read_text())))
records=[]
with ThreadPoolExecutor(8) as pool:
    with pc.DatabaseTransaction(db):
        for v in pool.map(verify,pairs):
            if v is None:continue
            i,j,p,g=v
            db.write_matches(images[i],images[j],p)
            db.write_two_view_geometry(images[i],images[j],g)
            records.append([i,j,len(p),len(g.inlier_matches),int(g.config),g.tri_angle])
np.savetxt(dest/'pairs.csv',np.array(records),delimiter=',')
db.close()
print('Verified',len(records),time.perf_counter()-start,flush=True)
opt=pc.GlobalPipelineOptions()
opt.num_threads=10;opt.mapper.num_threads=10;opt.random_seed=42
opt.mapper.global_positioning.use_gpu=False
opt.mapper.bundle_adjustment.ceres.use_gpu=False
opt.mapper.ba_num_iterations=2
opt.mapper.bundle_adjustment.ceres.solver_options.num_threads=10
opt.mapper.bundle_adjustment.ceres.solver_options.max_num_iterations=60
opt.mapper.bundle_adjustment.refine_focal_length=True
opt.mapper.bundle_adjustment.refine_extra_params=True
opt.mapper.track_required_tracks_per_view=300
opt.mapper.min_tri_angle_deg=1.15
opt.mapper.skip_retriangulation=False
opt.decompose_relative_pose=False
opt.multiple_models=True
opt.min_model_size=6
models=pc.global_mapping(dbpath,folder,dest,opt)
for name,r in models.items():
 print(name,r.summary(),r.camera(1),flush=True)
 r.export_PLY(dest/f'res{name}.ply')
print('seconds',time.perf_counter()-start,flush=True)
