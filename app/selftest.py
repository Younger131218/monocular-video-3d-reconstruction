from pathlib import Path
import sys,hashlib,tempfile
def check():
 import cv2 as cv,numpy as np,scipy,pycolmap,open3d as o
 from scipy.stats import binned_statistic_2d
 from scipy.spatial import cKDTree
 root=Path(__file__).resolve().parent.parent
 print('Offline runtime',sys.version.split()[0],sys.executable)
 assert sys.flags.isolated
 for lib in [np,cv,scipy,pycolmap,o]:
    assert Path(lib.__file__).resolve().is_relative_to(root/'runtime')
    print(lib.__name__,lib.__version__)
 for f in (root/'sample').glob('*.jpg'):
    assert cv.imdecode(np.fromfile(f,dtype=np.uint8),1) is not None
 assert len(np.load(root/'app/roof_poses.npz')['R'])==822
 assert np.isfinite(np.load(root/'sample/surfaceZ.npy')).all()
 assert cv.videoio_registry.hasBackend(cv.CAP_FFMPEG)
 mesh=o.t.geometry.RaycastingScene()
 mesh.add_triangles(o.core.Tensor([[0,0,0],[1,0,0],[0,1,0]],dtype=o.core.Dtype.Float32),o.core.Tensor([[0,1,2]],dtype=o.core.Dtype.UInt32))
 hit=mesh.cast_rays(o.core.Tensor([[.1,.1,1.,0.,0.,-1.]],dtype=o.core.Dtype.Float32))
 assert abs(float(hit['t_hit'].numpy()[0])-1)<.001
 with tempfile.TemporaryDirectory(dir=root) as path:assert Path(path).is_dir()
 manifest=root/'SHA256.txt'
 if manifest.exists():
    lines=manifest.read_text(encoding='utf-8').splitlines()
    for line in lines:
        sha,name=line.split('  ',1)
        with (root/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha,'File changed: '+name
    print(len(lines),'files verified')
 print('PASS: local imports, offline assets, FFmpeg, CPU ray casting and writable folder.')
