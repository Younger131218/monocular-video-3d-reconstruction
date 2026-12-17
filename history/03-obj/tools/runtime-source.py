from pathlib import Path
import sys,shutil,os
P=Path(sys.base_prefix)
S=P/'Lib/site-packages'
R=Path('PhoneOBJ/runtime');B=R/'packages'
def cp(src,dst):
 dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
def tree(src,dst):
 for f in src.rglob('*'):
    if not f.is_file() or set(f.relative_to(src).parts)&{'test','tests','__pycache__','site-packages','idlelib','ensurepip','tkinter','turtledemo','venv','lib2to3'}:continue
    if f.suffix.lower() in {'.pyc','.pyo','.bak','.whl','.pdb','.ico','.cat','.lib','.url','.lnk'} or f.name.startswith(('_ctypes_test','tcl86','tk86','_tkinter')):continue
    cp(f,dst/f.relative_to(src))
for f in ['python.exe','python311.dll','python3.dll','LICENSE.txt','vcomp140.dll','concrt140.dll',*[p.name for p in P.glob('msvcp140*.dll')],*[p.name for p in P.glob('vcruntime140*.dll')]]:cp(P/f,R/f)
tree(P/'DLLs',R/'DLLs');tree(P/'Lib',R/'Lib')
for name in ['numpy','scipy','pycolmap','cv2','numpy.libs','scipy.libs','pycolmap.libs']:
 tree(S/name,B/name)
for name in ['numpy','scipy','pycolmap','opencv_python','open3d']:
 d=next(S.glob(name+'-*.dist-info'))
 for f in d.rglob('*'):
    if f.is_file() and ('license' in str(f).lower() or f.name in ['METADATA','COPYING','NOTICE']):cp(f,B/d.name/f.relative_to(d))
tree(S/'open3d/cpu',B/'open3d/cpu');cp(S/'open3d/tbb12.dll',B/'open3d/tbb12.dll')
(B/'open3d/__init__.py').write_text('''# Open3D CPU import entry for this isolated distribution. Full MIT notice in open3d-0.19.0.dist-info.
import os
from pathlib import Path
_handle=os.add_dll_directory(str(Path(__file__).resolve().parent))
from open3d.cpu.pybind import core,camera,data,geometry,io,pipelines,utility,t
__version__='0.19.0'
''',encoding='utf-8')
(R/'python311._pth').write_text('.\nDLLs\nLib\npackages\n../app\n',encoding='ascii')
print('runtime MB',sum(p.stat().st_size for p in R.rglob('*') if p.is_file())/1e6)
