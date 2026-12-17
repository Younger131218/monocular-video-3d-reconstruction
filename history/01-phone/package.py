from pathlib import Path
import zipfile,shutil
out=Path('../../outputs/Phone-Roof')
re=Path('../rerun')
shutil.copyfile(re/'surface.ply',out/'Surface.ply')
readme="""# 屋顶手机视频复跑

只针对 roof-input.mp4。代码保留了这段竖屏视频的初始焦距、时间窗、感兴趣空间范围与近似地面假设，不要直接套到另一段视频。本包不包含原视频、模型权重或 Python 依赖。当前本机 Python 3.11 已有基础库。复跑前准备约 8 GB 空闲空间，输出目录必须不存在。

在脚本目录打开 PowerShell，按自己的本地路径改第一条命令。两步均写入同一目录。

```powershell
py -3.11 -X utf8 run_scene.py "D:\\video\\roof-input.mp4" "D:\\work\\trial01"
py -3.11 -X utf8 finish.py "D:\\work\\trial01"
```

第一步读取源视频，不改动输入。产出 surface.ply、各阶段日志及 benchmark.json。第二步从该网格继续生成 scan.ply、light.ply、Roof.glb 和 post.json。照片贴图导出预设适配当前场景的参考帧数量。若更换设备，另建独立 Python 3.11 环境，用 python -m pip install -r requirements.txt 安装匹配依赖，再用对应 Python 解释器运行两条命令。数值解算、线程调度、依赖版本可能导致复跑的三角面数、视角数和时间有小幅差异。

logs 记录的是生成交付模型时的自动复跑。时间仅计算两个阶段，不包括网络拷贝、打包与预览。运行前应保证原始视频拥有使用权限。模型、日志和客户端数据请按项目保密要求保存。
"""
with zipfile.ZipFile(out/'Reproduce.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in 'run_scene finish readvideo feats match selectkeys mapping scene prep morepose dense refine filterhi hifuse smooth ortho texture glb'.split():
        path=Path(f+'.py')
        compile(path.read_text(encoding='utf-8-sig'),str(path),'exec')
        z.write(path,path.name)
    for f in [*re.glob('*.log'),re/'benchmark.json',re/'post.json']:
        z.write(f,'logs/'+f.name)
    z.writestr('README.md',readme)
    z.writestr('requirements.txt','numpy==2.4.4\nopencv-python==4.13.0.92\npycolmap==4.2.1\nscipy==1.17.1\nopen3d==0.19.0\n')
with zipfile.ZipFile(out/'Reproduce.zip') as z:print('zip',len(z.namelist()),z.testzip())
