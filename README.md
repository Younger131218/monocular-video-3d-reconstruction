# 单目视频三维重建

从单镜头视频中选取有视差的图像，估计相机运动，融合深度，再导出带纹理的 Wavefront OBJ。开发目标是缩短处理时间，并减少跨软件查看时的贴图断裂和颜色丢失。

当前交付口径为 **OBJ + MTL + PNG**。打开 `roof.obj` 时请保留同目录所有配套文件。OBJ 使用相对坐标，缺少控制点和现场量测时，坐标值不能直接解读为米。

## 从哪里开始

| 我想了解 | 入口 |
|---|---|
| **全新离线环境一键下载与三合一整合部署（含完整运行库）** | [离线部署与下载](docs/离线部署与下载.md) · [GitHub Releases](https://github.com/Younger131218/monocular-video-3d-reconstruction/releases/tag/v3.1-integrated-offline-win64) |
| 统一离线整合总控（V3 + LoopMap Bridge + TextureLab） | [integrated.py](app/integrated.py) · [bridge 说明](app/bridge/README.md) · [texture_lab 说明](texture_lab/README.md) |
| 试用可选的尺度、结构和贴图优化，比较两版模型或按实测距离导出 | [算法分析、接入与验证](docs/algorithm-optimization.md) |
| 自动处理整段手机视频、查看分段用时和重试结果 | [Windows 单命令 CUDA 原型](app/sequence/README.md) |
| 用自己的单镜头视频重建 | [使用与复现](docs/使用与复现.md) |
| 查看每次技术选择及当时的问题 | [开发记录](docs/开发记录.md) |
| 查看 OBJ 材质如何生成 | [objwriter.py](app/objwriter.py) · [validate.py](app/validate.py) |
| 核对耗时、输入条件和未完成事项 | [比测与验收](docs/比测与验收.md) · [过程日志](records/) |
| 追溯早期程序和 GLB 版本 | [历史代码](history/) |

## 两条建模路径

**通用视频**使用本次输入重新估计相机位姿。固定镜头、有平移、画面清晰且相邻视角重叠时更容易形成连续表面。通用路径保留实际融合结果，不会给新地点自动套用屋顶构件。

**屋顶专项**复用同一段素材的相机位姿，重新计算深度与多视角纹理。人工拟合的百叶、基座、设备和楼梯只适用于该场景。专项参数和实际观测的区别见开发记录。

## 仓库边界与离线运行库分发

本仓库 Git 代码分支仅保留源码、预编译 PTX 内核、打包脚本和留存日志；原始素材、客户照片、位姿文件、生成模型和凭据均未提交。

由于 `open3d` 核心动态库单文件超过 GitHub Git 仓库的 100 MB 限制，**面向全新断网 Windows 机器的三合一整合完整离线包（含 Python 3.11.9、VC++ 运行时、全部 6 个锁定依赖及一键启动脚本）通过 [GitHub Releases](https://github.com/Younger131218/monocular-video-3d-reconstruction/releases/tag/v3.1-integrated-offline-win64) 发布**，下载解压即用。详见 [离线部署与下载](docs/离线部署与下载.md)。第三方查看器的颜色效果仍待按现场目标软件复核。
