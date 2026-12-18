# Gemini 接入说明

目标分支是 `feat/plan1-recon-bridge`，接口基线为 `f6288b0`。本次提交只新增 `texture_lab/`。建议先将该目录引入独立的集成分支，保留原版作为对照。已有修改时不要重置、覆盖或强推。

## 可直接交给 Gemini 的任务

请在现有 bridge 基础模型通过 OBJ 校验后接入可选后处理。先核对当前分支的缓存和产物结构，再按以下约定实现、实测并报告差异。保留 LoopMap 调用、抽帧、相机和深度、全局融合、CUDA、原始导出、启动器现有行为与默认参数。所有新选项默认关闭。不引入离线运行包、另一套推理服务或样例数据。

1. 在仓库根目录用当前 Python 解释器以独立子进程执行 `texture_lab/review.py JOB REVIEW`。按需加 `--native` 比较高清重排。禁止在 GUI 主线程直接调用涉及工作目录切换的代码。使用参数列表传递路径，支持中文和空格。新输出目录放在原任务之外，且不得已存在。
2. 基础目录是 `JOB/baked/00_0/Model`。仅在子进程成功、`REVIEW/decision.json` 的 `status` 为 `review_candidate` 且 `choice` 为 `seams` 或 `native` 时，将 `REVIEW/<choice>/Model` 列为可预览候选。保留原有 OBJ 路径。目标目录中的 OBJ、MTL 和全部 PNG 必须成套使用。用户未采用候选前继续交付原版。
3. 几何补面使用独立开关。至少 33 个有效视角、有匹配的半分辨率深度、可用的 Shapely 2.1+ 和 GEOS 3.10+ 时，运行 `texture_lab/repair.py JOB PATCH --model BASE`，再运行 `texture_lab/check_geometry.py JOB PATCH AUDIT --model BASE`。两步的 BASE 必须是同一份未补面模型。呈现 `AUDIT/metrics.json` 和预览，并保留补面前版本。缺依赖时只禁用相关功能，不要在离线设备上自动安装。
4. `focus.py` 是手工选区实验，若需要请在补面前单独运行。不要预设天津样本的帧号、坐标、缺口 ID 或自动启用 `--estimate-id`。`retouch.py` 是早期换图实验，不放在默认流程。
5. 为取消、超时、缺文件、退出码异常、未完成状态、指标退步及复测失败提供原模型回退，记录原因与独立日志。后处理失败不得把已完成的基础重建标记为失败。不得改写原缓存、模型和原报告。
6. 运行 `py -3.11 -B -m unittest discover -s texture_lab -v`、现有 bridge 测试及接入回归测试。验证关闭开关、启用候选、回退、短序列、缺依赖和中文路径。用可用真实缓存对照视角命中率、共边色差、RGB 平均误差和中位误差、补面冲突、图集数及耗时，确认原文件哈希未变。没有素材时明确标记未实测的项目。提交说明中列出变更文件、命令、结果和回滚方法。

## 输入边界

需要已完成的任务目录，包含 `images/`、`sweep/dense/00_0/{poses.json,mesh.npz,export.json}` 和 `baked/00_0/Model/`。补面和局部贴图还需要 `depth.npy`。相机、图集、模型和缓存必须来自同一任务。单独的 LoopMap NPZ 先走原 bridge 生成基础模型。具体算法、依赖、指标和限制见 [README](README.md)。
