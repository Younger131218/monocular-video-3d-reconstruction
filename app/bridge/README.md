# 方案 1 桥接模块（神经全局重建服务 → V3 CUDA 网格与多图集 OBJ 交付）

本目录位于独立路径 `app/bridge/`，**不修改 `app/sequence/` 下的任何文件**，直接复用 V3 预编译 CUDA 内核（`plane.ptx`、`reproject.ptx`）、局部补孔（`patches.py`）、Wavefront 导出器（`objwriter.py`）和校验器（`validate.py`）。

核心作用：将本地或局域网离线部署的神经三维重建服务产出的**全局统一位姿与稠密深度（`.npz`）**接入本地 V3 CUDA 网格化与多视角高清贴图管线，把长视频重建为**单个统一坐标系的 OBJ + MTL + PNG 模型**，解决纯传统 SfM 长序列易分段碎裂及弱纹理破洞问题。

---

## 运行方式

### 0. 离线现场一键启动器（推荐：双击引导 / 拖拽视频）

直接双击或将视频文件拖拽到 [`app/bridge/离线建模启动器.cmd`](离线建模启动器.cmd) 上即可使用：

1. **填写并验证 LoopMap 地址**：默认 `http://127.0.0.1:7860`（上次通过的地址会自动保存在 `runs/bridge_config.json`），自动执行本机 GPU/PTX 检查与断网防火墙下的 LoopMap 联通测试。
2. **输入或拖入视频路径**：支持直接把 `.mp4` 拖进窗口，或直接把视频拖到 `.cmd` 图标上启动。
3. **自动动态调参并出模**：[`autotune.py`](autotune.py) 会根据视频时长、帧率、方向（横/竖屏）和本机显存自动决定抽帧率 `fps`、4K 图集数 `max_atlases`、体素分辨率 `grid` 以及单卡同跑 `--low-vram` 保护，完成后自动通过 `validate.py` 校验并打印最终 `roof.obj` 路径。

也可用于无交互命令行自动跑批：

```powershell
.\app\bridge\离线建模启动器.cmd "D:\input\scene.mp4" --non-interactive --endpoint "http://127.0.0.1:7860"
```

### 1. 命令行直接调用 `run_bridge.py`

当重建服务与本代码包一起离线部署在同一台设备（默认 `http://127.0.0.1:7860`）时：

```powershell
py -3.11 -B -u .\app\bridge\run_bridge.py "D:\input\scene.mp4" "D:\jobs\scene_bridge"
```

若服务部署在局域网主机，可通过 `--endpoint` 或环境变量 `RECON_ENDPOINT` 指定地址：

```powershell
py -3.11 -B -u .\app\bridge\run_bridge.py "D:\input\scene.mp4" "D:\jobs\scene_bridge" --endpoint "http://<内网IP>:7860"
```

### 2. 离线复用已有 `.npz` 缓存重跑网格与贴图（不重复调用服务）

```powershell
py -3.11 -B -u .\app\bridge\run_bridge.py "D:\input\scene.mp4" "D:\jobs\scene_retune" --from-npz "D:\cache\service_result.npz" --geometry neural --max-atlases 6
```

### 常用参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--endpoint` | `http://127.0.0.1:7860` | 离线/内网 Gradio 重建服务地址（可由 `RECON_ENDPOINT` 覆盖） |
| `--service-mode` | `recon` | 服务模式：`recon`（迭代循环重建）或 `slam`（SLAM 关键帧） |
| `--fps` | `0.8` | `recon` 模式抽帧率 |
| `--geometry` | `neural` | 几何融合路线：`neural`（方案 1B，多视角校验神经深度）、`plane`（方案 1A，全局位姿接管 + V3 CUDA 平面扫描）、`hybrid`（MVS + 逐帧尺度对齐神经补洞） |
| `--grid` | `240` | TSDF 体素细分系数（体素大小受 `max(median/grid, scene_span/1400)` 约束） |
| `--max-faces` | `400000` | 贴图前网格简化面数上限 |
| `--max-atlases` | `6` | 最大 4K 原片图集数量（每张 28 帧，6 张最多覆盖 168 张原画帧，自动适配竖屏 7×4 / 横屏 4×7 排版） |
| `--accelerate` | `auto` | 服务端单卡加速预设（`auto` / `balanced` / `sparse` / `low_vram` / `off`） |
| `--low-vram-offload` | `False` | 开启服务端低显存主机卸载 |
| `--low-vram` | `False` | 单卡与 LoopMap 同机离线共跑快捷预设（自动打开 `accelerate=low_vram` 与主机卸载） |

---

## 拔网线离线自检与同机部署核对清单

本桥接模块已移除对 `gradio_client`、`httpx` 和 `huggingface_hub` 的依赖，**完全使用 Python 3.11 标准库**通过纯回环 HTTP/SSE 与本地 LoopMap 通信，且强制忽略系统代理（`ProxyHandler({})`），依赖范围与根仓库 `requirements.txt` 完全一致。

### 1. 拔网线前对本机代码包做断网冒烟自检

```powershell
# 严格仅允许 127.0.0.1（外网 DNS 与公网 IP 全部拦截），验证本地依赖、FFmpeg、CUDA 显存与 3 个预编译 PTX
py -3.11 -B .\app\bridge\offline_check.py --strict-loopback

# 本地 LoopMap 启动后，连同 127.0.0.1:7860 接口一起做断网自检
py -3.11 -B .\app\bridge\offline_check.py --strict-loopback --endpoint http://127.0.0.1:7860
```

### 2. LoopMap 侧拔网线必须核对的 3 件事

1. **权重全量落盘 + 离线环境变量**：启动 LoopMap 前设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`GRADIO_ANALYTICS_ENABLED=False`（当前测试节点默认 `analytics_enabled=True`，拔网线后建议关闭以免启动阻塞），并**拔掉网线后冷重启 LoopMap 验证一次**，确保不触发外部权重下载。
2. **单卡显存共跑保护**：桥接端本地 CUDA（`plane.ptx` / `reproject.ptx`）峰值显存不到 0.8 GB，远小于 PyTorch；若目标机为 8 GB 级别单卡与 LoopMap 同跑，建议桥接命令加 `--low-vram`，避免 LoopMap 占满显存导致本地 CUDA OOM。
3. **验证端到端闭环**：拔网线后执行 `py -3.11 -B -u .\app\bridge\run_bridge.py "<本地视频.mp4>" "<新目录>" --low-vram` 并检查 `bridge_report.json` 与输出目录 `baked/00_0/Model/roof.obj`。

---

## 实测对比（同一段约 210 秒、544×960 手机视频）

本地机器：i7-13650HX + RTX 4060 Laptop 8 GB；重建服务在局域网 GPU 节点以 `recon` 模式（`fps=0.8`，166 帧，8 轮核心推理 34.6 秒，含上传与 `.npz` 导出共计 106.6 秒）运行一次，随后在本地复用同一 `.npz` 分别验证各路线。

| 方案 | 最终组数 | 有效深度帧 | 合计耗时 | 三角面数 | 原片投影面占比 | 30 视角命中率 | 30 视角 RGB MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 基线（参考开发记录） | 5 组（10 段） | — | 345.1 秒 | — | — | 71.9% | 21.57 |
| V3 标准版（参考开发记录） | 5 组（10 段） | — | 397.5 秒 | — | — | 71.7% | 17.85 |
| V3 快速版（参考开发记录） | 8 组（11 段） | — | 265.2 秒 | — | — | — | — |
| 方案 1A (`plane`, 3 图集) | **1 组（全局统一）** | 100 / 166 | **143.7 秒** | 290,960 | 95.82% | 46.04% | 24.42 |
| 方案 1C (`hybrid`, 3 图集) | **1 组（全局统一）** | 157 / 166 | **150.7 秒** | 312,592 | 92.99% | 67.82% | 23.36 |
| **方案 1B (`neural`, 调优 6 图集，推荐默认)** | **1 组（全局统一）** | **166 / 166** | **170.9 秒** | **325,101** | **97.36%** | **83.38%** | **20.47** |

> 注：方案 1B 的 30 视角评测基于 [`evaluate.py`](evaluate.py) 对全部 83.38% 命中像素（包含树冠枝叶与玻璃反光区）统一计算，不可与 V3 的共同可见区域子集直接做绝对数值等同；实际可视化核验显示建筑立面、石材步道、曲面护墙与草坪均为高清原片投影且无分段错位。

---

## 单元测试与定量评测

```powershell
# CPU 单元测试（无需 GPU、网络或素材）
py -3.11 -B .\app\bridge\test_bridge.py -v

# 对已生成的任务目录做 30 视角重投影渲染评测
py -3.11 -B .\app\bridge\evaluate.py "D:\jobs\scene_bridge" --views 30
```

## 依赖与离线边界

- 复用根仓库 `requirements.txt` 与 `app/sequence/*.ptx`，**不引入额外第三方网络库**（无需安装 `gradio_client`、`httpx` 或 `huggingface_hub`）。
- 桥接客户端采用纯标准库 HTTP/SSE，强制绕过系统 HTTP 代理（`ProxyHandler({})`），且不下载冗余缩略图。
- 所有原始视频、`.npz`、中间帧、输出 OBJ/MTL/PNG 及预览图均位于 `.gitignore` 忽略目录中，不随仓库提交。
