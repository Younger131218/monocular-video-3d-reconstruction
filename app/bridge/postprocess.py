"""Integrated Stage 2 (texture_lab seam/native review), Stage 3 (depth-supported hole repair & audit),
Stage 4 (final verified archive + offline HTML report), and automatic CUDA/CPU backend selection.

Follows texture_lab/INTEGRATION.md strictly:
  - Runs texture_lab scripts in isolated subprocesses (never chdir in parent process).
  - Never modifies the base job cache or base baked/00_0/Model.
  - Passes all paths via argv lists (full Chinese & space path support).
  - Adopts candidates only when quantitative acceptance gates pass; safely falls back to base on any error.
"""

from __future__ import annotations

import html
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parent
APP_DIR = BRIDGE_DIR.parent
REPO_ROOT = APP_DIR.parent
SEQ_DIR = APP_DIR / "sequence"
TEXTURE_LAB = REPO_ROOT / "texture_lab"


def configure_compute_backend(request: str = "auto") -> str:
    """Configure fuse & reproject to use CUDA or fall back to CPU backend cleanly."""
    import fuse
    import reproject

    if request not in ("auto", "cuda", "cpu"):
        raise ValueError(f"Unsupported backend: {request}")

    if request != "cpu":
        try:
            for cls in (fuse.Sweep, reproject.Renderer):
                handle = cls()
                handle.close()
            return "cuda"
        except (OSError, RuntimeError, AttributeError) as exc:
            if request == "cuda":
                raise RuntimeError(f"CUDA 不可用且已强制指定 --backend cuda: {exc}") from exc
            print(f"[提示] CUDA 不可用，自动切换为 CPU 回退后端: {exc}", flush=True)

    import cpu_backend

    fuse.run_cuda_agree = cpu_backend.agree
    reproject.Renderer = cpu_backend.Renderer
    return "cpu"


def check_geometry_deps() -> tuple[bool, str]:
    """Check Shapely 2.1+ and GEOS 3.10+ availability required for texture_lab/repair.py."""
    try:
        import shapely

        ver = tuple(int(p) for p in shapely.__version__.split(".")[:2])
        geos = tuple(shapely.geos_version[:2])
        if ver < (2, 1) or geos < (3, 10) or not hasattr(shapely, "constrained_delaunay_triangles"):
            return (
                False,
                f"Shapely/GEOS 版本不足 (shapely={shapely.__version__}, geos={shapely.geos_version})，需 >= 2.1 / 3.10",
            )
        return True, f"shapely {shapely.__version__} / GEOS {'.'.join(map(str, shapely.geos_version))}"
    except Exception as exc:
        return False, f"缺少 Shapely 依赖 ({exc})"


def accept_geometry(metrics: dict) -> bool:
    """Strict geometry repair acceptance gate matching Codex offline_lab/start.py."""
    n = metrics["newly_hit_pixels"] + metrics["replaced_pixels"]
    known = metrics["changed_depth_known"]
    old, new = metrics["replaced_rgb_mae"]
    return bool(
        metrics.get("original_bytes_preserved")
        and metrics["newly_hit_pixels"] > 0
        and known >= max(50, 0.8 * n)
        and metrics["agreement_pixels"] >= 0.90 * known
        and metrics["conflict_pixels"] <= 0.002 * known
        and (old is None or new <= old)
    )


def _select_preview_views(job_dir: Path, max_previews: int = 3) -> list[int]:
    mesh_npz = job_dir / "sweep" / "dense" / "00_0" / "mesh.npz"
    if not mesh_npz.is_file():
        return []
    with np.load(mesh_npz) as mesh:
        good = mesh["good"]
    count = len(good)
    if count == 0:
        return []
    reserved = good[np.rint(np.linspace(0, count - 1, min(30, count))).astype(int)]
    if len(reserved) == 0:
        return []
    picks = reserved[np.linspace(0, len(reserved) - 1, min(max_previews, len(reserved))).astype(int)]
    return [int(v) for v in dict.fromkeys(picks.tolist())]


def render_html_report(out_root: Path, summary: dict) -> Path:
    """Write a self-contained offline HTML visual report for base, texture, and geometry results."""
    esc = html.escape
    parts = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>单目视频三维重建 · 整合离线验收报告</title>
<style>
body{font:15px/1.7 "Microsoft YaHei",sans-serif;color:#e3edf1;background:#111820;max-width:1360px;margin:28px auto;padding:0 20px}
section{background:#1b2630;padding:18px 24px;margin:18px 0;border-radius:12px}
a,strong{color:#8ce3cc}h1{font-size:24px}h2{margin:0 0 8px;font-size:19px}
img{width:100%;border-radius:6px;background:#0b1016}
.pics{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:14px;margin-top:10px}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;margin:10px 0}
.card{background:#131c24;padding:10px 14px;border-radius:8px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#cedbe2;background:#131c24;padding:12px;border-radius:8px}
small{color:#b9cad5}
</style><h1>单目视频三维重建 · 整合算法离线报告</h1>"""
    ]

    status = summary.get("status", "未知")
    title_input = summary.get("input", summary.get("source_job", ""))
    parts.append(f"<section><h2>{esc(str(status))} · {esc(str(title_input))}</h2>")
    parts.append('<div class="kv">')
    parts.append(f'<div class="card"><small>最终交付模型</small><br><strong>{esc(str(summary.get("final_model", "-")))}</strong></div>')
    parts.append(f'<div class="card"><small>贴图决策</small><br><strong>{esc(str(summary.get("texture_choice", "基础贴图")))}</strong></div>')
    parts.append(f'<div class="card"><small>几何决策</small><br><strong>{esc(str(summary.get("geometry_choice", "原始网格")))}</strong></div>')
    parts.append(f'<div class="card"><small>最终面数 / 贴图数</small><br><strong>{summary.get("faces", "-")} 面 / {summary.get("maps", "-")} 张</strong></div>')
    if "backend" in summary:
        parts.append(f'<div class="card"><small>计算后端</small><br><strong>{esc(str(summary["backend"]).upper())}</strong></div>')
    if "elapsed_s" in summary:
        parts.append(f'<div class="card"><small>总耗时</small><br><strong>{summary["elapsed_s"]} 秒</strong></div>')
    parts.append("</div>")

    parts.append(
        "<p>打开 <strong>Final/Model/roof.obj</strong> 时请保留同目录全部 <code>.mtl</code> 和 <code>.png</code> 文件。"
        "原始基础模型始终完整保留在任务基础目录中，未被覆盖。</p>"
    )
    if summary.get("notes"):
        parts.append("<pre>" + esc("\n".join(summary["notes"])) + "</pre>")
    if summary.get("error"):
        parts.append("<pre>" + esc(str(summary["error"])) + "</pre>")

    links = []
    if (out_root / "summary.json").is_file():
        links.append('<a href="summary.json">summary.json</a>')
    if (out_root / "postprocess_summary.json").is_file():
        links.append('<a href="postprocess_summary.json">postprocess_summary.json</a>')
    if (out_root / "run.log").is_file():
        links.append('<a href="run.log">run.log</a>')
    if (out_root / "postprocess.log").is_file():
        links.append('<a href="postprocess.log">postprocess.log</a>')
    if links:
        parts.append("<p>" + "　".join(links) + "</p>")
    parts.append("</section>")

    tex_results = summary.get("textures") or {}
    for method, row in tex_results.items():
        stat = row.get("summary") or {}
        label = "阶段 2 · 接缝校正对照 (seams)" if method == "seams" else "阶段 2 · 原片分辨率重排对照 (native)"
        parts.append(
            f"<section><h2>{label}</h2>"
            f"<p>视角命中率 {stat.get('hit_pct', '-')}%　"
            f"整图平均误差 {stat.get('mean_mae', ['-', '-'])[0]} → {stat.get('mean_mae', ['-', '-'])[1]}　"
            f"共边色差 {stat.get('edge_rgb_mae', ['-', '-'])[0]} → {stat.get('edge_rgb_mae', ['-', '-'])[1]}　"
            f"结论: <strong>{esc(str(stat.get('recommendation', '-')))}</strong></p>"
        )
        comp_dir = out_root / "texture" / f"{method}_comparison"
        pics = sorted(comp_dir.glob("view_*.png")) if comp_dir.is_dir() else []
        if pics:
            parts.append("<small>每列从上到下依次为输入图像、基础模型、候选模型（黑色为未命中区域）。</small><div class=\"pics\">")
            for img in pics:
                parts.append(f'<img src="{img.relative_to(out_root).as_posix()}">')
            parts.append("</div>")
        parts.append("</section>")

    geom = summary.get("geometry")
    if isinstance(geom, dict):
        hit = geom.get("hit_pct", ["-", "-"])
        parts.append(
            f"<section><h2>阶段 3 · 深度支持几何补面审计</h2>"
            f"<p>补面前后命中率 {hit[0]}% → {hit[1]}%　"
            f"新增命中像素 {geom.get('newly_hit_pixels', '-')}　"
            f"深度一致像素 {geom.get('agreement_pixels', '-')}/{geom.get('changed_depth_known', '-')}　"
            f"前景冲突像素 {geom.get('conflict_pixels', '-')}</p>"
        )
        audit_dir = out_root / "audit"
        pics = sorted(audit_dir.glob("view_*.png")) if audit_dir.is_dir() else []
        if pics:
            parts.append("<small>从左到右依次为补面前、补面后、新增可见像素高亮。</small><div class=\"pics\">")
            for img in pics:
                parts.append(f'<img src="{img.relative_to(out_root).as_posix()}">')
            parts.append("</div>")
        parts.append("</section>")

    parts.append(
        "<p><small>提示：回放指标基于输入视角评测，不替代现场量测与目标软件最终复核。补面属深度约束推算结果，请重点复核反光、玻璃、门窗与遮挡边界。</small></p></html>"
    )
    report_path = out_root / "report.html"
    report_path.write_text("\n".join(parts), encoding="utf-8")
    return report_path


def run_postprocess(
    job_dir: Path,
    out_root: Path,
    *,
    refine_texture: bool = True,
    include_native: bool = False,
    repair_geometry: bool = True,
    timeout_s: int = 3600,
    extra_meta: dict | None = None,
) -> dict:
    """Run Codex Stage 2 (texture_lab/review.py) and Stage 3 (repair.py + check_geometry.py)
    outside job_dir with strict acceptance gates and automatic fallback to base model.
    """
    job_dir = job_dir.resolve(strict=True)
    out_root = out_root.resolve()
    if out_root == job_dir or out_root.is_relative_to(job_dir):
        raise ValueError("后处理输出目录必须位于基础任务目录之外，且不能覆盖原任务。")
    if out_root.exists() and any(out_root.iterdir()):
        # Allow parent wrapper directory that only contains base/, run.log, summary.json
        reserved = {"texture", "geometry", "audit", "Final"}
        conflict = [name for name in reserved if (out_root / name).exists()]
        if conflict:
            raise ValueError(f"输出目录已存在后处理产物: {', '.join(conflict)}")
    out_root.mkdir(parents=True, exist_ok=True)

    base_model = job_dir / "baked" / "00_0" / "Model"
    if not (base_model / "roof.obj").is_file():
        raise FileNotFoundError(f"缺少基础模型: {base_model / 'roof.obj'}")
    dense_dir = job_dir / "sweep" / "dense" / "00_0"
    if not (dense_dir / "mesh.npz").is_file() or not (dense_dir / "poses.json").is_file():
        raise FileNotFoundError(f"缺少基础稠密缓存: {dense_dir}")

    log_path = out_root / "postprocess.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    def run_sub(label: str, script: Path, *argv) -> tuple[int, str, float]:
        t0 = time.perf_counter()
        log(f"\n[{label}] {script.name} {' '.join(map(str, argv))}")
        cmd = [
            sys.executable,
            *(["-I"] if sys.flags.isolated else []),
            "-B",
            "-X",
            "utf8",
            "-u",
            str(script),
            *map(str, argv),
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                cwd=str(REPO_ROOT),
            )
            tail: list[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                txt = line.rstrip()
                log("  " + txt)
                tail.append(txt)
                if len(tail) > 12:
                    tail.pop(0)
            code = proc.wait(timeout=timeout_s)
            return code, "\n".join(tail), round(time.perf_counter() - t0, 2)
        except subprocess.TimeoutExpired:
            proc.kill()
            return 124, f"{label} 超时 ({timeout_s}s)", round(time.perf_counter() - t0, 2)
        except Exception as exc:
            return 1, repr(exc), round(time.perf_counter() - t0, 2)

    t_start = time.perf_counter()
    summary: dict = {
        "status": "完成",
        "source_job": str(job_dir),
        "base_model": str(base_model),
        "texture_choice": "基础贴图",
        "geometry_choice": "原始网格",
        "stages": {},
        "notes": [],
    }
    if extra_meta:
        summary.update(extra_meta)

    chosen = base_model
    previews = _select_preview_views(job_dir, max_previews=3)
    preview_args = ["--preview", *map(str, previews)] if previews else []

    # Stage 2: texture_lab review (seams + optional native)
    if refine_texture:
        review_script = TEXTURE_LAB / "review.py"
        if not review_script.is_file():
            summary["notes"].append("未找到 texture_lab/review.py，保留基础贴图。")
        else:
            tex_dir = out_root / "texture"
            extra = ["--native"] if include_native else []
            code, tail, dur = run_sub("阶段 2 · 贴图优化与对照", review_script, job_dir, tex_dir, *extra, *preview_args)
            summary["stages"]["texture_review_s"] = dur
            decision_file = tex_dir / "decision.json"
            if code != 0 or not decision_file.is_file():
                summary["notes"].append(f"贴图优化未通过或异常（退出码 {code}），自动回退保留基础贴图。")
                log(f"[回退] 贴图优化异常，保留基础模型: {tail}")
            else:
                decision = json.loads(decision_file.read_text(encoding="utf-8"))
                summary["textures"] = decision.get("results", {})
                choice = decision.get("choice", "original")
                status = decision.get("status", "incomplete")
                cand_model = tex_dir / choice / "Model"
                if status == "review_candidate" and choice in ("seams", "native") and (cand_model / "roof.obj").is_file():
                    chosen = cand_model
                    summary["texture_choice"] = "接缝校正 (seams)" if choice == "seams" else "原片分辨率重排 (native)"
                    summary["notes"].append(f"贴图优化达标，采用候选: {summary['texture_choice']}。")
                else:
                    summary["notes"].append(f"贴图对照结论为 {status} ({choice})，保持基础贴图。")
    else:
        summary["notes"].append("已关闭阶段 2 贴图优化，保留基础贴图。")

    # Stage 3: texture_lab geometry hole repair + audit
    if repair_geometry:
        repair_script = TEXTURE_LAB / "repair.py"
        audit_script = TEXTURE_LAB / "check_geometry.py"
        with np.load(dense_dir / "mesh.npz") as mesh:
            depth_views = int(len(mesh["good"]))
        has_depth = (dense_dir / "depth.npy").is_file()
        deps_ok, deps_msg = check_geometry_deps()
        if not (repair_script.is_file() and audit_script.is_file()):
            summary["geometry_choice"] = "缺少补面脚本，跳过"
            summary["notes"].append("未找到 texture_lab/repair.py 或 check_geometry.py，保留原网格。")
        elif not deps_ok:
            summary["geometry_choice"] = "缺少 Shapely/GEOS，跳过补面"
            summary["notes"].append(f"几何补面跳过: {deps_msg}")
        elif not has_depth or depth_views < 33:
            summary["geometry_choice"] = f"有效深度视角不足 33（当前 {depth_views}），跳过补面"
            summary["notes"].append(summary["geometry_choice"])
        else:
            geom_dir = out_root / "geometry"
            audit_dir = out_root / "audit"
            code_r, tail_r, dur_r = run_sub(
                "阶段 3A · 深度支持几何补面", repair_script, job_dir, geom_dir, "--model", chosen
            )
            summary["stages"]["geometry_repair_s"] = dur_r
            if code_r != 0 or not (geom_dir / "Model" / "roof.obj").is_file():
                summary["geometry_choice"] = "补面执行异常，自动回退"
                summary["notes"].append(f"几何补面失败（退出码 {code_r}），保留补面前模型。")
                log(f"[回退] 几何补面异常: {tail_r}")
            else:
                if (geom_dir / "geometry.json").is_file():
                    summary["patches"] = json.loads((geom_dir / "geometry.json").read_text(encoding="utf-8"))
                code_a, tail_a, dur_a = run_sub(
                    "阶段 3B · 几何补面射线审计",
                    audit_script,
                    job_dir,
                    geom_dir,
                    audit_dir,
                    "--model",
                    chosen,
                    *preview_args,
                )
                summary["stages"]["geometry_audit_s"] = dur_a
                metrics_file = audit_dir / "metrics.json"
                if code_a != 0 or not metrics_file.is_file():
                    summary["geometry_choice"] = "补面审计异常，自动回退"
                    summary["notes"].append(f"补面审计失败（退出码 {code_a}），保留补面前模型。")
                    log(f"[回退] 补面审计异常: {tail_a}")
                else:
                    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))["summary"]
                    summary["geometry"] = metrics
                    if accept_geometry(metrics):
                        chosen = geom_dir / "Model"
                        summary["geometry_choice"] = "深度支持几何补面（已通过审计）"
                        summary["notes"].append("几何补面通过一致性、冲突率与字节保真审计，已采纳。")
                    else:
                        summary["geometry_choice"] = "补面未达门禁阈值，自动回退"
                        summary["notes"].append(
                            f"几何补面未通过验收门禁（新增命中 {metrics.get('newly_hit_pixels')}, "
                            f"一致 {metrics.get('agreement_pixels')}/{metrics.get('changed_depth_known')}, "
                            f"冲突 {metrics.get('conflict_pixels')}），保留补面前模型。"
                        )
    else:
        summary["notes"].append("已关闭阶段 3 几何补面，保留原始网格。")

    # Stage 4: Archive final model & validate OBJ/MTL/PNG
    final_model = out_root / "Final" / "Model"
    shutil.copytree(chosen, final_model)

    if str(APP_DIR) not in sys.path:
        sys.path.insert(1, str(APP_DIR))
    from validate import parse as validate_parse

    stats = validate_parse(final_model)
    summary["selected_source"] = str(chosen)
    summary["final_model"] = "Final/Model/roof.obj"
    summary["faces"] = stats["triangles"]
    summary["vertices"] = stats["vertices"]
    summary["maps"] = len(stats["maps"])
    summary["postprocess_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    if "elapsed_s" not in summary:
        summary["elapsed_s"] = summary["postprocess_elapsed_s"]

    (out_root / "postprocess_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_html = render_html_report(out_root, summary)
    summary["report_html"] = str(report_html)
    log(f"\n[完成] 最终模型: {final_model / 'roof.obj'}")
    log(f"[完成] 离线报告: {report_html}")
    return summary
