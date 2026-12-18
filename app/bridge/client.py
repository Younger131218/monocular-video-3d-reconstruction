"""Zero-dependency stdlib HTTP/SSE client for the offline/LAN LoopMap Gradio 6 service.

Uses only Python standard library (http.client, urllib, json, uuid) with explicit
ProxyHandler({}) so corporate/system proxy settings never hijack 127.0.0.1 when offline,
and zero third-party packages (no gradio_client, httpx, huggingface_hub, or telemetry).
"""

import http.client
import json
import os
import re
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

DEFAULT_ENDPOINT = os.environ.get("RECON_ENDPOINT", "http://127.0.0.1:7860")
REQUIRED_ENDPOINTS = ("_handle_uploads_ui", "_handle_uploads_ui_1", "_run_mode_ui", "export_result")
SLIDER_FPS_MIN = 0.5
SLIDER_FPS_MAX = 10.0
SLIDER_STEPS_MIN = 1
SLIDER_STEPS_MAX = 64


def resolve_download_url(endpoint: str, html: str) -> str:
    """Extract and resolve a relative or absolute download link from Gradio export HTML."""
    match = re.search(r'href=["\']([^"\']+)["\']', html or "")
    if not match:
        raise RuntimeError(f"Export returned no download link: {(html or '')[:240]}")
    base = endpoint.rstrip("/") + "/"
    return urllib.parse.urljoin(base, match.group(1))


def normalize_pass_choice(dropdown_value):
    """Handle Gradio 6.x Dropdown update dicts or plain strings."""
    if isinstance(dropdown_value, dict):
        return dropdown_value.get("value")
    return dropdown_value


def _no_proxy_opener():
    """Return a urllib opener that ignores all system/env HTTP proxies for local/LAN safety."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _open_conn(parsed: urllib.parse.ParseResult, timeout: float = 60.0):
    host = parsed.hostname or "127.0.0.1"
    if parsed.scheme == "https":
        return http.client.HTTPSConnection(host, parsed.port or 443, timeout=timeout)
    return http.client.HTTPConnection(host, parsed.port or 80, timeout=timeout)


def _join_path(prefix: str, suffix: str) -> str:
    p = prefix.rstrip("/")
    s = "/" + suffix.lstrip("/")
    return (p + s) if p else s


def probe_service(endpoint: str = DEFAULT_ENDPOINT, timeout: float = 8.0) -> dict:
    """Check service reachability and verify expected Gradio 6 endpoints without external calls."""
    url = endpoint.rstrip("/") + "/config"
    opener = _no_proxy_opener()
    with opener.open(url, timeout=timeout) as resp:
        cfg = json.loads(resp.read().decode("utf-8"))
    api_prefix = cfg.get("api_prefix", "/gradio_api")
    deps = {d.get("api_name"): idx for idx, d in enumerate(cfg.get("dependencies", [])) if d.get("api_name")}
    missing = [name for name in REQUIRED_ENDPOINTS if name not in deps]
    return {
        "endpoint": endpoint,
        "gradio_version": cfg.get("version"),
        "api_prefix": api_prefix,
        "analytics_enabled": bool(cfg.get("analytics_enabled", False)),
        "missing_endpoints": missing,
        "ok": len(missing) == 0,
    }


class StdlibGradioSession:
    """Minimal stateful Gradio 6.x HTTP + SSE client using only Python stdlib."""

    def __init__(self, endpoint: str, timeout: float = 600.0):
        self.endpoint = endpoint.rstrip("/")
        self.parsed = urllib.parse.urlparse(self.endpoint)
        if self.parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported endpoint URL: {endpoint}")
        self.timeout = float(timeout)
        self.session_hash = uuid.uuid4().hex[:12]
        self.opener = _no_proxy_opener()

        with self.opener.open(self.endpoint + "/config", timeout=15.0) as resp:
            self.config = json.loads(resp.read().decode("utf-8"))
        self.api_prefix = self.config.get("api_prefix", "/gradio_api")
        self.base_path = self.parsed.path.rstrip("/")
        self.components = {c["id"]: c for c in self.config.get("components", [])}
        self.endpoints = {}
        for idx, dep in enumerate(self.config.get("dependencies", [])):
            name = dep.get("api_name")
            if name:
                self.endpoints[name] = (idx, dep)

    def _api_path(self, suffix: str) -> str:
        return _join_path(self.base_path + self.api_prefix, suffix)

    def upload_file(self, path: Path) -> dict:
        """Stream a local file via multipart/form-data to Gradio's upload endpoint."""
        path = Path(path).resolve(strict=True)
        boundary = "----AntigravityOfflineBoundary" + uuid.uuid4().hex
        safe_name = re.sub(r'["\r\n\\]', "_", path.name)
        head = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="{safe_name}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8")
        tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
        total_len = len(head) + path.stat().st_size + len(tail)

        conn = _open_conn(self.parsed, timeout=self.timeout)
        try:
            conn.putrequest("POST", self._api_path("/upload"))
            conn.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
            conn.putheader("Content-Length", str(total_len))
            conn.endheaders()
            conn.send(head)
            with path.open("rb") as fh:
                while True:
                    chunk = fh.read(1024 * 1024)
                    if not chunk:
                        break
                    conn.send(chunk)
            conn.send(tail)
            resp = conn.getresponse()
            body = resp.read()
            if resp.status >= 400:
                raise RuntimeError(
                    f"Upload failed HTTP {resp.status}: {body.decode('utf-8', 'replace')[:300]}"
                )
            uploaded = json.loads(body.decode("utf-8"))
        finally:
            conn.close()

        if not uploaded or not isinstance(uploaded, list):
            raise RuntimeError(f"Unexpected upload response: {uploaded!r}")
        return {
            "path": uploaded[0],
            "orig_name": path.name,
            "meta": {"_type": "gradio.FileData"},
        }

    def _insert_state_placeholders(self, dep: dict, args: list) -> list:
        """Insert None placeholders for server-side gr.State inputs."""
        inputs = dep.get("inputs", [])
        full = []
        it = iter(args)
        for comp_id in inputs:
            comp = self.components.get(comp_id, {})
            if comp.get("type") == "state":
                full.append(None)
            else:
                try:
                    full.append(next(it))
                except StopIteration as exc:
                    raise ValueError(
                        f"Missing argument for component {comp_id} ({comp.get('type')})"
                    ) from exc
        return full

    def _strip_state_outputs(self, dep: dict, raw_outputs: list) -> list:
        """Remove server-side gr.State slots so return indices match public Gradio API."""
        outputs = dep.get("outputs", [])
        cleaned = []
        for comp_id, val in zip(outputs, raw_outputs):
            if self.components.get(comp_id, {}).get("type") == "state":
                continue
            cleaned.append(val)
        return cleaned

    def call(self, api_name: str, args: list) -> list:
        """Invoke a Gradio 6 queued endpoint over HTTP POST + SSE using shared session_hash."""
        key = api_name.lstrip("/")
        if key not in self.endpoints:
            raise RuntimeError(f"Endpoint {api_name!r} not found on {self.endpoint}")
        fn_index, dep = self.endpoints[key]
        payload = {
            "data": self._insert_state_placeholders(dep, args),
            "fn_index": fn_index,
            "session_hash": self.session_hash,
        }
        body = json.dumps(payload).encode("utf-8")

        join_req = urllib.request.Request(
            self.endpoint + self._api_path("/queue/join"),
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(join_req, timeout=60.0) as resp:
            joined = json.loads(resp.read().decode("utf-8"))
        event_id = joined.get("event_id")
        if not event_id:
            raise RuntimeError(f"Queue join returned no event_id: {joined!r}")

        stream_url = (
            self.endpoint
            + self._api_path("/queue/data")
            + "?session_hash="
            + urllib.parse.quote(self.session_hash)
        )
        req = urllib.request.Request(stream_url, headers={"Accept": "text/event-stream"})
        with self.opener.open(req, timeout=self.timeout) as stream:
            while True:
                raw_line = stream.readline()
                if not raw_line:
                    raise RuntimeError(f"SSE stream closed before completion of {api_name}")
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                msg = json.loads(line[5:].strip())
                mtype = msg.get("msg")
                if mtype == "process_completed" and msg.get("event_id") == event_id:
                    if not msg.get("success", False):
                        err = msg.get("output", {}).get("error") or msg.get("title") or msg
                        raise RuntimeError(f"Service error in {api_name}: {err}")
                    raw_out = msg.get("output", {}).get("data", [])
                    return self._strip_state_outputs(dep, raw_out)
                if mtype == "close_stream":
                    raise RuntimeError(f"Server closed SSE stream before {api_name} completed")

    def download(self, url: str, dest: Path) -> Path:
        """Stream an exported artifact directly to disk without using system proxies."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self.opener.open(url, timeout=self.timeout) as resp, dest.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        return dest


def run_service(
    video: Path,
    dest: Path,
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    mode: str = "recon",
    fps: float = 0.8,
    max_steps: int = 8,
    max_keyframes: int = 200,
    token_budget: int = 1147968,
    accelerate: str = "auto",
    low_vram_offload: bool = False,
    mask_sky: bool = True,
    filter_edges: bool = True,
    export_colmap: bool = False,
    pre_sampled_paths: list[Path] | None = None,
) -> dict:
    """Upload a video (or pre-sampled sharp frame images) to LoopMap and download exports."""
    mode_label = "SLAM（关键帧）" if mode == "slam" else "重建"
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    safe_fps = min(SLIDER_FPS_MAX, max(SLIDER_FPS_MIN, float(fps)))
    safe_steps = min(SLIDER_STEPS_MAX, max(SLIDER_STEPS_MIN, int(max_steps)))

    session = StdlibGradioSession(endpoint)

    t_up = time.perf_counter()
    if pre_sampled_paths:
        file_list = [session.upload_file(p) for p in pre_sampled_paths]
        up_res = session.call(
            "/_handle_uploads_ui",
            [file_list, None, 1.0, mode_label],
        )
        upload_mode = f"presampled_images({len(pre_sampled_paths)})"
    else:
        file_data = session.upload_file(video)
        up_res = session.call(
            "/_handle_uploads_ui_1",
            [None, file_data, safe_fps, mode_label],
        )
        upload_mode = "video"
    upload_s = round(time.perf_counter() - t_up, 3)

    t_run = time.perf_counter()
    run_res = session.call(
        "/_run_mode_ui",
        [
            mode_label,
            safe_steps,
            "",
            30.0,
            int(token_budget),
            int(max_keyframes),
            0,
            0,
            bool(low_vram_offload),
            True,
            bool(mask_sky),
            False,
            False,
            bool(filter_edges),
            False,
            False,
            accelerate,
        ],
    )
    run_s = round(time.perf_counter() - t_run, 3)
    pass_choice = normalize_pass_choice(run_res[2])

    exports = {}
    targets = [("npz", dest / "service_result.npz")]
    if export_colmap:
        targets.append(("colmap", dest / "service_colmap.zip"))

    t_exp = time.perf_counter()
    for fmt, out_path in targets:
        exp_out = session.call(
            "/export_result",
            [
                pass_choice,
                fmt,
                "全部",
                True,
                bool(mask_sky),
                False,
                False,
                bool(filter_edges),
            ],
        )
        html = exp_out[0] if exp_out else ""
        url = resolve_download_url(endpoint, html)
        session.download(url, out_path)
        exports[fmt] = str(out_path)
    export_s = round(time.perf_counter() - t_exp, 3)

    return {
        "endpoint": endpoint,
        "client": "stdlib_http_sse",
        "upload_mode": upload_mode,
        "mode": mode,
        "fps": float(fps),
        "pass_choice": pass_choice,
        "upload_log": str(up_res[1]),
        "run_log": str(run_res[1]),
        "upload_s": upload_s,
        "run_s": run_s,
        "export_s": export_s,
        "total_service_s": round(time.perf_counter() - t0, 3),
        "exports": exports,
    }
