#!/usr/bin/env python3
"""Zero-extra-dependency local browser studio for team members (pure Python stdlib http.server).

Run:
  python3 app.py
Then open http://127.0.0.1:7860 in your browser to drag & drop an image, choose any of the 5
exhibition pieces & warp spike styles, and preview/download MP4, GIF, and 24-frame contact sheets.
"""

from __future__ import annotations

import argparse
import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import urllib.parse
import uuid
import webbrowser
import zipfile
import cv2
import numpy as np

from render import EXHIBITION_PIECES, resolve_piece_config
from src.sequence_render import render_full_sequence


JOBS_ROOT = Path(__file__).resolve().parent / "outputs" / "_studio_jobs"
JOBS: dict[str, dict[str, object]] = {}
JOBS_LOCK = threading.Lock()


INDEX_HTML = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>oops-all-code Studio</title>
<style>
  :root { --bg:#07123a; --panel:#0d1c54; --bsod:#0132d5; --cyan:#5ef2ff; --text:#eef4ff; --muted:#9fb4e8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background:var(--bg); color:var(--text); }
  header { padding:20px 28px; background:var(--bsod); border-bottom:2px solid var(--cyan); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }
  header h1 { margin:0; font-size:20px; letter-spacing:0.5px; }
  header span { font-size:12px; color:#d8e6ff; }
  main { max-width:1160px; margin:24px auto; padding:0 20px 48px; display:grid; grid-template-columns:380px 1fr; gap:20px; }
  @media (max-width: 900px) { main { grid-template-columns:1fr; } }
  .card { background:var(--panel); border:1px solid #29469e; border-radius:10px; padding:18px; }
  label { display:block; font-size:12px; color:var(--cyan); margin:12px 0 5px; font-weight:700; }
  select, input[type=number] { width:100%; padding:9px 10px; border-radius:6px; border:1px solid #3c5ec4; background:#07123a; color:#fff; font-family:inherit; font-size:13px; }
  .drop { border:2px dashed var(--cyan); border-radius:8px; padding:18px; text-align:center; cursor:pointer; background:#081648; transition:0.15s; }
  .drop:hover { background:#0c2066; }
  .drop img { max-width:100%; max-height:160px; margin-top:10px; border-radius:4px; display:none; }
  .row2 { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  button { width:100%; margin-top:16px; padding:12px; border:none; border-radius:6px; background:var(--bsod); color:#fff; font-family:inherit; font-size:14px; font-weight:700; cursor:pointer; border:1px solid var(--cyan); }
  button:hover:not(:disabled) { background:#1144ee; }
  button:disabled { opacity:0.5; cursor:wait; }
  .progress { margin-top:14px; display:none; }
  .bar-bg { height:10px; background:#060e2c; border-radius:99px; overflow:hidden; border:1px solid #3151b8; }
  .bar-fill { height:100%; width:0%; background:linear-gradient(90deg, #0132d5, #5ef2ff); transition:width 0.2s; }
  .status { font-size:12px; color:var(--muted); margin-top:6px; min-height:18px; }
  .downloads { display:flex; flex-wrap:wrap; gap:8px; margin:12px 0; }
  .btn-dl { display:inline-block; padding:8px 12px; background:#0132d5; color:#fff; text-decoration:none; border-radius:6px; border:1px solid var(--cyan); font-size:12px; font-weight:700; }
  .btn-dl:hover { background:#1849f2; }
  .preview-media { width:100%; border-radius:6px; border:1px solid #2f4eb0; margin-top:8px; background:#000; }
  .hint { font-size:11px; color:var(--muted); margin-top:4px; line-height:1.45; }
  .tabs { display:flex; gap:8px; margin-top:10px; }
  .tab { padding:6px 10px; font-size:12px; border-radius:6px; border:1px solid #3c5ec4; background:#07123a; color:#cfe0ff; cursor:pointer; width:auto; margin:0; }
  .tab.active { background:var(--bsod); border-color:var(--cyan); color:#fff; }
</style>
</head>
<body>
<header>
  <h1>oops-all-code // GLITCH STUDIO</h1>
  <span>Pure 2D OpenCV/NumPy/Pillow &middot; 5 Exhibition Finales &times; 5 Warp Spikes</span>
</header>
<main>
  <section class="card">
    <div id="drop" class="drop" onclick="document.getElementById('fileIn').click()">
      <div id="dropText">여기를 클릭하거나 사진을 드래그&amp;드롭 (.jpg / .png)</div>
      <img id="previewIn" alt="preview" />
      <input id="fileIn" type="file" accept="image/*" style="display:none" />
    </div>

    <label for="piece">전시 피날레 바리에이션 (5종 AI 이론 &times; 공간 배치)</label>
    <select id="piece">
      <option value="1">1. Genesis (1943-57 Perceptron) [stream-tear]</option>
      <option value="2">2. Backprop (1986 역전파) [edge-cascade]</option>
      <option value="3">3. CNN-ResNet (1998-2015) [block-patch]</option>
      <option value="4" selected>4. Transformer (2017 Attention) [diagonal-matrix]</option>
      <option value="5">5. Diffusion DDPM (2020) [radial-dissolve]</option>
    </select>

    <label for="warpStyle">형태 왜곡 스파이크 스타일 (5종)</label>
    <select id="warpStyle">
      <option value="auto" selected>auto (구간별 전체 스타일 자동 혼합 — 추천)</option>
      <option value="combo">combo (파형+스트릭+볼텍스 하이브리드)</option>
      <option value="wave-shear">wave-shear (CRT 싱크 로스 S자 파형 굴곡)</option>
      <option value="pixel-stretch">pixel-stretch (데이터모싱/픽셀소트 스트릭)</option>
      <option value="vortex-buckle">vortex-buckle (국소 소용돌이/핀치+블록)</option>
      <option value="slit-shatter">slit-shatter (슬릿스캔 계단 파편화)</option>
    </select>

    <div class="row2">
      <div>
        <label for="preset">사진 톤 프리셋</label>
        <select id="preset">
          <option value="shadow" selected>shadow (하늘·전선)</option>
          <option value="structure">structure (숲·어두운 피사체)</option>
          <option value="wireframe">wireframe (선화 강조)</option>
        </select>
      </div>
      <div>
        <label for="codeColor">피날레 텍스트 색</label>
        <select id="codeColor">
          <option value="mono" selected>mono (1-bit 화이트+크로마)</option>
          <option value="syntax">syntax (미세 신택스 틴트)</option>
        </select>
      </div>
    </div>

    <div class="row2">
      <div>
        <label for="frames">총 프레임 수</label>
        <select id="frames">
          <option value="32">32프레임 (빠른 테스트)</option>
          <option value="96" selected>96프레임 (전시 풀렌더)</option>
        </select>
      </div>
      <div>
        <label for="fps">재생 속도 (FPS)</label>
        <select id="fps">
          <option value="6" selected>6 fps (천천히 감상)</option>
          <option value="8">8 fps (여유로운 리듬)</option>
          <option value="12">12 fps (표준 컷감)</option>
          <option value="24">24 fps (고속 펀치감)</option>
        </select>
      </div>
    </div>

    <div class="hint">
      * 32프레임은 약 15~30초, 96프레임 풀렌더는 약 1~3분 소요됩니다.<br/>
      * 완료되면 MP4 + GIF + 24컷 시트 + 무손실 PNG ZIP을 바로 다운로드할 수 있습니다.
    </div>

    <button id="runBtn" onclick="startRender()">풀렌더링 시작</button>
    <div id="progWrap" class="progress">
      <div class="bar-bg"><div id="barFill" class="bar-fill"></div></div>
      <div id="statusTxt" class="status">준비 중...</div>
    </div>
  </section>

  <section class="card">
    <h3 style="margin:0 0 8px;color:var(--cyan);">렌더링 결과 미리보기</h3>
    <div id="emptyMsg" class="hint">좌측에서 사진을 넣고 <b>풀렌더링 시작</b>을 누르면 여기에 MP4, GIF, 24컷 컨택트 시트가 표시됩니다.</div>
    <div id="resultArea" style="display:none;">
      <div id="dlBar" class="downloads"></div>
      <div class="tabs">
        <button class="tab active" onclick="showTab('gif', this)">GIF 미리보기</button>
        <button class="tab" onclick="showTab('mp4', this)">MP4 재생</button>
        <button class="tab" onclick="showTab('sheet', this)">24컷 컨택트 시트</button>
      </div>
      <div id="tab-gif"><img id="resGif" class="preview-media" alt="GIF preview" /></div>
      <div id="tab-mp4" style="display:none;"><video id="resMp4" class="preview-media" controls loop autoplay muted></video></div>
      <div id="tab-sheet" style="display:none;"><img id="resSheet" class="preview-media" alt="Contact sheet" /></div>
    </div>
  </section>
</main>
<script>
let selectedB64 = null;
let selectedName = "upload.png";

function handleFile(f) {
  if (!f) return;
  selectedName = f.name || "upload.png";
  const reader = new FileReader();
  reader.onload = () => {
    selectedB64 = reader.result;
    const img = document.getElementById("previewIn");
    img.src = selectedB64;
    img.style.display = "inline-block";
    document.getElementById("dropText").textContent = selectedName;
  };
  reader.readAsDataURL(f);
}
document.getElementById("fileIn").addEventListener("change", e => handleFile(e.target.files[0]));
const drop = document.getElementById("drop");
drop.addEventListener("dragover", e => { e.preventDefault(); drop.style.background = "#102880"; });
drop.addEventListener("dragleave", () => { drop.style.background = "#081648"; });
drop.addEventListener("drop", e => { e.preventDefault(); drop.style.background = "#081648"; handleFile(e.dataTransfer.files[0]); });

function showTab(name, btn) {
  ["gif", "mp4", "sheet"].forEach(k => document.getElementById("tab-" + k).style.display = (k === name ? "block" : "none"));
  document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
}

async function startRender() {
  if (!selectedB64) { alert("먼저 이미지를 선택해 주세요."); return; }
  const btn = document.getElementById("runBtn");
  btn.disabled = true;
  document.getElementById("progWrap").style.display = "block";
  document.getElementById("barFill").style.width = "3%";
  document.getElementById("statusTxt").textContent = "작업 등록 중...";

  const payload = {
    filename: selectedName,
    image_b64: selectedB64,
    piece: Number(document.getElementById("piece").value),
    warp_style: document.getElementById("warpStyle").value,
    preset: document.getElementById("preset").value,
    code_color: document.getElementById("codeColor").value,
    frames: Number(document.getElementById("frames").value),
    fps: Number(document.getElementById("fps").value),
  };

  try {
    const resp = await fetch("/api/render", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Render failed");
    pollJob(data.job_id);
  } catch (err) {
    document.getElementById("statusTxt").textContent = "오류: " + err.message;
    btn.disabled = false;
  }
}

async function pollJob(jobId) {
  const res = await fetch("/api/status?id=" + encodeURIComponent(jobId));
  const j = await res.json();
  const pct = j.total > 0 ? Math.round((j.done / j.total) * 100) : 5;
  document.getElementById("barFill").style.width = pct + "%";
  document.getElementById("statusTxt").textContent = j.message || (pct + "%");

  if (j.state === "done") {
    document.getElementById("runBtn").disabled = false;
    document.getElementById("emptyMsg").style.display = "none";
    document.getElementById("resultArea").style.display = "block";
    document.getElementById("resGif").src = j.gif_url + "&t=" + Date.now();
    document.getElementById("resMp4").src = j.mp4_url + "&t=" + Date.now();
    document.getElementById("resSheet").src = j.sheet_url + "&t=" + Date.now();
    document.getElementById("dlBar").innerHTML = `
      <a class="btn-dl" href="${j.mp4_url}" download>MP4 다운로드</a>
      <a class="btn-dl" href="${j.gif_url}" download>GIF 다운로드</a>
      <a class="btn-dl" href="${j.sheet_url}" download>24컷 시트 다운로드</a>
      <a class="btn-dl" href="${j.zip_url}" download>무손실 PNG 전체 (.zip)</a>
    `;
  } else if (j.state === "error") {
    document.getElementById("runBtn").disabled = false;
    document.getElementById("statusTxt").textContent = "실패: " + j.message;
  } else {
    setTimeout(() => pollJob(jobId), 600);
  }
}
</script>
</body>
</html>
"""


def _run_render_job(job_id: str, bgr: np.ndarray, params: dict[str, object]) -> None:
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    piece = int(params["piece"])
    ai_preset, layout, _ = resolve_piece_config(piece)
    num_frames = int(params["frames"])
    fps = int(params["fps"])
    ascii_cell = 7 if bgr.shape[0] < 500 else 9
    seq_name = f"piece{piece}_{ai_preset}"

    def on_progress(done: int, total: int, msg: str) -> None:
        with JOBS_LOCK:
            JOBS[job_id]["done"] = done
            JOBS[job_id]["total"] = total
            JOBS[job_id]["message"] = f"[{done}/{total}] {msg}"

    try:
        manifest = render_full_sequence(
            bgr=bgr,
            output_dir=job_dir,
            name=seq_name,
            num_frames=num_frames,
            preset=str(params["preset"]),
            ai_code_preset=ai_preset,
            finale_layout=layout,
            warp_style_override=str(params["warp_style"]),
            code_color=str(params["code_color"]),
            ascii_cell=ascii_cell,
            void_fill=0.75,
            base_seed=42,
            fps_list=(fps,),
            export_gif=True,
            export_pngs=True,
            verbose=False,
            progress_cb=on_progress,
        )
        # Bundle lossless PNG frames into a convenient ZIP download
        zip_path = job_dir / f"{seq_name}_frames.zip"
        frames_dir = Path(str(manifest["frames_dir"]))
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for png in sorted(frames_dir.glob("frame_*.png")):
                zf.write(png, arcname=png.name)

        mp4_name = Path(str(manifest["mp4_files"][0]["path"])).name  # type: ignore[index]
        gif_name = Path(str(manifest["gif_files"][0]["path"])).name  # type: ignore[index]
        sheet_name = Path(str(manifest["contact_sheet"])).name
        with JOBS_LOCK:
            JOBS[job_id].update(
                {
                    "state": "done",
                    "done": num_frames,
                    "total": num_frames,
                    "message": f"완료! ({num_frames}프레임, {fps}fps)",
                    "mp4_url": f"/api/file?id={job_id}&name={urllib.parse.quote(mp4_name)}",
                    "gif_url": f"/api/file?id={job_id}&name={urllib.parse.quote(gif_name)}",
                    "sheet_url": f"/api/file?id={job_id}&name={urllib.parse.quote(sheet_name)}",
                    "zip_url": f"/api/file?id={job_id}&name={urllib.parse.quote(zip_path.name)}",
                }
            )
    except Exception as exc:
        with JOBS_LOCK:
            JOBS[job_id]["state"] = "error"
            JOBS[job_id]["message"] = str(exc)


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return  # Keep terminal output clean

    def _send_json(self, obj: dict[str, object], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            body = INDEX_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/health":
            self._send_json({"ok": True, "pieces": len(EXHIBITION_PIECES)})
            return

        if parsed.path == "/api/status":
            qs = urllib.parse.parse_qs(parsed.query)
            job_id = qs.get("id", [""])[0]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                self._send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(dict(job))
            return

        if parsed.path == "/api/file":
            qs = urllib.parse.parse_qs(parsed.query)
            job_id = qs.get("id", [""])[0]
            fname = Path(qs.get("name", [""])[0]).name
            target = (JOBS_ROOT / job_id / fname).resolve()
            if not str(target).startswith(str(JOBS_ROOT.resolve())) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            ctype = {
                ".mp4": "video/mp4",
                ".gif": "image/gif",
                ".png": "image/png",
                ".zip": "application/zip",
            }.get(target.suffix.lower(), "application/octet-stream")
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/render":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 35 * 1024 * 1024:
            self._send_json({"error": "Invalid upload size (max 35MB)"}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            b64_data = str(payload["image_b64"])
            if "," in b64_data:
                b64_data = b64_data.split(",", 1)[1]
            img_bytes = base64.b64decode(b64_data)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("Uploaded file could not be decoded as an image.")
            # Cap oversized raw uploads gracefully to <= 1280px wide for fast studio turnaround
            if bgr.shape[1] > 1280:
                scale = 1280.0 / float(bgr.shape[1])
                bgr = cv2.resize(bgr, (1280, max(120, int(round(bgr.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        job_id = uuid.uuid4().hex[:10]
        params = {
            "piece": int(payload.get("piece", 4)),
            "warp_style": str(payload.get("warp_style", "auto")),
            "preset": str(payload.get("preset", "shadow")),
            "code_color": str(payload.get("code_color", "mono")),
            "frames": max(8, min(144, int(payload.get("frames", 96)))),
            "fps": max(2, min(30, int(payload.get("fps", 6)))),
        }
        with JOBS_LOCK:
            JOBS[job_id] = {"state": "running", "done": 0, "total": params["frames"], "message": "시작 중..."}

        t = threading.Thread(target=_run_render_job, args=(job_id, bgr, params), daemon=True)
        t.start()
        self._send_json({"job_id": job_id})


def create_server(host: str = "127.0.0.1", port: int = 7860) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local browser drag-and-drop studio for BSOD -> AI Code VFX")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Port (default: 7860)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")
    args = parser.parse_args()

    server = create_server(args.host, args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"Studio running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
