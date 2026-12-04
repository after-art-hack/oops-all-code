#!/usr/bin/env python3
"""Zero-extra-dependency local browser studio for team members (pure Python stdlib http.server).

Run:
  python3 app.py
Then open http://127.0.0.1:7860 in your browser to drag & drop a video (.mp4/.mov) or photo (.jpg/.png),
choose Candidate A (Flying Code Particles) vs Candidate B (Live Cursor Newline Push + Blue Spikes),
pick Finale #1 (stream-tear) or #5 (radial-dissolve), and toggle Optical-Flow Datamosh ON/OFF.
"""

from __future__ import annotations

import argparse
import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import urllib.parse
import uuid
import webbrowser

from render import EXHIBITION_PIECES
from src.scene_anchors import PROGRESSION_ORDERS
from src.video_pipeline import V12_ENDINGS, V12_FINALE_LAYOUTS, V13_BREATH_MODES, render_video_vfx_sequence


JOBS_ROOT = Path(__file__).resolve().parent / "outputs" / "_studio_jobs"
JOBS: dict[str, dict[str, object]] = {}
JOBS_LOCK = threading.Lock()


INDEX_HTML = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>oops-all-code Studio (v12)</title>
<style>
  :root { --bg:#07123a; --panel:#0d1c54; --bsod:#0132d5; --cyan:#5ef2ff; --text:#eef4ff; --muted:#9fb4e8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background:var(--bg); color:var(--text); }
  header { padding:18px 28px; background:var(--bsod); border-bottom:2px solid var(--cyan); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }
  header h1 { margin:0; font-size:20px; letter-spacing:0.5px; }
  header span { font-size:12px; color:#d8e6ff; }
  main { max-width:1180px; margin:24px auto; padding:0 20px 48px; display:grid; grid-template-columns:390px 1fr; gap:20px; }
  @media (max-width: 900px) { main { grid-template-columns:1fr; } }
  .card { background:var(--panel); border:1px solid #29469e; border-radius:10px; padding:18px; }
  label { display:block; font-size:12px; color:var(--cyan); margin:12px 0 5px; font-weight:700; }
  select, input[type=number] { width:100%; padding:9px 10px; border-radius:6px; border:1px solid #3c5ec4; background:#07123a; color:#fff; font-family:inherit; font-size:13px; }
  .drop { border:2px dashed var(--cyan); border-radius:8px; padding:18px; text-align:center; cursor:pointer; background:#081648; transition:0.15s; }
  .drop:hover { background:#0c2066; }
  .drop img { max-width:100%; max-height:150px; margin-top:10px; border-radius:4px; display:none; }
  .row2 { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  button { width:100%; margin-top:16px; padding:12px; border:none; border-radius:6px; background:var(--bsod); color:#fff; font-family:inherit; font-size:14px; font-weight:700; cursor:pointer; border:1px solid var(--cyan); }
  button:hover:not(:disabled) { background:#1144ee; }
  button:disabled { opacity:0.5; cursor:wait; }
  .status { font-size:12px; color:var(--muted); margin-top:10px; min-height:20px; }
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
  <h1>oops-all-code // v12 VIDEO STUDIO</h1>
  <span>24fps 2.0s Video Overlap &middot; B/D Optical-Flow Datamosh &middot; Candidate A &amp; B Finales</span>
</header>
<main>
  <section class="card">
    <div id="drop" class="drop" onclick="document.getElementById('fileIn').click()">
      <div id="dropText">클릭 또는 드래그&amp;드롭: 영상 (.mp4/.mov) 또는 사진 (.jpg/.png)</div>
      <img id="previewIn" alt="preview" />
      <input id="fileIn" type="file" accept="video/*,image/*" style="display:none" />
    </div>

    <label for="ending">최종 피날레 엔딩 후보 (Candidate A vs B)</label>
    <select id="ending">
      <option value="particle" selected>Candidate A: 3-Layer 파티클 코드 승천 -> 블루스크린 (#0132D5)</option>
      <option value="cursor-push">Candidate B: 라이브 커서 줄바꿈 밀어내기 + 블루 신호잡음 스파이크</option>
    </select>

    <label for="finale">피날레 코드 레이아웃 (회의 확정 2종)</label>
    <select id="finale">
      <option value="stream-tear" selected>1번: stream-tear (Genesis 코드 스트림, 크로스선 없음)</option>
      <option value="radial-dissolve">5번: radial-dissolve (Diffusion 방사형 침전, 크로스선 없음)</option>
    </select>

    <div class="row2">
      <div>
        <label for="datamosh">B/D 데이터모쉬 비교 토글</label>
        <select id="datamosh">
          <option value="on" selected>Datamosh ON (Optical Flow)</option>
          <option value="off">Datamosh OFF (Clean B/D Warp)</option>
        </select>
      </div>
      <div>
        <label for="preset">톤 추출 프리셋</label>
        <select id="preset">
          <option value="structure" selected>structure (주택·숲·인물·중간톤)</option>
          <option value="shadow">shadow (하늘·전선)</option>
          <option value="wireframe">wireframe (선화 강조)</option>
        </select>
      </div>
    </div>

    <label for="order">장면 핵심 요소 침식 순서 (v14.1)</label>
    <select id="order">
      <option value="arch-first" selected>순서 1: 건축 개구부·윤곽 우선 -&gt; 피사체(아이·고양이) 최후 보존</option>
      <option value="subject-first">순서 2: 움직이는 피사체(아이·고양이) 우선 -&gt; 외곽 확산</option>
    </select>

    <label for="breath">코드화 완료 직후 호흡 (Act 3 -&gt; Act 4)</label>
    <select id="breath">
      <option value="calm" selected>calm (0.6초 고요한 정적 후 서서히 진입)</option>
      <option value="spike">spike (마지막 날카로운 B/D 전율 스파이크 1회 후 진입)</option>
    </select>

    <div class="row2">
      <div>
        <label for="overlap">원본 끝 중첩 시간 (초)</label>
        <input id="overlap" type="number" step="0.5" min="0.5" max="5.0" value="2.0" />
      </div>
      <div>
        <label for="fps">타겟 FPS</label>
        <input id="fps" type="number" min="6" max="30" value="24" />
      </div>
    </div>

    <button id="runBtn" onclick="startRender()" disabled>파일을 먼저 선택하세요</button>
    <div class="status" id="statusTxt"></div>
    <div class="hint">
      * 영상 업로드 시 원본 끝 2.0초 전부터 24fps로 자동 동기화하여 코드화가 물리며 이어집니다.<br/>
      * 기존 5종 바리에이션 전체는 GitHub <code>archive/v11-all-variations</code> 브랜치에 보존되어 있습니다.
    </div>
  </section>

  <section class="card">
    <h3 style="margin:0 0 8px;color:var(--cyan);">렌더 결과 미리보기</h3>
    <div id="emptyMsg" class="hint">왼쪽에서 영상 또는 사진을 올리고 렌더를 실행하면 여기에 MP4, GIF, 24컷 시트가 표시됩니다.</div>
    <div id="resultArea" style="display:none;">
      <div class="downloads" id="dlBar"></div>
      <div class="tabs">
        <button class="tab active" onclick="showTab('mp4', this)">Full Stitched MP4</button>
        <button class="tab" onclick="showTab('gif', this)">VFX Tail GIF</button>
        <button class="tab" onclick="showTab('sheet', this)">24컷 시트</button>
      </div>
      <video id="resMp4" class="preview-media" controls autoplay loop muted playsinline></video>
      <img id="resGif" class="preview-media" style="display:none;" alt="gif" />
      <img id="resSheet" class="preview-media" style="display:none;" alt="sheet" />
    </div>
  </section>
</main>

<script>
let selectedB64 = null;
let selectedName = "upload.png";

const fileIn = document.getElementById("fileIn");
const drop = document.getElementById("drop");
drop.addEventListener("dragover", e => { e.preventDefault(); drop.style.background = "#10287a"; });
drop.addEventListener("dragleave", () => { drop.style.background = "#081648"; });
drop.addEventListener("drop", e => {
  e.preventDefault();
  drop.style.background = "#081648";
  if (e.dataTransfer.files.length) loadFile(e.dataTransfer.files[0]);
});
fileIn.addEventListener("change", () => { if (fileIn.files.length) loadFile(fileIn.files[0]); });

function loadFile(file) {
  selectedName = file.name || "upload.mp4";
  const reader = new FileReader();
  reader.onload = () => {
    selectedB64 = reader.result;
    document.getElementById("dropText").textContent = "선택됨: " + selectedName;
    const prev = document.getElementById("previewIn");
    if (file.type.startsWith("image/")) {
      prev.src = selectedB64;
      prev.style.display = "inline-block";
    } else {
      prev.style.display = "none";
    }
    const btn = document.getElementById("runBtn");
    btn.disabled = false;
    btn.textContent = "v12 VFX 렌더 시작 (24fps)";
  };
  reader.readAsDataURL(file);
}

function showTab(kind, btn) {
  document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  document.getElementById("resMp4").style.display = kind === "mp4" ? "block" : "none";
  document.getElementById("resGif").style.display = kind === "gif" ? "block" : "none";
  document.getElementById("resSheet").style.display = kind === "sheet" ? "block" : "none";
}

async function startRender() {
  if (!selectedB64) return;
  const btn = document.getElementById("runBtn");
  btn.disabled = true;
  document.getElementById("statusTxt").textContent = "업로드 및 v12 24fps 렌더 중... (약 15~30초 소요)";
  const payload = {
    filename: selectedName,
    file_b64: selectedB64,
    ending: document.getElementById("ending").value,
    finale: document.getElementById("finale").value,
    use_datamosh: document.getElementById("datamosh").value === "on",
    preset: document.getElementById("preset").value,
    progression_order: document.getElementById("order").value,
    pre_finale_breath: document.getElementById("breath").value,
    overlap_sec: parseFloat(document.getElementById("overlap").value || "2.0"),
    fps: parseInt(document.getElementById("fps").value || "24", 10),
  };
  const r = await fetch("/api/render", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload) });
  const data = await r.json();
  if (!r.ok) {
    document.getElementById("statusTxt").textContent = "에러: " + (data.error || r.status);
    btn.disabled = false;
    return;
  }
  pollJob(data.job_id);
}

async function pollJob(jobId) {
  const r = await fetch("/api/status?id=" + encodeURIComponent(jobId));
  const j = await r.json();
  document.getElementById("statusTxt").textContent = j.message || j.state;
  if (j.state === "done") {
    document.getElementById("runBtn").disabled = false;
    document.getElementById("emptyMsg").style.display = "none";
    document.getElementById("resultArea").style.display = "block";
    document.getElementById("resMp4").src = j.full_mp4_url + "&t=" + Date.now();
    document.getElementById("resGif").src = j.gif_url + "&t=" + Date.now();
    document.getElementById("resSheet").src = j.sheet_url + "&t=" + Date.now();
    document.getElementById("dlBar").innerHTML = `
      <a class="btn-dl" href="${j.full_mp4_url}" download>Full Stitched MP4</a>
      <a class="btn-dl" href="${j.tail_mp4_url}" download>VFX Tail MP4</a>
      <a class="btn-dl" href="${j.gif_url}" download>GIF 미리보기</a>
      <a class="btn-dl" href="${j.sheet_url}" download>24컷 시트</a>
    `;
  } else if (j.state === "error") {
    document.getElementById("runBtn").disabled = false;
    document.getElementById("statusTxt").textContent = "실패: " + j.message;
  } else {
    setTimeout(() => pollJob(jobId), 800);
  }
}
</script>
</body>
</html>
"""


def _run_v12_job(job_id: str, input_file: Path, params: dict[str, object]) -> None:
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        finale_layout = str(params["finale"])
        ending = str(params["ending"])
        ai_era = "diffusion" if finale_layout == "radial-dissolve" else "genesis"
        res = render_video_vfx_sequence(
            input_path=input_file,
            out_dir=job_dir,
            preset=str(params["preset"]),
            overlap_sec=float(params["overlap_sec"]),
            fps=int(params["fps"]),
            finale_layout=finale_layout,
            ending=ending,
            ai_era=ai_era,
            use_datamosh=bool(params["use_datamosh"]),
            progression_order=str(params.get("progression_order", "arch-first")),
            pre_finale_breath=str(params.get("pre_finale_breath", "calm")),
            preview_pre_sec=3.0,
            max_width=1440,
            seed=42,
        )
        with JOBS_LOCK:
            JOBS[job_id].update(
                {
                    "state": "done",
                    "message": f"완료! ({res.total_frames}프레임 @ {res.fps}fps | ending={ending})",
                    "full_mp4_url": f"/api/file?id={job_id}&name={urllib.parse.quote(res.full_mp4_path.name)}",
                    "tail_mp4_url": f"/api/file?id={job_id}&name={urllib.parse.quote(res.vfx_tail_mp4_path.name)}",
                    "gif_url": f"/api/file?id={job_id}&name={urllib.parse.quote(res.preview_gif_path.name)}",
                    "sheet_url": f"/api/file?id={job_id}&name={urllib.parse.quote(res.contact_sheet_path.name)}",
                }
            )
    except Exception as exc:
        with JOBS_LOCK:
            JOBS[job_id]["state"] = "error"
            JOBS[job_id]["message"] = str(exc)


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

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
            self._send_json(
                {
                    "ok": True,
                    "pieces": len(EXHIBITION_PIECES),
                    "v12_endings": list(V12_ENDINGS),
                    "v12_finales": list(V12_FINALE_LAYOUTS),
                }
            )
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
                ".json": "application/json",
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
        if length <= 0 or length > 80 * 1024 * 1024:
            self._send_json({"error": "Invalid upload size (max 80MB)"}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            b64_data = str(payload.get("file_b64") or payload.get("image_b64") or "")
            if "," in b64_data:
                b64_data = b64_data.split(",", 1)[1]
            raw_bytes = base64.b64decode(b64_data)
            raw_name = Path(str(payload.get("filename", "upload.png"))).name
            suffix = Path(raw_name).suffix.lower() or ".png"
            job_id = uuid.uuid4().hex[:10]
            job_dir = JOBS_ROOT / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            input_file = job_dir / f"input{suffix}"
            input_file.write_bytes(raw_bytes)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        ending = str(payload.get("ending", "particle"))
        if ending not in V12_ENDINGS:
            ending = "particle"
        finale = str(payload.get("finale", "stream-tear"))
        if finale not in V12_FINALE_LAYOUTS:
            finale = "stream-tear"

        breath = str(payload.get("pre_finale_breath", "calm"))
        if breath not in V13_BREATH_MODES:
            breath = "calm"
        order = str(payload.get("progression_order", "arch-first"))
        if order not in PROGRESSION_ORDERS:
            order = "arch-first"
        params = {
            "ending": ending,
            "finale": finale,
            "use_datamosh": bool(payload.get("use_datamosh", True)),
            "preset": str(payload.get("preset", "structure")),
            "progression_order": order,
            "pre_finale_breath": breath,
            "overlap_sec": max(0.5, min(5.0, float(payload.get("overlap_sec", 2.0)))),
            "fps": max(0, min(30, int(payload.get("fps", 24)))),
        }
        with JOBS_LOCK:
            JOBS[job_id] = {"state": "running", "message": "v12 24fps 파이프라인 실행 중..."}

        t = threading.Thread(target=_run_v12_job, args=(job_id, input_file, params), daemon=True)
        t.start()
        self._send_json({"job_id": job_id})


def create_server(host: str = "127.0.0.1", port: int = 7860) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local browser drag-and-drop studio for BSOD v12 VFX")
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
