#!/usr/bin/env python3
"""
dashboard.py — Pipeline Orchestrator
=====================================
Real-time monitoring dashboard for the stop-sign behaviour pipeline.

Run:
    python dashboard.py
    # Open: http://localhost:5050

Requirements (in addition to requirements.txt):
    pip install flask psutil
    pip install pynvml   # optional — enables GPU monitoring
"""
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

# ── Flask ──────────────────────────────────────────────────────────────────────
try:
    from flask import Flask, jsonify, request, Response
except ImportError:
    print("Flask not found. Run: pip install flask")
    sys.exit(1)

import psutil

# ── GPU (optional) ─────────────────────────────────────────────────────────────
try:
    import pynvml
    pynvml.nvmlInit()
    GPU_AVAILABLE = True
except Exception:
    GPU_AVAILABLE = False

# ── Path configuration (mirrors config/settings.py) ───────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from config.settings import (
        GPS_DIR, IMU_ROT_DIR, MERGED_DIR, SPEED_DIR,
        WINDOWS_FINAL4_KF_DIR, REVISED_CLASS_DIR, FINAL_CLASS_DIR,
        MAPMATCH_DIR, STOPS_DIR,
        WINDOWS_RAW_DIR, WINDOWS_FILT_DIR, WINDOWS_BEAR_DIR,
        WINDOWS_SIG_DIR, WINDOWS_QUAL_DIR,
        WINDOWS_FINAL2_DIR, WINDOWS_FINAL3_DIR, WINDOWS_FINAL4_DIR,
        WINDOWS_FINAL5_DIR, BASELINES_DIR, CALGARY_ENC_DIR,
        TORONTO_WIN_DIR, TORONTO_CLASS_DIR,
    )
except ImportError as e:
    print(f"Could not load config: {e}")
    print("Make sure STOP_SIGN_BASE_DIR is set and you're running from the repo root.")
    sys.exit(1)

REPO_DIR   = Path(__file__).resolve().parent
LOG_FILE   = Path(os.environ.get("STOP_SIGN_BASE_DIR", ".")) / "pipeline_orchestrator.log"
PORT       = int(os.environ.get("DASHBOARD_PORT", 5050))

# ── Step definitions ──────────────────────────────────────────────────────────
# Each entry: (step_id, short_label, output_file_fn)
# output_file_fn(pid) → Path or None

def _glob_first(d, pattern):
    hits = list(d.glob(pattern)) if d.exists() else []
    return hits[0] if hits else None

def _baseline_done(pid):
    csv = BASELINES_DIR / "participant_speedlimit_freeflow_baseline_v5.csv"
    if not csv.exists():
        return None
    try:
        import pandas as pd
        df = pd.read_csv(csv, usecols=["participant_id"], nrows=500)
        return csv if pid in df["participant_id"].values else None
    except Exception:
        return None

STEPS = [
    ("02", "IMU Rotation",     lambda p: IMU_ROT_DIR / f"{p}_imu_pipeline.parquet"),
    ("03", "Merge+DS",         lambda p: MERGED_DIR / f"{p}_merged_12p5hz.csv"),
    ("04r", "Speed",           lambda p: SPEED_DIR / f"{p}_merged_12p5hz_with_kf_speed.csv"),
    ("05", "Map Match",        lambda p: MAPMATCH_DIR / f"{p}_merged_12p5hz_with_mapmatch.csv"),
    ("06", "Stop Signs",       lambda p: STOPS_DIR / f"{p}_merged_12p5hz_with_mapmatch_stops_v5.csv"),
    ("07", "Ext Windows",      lambda p: WINDOWS_RAW_DIR / f"{p}_stop_windows_v5c.csv"),
    ("08", "Filter",           lambda p: _glob_first(WINDOWS_FILT_DIR, f"{p}_*keep_for_classification.csv")),
    ("09", "Bearing",          lambda p: _glob_first(WINDOWS_BEAR_DIR, f"{p}_bearing_filtered_keep.csv")),
    ("10", "Signals",          lambda p: _glob_first(WINDOWS_SIG_DIR,  f"{p}_signal_filtered_keep.csv")),
    ("11", "Dir Quality",      lambda p: _glob_first(WINDOWS_QUAL_DIR,  f"{p}_*.csv")),
    ("12", "Spd Limit",        lambda p: _glob_first(WINDOWS_FINAL2_DIR, f"{p}_*.csv")),
    ("13", "Minor Stop",       lambda p: _glob_first(WINDOWS_FINAL3_DIR, f"{p}_*.csv")),
    ("14", "Road Bleed",       lambda p: _glob_first(WINDOWS_FINAL4_DIR, f"{p}_*.csv")),
    ("15", "Speed Merge",      lambda p: _glob_first(WINDOWS_FINAL4_KF_DIR, f"{p}_final4_kf_keep.csv")),
    ("15b", "Sign Road",       lambda p: _glob_first(WINDOWS_FINAL5_DIR, f"{p}_final5_keep.csv")),
    ("16", "Baseline",         lambda p: _baseline_done(p)),
    ("17a", "Stop Time",       lambda p: _glob_first(CALGARY_ENC_DIR,    f"{p}_encounter_classification_*.csv")),
    ("17r", "Free-flow",       lambda p: REVISED_CLASS_DIR / f"{p}_encounter_classification_revised_median.csv"),
    ("19", "Final Classes",    lambda p: FINAL_CLASS_DIR / f"{p}_final_classes.csv"),
]

RUNNING_THRESHOLD_S = 120   # file modified in last 2 min → treat as running

# ── State ─────────────────────────────────────────────────────────────────────
_processes: dict[str, subprocess.Popen] = {}   # pid → process
_log_buffer: deque = deque(maxlen=300)          # recent console lines
_log_lock = threading.Lock()

def _tail_log_file():
    """Background thread: tail LOG_FILE into _log_buffer."""
    if not LOG_FILE.exists():
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        LOG_FILE.touch()
    with open(LOG_FILE, "r") as fh:
        fh.seek(0, 2)   # seek to end
        while True:
            line = fh.readline()
            if line:
                ts = datetime.now().strftime("%H:%M:%S")
                with _log_lock:
                    _log_buffer.append({"ts": ts, "text": line.rstrip()})
            else:
                time.sleep(0.3)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _discover_participants():
    """Find all participant IDs from GPS_DIR parquets."""
    pids = []
    if GPS_DIR.exists():
        for f in sorted(GPS_DIR.glob("*_gps_pipeline.parquet")):
            m = f.name.split("_gps_pipeline")[0]
            if m:
                pids.append(m)
    return pids

def _step_status(pid: str, step_fn) -> str:
    """Return 'done', 'running', or 'pending'."""
    try:
        out = step_fn(pid)
    except Exception:
        return "pending"
    if out is None or not Path(out).exists():
        return "pending"
    age = time.time() - Path(out).stat().st_mtime
    return "running" if age < RUNNING_THRESHOLD_S else "done"

def _participant_status(pid: str) -> dict:
    steps_status = []
    done_count = 0
    overall = "pending"
    for step_id, label, fn in STEPS:
        s = _step_status(pid, fn)
        steps_status.append({"id": step_id, "label": label, "status": s})
        if s == "done":
            done_count += 1
        if s == "running":
            overall = "running"
    if done_count == len(STEPS):
        overall = "done"
    elif overall != "running" and done_count > 0:
        overall = "running" if pid in _processes else "pending"

    pct = round(100 * done_count / len(STEPS))
    site = "cohort_b" if pid.upper().startswith("T") else "cohort_a"
    return {
        "pid":    pid,
        "site":   site,
        "steps":  steps_status,
        "done":   done_count,
        "total":  len(STEPS),
        "pct":    pct,
        "status": overall,
    }

def _system_metrics() -> dict:
    cpu   = psutil.cpu_percent(interval=0.1)
    ram   = psutil.virtual_memory()
    disk  = psutil.disk_usage(str(Path(os.environ.get("STOP_SIGN_BASE_DIR", "/"))))

    gpu_util = gpu_mem_used = gpu_mem_total = None
    if GPU_AVAILABLE:
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem  = pynvml.nvmlDeviceGetMemoryInfo(h)
            gpu_util      = util.gpu
            gpu_mem_used  = round(mem.used  / 1024**3, 1)
            gpu_mem_total = round(mem.total / 1024**3, 1)
        except Exception:
            pass

    return {
        "cpu_pct":        round(cpu, 1),
        "ram_used_gb":    round(ram.used  / 1024**3, 1),
        "ram_total_gb":   round(ram.total / 1024**3, 1),
        "disk_free_gb":   round(disk.free  / 1024**3, 1),
        "disk_total_gb":  round(disk.total / 1024**3, 1),
        "gpu_util":       gpu_util,
        "gpu_mem_used":   gpu_mem_used,
        "gpu_mem_total":  gpu_mem_total,
    }

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

@app.route("/")
def index():
    return Response(HTML, mimetype="text/html")

@app.route("/api/status")
def api_status():
    pids = _discover_participants()
    return jsonify({
        "participants": [_participant_status(p) for p in pids],
        "time": datetime.now().strftime("%H:%M:%S"),
    })

@app.route("/api/metrics")
def api_metrics():
    return jsonify(_system_metrics())

@app.route("/api/console")
def api_console():
    with _log_lock:
        lines = list(_log_buffer)
    return jsonify({"lines": lines[-100:]})

@app.route("/api/run", methods=["POST"])
def api_run():
    """Start test_one.sh for the given participant."""
    data    = request.json or {}
    pid     = data.get("pid", "").strip()
    if not pid:
        return jsonify({"error": "no pid"}), 400
    if pid in _processes and _processes[pid].poll() is None:
        return jsonify({"error": f"{pid} already running"}), 400

    script = REPO_DIR / "test_one.sh"
    if not script.exists():
        return jsonify({"error": "test_one.sh not found"}), 400

    base = os.environ.get("STOP_SIGN_BASE_DIR", ".")
    env  = {**os.environ, "STOP_SIGN_BASE_DIR": base}

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(LOG_FILE, "a")
    proc = subprocess.Popen(
        ["bash", str(script), pid],
        stdout=log_fh, stderr=log_fh,
        env=env, cwd=str(REPO_DIR),
    )
    _processes[pid] = proc
    with _log_lock:
        ts = datetime.now().strftime("%H:%M:%S")
        _log_buffer.append({"ts": ts, "text": f"[{pid}] ─── Pipeline start ───────────────────"})
    return jsonify({"ok": True, "pid": pid})

@app.route("/api/stop", methods=["POST"])
def api_stop():
    data = request.json or {}
    pid  = data.get("pid", "").strip()
    proc = _processes.get(pid)
    if proc and proc.poll() is None:
        proc.terminate()
        with _log_lock:
            ts = datetime.now().strftime("%H:%M:%S")
            _log_buffer.append({"ts": ts, "text": f"[{pid}] ─── Stopped by user ───────────────"})
        return jsonify({"ok": True})
    return jsonify({"error": "not running"}), 400

# ── Embedded HTML ─────────────────────────────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Pipeline Orchestrator</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#0d1117;color:#c9d1d9;font-family:'Cascadia Code','Fira Mono',monospace;font-size:13px}
  header{display:flex;align-items:center;justify-content:space-between;padding:10px 18px;
         border-bottom:1px solid #21262d;background:#161b22}
  header h1{font-size:15px;font-weight:600;color:#58a6ff;letter-spacing:.5px}
  #clock{color:#8b949e;font-size:12px}
  .metrics{display:flex;gap:10px;padding:12px 18px;background:#161b22;border-bottom:1px solid #21262d}
  .metric{background:#0d1117;border:1px solid #21262d;border-radius:6px;padding:8px 14px;min-width:130px}
  .metric .label{color:#8b949e;font-size:11px;margin-bottom:4px}
  .metric .value{font-size:18px;font-weight:700;color:#c9d1d9}
  .metric .bar{height:4px;border-radius:2px;margin-top:6px;background:#21262d}
  .metric .bar-fill{height:100%;border-radius:2px;transition:width .5s}
  .main{display:flex;height:calc(100vh - 110px)}
  .left{flex:1;overflow-y:auto;padding:12px 18px}
  .right{width:400px;border-left:1px solid #21262d;display:flex;flex-direction:column}
  table{width:100%;border-collapse:collapse}
  th{text-align:left;padding:6px 8px;color:#8b949e;font-size:11px;font-weight:500;
     border-bottom:1px solid #21262d;text-transform:uppercase;letter-spacing:.5px}
  tr:hover{background:#161b22}
  td{padding:6px 8px;border-bottom:1px solid #161b22;vertical-align:middle}
  .pid{color:#58a6ff;font-weight:600;font-size:13px}
  .site{color:#8b949e;font-size:11px}
  .progress-wrap{width:140px}
  .progress-bar{height:6px;background:#21262d;border-radius:3px;overflow:hidden}
  .progress-fill{height:100%;border-radius:3px;transition:width .5s;background:#1f6feb}
  .pct{font-size:11px;color:#8b949e;margin-top:2px}
  .status-badge{font-size:10px;padding:2px 8px;border-radius:10px;font-weight:600;text-transform:uppercase}
  .status-done{background:#0f3d22;color:#3fb950}
  .status-running{background:#1c2a1a;color:#56d364;animation:pulse 1.5s infinite}
  .status-pending{background:#161b22;color:#484f58}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.5}}
  .steps{display:flex;gap:3px;flex-wrap:wrap;max-width:320px}
  .step{width:20px;height:20px;border-radius:3px;display:flex;align-items:center;
        justify-content:center;font-size:10px;cursor:default;position:relative}
  .step:hover .tooltip{display:block}
  .tooltip{display:none;position:absolute;bottom:24px;left:50%;transform:translateX(-50%);
           background:#161b22;border:1px solid #21262d;padding:3px 8px;border-radius:4px;
           white-space:nowrap;font-size:10px;color:#c9d1d9;z-index:10}
  .step-done{background:#0f3d22;color:#3fb950}
  .step-running{background:#1c3a1a;color:#56d364;animation:pulse 1s infinite}
  .step-pending{background:#161b22;color:#484f58}
  .btn{padding:4px 10px;border-radius:4px;border:none;cursor:pointer;font-size:11px;font-weight:600}
  .btn-run{background:#1f6feb;color:#fff}
  .btn-run:hover{background:#388bfd}
  .btn-stop{background:#da3633;color:#fff}
  .btn-stop:hover{background:#f85149}
  .btn-run:disabled{background:#21262d;color:#484f58;cursor:not-allowed}
  .console-header{padding:8px 14px;border-bottom:1px solid #21262d;color:#8b949e;
                  font-size:11px;text-transform:uppercase;letter-spacing:.5px;background:#161b22}
  #console{flex:1;overflow-y:auto;padding:8px 12px;font-size:11px;line-height:1.6}
  .log-line{display:flex;gap:8px;padding:1px 0}
  .log-ts{color:#484f58;flex-shrink:0}
  .log-text{color:#c9d1d9;word-break:break-all}
  .log-text.start{color:#58a6ff}
  .log-text.error{color:#f85149}
  .log-text.done{color:#3fb950}
  #refresh-dot{display:inline-block;width:7px;height:7px;border-radius:50%;
               background:#3fb950;margin-right:5px;animation:pulse 2s infinite}
</style>
</head>
<body>
<header>
  <h1>⬡ Pipeline Orchestrator v1.0</h1>
  <div style="display:flex;align-items:center;gap:16px">
    <span><span id="refresh-dot"></span><span style="color:#8b949e;font-size:11px">auto-refresh 3s</span></span>
    <span id="clock" style="font-size:12px;color:#8b949e"></span>
  </div>
</header>

<div class="metrics" id="metrics">
  <div class="metric"><div class="label">CPU %</div><div class="value" id="m-cpu">—</div>
    <div class="bar"><div class="bar-fill" id="b-cpu" style="background:#1f6feb;width:0%"></div></div></div>
  <div class="metric"><div class="label">RAM used</div><div class="value" id="m-ram">—</div>
    <div class="bar"><div class="bar-fill" id="b-ram" style="background:#8957e5;width:0%"></div></div></div>
  <div class="metric"><div class="label">Disk free (output)</div><div class="value" id="m-disk">—</div>
    <div class="bar"><div class="bar-fill" id="b-disk" style="background:#d29922;width:0%"></div></div></div>
  <div class="metric"><div class="label">GPU util %</div><div class="value" id="m-gpu">—</div>
    <div class="bar"><div class="bar-fill" id="b-gpu" style="background:#238636;width:0%"></div></div></div>
  <div class="metric"><div class="label">GPU VRAM</div><div class="value" id="m-vram">—</div>
    <div class="bar"><div class="bar-fill" id="b-vram" style="background:#da3633;width:0%"></div></div></div>
</div>

<div class="main">
  <div class="left">
    <table>
      <thead>
        <tr>
          <th>ID</th><th>Site</th><th>Progress</th><th>Status</th>
          <th>Steps (hover for detail)</th><th></th>
        </tr>
      </thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
  <div class="right">
    <div class="console-header">Console</div>
    <div id="console"></div>
  </div>
</div>

<script>
let _prevLines = 0;

function statusClass(s){
  if(s==='done')    return 'status-done';
  if(s==='running') return 'status-running';
  return 'status-pending';
}
function stepClass(s){
  if(s==='done')    return 'step-done';
  if(s==='running') return 'step-running';
  return 'step-pending';
}
function stepIcon(s){
  if(s==='done')    return '✓';
  if(s==='running') return '▶';
  return '·';
}

async function refreshStatus(){
  try{
    const r = await fetch('/api/status');
    const d = await r.json();
    document.getElementById('clock').textContent = d.time;
    const tbody = document.getElementById('tbody');
    tbody.innerHTML = '';
    for(const p of d.participants){
      const tr = document.createElement('tr');
      const stepsHtml = p.steps.map(s=>
        `<div class="step ${stepClass(s.status)}">
           ${stepIcon(s.status)}
           <div class="tooltip">${s.id}: ${s.label}</div>
         </div>`
      ).join('');
      const isRunning = p.status === 'running';
      tr.innerHTML = `
        <td><span class="pid">${p.pid}</span></td>
        <td><span class="site">${p.site}</span></td>
        <td><div class="progress-wrap">
          <div class="progress-bar"><div class="progress-fill" style="width:${p.pct}%"></div></div>
          <div class="pct">${p.done}/${p.total} &nbsp;${p.pct}%</div>
        </div></td>
        <td><span class="status-badge ${statusClass(p.status)}">${p.status}</span></td>
        <td><div class="steps">${stepsHtml}</div></td>
        <td>
          ${isRunning
            ? `<button class="btn btn-stop" onclick="stopPid('${p.pid}')">Stop</button>`
            : `<button class="btn btn-run" onclick="runPid('${p.pid}')" ${p.status==='done'?'disabled':''}>Run</button>`
          }
        </td>`;
      tbody.appendChild(tr);
    }
  }catch(e){console.error(e)}
}

async function refreshMetrics(){
  try{
    const r = await fetch('/api/metrics');
    const m = await r.json();
    document.getElementById('m-cpu').textContent  = m.cpu_pct+'%';
    document.getElementById('b-cpu').style.width  = m.cpu_pct+'%';
    document.getElementById('m-ram').textContent  = m.ram_used_gb+'/'+m.ram_total_gb+'GB';
    document.getElementById('b-ram').style.width  = (100*m.ram_used_gb/m.ram_total_gb).toFixed(1)+'%';
    document.getElementById('m-disk').textContent = m.disk_free_gb+'GB';
    document.getElementById('b-disk').style.width = (100*(1-m.disk_free_gb/m.disk_total_gb)).toFixed(1)+'%';
    if(m.gpu_util!=null){
      document.getElementById('m-gpu').textContent  = m.gpu_util+'%';
      document.getElementById('b-gpu').style.width  = m.gpu_util+'%';
      document.getElementById('m-vram').textContent = m.gpu_mem_used+'/'+m.gpu_mem_total+'GB';
      document.getElementById('b-vram').style.width = (100*m.gpu_mem_used/m.gpu_mem_total).toFixed(1)+'%';
    } else {
      document.getElementById('m-gpu').textContent  = 'N/A';
      document.getElementById('m-vram').textContent = 'N/A';
    }
  }catch(e){console.error(e)}
}

async function refreshConsole(){
  try{
    const r = await fetch('/api/console');
    const d = await r.json();
    if(d.lines.length === _prevLines) return;
    _prevLines = d.lines.length;
    const el = document.getElementById('console');
    el.innerHTML = d.lines.map(l=>{
      const cls = l.text.includes('Pipeline start') ? 'start'
                : l.text.includes('ERROR') || l.text.includes('Traceback') ? 'error'
                : l.text.includes('Done') || l.text.includes('✓') || l.text.includes('Saved') ? 'done'
                : '';
      return `<div class="log-line"><span class="log-ts">${l.ts}</span><span class="log-text ${cls}">${escHtml(l.text)}</span></div>`;
    }).join('');
    el.scrollTop = el.scrollHeight;
  }catch(e){console.error(e)}
}

function escHtml(s){
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

async function runPid(pid){
  await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pid})});
  refreshStatus();
}

async function stopPid(pid){
  await fetch('/api/stop',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pid})});
  refreshStatus();
}

function tick(){
  const now = new Date();
  document.getElementById('clock').textContent =
    now.toLocaleTimeString('en-CA',{hour12:false});
}

refreshStatus(); refreshMetrics(); refreshConsole(); tick();
setInterval(refreshStatus,  3000);
setInterval(refreshMetrics, 3000);
setInterval(refreshConsole, 3000);
setInterval(tick, 1000);
</script>
</body>
</html>"""

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Start log tailer thread
    t = threading.Thread(target=_tail_log_file, daemon=True)
    t.start()

    import webbrowser, socket
    print(f"\n  Pipeline Orchestrator")
    print(f"  ─────────────────────────────────────────")
    print(f"  Dashboard: http://localhost:{PORT}")
    print(f"  Log file:  {LOG_FILE}")
    print(f"  Ctrl+C to stop\n")

    try:
        webbrowser.open(f"http://localhost:{PORT}")
    except Exception:
        pass

    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False)
