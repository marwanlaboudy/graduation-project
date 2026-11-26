"""
Real-Time Multimodal EMG + IMU Gesture Recognition Application.

- Single process owning /dev/cu.usbserial-0001 @ 921600 baud (no multi-process port conflicts)
- Synchronized 2000-sample rolling EMG + IMU windows
- Exact Colab training preprocessing & unchanged MultimodalGestureClassifier weights
- Prints predictions to terminal ONLY when the predicted gesture changes
- Serves a live browser dashboard at http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

from gesture_model import GestureInferenceEngine
from serial_decoder import DEFAULT_BAUD, DEFAULT_PORT, SerialStreamReader

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Live Gesture Recognition</title>
<style>
  :root {
    --bg: #0f1117;
    --card: #181c26;
    --border: #262c3a;
    --text: #eef1f7;
    --muted: #8b95a8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --accent: #38bdf8;
    --emg1: #38bdf8;
    --emg2: #f97316;
    --emg3: #22c55e;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    padding: 24px;
    max-width: 1120px;
    margin: 0 auto;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 20px;
    flex-wrap: wrap;
    gap: 12px;
  }
  h1 { font-size: 1.5rem; font-weight: 700; letter-spacing: -0.02em; }
  .header-right {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .btn {
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    background: #232a3b;
    color: var(--text);
    border: 1px solid #354059;
    cursor: pointer;
    transition: background 120ms ease, border-color 120ms ease;
  }
  .btn:hover { background: #2d364d; border-color: var(--accent); }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    background: #1f2430;
    border: 1px solid var(--border);
  }
  .dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--muted);
  }
  .pill.connected .dot { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .pill.buffering .dot { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  .pill.disconnected .dot { background: var(--red); }

  .hero {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px;
    display: grid;
    grid-template-columns: 1.1fr 1fr;
    gap: 28px;
    margin-bottom: 20px;
  }
  @media (max-width: 780px) { .hero { grid-template-columns: 1fr; } }

  .pred-main {
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  .pred-label {
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin-bottom: 8px;
  }
  .gesture-name {
    font-size: 3.1rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.05;
    color: var(--text);
  }
  .confidence-val {
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--accent);
    margin-top: 8px;
  }
  .sub-note {
    font-size: 0.85rem;
    color: var(--muted);
    margin-top: 8px;
  }
  .warning-banner {
    margin-top: 12px;
    padding: 8px 12px;
    border-radius: 8px;
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.35);
    color: #fcd34d;
    font-size: 0.82rem;
    display: none;
  }

  .probs { display: flex; flex-direction: column; gap: 10px; justify-content: center; }
  .prob-row { display: grid; grid-template-columns: 130px 1fr 52px; align-items: center; gap: 10px; font-size: 0.85rem; }
  .prob-name { color: var(--muted); font-weight: 600; }
  .prob-name.active { color: var(--text); }
  .bar-bg { height: 10px; background: #232836; border-radius: 6px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--accent); border-radius: 6px; transition: width 120ms ease; width: 0%; }
  .prob-pct { text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); }

  .section-title {
    font-size: 0.9rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--muted);
    margin-bottom: 12px;
    font-weight: 600;
  }

  .emg-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin-bottom: 16px;
  }
  @media (max-width: 820px) { .emg-grid { grid-template-columns: 1fr; } }

  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
  }
  .card-title { font-weight: 700; font-size: 0.95rem; }
  .live-badge {
    font-size: 0.75rem;
    font-weight: 700;
    padding: 2px 9px;
    border-radius: 999px;
    background: rgba(34, 197, 94, 0.14);
    color: var(--green);
  }
  .live-badge.off {
    background: rgba(239, 68, 68, 0.14);
    color: var(--red);
  }
  .live-badge.warn {
    background: rgba(245, 158, 11, 0.14);
    color: var(--amber);
  }
  canvas {
    width: 100%;
    height: 82px;
    display: block;
    background: #11141c;
    border-radius: 8px;
    border: 1px solid #202534;
  }
  .metrics-row {
    display: flex;
    justify-content: space-between;
    margin-top: 8px;
    font-size: 0.8rem;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }

  .imu-grid {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 10px;
    margin-top: 10px;
  }
  @media (max-width: 720px) { .imu-grid { grid-template-columns: repeat(3, 1fr); } }
  .imu-cell {
    background: #11141c;
    border: 1px solid #202534;
    border-radius: 10px;
    padding: 10px 12px;
  }
  .imu-axis { font-size: 0.72rem; color: var(--muted); font-weight: 600; }
  .imu-val { font-size: 1.05rem; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }

  .diag {
    margin-top: 16px;
    display: flex;
    flex-wrap: wrap;
    gap: 18px;
    font-size: 0.8rem;
    color: var(--muted);
    padding: 12px 16px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    font-variant-numeric: tabular-nums;
  }
  .diag strong { color: var(--text); }
</style>
</head>
<body>
  <header>
    <h1>Live Gesture Recognition</h1>
    <div class="header-right">
      <button id="cal-btn" class="btn" onclick="calibrateRest()">Calibrate REST</button>
      <div id="conn-pill" class="pill disconnected">
        <span class="dot"></span>
        <span id="conn-text">Connecting...</span>
      </div>
    </div>
  </header>

  <section class="hero">
    <div class="pred-main">
      <div class="pred-label">Predicted Gesture</div>
      <div id="gesture-name" class="gesture-name">WAITING...</div>
      <div id="confidence-val" class="confidence-val">--%</div>
      <div id="sub-note" class="sub-note">Waiting for 2000 synchronized samples...</div>
      <div id="warn-banner" class="warning-banner"></div>
    </div>
    <div id="probs-container" class="probs"></div>
  </section>

  <div class="section-title">Sensor Monitoring</div>
  <section class="emg-grid">
    <div class="card">
      <div class="card-head">
        <span class="card-title">EMG 1 (GPIO 34)</span>
        <span id="emg1-badge" class="live-badge off">Offline</span>
      </div>
      <canvas id="emg1-canvas" width="320" height="82"></canvas>
      <div class="metrics-row">
        <span>Raw ADC: <strong id="emg1-raw">--</strong></span>
        <span>Clean RMS: <strong id="emg1-rms">--</strong></span>
      </div>
    </div>
    <div class="card">
      <div class="card-head">
        <span class="card-title">EMG 2 (GPIO 35)</span>
        <span id="emg2-badge" class="live-badge off">Offline</span>
      </div>
      <canvas id="emg2-canvas" width="320" height="82"></canvas>
      <div class="metrics-row">
        <span>Raw ADC: <strong id="emg2-raw">--</strong></span>
        <span>Clean RMS: <strong id="emg2-rms">--</strong></span>
      </div>
    </div>
    <div class="card">
      <div class="card-head">
        <span class="card-title">EMG 3 (GPIO 32)</span>
        <span id="emg3-badge" class="live-badge off">Offline</span>
      </div>
      <canvas id="emg3-canvas" width="320" height="82"></canvas>
      <div class="metrics-row">
        <span>Raw ADC: <strong id="emg3-raw">--</strong></span>
        <span>Clean RMS: <strong id="emg3-rms">--</strong></span>
      </div>
    </div>
  </section>

  <section class="card">
    <div class="card-head">
      <span class="card-title">MPU6050 IMU (100 Hz)</span>
      <span id="imu-badge" class="live-badge off">Offline</span>
    </div>
    <div class="imu-grid">
      <div class="imu-cell"><div class="imu-axis">AX (m/s&sup2;)</div><div id="imu-0" class="imu-val">--</div></div>
      <div class="imu-cell"><div class="imu-axis">AY (m/s&sup2;)</div><div id="imu-1" class="imu-val">--</div></div>
      <div class="imu-cell"><div class="imu-axis">AZ (m/s&sup2;)</div><div id="imu-2" class="imu-val">--</div></div>
      <div class="imu-cell"><div class="imu-axis">GX (rad/s)</div><div id="imu-3" class="imu-val">--</div></div>
      <div class="imu-cell"><div class="imu-axis">GY (rad/s)</div><div id="imu-4" class="imu-val">--</div></div>
      <div class="imu-cell"><div class="imu-axis">GZ (rad/s)</div><div id="imu-5" class="imu-val">--</div></div>
    </div>
  </section>

  <footer class="diag">
    <span>Model: <strong id="d-model">--</strong></span>
    <span>REST Scale: <strong id="d-rest">--</strong></span>
    <span>Port: <strong id="d-port">--</strong></span>
    <span>EMG Rate: <strong id="d-emg-hz">0</strong> Hz</span>
    <span>IMU Rate: <strong id="d-imu-hz">0</strong> Hz</span>
    <span>Buffer: <strong id="d-buf">0 / 2000</strong></span>
    <span>Valid Packets: <strong id="d-valid">0</strong></span>
    <span>CRC Errors: <strong id="d-crc">0</strong></span>
    <span>Missing: <strong id="d-miss">0</strong></span>
    <span>Inference: <strong id="d-inf">--</strong> ms</span>
  </footer>

<script>
const CLASSES = ["REST", "FIST", "FIRST_FINGER", "SECOND_FINGER", "THIRD_FINGER", "FOURTH_FINGER"];
const COLORS = ["#38bdf8", "#f97316", "#22c55e"];

const probsEl = document.getElementById("probs-container");
CLASSES.forEach(cls => {
  const row = document.createElement("div");
  row.className = "prob-row";
  row.innerHTML = `
    <span class="prob-name" id="pname-${cls}">${cls}</span>
    <div class="bar-bg"><div class="bar-fill" id="pbar-${cls}"></div></div>
    <span class="prob-pct" id="ppct-${cls}">0.0%</span>
  `;
  probsEl.appendChild(row);
});

function drawWave(canvasId, values, color) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "#202534";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!values || values.length < 2) return;

  let min = values[0], max = values[0];
  for (let i = 1; i < values.length; i++) {
    if (values[i] < min) min = values[i];
    if (values[i] > max) max = values[i];
  }
  const span = Math.max(max - min, 200);
  const mid = (max + min) / 2;

  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let i = 0; i < values.length; i++) {
    const x = (i / (values.length - 1)) * w;
    const norm = (values[i] - mid) / (span * 0.6);
    const y = h / 2 - norm * (h * 0.42);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

async function calibrateRest() {
  const btn = document.getElementById("cal-btn");
  btn.disabled = true;
  btn.textContent = "Calibrating...";
  try {
    const res = await fetch("/api/calibrate-rest", { method: "POST" });
    const data = await res.json();
    if (data.ok) {
      btn.textContent = "REST Calibrated";
      setTimeout(() => { btn.textContent = "Calibrate REST"; btn.disabled = false; }, 1500);
    } else {
      btn.textContent = data.error || "Buffer not ready";
      setTimeout(() => { btn.textContent = "Calibrate REST"; btn.disabled = false; }, 2000);
    }
  } catch (err) {
    btn.textContent = "Calibrate REST";
    btn.disabled = false;
  }
}

async function poll() {
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    const data = await res.json();
    const s = data.serial;
    const p = data.prediction;

    const pill = document.getElementById("conn-pill");
    const connText = document.getElementById("conn-text");
    if (s.stream_active && s.buffer_samples >= s.window_size) {
      pill.className = "pill connected";
      connText.textContent = "Connected";
    } else if (s.connected) {
      pill.className = "pill buffering";
      connText.textContent = s.stream_active
        ? `Buffering (${s.buffer_samples}/${s.window_size})`
        : s.status_message;
    } else {
      pill.className = "pill disconnected";
      connText.textContent = s.status_message || "Disconnected";
    }

    const gestureEl = document.getElementById("gesture-name");
    const confEl = document.getElementById("confidence-val");
    const subNote = document.getElementById("sub-note");

    if (p && p.gesture) {
      gestureEl.textContent = p.gesture;
      confEl.textContent = `${p.confidence.toFixed(1)}%`;
      subNote.textContent = "Prediction confidence (live PyTorch inference)";
      CLASSES.forEach(cls => {
        const val = (p.probabilities && p.probabilities[cls]) || 0;
        document.getElementById(`pbar-${cls}`).style.width = `${val}%`;
        document.getElementById(`ppct-${cls}`).textContent = `${val.toFixed(1)}%`;
        document.getElementById(`pname-${cls}`).className =
          cls === p.gesture ? "prob-name active" : "prob-name";
      });
    } else {
      gestureEl.textContent = s.stream_active ? "BUFFERING..." : "WAITING...";
      confEl.textContent = "--%";
      subNote.textContent = s.stream_active
        ? `Collecting ${s.window_size} synchronized samples (${s.buffer_samples}/${s.window_size})`
        : "Waiting for valid 0xA5 0x5A packets from ESP32";
    }

    const warn = document.getElementById("warn-banner");
    const mInfo = data.model || {};
    if (s.connected && !s.stream_active && s.valid_packets === 0) {
      warn.style.display = "block";
      warn.textContent = "Serial port open, but no valid 0xA5 0x5A packets received. Check that gradproject.ino (921600 baud) is flashed on the ESP32.";
    } else if (s.stream_active && !s.imu_valid && !mInfo.emg_only) {
      warn.style.display = "block";
      warn.textContent = "MPU6050 IMU not detected — running with neutral zero-padded IMU features.";
    } else {
      warn.style.display = "none";
    }

    for (let ch = 0; ch < 3; ch++) {
      const badge = document.getElementById(`emg${ch+1}-badge`);
      badge.textContent = s.stream_active ? "Live" : "Offline";
      badge.className = s.stream_active ? "live-badge" : "live-badge off";
      document.getElementById(`emg${ch+1}-raw`).textContent = s.stream_active ? s.latest_emg[ch].toFixed(0) : "--";
      document.getElementById(`emg${ch+1}-rms`).textContent = (p && p.emg_rms) ? p.emg_rms[ch].toFixed(2) : "--";
      drawWave(`emg${ch+1}-canvas`, s.waveforms[ch], COLORS[ch]);
    }

    const imuBadge = document.getElementById("imu-badge");
    if (s.stream_active && s.imu_valid) {
      imuBadge.textContent = "Live";
      imuBadge.className = "live-badge";
    } else if (s.stream_active && !s.imu_valid) {
      imuBadge.textContent = "Not Found";
      imuBadge.className = "live-badge warn";
    } else {
      imuBadge.textContent = "Offline";
      imuBadge.className = "live-badge off";
    }

    for (let i = 0; i < 6; i++) {
      document.getElementById(`imu-${i}`).textContent = (s.stream_active && s.imu_valid)
        ? s.latest_imu[i].toFixed(3)
        : "--";
    }

    const m = data.model || {};
    document.getElementById("d-model").textContent = m.checkpoint || "--";
    document.getElementById("d-rest").textContent = m.rest_scale
      ? `[${m.rest_scale.map(v => v.toFixed(2)).join(", ")}]${m.rest_calibrated ? " (cal)" : " (default)"}`
      : "--";
    document.getElementById("d-port").textContent = `${s.port} @ ${s.baud}`;
    document.getElementById("d-emg-hz").textContent = s.emg_rate_hz.toFixed(1);
    document.getElementById("d-imu-hz").textContent = s.imu_rate_hz.toFixed(1);
    document.getElementById("d-buf").textContent = `${s.buffer_samples} / ${s.window_size}`;
    document.getElementById("d-valid").textContent = s.valid_packets;
    document.getElementById("d-crc").textContent = s.crc_errors;
    document.getElementById("d-miss").textContent = s.missing_packets;
    document.getElementById("d-inf").textContent = (p && p.inference_ms != null) ? p.inference_ms.toFixed(1) : "--";
  } catch (err) {
    // Keep polling
  }
}

setInterval(poll, 120);
poll();
</script>
</body>
</html>
"""


class LiveGestureApp:
    def __init__(
        self,
        port: str = DEFAULT_PORT,
        baud: int = DEFAULT_BAUD,
        inference_interval: float = 0.15,
    ) -> None:
        print("Loading trained MultimodalGestureClassifier...")
        self.engine = GestureInferenceEngine()
        print(
            f"Model ready on {self.engine.device} | "
            f"Window: {self.engine.window_size} | "
            f"Classes: {self.engine.label_names}"
        )

        self.reader = SerialStreamReader(
            port=port,
            baud=baud,
            window_size=self.engine.window_size,
        )
        self.inference_interval = inference_interval

        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest_prediction: Optional[Dict[str, Any]] = None
        self._last_printed_gesture: Optional[str] = None
        self._last_printed_status: Optional[str] = None
        self._inference_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.reader.start()
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="gesture-inference-worker",
            daemon=True,
        )
        self._inference_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._inference_thread is not None:
            self._inference_thread.join(timeout=2.0)
        self.reader.stop()

    def _inference_loop(self) -> None:
        while not self._stop_event.is_set():
            status = self.reader.get_status(waveform_points=10)
            status_key = (
                f"{status['connected']}:{status['stream_active']}:{status['status_message']}"
            )
            if status_key != self._last_printed_status:
                print(f"[Serial] {status['status_message']}", flush=True)
                self._last_printed_status = status_key

            if status["stream_active"]:
                window = self.reader.get_window()
                if window is not None:
                    raw_emg, phys_imu, imu_valid = window
                    t0 = time.perf_counter()
                    try:
                        pred = self.engine.predict(
                            raw_emg, phys_imu, imu_valid=imu_valid
                        )
                        pred["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                        pred["timestamp"] = time.time()

                        with self._state_lock:
                            self._latest_prediction = pred

                        # Print ONLY when the predicted gesture changes
                        if pred["gesture"] != self._last_printed_gesture:
                            print(
                                f"[Gesture] {pred['gesture']} ({pred['confidence']:.1f}%)",
                                flush=True,
                            )
                            self._last_printed_gesture = pred["gesture"]
                    except Exception as exc:
                        print(f"[Inference Error] {exc}", flush=True)
            else:
                with self._state_lock:
                    self._latest_prediction = None

            self._stop_event.wait(self.inference_interval)

    def calibrate_rest(self) -> Dict[str, Any]:
        window = self.reader.get_window()
        if window is None:
            return {"ok": False, "error": "Wait for 2000 samples first"}
        raw_emg, _, _ = window
        with self._state_lock:
            scales = self.engine.calibrate_rest(raw_emg)
        print(f"[Calibration] REST scales updated: {scales}", flush=True)
        return {"ok": True, "rest_scale": scales}

    def get_api_state(self) -> Dict[str, Any]:
        with self._state_lock:
            pred = dict(self._latest_prediction) if self._latest_prediction else None
            rest_scale = [round(float(v), 4) for v in self.engine.emg_rest_scale.ravel()]
            rest_calibrated = self.engine.rest_calibrated
        return {
            "serial": self.reader.get_status(waveform_points=200),
            "prediction": pred,
            "model": {
                "checkpoint": self.engine.checkpoint_name,
                "emg_normalization": self.engine.emg_normalization,
                "emg_only": self.engine.emg_only,
                "rest_scale": rest_scale,
                "rest_calibrated": rest_calibrated,
            },
        }


def make_handler(app: LiveGestureApp):
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path.startswith("/api/calibrate-rest"):
                result = app.calibrate_rest()
                body = json.dumps(result).encode("utf-8")
                self.send_response(200 if result.get("ok") else 409)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/api/state"):
                body = json.dumps(app.get_api_state()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy HTTP polling access logs
            return

    return DashboardHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Live EMG + IMU Gesture Recognition App")
    parser.add_argument("--port", default=DEFAULT_PORT, help="ESP32 serial port")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="Serial baud rate")
    parser.add_argument("--host", default="127.0.0.1", help="Dashboard bind host")
    parser.add_argument("--web-port", type=int, default=8765, help="Dashboard HTTP port")
    parser.add_argument(
        "--interval",
        type=float,
        default=0.15,
        help="Inference interval in seconds (default: 0.15)",
    )
    args = parser.parse_args()

    app = LiveGestureApp(
        port=args.port,
        baud=args.baud,
        inference_interval=args.interval,
    )
    app.start()

    server = ThreadingHTTPServer((args.host, args.web_port), make_handler(app))
    url = f"http://{args.host}:{args.web_port}"
    print(f"\nLive Gesture Dashboard running at: {url}")
    print("Press Ctrl+C to stop.\n", flush=True)

    def _shutdown(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
        app.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
