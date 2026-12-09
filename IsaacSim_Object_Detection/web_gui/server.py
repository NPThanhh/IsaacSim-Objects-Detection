#!/usr/bin/env python3
"""Web GUI: manage ROS 2 nodes (RT-DETR, Sorter, Franka Arm) and stream cameras."""

from collections import deque
import glob
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import mimetypes
import os
import queue
import shlex
import signal
from socketserver import ThreadingMixIn
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse

try:
    import cv2
    import numpy as np
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import String

    HAS_ROS = True
except Exception as exc:
    HAS_ROS = False
    print(f"[web] Không có rclpy/cv2 -> tắt xem camera: {exc}")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(BASE_DIR)
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
PKG_DIR = os.path.join(BASE_DIR, "ros2_ws", "src", "isaac_conveyor_sorter", "isaac_conveyor_sorter")
WS_SETUP = os.path.join(BASE_DIR, "ros2_ws", "install", "setup.bash")
VLA_RAW_DIR = os.path.join(REPO_ROOT, "vla_raw_npz")


def discover_checkpoints() -> list[dict[str, str]]:
    """Scan PickAndPlaceRL rsl_rl logs and return the latest 3 checkpoints per experiment."""
    def _iter_num(p: str) -> int:
        stem = os.path.splitext(os.path.basename(p))[0]
        digits = "".join(ch for ch in stem if ch.isdigit())
        return int(digits) if digits else -1

    pattern = os.path.join(REPO_ROOT, "PickAndPlaceRL", "logs", "rsl_rl", "*", "*", "model_*.pt")
    paths = sorted(glob.glob(pattern), key=lambda p: ("dynamic_conveyor" not in p, os.path.dirname(p), _iter_num(p)))
    by_exp: dict[str, list[dict[str, str]]] = {}
    for p in paths:
        parts = p.split(os.sep)
        label = " / ".join(parts[-3:]) if len(parts) >= 3 else os.path.basename(p)
        exp = parts[-3] if len(parts) >= 3 else "other"
        by_exp.setdefault(exp, []).append({"path": p, "label": label})

    compact = []
    # Prioritize dynamic_conveyor checkpoints at the top of the UI dropdown
    for exp in sorted(by_exp.keys(), key=lambda e: ("dynamic_conveyor" not in e, e)):
        compact.extend(by_exp[exp][-3:][::-1])
    return compact


CHECKPOINTS = discover_checkpoints()
FRANKA_CFG = {
    "checkpoint": CHECKPOINTS[0]["path"] if CHECKPOINTS else "",
    "record": False,
}

NODES = {
    "rtdetr": {"name": "RT-DETR Detector", "script": os.path.join(PKG_DIR, "rt_detr_node.py")},
    "sorter": {"name": "Sorter Controller", "script": os.path.join(PKG_DIR, "sorter_controller.py")},
    "franka": {
        "name": "Franka Arm (RL)",
        "script": os.path.join(BASE_DIR, "scripts", "franka_rl_dynamic_controller.py"),
    },
}
for n in NODES.values():
    n.update(proc=None, start=None, auto_restart=True, _restart_count=0, _last_exit=0.0)

MAX_RESTART = 5
RESTART_COOLDOWN = 3.0
RESTART_RESET = 60.0

# ── Logs ────────────────────────────────────────────────────
log_history = deque(maxlen=300)
log_subs = []
log_lock = threading.Lock()


def log(source, text):
    if not text.strip():
        return
    entry = {"time": time.strftime("%H:%M:%S"), "source": source, "text": text}
    with log_lock:
        log_history.append(entry)
        for q in list(log_subs):
            try:
                q.put_nowait(entry)
            except queue.Full:
                log_subs.remove(q)


# ── ROS bridge ──────────────────────────────────────────────
class Bridge:
    """Thread-safe ROS 2 state & MJPEG buffer shared across Web UI HTTP handlers."""

    MIN_CONF, CONFIRM, GAP = 0.6, 3, 5
    CAM_TOPICS = {
        "detection": "/detection/image",
        "table": "/franka/table_cam/rgb",
        "wrist": "/franka/wrist_cam/rgb",
    }

    def __init__(self):
        self.cond = threading.Condition()
        self.streams = {k: {"jpeg": None, "t": 0.0, "fps": 0.0} for k in self.CAM_TOPICS}
        self.det = {"class": "none", "confidence": 0.0}
        self.det_t = 0.0
        self.angle = 0.0
        self.counts = {}
        self.events = deque(maxlen=12)
        self._cand, self._n, self._none, self._armed = None, 0, 0, True

    def on_cam(self, cam_key: str, msg):
        now = time.time()
        st = self.streams[cam_key]
        if now - st["t"] < 0.05:
            return
        try:
            enc = msg.encoding.lower()
            ch = 4 if ("rgba" in enc or "bgra" in enc) else 3
            img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, ch)[:, :, :3]
            if "rgb" in enc:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                return
        except Exception:
            return
        if st["t"]:
            st["fps"] = 0.9 * st["fps"] + 0.1 / max(now - st["t"], 0.001)
        st["t"] = now
        with self.cond:
            st["jpeg"] = buf.tobytes()
            self.cond.notify_all()

    def on_det(self, msg):
        try:
            det = json.loads(msg.data)
        except Exception:
            return
        self.det, self.det_t = det, time.time()
        cls, conf = det.get("class", "none"), det.get("confidence", 0.0)

        if cls == "none" or conf < self.MIN_CONF:
            self._cand, self._n = None, 0
            self._none += 1
            if self._none >= self.GAP:
                self._armed = True
            return
        self._none = 0
        if not self._armed:
            return
        self._n = self._n + 1 if cls == self._cand else 1
        self._cand = cls
        if self._n >= self.CONFIRM:
            self.counts[cls] = self.counts.get(cls, 0) + 1
            self.events.appendleft({"time": time.strftime("%H:%M:%S"), "class": cls, "confidence": round(conf, 2)})
            self._armed, self._cand, self._n = False, None, 0

    def on_angle(self, msg):
        if msg.position:
            self.angle = float(msg.position[0])

    def snapshot(self, cam_key: str = "detection"):
        now = time.time()
        st = self.streams.get(cam_key, self.streams["detection"])
        npz_count = len(glob.glob(os.path.join(VLA_RAW_DIR, "ep_*.npz"))) if os.path.isdir(VLA_RAW_DIR) else 0
        return {
            "ros": HAS_ROS,
            "frame_age": round(now - st["t"], 1) if st["t"] else None,
            "fps": round(st["fps"], 1),
            "det": {"class": self.det.get("class", "none"), "confidence": self.det.get("confidence", 0.0)},
            "det_age": round(now - self.det_t, 1) if self.det_t else None,
            "angle": self.angle,
            "counts": self.counts,
            "events": list(self.events),
            "franka": {**FRANKA_CFG, "npz_count": npz_count},
        }


bridge = Bridge()


def start_bridge():
    if not HAS_ROS:
        return

    def spin():
        rclpy.init()
        node = Node("web_gui_bridge")
        for cam_key, topic in Bridge.CAM_TOPICS.items():
            node.create_subscription(Image, topic, lambda m, k=cam_key: bridge.on_cam(k, m), 1)
        node.create_subscription(String, "/detection/result", bridge.on_det, 10)
        node.create_subscription(JointState, "/sorter/joint_command", bridge.on_angle, 10)
        rclpy.spin(node)

    threading.Thread(target=spin, daemon=True).start()


# ── Node process management ─────────────────────────────────
def python_exec():
    conda = os.path.expanduser("~/miniconda3/envs/env_rtdetr/bin/python3")
    return conda if os.path.exists(conda) else sys.executable


def is_running(key):
    p = NODES[key]["proc"]
    return p is not None and p.poll() is None


def _extra_args_for(key: str) -> str:
    if key != "franka":
        return ""
    args = []
    if FRANKA_CFG["checkpoint"]:
        args += ["--checkpoint", shlex.quote(FRANKA_CFG["checkpoint"])]
    if FRANKA_CFG["record"]:
        args += ["--record-dir", shlex.quote(VLA_RAW_DIR), "--target-color", "random"]
    return (" " + " ".join(args)) if args else ""


def launch(key):
    if is_running(key):
        return False, "Node đang chạy"
    node = NODES[key]
    setup = [f"source {s}" for s in ("/opt/ros/jazzy/setup.bash", WS_SETUP) if os.path.exists(s)]
    cmd = " && ".join(setup + [f"exec {python_exec()} -u {shlex.quote(node['script'])}{_extra_args_for(key)}"])
    log(key, f"[SYSTEM] Starting {node['name']}...")
    proc = subprocess.Popen(
        ["bash", "-c", cmd],
        cwd=BASE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        preexec_fn=os.setsid,
    )
    node["proc"], node["start"] = proc, time.time()

    def pump():
        for line in proc.stdout:
            log(key, line.rstrip())
        code = proc.wait()
        log(key, f"[SYSTEM] Node exited (code {code})")
        uptime = time.time() - node["start"] if node["start"] else 0
        if uptime > RESTART_RESET:
            node["_restart_count"] = 0
        node["_last_exit"] = time.time()
        if node["auto_restart"] and code != 0:
            node["_restart_count"] += 1
            if node["_restart_count"] <= MAX_RESTART:
                log(key, f"[SYSTEM] Auto-restart #{node['_restart_count']} in {RESTART_COOLDOWN}s...")
                time.sleep(RESTART_COOLDOWN)
                launch(key)
            else:
                log(key, f"[SYSTEM] Quá {MAX_RESTART} lần restart liên tục, dừng auto-restart.")

    threading.Thread(target=pump, daemon=True).start()
    return True, "Started"


def stop(key):
    if not is_running(key):
        return True, "Node không chạy"
    node = NODES[key]
    node["auto_restart"] = False
    log(key, f"[SYSTEM] Stopping {node['name']}...")
    try:
        os.killpg(os.getpgid(node["proc"].pid), signal.SIGINT)
        node["proc"].wait(timeout=4)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        try:
            os.killpg(os.getpgid(node["proc"].pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
    return True, "Stopped"


def status():
    out = {}
    for key, n in NODES.items():
        run = is_running(key)
        out[key] = {
            "name": n["name"],
            "running": run,
            "pid": n["proc"].pid if run else None,
            "uptime": int(time.time() - n["start"]) if run and n["start"] else 0,
            "auto_restart": n["auto_restart"],
            "restart_count": n["_restart_count"],
        }
    return out


# ── HTTP ────────────────────────────────────────────────────
class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length).decode()) if length > 0 else {}

    def do_GET(self):
        parsed = urlparse(self.path)
        path, qs = parsed.path, parse_qs(parsed.query)
        cam = qs.get("cam", ["detection"])[0]
        if cam not in Bridge.CAM_TOPICS:
            cam = "detection"

        if path == "/api/state":
            return self.send_json({**bridge.snapshot(cam), "nodes": status()})
        if path == "/api/checkpoints":
            global CHECKPOINTS
            CHECKPOINTS = discover_checkpoints()
            return self.send_json({"checkpoints": CHECKPOINTS, "current": FRANKA_CFG})
        if path == "/api/stream":
            return self.stream_video(cam)
        if path == "/api/logs/stream":
            return self.stream_logs()

        rel = "index.html" if path == "/" else path.lstrip("/")
        file = os.path.normpath(os.path.join(STATIC_DIR, rel))
        if not file.startswith(STATIC_DIR) or not os.path.isfile(file):
            return self.send_json({"error": "Not Found"}, 404)
        with open(file, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(file)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def stream_video(self, cam_key: str):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        last = None
        try:
            while True:
                with bridge.cond:
                    bridge.cond.wait(timeout=1.0)
                    jpeg = bridge.streams[cam_key]["jpeg"]
                if jpeg is None or jpeg is last:
                    continue
                last = jpeg
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg) + jpeg + b"\r\n"
                )
        except (BrokenPipeError, ConnectionResetError):
            pass

    def stream_logs(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        q = queue.Queue(maxsize=200)
        with log_lock:
            history = list(log_history)[-100:]
            log_subs.append(q)
        try:
            for entry in history:
                self.wfile.write(f"data: {json.dumps(entry)}\n\n".encode())
            while True:
                try:
                    self.wfile.write(f"data: {json.dumps(q.get(timeout=15))}\n\n".encode())
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with log_lock:
                if q in log_subs:
                    log_subs.remove(q)

    def do_POST(self):
        parts = self.path.strip("/").split("/")
        if parts == ["api", "franka", "config"]:
            payload = self.read_json()
            if "checkpoint" in payload and os.path.isfile(str(payload["checkpoint"])):
                FRANKA_CFG["checkpoint"] = str(payload["checkpoint"])
            if "record" in payload:
                FRANKA_CFG["record"] = bool(payload["record"])
            if is_running("franka"):
                stop("franka")
                time.sleep(0.4)
                NODES["franka"]["auto_restart"] = True
                NODES["franka"]["_restart_count"] = 0
                launch("franka")
            return self.send_json({"success": True, "config": FRANKA_CFG})

        if parts[:2] == ["api", "node"] and len(parts) == 4 and parts[2] in NODES:
            key, action = parts[2], parts[3]
            if action == "restart":
                stop(key)
                time.sleep(0.4)
                NODES[key]["auto_restart"] = True
                NODES[key]["_restart_count"] = 0
                ok, msg = launch(key)
            elif action == "start":
                NODES[key]["auto_restart"] = True
                NODES[key]["_restart_count"] = 0
                ok, msg = launch(key)
            elif action == "stop":
                ok, msg = stop(key)
            else:
                return self.send_json({"success": False, "error": "Invalid action"}, 400)
            return self.send_json({"success": ok, "message": msg})

        if parts[:2] == ["api", "all"] and len(parts) == 3 and parts[2] in ("start", "stop"):
            for key in NODES:
                if parts[2] == "start":
                    NODES[key]["auto_restart"] = True
                    NODES[key]["_restart_count"] = 0
                    launch(key)
                else:
                    stop(key)
                time.sleep(0.3)
            return self.send_json({"success": True})

        if parts == ["api", "logs", "clear"]:
            with log_lock:
                log_history.clear()
            return self.send_json({"success": True})
        if parts == ["api", "counts", "reset"]:
            bridge.counts.clear()
            bridge.events.clear()
            return self.send_json({"success": True})
        self.send_json({"error": "Unknown endpoint"}, 404)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    start_bridge()
    print(f"Web GUI: http://localhost:{port}  (ROS bridge: {'on' if HAS_ROS else 'off'})")
    try:
        Server(("0.0.0.0", port), Handler).serve_forever()
    except KeyboardInterrupt:
        for key in NODES:
            stop(key)
