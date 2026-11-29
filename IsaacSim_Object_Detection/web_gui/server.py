#!/usr/bin/env python3
"""Web GUI: manage ROS 2 nodes (RT-DETR, Sorter) and display real-time detections."""

import json
import mimetypes
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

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
    print(f"[web] Không có rclpy/cv2 -> tắt xem detection: {exc}")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
PKG_DIR = os.path.join(BASE_DIR, "ros2_ws", "src", "isaac_conveyor_sorter", "isaac_conveyor_sorter")
WS_SETUP = os.path.join(BASE_DIR, "ros2_ws", "install", "setup.bash")

NODES = {
    "rtdetr": {"name": "RT-DETR Detector", "script": os.path.join(PKG_DIR, "rt_detr_node.py")},
    "sorter": {"name": "Sorter Controller", "script": os.path.join(PKG_DIR, "sorter_controller.py")},
}
for n in NODES.values():
    n.update(proc=None, start=None, auto_restart=True, _restart_count=0, _last_exit=0.0)

MAX_RESTART = 5          # max consecutive auto-restarts
RESTART_COOLDOWN = 3.0   # wait time before restarting (s)
RESTART_RESET = 60.0     # reset restart counter if node stays alive > 60s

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
    MIN_CONF, CONFIRM, GAP = 0.6, 3, 5

    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg = None
        self.frame_t = 0.0
        self.fps = 0.0
        self.det = {"class": "none", "confidence": 0.0}
        self.det_t = 0.0
        self.angle = 0.0
        self.counts = {}
        self.events = deque(maxlen=12)
        self._cand, self._n, self._none, self._armed = None, 0, 0, True

    def on_image(self, msg):
        now = time.time()
        if now - self.frame_t < 0.05:
            return
        try:
            img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                return
        except Exception:
            return
        if self.frame_t:
            self.fps = 0.9 * self.fps + 0.1 / max(now - self.frame_t, 0.001)
        self.frame_t = now
        with self.cond:
            self.jpeg = buf.tobytes()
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
        try:
            self.angle = msg.position[0]
        except Exception:
            pass

    def snapshot(self):
        now = time.time()
        return {
            "ros": HAS_ROS,
            "frame_age": round(now - self.frame_t, 1) if self.frame_t else None,
            "fps": round(self.fps, 1),
            "det": {"class": self.det.get("class", "none"), "confidence": self.det.get("confidence", 0.0)},
            "det_age": round(now - self.det_t, 1) if self.det_t else None,
            "angle": self.angle,
            "counts": self.counts,
            "events": list(self.events),
        }


bridge = Bridge()


def start_bridge():
    if not HAS_ROS:
        return

    def spin():
        rclpy.init()
        node = Node("web_gui_bridge")
        node.create_subscription(Image, "/detection/image", bridge.on_image, 1)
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


def launch(key):
    if is_running(key):
        return False, "Node đang chạy"
    node = NODES[key]
    setup = [f"source {s}" for s in ("/opt/ros/jazzy/setup.bash", WS_SETUP) if os.path.exists(s)]
    cmd = " && ".join(setup + [f"exec {python_exec()} -u {node['script']}"])
    log(key, f"[SYSTEM] Starting {node['name']}...")
    proc = subprocess.Popen(
        ["bash", "-c", cmd], cwd=BASE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, preexec_fn=os.setsid,
    )
    node["proc"], node["start"] = proc, time.time()

    def pump():
        for line in proc.stdout:
            log(key, line.rstrip())
        code = proc.wait()
        log(key, f"[SYSTEM] Node exited (code {code})")
        # Auto-restart logic
        uptime = time.time() - node["start"] if node["start"] else 0
        if uptime > RESTART_RESET:
            node["_restart_count"] = 0  # node stayed alive long enough -> reset counter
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
    node["auto_restart"] = False  # disable auto-restart when user explicitly stops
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
            "name": n["name"], "running": run,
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

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/state":
            return self.send_json({**bridge.snapshot(), "nodes": status()})
        if path == "/api/stream":
            return self.stream_video()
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

    def stream_video(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        last = None
        try:
            while True:
                with bridge.cond:
                    bridge.cond.wait(timeout=1.0)
                    jpeg = bridge.jpeg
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
