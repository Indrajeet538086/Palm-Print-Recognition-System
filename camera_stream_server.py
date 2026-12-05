"""Streams the Windows webcam as MJPEG so WSL apps can read it.

Listens ONLY on the WSL virtual-network adapter address (not on the LAN).
Usage (Windows):  python camera_stream_server.py [camera_index] [port]
WSL reads:        http://<windows-host-ip-seen-from-WSL>:8554/
"""
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

CAM_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8554


def wsl_adapter_ip():
    """IPv4 address of the 'vEthernet (WSL...)' adapter, which WSL sees as its host."""
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -like 'vEthernet (WSL*' }"
         " | Select-Object -First 1 -ExpandProperty IPAddress)"],
        capture_output=True, text=True).stdout.strip()
    return out or "127.0.0.1"


latest_jpeg = None
lock = threading.Lock()
clients = 0                     # number of apps currently reading the stream
last_client_time = time.time()  # when the stream was last in use
had_client = False
START_GRACE = 300               # seconds to wait for the first app to connect
IDLE_EXIT = 15                  # seconds without any app before the server quits


def capture_loop():
    """Camera is open ONLY while at least one app is connected (so the camera light goes off)."""
    global latest_jpeg
    cap = None
    while True:
        with lock:
            active = clients > 0
        if active and cap is None:
            cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        elif not active and cap is not None:
            cap.release()
            cap = None
            with lock:
                latest_jpeg = None
        if cap is None:
            time.sleep(0.1)
            continue
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            with lock:
                latest_jpeg = buf.tobytes()
        time.sleep(0.01)


def watchdog():
    """Quit the whole server once the app is gone, so nothing keeps running in the background."""
    import os
    while True:
        time.sleep(1)
        with lock:
            idle = time.time() - last_client_time
            limit = IDLE_EXIT if had_client else START_GRACE
            busy = clients > 0
        if not busy and idle > limit:
            os._exit(0)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        global clients, had_client, last_client_time
        with lock:
            clients += 1
            had_client = True
        try:
            self._stream()
        finally:
            with lock:
                clients -= 1
                last_client_time = time.time()

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            while True:
                with lock:
                    jpg = latest_jpeg
                if jpg is None:
                    time.sleep(0.05)
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


if __name__ == "__main__":
    host = wsl_adapter_ip()
    threading.Thread(target=capture_loop, daemon=True).start()
    threading.Thread(target=watchdog, daemon=True).start()
    print(f"Streaming camera {CAM_INDEX} at http://{host}:{PORT}/  (WSL adapter only)", flush=True)
    ThreadingHTTPServer((host, PORT), Handler).serve_forever()
