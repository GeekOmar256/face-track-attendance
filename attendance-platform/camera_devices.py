"""List candidate cameras for the local settings page without taking Pi camera ownership."""
import platform
from pathlib import Path

import cv2

from vision import Camera


def discover_cameras(probe_desktop=True):
    cameras = []
    if platform.system() == "Linux":
        try:
            from picamera2 import Picamera2
            for position, info in enumerate(Picamera2.global_camera_info()):
                if "/usb" in str(info.get("Id", "")).lower():
                    continue
                index = int(info.get("Num", position))
                if 0 <= index <= 20:
                    cameras.append({"kind": "pi", "index": index,
                                    "label": f"Pi camera {index} — {info.get('Model', 'sensor')}",
                                    "verified": False})
        except (ImportError, OSError, RuntimeError, ValueError):
            pass
        for index in Camera.usb_indexes():
            if 0 <= index <= 20:
                name = Path(f"/sys/class/video4linux/video{index}/name")
                try:
                    label = name.read_text().strip()
                except OSError:
                    label = "USB camera"
                cameras.append({"kind": "usb", "index": index,
                                "label": f"USB /dev/video{index} — {label}", "verified": False})
    elif probe_desktop:
        for index in range(4):
            camera = cv2.VideoCapture(index)
            try:
                if camera.isOpened():
                    ok, frame = camera.read()
                    if ok and frame is not None and frame.size:
                        cameras.append({"kind": "usb", "index": index,
                                        "label": f"Webcam {index}", "verified": True})
            finally:
                camera.release()
    return cameras
