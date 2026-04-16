"""Capture webcam + suivi des mains (MediaPipe Tasks API + OpenCV).

MediaPipe ≥ 0.10.30 n'expose plus ``mediapipe.solutions`` : on utilise
``HandLandmarker`` (Tasks) + fichier ``hand_landmarker.task``.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Callable, List, Optional

import cv2
import numpy as np

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)


def resolve_hand_landmarker_model() -> Path:
    """
    Cherche le modèle .task (env, ./models/, dossier du projet, ~) ou le télécharge.
    """
    env = os.environ.get("M3AK_HAND_MODEL")
    if env:
        p = Path(env).expanduser()
        if p.is_file():
            return p

    base = Path(__file__).resolve().parent
    candidates = [
        base / "models" / "hand_landmarker.task",
        base / "hand_landmarker.task",
        Path.home() / "hand_landmarker.task",
    ]
    for p in candidates:
        if p.is_file() and p.stat().st_size > 10_000:
            return p

    dest = base / "models" / "hand_landmarker.task"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(HAND_MODEL_URL, dest)
    except Exception as e:
        raise RuntimeError(
            f"Téléchargement du modèle MediaPipe impossible ({e}). "
            f"Télécharge manuellement :\n  {HAND_MODEL_URL}\n"
            f"puis enregistre sous : {dest}\n"
            "ou définis M3AK_HAND_MODEL=chemin/vers/hand_landmarker.task"
        ) from e
    return dest


def annotate_frame_tasks(
    rgb: np.ndarray,
    hand_landmarks_list: List,
    connections: list,
    pro_visual: bool = True,
) -> np.ndarray:
    """Dessine les mains à partir des landmarks Tasks (coordonnées normalisées)."""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    alpha, beta = (0.88, 18) if pro_visual else (0.95, 10)
    bgr = cv2.convertScaleAbs(bgr, alpha=alpha, beta=beta)

    if not hand_landmarks_list:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    line_bgr = (200, 120, 255) if pro_visual else (80, 170, 255)
    line_t = 2 if pro_visual else 1

    for hand in hand_landmarks_list:
        pts: list[tuple[int, int]] = []
        for lm in hand:
            pts.append((int(lm.x * w), int(lm.y * h)))

        for c in connections:
            cv2.line(bgr, pts[c.start], pts[c.end], line_bgr, line_t, cv2.LINE_AA)

        r_in, r_out = (5, 7) if pro_visual else (3, 5)
        for x, y in pts:
            cv2.circle(bgr, (x, y), r_in, (255, 255, 255), -1, cv2.LINE_AA)
            if pro_visual:
                cv2.circle(bgr, (x, y), r_out, (66, 140, 255), 1, cv2.LINE_AA)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class CameraHandsWorker(threading.Thread):
    """Thread : frames RGB redimensionnées (MediaPipe Tasks + OpenCV)."""

    def __init__(
        self,
        frame_queue: Queue,
        width: int = 360,
        height: int = 202,
        camera_index: int = 0,
        on_error: Optional[Callable[[str], None]] = None,
        pro_visual: bool = True,
        model_complexity: int = 1,
    ):
        super().__init__(daemon=True)
        self.frame_queue = frame_queue
        self.width = width
        self.height = height
        self.camera_index = camera_index
        self.on_error = on_error
        self.pro_visual = pro_visual
        self.model_complexity = model_complexity
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        try:
            model_path = resolve_hand_landmarker_model()
        except Exception as e:
            if self.on_error:
                self.on_error(str(e))
            return

        try:
            from mediapipe.tasks.python.core import base_options
            from mediapipe.tasks.python.vision import hand_landmarker as hl
            from mediapipe.tasks.python.vision.core import image as mp_image
            from mediapipe.tasks.python.vision.core import vision_task_running_mode
        except Exception as e:
            if self.on_error:
                self.on_error(f"Import MediaPipe Tasks : {e}")
            return

        options = hl.HandLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision_task_running_mode.VisionTaskRunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )

        try:
            landmarker = hl.HandLandmarker.create_from_options(options)
        except Exception as e:
            if self.on_error:
                self.on_error(f"HandLandmarker : {e}")
            return

        connections = hl.HandLandmarksConnections.HAND_CONNECTIONS

        if sys.platform == "win32":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            landmarker.close()
            if self.on_error:
                self.on_error(f"Caméra {self.camera_index} introuvable")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

        ts_ms = 0
        try:
            while not self._stop.is_set():
                ok, bgr = cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue

                bgr = cv2.flip(bgr, 1)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)

                mp_img = mp_image.Image(mp_image.ImageFormat.SRGB, rgb_u8)
                ts_ms += 33
                result = landmarker.detect_for_video(mp_img, ts_ms)

                annotated = annotate_frame_tasks(
                    rgb,
                    result.hand_landmarks,
                    connections,
                    pro_visual=self.pro_visual,
                )

                small = cv2.resize(
                    annotated, (self.width, self.height), interpolation=cv2.INTER_AREA
                )

                try:
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except Empty:
                            pass
                    self.frame_queue.put_nowait(small)
                except Full:
                    pass

                time.sleep(0.02)
        finally:
            landmarker.close()
            cap.release()
