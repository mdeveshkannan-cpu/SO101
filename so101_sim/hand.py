"""Webcam hand tracking with MediaPipe Hand Landmarker (native Windows, no WSL, no ROS).

Runs in its own thread so the sim/arm loop never waits for the camera.
Gives HandObs (see teleop.py) for the first hand it sees, plus the annotated frame.

The model file (hand_landmarker.task, 7.8 MB) is downloaded once into model/.
"""

from __future__ import annotations

import math
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .teleop import HandObs

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "hand_landmarker.task"

WRIST, THUMB_TIP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 0, 4, 5, 9, 13, 17
TIPS = [8, 12, 16, 20]
PALM = [0, 5, 9, 13, 17]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def ensure_model(path: Path = MODEL_PATH) -> Path:
    if not path.exists():
        print(f"Downloading the hand model to {path} ...")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def palm_roll_3d(world: np.ndarray) -> float:
    """Doorknob rotation of the hand, from MediaPipe's 3D world landmarks (metres, hand-centred).

    Axis = wrist -> middle knuckle (roughly the forearm). The across-palm vector
    (index knuckle -> pinky knuckle) is measured around that axis, against the camera's
    viewing direction. Turning the hand like a doorknob changes this angle by the same
    amount, whichever way the palm faces. Works through 90 deg (palm edge-on), where the
    flat 2D angle would stop changing.
    """
    axis = world[MIDDLE_MCP] - world[WRIST]
    axis /= max(np.linalg.norm(axis), 1e-9)
    across = world[PINKY_MCP] - world[INDEX_MCP]
    across -= axis * (across @ axis)
    ref = np.array([0.0, 0.0, -1.0])          # towards the camera
    ref -= axis * (ref @ axis)
    if np.linalg.norm(ref) < 1e-6:             # pointing straight at the camera: use image x
        ref = np.array([1.0, 0.0, 0.0]) - axis * axis[0]
    return math.atan2(np.cross(ref, across) @ axis, ref @ across)


def landmarks_to_obs(pts: np.ndarray, t: float, width: int, height: int, score: float = 1.0,
                     world: np.ndarray | None = None) -> HandObs:
    """pts: (21, 2) normalised image coords, already mirrored. world: (21, 3) MediaPipe
    world landmarks, used for the wrist roll if given. Pure function, used in tests."""
    px = pts * np.array([width, height])
    palm_len = np.linalg.norm(px[MIDDLE_MCP] - px[WRIST])
    palm_wid = np.linalg.norm(px[INDEX_MCP] - px[PINKY_MCP])
    size = (palm_len + palm_wid) / 2 / width
    centre = pts[PALM].mean(axis=0)
    if world is not None:
        roll = palm_roll_3d(np.asarray(world, float))
    else:
        k = px[PINKY_MCP] - px[INDEX_MCP]
        roll = math.atan2(k[1], k[0])
    reach = np.mean([np.linalg.norm(px[i] - px[WRIST]) for i in TIPS + [THUMB_TIP]])
    openness = reach / max(palm_len, 1e-6)
    return HandObs(t, float(centre[0]), float(centre[1]), float(size), roll, float(openness), score)


def both_hands_up(hands, top=0.45) -> bool:
    """Two hands in view, both with the wrist in the upper part of the image and fingers pointing up."""
    if len(hands) < 2:
        return False
    for pts in hands[:2]:
        if pts[WRIST][1] > top + 0.15 or pts[MIDDLE_MCP][1] > top or pts[MIDDLE_MCP][1] > pts[WRIST][1]:
            return False
    return True


class HandTracker:
    """Background thread: camera -> MediaPipe -> latest HandObs."""

    def __init__(self, camera: int | str = 0, width: int = 640, height: int = 480, mirror: bool = True,
                 min_conf: float = 0.6):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

        self.mp = mp
        opts = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
            min_tracking_confidence=0.5)
        self.det = HandLandmarker.create_from_options(opts)
        backend = cv2.CAP_DSHOW if isinstance(camera, int) and hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(camera, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {camera!r}. Try --camera 1")
        self.mirror = mirror
        self.lock = threading.Lock()
        self.obs: HandObs | None = None
        self.frame = None
        self.fps = 0.0
        self._roll_prev = None
        self._prev_centre = None
        self._roll_unwrapped = 0.0
        self._run = True
        self._t0 = time.perf_counter()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        last = time.perf_counter()
        last_ms = -1
        while self._run:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if self.mirror:
                frame = cv2.flip(frame, 1)
            t = time.perf_counter() - self._t0
            ms = max(int(t * 1000), last_ms + 1)
            last_ms = ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            res = self.det.detect_for_video(img, ms)
            obs = None
            h, w = frame.shape[:2]
            if res.hand_landmarks:
                hands = [np.array([[p.x, p.y] for p in lm]) for lm in res.hand_landmarks]
                for pts in hands:
                    self._draw(frame, pts, w, h)
                # the hand that drives the arm: the one nearest to where the driving hand was
                centres = [pts[PALM].mean(axis=0) for pts in hands]
                if self._prev_centre is None:
                    j = int(np.argmax([np.linalg.norm(p[MIDDLE_MCP] - p[WRIST]) for p in hands]))
                else:
                    j = int(np.argmin([np.linalg.norm(c - self._prev_centre) for c in centres]))
                self._prev_centre = centres[j]
                pts = hands[j]
                score = res.handedness[j][0].score if res.handedness else 1.0
                world = None
                if res.hand_world_landmarks:
                    world = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[j]])
                obs = landmarks_to_obs(pts, t, w, h, score, world)
                obs.roll = self._unwrap(obs.roll)
                obs.n_hands = len(hands)
                obs.both_up = both_hands_up(hands)
                if obs.both_up:
                    cv2.putText(frame, "BOTH HANDS UP -> HOME", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 255, 255), 2)
            else:
                self._roll_prev = None
                self._prev_centre = None
            now = time.perf_counter()
            self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-3)
            last = now
            with self.lock:
                self.obs, self.frame = obs, frame

    def _unwrap(self, r):
        if self._roll_prev is None:
            self._roll_unwrapped = r
        else:
            d = (r - self._roll_prev + math.pi) % (2 * math.pi) - math.pi
            self._roll_unwrapped += d
        self._roll_prev = r
        return self._roll_unwrapped

    @staticmethod
    def _draw(frame, pts, w, h):
        p = (pts * [w, h]).astype(int)
        for a, b in BONES:
            cv2.line(frame, tuple(p[a]), tuple(p[b]), (0, 220, 0), 2)
        for q in p:
            cv2.circle(frame, tuple(q), 3, (0, 0, 255), -1)

    def latest(self):
        with self.lock:
            return self.obs, (None if self.frame is None else self.frame.copy())

    def close(self):
        self._run = False
        self.thread.join(timeout=1.0)
        self.cap.release()
        self.det.close()
