"""What the camera on the gripper sees, with aiming help drawn on top.

Sim: renders MuJoCo's "wrist_cam" (on the printed camera mount, the same place the
Raspberry Pi camera goes). Later the same overlay can be drawn on the real Pi camera image.

Overlay:
  * green cross   = the grip point (where the jaws close): put it on the block
  * height        = how high the grip point is above the table
  * gripper state = OPEN / CLOSED, and HOLDING when the jaws stalled on something
"""

from __future__ import annotations

import math

import cv2
import mujoco
import numpy as np


class WristCam:
    def __init__(self, m: mujoco.MjModel, width=480, height=360, camera="wrist_cam"):
        self.m = m
        self.w, self.h = width, height
        self.cam_id = m.camera(camera).id
        self.site = m.site("gripperframe").id
        self.grip_q = m.jnt_qposadr[m.joint("gripper").id]
        self.r = mujoco.Renderer(m, height, width)
        self.fovy = m.cam_fovy[self.cam_id]

    def project(self, d, p):
        """World point -> pixel (x, y), or None when behind the camera."""
        pos = d.cam_xpos[self.cam_id]
        R = d.cam_xmat[self.cam_id].reshape(3, 3)       # columns: cam x (right), y (up), z (backwards)
        rel = R.T @ (np.asarray(p) - pos)
        if rel[2] >= -1e-4:
            return None
        f = (self.h / 2) / math.tan(math.radians(self.fovy) / 2)
        return int(self.w / 2 + f * rel[0] / -rel[2]), int(self.h / 2 - f * rel[1] / -rel[2])

    def render(self, d, closed_cmd: bool | None = None, closed_q: float = -0.1):
        self.r.update_scene(d, camera=self.cam_id)
        img = np.ascontiguousarray(self.r.render()[:, :, ::-1])   # BGR for OpenCV
        grip = d.site_xpos[self.site]
        px = self.project(d, grip)
        if px is not None:
            x, y = px
            cv2.drawMarker(img, (x, y), (0, 0, 0), cv2.MARKER_CROSS, 26, 4)
            cv2.drawMarker(img, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
        gq = d.qpos[self.grip_q]
        if closed_cmd is None:
            state = "OPEN" if gq > 0.4 else "CLOSED"
        elif closed_cmd:
            state = "HOLDING" if gq > closed_q + 0.12 else "CLOSED"
        else:
            state = "OPEN"
        lines = [f"grip point {grip[2] * 100:4.1f} cm above table", f"gripper {state}"]
        for i, txt in enumerate(lines):
            col = (0, 255, 255) if "HOLDING" in txt else (255, 255, 255)
            cv2.putText(img, txt, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(img, txt, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)
        cv2.putText(img, "gripper camera", (8, self.h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        return img

    def close(self):
        self.r.close()
