"""Open-vocabulary object detector for the wrist camera (YOLOE-26 segmentation, ONNX, CPU).

The word list is baked into the model file (scripts/make_detector.py changes it), so this needs only
onnxruntime: no PyTorch. Every detection is treated as "an object to clear"; its name is a label for
people. Seen from 17 cm straight above, the outlines are good but the names are often wrong.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import cv2
import numpy as np


GENERIC = ("object", "tool", "toy", "box", "cube")       # kept because they find things; poor as names
TEAL = ((82, 110, 35), (101, 255, 255))                  # the printed jaws, HSV (OpenCV)


def arm_mask(bgr):
    """The arm's own teal jaws, at any gripper opening: teal areas that reach the picture's lower edge."""
    m = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), *TEAL)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    _, lab, st, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8))
    out = np.zeros(m.shape, np.uint8)
    for i in range(1, len(st)):
        x, y, w, h, a = st[i]
        if y + h >= m.shape[0] - 6 and a > 2000:
            out[lab == i] = 1
    return cv2.dilate(out, np.ones((9, 9), np.uint8))


class YoloSeg:
    def __init__(self, path, conf=0.12, iou=0.5, max_area=0.6):
        import onnxruntime as ort
        if not Path(path).exists():
            raise SystemExit(f"no detector file {path}: copy it there or run scripts/make_detector.py")
        self.s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0]
        self.size = int(self.inp.shape[2])
        names = ast.literal_eval(self.s.get_modelmeta().custom_metadata_map["names"])
        self.names = [names[i] for i in sorted(names)]
        self.conf, self.iou, self.max_area = conf, iou, max_area

    def __call__(self, bgr):
        """-> list of dict(name, score, mask uint8 HxW 0/1), best first, one per object whatever its class."""
        h, w = bgr.shape[:2]
        k = self.size / max(h, w)
        nw, nh = round(w * k), round(h * k)
        x0, y0 = (self.size - nw) // 2, (self.size - nh) // 2
        img = np.full((self.size, self.size, 3), 114, np.uint8)
        img[y0:y0 + nh, x0:x0 + nw] = cv2.resize(bgr, (nw, nh))
        blob = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        pred, proto = self.s.run(None, {self.inp.name: blob})
        pred, proto = pred[0].T, proto[0]
        nc = len(self.names)
        cls, score = pred[:, 4:4 + nc].argmax(1), pred[:, 4:4 + nc].max(1)
        keep = score > self.conf
        pred, cls, score = pred[keep], cls[keep], score[keep]
        if not len(pred):
            return []
        boxes = pred[:, :4].copy()                       # centre x, centre y, w, h
        boxes[:, :2] -= boxes[:, 2:] / 2
        out = []
        for i in np.ravel(cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), self.conf, self.iou)):
            m = np.tensordot(pred[i, 4 + nc:], proto, 1)   # logits at 1/4 size
            m = cv2.resize(m, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
            bx, by, bw, bh = boxes[i]
            full = np.zeros_like(m, np.uint8)
            ya, yb, xa, xb = max(0, int(by)), int(by + bh) + 1, max(0, int(bx)), int(bx + bw) + 1
            full[ya:yb, xa:xb] = m[ya:yb, xa:xb] > 0
            full = cv2.resize(full[y0:y0 + nh, x0:x0 + nw], (w, h), interpolation=cv2.INTER_NEAREST)
            if full.mean() < self.max_area:
                p = pred[i, 4:4 + nc]
                name = self.names[cls[i]]
                if name in GENERIC:                        # "rubber duck" says more than "toy"
                    j = max((k for k in range(nc) if self.names[k] not in GENERIC), key=lambda k: p[k])
                    if p[j] > 0.3 * p[cls[i]]:
                        name = self.names[j]
                q = np.clip(p, 1e-5, 1 - 1e-5)
                out.append({"name": name, "score": float(score[i]), "mask": full, "vec": np.log(q / (1 - q))})
        return out


def clean(dets, jaw_mask, min_area=500):
    """Drop the arm's own jaws, keep each mask's largest piece, merge masks that cover the same thing."""
    out = []
    for d in dets:
        m = d["mask"].astype(np.uint8)
        area = int(m.sum())
        if not area or (m & jaw_mask).sum() > 0.4 * area:
            continue
        m = cv2.morphologyEx(m & (1 - jaw_mask), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        if cv2.contourArea(c) < min_area:
            continue
        one = np.zeros_like(m)
        cv2.drawContours(one, [c], -1, 1, -1)
        h, w = m.shape
        near_jaw = cv2.dilate(jaw_mask, np.ones((7, 7), np.uint8))
        p = c.reshape(-1, 2)
        cut = bool(((p[:, 0] < 3) | (p[:, 1] < 3) | (p[:, 0] > w - 4) | (p[:, 1] > h - 4)).any())
        hidden = float(near_jaw[p[:, 1], p[:, 0]].mean())
        out.append({"name": d["name"], "score": d["score"], "vec": d.get("vec"), "mask": one, "contour": p,
                    "cut": cut, "hidden": hidden})
    # a mask mostly inside a better-scored one is a part of it; one that swallows several is a group
    out.sort(key=lambda d: -d["score"])
    keep = []
    for d in out:
        a = d["mask"].sum()
        if all((d["mask"] & k["mask"]).sum() < 0.6 * min(a, k["mask"].sum()) for k in keep):
            keep.append(d)
    return keep


class Taught:
    """Names the user gave to their own things. Each example keeps what the detector "thought" of the item (its score
    for every word) and the item's colours; a new outline gets the name of the closest example, if close enough."""

    def __init__(self, path, min_sim=0.55):
        self.path, self.min_sim = Path(path), min_sim
        self.items = json.loads(self.path.read_text()) if self.path.exists() else []

    @staticmethod
    def describe(bgr, d):
        m = cv2.erode(d["mask"], np.ones((5, 5), np.uint8))
        m = m if m.sum() > 200 else d["mask"]
        lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB)
        lab[..., 1:] = np.clip(lab[..., 1:], 64, 191)       # very strong colours count in the outermost bins
        h = cv2.calcHist([lab], [0, 1, 2], m, [6, 16, 16], [0, 256, 64, 192, 64, 192])
        h = np.stack([cv2.GaussianBlur(x, (3, 3), 0.8) for x in h]).ravel()
        v = d["vec"] - d["vec"].mean()
        return v / (np.linalg.norm(v) + 1e-9), h / (h.sum() + 1e-9)

    def similarity(self, a, b):
        return 0.5 * float(np.dot(a[0], b[0])) + 0.5 * float(np.minimum(a[1], b[1]).sum())

    def name(self, bgr, dets):
        """Rename the outlines that look like a taught item (in place)."""
        ex = [(i["name"], (np.array(i["vec"]), np.array(i["hist"]))) for i in self.items]
        if not ex:
            return dets
        hits = []
        for d in dets:
            if d.get("vec") is not None:
                me = self.describe(bgr, d)
                hits.append((*max(((self.similarity(me, e), n) for n, e in ex), key=lambda t: t[0]), d))
        best = {}
        for sim, n, _ in hits:
            best[n] = max(sim, best.get(n, 0))
        for sim, n, d in hits:                             # a second item gets the same name only if about as alike
            if sim > self.min_sim and sim > best[n] - 0.1:
                d["name"], d["score"], d["taught"] = n, sim, True
        return dets

    def teach(self, detector, bgr, d, name):
        """Remember an item, also as it looks in the picture turned by 90, 180 and 270 degrees. -> examples added"""
        n, turned, mask = 0, bgr, d["mask"]
        for k in range(4):
            if k:
                turned, mask = np.ascontiguousarray(np.rot90(bgr, k)), np.ascontiguousarray(np.rot90(d["mask"], k))
            for e in ([d] if k == 0 else clean(detector(turned), np.zeros(mask.shape, np.uint8))):
                if (e["mask"] & mask).sum() > 0.6 * (e["mask"] | mask).sum():
                    v, h = self.describe(turned, e)
                    self.items.append({"name": name, "vec": np.round(v, 4).tolist(), "hist": np.round(h, 5).tolist()})
                    n += 1
                    break
        self.save()
        return n

    def forget(self, name):
        self.items = [i for i in self.items if i["name"] != name]
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.items))
