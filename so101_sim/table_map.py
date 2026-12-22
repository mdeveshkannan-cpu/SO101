"""Table geometry for clearing: markers -> workspace, outlines -> table, height from two views, where to grip."""

from __future__ import annotations

import math

import cv2
import numpy as np

CELL = 0.002                 # m, raster for the grip search
FINGER_LEN, FINGER_W = 0.016, 0.024   # m, free table needed for one finger (along / across the closing line)


def workspace_from_markers(markers, ids=(0, 1, 2, 3)):
    """Convex outline through the corner markers (needs 3 or more), else None."""
    pts = [markers[i][:2] for i in ids if i in markers]
    if len(pts) < 3:
        return None
    return cv2.convexHull(np.array(pts, np.float32)).reshape(-1, 2).astype(float)


def inside(poly, xy):
    return poly is None or cv2.pointPolygonTest(np.asarray(poly, np.float32), (float(xy[0]), float(xy[1])), False) >= 0


def triangulate(rays):
    """Point nearest to all rays (origin, unit direction) and the largest distance from it to a ray, m."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for p, r in rays:
        P = np.eye(3) - np.outer(r, r)
        A += P
        b += P @ p
    x = np.linalg.solve(A, b)
    miss = max(np.linalg.norm((np.eye(3) - np.outer(r, r)) @ (x - p)) for p, r in rays)
    return x, float(miss)


def _raster(polys, origin, n):
    img = np.zeros((n, n), np.uint8)
    for p in polys:
        cv2.fillPoly(img, [np.round((np.asarray(p)[:, :2] - origin) / CELL).astype(np.int32)], 1)
    return img


def common_outline(a, b):
    """Where two outlines of one object agree (each view shows a different side face). Falls back to a."""
    lo = np.minimum(a.min(0), b.min(0)) - 5 * CELL
    n = int(np.ptp(np.vstack([a, b]), 0).max() / CELL) + 12
    both = _raster([a], lo, n) & _raster([b], lo, n)
    if both.sum() < 0.55 * min(_raster([a], lo, n).sum(), _raster([b], lo, n).sum()):
        return a
    c = max(cv2.findContours(both, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    return c.reshape(-1, 2) * CELL + lo


def find_grips(outline, others, max_open, margins=(0.030, 0.022, 0.015), n_angles=18):
    """Top-down grips for one outline (Nx2, m) with the other outlines as obstacles.

    -> list of dict(xy, phi, width, opening, score), best first. The jaws close along phi. A grip needs an
    object width that fits the jaws with a margin and free table for both fingers.
    """
    outline = np.asarray(outline)[:, :2]
    c0 = (outline.min(0) + outline.max(0)) / 2
    n = int((np.ptp(outline, 0).max() + 2 * max_open) / CELL) + 20
    origin = c0 - n * CELL / 2
    own = _raster([outline], origin, n)
    busy = cv2.dilate(_raster(others, origin, n), np.ones((3, 3), np.uint8)) if len(others) else np.zeros_like(own)
    m = cv2.moments(own, True)
    cen = np.array([m["m10"], m["m01"]]) / max(m["m00"], 1) * CELL + origin
    ys, xs = np.nonzero(own)
    pts = np.c_[xs, ys][:: max(1, len(xs) // 60)] * CELL + origin
    pts = np.vstack([cen, pts])

    def at(img, p):
        ij = np.round((p - origin) / CELL).astype(int)
        ok = ((ij >= 0) & (ij < n)).all(-1)
        out = np.zeros(p.shape[:-1], np.uint8)
        out[ok] = img[ij[ok][:, 1], ij[ok][:, 0]]
        return out

    s = np.arange(-max_open, max_open, CELL)
    lat = np.linspace(-FINGER_W / 2, FINGER_W / 2, 5)
    out = []
    for k in range(n_angles):
        phi = math.pi * k / n_angles
        u, v = np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])
        for p in pts:
            hit = at(own, p + s[None, :, None] * u + lat[:, None, None] * v) > 0       # lat x s
            rows = hit.any(1)
            if not hit[2].any() or rows.sum() < 2:
                continue
            on = np.nonzero(hit.any(0))[0]
            lo, hi = s[on[0]], s[on[-1]]
            width = hi - lo + CELL
            mid = p + u * (lo + hi) / 2
            if width + margins[-1] > max_open:
                continue
            ends = [s[np.nonzero(r)[0][[0, -1]]] for r in hit if r.any()]
            uneven = float(np.ptp([e[0] for e in ends]) + np.ptp([e[1] for e in ends]))   # sides not parallel
            wedge = float(np.ptp([e[1] - e[0] for e in ends]))
            if uneven > 0.034 or wedge > 0.020:                           # a corner or a wedge: it would slip out
                continue
            for mg in margins:
                op = width + mg
                if op > max_open:
                    continue
                f = np.r_[-op / 2 - np.arange(0, FINGER_LEN, CELL), op / 2 + np.arange(0, FINGER_LEN, CELL)]
                spots = mid + f[None, :, None] * u + lat[:, None, None] * v
                if at(busy, spots).any() or at(own, spots).any():
                    continue
                score = -np.linalg.norm(mid - cen) - 0.25 * width - 0.6 * uneven + 0.3 * mg
                out.append({"xy": mid, "phi": phi, "width": float(width), "opening": float(op),
                            "score": float(score)})
                break
    out.sort(key=lambda g: -g["score"])
    return out


def same_object(a, b, dist=0.035):
    return float(np.linalg.norm(np.asarray(a)[:2] - np.asarray(b)[:2])) < dist
