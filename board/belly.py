#!/usr/bin/env python3
"""The belly camera: the USB camera under Pupper, looking straight down at the grid.

    python3 board/belly.py            # where the camera is over the grid, from one frame (robot server running)
    python3 board/belly.py --watch    # keep looking (move Pupper by hand over the cells)
    python3 board/belly.py FILE.jpg   # a saved frame
    python3 board/belly.py --calibrate   # stamp once in place: learn where the stamp lands in the camera's view
    python3 board/belly.py --steps       # measure Pupper's smallest moves (tiny moves there and back, over the grid)
    python3 board/belly.py --steps --resume   # after it lost the board: keep what it measured, do the rest

From about 13 cm up it sees the whole grid at ~60 px per cm. It finds the grid's four inner
crossings (the middle square's corners, at known places on the board), and from them where
the camera is and which way Pupper faces, to a fraction of a mm: locate(frame) -> BellyPose.

The picture's top must be Pupper's front (the front feet at the top): then Pupper may face
the board up to 45 degrees off square and the crossings still come out the right way round.
Debug image: ~/board_look/belly_debug.jpg (the crossings found, and the cell under the camera).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import usb_camera  # noqa: E402
from board_vision import load_model, unproject  # noqa: E402
from layout import ARUCO_DICT, MARKER_IDS, Layout  # noqa: E402

SERVER = "http://localhost:8000"
DEBUG = Path.home() / "board_look" / "belly_debug.jpg"
CALIBRATION = HERE / "belly_calibration.yaml"
MAX_FIT_PX = 12.0  # 4 crossings that fit a flat board worse than this (2 mm at ~60 px/cm) aren't the grid
COARSE_W = 512  # the grid is found in a frame shrunk to this width, then refined at full size
CELL_PX_RANGE = (0.45, 1.8)  # the cell's size in the shrunk frame, as a fraction of COARSE_W / 4.5 (13 cm up: ~1)
SQUARE_TOL = 0.2  # the two pairs of lines must be this close to equally far apart (the middle square is square)


@dataclass
class BellyPose:
    """Where the belly camera is over the board (board cm, like layout.py)."""

    x: float  # the floor point straight under the lens
    y: float
    heading: np.ndarray  # Pupper's forward on the board (the picture's up), unit
    height_cm: float  # the lens above the paper
    crossings_px: np.ndarray | None  # the 4 crossings in the frame (far-left, far-right, near-left, near-right), if seen
    fit_px: float  # how well they fit a flat board seen from the camera (px)
    R: np.ndarray = None  # board -> camera: a board point p (cm, z = 0) is at R @ p + t
    t: np.ndarray = None
    markers: tuple = ()  # the board's corner markers it's also from

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y])


def _ink(gray: np.ndarray, line_px: int) -> np.ndarray:
    """Dark ink: well below the paper's brightness right around it, so Pupper's shade on the paper
    doesn't count (the paper's level: the brightest nearby, over more than a line's width)."""
    k = int(line_px * 3)
    f = max(1, k // 15)  # the paper's level changes slowly: work it out at 1/f size (much faster)
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA) if f > 1 else gray
    ks = max(3, (k // f) | 1)
    paper = cv2.GaussianBlur(cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_RECT, (ks, ks))), (0, 0), ks / 3)
    if f > 1:
        paper = cv2.resize(paper, (w, h), interpolation=cv2.INTER_LINEAR)
    return (gray.astype(np.float32) < 0.55 * paper.astype(np.float32)).astype(np.uint8)


def _grid_angle(ink: np.ndarray) -> float | None:
    """The grid lines' direction, degrees (-45..45], from the long straight edges in the ink."""
    edges = cv2.Canny(ink * 255, 50, 150)
    lines = cv2.HoughLines(edges, 1, np.pi / 360, threshold=max(40, ink.shape[1] // 6))
    if lines is None:
        return None
    angles = np.degrees(lines[:40, 0, 1]) % 90.0  # each line's normal, folded onto one quarter turn
    angles = np.where(angles > 45, angles - 90, angles)
    hist, bins = np.histogram(angles, bins=90, range=(-45, 45))
    i = int(np.argmax(hist))
    near = angles[np.abs(angles - (bins[i] + 0.5)) < 3]
    return float(np.median(near)) if len(near) else None


def _line_pairs(profile: np.ndarray, cell: tuple[float, float], width: int, keep: int = 12) -> list:
    """Candidate pairs of grid lines in a projection profile, best first: (score, (a, b)). A line
    is a narrow dark band with paper on BOTH sides: the paper's edge (carpet on one side) isn't."""
    p = np.convolve(profile, np.ones(width) / width, mode="same")
    n = len(p)
    off = 2 * width
    peaks = []
    for i in range(1, n - 1):
        if not (p[i] >= p[i - 1] and p[i] >= p[i + 1]) or i - off < 0 or i + off >= n:
            continue
        band = p[i] - max(p[i - off], p[i + off])  # above both sides
        if band > 0.5 * p[i] and band > 0:
            peaks.append((i, band))
    pairs = []
    for a, sa in peaks:
        for b, sb in peaks:
            if cell[0] <= b - a <= cell[1]:
                pairs.append((sa + sb, (float(a), float(b))))
    return sorted(pairs, reverse=True)[:keep]


def _intersect(a, b) -> np.ndarray | None:
    """Where two lines (rho, theta: x cos t + y sin t = rho) cross."""
    m = np.array([[math.cos(a[1]), math.sin(a[1])], [math.cos(b[1]), math.sin(b[1])]])
    if abs(np.linalg.det(m)) < 1e-6:
        return None
    return np.linalg.solve(m, np.array([a[0], b[0]]))


def _line_at(line, y: float = None, x: float = None) -> float:
    """A line's x at height y (or y at x)."""
    r, t = line
    return (r - y * math.sin(t)) / math.cos(t) if y is not None else (r - x * math.cos(t)) / math.sin(t)


def find_crossings_lines(frame: np.ndarray) -> np.ndarray | None:
    """The grid's 4 inner crossings, found line by line: each grid line on its own, at whatever
    angle it runs (so a camera looking down at a slant, whose lines converge, works too); the two
    of each kind that make a sensible middle square; their crossings, then each refined by fitting
    its two lines close to it, at full size. Board order: far-left, far-right, near-left, near-right."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = gray.shape
    k = COARSE_W / w
    small = cv2.resize(gray, (COARSE_W, int(round(h * k))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    nominal = COARSE_W / 4.5
    width = max(3, int(nominal * 0.11))
    ink = _ink(small, width)
    k2 = int(width * 2.2) | 1  # (no feet or markers: only thin strokes)
    blobs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2)))
    ink = ink & (1 - cv2.dilate(blobs, np.ones((width // 2 * 2 + 1,) * 2, np.uint8)))
    found = cv2.HoughLines(ink * 255, 1, np.pi / 360, threshold=int(0.3 * min(sh, sw)))
    if found is None:
        return None
    lines = []  # the distinct strong lines, strongest first (a thick stroke votes for many near-copies)
    for r, t in found[:200, 0]:
        if r < 0:
            r, t = -r, t - np.pi
        if all(abs(r - r2) > 2 * width or abs(math.remainder(t - t2, np.pi)) > math.radians(6) for r2, t2 in lines):
            lines.append((float(r), float(t)))
    steep = [ln for ln in lines if abs(math.remainder(ln[1], np.pi)) < math.radians(40)][:5]  # the picture's up-down lines
    flat = [ln for ln in lines if abs(math.remainder(ln[1] - np.pi / 2, np.pi)) < math.radians(40)][:5]  # across
    best, pick = None, None
    for i in range(len(steep)):
        for j in range(i + 1, len(steep)):
            for m in range(len(flat)):
                for n in range(m + 1, len(flat)):
                    v = sorted((steep[i], steep[j]), key=lambda ln: _line_at(ln, y=sh / 2))
                    u = sorted((flat[m], flat[n]), key=lambda ln: _line_at(ln, x=sw / 2))
                    pts = [_intersect(v[0], u[0]), _intersect(v[1], u[0]), _intersect(v[0], u[1]), _intersect(v[1], u[1])]
                    if any(p is None or not (0 <= p[0] < sw and 0 <= p[1] < sh) for p in pts):
                        continue
                    p = np.array(pts)
                    sides = [np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[2] - p[3]),
                             np.linalg.norm(p[0] - p[2]), np.linalg.norm(p[1] - p[3])]
                    if min(sides) < CELL_PX_RANGE[0] * nominal or max(sides) > CELL_PX_RANGE[1] * nominal * 1.6 \
                            or max(sides) > 2.2 * min(sides):
                        continue
                    score = i + j + m + n  # (the strongest lines: earliest in the lists)
                    if best is None or score < best:
                        best, pick = score, (v, u, p)
    if pick is None:
        return None
    v, u, coarse = pick
    # Refine at full size: each crossing from its two lines, fitted to the ink near it.
    full_w = max(3, int(width / k))
    out = []
    for (vi, ui), c in zip(((0, 0), (1, 0), (0, 1), (1, 1)), coarse):
        c = c / k
        reach = int(nominal / k * 0.6)
        x0, y0 = max(0, int(c[0]) - reach), max(0, int(c[1]) - reach)
        crop = gray[y0:int(c[1]) + reach, x0:int(c[0]) + reach]
        cink = _ink(crop, full_w)
        ys, xs = np.nonzero(cink)
        pts = np.stack([xs + x0, ys + y0], axis=1).astype(np.float64)
        fitted = []
        for ln, other in ((v[vi], u[ui]), (u[ui], v[vi])):
            r, t = ln[0] / k, ln[1]
            ro, to = other[0] / k, other[1]
            d = np.abs(pts[:, 0] * math.cos(t) + pts[:, 1] * math.sin(t) - r)
            do = np.abs(pts[:, 0] * math.cos(to) + pts[:, 1] * math.sin(to) - ro)
            near = pts[(d < 1.2 * full_w) & (do > 1.2 * full_w)]  # this line's ink, off the other line
            if len(near) < 50:
                fitted = None
                break
            vx, vy, px, py = cv2.fitLine(near.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            th = math.atan2(vx, -vy)  # (its normal's angle)
            fitted.append((px * math.cos(th) + py * math.sin(th), th))
        q = _intersect(*fitted) if fitted else None
        out.append(q if q is not None and np.linalg.norm(q - c) < full_w * 2 else c)
    return np.array(out)


def find_crossings(frame: np.ndarray) -> np.ndarray | None:
    """The grid's 4 inner crossings in the frame (px), in the board's order: far-left, far-right,
    near-left, near-right (the picture's top is Pupper's front). None if it can't find them.
    Line by line first (any slant); else the older way (grid square to the picture's axes)."""
    pts = find_crossings_lines(frame)
    return pts if pts is not None else _find_crossings_square(frame)


def _find_crossings_square(frame: np.ndarray) -> np.ndarray | None:
    """(The first way: the grid turned square, then two lines each way from projection profiles.)"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = gray.shape
    k = COARSE_W / w
    small = cv2.resize(gray, (COARSE_W, int(round(h * k))), interpolation=cv2.INTER_AREA)
    nominal = COARSE_W / 4.5  # a cell, shrunk, about 13 cm up
    width = max(3, int(nominal * 0.11))  # a grid line is ~11% of a cell wide
    ink = _ink(small, width)
    # Only thin strokes: Pupper's feet and the corner markers are thick blobs, and would swamp the
    # lines they stand next to (anything an opening wider than two lines keeps goes, a little grown).
    k2 = int(width * 2.2) | 1
    blobs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2)))
    ink = ink & (1 - cv2.dilate(blobs, np.ones((width // 2 * 2 + 1,) * 2, np.uint8)))
    angle = _grid_angle(ink)
    if angle is None:
        return None
    # Turn the ink so the grid lines run straight up and across, then look for two lines each way.
    sh, sw = ink.shape
    centre = (sw / 2, sh / 2)
    M = cv2.getRotationMatrix2D(centre, angle, 1.0)
    turned = cv2.warpAffine(ink, M, (sw, sh), flags=cv2.INTER_NEAREST)
    cell = (CELL_PX_RANGE[0] * nominal, CELL_PX_RANGE[1] * nominal)
    # The two lines each way that make the middle square square (best together).
    best, cols, rows = 0.0, None, None
    for sc, c in _line_pairs(turned.sum(axis=0).astype(np.float64), cell, width):
        for sr, r in _line_pairs(turned.sum(axis=1).astype(np.float64), cell, width):
            dc, dr = c[1] - c[0], r[1] - r[0]
            if abs(dc - dr) <= SQUARE_TOL * max(dc, dr) and sc + sr > best:
                best, cols, rows = sc + sr, c, r
    if cols is None:
        return None
    pts = np.array([[cols[0], rows[0]], [cols[1], rows[0]], [cols[0], rows[1]], [cols[1], rows[1]]])
    back = cv2.invertAffineTransform(M)
    pts = (back[:, :2] @ pts.T).T + back[:, 2]
    return _refine(gray, pts / k, angle, (cols[1] - cols[0]) / k)


def _refine(gray: np.ndarray, pts: np.ndarray, angle: float, cell_px: float) -> np.ndarray:
    """Each crossing, at full size: the middle of each of its two lines close to it."""
    out = []
    a = math.radians(angle)
    along = np.array([math.cos(a), -math.sin(a)])  # the grid's 'across' direction in the frame
    down = np.array([math.sin(a), math.cos(a)])  # ... and its 'down'
    half = int(cell_px * 0.35)
    line_px = max(3, int(cell_px * 0.11))
    reach = int(half * 1.5) + line_px * 3  # (the patch, turned, and the paper level's reach around it)
    for p in pts:
        # the ink in a crop around the crossing only (the paper's level over a whole frame is slow)
        x0, y0 = max(0, int(p[0]) - reach), max(0, int(p[1]) - reach)
        crop = gray[y0:int(p[1]) + reach, x0:int(p[0]) + reach]
        ink = _ink(crop, line_px)
        q = p - np.array([x0, y0])
        # a patch around the crossing, turned square to the grid
        M = cv2.getRotationMatrix2D((float(q[0]), float(q[1])), angle, 1.0)
        M[:, 2] += np.array([half, half]) - q
        patch = cv2.warpAffine(ink.astype(np.float32), M, (2 * half + 1, 2 * half + 1), flags=cv2.INTER_LINEAR)
        cols, rows = patch.sum(axis=0), patch.sum(axis=1)
        idx = np.arange(2 * half + 1, dtype=np.float64)

        def centre(prof):
            # the line across this patch adds the same to every column: take it off, then the band's middle
            prof = np.clip(prof - np.median(prof), 0, None)
            if prof.max() <= 0:
                return float(half)
            i = int(np.argmax(prof))
            m = (prof > 0.5 * prof.max()) & (np.abs(idx - i) < cell_px * 0.12)
            return float((idx[m] * prof[m]).sum() / max(prof[m].sum(), 1e-9))

        dx, dy = centre(cols) - half, centre(rows) - half
        out.append(p + dx * along + dy * down)
    return np.array(out)


_detector = None


def _markers(gray: np.ndarray) -> dict[int, np.ndarray]:
    """The board's corner markers (ids 0-3) wholly in the frame: id -> their 4 corners, px."""
    global _detector
    if _detector is None:
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        _detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), p)
    corners, ids, _ = _detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.ravel(), corners) if int(i) in MARKER_IDS}


def _solve(obj: np.ndarray, px: np.ndarray, model) -> tuple | None:
    """(R, t, fit px) of the camera from board points (cm, z = 0) and where they are in the frame."""
    rays = unproject(model, px[:, 0], px[:, 1])[0]
    img = rays[:, :2] / rays[:, 2:3]
    ok, rvec, tvec = cv2.solvePnP(obj, img, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, np.eye(3), None, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, np.eye(3), None)
    err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1) * model.fx
    return cv2.Rodrigues(rvec)[0], tvec.ravel(), float(np.sqrt(np.mean(err ** 2)))


def locate(frame: np.ndarray, layout: Layout, params: Path = usb_camera.PARAMS) -> BellyPose | None:
    """Where the camera is over the board, from whatever of the board it sees: the grid's 4
    crossings, and any of its corner markers (each one alone places the camera to a mm from here).
    Over the near or far row, or after a clumsy step, only some of these are in view."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = gray.shape
    model = load_model(params, w, h)
    px = find_crossings(frame)
    markers = _markers(gray)
    gx, gy = layout.grid_origin
    c = layout.cell
    cross_obj = np.array([[gx + c, gy + c, 0], [gx + 2 * c, gy + c, 0], [gx + c, gy + 2 * c, 0], [gx + 2 * c, gy + 2 * c, 0]],
                         np.float64)
    mark_obj = [np.hstack([layout.marker_corners(m), np.zeros((4, 1))]) for m in sorted(markers)]
    mark_px = [markers[m] for m in sorted(markers)]
    tries = []
    if px is not None and markers:
        tries.append((np.vstack([cross_obj, *mark_obj]), np.vstack([px, *mark_px]), px))
    if markers:  # (and if the crossings were misread, the markers alone)
        tries.append((np.vstack(mark_obj), np.vstack(mark_px), None))
    if px is not None:
        tries.append((cross_obj, px, px))
    for obj, pts, cross in tries:
        got = _solve(obj, pts, model)
        if got is None or got[2] > MAX_FIT_PX:
            continue
        R, t, fit = got
        cam = -R.T @ t
        up = R.T @ np.array([0.0, -1.0, 0.0])  # the picture's up, on the board
        heading = up[:2] / max(np.linalg.norm(up[:2]), 1e-9)
        return BellyPose(float(cam[0]), float(cam[1]), heading, float(-cam[2]), cross, fit, R, t,
                         tuple(sorted(markers)) if len(obj) != 4 or cross is None else ())
    return None


def topdown(frame: np.ndarray, pose: BellyPose, layout: Layout, params: Path = usb_camera.PARAMS) -> np.ndarray:
    """The board seen from straight above (TOPDOWN_PX_PER_CM, like board_vision's), from one belly
    frame: black where the frame doesn't reach. Two of these show the new ink between them (landing.py)."""
    from board_vision import TOPDOWN_PX_PER_CM
    p = TOPDOWN_PX_PER_CM
    bw, bh = layout.size
    tw, th = int(bw * p), int(bh * p)
    ty, tx = np.mgrid[0:th, 0:tw].astype(np.float64)
    pts = np.stack([(tx + 0.5) / p, (ty + 0.5) / p, np.zeros_like(tx)], -1).reshape(-1, 3)
    cam = pts @ pose.R.T + pose.t
    h, w = frame.shape[:2]
    model = load_model(params, w, h)
    u, v, ok = model.project(cam[:, 0], cam[:, 1], cam[:, 2])
    ok = ok & (cam[:, 2] > 0)
    u = np.where(ok, u, -1).reshape(th, tw).astype(np.float32)
    v = np.where(ok, v, -1).reshape(th, tw).astype(np.float32)
    return cv2.remap(frame, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# Reading the marks from the belly (2026-11-29). Pupper's own body is in the picture: the clear tube
# in front of the camera (top middle, always the same place) and the front feet and shins (left and
# right; they move with the stance). A cell under any of them can't be read from that spot.
TUBE_BOX = (0.49, 0.0, 0.67, 0.21)  # the tube, as fractions of the frame: left, top, right, bottom. (It was
# 0.43-0.67 x 0-0.25, well past the tube, which ends ~0.50 from the left and ~0.19 down in every frame: it clipped
# the person's O (2026-12-01 top left, 2026-12-02 top right), the paper filled in there broke the ring, and no stop
# read it. Re-read on the ~140 saved belly frames, the tighter box only turned hidden cells into what was there,
# and dropped one X that wasn't.)
FOOT_THICK = 0.045  # (of the frame's width) dark or blue blobs thicker than this are feet, not ink
CELL_MIDDLE = 0.15  # a cell is read only if its middle (all but this fraction of it on each side) ...
CELL_SEEN = 0.98  # ... is this much in plain view; what's hidden round its edge is filled in from the paper
# around it (marks sit near the middle: the stamp within ~3 cm, the person's O round it)


def obstruction(frame: np.ndarray) -> np.ndarray:
    """Where Pupper itself hides the board in a belly frame (bool, frame-sized): the tube, and
    the feet and shins (dark or blue, and far thicker than any grid line or pen stroke)."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    body = gray < 70
    if frame.ndim == 3:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        body |= (hsv[..., 0] >= 95) & (hsv[..., 0] <= 130) & (hsv[..., 1] > 100) & (hsv[..., 2] > 50)
    k = max(3, int(FOOT_THICK * w)) | 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    body = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, disk)  # only the thick blobs are left
    body = cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k // 2 | 1, k // 2 | 1))) > 0
    x0, y0, x1, y1 = TUBE_BOX
    body[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True
    return body


# Ink, seen from the belly (2026-11-30): its marks are thin strokes, much darker than the paper right
# beside them (pen, stamp). Pupper's shadow, its feet's shade and the lamp's tint are wide and soft, and
# read as X's when ink is just "darker than the paper around" (an empty board read X X X). The grid
# lines (0.84 cm) are thicker than STROKE_CM, so they aren't ink either.
STROKE_CM = 0.7  # ink: a dark stroke thinner than this ...
STROKE_CONTRAST = 0.25  # ... at least this much darker than the paper right beside it
MARK_GAP_CM = 1.0  # ink pieces this close to the biggest one are the same mark (a patchy stamp, a broken ring)
LINE_PAD_CM = 0.2  # the printed grid lines, widened this much each side (the pose is off by a few mm), aren't ink
LINE_LIKE_CM = (3.0, 0.6)  # nor is a piece longer than this and thinner than that: a grid line's edge, the
# pose off by a few degrees. (The stamp's X is 1.7 cm across; an O isn't thin.)


def stroke_ink(top: np.ndarray) -> np.ndarray:
    """The ink in a top-down view (bool): thin dark strokes only (see STROKE_CM)."""
    from board_vision import TOPDOWN_PX_PER_CM
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY).astype(np.float32) if top.ndim == 3 else top.astype(np.float32)
    k = int(STROKE_CM * TOPDOWN_PX_PER_CM) | 1
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return (paper - gray) > STROKE_CONTRAST * paper


def _line_like(piece: np.ndarray) -> bool:
    """Is this piece of ink a straight thin strip (LINE_LIKE_CM), not a mark?"""
    from board_vision import TOPDOWN_PX_PER_CM
    ys, xs = np.nonzero(piece)
    if len(xs) < 5:
        return False
    (_, _), (a, b), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    long, short = max(a, b) / TOPDOWN_PX_PER_CM, min(a, b) / TOPDOWN_PX_PER_CM
    return long > LINE_LIKE_CM[0] and short < LINE_LIKE_CM[1]


def _ring_and_centre(mark: np.ndarray, cell_px: float) -> tuple[float, float]:
    """(hole, centre ink) of one mark, as board_vision._shape, but without clearing the window's
    edge first (the grid lines aren't ink here, so they can't close a hole): an O drawn big, up to
    the lines, still rings its paper."""
    from board_vision import X_CENTRE_SIZE
    if not mark.any():
        return 0.0, 0.0
    k = max(3, int(cell_px * 0.06) | 1)  # seal small gaps a blurred or patchy ring breaks into
    m = cv2.morphologyEx(mark.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    outside = cv2.copyMakeBorder(255 - m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
    cv2.floodFill(outside, None, (0, 0), 0)  # paper reachable from the edge isn't enclosed
    hole = float(np.count_nonzero(outside)) / (cell_px * cell_px)
    ys, xs = np.nonzero(mark)
    size = max(int(np.ptp(xs)), int(np.ptp(ys))) + 1
    r = max(2, min(int(cell_px * 0.1), int(size * X_CENTRE_SIZE)))
    cy, cx = int(ys.mean()), int(xs.mean())
    mid = mark[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
    return hole, float(mid.mean()) if mid.size else 0.0


def _marks(top: np.ndarray, layout: Layout) -> list:
    """Each cell's mark (board_vision.Cell, row by row) from its thin-stroke ink: the biggest piece
    of ink in it (with any close by), judged by its shape alone, so specks and smudges elsewhere in
    the cell don't move it: "." none, "X" the strokes cross at its middle, "O" it rings paper, else "?"."""
    from board_vision import (MARK_MIN_CM2, O_HOLE_ABOVE, SHAPE_INSET_O, SPECK_PX, TOPDOWN_PX_PER_CM,
                              X_CENTRE_ABOVE, Cell)
    p = TOPDOWN_PX_PER_CM
    ink = stroke_ink(top).astype(np.uint8)  # (specks go by their size below: opening would break a pen-thin O)
    for x, y, w, h in layout.grid_lines():
        d = LINE_PAD_CM
        cv2.rectangle(ink, (int((x - d) * p), int((y - d) * p)), (int((x + w + d) * p), int((y + h + d) * p)), 0, -1)
    out = []
    for r in range(3):
        for c in range(3):
            cx, cy = layout.cell_center(r, c)
            w = layout.cell / 2 * (1 - 2 * SHAPE_INSET_O)  # (an O up to ~5.5 cm across fits whole)
            win = ink[int((cy - w) * p):int((cy + w) * p), int((cx - w) * p):int((cx + w) * p)]
            n, lab, stats, _ = cv2.connectedComponentsWithStats(win, connectivity=8)
            lines = {i for i in range(1, n) if _line_like(lab == i)}
            mark, hole, mid = ".", 0.0, 0.0
            pieces = [i for i in range(1, n) if i not in lines]
            if pieces:
                big = max(pieces, key=lambda i: stats[i, cv2.CC_STAT_AREA])
                if stats[big, cv2.CC_STAT_AREA] >= MARK_MIN_CM2 * p * p:
                    gap = MARK_GAP_CM * p
                    bx, by, bw, bh = (int(stats[big, j]) for j in range(4))
                    keep = np.zeros(win.shape, bool)
                    for i in range(1, n):
                        x, y, ww, hh = (int(stats[i, j]) for j in range(4))
                        if stats[i, cv2.CC_STAT_AREA] < SPECK_PX * SPECK_PX or i in lines:
                            continue
                        if x <= bx + bw + gap and bx <= x + ww + gap and y <= by + bh + gap and by <= y + hh + gap:
                            keep |= lab == i
                    hole, mid = _ring_and_centre(keep, layout.cell * p)
                    mark = "X" if mid > X_CENTRE_ABOVE else "O" if hole > O_HOLE_ABOVE else "?"
            frac = float(win.mean()) if win.size else 0.0
            out.append(Cell(r, c, mark, frac, mid, hole=hole))
    return out


def read_cells(frame: np.ndarray, pose: BellyPose, layout: Layout) -> list:
    """The 9 cells (board_vision.Cell, row by row from the far row) read from one belly frame, as
    board_vision reads them from its top-down view. What Pupper's body or the frame's edge hides is
    filled in from the paper around it first; a cell whose middle is hidden is "?", with in_view
    (of its middle) below CELL_SEEN: read it from another spot."""
    from board_vision import TOPDOWN_PX_PER_CM
    top = topdown(frame, pose, layout)
    clear = np.where(obstruction(frame), 0, 255).astype(np.uint8)
    seen = topdown(clear, pose, layout) > 128
    top = cv2.inpaint(top, (~seen).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    cells = _marks(top, layout)
    p, half = TOPDOWN_PX_PER_CM, layout.cell / 2 * (1 - 2 * CELL_MIDDLE)
    for c in cells:
        cx, cy = layout.cell_center(c.row, c.col)
        part = seen[int((cy - half) * p):int((cy + half) * p), int((cx - half) * p):int((cx + half) * p)]
        c.in_view = float(part.mean()) if part.size else 0.0
        if c.in_view < CELL_SEEN:
            c.mark = "?"
    return cells


def find_new_x(before_top: np.ndarray, after_top: np.ndarray, near_xy, radius_cm: float = 12.0):
    """The stamp's new X between two top-down views (topdown()): (x, y, ink cm2) board cm, the
    stamp-sized new ink nearest near_xy within radius_cm, or None. Pupper's feet (and the corner
    markers) move or show up between the two, so new ink near a thick blob in either doesn't count,
    and nor does a blob too big or too small to be the stamp's X."""
    from board_vision import TOPDOWN_PX_PER_CM
    from landing import ink_mask
    p = TOPDOWN_PX_PER_CM
    ink_b, ink_a = ink_mask(before_top).astype(np.uint8), ink_mask(after_top).astype(np.uint8)
    seen = (cv2.cvtColor(before_top, cv2.COLOR_BGR2GRAY) > 0) & (cv2.cvtColor(after_top, cv2.COLOR_BGR2GRAY) > 0)
    disk = lambda cm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(cm * p) | 1,) * 2)
    blobs = cv2.morphologyEx(ink_b, cv2.MORPH_OPEN, disk(1.5)) | cv2.morphologyEx(ink_a, cv2.MORPH_OPEN, disk(1.5))
    away = cv2.dilate(blobs, disk(1.5)) == 0  # (not near a foot or a marker, in either view)
    old = cv2.dilate(ink_b, disk(0.6)) > 0  # (old ink, grown by how well the two views line up)
    new = (ink_a > 0) & ~old & away & seen
    new = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    new = cv2.dilate(new, disk(0.3))  # (an X's strokes, broken by noise, as one)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(new, connectivity=8)
    best = None
    for i in range(1, n):
        area = float(np.count_nonzero((labels == i) & (ink_a > 0))) / (p * p)
        size = max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) / p
        xy = np.array(cents[i]) / p
        dist = float(np.linalg.norm(xy - np.asarray(near_xy, np.float64)))
        if 0.3 <= area <= 4.0 and size <= 3.5 and dist <= radius_cm and (best is None or dist < best[3]):
            best = (float(xy[0]), float(xy[1]), area, dist)
    return None if best is None else best[:3]


@dataclass
class Calibration:
    """Where the stamp lands, from where the belly camera stood before crouching: cm ahead of the
    point under its lens (negative: behind) and to its left, along the picture's up and left.
    Measured by stamping in place (--calibrate), each stamp one sample."""

    ahead_cm: float
    left_cm: float
    samples: list

    @staticmethod
    def load(path: Path = CALIBRATION) -> "Calibration | None":
        if not path.exists():
            return None
        d = yaml.safe_load(path.read_text()) or {}
        if "ahead_cm" not in d:
            return None
        return Calibration(float(d["ahead_cm"]), float(d["left_cm"]), list(d.get("samples") or []))

    def save(self, path: Path = CALIBRATION) -> None:
        path.write_text("# Written by board/belly.py --calibrate: where the stamp lands, seen from the belly camera.\n"
                        + yaml.safe_dump({"ahead_cm": round(self.ahead_cm, 2), "left_cm": round(self.left_cm, 2),
                                          "samples": self.samples}, sort_keys=False))


def landing_offset(standing: BellyPose, xy) -> tuple[float, float]:
    """A board point, as (cm ahead, cm left) of where the camera stood, along its heading."""
    d = np.asarray(xy, np.float64) - standing.xy
    left = np.array([standing.heading[1], -standing.heading[0]])  # (left of heading h, on the board: (h_y, -h_x))
    return float(d @ standing.heading), float(d @ left)


def cell_under(layout: Layout, xy) -> tuple[int, float, float] | None:
    """(cell 1-9, cm right of its middle, cm short of its middle) for a board point, or None off the grid."""
    gx, gy = layout.grid_origin
    c = layout.cell
    col, row = int((xy[0] - gx) // c), int((xy[1] - gy) // c)
    if not (0 <= col < 3 and 0 <= row < 3):
        return None
    cx, cy = layout.cell_center(row, col)
    return row * 3 + col + 1, float(xy[0] - cx), float(xy[1] - cy)


def draw(frame: np.ndarray, pose: BellyPose | None) -> np.ndarray:
    out = frame.copy()
    if pose is not None and pose.crossings_px is not None:
        for (u, v), name in zip(pose.crossings_px, ("far-left", "far-right", "near-left", "near-right")):
            cv2.drawMarker(out, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 80, 6)
            cv2.putText(out, name, (int(u) + 20, int(v) - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
    return out


def grab() -> np.ndarray | None:
    try:
        with urllib.request.urlopen(SERVER + "/camera/board/full", timeout=10) as r:
            frame = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                return frame
    except Exception:
        pass
    got = usb_camera.frames(1)
    return got[0] if got else None


def http(path: str, body: dict | None = None, timeout: float = 30.0):
    import json
    req = urllib.request.Request(SERVER + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def wait_idle(timeout: float = 40.0) -> bool:
    """Until the robot's job queue has nothing running or waiting (two looks in a row)."""
    end, idle = time.time() + timeout, 0
    while time.time() < end:
        st = http("/queue/status")
        idle = idle + 1 if not st["running"] and st["queued"] == 0 else 0
        if idle >= 2:
            return True
        time.sleep(0.5)
    return False


def calibrate(layout: Layout) -> int:
    """Stamp once where Pupper stands, and learn where the X lands from where the camera stood."""
    from stamp_plan import StampConfig
    trick = StampConfig.load().crouch_trick
    try:
        http("/health")
    except Exception as e:
        print(f"no robot server ({e}): start it with robot/start.sh")
        return 1
    a = grab()
    A = locate(a, layout) if a is not None else None
    if A is None or A.fit_px > MAX_FIT_PX:
        print("the belly camera doesn't see the grid: stand Pupper over the board (an empty cell) and try again")
        return 1
    print(f"standing: camera {A.height_cm:.1f} cm up over ({A.x:.1f}, {A.y:.1f}); crouching ({trick})...")
    res = http("/animation", {"animation_name": trick})
    if not res.get("success"):
        print(f"the robot refused the crouch: {res.get('message')}")
        return 1
    wait_idle()
    c = grab()
    C = locate(c, layout) if c is not None else None
    print("standing up...")
    http("/walking/activate", {})
    wait_idle()
    time.sleep(2.0)  # (the walking policy eases in)
    b = grab()
    B = locate(b, layout) if b is not None else None
    if B is None:
        print("standing again, the belly camera doesn't see the grid: can't look for the X")
        return 1
    old = Calibration.load()
    near = (A.xy + A.heading * old.ahead_cm + np.array([A.heading[1], -A.heading[0]]) * old.left_cm) if old else A.xy
    top_a, top_b = topdown(a, A, layout), topdown(b, B, layout)
    hit = find_new_x(top_a, top_b, near, radius_cm=8.0 if old else 20.0)
    from board_vision import TOPDOWN_PX_PER_CM as P
    out = top_b.copy()  # (what it found, to check by eye: ~/board_look/belly_calibrate_*.jpg)
    cv2.circle(out, (int(near[0] * P), int(near[1] * P)), int((8.0 if old else 20.0) * P), (255, 0, 0), 2)
    if hit is not None:
        cv2.drawMarker(out, (int(hit[0] * P), int(hit[1] * P)), (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
    cv2.circle(out, (int(A.x * P), int(A.y * P)), 6, (0, 200, 0), -1)  # (under the camera, standing)
    cv2.imwrite(str(DEBUG.parent / "belly_calibrate_before.jpg"), top_a)
    cv2.imwrite(str(DEBUG.parent / "belly_calibrate_after.jpg"), out)
    if hit is None:
        print("no new stamp-sized X found: is the stamp inked, and did it land on clean paper?")
        return 1
    hx, hy, ink_cm2 = hit
    ahead, left = landing_offset(A, (hx, hy))
    moved = landing_offset(A, C.xy)[0] if C is not None else None
    print(f"the X landed {abs(ahead):.1f} cm {'ahead of' if ahead > 0 else 'behind'} and {abs(left):.1f} cm to the"
          f" {'left' if left > 0 else 'right'} of the point under the camera ({ink_cm2:.1f} cm2 of ink)"
          + (f"; crouched, the camera went {-moved:.1f} cm back" if moved is not None else ""))
    cal = old or Calibration(0.0, 0.0, [])
    cal.samples.append({"ahead_cm": round(ahead, 2), "left_cm": round(left, 2), "height_cm": round(A.height_cm, 1),
                        "crouch_back_cm": None if moved is None else round(-moved, 2), "date": time.strftime("%Y-%m-%d %H:%M")})
    cal.samples = cal.samples[-10:]
    cal.ahead_cm = float(np.median([x["ahead_cm"] for x in cal.samples]))
    cal.left_cm = float(np.median([x["left_cm"] for x in cal.samples]))
    cal.save()
    spread = (f"; the {len(cal.samples)} stamps so far agree within"
              f" {max(abs(x['ahead_cm'] - cal.ahead_cm) for x in cal.samples):.1f} cm ahead,"
              f" {max(abs(x['left_cm'] - cal.left_cm) for x in cal.samples):.1f} cm left") if len(cal.samples) > 1 else ""
    print(f"saved {CALIBRATION}: the stamp lands {cal.ahead_cm:+.1f} cm ahead, {cal.left_cm:+.1f} cm left of the camera"
          f" (median of {len(cal.samples)}){spread}. Move Pupper to another empty spot and run it again for more.")
    return 0


STEP_TESTS = [  # (move, m/s or deg/s, seconds): each made there and back, so Pupper stays over the grid
    ("left", 0.2, 0.3), ("left", 0.2, 0.2), ("left", 0.15, 0.3), ("left", 0.1, 0.4),
    ("forward", 0.2, 0.3), ("forward", 0.2, 0.2), ("forward", 0.15, 0.3), ("forward", 0.1, 0.4),
    ("turn", 20.0, 0.3), ("turn", 20.0, 0.5),
]


STEPS_FILE = HERE / "belly_steps.yaml"


@dataclass
class Move:
    """One small timed move, and what it really does (measured from straight above)."""

    axis: str  # "left" or "forward"
    speed: float  # m/s, left / forward positive
    seconds: float
    forward_cm: float  # what it did: forward, left (cm), turned (deg, left positive)
    left_cm: float
    turned_deg: float


def load_moves(path: Path = STEPS_FILE) -> list[Move]:
    """Pupper's small moves as --steps measured them ([] if it hasn't)."""
    if not path.exists():
        return []
    d = yaml.safe_load(path.read_text()) or {}
    return [Move(m["move"], float(m["speed"]), float(m["seconds"]), float(m["forward_cm"]), float(m["left_cm"]),
                 float(m.get("turned_deg", 0.0))) for m in d.get("moves") or [] if m.get("move") in ("left", "forward")]


def _save_steps(rows: list) -> None:
    STEPS_FILE.write_text("# Written by board/belly.py --steps: Pupper's small moves, measured from straight above.\n"
                          + yaml.safe_dump({"date": time.strftime("%Y-%m-%d %H:%M"), "moves": rows}, sort_keys=False))


def _look(layout: Layout, n: int = 3) -> BellyPose | None:
    poses = [p for p in (locate(f, layout) for f in (grab() for _ in range(n)) if f is not None) if p is not None]
    if not poses:
        return None
    i = int(np.argsort([p.x for p in poses])[len(poses) // 2])  # (the middle one)
    return poses[i]


def steps(layout: Layout, resume: bool = False) -> int:
    """What Pupper's smallest moves really do, measured to the mm from straight above.
    resume: keep the moves already in belly_steps.yaml and measure only the rest (Pupper drifts:
    right steps go further than left ones, so a full run can walk the grid out of view)."""
    try:
        http("/health")
    except Exception as e:
        print(f"no robot server ({e}): start it with robot/start.sh")
        return 1
    rows = []
    if resume and STEPS_FILE.exists():
        rows = (yaml.safe_load(STEPS_FILE.read_text()) or {}).get("moves") or []
        print(f"keeping the {len(rows)} moves already in {STEPS_FILE.name}")
    done = {(r["move"], round(float(r["speed"]), 3), round(float(r["seconds"]), 3)) for r in rows}
    again = "put Pupper back over the middle of the grid and run python3 board/belly.py --steps --resume"
    print(f"{'move':28s} {'forward':>8s} {'left':>8s} {'turned':>8s}")
    for name, speed, secs in STEP_TESTS:
        for sign in (1, -1):
            if (name, round(sign * speed, 3), round(secs, 3)) in done:
                continue
            a = _look(layout)
            if a is None:
                print(f"the belly camera doesn't see the board: {again}")
                return 1
            body = {"seconds": secs, {"left": "left", "forward": "forward", "turn": "turn"}[name]: sign * speed}
            res = http("/board/nudge", body)
            if not res.get("success"):
                print(f"refused: {res.get('message')}")
                return 1
            wait_idle()
            b = _look(layout)
            if b is None:
                print(f"lost the board after that move: {again}")
                return 1
            fwd, left = landing_offset(a, b.xy)
            turned = math.degrees(math.atan2(a.heading[0] * b.heading[1] - a.heading[1] * b.heading[0],
                                             a.heading @ b.heading)) * -1  # (left positive)
            unit = "deg/s" if name == "turn" else "m/s"
            label = f"{name} {sign * speed:+.2f} {unit} x {secs:.1f} s"
            print(f"{label:28s} {fwd:+7.1f}  {left:+7.1f}  {turned:+7.1f}")
            rows.append({"move": name, "speed": sign * speed, "seconds": secs, "forward_cm": round(fwd, 2),
                         "left_cm": round(left, 2), "turned_deg": round(turned, 2)})
            _save_steps(rows)  # (after every move: a test cut short still keeps what it measured)
    print(f"saved {STEPS_FILE}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", help="a saved frame instead of the camera")
    ap.add_argument("--watch", action="store_true", help="keep looking")
    ap.add_argument("--calibrate", action="store_true", help="stamp once in place, to learn where the stamp lands")
    ap.add_argument("--steps", action="store_true", help="measure Pupper's smallest moves")
    ap.add_argument("--resume", action="store_true", help="with --steps: keep the moves already measured, do the rest")
    ap.add_argument("--scale", type=float, default=1.4, help="the board's make_board.py --scale (A3: 1.4)")
    args = ap.parse_args()
    layout = Layout(scale=args.scale)
    if args.calibrate:
        return calibrate(layout)
    if args.steps:
        return steps(layout, resume=args.resume)
    while True:
        frame = cv2.imread(args.image) if args.image else grab()
        if frame is None:
            print("no frame")
            return 1
        t0 = time.time()
        pose = locate(frame, layout)
        dt = time.time() - t0
        DEBUG.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(DEBUG), draw(frame, pose))
        if pose is None:
            print(f"can't find the grid's four crossings ({dt:.2f} s)")
        else:
            turned = math.degrees(math.atan2(pose.heading[0], -pose.heading[1]))  # + = turned right of square
            where = cell_under(layout, pose.xy)
            cell = (f"over cell {where[0]}, {where[1]:+.1f} cm right and {where[2]:+.1f} cm short of its middle"
                    if where else "not over the grid")
            seen = ("crossings" if pose.crossings_px is not None else "") + (
                (" + " if pose.crossings_px is not None else "") + f"markers {list(pose.markers)}" if pose.markers else "")
            print(f"camera {pose.height_cm:.1f} cm up, {cell}; Pupper turned {turned:+.1f} deg right of square;"
                  f" from {seen}, fit {pose.fit_px:.1f} px ({dt:.2f} s)")
        if not args.watch or args.image:
            return 0 if pose is not None else 1
        time.sleep(0.5)


if __name__ == "__main__":
    raise SystemExit(main())
