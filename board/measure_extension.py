#!/usr/bin/env python3
"""Measure where the extension sheet really lies, with the USB camera, and save it.

    python3 board/measure_extension.py              # measure and save board/extension.yaml
    python3 board/measure_extension.py --dry-run    # only show what it measures

The extension's markers (ids 4-6, make_board.py --extension) steer Pupper over the grid, so it
must know where they are to a few mm. Printed, they sit 22-30 cm beyond the board's far edge if
the sheet is taped exactly in place; this measures where they really are. From frames that show
at least two of the board's markers and two of the sheet's, it places the sheet's markers on the
floor, relative to the board, and saves that (board/extension.yaml). layout.py reads it: the next
stamping trip uses it, no restart. Measure again whenever the sheet (or the board) moves.

Stand Pupper on its side of the board, facing it, with its USB camera about over the board's near
edge, so that it sees the board's far markers (0, 1) and the sheet's. Both sheets must lie flat.
The robot server can be running (it lends a frame) or not (the camera is opened here).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import usb_camera  # noqa: E402
from board_vision import BoardReader, Located, unproject  # noqa: E402
from layout import EXTENSION_FILE, EXTENSION_IDS, MARKER_IDS, Layout  # noqa: E402

SERVER = "http://localhost:8000"
GOOD_FIT_CM = 0.5  # the sheet's corners must sit within this of one rigid sheet (else: not flat, or not one sheet)


def grab() -> np.ndarray | None:
    """A full-size frame: from the robot server if it runs (it has the camera), else straight from the camera."""
    try:
        with urllib.request.urlopen(SERVER + "/camera/board/full", timeout=10) as r:
            frame = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                return frame
    except Exception:
        pass
    got = usb_camera.frames(1)
    return got[0] if got else None


def rigid_fit(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The 2D rotation R and shift t that best put src on dst (least squares): dst ~ R @ src + t."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1.0, d]) @ u.T
    return R, cd - R @ cs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=1.4, help="the board's make_board.py --scale (A3: 1.4)")
    ap.add_argument("--frames", type=int, default=6, help="frames to measure from")
    ap.add_argument("--dry-run", action="store_true", help="only show what it measures; save nothing")
    args = ap.parse_args()
    layout = Layout(scale=args.scale)
    reader = BoardReader(layout, usb_camera.PARAMS)

    design, seen, ids = [], [], []
    for k in range(args.frames):
        frame = grab()
        if frame is None:
            print("no frame from the USB camera (unplugged?)")
            return 1
        # The camera's place from the board alone: its markers and grid crossings (read()), which pin
        # its tilt far better than markers in one row; else from its markers only.
        rd = reader.read(frame)
        if rd.found and rd.board_R is not None:
            board = Located(rd.board_R, np.asarray(rd.board_t).ravel(), rd.markers, 0.0)
            how = f"{len(rd.markers)} markers + grid"
        else:
            board = reader.locate(frame, ids=MARKER_IDS)
            how = "markers only"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sheet = reader._detect(gray, EXTENSION_IDS)
        if board is None or len(sheet) < 2:
            print(f"  frame {k + 1}: board markers {board.markers if board else 'fewer than 2'}, sheet markers"
                  f" {sorted(sheet)}: needs two of each (move Pupper so its USB camera sees both)")
            continue
        model = reader._model_for(frame)
        for mid, c in sheet.items():
            rays = unproject(model, c[:, 0], c[:, 1])[0]
            seen.append(np.array([board.floor_point(r) for r in rays]))
            design.append(layout.marker_corners(mid, measured=False))
            ids.append(mid)
        centres = {mid: seen[-len(sheet) + j].mean(axis=0) for j, mid in enumerate(sheet)}
        gaps = [f"{a}-{b} {np.linalg.norm(centres[a] - centres[b]):.1f}" for a, b in ((4, 5), (5, 6)) if a in centres and b in centres]
        print(f"  frame {k + 1}: board markers {board.markers} ({how}), sheet markers {sorted(sheet)};"
              f" measured apart (cm, printed 14.0): {', '.join(gaps) or '-'}")
        time.sleep(0.3)
    if not seen:
        print("no frame showed two of the board's markers and two of the sheet's: nothing measured")
        return 1

    src, dst = np.concatenate(design), np.concatenate(seen)
    R, t = rigid_fit(src, dst)
    off = np.linalg.norm((R @ src.T).T + t - dst, axis=1)
    fit_cm = float(np.sqrt(np.mean(off ** 2)))
    turned = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    middle = np.mean([layout.marker_corners(m, measured=False).mean(axis=0) for m in EXTENSION_IDS], axis=0)
    shift = R @ middle + t - middle
    print(f"\nthe sheet lies {abs(shift[0]):.1f} cm to Pupper's {'right' if shift[0] > 0 else 'left'} and"
          f" {abs(shift[1]):.1f} cm {'nearer the board' if shift[1] > 0 else 'further from the board'} than printed,"
          f" turned {abs(turned):.1f} deg {'clockwise' if turned > 0 else 'anticlockwise'} (seen from above)")
    for mid in sorted(set(ids)):
        mine = [o for o, i in zip(off.reshape(-1, 4), ids) if i == mid]
        print(f"  marker {mid}: its corners within {max(float(np.max(o)) for o in mine):.2f} cm of the fitted sheet")
    print(f"  fit: {fit_cm:.2f} cm rms")
    if fit_cm > GOOD_FIT_CM:
        print(f"the sheet's markers don't sit like one flat sheet (over {GOOD_FIT_CM} cm): flatten and tape it, then"
              " measure again. Nothing saved.")
        return 1
    if args.dry_run:
        print("(dry run: nothing saved)")
        return 0
    corners = {int(m): np.round((R @ layout.marker_corners(m, measured=False).T).T + t, 3).tolist() for m in EXTENSION_IDS}
    EXTENSION_FILE.write_text(
        "# Written by board/measure_extension.py: where the extension sheet's markers really are (board cm).\n"
        + yaml.safe_dump({"scale": args.scale, "measured": time.strftime("%Y-%m-%d %H:%M"),
                          "shift_cm": [round(float(shift[0]), 2), round(float(shift[1]), 2)],
                          "turned_deg": round(turned, 2), "fit_cm": round(fit_cm, 3), "corners": corners},
                         sort_keys=False))
    print(f"saved {EXTENSION_FILE}: the next stamping trip steers by it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
