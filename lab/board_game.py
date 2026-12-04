"""Tic-tac-toe: Pupper plays X on a printed board it reads with its camera, and
stamps its moves with a stamp under its chest.

The camera reading is board/board_vision.py (the same reader as board/look.py),
from the USB board camera (board/usb_camera.py) when it's plugged in: it can
sit anywhere, at any angle. Without it, Pupper's own fisheye camera reads.
Stamping always steers by Pupper's own camera (it needs Pupper's pose).
The rules, Pupper's moves and the referee are board/tictactoe.py; where Pupper
is on the board and how to walk the stamp over a cell is board/stamp_plan.py.
Gemini only talks: it never reads the board from the video and never picks
Pupper's move.

  new_game       who starts, how hard; the board must be empty. Pupper is X.
  look_at_board  the grid, whose turn it is, a win or draw, anything that
                 doesn't add up (two moves at once, a mark that changed)
  pupper_move    reads the board, then picks Pupper's move and stamps it: one
                 queued job walks the stamp over the cell, crouches, backs off
                 and looks to check. Without a stamp (board/stamp.yaml
                 enabled: false), the person draws Pupper's X instead.

Stamping, step by step (stamp_cell below): look, turn to face the board
squarely, step sideways until the stamp is in line with the cell, walk closer
while the board is still in view, then walk the last stretch blind (the board is
under Pupper by then) using the measured walk (board/walk_calibration.yaml),
crouch (board/stamp.yaml crouch_trick: stamp_press, push_up held at its lowest point for
crouch_hold_s), back off the same distance and look again.
"stop" cancels it like any move.

Cells are numbered 1 to 9 from Pupper's side: row 1 is the far row, and each
row starts on Pupper's left. The printed board's size: BOARD_SCALE in the
environment (make_board.py --scale), 1.4 for the A3 board (the default).
"""

from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass
import json
import math
import logging
import os
import queue
import random
import sys
import time
from pathlib import Path

from part3_follow import prepare_to_move
from part4_tricks import play_policy_trick, play_trick
from part5_interactive_action import interactive_action
from basics import stand_up
from robot_api import FELL_MESSAGE, LLM_CMD_RATE, LOCOMOTION, LOCOMOTION_CONTROLLER, WALK_READY_S, Result, Robot, with_note
from tool_registry import Param, tool

BOARD_DIR = Path(__file__).resolve().parent.parent / "board"
if str(BOARD_DIR) not in sys.path:
    sys.path.append(str(BOARD_DIR))  # last, so it never hides a lab/ or robot/ module
import stamp_plan as sp  # noqa: E402
import tictactoe as ttt  # noqa: E402
import numpy as np  # noqa: E402

log = logging.getLogger("behaviors")

BOARD_SCALE = float(os.environ.get("BOARD_SCALE", "1.4"))
DEBUG_DIR = Path.home() / "board_look"  # what Gemini's last look saw: gemini_*.jpg
CANT_SEE = ("Ask the person to lay the board flat with its near edge 15-20 cm in front of Pupper's"
            " face (Pupper standing), the \"Pupper's side\" edge towards Pupper.")
CANT_SEE_USB = ("Ask the person to check the board is flat, lit, and fully in view of the board camera"
                " (all four corner markers visible, nothing covering them).")
SETTLE_S = 0.5  # after a move, stand still this long before looking (as calibrate_walk.py does: the body stops swaying)
LOOK_FRAMES = 2  # a stamping look averages Pupper's pose over this many successive camera frames
LOOK_AGREE_CM = 2.0  # ... those further than this from the frames' median are a bad reading, dropped
HEIGHT_TOL_CM = 3.0  # ... as are those that put the lens this far off its standing height (a misread board)
FRAME_WAIT_S = 1.0  # wait at most this long for each next frame
CHECK_FIX_CM = 3.0  # the look just before the crouch: a stamp further off than this is walked back over the cell...
CHECK_MAX_CM = 15.0  # ... unless it's further off than this (more likely a bad pose than a bad walk): then crouch as planned
MIN_BURST_S = 0.3  # the walking policy doesn't take a step for a shorter burst (0.14 s moved nothing)
STUCK_FRACTION = 0.3  # a move that covers less than this of what it asked for didn't happen
STEP_BACK_CM = 8.0  # lost the board after a sideways step or a turn: move this much and look again
CLOSE_GAP_CM = 12.0  # nearer than this to the board's near edge, a lost board is too close (step back); further, too far
APPROACH_GAP_CM = 15.0  # further than this from the board's near edge, first walk in to HOME_GAP_CM...
HOME_GAP_CM = 10.0  # ... where Pupper reads the board best, before lining up
SURPRISE_CM, SURPRISE_DEG = 4.0, 8.0  # moving this much more than asked (or the wrong way): stop at once

_readers = {}  # "usb" / "own" -> BoardReader
_last_frame = {}  # "usb" / "own" -> the last frame read (for the trip log)
_usb_lock = __import__("threading").Lock()  # one grab from the USB camera at a time
game: ttt.Game | None = None  # the game being played, if any
# One move at a time. Gemini sometimes repeats a call after it's interrupted (2026-11-30: new_game came
# again while Pupper was stamping its first X and wiped the game; then pupper_move stamped cell 5 twice).
_turn_lock = asyncio.Lock()
BUSY = ("This was a repeat: your earlier call for this same move (reading the board, or stamping) is still"
        " running, and its reply comes in a moment. Wait for that one; don't repeat it. (This is only about this"
        " move: when the person plays their next move, call pupper_move as usual.)")
stamping = {"running": False, "cell": None, "result": None}  # the last stamping job
STAMP_MAX_S = 150.0  # a stamping job is over by then (one cancelled before it started never clears "running")


# ============================================================ reading the board
def _layout():
    from layout import Layout
    return Layout(scale=BOARD_SCALE)


def _read(jpeg: bytes | None, save_debug: bool = True):
    """Read the board from one of Pupper's own camera frames (JPEG), or, with
    None, from a fresh USB camera frame (slow: run it off the event loop).
    save_debug: write the debug images to DEBUG_DIR (slow-ish on the Pi)."""
    import cv2
    import numpy as np
    import usb_camera
    from board_vision import CAMERA_PARAMS, BoardReader

    which = "own" if jpeg is not None else "usb"
    if which not in _readers:
        _readers[which] = BoardReader(_layout(), CAMERA_PARAMS if which == "own" else usb_camera.PARAMS)
    if jpeg is None:
        with _usb_lock:
            frame = usb_camera.grab()
    else:
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    _last_frame[which] = frame
    reading = _readers[which].read(frame)
    if not save_debug:
        return reading
    try:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        prefix = "gemini_own_" if which == "own" and usb_board_camera() else "gemini_"  # keep the board camera's
        cv2.imwrite(str(DEBUG_DIR / f"{prefix}frame.jpg"), frame)
        for name, img in reading.debug.items():
            cv2.imwrite(str(DEBUG_DIR / f"{prefix}{name}.jpg"), img)
    except Exception:
        pass  # debug images are a convenience
    return reading


def usb_board_camera() -> bool:
    """The USB camera reads the board (it looks at it): not when it's under Pupper looking down."""
    import usb_camera
    return usb_camera.available() and usb_camera.MOUNT != "belly"


async def observe(robot: Robot, own: bool = False):
    """(reading, "") from the board camera, or (None, why not). own: Pupper's own
    camera even when the USB board camera is plugged in (stamping steers by it)."""
    if not own and usb_board_camera():
        reading = await asyncio.to_thread(_read, None)
        if reading is None:
            return None, "no frame from the USB board camera (unplugged, or busy in another program)"
        if not reading.found:
            return None, f"can't read the board: {reading.message}"
        return reading, ""
    msg = await _own_frame(robot)
    if msg is None:
        return None, "no camera frame yet: the camera isn't running"
    reading = await asyncio.to_thread(_read, bytes(msg.data))
    if reading is None:
        return None, "the camera frame could not be decoded"
    if not reading.found:
        return None, f"can't read the board: {reading.message}"
    return reading, ""


async def _own_frame(robot: Robot, newer_than=None, wait_s: float = 0.0):
    """The latest frame from Pupper's own camera (left in place for the next look and the
    web app); with newer_than (a frame message), a newer one, waiting up to wait_s. None if none."""
    end = robot.now() + wait_s
    while True:
        try:
            msg = robot.latest_image.get_nowait()
        except queue.Empty:
            msg = None
        if msg is not None:
            try:
                robot.latest_image.put_nowait(msg)
            except queue.Full:
                pass  # a newer frame came in meanwhile: it stays
            if msg is not newer_than:  # (each frame arrives as a new message)
                return msg
        if robot.now() >= end:
            return None
        await robot.sleep(0.02)


async def look_pose(robot: Robot, cal: sp.WalkCalibration, n: int = LOOK_FRAMES):
    """Pupper's pose on the board from n successive frames of its own camera, averaged:
    (reading, pose, spread_cm, why). reading is the last frame's that had a pose; spread_cm
    is how far the single frames' lens positions stray from the average. pose None: why."""
    poses, best, why, last = [], None, "", None
    for i in range(n):
        msg = await _own_frame(robot, last, FRAME_WAIT_S if last is not None else 0.0)
        if msg is None:
            why = why or "no camera frame (the camera isn't running)"
            break
        last = msg
        reading = await asyncio.to_thread(_read, bytes(msg.data), i == n - 1)
        if reading is None:
            why = "the camera frame could not be decoded"
        elif not reading.found or reading.board_R is None:
            why = f"can't read the board: {reading.message}" if not reading.found else "no pose"
        else:
            poses.append(sp.pose_from_board(reading.board_R, reading.board_t, cal.camera_yaw_deg))
            best = reading
    if not poses:
        return None, None, 0.0, why or "no pose"
    read = len(poses)
    height = cal.notes.get("lens_height_cm")  # Pupper's lens, standing (calibrate_walk.py measured it)
    if height:
        poses = [p for p in poses if abs(p.height_cm - float(height)) <= HEIGHT_TOL_CM]
    if poses:
        mid = np.median([p.xy for p in poses], axis=0)
        poses = [p for p in poses if float(np.linalg.norm(p.xy - mid)) <= LOOK_AGREE_CM]
    if not poses or (len(poses) < 2 and read > 1):  # one frame alone is trusted only if it's all that read the board
        return None, None, 0.0, f"a bad reading: the {read} frames that saw the board disagree"
    pose = sp.mean_pose(poses)
    spread = max(float(np.linalg.norm(p.xy - pose.xy)) for p in poses)
    return best, pose, spread, ""


async def read_board(robot: Robot, stay: bool = False, their_move: int | None = None) -> tuple[str | None, str]:
    """(board as 9 characters, "") from the board camera, or (None, why not). A cell
    the USB camera can't read (out of its frame, or covered) is read with Pupper's
    own camera instead, when that one reads it. Steering by the belly camera, Pupper
    walks onto the board to read it (_read_board_belly): stay, to stamp from there;
    then a board may come with a note (cells nobody saw, still "?")."""
    belly_mode = _belly_steering()
    if belly_mode is not None:
        return await _read_board_belly(robot, *belly_mode, stay, their_move)
    reading, why = await observe(robot)
    board = None if reading is None else "".join(m for row in reading.grid for m in row)
    if usb_board_camera() and reading is not None:
        hidden = [c.in_view < 0.98 for row in reading.cells for c in row]  # out of its frame
        if any(hidden):  # (a "?" it can see, ink of no clear shape, stays "?": never trust a blur over it)
            own, _ = await observe(robot, own=True)
            if own is not None:
                mine = "".join(m for row in own.grid for m in row)
                board = "".join(o if h else u for u, o, h in zip(board, mine, hidden))
    if board is None:
        if why.startswith("can't read") and usb_board_camera():
            return None, f"{why}. {CANT_SEE_USB}"
        return None, f"{why}. {CANT_SEE}" if why.startswith("can't read") else why
    return board, ""


def describe(board: str) -> str:
    """The grid as Gemini reads it."""
    rows = [f"  row {r + 1}: " + " ".join(board[r * 3:r * 3 + 3]) for r in range(3)]
    empty = [str(i + 1) for i in ttt.empty_cells(board)]
    text = (
        "The board from Pupper's side (row 1 is the far row; each row starts on Pupper's left;"
        " cells 1 to 9 the same way, 5 = center):\n" + "\n".join(rows)
        + f"\nEmpty cells: {', '.join(empty) or 'none'}."
    )
    unsure = [str(i + 1) for i, m in enumerate(board) if m == "?"]
    if unsure:
        text += (f" Cells {', '.join(unsure)} can't be read (blurry, covered, or outside the camera's view):"
                 " don't guess them. Ask the person to check nothing covers them and the whole board is in"
                 " view, then look again.")
    return text


def referee(board: str) -> str:
    """What the game makes of this board. It doesn't change the game: only pupper_move does (a look
    mid-game would take the person's move in early, or a misread, and pupper_move then finds nothing new)."""
    if game is None:
        return "No game is going: call new_game to start one."
    if "?" in board:
        return "Some cells couldn't be read just now; that doesn't matter to the game (pupper_move reads it again)."
    problems = game.problems(board)
    if problems:
        return ("That reading doesn't match the game Pupper remembers (" + "; ".join(problems)
                + "): it may be a misread. The game carries on: pupper_move reads the board again.")
    return copy.copy(game).status(board)


# ============================================================ stamping
# The longest timed move board/calibrate_walk.py measures, per axis (its DURATIONS: keep them
# the same): a longer walk is split into steps no longer than this, so each stays where the
# calibration is true (a long burst goes less far than the short ones extrapolate to).
LONGEST_CALIBRATED_S = {"forward": 0.55, "sideways": 0.7, "turn": 1.0}
# The shortest timed move that really moves, per axis. A forward burst under 0.3 s takes no
# step (0.14 s moved nothing). Turns: the calibration measured nothing under 0.5 s, and 0.3 s
# turn bursts of 5 deg each moved 0-6 deg in all (the stamping trips of 2026-11-28/29).
SHORTEST_BURST_S = {"forward": MIN_BURST_S, "sideways": MIN_BURST_S, "turn": 0.5}


def _axis(cal: sp.WalkCalibration, axis: str, amount: float) -> sp.Axis:
    """The calibration for walking `amount` along `axis` (walking back has its own, when measured)."""
    return cal.backward if axis == "forward" and amount < 0 and cal.backward else getattr(cal, axis)


async def drive(robot: Robot, axis: str, amount: float, cal: sp.WalkCalibration) -> Result | None:
    """Walk `amount` (cm forward or left, or degrees left) the calibrated way, in steps no
    longer than the calibration measured, and none shorter than the shortest burst that
    really moves. None when it went; a Result if it fell."""
    a = _axis(cal, axis, amount)
    step_max = a.rate * LONGEST_CALIBRATED_S[axis] + a.offset  # what the longest measured move covers
    steps = max(1, math.ceil(abs(amount) / step_max)) if step_max > 1.0 else 1
    while steps > 1 and a.seconds_for(amount / steps) < SHORTEST_BURST_S[axis]:
        steps -= 1  # fewer, longer steps: a too-short burst barely moves
    for _ in range(steps):
        fell = await _drive_once(robot, axis, amount / steps, a)
        if fell:
            return fell
    return None


async def _drive_once(robot: Robot, axis: str, amount: float, a: sp.Axis) -> Result | None:
    """One timed move, then stand still and let the body settle."""
    seconds = max(a.seconds_for(amount), SHORTEST_BURST_S[axis]) if abs(amount) > 0.05 else 0.0
    if seconds > 0:
        v = a.speed if amount > 0 else -a.speed
        vx, vy, wz = (v, 0.0, 0.0) if axis == "forward" else (0.0, v, 0.0) if axis == "sideways" else (0.0, 0.0, v)
        end = robot.now() + seconds
        while robot.now() < end - 1e-6:
            if robot.fallen:
                robot.send_speed(0, 0, 0)
                return Result(False, FELL_MESSAGE)
            robot.send_speed(vx, vy, wz)
            await robot.sleep(1.0 / LLM_CMD_RATE)
        robot.send_speed(0, 0, 0)
    await robot.sleep(SETTLE_S)
    return Result(False, FELL_MESSAGE) if robot.fallen else None


async def crouch(robot: Robot, cfg: sp.StampConfig, hold_trip: "Trip | None" = None, while_down=None) -> Result:
    """Press the stamp down with the crouch trick, and end standing in locomotion. A trick
    that stays down (stamp_press, an interactive trick) is held for crouch_hold_s, or with
    hold_trip until stamp_test_continue() (the person measures where it touches), then
    walking again rises through its exit clip; a playback trick (push_up) just plays.
    while_down: an async function run once the stamp is down (a look at where it touches)."""
    trick = robot.tricks.get(cfg.crouch_trick)
    if trick is None:
        return Result(False, f"the crouch trick {cfg.crouch_trick} isn't installed")
    res = await play_policy_trick(robot, trick)
    if not res.ok or not trick.interactive:
        return res
    if while_down is not None:
        await while_down()
    if hold_trip is not None:
        await _hold_over_cell(hold_trip, "crouched", HOLD_CROUCHED_MAX_S)
    end = robot.now() + (0.0 if hold_trip is not None else cfg.crouch_hold_s)
    while robot.now() < end:
        if robot.fallen:
            return Result(False, FELL_MESSAGE)
        await robot.sleep(0.1)
    if robot.fallen:
        return Result(False, FELL_MESSAGE)
    res = await robot.switch_to(LOCOMOTION_CONTROLLER)  # (rises through the trick's exit clip first)
    if not res.ok:
        return Result(False, f"held the crouch, but couldn't get back to walking: {res.message}")
    return Result(True, f"pressed for {cfg.crouch_hold_s:.1f} s, standing again")


# ------------------------------------------------------------ the trip log
TRIPS_LOG = DEBUG_DIR / "trips.jsonl"  # one line per stamping trip; survives restarts
TRIPS_DIR = DEBUG_DIR / "trips"  # each trip's looks, as images
KEEP_TRIPS = 30  # image folders kept (the log keeps every trip)


def _r(v, nd=1):
    return None if v is None else round(float(v), nd)


class Trip:
    """What one stamping trip saw and did, for board/trips.py (and for working out what goes wrong)."""

    def __init__(self, cell: int, target, cfg: sp.StampConfig, cal: sp.WalkCalibration):
        self.id = time.strftime("%Y%m%d-%H%M%S")
        self.dir = TRIPS_DIR / self.id
        self.n = 0
        self.rec = {"id": self.id, "cell": cell + 1, "target_cm": [_r(target[0]), _r(target[1])],
                    "stamp_behind_cm": cfg.stamp_behind_camera_cm, "stamp_left_cm": cfg.stamp_left_of_camera_cm,
                    "crouch_shift_cm": cfg.crouch_shift_cm, "crouch_trick": cfg.crouch_trick,
                    "camera_yaw_deg": cal.camera_yaw_deg, "steer_gain": cfg.steer_gain, "chunk_cm": cfg.chunk_cm,
                    "final_cm": cfg.final_cm, "steered_by": "own", "steps": [], "ok": None, "result": None,
                    "landing": None}

    def image(self, name: str, img) -> None:
        if img is None:
            return
        try:
            import cv2
            self.dir.mkdir(parents=True, exist_ok=True)
            if img.shape[1] > 1400:  # (a full-size USB frame: half size is plenty to look at)
                img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(self.dir / f"{self.n:02d}_{name}.jpg"), img)
            self.n += 1
        except Exception:
            pass

    def step(self, **kw) -> None:
        self.rec["steps"].append({k: (_r(v) if isinstance(v, float) else v) for k, v in kw.items()})

    def save(self) -> None:
        try:
            TRIPS_LOG.parent.mkdir(parents=True, exist_ok=True)
            with TRIPS_LOG.open("a") as f:
                f.write(json.dumps(self.rec) + "\n")
            if TRIPS_DIR.exists():
                import shutil
                for old in sorted(TRIPS_DIR.iterdir())[:-KEEP_TRIPS]:
                    shutil.rmtree(old, ignore_errors=True)
        except Exception as e:
            log.warning("couldn't save the trip log: %s", e)


# ------------------------------------------------------------ steering
MIN_CHUNK_CM = 6.0  # a chunk shorter than this is folded into the final stretch (a burst under 0.3 s doesn't step)
MAX_BLIND_STEPS = 2  # lost the board with more than blind_max_cm to go: walk at most this many chunks on, looking after each
MAX_STEER_WZ = 25.0  # deg/s: the most turning mixed into a forward walk
MAX_STEER_VY = 0.12  # m/s: the most sideways drift mixed into a forward walk


def _errors(pose: sp.Pose, target, cfg: sp.StampConfig) -> tuple[float, float, float]:
    """(forward cm, left cm) from the stamp to the target along Pupper's heading, and the
    degrees to turn (left +) to face the board squarely."""
    e = np.asarray(target, float) - sp.stamp_point(pose, cfg)
    return float(e @ pose.heading), float(e @ sp.left_of(pose.heading)), sp.turn_between(pose.heading, sp.FACING)


async def drive_steered(robot: Robot, forward_cm: float, left_cm: float, turn_deg: float,
                        cal: sp.WalkCalibration) -> Result | None:
    """Walk forward_cm, drifting left_cm and turning turn_deg (left +) on the way: small
    corrections ride on the forward walk, so they aren't held back by the shortest step."""
    a = cal.forward
    step_max = a.rate * LONGEST_CALIBRATED_S["forward"] + a.offset
    steps = max(1, math.ceil(abs(forward_cm) / step_max)) if step_max > 1.0 else 1
    turn_ratio = cal.turn.rate / cal.turn.speed if cal.turn.speed else 1.0  # deg turned per deg/s commanded, per s
    side_ratio = cal.sideways.rate / (cal.sideways.speed * 100) if cal.sideways.speed else 1.0
    for _ in range(steps):
        f, l, t = forward_cm / steps, left_cm / steps, turn_deg / steps
        seconds = max(a.seconds_for(f), MIN_BURST_S)
        wz = float(np.clip(t / seconds / max(0.3, turn_ratio), -MAX_STEER_WZ, MAX_STEER_WZ))
        vy = float(np.clip(l / seconds / max(0.3, side_ratio) / 100, -MAX_STEER_VY, MAX_STEER_VY))
        end = robot.now() + seconds
        while robot.now() < end - 1e-6:
            if robot.fallen:
                robot.send_speed(0, 0, 0)
                return Result(False, FELL_MESSAGE)
            robot.send_speed(a.speed, vy, wz)
            await robot.sleep(1.0 / LLM_CMD_RATE)
        robot.send_speed(0, 0, 0)
        await robot.sleep(SETTLE_S)
        if robot.fallen:
            return Result(False, FELL_MESSAGE)
    return None


def _turn_shift(forward_cm: float, turn_deg: float) -> float:
    """How far left a forward walk ends up when it turns turn_deg (left +) evenly on the way."""
    return forward_cm * math.sin(math.radians(turn_deg) / 2)


def smallest_step(a: sp.Axis, axis: str = "forward") -> float:
    """What the shortest burst the walking policy takes a step for covers."""
    return max(0.0, a.rate * SHORTEST_BURST_S[axis] + a.offset)


def worth_moving(cal: sp.WalkCalibration, axis: str, amount: float, tol: float) -> bool:
    """Whether moving `amount` along `axis` brings Pupper closer: it's more than tol, and more
    than half the shortest move on that axis. (Asked for less, Pupper still walks the shortest
    move: a 3 cm forward fix would walk ~7 cm and end up 4 cm past.)"""
    return abs(amount) > max(tol, smallest_step(_axis(cal, axis, amount), axis) / 2)


# ------------------------------------------------------------ the stamping job
async def stamp_cell(robot: Robot, cell: int, cfg: sp.StampConfig, cal: sp.WalkCalibration,
                     hold: bool = False, rest: bool = False, back_cm: float | None = None) -> Result:
    """The stamping job: walk the stamp over `cell` (0-8), crouch, back off, check where it
    landed. Every trip goes into the trip log (~/board_look/trips.jsonl). hold: stand still
    over the cell before crouching until stamp_test_continue() (for measuring by eye)."""
    target = _layout().cell_center(cell // 3, cell % 3)
    trip = Trip(cell, target, cfg, cal)
    stamping["trip"] = trip.id
    try:
        res = None
        if cfg.steer_camera == "belly":
            bcal = belly_calibration() if belly_camera() else None
            if bcal is not None:
                res = await _stamp_trip_belly(robot, cell, target, cfg, cal, trip, hold, bcal, rest, back_cm)
            if res is None:
                trip.rec["steered_by"] = ("own (the belly camera isn't calibrated: board/belly.py --calibrate)"
                                          if belly_camera() else "own (no belly camera)")
        elif cfg.steer_camera == "usb" and usb_board_camera():
            res = await _stamp_trip_usb(robot, cell, target, cfg, cal, trip, hold)  # None: it can't see the board
            if res is None:
                trip.rec["steered_by"] = "own (the USB camera couldn't see the board at the start)"
        if res is None:
            res = await _stamp_trip(robot, cell, target, cfg, cal, trip, hold)
    except asyncio.CancelledError:
        trip.rec.update(ok=False, result="cancelled (stop)")
        trip.save()
        raise
    trip.rec.update(ok=res.ok, result=res.message)
    trip.save()
    return res


async def _stamp_trip(robot: Robot, cell: int, target, cfg: sp.StampConfig, cal: sp.WalkCalibration,
                      trip: Trip, hold: bool = False) -> Result:
    res = await robot.switch_to(LOCOMOTION_CONTROLLER)  # standing, ready to walk
    if not res.ok:
        return res
    first, _ = await observe(robot)  # the board before the stamp (board camera if plugged in), to find the new X after
    before_top = first.top if first is not None else None
    trip.image("before_top", before_top)

    board_h = _layout().size[1]
    walked = 0.0  # forward cm walked on this trip, to walk back afterwards
    pose, asked, last, stuck = None, None, None, 0  # last pose, last move asked for, what it was, moves that didn't
    lost_steps = 0  # times it stepped to find the board again
    blind_steps = 0  # steps walked on without a look, the board in the camera's blind spot
    gap = None  # the board's near edge from the lens (cm): at the last look, then as the last move should leave it
    rest = None  # (forward, left, turn) still to do, as the last look and move leave it: for the blind finish

    for _ in range(cfg.max_steps):
        reading, now, spread, why = await look_pose(robot, cal)
        frame = _last_frame.get("own")
        trip.image("look", reading.debug.get("raw") if reading is not None else frame)
        if now is None:
            trip.step(kind="look", lost=why)
            if rest is not None and last == "chunk" and gap is not None and gap < CLOSE_GAP_CM:
                if rest[0] <= cfg.blind_max_cm or blind_steps >= MAX_BLIND_STEPS:
                    break  # over the board, which went out of view under Pupper: finish blind from the last look
                # Still too far to finish blind: the board is in the camera's blind spot (its near markers
                # under Pupper's nose, its far ones still too small to see). Walk on straight, look again.
                blind_steps += 1
                d = min(cfg.chunk_cm, rest[0] - cfg.final_cm)
                trip.step(kind="blind", forward=d)
                fell = await drive(robot, "forward", d, cal)
                if fell:
                    return fell
                walked += d
                gap -= d
                rest = (rest[0] - d, rest[1], rest[2])
                asked = None  # (the next look is two moves from the last one: don't judge either)
                continue
            if lost_steps < 2:  # (a sideways step or a turn took it out of view): step and look again
                lost_steps += 1
                # Close in, the board is under its face: step back. Far off, it's too small: step in.
                step = -STEP_BACK_CM if gap is None or gap < CLOSE_GAP_CM else STEP_BACK_CM
                trip.step(kind="find", forward=step)
                fell = await drive(robot, "forward", step, cal)
                if fell:
                    return fell
                walked += step
                if gap is not None:
                    gap -= step
                pose, asked, last, rest = None, None, None, None  # a fresh start from wherever it is now
                continue
            return await _back_off(robot, walked, cal, f"lost sight of the board ({why})")

        before, pose = pose, now
        gap = pose.y - board_h
        f, l, th = _errors(pose, target, cfg)
        entry = dict(kind="look", x=pose.x, y=pose.y, heading_deg=sp.turn_between(sp.FACING, pose.heading),
                     gap=gap, height=pose.height_cm, markers=len(reading.markers), marker_ids=list(reading.markers),
                     spread=spread, forward=f, left=l, turn=th)
        if before is not None and asked is not None:  # did the last move do what it was asked?
            fwd, lft, turned = sp.moved(before, pose)
            entry.update(asked=asked, moved={"forward": _r(fwd), "left": _r(lft), "turn": _r(turned)})
            axis = "turn" if last == "turn" else "sideways" if last == "sideways" else "forward"
            amount = asked[axis]
            got = {"forward": fwd, "sideways": lft, "turn": turned}[axis]
            limit = SURPRISE_DEG if axis == "turn" else SURPRISE_CM
            if abs(got - amount) > abs(amount) + limit or got * amount < 0 and abs(got) > limit:
                trip.step(**entry)
                robot.send_speed(0, 0, 0)
                return Result(False, f"stopped: asked to move {axis} {amount:+.1f}, Pupper moved {fwd:+.1f} cm"
                              f" forward, {lft:+.1f} cm left and turned {turned:+.1f} deg. Something is wrong"
                              " (slipping, the stamp catching, or the legs sagging): check Pupper before stamping"
                              " again")
            if abs(got) < STUCK_FRACTION * abs(amount) and axis != "turn":  # (a weak turn: the next look turns again)
                stuck += 1
                if stuck >= 2:
                    trip.step(**entry)
                    return await _back_off(robot, walked, cal, f"Pupper isn't moving for small corrections"
                                           f" ({axis} {amount:+.1f} moved {got:+.1f}): run board/calibrate_walk.py")
        trip.step(**entry)
        log.info("stamp %s: lens at (%.1f, %.1f) cm, %.0f cm up, %.0f cm from the board; stamp %+.1f cm forward,"
                 " %+.1f cm left, turn %+.1f deg", ttt.cell_name(cell), pose.x, pose.y, pose.height_cm, gap, f, l, th)

        g = cfg.steer_gain
        far = gap > APPROACH_GAP_CM and f > gap - HOME_GAP_CM
        if not far and abs(th) > cfg.big_turn_deg:  # badly turned: turn in place first
            last, asked, rest = "turn", {"turn": th}, None
            fell = await drive(robot, "turn", th, cal)
        elif not far and abs(l) > cfg.big_side_cm:  # far off to the side: step across first
            last, asked, rest = "sideways", {"sideways": l}, None
            fell = await drive(robot, "sideways", l, cal)
        elif f > cfg.final_cm + MIN_CHUNK_CM:  # a chunk forward, steering out part of the error on the way
            d = min(cfg.chunk_cm, f - cfg.final_cm, gap - HOME_GAP_CM if far else cfg.chunk_cm)
            d = max(d, MIN_CHUNK_CM)
            turn = g * th
            left = g * l - _turn_shift(d, turn)
            last, asked = "chunk", {"forward": d, "left": left, "turn": turn}
            rest = (f - d, l * (1 - g), th * (1 - g))
            walked += d
            gap -= d
            fell = await drive_steered(robot, d, left, turn, cal)
        else:
            rest = (f, l, th)  # close enough: walk the rest, correcting what's left on the way
            break
        if fell:
            return fell
        if abs(walked) > cfg.max_walk_cm:
            return await _back_off(robot, walked, cal, "the walk got too long; gave up")
    else:
        return await _back_off(robot, walked, cal, f"couldn't line up with {ttt.cell_name(cell)} in {cfg.max_steps} looks")

    fr, lr, tr = rest
    trip.step(kind="final", forward=fr, left=lr, turn=tr)
    if abs(walked + fr) > cfg.max_walk_cm or fr < -cfg.blind_max_cm or fr > cfg.blind_max_cm + cfg.chunk_cm:
        return await _back_off(robot, walked, cal, f"the plan was off ({fr:+.1f} cm to go); gave up")
    if fr > 0.5:
        fell = await drive_steered(robot, fr, lr - _turn_shift(fr, tr), tr, cal)
    else:
        fell = await drive(robot, "forward", fr, cal) if fr < -0.5 else None
    walked += fr
    if fell:
        return fell
    if cfg.turn_left_before_crouch_deg > 0:  # (no look: the one here, the board under Pupper's nose, is the worst)
        trip.step(kind="turn_left", turn=cfg.turn_left_before_crouch_deg)
        fell = await drive(robot, "turn", cfg.turn_left_before_crouch_deg, cal)
        if fell:
            return fell
    fell, fixed = await _check_before_crouch(robot, target, cfg, cal, trip)
    walked += fixed
    if fell:
        return fell
    return await _press_and_check(robot, cell, target, cfg, cal, trip, hold, walked, before_top)


async def _press_and_check(robot: Robot, cell: int, target, cfg: sp.StampConfig, cal: sp.WalkCalibration,
                           trip: Trip, hold: bool, walked: float, before_top, while_down=None) -> Result:
    """Lined up: crouch, back off what the trip walked, and find where the X landed."""
    from landing import find_landing

    # Holding for a measurement: down on the paper with a crouch that stays down (the stamp
    # stands crouch_shift_cm past the cell until it crouches), else standing over the cell.
    trick = robot.tricks.get(cfg.crouch_trick)
    holds_down = trick is not None and trick.interactive
    if hold and not holds_down:
        await _hold_over_cell(trip, "standing", HOLD_MAX_S)
    res = await crouch(robot, cfg, trip if hold and holds_down else None, while_down)
    stamping["crouched"] = True
    if not res.ok:
        return res
    back = await _back_off(robot, walked, cal, "")
    if not back.ok:
        return back

    reading, why = await observe(robot)  # the board after (board camera if plugged in)
    if reading is None:
        return Result(True, f"stamped {ttt.cell_name(cell)}, but can't see the board to check ({why})")
    trip.image("after_top", reading.top)
    hit = find_landing(before_top, reading.top, _layout(), target)
    if hit is not None:
        trip.rec["landing"] = {"x": _r(hit.x), "y": _r(hit.y), "short_cm": _r(hit.short_cm),
                               "right_cm": _r(hit.right_cm), "ink_cm2": _r(hit.ink_cm2)}
        log.info("stamp %s: %s", ttt.cell_name(cell), hit.describe())
    where = f" ({hit.describe()})" if hit is not None else ""
    mark = reading.grid[cell // 3][cell % 3]
    if mark == "X":
        return Result(True, f"stamped an X in {ttt.cell_name(cell)}{where}")
    return Result(False, f"crouched over {ttt.cell_name(cell)}, but it shows {mark!r}, not an X{where}")


async def _check_before_crouch(robot: Robot, target, cfg: sp.StampConfig, cal: sp.WalkCalibration,
                               trip: Trip) -> tuple[Result | None, float]:
    """Look once more after the blind walk, just before crouching: the board is mostly under
    Pupper by now, so the pose is rough, but it catches a big miss. A stamp more than
    CHECK_FIX_CM off (and less than CHECK_MAX_CM: further is more likely a bad pose) is walked
    back over the cell, forward first, then sideways, each only if the shortest step there
    gets it closer (worth_moving). (fell, forward cm walked)."""
    reading, pose, spread, why = await look_pose(robot, cal)
    trip.image("check", reading.debug.get("raw") if reading is not None else _last_frame.get("own"))
    if pose is None:
        trip.step(kind="check", lost=why)
        return None, 0.0
    f, l, th = _errors(pose, target, cfg)
    off = math.hypot(f, l)
    entry = dict(kind="check", x=pose.x, y=pose.y, markers=len(reading.markers), marker_ids=list(reading.markers),
                 spread=spread, forward=f, left=l, turn=th)
    if not cfg.fix_before_crouch:
        trip.step(**entry, action="none: fixing before the crouch is off (stamp.yaml)")
        return None, 0.0
    if not CHECK_FIX_CM < off <= CHECK_MAX_CM:
        trip.step(**entry, action="none" if off <= CHECK_FIX_CM else "ignored: implausible")
        return None, 0.0
    fix_f = worth_moving(cal, "forward", f, CHECK_FIX_CM / 2)
    fix_l = worth_moving(cal, "sideways", l, CHECK_FIX_CM / 2)
    if not (fix_f or fix_l):
        trip.step(**entry, action="none: smaller than Pupper's shortest step")
        return None, 0.0
    trip.step(**entry, action="fix" + (" forward" if fix_f else "") + (" sideways" if fix_l else ""))
    log.info("stamp: the check before crouching has it %.1f cm off (fwd %+.1f, left %+.1f): fixing", off, f, l)
    walked = 0.0
    if fix_f:
        fell = await drive(robot, "forward", f, cal)
        if fell:
            return fell, walked
        walked += f
    if fix_l:
        fell = await drive(robot, "sideways", l, cal)
        if fell:
            return fell, walked
    return None, walked


HOLD_MAX_S = 300.0  # holding standing over the cell for a measurement: crouch anyway after this long
HOLD_CROUCHED_MAX_S = 60.0  # ... or crouched, the stamp on the paper (the legs work hard down there)
_go_on: asyncio.Event | None = None  # set by stamp_test_continue(): the hold is over


async def _hold_over_cell(trip: Trip, how: str, max_s: float) -> None:
    """Hold still ("standing" over the cell, or "crouched" with the stamp on the paper) until the
    person has measured where the stamp is (stamp_test.py), or max_s."""
    global _go_on
    _go_on = asyncio.Event()
    stamping["holding"] = how
    trip.rec["held"] = how
    try:
        await asyncio.wait_for(_go_on.wait(), max_s)
    except asyncio.TimeoutError:
        pass
    finally:
        stamping["holding"] = False
        _go_on = None


async def _back_off(robot: Robot, walked: float, cal: sp.WalkCalibration, why: str) -> Result:
    """Walk back what this trip walked forward, so Pupper can see the board again."""
    fell = await drive(robot, "forward", -walked, cal) if abs(walked) > 0.5 else None
    if fell:
        return fell
    return Result(not why, why or "backed off")


BACK_CHECK_CM = 14.0  # a game's back-off to rest: stop this far short of rest (44 cm), still over the grid, and
# look once: from ~30 cm the belly camera finds the grid's crossings (to the mm); from 36 cm (8 short) it saw the
# grid by its corner markers at best, or not at all (2026-12-02)
BACK_AGREE_CM = 12.0  # ... a look there further than this from where the walk should have put it is a misread
BACK_SIDE_CM = 3.0  # ... and from there step back over to the middle column when further off it than this
BACK_MAX_SIDE = 2  # ... in at most this many small sideways moves


async def _back_to_rest_belly(robot: Robot, cfg: sp.StampConfig, cal: sp.WalkCalibration, bcal, trip,
                              here, walked: float) -> Result:
    """A game's back-off after the stamp, to rest, by where the belly camera puts Pupper (here: its last
    look over the cell), not by adding up the trip's moves: that walked back to wherever the trip began,
    if further back than rest, plus every move's error, so each move started further back than the last
    (2026-12-01/02: 4 to ~25 cm too far back). Walks most of the way, looks once while still over the
    grid (to the mm there), squares up over the middle column, then walks the last BACK_CHECK_CM."""
    import belly
    if here is None:  # no look to go by: what the trip walked, as before
        return await _back_off(robot, walked, cal, "")
    layout = _layout()
    rest = _rest_y()
    first = rest - BACK_CHECK_CM - here.y
    if first > 0.5:
        fell = await drive(robot, "forward", -first, cal)
        if fell:
            return fell
    expect = here.y + max(first, 0.0)
    bp, pose, _, why = await look_belly(robot, cfg, bcal)
    if bp is not None and abs(bp.y - expect) <= BACK_AGREE_CM:
        y = bp.y
        trip.step(kind="back_check", camera="belly", x=_r(bp.x), y=_r(bp.y), expect_y=_r(expect))
        if abs(bp.y - expect) > 2.0:
            log.info("backing off: the look puts the camera at y %.1f, the walk should have put it at %.1f",
                     bp.y, expect)
        mid_x = layout.grid_origin[0] + 1.5 * layout.cell
        off = float(np.array([mid_x - bp.x, 0.0]) @ sp.left_of(pose.heading))  # cm to its left
        sideways = [m for m in belly.load_moves() if m.axis == "left"]
        for _ in range(BACK_MAX_SIDE if sideways else 0):  # (a side column's stamp: it walked over to it)
            if abs(off) <= BACK_SIDE_CM:
                break
            side = min(sideways, key=lambda m: abs(off - m.left_cm))
            if abs(off - side.left_cm) >= abs(off) - 0.5:
                break
            trip.step(kind="back_side", left=_r(side.left_cm), off=_r(off))
            fell = await _nudge(robot, side)
            if fell:
                return fell
            off -= side.left_cm
            y -= side.forward_cm
    else:
        y = expect
        lost = (f"a look at y {bp.y:.1f}, not near {expect:.1f}" if bp is not None
                else why or "the belly camera doesn't see the grid")
        log.info("backing off: %s; walking the rest by estimate", lost)
        trip.step(kind="back_check", camera="belly", lost=lost)
    last = rest - y
    if abs(last) > 0.5:
        fell = await drive(robot, "forward", -last, cal)
        if fell:
            return fell
    return Result(True, "backed off to rest")


# ------------------------------------------------------------ steering by the USB camera
# The USB camera is sharp (5x the fisheye's pixels per degree) and, with the extension sheet
# laid beyond the board, keeps markers in view right up to the crouch: Pupper looks after every
# move, and lines the stamp up to within forward_tolerance_cm / lateral_tolerance_cm.
USB_MAX_FIT_PX = 10.0  # a USB look whose markers fit together worse than this (full-size frame) isn't trusted
CELL_OK_CM = 3.0  # out of small moves: still crouch if the stamp is this close (a 17 mm X still lands inside a 7.5 cm cell)
MAX_RETREATS = 2  # backing off to come back in one whole step (a move shorter than the shortest step)
_usb_reader = None


def _usb_locate(frames: list) -> list:
    global _usb_reader
    import usb_camera
    from board_vision import BoardReader
    if _usb_reader is None:
        _usb_reader = BoardReader(_layout(), usb_camera.PARAMS)
    return [_usb_reader.locate(f) for f in frames]


def usb_pose(loc, cfg: sp.StampConfig) -> sp.Pose:
    """Pupper's pose from where the USB camera is: the point under the fisheye's lens (the stamp
    is measured from it), Pupper's heading, and the USB lens's height."""
    p = sp.pose_from_board(loc.R, loc.t, cfg.usb_yaw_deg)
    xy = p.xy - p.heading * cfg.usb_ahead_of_fisheye_cm
    return sp.Pose(float(xy[0]), float(xy[1]), p.heading, p.height_cm)


async def look_usb(robot: Robot, cfg: sp.StampConfig, n: int = LOOK_FRAMES):
    """Pupper's pose from n successive USB camera frames, each located by whichever markers it
    sees (the board's, the extension sheet's); the frames that agree, averaged.
    (location, pose, spread_cm, why): pose None if it can't tell, and why."""
    import usb_camera

    def grab_and_locate():
        with _usb_lock:
            frames = usb_camera.frames(n)
        return frames, _usb_locate(frames)

    frames, locs = await asyncio.to_thread(grab_and_locate)
    if not frames:
        return None, None, 0.0, "no frame from the USB camera"
    _last_frame["usb"] = frames[-1]
    scale = 2048 / frames[-1].shape[1]  # (the fit limit is for a full-size frame)
    found = [loc for loc in locs if loc is not None]
    good = [loc for loc in found if loc.rms_px * scale <= USB_MAX_FIT_PX]
    if not good:
        if found:
            return None, None, 0.0, (f"its markers don't fit together ({found[0].rms_px * scale:.0f} px off): a sheet"
                                     " not flat, or the extension not where it was measured")
        return None, None, 0.0, "the USB camera sees fewer than two markers"
    poses = [(loc, usb_pose(loc, cfg)) for loc in good]
    mid = np.median([p.xy for _, p in poses], axis=0)
    keep = [(loc, p) for loc, p in poses if float(np.linalg.norm(p.xy - mid)) <= LOOK_AGREE_CM]
    if not keep or (len(keep) < 2 and len(poses) > 1):
        return None, None, 0.0, "a bad reading: the USB frames disagree"
    pose = sp.mean_pose([p for _, p in keep])
    spread = max(float(np.linalg.norm(p.xy - pose.xy)) for _, p in keep)
    return keep[-1][0], pose, spread, ""


BELLY_MAX_FIT_PX = 12.0  # 4 crossings that fit a flat board worse than this (2 mm at ~60 px/cm) aren't the grid
# Standing, the belly camera is 11-12.7 cm up. Lines that aren't the grid (paper edges, the markers,
# far off) can still fit a square, from somewhere else: 2026-11-30 two such looks put it 15.3 and 13.3 cm
# up, turned 60 and 50 deg, and Pupper turned that much. A look this far off standing height is dropped ...
BELLY_HEIGHT_CM = (10.0, 14.0)
# ... and, lining up, so is one this far from where the move should have left it (cm, deg), unless the
# next look agrees with it (then Pupper really did slip that far).
JUMP_CM, JUMP_DEG = 10.0, 25.0
_belly_last: dict = {}  # the last belly look that saw the grid: its frame and BellyPose (to find the new X after)


def belly_calibration():
    """The belly camera's calibration (board/belly.py --calibrate), or None."""
    import belly
    return belly.Calibration.load()


def belly_camera() -> bool:
    import usb_camera
    return usb_camera.available() and usb_camera.MOUNT == "belly"


def belly_pose(bp, bcal, cfg: sp.StampConfig) -> sp.Pose:
    """A belly look as the stamping's pose: placed so that stamp_point() is where the belly camera
    says the stamp lands (bcal: from where it stands, ahead and left along its heading)."""
    h = bp.heading
    landing = bp.xy + h * bcal.ahead_cm + sp.left_of(h) * bcal.left_cm
    xy = landing + h * (cfg.stamp_behind_camera_cm + cfg.crouch_shift_cm) - sp.left_of(h) * cfg.stamp_left_of_camera_cm
    return sp.Pose(float(xy[0]), float(xy[1]), h, bp.height_cm)


async def look_belly(robot: Robot, cfg: sp.StampConfig, bcal, n: int = LOOK_FRAMES):
    """Pupper's pose from n successive belly camera frames, each from the grid's 4 crossings
    (board/belly.py), the ones that agree averaged. (belly pose, pose, spread_cm, why)."""
    import belly
    import usb_camera

    def grab_and_locate():
        import cv2
        with _usb_lock:
            frames = usb_camera.frames(n)
        # Half size: still ~30 px per cm from down there, and 4x faster to read.
        frames = [cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2), interpolation=cv2.INTER_AREA)
                  if f.shape[1] > 1400 else f for f in frames]
        return frames, [belly.locate(f, _layout()) for f in frames]

    frames, found = await asyncio.to_thread(grab_and_locate)
    if not frames:
        return None, None, 0.0, "no frame from the belly camera"
    _last_frame["usb"] = frames[-1]
    good = [(f, bp) for f, bp in zip(frames, found) if bp is not None and bp.fit_px <= BELLY_MAX_FIT_PX
            and BELLY_HEIGHT_CM[0] <= bp.height_cm <= BELLY_HEIGHT_CM[1]]
    if not good:
        return None, None, 0.0, "the belly camera doesn't see the grid"
    poses = [(f, bp, belly_pose(bp, bcal, cfg)) for f, bp in good]
    mid = np.median([p.xy for _, _, p in poses], axis=0)
    keep = [x for x in poses if float(np.linalg.norm(x[2].xy - mid)) <= LOOK_AGREE_CM]
    if not keep or (len(keep) < 2 and len(poses) > 1):
        return None, None, 0.0, "a bad reading: the belly frames disagree"
    pose = sp.mean_pose([p for _, _, p in keep])
    spread = max(float(np.linalg.norm(p.xy - pose.xy)) for _, _, p in keep)
    _belly_last.update(frame=keep[-1][0], pose=keep[-1][1])
    return keep[-1][1], pose, spread, ""


async def _press_and_check_belly(robot: Robot, cell: int, target, cfg: sp.StampConfig, cal: sp.WalkCalibration,
                                 trip: Trip, hold: bool, walked: float, bcal, rest: bool = False) -> Result:
    """Lined up by the belly camera: crouch, then (before backing off, still over the cell) find
    the new X from the same camera, then back off (rest: a game's stamp, all the way back to rest,
    checked by the camera on the way)."""
    import belly
    from landing import Landing

    before_frame, before_bp = _belly_last.get("frame"), _belly_last.get("pose")
    # Over the cell, about to crouch: is it free? A misread board (the person's O read in another cell)
    # had Pupper stamp right on top of their O (2026-12-01, board/game_sim.py). From straight above, the
    # belly camera reads the cell well: an O there, and it doesn't stamp; the game reads the board again.
    if before_frame is not None and before_bp is not None and before_bp.crossings_px is not None:
        here = (await asyncio.to_thread(belly.read_cells, before_frame, before_bp, _layout()))[cell]
        if here.in_view >= belly.CELL_SEEN and here.mark == "O":
            stamping["occupied"] = True
            trip.step(kind="occupied", mark=here.mark, hole=here.hole)
            log.warning("stamp %s: there's an O there already; not stamping over it", ttt.cell_name(cell))
            back = (await _back_to_rest_belly(robot, cfg, cal, bcal, trip, before_bp, walked) if rest
                    else await _back_off(robot, walked, cal, ""))
            return back if not back.ok else Result(False, f"{ttt.cell_name(cell)} already has an O: not stamped")
    trick = robot.tricks.get(cfg.crouch_trick)
    holds_down = trick is not None and trick.interactive
    if hold and not holds_down:
        await _hold_over_cell(trip, "standing", HOLD_MAX_S)

    async def while_down():  # how far the crouch takes the camera back (it may not see the grid from down there)
        bp, _, _, why = await look_belly(robot, cfg, bcal)
        if bp is None or before_bp is None:
            trip.step(kind="touch", camera="belly", lost=why or "no standing look")
            return
        ahead, left = belly.landing_offset(before_bp, bp.xy)
        trip.step(kind="crouched", camera="belly", back_cm=-ahead, left_cm=left, height=bp.height_cm)

    res = await crouch(robot, cfg, trip if hold and holds_down else None, while_down)
    stamping["crouched"] = True
    if not res.ok:
        return res
    after_bp, after_pose, _, why = await look_belly(robot, cfg, bcal)  # standing again, over the cell
    hit = None
    if after_bp is not None and before_bp is not None:
        layout = _layout()
        before_top = belly.topdown(before_frame, before_bp, layout)
        after_top = belly.topdown(_belly_last["frame"], after_bp, layout)
        trip.image("before_top", before_top)
        trip.image("after_top", after_top)
        found = belly.find_new_x(before_top, after_top, target, radius_cm=layout.cell)
        if found is not None:
            hx, hy, ink_cm2 = found
            hit = Landing(hx, hy, short_cm=hy - target[1], right_cm=hx - target[0], ink_cm2=ink_cm2)
    if hit is not None:
        # Not trusted yet (2026-11-29: the picture after the stamp comes out brighter, and old ink then
        # looks new): kept apart as landing_auto, so the summaries go by what the person measures.
        trip.rec["landing_auto"] = {"x": _r(hit.x), "y": _r(hit.y), "short_cm": _r(hit.short_cm),
                                    "right_cm": _r(hit.right_cm), "ink_cm2": _r(hit.ink_cm2)}
        log.info("stamp %s: the belly camera's guess (not trusted yet): %s", ttt.cell_name(cell), hit.describe())
    if after_pose is not None:  # square up before backing off (the X is down: a turn can't move it now). Turned
        turn = sp.turn_between(after_pose.heading, sp.FACING)  # 10-15 deg, a 25 cm back-off drifted 6-9 cm sideways,
        if abs(turn) > BACK_SQUARE_DEG:  # and the next walk in to read went up the board's edge, reading nothing
            trip.step(kind="turn", turn=turn, note="square up before backing off")
            fell = await drive(robot, "turn", turn, cal)
            if fell:
                return fell
    back = (await _back_to_rest_belly(robot, cfg, cal, bcal, trip, after_bp or before_bp, walked) if rest
            else await _back_off(robot, walked, cal, ""))
    if not back.ok:
        return back
    return Result(True, f"crouched over {ttt.cell_name(cell)}: check where the X landed by eye")


BELLY_APPROACH_CM = 8.0  # walking straight in: this far between looks down, until the grid is under the camera
FAR_CM, NEAR_CM = 8.0, 4.0  # further than FAR_CM to go: a whole step in, leaving about NEAR_CM for the small moves
MAX_STEPS_IN = 8
BELLY_MAX_APPROACH = 8  # ... at most this many steps


async def _nudge(robot: Robot, move) -> Result | None:
    """One small measured move (belly.Move): its speed for its seconds, then stand still. None
    when done; a Result if Pupper fell."""
    vx, vy = (move.speed, 0.0) if move.axis == "forward" else (0.0, move.speed)
    end = robot.now() + move.seconds
    while robot.now() < end - 1e-6:
        if robot.fallen:
            robot.send_speed(0, 0, 0)
            return Result(False, FELL_MESSAGE)
        robot.send_speed(vx, vy, 0.0)
        await robot.sleep(1.0 / LLM_CMD_RATE)
    robot.send_speed(0, 0, 0)
    await robot.sleep(SETTLE_S)
    return Result(False, FELL_MESSAGE) if robot.fallen else None


async def _stamp_trip_belly(robot: Robot, cell: int, target, cfg: sp.StampConfig, cal: sp.WalkCalibration,
                            trip: Trip, hold: bool, bcal, rest: bool = False, back_cm: float | None = None) -> Result:
    """The stamping trip steered by the belly camera alone. Pupper starts square in front of the
    board, so it walks straight in, looking down after each step, until the grid is under it;
    then lines the stamp up with its measured small moves, one at a time, each checked from
    straight above (no fisheye)."""
    res = await robot.switch_to(LOCOMOTION_CONTROLLER)  # standing, ready to walk
    if not res.ok:
        return res
    trip.rec["steered_by"] = "belly"
    _belly_last.clear()
    walked = 0.0  # forward cm walked, to walk back afterwards
    bp = pose = None
    expect = (_belly_in["y"] if _belly_in["in"] else _belly_where["y"]) if rest else None
    for i in range(BELLY_MAX_APPROACH + 1):  # 1. straight in
        if i == 0 and expect is not None:
            bp, pose, spread, why = await _first_look(robot, cfg, bcal, expect)
        else:
            bp, pose, spread, why = await look_belly(robot, cfg, bcal)
        trip.image("look", _last_frame.get("usb"))
        if pose is not None:
            break
        if i == BELLY_MAX_APPROACH:
            return await _back_off(robot, walked, cal, f"walked {walked:.0f} cm in, and the belly camera never saw the"
                                   f" grid ({why}): python3 board/belly.py shows what it sees")
        if i == 0 and FISHEYE_FIRST:  # resting back from the board: the fisheye sees it, so walk in by that
            led = await _fisheye_lead_in(robot, cfg, cal, _approach_y())
            if isinstance(led, Result):
                return led
            if led is not None:
                trip.step(kind="approach", forward=led, by="fisheye")
                walked += led
                continue
        trip.step(kind="approach", forward=BELLY_APPROACH_CM, lost=why)
        fell = await drive(robot, "forward", BELLY_APPROACH_CM, cal)
        if fell:
            return fell
        walked += BELLY_APPROACH_CM

    if rest:  # (a game's stamp: back off to rest afterwards, for the person's turn, not just to where it began)
        walked += max(0.0, _rest_y() - (bp.y + walked))
    out, lined = await _belly_line_up(robot, target, cfg, cal, trip, bcal, (bp, pose, spread), ttt.cell_name(cell))
    walked += lined
    if back_cm is not None:  # (a stamping test: just off the X, so the person can see it; not all the way back)
        walked = back_cm
    if isinstance(out, Result):
        return out  # (it fell)
    if out is not None:
        return await _back_off(robot, walked, cal, out)
    return await _press_and_check_belly(robot, cell, target, cfg, cal, trip, hold, walked, bcal,
                                        rest=rest and back_cm is None)


# ------------------------------------------------------------ reading the board from the belly
# (2026-11-29) Resting off the grid on the person's turn, the belly camera can't read the marks.
# On Pupper's turn it walks straight in, looking down every READ_STEP_CM, until it's over the
# middle square: its front feet and the clear tube in front of the camera hide a different few
# cells from each stop, so each cell is taken from the nearest stop that saw all of its middle.
# Then it stamps from there, and backs off to rest (REST_GAP_CM) for the person's turn.
REST_GAP_CM = 15.0  # resting: the camera this far beyond the grid's near edge (its front feet off the grid)
READ_STEP_CM = 5.0  # walking in to read: a look every this far ...
READ_END_CM = 1.0  # ... until the camera is over the middle square, this far short of its middle
READ_MAX_STOPS = 12
READ_SQUARE_DEG = 6.0  # walking in to read, square up when turned more than this
READ_CENTRE_CM = 3.0  # ... and step back over to the middle column when further off it than this
READ_MAX_CENTRE = 3  # ... at most this many times
READ_WAIT_S = 120.0  # pupper_move waits at most this long for the walk in and the reading
READ_EXTRA_LOOKS = 3  # cells still unseen once over the middle square: at most this many more looks, a step in or back
READ_IN_MOST_CELLS = 0.8  # ... going no further in than the camera this many cells past the grid's far edge
_belly_in: dict = {"in": False, "y": None}  # walked in to read and stayed (y: the camera, board cm)
_last_read: dict = {}  # the last belly reading, as read: raw (9 marks, "?" unsure or unseen), unseen (cells)
READ_START_CM = 5.0  # walking in to read starts with the camera this far past the grid's near edge (from
# there it sees the near row): already further in, it backs up there first


WALK_AGREE_CM = 4.0  # two looks a walk apart agree when they differ by the walk to within this (an 8 cm step
# measured 6.5 cm on 2026-12-02)
FIRST_LOOK_CM = 20.0  # a walk's first look further than this from where Pupper should be: look again (a back-off
# can land several cm off; the misread one was 36 cm off)
_belly_where: dict = {"y": None}  # where the belly camera should be (board y), after backing off to rest


async def _first_look(robot: Robot, cfg: sp.StampConfig, bcal, expect_y: float | None):
    """A walk's first belly look, if it's near where Pupper should be (expect_y: it backed off there
    itself); else, after a second look, a misread (bp None), and the walk steps in and looks from closer.
    From the rest spot the grid is far off and seen at a slant, and its lines can fit a square from
    somewhere else: 2026-12-01 a first look put Pupper over the top row while it rested off the board, so
    the walk in to read thought it was done before it began, and read nothing. (Two looks agreeing prove
    nothing: the same view misreads the same way.)"""
    first = await look_belly(robot, cfg, bcal)
    if first[0] is None or expect_y is None or abs(first[0].y - expect_y) <= FIRST_LOOK_CM:
        return first
    log.info("first look puts the camera at y %.1f, but it should be near %.1f: looking again", first[0].y, expect_y)
    second = await look_belly(robot, cfg, bcal)
    if second[0] is not None and abs(second[0].y - expect_y) <= FIRST_LOOK_CM:
        return second
    _belly_last["rejected"] = second if second[0] is not None else first  # (the read walk may trust it after all)
    return None, None, 0.0, "a misread look (not where Pupper should be)"


def _rest_y() -> float:
    """Where the belly camera rests (board y, cm), off the grid's near edge: with FISHEYE_FIRST, where
    Pupper's own (fisheye) camera, stamp_behind_camera_cm ahead of the stamp, sees the whole grid."""
    layout = _layout()
    y = layout.grid_origin[1] + 3 * layout.cell + REST_GAP_CM
    if FISHEYE_FIRST:
        y = max(y, layout.size[1] + FISHEYE_GAP_CM + sp.StampConfig.load().stamp_behind_camera_cm)
    return y


# ------------------------------------------------------------ the person's move, by the fisheye first
# (2026-12-01) Resting back from the board, Pupper's own camera sees the whole grid. It can't make out
# the stamp's small X, but it doesn't have to: Pupper knows where its own X's are, and only looks for
# the person's one new O among the empty cells. When that's clear, no walk onto the board to read it;
# when not (a cell it can't make out, no O, two), the belly camera reads it as before. Only a mark it
# sees counts: its "empty" can't be trusted (from back there, faint O's read as empty cells).
FISHEYE_FIRST = False  # off (2026-12-01): the belly camera reads the board and walks Pupper in, the fisheye doesn't
FISHEYE_GAP_CM = 17.0  # resting: the fisheye lens this far from the paper's near edge (it reads from 15-20 cm)
FISHEYE_STEP_CM = 7.0  # near row cut off: back up this much and look again; far row too small: this much closer
FISHEYE_LOOKS = 3


async def _read_by_fisheye(robot: Robot) -> tuple[str | None, list[int], str]:
    """One look with Pupper's own camera: (9 marks or None, cells it couldn't read, "back" / "closer" / "")."""
    from board_vision import MIN_CELL_PX
    reading, why = await observe(robot, own=True)
    if reading is None:
        return None, [], "back" if "marker" in why else ""  # (no markers: they may be under its chin)
    cells = [c for row in reading.cells for c in row]
    raw = "".join(c.mark for c in cells)
    if any(cells[i].in_view < 0.98 for i in (6, 7, 8)):
        hint = "back"  # the near row runs out of the frame: too close
    elif any(cells[i].native_px < MIN_CELL_PX for i in (0, 1, 2)):
        hint = "closer"  # the far row is too small to call
    else:
        hint = ""
    return raw, [i for i, m in enumerate(raw) if m == "?"], hint


def _fisheye_board(raw: str, unseen: list[int], their_move: int | None) -> str | None:
    """The board with the person's move, from a fisheye look, if it's clear; else None (the belly
    camera reads it). Clear: every empty cell read, exactly one with a new O; or, when the person
    said where, no new O anywhere else."""
    b = list(game.last)
    if game.pending is not None:
        if not _pressed(game.pending):
            return None
        b[game.pending] = game.pupper
    free = [k for k in range(9) if b[k] == "."]
    os = [k for k in free if raw[k] == game.person]
    if their_move is not None:
        if their_move not in free or any(k != their_move for k in os):
            return None
        b[their_move] = game.person
        return "".join(b)
    if len(os) != 1 or any(raw[k] not in (".", game.person) for k in free):
        return None
    b[os[0]] = game.person
    return "".join(b)


async def _fisheye_check(robot: Robot, their_move: int | None) -> str | None:
    """The person's move by the fisheye, from where Pupper rests, nearer or further as needed: the
    board, or None (then the belly camera reads it)."""
    cal = sp.WalkCalibration.load()

    async def job():
        hint = ""
        for k in range(FISHEYE_LOOKS):
            if k:
                if not hint:
                    break
                fell = await drive(robot, "forward", -FISHEYE_STEP_CM if hint == "back" else FISHEYE_STEP_CM, cal)
                if fell:
                    return None
            raw, unseen, hint = await _read_by_fisheye(robot)
            board = _fisheye_board(raw, unseen, their_move) if raw is not None else None
            log.info("fisheye look %d: %s%s", k + 1, raw or "no board", f" -> {board}" if board else f" ({hint or 'unclear'})")
            if board is not None:
                return board
        return None

    out, why = await _wait_for_job(robot, "look at the board from here", job, 10.0, 60.0)
    return out if isinstance(out, str) else None


async def _wait_for_job(robot: Robot, name: str, job, seconds: float, timeout: float):
    """Queue a job (as every motion is) and wait for what it returns; (None, why) if a stop
    cleared it or it took too long."""
    stops = robot.stops
    done = asyncio.get_running_loop().create_future()

    async def wrapped():
        try:
            out = await job()
        except BaseException:
            if not done.done():
                done.set_result(None)
            raise
        if not done.done():
            done.set_result(out)
        if isinstance(out, Result):
            return out
        first = out[0] if isinstance(out, tuple) and out else out  # (the queue logs a Result: say what came of it)
        return Result(first is not None, f"{name}: {first if first is not None else out[1] if isinstance(out, tuple) else out}")

    queued = await robot.queue(name, wrapped, seconds, then=LOCOMOTION)
    if not queued.ok:
        return None, queued.message
    end = time.monotonic() + timeout
    while not done.done():
        if robot.stops != stops:
            return None, "stopped"
        if time.monotonic() > end:
            return None, f"{name} took too long"
        await asyncio.sleep(0.25)
    out = done.result()
    return (out, "") if out is not None else (None, "stopped")


async def _read_walking_in(robot: Robot, cfg: sp.StampConfig, cal: sp.WalkCalibration, bcal, stay: bool):
    """The job: walk in reading, as above. (board, why, cells no stop saw): board None if the
    belly camera never saw the board; a cell no stop saw is "?". stay: stay over the middle
    square (to stamp next), else back to rest."""
    import belly
    import cv2
    res = await robot.switch_to(LOCOMOTION_CONTROLLER)
    if not res.ok:
        return None, res.message, []
    layout = _layout()
    end_y = layout.grid_origin[1] + 1.5 * layout.cell + READ_END_CM
    best: list = [None] * 9  # per cell: ((a "?", distance), mark) of the best stop that saw it
    y, why, stops = None, "", 0  # the camera's board y (by its last look and what it walked since)
    blind = 0.0  # walked in before the belly camera saw the board
    heading = None  # Pupper's heading by its last look (and the turns since)
    start_y = layout.grid_origin[1] + 3 * layout.cell + READ_START_CM
    mid_x = layout.grid_origin[0] + 1.5 * layout.cell  # the middle column, where every stop sees the grid
    sideways = [m for m in belly.load_moves() if m.axis == "left"]
    backed, redo, centred, led_in = False, 0, 0, False
    expect = _belly_in["y"] if _belly_in["in"] else _belly_where["y"]  # (None: set down by hand, unknown)

    async def take(bp) -> list:
        """Read the marks from this look, keeping each cell's best reading so far."""
        nonlocal stops
        frame = _belly_last["frame"]
        # Marks only from a look that found the grid's crossings: placed by corner markers alone, the
        # cells can sit a few mm off and a grid line reads as a mark (2026-11-30: an empty cell read X).
        cells = await asyncio.to_thread(belly.read_cells, frame, bp, layout) if bp.crossings_px is not None else []
        stops += 1
        try:
            cv2.imwrite(str(Path.home() / "board_look" / f"belly_read_{stops}.jpg"), frame)
        except Exception:
            pass
        for i, c in enumerate(cells):
            if c.in_view < belly.CELL_SEEN:
                continue
            cx, cy = layout.cell_center(c.row, c.col)
            key = (c.mark == "?", math.hypot(cx - bp.x, cy - bp.y))  # a clear mark first, then the nearest
            if best[i] is None or key < best[i][0]:
                best[i] = (key, c.mark)
        log.info("belly read %d at (%.1f, %.1f): %s", stops, bp.x, bp.y,
                 "".join(c.mark if c.in_view >= belly.CELL_SEEN else "_" for c in cells) if cells
                 else "(placed by markers alone: not read)")
        return cells

    _belly_last.pop("rejected", None)
    rejected = None  # (camera y, blind cm walked) of the last look that wasn't where Pupper should be
    for stop in range(READ_MAX_STOPS + 1):
        if y is None and expect is not None:
            bp, pose, _, why = await _first_look(robot, cfg, bcal, expect)
            rej = _belly_last.pop("rejected", None)
            if bp is None and rej is not None:
                # Two looks from spots a step apart that agree with the walk between them are where Pupper is,
                # not misreads (a misread repeats from one spot, but doesn't move with the walk). 2026-12-02: a
                # back-off ended ~30 cm further back than it should have; looks at 44.5 then 38.0 cm, 8 cm of
                # walking apart, were each thrown out against where it should have been, and the read gave up.
                if (rejected is not None and blind > rejected[1]
                        and abs(rejected[0] - (blind - rejected[1]) - rej[0].y) <= WALK_AGREE_CM):
                    log.info("looks at y %.1f then %.1f agree with the %.0f cm walked between them: Pupper is there",
                             rejected[0], rej[0].y, blind - rejected[1])
                    bp, pose = rej[0], rej[1]
                    expect = None
                else:
                    rejected = (rej[0].y, blind)
        else:
            bp, pose, _, why = await look_belly(robot, cfg, bcal)
        if bp is not None and not backed and stops == 0 and bp.y < start_y - 2.0:
            backed = True  # already over the grid (from the last read, or set down there): the near row is
            fell = await drive(robot, "forward", bp.y - start_y, cal)  # behind it, so back up to see it too
            if fell:
                return None, fell.message, []
            continue
        if bp is not None and y is not None and (abs(bp.y - y) > JUMP_CM or (
                heading is not None and abs(sp.turn_between(heading, pose.heading)) > JUMP_DEG)):
            bp, why = None, "a misread look (it jumped)"  # (lines that aren't the grid: don't read from it)
        if bp is not None:
            y, heading = bp.y, pose.heading
            cells = await take(bp)
            if all(b is not None and b[1] != "?" for b in best):
                break
            if y <= end_y + 1.0:  # over the middle square: done, unless the last step overshot it (its shortest
                if cells or redo >= 2:  # step is ~7 cm) and this look couldn't be read: then back a little, again
                    break
                redo += 1
                fell = await drive(robot, "forward", -READ_STEP_CM, cal)
                if fell:
                    return None, fell.message, []
                y += READ_STEP_CM
                continue
            turn = sp.turn_between(pose.heading, sp.FACING)
            if abs(turn) > READ_SQUARE_DEG:  # (each step turns it right a little)
                fell = await drive(robot, "turn", turn, cal)
                if fell:
                    return None, fell.message, []
                heading = sp.rotate(heading, turn)
            # Off the middle column (a back-off drifted, or the last stamp was in a side column): step back over
            # to it, once on the paper (from further out a step aside can lose the board). 2026-11-30: 9 cm
            # left of it, no stop found the grid's crossings until the last, and the person's O went unread.
            off = float(np.array([mid_x - bp.x, 0.0]) @ sp.left_of(pose.heading))  # cm to its left
            if abs(off) > READ_CENTRE_CM and centred < READ_MAX_CENTRE and bp.y <= start_y + 2.0 and sideways:
                side = min(sideways, key=lambda m: abs(off - m.left_cm))
                if abs(off - side.left_cm) < abs(off) - 0.5:
                    centred += 1
                    fell = await _nudge(robot, side)
                    if fell:
                        return None, fell.message, []
                    y -= side.forward_cm
                    continue
            step = min(READ_STEP_CM, y - end_y)
        elif stop == READ_MAX_STOPS or (y is None and blind >= BLIND_IN_CM):
            break
        elif y is None and not led_in and FISHEYE_FIRST:  # resting back from the board: walk in by the fisheye
            led_in = True
            led = await _fisheye_lead_in(robot, cfg, cal, start_y)
            if isinstance(led, Result):
                return None, led.message, []
            if led is not None:
                blind += led
                continue
            step = BELLY_APPROACH_CM
            blind += step
        elif y is None:  # not over the board yet: a longer step in
            step = BELLY_APPROACH_CM
            blind += step
            if expect is not None:
                expect -= step
        elif y - end_y <= 1.0:
            break
        else:  # lost it on the way (a foot, a shadow): on in
            step = min(READ_STEP_CM, y - end_y)
        fell = await drive(robot, "forward", step, cal)
        if fell:
            return None, fell.message, []
        if y is not None:
            y -= step
    if stops == 0:
        await drive(robot, "forward", -blind, cal)
        return None, f"the belly camera never saw the board walking in ({why})", []
    # 2. Cells the game still needs that no stop saw (under a foot or the tube): a step further in, or back,
    # puts them elsewhere in the frame, so look again from there before giving up. (2026-12-02: the person's
    # O went unread from every stop, and the person wants Pupper to look again itself, never to ask.)
    min_y = layout.grid_origin[1] + READ_IN_MOST_CELLS * layout.cell
    for extra in range(READ_EXTRA_LOOKS):
        need = _still_needed(best)
        if not need or y is None:
            break
        far = any(i < 3 for i in need)  # the far row: further in, it comes down the frame, out from the tube
        step = READ_STEP_CM if far and y - READ_STEP_CM >= min_y else -READ_STEP_CM  # else back: rows move up, off the feet
        if y - step > start_y:
            break
        log.info("cells %s still unseen: stepping %s %.0f cm to look again", [i + 1 for i in need],
                 "in" if step > 0 else "back", abs(step))
        fell = await drive(robot, "forward", step, cal)
        if fell:
            return None, fell.message, []
        y -= step
        bp, pose, _, why = await look_belly(robot, cfg, bcal)
        if bp is not None and abs(bp.y - y) <= JUMP_CM:
            y = bp.y
            await take(bp)
    if stay:
        _belly_in.update(**{"in": True, "y": y})
    else:
        await drive(robot, "forward", -max(0.0, _rest_y() - y), cal)  # back to rest
        _belly_where["y"] = _rest_y()
    board = "".join(b[1] if b is not None else "?" for b in best)
    return board, "", [i for i, b in enumerate(best) if b is None]


def _still_needed(best: list) -> list[int]:
    """Cells no stop has seen that the game can't fill in itself (see _fill_unseen): all of them outside a game."""
    board = "".join(b[1] if b is not None else "?" for b in best)
    unseen = [i for i, b in enumerate(best) if b is None]
    filled = _fill_unseen(board, unseen, None)
    return [i for i in unseen if filled[i] == "?"]


def _fill_unseen(board: str, unseen: list[int], their_move: int | None) -> str:
    """The cells no stop saw, from what the game knows: a mark stays where it was; Pupper's last
    stamp is where it pressed; the rest are empty once the person's one new mark has been seen
    (or they said where it is). Otherwise they stay "?"."""
    if game is None or not unseen:
        return board
    b = list(board)
    expect = 1 if (game.pending is not None or game.turn(game.last) == "person") else 0
    seen_new = sum(1 for i in range(9) if i not in unseen and game.last[i] == "." and b[i] == game.person)
    for i in unseen:
        if game.last[i] in "XO":
            b[i] = game.last[i]
        elif i == game.pending and stamping.get("crouched") and stamping.get("cell") == i:
            b[i] = game.pupper
        elif their_move is not None:
            b[i] = game.person if i == their_move else "."
        elif seen_new >= expect:
            b[i] = "."
    return "".join(b)


async def _read_board_belly(robot: Robot, cfg: sp.StampConfig, bcal, stay: bool,
                            their_move: int | None) -> tuple[str | None, str]:
    cal = sp.WalkCalibration.load()
    if _belly_in["in"]:  # still over the middle square from the last read
        stay = True
    out, why = await _wait_for_job(robot, "walk in to read the board",
                                   lambda: _read_walking_in(robot, cfg, cal, bcal, stay), 30.0, READ_WAIT_S)
    if out is None:
        return None, f"Pupper couldn't read the board: {why}"
    board, why, unseen = out
    if board is None:
        return None, (f"Pupper couldn't read the board: {why}. Ask the person to put Pupper back just off the"
                      " board's near edge, facing it, in line with the middle column.")
    _last_read.update(raw=board, unseen=unseen)
    board = _fill_unseen(board, unseen, their_move)
    hidden = [i for i in unseen if board[i] == "?"]
    if hidden:
        return board, (f"(Pupper's own feet hid {', '.join(ttt.cell_name(i) for i in hidden)} from its belly"
                       " camera: never ask the person where they played; say you're having another look, then call"
                       " the same tool again: it reads the board again.)")
    return board, ""


def _new_since(raw: str, unseen: list[int], their_move: int | None) -> tuple[str | None, str]:
    """The board as the game knows it, plus the one new thing on the person's turn, from a belly
    reading (raw: "?" unsure, or in unseen). Marks already played stay; Pupper's last stamp is where it
    pressed (a faint print may read empty); the person's move is the one free cell that reads O, or,
    when every free cell was seen, the one that reads anything. A stray reading elsewhere (a shadow,
    a speck) then doesn't stop the game. (board, "") or (None, what to ask the person)."""
    b = list(game.last)
    if game.pending is not None:
        i = game.pending
        pressed = not (stamping.get("cell") == i and not stamping.get("crouched", True))
        strays = [k for k in range(9) if game.last[k] == "." and k != i and raw[k] == game.pupper and k not in unseen]
        if raw[i] == "." and i not in unseen and pressed and len(strays) == 1 and stamping.get("cell") == i:
            b[strays[0]] = game.pupper  # (seen empty, an X next door: the stamp slipped; the caller says so)
        elif pressed or raw[i] != ".":
            b[i] = game.pupper
    free = [k for k in range(9) if b[k] == "." and k != game.pending]
    names = lambda cells: ", ".join(ttt.cell_name(k) for k in cells)  # noqa: E731
    ask = (" Ask the person which cell they just played. When they answer, call pupper_move with their_move set to"
           " that cell before saying anything: only its reply says your move.")
    if their_move is not None:
        if their_move not in free:
            return None, f"{ttt.cell_name(their_move)} isn't free (the board: {''.join(b)})." + ask
        b[their_move] = game.person
        return "".join(b), ""
    seen_free = [k for k in free if k not in unseen]
    hidden = [k for k in free if k in unseen]
    os = [k for k in seen_free if raw[k] == game.person]
    marked = [k for k in seen_free if raw[k] != "."]
    if len(os) == 1:
        b[os[0]] = game.person
    elif not os and len(marked) == 1 and not hidden:
        b[marked[0]] = game.person
    elif not marked and not hidden:
        return None, (f"Pupper doesn't see a new {game.person} anywhere: ask the person to draw theirs (and say"
                      " where), then call pupper_move again.")
    elif not marked:
        return None, _look_again(f"Pupper's own feet hid {names(hidden)} from its belly camera.")
    else:
        return None, _look_again(f"Pupper can't tell which is the person's new {game.person}: {names(os or marked)}"
                                 " look marked.")
    return "".join(b), ""


READ_TRIES = 3  # reads in a row that miss the person's move before Pupper asks them to check their mark
_read_misses = {"n": 0}


def _look_again(what: str) -> str:
    """A read that missed the person's move: read again, never ask where they played (2026-12-02: the
    person wants Pupper to find their move itself). Only after READ_TRIES misses in a row, ask them to
    check their mark is clear, still not where it is."""
    _read_misses["n"] += 1
    if _read_misses["n"] < READ_TRIES:
        return (f"{what} Never ask the person where they played: say \"Hang on, let me take another look!\", then call"
                " pupper_move again straight away (it reads the board again from a new spot).")
    _read_misses["n"] = 0
    return (f"{what} Pupper has looked {READ_TRIES} times now. Never ask where they played: ask the person to check"
            f" their {game.person} is drawn dark and inside one square, then call pupper_move again.")


async def back_to_rest(robot: Robot) -> None:
    """After reading the board and staying on it without stamping: queue the walk back to rest."""
    if not _belly_in["in"]:
        return
    belly_mode = _belly_steering()
    _belly_in["in"] = False
    if belly_mode is None:
        return
    cfg, bcal = belly_mode
    cal = sp.WalkCalibration.load()
    y0 = _belly_in.get("y")

    async def job() -> Result:
        bp, _, _, _ = await look_belly(robot, cfg, bcal)
        y = bp.y if bp is not None else y0
        if y is None:
            return Result(False, "don't know where Pupper is: not backing off")
        fell = await drive(robot, "forward", -max(0.0, _rest_y() - y), cal)
        if not fell:
            _belly_where["y"] = _rest_y()
        return fell or Result(True, "backed off the board")

    await robot.queue("back off the board", job, 10.0, then=LOCOMOTION)


MAX_BLIND = 2  # moves made by estimate in a row (the belly camera lost the board: its feet in the way, a shadow)
SIDE_FROM_CM = 4.0  # sideways first only once the belly camera is over the grid (at most this past its near
# edge) and sure where it is: from in front of the board it sees one corner marker at best, and a step aside
# loses it (2026-11-30: three steps aside from there, all blind, then it gave up)
NEAR_SQUARE_DEG = 5.0  # as the small moves begin (within FAR_CM, not yet within CELL_OK_CM), square up past
# this, once: each step turns it 2-4 deg right, and it won't turn once close, so it ended ~14 deg turned
PAST_WEIGHT = 2.0  # picking a small move, ending past the target counts this much more than short of it:
# its shortest step back is ~6 cm, so a 1-2 cm overshoot stays (2026-11-30: three cell 1 trips ended
# 0.9-1.8 cm past, crouched there, and stamped too far)
OVERSHOOT_FRAC = 0.25  # ... and a move may go this much further than its measured size (the last cell 1
# trip: a 2.8 cm step went 3.6, from 2.7 cm short to 0.9 past)
CLOSE_TURN_DEG = 25.0  # within CELL_OK_CM of the target, square up only past this (else big_turn_deg)
BACK_SQUARE_DEG = 4.0  # after the stamp, square up before backing off when turned more than this
MAX_SIDE_MOVES = 6  # sideways moves in a trip. Sideways first (2026-11-29): its sideways steps also drift up to
# 6 cm back or forward, so it gets in line with the target's column first, while it still has forward walking
# to do, and ends on forward and back moves only, as for the middle column (cells 2 and 5, which land well)


def _miss(forward: float, left: float) -> float:
    """How far off the stamp is (cm still to go forward and left), past the target counted PAST_WEIGHT x."""
    return math.hypot(forward if forward >= 0 else PAST_WEIGHT * forward, left)


def _plausible(before: sp.Pose, move: tuple, now: sp.Pose, cfg: sp.StampConfig) -> bool:
    """Is a look near where the move (forward, left, turn) should have left Pupper?"""
    exp = _dead_reckon(before, *move, cfg)
    off = float(np.linalg.norm(sp.stamp_point(now, cfg) - sp.stamp_point(exp, cfg)))
    return off <= JUMP_CM and abs(sp.turn_between(exp.heading, now.heading)) <= JUMP_DEG


def _same_place(a: sp.Pose, b: sp.Pose, cfg: sp.StampConfig) -> bool:
    """Do two looks agree (so neither is a misreading)?"""
    off = float(np.linalg.norm(sp.stamp_point(a, cfg) - sp.stamp_point(b, cfg)))
    return off <= 2 * LOOK_AGREE_CM and abs(sp.turn_between(a.heading, b.heading)) <= 5.0


def _dead_reckon(pose: sp.Pose, forward: float, left: float, turn: float, cfg: sp.StampConfig) -> sp.Pose:
    """Where a move (cm forward and left, deg turned) should have left Pupper: its landing spot
    moved by that much, its heading turned (the pose rebuilt around it, as belly_pose does)."""
    h = pose.heading
    landing = sp.stamp_point(pose, cfg) + h * forward + sp.left_of(h) * left
    h2 = sp.rotate(h, turn)
    xy = landing + h2 * (cfg.stamp_behind_camera_cm + cfg.crouch_shift_cm) - sp.left_of(h2) * cfg.stamp_left_of_camera_cm
    return sp.Pose(float(xy[0]), float(xy[1]), h2, pose.height_cm)


class _NoTrip:
    """A stand-in trip log (lining up outside a stamping trip: walking back to the start)."""
    rec: dict = {}

    def step(self, **kw) -> None:
        pass

    def image(self, name: str, img) -> None:
        pass


async def _belly_line_up(robot: Robot, target, cfg: sp.StampConfig, cal: sp.WalkCalibration, trip, bcal,
                         first: tuple, what: str, tol: float | None = None) -> tuple:
    """Line the stamp's landing spot up with target (board cm), from a first belly look (bp, pose,
    spread), with Pupper's measured small moves (board/belly_steps.yaml, belly.py --steps): at each
    look, the move whose measured result leaves it nearest, side effects and all (a step left also
    drifts back; right steps go much further than left ones); what each really did replaces what
    the table said, for the rest of the trip. Sideways first: out of line with the target's column,
    sideways moves (nearest the column) before anything else; then whole steps in while still far
    off, and forward and back moves only at the end. When a move takes
    the board out of view it looks again, then carries on from where the move should have left it
    (MAX_BLIND moves at most). Returns (None, walked): lined up (_belly_last holds the last look);
    (Result, walked): Pupper fell; (why, walked): it couldn't."""
    import belly
    table = belly.load_moves()
    if not table:
        return "Pupper's small moves aren't measured: run python3 board/belly.py --steps", 0.0
    bp, pose, spread = first
    tol_f = tol if tol is not None else cfg.forward_tolerance_cm
    tol_l = tol if tol is not None else cfg.lateral_tolerance_cm
    walked = 0.0
    moves, steps_in, blind = 0, 0, 0  # small moves (max_fine_moves), whole steps in, moves by estimate in a row
    side_moves = 0  # sideways moves (MAX_SIDE_MOVES)
    squared_near = False  # squared up as the small moves began (NEAR_SQUARE_DEG)
    near_edge = _layout().grid_origin[1] + 3 * _layout().cell  # the grid's near edge (board y, cm)
    while True:
        f, l, th = _errors(pose, target, cfg)
        trip.step(kind="look", camera="belly", x=pose.x, y=pose.y, heading_deg=sp.turn_between(sp.FACING, pose.heading),
                  gap=pose.y - _layout().size[1], height=pose.height_cm, markers=len(bp.markers),
                  marker_ids=list(bp.markers), spread=spread, fit_px=bp.fit_px, forward=f, left=l, turn=th,
                  **({"by_estimate": blind} if blind else {}))
        if abs(f) <= tol_f and abs(l) <= tol_l:
            trip.step(kind="lined_up", forward=f, left=l, fine_moves=moves, **({"by_estimate": True} if blind else {}))
            return None, walked
        before = pose
        far = f > FAR_CM and steps_in < MAX_STEPS_IN
        best, move = None, (0.0, 0.0, 0.0)  # (the move's expected forward, left, turn)
        side = None  # sideways first: the sideways move that brings it nearest the target's column
        over_grid = not blind and bp.y <= near_edge + SIDE_FROM_CM  # (from in front, a step aside loses the board)
        if abs(l) > tol_l and side_moves < MAX_SIDE_MOVES and over_grid:
            side = min((m for m in table if m.axis == "left"), key=lambda m: abs(l - m.left_cm), default=None)
            if side is not None and abs(l - side.left_cm) > abs(l) - 0.5:  # (none gets it nearer)
                side = None
        # Every move turns it right a little: now and then, square up. Not once the stamp is close: how
        # it's turned doesn't matter to the X, and a turn moves the stamp (2026-11-30: 2 cm from cell 7's
        # middle, a 10.8 deg turn took it 4 cm off, and its last moves never got it back).
        close = abs(f) <= CELL_OK_CM and abs(l) <= CELL_OK_CM
        limit = CLOSE_TURN_DEG if close else cfg.big_turn_deg
        if not far and not close and not squared_near:  # once, as the small moves begin: square up closer
            limit = min(limit, NEAR_SQUARE_DEG)
        if abs(th) > limit:
            if far:
                steps_in += 1
            else:
                moves += 1
                squared_near = True
            trip.step(kind="turn", turn=th)
            fell = await drive(robot, "turn", th, cal)
            move = (0.0, 0.0, th)
        elif side is not None:  # in line with the column first, then straight in or out, like cells 2 and 5
            side_moves += 1
            if not far:
                moves += 1
            best = side
            trip.step(kind="nudge", move=best.axis, speed=best.speed, seconds=best.seconds,
                      expect_forward=best.forward_cm, expect_left=best.left_cm, note="sideways first")
            fell = await _nudge(robot, best)
            walked += best.forward_cm
            move = (best.forward_cm, best.left_cm, best.turned_deg)
        elif far:  # still far: a whole step in (the small moves are for the end)
            steps_in += 1
            d = min(f - NEAR_CM, 12.0)
            trip.step(kind="step_in", forward=d)
            fell = await drive(robot, "forward", d, cal)
            walked += d
            move = (d, 0.0, 0.0)
        else:  # in line with the column: forward and back moves only (the sideways ones drift back and forth)
            pool = [m for m in table if m.axis == "forward"] if abs(l) <= tol_l else table
            # (judged as if the move goes OVERSHOOT_FRAC further than it usually does: then a smaller step
            # that stops a little short beats one that might go past)
            best = min(pool or table, key=lambda m: _miss(f - (1 + OVERSHOOT_FRAC) * m.forward_cm, l - m.left_cm))
            gets = _miss(f - (1 + OVERSHOOT_FRAC) * best.forward_cm, l - best.left_cm)
            if moves >= cfg.max_fine_moves or gets > _miss(f, l) - 0.5:  # out of moves, or none gets it closer
                if abs(f) <= CELL_OK_CM and abs(l) <= CELL_OK_CM:
                    trip.step(kind="lined_up", forward=f, left=l, fine_moves=moves, note="as close as its moves get")
                    return None, walked
                return f"couldn't line the stamp up with {what} (still {f:+.1f} cm forward, {l:+.1f} cm left)", walked
            moves += 1
            trip.step(kind="nudge", move=best.axis, speed=best.speed, seconds=best.seconds,
                      expect_forward=best.forward_cm, expect_left=best.left_cm)
            fell = await _nudge(robot, best)
            walked += best.forward_cm
            move = (best.forward_cm, best.left_cm, best.turned_deg)
        if fell:
            return fell, walked
        seen = await look_belly(robot, cfg, bcal)
        if seen[1] is None:  # a foot in the way, a shadow: look once more
            seen = await look_belly(robot, cfg, bcal)
        if seen[1] is not None and not _plausible(before, move, seen[1], cfg):  # misread? look once more
            odd = seen
            trip.image("look", _last_frame.get("usb"))
            trip.step(kind="look", camera="belly", lost="jumped", x=odd[1].x, y=odd[1].y,
                      heading_deg=sp.turn_between(sp.FACING, odd[1].heading), height=odd[1].height_cm,
                      marker_ids=list(odd[0].markers), fit_px=odd[0].fit_px)
            seen = await look_belly(robot, cfg, bcal)
            if seen[1] is not None and not _plausible(before, move, seen[1], cfg) and not _same_place(odd[1], seen[1], cfg):
                seen = (None, None, 0.0, "the belly camera's looks jump about (misreading the grid)")
        trip.image("look", _last_frame.get("usb"))
        if seen[1] is None:
            blind += 1
            trip.step(kind="look", camera="belly", lost=seen[3], blind=blind)
            if blind > MAX_BLIND:
                return f"the belly camera lost the board ({seen[3]})", walked
            pose = _dead_reckon(before, *move, cfg)  # carry on from where that move should have left it
            continue
        was_blind, blind = blind, 0
        bp, pose, spread = seen[0], seen[1], seen[2]
        if best is not None and not was_blind:  # what that move really did: from now on, it does about that
            fwd, lft, _ = sp.moved(before, pose)
            walked += fwd - best.forward_cm
            if math.hypot(fwd - best.forward_cm, lft - best.left_cm) < 12.0:  # (a sane measurement)
                best.forward_cm = 0.5 * (best.forward_cm + fwd)
                best.left_cm = 0.5 * (best.left_cm + lft)


async def _look_while_down(robot: Robot, target, cfg: sp.StampConfig, trip: Trip, standing: sp.Pose) -> None:
    """Crouched, the stamp on the paper: where the USB camera says it touches, and how far the
    crouch moved Pupper back (board/trips.py shows both; crouch_shift_cm is tuned by the second)."""
    loc, pose, spread, why = await look_usb(robot, cfg)
    if pose is None:
        trip.step(kind="touch", lost=why)
        return
    touch = pose.xy - pose.heading * cfg.stamp_behind_camera_cm + sp.left_of(pose.heading) * cfg.stamp_left_of_camera_cm
    shift = float((standing.xy - pose.xy) @ standing.heading)  # how far back the crouch took the lens
    trip.step(kind="touch", x=float(touch[0]), y=float(touch[1]), short_cm=float(touch[1] - target[1]),
              right_cm=float(touch[0] - target[0]), crouch_shift=shift, height=pose.height_cm,
              marker_ids=list(loc.markers), spread=spread)
    log.info("stamp: touching %.1f cm short, %.1f cm right of the cell's middle; the crouch shifted Pupper back %.1f cm",
             touch[1] - target[1], touch[0] - target[0], shift)


async def _stamp_trip_usb(robot: Robot, cell: int, target, cfg: sp.StampConfig, cal: sp.WalkCalibration,
                          trip: Trip, hold: bool = False, bcal=None) -> Result | None:
    """The stamping trip steered by the USB camera, looking after every move right up to the
    crouch: walk in a chunk at a time (as the fisheye trip does), then one small move at a time
    until the stamp is within the tolerances of the cell's middle. A move shorter than Pupper's
    shortest step (~8 cm forward) can't be walked: then it backs off a step and comes back in
    one whole step. None if the USB camera can't see the board at the start (the fisheye steers).
    bcal: steer by the belly camera instead (its calibration): the fisheye walks Pupper on until
    the belly camera sees the grid under it, then it steers, and finds the X after the crouch."""
    res = await robot.switch_to(LOCOMOTION_CONTROLLER)  # standing, ready to walk
    if not res.ok:
        return res
    by_belly = bcal is not None
    before_top = None
    if not by_belly:
        first, _ = await observe(robot)  # the board before the stamp, to find the new X after
        before_top = first.top if first is not None else None
        trip.image("before_top", before_top)
    _belly_last.clear()
    seen_by = None  # which camera the last look was by (a switch between them isn't judged as a move)
    gap = None  # the board's near edge from the lens, at the last look (cm)
    blind = 0  # steps walked on without a look: the fisheye has lost the board, the belly camera doesn't see it yet

    board_h = _layout().size[1]
    fwd_min = smallest_step(cal.forward, "forward")  # what the shortest bursts cover
    back_min = smallest_step(cal.backward or cal.forward, "forward")
    tol_f, tol_l = cfg.forward_tolerance_cm, cfg.lateral_tolerance_cm
    walked = 0.0
    pose, asked, last = None, None, None
    stuck, lost, fine, retreats = 0, 0, 0, 0
    for n in range(cfg.max_steps):
        if by_belly:
            loc, now, spread, why = await look_belly(robot, cfg, bcal)
            camera = "belly"
            if now is None:  # not over the grid yet: the fisheye walks Pupper on
                reading, now, spread, why_own = await look_pose(robot, cal)
                loc, camera = reading, "own"
                why = f"{why}; and the fisheye: {why_own}" if now is None else why
            trip.image("look", _last_frame.get("usb") if camera == "belly" else
                       (loc.debug.get("raw") if loc is not None else _last_frame.get("own")))
        else:
            loc, now, spread, why = await look_usb(robot, cfg)
            camera = "usb"
            trip.image("look", _last_frame.get("usb"))
        if now is None:
            if n == 0:
                return None  # (can't see the board from the start: the fisheye steers instead)
            trip.step(kind="look", camera=camera, lost=why)
            if by_belly and last == "chunk" and gap is not None and gap < CLOSE_GAP_CM and blind < MAX_BLIND_STEPS:
                # Walking on: the fisheye's markers have gone under Pupper's nose, and the grid isn't under
                # the belly camera yet. Walk on a little (not back) and look again.
                blind += 1
                d = cfg.chunk_cm / 2
                trip.step(kind="blind", forward=d)
                fell = await drive(robot, "forward", d, cal)
                if fell:
                    return fell
                walked += d
                gap -= d
                asked = None
                continue
            lost += 1
            if lost > 2:
                return await _back_off(robot, walked, cal, f"the USB camera lost the board ({why})")
            trip.step(kind="find", forward=-STEP_BACK_CM)  # (the view blocked, or too close): step back, look again
            fell = await drive(robot, "forward", -STEP_BACK_CM, cal)
            if fell:
                return fell
            walked -= STEP_BACK_CM
            pose, asked, last = None, None, None
            continue
        if camera != "own":
            trip.rec["steered_by"] = camera
        before, pose = pose, now
        if seen_by is not None and seen_by != camera:
            asked = None  # (two cameras' ideas of the pose differ a little: don't judge that as a move)
        seen_by = camera
        gap = pose.y - board_h
        f, l, th = _errors(pose, target, cfg)
        ids = list(getattr(loc, "markers", []) or [])
        fit = getattr(loc, "rms_px", None) if camera == "usb" else getattr(loc, "fit_px", None)
        entry = dict(kind="look", camera=camera, x=pose.x, y=pose.y, heading_deg=sp.turn_between(sp.FACING, pose.heading),
                     gap=gap, height=pose.height_cm, markers=len(ids) if camera != "belly" else 4, marker_ids=ids,
                     spread=spread, forward=f, left=l, turn=th)
        if fit is not None:
            entry["fit_px"] = fit
        if before is not None and asked is not None:  # did the last move do what it was asked?
            fwd, lft, turned = sp.moved(before, pose)
            entry.update(asked=asked, moved={"forward": _r(fwd), "left": _r(lft), "turn": _r(turned)})
            axis = "turn" if last == "turn" else "sideways" if last == "sideways" else "forward"
            amount = asked[axis]
            got = {"forward": fwd, "sideways": lft, "turn": turned}[axis]
            limit = SURPRISE_DEG if axis == "turn" else SURPRISE_CM
            if abs(got - amount) > abs(amount) + limit or got * amount < 0 and abs(got) > limit:
                trip.step(**entry)
                robot.send_speed(0, 0, 0)
                return Result(False, f"stopped: asked to move {axis} {amount:+.1f}, Pupper moved {fwd:+.1f} cm"
                              f" forward, {lft:+.1f} cm left and turned {turned:+.1f} deg. Something is wrong"
                              " (slipping, the stamp catching, or the legs sagging): check Pupper before stamping"
                              " again")
            if abs(got) < STUCK_FRACTION * abs(amount) and axis != "turn":
                stuck += 1
                if stuck >= 2:
                    trip.step(**entry)
                    return await _back_off(robot, walked, cal, f"Pupper isn't moving for small corrections"
                                           f" ({axis} {amount:+.1f} moved {got:+.1f}): run board/calibrate_walk.py")
        trip.step(**entry)
        log.info("stamp %s (%s camera): stamp %+.1f cm forward, %+.1f cm left, turn %+.1f deg",
                 ttt.cell_name(cell), camera, f, l, th)

        g = cfg.steer_gain
        far = gap > APPROACH_GAP_CM and f > gap - HOME_GAP_CM
        if not far and abs(th) > cfg.big_turn_deg:  # badly turned: turn in place first
            last, asked = "turn", {"turn": th}
            fell = await drive(robot, "turn", th, cal)
        elif not far and abs(l) > cfg.big_side_cm:  # far off to the side: step across first
            last, asked = "sideways", {"sideways": l}
            fell = await drive(robot, "sideways", l, cal)
        elif f > cfg.final_cm + MIN_CHUNK_CM:  # walk in a chunk, steering out part of the error on the way
            d = min(cfg.chunk_cm, f - cfg.final_cm, gap - HOME_GAP_CM if far else cfg.chunk_cm)
            d = max(d, MIN_CHUNK_CM)
            turn = g * th
            left = g * l - _turn_shift(d, turn)
            last, asked = "chunk", {"forward": d, "left": left, "turn": turn}
            walked += d
            fell = await drive_steered(robot, d, left, turn, cal)
        elif by_belly and camera == "own":  # close, but the belly camera doesn't see the grid yet: a step in
            blind += 1
            if blind > MAX_BLIND_STEPS + 1:
                return await _back_off(robot, walked, cal, "over the board, but the belly camera doesn't see the grid"
                                       " (python3 board/belly.py shows what it sees)")
            last, asked = "chunk", {"forward": max(f, MIN_CHUNK_CM)}
            walked += max(f, MIN_CHUNK_CM)
            fell = await drive(robot, "forward", max(f, MIN_CHUNK_CM), cal)
        elif abs(f) <= tol_f and (abs(l) <= tol_l or not worth_moving(cal, "sideways", l, tol_l)):
            trip.step(kind="lined_up", forward=f, left=l, fine_moves=fine)  # (sideways: as close as the shortest step allows)
            break
        else:  # the last few cm: one precise move, then look again
            fine += 1
            if fine > cfg.max_fine_moves or retreats > MAX_RETREATS:
                if abs(f) <= CELL_OK_CM and abs(l) <= CELL_OK_CM:
                    trip.step(kind="lined_up", forward=f, left=l, fine_moves=fine - 1, note="as close as it got")
                    break
                return await _back_off(robot, walked, cal, f"couldn't line the stamp up with {ttt.cell_name(cell)}"
                                       f" (still {f:+.1f} cm forward, {l:+.1f} cm left)")
            if abs(f) <= tol_f:  # only sideways is off
                last, asked = "sideways", {"sideways": l}
                fell = await drive(robot, "sideways", l, cal)
            elif f >= fwd_min:  # forward, drifting out the sideways error on the way
                last, asked = "chunk", {"forward": f, "left": l}
                walked += f
                fell = await drive_steered(robot, f, l, 0.0, cal)
            elif f <= -back_min:  # past it: straight back
                last, asked = "chunk", {"forward": f}
                walked += f
                fell = await drive(robot, "forward", f, cal)
            else:  # shorter than Pupper's shortest step: back off, so the next step in is a whole one
                retreats += 1
                b = max(back_min, fwd_min + 1.0 - f) if f > 0 else fwd_min + 1.0 - f
                trip.step(kind="retreat", forward=-b, needed=f)
                last, asked = "chunk", {"forward": -b}
                walked -= b
                fell = await drive(robot, "forward", -b, cal)
        if fell:
            return fell
        if abs(walked) > cfg.max_walk_cm:
            return await _back_off(robot, walked, cal, "the walk got too long; gave up")
    else:
        return await _back_off(robot, walked, cal, f"couldn't line up with {ttt.cell_name(cell)} in {cfg.max_steps} looks")

    if by_belly:
        return await _press_and_check_belly(robot, cell, target, cfg, cal, trip, hold, walked, bcal)
    standing = pose

    async def while_down():
        await _look_while_down(robot, target, cfg, trip, standing)

    return await _press_and_check(robot, cell, target, cfg, cal, trip, hold, walked, before_top, while_down)


STAMP_WAIT_S = 75.0  # pupper_move while Pupper is still stamping its last X: wait this long for it first
STAMP_TRIES = 3  # a game's stamp that gives up before pressing (lost the board, couldn't line up) tries again


def _pressed(cell: int) -> bool:
    """Has Pupper's stamp pressed down on this cell (its last stamping job)?"""
    return stamping.get("cell") == cell and bool(stamping.get("crouched"))


async def start_stamping(robot: Robot, cell: int, hold: bool = False, rest: bool = False,
                         back_cm: float | None = None) -> Result:
    """Queue the stamping job (the reply says it was accepted, as for any move)."""
    cfg, cal = sp.StampConfig.load(), sp.WalkCalibration.load()  # read fresh: edits apply without a restart
    note = await prepare_to_move(robot)  # stops follow mode

    async def job() -> Result:
        stamping["backed"] = False  # (until the trip ends by itself: a stop cancelling it leaves this False)
        try:
            res = Result(False, "not started")
            for k in range(STAMP_TRIES if rest else 1):  # a game's stamp: again, until it has pressed
                if k:
                    stamping["since"] = time.monotonic()
                    log.info("stamp %s: trying again (%d of %d) after: %s", ttt.cell_name(cell), k + 1, STAMP_TRIES, res.message)
                stamping["tries"] = k + 1
                res = await stamp_cell(robot, cell, cfg, cal, hold, rest, back_cm)  # (sets stamping["crouched"] once it presses)
                if rest and res.message != FELL_MESSAGE:
                    _belly_where["y"] = _rest_y()  # (every trip ends backing off to rest)
                stamping["result"] = res
                if (res.ok or stamping.get("crouched") or stamping.get("occupied") or robot.fallen
                        or res.message == FELL_MESSAGE):
                    break
            stamping["backed"] = True  # (every trip ends backing off; a stop raises before this)
            return res
        finally:
            stamping["running"] = False
            _belly_in["in"] = False  # (backed off, or it fell)

    # Busy from the moment it's queued: a pupper_move before the job starts must wait for it too.
    stamping.update(running=True, cell=cell, result=None, since=time.monotonic(), crouched=False,
                    holding=False, trip=None, stops=robot.stops, occupied=False, backed=None)
    queued = await robot.queue(f"stamp {ttt.cell_name(cell)}", job, 30.0, then=LOCOMOTION)
    if not queued.ok:
        stamping["running"] = False
    return with_note(note, queued)


def stamping_ready(robot: Robot) -> str:
    """"" if Pupper can stamp now, else why not (then the person draws Pupper's X)."""
    cfg = sp.StampConfig.load()
    if not cfg.enabled:
        return "stamping is off (board/stamp.yaml)"
    if not sp.WalkCalibration.load().measured:
        return "the walk isn't calibrated yet: run board/calibrate_walk.py"
    if cfg.crouch_trick not in robot.tricks:
        return f"the crouch trick {cfg.crouch_trick} isn't installed"
    if robot.fallen:
        return "Pupper has fallen over"
    return ""


# ------------------------------------------------------------ stamping tests
# board/stamp_test.py drives these through robot/server.py's /board/... endpoints (not Gemini's tools):
# stamp cells one after another, walking back to the start in between, and note where each landed.
HOME_TOL_CM, HOME_TOL_DEG = 2.0, 3.0  # back at the start to within this (forward: half the shortest step)
HOME_MAX_MOVES = 8
going = {"running": False, "result": None}  # the last walk back to the start


def _belly_steering() -> tuple[sp.StampConfig, object] | None:
    """(stamp config, belly calibration) when the belly camera steers (and is calibrated), else None."""
    cfg = sp.StampConfig.load()
    if cfg.steer_camera != "belly" or not belly_camera():
        return None
    bcal = belly_calibration()
    return (cfg, bcal) if bcal is not None else None


async def stamp_test_pose(robot: Robot) -> dict:
    """Where Pupper is on the board, from one averaged look: the start of a test. Steering by the
    belly camera (Pupper started over the grid), from it; else from the fisheye."""
    w, h = _layout().size
    belly_mode = _belly_steering()
    if belly_mode is not None:
        cfg, bcal = belly_mode
        bp, pose, spread, why = await look_belly(robot, cfg, bcal)
        if pose is not None:
            landing = sp.stamp_point(pose, cfg)
            return {"success": True, "message": "", "camera": "belly", "x": _r(pose.x), "y": _r(pose.y),
                    "heading_deg": _r(sp.turn_between(sp.FACING, pose.heading)), "gap": _r(pose.y - h),
                    "right_of_middle": _r(landing[0] - w / 2), "height": _r(bp.height_cm), "spread": _r(spread),
                    "landing": [_r(landing[0]), _r(landing[1])], "markers": len(bp.markers)}
    cal = sp.WalkCalibration.load()
    reading, pose, spread, why = await look_pose(robot, cal)
    if pose is None:
        return {"success": False, "message": why}
    return {"success": True, "message": "", "camera": "own", "x": _r(pose.x), "y": _r(pose.y),
            "heading_deg": _r(sp.turn_between(sp.FACING, pose.heading)), "gap": _r(pose.y - h),
            "right_of_middle": _r(pose.x - w / 2), "height": _r(pose.height_cm), "spread": _r(spread),
            "markers": len(reading.markers)}


async def go_to_belly(robot: Robot, home: sp.Pose, cfg: sp.StampConfig, cal: sp.WalkCalibration, bcal) -> Result | None:
    """Back to the start by the belly camera: its landing spot lined up with the start's (to within
    HOME_TOL_CM). None if the belly camera doesn't see the board from here (the fisheye goes instead)."""
    res = await robot.switch_to(LOCOMOTION_CONTROLLER)
    if not res.ok:
        return res
    bp, pose, spread, why = await look_belly(robot, cfg, bcal)
    if pose is None:
        return None
    target = sp.stamp_point(home, cfg)
    out, _ = await _belly_line_up(robot, target, cfg, cal, _NoTrip(), bcal, (bp, pose, spread), "the start",
                                  tol=HOME_TOL_CM)
    if isinstance(out, Result):
        return out
    if out is not None:
        return Result(False, out)
    _, now, _, _ = await look_belly(robot, cfg, bcal)
    off = (sp.stamp_point(now, cfg) - target) if now is not None else None
    return Result(True, "back at the start (belly camera" + (f": {np.linalg.norm(off):.1f} cm off)" if off is not None else ")"))


async def go_to(robot: Robot, home: sp.Pose, cal: sp.WalkCalibration) -> Result:
    """Walk to `home` (the lens's place and Pupper's heading on the board), the biggest error
    first, looking after every move. As close as the shortest steps allow: about 2 cm sideways,
    3 deg, and only about 4 cm forward (the shortest forward step is ~7 cm)."""
    res = await robot.switch_to(LOCOMOTION_CONTROLLER)
    if not res.ok:
        return res
    for _ in range(HOME_MAX_MOVES):
        _, now, _, why = await look_pose(robot, cal)
        if now is None:
            return Result(False, f"lost sight of the board ({why})")
        fwd, left, turn = sp.moved(now, home)  # what's still to go, along Pupper's heading now
        if worth_moving(cal, "turn", turn, HOME_TOL_DEG):
            axis, amount = "turn", turn
        elif worth_moving(cal, "forward", fwd, HOME_TOL_CM):
            axis, amount = "forward", fwd
        elif worth_moving(cal, "sideways", left, HOME_TOL_CM):
            axis, amount = "sideways", left
        else:
            return Result(True, f"back at the start (off by {fwd:+.1f} cm forward, {left:+.1f} cm left,"
                          f" {turn:+.1f} deg)")
        fell = await drive(robot, axis, amount, cal)
        if fell:
            return fell
    return Result(False, f"couldn't get back to the start in {HOME_MAX_MOVES} moves")


async def stamp_test_go_home(robot: Robot, x: float, y: float, heading_deg: float) -> Result:
    """Queue the walk back to the start (a stamp_test_pose)."""
    if stamping["running"] or going["running"]:
        return Result(False, "Pupper is still busy with the last stamp or walk")
    cal = sp.WalkCalibration.load()
    home = sp.Pose(x, y, sp.rotate(sp.FACING, heading_deg), 0.0)
    note = await prepare_to_move(robot)

    belly_mode = _belly_steering()

    async def job() -> Result:
        try:
            res = await go_to_belly(robot, home, belly_mode[0], cal, belly_mode[1]) if belly_mode else None
            if res is None:  # (not steering by the belly camera, or it doesn't see the board from here)
                res = await go_to(robot, home, cal)
            going["result"] = res
            return res
        finally:
            going["running"] = False

    going.update(running=True, result=None)
    queued = await robot.queue("walk back to the start", job, 15.0, then=LOCOMOTION)
    if not queued.ok:
        going["running"] = False
    return with_note(note, queued)


async def stamp_test_start(robot: Robot, cell: int, hold: bool = False, back_cm: float | None = None) -> Result:
    """Queue a stamping trip to cell (0-8) outside a game; hold: wait over the cell before crouching;
    back_cm: afterwards back off only this far (off the X), not all the way to where it began."""
    if stamping["running"] or going["running"]:
        return Result(False, "Pupper is still busy with the last stamp or walk")
    not_ready = stamping_ready(robot)
    if not_ready:
        return Result(False, not_ready)
    return await start_stamping(robot, cell, hold, back_cm=back_cm)


async def stamp_test_nudge(robot: Robot, forward: float = 0.0, left: float = 0.0, turn: float = 0.0,
                           seconds: float = 0.3) -> Result:
    """One timed move at any speed, below the walking minimums too (board/belly.py --steps
    measures what Pupper's smallest moves really do). Capped at gentle speeds and 2 s."""
    if stamping["running"] or going["running"]:
        return Result(False, "Pupper is still busy with the last stamp or walk")
    vx, vy = float(np.clip(forward, -0.3, 0.3)), float(np.clip(left, -0.3, 0.3))
    wz, secs = float(np.clip(turn, -40.0, 40.0)), float(np.clip(seconds, 0.05, 2.0))

    async def job() -> Result:
        res = await robot.switch_to(LOCOMOTION_CONTROLLER)
        if not res.ok:
            return res
        end = robot.now() + secs
        while robot.now() < end - 1e-6:
            if robot.fallen:
                robot.send_speed(0, 0, 0)
                return Result(False, FELL_MESSAGE)
            robot.send_speed(vx, vy, wz)
            await robot.sleep(1.0 / LLM_CMD_RATE)
        robot.send_speed(0, 0, 0)
        await robot.sleep(SETTLE_S)
        return Result(True, f"nudged {vx:+.2f} m/s forward, {vy:+.2f} left, {wz:+.0f} deg/s for {secs:.2f} s")

    return await robot.queue("nudge", job, secs + SETTLE_S, then=LOCOMOTION)


def stamp_test_continue() -> Result:
    """The person has measured: crouch now."""
    if _go_on is None:
        return Result(False, "Pupper isn't holding over a cell")
    _go_on.set()
    return Result(True, "going on")


def stamp_test_status(robot: Robot) -> dict:
    def res(r):
        return None if r is None else r.as_dict()
    cell = stamping.get("cell")
    return {"stamping": {"running": stamping["running"], "cell": None if cell is None else cell + 1,
                         "holding": stamping.get("holding", False), "crouched": stamping.get("crouched", False),
                         "trip": stamping.get("trip"), "result": res(stamping.get("result"))},
            "going": {"running": going["running"], "result": res(going["result"])},
            "queue": robot.status()}


# ============================================================ what the robot does
async def look_at_board(robot: Robot) -> Result:
    # (Not by the fisheye: from back where Pupper rests it can't tell a faint mark from an empty cell, and
    # once said "no marks" with two O's on the board, 2026-12-01. On the person's turn it's only trusted
    # when it does see their one new O: _fisheye_board.)
    board, why = await read_board(robot)
    if board is None:
        return _anchored(Result(False, why))
    return _anchored(Result(True, describe(board) + " " + referee(board) + (f" {why}" if why else "")))


async def stand_for_game(robot: Robot) -> str:
    """Stand Pupper up (and wait until it stands) unless it already is: "" or why not."""
    if robot.state_now == LOCOMOTION:
        return ""
    res = await stand_up(robot)
    if not res.ok:
        return res.message
    for _ in range(60):  # behind whatever was queued first
        if robot.state_now == LOCOMOTION:
            break
        await robot.sleep(0.25)
    await robot.sleep(WALK_READY_S + SETTLE_S)  # the policy eases in, then the body settles
    return "" if robot.state_now == LOCOMOTION else "Pupper didn't manage to stand up"


REPEAT_WAIT_S = 240.0
BLIND_IN_CM = 40.0  # walking in with neither camera seeing the board: this far at most, then give up


def _approach_y() -> float:
    """Where a walk in by the fisheye leaves the belly camera: just past the grid's near edge."""
    layout = _layout()
    return layout.grid_origin[1] + 3 * layout.cell + READ_START_CM


async def _fisheye_lead_in(robot: Robot, cfg: sp.StampConfig, cal: sp.WalkCalibration, belly_y: float):
    """From back where Pupper rests, where the belly camera sees nothing yet: walk in by the fisheye
    (squared up first) until the belly camera should be over belly_y. The cm walked; None if the
    fisheye doesn't see the board either; a Result if Pupper fell. (2026-12-01: resting further back,
    it walked in blind 24 cm, never found the grid, and walked all the way back.)"""
    _, pose, _, why = await look_pose(robot, cal)
    if pose is None:
        log.info("fisheye lead-in: %s", why)
        return None
    turn = sp.turn_between(pose.heading, sp.FACING)
    if abs(turn) > READ_SQUARE_DEG:
        fell = await drive(robot, "turn", turn, cal)
        if fell:
            return fell
    d = pose.y + cfg.stamp_behind_camera_cm - belly_y  # (the belly camera is about the stamp's distance behind the lens)
    log.info("fisheye lead-in: lens at (%.1f, %.1f), turned %+.0f deg: %.0f cm in", pose.x, pose.y, -turn, d)
    if d < 1.0:
        return 0.0
    fell = await drive(robot, "forward", min(d, 45.0), cal)
    return fell if fell else min(d, 45.0)


_turn_reply = {"n": 0, "res": None}  # the last pupper_move / finish_move reply, for a repeat of that call


def _turn_replied(res: Result) -> Result:
    _turn_reply["n"] += 1
    _turn_reply["res"] = res
    return res


async def _repeat_call() -> Result:
    """A repeat of a pupper_move or finish_move that's still running (Gemini calls again when the person
    talks over it). Answered straight away with "a repeat", Gemini said out loud that its tools wouldn't
    let it move, thought it was waiting, and never finished the winning move (2026-12-01, on Pupper). So
    a repeat waits quietly for the first call to finish, then gives that call's own reply: Gemini Live
    cancels the call the person talked over and ignores its reply when it comes, so the repeat's reply is
    the only one it hears (2026-12-01, live API test). Told "act on your other call's reply", it had
    nothing to act on: it skipped finish_move, then called new_game and pupper_move again."""
    n0 = _turn_reply["n"]
    t0 = time.monotonic()
    while _turn_lock.locked() and time.monotonic() - t0 < REPEAT_WAIT_S:
        await asyncio.sleep(0.25)
    if _turn_reply["n"] != n0 and _turn_reply["res"] is not None:
        return _turn_reply["res"]
    return _anchored(Result(True, "Your other call for this move has just replied: act on that reply, once (say what"
                            " it tells you, and call the tool it names, if it names one). Nothing else to do here."))


def game_now() -> str:
    """The game as it stands, in brackets, for Gemini: every game tool's reply ends with it (Gemini
    forgets games mid-way: the app drops old turns), and so do its instructions when the app connects."""
    if game is None:
        return "No game is going."
    b = game.last if game.pending is None else ttt.place(game.last, game.pending, game.pupper)
    rows = " | ".join(f"row {r + 1}: " + " ".join(b[r * 3:r * 3 + 3]) for r in range(3))
    who = f"you are {game.pupper}, the person is {game.person}, {game.difficulty}"
    if game.over:
        return f"Game over: {game.over} ({who}). Offer a rematch."
    if game.pending is not None:
        cell = ttt.cell_name(game.pending)
        if game.pupper != "X":
            now = (f"You played {cell}: the person draws your O there and makes their move; when they clearly say"
                   " they've made their move (\"done\", \"I made my move\"), call pupper_move")
        elif stamping.get("running") and stamping.get("cell") == game.pending:
            now = f"You played {cell} and are stamping it now: call finish_move (it waits for the stamp)"
        elif _pressed(game.pending):
            now = (f"You played {cell} (stamped). The person's turn: when they clearly say they've made their move"
                   " (\"done\", \"I made my move\"), call pupper_move")
        elif _awaiting_stamp() and not _stopped_since_chosen():
            # (Said "call finish_move now" here, beside a reply saying "don't call anything": at the start of a
            # game Gemini went for the stamp before saying its move, then said it twice. 2026-12-02)
            now = (f"You picked {cell}, not stamped yet. If you haven't said where you're going, say it now; then stop"
                   " talking, without calling anything: Pupper stamps it by itself once you've said it, and Pupper's"
                   " robot sends you a note when it's down. It isn't the person's turn yet: don't ask for their move")
        else:
            now = (f"call finish_move now: your X in {cell} isn't stamped yet, so it stamps it and waits. It isn't the"
                   " person's turn yet: don't ask for their move")
    elif game.turn(game.last) == "pupper":
        now = "Your turn: call pupper_move"
    else:
        now = "The person's turn: when they clearly say they've made their move (\"done\", \"I made my move\"), call pupper_move"
    return f"Game on ({who}). Board (row 1 the far row): {rows}. Next: {now}."


@dataclass
class GameResult(Result):
    """A game tool's reply: what happened (message, what Gemini talks from) and, apart from it, where the
    game stands (game_state). Kept apart: inside the message, Gemini read it out loud every turn, and once
    wrote a made-up one of its own (2026-12-01, board/game_sim.py)."""
    game_state: str = ""

    def as_dict(self) -> dict:
        return {**super().as_dict(), "game_state": self.game_state}


def _anchored(res: Result) -> Result:
    """A game tool's reply, with where the game stands beside it."""
    return GameResult(res.ok, res.message, game_now())


def _stamping_now(robot: Robot) -> bool:
    """Is a stamping job queued or running? (A stop since it was queued cancelled it.)"""
    if robot.stops != stamping.get("stops", robot.stops):
        stamping["running"] = False
    return stamping["running"] and time.monotonic() - stamping.get("since", 0) < STAMP_MAX_S


_finished = {"game": None, "cell": None}  # Pupper's last move that finish_move told the person about


def _move_unfinished(robot: Robot) -> bool:
    """Pupper's own move has started (stamping, or stamped) but finish_move hasn't yet told the person
    it's their turn. A pupper_move then means Gemini lost its place: on 2026-12-01 it skipped finish_move
    and called pupper_move again, which walked in to read the board with Pupper still on it."""
    if game is None or game.pending is None or game.pupper != "X":
        return False
    if _finished["game"] is game and _finished["cell"] == game.pending:
        return False
    if _awaiting_stamp():
        return True  # (chosen, not stamped yet: finish_move stamps it)
    if stamping.get("cell") != game.pending or stamping.get("occupied"):
        return False
    return _stamping_now(robot) or _pressed(game.pending)


def _awaiting_stamp() -> bool:
    """pupper_move has chosen Pupper's move, and finish_move hasn't started its stamp yet."""
    return (game is not None and game.pending is not None and game.pupper == "X" and game.over is None
            and stamping.get("cell") != game.pending)


# In pupper_move's reply: the app (web/services/geminiLive.ts, SELF_STAMP_MARK) looks for this to start the
# stamp itself once Gemini has said the move. Change both together.
SELF_STAMP = "Pupper walks over and stamps your X by itself as soon as you've said it"
STAMP_AUTOSTART_S = 30.0  # a move chosen, and no finish_move this long after: stamp it anyway (the app didn't
# start it: an old app page, say), so Pupper doesn't stand on the board for ever


# When Pupper's latest move was chosen (to stamp once Gemini has said it), and the reply that told Gemini so
_chosen = {"robot": None, "stops": 0, "reply": ""}


def _stopped_since_chosen() -> bool:
    """A stop since Pupper's move was chosen: then nothing stamps it by itself (the app and _autostart_later
    both hold off), and finish_move has to be called."""
    return _chosen["robot"] is not None and _chosen["robot"].stops != _chosen["stops"]


def _await_stamp(robot: Robot, cell: int, reply: str) -> str:
    """Pupper's move (game.pending) is chosen, not stamped: the app starts the stamp once Gemini has said it."""
    # (Stamping from here, Pupper was on its way, or done, before Gemini spoke, and said "hands off while I
    # stamp" after it had: 2026-12-02.) The last stamp's state is cleared, so this move doesn't read as stamped already.
    stamping.update(cell=None, crouched=False, occupied=False, result=None)
    _chosen.update(robot=robot, stops=robot.stops, reply=reply)
    _autostart_later(robot, cell)
    return reply


def _autostart_later(robot: Robot, cell: int) -> None:
    g, stops = game, robot.stops

    async def later():
        await asyncio.sleep(STAMP_AUTOSTART_S)
        if (game is not g or not _awaiting_stamp() or g.pending != cell or robot.stops != stops
                or _turn_lock.locked() or _stamping_now(robot)):
            return  # (finish_move came, the person said stop, or the game moved on)
        async with _turn_lock:
            if _awaiting_stamp() and g.pending == cell:
                log.warning("no finish_move %.0f s after choosing %s: stamping it anyway", STAMP_AUTOSTART_S,
                            ttt.cell_name(cell))
                await _stamp_pending(robot)

    asyncio.get_running_loop().create_task(later())


async def _back_off_if_stranded(robot: Robot) -> None:
    """A stop cut the last stamping trip off partway (walking in, crouched, or backing off): walk back to
    rest before anything else, so the next read starts where Pupper thinks it is. Stop itself still
    halts at once; this happens on the next game call, which the person asks for."""
    if stamping.get("backed") is not False or _stamping_now(robot) or robot.fallen:
        return
    stamping["backed"] = None  # (once)
    log.info("the stamping trip was stopped partway: backing off to rest first")
    _belly_in.update({"in": True, "y": None})
    await back_to_rest(robot)  # (finds where it is with the belly camera; doesn't move if it can't tell)


_starting = {"on": False}  # a new_game call is running (standing Pupper up, or reading the board)


async def new_game(robot: Robot, first: str = "person", difficulty: str = "normal",
                   pupper_is: str = "X", fresh: bool = False, restart: bool = False) -> Result:
    # A second new_game while the first is still going (Gemini calls again when the person talks over it): wait
    # for the first, then answer this one the same way (_new_game repeats the reply that chose Pupper's move).
    _stop_song()  # (a rematch: Pupper listens again)
    t0 = time.monotonic()
    while _starting["on"] and _turn_lock.locked() and time.monotonic() - t0 < 60.0:
        await asyncio.sleep(0.1)
    if _turn_lock.locked():
        return _anchored(Result(False, BUSY))
    async with _turn_lock:
        _starting["on"] = True
        try:
            return _anchored(await _new_game(robot, first, difficulty, pupper_is, fresh, restart))
        finally:
            _starting["on"] = False


async def _new_game(robot: Robot, first: str = "person", difficulty: str = "normal",
                    pupper_is: str = "X", fresh: bool = False, restart: bool = False) -> Result:
    """A game on the board as it is: empty, or one already going (then pupper_is says
    which mark is Pupper's, and the counts say whose turn it is). fresh: start over on a
    fresh board, as the person says, without reading it (a misread can't stop a restart).
    A game already going, with moves made, carries on unless restart (the person asked)."""
    global game
    if _stamping_now(robot):
        return Result(False, f"A game is going: Pupper is stamping its X in {ttt.cell_name(stamping['cell'])} right"
                      " now. Carry on with this game, don't start another: once Pupper has backed off, ask the"
                      " person to make their move.")
    if game is not None and game.over is None and not restart and (game.pending is not None or game.last != "........."):
        if _awaiting_stamp() and not _stopped_since_chosen() and _chosen["reply"]:
            # (Gemini called new_game twice at once; the second, told "a game is already going: ask them to draw
            # their O", said that instead of its opening line: 2026-12-02 18:27.) The same reply as the first.
            log.info("new_game again before Pupper's move in %s was stamped: the same reply", ttt.cell_name(game.pending))
            return Result(True, _chosen["reply"])
        if game.pending is not None and game.pupper == "X" and not _pressed(game.pending):
            state = f"Pupper picked {ttt.cell_name(game.pending)}, but its X isn't stamped there yet"
        elif game.pending is not None and game.pupper == "X":
            state = (f"Pupper played {ttt.cell_name(game.pending)} and stamped its X there; it's the person's turn:"
                     " ask them to draw their O and say when they're done")
        elif game.pending is not None:
            state = (f"Pupper played {ttt.cell_name(game.pending)}: the person draws Pupper's O there, then makes"
                     " their move")
        else:
            state = game.status(game.last)
        return Result(False, f"A game is already going ({state}). Carry on with it, don't start another. Only if"
                      " the person asked to start over (on a fresh board), call new_game again with restart=true.")
    pupper_is = (pupper_is or "X").upper()
    if pupper_is not in ("X", "O"):
        return Result(False, "pupper_is must be X or O")
    why = await stand_for_game(robot)  # Pupper reads and plays standing
    if why:
        return Result(False, why)
    _belly_where["y"] = None  # (set down by hand for a new game: where it is, only its camera knows)
    if fresh:
        game = ttt.Game(pupper="X", first=first, difficulty=difficulty)
        return await _opening(robot, f"New game ({difficulty}) on a fresh board: Pupper is X and stamps its moves;"
                              " the person is O.")
    board, why = await read_board(robot)
    if board is None:
        return Result(False, why)
    note = ""
    if "?" in board and not any(m in "XO" for m in board):  # no mark anywhere it looked: a fresh board
        note = (f" (Pupper couldn't see {', '.join(ttt.cell_name(i) for i, m in enumerate(board) if m == '?')},"
                " but saw no marks anywhere: it takes the board as fresh. If there is a mark, say so.)")
        board = "........."
    if "?" in board:
        return Result(False, describe(board) + " If the board is fresh, call new_game again with fresh=true.")
    me, them = pupper_is, ttt.other(pupper_is)
    stamps = me == "X"
    how = "stamps its moves" if stamps else "can only stamp X, so the person draws Pupper's O for it"
    if board == ".........":
        game = ttt.Game(pupper=me, first=first, difficulty=difficulty)
        head = f"New game ({difficulty}): Pupper is {me} and {how}; the person is {them}."
        if stamps:
            res = await _opening(robot, head)
            return Result(res.ok, res.message + note)
        who = "Pupper goes first: call pupper_move now." if first == "pupper" else \
            f"The person goes first: ask them to draw an {them} and say when they're done."
        return Result(True, f"{head} {who}{note}")
    # A game already on the board: carry on from here.
    nx, no = board.count("X"), board.count("O")
    if abs(nx - no) > 1:
        return Result(False, describe(board) + f" That's {nx} X and {no} O, which no game can reach: ask"
                      " the person to fix the board or start a fresh one.")
    if nx != no:  # the mark with more went first
        first = "pupper" if ("X" if nx > no else "O") == me else "person"
    # (equal counts: whoever went first moves next, so `first` says whose turn it is)
    game = ttt.Game(pupper=me, first=first, difficulty=difficulty)
    game.accept(board)
    game.their_move = None
    status = game.status(board)
    if status.startswith("Game over"):
        game = None
        return Result(True, describe(board) + " " + status + " Offer a new game on a fresh board.")
    turn = ("It's Pupper's turn: call pupper_move now." if game.turn(board) == "pupper" else
            f"It's the person's turn: ask them to draw their {them} and say when they're done.")
    return Result(True, describe(board) + f" Carrying on this game ({difficulty}): Pupper is {me} and {how};"
                  f" the person is {them}. {turn}")


OPENING_PUPPER = "Okay, I'm going now! Hands off the board, I'll aim for {place}."
OPENING_PERSON = "You go first! Draw your O, and tell me when you're done."


async def _opening(robot: Robot, head: str) -> Result:
    """A new game on an empty board, Pupper X: one set line to say. When Pupper goes first, its first move is
    chosen here, and it stamps it once Gemini has said the line, as after pupper_move. (new_game, then
    pupper_move, then the stamp: Gemini talked around each one and said its opening three ways, "I'll go first",
    "I'm going first to mark a space, hands off", "I'm taking the center, hands off": 2026-12-01, game_sim.)"""
    if game.first != "pupper":
        return Result(True, f"{head} The person goes first. Say now exactly this, once, and nothing else:"
                      f" \"{OPENING_PERSON}\" Then wait: only when they clearly say they've made their move, call"
                      " pupper_move.")
    await _back_off_if_stranded(robot)  # (a stop cut the last game's trip off: start from rest)
    cell = ttt.choose(game.last, game.pupper, game.difficulty)  # (an empty board: no need to look)
    game.pending = cell
    line = OPENING_PUPPER.format(place=ttt.cell_name(cell))
    return Result(True, _await_stamp(robot, cell, (
        f"{head} Pupper goes first: its first move is {ttt.cell_name(cell)}. Say now exactly this, once, and nothing"
        f" else: \"{line}\" Then stop talking, without calling anything (not pupper_move: this was it): {SELF_STAMP}."
        " When it's down, Pupper's robot sends you a note, and that's when you tell the person you've made your move.")))


async def pupper_move(robot: Robot, their_move: int | None = None, reread: bool = False) -> Result:
    """Pupper's turn. Steering by the belly camera, it walks onto the board to read it and stays
    there to stamp; if it won't stamp after all (game over, a problem), it backs off again."""
    if _turn_lock.locked():
        return await _repeat_call()
    async with _turn_lock:
        res = _turn_replied(_anchored(await _pupper_move(robot, their_move, reread)))
    if _belly_in["in"] and not stamping["running"] and not _awaiting_stamp():
        await back_to_rest(robot)
    return res


async def _pupper_move(robot: Robot, their_move: int | None, reread: bool = False) -> Result:
    if game is None:
        return Result(False, "No game is going: call new_game first (it carries on a game already on"
                      " the board: ask the person which mark is Pupper's).")
    if their_move is None and not reread and _move_unfinished(robot):
        log.info("pupper_move before finish_move: finishing Pupper's move in %s instead", ttt.cell_name(game.pending))
        return await _finish_move(robot)
    await _back_off_if_stranded(robot)
    # Still stamping its last X: wait for that here, then go on. (Told "wait until it has backed off",
    # Gemini stopped calling pupper_move at all, even after the stamp was done: 2026-12-01, game_sim.)
    waited = 0.0
    while _stamping_now(robot) and waited < STAMP_WAIT_S:
        await asyncio.sleep(0.5)
        waited += 0.5
    if _stamping_now(robot):
        return Result(False, f"Pupper is still stamping its X in {ttt.cell_name(stamping['cell'])}; it's nearly done."
                      " Tell the person, and when they say go, call pupper_move again.")
    if game.pending is not None and stamping.get("occupied") and stamping.get("cell") == game.pending:
        note = f"(Pupper found an O already in {ttt.cell_name(game.pending)}: it had misread the board, so it read it again.) "
        game.pending, stamping["occupied"], reread = None, False, True  # (its move didn't happen: choose again)
        res = await _pupper_move(robot, their_move, reread)
        return Result(res.ok, note + res.message)
    if game.pending is not None and game.pupper == "X" and not _pressed(game.pending):
        return await _stamp_pending(robot)  # its last stamp gave up before pressing: stamp it again
    if not reread and game.pending is None and game.turn(game.last) == "pupper":
        board, why = game.last, ""  # Pupper's move and nothing new can be on the board (it goes first): no look
    else:
        _last_read.clear()
        board, why = None, ""
        if (FISHEYE_FIRST and not reread and game.pupper == "X" and not _belly_in["in"]
                and _belly_steering() is not None):
            board = await _fisheye_check(robot, their_move)  # from where it rests: no walk in, when it's clear
        if board is None:
            board, why = await read_board(robot, stay=True, their_move=their_move)
            if board is None:
                return Result(False, why)
            if _last_read and not reread:  # read from the belly: what's new on it, given what Pupper knows
                board, why = _new_since(_last_read["raw"], _last_read["unseen"], their_move)
                if board is None:
                    return Result(False, why)
    if "?" in board:
        return Result(False, describe(board) + (f" {why}" if why else ""))
    if reread:  # the person says Pupper misread the board before: this reading replaces what it remembered
        firsts, seconds = board.count(game.first_mark), board.count(ttt.other(game.first_mark))
        if not 0 <= firsts - seconds <= 1:
            return Result(False, describe(board) + f" Read again, that's {board.count('X')} X and"
                          f" {board.count('O')} O, which this game can't reach ({game.first_mark} went first):"
                          " ask the person to fix the board, or start a new game on a fresh board.")
        game.last, game.pending, game.their_move = board, None, None
    note = ""
    if game.pending is not None and board[game.pending] == ".":  # Pupper's last X isn't there
        stray = [i for i in range(9) if game.last[i] == "." and board[i] == game.pupper]
        if len(stray) == 1 and stamping["cell"] == game.pending:  # the stamp slipped into another empty cell
            note = (f"Pupper's stamp landed in {ttt.cell_name(stray[0])} instead of"
                    f" {ttt.cell_name(game.pending)}: that counts as Pupper's move. ")
            game.pending = stray[0]
        elif game.pupper == "X":  # its X doesn't show: stamp it again (never ask the person to draw it)
            stamping["crouched"] = False
            return await _stamp_pending(robot)
        else:
            return Result(False, f"Pupper's O isn't in {ttt.cell_name(game.pending)} yet: ask the person to draw it"
                          " there (Pupper's stamp only makes X), then to make their move.")
    problems = game.problems(board)
    if problems:
        return Result(False, note + "Can't move yet, something doesn't add up: " + "; ".join(problems)
                      + ". Ask the person to fix the board.")
    game.accept(board)
    _read_misses["n"] = 0
    # The person's move since Pupper's last, so Gemini can say it without a look_at_board first.
    played = note + (f"They played {ttt.cell_name(game.their_move)}. " if game.their_move is not None else "")
    status = game.status(board)
    if status.startswith("Game over"):
        return Result(True, played + status + " Offer a rematch.")
    if game.turn(board) != "pupper":
        return Result(False, f"It's the person's turn: they haven't drawn their {game.person} yet.")
    cell = ttt.choose(board, game.pupper, game.difficulty)
    game.pending = cell
    game.their_move = None  # reported
    wins = " Once it's stamped, Pupper wins!" if ttt.winner(ttt.place(board, cell, game.pupper)) else ""
    # The move first, and say it now: Gemini talks while pupper_move works (20-30 s on Pupper) and guesses a
    # cell; told to say this reply's move, it corrects itself (2026-12-01, board/game_sim.py transcripts).
    place = ttt.cell_name(cell)
    # Say the move now, and that's all: the app starts the stamp (finish_move) once Gemini's line has played,
    # and passes finish_move's reply on as a note (geminiLive.ts, SELF_STAMP_MARK). gemini-3.1-flash-live
    # doesn't talk while a call runs, and doesn't talk between a reply and its next call: told to say the move
    # and then call finish_move, it called it at once and said the move after the stamp (2026-12-02, 17:26).
    line = (f"in one or two short sentences what they played (if they did), why you're picking your spot (a few"
            f" words, from the reason above) and where you're going, by its place (never a number), for example"
            f" \"You took the middle left, so I'll block you: I'm going for {place}. Hands off the board while I"
            " stamp!\" It's your real move: if you already named another place, correct it.")
    head = f"Your move: {place} ({ttt.reason(board, cell, game.pupper)}).{wins} {played}"
    if game.pupper != "X":  # (carrying on a game where Pupper is O: its stamp only makes X)
        return Result(True, f"{head}Say {line} Pupper's stamp only makes X: ask the person to draw Pupper's O there,"
                      " then to make their move and say when they're done.")
    move = (f"{head}Say now {line} Then stop talking, without calling anything: {SELF_STAMP}. When it's down,"
            " Pupper's robot sends you a note, and that's when you tell the person you've made your move.")
    return Result(True, _await_stamp(robot, cell, move))  # chosen, not stamped: stamped after Gemini has said it


async def _stamp_pending(robot: Robot, move: str = "") -> Result:
    """Stamp Pupper's move (game.pending): a new one, or one whose stamp hasn't pressed yet."""
    cell = game.pending
    place = ttt.cell_name(cell)
    again = "" if move else (f"Your X in {place} isn't stamped yet, so Pupper is stamping it now. Say so in one short"
                             f" line (\"I'm stamping my X in {place}, hands off!\"), then call finish_move: it waits"
                             " while you stamp and back off.")
    not_ready = stamping_ready(robot)
    if not not_ready:
        queued = await start_stamping(robot, cell, rest=True)
        if queued.ok:
            return Result(True, f"{move}{again}")
        not_ready = queued.message
    return Result(False, f"Your X still has to be stamped in {place}, but Pupper can't right now ({not_ready})."
                  " Help fix that, then call finish_move: it stamps the X then.")


FINISH_WAIT_S = 150.0  # finish_move waits at most this long for a stamping job (its tries included)
CELEBRATE_TRICK = "sit_stay_shake"  # Pupper's winning stamp: once it has backed off, it sits ...
CELEBRATE_ACTION = "shake_right"  # ... and holds up a paw for a high five (it stays sitting; a new game stands it up)
CELEBRATE_WAIT_S = 40.0  # a win waits this long at most for the back-off, so its line comes with the paw
WIN_SONG = Path.home() / "tictctoe_song.mp3"  # played on Pupper's speaker when it wins (copied from the laptop)
WIN_SONG_AFTER_S = 5  # it starts this long after the win reply: Gemini's "Woohoo, I won!" line comes first
WIN_SONG_PLAY_S = 15  # then plays this long at most (fading out over the last WIN_SONG_FADE_S)
WIN_SONG_FADE_S = 2
# (The app stops listening while it plays: the laptop's mic would hear the lyrics as someone talking. It finds
# the timing in the win reply, "Pupper's song plays on its speaker in N s, for M s": geminiLive.ts, SONG_MARK.)
_song: dict = {"proc": None}


async def _song_seconds() -> int:
    """How long WIN_SONG plays, whole seconds rounded up (0 if it can't tell)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1",
            str(WIN_SONG), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await asyncio.wait_for(proc.communicate(), 5.0)
        return math.ceil(float(out.decode().strip()))
    except (OSError, ValueError, asyncio.TimeoutError):
        return 0


def _stop_song() -> None:
    proc = _song["proc"]
    if proc is not None and proc.returncode is None:
        proc.terminate()
    _song["proc"] = None


def _play_song_later(robot: Robot, stops: int) -> None:
    """WIN_SONG on Pupper's speaker, WIN_SONG_AFTER_S from now; a stop (or a new game) ends it."""
    async def later():
        await asyncio.sleep(WIN_SONG_AFTER_S)
        if robot.stops != stops:
            return
        _stop_song()
        try:
            proc = await asyncio.create_subprocess_exec(
                "ffplay", "-nodisp", "-autoexit", "-loglevel", "error", "-t", str(WIN_SONG_PLAY_S),
                "-af", f"afade=t=out:st={WIN_SONG_PLAY_S - WIN_SONG_FADE_S}:d={WIN_SONG_FADE_S}", str(WIN_SONG),
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        except OSError as e:
            log.warning("win song: %s", e)
            return
        _song["proc"] = proc
        while proc.returncode is None:
            if robot.stops != stops:
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), 0.5)
            except asyncio.TimeoutError:
                pass

    asyncio.get_running_loop().create_task(later())


async def _celebrate(robot: Robot, stops: int) -> str:
    """Pupper won: once it has backed off, sit and hold up a paw for a high five, and tell Gemini what to say
    (its reply comes then, so "give me a high five" lands with the paw). The robot queues it, not Gemini: a
    call Gemini should make after speaking sometimes never comes."""
    plain = "Celebrate, then offer a rematch."
    waited = 0.0
    while _stamping_now(robot) and waited < CELEBRATE_WAIT_S:  # (still backing off the board)
        await asyncio.sleep(0.5)
        waited += 0.5
    if robot.stops != stops or CELEBRATE_TRICK not in robot.tricks:  # (a stop: no sitting down by itself)
        return plain
    res = await play_trick(robot, CELEBRATE_TRICK)
    if res.ok:
        res = await interactive_action(robot, CELEBRATE_ACTION)
    if not res.ok:
        log.warning("celebration %s %s: %s", CELEBRATE_TRICK, CELEBRATE_ACTION, res.message)
        return plain
    high_five = ("Pupper is sitting down and holding up its paw for a high five, by itself, right now: don't call a"
                 " trick. Say now, in one short line: \"Woohoo, I won! Give me a high five!\"")
    song_s = min(await _song_seconds(), WIN_SONG_PLAY_S) if WIN_SONG.exists() else 0
    if not song_s:
        return f"{high_five}, then offer a rematch."
    _play_song_later(robot, stops)
    return (f"{high_five} and nothing more: Pupper's song plays on its speaker in {WIN_SONG_AFTER_S} s, for {song_s} s."
            " Don't talk over it: when it's over, Pupper's robot tells you, and then you offer a rematch.")


async def finish_move(robot: Robot) -> Result:
    """Pupper's move, finished: wait until its X is stamped and it has backed off (stamping it again if
    every try gave up), then say it's the person's turn. pupper_move starts the stamp; this waits for it,
    so Gemini can say where it's going first, and that it's done after (2026-12-01)."""
    if _turn_lock.locked():
        return await _repeat_call()
    async with _turn_lock:
        return _turn_replied(_anchored(await _finish_move(robot)))


async def _finish_move(robot: Robot) -> Result:
    if game is None:
        return Result(False, "No game is going: there's no move to finish.")
    if game.pending is None or game.pupper != "X":
        return Result(True, "There's no stamp to finish right now; game_state says what's next.")
    cell = game.pending
    place = ttt.cell_name(cell)
    stops = robot.stops
    if _finished["game"] is game and _finished["cell"] == cell and not _stamping_now(robot):
        # (2026-12-02: after a read that missed the person's O, Gemini called finish_move, got this move's
        # "I made my move" line again, said it, and lost the game's thread)
        return Result(True, f"Nothing to finish: your X in {place} is already down, and you already told the person."
                      " If you were looking for their move, say you're taking another look, then call pupper_move again.")
    if stamping.get("cell") != cell and not _stamping_now(robot):  # chosen by pupper_move: the stamp starts now
        res = await _stamp_pending(robot)
        if not res.ok:
            return res
    for again in (False, True):
        waited = 0.0  # (until the stamp has pressed: then Pupper says it's made its move while it walks back)
        while _stamping_now(robot) and not _pressed(cell) and waited < FINISH_WAIT_S:
            await asyncio.sleep(0.5)
            waited += 0.5
        if _pressed(cell):
            break
        if robot.stops != stops:  # (the app calls finish_move itself and waits here; a stop means stay put)
            return Result(False, f"Stopped before your X in {place} went down: Pupper stays put. When they say to"
                          " carry on, call finish_move (it walks Pupper back off the board first).")
        if _stamping_now(robot) and not _pressed(cell):
            return Result(False, f"Still stamping your X in {place}: say it's nearly done, then call finish_move again.")
        if stamping.get("occupied") and stamping.get("cell") == cell:
            return Result(False, f"Pupper found an O already in {place}: it had misread the board, so it didn't stamp"
                          " there. Say \"Oops, that spot's taken! Let me look again.\", then call pupper_move (it reads"
                          " the board again and picks a new move).")
        if _pressed(cell) or again:
            break
        await _back_off_if_stranded(robot)  # (a stop cut the trip off: start the next try from rest)
        res = await _stamp_pending(robot)  # every try gave up before pressing: once more, and wait again
        if not res.ok:
            return res
    if not _pressed(cell):
        return Result(False, f"Your stamp in {place} didn't go down yet. Say you're having another go, then call"
                      " finish_move again.")
    await _back_off_if_stranded(robot)  # (stopped after pressing, before it had backed off)
    _finished.update(game=game, cell=cell)
    after = ttt.place(game.last, cell, game.pupper)
    if ttt.winner(after) or "." not in after:  # that stamp ended the game: the game knows it now
        game.accept(after)
        game.status(after)
    if ttt.winner(after):
        return Result(True, f"Your X is stamped in {place}, and that wins the game! {await _celebrate(robot, stops)}")
    if "." not in after:
        return Result(True, f"Your X is stamped in {place}, and the board is full: it's a stalemate. Offer a rematch.")
    return Result(True, f"Your X is stamped in {place}, and you're walking back now. Say now, in one short line: \"I made"
                  f" my move in {place}: your turn! Let me know when you're done.\" (If you haven't yet said what"
                  " they played and where you went, say it in that same line.)")


# ============================================================ what Gemini reads
@tool(
    "new_game",
    "Start a tic-tac-toe game on the printed board, or carry on one already drawn"
    " on it. Pupper stands up first. On an empty board: Pupper is X and stamps its"
    " moves; ask who goes first, unless they said, then call it as soon as they answer,"
    " without saying anything first: its reply gives you the one line to say (when"
    " Pupper goes first, that line is its first move). On a board with marks already:"
    " ask which mark is Pupper's (pupper_is) unless they said, and, only if there"
    " are as many X as O, whose turn it is (first).",
    first=Param("string", "Who moves first: pupper when the person says you (Pupper) go first, person when"
                " they go first. Carrying on a game with as many X as O: whose turn it is.",
                enum=["person", "pupper"], required=True),
    pupper_is=Param("string", "Pupper's mark: X (it stamps) unless the person says Pupper is O"
                    " in a game already on the board.", enum=["X", "O"], required=False),
    difficulty=Param("string", "How well Pupper plays: easy (often silly moves), normal (sometimes"
                     " slips), unbeatable. Normal unless the person asks.", enum=ttt.DIFFICULTIES, required=False),
    fresh=Param("boolean", "True for a new game on an empty board (the usual start, or a restart):"
                " Pupper doesn't read it first. Leave it out only to carry on a game already drawn.", required=False),
    restart=Param("boolean", "True only when the person asks to start over while a game is going.",
                  required=False),
)
async def new_game_tool(robot: Robot, first: str = "person", difficulty: str = "normal",
                        pupper_is: str = "X", fresh: bool = False, restart: bool = False) -> Result:
    return await new_game(robot, first, difficulty, pupper_is, bool(fresh), bool(restart))


@tool(
    "finish_move",
    "Pupper stamps its move by itself once you've said where you're going (pupper_move's reply), so you don't"
    " call this for that. Call it only when a reply or game_state tells you to (after a stop, or when the stamp"
    " didn't go down): Pupper walks over, stamps its X and backs off (up to a minute or so), then it says it's"
    " the person's turn. Never call it twice for one move." + " Moves Pupper; stop cancels it.",
)
async def finish_move_tool(robot: Robot) -> Result:
    return await finish_move(robot)


# Told while Pupper walks over to stamp (the app asks for one: geminiLive.ts, tellFunFact), or when the person
# asks. Each game goes through them all, in a shuffled order, before any comes round again.
# (A fact, and how to say it when not just "in your own words". The accent one: told "Say this one in your best
# British accent!" at the end of the fact, Gemini said it in its own voice, 2026-12-02; it gets the exact line
# to say now, and the prompt says it does voices.)
BRITISH = ("Start the way you start every fun fact, in your own voice (\"Here's a fun fact!\"). Then say this exact"
           " line, the whole of it, in a strong, posh British accent, like a proper English butler, and go back to"
           " your own voice after: \"In Britain, old chap, they call it Noughts and Crosses! Jolly good!\"")
FUN_FACTS = [
    ("Tic-tac-toe is over 3,000 years old: people played games like it in ancient Egypt!", ""),
    ("In Britain, tic-tac-toe is called Noughts and Crosses.", BRITISH),
    ("There are over 200 thousand different ways a game of tic-tac-toe can be played.", ""),
    ("Tic-tac-toe can be played on a giant board, with people standing in for the Xs and Os!", ""),
    ("Tic-tac-toe is often used to teach beginners the basics of artificial intelligence.", ""),
]
_facts_left: list[tuple[str, str]] = []
_last_fact: dict = {"fact": None}


def _next_fact() -> tuple[str, str]:
    if not _facts_left:
        _facts_left.extend(random.sample(FUN_FACTS, len(FUN_FACTS)))
        if len(_facts_left) > 1 and _facts_left[-1] == _last_fact["fact"]:  # (not the same one twice running)
            _facts_left[0], _facts_left[-1] = _facts_left[-1], _facts_left[0]
    _last_fact["fact"] = _facts_left.pop()
    return _last_fact["fact"]


@tool(
    "fun_fact",
    "A tic-tac-toe fun fact to tell the person, a different one each time. Nothing moves and it's instant."
    " Pupper's robot sends you one by itself while Pupper walks over to stamp; call this only when the person"
    " asks for a fun fact.",
)
async def fun_fact_tool(robot: Robot) -> Result:
    fact, how = _next_fact()
    if how:
        return Result(True, f"Tell the person this fun fact: {fact} {how}")
    return Result(True, f"Tell the person this fun fact, in your own words, in one or two short, excited sentences:"
                  f" {fact}")


@tool(
    "game_status",
    "Is a tic-tac-toe game going? The board as Pupper remembers it, whose turn it is, and what to do"
    " next. Nothing moves and it's instant: call it whenever you're not sure where the game is.",
)
async def game_status_tool(robot: Robot) -> Result:
    return GameResult(True, game_now(), game_now())


@tool(
    "look_at_board",
    "Read the tic-tac-toe board with Pupper's camera: each cell X, O, . (empty)"
    " or ? (too blurry), cells 1 to 9 from Pupper's side, and during a game whose"
    " turn it is, who won, or what doesn't add up. Call it when someone asks about"
    " the board; during a game, pupper_move already reads it. Trust it over the"
    " video. Nothing moves, unless the belly camera reads the board: then Pupper"
    " walks onto it to look, and back off again.",
)
async def look_at_board_tool(robot: Robot) -> Result:
    return await look_at_board(robot)


@tool(
    "pupper_move",
    "Call it only when the person clearly says they've made their move (\"done\", \"I made my"
    " move\", \"I took my turn\", \"your turn\") or names the cell they played, before saying"
    " anything (when Pupper goes first, new_game picks its first move: no call). \"Okay\", \"yes\", \"nice\" or chat"
    " aren't a move: keep waiting (it walks Pupper onto the board). It reads the"
    " board itself (no look_at_board first),"
    " checks the game, says what they played and picks Pupper's move (Pupper"
    " stamps it by itself once you've said where you're going), or says the game is over. It walks onto the board to read it first: up to a"
    " minute, so never call it again while waiting for its reply. When it can't"
    " go on, its reply says what to ask or do: do that, then call it again." + " Moves Pupper; stop cancels it.",
    their_move=Param("number", "The cell the person says they just played, 1-9 as seen from Pupper's side:"
                     " 1 top left, 2 top middle, 3 top right, 4 middle left, 5 center, 6 middle right,"
                     " 7 bottom left, 8 bottom middle, 9 bottom right (the top row is the far row).",
                     required=False),
    reread=Param("boolean", "True when the person says Pupper read the board wrong: it reads it again"
                 " and trusts that reading over what it remembered.", required=False),
)
async def pupper_move_tool(robot: Robot, their_move: float | None = None, reread: bool = False) -> Result:
    cell = int(their_move) - 1 if their_move is not None and 1 <= int(their_move) <= 9 else None
    return await pupper_move(robot, cell, bool(reread))
