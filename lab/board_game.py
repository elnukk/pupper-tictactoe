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
import json
import math
import logging
import os
import queue
import sys
import time
from pathlib import Path

from part3_follow import prepare_to_move
from part4_tricks import play_policy_trick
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
SETTLE_S = 1.5  # after a move, stand still this long before looking (as calibrate_walk.py does: the body stops swaying)
LOOK_FRAMES = 3  # a stamping look averages Pupper's pose over this many successive camera frames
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
    """What the game makes of this board; a consistent board becomes the game's state."""
    if game is None:
        return "No game is going: call new_game to start one."
    if "?" in board:
        return "Can't check the game until every cell can be read."
    problems = game.problems(board)
    if problems:
        return ("Something doesn't add up: " + "; ".join(problems)
                + ". Tell the person in a friendly way and ask them to fix the board, then look again.")
    game.accept(board)
    return game.status(board)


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
                     hold: bool = False, rest: bool = False) -> Result:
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
                res = await _stamp_trip_belly(robot, cell, target, cfg, cal, trip, hold, bcal, rest)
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
    good = [(f, bp) for f, bp in zip(frames, found) if bp is not None and bp.fit_px <= BELLY_MAX_FIT_PX]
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
                                 trip: Trip, hold: bool, walked: float, bcal) -> Result:
    """Lined up by the belly camera: crouch, then (before backing off, still over the cell) find
    the new X from the same camera, then back off."""
    import belly
    from landing import Landing

    before_frame, before_bp = _belly_last.get("frame"), _belly_last.get("pose")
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
    after_bp, _, _, why = await look_belly(robot, cfg, bcal)  # standing again, over the cell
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
    back = await _back_off(robot, walked, cal, "")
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
                            trip: Trip, hold: bool, bcal, rest: bool = False) -> Result:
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
    for i in range(BELLY_MAX_APPROACH + 1):  # 1. straight in
        bp, pose, spread, why = await look_belly(robot, cfg, bcal)
        trip.image("look", _last_frame.get("usb"))
        if pose is not None:
            break
        if i == BELLY_MAX_APPROACH:
            return await _back_off(robot, walked, cal, f"walked {walked:.0f} cm in, and the belly camera never saw the"
                                   f" grid ({why}): python3 board/belly.py shows what it sees")
        trip.step(kind="approach", forward=BELLY_APPROACH_CM, lost=why)
        fell = await drive(robot, "forward", BELLY_APPROACH_CM, cal)
        if fell:
            return fell
        walked += BELLY_APPROACH_CM

    if rest:  # (a game's stamp: back off to rest afterwards, for the person's turn, not just to where it began)
        walked += max(0.0, _rest_y() - (bp.y + walked))
    out, lined = await _belly_line_up(robot, target, cfg, cal, trip, bcal, (bp, pose, spread), ttt.cell_name(cell))
    walked += lined
    if isinstance(out, Result):
        return out  # (it fell)
    if out is not None:
        return await _back_off(robot, walked, cal, out)
    return await _press_and_check_belly(robot, cell, target, cfg, cal, trip, hold, walked, bcal)


# ------------------------------------------------------------ reading the board from the belly
# (2026-11-29) Resting off the grid on the person's turn, the belly camera can't read the marks.
# On Pupper's turn it walks straight in, looking down every READ_STEP_CM, until it's over the
# middle square: its front feet and the clear tube in front of the camera hide a different few
# cells from each stop, so each cell is taken from the nearest stop that saw all of its middle.
# Then it stamps from there, and backs off to rest (REST_GAP_CM) for the person's turn.
REST_GAP_CM = 15.0  # resting: the camera this far beyond the grid's near edge (its front feet off the grid)
READ_STEP_CM = 5.0  # walking in to read: a look every this far ...
READ_END_CM = 1.0  # ... until the camera is over the middle square, this far short of its middle
READ_MAX_STOPS = 9
READ_WAIT_S = 120.0  # pupper_move waits at most this long for the walk in and the reading
_belly_in: dict = {"in": False, "y": None}  # walked in to read and stayed (y: the camera, board cm)


def _rest_y() -> float:
    """Where the belly camera rests (board y, cm), off the grid's near edge."""
    layout = _layout()
    return layout.grid_origin[1] + 3 * layout.cell + REST_GAP_CM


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
        return out[0] if isinstance(out, tuple) else out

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
    for stop in range(READ_MAX_STOPS + 1):
        bp, pose, _, why = await look_belly(robot, cfg, bcal)
        if bp is not None:
            y = bp.y
            frame = _belly_last["frame"]
            cells = await asyncio.to_thread(belly.read_cells, frame, bp, layout)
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
                     "".join(c.mark if c.in_view >= belly.CELL_SEEN else "_" for c in cells))
            if all(b is not None and b[1] != "?" for b in best) or y <= end_y + 1.0:
                break
            turn = sp.turn_between(pose.heading, sp.FACING)
            if abs(turn) > cfg.big_turn_deg:  # (each step turns it right a little)
                fell = await drive(robot, "turn", turn, cal)
                if fell:
                    return None, fell.message, []
            step = min(READ_STEP_CM, y - end_y)
        elif stop == READ_MAX_STOPS or (y is None and blind >= 3 * BELLY_APPROACH_CM):
            break
        elif y is None:  # not over the board yet: a longer step in
            step = BELLY_APPROACH_CM
            blind += step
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
    if stay:
        _belly_in.update(**{"in": True, "y": y})
    else:
        await drive(robot, "forward", -max(0.0, _rest_y() - y), cal)  # back to rest
    board = "".join(b[1] if b is not None else "?" for b in best)
    return board, "", [i for i, b in enumerate(best) if b is None]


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
    board = _fill_unseen(board, unseen, their_move)
    hidden = [i for i in unseen if board[i] == "?"]
    if hidden:
        return board, (f"(Pupper's own feet hid {', '.join(ttt.cell_name(i) for i in hidden)} from its belly"
                       " camera: ask the person which cell they just played, then call pupper_move again with"
                       " their_move.)")
    return board, ""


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
        return fell or Result(True, "backed off the board")

    await robot.queue("back off the board", job, 10.0, then=LOCOMOTION)


MAX_BLIND = 2  # moves made by estimate in a row (the belly camera lost the board: its feet in the way, a shadow)
MAX_SIDE_MOVES = 6  # sideways moves in a trip. Sideways first (2026-11-29): its sideways steps also drift up to
# 6 cm back or forward, so it gets in line with the target's column first, while it still has forward walking
# to do, and ends on forward and back moves only, as for the middle column (cells 2 and 5, which land well)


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
        if abs(l) > tol_l and side_moves < MAX_SIDE_MOVES:
            side = min((m for m in table if m.axis == "left"), key=lambda m: abs(l - m.left_cm), default=None)
            if side is not None and abs(l - side.left_cm) > abs(l) - 0.5:  # (none gets it nearer)
                side = None
        if abs(th) > cfg.big_turn_deg:  # (every move turns it right a little: now and then, square up)
            if far:
                steps_in += 1
            else:
                moves += 1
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
            best = min(pool or table, key=lambda m: math.hypot(f - m.forward_cm, l - m.left_cm))
            gets = math.hypot(f - best.forward_cm, l - best.left_cm)
            if moves >= cfg.max_fine_moves or gets > math.hypot(f, l) - 0.5:  # out of moves, or none gets it closer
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


async def start_stamping(robot: Robot, cell: int, hold: bool = False, rest: bool = False) -> Result:
    """Queue the stamping job (the reply says it was accepted, as for any move)."""
    cfg, cal = sp.StampConfig.load(), sp.WalkCalibration.load()  # read fresh: edits apply without a restart
    note = await prepare_to_move(robot)  # stops follow mode

    async def job() -> Result:
        try:
            res = await stamp_cell(robot, cell, cfg, cal, hold, rest)  # (sets stamping["crouched"] once it presses)
            stamping["result"] = res
            return res
        finally:
            stamping["running"] = False
            _belly_in["in"] = False  # (backed off, or it fell)

    # Busy from the moment it's queued: a pupper_move before the job starts must wait for it too.
    stamping.update(running=True, cell=cell, result=None, since=time.monotonic(), crouched=False,
                    holding=False, trip=None)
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


async def stamp_test_start(robot: Robot, cell: int, hold: bool = False) -> Result:
    """Queue a stamping trip to cell (0-8) outside a game; hold: wait over the cell before crouching."""
    if stamping["running"] or going["running"]:
        return Result(False, "Pupper is still busy with the last stamp or walk")
    not_ready = stamping_ready(robot)
    if not_ready:
        return Result(False, not_ready)
    return await start_stamping(robot, cell, hold)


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
    board, why = await read_board(robot)
    if board is None:
        return Result(False, why)
    return Result(True, describe(board) + " " + referee(board) + (f" {why}" if why else ""))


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


async def new_game(robot: Robot, first: str = "person", difficulty: str = "normal",
                   pupper_is: str = "X") -> Result:
    """A game on the board as it is: empty, or one already going (then pupper_is says
    which mark is Pupper's, and the counts say whose turn it is)."""
    global game
    pupper_is = (pupper_is or "X").upper()
    if pupper_is not in ("X", "O"):
        return Result(False, "pupper_is must be X or O")
    why = await stand_for_game(robot)  # Pupper reads and plays standing
    if why:
        return Result(False, why)
    board, why = await read_board(robot)
    if board is None:
        return Result(False, why)
    if "?" in board:
        return Result(False, describe(board) + (f" {why}" if why else ""))
    me, them = pupper_is, ttt.other(pupper_is)
    stamps = me == "X"
    how = "stamps its moves" if stamps else "can only stamp X, so the person draws Pupper's O for it"
    if board == ".........":
        game = ttt.Game(pupper=me, first=first, difficulty=difficulty)
        who = "Pupper goes first: call pupper_move now." if first == "pupper" else \
            f"The person goes first: ask them to draw an {them} and say when they're done."
        return Result(True, f"New game ({difficulty}): Pupper is {me} and {how}; the person is {them}. {who}")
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


async def pupper_move(robot: Robot, their_move: int | None = None) -> Result:
    """Pupper's turn. Steering by the belly camera, it walks onto the board to read it and stays
    there to stamp; if it won't stamp after all (game over, a problem), it backs off again."""
    res = await _pupper_move(robot, their_move)
    if _belly_in["in"] and not stamping["running"]:
        await back_to_rest(robot)
    return res


async def _pupper_move(robot: Robot, their_move: int | None) -> Result:
    if game is None:
        return Result(False, "No game is going: call new_game first (it carries on a game already on"
                      " the board: ask the person which mark is Pupper's).")
    if stamping["running"] and time.monotonic() - stamping.get("since", 0) < STAMP_MAX_S:
        return Result(False, f"Pupper is still stamping its X in {ttt.cell_name(stamping['cell'])}: wait"
                      " until it has backed off the board.")
    board, why = await read_board(robot, stay=True, their_move=their_move)
    if board is None:
        return Result(False, why)
    if "?" in board:
        return Result(False, describe(board) + (f" {why}" if why else ""))
    note = ""
    if game.pending is not None and board[game.pending] == ".":  # Pupper's last X isn't there
        stray = [i for i in range(9) if game.last[i] == "." and board[i] == game.pupper]
        if len(stray) == 1 and stamping["cell"] == game.pending:  # the stamp slipped into another empty cell
            note = (f"Pupper's stamp landed in {ttt.cell_name(stray[0])} instead of"
                    f" {ttt.cell_name(game.pending)}: that counts as Pupper's move. ")
            game.pending = stray[0]
        else:
            ours = stamping["cell"] == game.pending
            if ours and not stamping.get("crouched", True):  # the trip was given up before it pressed
                why_not = stamping["result"].message if stamping["result"] is not None else "it stopped"
                return Result(False, f"Pupper couldn't get to {ttt.cell_name(game.pending)} to stamp it ({why_not})."
                              f" Ask the person to draw Pupper's {game.pupper} there, then to make their move.")
            return Result(False, ("Pupper's stamp didn't leave an X in " if ours else
                                  f"Pupper's {game.pupper} isn't in ")
                          + f"{ttt.cell_name(game.pending)}: ask the person to draw Pupper's {game.pupper} there,"
                          " then to make their move.")
    problems = game.problems(board)
    if problems:
        return Result(False, note + "Can't move yet, something doesn't add up: " + "; ".join(problems)
                      + ". Ask the person to fix the board.")
    game.accept(board)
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
    move = f"{played}Pupper plays {ttt.cell_name(cell)}: {ttt.reason(board, cell, game.pupper)}.{wins}"
    not_ready = stamping_ready(robot) if game.pupper == "X" else "its stamp only makes X"
    if not not_ready:
        queued = await start_stamping(robot, cell, rest=True)
        if queued.ok:
            return Result(True, f"{move} Pupper is walking over to stamp its X now (about half a minute):"
                          " ask the person to keep their hands off the board until Pupper has backed off,"
                          " then to make their move and say when they're done.")
        not_ready = queued.message
    return Result(True, f"{move} Pupper can't stamp right now ({not_ready}): ask the person to draw Pupper's"
                  f" {game.pupper} there, then to make their move.")


# ============================================================ what Gemini reads
@tool(
    "new_game",
    "Start a tic-tac-toe game on the printed board, or carry on one already drawn"
    " on it. Pupper stands up first. On an empty board: Pupper is X and stamps its"
    " moves; ask who goes first, unless they said. On a board with marks already:"
    " ask which mark is Pupper's (pupper_is) unless they said, and, only if there"
    " are as many X as O, whose turn it is (first).",
    first=Param("string", "Who moves first; carrying on with as many X as O: whose turn it is.",
                enum=["person", "pupper"], required=False),
    pupper_is=Param("string", "Pupper's mark: X (it stamps) unless the person says Pupper is O"
                    " in a game already on the board.", enum=["X", "O"], required=False),
    difficulty=Param("string", "How well Pupper plays: easy (often silly moves), normal (sometimes"
                     " slips), unbeatable. Normal unless the person asks.", enum=ttt.DIFFICULTIES, required=False),
)
async def new_game_tool(robot: Robot, first: str = "person", difficulty: str = "normal",
                        pupper_is: str = "X") -> Result:
    return await new_game(robot, first, difficulty, pupper_is)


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
    "Call it as soon as the person says they played (or right after new_game if"
    " Pupper goes first): it reads the board itself (no look_at_board first),"
    " checks the game, says what they played, picks Pupper's move and walks over"
    " to stamp Pupper's X there, or says the game is over. If Pupper can't stamp,"
    " it says so: then ask the person to draw Pupper's X. Pupper walks onto the"
    " board to read it first, so this takes a little while. If it says some cells"
    " were hidden from it, ask which cell the person played and call it again"
    " with their_move." + " Moves Pupper; stop cancels it.",
    their_move=Param("number", "The cell (1-9, from Pupper's side) the person says they just"
                     " played: only when pupper_move asked for it.", required=False),
)
async def pupper_move_tool(robot: Robot, their_move: float | None = None) -> Result:
    cell = int(their_move) - 1 if their_move is not None and 1 <= int(their_move) <= 9 else None
    return await pupper_move(robot, cell)
