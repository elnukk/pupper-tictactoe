"""Part 2: Walk. TODO 2 (check_move), TODO 3 (the turn and move tools), then TODO 4 (arc).

Read it top to bottom: check_move (yours) decides whether a move is allowed;
walk (finished: read it) does a move on the robot; turn, move and arc (yours)
are what Gemini calls, and they call walk.

    "walk forward" -> move (TODO 3) -> walk -> check_move (TODO 2) -> the job, later
"""

from __future__ import annotations

import math

from basics import PREPARES_MOVE
from part3_follow import prepare_to_move
from robot_api import FELL_MESSAGE, LIMITS, LLM_CMD_RATE, LOCOMOTION, LOCOMOTION_CONTROLLER, SPEEDS, MoveLimits, Result, Robot, not_written, with_note  # noqa: F401
from tool_registry import Param, tool

# The locomotion policy (robot/walk_policy.json, the joystick square button's test
# policy) can't run: it walks at most LIMITS.vx_max (0.3 m/s). The default walking
# and turning speeds come from robot.speeds(): SPEEDS.walk (0.25 m/s) and SPEEDS.turn
# (45 deg/s) in locomotion mode, and a walking trick's own (the spider's are slower).


# ============================================================ what the robot does
def check_move(vx: float, vy: float, wz_deg: float, duration: float, limits: MoveLimits = LIMITS) -> str | None:
    """None if the robot may make this move, else the reason it may not.

    vx forward m/s, vy left m/s, wz_deg counter-clockwise deg/s, duration in s.

    TODO 2 (Part 2) ------------------------------------------------------------
    Gemini reads:        the string you return, word for word, as the tool's
                         reply. "too fast" leaves Gemini guessing; "too fast:
                         |vx|<=0.3 m/s" lets it retry at a speed that works.
    Must always be true: refuse anything too fast, too slow to move at all, a
                         duration that isn't more than 0 and at most
                         duration_max, and a move that would travel farther
                         than distance_max. Look at every field of MoveLimits
                         (robot/robot_api.py).
    Why here:            the tool descriptions ask Gemini to stay within the
                         limits; this makes sure of it.
    Tests check:         - good moves (even exactly at a limit) -> None
                         - each bad move -> a non-empty reason
                         - the reason contains the limit's number, as Python
                           prints it: vx_max "0.3", vy_max "0.3", wz_max
                           "57.0", duration_max "20.0", distance_max "7.0".
                           Passes: f"... at most {limits.duration_max} s"
                           Fails:  "too long", or "{limits.duration_max:.0f}" ("20")
    Test:                python3 lab/test.py todo2
    """
    # ========== TODO 2: YOUR CODE HERE ==========
    # Check the rules one at a time, and return the first reason you find.
    # Each reason says what was wrong AND the limit, e.g. f"too fast: limits are |vx|<={limits.vx_max} m/s, ..."
    # 1. Too fast: abs(vx) > limits.vx_max, or abs(vy) > limits.vy_max, or abs(wz_deg) > limits.wz_max.
    # 2. Too slow to move at all: vx, vy AND wz_deg are ALL below their minimums (vx_min, vy_min, wz_min).
    #    (Only all three: a turn in place has vx = vy = 0, and that is fine.)
    # 3. The duration must be more than 0 and at most limits.duration_max.
    # 4. Too far: speed * duration > limits.distance_max, where speed = (vx**2 + vy**2) ** 0.5.
    # 5. Nothing wrong: return None.
    # 1. Too fast
    if abs(vx) > limits.vx_max or abs(vy) > limits.vy_max or abs(wz_deg) > limits.wz_max:
        return f"too fast: limits are |vx|<={limits.vx_max} m/s, |vy|<={limits.vy_max} m/s, |wz|<={limits.wz_max} deg/s"
    
    # 2. Too slow to move at all (must be ALL below minimums)
    if abs(vx) < limits.vx_min and abs(vy) < limits.vy_min and abs(wz_deg) < limits.wz_min:
        return "too slow to move at all"
        
    # 3. Duration limits
    if duration <= 0 or duration > limits.duration_max:
        return f"duration error: must be > 0 and at most {limits.duration_max} s"
        
    # 4. Distance limits
    speed = (vx**2 + vy**2) ** 0.5
    if speed * duration > limits.distance_max:
        return f"too far: one move goes at most {limits.distance_max} m"
        
    return None
    # ====================================


async def walk(robot: Robot, vx: float, vy: float, wz_deg: float, duration: float) -> Result:
    """Walk at (vx, vy, wz_deg) for duration seconds, then stand still (finished: read it).

    vx forward m/s, vy left m/s, wz_deg counter-clockwise deg/s. Your turn and
    move tools (TODO 3) call this. It is stand_up's shape (basics.py), with a
    loop in the job. Two things to notice:

    - Why send the speed again and again? The locomotion policy doesn't take
      "walk for 2 seconds"; it takes a speed, over and over. In between sits
      cmd_vel_mux (the node that lets the joystick win over Gemini), and it
      forgets a speed it hasn't heard for 0.5 s, so a crashed program can't
      leave Pupper walking forever. So the job sends it LLM_CMD_RATE (20) times
      a second for the whole walk, then a zero to stand still.
    - Why check robot.fallen three times? The robot may already have fallen when
      Gemini asks (1), may fall while this job waits in line (2), or while it
      walks (3). Each time, Gemini should hear FELL_MESSAGE, not "moved".
    - Who walks, and how fast? Usually the locomotion policy. But in a trick
      that walks in its own stance (the spider, Part 6), its own walking policy
      does, with its own limits (robot.speeds(): from its trick.yaml), so a move
      that is too fast for it is refused with its numbers. Both depend on the
      state Pupper will be in when the job runs: robot.state_after_queue, the
      same now-question as Part 5.
    """
    # NOW, before anything is queued:
    speeds = robot.speeds()  # the limits where Pupper will be (a walking trick has its own)
    refused = check_move(vx, vy, wz_deg, duration, speeds.limits)  # your TODO 2: is this move allowed?
    if refused:
        return Result(False, refused + speeds.where)  # Gemini hears why; nothing is queued
    note = await prepare_to_move(robot)  # get ready: does nothing until your TODO 5 (Part 3)
    state = robot.state_after_queue  # where Pupper will be when this job runs
    walker = robot.walking_controller(state)  # the locomotion policy, or a walking trick's own
    then = state if walker != LOCOMOTION_CONTROLLER else LOCOMOTION  # a walking trick stays in its stance
    if robot.fallen:  # (1)
        return Result(False, FELL_MESSAGE)

    async def job() -> Result:  # LATER, when the queue gets to it
        if robot.fallen:  # (2)
            return Result(False, FELL_MESSAGE)
        res = await robot.switch_to(walker)  # the policy that walks takes the legs (if it hasn't already)
        if not res.ok:
            return res
        end = robot.now() + duration
        while robot.now() < end - 1e-6:  # keep the mux input alive (1e-6: no extra step from rounding)
            if robot.fallen:  # (3)
                robot.send_speed(0, 0, 0)
                return Result(False, FELL_MESSAGE)
            robot.send_speed(vx, vy, wz_deg)
            await robot.sleep(1.0 / LLM_CMD_RATE)  # never time.sleep: it would freeze the server
        robot.send_speed(0, 0, 0)  # stand still
        return Result(True, f"moved {what} for {duration:.2f} s")  # the outcome (debug log)

    # What Gemini hears NOW: the job was accepted.
    what = f"vx={vx:g} vy={vy:g} wz={wz_deg:.3g}"  # 45.836623610465864 -> 45.8: Gemini reads this
    return with_note(note, await robot.queue(f"move {what} {duration:.3g}s", job, duration, then=then))


# ============================================================ what Gemini reads
# TODO 3: write turn first, then move: what Gemini reads (the description and every
# parameter's description) and their bodies.
#   - turn is the warm-up: one number to work out (which way), one call. It shows
#     you the whole path: Gemini's words -> numbers -> walk -> the robot.
#   - move is the real challenge: three parameters and their defaults.
#   - Put the robot's real limits in the words: LIMITS.vx_max and the others
#     (robot/robot_api.py), and the defaults. Add PREPARES_MOVE.
#   Tests check:
#   - each tool's description is 20+ characters, and every parameter is described
#   - turn left sends +wz, right -wz, about the angle asked for, with vx = vy = 0
#   - move's words contain the number LIMITS.vx_max ("0.3") and the word "follow"
#     (from PREPARES_MOVE). Passes: f"... up to {LIMITS.vx_max} m/s" + PREPARES_MOVE
#   - move's words say Pupper can't run (says "run"), so Gemini tells a person
#     who asks for a run that it can only walk
#   - the move examples below send exactly those speeds
#   - a move check_move refuses comes back as a failure with check_move's reason
#   Test: python3 lab/test.py todo3  (turn is checked first, on its own)
# ========== TODO 3: YOUR CODE HERE ==========
@tool(
    "turn",
    f"Turn the robot in place by a specified angle at a fixed speed. A turn can last at most {LIMITS.duration_max} s. " + PREPARES_MOVE,
    direction=Param("string", "Direction to turn: 'left' or 'right'", enum=["left", "right"]),
    angle=Param("number", "Angle to turn in degrees (e.g., use 180 to 'turn around'). Default is 90.0. ", required=False),
)
async def turn_tool(robot: Robot, direction: str, angle: float = 90.0) -> Result:
    # 1. Get the turning speed (+ for left, - for right)
    turn_speed = robot.speeds().turn
    wz_deg = turn_speed if direction == "left" else -turn_speed
    
    # 2. Work out how long the turn takes
    seconds = abs(angle) / turn_speed
    
    # 3. Pass the values to walk (no forward or sideways speed)
    return await walk(robot, 0.0, 0.0, wz_deg, seconds)


@tool(
    "move",
    "Walk Pupper in a straight line: forward, backward, or sideways "
    "(left/right). Use it for 'walk forward', 'back up', 'step left'. "
    f"Walking defaults to {SPEEDS.walk} m/s for 1.5 s (about {SPEEDS.walk * 1.5:.2f} m). "
    f"Pupper can't run: its walking policy tops out at {LIMITS.vx_max} m/s, so a run "
    "is a walk at that speed at most. Limits: forward/backward speed up to "
    f"{LIMITS.vx_max} m/s, sideways up to {LIMITS.vy_max} m/s, duration up to "
    f"{LIMITS.duration_max} s, and one move goes at most {LIMITS.distance_max} m "
    "(speed x duration). To cover a distance, pick duration = distance / speed: "
    f"'walk 2 m' at {SPEEDS.walk} m/s means duration {2 / SPEEDS.walk:g}. To turn, use turn or arc instead."
    + PREPARES_MOVE,
    direction=Param("string", "Direction of travel: 'forward', 'backward', 'left' or 'right'.", enum=["forward", "backward", "left", "right"]),
    speed=Param("number", "Speed in m/s, always positive (direction is set by 'direction'). "
        f"Forward/backward at most {LIMITS.vx_max}, sideways at most {LIMITS.vy_max}. "
        f"Default {SPEEDS.walk}. Example: 'slowly' = 0.2.", required=False),
    duration=Param("number", f"How long to move, in seconds, more than 0 and at most {LIMITS.duration_max}. "
        f"Default 1.5. Example: 'walk 2 m' at the default speed = {2 / SPEEDS.walk:g}.", required=False),
)
async def move_tool(
    robot: Robot,
    direction: str,
    speed: float | None = None,
    duration: float = 1.5,
) -> Result:
    # Gemini may leave out speed and duration (then they have the defaults above:
    # speed is None when Gemini gave none). Work out ONE speed, then split it into vx and vy.
    # 1. The speed: speed, or robot.speeds().walk if Gemini gave none (0.25 m/s
    #    walking; a walking trick has its own).
    # 2. Split it by direction (the robot's convention: +x forward, +y LEFT):
    #        forward: vx = +speed, vy = 0      backward: vx = -speed, vy = 0
    #        left:    vx = 0, vy = +speed      right:    vx = 0, vy = -speed
    # Examples: move("forward") -> vx 0.25 | move("backward", speed=0.3) -> vx -0.3 |
    #   move("left", speed=0.3) -> vy 0.3
    if speed is None:
        speed = robot.speeds().walk

    if direction == "forward":
        vx, vy = speed, 0.0
    elif direction == "backward":
        vx, vy = -speed, 0.0
    elif direction == "left":
        vx, vy = 0.0, speed
    else:  # right
        vx, vy = 0.0, -speed

    return await walk(robot, vx, vy, 0.0, duration)
# ====================================


# TODO 4: the arc tool: walk forward and turn at the same time, along part of a
# circle. turn sends only a turning speed and move only a straight one, so
# "go in a circle" was move, stop, turn, move. walk takes vx and wz_deg together,
# and the locomotion policy can do both at once: arc is how Gemini asks for it.
#   Now:                 work out vx and wz_deg from the radius and the speed, then
#                        walk (walk checks the move with check_move and queues it).
#   Gemini reads:        the words, to pick a radius the robot can do; then the
#                        reply: walk's, or why there is no arc (a negative radius,
#                        a speed of 0 or less, or too tight a circle for that
#                        speed), or check_move's reason (too long, too far).
#   Must always be true: an arc the robot can't do never moves it and never crashes.
#   Radius 0 is a sharp corner, not an error: Gemini plans a whole shape and sends
#   every call at once, and it often asks for corners as arc(radius=0). Refuse
#   them, and the sides still run: a rectangle becomes a straight line. So radius
#   0 turns in place (like turn), and the reply says so.
#   The math: around a circle of radius r (m) at speed v (m/s),
#     wz_deg = math.degrees(v / r)   (+ to the left, - to the right)
#     seconds = abs(angle) / abs(wz_deg)
#     e.g. 90 deg at 0.25 m/s around r = 0.5 m: wz = 28.6 deg/s for 3.14 s (0.79 m)
#   Put the real limits in the words: the robot turns at most LIMITS.wz_max deg/s,
#   so at speed v the radius must be at least v / math.radians(LIMITS.wz_max); one
#   arc goes at most LIMITS.distance_max m. Add PREPARES_MOVE.
#   Tests check:
#   - arc's description is 20+ characters, and every parameter is described
#   - its words contain LIMITS.distance_max ("7.0") and "follow" (from PREPARES_MOVE).
#     Passes: f"... One arc goes at most {LIMITS.distance_max} m." + PREPARES_MOVE
#     Fails:  "Walk in a curve." (Gemini then asks for circles the robot refuses)
#   - arc("left", angle=90, radius=0.5) sends vx = +0.25, vy = 0 and wz = +28.6 deg/s,
#     and turns about 90 deg; arc("right", ...) sends a negative wz, still forward
#   - arc("left", speed=0.3, radius=1.0) sends vx = 0.3 and wz = +17.2 deg/s
#   - arc("left", angle=90, radius=0) turns in place, left, about 90 deg, and the
#     reply says "place".
#     Passes: "Radius 0: turned in place (a sharp corner). move vx=0 ... queued"
#     Fails:  a crash (division by zero), or a refusal
#   - arc("left", radius=-1) is a failure that says "radius", and sends nothing
#   - arc("left", radius=0.1) is too tight (143 deg/s): a failure that says "radius"
#     and gives the smallest radius that works at that speed (0.2-0.3 m at 0.25 m/s).
#     Passes: "too tight: at 0.25 m/s the radius must be at least 0.26 m"
#     Fails:  check_move's "too fast: ... |wz|<=57.0 deg/s" (Gemini can't tell the
#             radius is the problem, and sends the same arc again), or a success
#             that quietly turned slower
#   Test: python3 lab/test.py todo4
# ========== TODO 4: YOUR CODE HERE ==========
@tool(
    "arc",
    "Walk forward while turning along part of a circle ('go in a circle', 'curve left'). "
    f"At speed v m/s the radius must be at least v / {math.radians(LIMITS.wz_max):.2f} m "
    f"(about {SPEEDS.walk / math.radians(LIMITS.wz_max):.2f} m at the default {SPEEDS.walk} m/s, "
    f"{LIMITS.vx_max / math.radians(LIMITS.wz_max):.2f} m at the top {LIMITS.vx_max} m/s). "
    f"One arc goes at most {LIMITS.distance_max} m. "
    "Radius 0 turns in place (a sharp corner). "
    "Do not use for shapes with straight sides and sharp corners (a square, a star); "
    "use move and turn instead. " + PREPARES_MOVE,
    direction=Param("string", "Which way the path curves: 'left' or 'right'.", enum=["left", "right"]),
    angle=Param("number", "Degrees of the circle to cover, more than 0. Required. "
                "Full circle = 360, half = 180, quarter = 90."),
    radius=Param("number", "Circle radius in metres, 0 or more. Default 0.5. "
                 "0 is a sharp corner (turns in place).", required=False),
    speed=Param("number", f"Forward speed in m/s, more than 0 and at most {LIMITS.vx_max}. "
                f"Default {SPEEDS.walk}.", required=False),
)
async def arc_tool(
    robot: Robot,
    direction: str,
    angle: float,
    radius: float = 0.5,
    speed: float | None = None,
) -> Result:
    actual_speed = speed if speed is not None else robot.speeds().walk
    
    # 1. Reject invalid inputs
    if radius < 0 or actual_speed <= 0:
        return Result(False, "radius must be 0 m or more, and speed must be > 0")
        
    # 2. Radius 0 is a sharp corner, not an error
    if radius == 0:
        turn_speed = robot.speeds().turn
        wz_deg = turn_speed if direction == "left" else -turn_speed
        seconds = abs(angle) / turn_speed
        return with_note("Radius 0: turned in place (a sharp corner). ", await walk(robot, 0.0, 0.0, wz_deg, seconds))
        
    # 3. Check if the turn is too tight for the given speed
    wz_max = robot.speeds().limits.wz_max
    if math.degrees(actual_speed / radius) > wz_max:
        min_r = actual_speed / math.radians(wz_max)
        min_r_rounded = math.ceil(min_r * 100) / 100
        return Result(False, f"too tight: at {actual_speed} m/s the radius must be at least {min_r_rounded} m")
        
    # 4. Calculate normal arc parameters
    wz_deg = math.degrees(actual_speed / radius)
    if direction == "right":
        wz_deg = -wz_deg
        
    seconds = abs(angle) / abs(wz_deg)
    
    # 5. Pass parameters to walk
    return await walk(robot, actual_speed, 0.0, wz_deg, seconds)