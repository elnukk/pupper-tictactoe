"""Gemini Pupper robot server: HTTP + WebSocket API on port 8000, and the web app.

Run on the Pupper after the robot stack is up (see start.sh):
    python3 robot/server.py

The web app gets Gemini's instructions and tools from GET /tools (lab/prompt.md
and the @tool functions in lab/) and sends every tool call to POST /tools/<name>. Every call
returns {"success": bool, "message": str}, which goes straight back to Gemini,
so Gemini hears about refused speeds, unknown tricks and failed controller
switches. The other endpoints are for the debug panel and for testing by hand.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import socket
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import psutil
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import tool_registry as gemini_tools
from fisheye_converter import equirect_height, fisheye_to_equirectangular, load_camera_model
from robot_api import LIMITS, Robot

behaviors = gemini_tools.load_lab()  # lab/: every tool, and the behaviors they call

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("server")

REPO = Path(__file__).resolve().parent.parent
WEB_DIST = REPO / "web" / "dist"
PROMPT_FILE = REPO / "lab" / "prompt.md"
BATTERY_SCRIPT = Path("/home/pi/pupperv3-monorepo/robot/utils/check_batt_voltage.py")

tools: Robot | None = None


class Detections:
    """Forwards person detections (ZMQ on localhost:5556) to browser WebSockets.

    The follower publishes them while it follows (it keeps the Hailo off
    otherwise); the monorepo detector, when used instead, publishes them always.
    """

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()

    async def run(self) -> None:
        try:
            import zmq
            import zmq.asyncio
        except ImportError:
            log.warning("pyzmq missing; eye tracking from robot detections disabled")
            return
        sock = zmq.asyncio.Context().socket(zmq.SUB)
        sock.connect("tcp://127.0.0.1:5556")
        sock.subscribe(b"")
        while True:
            payload = (await sock.recv_multipart())[-1].decode("utf-8", errors="ignore")
            if payload.startswith("{"):
                for ws in list(self.clients):
                    try:
                        await ws.send_text(payload)
                    except Exception:
                        self.clients.discard(ws)


detections = Detections()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tools
    tools = Robot()
    task = asyncio.create_task(detections.run())
    yield
    task.cancel()


app = FastAPI(title="Gemini Pupper robot server", lifespan=lifespan)
# The web app is served from this same origin; also allow a dev server on the laptop.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)


def T() -> Robot:
    if tools is None:
        raise HTTPException(503, "tool server not ready")
    return tools


# ------------------------------------------------------------------ models
class MoveVelocity(BaseModel):
    forward_backward_velocity: float = Field(..., description="m/s, positive = forward")
    right_left_velocity: float = Field(..., description="m/s, positive = right")
    turning_velocity: float = Field(..., description="deg/s, positive = turn right")
    duration: float = Field(..., description="seconds")


class MoveDirection(BaseModel):
    heading: float = Field(..., description="degrees, 0 = forward, 90 = right")
    speed: float
    duration: float


class Trick(BaseModel):
    animation_name: str


class TrickAction(BaseModel):
    action: str


class Wait(BaseModel):
    duration: float


class Volume(BaseModel):
    volume: int = Field(..., ge=0, le=150)


# ------------------------------------------------------------------ Gemini's tools
def system_prompt() -> str:
    """lab/prompt.md without its <!-- comments -->."""
    text = PROMPT_FILE.read_text() if PROMPT_FILE.exists() else ""
    return re.sub(r"<!--.*?-->", "", text, flags=re.S).strip()


@app.get("/tools")
def tool_list():
    """What Gemini is told: the system prompt and the tool declarations."""
    prompt = system_prompt()
    game_now = getattr(behaviors, "game_now", None)  # a game going (the app reconnected mid-game): say where it is
    if game_now is not None and not game_now().startswith("No game"):
        prompt += f"\n\n# The game right now\nA tic-tac-toe game is going: carry on with it. {game_now()}"
    return {"prompt": prompt, "tools": gemini_tools.declarations(T())}


@app.post("/tools/{name}")
async def tool_call(name: str, args: dict = Body(default={})):
    res = await gemini_tools.call(T(), name, args)
    log.info("tool %s(%s) -> %s: %s", name, args, "ok" if res.ok else "FAILED", res.message)
    return res.as_dict()


# ------------------------------------------------------------------ commands
@app.post("/walking/activate")
async def walking_activate():
    return (await behaviors.stand_up(T())).as_dict()


@app.post("/walking/deactivate")
async def walking_deactivate():
    return (await behaviors.lie_down(T())).as_dict()


@app.post("/move/velocity")
async def move_velocity(req: MoveVelocity):
    # The browser uses right/clockwise-positive; ROS uses left/counter-clockwise-positive.
    res = await behaviors.walk(T(), req.forward_backward_velocity, -req.right_left_velocity, -req.turning_velocity, req.duration)
    return res.as_dict()


@app.post("/move/direction")
async def move_direction(req: MoveDirection):
    turn = await behaviors.walk(T(), 0.0, 0.0, -90.0 if req.heading > 0 else 90.0, abs(req.heading) / 90.0) if req.heading else None
    if turn and not turn.ok:
        return turn.as_dict()
    return (await behaviors.walk(T(), req.speed, 0.0, 0.0, req.duration)).as_dict()


@app.post("/animation")
async def animation(req: Trick):
    return (await behaviors.play_trick(T(), req.animation_name)).as_dict()


@app.post("/interactive_action")
async def interactive_action(req: TrickAction):
    return (await behaviors.interactive_action(T(), req.action)).as_dict()


@app.get("/interactive_actions")
def interactive_actions():
    """Actions of interactive tricks (e.g. shake a paw while sitting): id -> trick and description."""
    return {aid: {"trick": t.name, "description": t.actions[clip]} for aid, (t, clip) in T().action_ids().items()}


@app.get("/animations")
def animations():
    return available_tricks()


def available_tricks() -> dict:
    """The tricks in <repo>/tricks, every one played by a policy."""
    return {
        name: {"description": t.description, "duration_s": round(t.total_time, 1), "kind": t.kind}
        for name, t in T().tricks.items()
    }


@app.post("/queue/wait")
async def queue_wait(req: Wait):
    return (await T().wait(req.duration)).as_dict()


@app.post("/queue/reset")
async def queue_reset():
    return (await T().clear_queue()).as_dict()


@app.post("/queue/stop")
@app.post("/stop/immediate")
async def stop_immediate():
    return (await T().immediate_stop(relax_playing_trick=True)).as_dict()


@app.get("/queue/status")
def queue_status():
    return T().status()


@app.post("/following/activate")
async def following_on():
    return (await T().set_following(True)).as_dict()


@app.post("/following/deactivate")
async def following_off():
    return (await T().set_following(False)).as_dict()


@app.get("/system/mode")
async def system_mode():
    return (await T().mode()).as_dict()


@app.get("/limits")
def limits():
    return LIMITS.__dict__


# ------------------------------------------------------------------ stamping tests (board/stamp_test.py)
class StampCell(BaseModel):
    cell: int = Field(..., ge=1, le=9, description="1-9, from Pupper's side")
    hold: bool = Field(False, description="stand still over the cell before crouching until /board/continue")
    back_cm: float | None = Field(None, description="afterwards back off only this far (off the X), not all the way")


class BoardPose(BaseModel):
    x: float
    y: float
    heading_deg: float


@app.get("/board/pose")
async def board_pose():
    """Where Pupper is on the board (an averaged look with its own camera)."""
    return await behaviors.stamp_test_pose(T())


@app.post("/board/stamp")
async def board_stamp(req: StampCell):
    return (await behaviors.stamp_test_start(T(), req.cell - 1, req.hold, req.back_cm)).as_dict()


class Nudge(BaseModel):
    forward: float = 0.0  # m/s
    left: float = 0.0  # m/s
    turn: float = 0.0  # deg/s, left positive
    seconds: float = 0.3


@app.post("/board/nudge")
async def board_nudge(req: Nudge):
    """A timed move at any (gentle) speed, for measuring Pupper's smallest moves (board/belly.py --steps)."""
    return (await behaviors.stamp_test_nudge(T(), req.forward, req.left, req.turn, req.seconds)).as_dict()


@app.post("/board/continue")
async def board_continue():  # (async: it wakes the stamping job on the event loop)
    return behaviors.stamp_test_continue().as_dict()


@app.post("/board/go_home")
async def board_go_home(req: BoardPose):
    return (await behaviors.stamp_test_go_home(T(), req.x, req.y, req.heading_deg)).as_dict()


@app.get("/board/test_status")
def board_test_status():
    return behaviors.stamp_test_status(T())


# ------------------------------------------------------------------ sensing
# What Gemini sees: the fisheye frame undistorted to an equirectangular view, as
# Lab 5 hands the person detector (same lens model, FOV and 700-pixel width), so
# people look like people instead of bending around the edge of the lens.
CAMERA_PARAMS = Path(__file__).resolve().parent / "camera_params.yaml"
EQUIRECT_WIDTH = 700
EQUIRECT_FOV_DEG = 220.0
camera_model = None


def undistort_jpeg(data: bytes) -> bytes | None:
    global camera_model
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    h, w = frame.shape[:2]
    if camera_model is None or (camera_model.width, camera_model.height) != (w, h):
        camera_model = load_camera_model(CAMERA_PARAMS, w, h)
    equirect = fisheye_to_equirectangular(frame, camera_model, EQUIRECT_WIDTH,
                                          equirect_height(EQUIRECT_WIDTH, EQUIRECT_FOV_DEG),
                                          h_fov_deg=EQUIRECT_FOV_DEG)
    ok, jpeg = cv2.imencode(".jpg", equirect, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpeg.tobytes() if ok else None


@app.get("/camera/image")
def camera_image():
    try:
        msg = T().latest_image.get_nowait()
    except Exception:
        return Response(status_code=503, content="no camera frame yet")
    T().latest_image.put_nowait(msg)  # keep it for the next poll
    jpeg = undistort_jpeg(bytes(msg.data))
    if jpeg is None:
        return Response(status_code=503, content="could not decode the camera frame")
    return Response(content=jpeg, media_type="image/jpeg")


BOARD_DIR = Path(__file__).resolve().parent.parent / "board"


@app.get("/camera/board")
def camera_board():
    """The USB board camera, live (web app Camera Source "Board Camera (USB)")."""
    import sys
    if str(BOARD_DIR) not in sys.path:
        sys.path.append(str(BOARD_DIR))
    import usb_camera
    if not usb_camera.available():
        return Response(status_code=503, content="the USB board camera isn't plugged in")
    jpeg = usb_camera.latest_jpeg()
    if jpeg is None:
        return Response(status_code=503, content="no board camera frame yet (starting, or busy in another program)")
    return Response(content=jpeg, media_type="image/jpeg")


@app.get("/camera/board/full")
def camera_board_full():
    """One fresh full-size frame from the USB board camera (board/measure_extension.py: the
    server has the camera while it runs)."""
    import sys
    if str(BOARD_DIR) not in sys.path:
        sys.path.append(str(BOARD_DIR))
    import usb_camera
    if not usb_camera.available():
        return Response(status_code=503, content="the USB board camera isn't plugged in")
    got = usb_camera.frames(1)
    if not got:
        return Response(status_code=503, content="no board camera frame (busy in another program?)")
    ok, jpeg = cv2.imencode(".jpg", got[0], [cv2.IMWRITE_JPEG_QUALITY, 95])
    return Response(content=jpeg.tobytes(), media_type="image/jpeg")


@app.get("/camera/raw")
def camera_raw():
    """The latest frame as the camera sent it (fisheye JPEG), for board/calibrate_walk.py."""
    try:
        msg = T().latest_image.get_nowait()
    except Exception:
        return Response(status_code=503, content="no camera frame yet")
    T().latest_image.put_nowait(msg)  # keep it for the next poll
    return Response(content=bytes(msg.data), media_type="image/jpeg")


@app.websocket("/ws/detections")
async def ws_detections(ws: WebSocket):
    await ws.accept()
    detections.clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        detections.clients.discard(ws)


@app.get("/system/status")
def system_status():
    pct = volts = None
    if BATTERY_SCRIPT.exists():
        try:
            out = subprocess.run(["python3", str(BATTERY_SCRIPT)], capture_output=True, text=True, timeout=2).stdout
            m = re.search(r"(\d+(?:\.\d+)?)V", out)
            volts = float(m.group(1)) if m else None
            out = subprocess.run(["python3", str(BATTERY_SCRIPT), "--percentage_only"], capture_output=True, text=True, timeout=2).stdout
            pct = float(out.strip())
        except Exception:
            pass
    temps = psutil.sensors_temperatures()
    cpu_temp = temps["cpu_thermal"][0].current if "cpu_thermal" in temps else None
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=1).close()
        internet = "online"
    except OSError:
        internet = "offline"
    return {
        "battery": {"percentage": pct, "is_charging": False, "voltage": volts},
        "cpu": {"usage": psutil.cpu_percent(), "temperature": cpu_temp},
        "services": {"robot": "active" if tools else "inactive", "internet": internet},
    }


@app.post("/system/volume")
def system_volume(req: Volume):
    level = max(0.0, min(req.volume / 100.0, 1.5))
    r = subprocess.run(["wpctl", "set-volume", "@DEFAULT_SINK@", str(level)], capture_output=True, text=True)
    return {"success": r.returncode == 0, "message": f"volume set to {req.volume}%" if r.returncode == 0 else r.stderr}


@app.get("/health")
def health():
    return {"status": "running", "tools": tools is not None}


# The belly camera, live, on a page of its own: to watch from a laptop (through the SSH tunnel) while the
# kiosk runs the app on the robot. It shares the camera's stream with the game's reads, so it doesn't get in
# their way; while the page is open the camera stays on (it's off otherwise, between reads).
BELLY_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Belly camera</title>
<style>
  html, body { margin: 0; height: 100%; background: #111; color: #ccc; font: 14px system-ui, sans-serif; }
  body { display: flex; flex-direction: column; }
  #bar { padding: 6px 12px; display: flex; gap: 16px; }
  #wrap { flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; }
  img { max-width: 100%; max-height: 100%; object-fit: contain; }
</style></head>
<body>
<div id="bar"><b>Pupper's belly camera</b><span id="status">starting...</span></div>
<div id="wrap"><img id="view" alt=""></div>
<script>
  const img = document.getElementById('view'), status = document.getElementById('status');
  let shown = 0, t0 = performance.now();
  async function loop() {
    for (;;) {
      try {
        const r = await fetch('/camera/board?t=' + Date.now(), { cache: 'no-store' });
        if (r.ok) {
          const url = URL.createObjectURL(await r.blob());
          const old = img.src;
          img.src = url;
          if (old) URL.revokeObjectURL(old);
          shown++;
          const s = (performance.now() - t0) / 1000;
          if (s > 2) { status.textContent = (shown / s).toFixed(1) + ' frames/s'; shown = 0; t0 = performance.now(); }
        } else {
          status.textContent = await r.text();
        }
      } catch (e) {
        status.textContent = "can't reach the robot server";
      }
      await new Promise(ok => setTimeout(ok, 150));
    }
  }
  loop();
</script>
</body></html>"""


@app.get("/belly")
def belly_view():
    """The belly camera, live (BELLY_PAGE)."""
    return Response(content=BELLY_PAGE, media_type="text/html")


# The built web app (npm run build in web/ -> web/dist/) is served at /, so the robot's own
# browser, or a laptop through an SSH tunnel, opens everything from one address.
if WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")


if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
