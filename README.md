# Pupper Tic-Tac-Toe

Pupper, a small quadruped robot, plays tic-tac-toe with you on a paper board on the floor. It talks with you through Gemini Live, reads the board with a camera under its belly, walks over the grid and crouches to stamp its own X.

# Demo

[![Demo Video](https://img.youtube.com/vi/MyzNgLuVGsI/0.jpg)](https://www.youtube.com/watch?v=MyzNgLuVGsI)


## The problem

Loneliness is common, and it is worst for people who live alone or spend long days at home. A pet helps, but not everyone can keep one, and a screen doesn't give you anyone to do things with.
Games are one of the easiest ways for people to interact: you take turns, talk, tease and celebrate together. Pupper turns that into something physical. It sits across the board from you, waits for your move, says what it's thinking, walks onto the board to play, cheers when it wins and is a good sport when it loses. You aren't watching it. You're playing with it.

## Hardware added to Pupper

| Part | Where | What it's for |
| --- | --- | --- |
| **USB camera** (ELP 16MP, plain lens, ~106° across) | Under the body, looking straight down, about 13 cm above the paper. The top of its picture faces Pupper's front. | Reads the board and steers the stamp. It sees the whole grid at about 60 px/cm. Config: `board/usb_camera.yaml` (`mount: belly`). |
| **LED light** | Under the body, next to the USB camera | Lights the paper under Pupper, which otherwise sits in Pupper's own shadow, so the ink stays sharp against the paper. |
| **Stamp** (17 mm X) | On the centreline under the chest | Touches the paper only when Pupper crouches, leaving its X. |

Pupper's own parts are still used. The fisheye head camera walks Pupper in from where it rests and
measures the walk. The speaker, microphone and screen run the app.

## How it works

```
 web app (Gemini Live: voice, face)  ──tool calls──▶  robot server :8000 (robot/server.py)
        ▲  speech in/out                                  │  Gemini's tools: lab/  (game: lab/board_game.py)
        │                                                 ▼
   person ◀── stamps, tricks, song ──  ROS 2 stack (robot/launch): gemini_walk, trick controllers, cmd_vel_mux
                                                          │
                                       belly camera ──▶ board/ (grid reader, move chooser, stamping)
```

Gemini only talks. It never reads the board from the video and never picks Pupper's move. The game
code reads the board, chooses the move (`board/tictactoe.py`, minimax with three difficulties) and
runs the stamping trip. Every reply tells Gemini what to say next.

### A turn

1. **Rest.** On your turn Pupper stands just off the board, with the belly camera about 15 cm short of
   the grid. Draw your O and say "done" (or "I took the top left").
2. **Read.** Pupper walks straight in and looks down every 5 cm until it's over the middle square.
   At each stop its front feet and the clear tube in front of the lens hide a few cells, so each
   cell is read from the nearest stop that saw its middle. Pupper only looks for what changed: the
   one empty cell that now reads O. If it can't tell, it asks where you played.
3. **Decide.** The move chooser picks a cell. Gemini says what you played, why Pupper is going where
   it's going, and "hands off the board".
4. **Line up.** Pupper makes small, measured moves, sideways first to line up with the cell's column,
   then forward or back. It checks each move from straight above until the stamp's landing spot is
   within 1.5 cm of the cell's middle. Meanwhile it tells you a fun fact.
5. **Stamp.** Pupper crouches and holds for 2 s, then stands back up. Still over the cell, it finds
   the new X to confirm the move, then backs off to rest: "I made my move, your turn."

Say "stop" or "freeze" at any time. The current job is cancelled, the game stays on, and Pupper
carries on when you're ready.

### The game's state machine

![Tic-tac-toe game state machine](docs/state_machine.png)

Solid arrows are Gemini's tool calls, made when you speak. Dashed arrows are steps the app or the
robot takes by itself. Grey arrows are recoveries. Three details the diagram encodes:

- **Gemini never starts the stamp.** Gemini says the move, and the app calls `finish_move` 0.4 s after
  that line finishes playing. This keeps the announcement ahead of the walk. Earlier, when Gemini
  was told to call the tool itself, it called it before speaking or called it twice. If no line
  comes, the stamp starts anyway after 20 s (from the app) or 30 s (from the robot).
- **Only an explicit "done" ends your turn.** "Done", "your turn" or naming a cell counts. Chat like
  "nice" or "okay" doesn't, so Pupper never walks in while you're still drawing.
- **The game state lives on the robot, not in Gemini.** Every game reply carries the board and the
  next step (`game_status` returns the same thing). The app drops old turns from Gemini's context,
  so this is how Gemini picks up mid-game.

### The walking policy: lift gait and velocity estimator

Stamping needs centimetre moves, like a 4 cm sidestep or a 2 cm shuffle forward. The course's walking
policy follows a triangle foot reference (a Raibert trot: planted feet slide back, then one lifted
swing) for every command. On a pure sidestep or turn that stride drags the body, and tiny commands
barely move it. `robot/walk_policy.json` is a policy trained in pupper-mjlab with two changes:

- **Lift gait.** For turns and sidesteps the reference switches from the trot to a lift gait: the feet
  step up and down in place with no stride. The policy shifts or turns the body between touchdowns
  without the reference pulling it anywhere. The trot still plays for walking forward and back.
- **Velocity estimator.** A small network trained alongside the policy reads 15 frames of IMU and joint
  history and estimates the body's velocity. That estimate is added to the policy's input, so the
  policy knows how fast it is actually moving and can follow slow commands (deadzone 3 cm/s, cap
  0.3 m/s).

The result is small moves that repeat. In `board/walk_calibration.yaml`, forward moves vary by
0.4 cm. The controller `gemini_walk` loads this file directly, so a later deploy to the joystick's
buttons can't change the walk that calibration measured. The stock `neural_controller` can't load
the policy until you apply `robot/lift-velest.patch` (see Setup).

### The board

`board/make_board.py` prints it. On the A3 board (scale 1.4):

- Four ArUco markers (DICT_4X4_50, ids 0-3, 5.9 cm squares) at the corners of a 28 × 36.4 cm rectangle.
- A 3 × 3 grid of 7.5 cm cells with 0.84 cm lines. A 17 mm stamp can land 2.9 cm off-centre and still
  fall inside its cell.
- The near edge is printed "Pupper's side". Cells are numbered from Pupper's side (row 1 is the far
  row), and Gemini says places, not numbers: "the top left corner".

All the sizes live in `board/layout.py`, which both the printer and the reader use.

### Reading the grid lines (`board/belly.py`)

The belly camera locates itself from the grid's four inner crossings, the corners of the middle
square:

1. **Ink mask.** Ink is any pixel well below the local paper brightness. Pupper's soft shadow doesn't
   count.
2. **Thin strokes only.** A morphological opening removes thick blobs (feet, shins, markers), so they
   can't swamp the lines next to them.
3. **Lines.** A Hough transform finds the strongest distinct lines, which are split into up-down and
   across (within 40°). Because each line is found separately, a tilted camera whose lines converge
   still works.
4. **Middle square.** Of every pairing of two up-down lines with two across lines, it keeps the
   strongest set whose four crossings make a plausible square: the right size, and no side more
   than 2.2× another.
5. **Refine.** At full resolution it fits each crossing's two lines to the ink near it (a Huber line
   fit) and intersects them again.
6. **Pose.** The crossings sit at known places on the board. `solvePnP` on them, plus any corner
   markers in view, gives the camera's position and heading on the board to a fraction of a
   millimetre. A fit worse than 12 px is rejected.

Marks are then read from a top-down warp of the frame. The tube and Pupper's feet are masked and
filled in from the surrounding paper. Ink here means a thin dark stroke: under 0.7 cm wide and at
least 25 % darker than the paper beside it. The 0.84 cm grid lines, shadows and a lamp's tint all
fail that test. In each cell the biggest stroke is an **X** if there's ink at its centre and an
**O** if it encloses paper. Anything else reads **?**.

### The crouch (`tricks/stamp_press`)

`stamp_press` is the `push_up` trick's trained policy with a clip table (built by
`tricks/stamp_press/make.py`). The **press** clip goes down to the bottom of the first push-up
(3.6 s) and holds there, a pose the policy was trained to hold, for `crouch_hold_s` (2 s). The
**rise** clip brings Pupper back to standing. The push-up moves the body about 5 cm towards the
tail. The belly calibration absorbs this: it measures where the X really lands relative to the
point under the camera while Pupper stands.

### Personality

- **Who Pupper is** (`lab/prompt.md`): 3 in dog years, grew up playing games around the Stanford lab
  and dreams of becoming a Grandmaster. It loves belly rubs and is afraid of slippery floors and the
  vacuum cleaner. It talks in one or two short sentences and turns refusals into board-game lines
  ("Invalid move! That's too far for one turn."). It does voices.
- **Fun facts.** While Pupper walks over to stamp, the robot hands Gemini a tic-tac-toe fun fact. Each
  game goes through all of them in a shuffled order. The Noughts and Crosses fact is said in a posh
  British accent. You can ask for one any time. Edit them in `FUN_FACTS` in `lab/board_game.py`.
- **Celebration.** When Pupper wins, it backs off, sits and holds up its right paw for a high five
  (`sit_stay_shake` → `shake_right`) and says "Woohoo, I won! Give me a high five!". Then its song
  plays on its speaker for up to 15 s, fading out, and the app mutes the mic so it doesn't hear the
  lyrics as speech. After that it offers a rematch. When it loses it congratulates you, and a draw
  is a "stalemate".
- **Difficulty.** Easy (a random move 60 % of the time), normal (20 %) or unbeatable. Normal is the
  default. Just ask for another. At every level Pupper opens in the centre when it's free, the cell
  it stamps best, and takes a win when one is there.
- **Face.** Animated eyes on Pupper's screen follow people.

## Setup

### 1. Prerequisites

- Pupper v3 on the CS 123 image (Raspberry Pi 5, ROS 2 Jazzy), with `~/pupperv3-monorepo` built and
  `~/pupper_gait_deploy` cloned. Log in as user `pi`: the scripts assume `/home/pi`.
- A Gemini API key (Google AI Studio) and internet on the robot.
- Optional: `~/follow_me_pupper` (Lab 5) for person following. Without it the monorepo's simpler
  follower is used.

### 2. Patch the walking controller (once)

The walk policy needs velocity-estimator and command-shaping support in `neural_controller`:

```bash
cd ~/pupper_gait_deploy
git apply ~/pupper_tictactoe/robot/lift-velest.patch
python3 install.py          # copies the controller into pupperv3-monorepo and rebuilds (several minutes)
python3 download_policy.py --validate-only ~/pupper_tictactoe/robot/walk_policy.json
#   should print "velocity estimator: 450 inputs (15 frames ...) -> 3 appended to the actor input"
```

### 3. Install this repo

```bash
git clone <this repo> ~/pupper_tictactoe && cd ~/pupper_tictactoe
robot/setup.sh                       # Node 22, web app build, server Python packages, Gemini key
cp my_song.mp3 ~/tictctoe_song.mp3   # optional win song (that exact filename; needs ffplay from ffmpeg)
```

`setup.sh` saves the key to `~/.config/gemini-pupper/api_key`, readable only by you. Run it again
after a `git pull` or after editing `web/`.

### 4. Mount the hardware

1. **Belly camera.** Mount it under the body, looking straight down, about 13 cm above the floor
   when Pupper stands (10-14 cm is accepted). The top of the picture must face Pupper's front. If it's
   mounted upside down, set `rotate_deg: 180` in `board/usb_camera.yaml`. Plug it into USB and check
   it with `python3 board/usb_camera.py`, which saves `~/board_look/usb.jpg`. The lens values in
   `usb_camera.yaml` are for the ELP 16MP. For another camera, set its `fx`/`fy`.
2. **LED.** Aim it at the paper under the belly, for even light with no glare spot on the grid.
3. **Stamp.** Mount it on the centreline under the chest. It must clear the paper while Pupper stands
   and walks, and press fully at the bottom of the crouch. Keep it inked.

### 5. Print and lay the board

```bash
python3 board/make_board.py --paper a3 --scale 1.4     # writes board/board_a3_x1.4.pdf (already in the repo)
```

Print at 100 % (never "fit to page") on matte paper. Check that a corner square measures 5.9 cm.
Tape the board flat on a hard floor with "Pupper's side" towards Pupper, and don't draw on the
markers. For a different scale, start the server with `BOARD_SCALE=<scale>` and pass `--scale` to
`look.py` and `calibrate_walk.py`.

### 6. Calibrate

Do this once, and again for steps 2-4 on a new floor. Each step needs the robot running
(`robot/start.sh`, see below). Work through them in order.

| # | What | Command | Writes |
| --- | --- | --- | --- |
| 1 | **Check the belly camera.** Stand Pupper over the board and push it around by hand. It should report a camera height of about 13 cm and follow the cell under it. | `python3 board/belly.py --watch` | `~/board_look/belly_debug.jpg` |
| 2 | **Walk distances.** The fisheye uses the board as a ruler and fits distance = rate × time + offset for forward, back, sideways and turning moves. Put the board's near edge about 8 cm in front of Pupper's head camera. The dry run only looks. | `python3 board/calibrate_walk.py --dry-run`, then `python3 board/calibrate_walk.py` (2-3 min) | `board/walk_calibration.yaml` |
| 3 | **Small moves.** Measures the tiny moves used to line up, to the millimetre from above. Stand Pupper over the middle of the grid. If it drifts off the grid, put it back and add `--resume`. | `python3 board/belly.py --steps` | `board/belly_steps.yaml` |
| 4 | **Crouch reach.** Stand Pupper over scrap paper and say "do a push-up". Adjust the stamp's height until it leaves a full X. | (voice) | — |
| 5 | **Stamp landing.** Stand Pupper over empty board paper with the stamp inked. It crouches once, finds its new X and saves where the X landed relative to the camera. Run it 2-3 times on different empty spots; the median of the last 10 is kept. | `python3 board/belly.py --calibrate` | `board/belly_calibration.yaml` |
| 6 | **Verify.** Stamps a list of cells, asks where each one landed, and prints the number that hit, the average miss (a bias) and the spread (the walk). | `python3 board/stamp_test.py --cells 1 4 9 3 5`, then `python3 board/trips.py --steps` | `~/board_look/trips.jsonl` |

**Fix a steady bias by hand** in `board/belly_calibration.yaml`. If stamps land d cm past the cell's
middle, add d to `ahead_cm`; if they land short, subtract d. If they land d cm to Pupper's left, add d
to `left_cm`; if to its right, subtract d. The file's comments log past corrections.

Check that `board/stamp.yaml` has `enabled: true` and `steer_camera: belly`. With `enabled: false`,
Pupper asks you to draw its X instead. The tolerances (`forward_tolerance_cm`,
`lateral_tolerance_cm`), `crouch_hold_s` and `max_fine_moves` are in the same file. It is re-read on
every move, so no restart is needed.

## Run

```bash
robot/start.sh --kiosk    # robot stack (~1 min), server, stand up, app full-screen on Pupper's screen
robot/stop.sh             # relax the motors, stop everything, bring back the normal screen app
```

`--kiosk` uses Pupper's own mic and speaker and wakes the Gemini session by itself, reconnecting
when it drops. To use a laptop instead, run `robot/start.sh` without `--kiosk` and open a tunnel with
`ssh -N -L 8000:localhost:8000 pi@<pupper>`. Then open http://localhost:8000, enter the Gemini key
in Settings and press WAKE PUPPER.

**To play:**

1. Lay a fresh board. Stand Pupper on its side, square to the board and in line with the middle
   column, with the belly camera about 15 cm short of the grid.
2. Say "let's play tic-tac-toe". Pupper asks who goes first. If you say Pupper, it stamps the centre
   straight away.
3. Draw your O with a dark marker, inside one square and away from the lines. Then say "done" or
   "your turn". Nothing else counts as your move, so Pupper won't walk in while you're still drawing.
4. Wait for "your turn" before you touch the board again. Ask for "easy" or "unbeatable", a fun fact,
   or to "start over" (on a fresh board) at any time.

Keep the joystick in reach. It outranks Gemini, and pressing the right stick is the e-stop.

**What needs a restart.** Edits to `board/stamp.yaml` apply on the next move. Edits to
`lab/prompt.md` apply when the app reconnects. Edits to `lab/*.py` or `robot/*.py` need
`robot/start.sh` again, which restarts the server. Edits to `web/` need `robot/setup.sh`, then
`robot/start.sh --kiosk`: the robot's screen keeps the old app until its page reloads.

## Troubleshooting

| Symptom | Look at |
| --- | --- |
| Misread board | `~/board_look/belly_read_*.jpg` (each stop while reading) and `belly_debug.jpg`. Try more even light or a darker, bolder O. |
| Stamps land consistently off | Shift `ahead_cm` / `left_cm` in `board/belly_calibration.yaml` (see Calibrate). |
| Stamps scatter | Re-run `calibrate_walk.py` and `belly.py --steps` on this floor. `python3 board/trips.py --steps` shows every look and move of a trip. |
| "Pupper's small moves aren't measured" | `python3 board/belly.py --steps` |
| Pupper doesn't move for Gemini | Another robot stack is running (for example the course launch). Run `robot/stop.sh`, then `robot/start.sh`. |
| Something else | Logs are in `/tmp/gemini-pupper/` (`robot.log`, `server.log`, `kiosk.log`) |

## Repo layout

| Path | Contents |
| --- | --- |
| `board/` | Board layout and printing, the board reader (`board_vision.py`, `belly.py`), the rules and move chooser (`tictactoe.py`), stamping geometry, calibration and test scripts. [`board/README.md`](board/README.md) covers the other steering modes (fisheye, head-mounted USB camera). |
| `lab/` | Gemini's tools: walking, following and tricks (the course lab parts), and the game itself (`board_game.py`). `prompt.md` is Pupper's personality and rules. |
| `robot/` | The ROS 2 launch, the robot server and kiosk, the pinned walk policy (`walk_policy.json`), the controller patch (`lift-velest.patch`), and the setup, start and stop scripts. `get_trick.py` fetches newly trained tricks from W&B. |
| `tricks/` | Trick policies, one folder each, including `stamp_press` (the crouch) and `sit_stay_shake` (the high five). |
| `web/` | The React app: the Gemini Live session, Pupper's face, settings and the debug panel. |
| `docs/` | Images for this README. |

Desk tests, which don't need the robot: `python3 board/test_board_vision.py`,
`board/test_tictactoe.py`, `board/test_stamp.py` and `robot/test_tools.py`.
