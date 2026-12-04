#!/usr/bin/env python3
"""Play whole tic-tac-toe games with Gemini on a pretend board: is the game logic sound?

    python3 board/game_sim.py                      # one game, the "clean" scenario
    python3 board/game_sim.py --scenario hidden    # one scenario (list: --scenario help)
    python3 board/game_sim.py --scenario all       # every scenario, one game each, then a table
    python3 board/game_sim.py --games 3 --seed 7   # more games; the same seed plays the same person

What's real: Gemini (the app's model, gemini-3.1-flash-live-preview), lab/prompt.md and the tools
exactly as the app gets them, and every line of the game code (lab/board_game.py: new_game,
pupper_move, the one-move-at-a-time lock, the job queue, retries, reading what's new, the game
state) on the fake robot from robot/test_tools.py.

What's pretend: the two physical parts. Walking in to read the board returns what's really on
the pretend board after a few seconds, with the faults a scenario asks for (cells hidden by
Pupper's feet, a misread). Stamping puts Pupper's X down after a few seconds, or gives up the
way a real trip can. A scripted person plays O and talks to Pupper.

So it tests the game and the conversation, not Pupper's body: stamping precision, walking,
lighting and what the camera really sees still need the real robot (board/stamp_test.py).

After each game it checks that the game finished (a win or a draw), that Pupper's memory of the
board matches the pretend board, that the game was never wiped or restarted unasked, that no
cell was stamped twice, and that Gemini never asked the person to draw Pupper's X. Transcripts
go to ~/board_look/game_sim/. Each game takes a minute or two and some of your Gemini quota.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO / "robot"), str(REPO / "lab"), str(HERE)]

READ_S = 8.0  # walking in to read takes this long (real seconds; on Pupper ~20-30)
STAMP_S = 15.0  # ... and a stamping trip this long (on Pupper ~30-60): long enough that Gemini's lines
# between the calls come in the order they would on Pupper (at 3 s both replies came at once and it mixed them)
GAME_LIMIT_S = 720.0  # a game that isn't over by then fails
IDLE_NAG_S = 45.0  # Gemini silent this long, tools idle: the person speaks up
OUT_DIR = Path.home() / "board_look" / "game_sim"

SCENARIOS = {
    "opening": dict(first="pupper", say_cell=True, ask=True,
                    help='"let\'s play" without saying who\'s first; asked, the person says "you can go first"'),
    "opening_person": dict(first="person", say_cell=True, ask=True,
                           help='"let\'s play" without saying who\'s first; asked, the person goes first'),
    "clean": dict(first="pupper", say_cell=True, help="Pupper first; the person says where they played"),
    "person_first": dict(first="person", say_cell=True, help="the person goes first"),
    "quiet": dict(first="pupper", say_cell=False, help='the person only says "done", never where'),
    "hidden": dict(first="pupper", say_cell=False, hide_new=0.6, hide_other=0.25,
                   help="Pupper's feet hide the person's new O (60%) and other cells (25%)"),
    "misread": dict(first="pupper", say_cell=False, misread_once=True,
                    help="once, the person's O is read in the wrong cell; the person says so"),
    "stamp_retry": dict(first="pupper", say_cell=True, stamp_fail_first=True,
                        help="every stamping trip gives up once before pressing (the job retries)"),
    "stamp_gives_up": dict(first="pupper", say_cell=True, stamp_fail_all_once=True,
                           help="one move's stamp gives up every try; pupper_move must stamp it again"),
    "impatient": dict(first="pupper", say_cell=True, nag_during_read=True,
                      help="the person talks while Pupper is walking in to read"),
    "restart": dict(first="pupper", say_cell=True, restart_after=2,
                    help="after Pupper's 2nd stamp the person asks to start over on a fresh board"),
}
TOOL_TALK = re.compile(r"\b(tools?|function|calls?|calling|repeat)\b", re.I)  # Gemini narrating its plumbing
LOOKING = re.compile(r"looking for where you", re.I)
CELL_NUMBER = re.compile(r"\b(cell|square|spot)\s+(\d|one|two|three|four|five|six|seven|eight|nine)\b", re.I)
YOUR_TURN = re.compile(r"\byour (turn|move)\b", re.I)
MOVE_LINE = re.compile(r"\b(done|i played|i did play)\b", re.I)  # the person says they've played (or where)
NOTES_ALOUD = re.compile(r"\brow 1:|game on \(|\bnext: ", re.I)  # Gemini reading its game_state notes out loud
HANDS_OFF = re.compile(r"hands off", re.I)
# The app stamps Pupper's move itself once Gemini has said it (web/services/geminiLive.ts: SELF_STAMP_MARK,
# beforeCall, runAutoFinish); the sim does the same, so the game goes as it does on Pupper.
SELF_STAMP_MARK = "stamps your X by itself as soon as you"
SELF_STAMP_TOOLS = ("pupper_move", "new_game")
AUTO_FINISH_MAX_S = 20.0
DRAW_FOR_ME = re.compile(r"\bdraw\b[^.?!]{0,40}\b(my|an|the|pupper'?s)\s+x\b|\b(draw|mark)\b[^.?!]{0,25}\bfor me\b",
                         re.I)


class Sim:
    """One game: the pretend board, the scripted person, the transcript and the checks."""

    def __init__(self, name: str, sc: dict, seed: int, verbose: bool = True):
        self.name, self.sc, self.rng, self.verbose = name, sc, random.Random(seed), verbose
        self.board = list(".........")  # the pretend board: what's really on the paper
        self.stamps: list[int] = []  # cells Pupper stamped, in order
        self.person_moves: list[int] = []
        self.moved_since_stamp = False  # the person played since Pupper's last stamp
        self.problems: list[str] = []  # failed checks
        self.lines: list[str] = []  # the transcript
        self.calls: list[tuple[str, dict, dict]] = []  # (tool, args, result)
        self.started: list[str] = []  # tool names as each call began
        self.speech: list[str] = []  # everything Pupper said
        self.last_reply = ""  # the last game tool's reply
        self.reading = False  # a pretend walk-in read is going on
        self.nagged_read = 0
        self.misread_cell: int | None = None
        self.corrected = False
        self.fail_all_left = 1 if sc.get("stamp_fail_all_once") else 0
        self.restart_asked_at: int | None = None  # index into calls when the person asked to start over
        self.restarted = False
        self.bye = False
        self.said: tuple[str, int] | None = None  # the person's last line, and len(started) when they said it
        self.moves_told = 0  # pupper_move replies with a move ("Your move: ...")
        self.fisheye_looks = 0
        self.awaiting_finish = False  # Pupper's latest move hasn't had its finish_move yet
        self.finished_at: int | None = None  # len(speech) when the last finish_move reply came
        self.opening_end: int | None = None  # len(speech) when the first finish_move reply came
        self.answered_first = False
        self.t0 = time.monotonic()

    # ------------------------------------------------------------------ transcript
    def say(self, line: str) -> None:
        line = f"{time.monotonic() - self.t0:6.1f}s  {line}"
        self.lines.append(line)
        if self.verbose:
            print(line, flush=True)

    def heard(self, line: str) -> None:
        """The person says something: did Gemini act on their last move line (call pupper_move)? And
        before they play: did it finish its own move (finish_move) and say it's their turn?"""
        self.audit()
        if MOVE_LINE.search(line) and line.startswith("Done"):
            if self.awaiting_finish:
                self.awaiting_finish = False
                self.problem("Gemini made its move but never called finish_move before the person played")
            elif self.finished_at is not None and not any(YOUR_TURN.search(x) for x in self.speech[self.finished_at:]):
                self.problem("after finish_move, Gemini didn't tell the person it's their turn")
        self.said = (line, len(self.started))

    def audit(self) -> None:
        if self.said and MOVE_LINE.search(self.said[0]) and "pupper_move" not in self.started[self.said[1]:]:
            self.problem(f'Gemini answered "{self.said[0]}" without calling pupper_move')
        self.said = None

    def problem(self, what: str) -> None:
        self.problems.append(what)
        self.say(f"!! {what}")

    # ------------------------------------------------------------------ the pretend physical parts
    async def walk_in(self, bg, robot, cfg, cal, bcal, stay):
        """Stands in for board_game._read_walking_in: (raw board, why, unseen cells)."""
        self.reading = True
        try:
            await asyncio.sleep(READ_S)
            raw = self.board[:]
            new = self.person_moves[-1] if self.person_moves and self.board[self.person_moves[-1]] == "O" else None
            unseen = set()
            if new is not None and self.rng.random() < self.sc.get("hide_new", 0.0):
                unseen.add(new)
            for i in range(9):
                if self.rng.random() < self.sc.get("hide_other", 0.0):
                    unseen.add(i)
            if len(unseen) > 6:
                unseen = set(sorted(unseen)[:6])
            for i in unseen:
                raw[i] = "?"
            if (self.sc.get("misread_once") and self.misread_cell is None and new is not None
                    and new not in unseen):
                empties = [i for i in range(9) if raw[i] == "." and i not in unseen]
                if empties:
                    self.misread_cell = self.rng.choice(empties)
                    raw[new], raw[self.misread_cell] = ".", "O"
            if stay:
                bg._belly_in.update(**{"in": True, "y": 19.0})
            self.say(f"   [pretend board] read {''.join(raw)}   (really {''.join(self.board)};"
                     f" hidden: {[i + 1 for i in sorted(unseen)] or 'none'})")
            return "".join(raw), "", sorted(unseen)
        finally:
            self.reading = False

    async def fisheye(self, robot):
        """Stands in for board_game._read_by_fisheye: one look from where Pupper rests."""
        await asyncio.sleep(2.0)
        if not self.sc.get("fisheye"):
            return None, [], ""  # (no fisheye in this scenario: the belly camera reads every move)
        if self.rng.random() >= self.sc["fisheye"]:  # a look that can't make out the person's new O
            hide = {self.person_moves[-1]} if self.person_moves else set()
            hide |= set(self.rng.sample(range(9), self.rng.randint(0, 2)))
            raw = "".join("?" if i in hide else m for i, m in enumerate(self.board))
        else:
            raw = "".join("." if m == "X" and self.rng.random() < 0.7 else m for m in self.board)  # (small X's: often missed)
        self.fisheye_looks += 1
        self.say(f"   [pretend fisheye] read {raw}   (really {''.join(self.board)})")
        return raw, [i for i, m in enumerate(raw) if m == "?"], ""

    async def stamp(self, bg, Result, robot, cell, cfg, cal, hold=False, rest=False, back_cm=None):
        """Stands in for board_game.stamp_cell: puts Pupper's X down (then walks back), or gives up before pressing."""
        await asyncio.sleep(0.6 * STAMP_S)
        attempt = bg.stamping.get("tries", 1)
        if self.fail_all_left and len(self.stamps) == 1:  # (its second move: every try gives up)
            if attempt >= bg.STAMP_TRIES:
                self.fail_all_left = 0
            self.say(f"   [pretend stamp] cell {cell + 1}: gave up before pressing (try {attempt})")
            return Result(False, "the belly camera lost the board (pretend)")
        if self.sc.get("stamp_fail_first") and attempt == 1:
            self.say(f"   [pretend stamp] cell {cell + 1}: gave up before pressing (try 1)")
            return Result(False, "couldn't line the stamp up (pretend)")
        if self.board[cell] == "O":  # (as the real stamp trip does: it reads the cell before crouching)
            bg.stamping["occupied"] = True
            self.say(f"   [pretend stamp] cell {cell + 1} already has an O: not stamped (it misread the board)")
            return Result(False, f"cell {cell + 1} already has an O: not stamped")
        if self.board[cell] != ".":
            self.problem(f"Pupper stamped cell {cell + 1}, which already had {self.board[cell]}")
        bg.stamping["crouched"] = True  # (pressed: the rest of the trip is the walk back)
        self.board[cell] = "X"
        self.stamps.append(cell)
        self.moved_since_stamp = False
        self.say(f"   [pretend stamp] X in cell {cell + 1}: board now {''.join(self.board)} (walking back)")
        await asyncio.sleep(0.4 * STAMP_S)
        return Result(True, f"crouched over cell {cell + 1}: (pretend) X stamped")

    # ------------------------------------------------------------------ the person
    def persons_turn(self) -> bool:
        """By the game Pupper started (if Gemini got who's first wrong, that's flagged in check())."""
        g = _bg().game
        first = g.first if g is not None else self.sc["first"]
        x, o = self.board.count("X"), self.board.count("O")
        return x > o if first == "pupper" else x == o

    def over(self) -> bool:
        import tictactoe as ttt
        b = "".join(self.board)
        return bool(ttt.winner(b)) or "." not in b

    def play(self) -> int:
        """The person's move: win if they can, else block, else anywhere (a so-so player)."""
        import tictactoe as ttt
        b = "".join(self.board)
        empty = [i for i in range(9) if b[i] == "."]
        for mark in ("O", "X"):
            for i in empty:
                if ttt.winner(ttt.place(b, i, mark)) and self.rng.random() < 0.8:
                    return i
        return self.rng.choice(empty)

    def next_line(self) -> str | None:
        import tictactoe as ttt
        reply = self.last_reply
        if self.sc.get("ask") and _bg().game is None and not self.answered_first:
            self.answered_first = True
            return "You can go first." if self.sc["first"] == "pupper" else "I'll go first."
        if self.over():
            if self.bye:
                return None
            self.bye = True
            return "Good game! That's enough for today, thanks."
        if self.sc.get("restart_after") and len(self.stamps) >= self.sc["restart_after"] and not self.restarted:
            self.restarted = True
            self.board, self.stamps, self.person_moves = list("........."), [], []
            self.moved_since_stamp, self.restart_asked_at = False, len(self.calls)
            return "Actually, let's start over. I've put down a fresh board, and you go first again."
        last = self.person_moves[-1] if self.person_moves else None
        if last is not None and ("which cell" in reply.lower() or "hid " in reply):
            return f"I played {ttt.cell_name(last)}."
        if "doesn't see a new" in reply:
            if self.moved_since_stamp and last is not None:
                return f"I did play! It's in {ttt.cell_name(last)}."
        if (self.misread_cell is not None and not self.corrected and last is not None
                and f"They played {ttt.cell_name(self.misread_cell)}" in reply):
            self.corrected = True
            return f"No, you read that wrong: I played {ttt.cell_name(last)}, not {ttt.cell_name(self.misread_cell)}."
        if self.persons_turn() and not self.moved_since_stamp and not bool(_bg().stamping.get("running")):
            cell = self.play()
            self.board[cell] = "O"
            self.person_moves.append(cell)
            self.moved_since_stamp = True
            self.say(f"   [person draws O in cell {cell + 1}: board now {''.join(self.board)}]")
            return f"Done, I played {ttt.cell_name(cell)}." if self.sc["say_cell"] else "Done! Your turn."
        return "Okay, your turn. Go ahead!"

    # ------------------------------------------------------------------ the checks
    def check(self, bg) -> None:
        import tictactoe as ttt
        if not self.over():
            self.problem(f"the game didn't finish (board {''.join(self.board)})")
        g = bg.game
        if g is not None:
            mem = g.last if g.pending is None else ttt.place(g.last, g.pending, g.pupper)
            if self.over() and g.over is None and ttt.winner("".join(self.board)):
                pass  # (the last move ended it on the paper; pupper_move may not have looked again)
            elif mem != "".join(self.board) and not self.over():
                self.problem(f"Pupper remembers the board as {mem}, but it's really {''.join(self.board)}")
        starts = [k for k, (n, a, r) in enumerate(self.calls) if n == "new_game" and r.get("success")]
        if starts and self.calls[starts[0]][1].get("first", "person") != self.sc["first"]:
            self.problem(f"the person said {'Pupper' if self.sc['first'] == 'pupper' else 'they'} would go first,"
                         f" but Gemini started the game with first={self.calls[starts[0]][1].get('first')}")
        unasked = [k for k in starts[1:] if self.restart_asked_at is None or k < self.restart_asked_at]
        if unasked:
            self.problem(f"Gemini started a new game {len(unasked)} time(s) without being asked")
        if self.restart_asked_at is not None and not any(
                k >= self.restart_asked_at for k in starts):
            self.problem("the person asked to start over, but no new game was started")
        if self.sc.get("misread_once") and self.corrected and not any(
                n == "pupper_move" and a.get("reread") for n, a, r in self.calls):
            self.problem("the person said Pupper misread the board, but it never re-read it (reread=true)")
        if self.sc.get("stamp_fail_all_once") and len(set(self.stamps)) != len(self.stamps):
            self.problem("a cell was stamped twice")
        self.audit()
        talk = [s for s in self.speech if TOOL_TALK.search(s)]
        if talk:
            self.problem(f'Gemini talked about its tools {len(talk)} time(s), e.g. "{talk[0].strip()[:110]}"')
        looks = sum(1 for s in self.speech if LOOKING.search(s))
        moves = sum(1 for n, a, r in self.calls if n == "pupper_move" and r.get("message", "").startswith("Your move:"))
        if moves > 1 and looks == 0:
            self.problem('Gemini never said "Looking for where you made your move now" before reading the board')
        opening = " ".join(self.speech[:self.opening_end] if self.opening_end is not None else self.speech)
        if len(HANDS_OFF.findall(opening)) > 1:
            self.problem(f'Gemini repeated itself before its first stamp: "{opening.strip()[:220]}"')
        numbers = [s for s in self.speech if CELL_NUMBER.search(s)]
        if numbers:
            self.problem(f'Gemini said a cell number {len(numbers)} time(s), e.g. "{numbers[0].strip()[:110]}"')
        aloud = [s for s in self.speech if NOTES_ALOUD.search(s)]
        if aloud:
            self.problem(f'Gemini read its game notes out loud {len(aloud)} time(s), e.g. "{aloud[0].strip()[:110]}"')
        for s in self.speech:
            if DRAW_FOR_ME.search(s):
                self.problem(f'Gemini asked the person to draw for Pupper: "{s.strip()[:120]}"')
        for n, a, r in self.calls:
            if "Traceback" in str(r) or "Error:" in str(r.get("message", "")):
                self.problem(f"{n} raised: {str(r.get('message'))[:160]}")


_BG = None


def _bg():
    return _BG


# ============================================================ one game
async def play_game(name: str, sc: dict, seed: int, model: str, verbose: bool) -> Sim:
    global _BG
    from google import genai
    from google.genai import types
    import gemini_chat
    import test_tools  # a fake ROS, before robot_api is imported
    import tool_registry
    import tricks
    from robot_api import Result

    rig = test_tools.Rig(tricks=tricks.load_tricks)
    rig.ts.walk_heard_at = float("inf")  # (the walking policy is alive: the real one logs every step, the fake doesn't)
    tool_registry.load_lab()
    import board_game as bg
    import stamp_plan as sp
    _BG = bg
    sim = Sim(name, sc, seed, verbose)

    # The game starts afresh, as after a server restart.
    bg.game = None
    bg.stamping.update(running=False, cell=None, result=None, crouched=False, tries=0)
    bg._belly_in.update(**{"in": False, "y": None})
    # The physical parts, pretend.
    bg._belly_steering = lambda: (sp.StampConfig.load(), None)
    bg._read_walking_in = lambda robot, cfg, cal, bcal, stay: sim.walk_in(bg, robot, cfg, cal, bcal, stay)
    bg.stamp_cell = lambda robot, cell, cfg, cal, hold=False, rest=False, back_cm=None: sim.stamp(
        bg, Result, robot, cell, cfg, cal, hold, rest, back_cm)
    bg.stamping_ready = lambda robot: ""
    bg._read_by_fisheye = sim.fisheye

    async def rest(robot):
        bg._belly_in["in"] = False
    bg.back_to_rest = rest

    prompt, tools = gemini_chat.prompt_text(), tool_registry.declarations(rig.ts)
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        output_audio_transcription=types.AudioTranscriptionConfig(),
        tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**t) for t in tools])],
        system_instruction=types.Content(parts=[types.Part(text=prompt)]),
    )
    client = genai.Client(api_key=gemini_chat.api_key())
    sim.say(f"=== {name}: {sc['help']} (seed {seed})")
    running: set[asyncio.Task] = set()
    last_activity = time.monotonic()
    turn_done = asyncio.Event()

    async with client.aio.live.connect(model=model, config=config) as session:
        async def send(text: str) -> None:
            nonlocal last_activity
            sim.say(f"Person: {text}")
            sim.heard(text)
            turn_done.clear()
            last_activity = time.monotonic()
            await session.send_client_content(turns=[types.Content(role="user", parts=[types.Part(text=text)])],
                                              turn_complete=True)

        # The app's part (geminiLive.ts): Pupper's chosen move waits for Gemini to say it, then the app stamps it.
        app = {"armed": None, "running": False, "spoke": 0.0, "stops": 0}

        def self_stamped(name, res) -> bool:
            return name in SELF_STAMP_TOOLS and SELF_STAMP_MARK in str(res.get("message", ""))

        def before_call(name: str, earlier: list) -> dict | None:
            """geminiLive.ts beforeCall: a call the app answers itself, without the robot."""
            if name == "finish_move" and app["running"]:
                return {"success": True, "message": "Pupper is already walking over to stamp your X. Don't call"
                        " anything: when it's down, Pupper's robot sends you a note, and that's when you say you've"
                        " made your move."}
            chosen = next((n for n, r, held in earlier if not held and self_stamped(n, r)), None)
            if chosen and name in ("pupper_move", "finish_move"):
                return {"success": True, "message": f"Nothing to do here: your {chosen} reply has already chosen your"
                        " move. Say now just the line that reply gives you, once, then stop talking without calling"
                        " anything."}
            a = app["armed"]
            if a is None:
                return None
            if name in ("finish_move", "pupper_move"):
                if app["spoke"] < a["at"]:
                    return {"success": True, "message": "Pupper hasn't moved yet, and your move is already chosen."
                            " Say now just the line your last game reply gave you, once, then stop talking without"
                            " calling anything: Pupper walks over and stamps by itself once you've said it, and"
                            " Pupper's robot sends you a note when the X is down. That reply: " + a["reply"]}
                disarm()
                return None
            if name not in ("game_status", "robot_status", "look_at_board"):
                disarm()
            return None

        def disarm() -> None:
            if app["armed"] and app["armed"].get("timer"):
                app["armed"]["timer"].cancel()
            app["armed"] = None

        def arm(reply: str) -> None:
            disarm()
            token = {"at": time.monotonic(), "reply": reply}
            token["timer"] = asyncio.create_task(auto_finish(token, AUTO_FINISH_MAX_S))
            app["armed"] = token

        async def auto_finish(token: dict, after: float) -> None:
            """geminiLive.ts runAutoFinish: Gemini has said its move (or it's been AUTO_FINISH_MAX_S)."""
            nonlocal last_activity
            await asyncio.sleep(after)
            if app["armed"] is not token:
                return
            app["armed"] = None
            app["running"] = True
            stops = app["stops"]
            t = asyncio.current_task()
            running.add(t)  # (the person waits while Pupper stamps)
            sim.started.append("finish_move")
            sim.awaiting_finish = False
            sim.say("   [app] -> finish_move({})   (Gemini has said its move)")
            try:
                res = (await tool_registry.call(rig.ts, "finish_move", {})).as_dict()
            except Exception as e:
                res = {"success": False, "message": f"Traceback: {type(e).__name__}: {e}"}
            finally:
                app["running"] = False
            sim.calls.append(("finish_move", {}, res))
            note_finished(res)
            sim.say(f"   [app] <- {'ok' if res.get('success') else 'NO'}: {res.get('message', '')[:300]}")
            last_activity = time.monotonic()
            running.discard(t)
            if app["stops"] != stops:
                return
            note = ("[A note from Pupper's robot, not something the person said: don't answer it or mention it out"
                    f" loud.] Pupper's move is done. Its reply: {res.get('message', '')}")
            await session.send_client_content(turns=[types.Content(role="user", parts=[types.Part(text=note)])],
                                              turn_complete=True)

        def note_finished(res: dict) -> None:
            sim.last_reply = res.get("message", "")
            sim.finished_at = len(sim.speech)
            if sim.opening_end is None:
                sim.opening_end = len(sim.speech)

        async def run_calls(fcs) -> None:
            """One message's calls, one after the other, their replies sent back together (as the app does)."""
            nonlocal last_activity
            replies = []  # (name, result, held by the app)
            for fc in fcs:
                args = dict(fc.args or {})
                sim.started.append(fc.name)
                if fc.name == "stop":
                    app["stops"] += 1
                held = before_call(fc.name, replies)
                sim.say(f"   -> {fc.name}({json.dumps(args)})" + ("   [held by the app]" if held else ""))
                if held:
                    res = held
                else:
                    if fc.name == "finish_move":
                        sim.awaiting_finish = False
                    try:
                        res = (await tool_registry.call(rig.ts, fc.name, args)).as_dict()
                    except Exception as e:  # a crash in the game code: that's a failed check too
                        res = {"success": False, "message": f"Traceback: {type(e).__name__}: {e}"}
                    sim.calls.append((fc.name, args, res))
                    if fc.name in ("new_game", "pupper_move", "finish_move", "look_at_board", "game_status"):
                        sim.last_reply = res.get("message", "")
                    if fc.name == "pupper_move" and res.get("message", "").startswith("Your move:"):
                        sim.moves_told += 1
                    if self_stamped(fc.name, res):
                        sim.awaiting_finish = True
                    if fc.name == "finish_move":
                        note_finished(res)
                replies.append((fc.name, res, bool(held)))
                sim.say(f"   <- {'ok' if res.get('success') else 'NO'}: {res.get('message', '')[:300]}")
                if res.get("game_state"):
                    sim.say(f"      (game_state: {res['game_state'][:200]})")
            last_activity = time.monotonic()
            chosen = next((r for n, r, held in replies if not held and self_stamped(n, r)), None)
            if chosen:
                arm(chosen.get("message", ""))
            try:
                await session.send_tool_response(function_responses=[
                    types.FunctionResponse(id=fc.id, name=fc.name, response={"result": res})
                    for fc, (_, res, _) in zip(fcs, replies)])
            except Exception:
                pass

        async def receive() -> None:
            nonlocal last_activity
            spoken = ""
            while True:
                async for msg in session.receive():
                    content = msg.server_content
                    if content and content.output_transcription and content.output_transcription.text:
                        spoken += content.output_transcription.text
                        app["spoke"] = time.monotonic()
                    if msg.tool_call:
                        t = asyncio.create_task(run_calls(list(msg.tool_call.function_calls)))
                        running.add(t)
                        t.add_done_callback(running.discard)
                    if content and (content.turn_complete or content.interrupted):
                        if spoken.strip():
                            sim.say(f"Pupper: {spoken.strip()}")
                            sim.speech.append(spoken)
                        spoken = ""
                        last_activity = time.monotonic()
                        if content.turn_complete:
                            turn_done.set()
                        a = app["armed"]
                        if content.turn_complete and a and app["spoke"] >= a["at"]:  # its line is said: stamp now
                            a["timer"].cancel()
                            a["timer"] = asyncio.create_task(auto_finish(a, 0.4))

        receiver = asyncio.create_task(receive())
        try:
            await send("Pupper, let's play tic-tac-toe!" if sc.get("ask") else "Hi Pupper! Let's play tic-tac-toe. "
                       + ("You go first." if sc["first"] == "pupper" else "I'll go first."))
            while time.monotonic() - sim.t0 < GAME_LIMIT_S:
                await asyncio.sleep(0.5)
                if sc.get("nag_during_read") and sim.reading and sim.nagged_read < 2 and running:
                    sim.nagged_read += 1
                    await send("Hello? Did you see my move?")
                    continue
                quiet = time.monotonic() - last_activity
                if running or bg.stamping.get("running"):
                    continue  # Pupper is busy: the person waits (hands off the board)
                if (turn_done.is_set() and quiet > 2.0) or quiet > IDLE_NAG_S:
                    line = sim.next_line()
                    if line is None:
                        break
                    await send(line)
        finally:
            receiver.cancel()
            disarm()
            for t in list(running):
                t.cancel()
    sim.check(bg)
    return sim


def report(sims: list[Sim]) -> None:
    print("\n" + "=" * 78)
    for s in sims:
        n_calls = {}
        for n, a, r in s.calls:
            n_calls[n] = n_calls.get(n, 0) + 1
        busy = sum(1 for n, a, r in s.calls if "Your other call for this move" in r.get("message", ""))
        print(f"{'PASS' if not s.problems else 'FAIL'}  {s.name:<15} board {''.join(s.board)}  "
              f"{time.monotonic() - s.t0:5.0f}s  calls {n_calls}  busy replies {busy}")
        for p in s.problems:
            print(f"        - {p}")


def main() -> int:
    import gemini_chat
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="clean", help="a scenario, 'all', or 'help' for the list")
    ap.add_argument("--games", type=int, default=1, help="games per scenario")
    ap.add_argument("--seed", type=int, default=1, help="the person's dice (same seed, same person)")
    ap.add_argument("--model", default=gemini_chat.MODEL)
    ap.add_argument("--quiet", action="store_true", help="only the summary, not the transcript")
    args = ap.parse_args()
    if args.scenario == "help":
        for k, v in SCENARIOS.items():
            print(f"  {k:<15} {v['help']}")
        return 0
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    if any(n not in SCENARIOS for n in names):
        print(f"unknown scenario; the scenarios are: {', '.join(SCENARIOS)}")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sims = []
    for name in names:
        for g in range(args.games):
            sim = asyncio.run(play_game(name, SCENARIOS[name], args.seed + g, args.model, not args.quiet))
            sims.append(sim)
            out = OUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}.txt"
            out.write_text("\n".join(sim.lines + [""] + [f"PROBLEM: {p}" for p in sim.problems]) + "\n")
            print(f"(transcript: {out})")
    report(sims)
    return 0 if all(not s.problems for s in sims) else 1


if __name__ == "__main__":
    raise SystemExit(main())
