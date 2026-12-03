#!/usr/bin/env python3
"""Stamp cells one after another and note where each stamp touched: how precisely Pupper
places its stamp.

    robot/start.sh --kiosk                            # first: the robot stack and server running
    python3 board/stamp_test.py                       # cells 1 4 9 3 5
    python3 board/stamp_test.py --cells 1 9 --rounds 3
    python3 board/stamp_test.py --hold                # stay crouched (or over the cell) until Enter
    python3 board/stamp_test.py --walk-home           # walk back to the start itself after each stamp
    python3 board/trips.py --steps                    # afterwards: every look and move of the last trip

After each stamp Pupper backs off just off the X (BACK_CM), asks where it landed and saves
that at once; then you put it back at the start by hand (quicker than its walk back).

Stand Pupper at its home spot first: the board's near edge 15-20 cm in front of its face,
square to it, "Pupper's side" towards it. The script records that spot. For each cell, it
runs the same stamping job as a game move (stamp.yaml and walk_calibration.yaml as they
are), backs off, and walks back to the spot by its camera.

Measuring without ink: Pupper stays crouched with the stamp on the paper (stamp.yaml
crouch_trick: stamp_press) until you press Enter, at most a minute. Look from the side and
from the front, and type how far the stamp's middle is from the cell's middle. A pencil
dot in each cell's middle makes that easier. (With push_up, which can't stay down, it holds
standing over the cell before crouching instead: that misses what the crouch shifts.) With
ink (or a dab of washable marker on the stamp), Pupper also finds the new mark itself
afterwards and shows where it was.

Each measurement goes into the trip log (~/board_look/trips.jsonl) with its trip, next
to where Pupper itself thought the stamp was, so the summary tells a steady offset (fix a
number in stamp.yaml) from scatter (the walk). Ctrl-C stops Pupper.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from layout import Layout  # noqa: E402
from trips import LOG, load  # noqa: E402

SERVER = "http://localhost:8000"
BACK_CM = 12.0  # after a stamp, back off this far: off the X, so it can be seen and measured
STAMP_TIMEOUT_S = 240.0  # a trip (not counting the hold) is over by then
HOME_TIMEOUT_S = 90.0
HOW = ("    cm SHORT (towards Pupper's side; past the middle: negative), then cm to Pupper's RIGHT (left: negative)\n"
       "    e.g. \"2 -1\" = 2 cm short, 1 cm left; \"0 0\" = dead on; \"in\" / \"out\" = in or out of the cell,"
       " not measured; Enter = skip\n")


def http(path: str, body: dict | None = None, timeout: float = 20.0):
    req = urllib.request.Request(SERVER + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def stop() -> None:
    try:
        http("/tools/stop", {})
    except Exception:
        pass


def ask_where(prompt: str) -> dict | None:
    """The person's measurement: {"short_cm", "right_cm"}, {"in_cell"}, or None (skipped)."""
    while True:
        s = input(prompt).strip().lower()
        if not s:
            return None
        if s in ("in", "out"):
            return {"in_cell": s == "in"}
        parts = s.replace(",", " ").split()
        if len(parts) == 2:
            try:
                return {"short_cm": float(parts[0]), "right_cm": float(parts[1])}
            except ValueError:
                pass
        print("    two numbers (short, right), \"in\", \"out\", or Enter")


def wait_for(kind: str, timeout: float, on_hold=None) -> dict:
    """Poll until the stamping trip or the walk back is over; its status. on_hold: called once
    when the trip holds over the cell (the hold's time doesn't count towards timeout)."""
    start, idle = time.time(), 0
    while True:
        st = http("/board/test_status")
        job = st[kind]
        if on_hold is not None and job.get("holding"):
            on_hold(job["holding"])
            on_hold = None
            start = time.time()
            continue
        if not job["running"]:
            return job
        q = st["queue"]
        idle = idle + 1 if not q["running"] and q["queued"] == 0 else 0
        if idle >= 6:  # nothing queued or running for 3 s: the job was dropped (a stop)
            return {**job, "result": {"success": False, "message": "the job never ran (stopped?)"}}
        if time.time() - start > timeout:
            stop()
            raise SystemExit(f"the {kind} job took over {timeout:.0f} s: stopped Pupper")
        time.sleep(0.5)


def find_trip(trip_id: str | None) -> dict | None:
    return next((t for t in reversed(load()) if t.get("id") == trip_id), None) if trip_id else None


def save_landing(trip_id: str, landing: dict) -> bool:
    """Put the person's measurement into the trip's line of the trip log (the ink's, if any, moves to landing_auto)."""
    if not LOG.exists():
        return False
    out, found = [], False
    for line in LOG.read_text().splitlines():
        try:
            t = json.loads(line)
        except json.JSONDecodeError:
            out.append(line)
            continue
        if t.get("id") == trip_id:
            if t.get("landing") and t["landing"].get("by") != "eye":
                t["landing_auto"] = t["landing"]
            t["landing"] = landing
            line, found = json.dumps(t), True
        out.append(line)
    tmp = LOG.with_suffix(".tmp")
    tmp.write_text("\n".join(out) + "\n")
    tmp.replace(LOG)
    return found


def pupper_estimate(trip: dict) -> tuple[float, float] | None:
    """Where Pupper thought the stamp was (short, right cm) at its look just before crouching,
    when it didn't move after that look. (Facing the board squarely, forward still to go is
    short, left still to go is right.) Steered by the USB camera: where it saw it touch."""
    steps = trip.get("steps", [])
    touch = [s for s in steps if s.get("kind") == "touch" and "short_cm" in s]
    if touch:
        return touch[-1]["short_cm"], touch[-1]["right_cm"]
    lined = [s for s in steps if s.get("kind") == "lined_up"]
    if lined:
        return lined[-1]["forward"], lined[-1]["left"]
    checks = [s for s in steps if s.get("kind") == "check" and "forward" in s]
    if not checks or not str(checks[-1].get("action", "")).startswith("none"):
        return None
    return checks[-1]["forward"], checks[-1]["left"]


def in_cell(landing: dict, cell_cm: float) -> bool | None:
    if "short_cm" in landing:
        return abs(landing["short_cm"]) <= cell_cm / 2 and abs(landing["right_cm"]) <= cell_cm / 2
    return landing.get("in_cell")


def summary(ids: list[str], cell_cm: float) -> None:
    trips = [t for t in (find_trip(i) for i in ids) if t]
    if not trips:
        return
    print(f"\n{'cell':>4}  {'measured':>14}  {'in cell':>7}  {'Pupper thought':>14}  {'looks':>5}  result")
    meas, diff, inside = [], [], []
    for t in trips:
        L = t.get("landing") or {}
        est = pupper_estimate(t)
        m = f"{L['short_cm']:+5.1f} {L['right_cm']:+5.1f}" if "short_cm" in L else "-"
        e = f"{est[0]:+5.1f} {est[1]:+5.1f}" if est else "-"
        ic = in_cell(L, cell_cm)
        looks = sum(1 for s in t.get("steps", []) if s.get("kind") == "look")
        print(f"{t['cell']:>4}  {m:>14}  {'-' if ic is None else 'yes' if ic else 'NO':>7}  {e:>14}  {looks:>5}"
              f"  {str(t.get('result'))[:50]}")
        if ic is not None:
            inside.append(ic)
        if "short_cm" in L:
            meas.append((L["short_cm"], L["right_cm"]))
            if est:
                diff.append((L["short_cm"] - est[0], L["right_cm"] - est[1]))
    print("(short +: towards Pupper's side; right +: to Pupper's right; cm from the cell's middle)")
    if inside:
        print(f"\n{sum(inside)} of {len(inside)} stamps in their cell (its middle within {cell_cm / 2:.1f} cm"
              " of the cell's middle each way)")
    if len(meas) >= 2:
        sh, rt = [m[0] for m in meas], [m[1] for m in meas]
        print(f"on average {statistics.mean(sh):+.1f} cm short (spread {statistics.stdev(sh):.1f}),"
              f" {statistics.mean(rt):+.1f} cm right (spread {statistics.stdev(rt):.1f})")
    if len(diff) >= 2:
        ds, dr = [d[0] for d in diff], [d[1] for d in diff]
        print(f"measured minus where Pupper thought: {statistics.mean(ds):+.1f} cm short"
              f" (spread {statistics.stdev(ds):.1f}), {statistics.mean(dr):+.1f} cm right"
              f" (spread {statistics.stdev(dr):.1f})")
        print("  a steady difference there is Pupper's idea of where the stamp is being off"
              " (stamp.yaml's stamp_behind/left, or camera_yaw_deg), not its walking")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", type=int, nargs="+", default=[1, 4, 9, 3, 5], help="cells to stamp, 1-9, in order")
    ap.add_argument("--rounds", type=int, default=1, help="repeat the list this many times")
    ap.add_argument("--hold", action="store_true", help="stay crouched (or over the cell) until Enter, to look under it")
    ap.add_argument("--no-hold", action="store_true", help=argparse.SUPPRESS)  # (the default now)
    ap.add_argument("--walk-home", action="store_true", help="after each stamp, Pupper walks back to the start itself")
    ap.add_argument("--scale", type=float, default=1.4, help="the board's make_board.py --scale (A3: 1.4)")
    args = ap.parse_args()
    if any(not 1 <= c <= 9 for c in args.cells):
        print("cells are 1 to 9")
        return 1
    cell_cm = Layout(scale=args.scale).cell
    hold = args.hold and not args.no_hold

    try:
        http("/board/test_status")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            print("the robot server has no stamping test endpoints yet: restart it (robot/start.sh)")
            return 1
        raise
    except Exception as e:
        print(f"no robot server at {SERVER} ({e}): start it with robot/start.sh --kiosk")
        return 1

    input("Stand Pupper at its start: over the middle square, square to the board, when the belly camera steers"
          " (steer_camera: belly); else the board's near edge 15-20 cm in front of its face. Then press Enter ")
    home = http("/board/pose")
    if not home["success"]:
        print(f"can't see the board from there: {home['message']}")
        return 1
    if home.get("camera") == "belly":
        lx, ly = home["landing"]
        print(f"start (belly camera): the stamp would land at ({lx:.1f}, {ly:.1f}) cm on the board,"
              f" turned {home['heading_deg']:+.0f} deg; camera {home['height']:.0f} cm up"
              f" (frames agree within {home['spread']:.1f} cm)")
    else:
        print(f"start: {home['gap']:.0f} cm from the board's near edge, {home['right_of_middle']:+.0f} cm right of"
              f" its middle, turned {home['heading_deg']:+.0f} deg; lens {home['height']:.0f} cm up"
              f" (frames agree within {home['spread']:.1f} cm)")
        if not 8 <= home["gap"] <= 25:
            print("  (that's outside the usual 15-20 cm: the board may blur, or Pupper may need extra steps)")

    ids: list[str] = []
    plan = [c for _ in range(args.rounds) for c in args.cells]
    try:
        for n, cell in enumerate(plan, 1):
            print(f"\n[{n}/{len(plan)}] stamping cell {cell}")
            res = http("/board/stamp", {"cell": cell, "hold": hold, "back_cm": None if args.walk_home else BACK_CM})
            if not res["success"]:
                print(f"  refused: {res['message']}")
                return 1
            measured: dict = {}

            def on_hold(how: str) -> None:
                if how == "crouched":
                    print("  Pupper is crouched with the stamp on the paper (it stays down at most a minute).")
                else:
                    print("  Pupper is standing over the cell; the stamp is just above the paper.")
                got = ask_where("  Where is the stamp's middle, from the cell's middle?\n" + HOW + "  > ")
                if got:
                    measured.update(got, by="eye", when="touch (held crouched)" if how == "crouched"
                                    else "holding before the crouch")
                http("/board/continue", {})
                print("  standing up" if how == "crouched" else "  crouching")

            job = wait_for("stamping", STAMP_TIMEOUT_S, on_hold if hold else None)
            result = job.get("result") or {}
            print(f"  {'ok' if result.get('success') else 'not ok'}: {result.get('message', '?')}")
            trip = find_trip(job.get("trip"))
            if trip is not None:
                ids.append(trip["id"])
                auto = trip.get("landing_auto")
                if auto:
                    print(f"  (the belly camera's own guess, not trusted yet: {auto['short_cm']:+.1f} cm short,"
                          f" {auto['right_cm']:+.1f} cm right)")
                print(f"  steered by the {trip.get('steered_by', 'own')} camera")
                est = pupper_estimate(trip)
                if est:
                    print(f"  Pupper thought it was {est[0]:+.1f} cm short, {est[1]:+.1f} cm right")
                touch = [s for s in trip.get("steps", []) if s.get("kind") == "touch" and "crouch_shift" in s]
                if touch:
                    print(f"  (the USB camera, crouched: the crouch took Pupper back {touch[-1]['crouch_shift']:.1f} cm;"
                          f" crouch_shift_cm is {trip.get('crouch_shift_cm')})")
                if not measured and job.get("crouched"):
                    got = ask_where("  Where did the stamp's middle land, from the cell's middle?\n" + HOW + "  > ")
                    if got:
                        measured.update(got, by="eye", when="touch")
                if measured:
                    measured["in_cell"] = in_cell(measured, cell_cm)
                    print("  saved" if save_landing(trip["id"], measured) else "  (couldn't save it: no trip log)")

            if n == len(plan):
                break
            if not args.walk_home:
                if input("  Put Pupper back at its start by hand, then press Enter (w + Enter: it walks back) ").strip().lower() != "w":
                    continue
            print("  walking back to the start")
            res = http("/board/go_home", {k: home[k] for k in ("x", "y", "heading_deg")})
            back = wait_for("going", HOME_TIMEOUT_S)["result"] if res["success"] else res
            print(f"  {back['message'] if back else '?'}")
            if not back or not back["success"]:
                stop()
                input("  put Pupper back at the start by hand (square to the board) and press Enter ")
    except KeyboardInterrupt:
        stop()
        print("\nstopped Pupper")
    finally:
        summary(ids, cell_cm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
