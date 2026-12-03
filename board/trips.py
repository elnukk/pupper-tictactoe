#!/usr/bin/env python3
"""What Pupper's stamping trips did: where each stamp landed, and how its moves went.

Every stamping trip (lab/board_game.py) appends a line to ~/board_look/trips.jsonl
and saves what it saw in ~/board_look/trips/<id>/.

    python3 board/trips.py            # the last 10 trips, and the average miss
    python3 board/trips.py -n 30      # more
    python3 board/trips.py --steps    # every look and move of the last trip
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

LOG = Path.home() / "board_look" / "trips.jsonl"


def load() -> list[dict]:
    if not LOG.exists():
        return []
    out = []
    for line in LOG.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def show_steps(t: dict) -> None:
    print(f"trip {t['id']}: cell {t['cell']}, target {t['target_cm']} cm, steered by the {t.get('steered_by', 'own')}"
          f" camera  ->  {t['result']}")
    for s in t["steps"]:
        if s["kind"] == "look" and "lost" in s:
            print(f"  look: LOST ({s['lost']})")
        elif s["kind"] == "look":
            moved = ""
            if "asked" in s:
                a, m = s["asked"], s["moved"]
                moved = (f"   after asking {', '.join(f'{k} {v:+.1f}' for k, v in a.items())}:"
                         f" moved fwd {m['forward']:+.1f}, left {m['left']:+.1f}, turn {m['turn']:+.1f}")
            spread = f", spread {s['spread']:.1f} cm" if "spread" in s else ""
            spread += f", markers {s['marker_ids']}" if "marker_ids" in s else ""
            spread += f" ({s['camera']} camera, fit {s['fit_px']:.1f} px)" if "fit_px" in s else ""
            if s.get("by_estimate"):  # (not a look: where the last move should have left it)
                spread = " (NOT SEEN: where the move should have left it)"
            print(f"  look: {s['gap']:+5.1f} cm from the board, {s['markers']} markers{spread};"
                  f" stamp needs fwd {s['forward']:+5.1f}, left {s['left']:+5.1f}, turn {s['turn']:+5.1f}{moved}")
        elif s["kind"] == "touch" and "lost" in s:
            print(f"  crouched: the USB camera couldn't see where it touched ({s['lost']})")
        elif s["kind"] == "touch":
            print(f"  crouched: touching {s['short_cm']:+.1f} cm short, {s['right_cm']:+.1f} cm right of the cell's middle;"
                  f" the crouch took Pupper back {s['crouch_shift']:.1f} cm (USB camera, markers {s['marker_ids']})")
        elif s["kind"] == "lined_up":
            print(f"  lined up: stamp {s['forward']:+.1f} cm forward, {s['left']:+.1f} cm left of the cell's middle after"
                  f" {s.get('fine_moves', 0)} small moves{' (' + s['note'] + ')' if s.get('note') else ''}: crouch")
        elif s["kind"] == "retreat":
            print(f"  retreat: {s['needed']:+.1f} cm is shorter than a step: back {s['forward']:+.1f} cm, to come back in one")
        elif s["kind"] == "blind":
            print(f"  blind: board out of view with too far to go: walked on {s['forward']:+.1f} cm to look again")
        elif s["kind"] == "square":
            print(f"  square up: can't see the board ({s['lost']})" if "lost" in s else
                  f"  square up: heading {s['heading_deg']:+5.1f} deg ({s['markers']} markers) -> {s['action']}")
        elif s["kind"] == "check" and "lost" in s:
            print(f"  check before crouch: can't see the board ({s['lost']})")
        elif s["kind"] == "check":
            print(f"  check before crouch: stamp needs fwd {s['forward']:+5.1f}, left {s['left']:+5.1f}"
                  f" ({s['markers']} markers, spread {s['spread']:.1f} cm) -> {s['action']}")
        elif s["kind"] == "nudge":
            print(f"  nudge {s['move']} {s['speed']:+.2f} m/s for {s['seconds']:.1f} s: expected fwd"
                  f" {s['expect_forward']:+.1f}, left {s['expect_left']:+.1f}{' (' + s['note'] + ')' if s.get('note') else ''}")
        else:
            rest = ", ".join(f"{k} {v:+.1f}" for k, v in s.items() if k != "kind" and isinstance(v, (int, float)))
            print(f"  {s['kind']}: {rest}")
    L = t.get("landing") or {}
    if "short_cm" in L:
        how = "measured by eye" if L.get("by") == "eye" else f"{L.get('ink_cm2')} cm2 of ink"
        print(f"  landed: {L['short_cm']:+.1f} cm short, {L['right_cm']:+.1f} cm right ({how})")
    elif "in_cell" in L:
        print(f"  landed: {'in' if L['in_cell'] else 'OUT of'} the cell (by eye, not measured)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=10, help="how many recent trips")
    ap.add_argument("--steps", action="store_true", help="every look and move of the last trip")
    args = ap.parse_args()
    trips = load()
    if not trips:
        print(f"no trips yet ({LOG})")
        return 0
    if args.steps:
        show_steps(trips[-1])
        return 0
    recent = trips[-args.n:]
    print(f"{'trip':16s} cell  looks  lost  short   right   result")
    for t in recent:
        looks = [s for s in t["steps"] if s["kind"] == "look"]
        lost = sum(1 for s in looks if "lost" in s)
        L = t.get("landing") or {}
        sh = f"{L['short_cm']:+5.1f}" if "short_cm" in L else ("   in" if L.get("in_cell") else "  out" if L else "   - ")
        rt = f"{L['right_cm']:+5.1f}" if "short_cm" in L else "   - "
        print(f"{t['id']:16s}  {t['cell']}    {len(looks):3d}   {lost:3d}   {sh}   {rt}   {str(t['result'])[:60]}")
    hits = [t["landing"] for t in recent if "short_cm" in (t.get("landing") or {})]
    if len(hits) >= 2:
        sh = [h["short_cm"] for h in hits]
        rt = [h["right_cm"] for h in hits]
        print(f"\n{len(hits)} measured stamps: on average {statistics.mean(sh):+.1f} cm short"
              f" (spread {statistics.stdev(sh):.1f}), {statistics.mean(rt):+.1f} cm right (spread {statistics.stdev(rt):.1f})")
        print("(a steady average miss is a bias to correct; the spread is what's left after that)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
