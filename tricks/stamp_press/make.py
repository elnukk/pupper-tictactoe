#!/usr/bin/env python3
"""Build stamp_press/policy.json from push_up's: the same policy and reference motion, with a
clip table, so the trick controller stops at the bottom of the first push-up and holds it
there until it is asked to rise (an interactive trick, see robot/tricks.py).

    python3 tricks/stamp_press/make.py

  press  frames 0-180: down to the bottom of the first push-up. The recording already
         rests there from about frame 135 (2.7 s) with the joints nearly still, so holding
         frame 180 holds a pose the policy was trained to keep.
  rise   frames 180-290: back up, standing still at 5.8 s (the second push-up starts later).

A clip's `end` is exclusive: the controller holds frame end-1 of a clip with no `next`.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "push_up" / "policy.json"
HOLD = 180  # the bottom of the first push-up
STAND = 290  # standing still again
STILL = 0.1  # rad/s: the joints must be about this still at both frames

d = json.loads(SOURCE.read_text())
jv = np.abs(np.asarray(d["motion"]["joint_vel"])).max(axis=1)
for name, f in (("hold", HOLD), ("stand", STAND)):
    assert f < len(jv) and jv[f] < STILL, f"{name} frame {f} isn't still ({jv[f]:.2f} rad/s): pick another"
d["trick"]["name"] = "stamp_press"
d["trick"]["clips"] = [
    {"name": "press", "start": 0, "end": HOLD + 1, "loop": False, "next": None},
    {"name": "rise", "start": HOLD, "end": STAND + 1, "loop": False, "next": None},
]
(HERE / "policy.json").write_text(json.dumps(d))
print(f"wrote {HERE / 'policy.json'}: press {HOLD / 50:.1f} s, then hold; rise {(STAND - HOLD) / 50:.1f} s")
