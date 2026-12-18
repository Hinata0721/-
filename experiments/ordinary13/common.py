import itertools
import os
from pathlib import Path

ROOT = Path(os.environ.get("ORDINARY13_ROOT", Path(__file__).resolve().parents[2]))
BASE = "2616c095c4a469276a53c5cac6503a13b8b87e97"
COMBOS = tuple("-".join(p) for p in itertools.permutations("123456", 3))
INDEX = {c: i for i, c in enumerate(COMBOS)}
TIERS = ["本命"] * 3 + ["抑え"] * 5 + ["穴"] * 5


def combo_ok(value):
    return value in INDEX


def key(r, day_field="day"):
    return r[day_field], int(r["jcd"]), int(r["rno"])
