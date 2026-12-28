"""Score a list of detected shots against the hand-checked answer key.

    python grade.py my_shots.csv [answer_key.csv]

Both files: time_s,made,shooter   (made = 1 or 0; shooter = jersey number, may be blank)
A detected shot matches a real one if they are within 3 seconds. Each is used once, closest pairs first.
Detections outside the stretch the key covers are ignored.
"""
import csv, os, sys

TOL = 3.0

def load(path):
    with open(path, newline="") as fh:
        return [dict(t=float(r["time_s"]), made=r["made"].strip().lower() in ("1", "true", "make", "yes"),
                     shooter=(r.get("shooter") or "").strip()) for r in csv.DictReader(fh)]

def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    det = load(sys.argv[1])
    key = load(sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "answer_key.csv"))
    pairs = sorted((abs(k["t"] - d["t"]), i, j) for i, k in enumerate(key) for j, d in enumerate(det) if abs(k["t"] - d["t"]) <= TOL)
    match, used = {}, set()
    for _, i, j in pairs:
        if i not in match and j not in used:
            match[i] = j; used.add(j)
    lo, hi = min(k["t"] for k in key) - TOL, max(k["t"] for k in key) + TOL
    extra = [d for j, d in enumerate(det) if j not in used and lo <= d["t"] <= hi]
    right = sum(key[i]["made"] == det[j]["made"] for i, j in match.items())
    sh = [(i, j) for i, j in match.items() if key[i]["shooter"]]
    clock = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"
    word = lambda m: "make" if m else "miss"
    print(f"shots found      {len(match)} of {len(key)}")
    print(f"make/miss right  {right} of {len(match)}")
    print(f"extra (false)    {len(extra)}")
    if sh:
        print(f"shooter right    {sum(key[i]['shooter'] == det[j]['shooter'] for i, j in sh)} of {len(sh)}")
    for i, k in enumerate(key):
        if i not in match:
            print(f"  missed      {clock(k['t'])} ({word(k['made'])})")
        elif det[match[i]]["made"] != k["made"]:
            print(f"  wrong call  {clock(k['t'])} is a {word(k['made'])}")
    for d in extra:
        print(f"  extra       {clock(d['t'])}")

main()
