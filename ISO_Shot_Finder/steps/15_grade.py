# Notebook cell 36, copied as-is for reading. Cells share global variables, so this file does not run alone.

ANSWER_KEY = ""     # e.g. "1:19 miss, 1:30 miss, 2:36 make". Leave empty to use the key saved for this game (if any)
KEY_TOL_S = 3.0     # how close (seconds) a found shot must be to a key shot to count as the same shot
VERSION = "v4.11"

import json, re as _re, datetime
def _gname(fn):
    return _re.sub(r"[^a-z0-9]+", "_", os.path.splitext(os.path.basename(fn))[0].lower()).strip("_")[:40] or "game"
GAME = GAME_NAME
KEY_DIR = "/content/drive/MyDrive/ISO/answer_keys" if os.path.isdir("/content/drive/MyDrive") else "answer_keys"
os.makedirs(KEY_DIR, exist_ok=True)
_kf = os.path.join(KEY_DIR, GAME + ".json")
key = []
if ANSWER_KEY.strip():
    for item in _re.split(r"[,;\n]+", ANSWER_KEY):
        m = _re.match(r"\s*(\d+:\d+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?:s\b)?\s*[-:]?\s*(make|made|in|good|miss|missed|out)\b(?:\s*(?:by\s*)?#?\s*(\d{1,2})\b)?", item.strip(), _re.I)
        if m:
            ts = m.group(1)
            t_ = int(ts.split(":")[0]) * 60 + float(ts.split(":")[1]) if ":" in ts else float(ts)
            key.append(dict(t=t_, made=m.group(2).lower() in ("make", "made", "in", "good"), num=m.group(3)))
        elif item.strip():
            print("Could not read this part of the key, skipped:", item.strip())
    json.dump(key, open(_kf, "w"))
    print(f"Saved {len(key)} checked shots as the answer key for '{GAME}' ({_kf}).")
elif os.path.exists(_kf):
    key = json.load(open(_kf))
    print(f"Using the saved answer key for '{GAME}': {len(key)} shots.")
if not key:
    print("No answer key for this game. (Optional: watch a few minutes, note each shot's time and make/miss, paste them into ANSWER_KEY.)")
else:
    t_lo, t_hi = START_FRAME / FPS, END_FRAME / FPS
    key = [k for k in key if t_lo <= k["t"] <= t_hi]
    S = auto_shots[auto_shots.get("shot_kind", pd.Series("field goal", index=auto_shots.index)) != "free throw"]
    cand = [(i, r.t_cross, r.t) for i, r in S.iterrows()]
    pairs, taken = [], set()
    for k in sorted(key, key=lambda k: k["t"]):
        best = None
        for i, tc, tr in cand:
            if i in taken:
                continue
            d_ = min(abs(tc - k["t"]), abs(tr - k["t"]) if pd.notna(tr) else 99)
            if d_ <= KEY_TOL_S and (best is None or d_ < best[0]):
                best = (d_, i)
        if best:
            taken.add(best[1]); pairs.append((k, best[1]))
        else:
            pairs.append((k, None))
    found = [(k, i) for k, i in pairs if i is not None]
    mm_ok = sum(bool(S.loc[i, "made"]) == k["made"] for k, i in found)
    _k0, _k1 = min(k['t'] for k in key) - KEY_TOL_S, max(k['t'] for k in key) + KEY_TOL_S
    fake = [i for i, tc, _ in cand if i not in taken and _k0 <= tc <= _k1]    # only judge the stretch your key covers
    fm = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"
    print(f"GRADE ({VERSION}) on {len(key)} checked shots:")
    print(f"  shots found:        {len(found)} of {len(key)}")
    print(f"  make/miss right:    {mm_ok} of {len(found)}")
    print(f"  makes found:        {sum(1 for k, i in found if k['made'] and S.loc[i, 'made'])} of {sum(k['made'] for k in key)}")
    print(f"  extra (not shots):  {len(fake)}")
    _kn = [(k, i) for k, i in found if k.get("num")]
    sh_ok = None
    if any(k.get("num") for k in key):
        _pn = globals().get("PID_NUMBER", {})
        def _sh_num(i):
            p_ = S.loc[i, "shooter_pid"]
            return _pn.get(int(p_)) if p_ == p_ and p_ is not None else None
        sh_ok = sum(_sh_num(i) == k["num"] for k, i in _kn)
        sh_unk = sum(_sh_num(i) is None for k, i in _kn)
        print(f"  shooter right:      {sh_ok} of {len(_kn)} found shots with a number in your key ({sh_unk} had a shooter with no readable number)")
        for k, i in _kn:
            n_ = _sh_num(i)
            if n_ != k["num"]:
                print(f"    shooter: {fm(k['t'])} was #{k['num']}, it said " + (f"#{n_}" if n_ else "someone with no readable number"))
        for num_ in sorted({k["num"] for k in key if k.get("num")}, key=int):
            mine_k = [k for k in key if k.get("num") == num_]
            print(f"  #{num_}: {len(mine_k)} shots in your key, {sum(1 for k, i in found if k.get('num') == num_)} of them found")
    for k, i in pairs:
        if i is None:
            print(f"    missed: {fm(k['t'])} ({'make' if k['made'] else 'miss'})")
        elif bool(S.loc[i, "made"]) != k["made"]:
            print(f"    wrong call: {fm(k['t'])} is a {'make' if k['made'] else 'miss'}, it said {'make' if S.loc[i, 'made'] else 'miss'}")
    for i in fake:
        print(f"    extra: {fm(S.loc[i, 't_cross'])} (not in your key)")
    _hist = os.path.join(KEY_DIR, GAME + "_history.csv")
    row = dict(when=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), version=VERSION, key_shots=len(key), found=len(found),
               make_miss_right=mm_ok, extra=len(fake), scoreboard=bool(globals().get("SB_EVENTS")), shooter_right=sh_ok)
    _h = pd.read_csv(_hist) if os.path.exists(_hist) else pd.DataFrame()
    pd.concat([_h, pd.DataFrame([row])], ignore_index=True).to_csv(_hist, index=False)
    print(f"Score history for this game ({_hist}):")
    print(pd.read_csv(_hist).tail(8).to_string(index=False))
