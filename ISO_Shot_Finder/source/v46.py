"""v4.6 cells: jersey numbers for every player, scoreboard check, answer-key grading, save checked shots for the ISO Ball Coach."""

# ------------------------------------------------------------------ 5c jersey numbers
MD_JERSEY = r'''## 5c. Read jersey numbers (joins broken players, finds your athlete by number)

Reads the numbers on players' jerseys from the sharpest pictures of each player ID, and votes across pictures so one bad read doesn't count. Then:
- **pieces of the same player get joined**: same team + same number + never on the court at the same time = one player
- in step 7 you can set `ATHLETE_NUMBER` and your athlete is picked for you

Far-side players are often too small to read; that's fine, one clear read per player is enough. The first run installs EasyOCR (about a minute). Set `READ_NUMBERS = False` to skip this step.'''

CODE_JERSEY = r'''READ_NUMBERS_ALL = True     # False = skip this step
try:
    import torch
    _GPU = torch.cuda.is_available()
except Exception:
    _GPU = False
PICS_PER_PLAYER = 8 if _GPU else 4   # more pictures = more chances to see the number, but slower
MIN_BOX_PX = 70             # players shorter than this on screen are too small to read
MIN_AGREE = 2               # reads that must agree before a number is trusted

import collections, subprocess, sys
PID_READS, PID_NUMBER = {}, {}
if READ_NUMBERS_ALL:
    try:
        import easyocr
    except ImportError:
        print("Installing EasyOCR (first run only)...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "easyocr"], check=False)
        try:
            import easyocr
        except ImportError:
            easyocr = None
    if easyocr is None:
        print("EasyOCR could not be installed, so jersey numbers are skipped. Everything else still works.")
    else:
        if "OCR_READER" not in globals():
            OCR_READER = easyocr.Reader(["en"], gpu=_GPU, verbose=False)
        _T = tracks[tracks.on_court & (tracks.cluster >= 0)].copy()
        _T["bh"] = _T.y2 - _T.y1
        _T = _T[_T.bh >= MIN_BOX_PX]
        _req = collections.defaultdict(list)
        for p_, g in _T.groupby("pid"):
            chosen = []
            for r in g.sort_values("bh", ascending=False).itertuples():
                if all(abs(r.frame - c) >= 0.5 * FPS for c in chosen):
                    chosen.append(int(r.frame))
                    _req[int(r.frame)].append((int(p_), (r.x1, r.y1, r.x2, r.y2)))
                if len(chosen) >= PICS_PER_PLAYER:
                    break
        print(f"Reading numbers from {sum(len(v) for v in _req.values())} pictures of {_T.pid.nunique()} player IDs...")
        _cap = cv2.VideoCapture(VIDEO)
        _fs = sorted(_req)
        _cap.set(cv2.CAP_PROP_POS_FRAMES, _fs[0] if _fs else 0)
        _cur = _fs[0] if _fs else 0
        _conf = collections.defaultdict(list)
        for fneed in _fs:
            while _cur < fneed:
                _cap.grab(); _cur += 1
            ok, fr = _cap.read(); _cur += 1
            if not ok:
                break
            for p_, (x1, y1, x2, y2) in _req[fneed]:
                w_, h_ = x2 - x1, y2 - y1
                cx1, cx2 = int(max(0, x1 + 0.15 * w_)), int(min(fr.shape[1], x2 - 0.15 * w_))
                cy1, cy2 = int(max(0, y1 + 0.12 * h_)), int(min(fr.shape[0], y1 + 0.58 * h_))
                if cx2 - cx1 < 8 or cy2 - cy1 < 8:
                    continue
                crop = fr[cy1:cy2, cx1:cx2]
                crop = cv2.resize(crop, None, fx=140.0 / crop.shape[0], fy=140.0 / crop.shape[0], interpolation=cv2.INTER_CUBIC)
                try:
                    res = OCR_READER.readtext(crop, allowlist="0123456789", detail=1, paragraph=False)
                except Exception:
                    continue
                res = [(bb, t, c) for bb, t, c in res if t and c >= 0.35]
                if not res:
                    continue
                res.sort(key=lambda r: min(q[0] for q in r[0]))
                txt = "".join(t for _, t, _ in res)[:2]
                c = float(np.mean([c for _, _, c in res]))
                if 1 <= len(txt) <= 2 and c >= 0.45:
                    PID_READS.setdefault(p_, []).append(txt)
                    _conf[p_].append(c)
        _cap.release()
        for p_, reads in PID_READS.items():
            if not reads:
                continue
            top, n = collections.Counter(reads).most_common(1)[0]
            if n >= MIN_AGREE and n >= 0.5 * len(reads):
                PID_NUMBER[p_] = top
        # join pieces of the same player: same team, same number, never on the court at the same time
        _span = tracks.groupby("pid").frame.agg(["min", "max"]).to_dict("index")
        _merge = {}
        for (c_, num), grp in pd.Series({p: (cluster_of_pid.get(p, -1), n) for p, n in PID_NUMBER.items()}).groupby(lambda p: (cluster_of_pid.get(p, -1), PID_NUMBER[p])):
            ps = sorted(grp.index, key=lambda p: _span[p]["min"])
            if c_ < 0 or len(ps) < 2:
                continue
            keep = [ps[0]]
            for p in ps[1:]:
                if any(_span[p]["min"] < _span[q]["max"] - 0.3 * FPS and _span[q]["min"] < _span[p]["max"] - 0.3 * FPS for q in keep):
                    print(f"  #{num} on team {'AB'[c_]}: IDs {keep + [p]} are on the court at the same time, so one read is wrong; not joined.")
                    continue
                keep.append(p)
            for p in keep[1:]:
                _merge[p] = keep[0]
        if _merge:
            tracks["pid"] = tracks.pid.map(lambda p: _merge.get(int(p), int(p))).astype(int)
            for p, q in _merge.items():
                PID_READS[q] = PID_READS.get(q, []) + PID_READS.pop(p, [])
                PID_NUMBER.pop(p, None)
            cluster_of_pid = tracks.groupby("pid").cluster.agg(lambda s: int(s.mode().iloc[0])).to_dict()
            boxes_by_frame_pid = {}
            for r in tracks[["frame", "pid", "x1", "y1", "x2", "y2"]].itertuples(index=False):
                boxes_by_frame_pid.setdefault(int(r.frame), {}).setdefault(int(r.pid), (r.x1, r.y1, r.x2, r.y2))
        print(f"Numbers read for {len(PID_NUMBER)} player IDs; {len(_merge)} broken pieces joined by number.")
        for c_ in (0, 1):
            nums = sorted({n for p, n in PID_NUMBER.items() if cluster_of_pid.get(p) == c_}, key=lambda s: int(s))
            col = TEAM_A_COLOR if c_ == 0 else TEAM_B_COLOR
            print(f"  team {'AB'[c_]} ({col}): " + (", ".join("#" + n for n in nums) or "none readable"))
        print("If your athlete's number is listed, set ATHLETE_NUMBER in step 7 and he is picked for you.")
else:
    print("Skipped (READ_NUMBERS_ALL = False).")'''

# ------------------------------------------------------------------ 6c scoreboard
MD_SCORE = r'''## 6c. Check every shot against the scoreboard

If your film has a score graphic and you boxed the two scores in the click picker (step 2), this reads the score every half second and uses it as the answer key:
- a shot only counts as a **make** if that team's score goes up within a few seconds; everything else is a **miss**
- **+3 = a three, +2 = a two** (this overrides where the feet seemed to be), **+1 = a free throw** (kept out of field-goal stats)
- a score jump with **no shot found** is added as a shot for you to check (marked "scoreboard")
- the scoring team narrows down the **shooter**, and shots with no shooter get a best guess from the ball's path

No score graphic, or you skipped those clicks? This cell says so and changes nothing.'''

CODE_SCORE = r'''SCORE_LEFT_COLOR = None    # jersey color of the team shown on the LEFT of the score graphic, e.g. "white". None = work it out from the shots
SCORE_EVENTS_MANUAL = ""   # only if the reader can't read your scoreboard: "2:36 right +2, 3:27 left +3" (video time, side of the graphic, points)
SB_STEP_S = 0.5            # how often to read the score
SB_LAG_MAX = 6.0           # the scoreboard can change up to this many seconds after the ball goes in

import collections, re as _re
if "sb_points" in auto_shots.columns and "auto_shots_raw" in globals():
    auto_shots = auto_shots_raw.copy()      # rerunning this cell: start again from step 6's result
else:
    auto_shots_raw = auto_shots.copy()      # step 6's result, before the scoreboard changes anything

SEVEN = {(1,1,1,1,1,1,0):0,(0,1,1,0,0,0,0):1,(1,1,0,1,1,0,1):2,(1,1,1,1,0,0,1):3,(0,1,1,0,0,1,1):4,(1,0,1,1,0,1,1):5,(1,0,1,1,1,1,1):6,
         (0,0,1,1,1,1,1):6,(1,1,1,0,0,0,0):7,(1,1,1,0,0,1,0):7,(1,1,1,1,1,1,1):8,(1,1,1,1,0,1,1):9,(1,1,1,0,0,1,1):9}
def read_score(crop):
    """Seven-segment style digits (most gym scoreboards and score graphics). Returns an int or None."""
    v = cv2.GaussianBlur(crop.max(axis=2).astype(np.uint8), (3, 3), 0)
    t_, m = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if t_ < 60:
        return None
    m = (m > 0).astype(np.uint8)
    Hh, Ww = m.shape
    big = cv2.resize(m, (Ww * 4, Hh * 4), interpolation=cv2.INTER_NEAREST)
    k = max(3, int(round(Hh * 4 * 0.06)) | 1)
    big = cv2.morphologyEx(big, cv2.MORPH_CLOSE, np.ones((k, 3), np.uint8))
    big = cv2.morphologyEx(big, cv2.MORPH_CLOSE, np.ones((3, max(3, k // 2)), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(big, 8)
    if n <= 1:
        return None
    hmax = st[1:, cv2.CC_STAT_HEIGHT].max()
    blobs = sorted([st[i] for i in range(1, n) if st[i, cv2.CC_STAT_HEIGHT] >= 0.6 * hmax and st[i, cv2.CC_STAT_HEIGHT] >= 0.45 * big.shape[0]], key=lambda s: s[0])
    if not blobs or len(blobs) > 4:
        return None
    parts = []
    for x, y, w_, h_, a in blobs:
        if w_ / h_ <= 0.8:
            parts.append((x, y, w_, h_)); continue
        col = big[y:y + h_, x:x + w_].sum(axis=0).astype(float)
        on_, runs, s0 = col > 0.2 * col.max(), [], None
        for j, o in enumerate(list(on_) + [False]):
            if o and s0 is None: s0 = j
            if not o and s0 is not None: runs.append((s0, j)); s0 = None
        for a0, a1 in [r for r in runs if r[1] - r[0] >= 2]:
            rows = np.where(big[y:y + h_, x + a0:x + a1].any(axis=1))[0]
            parts.append((x + a0, y + rows.min(), a1 - a0, rows.max() - rows.min() + 1))
    out = ""
    for x, y, w_, h_ in parts:
        sub = big[y:y + h_, x:x + w_]
        if w_ / h_ < 0.38:
            out += "1"; continue
        def on(cx, cy, rx=0.14, ry=0.07):
            return int(sub[max(0, int((cy - ry) * h_)):int((cy + ry) * h_) + 1, max(0, int((cx - rx) * w_)):int((cx + rx) * w_) + 1].mean() > 0.3)
        d = SEVEN.get((on(.5, .07), on(.86, .28), on(.86, .72), on(.5, .93), on(.14, .72), on(.14, .28), on(.5, .5)))
        if d is None:
            return None
        out += str(d)
    return int(out) if out and len(out) <= 3 else None

def _easy_score(crop):
    rd = globals().get("OCR_READER")
    if rd is None:
        return None
    try:
        res = rd.readtext(cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), allowlist="0123456789", detail=1)
    except Exception:
        return None
    res = [(t, c) for _, t, c in res if t and c >= 0.5]
    return int(res[0][0]) if len(res) == 1 and len(res[0][0]) <= 3 else None

# ---- where are the score boxes? (clicked in step 2) ----
_pts = {q["name"]: (q["u"], q["v"]) for p in PICKS for q in p["pts"] if q["name"].startswith("SCORE_")}
SB_BOX = {}
for side, key in (("left", "A"), ("right", "B")):
    a_, b_ = _pts.get(f"SCORE_{key}_TL"), _pts.get(f"SCORE_{key}_BR")
    if a_ and b_:
        x0, x1 = sorted([a_[0], b_[0]]); y0, y1 = sorted([a_[1], b_[1]])
        mx, my = 0.06 * (x1 - x0) + 1, 0.08 * (y1 - y0) + 1
        SB_BOX[side] = (int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(W, x1 + mx)), int(min(H, y1 + my)))

CLOCK_BOX = None
_ca, _cb = _pts.get("SCORE_CLOCK_TL"), _pts.get("SCORE_CLOCK_BR")
if _ca and _cb:
    x0, x1 = sorted([_ca[0], _cb[0]]); y0, y1 = sorted([_ca[1], _cb[1]])
    CLOCK_BOX = (int(max(0, x0 - 1)), int(max(0, y0 - 1)), int(min(W, x1 + 1)), int(min(H, y1 + 1)))
CLOCK_SERIES = []     # (time, did the clock digits change since the last look)
_clock_prev = None
def _clock_img(fr):
    x0, y0, x1, y1 = CLOCK_BOX
    c = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    if c.size == 0:
        return None
    c = cv2.resize(c, (max(8, int(24 * c.shape[1] / max(1, c.shape[0]))), 24), interpolation=cv2.INTER_AREA)
    _, b = cv2.threshold(c, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return b

def _parse_t(s):
    s = s.strip()
    if ":" in s:
        m_, s_ = s.split(":", 1)
        return int(m_) * 60 + float(s_)
    return float(s)

SB_EVENTS, SB_READABLE = [], []
if SCORE_EVENTS_MANUAL.strip():
    for item in _re.split(r"[,;\n]+", SCORE_EVENTS_MANUAL):
        m = _re.match(r"\s*([\d:.]+)\s+(left|right)\s*\+?(\d)", item.strip(), _re.I)
        if m:
            SB_EVENTS.append(dict(t=_parse_t(m.group(1)), side=m.group(2).lower(), delta=int(m.group(3)), value=None))
    print(f"Using {len(SB_EVENTS)} score changes you typed.")
elif not SB_BOX:
    print("No score boxes clicked in step 2, so the scoreboard check is skipped. (If your film shows the score, add the 4 'Score box' clicks in the picker for much better make/miss calls.)")
else:
    # ---- read the score every SB_STEP_S seconds ----
    step = max(1, int(round(SB_STEP_S * FPS)))
    _cap = cv2.VideoCapture(VIDEO)
    _cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
    raw = {s: [] for s in SB_BOX}
    f = START_FRAME
    while f < END_FRAME:
        if (f - START_FRAME) % step == 0:
            ok, fr = _cap.read()
            if not ok:
                break
            t_ = f / FPS
            if CLOCK_BOX is not None:
                _ci = _clock_img(fr)
                if _ci is not None:
                    CLOCK_SERIES.append((t_, _clock_prev is not None and _clock_prev.shape == _ci.shape and float((_ci != _clock_prev).mean()) > 0.04))
                    _clock_prev = _ci
            for s, (x0, y0, x1, y1) in SB_BOX.items():
                c = fr[y0:y1, x0:x1]
                v = read_score(c) if c.size else None
                if v is None and c.size:
                    v = _easy_score(c)
                raw[s].append((t_, v))
        else:
            if not _cap.grab():
                break
        f += 1
    _cap.release()
    # ---- clean: a value must hold for 2 reads in a row, and the score can only go up ----
    for s, seq in raw.items():
        n_ok = sum(v is not None for _, v in seq)
        SB_READABLE += [(t_, s, v is not None) for t_, v in seq]
        plats = []
        for t_, v in seq:
            if v is None:
                continue
            if plats and plats[-1]["v"] == v and t_ - plats[-1]["t1"] <= 3 * SB_STEP_S:
                plats[-1]["t1"] = t_; plats[-1]["n"] += 1
            else:
                plats.append(dict(v=v, t0=t_, t1=t_, n=1))
        plats = [p for p in plats if p["n"] >= 2]
        # the longest-lasting chain of plateaus whose score never goes down and jumps at most 4 at a time
        best, prev = [p["n"] for p in plats], [-1] * len(plats)
        for j in range(len(plats)):
            for i in range(j):
                if plats[i]["v"] <= plats[j]["v"] <= plats[i]["v"] + 4 and best[i] + plats[j]["n"] > best[j]:
                    best[j], prev[j] = best[i] + plats[j]["n"], i
        chain = []
        if plats:
            j = int(np.argmax(best))
            while j >= 0:
                chain.append(plats[j]); j = prev[j]
            chain.reverse()
        for a_, b_ in zip(chain, chain[1:]):
            if b_["v"] > a_["v"]:
                SB_EVENTS.append(dict(t=b_["t0"], side=s, delta=b_["v"] - a_["v"], value=b_["v"]))
        print(f"Score, {s} side of the graphic: read in {n_ok} of {len(seq)} looks; "
              + (f"{chain[0]['v']} at {chain[0]['t0']:.0f}s -> {chain[-1]['v']} at {chain[-1]['t1']:.0f}s" if chain else "could not read it"))
        if seq and n_ok < 0.3 * len(seq):
            print(f"  WARNING: the {s} score was hard to read. Check that its box in step 2 hugs the score digits only (not the team name or fouls).")
SB_EVENTS.sort(key=lambda e: e["t"])
for e in SB_EVENTS:
    kind = {1: "free throw", 2: "two", 3: "three"}.get(e["delta"], f"+{e['delta']} (check)")
    print(f"  {int(e['t'] // 60)}:{e['t'] % 60:04.1f}  {e['side']:>5} +{e['delta']}  ({kind})")

def _readable(t0, t1):
    r = [ok for t_, _, ok in SB_READABLE if t0 <= t_ <= t1]
    return (sum(r) / len(r)) if r else (1.0 if SCORE_EVENTS_MANUAL.strip() else 0.0)

def guess_shooter(t_cross, rim, team=None):
    """The player the ball was last seen with, in his hands area, 0.35 to 2.4 s before it reached the rim."""
    sub = bd[(bd.t >= t_cross - 2.4) & (bd.t <= t_cross - 0.35)].sort_values("t", ascending=False)
    for r in sub.itertuples():
        f = int(r.frame)
        try:
            c, w_ = rim_in_frame(int(rim), f)
            if np.hypot(r.x - c[0], r.y - c[1]) / w_ < 2.5:
                continue
        except Exception:
            pass
        best = None
        for p_, (x1, y1, x2, y2) in boxes_by_frame_pid.get(f, {}).items():
            if team is not None and cluster_of_pid.get(p_, -1) != team:
                continue
            w_, h_ = x2 - x1, y2 - y1
            if x1 - 0.4 * w_ <= r.x <= x2 + 0.4 * w_ and y1 - 0.45 * h_ <= r.y <= y1 + 0.6 * h_:
                d_ = abs(r.x - (x1 + x2) / 2) / w_
                if best is None or d_ < best[0]:
                    best = (d_, p_)
        if best:
            return best[1], float(r.t)
    return None, None

if SB_EVENTS:
    S = auto_shots.copy()
    for col, val in (("sb_points", np.nan), ("sb_side", None), ("shot_kind", "field goal"), ("src_note", "")):
        S[col] = val
    used = set()
    fg = [e for e in SB_EVENTS if e["delta"] >= 2]
    ft = [e for e in SB_EVENTS if e["delta"] == 1]
    _team_of = lambda i: cluster_of_pid.get(int(S.loc[i, "shooter_pid"]), -1) if pd.notna(S.loc[i, "shooter_pid"]) else -1
    # 1) which team is which side of the graphic? (from makes with only one possible shot just before them)
    votes = collections.defaultdict(collections.Counter)
    for e in fg:
        c = S[(S.t_cross <= e["t"] + 1.0) & (S.t_cross >= e["t"] - 4.0)]
        if len(c) == 1 and _team_of(c.index[0]) >= 0:
            votes[e["side"]][_team_of(c.index[0])] += 1
    SIDE_TEAM = {}
    if SCORE_LEFT_COLOR:
        c0 = 0 if str(SCORE_LEFT_COLOR).lower() == str(TEAM_A_COLOR).lower() else 1
        SIDE_TEAM = {"left": c0, "right": 1 - c0}
    else:
        sc = (votes["left"][0] + votes["right"][1]) - (votes["left"][1] + votes["right"][0])
        if sc != 0:
            c0 = 0 if sc > 0 else 1
            SIDE_TEAM = {"left": c0, "right": 1 - c0}
    if SIDE_TEAM:
        print(f"Left side of the score graphic = team {'AB'[SIDE_TEAM['left']]} ({TEAM_A_COLOR if SIDE_TEAM['left'] == 0 else TEAM_B_COLOR}). "
              "If that's backwards, set SCORE_LEFT_COLOR and rerun.")
    else:
        print("Could not tell which team is on which side of the score graphic yet; set SCORE_LEFT_COLOR to use the scoring team for shooters.")
    def _cands(e, back):
        c = S[(S.t_cross <= e["t"] + 1.0) & (S.t_cross >= e["t"] - back) & ~S.index.isin(used)]
        team = SIDE_TEAM.get(e["side"])
        if team is not None:                       # a shot by the other team can't make this team's score go up
            c = c[[_team_of(i) in (-1, team) for i in c.index]]
        return c
    # 2) each two or three goes to the last shot (by that team) that reached the rim just before it
    unmatched = []
    for e in fg:
        c = _cands(e, SB_LAG_MAX)
        if len(c):
            i = c.t_cross.idxmax()
            used.add(i)
            S.loc[i, ["made", "conf", "sb_points", "sb_side"]] = [True, "high", float(min(e["delta"], 3)), e["side"]]
            if e["delta"] > 3:
                S.loc[i, "src_note"] = f"score jumped +{e['delta']}: check"
        else:
            unmatched.append(e)
    for e in ft:
        c = _cands(e, 5.0)
        if len(c):
            i = c.t_cross.idxmax()
            used.add(i)
            S.loc[i, ["made", "conf", "sb_points", "sb_side", "shot_kind"]] = [True, "high", 1.0, e["side"], "free throw"]
    # 3) every other shot: no score change followed it, so it missed (when the score was readable then)
    for i in S.index.difference(list(used)):
        if _readable(S.loc[i, "t_cross"] - 1, S.loc[i, "t_cross"] + SB_LAG_MAX) >= 0.6:
            S.loc[i, ["made", "conf"]] = [False, "high" if S.loc[i, "conf"] == "high" else "medium"]
    # which basket each team attacks in this window
    TEAM_RIM = {}
    rv = collections.defaultdict(collections.Counter)
    for r in S[S.shooter_pid.notna()].itertuples():
        rv[cluster_of_pid.get(int(r.shooter_pid), -1)][int(r.rim)] += 1
    for c_ in (0, 1):
        if rv[c_]:
            TEAM_RIM[c_] = rv[c_].most_common(1)[0][0]
    # 4) shooters: fix the ones on the wrong team, guess the missing ones
    n_fixed = n_guessed = 0
    for i in S.index:
        team = SIDE_TEAM.get(S.loc[i, "sb_side"]) if S.loc[i, "sb_side"] else None
        pid_ = S.loc[i, "shooter_pid"]
        wrong = team is not None and pd.notna(pid_) and cluster_of_pid.get(int(pid_), -1) != team
        if pd.isna(pid_) or wrong:
            g, t_g = guess_shooter(S.loc[i, "t_cross"], S.loc[i, "rim"], team)
            if g is not None:
                S.loc[i, "shooter_pid"] = g
                if pd.isna(S.loc[i, "t"]):
                    S.loc[i, "t"] = t_g
                S.loc[i, "src_note"] = (S.loc[i, "src_note"] + "; " if S.loc[i, "src_note"] else "") + ("shooter fixed to the scoring team" if wrong else "shooter guessed from the ball")
                n_fixed += wrong; n_guessed += (not wrong)
    # 5) score jumps with no shot found: add them so you can check them
    extra = []
    for e in unmatched:
        team = SIDE_TEAM.get(e["side"])
        rim = TEAM_RIM.get(team, S.rim.mode().iloc[0] if len(S) else 0)
        t_x = e["t"] - 2.0
        near = []
        for r in bd[(bd.t >= e["t"] - SB_LAG_MAX) & (bd.t <= e["t"])].itertuples():
            try:
                c, w_ = rim_in_frame(int(rim), int(r.frame))
                if np.hypot(r.x - c[0], r.y - c[1]) / w_ < 1.5:
                    near.append(float(r.t))
            except Exception:
                pass
        if near:
            t_x = max(near)
        g, t_g = guess_shooter(t_x, rim, team)
        extra.append(dict(sid=0, t=t_g if t_g is not None else t_x - 1.1, t_cross=t_x, rim=int(rim), made=True, conf="low", dx_rw=np.nan, below=0, rise=0,
                          frames_seen=0, shooter_pid=g, catch_t=None, shot_type="unknown", possession_s=None, sb_points=float(min(e["delta"], 3)),
                          sb_side=e["side"], shot_kind="field goal", src_note="added from the scoreboard: check it"))
    if extra:
        _E = pd.DataFrame(extra).astype({"shooter_pid": float, "t": float})
        S = pd.concat([S, _E.dropna(axis=1, how="all")], ignore_index=True).sort_values("t_cross").reset_index(drop=True)
        S["sid"] = range(1, len(S) + 1)
    auto_shots = S
    n_fg = int(((auto_shots.shot_kind == "field goal") & auto_shots.made).sum())
    print(f"After the scoreboard check: {int((auto_shots.shot_kind == 'field goal').sum())} field-goal attempts, {n_fg} makes; "
          f"{int((auto_shots.shot_kind == 'free throw').sum())} free throws set aside; {len(extra)} makes added that step 6 missed; "
          f"{n_fixed} shooters moved to the scoring team, {n_guessed} guessed from the ball; {int(auto_shots.shooter_pid.isna().sum())} still with no shooter.")
    if globals().get("PID_NUMBER"):
        auto_shots["shooter_no"] = auto_shots.shooter_pid.map(lambda p: ("#" + PID_NUMBER[int(p)]) if pd.notna(p) and int(p) in PID_NUMBER else "")
auto_shots'''

# ------------------------------------------------------------------ 6d answer key
MD_GRADE = r'''## 6d. Grade it against shots you checked by eye (optional, but this is how it gets better)

If you watched part of this game and wrote down the shots, paste them into `ANSWER_KEY` (video time + make/miss, like `1:19 miss, 2:36 make`). The notebook grades itself: shots found, make/miss right, and lists what it missed or invented. The key is saved to your Drive (`ISO/answer_keys`), so every later version is graded on the same game automatically, and the score history is kept so you can see each version get better.'''

CODE_GRADE = r'''ANSWER_KEY = ""     # e.g. "1:19 miss, 1:30 miss, 2:36 make". Leave empty to use the key saved for this game (if any)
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
    print(pd.read_csv(_hist).tail(8).to_string(index=False))'''

# ------------------------------------------------------------------ save checked shots for the Coach
MD_TOCOACH = r'''## 12. Save this game's checked shots for the ISO Ball Coach (makes the ball model smarter)

Writes every shot time we're sure of (your answer key, the shots you confirmed in the review, and scoreboard-confirmed makes) into `ISO/shot_marks` on your Drive, under this game's name. In the ISO Ball Coach you can then **skip step 2 (marking shots)** for this game: put the same video in `ISO/videos` and go straight to labeling. Every game you review for a customer becomes training data this way.'''

CODE_TOCOACH = r'''import json, re as _re
MARKS_DIR = "/content/drive/MyDrive/ISO/shot_marks"
if not os.path.isdir("/content/drive/MyDrive"):
    print("Google Drive is not connected in this notebook, so nothing was saved. Connect it (Files panel > Mount Drive) and rerun this cell.")
else:
    os.makedirs(MARKS_DIR, exist_ok=True)
    def _gname(fn):
        return _re.sub(r"[^a-z0-9]+", "_", os.path.splitext(os.path.basename(fn))[0].lower()).strip("_")[:40] or "game"
    GAME = GAME_NAME
    times = set()
    _kf = os.path.join("/content/drive/MyDrive/ISO/answer_keys", GAME + ".json")
    if os.path.exists(_kf):
        times |= {round(float(k["t"]), 1) for k in json.load(open(_kf))}
    if "shots_df" in globals() and len(shots_df):
        for r in shots_df.itertuples():
            if getattr(r, "src", "") in ("fixed", "manual") or getattr(r, "conf", "") == "high":
                times.add(round(float(r.t), 1))
    if "SB_EVENTS" in globals() and "auto_shots" in globals() and "sb_side" in auto_shots.columns:
        for r in auto_shots[auto_shots.sb_side.notna()].itertuples():
            times.add(round(float(r.t_cross) - 1.0, 1))
    mf = os.path.join(MARKS_DIR, f"{GAME}.json")
    old = set(json.load(open(mf))) if os.path.exists(mf) else set()
    allt = sorted(old | times)
    json.dump(allt, open(mf, "w"))
    print(f"Saved {len(allt)} shot times for '{GAME}' ({len(allt) - len(old)} new) to {mf}.")
    print("In the ISO Ball Coach: put this same video in ISO/videos. Press play on Step 1 and Step 2 (pick this game; its shots are already marked, nothing to do there), then Step 3 (label: confident pictures are labeled for you) and Step 4 (train).")'''

# ------------------------------------------------------------------ 5d roster grouping (v4.7)
MD_ROSTER = r'''## 5d. Group the pieces into a roster (about 8 to 12 players per team)

Even after step 5b, one real player is often still split into several player IDs (he left the picture, got hidden in a crowd, or the camera turned). This step groups those pieces into real players, so step 7 shows roughly one card per player and each card carries all of that player's shots.

Two pieces are joined only if they look like the same person (**height, shoe color, jersey number** when it was read) **and were never on the court at the same time**. A team never gets more than 5 on the floor at once. It stops before it has to join pieces that don't match, so you might still see a few extra cards, but they should be rare. Set `GROUP_ROSTER = False` to skip.'''

CODE_ROSTER = r'''GROUP_ROSTER = True
ROSTER_MAX = 12        # most players a team should end up with (raise it for a deep bench)
MIN_PIECE = 8          # pieces seen fewer times than this are left alone
JOIN_MAX = 1.6         # how different two pieces may look and still be joined (bigger = joins more)
GAP_MAX_S = 20.0       # without a matching number, a piece must pick up within this many seconds of the other
RUN_FT_S = 22.0        # ...and close enough to where the other left off (a player covers at most ~22 ft per second)

if GROUP_ROSTER:
    import collections
    def _shoe(img):
        h_ = img.shape[0]
        part = img[int(0.80 * h_):int(0.97 * h_), int(0.2 * img.shape[1]):int(0.8 * img.shape[1])]
        if part.size == 0:
            return None
        hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        keep = ~FLOOR_BINS[_HSVB(hsv)] if ("FLOOR_BINS" in globals() and "_HSVB" in globals()) else np.ones(len(hsv), bool)
        lab = cv2.cvtColor(part, cv2.COLOR_BGR2LAB).reshape(-1, 3)[keep]
        return np.median(lab, axis=0).astype(float) if len(lab) >= 10 else None
    _ids_of = tracks.groupby("pid").id.unique().to_dict()
    _num = globals().get("PID_NUMBER", {})
    before = tracks[tracks.on_court & (tracks.cluster >= 0)].groupby("cluster").pid.nunique().to_dict()
    remap = {}
    for c_ in (0, 1):
        T_ = tracks[tracks.on_court & (tracks.cluster == c_)]
        G = []
        for p_, g in T_.groupby("pid"):
            if len(g) < MIN_PIECE or cluster_of_pid.get(int(p_), -1) != c_:
                continue
            hts = g.h_ft.dropna() if "h_ft" in g.columns else pd.Series(dtype=float)
            ims = [im for tid in _ids_of.get(p_, []) for im in thumbs.get(int(tid), [])]
            sh = [x for x in (_shoe(im) for im in ims[:12]) if x is not None]
            g_ = g.sort_values("t")
            piece = (float(g_.t.iloc[0]), float(g_.t.iloc[-1]), (float(g_.cx.iloc[:3].median()), float(g_.cy.iloc[:3].median())),
                     (float(g_.cx.iloc[-3:].median()), float(g_.cy.iloc[-3:].median())))
            G.append(dict(pids=[int(p_)], pieces=[piece], n=len(g), frames=set(g.frame.astype(int)),
                          h=float(hts.median()) if len(hts) >= 3 else np.nan,
                          shoe=np.median(sh, axis=0) if sh else None, num=_num.get(int(p_))))
        def _continues(a, b):
            """does one group pick up soon after, and near where, the other left off?"""
            best = None
            for x in a["pieces"]:
                for y in b["pieces"]:
                    for e, s in ((x, y), (y, x)):              # e ends, then s starts
                        gap = s[0] - e[1]
                        if gap >= -0.2 and (best is None or gap < best[0]):
                            best = (gap, np.hypot(s[2][0] - e[3][0], s[2][1] - e[3][1]))
            return best is not None and best[0] <= GAP_MAX_S and best[1] <= RUN_FT_S * max(best[0], 0) + 6.0
        def dist(a, b):
            if len(a["frames"] & b["frames"]) > 2:
                return np.inf                                  # on the court at the same time: two different people
            if a["num"] and b["num"] and a["num"] != b["num"]:
                return np.inf                                  # different jersey numbers read
            if not (a["num"] and a["num"] == b["num"]) and not _continues(a, b):
                return np.inf                                  # no matching number and no smooth hand-off: too risky
            d_, w_ = 0.0, 0.0
            if a["h"] == a["h"] and b["h"] == b["h"]:
                d_ += abs(a["h"] - b["h"]) / 0.35; w_ += 1
            if a["shoe"] is not None and b["shoe"] is not None:
                d_ += np.linalg.norm(a["shoe"] - b["shoe"]) / 15.0; w_ += 1
            same_num = bool(a["num"] and a["num"] == b["num"])
            if w_ == 0:
                return 0.0 if same_num else np.inf             # nothing to compare: only a matching number may join them
            d_ = d_ / w_ + (0.4 if w_ == 1 else 0.0)           # only one clue: be stricter
            if same_num:
                d_ -= 1.0                                      # same number: very likely the same player
            return d_
        def joined(a, b):
            n_ = a["n"] + b["n"]
            avg = lambda x, y: (x * a["n"] + y * b["n"]) / n_
            h_ = avg(a["h"], b["h"]) if (a["h"] == a["h"] and b["h"] == b["h"]) else (a["h"] if a["h"] == a["h"] else b["h"])
            s_ = avg(a["shoe"], b["shoe"]) if (a["shoe"] is not None and b["shoe"] is not None) else (a["shoe"] if a["shoe"] is not None else b["shoe"])
            return dict(pids=a["pids"] + b["pids"], pieces=a["pieces"] + b["pieces"], n=n_, frames=a["frames"] | b["frames"], h=h_, shoe=s_, num=a["num"] or b["num"])
        while len(G) > 1:
            best = None
            for i in range(len(G)):
                for j in range(i + 1, len(G)):
                    d_ = dist(G[i], G[j])
                    if best is None or d_ < best[0]:
                        best = (d_, i, j)
            limit = JOIN_MAX if len(G) <= ROSTER_MAX else JOIN_MAX * 1.5   # too many players: allow a little more
            if best is None or not np.isfinite(best[0]) or best[0] > limit:
                break
            _, i, j = best
            G[i] = joined(G[i], G[j]); del G[j]
        ROSTER_GROUPS = globals().setdefault('ROSTER_GROUPS', {}); ROSTER_GROUPS[c_] = G
        for grp in G:
            main = max(grp["pids"], key=lambda p: (tracks.pid == p).sum())
            for p in grp["pids"]:
                if p != main:
                    remap[p] = main
        sizes = sorted((len(grp["pids"]) for grp in G), reverse=True)
        col = TEAM_A_COLOR if c_ == 0 else TEAM_B_COLOR
        print(f"Team {'AB'[c_]} ({col}): {before.get(c_, 0)} player IDs -> {len(G)} players (pieces per player: {sizes[:12]}{' ...' if len(sizes) > 12 else ''})")
        if len(G) > ROSTER_MAX:
            print(f"  Still more than {ROSTER_MAX}: some pieces didn't look enough alike to join safely. In step 7, pick every card that is your athlete.")
    if remap:
        tracks["pid"] = tracks.pid.map(lambda p: remap.get(int(p), int(p))).astype(int)
        cluster_of_pid = tracks.groupby("pid").cluster.agg(lambda s: int(s.mode().iloc[0])).to_dict()
        boxes_by_frame_pid = {}
        for r in tracks[["frame", "pid", "x1", "y1", "x2", "y2"]].itertuples(index=False):
            boxes_by_frame_pid.setdefault(int(r.frame), {}).setdefault(int(r.pid), (r.x1, r.y1, r.x2, r.y2))
        if globals().get("PID_READS"):
            for p, q in remap.items():
                PID_READS[q] = PID_READS.get(q, []) + PID_READS.pop(p, [])
            PID_NUMBER = {}
            for p_, reads in PID_READS.items():
                if not reads:
                    continue                                   # pieces with no number read
                top, n = collections.Counter(reads).most_common(1)[0]
                if n >= 2 and n >= 0.5 * len(reads):
                    PID_NUMBER[p_] = top
    print(f"Joined {len(remap)} pieces. Step 6 (find shots) now credits each shot to the whole player.")
else:
    print("Skipped (GROUP_ROSTER = False).")'''
