# Notebook cell 32, copied as-is for reading. Cells share global variables, so this file does not run alone.

SCORE_LEFT_COLOR = None    # jersey color of the team shown on the LEFT of the score graphic, e.g. "white". None = work it out from the shots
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
auto_shots
