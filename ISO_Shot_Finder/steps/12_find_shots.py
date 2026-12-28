# Notebook cell 30, copied as-is for reading. Cells share global variables, so this file does not run alone.

if "RIM_REF" not in globals():
    raise RuntimeError("Run the rim helper cell (after step 3) first.")
if "pid" not in tracks.columns:
    raise RuntimeError("Run the join-players cell (step 5b) first.")
if not ball_dets:
    raise RuntimeError("The detector never found the ball. See BALL_WEIGHTS in the settings.")

from collections import defaultdict

DT = STRIDE / FPS
MIN_FRAMES = 4          # the ball must be seen in at least this many frames of a flight
G_RW = (4.0, 18.0)      # allowed gravity strength, in rim-widths per second squared (about 9.7 for a real ball)
NEAR_RIM = 4.0          # a flight must come within this many rim-widths of the rim
rng = np.random.default_rng(0)

if "rot_map" in globals():
    _to_ref = lambda f, xy: rot_map(f, CAM_REF_F, xy)
    _from_ref = lambda f, xy: rot_map(CAM_REF_F, f, xy)
    _between = lambda f1, f2, xy: rot_map(f1, f2, xy)
else:
    _to_ref = lambda f, xy: hmap(G_of(f), xy)
    _from_ref = lambda f, xy: hmap(Ginv_of(f), xy)
    _between = lambda f1, f2, xy: hmap(Ginv_of(f2), hmap(G_of(f1), xy))
_why = defaultdict(lambda: defaultdict(int))     # why each possible shot was turned down, per basket
# ---- ball detections in the steady picture ----
bd = pd.DataFrame(ball_dets)
ff_all, tt_all = bd.frame.to_numpy(), bd.t.to_numpy()
xy_all = bd[["x", "y"]].to_numpy()
ref = np.zeros((len(bd), 2))
for f in np.unique(ff_all):
    m_ = ff_all == f
    ref[m_] = _to_ref(int(f), xy_all[m_])
bd["u0"], bd["v0"] = ref[:, 0], ref[:, 1]

# a ball sitting on a rack or the floor shows up in the same steady-picture spot for a long time: drop those
bd["static"] = False
binmap = defaultdict(list)
for i_, (a_, b_) in enumerate(zip(np.floor(ref[:, 0] / 12).astype(int), np.floor(ref[:, 1] / 12).astype(int))):
    binmap[(a_, b_)].append(i_)
for (a_, b_), idxs in binmap.items():
    near = [j for da in (-1, 0, 1) for db in (-1, 0, 1) for j in binmap.get((a_ + da, b_ + db), [])]
    if len(np.unique(ff_all[near])) >= 10 and np.ptp(tt_all[near]) >= 3.0:
        bd.loc[idxs, "static"] = True
mv = bd[~bd.static].reset_index(drop=True)
mv_frames = mv.frame.to_numpy()
print(f"{len(bd)} ball detections, {int(bd.static.sum())} dropped as stationary")

def ransac_flight(T, U, V, rw, iters=500):
    n = len(T)
    if n < MIN_FRAMES:
        return None
    tol = max(4.0, 0.30 * rw)
    best, best_score = None, 0
    for _ in range(iters):
        ii = rng.choice(n, 3, replace=False)
        ts = T[ii]
        if np.ptp(ts) < 0.3 or len(np.unique(np.round(ts / DT))) < 3:
            continue
        try:
            c2, c1, c0 = np.linalg.solve(np.vander(ts, 3), V[ii])
        except np.linalg.LinAlgError:
            continue
        if not (G_RW[0] * rw <= c2 <= G_RW[1] * rw):
            continue
        a1, a0 = np.polyfit(ts, U[ii], 1)
        res = np.hypot(U - (a1 * T + a0), V - (c2 * T * T + c1 * T + c0))
        inl = res < tol
        score = len(np.unique(np.round(T[inl] / DT)))
        if score > best_score:
            best, best_score = inl, score
    if best is None or best_score < MIN_FRAMES:
        return None
    inl = best
    for _ in range(3):
        pu, pv = np.polyfit(T[inl], U[inl], 1), np.polyfit(T[inl], V[inl], 2)
        new = np.hypot(U - np.polyval(pu, T), V - np.polyval(pv, T)) < tol
        if new.sum() < 4:
            break
        inl = new
    pu, pv = np.polyfit(T[inl], U[inl], 1), np.polyfit(T[inl], V[inl], 2)
    return dict(pu=pu, pv=pv, inl=inl, nf=len(np.unique(np.round(T[inl] / DT))))

def evaluate_flight(m, T, U, V, rc, rw):
    """Does this flight end at the rim? Returns the crossing time, miss distance, and make/miss call, or None."""
    pu, pv = m["pu"], m["pv"]
    c2, c1, c0 = pv
    if not (G_RW[0] * rw <= c2 <= G_RW[1] * rw):
        return "fall speed not like a ball (gravity)"
    Tin = T[m["inl"]]
    t_first, t_last = float(Tin.min()), float(Tin.max())
    if t_last - t_first < 0.4:
        return "ball seen in the air too briefly"
    if c0 - c1 * c1 / (4 * c2) > rc[1] - 0.4 * rw:         # the arc has to rise above the rim
        return "arc never rises above the rim"
    disc = c1 * c1 - 4 * c2 * (c0 - rc[1])
    if disc < 0:
        return "arc never comes down to rim height"
    tcr = (-c1 + np.sqrt(disc)) / (2 * c2)                  # when the ball comes back down to rim height
    if not (t_first - 0.3 <= tcr <= t_last + 1.0):
        return "reaches the rim outside the seen flight"
    dx = float((np.polyval(pu, tcr) - rc[0]) / rw)
    if abs(dx) > 3.5:
        return "passes more than 3.5 rim widths from the rim"
    after = (T > tcr) & (T < tcr + 0.9)
    below = int(((np.abs(U - rc[0]) < 0.9 * rw) & (V > rc[1] + 0.4 * rw) & (V < rc[1] + 6 * rw) & after).sum())
    rise = int(((T > tcr + 0.15) & (T < tcr + 0.9) & (V < rc[1] - 0.6 * rw) & (np.abs(U - rc[0]) < 3 * rw)).sum())
    if abs(dx) <= 0.5:
        made = not (rise >= 1 and below == 0)
    elif abs(dx) <= 0.9:
        made = below >= 1 and rise == 0
    else:
        made = False
    clear = (abs(dx) <= 0.3 and below >= 1) or abs(dx) >= 1.2
    conf = "high" if (m["nf"] >= 6 and clear) else "low"
    return dict(tcr=float(tcr), dx=dx, made=bool(made), conf=conf, nf=int(m["nf"]), below=below, rise=rise, t_first=t_first)

def in_region(bb, x, y):
    x1, y1, x2, y2 = bb
    w, h = x2 - x1, y2 - y1
    return x1 - 0.5 * w <= x <= x2 + 0.5 * w and y1 - 0.4 * h <= y <= y1 + 0.8 * h

bd_by_frame = {int(f): g for f, g in bd.groupby("frame")}

def find_release(m, fc, tc, t_first):
    """Walk the fitted path backwards from the first time we saw the ball. Players whose space the path passes through are
    candidates. The shooter is the candidate the ball was actually seen with just before, then the one the path stays with longest."""
    f0 = snap_frame(tc + t_first)
    cand = {}
    for k in range(int(1.3 / DT) + 1):
        fk = f0 - k * STRIDE
        if fk not in mats:
            break
        Tk = fk / FPS - tc
        loc = np.array([[np.polyval(m["pu"], Tk), np.polyval(m["pv"], Tk)]])
        p = _between(fc, fk, loc)[0]
        for pid_, bb in boxes_by_frame_pid.get(fk, {}).items():
            if in_region(bb, p[0], p[1]):
                c = cand.setdefault(pid_, dict(first=fk, steps=0, support=0, off=abs(p[0] - (bb[0] + bb[2]) / 2) / (bb[2] - bb[0])))
                c["steps"] += 1
    if not cand:
        return None, None
    for pid_, c in cand.items():                         # ball seen with this player in the 0.8 s before the flight
        for j in range(1, int(0.8 / DT) + 1):
            fj = f0 - j * STRIDE
            bb = boxes_by_frame_pid.get(fj, {}).get(pid_)
            if bb is None or fj not in bd_by_frame:
                continue
            c["support"] += sum(1 for q in bd_by_frame[fj].itertuples() if in_region(bb, q.x, q.y))
    pid_, c = max(cand.items(), key=lambda kv: (kv[1]["support"], kv[1]["steps"], -kv[1]["off"]))
    return c["first"], pid_

def possession(pid_, t_rel):
    """How long the shooter had the ball before the shot, and whether he dribbled."""
    sub = bd[(bd.t >= t_rel - 4.0) & (bd.t <= t_rel + 0.05)]
    near = []
    for r in sub.itertuples():
        f = int(r.frame)
        bb = boxes_by_frame_pid.get(f, {}).get(pid_)
        if bb is None:
            continue
        x1, y1, x2, y2 = bb
        w, h = x2 - x1, y2 - y1
        if x1 - 0.5 * w <= r.x <= x2 + 0.5 * w and y1 - 0.3 * h <= r.y <= y2:
            near.append((r.t, r.y > y1 + 0.55 * h))
    if not near:
        return None, None
    near.sort()
    if t_rel - near[-1][0] > 0.7:
        return None, None
    chain = [near[-1]]
    for item in reversed(near[:-1]):
        if chain[-1][0] - item[0] > 0.9:
            break
        chain.append(item)
    return chain[-1][0], any(low for _, low in chain)

events = []
ARC_PTS = {}   # v4.9: the ball sightings on each accepted shot arc, for teaching the ball model
# v4.11: which basket is each rim click? (worked out again here, in case step 2 was rerun after step 3)
for _j, _r in enumerate(RIMS):
    if "hoop" not in _r:
        _f = snap_frame(_r["sec"])
        _c = (np.array(_r["left"], float) + np.array(_r["right"], float)) / 2
        _r["hoop"] = 0 if hmap(mats[_f], [_c])[0][0] < 47 else 1
_one_rim = sorted({RIMS[j]["hoop"]: j for j in range(len(RIMS))}.values())   # several rim clicks on the same basket = one basket
print("Watching " + " and ".join("the " + ("left" if RIMS[j]["hoop"] == 0 else "right") + " basket" for j in _one_rim) + ".")
if len(_one_rim) < 2:
    print("  Only one basket has a rim click. If both baskets are in the film, add a rim click at the other end in step 2.")
for i in _one_rim:
    anc = []
    for f, g in mv.groupby("frame"):
        c, w = rim_in_frame(i, int(f))
        if (np.hypot(g.x.to_numpy() - c[0], g.y.to_numpy() - c[1]) / w < NEAR_RIM).any():
            anc.append(int(f))
    groups, cur = [], anc[:1]
    for f in anc[1:]:
        if f - cur[-1] > 1.2 * FPS:
            groups.append(cur)
            cur = [f]
        else:
            cur.append(f)
    if cur:
        groups.append(cur)
    for grp in groups:
        fc = grp[len(grp) // 2]
        tc = fc / FPS
        sel = (mv_frames >= grp[0] - 2.2 * FPS) & (mv_frames <= grp[-1] + 0.8 * FPS)
        pts = mv[sel]
        _why[i]["times the ball came near this rim"] += 1
        if len(pts) < MIN_FRAMES:
            _why[i]["too few ball sightings around that moment"] += 1
            continue
        loc = _from_ref(fc, pts[["u0", "v0"]].to_numpy())
        T, U, V = pts.t.to_numpy() - tc, loc[:, 0], loc[:, 1]
        rc, rw = rim_in_frame(i, fc)
        alive = np.ones(len(T), bool)
        for _round in range(2):
            idx = np.where(alive)[0]
            if len(idx) < MIN_FRAMES:
                break
            m = ransac_flight(T[idx], U[idx], V[idx], rw)
            if m is None:
                _why[i]["no ball arc fits (ball seen in too few frames, or the points don't form an arc)"] += 1
                break
            alive[idx[m["inl"]]] = False
            m["inl"] = np.isin(np.arange(len(T)), idx[m["inl"]])
            ev = evaluate_flight(m, T, U, V, rc, rw)
            if isinstance(ev, str):
                _why[i][ev] += 1
                continue
            _why[i]["accepted as a shot"] += 1
            f_rel, pid_ = find_release(m, fc, tc, ev["t_first"])
            t_rel = None if f_rel is None else f_rel / FPS
            catch_t, dribble = (None, None) if pid_ is None else possession(pid_, t_rel)
            ARC_PTS[(int(i), round(float(tc + ev["tcr"]), 2))] = pts[m["inl"]][["frame", "x", "y", "w", "h", "conf"]].to_numpy().tolist()
            events.append(dict(t=t_rel, t_cross=tc + ev["tcr"], rim=i, made=ev["made"], conf=ev["conf"], dx_rw=round(ev["dx"], 2), below=ev["below"], rise=ev["rise"],
                               frames_seen=ev["nf"], shooter_pid=pid_, catch_t=None if dribble else catch_t,
                               shot_type=("unknown" if dribble is None else "off the dribble" if dribble else "catch and shoot"),
                               possession_s=None if catch_t is None else round(t_rel - catch_t, 2)))

events.sort(key=lambda e: e["t_cross"])
kept = []
for e in events:                                    # one shot can be found twice: keep the better-seen one
    if kept and e["rim"] == kept[-1]["rim"] and e["t_cross"] - kept[-1]["t_cross"] < 1.0:
        if e["frames_seen"] > kept[-1]["frames_seen"]:
            kept[-1] = e
        continue
    kept.append(e)
auto_shots = pd.DataFrame(kept)
print("What happened near each basket:")
for i in _one_rim:
    side = "left" if RIMS[i].get("hoop", 0) == 0 else "right"
    print(f"  {side} basket:", dict(_why[i]) or "the ball never came near it")
if len(auto_shots) == 0:
    _bd = pd.DataFrame(ball_dets)
    print("---- Why no shots were found ----")
    print(f"Ball detections: {len(ball_dets)} in {_bd.frame.nunique() if len(_bd) else 0} of {n_proc} frames.")
    print(f"Clip length processed: {(END_FRAME - START_FRAME) / FPS:.0f} s. A 60 s window of a real game often holds only 1 to 3 shots, so set MAX_SECONDS higher (180 to 300) or START_SECONDS near a possession at the basket.")
    print("Rim carried into the first/last frame (pixels):", [tuple(np.round(rim_in_frame(r, f)[0], 0)) for r in range(len(RIMS)) for f in (min(mats), max(mats))])
    print("Look at the court-check pictures in step 4: if the green circles are not on the real hoops at every time, the shot finder cannot work.")
    print("Fix: in the click picker (step 2b) click court points and the rim at a later time too (for example 20 s, 40 s, 60 s), then rerun from step 2c.")
    raise RuntimeError("No shots were found. Usually the ball was seen too rarely (see the ball line in step 3), the rim points are off at that time, or the window had no shot near the hoop.")
auto_shots.insert(0, "sid", range(1, len(auto_shots) + 1))
n_noshooter = int(auto_shots.shooter_pid.isna().sum())
if len(auto_shots) and globals().get("LEARNED"):
    if LEARNED.get("made") is not None and {"dx_rw", "below", "rise"} <= set(auto_shots.columns):
        _X = np.c_[auto_shots.dx_rw.abs().fillna(9), (auto_shots.below.fillna(0) > 0), (auto_shots.rise.fillna(0) > 0)].astype(float)
        auto_shots["made"] = LEARNED["made"].predict(_X).astype(bool)
    if LEARNED.get("catch_max_s") is not None and "possession_s" in auto_shots.columns:
        _ps = auto_shots.possession_s
        auto_shots.loc[_ps.notna(), "shot_type"] = np.where(_ps[_ps.notna()] <= LEARNED["catch_max_s"], "catch and shoot", "off the dribble")
    print("Used what past reviews taught it:", ", ".join(k for k, v in LEARNED.items() if v is not None and k != "open_ft") or "nothing yet")
print(f"Found {len(auto_shots)} shots: {int(auto_shots.made.sum())} look like makes, {int((~auto_shots.made).sum())} like misses; "
      f"{int((auto_shots.conf == 'low').sum())} are low confidence; {n_noshooter} with no shooter identified.")
auto_shots
