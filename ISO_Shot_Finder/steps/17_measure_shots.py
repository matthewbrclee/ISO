# Notebook cell 44, copied as-is for reading. Cells share global variables, so this file does not run alone.

if not globals().get("ATHLETE_PIDS"):
    raise RuntimeError("Finish step 7 first: put your athlete's ID(s) in ATHLETE_SEED and rerun that cell.")
WINDOW = 1              # average positions over +-1 processed frame around the release
DEFENSE_GROUP = None    # None = automatic (largest group that is not the shooter's team)

if "mine" not in globals():
    raise RuntimeError("Pick your athlete first (step 7).")

group_counts = tracks[tracks.on_court & (tracks.cluster >= 0)].groupby("cluster").size()

def analyze_shot(s):
    f0 = snap_frame(s["t"])
    frames = [f0 + k * STRIDE for k in range(-WINDOW, WINDOW + 1)]
    sub = tracks[tracks.frame.isin(frames) & tracks.on_court]
    out = dict(sid=s["sid"], t=round(s["t"], 2), shooter=s["shooter"], made=bool(s["made"]), conf=s["conf"], src=s["src"],
               shot_type=s["shot_type"], rim=s["rim"])
    sh_ = sub[sub.pid == s["shooter"]]
    if sh_.empty:
        return {**out, "status": "shooter not tracked at release"}
    team = int(sh_.cluster.iloc[0])
    if team < 0:
        return {**out, "status": "shooter is in an ignored group"}
    sx, sy = float(sh_.cx.median()), float(sh_.cy.median())
    zone, dist, hx, hy = classify_zone(sx, sy)
    pts_sb = s.get("pts")
    if pts_sb == 3 and "3" not in zone:            # the scoreboard says three: trust it over the feet
        zone = "Corner 3" if hx <= 14 else ("Top 3" if abs(hy - 25) <= 9 else "Wing 3")
    elif pts_sb == 2 and "3" in zone:
        zone = "Mid-range"
    if DEFENSE_GROUP is not None:
        dg = DEFENSE_GROUP
    else:
        cands = group_counts.drop(labels=[team], errors="ignore")
        dg = int(cands.idxmax()) if len(cands) else None
    d = sub[(sub.cluster == dg) & (sub.pid != s["shooter"])] if dg is not None else sub.iloc[0:0]
    pos = d.groupby("pid")[["cx", "cy"]].median()
    dists = np.hypot(pos.cx - sx, pos.cy - sy) if len(pos) else pd.Series(dtype=float)
    px, py = float(sh_.px.median()), float(sh_.py.median())
    edge = px < 0.06 * W or px > 0.94 * W or py > 0.97 * H
    nearest = float(dists.min()) if len(dists) else None
    if nearest is None:
        status = "unknown"
    elif nearest < OPEN_FT:
        status = "contested"
    elif edge:
        status = "unknown"
    else:
        status = "open"
    catch = s.get("catch_t")
    return {**out, "team": team, "zone": zone, "dist_hoop_ft": round(dist, 1), "x_ft": round(hx, 1), "y_ft": round(hy, 1),
            "nearest_def_ft": None if nearest is None else round(nearest, 1),
            "defender_id": None if nearest is None else int(dists.idxmin()),
            "defenders_seen": int(len(dists)), "edge": bool(edge), "status": status,
            "catch_to_shot_s": None if catch is None else round(s["t"] - catch, 2)}

pool = []
for r in auto_shots.itertuples():
    fx = FIXES.get(r.sid, {})
    if fx.get("drop") or pd.isna(r.shooter_pid) or pd.isna(r.t) or getattr(r, "shot_kind", "field goal") == "free throw":
        continue
    _pt = getattr(r, "sb_points", np.nan)
    pool.append(dict(sid=int(r.sid), t=float(r.t), shooter=int(fx.get("shooter", r.shooter_pid)), made=bool(fx.get("made", r.made)),
                     catch_t=None if pd.isna(r.catch_t) else float(r.catch_t), conf=r.conf, shot_type=r.shot_type, rim=int(r.rim),
                     src="fixed" if fx else ("scoreboard" if "scoreboard" in str(getattr(r, "src_note", "")) else "auto"),
                     pts=None if pd.isna(_pt) or fx.get("made") is False else int(_pt)))
for k, a in enumerate(ADD_SHOTS):
    pool.append(dict(sid=1000 + k, t=float(a["t"]), shooter=int(a["pid"]), made=bool(a["made"]), catch_t=a.get("catch_t"),
                     conf="manual", shot_type="unknown", rim=0, src="manual"))
all_df = pd.DataFrame([analyze_shot(s) for s in pool])
all_df["is_athlete"] = all_df.shooter.isin(ATHLETE_PIDS)
shots_df = all_df[all_df.is_athlete].reset_index(drop=True)
print(f"Measured {len(all_df)} shots in total, {len(shots_df)} by {ATHLETE_NAME}.")
shots_df
