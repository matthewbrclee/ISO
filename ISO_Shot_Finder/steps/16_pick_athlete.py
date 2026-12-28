# Notebook cell 40, copied as-is for reading. Cells share global variables, so this file does not run alone.

ATHLETE_NAME = "Athlete"     # used in titles and on the report
ATHLETE_NUMBER = "21"        # his jersey number, as text
ATHLETE_TEAM = "A"           # "A" or "B": the team rows in step 5 (A = TEAM_A_COLOR). None = look on both teams
ADD_LOOKALIKES = True        # also take pieces with no readable number that look like him
FIXES, ADD_SHOTS = {}, []    # kept for older cells; nothing to type here any more
import collections, base64
ATHLETE_AUTO_OK = False
ATHLETE_PIDS, ATHLETE_STRONG = [], []
_tix = {"A": 0, "B": 1}
_teams = [_tix[str(ATHLETE_TEAM).upper()]] if ATHLETE_TEAM else [0, 1]
_num = globals().get("PID_NUMBER", {})
_frames_of = tracks.groupby("pid").frame.apply(lambda s: set(s.astype(int))).to_dict()
_n_of = tracks.groupby("pid").size().to_dict()
if ATHLETE_NUMBER:
    strong = [p for p, n in _num.items() if n == str(ATHLETE_NUMBER) and cluster_of_pid.get(p) in _teams and p in _frames_of]
    # a number read on both teams: keep the team where it shows up most
    if len({cluster_of_pid[p] for p in strong}) > 1:
        best_t = max(_teams, key=lambda c: sum(_n_of.get(p, 0) for p in strong if cluster_of_pid[p] == c))
        strong = [p for p in strong if cluster_of_pid[p] == best_t]
    # two number pieces on court at the same time = one of them is a misread: keep the bigger
    strong.sort(key=lambda p: -_n_of.get(p, 0))
    kept = []
    for p in strong:
        if all(len(_frames_of[p] & _frames_of[q]) <= 2 for q in kept):
            kept.append(p)
    ATHLETE_STRONG = kept
    ATHLETE_PIDS = list(kept)
if ATHLETE_PIDS and ADD_LOOKALIKES and globals().get("PID_FP"):
    team_ = cluster_of_pid[ATHLETE_PIDS[0]]
    me = np.mean([PID_FP[p] for p in ATHLETE_PIDS if p in PID_FP], axis=0) if any(p in PID_FP for p in ATHLETE_PIDS) else None
    if me is not None:
        me = me / (np.linalg.norm(me) + 1e-9)
        used = set().union(*[_frames_of[p] for p in ATHLETE_PIDS])
        # Teammates seen on court at the same time as him are certainly not him. A piece is taken only if it
        # looks more like him than like every one of them of similar height, and its own height agrees.
        _h = tracks.groupby("pid").h_ft.median().to_dict() if "h_ft" in tracks.columns else {}
        my_h = np.nanmedian([_h.get(p, np.nan) for p in ATHLETE_PIDS]) if _h else np.nan
        margin = max(0.002, 0.25 * (FP_SAME_TH - FP_DIFF_MED))
        for _round in range(3):
            notme = [q for q in PID_FP if cluster_of_pid.get(q) == team_ and q not in ATHLETE_PIDS
                     and len(_frames_of.get(q, set()) & used) > 5]
            added = False
            for p, f in sorted(PID_FP.items(), key=lambda kv: -float(kv[1] @ me)):
                if p in ATHLETE_PIDS or p in notme or cluster_of_pid.get(p) != team_ or _n_of.get(p, 0) < 6:
                    continue
                if (_num.get(p) and _num[p] != str(ATHLETE_NUMBER)) or len(_frames_of[p] & used) > 2:
                    continue
                if my_h == my_h and _h.get(p, np.nan) == _h.get(p, np.nan) and abs(_h[p] - my_h) > 0.4:
                    continue
                s_me = float(f @ me)
                hp = _h.get(p, np.nan)
                rivals = [q for q in notme if not (hp == hp and _h.get(q, np.nan) == _h.get(q, np.nan) and abs(_h[q] - hp) > 0.4)]
                s_other = max([float(f @ PID_FP[q]) for q in rivals] or [-1.0])
                if s_me >= FP_DIFF_MED and s_me - s_other >= margin:
                    ATHLETE_PIDS.append(p); used |= _frames_of[p]; added = True
            if not added:
                break
ATHLETE_AUTO_OK = bool(ATHLETE_PIDS)
_AUTO_PIDS_SAVED = list(ATHLETE_PIDS)
if ATHLETE_AUTO_OK:
    mine = auto_shots[auto_shots.shooter_pid.isin(ATHLETE_PIDS)] if len(auto_shots) else auto_shots
    secs = sum(_n_of.get(p, 0) for p in ATHLETE_PIDS) * STRIDE / FPS
    print(f"{ATHLETE_NAME} #{ATHLETE_NUMBER}: {len(ATHLETE_STRONG)} piece(s) by number + {len(ATHLETE_PIDS) - len(ATHLETE_STRONG)} by look "
          f"= about {secs / 60:.1f} min of court time, {len(mine)} shots found.")
    from IPython.display import HTML, display
    ims = []
    for p in ATHLETE_PIDS:
        for c in (globals().get("PID_CROPS", {}).get(p) or [])[:3]:
            ok_, b = cv2.imencode(".jpg", cv2.resize(c, (50, 100)), [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok_:
                tag = "#" + str(ATHLETE_NUMBER) if p in ATHLETE_STRONG else "look"
                ims.append(f'<div style="text-align:center;font:10px sans-serif"><img src="data:image/jpeg;base64,{base64.b64encode(b).decode()}"><br>{p} {tag}</div>')
    display(HTML('<div style="display:flex;flex-wrap:wrap;gap:3px;background:#fff;padding:6px">' + "".join(ims[:60]) + "</div>"))
    print("If every picture is him, go on. If some are someone else, set SHOW_CARDS = True in step 7b and click only his cards.")
    if len(mine) == 0:
        print("No shots credited to him yet. If he did shoot, his other pieces weren't recognized: in step 7b set SHOW_CARDS = True and click them.")
else:
    mine = auto_shots.iloc[0:0]
    print(f"Couldn't find #{ATHLETE_NUMBER} on team {ATHLETE_TEAM or 'A or B'} "
          f"(numbers read: {sorted(set(_num.values()), key=lambda s: int(s)) if _num else 'none'}). Run step 7b and click his cards.")
