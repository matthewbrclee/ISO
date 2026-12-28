MD_TEAMS = r'''## 5. Split players into teams, and drop referees, coaches and bench

Every time a player is seen clearly (nobody standing in front of them), the notebook reads the color of their chest, with the floor's colors removed. Each track then gets the team most of those readings agree on.

- **Tracks that switch players are split.** When two players cross, the tracker sometimes carries one ID from one player to the other. If a track's jersey color flips and stays flipped for over a second, it's cut into two tracks (the new one gets a number over 100000).
- **Referees** (gray-and-black or striped shirts), **bench and coaches** (outside the lines most of the time, seated, or barely moving) are left out.
- Each picture is labeled with its track ID and how sure the team call is (e.g. `92%`).

If the jersey colors were guessed wrong, set `TEAM_A_COLOR` and `TEAM_B_COLOR` at the top of the cell. If a person is in the wrong row, put their ID in `CLUSTER_OVERRIDE`. Then rerun the cell.'''

CODE_TEAMS = r'''if "tracks" not in globals():
    raise RuntimeError("Run the tracking cell in step 3 first.")
if "jc_white" not in tracks.columns:
    raise RuntimeError("Rerun the tracking cell (step 3): this version reads jersey colors while it tracks.")

TEAM_A_COLOR = None      # e.g. "white". None = guess. Choices: white black gray red orange yellow green blue purple pink
TEAM_B_COLOR = None      # e.g. "black"
CLUSTER_OVERRIDE = {}    # force a track: {5: 0} = team A, {7: 1} = team B, {9: -1} = ignore
IGNORE_IDS = set()       # track IDs to drop
MIN_TRACK_FRAMES = 8
MIN_ON_COURT_FRAC = 0.8  # must be inside the lines at least this share of the time (bench and coaches sit just outside)
MIN_STANDING_RATIO = 1.7 # a standing player's box is at least this much taller than wide
MIN_TRAVEL_FT = 5        # must move at least this far (coaches and bench barely move)
MIN_TEAM_SHARE = 0.6     # share of a track's readings that must agree on one team
SPLIT_MIN_S = 2.0        # a jersey color change must last this long (and be steady) before a track is split
REF_STRIPES = 3.5        # dark/light switches across the chest that mark a striped referee shirt

tracks = tracks.sort_values(["id", "frame"]).reset_index(drop=True)
if "id0" not in tracks.columns:
    tracks["id0"] = tracks.id
else:
    tracks["id"] = tracks.id0                          # rerunning this cell: start again from the tracker's IDs
_cols = ["jc_" + n for n in JC_NAMES]
_valid = (tracks.jc_n.fillna(0) >= 15) & (tracks.jc_occ == 0)

# ---- 1. the two jersey colors ----
_cnt = tracks.groupby("id").size()
if not (TEAM_A_COLOR and TEAM_B_COLOR):
    _d = tracks.loc[_valid, ["id"] + _cols].copy()
    _d["c"] = _d[_cols].idxmax(axis=1).str[3:]
    _main = _d.groupby("id").c.agg(lambda s: s.mode().iloc[0])
    _main = _main[[_cnt.get(i, 0) >= MIN_TRACK_FRAMES for i in _main.index]]
    _counts = _main[_main != "gray"].value_counts()
    print("Main jersey color per person:", _counts.to_dict())
    if len(_counts) < 2:
        raise RuntimeError("Could not find two jersey colors. Set TEAM_A_COLOR and TEAM_B_COLOR at the top of this cell.")
    TEAM_A_COLOR, TEAM_B_COLOR = _counts.index[0], _counts.index[1]
    print(f"Guessing the jerseys: team A = {TEAM_A_COLOR}, team B = {TEAM_B_COLOR}. If that's wrong, set TEAM_A_COLOR and TEAM_B_COLOR above and rerun.")
for c_ in (TEAM_A_COLOR, TEAM_B_COLOR):
    if c_ not in JC_NAMES:
        raise ValueError(f"'{c_}' is not one of {JC_NAMES}")

# ---- 2. a team vote for every clear sighting ----
_a = tracks["jc_" + TEAM_A_COLOR].fillna(0).values.copy()
_b = tracks["jc_" + TEAM_B_COLOR].fillna(0).values.copy()
_g, _k, _w = tracks.jc_gray.fillna(0).values, tracks.jc_black.fillna(0).values, tracks.jc_white.fillna(0).values
_st = tracks.jc_stripe.fillna(0).values
_gray_team = "gray" in (TEAM_A_COLOR, TEAM_B_COLOR)
if "white" in (TEAM_A_COLOR, TEAM_B_COLOR) and not _gray_team:
    _shade = np.where(_k < 0.2, _g, 0.0)                # a white jersey in shadow reads as gray
    if TEAM_A_COLOR == "white":
        _a = _a + _shade
    else:
        _b = _b + _shade
_ref = (not _gray_team) & (((_g >= 0.25) & (_k >= 0.25) & (_g >= 0.75 * _k) & (_w < 0.3)) | ((_st >= REF_STRIPES) & (_k >= 0.2) & (_w + _g >= 0.2)))
_vote = np.where(_ref, "R", np.where((_a >= 0.35) & (_a >= 1.5 * _b), "A", np.where((_b >= 0.35) & (_b >= 1.5 * _a), "B", "")))
# the shorts must not look like the other team's uniform; a light top over black pants is a referee
if "jl_white" in tracks.columns:
    _la = tracks["jl_" + TEAM_A_COLOR].fillna(-1).values
    _lb = tracks["jl_" + TEAM_B_COLOR].fillna(-1).values
    _lk = tracks["jl_black"].fillna(0).values
    _conflA = (_vote == "A") & (_lb >= 0.2) & (_lb > _la)
    _conflB = (_vote == "B") & (_la >= 0.2) & (_la > _lb)
    _light_top = (_w + _g) >= 0.35
    _refpants = (_conflA | _conflB) & _light_top & (_lk >= 0.25)
    _vote = np.where(_refpants, "R", np.where(_conflA | _conflB, "", _vote))
tracks["vote"] = np.where(_valid.values, _vote, "")

# ---- 3. split tracks whose jersey color flips (the tracker jumped from one player to another) ----
_win = max(3, int(round(FPS / STRIDE)))
_splits = {}
for tid, g in tracks[tracks.vote.isin(["A", "B"])].groupby("id"):
    if len(g) < 2 * _win:
        continue
    sm = pd.Series((g.vote == "A").astype(float).values).rolling(_win, center=True, min_periods=1).mean().values > 0.5
    tt = g.t.values
    while True:
        starts = [0] + [i for i in range(1, len(sm)) if sm[i] != sm[i - 1]]
        runs = [(s, (starts[j + 1] if j + 1 < len(starts) else len(sm)) - 1) for j, s in enumerate(starts)]
        if len(runs) < 2:
            break
        dur = [tt[e] - tt[s] for s, e in runs]
        j = int(np.argmin(dur))
        if dur[j] >= SPLIT_MIN_S:
            break
        s, e = runs[j]
        sm[s:e + 1] = ~sm[s:e + 1]                     # too short to be real: fold it into its neighbours
    if len(runs) > 1:
        raw = (g.vote == "A").values
        steady = all((e - s + 1) >= 8 and np.mean(raw[s:e + 1] == sm[s]) >= 0.8 for s, e in runs)
        if steady:
            _splits[tid] = [int(g.frame.values[s]) for s, _ in runs[1:]]
for tid, sfs in _splits.items():
    for n, f0 in enumerate(sfs, 1):
        tracks.loc[(tracks.id0 == tid) & (tracks.frame >= f0), "id"] = tid + 100000 * n
if _splits:
    # keep the pictures and the per-frame boxes in step with the new IDs
    for tid, sfs in _splits.items():
        ths, tfs = thumbs.get(tid, []), thumb_frames.get(tid, [])
        for n in range(len(sfs) + 1):
            lo = sfs[n - 1] if n else -1
            hi = sfs[n] if n < len(sfs) else 10 ** 12
            nid = tid + 100000 * n
            thumbs[nid] = [im for im, f in zip(ths, tfs) if lo <= f < hi]
            thumb_frames[nid] = [f for f in tfs if lo <= f < hi]
    for f_, nid in tracks.loc[tracks.id != tracks.id0, ["frame", "id"]].itertuples(index=False):
        old = nid % 100000
        if f_ in boxes_by_frame and old in boxes_by_frame[f_]:
            boxes_by_frame[f_][nid] = boxes_by_frame[f_].pop(old)
print(f"Split {len(_splits)} track(s) where the ID jumped between players of different teams.")

# ---- 4. one team per track, plus the filters ----
_inside = tracks.cx.between(0, 94) & tracks.cy.between(0, 50)
_G = tracks.assign(inside=_inside, ratio=(tracks.y2 - tracks.y1) / (tracks.x2 - tracks.x1).clip(lower=1)).groupby("id")
st = pd.DataFrame({
    "n": _G.size(),
    "inside": _G.inside.mean(),
    "ratio": _G.ratio.median(),
    "edge": np.minimum(np.minimum(_G.cx.median(), 94 - _G.cx.median()), np.minimum(_G.cy.median(), 50 - _G.cy.median())),
    "travel": np.hypot(_G.cx.quantile(0.9) - _G.cx.quantile(0.1), _G.cy.quantile(0.9) - _G.cy.quantile(0.1)),
    "nA": _G.vote.agg(lambda v: (v == "A").sum()), "nB": _G.vote.agg(lambda v: (v == "B").sum()),
    "nR": _G.vote.agg(lambda v: (v == "R").sum())})
st["nv"] = st.nA + st.nB + st.nR
st["share"] = np.maximum(st.nA, st.nB) / st.nv.clip(lower=1)
def _decide(r):
    if r.n < MIN_TRACK_FRAMES:
        return -1, "seen too briefly"
    if r.inside < MIN_ON_COURT_FRAC:
        return -1, "outside the lines (bench, coach)"
    if r.ratio < MIN_STANDING_RATIO:
        return -1, "seated or crouched"
    if r.travel < MIN_TRAVEL_FT and r.n >= 3 * FPS / STRIDE and r.edge < 4:
        return -1, "barely moves, at the edge (coach, bench)"
    if r.nv >= 3 and r.nR / r.nv >= 0.4:
        return -1, "referee"
    if r.nv < 3 or r.share < MIN_TEAM_SHARE:
        return -1, "jersey unclear"
    return (0 if r.nA >= r.nB else 1), ""
_dec = st.apply(_decide, axis=1)
st["team"], st["why"] = [d[0] for d in _dec], [d[1] for d in _dec]
cluster_of = {int(i): int(t) for i, t in st.team.items()}
for i in IGNORE_IDS:
    cluster_of[int(i)] = -1
cluster_of.update({int(k): int(v) for k, v in CLUSTER_OVERRIDE.items()})
tracks["cluster"] = tracks.id.map(cluster_of).fillna(-1).astype(int)
print("Left out:", st[st.team < 0].why.value_counts().to_dict())

# ---- 5. look at the result ----
def _tile(i):
    ims = thumbs.get(i, [])
    if not ims:
        return None
    im = cv2.resize(ims[len(ims) // 2], (64, 128))
    lab = f"{i}"
    sh = st.share.get(i, np.nan)
    cv2.rectangle(im, (0, 0), (63, 30), (0, 0, 0), -1)
    cv2.putText(im, lab, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    cv2.putText(im, f"{100 * sh:.0f}%" if sh == sh else "-", (2, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
_rows = [(f"TEAM A ({TEAM_A_COLOR})", 0), (f"TEAM B ({TEAM_B_COLOR})", 1), ("left out (referees, bench, unclear)", -1)]
fig, axs = plt.subplots(3, 1, figsize=(16, 8.5), squeeze=False)
for r_, (name_, t_) in enumerate(_rows):
    ids_t = sorted([i for i, tt in cluster_of.items() if tt == t_ and i in st.index], key=lambda i: -int(st.n.get(i, 0)))
    tiles = [x for x in (_tile(i) for i in ids_t[:20]) if x is not None]
    axs[r_, 0].imshow(np.hstack(tiles) if tiles else np.zeros((128, 64, 3), np.uint8))
    axs[r_, 0].axis("off")
    extra = ""
    if t_ < 0:
        extra = " | " + ", ".join(f"{k}: {v}" for k, v in st.loc[[i for i in ids_t if i in st.index]].why.value_counts().items())
    axs[r_, 0].set_title(f"{name_}: {len(ids_t)} tracks{extra}", loc="left")
plt.tight_layout()
plt.show()
print("Each picture: track ID (top) and how many of its sightings agree on its team (bottom).")
print("Anyone in the wrong row: CLUSTER_OVERRIDE = {ID: 0} for team A, {ID: 1} for team B, {ID: -1} to leave out. Then rerun this cell.")
print(tracks[tracks.on_court & (tracks.cluster >= 0)].groupby("cluster").agg(detections=("id", "size"), tracks=("id", "nunique")))'''
