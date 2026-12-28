# Notebook cell 22, copied as-is for reading. Cells share global variables, so this file does not run alone.

if "cluster" not in tracks.columns:
    raise RuntimeError("Run the teams cell (step 5) first.")

# ---- v4.4 part 1: cut tracks where the tracker jumped from one person to another ----
HEIGHT_JUMP_FT = 0.6   # the person suddenly gets this much taller or shorter, and stays that way
JUMP_FT = 9.0          # the box jumps this far across the court between two sightings under half a second apart
REF_RUN_S = 1.5        # a steady stretch of referee-looking sightings inside a player's track
SPLIT_MIN_N = 10       # sightings needed on each side of a cut

if "id_pre44" not in tracks.columns:
    tracks["id_pre44"] = tracks.id
else:
    tracks["id"] = tracks.id_pre44       # rerunning: start again from step 5's IDs

def _ppf_any(f, x, y):
    if "CAM_P" not in globals() or not CAM_P or "_camf" not in globals():
        return np.nan
    q = cam_project(CAM_P[_camf(int(f))], [[x, y, 0.0], [x, y, CAM_UP * 6.0]])
    return float(np.hypot(*(q[1] - q[0]))) / 6.0

_ok = tracks.on_court & ((tracks.jc_occ == 0) if "jc_occ" in tracks.columns else True)
tracks["h_ft"] = np.nan
_rows = tracks.index[_ok]
tracks.loc[_rows, "h_ft"] = [(r.y2 - r.y1) / k if (k := _ppf_any(r.frame, r.cx, r.cy)) == k and k > 0 else np.nan
                             for r in tracks.loc[_rows, ["frame", "cx", "cy", "y1", "y2"]].itertuples()]

def _cuts(g):
    """frame numbers where this track should be cut"""
    g = g.sort_values("frame")
    f, t = g.frame.values, g.t.values
    cuts = set()
    # (a) a big jump across the court in a short time
    d = np.hypot(np.diff(g.cx.values), np.diff(g.cy.values))
    dt = np.diff(t)
    for i in np.where((d > JUMP_FT) & (dt < 0.5))[0]:
        if i + 1 >= SPLIT_MIN_N // 2 and len(f) - (i + 1) >= SPLIT_MIN_N // 2:
            cuts.add(int(f[i + 1]))
    # (b) a lasting change in height
    hh = g.h_ft.values
    ok = np.isfinite(hh)
    if ok.sum() >= 2 * SPLIT_MIN_N:
        hv, fv = hh[ok], f[ok]
        best, bk = 0.0, None
        for k in range(SPLIT_MIN_N, len(hv) - SPLIT_MIN_N + 1):
            a_, b_ = hv[:k], hv[k:]
            diff = abs(np.median(a_) - np.median(b_))
            spread = max(np.median(np.abs(a_ - np.median(a_))), np.median(np.abs(b_ - np.median(b_))))
            if diff > best and diff >= HEIGHT_JUMP_FT and diff >= 2.5 * spread:
                best, bk = diff, k
        if bk is not None:
            cuts.add(int(fv[bk]))
    # (c) a steady referee stretch inside a player's track (or the other way round)
    if "vote" in g.columns:
        isref = (g.vote.values == "R").astype(float)
        has = g.vote.values != ""
        if has.sum() >= 2 * SPLIT_MIN_N:
            sm = pd.Series(np.where(has, isref, np.nan)).ffill().bfill().rolling(max(3, int(round(FPS / STRIDE))), center=True, min_periods=1).mean().values > 0.5
            ch = [i for i in range(1, len(sm)) if sm[i] != sm[i - 1]]
            edges = [0] + ch + [len(sm)]
            runs = [(edges[j], edges[j + 1] - 1) for j in range(len(edges) - 1)]
            if len(runs) > 1 and all(t[e] - t[s_] >= REF_RUN_S for s_, e in runs):
                cuts |= {int(f[i]) for i in ch}
    return sorted(cuts)

_n_cut, _new = 0, {}
for tid, g in tracks.groupby("id"):
    cs = _cuts(g)
    if not cs:
        continue
    _n_cut += 1
    for n, f0 in enumerate(cs, 1):
        tracks.loc[(tracks.id == tid) & (tracks.frame >= f0) & ((tracks.frame < cs[n]) if n < len(cs) else True), "id"] = int(tid) + 1000000 * n
    _new[int(tid)] = cs
for tid, cs in _new.items():   # keep the pictures and boxes in step with the new IDs
    ths, tfs = thumbs.get(tid, []), thumb_frames.get(tid, [])
    for n in range(len(cs) + 1):
        lo = cs[n - 1] if n else -1
        hi = cs[n] if n < len(cs) else 10 ** 12
        nid = tid + 1000000 * n
        thumbs[nid] = [im for im, f_ in zip(ths, tfs) if lo <= f_ < hi]
        thumb_frames[nid] = [f_ for f_ in tfs if lo <= f_ < hi]
for f_, nid in tracks.loc[tracks.id != tracks.id_pre44, ["frame", "id"]].itertuples(index=False):
    old = int(nid) % 1000000
    if f_ in boxes_by_frame and old in boxes_by_frame[f_]:
        boxes_by_frame[f_][int(nid)] = boxes_by_frame[f_].pop(old)
print(f"Cut {_n_cut} track(s) where the tracker jumped to another person (sudden height change, a jump across the court, or a referee in a player's track).")

# ---- part 2: join broken tracks (stricter than before) ----
GAP_MAX_S = 2.5       # longest gap (seconds) it will bridge between two tracks
V_MAX_FTS = 12.0      # fastest plausible speed for the first second of a gap, feet per second
V_LONG_FTS = 3.0      # beyond one second the allowed movement grows slowly: a long gap needs a nearby match
SLACK_FT = 4.0        # allowance for position error

info = {}
for tid, g in tracks.groupby("id"):
    g = g.sort_values("frame")
    oc_ = g[g.on_court]
    if len(oc_) < 2:
        continue
    info[int(tid)] = dict(f0=int(g.frame.iloc[0]), f1=int(g.frame.iloc[-1]), cl=int(g.cluster.mode().iloc[0]),
                          sx=float(oc_.cx.iloc[:3].median()), sy=float(oc_.cy.iloc[:3].median()),
                          ex=float(oc_.cx.iloc[-3:].median()), ey=float(oc_.cy.iloc[-3:].median()),
                          lab=g[["L", "a", "b"]].median().to_numpy(dtype=float), h=float(g.h_ft.median()) if g.h_ft.notna().sum() >= 3 else np.nan)
succ = {a: [] for a in info}
pred = {b: [] for b in info}
for a, A in info.items():
    if A["cl"] < 0:
        continue
    for b, B in info.items():
        if a == b or B["cl"] != A["cl"]:
            continue
        gap = (B["f0"] - A["f1"]) / FPS
        if gap <= 0 or gap > GAP_MAX_S:
            continue
        dist = float(np.hypot(B["sx"] - A["ex"], B["sy"] - A["ey"]))
        if A["h"] == A["h"] and B["h"] == B["h"] and abs(A["h"] - B["h"]) > HEIGHT_JUMP_FT:
            continue      # clearly a different-sized person
        if dist > SLACK_FT + V_MAX_FTS * min(gap, 1.0) + V_LONG_FTS * max(0.0, gap - 1.0):
            continue
        cost = dist + 3.0 * gap + 0.15 * float(np.nan_to_num(np.linalg.norm(A["lab"] - B["lab"])))
        succ[a].append((cost, b))
        pred[b].append((cost, a))

def clear_winner(lst):
    lst = sorted(lst)
    return len(lst) < 2 or lst[1][0] >= 1.3 * lst[0][0] + 1.0

parent = {int(i): int(i) for i in tracks.id.unique()}
def root(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i

members = {i: [i] for i in parent}
def disjoint(ra, rb):
    return all(info[x]["f1"] < info[y]["f0"] or info[y]["f1"] < info[x]["f0"]
               for x in members[ra] if x in info for y in members[rb] if y in info)

n_links = 0
for a in sorted(succ, key=lambda i: info[i]["f0"]):
    if not succ[a]:
        continue
    cs = sorted(succ[a])
    b = cs[0][1]
    cp = sorted(pred[b])
    if cp[0][1] != a or not clear_winner(cs) or not clear_winner(cp):
        continue
    ra, rb = root(a), root(b)
    if ra == rb or not disjoint(ra, rb):
        continue
    parent[rb] = ra
    members[ra] += members.pop(rb)
    n_links += 1

first_frame = tracks.groupby("id").frame.min()
order = sorted(members, key=lambda r: min(first_frame[m] for m in members[r]))
pid_of = {}
for k, r in enumerate(order, start=1):
    for m in members[r]:
        pid_of[m] = k
tracks["pid"] = tracks.id.map(pid_of).astype(int)
cluster_of_pid = tracks.groupby("pid").cluster.agg(lambda s: int(s.mode().iloc[0])).to_dict()

boxes_by_frame_pid = {}
for r in tracks[["frame", "pid", "x1", "y1", "x2", "y2"]].itertuples(index=False):
    boxes_by_frame_pid.setdefault(int(r.frame), {}).setdefault(int(r.pid), (r.x1, r.y1, r.x2, r.y2))

print(f"{tracks.id.nunique()} tracks joined into {tracks.pid.nunique()} player IDs ({n_links} joins)")
print("Players on each team, longest-seen first (a team has 5 on the floor at a time, so more than 8 or so means broken tracks that could not be joined):")
cnt_pid = tracks[tracks.on_court].groupby("pid").size()
for c in sorted(set(cluster_of_pid.values())):
    ids_c = [p for p, cc in cluster_of_pid.items() if cc == c and p in cnt_pid.index]
    print(f"  group {c}: {len(ids_c)} player IDs")
