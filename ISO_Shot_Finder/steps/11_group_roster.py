# Notebook cell 26, copied as-is for reading. Cells share global variables, so this file does not run alone.

GROUP_ROSTER = True
MIN_PIECE = 6           # pieces seen fewer times than this are left alone
HANDOFF_S = 3.0         # a piece that starts this soon after another ends, nearby, gets the benefit of the doubt
import collections
if GROUP_ROSTER and globals().get("PID_FP"):
    _num = globals().get("PID_NUMBER", {})
    _h = tracks.groupby("pid").h_ft.median().to_dict() if "h_ft" in tracks.columns else {}
    remap = {}
    for c_ in (0, 1):
        T_ = tracks[tracks.on_court & (tracks.cluster == c_)]
        G = []
        for p_, g in T_.groupby("pid"):
            p_ = int(p_)
            if len(g) < MIN_PIECE or cluster_of_pid.get(p_, -1) != c_ or p_ not in PID_FP:
                continue
            gs = g.sort_values("t")
            seg = (float(gs.t.iloc[0]), float(gs.t.iloc[-1]), (float(gs.cx.iloc[0]), float(gs.cy.iloc[0])), (float(gs.cx.iloc[-1]), float(gs.cy.iloc[-1])))
            G.append(dict(pids=[p_], n=len(g), frames=set(g.frame.astype(int)), fp=PID_FP[p_] * len(FPS_OF.get(p_, [1])),
                          k=len(FPS_OF.get(p_, [1])), h=_h.get(p_, np.nan), num=_num.get(p_), segs=[seg]))
        before = T_.pid.nunique()
        def ok_pair(a, b):
            if len(a["frames"] & b["frames"]) > 2:
                return False
            if a["num"] and b["num"] and a["num"] != b["num"]:
                return False
            if a["h"] == a["h"] and b["h"] == b["h"] and abs(a["h"] - b["h"]) > 0.6:
                return False
            return True
        sim = lambda a, b: float((a["fp"] / np.linalg.norm(a["fp"])) @ (b["fp"] / np.linalg.norm(b["fp"])))
        def handoff(a, b):
            # one piece ends and the other starts moments later, close by: the tracker lost him in a crowd
            for s1 in a["segs"]:
                for s2 in b["segs"]:
                    for e, st_ in ((s1, s2), (s2, s1)):
                        gap = st_[0] - e[1]
                        if 0 <= gap <= HANDOFF_S and np.hypot(st_[2][0] - e[3][0], st_[2][1] - e[3][1]) <= 4 + 15 * gap:
                            return True
            return False
        _bonus = max(0.0, FP_SAME_TH - globals().get('FP_HAND_TH', FP_SAME_TH))   # with a hand-off, 'more alike than 80% of different pairs' is enough
        def score(a, b):
            if a["num"] and a["num"] == b["num"]:
                return 2.0
            return sim(a, b) + (_bonus if handoff(a, b) else 0.0)
        while True:
            best = {}
            for i in range(len(G)):
                for j in range(len(G)):
                    if i != j and ok_pair(G[i], G[j]):
                        s_ = score(G[i], G[j])
                        if i not in best or s_ > best[i][0]:
                            best[i] = (s_, j)
            pairs = [(s_, i, j) for i, (s_, j) in best.items() if i < j and best.get(j, (0, -1))[1] == i and s_ >= FP_SAME_TH]
            if not pairs:
                break
            used = set()
            for s_, i, j in sorted(pairs, reverse=True):
                if i in used or j in used:
                    continue
                a, b = G[i], G[j]
                G[i] = dict(pids=a["pids"] + b["pids"], n=a["n"] + b["n"], frames=a["frames"] | b["frames"], fp=a["fp"] + b["fp"], k=a["k"] + b["k"], segs=a["segs"] + b["segs"],
                            h=np.nanmean([a["h"], b["h"]]) if (a["h"] == a["h"] or b["h"] == b["h"]) else np.nan, num=a["num"] or b["num"])
                G[j] = None
                used |= {i, j}
            G = [g for g in G if g is not None]
        for grp in G:
            main = max(grp["pids"], key=lambda p: (tracks.pid == p).sum())
            for p in grp["pids"]:
                if p != main:
                    remap[p] = main
        big = sum(1 for g in G if g["n"] >= 40)
        print(f"Team {'AB'[c_]} ({TEAM_A_COLOR if c_ == 0 else TEAM_B_COLOR}): {before} player IDs -> {len(G)} players with enough film ({big} seen a lot)")
    if remap:
        tracks["pid"] = tracks.pid.map(lambda p: remap.get(int(p), int(p))).astype(int)
        cluster_of_pid = tracks.groupby("pid").cluster.agg(lambda s: int(s.mode().iloc[0])).to_dict()
        boxes_by_frame_pid = {}
        for r in tracks[["frame", "pid", "x1", "y1", "x2", "y2"]].itertuples(index=False):
            boxes_by_frame_pid.setdefault(int(r.frame), {}).setdefault(int(r.pid), (r.x1, r.y1, r.x2, r.y2))
        for p, q in remap.items():
            PID_READS[q] = PID_READS.get(q, []) + PID_READS.pop(p, [])
            PID_CROPS[q] = PID_CROPS.get(q, []) + PID_CROPS.pop(p, [])
            FPS_OF[q] = FPS_OF.get(q, []) + FPS_OF.pop(p, [])
        PID_FP = {p: (lambda m: m / (np.linalg.norm(m) + 1e-9))(np.mean(L, axis=0)) for p, L in FPS_OF.items() if len(L)}
        PID_NUMBER = {remap.get(p, p): n for p, n in PID_NUMBER.items()}
        for p_, reads in PID_READS.items():
            if reads:
                top, n = collections.Counter(reads).most_common(1)[0]
                if n >= 2 and n >= 0.5 * len(reads):
                    PID_NUMBER[p_] = top
    print(f"Joined {len(remap)} pieces. Each shot found in step 6 is now credited to the whole player.")
elif GROUP_ROSTER:
    print("No fingerprints from step 5c, so pieces are only joined by jersey number.")
