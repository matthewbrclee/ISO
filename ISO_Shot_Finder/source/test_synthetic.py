import os, sys, ast, time
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
os.makedirs(os.path.join(_here, "test_output"), exist_ok=True)
os.chdir(os.path.join(_here, "test_output"))
os.environ["MPLBACKEND"] = "Agg"
import numpy as np, cv2, pandas as pd
import matplotlib.pyplot as plt
import world3 as w
import build_nb3 as b

W_, H_, FPS, DUR = w.W, w.H, w.FPS, w.DUR

for kind, src in b.CELLS:
    if kind == "code" and "!pip" not in src:
        ast.parse(src)
print("all code cells parse")

# ---------------------------------------------------------------- render
SB = os.environ.get("SCOREBUG") == "1"
S7 = os.environ.get("SCORE7") == "1"
VARY = os.environ.get("VARY") == "1"
_rv = np.random.default_rng(3)
HT = {p: (float(_rv.uniform(5.7, 6.7)) if VARY else 6.2) for p in range(1, 13)}
SHOE = {p: tuple(int(c) for c in _rv.integers(30, 250, 3)) for p in range(1, 13)}
VID = ("synth3_vary.mp4" if VARY else None) or ("synth3_fast.mp4" if os.environ.get("FASTCAM") else ("synth3_sb.mp4" if SB else ("synth3_s7.mp4" if S7 else "synth3.mp4")))
SEGS = {0:"abcdef",1:"bc",2:"abged",3:"abgcd",4:"fgbc",5:"afgcd",6:"afgedc",7:"abc",8:"abcdefg",9:"abcdfg"}
def draw7(img, x, y, h, n, col=(40, 40, 235)):
    w_ = int(h * 0.55); th = max(2, h // 8)
    for k, ch in enumerate(str(n)):
        x0 = x + k * int(w_ * 1.35)
        P = dict(a=((x0, y), (x0 + w_, y)), b=((x0 + w_, y), (x0 + w_, y + h // 2)), c=((x0 + w_, y + h // 2), (x0 + w_, y + h)),
                 d=((x0, y + h), (x0 + w_, y + h)), e=((x0, y + h // 2), (x0, y + h)), f=((x0, y), (x0, y + h // 2)), g=((x0, y + h // 2), (x0 + w_, y + h // 2)))
        for s in SEGS[int(ch)]:
            (a0, a1), (b0, b1) = P[s]
            g_ = th // 2 + 1
            if a1 == b1: cv2.line(img, (a0 + g_, a1), (b0 - g_, b1), col, th)
            else: cv2.line(img, (a0, a1 + g_), (b0, b1 - g_), col, th)
SCHED = {"left": [(6.1, 2), (20.0, 1)], "right": [(18.0, 2), (29.0, 3), (39.0, 2)]}
def score_at(side, t):
    return sum(d for tt, d in SCHED[side] if t >= tt)
if not os.path.exists(VID):
    PPF = 14
    rng = np.random.default_rng(1)
    base = np.array((120, 170, 210))
    nx, ny = int(118 * PPF), int(150 * PPF)
    floor = np.full((ny, nx, 3), base, np.uint8)
    for _ in range(14000):
        x, y, r = rng.integers(0, nx), rng.integers(0, ny), rng.integers(3, 12)
        c = tuple(int(v) for v in np.clip(base + rng.integers(-35, 35, 3), 0, 255))
        cv2.circle(floor, (int(x), int(y)), int(r), c, -1)
    floor = cv2.GaussianBlur(floor, (0, 0), 1.5)
    ns0 = {"np": np, "cv2": cv2, "COURT_TYPE": "college"}
    exec("import matplotlib.pyplot as plt\n" + b.CODE_COURT, ns0)
    for ln in ns0["court_polylines"]():
        pts = (np.c_[(ln[:, 0] + 12) * PPF, (ln[:, 1] + 40) * PPF]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(floor, [pts], False, (245, 245, 245), 3)
    F = np.array([[1 / PPF, 0, -12], [0, 1 / PPF, -40], [0, 0, 1]])
    vw = cv2.VideoWriter(VID, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W_, H_))
    for f in range(int(FPS * DUR)):
        t = f / FPS
        img = cv2.warpPerspective(floor, w.floor_H(t) @ F, (W_, H_))
        # RIMDRAW: orange rim and white net at both hoops
        if os.environ.get("DECOY"):
            for _dx in (18.0, 76.0):
                _th = np.linspace(0, 2 * np.pi, 40)
                _ring = w.proj(t, np.c_[_dx + 0.75 * np.cos(_th), -3 + 0.75 * np.sin(_th), np.full(40, 4.5)])
                _low = w.proj(t, np.c_[_dx + 0.45 * np.cos(_th), -3 + 0.45 * np.sin(_th), np.full(40, 3.1)])
                if np.all(np.isfinite(_ring)):
                    _lw = max(2, int(np.ptp(_ring[:, 0]) / 10))
                    for _a in range(0, 40, 5):
                        cv2.line(img, tuple(_ring[_a].astype(int)), tuple(_low[_a].astype(int)), (235, 235, 235), max(1, _lw // 2))
                    cv2.polylines(img, [_ring.astype(np.int32).reshape(-1, 1, 2)], True, (30, 70, 225), _lw)
        for _side in ("L", "R"):
            _hx, _hy = w.HOOP[_side]
            _th = np.linspace(0, 2 * np.pi, 40)
            _ring = w.proj(t, np.c_[_hx + 0.75 * np.cos(_th), _hy + 0.75 * np.sin(_th), np.full(40, 10.0)])
            _low = w.proj(t, np.c_[_hx + 0.45 * np.cos(_th), _hy + 0.45 * np.sin(_th), np.full(40, 8.6)])
            if np.all(np.isfinite(_ring)) and _ring[:, 0].max() > -50 and _ring[:, 0].min() < W_ + 50:
                _lw = max(2, int(np.ptp(_ring[:, 0]) / 10))
                for _a in range(0, 40, 5):
                    cv2.line(img, tuple(_ring[_a].astype(int)), tuple(_low[_a].astype(int)), (235, 235, 235), max(1, _lw // 2))
                cv2.polylines(img, [_low.astype(np.int32).reshape(-1, 1, 2)], True, (235, 235, 235), max(1, _lw // 2))
                cv2.polylines(img, [_ring.astype(np.int32).reshape(-1, 1, 2)], True, (30, 70, 225), _lw)
        for pid, (xy, team) in sorted(w.players(t).items(), key=lambda kv: kv[1][0][1]):
            x1, y1, x2, y2 = w.box_for(t, xy, HT[pid])
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), w.BGR[team], -1)
            if VARY:
                cv2.rectangle(img, (int(x1), int(y2 - 0.13 * (y2 - y1))), (int(x2), int(y2)), SHOE[pid], -1)
            cv2.circle(img, (int((x1 + x2) / 2), int(y1 + 0.1 * (y2 - y1))), max(2, int((x2 - x1) * 0.35)), (140, 170, 220), -1)
        P, _ = w.ball(t)
        px = w.proj(t, [P])[0]
        cv2.circle(img, (int(px[0]), int(px[1])), max(2, int(w.ball_px_radius(t, P))), (30, 120, 255), -1)
        if S7:
            cv2.rectangle(img, (40, H_ - 120), (360, H_ - 20), (15, 15, 15), -1)
            draw7(img, 70, H_ - 100, 56, score_at('left', t))
            draw7(img, 250, H_ - 100, 56, score_at('right', t))
        if SB and t >= 6.0:
            rs = np.random.default_rng(99)
            cv2.rectangle(img, (120, H_ - 100), (760, H_ - 30), (90, 30, 120), -1)
            for k in range(60):
                x0 = 140 + int(rs.integers(0, 600)); y0 = H_ - 92 + int(rs.integers(0, 54))
                cv2.rectangle(img, (x0, y0), (x0 + int(rs.integers(3, 14)), y0 + int(rs.integers(3, 12))), (255, 255, 255), -1)
            cv2.putText(img, "BLU 0   HEI 2   1st 9:34", (150, H_ - 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        vw.write(img)
    vw.release()
print("video ready")


# ---------------------------------------------------------------- fake detectors
class A:
    def __init__(self, a): self.a = np.asarray(a)
    def cpu(self): return self
    def numpy(self): return self.a


class FBoxes:
    def __init__(self, xyxy, ids=None, conf=None):
        self.xyxy = A(np.asarray(xyxy, float).reshape(-1, 4))
        self.id = A(np.asarray(ids, float)) if ids is not None and len(ids) else None
        self.conf = A(np.asarray(conf if conf is not None else np.ones(len(xyxy)), float))
        self._n = len(xyxy)
    def __len__(self): return self._n


class FRes:
    def __init__(self, boxes): self.boxes = boxes


class FakeModel:
    def __init__(self, ns, seed=int(os.environ.get('SEED', 5))):
        self.ns, self.rng = ns, np.random.default_rng(seed)
        self.ps = float(os.environ.get('PSCALE', 1))
        self.cur = {p: p for p in range(1, 13)}
        self.next = 100
        self.gone = {p: 0 for p in range(1, 13)}
        self.burst = {p: 0 for p in range(1, 13)}
        self.log = {p: p for p in range(1, 13)}

    def track(self, frame, **kw):
        t = self.ns["frame_idx"] / FPS
        xs, ids = [], []
        for p, (xy, team) in w.players(t).items():
            bx = w.box_for(t, xy, HT[p])
            vis = 0 <= (bx[0] + bx[2]) / 2 <= W_ and 0 <= bx[3] <= H_ and (bx[3] - bx[1]) > 20
            if self.burst[p] > 0:
                self.burst[p] -= 1
                vis = False
            elif vis and self.rng.random() < 0.012:
                self.burst[p] = int(self.rng.integers(3, 26))
                vis = False
            elif vis and self.rng.random() < 0.03:
                vis = False
            if not vis:
                self.gone[p] += 1
                continue
            if self.gone[p] >= 5:
                self.cur[p] = self.next
                self.log[self.next] = p
                self.next += 1
            self.gone[p] = 0
            xs.append(np.clip(bx, [0, 0, 0, 0], [W_, H_, W_, H_]))
            ids.append(self.cur[p])
        return [FRes(FBoxes(np.array(xs, float).reshape(-1, 4), np.array(ids, float)))]

    def predict(self, frame, **kw):
        t = self.ns["frame_idx"] / FPS
        P, kind = w.ball(t)
        px = w.proj(t, [P])[0]
        prob = dict(flight=0.85, hold=0.45, dribble=0.6, pass_=0.8, fall=0.7, bounce=0.85).get(kind, 0.8)
        if kind == "pass":
            prob = 0.8
        prob *= self.ps
        boxes, conf = [], []
        def add(cx, cy, r, c):
            boxes.append([cx - r, cy - r, cx + r, cy + r]); conf.append(c)
        if 0 <= px[0] < W_ and 0 <= px[1] < H_ and self.rng.random() < prob:
            add(px[0] + self.rng.normal(0, 1.0), px[1] + self.rng.normal(0, 1.0), w.ball_px_radius(t, P), self.rng.uniform(0.3, 0.8))
        rack = np.array([70.0, 4.0, 0.4])
        rp = w.proj(t, [rack])[0]
        if 0 <= rp[0] < W_ and 0 <= rp[1] < H_ and self.rng.random() < 0.8:
            add(rp[0] + self.rng.normal(0, 0.6), rp[1] + self.rng.normal(0, 0.6), w.ball_px_radius(t, rack), 0.4)
        if self.rng.random() < 0.10:
            add(self.rng.uniform(50, W_ - 50), self.rng.uniform(50, H_ - 50), 6, 0.12)
        return [FRes(FBoxes(np.array(boxes).reshape(-1, 4), None, conf))]


# ---------------------------------------------------------------- run the notebook cells
show_n = [0]
def save_show(*a, **k):
    show_n[0] += 1
    plt.gcf().savefig(f"fig_{show_n[0]:02d}.png", dpi=55)
    plt.close("all")
plt.show = save_show

ns = {}
t0 = time.time()
code = (b.CODE_SETTINGS.replace('"my_clip.mp4"', f'"{VID}"').replace("MAX_SECONDS = 60", "MAX_SECONDS = 40"))
exec(code, ns)
ns['GAME_NAME'] = 'synth_test'
exec(b.CODE_LOAD, ns)
exec(b.CODE_COURT, ns)
exec(b.CODE_TIMELINE.replace("timeline()", "timeline(step=10)"), ns)
print("timeline ok")

import picker_cells as pc
exec(pc.CODE_PICKER, ns)
LM = ns["COURT_LM"]
by_xy = {(round(v[1]), round(v[2])): k for k, v in LM.items()}
rng2 = np.random.default_rng(2)
def clicks(t, side_filter=None):
    cand = [xy for xy in by_xy]
    P = w.proj(t, [[x, y, 0.0] for x, y in cand])
    pts = []
    for (x, y), p in zip(cand, P):
        if 25 < p[0] < W_ - 25 and 25 < p[1] < H_ - 25:
            q = p + rng2.normal(0, 1.5, 2)
            pts.append(dict(name=by_xy[(x, y)], u=float(q[0]), v=float(q[1])))
    return pts
rrng = np.random.default_rng(4)
def rim_pts(side, t):
    c = w.HOOP[side]
    lr = w.proj(t, [[c[0] - 0.75, c[1], 10.0], [c[0] + 0.75, c[1], 10.0]]) + rrng.normal(0, 1.0, (2, 2))
    return [dict(name="RIM_LEFT", u=float(lr[0][0]), v=float(lr[0][1])), dict(name="RIM_RIGHT", u=float(lr[1][0]), v=float(lr[1][1]))]
f30 = ns["snap_frame"](30.0)
SBP = [dict(name="SCORE_A_TL", u=60.0, v=float(H_ - 108)), dict(name="SCORE_A_BR", u=160.0, v=float(H_ - 36)), dict(name="SCORE_B_TL", u=240.0, v=float(H_ - 108)), dict(name="SCORE_B_BR", u=340.0, v=float(H_ - 36))] if S7 else []
PK = [dict(sec=0.0, pts=clicks(0.0) + rim_pts("R", 0.0) + SBP), dict(sec=f30 / FPS, pts=clicks(f30 / FPS) + rim_pts("L", f30 / FPS))]
print("points per frame:", [len(p["pts"]) for p in PK])
ns["PICKS"] = PK
exec(pc.CODE_FIT, ns)
print("CALIBS", len(ns["CALIBS"]), "RIMS", len(ns["RIMS"]))

fm = FakeModel(ns)
ns["model"] = fm
ns["ball_model"] = fm
ns["BALL_CLASSES"] = [32]
_ct = b.CODE_TRACK
_o = "    r = least_squares(res, p0, loss=\"soft_l1\", f_scale=1.5, x_scale=[0.01, 0.01, 0.01, 0.01])\n    return r.x"
if os.environ.get("DRIFT") == "1":
    _o = "    r = least_squares(res, p0, loss=\"soft_l1\", f_scale=1.5, x_scale=[0.01, 0.01, 0.01, 0.01])\n    return r.x"
    assert _o in _ct
    _ct = _ct.replace(_o, _o + " + np.array([0.0, 0.0, 0.0, 0.004])")
if os.environ.get("DRIFT") == "2":
    _ct = _ct.replace(_o, _o + " + np.array([0.0002, 0.0, 0.0, 0.0006])")
if os.environ.get("NOSNAP") == "1":
    _ct = _ct.replace("SNAP_TO_LINES and ((_tf", "False and ((_tf")
if os.environ.get("NORIM") == "1":
    _ct = _ct.replace("RIM_CHECK and _tf", "False and _tf")
exec(_ct, ns)
print(f"tracking took {time.time() - t0:.0f}s")
exec(b.CODE_VIEW, ns)
exec(b.CODE_HELPERS, ns)
exec(b.CODE_CHECK, ns)
tracks = ns["tracks"]

# position accuracy
errs = []
for r in tracks.itertuples():
    true_p = fm.log[r.id]
    xy = w.players(r.frame / FPS)[true_p][0]
    errs.append(np.hypot(r.cx - xy[0], r.cy - xy[1]))
tracks["err"] = errs
print("court position error (ft): mean %.2f, 95th pct %.2f" % (np.mean(errs), np.quantile(errs, 0.95)))
for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 40)]:
    s = tracks[(tracks.t >= lo) & (tracks.t < hi)].err
    print(f"   t {lo:2d}-{hi:2d}s  mean {s.mean():.2f}  95th {s.quantile(.95):.2f}")

# rim tracking accuracy
for i, (side, ts) in enumerate([("R", [0.0, 5.0, 12.0, 17.0]), ("L", [26.0, 30.0, 36.0, 39.0])]):
    for tt in ts:
        f = ns["snap_frame"](tt)
        c, wd = ns["rim_in_frame"](i, f)
        tru = w.proj(f / FPS, [[*w.HOOP[side], 10.0]])[0]
        print(f"   rim {side} t={tt:4.1f}: error {np.hypot(*(c - tru)):.1f} px (rim width {wd:.0f} px)")

if os.environ.get("SWAP"):
    T_ = ns["tracks"]
    life = T_.groupby("id").t.agg(["min", "max", "size"])
    tm = {i: w.TEAM_OF[fm.log[i]] if hasattr(w, "TEAM_OF") else None for i in life.index}
    red = {i: T_[T_.id == i].jc_red.mean() > 0.3 for i in life.index}
    X_ = Y_ = None; best = 0
    for i in life.index:
        for j in life.index:
            if i < j and red[i] != red[j]:
                lo, hi = max(life.loc[i, "min"], life.loc[j, "min"]), min(life.loc[i, "max"], life.loc[j, "max"])
                if hi - lo > best:
                    best, X_, Y_, t0_ = hi - lo, i, j, (lo + hi) / 2
    mx, my = (T_.id == X_) & (T_.t >= t0_), (T_.id == Y_) & (T_.t >= t0_)
    T_.loc[mx, "id"], T_.loc[my, "id"] = Y_, X_
    print("SWAPPED ids", X_, Y_, "at t=%.1f (overlap %.1f s)" % (t0_, best))
exec(b.CODE_TEAMS, ns)
if os.environ.get("SWAP"):
    T_ = ns["tracks"]
    for o in (X_, Y_):
        g = T_[T_.id0 == o]
        print("  id", o, "pieces:", [(int(i), round(float(gg.t.min()), 1), round(float(gg.t.max()), 1), int(ns["cluster_of"].get(int(i), -9))) for i, gg in g.groupby("id")])
if os.environ.get("DEBUG_SPLIT"):
    T_ = ns["tracks"]
    for nid in sorted(T_[T_.id != T_.id0].id.unique()):
        o = int(nid) % 100000
        g = T_[T_.id0 == o]
        print("split", o, "true", fm.log.get(o), "votes:", "".join(v if v else "." for v in g.vote.values))
        print("   ", g[["t", "jc_red", "jc_blue", "jc_black", "jc_occ"]].iloc[::6].round(2).to_string().replace(chr(10), chr(10) + "    "))
if os.environ.get("SWAPSAME"):
    T_ = ns["tracks"]
    life = T_.groupby("id").t.agg(["min", "max"])
    cl = ns["cluster_of"]
    XS = YS = None; best = 0
    for i in life.index:
        for j in life.index:
            if i < j and cl.get(int(i), -1) >= 0 and cl.get(int(i)) == cl.get(int(j)):
                lo, hi = max(life.loc[i, "min"], life.loc[j, "min"]), min(life.loc[i, "max"], life.loc[j, "max"])
                if hi - lo > 4:
                    tm_ = (lo + hi) / 2
                    pi = T_[(T_.id == i) & (abs(T_.t - tm_) < 0.4)][["cx", "cy"]].median()
                    pj = T_[(T_.id == j) & (abs(T_.t - tm_) < 0.4)][["cx", "cy"]].median()
                    dd = float(np.hypot(*(pi - pj)))
                    if dd > 12 and hi - lo > best:
                        best, XS, YS, t0s = hi - lo, i, j, tm_
    mx, my = (T_.id == XS) & (T_.t >= t0s), (T_.id == YS) & (T_.t >= t0s)
    T_.loc[mx, "id"], T_.loc[my, "id"] = YS, XS
    print("SAME-TEAM SWAP ids", XS, YS, "at t=%.1f" % t0s)
exec(b.CODE_MERGE, ns)
if os.environ.get("SWAPSAME"):
    T_ = ns["tracks"]
    for o in (XS, YS):
        g = T_[(T_.id % 1000000) == o]
        print("  id", o, "pieces after cuts:", [(int(i), round(float(gg.t.min()), 1), round(float(gg.t.max()), 1), "pid", int(gg.pid.iloc[0]), "true", fm.log.get(int(i) % 1000000)) for i, gg in g.groupby("id")])
tracks = ns["tracks"]

# merge quality
tr_true = tracks.id.map(lambda i: fm.log.get(int(i) % 100000))
pidt = tracks.assign(true=tr_true)
pur = pidt.groupby("pid").true.nunique()
print("\nplayer IDs that mix more than one real player:", int((pur > 1).sum()), "of", len(pur))
frag = pidt.groupby("true").pid.nunique()
print("player IDs per real player:", dict(frag))
print("raw track IDs per real player:", dict(pidt.groupby("true").id.nunique()))

import v46, v48
exec(v48.CODE_FINGER.replace('READ_NUMBERS_ALL = True', 'READ_NUMBERS_ALL = False'), ns)
# stand-in number reader: the athlete's number is readable on his biggest piece only
_tr0 = ns['tracks']; _pt0 = _tr0.assign(true=_tr0.id.map(lambda i: fm.log.get(int(i) % 100000)))
_c1 = _pt0[_pt0.true == 1].groupby('pid').size().sort_values(ascending=False)
ns['PID_NUMBER'] = {int(_c1.index[0]): '21'}
print('fingerprint split check: pids mixing real players after 5c:', int((_pt0.groupby('pid').true.nunique() > 1).sum()))
exec(v48.CODE_ROSTER2, ns)
_tr = ns['tracks']; _pt = _tr.assign(true=_tr.id.map(lambda i: fm.log.get(int(i) % 100000)))
_pu = _pt.groupby('pid').true.nunique()
for _c, _G in {}.items():
    for _g in _G:
        if len(_g['pids']) > 1:
            _tp = sorted({fm.log.get(int(i) % 100000) for i in _tr[_tr.pid.isin(_g['pids'])].id})
            print('  group', _c, _g['pids'], 'true', _tp, 'h', round(_g['h'], 2) if _g['h'] == _g['h'] else None)
print('AFTER ROSTER: player IDs mixing real players:', int((_pu > 1).sum()), 'of', len(_pu), '| IDs per real player:', dict(_pt.groupby('true').pid.nunique()))
exec(b.CODE_LEARN, ns)
for _r in ns['RIMS']:
    _r.pop('hoop', None)                 # simulate rerunning step 2 after step 3
ns['RIMS'] = ns['RIMS'] + [dict(ns['RIMS'][0])]   # and a second click on the same basket
exec(b.CODE_AUTO, ns)
print('RIM TEST rims per shot:', ns['auto_shots'].groupby('rim').size().to_dict(), 'shots', len(ns['auto_shots']))
print('BEFORE SCOREBOARD:'); print(ns['auto_shots'][['sid','t','t_cross','rim','made','conf','shooter_pid']].to_string())
exec(v46.CODE_SCORE, ns)
# --- clock unit test: fake a clock that stops at the first shot's release, then run the whistle step
import copy as _cp
_keep = _cp.deepcopy({k: ns.get(k) for k in ('CLOCK_SERIES', 'SB_EVENTS')}); _as0 = ns['auto_shots'].copy()
if len(_as0):
    _t1 = float(_as0.t.dropna().iloc[0]) if _as0.t.notna().any() else float(_as0.t_cross.iloc[0]) - 1
    ns['CLOCK_SERIES'] = [(t_ / 2, not (_t1 - 3 < t_ / 2 < _t1 + 2) and (t_ % 2 == 0)) for t_ in range(0, 100)]
    exec(v48.CODE_DEADBALL, ns)
    print('CLOCK TEST dropped:', ns['DEAD_SHOTS'][['sid', 'dead_note']].values.tolist(), 'kept', len(ns['auto_shots']), 'of', len(_as0))
    ns['auto_shots'] = _as0; ns['CLOCK_SERIES'] = _keep['CLOCK_SERIES']
exec(v48.CODE_DEADBALL, ns)
_key = ', '.join(f"{g['t']:.1f} {'make' if g['made'] else 'miss'}" + (' 21' if g.get('shooter', g.get('pid')) == 1 else '') for g in w.GT)
exec(v46.CODE_GRADE.replace('ANSWER_KEY = ""', f'ANSWER_KEY = "{_key}"'), ns)
exec(b.CODE_DEBUGZIP, ns)
auto = ns["auto_shots"]
print(auto.to_string())

# ---------------------------------------------------------------- compare with ground truth
pidt = ns['tracks'].assign(true=ns['tracks'].id.map(lambda i: fm.log.get(int(i) % 100000)))
def true_of_pid(p):
    s = pidt[pidt.pid == p].true
    return int(s.mode().iloc[0])

print("\nGROUND TRUTH comparison")
matched = set()
rows = []
for g in w.GT:
    cand_ = auto[(auto.rim == (0 if g["side"] == "R" else 1)) & ((auto.t_cross - (g["t"] + 0.9)).abs() < 1.5)]
    if not len(cand_):
        print(f"  t={g['t']}: NOT FOUND")
        continue
    r = cand_.iloc[(cand_.t_cross - (g["t"] + 0.9)).abs().argmin()]
    matched.add(int(r.sid))
    sh_true = None if pd.isna(r.shooter_pid) else true_of_pid(int(r.shooter_pid))
    rows.append((g["t"], g["made"], bool(r.made), r.conf, g["shooter"], sh_true, None if pd.isna(r.t) else round(r.t - g["t"], 2),
                 g["kind"], r.shot_type, g["poss"], r.possession_s, r.dx_rw))
print(pd.DataFrame(rows, columns=["t_true", "made_true", "made_auto", "conf", "shooter_true", "shooter_auto", "release_err_s",
                                  "type_true", "type_auto", "poss_true", "poss_auto", "dx_rw"]).to_string())
print("SUMMARY seed", os.environ.get("SEED", 5), "pscale", os.environ.get("PSCALE", 1), "| found", len(rows), "of 6 | made/miss right", sum(r[1] == r[2] for r in rows), "| shooter right", sum(r[4] == r[5] for r in rows), "| false", len([1 for s_ in auto.sid if int(s_) not in matched]))
print("false shots (not matched to a real one):", [int(s) for s in auto.sid if int(s) not in matched])

# ---------------------------------------------------------------- the rest of the notebook
ath_pids = sorted(int(p) for p in pidt[pidt.true == 1].pid.unique() if p in set(auto.shooter_pid.dropna().astype(int)))
print("athlete (real player 1) player IDs with shots:", ath_pids)
# v4: point at the athlete once, check the suggestions
T_ = ns["tracks"]
p1 = pidt[pidt.true == 1].pid.unique()
cnt_ = T_[T_.on_court & T_.pid.isin(p1)].groupby("pid").size().sort_values(ascending=False)
seed = int(cnt_.index[0])
team_ = "AB"[int(T_[T_.pid == seed].cluster.mode().iloc[0])]
truth = sorted(int(p) for p in cnt_.index if cnt_[p] >= 8)
exec(v48.CODE_AUTOATH.replace('ATHLETE_TEAM = "A"', f'ATHLETE_TEAM = "{team_}"'), ns)
got = sorted(ns["ATHLETE_PIDS"])
truth = sorted(int(p) for p in pidt[pidt.true == 1].pid.unique())
_trn = ns['tracks'].assign(true=ns['tracks'].id.map(lambda i: fm.log.get(int(i) % 100000)))
_gt = {int(p): int(g.true.mode().iloc[0]) for p, g in _trn.groupby('pid')}
_ns = ns
_me = _ns['PID_FP'].get(got[0]) if got else None
if _me is not None:
    _fo = _ns['tracks'].groupby('pid').frame.apply(lambda s: set(s.astype(int))).to_dict()
    _hh = _ns['tracks'].groupby('pid').h_ft.median().to_dict()
    for _p, _f in _ns['PID_FP'].items():
        if _ns['cluster_of_pid'].get(_p) == _ns['cluster_of_pid'].get(got[0]):
            print('   DBG pid', _p, 'true', _gt.get(_p), 'n', len(_fo.get(_p, [])), 'sim', round(float(_f @ _me), 4), 'overlap', len(_fo.get(_p, set()) & _fo[got[0]]), 'h', round(_hh.get(_p, float('nan')), 2))
    _nm = [q for q in _ns['PID_FP'] if _ns['cluster_of_pid'].get(q) == _ns['cluster_of_pid'].get(got[0]) and len(_fo.get(q, set()) & _fo[got[0]]) > 5 and q != got[0]]
    for _p in _ns['PID_FP']:
        if _gt.get(_p) == 1 and _p != got[0]:
            print('   DBG athlete piece', _p, 'max sim to notme', max(float(_ns['PID_FP'][_p] @ _ns['PID_FP'][q]) for q in _nm), [(q, round(float(_ns['PID_FP'][_p] @ _ns['PID_FP'][q]), 3)) for q in _nm])
    print('   DBG th', _ns['FP_DIFF_MED'], _ns['FP_SAME_TH'])
exec(b._ath, ns); print('7b chose', sorted(ns['ATHLETE_PIDS']))
print("AUTO ATHLETE chosen", got, "| true players of those:", [_gt.get(p) for p in got],
      "| athlete pids now:", sorted(p for p, t in _gt.items() if t == 1))
exec(b.CODE_ANALYZE, ns)
allf = ns["all_df"]
print(allf[["sid", "t", "shooter", "made", "conf", "shot_type", "zone", "dist_hoop_ft", "nearest_def_ft", "status", "catch_to_shot_s"]].to_string())
print("\nTrue zone / nearest defender at release:")
for g in w.GT:
    pl = w.players(g["t"])
    sp = pl[g["shooter"]][0]
    tm = pl[g["shooter"]][1]
    dmin = min(np.hypot(*(pl[k][0] - sp)) for k in range(1, 11) if pl[k][1] != tm)
    z = ns["classify_zone"](sp[0], sp[1])[0]
    print(f"  t={g['t']}: shooter {g['shooter']} zone {z}, nearest defender {dmin:.1f} ft ({'open' if dmin >= 4 else 'contested'})")
exec(b.CODE_REVIEW48, ns)
print("review cards:", len(ns["_cards"]), "| first clip bytes:", len(ns["_cards"][0]["video"]) if ns["_cards"] else 0)
# simulate a person reviewing: all looks right, except the first shot's result is flipped
rv_ = {}
for k_, c_ in enumerate(ns["_cards"]):
    auto_ = {"made": str(c_["made"]).lower(), "athlete": "true", "real": "true", "zone": c_["zone"], "status": c_["status"], "shot_type": c_["shot_type"]}
    val_ = dict(auto_)
    if k_ == 0:
        val_["made"] = "false" if auto_["made"] == "true" else "true"
    rv_[c_["sid"]] = {"reviewed": True, "auto": auto_, "value": val_}
ns["REVIEW"] = rv_
exec(b.CODE_APPLY48, ns)
exec(b.CODE_SUMMARY, ns)
exec(v48.CODE_REPORT, ns)
print('REPORT OK')
exec(b.CODE_CLIPS, ns)
exec(v46.CODE_TOCOACH, ns)
import shutil as _sh, json as _js
_sh.rmtree('ISO', ignore_errors=True)
print('ARC_PTS arcs:', len(ns.get('ARC_PTS', {})))
ns['ORIGINAL_VIDEO'] = ns['VIDEO']
exec(b.CODE_LEARN13.replace('TRAIN_NOW = "auto"', 'TRAIN_NOW = False'), ns)
if os.environ.get('TRAINTEST'):
    # fake a hand-labeled game (copy of the harvested pictures) so the test set exists, then train 1 epoch
    _L = _js.load(open(f"ISO/ball_dataset/{ns['G_ISO']}_labels.json"))
    _H = {}
    for k_, v_ in _L.items():
        nn = k_.replace(ns['G_ISO'], 'handgame'); _sh.copy(f'ISO/ball_dataset/all_images/{k_}', f'ISO/ball_dataset/all_images/{nn}')
        _H[nn] = {'ball': v_['ball']}
    _js.dump(_H, open('ISO/ball_dataset/handgame_labels.json', 'w'))
    _sh.copy('/tmp/coachtest/yolov8n.pt', 'yolov8n.pt')
    code_ = b.CODE_LEARN13.replace('TRAIN_NOW = "auto"', 'TRAIN_NOW = True').replace('LEARN_FROM_THIS_GAME = True', 'LEARN_FROM_THIS_GAME = False')
    code_ = code_.replace('epochs=60 if GPU else 25', 'epochs=1').replace('imgsz=1280 if GPU else 960', 'imgsz=320').replace('_rep = "GabrieleGiudici', 'raise RuntimeError("offline"); _rep = "GabrieleGiudici')
    exec(code_, ns)
    print('MODEL EXISTS', os.path.exists('ISO/iso_ball.pt'))
print("clips:", sorted(os.listdir("clips")))
print("csv:", os.path.exists("shots.csv"), os.path.exists("all_shots_automatic.csv"), "| total time %.0fs" % (time.time() - t0))
