"""Synthetic basketball game for testing notebook v3: pinhole camera that pans and zooms, 12 people, a ball with real
physics (holds, dribbles, passes, shots, rim bounces), two hoops. Units are feet and seconds."""
import numpy as np, cv2

W, H, FPS, DUR = 1280, 720, 30, 41.0
CAMPOS = np.array([47.0, -38.0, 24.0])
HOOP = {"R": np.array([88.75, 25.0]), "L": np.array([5.25, 25.0])}
G = 16.1
SPOTS = [(22, 14), (24, 36), (13, 25), (26, 25), (10, 6)]
ATT = {"A": {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}, "B": {0: 9, 1: 8, 2: 6, 3: 7, 4: 10}}
DEF = {"A": {0: 6, 1: 7, 2: 8, 3: 9, 4: 10}, "B": {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}}
TEAM = {**{p: "red" for p in range(1, 6)}, **{p: "blue" for p in range(6, 11)}, 11: "ref", 12: "ref"}
BGR = {"red": (40, 40, 220), "blue": (220, 90, 40), "ref": (40, 40, 40)}


def smooth(x):
    return x * x * (3 - 2 * x)


def pos_phase(p, ph, t):
    role = {v: k for k, v in ATT[ph].items()}.get(p)
    att = role is not None
    if not att:
        role = {v: k for k, v in DEF[ph].items()}[p]
    dx, y = SPOTS[role]
    if ph == "A" and role == 0:                       # the athlete's spot changes during the first possession
        s = np.clip((t - 8.0) / 4.0, 0, 1)
        dx, y = 22 + (17 - 22) * s, 14 + (32 - 14) * s
    off = 0.0
    if not att:
        off = 3.0
        if ph == "A" and role == 0:
            off = 2.5 if t < 8 else 6.5
        if ph == "B" and role == 1:
            off = 5.0
    if ph == "A":
        x = 94 - dx + off
    else:
        x = dx - off
    return np.array([x + 1.0 * np.sin(0.7 * t + p), y + 1.0 * np.cos(0.5 * t + 2 * p)])


def players(t):
    out = {}
    for p in range(1, 11):
        if t <= 17:
            xy = pos_phase(p, "A", t)
        elif t >= 25:
            xy = pos_phase(p, "B", t)
        else:
            s = smooth((t - 17) / 8)
            xy = (1 - s) * pos_phase(p, "A", t) + s * pos_phase(p, "B", t)
        out[p] = (xy, TEAM[p])
    mx = np.mean([out[p][0][0] for p in range(1, 11)])
    out[11] = (np.array([mx + 6, 6.0]), "ref")
    out[12] = (np.array([mx - 6, 44.0]), "ref")
    return out


def dirh(t):
    return float(np.clip((21 - t) / 2, -1, 1))


def hand(p, t, z=4.5):
    x, y = players(t)[p][0]
    return np.array([x + 0.5 * dirh(t), y, z])


# ------------------------------------------------------------------ ball script
segs = []


def _add(kind, t0, t1, f):
    if segs:
        assert abs(segs[-1]["t1"] - t0) < 1e-6, (kind, t0, segs[-1]["t1"])
    segs.append(dict(kind=kind, t0=t0, t1=t1, f=f))


def last():
    return segs[-1]["f"](segs[-1]["t1"])


def hold(p, t0, t1, ramp=False):
    def f(t):
        z = 4.5 + (3.7 * np.clip((t - (t1 - 0.35)) / 0.35, 0, 1) if ramp else 0)
        return hand(p, t, z)
    _add("hold", t0, t1, f)


def dribble(p, t0, t1):
    _add("dribble", t0, t1, lambda t: hand(p, t, 0.45 + 3.7 * abs(np.sin(2 * np.pi * 1.5 * (t - t0) / 1.0 * 0.5))))


def pass_(p1, t0, t1):
    a = last()
    def f(t):
        s = (t - t0) / (t1 - t0)
        b = hand(p1, t1)
        q = a + (b - a) * s
        q[2] += 1.0 * 4 * s * (1 - s)
        return q
    _add("pass", t0, t1, f)


def shot(side, t_rel, T, made, off=(0.0, 0.0), reb=None, t_land=None):
    a = last()
    hc = np.array([*HOOP[side], 10.0])
    aim = hc + np.array([off[0], off[1], 0.0]) if not made else hc + np.array([0.08, 0.05, 0.0])
    vz = (10 - a[2] + G * T * T) / T
    def fl(t):
        s = (t - t_rel) / T
        u = t - t_rel
        return np.array([a[0] + (aim[0] - a[0]) * s, a[1] + (aim[1] - a[1]) * s, a[2] + vz * u - G * u * u])
    _add("flight", t_rel, t_rel + T, fl)
    tc = t_rel + T
    if made:
        uf = np.sqrt(9.55 / G)
        _add("fall", tc, tc + uf, lambda t: np.array([aim[0], aim[1], 10 - G * (t - tc) ** 2]))
    else:
        tb = t_land - tc
        tgt = hand(reb, t_land, 7.0)
        vzb = (7.0 - 10.0 + G * tb * tb) / tb
        _add("bounce", tc, t_land, lambda t: np.array([aim[0] + (tgt[0] - aim[0]) * (t - tc) / tb, aim[1] + (tgt[1] - aim[1]) * (t - tc) / tb,
                                                      10 + vzb * (t - tc) - G * (t - tc) ** 2]))


def pickup(p1, t0, t1):
    pass_(p1, t0, t1)


dribble(4, 0, 2.0)
pass_(1, 2.0, 2.6)
hold(1, 2.6, 3.4, ramp=True)
shot("R", 3.4, 1.05, True)
pickup(3, segs[-1]["t1"], 5.7)
dribble(3, 5.7, 9.1)
hold(3, 9.1, 9.5, ramp=True)
shot("R", 9.5, 0.85, False, off=(1.5, 0.0), reb=5, t_land=9.5 + 0.85 + 1.3)
hold(5, segs[-1]["t1"], 12.0)
pass_(1, 12.0, 12.6)
hold(1, 12.6, 13.2, ramp=True)
shot("R", 13.2, 1.0, False, off=(-2.0, 1.0), reb=9, t_land=13.2 + 1.0 + 1.2)
dribble(9, segs[-1]["t1"], 25.4)
pass_(7, 25.4, 26.0)
hold(7, 26.0, 27.0, ramp=True)
shot("L", 27.0, 1.15, True)
pickup(6, segs[-1]["t1"], 29.5)
dribble(6, 29.5, 33.0)
pass_(8, 33.0, 33.6)
hold(8, 33.6, 34.4, ramp=True)
shot("L", 34.4, 0.95, False, off=(-1.4, 0.0), reb=6, t_land=34.4 + 0.95 + 1.1)
hold(6, segs[-1]["t1"], 37.0)
dribble(6, 37.0, 38.1)
hold(6, 38.1, 38.5, ramp=True)
shot("L", 38.5, 0.8, True)
_add("hold", segs[-1]["t1"], DUR + 1, lambda t, p=last().copy(): p)

GT = [dict(t=3.4, shooter=1, side="R", made=True, kind="catch and shoot", poss=0.8),
      dict(t=9.5, shooter=3, side="R", made=False, kind="off the dribble", poss=None),
      dict(t=13.2, shooter=1, side="R", made=False, kind="catch and shoot", poss=0.6),
      dict(t=27.0, shooter=7, side="L", made=True, kind="catch and shoot", poss=1.0),
      dict(t=34.4, shooter=8, side="L", made=False, kind="catch and shoot", poss=0.8),
      dict(t=38.5, shooter=6, side="L", made=True, kind="off the dribble", poss=None)]


def ball(t):
    for s in segs:
        if s["t0"] <= t <= s["t1"] + 1e-9:
            return s["f"](t), s["kind"]
    return segs[-1]["f"](segs[-1]["t1"]), "hold"


_grid = np.arange(0, DUR + 1.0, 0.05)
_bx = np.array([ball(t)[0][0] for t in _grid])
_k = int(0.5 / 0.05)
_pad = np.pad(_bx, _k, mode="edge")
_sm = np.convolve(_pad, np.ones(2 * _k + 1) / (2 * _k + 1), mode="valid")


def aim_x(t):
    return float(np.clip(float(np.interp(t, _grid, _sm)) + 8.0 * dirh(t), 18.0, 76.0))


_cache = {}


def cam(t):
    key = round(t, 4)
    if key in _cache:
        return _cache[key]
    import os as _os
    if _os.environ.get("FASTCAM"):
        # broadcast-style: the camera keeps re-aiming (pans and tilts quickly) and zooms in and out
        A = np.array([aim_x(t) + 7.0 * np.sin(2 * np.pi * t / 2.6), 25.0 + 4.0 * np.sin(2 * np.pi * t / 3.7), 4.0 + 3.0 * np.sin(2 * np.pi * t / 1.9)])
    else:
        A = np.array([aim_x(t), 25.0, 4.0])
    fwd = (A - CAMPOS) / np.linalg.norm(A - CAMPOS)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    f = 1250 + 150 * t / DUR
    if _os.environ.get("FASTCAM"):
        f *= 1.0 + 0.25 * np.sin(2 * np.pi * t / 3.1)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    if len(_cache) > 4000:
        _cache.clear()
    _cache[key] = (K, R)
    return K, R


def proj(t, P):
    K, R = cam(t)
    P = np.atleast_2d(np.asarray(P, float))
    Xc = (P - CAMPOS) @ R.T
    q = Xc @ K.T
    return q[:, :2] / q[:, 2:3]


def floor_H(t):
    K, R = cam(t)
    return K @ np.column_stack([R[:, 0], R[:, 1], -R @ CAMPOS])


def box_for(t, xy, h=6.2):
    f = proj(t, [[xy[0], xy[1], 0.0]])[0]
    hd = proj(t, [[xy[0], xy[1], h]])[0]
    wpx = np.linalg.norm(proj(t, [[xy[0] + 0.8, xy[1], 3.0]])[0] - proj(t, [[xy[0] - 0.8, xy[1], 3.0]])[0])
    return np.array([f[0] - wpx / 2, hd[1], f[0] + wpx / 2, f[1]])


def ball_px_radius(t, P):
    return 0.39 * np.linalg.norm(proj(t, [P + np.array([0.5, 0, 0])])[0] - proj(t, [P - np.array([0.5, 0, 0])])[0])
