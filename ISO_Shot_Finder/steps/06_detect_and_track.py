# Notebook cell 14, copied as-is for reading. Cells share global variables, so this file does not run alone.

if "CALIBS" not in globals():
    raise RuntimeError("Run the calibration cell in step 2 first (the one that sets PIXEL_POINTS). It must finish without a red error.")
if "model" not in globals():
    raise RuntimeError("Run the model cell above first (the one with: from ultralytics import YOLO).")

# ---- tracker settings: keep IDs alive longer, and (botsort) correct for the camera pan before matching ----
import yaml
_cfg = dict(tracker_type="botsort" if TRACKER == "botsort" else "bytetrack", track_high_thresh=0.25, track_low_thresh=0.1,
            new_track_thresh=0.3, track_buffer=int(TRACK_MEMORY_FRAMES), match_thresh=0.8, fuse_score=True)
if TRACKER == "botsort":
    _cfg.update(gmc_method="sparseOptFlow", proximity_thresh=0.5, appearance_thresh=0.35 if globals().get("TRACK_REID", True) else 0.8,
                with_reid=bool(globals().get("TRACK_REID", True)), model="auto")
with open("my_tracker.yaml", "w") as _f:
    yaml.safe_dump(_cfg, _f)
if _cfg.get("with_reid"):
    try:   # quick self-test on one frame with a throwaway copy of the model
        _probe = YOLO(MODEL_NAME)
        _probe.track(read_frame(int(START_FRAME)), persist=True, tracker="my_tracker.yaml", classes=[0], verbose=False)
        del _probe
    except Exception as _e:
        print("Look-based matching (TRACK_REID) isn't supported here, using position only:", str(_e)[:120])
        _cfg.update(with_reid=False, appearance_thresh=0.8)
        with open("my_tracker.yaml", "w") as _f:
            yaml.safe_dump(_cfg, _f)
print("Tracker:", TRACKER, "| ID memory:", TRACK_MEMORY_FRAMES, "frames", "| look-based matching:", "on" if _cfg.get("with_reid") else "off")

GS = 0.5 if W > 1500 else 1.0                 # measure camera motion at half size only on very big (4K) videos
S = np.diag([GS, GS, 1.0])
S_inv = np.linalg.inv(S)

# ---- find things stuck to the screen (score bug, logos, clock) so they can't fool the camera-motion measurement ----
# A fixed overlay keeps its edges in the same screen place while the camera moves, so it looks like 'no motion'. Find those places first.
def _find_static_overlay():
    fs_ = np.linspace(START_FRAME, max(START_FRAME + 1, END_FRAME - 2), 40).astype(int)
    acc = None
    n_ = 0
    for f_ in fs_:
        try:
            g_ = cv2.cvtColor(read_frame(int(f_)), cv2.COLOR_BGR2GRAY)
        except ValueError:
            continue
        if GS != 1.0:
            g_ = cv2.resize(g_, None, fx=GS, fy=GS)
        g_ = cv2.GaussianBlur(g_, (3, 3), 0)
        e_ = (np.abs(cv2.Sobel(g_, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g_, cv2.CV_32F, 0, 1))) > 90
        e_ = cv2.dilate(e_.astype(np.uint8), np.ones((3, 3), np.uint8))
        acc = e_.astype(np.float32) if acc is None else acc + e_
        n_ += 1
    h_, w_ = acc.shape
    persist = acc / max(1, n_)
    band = np.zeros((h_, w_), bool)           # overlays live near the screen edges, not in the middle of the court
    band[int(h_ * 0.72):, :] = True
    band[: int(h_ * 0.22), :] = True
    band[:, : int(w_ * 0.12)] = True
    band[:, int(w_ * 0.88):] = True
    st = ((persist > 0.55) & band).astype(np.uint8)
    st = cv2.dilate(st, np.ones((int(21 * GS) | 1, int(21 * GS) | 1), np.uint8))
    return st

try:
    STATIC_MASK = _find_static_overlay()
    print(f"Screen overlay (score bug, logos): {100 * STATIC_MASK.mean():.1f}% of the picture is ignored when measuring camera motion")
except Exception as e_:
    STATIC_MASK = None
    print("Could not look for screen overlays:", e_)

def person_mask(shape, boxes, top_frac):
    m = np.full(shape, 255, np.uint8)
    m[: int(shape[0] * top_frac), :] = 0
    if STATIC_MASK is not None and STATIC_MASK.shape == tuple(shape):
        m[STATIC_MASK > 0] = 0
    for x1, y1, x2, y2 in boxes:
        m[max(0, int(y1 * GS) - 10): int(y2 * GS) + 10, max(0, int(x1 * GS) - 10): int(x2 * GS) + 10] = 0
    return m

def estimate_motion(prev_gray, gray, mask):
    """3x3 matrix T with (point in previous frame) = T @ (point in this frame), or None if it failed."""
    p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=1500, qualityLevel=0.01, minDistance=8, mask=mask)
    if p0 is None or len(p0) < 12:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, winSize=(31, 31), maxLevel=4)
    good = st.ravel() == 1
    if good.sum() < 12:
        return None
    a, b = p1[good].reshape(-1, 2), p0[good].reshape(-1, 2)
    T = None
    for thr, need in ((0.25, 60), (0.5, 40), (1.0, 15)):   # prefer the tightest fit that still has plenty of support: small errors pile up over a long pan
        T_, inl = cv2.findHomography(a, b, cv2.RANSAC, thr)
        if T_ is not None and inl is not None and int(inl.sum()) >= need:
            T = T_
            break
    if T is None:
        return None
    if not (0.5 < abs(np.linalg.det(T[:2, :2])) < 2.0):
        return None
    return S_inv @ T @ S

def torso_lab(clean, x1, y1, x2, y2):
    h, w = y2 - y1, x2 - x1
    ya, yb = int(y1 + 0.2 * h), int(y1 + 0.5 * h)
    xa, xb = int(x1 + 0.25 * w), int(x2 - 0.25 * w)
    crop = frame[max(0, ya):max(0, yb), max(0, xa):max(0, xb)]
    if crop.size == 0:
        return None
    return np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)


# ---- keep the court map glued to the painted lines: slow drift from adding up camera motion is pulled back every second ----
def _court_samples():
    P, T = [], []
    for ln in court_polylines():
        for a_, b_ in zip(ln[:-1], ln[1:]):
            L_ = float(np.hypot(*(b_ - a_)))
            if L_ < 1e-6:
                continue
            n_ = max(1, int(L_ / 1.0))
            for k_ in range(n_):
                P.append(a_ + (b_ - a_) * (k_ + 0.5) / n_)
                T.append((b_ - a_) / L_)
    return np.array(P, float), np.array(T, float)
_CS_P, _CS_T = _court_samples()

def _hproj(Hm, P):
    q = np.c_[P, np.ones(len(P))] @ Hm.T
    return q[:, :2] / q[:, 2:3]

def snap_court_lines(frame, Cm, boxes):
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    Hh, Ww = g.shape
    try:
        Hcur = np.linalg.inv(Cm)
    except np.linalg.LinAlgError:
        return None, 0
    P0 = _hproj(Hcur, _CS_P)
    n_in = 0
    for R in (36, 20, 12, 8, 6, 5):
        P = _hproj(Hcur, _CS_P)
        P2 = _hproj(Hcur, _CS_P + 0.5 * _CS_T)
        t = P2 - P
        tl = np.hypot(t[:, 0], t[:, 1]) + 1e-9
        t = t / tl[:, None]
        nrm = np.c_[-t[:, 1], t[:, 0]]
        lw = np.clip(0.17 * 2 * tl, 2.0, 8.0)          # painted line is 2 inches wide
        m = R + 10
        ok = (P[:, 0] > m) & (P[:, 0] < Ww - m) & (P[:, 1] > max(m, FLOOR_TOP_FRAC * Hh)) & (P[:, 1] < Hh - m) & (tl > 0.8)
        if STATIC_MASK is not None:
            ix = np.clip((P[:, 0] * GS).astype(int), 0, STATIC_MASK.shape[1] - 1)
            iy = np.clip((P[:, 1] * GS).astype(int), 0, STATIC_MASK.shape[0] - 1)
            ok &= STATIC_MASK[iy, ix] == 0
        for bx_ in boxes:
            x1, y1, x2, y2 = bx_[:4]
            ok &= ~((P[:, 0] > x1 - 6) & (P[:, 0] < x2 + 6) & (P[:, 1] > y1 - 6) & (P[:, 1] < y2 + 6))
        if ok.sum() < 40:
            return None, 0
        Pk, nk, lwk, tk = P[ok], nrm[ok], lw[ok], t[ok]
        offs = np.arange(-R, R + 1, dtype=np.float32)
        X = Pk[:, None, :] + offs[None, :, None] * nk[:, None, :]
        D = (lwk[:, None, None] * nk[:, None, :])
        def smp(Z):
            return cv2.remap(g, Z[..., 0].astype(np.float32), Z[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        rid = np.abs(smp(X) - 0.5 * (smp(X + D) + smp(X - D)))
        bi = rid.argmax(axis=1)
        bv = rid[np.arange(len(bi)), bi]
        far = np.abs(offs[None, :] - offs[bi][:, None]) > 4
        second = np.where(far, rid, 0).max(axis=1)
        good = (bv > 10) & (second < 0.8 * bv)
        if good.sum() < 30:
            return None, 0
        # fit a small correction G (picture -> picture) so each line point moves by its measured offset along its normal
        cx_, cy_, sc_ = Ww / 2.0, Hh / 2.0, 1.0 / max(Ww, Hh)
        x_ = (Pk[good, 0] - cx_) * sc_
        y_ = (Pk[good, 1] - cy_) * sc_
        nx_, ny_ = nk[good, 0], nk[good, 1]
        o_ = offs[bi[good]] * sc_
        A_ = np.c_[nx_ * x_, nx_ * y_, nx_, ny_ * x_, ny_ * y_, ny_, -(nx_ * x_ + ny_ * y_) * x_, -(nx_ * x_ + ny_ * y_) * y_]
        w_ = np.ones(len(o_))
        for _ in range(6):
            sol = np.linalg.lstsq(A_ * w_[:, None], o_ * w_, rcond=None)[0]
            r_ = np.abs(A_ @ sol - o_) / sc_
            w_ = (r_ < 3.0).astype(float) + 1e-6
        inl = r_ < 3.0
        tkg = tk[good][inl]
        ang = np.degrees(np.arctan2(tkg[:, 1], tkg[:, 0])) % 180
        dom = np.median(ang)
        diff = np.minimum(np.abs(ang - dom), 180 - np.abs(ang - dom))
        if inl.sum() < 30 or (diff > 25).sum() < 10:
            return None, 0                           # needs lines in two directions, or the fit can slide
        a_, b2_, c_, d_, e_, f_, g_, h_ = sol
        Gn = np.array([[1 + a_, b2_, c_], [d_, 1 + e_, f_], [g_, h_, 1.0]])
        Nrm = np.array([[sc_, 0, -cx_ * sc_], [0, sc_, -cy_ * sc_], [0, 0, 1.0]])
        Hcur = np.linalg.inv(Nrm) @ Gn @ Nrm @ Hcur
        n_in = int(inl.sum())
        frac_in = n_in / max(1, int(ok.sum()))
    if frac_in < SNAP_MIN_AGREE:
        return None, 0                               # too few of the visible lines agree: probably locked onto the wrong ones
    move = np.median(np.hypot(*(_hproj(Hcur, _CS_P) - P0).T))
    if move > 80:
        return None, 0                               # a big jump means it locked onto the wrong lines: keep the old map
    return np.linalg.inv(Hcur), n_in

n_snapped = n_snap_fail = 0
_snap_every = max(1, int(round(SNAP_EVERY_S * FPS / STRIDE)))
records, mats, boxes_by_frame, thumbs, seen = [], {}, {}, {}, {}
ball_dets = []
n_off_court = n_overlay = 0

# ======================= pass 1: follow the camera through the clip (pan, tilt, zoom only) =======================
if "CAM_ANCHORS" not in globals() or not CAM_ANCHORS:
    raise RuntimeError("Run the court-fit cell (step 2c) first: it works out the camera.")
_HSVB = lambda px: (px[:, 0].astype(int) // 10) * 64 + (px[:, 1].astype(int) // 32) * 8 + (px[:, 2].astype(int) // 32)

def _flow_pairs(g0, g1):
    m = None
    if STATIC_MASK is not None and STATIC_MASK.shape == g0.shape:
        m = (STATIC_MASK == 0).astype(np.uint8) * 255
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=1200, qualityLevel=0.01, minDistance=8, mask=m)
    if p0 is None or len(p0) < 20:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(31, 31), maxLevel=4)
    ok = st.ravel() == 1
    if ok.sum() < 20:
        return None
    a, b = p0[ok].reshape(-1, 2), p1[ok].reshape(-1, 2)
    Hh, inl = cv2.findHomography(a, b, cv2.RANSAC, 1.0)
    if Hh is None or inl is None or inl.sum() < 15:
        return None
    inl = inl.ravel().astype(bool)
    a, b = a[inl] / GS, b[inl] / GS
    if len(a) > 250:
        k = np.random.default_rng(0).choice(len(a), 250, replace=False)
        a, b = a[k], b[k]
    return a, b

def _fit_rot(p0, a, b):
    """new pan/tilt/zoom so that what was at pixels a (previous frame) is now at pixels b"""
    d = np.c_[a, np.ones(len(a))] @ np.linalg.inv(_K(np.exp(p0[3]))).T @ cam_R(p0)      # viewing directions in court space
    def res(p):
        q = d @ cam_R(p).T @ _K(np.exp(p[3])).T
        return (q[:, :2] / q[:, 2:3] - b).ravel()
    r = least_squares(res, p0, loss="soft_l1", f_scale=1.5, x_scale=[0.01, 0.01, 0.01, 0.01])
    return r.x

def _snap_cam(frame, p):
    """nudge pan/tilt/zoom so the court lines land on the painted lines; None if it can't be trusted"""
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    Hh, Ww = g.shape
    P0 = _hproj(cam_floorH(p), _CS_P)
    frac = 0.0
    for R in (36, 20, 12, 8, 6, 5):
        Hc_ = cam_floorH(p)
        P = _hproj(Hc_, _CS_P)
        t = _hproj(Hc_, _CS_P + 0.5 * _CS_T) - P
        tl = np.hypot(t[:, 0], t[:, 1]) + 1e-9
        t = t / tl[:, None]
        nrm = np.c_[-t[:, 1], t[:, 0]]
        lw = np.clip(0.17 * 2 * tl, 2.0, 8.0)
        m_ = R + 10
        ok = (P[:, 0] > m_) & (P[:, 0] < Ww - m_) & (P[:, 1] > m_) & (P[:, 1] < Hh - m_) & (tl > 0.8)
        if STATIC_MASK is not None:
            ix = np.clip((P[:, 0] * GS).astype(int), 0, STATIC_MASK.shape[1] - 1)
            iy = np.clip((P[:, 1] * GS).astype(int), 0, STATIC_MASK.shape[0] - 1)
            ok &= STATIC_MASK[iy, ix] == 0
        if ok.sum() < 40:
            return None
        Pk, nk, lwk, tk = P[ok], nrm[ok], lw[ok], t[ok]
        offs = np.arange(-R, R + 1, dtype=np.float32)
        X = Pk[:, None, :] + offs[None, :, None] * nk[:, None, :]
        D = lwk[:, None, None] * nk[:, None, :]
        smp = lambda Z: cv2.remap(g, Z[..., 0].astype(np.float32), Z[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        rid = np.abs(smp(X) - 0.5 * (smp(X + D) + smp(X - D)))
        bi = rid.argmax(axis=1)
        bv = rid[np.arange(len(bi)), bi]
        far = np.abs(offs[None, :] - offs[bi][:, None]) > 4
        second = np.where(far, rid, 0).max(axis=1)
        good = (bv > 10) & (second < 0.8 * bv)
        if good.sum() < 30:
            return None
        Xc = _CS_P[ok][good]
        tgt = Pk[good] + offs[bi[good]][:, None] * nk[good]
        ng = nk[good]
        def res(q):
            return np.sum((_hproj(cam_floorH(q), Xc) - tgt) * ng, axis=1)
        sol = least_squares(res, p, loss="soft_l1", f_scale=2.0, x_scale=[0.01, 0.01, 0.01, 0.01])
        r_ = np.abs(res(sol.x))
        inl = r_ < 3.0
        ang = np.degrees(np.arctan2(tk[good][inl][:, 1], tk[good][inl][:, 0])) % 180
        if inl.sum() < 30:
            return None
        dom = np.median(ang)
        diff = np.minimum(np.abs(ang - dom), 180 - np.abs(ang - dom))
        if (diff > 25).sum() < 10:
            return None
        p = sol.x
        frac = inl.sum() / max(1, int(ok.sum()))
    if frac < SNAP_MIN_AGREE:
        return None
    if np.median(np.hypot(*(_hproj(cam_floorH(p), _CS_P) - P0).T)) > 80:
        return None
    return p

# ---- find the real rim in a frame: a red-orange band with the white net hanging under it, near where the camera expects it ----
def find_rim(frame, pred_uv, pred_w, reach=3.0):
    """returns (u, v, width) in pixels, or None. Only looks near the predicted spot, and only accepts a rim-sized band with a net under it."""
    pred_w = float(np.clip(pred_w, 6, 200))
    r = int(max(12, reach * pred_w))
    x0, y0 = int(pred_uv[0]) - r, int(pred_uv[1]) - r
    x1, y1 = int(pred_uv[0]) + r, int(pred_uv[1]) + r + int(1.5 * pred_w)
    Hh, Ww = frame.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(Ww, x1), min(Hh, y1)
    if xb - xa < 10 or yb - ya < 10:
        return None
    crop = frame[ya:yb, xa:xb]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    orange = (((h <= 14) | (h >= 172)) & (s >= 110) & (v >= 90)).astype(np.uint8)
    white = ((s < 70) & (v > 150)).astype(np.uint8)
    if STATIC_MASK is not None and STATIC_MASK.shape[0] == int(round(Hh * GS)):
        sm = cv2.resize(STATIC_MASK, (Ww, Hh), interpolation=cv2.INTER_NEAREST)[ya:yb, xa:xb]
        orange[sm > 0] = 0
    orange = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(orange, 8)
    best = None
    for i in range(1, n):
        bx, by, bw, bh, area = stats[i]
        if bw < 0.3 * pred_w or bw > 3.0 * pred_w or bh > 0.9 * bw or area < 0.03 * pred_w * pred_w:
            continue
        # the net: white mesh just under the band, narrower than the band
        ny0, ny1 = by + bh, min(white.shape[0], by + bh + int(0.9 * pred_w))
        nx0, nx1 = max(0, bx - int(0.1 * bw)), min(white.shape[1], bx + bw + int(0.1 * bw))
        if ny1 - ny0 < 3:
            continue
        net = white[ny0:ny1, nx0:nx1]
        cols = net.mean(axis=0)
        if net.mean() < 0.12 or (cols > 0.2).sum() < max(4, 0.2 * pred_w):
            continue
        # a net is a mesh: white strands with gaps, not a solid white shirt or sock
        rows_tr = [int(np.sum(rw[1:] != rw[:-1])) for rw in net[:, int(0.15 * net.shape[1]): int(0.85 * net.shape[1]) + 1]]
        if net.mean() > 0.8 or np.mean(rows_tr) < 1.5:
            continue
        xs = np.where(cols > 0.2)[0]
        u = nx0 + 0.5 * (xs.min() + xs.max())              # the net hangs under the middle of the rim
        nw = xs.max() - xs.min() + 1
        if nw > 2.2 * pred_w:
            continue
        rows = np.where(lab[:, int(np.clip(u, 0, lab.shape[1] - 1))] == i)[0]
        vv = rows.mean() if len(rows) else by + bh / 2
        d = np.hypot(xa + u - pred_uv[0], ya + vv - pred_uv[1])
        score = d / max(pred_w, 1)
        if best is None or score < best[0]:
            best = (score, xa + u, ya + vv, max(nw * 1.15, 0.8 * bw))
    if best is None or best[0] > reach:
        return None
    return best[1], best[2], best[3]
def _rim_rotation(p, hx, u, v):
    K_ = _K(np.exp(p[3]))
    pr = cam_project(p, [[hx, 25.0, CAM_UP * 10.0]])[0]
    a = np.linalg.solve(K_, [pr[0], pr[1], 1.0]); a /= np.linalg.norm(a)
    b2 = np.linalg.solve(K_, [u, v, 1.0]); b2 /= np.linalg.norm(b2)
    ax = np.cross(a, b2)
    sn = np.linalg.norm(ax)
    if sn < 1e-12:
        return np.zeros(3)
    return ax / sn * np.arctan2(sn, float(np.dot(a, b2)))
_proc = list(range(START_FRAME, END_FRAME, STRIDE))
_anch = {f: p for f, p in CAM_ANCHORS.items() if START_FRAME <= f < END_FRAME}
if START_FRAME not in _anch:
    raise RuntimeError("The first processed frame has no camera fit. Rerun the court-fit cell (step 2c).")
_allf = sorted(set(_proc) | set(_anch))
CAM_P = {}
_floor_hist = np.zeros(18 * 64)
_gx, _gy = np.meshgrid(np.arange(1.0, 94.0, 2.0), np.arange(1.0, 50.0, 2.0))
_grid = np.c_[_gx.ravel(), _gy.ravel()]
n_snapped = n_snap_fail = n_cam_lost = 0
_rim_meas = []
_ratio_cal, _ratio_recent, _last_anchor_f = [], [], START_FRAME
_rim_last = {5.25: START_FRAME, 88.75: START_FRAME}
_rim_pend = {}
_cap = cv2.VideoCapture(VIDEO)
_cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
_fi, _prev_g, _p, _pending, _last_a = START_FRAME, None, None, [], START_FRAME
print("Following the camera through the clip...")
for _k, _tf in enumerate(_allf):
    while _fi < _tf:
        _cap.grab()
        _fi += 1
    ok, _fr = _cap.read()
    _fi += 1
    if not ok:
        break
    _g = cv2.cvtColor(cv2.resize(_fr, None, fx=GS, fy=GS) if GS != 1.0 else _fr, cv2.COLOR_BGR2GRAY)
    if _p is None:
        _p = _anch[_tf].copy()
    elif _prev_g is not None:
        _c = _flow_pairs(_prev_g, _g)
        if _c is None:
            n_cam_lost += 1
        else:
            _p = _fit_rot(_p, *_c)
    if RIM_CHECK and _tf not in _anch:
        for _hx in (5.25, 88.75):
            _q = cam_project(_p, [[_hx, 25.0, CAM_UP * 10.0], [_hx - 0.75, 25.0, CAM_UP * 10.0], [_hx + 0.75, 25.0, CAM_UP * 10.0]])
            _wp = float(np.hypot(*(_q[2] - _q[1])))
            if not (-_wp < _q[0, 0] < W + _wp and -_wp < _q[0, 1] < H + _wp and _wp > 6):
                continue
            _locked = _tf - _rim_last.get(_hx, -10 ** 9) <= 2 * FPS
            _rm = find_rim(_fr, _q[0], _wp, 2.0 if _locked else 3.5)   # while tracking the rim, only look right where it should be
            if _rm is None:
                if not _locked:
                    _rim_pend[_hx] = []
                continue
            if not _locked:
                # finding it again after a while: it must show up in the same spot 5 frames in a row first
                _pd = _rim_pend.setdefault(_hx, [])
                _pd.append((_rm[0] - _q[0, 0], _rm[1] - _q[0, 1]))
                del _pd[:-5]
                if len(_pd) < 5 or np.ptp(np.array(_pd), axis=0).max() > 0.5 * _wp:
                    continue
                _rim_pend[_hx] = []
            _rim_last[_hx] = _tf
            _rim_meas.append((_tf, _hx, _rm[0], _rm[1], _wp))
            _ratio = _rm[2] / _wp
            if _tf - _last_anchor_f <= 1.5 * FPS:
                _ratio_cal.append(_ratio)          # right after a clicked frame the camera is exact: learn how wide the finder reads a rim
            else:
                _ratio_recent.append((_tf, _ratio))
                _ratio_recent = [(a_, r_) for a_, r_ in _ratio_recent if _tf - a_ <= FPS]
                if len(_ratio_cal) >= 3 and len(_ratio_recent) >= 4:
                    _dz = np.log(np.median([r_ for _, r_ in _ratio_recent]) / np.median(_ratio_cal))
                    if abs(_dz) > ZOOM_FIX_AT:
                        _p = _p.copy()
                        _p[3] += float(np.clip(0.3 * _dz, -0.05, 0.05))   # the rim looks too big or small: fix the zoom
            _rv0 = _rim_rotation(_p, _hx, _rm[0], _rm[1])
            _p = np.r_[_Rot.from_matrix(_Rot.from_rotvec(0.3 * _rv0).as_matrix() @ cam_R(_p)).as_rotvec(), _p[3]]
    if _tf in _anch and _tf != START_FRAME:
        # the camera drifted by this much since the last clicked frame: spread the fix back over those frames
        _D = _Rot.from_matrix(cam_R(_anch[_tf]) @ cam_R(_p).T).as_rotvec()
        _dl = _anch[_tf][3] - _p[3]
        for _f in _pending:
            _w = (_f - _last_a) / max(1, _tf - _last_a)
            _q = CAM_P[_f]
            CAM_P[_f] = np.r_[_Rot.from_matrix(_Rot.from_rotvec(_w * _D).as_matrix() @ cam_R(_q)).as_rotvec(), _q[3] + _w * _dl]
        _pending, _last_a = [], _tf
    if _tf in _anch:
        _p = _anch[_tf].copy()
        _last_anchor_f = _tf
        _rim_last = {5.25: _tf, 88.75: _tf}           # the camera is exact here: both rims count as being tracked
        _ratio_recent = []
    else:
        if SNAP_TO_LINES and ((_tf - START_FRAME) // STRIDE) % _snap_every == 0:
            _ps = _snap_cam(_fr, _p)
            if _ps is not None:
                _p = _ps
                n_snapped += 1
            else:
                n_snap_fail += 1
        _pending.append(_tf)
    CAM_P[_tf] = _p.copy()
    if _k % max(1, int(2 * FPS / STRIDE)) == 0:          # learn the floor's colors every ~2 s
        _uv = _hproj(cam_floorH(_p), _grid)
        _in = (_uv[:, 0] >= 0) & (_uv[:, 0] < W - 1) & (_uv[:, 1] >= 0) & (_uv[:, 1] < H - 1)
        if _in.sum() > 50:
            _hsv = cv2.cvtColor(_fr, cv2.COLOR_BGR2HSV)[_uv[_in, 1].astype(int), _uv[_in, 0].astype(int)]
            _floor_hist += np.bincount(_HSVB(_hsv), minlength=18 * 64)
    _prev_g = _g
_cap.release()
mats = {f: cam_mat(CAM_P[f]) for f in _proc if f in CAM_P}
# ---- use every rim we found as a checkpoint: turn the camera slightly so the rim lands where it really is ----
_corr = {}
for f_, hx_, u_, v_, wp_ in _rim_meas:
    if f_ in CAM_P:
        rv = _rim_rotation(CAM_P[f_], hx_, u_, v_)
        if np.linalg.norm(rv) * np.exp(CAM_P[f_][3]) < 3.7 * wp_ + 10:       # more than ~4 rim widths off: not trusted
            _corr.setdefault(f_, []).append(rv)
n_rim_seen = len(_corr)
if _corr:
    _fs = np.array(sorted(_corr))
    _rv = np.array([np.mean(_corr[f], axis=0) for f in _fs])
    _k = max(1, int(round(0.5 * FPS / STRIDE)))
    _med = np.array([np.median(_rv[max(0, i - _k): i + _k + 1], axis=0) for i in range(len(_fs))])
    _keep = np.linalg.norm(_rv - _med, axis=1) * np.exp(np.array([CAM_P[f][3] for f in _fs])) < 12   # drop one-off jumps
    _fs, _rv = _fs[_keep], _med[_keep]
    # clicked frames are exact: no correction there
    _af = np.array(sorted(f for f in _anch))
    _allk = np.r_[_fs, _af]
    _allv = np.r_[_rv, np.zeros((len(_af), 3))]
    _o = np.argsort(_allk)
    _allk, _allv = _allk[_o], _allv[_o]
    _gap = RIM_HOLD_S * FPS
    for f in sorted(CAM_P):
        if f in _anch:
            continue
        j = np.searchsorted(_allk, f)
        lo = j - 1 if j > 0 else None
        hi = j if j < len(_allk) else None
        if lo is not None and hi is not None and _allk[hi] - _allk[lo] <= 2 * _gap:
            w_ = (f - _allk[lo]) / max(1, _allk[hi] - _allk[lo])
            c = (1 - w_) * _allv[lo] + w_ * _allv[hi]
        else:
            c = np.zeros(3)
            for nb in (lo, hi):
                if nb is not None:
                    fade = max(0.0, 1 - abs(f - _allk[nb]) / _gap)
                    if fade > 0:
                        c = _allv[nb] * fade
        if np.any(c):
            q = CAM_P[f]
            CAM_P[f] = np.r_[_Rot.from_matrix(_Rot.from_rotvec(c).as_matrix() @ cam_R(q)).as_rotvec(), q[3]]
    mats = {f: cam_mat(CAM_P[f]) for f in _proc if f in CAM_P}
print(f"Found the real rim in {n_rim_seen} frames and used them to correct the camera.")
# floor colors: the most common colors on the court, except plain white and black (jerseys)
_order = np.argsort(-_floor_hist)
_cum = np.cumsum(_floor_hist[_order]) / max(1.0, _floor_hist.sum())
FLOOR_BINS = np.zeros(18 * 64, bool)
FLOOR_BINS[_order[: int(np.searchsorted(_cum, 0.85)) + 1]] = True
_b_s, _b_v = (np.arange(18 * 64) // 8) % 8, np.arange(18 * 64) % 8
FLOOR_BINS[(_b_v <= 1)] = False                        # dark: black jerseys
FLOOR_BINS[(_b_s <= 1) & (_b_v >= 5)] = False          # bright and unsaturated: white jerseys
print(f"Camera followed on {len(CAM_P)} frames ({n_cam_lost} frames with no usable motion). "
      f"Snapped to the painted lines {n_snapped} times, could not {n_snap_fail} times.")

# ---- jersey color of each detection: a tight chest patch, floor colors removed, skipped if someone in front covers it ----
JC_NAMES = ["white", "black", "gray", "red", "orange", "yellow", "green", "blue", "purple", "pink"]
_JC_HUES = ((3, 345, 360), (3, 0, 12), (4, 12, 40), (5, 40, 70), (6, 70, 170), (7, 170, 255), (8, 255, 300), (9, 300, 345))
def _pix_names(hsv):
    hsv = hsv.astype(int)
    h, s, v = hsv[:, 0] * 2, hsv[:, 1], hsv[:, 2]
    out = np.full(len(hsv), 2)
    black = v < 70
    white = (~black) & (s < 45) & (v > 170)
    gray = (~black) & (~white) & (s < 60)
    out[black], out[white] = 1, 0
    col = (~black) & (~white) & (~gray)
    for i, lo, hi in _JC_HUES:
        out[col & (h >= lo) & (h < hi)] = i
    return out

def jersey_colors(img, x1, y1, x2, y2, boxes, k):
    out = {"jc_occ": 0, "jc_n": 0, "jc_stripe": 0.0}
    out.update({"jc_" + n: np.nan for n in JC_NAMES})
    out.update({"jl_" + n: np.nan for n in JC_NAMES})
    h_, w_ = y2 - y1, x2 - x1
    ty1, ty2, tx1, tx2 = y1 + 0.18 * h_, y1 + 0.45 * h_, x1 + 0.28 * w_, x2 - 0.28 * w_
    area = max(1.0, (tx2 - tx1) * (ty2 - ty1))
    for j, bb in enumerate(boxes):
        if j == k or bb[3] <= y2 - 0.05 * h_:
            continue                                     # only people in front of (or level with) this one can cover the chest
        ix = max(0.0, min(tx2, bb[2]) - max(tx1, bb[0]))
        iy = max(0.0, min(ty2, bb[3]) - max(ty1, bb[1]))
        if ix * iy > 0.15 * area:
            out["jc_occ"] = 1
            return out
    patch = img[int(max(0, ty1)):int(ty2), int(max(0, tx1)):int(tx2)]
    if patch.size < 30:
        return out
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    flat = hsv.reshape(-1, 3)
    names = _pix_names(flat[~FLOOR_BINS[_HSVB(flat)]])
    if len(names) < 15:
        return out
    for i, n in enumerate(JC_NAMES):
        out["jc_" + n] = float((names == i).mean())
    out["jc_n"] = int(len(names))
    v, s = hsv[..., 2].astype(int), hsv[..., 1].astype(int)
    lab_ = np.where(v < 80, -1, np.where((v > 140) & (s < 70), 1, 0))
    tr = []
    for row in lab_:
        sq = row[row != 0]
        tr.append(int(np.sum(sq[1:] != sq[:-1])) if len(sq) > 1 else 0)
    out["jc_stripe"] = float(np.mean(tr)) if tr else 0.0      # dark/light switches across the chest: referee stripes
    # shorts / pants: a referee in a gray shirt has black pants, a white-team player has white shorts
    lp = img[int(max(0, y1 + 0.52 * h_)):int(y1 + 0.68 * h_), int(max(0, x1 + 0.3 * w_)):int(x1 + 0.7 * w_)]
    if lp.size >= 30:
        lf = cv2.cvtColor(lp, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        ln = _pix_names(lf[~FLOOR_BINS[_HSVB(lf)]])
        if len(ln) >= 10:
            for i, n in enumerate(JC_NAMES):
                out["jl_" + n] = float((ln == i).mean())
    return out
thumb_frames = {}
import time
_t0 = _tick = time.time()
writer = cv2.VideoWriter("tracked_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS / STRIDE, (W, H))
cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
frame_idx, Hc, M, prev_gray, prev_boxes, n_lost, ci = START_FRAME, None, np.eye(3), None, [], 0, 0

while frame_idx < END_FRAME:
    ok, frame = cap.read()
    if not ok:
        break
    if time.time() - _tick > 30:
        _done = (frame_idx - START_FRAME) / max(1, END_FRAME - START_FRAME)
        _el = time.time() - _t0
        print(f"   {100 * _done:.0f}% done, about {_el / max(_done, 1e-3) * (1 - _done) / 60:.0f} min left", flush=True)
        _tick = time.time()
    res = model.track(frame, persist=True, tracker="my_tracker.yaml", classes=[0], conf=0.25,
                      imgsz=IMGSZ, device=DEVICE, half=HALF, verbose=False)[0]
    bx = res.boxes
    if bx is not None and len(bx) > 0 and bx.id is not None:
        xyxy, ids = bx.xyxy.cpu().numpy(), bx.id.cpu().numpy().astype(int)
    else:
        xyxy, ids = np.zeros((0, 4)), np.zeros(0, int)

    bres = ball_model.predict(frame, classes=BALL_CLASSES, conf=BALL_CONF, imgsz=BALL_IMGSZ, device=DEVICE, half=HALF, verbose=False)[0]
    if bres.boxes is not None and len(bres.boxes) > 0:
        bb, bc = bres.boxes.xyxy.cpu().numpy(), bres.boxes.conf.cpu().numpy()
        for k in np.argsort(-bc)[:4]:
            if (bb[k, 1] + bb[k, 3]) / 2 > 0.82 * frame.shape[0]:
                continue   # the score bar at the bottom of the screen
            ball_dets.append(dict(frame=frame_idx, t=frame_idx / FPS, x=float((bb[k, 0] + bb[k, 2]) / 2), y=float((bb[k, 1] + bb[k, 3]) / 2),
                                  w=float(bb[k, 2] - bb[k, 0]), h=float(bb[k, 3] - bb[k, 1]), conf=float(bc[k])))
    if frame_idx not in mats:
        for _ in range(STRIDE - 1):
            cap.grab()
        frame_idx += STRIDE
        continue
    Cm = mats[frame_idx]                     # from the camera model (pass 1)

    clean = frame.copy()                     # crop jerseys from this, so the green boxes never get into the pictures
    fb = {}
    if len(xyxy):
        feet = np.c_[(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]].astype(np.float32).reshape(-1, 1, 2)
        court = cv2.perspectiveTransform(feet, Cm).reshape(-1, 2)
    for k in range(len(xyxy)):
        x1, y1, x2, y2 = [float(v) for v in xyxy[k]]
        tid = int(ids[k])
        cx, cy = float(court[k][0]), float(court[k][1])
        on = (-COURT_MARGIN_FT <= cx <= 94 + COURT_MARGIN_FT) and (-COURT_MARGIN_FT <= cy <= 50 + COURT_MARGIN_FT)
        if not on:
            n_off_court += 1
            continue                         # bench, coaches, fans, cameramen: outside the court lines, not tracked
        if STATIC_MASK is not None:
            _sy1, _sy2 = int(max(0, y1) * GS), int(max(0, y2) * GS)
            _sx1, _sx2 = int(max(0, x1) * GS), int(max(0, x2) * GS)
            _pm = STATIC_MASK[_sy1:_sy2 + 1, _sx1:_sx2 + 1]
            if _pm.size and _pm.mean() > 0.25:
                n_overlay += 1
                continue                     # a 'person' found inside the score bug or a logo
        lab = torso_lab(frame, x1, y1, x2, y2)
        jc = jersey_colors(clean, x1, y1, x2, y2, xyxy.tolist(), k)
        L, A, B = (lab[0], lab[1], lab[2]) if lab is not None else (np.nan, np.nan, np.nan)
        records.append(dict(frame=frame_idx, t=frame_idx / FPS, id=tid, x1=x1, y1=y1, x2=x2, y2=y2,
                            px=(x1 + x2) / 2, py=y2, cx=cx, cy=cy, on_court=on, L=L, a=A, b=B, **jc))
        fb[tid] = (x1, y1, x2, y2)
        seen[tid] = seen.get(tid, 0) + 1
        if on and lab is not None and not jc['jc_occ'] and len(thumbs.setdefault(tid, [])) < 12 and seen[tid] % 8 == 1:
            crop = clean[int(max(0, y1)):int(y2), int(max(0, x1)):int(x2)]
            if crop.size:
                thumbs[tid].append(cv2.resize(crop, (48, 96)))
                thumb_frames.setdefault(tid, []).append(frame_idx)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
        cv2.putText(frame, str(tid), (int(x1), max(15, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
    boxes_by_frame[frame_idx] = fb
    cv2.putText(frame, f"t={frame_idx / FPS:.1f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    if SAVE_TRACKING_VIDEO:
        writer.write(frame)

    for _ in range(STRIDE - 1):
        cap.grab()
    frame_idx += STRIDE

writer.release()
cap.release()
if not records:
    raise RuntimeError("No players were detected. Check the clip, or lower conf / raise IMGSZ.")
tracks = pd.DataFrame(records)
print(f"Skipped {n_off_court} detections outside the court lines and {n_overlay} inside the score bug or logos.")

# ---- smooth each person's court path (constant-velocity Kalman smoother): removes jitter, keeps real moves ----
def _kalman_smooth(t, z, q=4.0, r=1.5):
    n = len(t)
    if n < 4:
        return z
    x = np.zeros((n, 4)); P = np.zeros((n, 4, 4)); xp = np.zeros((n, 4)); Pp = np.zeros((n, 4, 4)); Fs = np.zeros((n, 4, 4))
    x0 = np.array([z[0, 0], z[0, 1], 0, 0.0]); P0 = np.diag([r, r, 100, 100.0])
    Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0.0]]); R = np.eye(2) * r
    for k in range(n):
        if k == 0:
            xp[k], Pp[k] = x0, P0
        else:
            dt = max(1e-3, t[k] - t[k - 1])
            F = np.eye(4); F[0, 2] = F[1, 3] = dt
            Fs[k] = F
            Q = np.diag([0.25 * dt ** 4, 0.25 * dt ** 4, dt ** 2, dt ** 2]) * q
            xp[k], Pp[k] = F @ x[k - 1], F @ P[k - 1] @ F.T + Q
        K = Pp[k] @ Hm.T @ np.linalg.inv(Hm @ Pp[k] @ Hm.T + R)
        x[k] = xp[k] + K @ (z[k] - Hm @ xp[k])
        P[k] = (np.eye(4) - K @ Hm) @ Pp[k]
    xs = x.copy()
    for k in range(n - 2, -1, -1):
        C = P[k] @ Fs[k + 1].T @ np.linalg.inv(Pp[k + 1])
        xs[k] = x[k] + C @ (xs[k + 1] - xp[k + 1])
    return xs[:, :2]

tracks["cx_raw"], tracks["cy_raw"] = tracks.cx, tracks.cy
for _i, _g in tracks.groupby("id"):
    _g = _g.sort_values("t")
    _zz = _kalman_smooth(_g.t.values, _g[["cx_raw", "cy_raw"]].values.astype(float))
    tracks.loc[_g.index, "cx"], tracks.loc[_g.index, "cy"] = _zz[:, 0], _zz[:, 1]
n_proc = len(mats)
print(f"Step 3 took {(time.time() - _t0) / 60:.1f} min.")
print(f"Processed {n_proc} frames, {len(tracks)} player detections, {tracks.id.nunique()} track IDs")
print(f"Camera motion could not be measured on {n_lost} of {n_proc - 1} frames ({100 * n_lost / max(1, n_proc - 1):.0f}%)")
ball_frames = len({d["frame"] for d in ball_dets})
ball_pct = 100 * ball_frames / max(1, n_proc)
print(f"Ball seen in {ball_frames} of {n_proc} frames ({ball_pct:.0f}%), {len(ball_dets)} detections in total (some are false)")
if ball_pct < 25:
    print("WARNING: the ball was seen in under a quarter of the frames. The shot finder will miss many shots.")
    print("Try BALL_WEIGHTS (a basketball-trained model), a bigger BALL_IMGSZ, or a lower BALL_CONF in the settings.")
elif ball_pct < 60:
    print("Tip: the ball is seen less than 60% of the time. Setting STRIDE = 2 gives the shot finder more ball positions per shot (slower).")
