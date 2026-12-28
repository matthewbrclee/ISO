PASS_A = r'''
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
'''
