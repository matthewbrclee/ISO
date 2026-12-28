RIM_LOOP = r'''
    if RIM_CHECK and _tf not in _anch:
        for _hx in (5.25, 88.75):
            _q = cam_project(_p, [[_hx, 25.0, CAM_UP * 10.0], [_hx - 0.75, 25.0, CAM_UP * 10.0], [_hx + 0.75, 25.0, CAM_UP * 10.0]])
            _wp = float(np.hypot(*(_q[2] - _q[1])))
            if -_wp < _q[0, 0] < W + _wp and -_wp < _q[0, 1] < H + _wp and _wp > 6:
                _rm = find_rim(_fr, _q[0], _wp)
                if _rm is not None:
                    _rim_meas.append((_tf, _hx, _rm[0], _rm[1], _wp))
'''

RIM_POST = r'''
# ---- use every rim we found as a checkpoint: turn the camera slightly so the rim lands where it really is ----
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
_corr = {}
for f_, hx_, u_, v_, wp_ in _rim_meas:
    if f_ in CAM_P:
        rv = _rim_rotation(CAM_P[f_], hx_, u_, v_)
        if np.linalg.norm(rv) * np.exp(CAM_P[f_][3]) < 4 * wp_ + 40:       # more than ~4 rim widths off: not trusted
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
'''
