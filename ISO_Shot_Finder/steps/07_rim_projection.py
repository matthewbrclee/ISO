# Notebook cell 16, copied as-is for reading. Cells share global variables, so this file does not run alone.

if "mats" not in globals():
    raise RuntimeError("Run the tracking cell in step 3 first.")

Hinv0 = np.linalg.inv(CALIBS[0][1])
_Ginv = {}

def hmap(Mx, pts):
    """Apply a 3x3 matrix to Nx2 points."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[pts, np.ones(len(pts))] @ Mx.T
    return q[:, :2] / q[:, 2:3]

def G_of(f):
    """Matrix taking pixels of processed frame f to 'reference' pixels (the first calibration picture)."""
    return Hinv0 @ mats[f]

def Ginv_of(f):
    if f not in _Ginv:
        _Ginv[f] = np.linalg.inv(G_of(f))
    return _Ginv[f]

RIM_REF = []
for r in RIMS:
    f = snap_frame(r["sec"])
    if f not in mats:
        raise ValueError(f"The rim time {r['sec']}s is outside the processed part of the clip.")
    RIM_REF.append(hmap(G_of(f), [r["left"], r["right"]]))

# ---- the rim is 10 ft ABOVE the floor, so it does not move on screen like the painted lines do when the camera pans or zooms.
# So instead of dragging the clicked pixels along, the rim is placed at its known spot (5.25 ft from the baseline, middle of the
# court, 10 ft up) and projected into each frame using the camera's position, worked out from the court map of that frame.
RIM_HEIGHT_FT, RIM_DIAM_FT = 10.0, 1.5
HOOP_XY = {0: (5.25, 25.0), 1: (88.75, 25.0)}          # left basket, right basket (court feet)
_CX, _CY = W / 2.0, H / 2.0

def _focal_from_homography(Hf):
    """Focal length (pixels) from one floor-to-picture matrix: the two floor directions must be at right angles."""
    T = np.array([[1, 0, -_CX], [0, 1, -_CY], [0, 0, 1.0]])
    h = (T @ Hf)
    h1, h2 = h[:, 0], h[:, 1]
    den = h1[2] * h2[2]
    if abs(den) < 1e-12:
        return None
    f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / den
    return float(np.sqrt(f2)) if f2 > 0 else None

_frames_sorted = sorted(mats)
_f_raw = []
for _f in _frames_sorted:
    try:
        _f_raw.append(_focal_from_homography(np.linalg.inv(mats[_f])))
    except np.linalg.LinAlgError:
        _f_raw.append(None)
_ok = np.array([v for v in _f_raw if v is not None and 0.3 * W < v < 6 * W], float)
FOCAL_DEFAULT = float(np.median(_ok)) if len(_ok) else 1.2 * W
_fv = np.array([v if (v is not None and 0.3 * W < v < 6 * W) else np.nan for v in _f_raw], float)
_win = max(5, min(61, (len(_fv) // 4) | 1))
_FOCAL = {}
for k_, f_ in enumerate(_frames_sorted):
    seg = _fv[max(0, k_ - _win // 2): k_ + _win // 2 + 1]
    seg = seg[~np.isnan(seg)]
    _FOCAL[f_] = float(np.median(seg)) if len(seg) else FOCAL_DEFAULT

def _cam_parts(f):
    """Floor-to-picture matrix, focal length, and what is needed to put a point above the floor into the picture."""
    Hf = np.linalg.inv(mats[f])
    foc = _FOCAL.get(f, FOCAL_DEFAULT)
    K = np.array([[foc, 0, _CX], [0, foc, _CY], [0, 0, 1.0]])
    A = np.linalg.inv(K) @ Hf
    if A[2, 2] < 0:
        A = -A
    n1, n2 = np.linalg.norm(A[:, 0]), np.linalg.norm(A[:, 1])
    r1, r2 = A[:, 0] / n1, A[:, 1] / n2
    r3 = np.cross(r1, r2)
    up = K @ r3 * (0.5 * (n1 + n2))                      # what one unit of height adds to the picture point, before dividing by depth
    return Hf, up

def _project(f, X, Y, Z, zsign=1.0):
    Hf, up = _cam_parts(f)
    q = Hf @ np.array([X, Y, 1.0]) + zsign * Z * up
    return q[:2] / q[2]

# fit, from the rim you clicked: which way is up (sign), and how much to trust the height (scale), and the rim's picture size
_zs, _zk, _wk = [], [], []
for i_, r in enumerate(RIMS):
    f = snap_frame(r["sec"])
    c_click = (np.array(r["left"], float) + np.array(r["right"], float)) / 2
    w_click = float(np.hypot(*(np.array(r["right"], float) - np.array(r["left"], float))))
    p0 = hmap(mats[f], [c_click])[0]
    hid = 0 if p0[0] < 47 else 1
    best = (1e18, 1.0, 1.0)
    for s_ in (1.0, -1.0):
        for k_ in np.linspace(0.4, 1.8, 57):
            e_ = np.linalg.norm(_project(f, *HOOP_XY[hid], RIM_HEIGHT_FT * k_, s_) - c_click)
            if e_ < best[0]:
                best = (e_, s_, k_)
    RIMS[i_]["hoop"] = hid
    Hf_, _u = _cam_parts(f)
    sc = np.linalg.norm(hmap(Hf_, [HOOP_XY[hid]])[0] - hmap(Hf_, [(HOOP_XY[hid][0] + 1, HOOP_XY[hid][1])])[0])
    _zs.append(best[1]); _zk.append(best[2]); _wk.append(w_click / max(1e-6, sc * RIM_DIAM_FT))
    print(f"  rim {i_ + 1} (the {'left' if hid == 0 else 'right'} basket): clicked pixel is reproduced to within {best[0]:.1f} px (rim is {w_click:.0f} px wide)")
    if best[0] > 0.6 * w_click:
        print("      WARNING: the rim click does not agree with the court map. Re-click the court points and the rim on that frame.")
ZSIGN = float(np.sign(np.median(_zs))) if _zs else 1.0
ZK = float(np.median([k for k, s in zip(_zk, _zs) if s == ZSIGN] or [1.0]))
WK = float(np.median(_wk)) if _wk else 1.0

def rim_in_frame(i, f):
    """Rim center (pixels) and rim width (pixels) in processed frame f."""
    hid = RIMS[i].get("hoop", 0)
    X, Y = HOOP_XY[hid]
    c = _project(f, X, Y, RIM_HEIGHT_FT * ZK, ZSIGN)
    Hf, _u = _cam_parts(f)
    sc = np.linalg.norm(hmap(Hf, [(X, Y)])[0] - hmap(Hf, [(X + 1, Y)])[0])
    return c, float(sc * RIM_DIAM_FT * WK)
print(f"{len(RIMS)} rim(s) set.")

# ---- with the camera model, the rim is simply the real 3D rim (10 ft up) seen through each frame's camera ----
if "CAM_P" in globals() and CAM_P:
    _cam_keys = np.array(sorted(CAM_P))
    def rim_in_frame(i, f):
        if f not in CAM_P:
            f = int(_cam_keys[np.argmin(np.abs(_cam_keys - f))])
        X, Y = HOOP_XY[RIMS[i].get("hoop", 0)]
        z = CAM_UP * RIM_HEIGHT_FT
        q = cam_project(CAM_P[f], [[X, Y, z], [X - 0.75, Y, z], [X + 0.75, Y, z]])
        return q[0], float(np.hypot(*(q[2] - q[1])))
    CAM_REF_F = int(_cam_keys[0])
    def _camf(f):
        return f if f in CAM_P else int(_cam_keys[np.argmin(np.abs(_cam_keys - f))])
    def rot_map(f_from, f_to, xy):
        # the camera never moves, it only turns and zooms: any pixel (on the floor or in the air) maps exactly between frames
        a_, b_ = CAM_P[_camf(f_from)], CAM_P[_camf(f_to)]
        Hm = _K(np.exp(b_[3])) @ cam_R(b_) @ cam_R(a_).T @ np.linalg.inv(_K(np.exp(a_[3])))
        return hmap(Hm, np.atleast_2d(xy))
