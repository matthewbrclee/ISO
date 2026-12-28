# Notebook cell 11, copied as-is for reading. Cells share global variables, so this file does not run alone.

# ======================= camera model =======================
# A game camera sits on a fixed tripod: its position never changes, it only pans, tilts and zooms.
# So every frame is described by 4 numbers (3 for direction, 1 for zoom) plus ONE camera position shared by the whole clip.
# This can't produce a squashed or skewed court the way a free-form 8-number map can.
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as _Rot

_PPX, _PPY = W / 2.0, H / 2.0

def _K(f):
    return np.array([[f, 0, _PPX], [0, f, _PPY], [0, 0, 1.0]])

def cam_R(p):
    return _Rot.from_rotvec(np.asarray(p[:3], float)).as_matrix()

def cam_floorH(p, C=None):
    """court feet (x, y) on the floor -> picture pixels"""
    C = CAM_C if C is None else C
    R = cam_R(p)
    return _K(np.exp(p[3])) @ np.column_stack([R[:, 0], R[:, 1], -R @ C])

def cam_project(p, P3, C=None):
    """Nx3 points (x, y, internal height) -> pixels. Use height = CAM_UP * feet above the floor."""
    C = CAM_C if C is None else C
    q = (np.atleast_2d(P3) - C) @ cam_R(p).T @ _K(np.exp(p[3])).T
    return q[:, :2] / q[:, 2:3]

def cam_mat(p):
    """picture pixels -> court feet (the matrix the rest of the notebook uses)"""
    return np.linalg.inv(cam_floorH(p))

def _decompose(Hf):
    """court->pixel floor matrix -> (rotvec, log focal, camera position) or None"""
    T = np.array([[1, 0, -_PPX], [0, 1, -_PPY], [0, 0, 1.0]])
    h = T @ Hf
    h1, h2 = h[:, 0], h[:, 1]
    den = h1[2] * h2[2]
    if abs(den) < 1e-15:
        return None
    f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / den
    if not f2 > 0:
        return None
    f = float(np.sqrt(f2))
    A = np.linalg.inv(_K(f)) @ Hf
    lam = 2.0 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
    if (A @ np.array([47.0, 25.0, 1.0]))[2] * lam < 0:
        lam = -lam                                   # the court must be in front of the camera
    r1, r2, t = A[:, 0] * lam, A[:, 1] * lam, A[:, 2] * lam
    Rm = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(Rm)
    Rm = U @ Vt
    if np.linalg.det(Rm) < 0:
        return None
    C = -Rm.T @ t
    return np.r_[_Rot.from_matrix(Rm).as_rotvec(), np.log(f)], C

if not PICKS:
    raise RuntimeError("No clicks found. Run the picker cell above, click some points, then run this cell. "
                       "If you did click, open 'Backup' under the picture, copy the text, and set PICKS = json.loads(that text in quotes).")

MAX_MEAN_ERR_FT, MAX_ERR_FT = 1.5, 3.5

def hmap(Mx, pts):
    """Apply a 3x3 matrix to Nx2 points."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[pts, np.ones(len(pts))] @ np.asarray(Mx, float).T
    return q[:, :2] / q[:, 2:3]

def _fit_frame(sec, pts):
    cp = [(p["name"], p["u"], p["v"]) for p in pts if p["name"] in COURT_LM]
    if len(cp) < 4:
        return None, [f"only {len(cp)} court point(s); need at least 4"]
    names = [c[0] for c in cp]
    pix = np.float32([[c[1], c[2]] for c in cp])
    ct = np.float32([[COURT_LM[n][1], COURT_LM[n][2]] for n in names])
    notes = []
    sv = np.linalg.svd(ct - ct.mean(0), compute_uv=False)
    if sv[1] < 0.15 * sv[0] or sv[1] < 3:
        return None, ["points almost on one line: used only together with the other frames"]
    span = ct.max(0) - ct.min(0)
    if len(cp) == 4:
        Hm, _ = cv2.findHomography(pix, ct, 0)
        notes.append("exactly 4 points: this can't be checked against itself. Add 2 more if you can.")
    else:
        Hm, _ = cv2.findHomography(pix, ct, 0)          # plain least squares first, so errors are visible
    if Hm is None:
        raise RuntimeError(f"t={sec}s: could not compute a court map from those points. Check for a mis-click.")
    err = np.hypot(*(hmap(Hm, pix) - ct).T)
    if len(cp) >= 5:
        worst = int(np.argmax(err))
        if err.mean() > MAX_MEAN_ERR_FT or err.max() > MAX_ERR_FT:
            # try dropping the worst point once: a single bad click is the common failure
            keep = [i for i in range(len(cp)) if i != worst]
            if len(keep) >= 4:
                H2, _ = cv2.findHomography(pix[keep], ct[keep], 0)
                e2 = np.hypot(*(hmap(H2, pix[keep]) - ct[keep]).T)
                if H2 is not None and e2.mean() <= MAX_MEAN_ERR_FT and e2.max() <= MAX_ERR_FT:
                    raise RuntimeError(f"t={sec}s: the click for '{COURT_LM[names[worst]][0]}' disagrees with the others by "
                                       f"{err[worst]:.1f} ft. Re-click that point (or clear it) in the picker, then rerun this cell.")
            raise RuntimeError(f"t={sec}s: your clicks disagree with each other (average error {err.mean():.1f} ft, worst "
                               f"{err.max():.1f} ft at '{COURT_LM[names[worst]][0]}'). Usually a point is on the wrong spot or two "
                               "names were swapped (near/far, left/right). Fix it in the picker and rerun.")
    # sanity of the mapped frame
    ctr = hmap(Hm, [[W / 2, H / 2]])[0]
    diag = np.hypot(*(hmap(Hm, [[W, H]])[0] - hmap(Hm, [[0, 0]])[0]))
    if not (-30 < ctr[0] < 125 and -25 < ctr[1] < 75):
        raise RuntimeError(f"t={sec}s: the picture center maps to ({ctr[0]:.0f}, {ctr[1]:.0f}) ft, far off the court. "
                           "A near/far or left/right label is probably swapped.")
    if span[0] < 22 and span[1] < 22:
        notes.append(f"your points cover only {span[0]:.0f} x {span[1]:.0f} ft of court. Fine for anchoring this moment, but positions far away "
                     "from them will be rough until a later frame (with a lane or rim in view) re-anchors it.")
    return (Hm, float(err.mean()), float(err.max()), len(cp), ctr), notes

picks = sorted(PICKS, key=lambda p: p["sec"])
fitted = []
for p in picks:
    res, notes = _fit_frame(p["sec"], p["pts"])
    if res is not None:
        fitted.append((p["sec"], res, notes))
    else:
        for n in notes:
            print(f"t={p['sec']}s: no map on its own ({n}); its points still help the camera fit")
if not fitted:
    raise RuntimeError("No frame has 4 or more court points. Click at least 4 court spots (lane corners, free-throw line ends, "
                       "center circle) on one frame, then rerun.")

# the tracking window starts at the first calibrated frame
first_sec = fitted[0][0]
if abs(first_sec - START_SECONDS) > 1e-6:
    print(f"Moving START_SECONDS from {START_SECONDS} to {first_sec}: that is the first frame with a court map.")
START_SECONDS = first_sec
START_FRAME = int(round(START_SECONDS * FPS))
END_FRAME = min(NFRAMES, START_FRAME + int(MAX_SECONDS * FPS))

CALIBS, RIMS = [], []
print("Court map quality (average / worst disagreement between your clicks, in feet):")
for sec, (Hm, em, ex, n, ctr), notes in fitted:
    f = snap_frame(sec)
    if f > END_FRAME:
        print(f"  t={sec}s is beyond the processed part of the clip (MAX_SECONDS), ignored.")
        continue
    CALIBS.append((f, Hm))
    print(f"  t={sec:6.1f}s: {n} points, {em:.2f} / {ex:.2f} ft   picture center = ({ctr[0]:.0f}, {ctr[1]:.0f}) ft")
    for t_ in notes:
        print(f"      note: {t_}")
CALIBS.sort(key=lambda c: c[0])

for p in picks:
    d = {q["name"]: (q["u"], q["v"]) for q in p["pts"]}
    if "RIM_LEFT" in d and "RIM_RIGHT" in d:
        lx, rx = d["RIM_LEFT"][0], d["RIM_RIGHT"][0]
        if rx <= lx:
            raise RuntimeError(f"t={p['sec']}s: rim 'right edge' is left of 'left edge'. Re-click them.")
        if START_FRAME <= snap_frame(p["sec"]) <= END_FRAME:
            RIMS.append(dict(sec=p["sec"], left=d["RIM_LEFT"], right=d["RIM_RIGHT"]))
    elif "RIM_LEFT" in d or "RIM_RIGHT" in d:
        print(f"t={p['sec']}s: only one rim edge clicked there, ignored. Click both.")
if not RIMS:
    print("\nNOTE: no rim clicked yet. That's fine for checking the court now, but you must add one before tracking (step 3 will stop until you do).")
    print("To add it: in the picker above, use the Frame dropdown to switch to a frame where a rim is visible (do NOT rerun the picker cell, that would erase your clicks),")
    print("choose 'Rim: left edge' and click it, then 'Rim: right edge' and click it. Then rerun this cell. The frame doesn't need any court points.")

# ======================= fit ONE camera to every click on every frame =======================
_obs = []
for p in picks:
    f = snap_frame(p["sec"])
    if not (START_FRAME <= f <= END_FRAME):
        continue
    for q in p["pts"]:
        if q["name"] in COURT_LM:
            lm = COURT_LM[q["name"]]
            _obs.append((f, float(lm[1]), float(lm[2]), float(q["u"]), float(q["v"]), lm[0], p["sec"]))
_inits, _Cs = {}, []
for f, Hm in CALIBS:
    d = _decompose(np.linalg.inv(Hm))
    if d is not None:
        _inits[f] = d[0]
        _Cs.append(d[1])
if not _inits:
    raise RuntimeError("Could not work out the camera from your clicks. Make sure one frame has 5 or more court points that are not all on one line.")
CAM_C = np.median(np.array(_Cs), axis=0)
_ofr = sorted({o[0] for o in _obs})
_by = {f: [o for o in _obs if o[0] == f] for f in _ofr}

def _fit_one(f, starts, C):
    o = _by[f]
    X = np.array([[a[1], a[2], 0.0] for a in o]); U = np.array([[a[3], a[4]] for a in o])
    best = None
    for s in starts:
        r = least_squares(lambda p: (cam_project(p, X, C) - U).ravel(), s, loss="soft_l1", f_scale=4.0)
        if best is None or r.cost < best.cost:
            best = r
    return best.x

_P = {}
for f in _ofr:
    if len(_by[f]) < 2:
        print(f"  frame at t={_by[f][0][6]}s has only 1 court point, not used.")
        continue
    near = sorted(_inits, key=lambda g: abs(g - f))[:3]
    _P[f] = _fit_one(f, ([_inits[f]] if f in _inits else []) + [_inits[g] for g in near], CAM_C)
_fl = sorted(_P)
CAM_UP = 1.0 if CAM_C[2] > 0 else -1.0

# rim clicks on frames that also have court points pin down the camera height
_rimobs = []
for r in RIMS:
    f = snap_frame(r["sec"])
    if f in _P:
        uv = (np.array(r["left"], float) + np.array(r["right"], float)) / 2
        d0 = [np.linalg.norm(cam_project(_P[f], [[hx, 25.0, CAM_UP * 10.0]]) - uv) for hx in (5.25, 88.75)]
        _rimobs.append((f, 5.25 if d0[0] < d0[1] else 88.75, uv))

def _resid(x):
    C = x[:3]
    out = []
    for k, f in enumerate(_fl):
        p = x[3 + 4 * k: 7 + 4 * k]
        o = _by[f]
        X = np.array([[a[1], a[2], 0.0] for a in o]); U = np.array([[a[3], a[4]] for a in o])
        out.append((cam_project(p, X, C) - U).ravel())
    for f, hx, uv in _rimobs:
        k = _fl.index(f)
        out.append(cam_project(x[3 + 4 * k: 7 + 4 * k], [[hx, 25.0, CAM_UP * 10.0]], C).ravel() - uv)
    return np.concatenate(out)

_x0 = np.r_[CAM_C, np.concatenate([_P[f] for f in _fl])]
_sol = least_squares(_resid, _x0, loss="soft_l1", f_scale=4.0, x_scale="jac", max_nfev=4000)
CAM_C = _sol.x[:3]
CAM_UP = 1.0 if CAM_C[2] > 0 else -1.0
CAM_ANCHORS = {f: _sol.x[3 + 4 * k: 7 + 4 * k] for k, f in enumerate(_fl)}

# report: how far each click is from where the fitted camera puts it
print("\nCamera fit to all your clicks together:")
_bad = []
for f in _fl:
    o = _by[f]
    X = np.array([[a[1], a[2], 0.0] for a in o]); U = np.array([[a[3], a[4]] for a in o])
    e = np.hypot(*(cam_project(CAM_ANCHORS[f], X) - U).T)
    print(f"  t={o[0][6]:6.1f}s: {len(o)} points, average {e.mean():.1f} px, worst {e.max():.1f} px")
    for a, ee in zip(o, e):
        if ee > max(8.0, 0.008 * W):
            _bad.append((a[6], a[5], ee))
for f, hx, uv in _rimobs:
    e = float(np.linalg.norm(cam_project(CAM_ANCHORS[f], [[hx, 25.0, CAM_UP * 10.0]]) - uv))
    print(f"  rim at t={f / FPS:.1f}s: {e:.1f} px from your click")
    if e > max(10.0, 0.01 * W):
        _bad.append((round(f / FPS, 1), "rim (center of the two edges)", e))
_cam_ft = np.array([CAM_C[0], CAM_C[1], CAM_C[2] * CAM_UP])
print(f"Camera position: {_cam_ft[0]:.0f} ft along the court, {-_cam_ft[1]:.0f} ft back from the near sideline, {_cam_ft[2]:.0f} ft up.")
if not (0 < _cam_ft[2] < 120) or _cam_ft[1] > 0:
    print("WARNING: that camera position is not realistic (it should be above the floor and outside the court). "
          "A near/far or left/right point name is probably swapped. Check the clicks listed below.")
if _bad:
    print("These clicks disagree with the rest (likely a mis-click or a wrong point name). Re-click them or clear them:")
    for sec_, lab_, ee in sorted(_bad, key=lambda b: -b[2]):
        print(f"   t={sec_}s  {lab_}: {ee:.0f} px off")
else:
    print("All clicks agree with one camera. Good.")
CALIBS = sorted((f, cam_mat(p)) for f, p in CAM_ANCHORS.items())

# the rim picture must have a plausible size for its place on the court (a rim is 1.5 ft across)
for r in RIMS:
    f = snap_frame(r["sec"])
    Hm = [h for ff, h in CALIBS if ff <= f]
    if Hm:
        Hm = Hm[-1]
        c = np.float32([(r["left"][0] + r["right"][0]) / 2, (r["left"][1] + r["right"][1]) / 2])
        ft_per_px = np.hypot(*(hmap(Hm, [c + [1, 0]])[0] - hmap(Hm, [c])[0]))
        wft = (r["right"][0] - r["left"][0]) * ft_per_px
        if not (0.6 < wft < 4.0):
            print(f"WARNING: at t={r['sec']}s the rim you clicked is about {wft:.1f} ft wide by the court map (a rim is 1.5 ft). "
                  "That usually means the rim edges or the court clicks are off. The check pictures will show it.")

# draw the check pictures: court lines on every calibrated frame, rim circles on rim frames
fs = [c[0] for c in CALIBS]
fig, axs = plt.subplots(int(np.ceil(len(fs) / 2)), 2, figsize=(14, 4.2 * int(np.ceil(len(fs) / 2))), squeeze=False)
for ax in axs.ravel():
    ax.axis("off")
for ax, (f, Hm) in zip(axs.ravel(), CALIBS):
    fr = draw_court_on(read_frame(f).copy(), Hm)
    for r in RIMS:
        if snap_frame(r["sec"]) == f:
            (lx, ly), (rx, ry) = r["left"], r["right"]
            cv2.circle(fr, (int((lx + rx) / 2), int((ly + ry) / 2)), int(max(4, abs(rx - lx) / 2)), (0, 255, 0), 3)
    ax.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    ax.set_title(f"t = {f / FPS:.1f}s: yellow lines must sit on the painted lines")
plt.tight_layout()
plt.show()
print(f"{len(CALIBS)} calibrated frame(s), {len(RIMS)} rim(s). If the lines are on the paint" + (", continue." if RIMS else ", now add the rim (see the note above).") + " If not, fix the clicks and rerun this cell.")
