JERSEY = r'''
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
'''

def apply(_t, PASS_A):
    a = "n_off_court = n_overlay = 0\n"
    assert _t.count(a) == 1
    _t = _t.replace(a, a + PASS_A + JERSEY, 1)
    s0 = _t.index("    gray = cv2.cvtColor(cv2.resize(frame, None, fx=GS, fy=GS) if GS != 1.0 else frame, cv2.COLOR_BGR2GRAY)\n    anchored = False")
    e = "    prev_gray, prev_boxes = gray, xyxy.tolist()\n"
    s1 = _t.index(e, s0) + len(e)
    _t = _t[:s0] + """    if frame_idx not in mats:
        for _ in range(STRIDE - 1):
            cap.grab()
        frame_idx += STRIDE
        continue
    Cm = mats[frame_idx]                     # from the camera model (pass 1)
""" + _t[s1:]
    o = "        lab = torso_lab(frame, x1, y1, x2, y2)\n"
    o = o if o in _t else "        lab = torso_lab(clean, x1, y1, x2, y2)\n"
    assert o in _t
    _t = _t.replace(o, o + "        jc = jersey_colors(clean, x1, y1, x2, y2, xyxy.tolist(), k)\n", 1)
    o2 = "px=(x1 + x2) / 2, py=y2, cx=cx, cy=cy, on_court=on, L=L, a=A, b=B))"
    assert o2 in _t
    _t = _t.replace(o2, "px=(x1 + x2) / 2, py=y2, cx=cx, cy=cy, on_court=on, L=L, a=A, b=B, **jc))", 1)
    o3 = "        if on and lab is not None and len(thumbs.setdefault(tid, [])) < 4 and seen[tid] % 10 == 1:\n"
    assert o3 in _t
    _t = _t.replace(o3, "        if on and lab is not None and not jc['jc_occ'] and len(thumbs.setdefault(tid, [])) < 12 and seen[tid] % 8 == 1:\n", 1)
    o4 = "                thumbs[tid].append(cv2.resize(crop, (48, 96)))\n"
    assert o4 in _t
    _t = _t.replace(o4, o4 + "                thumb_frames.setdefault(tid, []).append(frame_idx)\n", 1)
    _t = _t.replace('print(f"Court map snapped to the painted lines {n_snapped} times ({n_snap_fail} times it could not see enough lines).")\n', "", 1)
    return _t
