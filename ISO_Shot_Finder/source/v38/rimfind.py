RIMFIND = r'''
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
'''
