# Notebook cell 5, copied as-is for reading. Cells share global variables, so this file does not run alone.

HOOP_X = 5.25     # hoop center, feet from the baseline

def lane_points(side):
    """Court coordinates (feet) of the 4 lane corners under one hoop, in click order."""
    base, ft = (0.0, 19.0) if side == "left" else (94.0, 75.0)
    return [(base, 19.0), (base, 31.0), (ft, 19.0), (ft, 31.0)]

_COURTS = {   # 3-point arc radius, corner-3 distance from the hoop, lane width (feet)
    "high school": (19.75, 19.75, 12.0), "college": (22.15, 21.65, 12.0), "nba": (23.75, 22.0, 16.0), "fiba": (22.15, 21.65, 16.08)}
_ct = globals().get("COURT_TYPE", None)
if _ct is not None:
    if _ct not in _COURTS:
        raise ValueError(f"COURT_TYPE must be one of {list(_COURTS)}")
    THREE_PT_FT, CORNER_3_FT, LANE_W_FT = _COURTS[_ct]
else:
    THREE_PT_FT = globals().get("THREE_PT_FT", 19.75)
    CORNER_3_FT, LANE_W_FT = THREE_PT_FT, 12.0
_LY0, _LY1 = 25 - LANE_W_FT / 2, 25 + LANE_W_FT / 2
print(f"Court: {_ct or 'custom'} | 3-point line {THREE_PT_FT:.2f} ft ({CORNER_3_FT:.2f} ft in the corners) | lane {LANE_W_FT:.0f} ft wide")

def _three_pt_line(R):
    c = min(CORNER_3_FT, R)
    a = np.arcsin(c / R)
    th = np.linspace(-a, a, 50)
    xs = HOOP_X + R * np.cos(a)
    return np.vstack([[0, 25 - c], [xs, 25 - c], np.c_[HOOP_X + R * np.cos(th), 25 + R * np.sin(th)], [xs, 25 + c], [0, 25 + c]])

def side_lines(R):
    th = np.linspace(0, 2 * np.pi, 60)
    return [
        np.array([[0, _LY0], [19, _LY0], [19, _LY1], [0, _LY1]], float),          # lane
        np.c_[19 + 6 * np.cos(th), 25 + 6 * np.sin(th)],                           # free-throw circle
        np.c_[HOOP_X + 0.75 * np.cos(th), 25 + 0.75 * np.sin(th)],                 # rim
        np.array([[4, 22], [4, 28]], float),                                       # backboard
        _three_pt_line(R),                                                         # 3-point line
    ]

def classify_zone(x, y):
    # mirror to one hoop, then return (zone, distance to hoop in ft, mirrored x, y)
    hx = x if x < 47 else 94 - x
    hy = y
    dx, dy = hx - HOOP_X, hy - 25
    dist = float(np.hypot(dx, dy))
    c = min(CORNER_3_FT, THREE_PT_FT)
    xs = HOOP_X + np.sqrt(max(0.0, THREE_PT_FT ** 2 - c ** 2))
    is3 = (abs(dy) >= c) if hx <= xs else (dist >= THREE_PT_FT)
    if is3:
        if hx <= 14:
            zone = "Corner 3"
        elif abs(dy) <= 9:
            zone = "Top 3"
        else:
            zone = "Wing 3"
    elif hx <= 19 and _LY0 <= hy <= _LY1:
        zone = "Paint"
    else:
        zone = "Mid-range"
    return zone, dist, hx, hy

def court_polylines(R=None):
    R = R or THREE_PT_FT
    th = np.linspace(0, 2 * np.pi, 60)
    lines = [np.array([[0, 0], [94, 0], [94, 50], [0, 50], [0, 0]], float),
             np.array([[47, 0], [47, 50]], float),
             np.c_[47 + 6 * np.cos(th), 25 + 6 * np.sin(th)]]
    for ln in side_lines(R):
        lines.append(ln)
        mir = ln.copy()
        mir[:, 0] = 94 - mir[:, 0]
        lines.append(mir)
    return lines

def half_court_lines():
    th = np.linspace(np.pi / 2, 3 * np.pi / 2, 40)
    return [np.array([[0, 0], [47, 0], [47, 50], [0, 50], [0, 0]], float),
            np.c_[47 + 6 * np.cos(th), 25 + 6 * np.sin(th)]] + side_lines(THREE_PT_FT)


def convex_in_order(pts):
    s = []
    n = len(pts)
    for i in range(n):
        a, b, c = pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        s.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(v > 0 for v in s) or all(v < 0 for v in s)

def draw_court_on(fr, Cm, color=(0, 255, 255)):
    """Draw the court lines onto a video frame. Cm maps that frame's pixels to court feet."""
    Cinv = np.linalg.inv(Cm)
    for ln in court_polylines():
        pts = cv2.perspectiveTransform(ln.astype(np.float32).reshape(-1, 1, 2), Cinv).reshape(-1, 2)
        pts = np.clip(pts, -20000, 20000).astype(np.int32)
        cv2.polylines(fr, [pts.reshape(-1, 1, 2)], False, color, 2)
    return fr

CL_COLORS = {0: (60, 60, 230), 1: (230, 130, 40), 2: (150, 150, 150), -1: (90, 90, 90)}

def show_frame(sec, figsize=(12, 7), grid=False):
    """Show the frame at this time. After tracking it also shows each player's ID.
    grid=True draws a pixel grid so you can read coordinates (for the court and rim points)."""
    f = snap_frame(sec)
    fr = read_frame(f).copy()
    if globals().get("boxes_by_frame_pid"):
        fb, cl = boxes_by_frame_pid.get(f, {}), globals().get("cluster_of_pid", {})
    else:
        fb, cl = globals().get("boxes_by_frame", {}).get(f, {}), globals().get("cluster_of", {})
    for tid, (x1, y1, x2, y2) in fb.items():
        col = CL_COLORS.get(cl.get(tid, -1), (90, 90, 90))
        cv2.rectangle(fr, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        cv2.putText(fr, str(tid), (int(x1), max(15, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    plt.figure(figsize=figsize)
    plt.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    if grid:
        plt.xticks(range(0, W, 100))
        plt.yticks(range(0, H, 100))
        plt.gca().set_xticks(range(0, W, 50), minor=True)
        plt.gca().set_yticks(range(0, H, 50), minor=True)
        plt.grid(alpha=0.5)
        plt.grid(which="minor", alpha=0.2)
    else:
        plt.axis("off")
    plt.title(f"t = {f / FPS:.2f}s (frame {f})")
    plt.show()
