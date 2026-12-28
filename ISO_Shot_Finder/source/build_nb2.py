import json

MD_INTRO = r'''# Basketball film analyzer v2: panning footage, shot quality

What this notebook does, in order:
1. Tracks every player through the clip and **compensates for a panning or zooming camera** (Hudl-style film follows the ball)
2. Converts positions into **court feet**
3. Splits players into teams by jersey color
4. For every shot you tag: **shot location, zone, nearest defender at release, open vs contested, catch-to-shot time**
5. Makes a **shot chart, summary tables, and one clip per shot** with the numbers on screen

Left out on purpose: speed and distance metrics (they are unreliable when the camera follows the ball).

What you do by hand for now: pick a calibration frame, read four lane-corner pixels, and tag each shot (time, shooter ID, make or miss). Automatic shot detection is a later step.

**How to run:** Runtime > Change runtime type (T4 GPU if available, CPU works but is slow), then run each cell top to bottom. Drag your clip into the Files panel on the left first, and set `VIDEO` in the settings cell to its name.

**Honest limits:** camera-motion tracking accumulates small errors over long pans. Check the overlay picture in step 4, and add a fresh calibration (`EXTRA_CALIBRATIONS`) if the court lines drift. A defender who is off screen can't be measured, so those shots are marked **unknown**, not open.'''

CODE_INSTALL = r'''# Run this cell once per new runtime. If Colab then shows a "restart session" message, choose Runtime > Restart session,
# then continue from the settings cell below (do not run this cell again).
!pip -q install ultralytics lap scikit-learn'''

MD_SETTINGS = r'''## 1. Settings'''

CODE_SETTINGS = r'''# ---------- SETTINGS: edit these, then run the cells in order ----------
VIDEO = "my_clip.mp4"      # file name in the Colab Files panel (left sidebar)
START_SECONDS = 0.0        # video time of a frame where a lane (the painted key) is clearly visible
MAX_SECONDS = 20           # how much film to process (keep it small on CPU)
STRIDE = 3                 # process every Nth frame. 1 = every frame (slow), 3 is fine to start
CALIB_SIDE = "left"        # the hoop end whose lane you will click: "left" or "right" (either; pick the one you see clearly)
THREE_PT_FT = 19.75        # 3-point distance: 19.75 high school, 22.15 college, 23.75 NBA
OPEN_FT = 4.0              # nearest defender at least this far at release = open shot
FLOOR_TOP_FRAC = 0.25      # ignore the top part of the frame (stands, scoreboard) when measuring camera motion
IMGSZ = None               # detector resolution. None = automatic (try 1280 on a GPU if far players are missed)'''

CODE_LOAD = r'''import os, subprocess
import cv2, numpy as np, pandas as pd
import matplotlib.pyplot as plt

import shutil
# Detect the GPU without importing torch here: importing it before the install settles can leave it half-loaded and break ultralytics.
DEVICE = 0 if shutil.which("nvidia-smi") else "cpu"
if IMGSZ is None:
    IMGSZ = 960 if DEVICE != "cpu" else 640
MODEL_NAME = "yolov8m.pt" if DEVICE != "cpu" else "yolov8n.pt"

if not os.path.exists(VIDEO):
    raise FileNotFoundError(f"{VIDEO} not found. Drag the clip into the Files panel (left sidebar) and match the name in the settings cell.")

cap = cv2.VideoCapture(VIDEO)
FPS = cap.get(cv2.CAP_PROP_FPS) or 30
NFRAMES = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

START_FRAME = int(round(START_SECONDS * FPS))
END_FRAME = min(NFRAMES, START_FRAME + int(MAX_SECONDS * FPS))

def to_h264(src, dst):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vcodec", "libx264", "-pix_fmt", "yuv420p", dst], check=True)

def read_frame(idx):
    c = cv2.VideoCapture(VIDEO)
    c.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, fr = c.read()
    c.release()
    if not ok:
        raise ValueError(f"Could not read frame {idx}")
    return fr

def snap_frame(sec):
    """Nearest frame on the processing grid (every STRIDE frames from the start)."""
    k = max(0, int(round((sec * FPS - START_FRAME) / STRIDE)))
    return START_FRAME + k * STRIDE

print(f"{VIDEO}: {W}x{H}, {FPS:.0f} fps, {NFRAMES / FPS:.0f} s | device: {DEVICE} | model: {MODEL_NAME}")
print(f"Will process {(END_FRAME - START_FRAME) / FPS:.0f} s starting at t={START_SECONDS}s, every {STRIDE} frame(s)")'''

CODE_COURT = r'''HOOP_X = 5.25     # hoop center, feet from the baseline

def lane_points(side):
    """Court coordinates (feet) of the 4 lane corners under one hoop, in click order."""
    base, ft = (0.0, 19.0) if side == "left" else (94.0, 75.0)
    return [(base, 19.0), (base, 31.0), (ft, 19.0), (ft, 31.0)]

def side_lines(R):
    th = np.linspace(0, 2 * np.pi, 60)
    t2 = np.linspace(-np.pi / 2, np.pi / 2, 50)
    return [
        np.array([[0, 19], [19, 19], [19, 31], [0, 31]], float),                    # lane
        np.c_[19 + 6 * np.cos(th), 25 + 6 * np.sin(th)],                           # free-throw circle
        np.c_[HOOP_X + 0.75 * np.cos(th), 25 + 0.75 * np.sin(th)],                 # rim
        np.array([[4, 22], [4, 28]], float),                                       # backboard
        np.vstack([[0, 25 - R], np.c_[HOOP_X + R * np.cos(t2), 25 + R * np.sin(t2)], [0, 25 + R]]),  # 3-point line
    ]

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

def classify_zone(x, y):
    """Mirror to one hoop, then return (zone, distance to hoop in ft, mirrored x, y)."""
    hx = x if x < 47 else 94 - x
    hy = y
    dx, dy = hx - HOOP_X, hy - 25
    dist = float(np.hypot(dx, dy))
    is3 = (dist >= THREE_PT_FT) if dx >= 0 else (abs(dy) >= THREE_PT_FT)
    if is3:
        if hx <= 14:
            zone = "Corner 3"
        elif abs(dy) <= 9:
            zone = "Top 3"
        else:
            zone = "Wing 3"
    elif hx <= 19 and 19 <= hy <= 31:
        zone = "Paint"
    else:
        zone = "Mid-range"
    return zone, dist, hx, hy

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

def show_frame(sec, figsize=(12, 7)):
    """Show the frame at this time with every tracked player's ID. Use it to read the shooter's ID."""
    f = snap_frame(sec)
    fr = read_frame(f).copy()
    fb = globals().get("boxes_by_frame", {}).get(f, {})
    cl = globals().get("cluster_of", {})
    for tid, (x1, y1, x2, y2) in fb.items():
        col = CL_COLORS.get(cl.get(tid, -1), (90, 90, 90))
        cv2.rectangle(fr, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        cv2.putText(fr, str(tid), (int(x1), max(15, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    plt.figure(figsize=figsize)
    plt.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    plt.title(f"t = {f / FPS:.2f}s (frame {f})")
    plt.axis("off")
    plt.show()'''

MD_CALIB = r'''## 2. Tell it where the court is

Pick a start time (`START_SECONDS`) where a lane (the painted key) is clearly visible. Read the pixel position of its four corners off the grid.'''

CODE_SHOWCAL = r'''frame0 = read_frame(START_FRAME)
plt.figure(figsize=(12, 7))
plt.imshow(cv2.cvtColor(frame0, cv2.COLOR_BGR2RGB))
plt.xticks(range(0, W, 100))
plt.yticks(range(0, H, 100))
plt.gca().set_xticks(range(0, W, 50), minor=True)
plt.gca().set_yticks(range(0, H, 50), minor=True)
plt.grid(alpha=0.5)
plt.grid(which="minor", alpha=0.2)
plt.title(f"Calibration frame (t = {START_SECONDS}s). Read the pixel position of the 4 lane corners.")
plt.show()'''

CODE_CALIB = r'''# Click order matters. Use the lane (painted key) under one hoop:
#   1) baseline corner of the lane, on one side
#   2) baseline corner of the lane, on the other side
#   3) free-throw-line corner, same side as point 1
#   4) free-throw-line corner, same side as point 2
# Read each pixel position off the grid above (x across, y down).
PIXEL_POINTS = [(420, 610), (880, 640), (470, 430), (830, 445)]   # <-- REPLACE with your pixels
COURT_POINTS = lane_points(CALIB_SIDE)

# Strongly recommended: add more visible points spread across the picture. Four points close together
# (just the lane) get less accurate the farther you get from the lane, because small click errors grow.
# Each extra point is a pixel position plus its court position in feet (x along the court 0 to 94, y across 0 to 50):
#   half-court line meets a sideline: (47, 0) and (47, 50)
#   half-court line meets the center circle: (47, 19) and (47, 31)
#   the far lane's corners: (94, 19) (94, 31) (75, 19) (75, 31)
# Example (uncomment and use your own pixels):
#   PIXEL_POINTS += [(1010, 250), (1190, 700)]
#   COURT_POINTS += [(47, 0), (47, 50)]

# Optional drift fix: later in the clip, if the court-line overlay (step 4) slides off, add a fresh
# calibration at a time when 4 known court points are visible. Read the pixels with show_frame(seconds).
#   EXTRA_CALIBRATIONS = [(14.0, [(px, py), (px, py), (px, py), (px, py)], [(x_ft, y_ft), (x_ft, y_ft), (x_ft, y_ft), (x_ft, y_ft)])]
EXTRA_CALIBRATIONS = []

LANES = [np.float32(lane_points("left")), np.float32(lane_points("right"))]

def make_H(pix, court):
    pix, court = np.float32(pix), np.float32(court)
    if len(pix) < 4 or len(pix) != len(court):
        raise ValueError("Need the same number of pixel and court points (at least 4).")
    if len(pix) == 4 and any(np.allclose(court, L) for L in LANES):
        if not convex_in_order([pix[0], pix[1], pix[3], pix[2]]):
            raise ValueError("The 4 lane points are in the wrong order. Follow the click order in the comments above.")
    Hm, _ = cv2.findHomography(pix, court, 0 if len(pix) == 4 else cv2.RANSAC, 1.5)
    if Hm is None:
        raise ValueError("Could not compute the court mapping from those points.")
    return Hm

CALIBS = [(START_FRAME, make_H(PIXEL_POINTS, COURT_POINTS))]
for sec, pix, court in EXTRA_CALIBRATIONS:
    CALIBS.append((snap_frame(sec), make_H(pix, court)))
CALIBS.sort(key=lambda c: c[0])

# Sanity check: what part of the court does the first frame cover?
corners = np.float32([[0, H], [W, H], [W, 0], [0, 0], [W / 2, H / 2]]).reshape(-1, 1, 2)
cc = cv2.perspectiveTransform(corners, CALIBS[0][1]).reshape(-1, 2)
print("First frame in court feet (x along the court 0 to 94, y across 0 to 50):")
for name, p in zip(["bottom-left", "bottom-right", "top-right", "top-left", "center"], cc):
    print(f"  {name:13s} x = {p[0]:7.1f}, y = {p[1]:6.1f}")
print("If these look wild (hundreds of feet, or reversed), recheck your 4 pixel points and their order.")

xs, ys = [p[0] for p in PIXEL_POINTS], [p[1] for p in PIXEL_POINTS]
if len(PIXEL_POINTS) < 6 or (max(xs) - min(xs)) < 0.6 * W:
    print("\nWARNING: your calibration points are bunched together. Court positions get less accurate the farther")
    print("they are from these points, and a small click error grows quickly. Add points spread across the picture (see above).")

# Check by eye: the yellow court lines should sit on the real painted lines everywhere you can see them.
# If not, adjust the pixel points above and rerun this cell. Do this before the slow tracking step.
for f, Hm in CALIBS:
    fr = draw_court_on(read_frame(f).copy(), Hm)
    plt.figure(figsize=(12, 7))
    plt.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    plt.title(f"Court lines from your calibration at t = {f / FPS:.1f}s. They should sit on the painted lines.")
    plt.axis("off")
    plt.show()'''

MD_TRACK = r'''## 3. Detect and track players (with camera motion compensation)

A pretrained model (YOLO) finds people and a tracker keeps IDs across frames. Between frames the notebook measures how the floor moved (ignoring players) and keeps the court mapping up to date, so positions stay in court feet while the camera pans or zooms.'''

CODE_MODEL = r'''from ultralytics import YOLO
model = YOLO(MODEL_NAME)'''

CODE_TRACK = r'''if "CALIBS" not in globals():
    raise RuntimeError("Run the calibration cell in step 2 first (the one that sets PIXEL_POINTS). It must finish without a red error.")
if "model" not in globals():
    raise RuntimeError("Run the model cell above first (the one with: from ultralytics import YOLO).")

GS = 0.5 if W > 1500 else 1.0                 # measure camera motion at half size only on very big (4K) videos
S = np.diag([GS, GS, 1.0])
S_inv = np.linalg.inv(S)

def person_mask(shape, boxes, top_frac):
    m = np.full(shape, 255, np.uint8)
    m[: int(shape[0] * top_frac), :] = 0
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
    T, inl = cv2.findHomography(a, b, cv2.RANSAC, 1.0)     # 1 px: a looser value lets small errors pile up over a long pan
    if T is None or inl is None or int(inl.sum()) < 15:
        return None
    if not (0.5 < abs(np.linalg.det(T[:2, :2])) < 2.0):
        return None
    return S_inv @ T @ S

def torso_lab(frame, x1, y1, x2, y2):
    h, w = y2 - y1, x2 - x1
    ya, yb = int(y1 + 0.2 * h), int(y1 + 0.5 * h)
    xa, xb = int(x1 + 0.25 * w), int(x2 - 0.25 * w)
    crop = frame[max(0, ya):max(0, yb), max(0, xa):max(0, xb)]
    if crop.size == 0:
        return None
    return np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)

records, mats, boxes_by_frame, thumbs, seen = [], {}, {}, {}, {}
writer = cv2.VideoWriter("tracked_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS / STRIDE, (W, H))
cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
frame_idx, Hc, M, prev_gray, prev_boxes, n_lost, ci = START_FRAME, None, np.eye(3), None, [], 0, 0

while frame_idx < END_FRAME:
    ok, frame = cap.read()
    if not ok:
        break
    res = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], conf=0.25,
                      imgsz=IMGSZ, device=DEVICE, verbose=False)[0]
    bx = res.boxes
    if bx is not None and len(bx) > 0 and bx.id is not None:
        xyxy, ids = bx.xyxy.cpu().numpy(), bx.id.cpu().numpy().astype(int)
    else:
        xyxy, ids = np.zeros((0, 4)), np.zeros(0, int)

    gray = cv2.cvtColor(cv2.resize(frame, None, fx=GS, fy=GS) if GS != 1.0 else frame, cv2.COLOR_BGR2GRAY)
    anchored = False
    while ci < len(CALIBS) and frame_idx >= CALIBS[ci][0]:
        Hc, M, anchored, ci = CALIBS[ci][1], np.eye(3), True, ci + 1
    if not anchored and prev_gray is not None:
        T = estimate_motion(prev_gray, gray, person_mask(gray.shape, prev_boxes, FLOOR_TOP_FRAC))
        if T is None:
            n_lost += 1                      # keep the last mapping for this frame
        else:
            M = M @ T
    Cm = Hc @ M                              # this frame's pixels -> court feet
    mats[frame_idx] = Cm
    prev_gray, prev_boxes = gray, xyxy.tolist()

    fb = {}
    if len(xyxy):
        feet = np.c_[(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]].astype(np.float32).reshape(-1, 1, 2)
        court = cv2.perspectiveTransform(feet, Cm).reshape(-1, 2)
    for k in range(len(xyxy)):
        x1, y1, x2, y2 = [float(v) for v in xyxy[k]]
        tid = int(ids[k])
        cx, cy = float(court[k][0]), float(court[k][1])
        on = (-4 <= cx <= 98) and (-4 <= cy <= 54)
        lab = torso_lab(frame, x1, y1, x2, y2)
        L, A, B = (lab[0], lab[1], lab[2]) if lab is not None else (np.nan, np.nan, np.nan)
        records.append(dict(frame=frame_idx, t=frame_idx / FPS, id=tid, x1=x1, y1=y1, x2=x2, y2=y2,
                            px=(x1 + x2) / 2, py=y2, cx=cx, cy=cy, on_court=on, L=L, a=A, b=B))
        fb[tid] = (x1, y1, x2, y2)
        seen[tid] = seen.get(tid, 0) + 1
        if on and lab is not None and len(thumbs.setdefault(tid, [])) < 4 and seen[tid] % 10 == 1:
            crop = frame[int(max(0, y1)):int(y2), int(max(0, x1)):int(x2)]
            if crop.size:
                thumbs[tid].append(cv2.resize(crop, (48, 96)))
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
        cv2.putText(frame, str(tid), (int(x1), max(15, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
    boxes_by_frame[frame_idx] = fb
    cv2.putText(frame, f"t={frame_idx / FPS:.1f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    writer.write(frame)

    for _ in range(STRIDE - 1):
        cap.grab()
    frame_idx += STRIDE

writer.release()
cap.release()
if not records:
    raise RuntimeError("No players were detected. Check the clip, or lower conf / raise IMGSZ.")
tracks = pd.DataFrame(records)
n_proc = len(mats)
print(f"Processed {n_proc} frames, {len(tracks)} player detections, {tracks.id.nunique()} track IDs")
print(f"Camera motion could not be measured on {n_lost} of {n_proc - 1} frames ({100 * n_lost / max(1, n_proc - 1):.0f}%)")'''

CODE_VIEW = r'''from IPython.display import Video
to_h264("tracked_raw.mp4", "tracked.mp4")
Video("tracked.mp4", embed=True, width=700)'''

MD_CHECK = r'''## 4. Check that the court mapping holds

This draws the court lines (using the mapping) on four frames spread across the clip. **The yellow lines should sit on the real painted lines at every time.** If they slide away late in the clip, add an `EXTRA_CALIBRATIONS` entry near that time, rerun from step 2, and check again.'''

CODE_CHECK = r'''def check_court_overlay():
    fs = sorted(mats)
    pick = [fs[int(i)] for i in np.linspace(0, len(fs) - 1, 4)]
    fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    for ax, f in zip(axs.ravel(), pick):
        fr = draw_court_on(read_frame(f).copy(), mats[f])
        ax.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        ax.set_title(f"t = {f / FPS:.1f}s")
        ax.axis("off")
    plt.tight_layout()
    plt.show()

check_court_overlay()'''

MD_TEAMS = r'''## 5. Split players into teams

Players are grouped by jersey color. Look at the strips below: **two groups should be the two teams, and the third should be referees or others.** If a person is in the wrong group, fix it with `IGNORE_IDS` or `CLUSTER_OVERRIDE` and rerun this cell.'''

CODE_TEAMS = r'''from sklearn.cluster import KMeans

if "tracks" not in globals():
    raise RuntimeError("Run the tracking cell in step 3 first.")

MIN_TRACK_FRAMES = 8
K_CLUSTERS = 3          # team A, team B, referees and others
IGNORE_IDS = set()      # track IDs to drop (referees, bench, fans), e.g. {14, 22}
CLUSTER_OVERRIDE = {}   # force a track into a group, e.g. {5: 0}

oc = tracks[tracks.on_court & tracks.L.notna()]
col = oc.groupby("id")[["L", "a", "b"]].median()
cnt = oc.groupby("id").size()
big = col[cnt >= MIN_TRACK_FRAMES]
k = min(K_CLUSTERS, len(big))
km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(big.values)
cluster_of = dict(zip(big.index.tolist(), km.labels_.tolist()))
rest = col.drop(big.index)
if len(rest):
    cluster_of.update(dict(zip(rest.index.tolist(), km.predict(rest.values).tolist())))
cluster_of.update(CLUSTER_OVERRIDE)
tracks["cluster"] = tracks.id.map(cluster_of).fillna(-1).astype(int)
tracks.loc[tracks.id.isin(IGNORE_IDS), "cluster"] = -1

fig, axs = plt.subplots(k, 1, figsize=(12, 2.6 * k), squeeze=False)
for c in range(k):
    ids_c = sorted([i for i, cc in cluster_of.items() if cc == c and i in thumbs], key=lambda i: -int(cnt.get(i, 0)))
    row = [cv2.cvtColor(thumbs[i][0], cv2.COLOR_BGR2RGB) for i in ids_c[:8] if thumbs[i]]
    axs[c, 0].imshow(np.hstack(row) if row else np.zeros((96, 48, 3), np.uint8))
    axs[c, 0].axis("off")
    axs[c, 0].set_title(f"Group {c}: {sum(1 for v in cluster_of.values() if v == c)} tracks | IDs " + ", ".join(map(str, ids_c[:8])))
plt.tight_layout()
plt.show()
print(tracks[tracks.on_court & (tracks.cluster >= 0)].groupby("cluster").agg(detections=("id", "size"), tracks=("id", "nunique")))'''

MD_REPLAY = r'''## 6. 2D replay (optional)

Top-down view of the tracked players, colored by group. Only players on screen are shown, because the camera follows the ball.'''

CODE_REPLAY = r'''def make_replay(out="replay_2d.mp4"):
    colors = {0: "tab:red", 1: "tab:blue", 2: "tab:gray", -1: "lightgray"}
    on = tracks[tracks.on_court]
    frames = sorted(on.frame.unique())
    fig, ax = plt.subplots(figsize=(9.4, 5.0), dpi=80)
    for ln in court_polylines():
        ax.plot(ln[:, 0], ln[:, 1], color="k", lw=1.2)
    ax.set_xlim(-2, 96)
    ax.set_ylim(-2, 52)
    ax.set_aspect("equal")
    ax.axis("off")
    sc = ax.scatter([], [], s=170, zorder=5)
    labels = [ax.text(0, 0, "", ha="center", va="center", color="white", fontsize=7, zorder=6) for _ in range(24)]
    ttl = ax.set_title("")
    vw = None
    for f in frames:
        sub = on[on.frame == f]
        sc.set_offsets(sub[["cx", "cy"]].to_numpy())
        sc.set_facecolors([colors.get(c, "tab:gray") for c in sub.cluster])
        for j, lab in enumerate(labels):
            if j < len(sub):
                r = sub.iloc[j]
                lab.set_position((r.cx, r.cy))
                lab.set_text(str(int(r.id)))
            else:
                lab.set_text("")
        ttl.set_text(f"t = {f / FPS:.1f}s")
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        if vw is None:
            vw = cv2.VideoWriter("replay_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS / STRIDE, (img.shape[1], img.shape[0]))
        vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    plt.close(fig)
    vw.release()
    to_h264("replay_raw.mp4", out)
    return out

from IPython.display import Video
Video(make_replay(), embed=True, width=700)'''

MD_TAG = r'''## 7. Tag your shots

Watch the tracked video above (each frame shows its time in seconds). For every shot you want analyzed, add one line below. To read a shooter's ID, call `show_frame(12.4)` with the shot's time.'''

CODE_TAG = r'''# t       : time the ball leaves the shooter's hands (seconds in the video)
# shooter : the shooter's track ID (read it off the boxes with show_frame(t))
# made    : True or False
# catch_t : (optional) time the shooter caught the ball. Leave it out for shots off the dribble.
SHOTS = [
    # dict(t=12.4, shooter=7, made=True, catch_t=11.6),
    # dict(t=31.0, shooter=7, made=False),
]
# show_frame(12.4)'''

MD_ANALYZE = r'''## 8. Measure each shot

For each shot: where it was taken, the nearest defender at release (in feet), and whether it was open or contested. If no defender is visible, or the shooter is at the edge of the frame, the shot is marked **unknown** rather than guessed.'''

CODE_ANALYZE = r'''WINDOW = 1              # average positions over +-1 processed frame around the release
DEFENSE_GROUP = None    # None = automatic (largest group that is not the shooter's team); or set a group number

if "cluster" not in tracks.columns:
    raise RuntimeError("Run the teams cell in step 5 first.")
group_counts = tracks[tracks.on_court & (tracks.cluster >= 0)].groupby("cluster").size()

def analyze_shot(s):
    f0 = snap_frame(s["t"])
    frames = [f0 + k * STRIDE for k in range(-WINDOW, WINDOW + 1)]
    sub = tracks[tracks.frame.isin(frames) & tracks.on_court]
    out = dict(t=s["t"], shooter=s["shooter"], made=bool(s["made"]))
    sh = sub[sub.id == s["shooter"]]
    if sh.empty:
        return {**out, "status": "shooter not tracked at release"}
    team = int(sh.cluster.iloc[0])
    if team < 0:
        return {**out, "status": "shooter is in an ignored group"}
    sx, sy = float(sh.cx.median()), float(sh.cy.median())
    zone, dist, hx, hy = classify_zone(sx, sy)

    if DEFENSE_GROUP is not None:
        dg = DEFENSE_GROUP
    else:
        cands = group_counts.drop(labels=[team], errors="ignore")
        dg = int(cands.idxmax()) if len(cands) else None
    d = sub[(sub.cluster == dg) & (sub.id != s["shooter"])] if dg is not None else sub.iloc[0:0]
    pos = d.groupby("id")[["cx", "cy"]].median()
    dists = np.hypot(pos.cx - sx, pos.cy - sy) if len(pos) else pd.Series(dtype=float)

    px, py = float(sh.px.median()), float(sh.py.median())
    edge = px < 0.06 * W or px > 0.94 * W or py > 0.97 * H
    nearest = float(dists.min()) if len(dists) else None
    if nearest is None:
        status = "unknown"
    elif nearest < OPEN_FT:
        status = "contested"
    elif edge:
        status = "unknown"            # a defender could be just out of frame
    else:
        status = "open"
    catch = s.get("catch_t")
    return {**out, "zone": zone, "dist_hoop_ft": round(dist, 1), "x_ft": round(hx, 1), "y_ft": round(hy, 1),
            "nearest_def_ft": None if nearest is None else round(nearest, 1),
            "defender_id": None if nearest is None else int(dists.idxmin()),
            "defenders_seen": int(len(dists)), "edge": bool(edge), "status": status,
            "catch_to_shot_s": None if catch is None else round(s["t"] - catch, 2)}

if not SHOTS:
    raise ValueError("Add at least one shot to SHOTS in step 7 first.")
shots_df = pd.DataFrame([analyze_shot(s) for s in SHOTS])
shots_df'''

MD_SUMMARY = r'''## 9. Results: tables and shot chart

Percentages from fewer than 8 attempts are flagged as small samples. One game rarely has enough shots per zone, so use this on several games before trusting any single number.'''

CODE_SUMMARY = r'''from IPython.display import display

MIN_ATT = 8
ok = shots_df[shots_df.zone.notna()].copy() if "zone" in shots_df else shots_df.iloc[0:0].copy()
bad = shots_df[~shots_df.index.isin(ok.index)]
if len(bad):
    print("Shots that could not be measured:")
    display(bad[["t", "shooter", "status"]])

def table(by):
    t = ok.assign(made_i=ok.made.astype(int)).groupby(by).agg(attempts=("made_i", "size"), makes=("made_i", "sum"))
    t["fg_pct"] = (100 * t.makes / t.attempts).round(1)
    t["note"] = np.where(t.attempts < MIN_ATT, "small sample", "")
    return t

if len(ok):
    ok["all"] = "All shots"
    print("Overall"); display(table("all"))
    print("Open vs contested (open = nearest defender at least %.1f ft away)" % OPEN_FT); display(table("status"))
    print("By zone"); display(table("zone"))
    c2s = ok.catch_to_shot_s.dropna()
    if len(c2s):
        print(f"Catch-to-shot: average {c2s.mean():.2f} s over {len(c2s)} catch-and-shoot attempts")

    fig, ax = plt.subplots(figsize=(6, 5.4))
    for ln in half_court_lines():
        ax.plot(ln[:, 1], ln[:, 0], color="#6B7280", lw=1.2)
    mk, ms = ok[ok.made], ok[~ok.made]
    ax.scatter(mk.y_ft, mk.x_ft, c="#1D4ED8", s=90, edgecolor="white", zorder=5, label=f"Make ({len(mk)})")
    ax.scatter(ms.y_ft, ms.x_ft, c="#C2410C", marker="x", s=80, linewidths=2.5, zorder=5, label=f"Miss ({len(ms)})")
    ax.set_xlim(-2, 52)
    ax.set_ylim(49, -3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
    plt.show()
else:
    print("No shots could be measured. Check the shooter IDs and times in step 7.")'''

MD_CLIPS = r'''## 10. Export clips and results

One clip per shot, 3 seconds either side of the release, with the shooter and nearest defender boxed and the measurement on screen. These are the "proof" behind each number.'''

CODE_CLIPS = r'''import shutil
CLIP_PAD = 3.0
shutil.rmtree("clips", ignore_errors=True)
os.makedirs("clips")

def box_near(pid, pf):
    """Box for a player at a processed frame, or the closest one within a few frames (detectors miss people briefly)."""
    for k in (0, -1, 1, -2, 2):
        bb = boxes_by_frame.get(pf + k * STRIDE, {}).get(int(pid))
        if bb is not None:
            return bb
    return None

def export_clip(i, r):
    f_start = max(0, int(round((r.t - CLIP_PAD) * FPS)))
    f_end = min(NFRAMES - 1, int(round((r.t + CLIP_PAD) * FPS)))
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    raw = f"clips/shot_{i:02d}_raw.mp4"
    out = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    dtxt = f"nearest defender {r.nearest_def_ft:.1f} ft" if pd.notna(r.nearest_def_ft) else "defender not visible"
    banner = f"{str(r.status).upper()} | {dtxt} | {r.zone}"
    for f in range(f_start, f_end + 1):
        ok_, fr = cap.read()
        if not ok_:
            break
        pf = START_FRAME + ((f - START_FRAME) // STRIDE) * STRIDE
        sb = box_near(r.shooter, pf)
        if sb is not None:
            x1, y1, x2, y2 = sb
            cv2.rectangle(fr, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 3)
            db = box_near(int(r.defender_id), pf) if pd.notna(r.defender_id) else None
            if db is not None:
                a1, b1, a2, b2 = db
                cv2.rectangle(fr, (int(a1), int(b1)), (int(a2), int(b2)), (0, 0, 255), 3)
                cv2.line(fr, (int((x1 + x2) / 2), int(y2)), (int((a1 + a2) / 2), int(b2)), (255, 255, 255), 2)
        cv2.rectangle(fr, (0, 0), (W, 56), (0, 0, 0), -1)
        cv2.putText(fr, banner, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if f / FPS >= r.t:
            cv2.putText(fr, "MADE" if r.made else "MISSED", (W - 200, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 200, 0) if r.made else (60, 90, 255), 2)
        out.write(fr)
    out.release()
    cap.release()
    final = f"clips/shot_{i:02d}.mp4"
    to_h264(raw, final)
    os.remove(raw)
    return final

made_files = [export_clip(i, r) for i, r in enumerate(ok.itertuples(), start=1)]
shots_df.to_csv("shots.csv", index=False)
shutil.make_archive("shot_clips", "zip", "clips")
print("Wrote shots.csv, shot_clips.zip, and", len(made_files), "clips in the clips folder (see the Files panel).")'''

CELLS = [
    ("markdown", MD_INTRO),
    ("code", CODE_INSTALL),
    ("markdown", MD_SETTINGS),
    ("code", CODE_SETTINGS),
    ("code", CODE_LOAD),
    ("code", CODE_COURT),
    ("markdown", MD_CALIB),
    ("code", CODE_SHOWCAL),
    ("code", CODE_CALIB),
    ("markdown", MD_TRACK),
    ("code", CODE_MODEL),
    ("code", CODE_TRACK),
    ("code", CODE_VIEW),
    ("markdown", MD_CHECK),
    ("code", CODE_CHECK),
    ("markdown", MD_TEAMS),
    ("code", CODE_TEAMS),
    ("markdown", MD_REPLAY),
    ("code", CODE_REPLAY),
    ("markdown", MD_TAG),
    ("code", CODE_TAG),
    ("markdown", MD_ANALYZE),
    ("code", CODE_ANALYZE),
    ("markdown", MD_SUMMARY),
    ("code", CODE_SUMMARY),
    ("markdown", MD_CLIPS),
    ("code", CODE_CLIPS),
]


def build(path):
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)


if __name__ == "__main__":
    import sys
    build(sys.argv[1])
