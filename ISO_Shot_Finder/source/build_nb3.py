import json
import build_nb2 as v2
import picker_cells as pc
import v46

# ------------------------------------------------------------------ intro / install / settings
MD_INTRO = r'''# Basketball film analyzer v4.11 (uses your trained ball model): finds your athlete, checks only the unsure shots, makes the report

**New in v4.11:**
- Fixes a bug where redoing step 2 after step 3 made every rim count as the left basket (shots at the right end were missed and others counted 3 times).
- The answer key can include the shooter's number (`2:36 make 21`), and the grade then checks who shot.

**New in v4.10:**
- **`GAME_NAME` setting:** each game's clicks, answer key, review and training pictures are saved under its own name.
- **Shots after the whistle are dropped (6c-2)** using the game clock (2 new optional clicks). Missed shots where the shooter was fouled aren't counted as attempts. No clock? It listens for whistles and flags those shots instead.
- **Fingerprints ignore the uniform** (each team's shared look is subtracted out), IDs are cut only where the jersey number changes or the look changes sharply, and clean hand-offs help join a player's pieces.

**New in v4.9:**
- **It teaches itself (step 13).** Every game saves the ball positions on trusted shot arcs, including frames where the model missed the ball, and every few games it retrains. It only switches to the new model if it scores better. No separate Coach notebook needed.
- **Faster:** half precision on the GPU, no tracking video unless you ask (`SAVE_TRACKING_VIDEO`), and step 3 shows how many minutes are left.

**New in v4.8 (much less hands-on):**
- **Player fingerprints (5c):** a small vision model learns what each player looks like, cuts IDs where the tracker swapped two people, and groups each team's pieces only when the match is clear (5d).
- **Your athlete is found automatically (7)** from his jersey number and team. Click cards (7b) only if that fails.
- **No more typing fixes.** Shots it's sure of are accepted; only flagged shots get a clip card, with the reason (9).
- **Report PDF made automatically (11b)** and saved to Drive with the verification line.
- **Court and scoreboard clicks are saved to Drive per game,** so a Colab reset doesn't lose them.

**New in v4.7:** groups each team's broken pieces into a roster of about 8 to 12 players (step 5d), so step 7 shows about one card per player.

**New in v4.6:** reads the **score graphic** to call makes and misses, twos and threes, and free throws (box the scores in step 2); reads **jersey numbers** to join broken players and pick your athlete by number (step 5c); **grades itself** against shots you checked by eye (step 6d); and saves this game's checked shots for the **ISO Ball Coach** (step 12).

What this notebook does, in order:
1. (Optional) shows a timeline so you can find tip-off and skip warmups
2. You **click** known court spots and the rim in a few frames. It fits one fixed camera to all your clicks and tells you if a click disagrees
3. Follows the camera (pan, tilt, zoom) through the clip, using the real rim as a checkpoint, and tracks **every player and the ball**
4. Splits players into teams by jersey and shorts color (referees, coaches and bench left out), splits tracks that jumped between players, and **joins broken tracks into players**
5. **Finds every shot by itself**: make or miss, who shot it, where from, nearest defender, open or contested, catch or dribble
6. **Finds your athlete:** you point at them once, and it suggests the rest of their tracks (never on court at the same moment, same height and colors)
7. **Review screen:** a clip of each of your athlete's shots with the labels under it. Confirm or fix each one; your fixes go into the report and are saved as training labels
8. Makes a shot chart, summary tables, and one clip per shot with the numbers on screen

**How to run:** Runtime > Change runtime type (T4 GPU if you have one), then run each cell top to bottom. Drag **one continuous clip** into the Files panel first (no replays, no cuts to other games) and set `VIDEO` in the settings cell. Skip warmups with `START_SECONDS`.

**Honest limits (read once):**
- The ball model is a public basketball model whose quality on your film is unverified. Step 3 prints how often it saw the ball.
- Make or miss, zone, open/contested and catch/dribble are automatic first guesses. The review screen is where they become verified.
- A defender who is off screen can't be measured, so that shot is **unknown**, not open.
- Jersey numbers are usually too blurry to read on wide 720p film, so finding the athlete relies on you pointing at them once.
- Tested on synthetic video and one real 60-second clip so far.'''

CODE_INSTALL = v2.CODE_INSTALL

MD_SETTINGS = v2.MD_SETTINGS

CODE_SETTINGS = r'''# ---------- SETTINGS: edit these, then run the cells in order ----------
VIDEO = "my_clip.mp4"      # file name in the Colab Files panel (left sidebar). One continuous clip, no replays or cuts.
GAME_NAME = ""             # one short name per game, e.g. "gretna_vs_hastings". Clicks, answer key, review and training
                           # pictures are saved under it. Empty = the file name (fine if every game file has its own name)
START_SECONDS = 0.0        # where to start (after warmups). If the first frame has no court visible, the notebook moves it to your first clicked frame
MAX_SECONDS = 300          # how many seconds to analyze, counted from START_SECONDS. 300 = 5 minutes. Frames you click later than this are ignored.
STRIDE = 3                 # process every Nth frame. 1 = every frame (slow), 3 is fine to start
COURT_TYPE = "college"     # "college" (NCAA men and women), "high school", "nba" or "fiba". Sets the 3-point line and lane
OPEN_FT = 4.0              # nearest defender at least this far at release = open shot
TRACKER = "botsort"        # "botsort" (compensates for camera pans, usually keeps IDs longer) or "bytetrack"
TRACK_MEMORY_FRAMES = 90   # how long a lost person's ID is kept alive (frames) before a new ID is given
TRACK_REID = True          # v4.4: also match people by how they look, so IDs swap less when players cross (falls back by itself if unsupported)
SNAP_TO_LINES = True       # every second, nudge the court map onto the painted lines it can see (stops slow drift)
SNAP_EVERY_S = 1.0
RIM_CHECK = True           # look for the real rim in every frame and use it to keep the camera on target
ZOOM_FIX_AT = 0.15          # fix the zoom when the rim looks this much too big or small (0.15 = 15%) for about a second
RIM_HOLD_S = 2.0           # how long a rim correction is carried when the rim goes out of view (seconds)
SNAP_MIN_AGREE = 0.5         # share of visible court-line points that must agree before a snap is trusted
COURT_MARGIN_FT = 2.0      # only people standing inside the court lines (plus this margin, for inbounds) are tracked
FLOOR_TOP_FRAC = 0.25      # ignore the top part of the frame (stands, scoreboard) when measuring camera motion
IMGSZ = None               # detector resolution for players. None = automatic
HALF = True                # v4.9: faster detection on the GPU (half precision). Turned off by itself without a GPU
SAVE_TRACKING_VIDEO = False   # True = also make the video with player boxes (step 3 output). Off = faster

# Ball detection. The general model's "sports ball" class is weak on basketballs. If step 3 says it rarely sees the ball,
# download a basketball-trained YOLO weights file (a .pt), put it in the Files panel, and set its name here.
BALL_WEIGHTS = "auto"      # "auto" = try to download a public basketball-trained model (MIT license, unverified quality). None = general model only. Or your own file, e.g. "basketball.pt"
BALL_CLASS = 32            # class number of the ball in that model (32 = "sports ball" in the general model)
BALL_CONF = 0.08           # low on purpose: the shot finder rejects false detections by checking the ball's flight path
BALL_IMGSZ = None          # None = automatic (bigger than for players, the ball is small)'''

CODE_LOAD = v2.CODE_LOAD.replace(
    'MODEL_NAME = "yolov8m.pt" if DEVICE != "cpu" else "yolov8n.pt"',
    'MODEL_NAME = "yolov8m.pt" if DEVICE != "cpu" else "yolov8n.pt"\n'
    'HALF = bool(HALF) and DEVICE != "cpu"\n'
    'if BALL_IMGSZ is None:\n'
    '    BALL_IMGSZ = 1280 if DEVICE != "cpu" else 960')
_rf_old = """    c = cv2.VideoCapture(VIDEO)
    c.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, fr = c.read()
    c.release()
    if not ok:
        raise ValueError(f"Could not read frame {idx}")
    return fr"""
_rf_new = """    # the frame count in a file's header is often a few frames too long; step back until a frame reads
    c = cv2.VideoCapture(VIDEO)
    ok, fr = False, None
    for back in range(0, 120, 6):
        c.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(idx) - back))
        ok, fr = c.read()
        if ok:
            break
    c.release()
    if not ok:
        raise ValueError(f"Could not read frame {idx}")
    return fr"""
_norm_old = "cap = cv2.VideoCapture(VIDEO)\nFPS"
_norm_new = """# Re-encode once into a clean, seekable file (steady frame rate, a keyframe every half second, at most 1280 px wide).
# Many downloaded clips can't be jumped around in (variable frame rate, long gaps between keyframes), which breaks frame lookups.
import subprocess
ORIGINAL_VIDEO = VIDEO
import re as _re0
GAME_NAME = _re0.sub(r"[^a-z0-9]+", "_", (globals().get("GAME_NAME") or os.path.splitext(os.path.basename(VIDEO))[0]).lower()).strip("_")[:40] or "game"
if GAME_NAME in ("my_clip", "clip", "video", "game", "film", "untitled", "download"):
    print(f"HEADS UP: this game is saved under the name '{GAME_NAME}'. If another game also uses that name, it will load this game's "
          "clicks, answer key and review. Set GAME_NAME in Settings (e.g. gretna_vs_hastings).")
print(f"Game name: {GAME_NAME}")
NORM = "clip_normalized.mp4"
if VIDEO != NORM:
    _c = cv2.VideoCapture(VIDEO)
    _fps = _c.get(cv2.CAP_PROP_FPS) or 30
    _c.release()
    _fps = round(_fps) if 10 < _fps < 70 else 30
    def _dur(path):
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True)
            return float(r.stdout.strip())
        except Exception:
            return 0.0
    def _convert(extra):
        cmd = ["ffmpeg", "-y", "-loglevel", "warning"] + extra + ["-i", VIDEO, "-an", "-vf", f"fps={_fps},scale='min(1280,iw)':-2",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", str(max(1, _fps // 2)), "-keyint_min", str(max(1, _fps // 2)),
               "-pix_fmt", "yuv420p", NORM]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("ffmpeg said:", r.stderr[-600:])
            raise RuntimeError("Converting the video failed (see above).")
        return r.stderr
    _src = _dur(VIDEO)
    import json as _json
    _stamp = {"source": os.path.abspath(VIDEO), "size": os.path.getsize(VIDEO), "mtime": os.path.getmtime(VIDEO)}
    try:
        _old_stamp = _json.load(open(NORM + ".source.json"))
    except Exception:
        _old_stamp = None
    # convert again whenever the clean copy was made from a different file (or a different version of it)
    _need = (not os.path.exists(NORM)) or _old_stamp != _stamp or _dur(NORM) < 0.9 * _src
    if _need:
        print(f"Converting {VIDEO} ({_src:.0f} s long) into a clean copy (about 1 to 3 minutes for 10 minutes of video). This happens once...")
        _convert([])
        if _dur(NORM) < 0.9 * _src:
            print(f"The copy came out only {_dur(NORM):.0f} s long. Retrying while skipping damaged parts of the file...")
            _convert(["-err_detect", "ignore_err", "-fflags", "+genpts+discardcorrupt"])
        print(f"Original: {_src:.0f} s. Clean copy: {_dur(NORM):.0f} s.")
        _json.dump(_stamp, open(NORM + ".source.json", "w"))
        if _dur(NORM) < 0.9 * _src:
            print("WARNING: part of the original can't be decoded, so the copy is shorter. Everything after that point is unusable. Re-export or re-download the clip.")
    print(f"Using {ORIGINAL_VIDEO} ({_src:.0f} s long).")
    VIDEO = NORM

cap = cv2.VideoCapture(VIDEO)\nFPS"""
assert _norm_old in CODE_LOAD
CODE_LOAD = CODE_LOAD.replace(_norm_old, _norm_new)

_nf_old = "cap.release()\n\nSTART_FRAME"
_nf_new = """# The frame count in the file header can be wrong (damaged or half-uploaded files, some web downloads). Find the last frame that really reads.
def _reads(i):
    c_ = cv2.VideoCapture(VIDEO)
    c_.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok_, _ = c_.read()
    c_.release()
    return ok_
if not _reads(0):
    raise RuntimeError("The first frame of this video can't be read. The file is damaged or not fully uploaded (wait for the Files panel upload to finish, or re-export it).")
if not _reads(NFRAMES - 1):
    lo = NFRAMES - 1
    while lo > 0 and not _reads(lo):      # walk back one second at a time from the claimed end
        lo -= max(1, int(round(FPS)))
    lo = max(0, lo)
    print(f"WARNING: the file says {NFRAMES} frames ({NFRAMES / FPS:.0f} s) but only about {lo + 1} ({(lo + 1) / FPS:.0f} s) can be read. "
          "Likely an incomplete upload or a damaged file. Using the readable part. If that is much shorter than your game, re-upload or re-export the clip.")
    NFRAMES = lo + 1
cap.release()

START_FRAME"""
assert _nf_old in CODE_LOAD
CODE_LOAD = CODE_LOAD.replace(_nf_old, _nf_new)
assert _rf_old in CODE_LOAD
CODE_LOAD += '\nprint(f"Video {VIDEO}: {W}x{H}, {FPS:.1f} fps, {NFRAMES} readable frames = {NFRAMES / FPS:.1f} s long")'
CODE_LOAD = CODE_LOAD.replace(_rf_old, _rf_new)
assert "BALL_IMGSZ" in CODE_LOAD

# ------------------------------------------------------------------ court helpers (show_frame gets a pixel grid option)
NEW_SHOW_FRAME = r'''def show_frame(sec, figsize=(12, 7), grid=False):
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
    plt.show()'''
CODE_COURT = v2.CODE_COURT.split("def show_frame")[0] + NEW_SHOW_FRAME
_COURT_GEOM = r"""_COURTS = {   # 3-point arc radius, corner-3 distance from the hoop, lane width (feet)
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
"""
_cz0, _cz1 = CODE_COURT.index("def classify_zone"), CODE_COURT.index("    return zone, dist, hx, hy\n") + len("    return zone, dist, hx, hy\n")
CODE_COURT = CODE_COURT[:_cz0] + CODE_COURT[_cz1:]
_s0 = CODE_COURT.index("def side_lines(R):")
_s1 = CODE_COURT.index("def court_polylines")
CODE_COURT = CODE_COURT[:_s0] + _COURT_GEOM.lstrip("\n") + "\n" + CODE_COURT[_s1:]
assert CODE_COURT.count("def classify_zone") == 1 and CODE_COURT.count("def side_lines") == 1

assert "def show_frame" in CODE_COURT and CODE_COURT.count("def show_frame") == 1

MD_TIMELINE = r'''## Find tip-off (optional)

Shows a frame every `TIMELINE_STEP` seconds so you can see where warmups end and the game starts. Set `START_SECONDS` in the settings to a time just after tip-off, with the court and a rim in view. Skip this cell if you already know.'''

CODE_TIMELINE = r'''TIMELINE_STEP = 30      # seconds between thumbnails
TIMELINE_FROM = 0.0     # where the timeline starts (seconds)

def timeline(step=None, start=None, cols=6, max_thumbs=48):
    step = step or TIMELINE_STEP
    start = TIMELINE_FROM if start is None else start
    times = np.arange(start, NFRAMES / FPS, step)[:max_thumbs]
    rows = int(np.ceil(len(times) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.1 * rows), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, t in zip(axs.ravel(), times):
        try:
            fr = read_frame(int(t * FPS))
        except ValueError:
            ax.set_title(f"{t:.0f}s: not readable", fontsize=9)
            continue
        ax.imshow(cv2.cvtColor(cv2.resize(fr, (320, int(320 * H / W))), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{int(t // 60)}:{int(t % 60):02d}  ({t:.0f}s)", fontsize=9)
    plt.tight_layout()
    plt.show()

timeline()'''

# ------------------------------------------------------------------ calibration + rim
MD_CALIB = v2.MD_CALIB
CODE_SHOWCAL = v2.CODE_SHOWCAL
CODE_CALIB = v2.CODE_CALIB

MD_RIM = r'''## 2b. Tell it where the rim is

Read two pixel positions off the grid above: the **left edge and the right edge of the rim** (the orange ring) in the calibration frame. The notebook carries the rim along with the camera, and uses it to decide whether the ball went in. If the clip also shows the other hoop, add a second entry using a time when that rim is visible (`show_frame(seconds, grid=True)` shows the grid at any time).'''

CODE_RIMS = r'''RIMS = [
    dict(sec=START_SECONDS, left=(560, 250), right=(600, 252)),     # <-- REPLACE with your rim's left and right edge pixels
    # dict(sec=45.0, left=(900, 300), right=(950, 302)),             # the other hoop, at a time when it is visible
]

fig, axs = plt.subplots(1, len(RIMS), figsize=(7 * len(RIMS), 4.6), squeeze=False)
for ax, r in zip(axs[0], RIMS):
    fr = read_frame(snap_frame(r["sec"])).copy()
    (lx, ly), (rx, ry) = r["left"], r["right"]
    cx, cy, rad = (lx + rx) / 2, (ly + ry) / 2, max(4, abs(rx - lx) / 2)
    ax.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    ax.add_patch(plt.Circle((cx, cy), rad, fill=False, color="lime", lw=2))
    ax.set_xlim(cx - 12 * rad, cx + 12 * rad)
    ax.set_ylim(cy + 9 * rad, cy - 12 * rad)
    ax.set_title(f"t = {r['sec']}s: the green circle should sit on the rim")
    ax.axis("off")
plt.tight_layout()
plt.show()'''

# ------------------------------------------------------------------ tracking (players + ball)
MD_TRACK = r'''## 3. Detect and track players and the ball (with camera motion compensation)

A pretrained model (YOLO) finds people and a tracker keeps IDs across frames. A second pass looks for the ball. Between frames the notebook measures how the floor moved (ignoring players) and keeps the court mapping up to date, so positions stay in court feet while the camera pans or zooms.

**When it finishes, read the ball line.** If the ball was seen in fewer than about a third of the frames, the shot finder will miss shots (see `BALL_WEIGHTS` in the settings).'''

CODE_MODEL = r'''from ultralytics import YOLO
if "RIMS" not in globals() or not RIMS or "CALIBS" not in globals() or not CALIBS:
    raise RuntimeError("Step 2b isn't finished: it needs court points on at least one frame AND a rim (both edges) clicked on a frame where a rim is visible. Go back to the picker, add them, and rerun step 2b.")
model = YOLO(MODEL_NAME)
ball_model = model
BALL_CLASSES = [BALL_CLASS]
_path = BALL_WEIGHTS
if _path == "auto":
    # 1st choice: your own model from the ISO Ball Coach (Google Drive > ISO > iso_ball.pt)
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception:
        pass
    for _mine in ("iso_ball.pt", "/content/drive/MyDrive/ISO/iso_ball.pt"):
        if os.path.exists(_mine):
            _path = _mine
            print("Using YOUR trained ball model:", _mine)
            break
if _path == "auto":
    print("No trained ball model found (Google Drive > ISO > iso_ball.pt). Using the public one, which misses the ball in the air on most film.")
    try:
        import urllib.request
        urllib.request.urlretrieve("https://huggingface.co/446f6e6e79/YOLO-basketball-fineTuned/resolve/main/best.pt", "basketball_ball.pt")
        _path = "basketball_ball.pt"
    except Exception as e:
        print("Could not download the basketball model (", e, "). Using the general model, which sees the ball poorly.")
        _path = None
if _path:
    ball_model = YOLO(_path)
    print("Ball model classes:", ball_model.names)
    _ids = [i for i, n in ball_model.names.items() if "ball" in str(n).lower()]
    if _ids:
        BALL_CLASSES = _ids
    else:
        print("No class with 'ball' in its name. Set BALL_CLASS in the settings to the right number from the list above.")
print("Ball class ids used:", BALL_CLASSES)'''

_t = v2.CODE_TRACK
_a = 'records, mats, boxes_by_frame, thumbs, seen = [], {}, {}, {}, {}'
assert _a in _t
_t = _t.replace(_a, _a + '\nball_dets = []')
_b = '    gray = cv2.cvtColor(cv2.resize(frame, None, fx=GS, fy=GS) if GS != 1.0 else frame, cv2.COLOR_BGR2GRAY)\n'
assert _b in _t
_ball = '''    bres = ball_model.predict(frame, classes=BALL_CLASSES, conf=BALL_CONF, imgsz=BALL_IMGSZ, device=DEVICE, verbose=False)[0]
    if bres.boxes is not None and len(bres.boxes) > 0:
        bb, bc = bres.boxes.xyxy.cpu().numpy(), bres.boxes.conf.cpu().numpy()
        for k in np.argsort(-bc)[:4]:
            if (bb[k, 1] + bb[k, 3]) / 2 > 0.82 * frame.shape[0]:
                continue   # the score bar at the bottom of the screen
            ball_dets.append(dict(frame=frame_idx, t=frame_idx / FPS, x=float((bb[k, 0] + bb[k, 2]) / 2), y=float((bb[k, 1] + bb[k, 3]) / 2),
                                  w=float(bb[k, 2] - bb[k, 0]), h=float(bb[k, 3] - bb[k, 1]), conf=float(bc[k])))
'''
_t = _t.replace(_b, _ball + _b)
_c = 'print(f"Camera motion could not be measured on {n_lost} of {n_proc - 1} frames ({100 * n_lost / max(1, n_proc - 1):.0f}%)")'
assert _c in _t
_t = _t.replace(_c, _c + '''
ball_frames = len({d["frame"] for d in ball_dets})
ball_pct = 100 * ball_frames / max(1, n_proc)
print(f"Ball seen in {ball_frames} of {n_proc} frames ({ball_pct:.0f}%), {len(ball_dets)} detections in total (some are false)")
if ball_pct < 25:
    print("WARNING: the ball was seen in under a quarter of the frames. The shot finder will miss many shots.")
    print("Try BALL_WEIGHTS (a basketball-trained model), a bigger BALL_IMGSZ, or a lower BALL_CONF in the settings.")
elif ball_pct < 60:
    print("Tip: the ball is seen less than 60% of the time. Setting STRIDE = 2 gives the shot finder more ball positions per shot (slower).")''')
_old = """    T, inl = cv2.findHomography(a, b, cv2.RANSAC, 1.0)     # 1 px: a looser value lets small errors pile up over a long pan
    if T is None or inl is None or int(inl.sum()) < 15:
        return None
"""
_new = """    T = None
    for thr, need in ((0.25, 60), (0.5, 40), (1.0, 15)):   # prefer the tightest fit that still has plenty of support: small errors pile up over a long pan
        T_, inl = cv2.findHomography(a, b, cv2.RANSAC, thr)
        if T_ is not None and inl is not None and int(inl.sum()) >= need:
            T = T_
            break
    if T is None:
        return None
"""
assert _old in _t
_t = _t.replace(_old, _new)
_sm_old = "def person_mask(shape, boxes, top_frac):\n    m = np.full(shape, 255, np.uint8)\n    m[: int(shape[0] * top_frac), :] = 0\n"
_sm_new = """# ---- find things stuck to the screen (score bug, logos, clock) so they can't fool the camera-motion measurement ----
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
"""
assert _sm_old in _t
_t = _t.replace(_sm_old, _sm_new)
_cfg_old = 'GS = 0.5 if W > 1500 else 1.0'
_cfg_new = """# ---- tracker settings: keep IDs alive longer, and (botsort) correct for the camera pan before matching ----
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

GS = 0.5 if W > 1500 else 1.0"""
assert _cfg_old in _t
_t = _t.replace(_cfg_old, _cfg_new, 1)
assert 'tracker="bytetrack.yaml"' in _t
_t = _t.replace('tracker="bytetrack.yaml"', 'tracker="my_tracker.yaml"')

_sm_a = 'tracks = pd.DataFrame(records)\n'
assert _sm_a in _t
_t = _t.replace(_sm_a, _sm_a + """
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
""",1)
_o1 = "    fb = {}\n    if len(xyxy):"
assert _o1 in _t
_t = _t.replace(_o1, "    clean = frame.copy()                     # crop jerseys from this, so the green boxes never get into the pictures\n" + _o1, 1)
_o2 = "        on = (-4 <= cx <= 98) and (-4 <= cy <= 54)\n"
assert _o2 in _t
_t = _t.replace(_o2, """        on = (-COURT_MARGIN_FT <= cx <= 94 + COURT_MARGIN_FT) and (-COURT_MARGIN_FT <= cy <= 50 + COURT_MARGIN_FT)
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
""", 1)
assert "torso_lab(frame, x1, y1, x2, y2)" in _t and "crop = frame[int(max(0, y1))" in _t
_t = _t.replace("torso_lab(frame, x1, y1, x2, y2)", "torso_lab(clean, x1, y1, x2, y2)", 1)
_t = _t.replace("crop = frame[int(max(0, y1))", "crop = clean[int(max(0, y1))", 1)
_o3 = 'tracks = pd.DataFrame(records)\n'
_t = _t.replace(_o3, _o3 + 'print(f"Skipped {n_off_court} detections outside the court lines and {n_overlay} inside the score bug or logos.")\n', 1)
_o4 = 'ball_dets = []'
assert _o4 in _t
_t = _t.replace(_o4, _o4 + '\nn_off_court = n_overlay = 0', 1)
_snap_fn = """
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
"""
_o5 = "records, mats, boxes_by_frame, thumbs, seen = [], {}, {}, {}, {}\n"
assert _o5 in _t
_t = _t.replace(_o5, _snap_fn + _o5, 1)
_o6 = "    Cm = Hc @ M                              # this frame's pixels -> court feet\n"
assert _o6 in _t
_t = _t.replace(_o6, _o6 + """    if SNAP_TO_LINES and not anchored and ((frame_idx - START_FRAME) // STRIDE) % _snap_every == 0:
        _Cn, _ni = snap_court_lines(frame, Cm, xyxy.tolist())
        if _Cn is not None:
            Cm = _Cn
            M = np.linalg.inv(Hc) @ Cm
            n_snapped += 1
        else:
            n_snap_fail += 1
""", 1)
_t = _t.replace('print(f"Skipped {n_off_court}', 'print(f"Court map snapped to the painted lines {n_snapped} times ({n_snap_fail} times it could not see enough lines).")\nprint(f"Skipped {n_off_court}', 1)
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "v38"))
from passA import PASS_A as _PASS_A
from loop_patch import apply as _apply_v38
_t = _apply_v38(_t, _PASS_A)
CODE_TRACK = _t

CODE_VIEW = v2.CODE_VIEW

# v4.9 speed: half precision on the GPU, no tracking video unless asked, progress with time left
_t = CODE_TRACK
_o = 'imgsz=IMGSZ, device=DEVICE, verbose=False)[0]'
assert _t.count(_o) == 1
_t = _t.replace(_o, 'imgsz=IMGSZ, device=DEVICE, half=HALF, verbose=False)[0]')
_o = 'imgsz=BALL_IMGSZ, device=DEVICE, verbose=False)[0]'
assert _t.count(_o) == 1
_t = _t.replace(_o, 'imgsz=BALL_IMGSZ, device=DEVICE, half=HALF, verbose=False)[0]')
_o = '    writer.write(frame)\n'
assert _t.count(_o) == 1
_t = _t.replace(_o, '    if SAVE_TRACKING_VIDEO:\n        writer.write(frame)\n')
_o = '    res = model.track(frame'
assert _t.count(_o) == 1
_t = _t.replace(_o, """    if time.time() - _tick > 30:
        _done = (frame_idx - START_FRAME) / max(1, END_FRAME - START_FRAME)
        _el = time.time() - _t0
        print(f"   {100 * _done:.0f}% done, about {_el / max(_done, 1e-3) * (1 - _done) / 60:.0f} min left", flush=True)
        _tick = time.time()
""" + _o)
_o = 'writer = cv2.VideoWriter("tracked_raw.mp4"'
assert _t.count(_o) == 1
_t = _t.replace(_o, 'import time\n_t0 = _tick = time.time()\n' + _o)
_t = _t.replace('print(f"Processed {n_proc} frames,', 'print(f"Step 3 took {(time.time() - _t0) / 60:.1f} min.")\nprint(f"Processed {n_proc} frames,', 1)
CODE_TRACK = _t
CODE_VIEW = """if SAVE_TRACKING_VIDEO:
    from IPython.display import Video, display
    to_h264("tracked_raw.mp4", "tracked.mp4")
    display(Video("tracked.mp4", embed=True, width=700))
else:
    print("Skipped the tracking video to save time (set SAVE_TRACKING_VIDEO = True in Settings to see it).")"""

# ------------------------------------------------------------------ rim helpers + checks
CODE_HELPERS = r'''if "mats" not in globals():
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
print(f"{len(RIMS)} rim(s) set.")'''

MD_CHECK = r'''## 4. Check that the court mapping and rim hold

This draws the court lines (yellow) and the rim (green circle) on four frames spread across the clip, after tracking. **The yellow lines should sit on the real painted lines, and the green circle on the real rim, whenever the rim is in view.** If they slide away late in the clip, go back to the picker, click a frame near that time (a lane or the center circle in view), and rerun from step 2b.'''

CODE_HELPERS = CODE_HELPERS.rstrip() + """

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
"""

CODE_CHECK = r'''def check_court_overlay():
    fs = sorted(mats)
    pick = [fs[int(i)] for i in np.linspace(0, len(fs) - 1, 4)]
    fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    for ax, f in zip(axs.ravel(), pick):
        fr = draw_court_on(read_frame(f).copy(), mats[f])
        for i in range(len(RIMS)):
            c, w = rim_in_frame(i, f)
            if 0 <= c[0] < W and 0 <= c[1] < H:
                cv2.circle(fr, (int(c[0]), int(c[1])), int(max(4, w / 2)), (0, 255, 0), 2)
        ax.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        ax.set_title(f"t = {f / FPS:.1f}s")
        ax.axis("off")
    plt.tight_layout()
    plt.show()

check_court_overlay()
_ns, _nf = globals().get("n_snapped", 0), globals().get("n_snap_fail", 0)
print(f"Court type: {COURT_TYPE} | snapped to the painted lines {_ns} times, could not {_nf} times.")
print(f"Real rim found and used as a checkpoint in {globals().get('n_rim_seen', 0)} frames.")
if _ns + _nf and _nf > _ns:
    print("Line snapping mostly failed on this floor (busy paint and logos make that common). The rim checkpoints and your clicked frames still hold the map.")
print("Still off somewhere? In the click picker (step 2b) click the court points on 2 or 3 more frames (for example 20 s, 40 s, 60 s) "
      "and rerun from step 2c. Every clicked frame resets the map exactly.")'''

from teams import MD_TEAMS, CODE_TEAMS   # v3.8: per-sighting team votes, track splitting

# ------------------------------------------------------------------ merge tracks into players
MD_MERGE = r'''## 5b. Join broken tracks into players

The tracker gives a player a new ID whenever it loses them for a moment. First it **cuts** tracks where the tracker jumped from one person to another (v4.4): the person suddenly got taller or shorter and stayed that way, the box jumped across the court, or a referee showed up inside a player's track. Then it joins a track that ends to a track that starts soon after, **only when** they are on the same team, about the same height, the new one starts where the old one ended, and there is no other nearly as good match. It never joins two tracks that exist at the same time. Gaps longer than `GAP_MAX_S` are left alone. Each joined group is called a **player ID** from here on.'''

CODE_MERGE = r'''if "cluster" not in tracks.columns:
    raise RuntimeError("Run the teams cell (step 5) first.")

# ---- v4.4 part 1: cut tracks where the tracker jumped from one person to another ----
HEIGHT_JUMP_FT = 0.6   # the person suddenly gets this much taller or shorter, and stays that way
JUMP_FT = 9.0          # the box jumps this far across the court between two sightings under half a second apart
REF_RUN_S = 1.5        # a steady stretch of referee-looking sightings inside a player's track
SPLIT_MIN_N = 10       # sightings needed on each side of a cut

if "id_pre44" not in tracks.columns:
    tracks["id_pre44"] = tracks.id
else:
    tracks["id"] = tracks.id_pre44       # rerunning: start again from step 5's IDs

def _ppf_any(f, x, y):
    if "CAM_P" not in globals() or not CAM_P or "_camf" not in globals():
        return np.nan
    q = cam_project(CAM_P[_camf(int(f))], [[x, y, 0.0], [x, y, CAM_UP * 6.0]])
    return float(np.hypot(*(q[1] - q[0]))) / 6.0

_ok = tracks.on_court & ((tracks.jc_occ == 0) if "jc_occ" in tracks.columns else True)
tracks["h_ft"] = np.nan
_rows = tracks.index[_ok]
tracks.loc[_rows, "h_ft"] = [(r.y2 - r.y1) / k if (k := _ppf_any(r.frame, r.cx, r.cy)) == k and k > 0 else np.nan
                             for r in tracks.loc[_rows, ["frame", "cx", "cy", "y1", "y2"]].itertuples()]

def _cuts(g):
    """frame numbers where this track should be cut"""
    g = g.sort_values("frame")
    f, t = g.frame.values, g.t.values
    cuts = set()
    # (a) a big jump across the court in a short time
    d = np.hypot(np.diff(g.cx.values), np.diff(g.cy.values))
    dt = np.diff(t)
    for i in np.where((d > JUMP_FT) & (dt < 0.5))[0]:
        if i + 1 >= SPLIT_MIN_N // 2 and len(f) - (i + 1) >= SPLIT_MIN_N // 2:
            cuts.add(int(f[i + 1]))
    # (b) a lasting change in height
    hh = g.h_ft.values
    ok = np.isfinite(hh)
    if ok.sum() >= 2 * SPLIT_MIN_N:
        hv, fv = hh[ok], f[ok]
        best, bk = 0.0, None
        for k in range(SPLIT_MIN_N, len(hv) - SPLIT_MIN_N + 1):
            a_, b_ = hv[:k], hv[k:]
            diff = abs(np.median(a_) - np.median(b_))
            spread = max(np.median(np.abs(a_ - np.median(a_))), np.median(np.abs(b_ - np.median(b_))))
            if diff > best and diff >= HEIGHT_JUMP_FT and diff >= 2.5 * spread:
                best, bk = diff, k
        if bk is not None:
            cuts.add(int(fv[bk]))
    # (c) a steady referee stretch inside a player's track (or the other way round)
    if "vote" in g.columns:
        isref = (g.vote.values == "R").astype(float)
        has = g.vote.values != ""
        if has.sum() >= 2 * SPLIT_MIN_N:
            sm = pd.Series(np.where(has, isref, np.nan)).ffill().bfill().rolling(max(3, int(round(FPS / STRIDE))), center=True, min_periods=1).mean().values > 0.5
            ch = [i for i in range(1, len(sm)) if sm[i] != sm[i - 1]]
            edges = [0] + ch + [len(sm)]
            runs = [(edges[j], edges[j + 1] - 1) for j in range(len(edges) - 1)]
            if len(runs) > 1 and all(t[e] - t[s_] >= REF_RUN_S for s_, e in runs):
                cuts |= {int(f[i]) for i in ch}
    return sorted(cuts)

_n_cut, _new = 0, {}
for tid, g in tracks.groupby("id"):
    cs = _cuts(g)
    if not cs:
        continue
    _n_cut += 1
    for n, f0 in enumerate(cs, 1):
        tracks.loc[(tracks.id == tid) & (tracks.frame >= f0) & ((tracks.frame < cs[n]) if n < len(cs) else True), "id"] = int(tid) + 1000000 * n
    _new[int(tid)] = cs
for tid, cs in _new.items():   # keep the pictures and boxes in step with the new IDs
    ths, tfs = thumbs.get(tid, []), thumb_frames.get(tid, [])
    for n in range(len(cs) + 1):
        lo = cs[n - 1] if n else -1
        hi = cs[n] if n < len(cs) else 10 ** 12
        nid = tid + 1000000 * n
        thumbs[nid] = [im for im, f_ in zip(ths, tfs) if lo <= f_ < hi]
        thumb_frames[nid] = [f_ for f_ in tfs if lo <= f_ < hi]
for f_, nid in tracks.loc[tracks.id != tracks.id_pre44, ["frame", "id"]].itertuples(index=False):
    old = int(nid) % 1000000
    if f_ in boxes_by_frame and old in boxes_by_frame[f_]:
        boxes_by_frame[f_][int(nid)] = boxes_by_frame[f_].pop(old)
print(f"Cut {_n_cut} track(s) where the tracker jumped to another person (sudden height change, a jump across the court, or a referee in a player's track).")

# ---- part 2: join broken tracks (stricter than before) ----
GAP_MAX_S = 2.5       # longest gap (seconds) it will bridge between two tracks
V_MAX_FTS = 12.0      # fastest plausible speed for the first second of a gap, feet per second
V_LONG_FTS = 3.0      # beyond one second the allowed movement grows slowly: a long gap needs a nearby match
SLACK_FT = 4.0        # allowance for position error

info = {}
for tid, g in tracks.groupby("id"):
    g = g.sort_values("frame")
    oc_ = g[g.on_court]
    if len(oc_) < 2:
        continue
    info[int(tid)] = dict(f0=int(g.frame.iloc[0]), f1=int(g.frame.iloc[-1]), cl=int(g.cluster.mode().iloc[0]),
                          sx=float(oc_.cx.iloc[:3].median()), sy=float(oc_.cy.iloc[:3].median()),
                          ex=float(oc_.cx.iloc[-3:].median()), ey=float(oc_.cy.iloc[-3:].median()),
                          lab=g[["L", "a", "b"]].median().to_numpy(dtype=float), h=float(g.h_ft.median()) if g.h_ft.notna().sum() >= 3 else np.nan)
succ = {a: [] for a in info}
pred = {b: [] for b in info}
for a, A in info.items():
    if A["cl"] < 0:
        continue
    for b, B in info.items():
        if a == b or B["cl"] != A["cl"]:
            continue
        gap = (B["f0"] - A["f1"]) / FPS
        if gap <= 0 or gap > GAP_MAX_S:
            continue
        dist = float(np.hypot(B["sx"] - A["ex"], B["sy"] - A["ey"]))
        if A["h"] == A["h"] and B["h"] == B["h"] and abs(A["h"] - B["h"]) > HEIGHT_JUMP_FT:
            continue      # clearly a different-sized person
        if dist > SLACK_FT + V_MAX_FTS * min(gap, 1.0) + V_LONG_FTS * max(0.0, gap - 1.0):
            continue
        cost = dist + 3.0 * gap + 0.15 * float(np.nan_to_num(np.linalg.norm(A["lab"] - B["lab"])))
        succ[a].append((cost, b))
        pred[b].append((cost, a))

def clear_winner(lst):
    lst = sorted(lst)
    return len(lst) < 2 or lst[1][0] >= 1.3 * lst[0][0] + 1.0

parent = {int(i): int(i) for i in tracks.id.unique()}
def root(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i

members = {i: [i] for i in parent}
def disjoint(ra, rb):
    return all(info[x]["f1"] < info[y]["f0"] or info[y]["f1"] < info[x]["f0"]
               for x in members[ra] if x in info for y in members[rb] if y in info)

n_links = 0
for a in sorted(succ, key=lambda i: info[i]["f0"]):
    if not succ[a]:
        continue
    cs = sorted(succ[a])
    b = cs[0][1]
    cp = sorted(pred[b])
    if cp[0][1] != a or not clear_winner(cs) or not clear_winner(cp):
        continue
    ra, rb = root(a), root(b)
    if ra == rb or not disjoint(ra, rb):
        continue
    parent[rb] = ra
    members[ra] += members.pop(rb)
    n_links += 1

first_frame = tracks.groupby("id").frame.min()
order = sorted(members, key=lambda r: min(first_frame[m] for m in members[r]))
pid_of = {}
for k, r in enumerate(order, start=1):
    for m in members[r]:
        pid_of[m] = k
tracks["pid"] = tracks.id.map(pid_of).astype(int)
cluster_of_pid = tracks.groupby("pid").cluster.agg(lambda s: int(s.mode().iloc[0])).to_dict()

boxes_by_frame_pid = {}
for r in tracks[["frame", "pid", "x1", "y1", "x2", "y2"]].itertuples(index=False):
    boxes_by_frame_pid.setdefault(int(r.frame), {}).setdefault(int(r.pid), (r.x1, r.y1, r.x2, r.y2))

print(f"{tracks.id.nunique()} tracks joined into {tracks.pid.nunique()} player IDs ({n_links} joins)")
print("Players on each team, longest-seen first (a team has 5 on the floor at a time, so more than 8 or so means broken tracks that could not be joined):")
cnt_pid = tracks[tracks.on_court].groupby("pid").size()
for c in sorted(set(cluster_of_pid.values())):
    ids_c = [p for p, cc in cluster_of_pid.items() if cc == c and p in cnt_pid.index]
    print(f"  group {c}: {len(ids_c)} player IDs")'''

# ------------------------------------------------------------------ automatic shot finder
MD_AUTO = r'''## 6. Find the shots automatically

The ball's position in each frame is carried into a steady "camera-free" picture, then the notebook looks for stretches where the ball flies along a gravity-like curve and arrives at the rim. For each one it works out:
- **made or missed** (did the ball come down through the rim, or beside it)
- **release time and shooter** (the player whose hands the ball's path traces back to)
- **possession time** before the shot, to separate catch-and-shoot from off-the-dribble

Each shot gets a **high or low confidence**. Low means "look at this one"; you review the athlete's shots in step 8.'''

CODE_AUTO = r'''if "RIM_REF" not in globals():
    raise RuntimeError("Run the rim helper cell (after step 3) first.")
if "pid" not in tracks.columns:
    raise RuntimeError("Run the join-players cell (step 5b) first.")
if not ball_dets:
    raise RuntimeError("The detector never found the ball. See BALL_WEIGHTS in the settings.")

from collections import defaultdict

DT = STRIDE / FPS
MIN_FRAMES = 4          # the ball must be seen in at least this many frames of a flight
G_RW = (4.0, 18.0)      # allowed gravity strength, in rim-widths per second squared (about 9.7 for a real ball)
NEAR_RIM = 4.0          # a flight must come within this many rim-widths of the rim
rng = np.random.default_rng(0)

if "rot_map" in globals():
    _to_ref = lambda f, xy: rot_map(f, CAM_REF_F, xy)
    _from_ref = lambda f, xy: rot_map(CAM_REF_F, f, xy)
    _between = lambda f1, f2, xy: rot_map(f1, f2, xy)
else:
    _to_ref = lambda f, xy: hmap(G_of(f), xy)
    _from_ref = lambda f, xy: hmap(Ginv_of(f), xy)
    _between = lambda f1, f2, xy: hmap(Ginv_of(f2), hmap(G_of(f1), xy))
_why = defaultdict(lambda: defaultdict(int))     # why each possible shot was turned down, per basket
# ---- ball detections in the steady picture ----
bd = pd.DataFrame(ball_dets)
ff_all, tt_all = bd.frame.to_numpy(), bd.t.to_numpy()
xy_all = bd[["x", "y"]].to_numpy()
ref = np.zeros((len(bd), 2))
for f in np.unique(ff_all):
    m_ = ff_all == f
    ref[m_] = _to_ref(int(f), xy_all[m_])
bd["u0"], bd["v0"] = ref[:, 0], ref[:, 1]

# a ball sitting on a rack or the floor shows up in the same steady-picture spot for a long time: drop those
bd["static"] = False
binmap = defaultdict(list)
for i_, (a_, b_) in enumerate(zip(np.floor(ref[:, 0] / 12).astype(int), np.floor(ref[:, 1] / 12).astype(int))):
    binmap[(a_, b_)].append(i_)
for (a_, b_), idxs in binmap.items():
    near = [j for da in (-1, 0, 1) for db in (-1, 0, 1) for j in binmap.get((a_ + da, b_ + db), [])]
    if len(np.unique(ff_all[near])) >= 10 and np.ptp(tt_all[near]) >= 3.0:
        bd.loc[idxs, "static"] = True
mv = bd[~bd.static].reset_index(drop=True)
mv_frames = mv.frame.to_numpy()
print(f"{len(bd)} ball detections, {int(bd.static.sum())} dropped as stationary")

def ransac_flight(T, U, V, rw, iters=500):
    n = len(T)
    if n < MIN_FRAMES:
        return None
    tol = max(4.0, 0.30 * rw)
    best, best_score = None, 0
    for _ in range(iters):
        ii = rng.choice(n, 3, replace=False)
        ts = T[ii]
        if np.ptp(ts) < 0.3 or len(np.unique(np.round(ts / DT))) < 3:
            continue
        try:
            c2, c1, c0 = np.linalg.solve(np.vander(ts, 3), V[ii])
        except np.linalg.LinAlgError:
            continue
        if not (G_RW[0] * rw <= c2 <= G_RW[1] * rw):
            continue
        a1, a0 = np.polyfit(ts, U[ii], 1)
        res = np.hypot(U - (a1 * T + a0), V - (c2 * T * T + c1 * T + c0))
        inl = res < tol
        score = len(np.unique(np.round(T[inl] / DT)))
        if score > best_score:
            best, best_score = inl, score
    if best is None or best_score < MIN_FRAMES:
        return None
    inl = best
    for _ in range(3):
        pu, pv = np.polyfit(T[inl], U[inl], 1), np.polyfit(T[inl], V[inl], 2)
        new = np.hypot(U - np.polyval(pu, T), V - np.polyval(pv, T)) < tol
        if new.sum() < 4:
            break
        inl = new
    pu, pv = np.polyfit(T[inl], U[inl], 1), np.polyfit(T[inl], V[inl], 2)
    return dict(pu=pu, pv=pv, inl=inl, nf=len(np.unique(np.round(T[inl] / DT))))

def evaluate_flight(m, T, U, V, rc, rw):
    """Does this flight end at the rim? Returns the crossing time, miss distance, and make/miss call, or None."""
    pu, pv = m["pu"], m["pv"]
    c2, c1, c0 = pv
    if not (G_RW[0] * rw <= c2 <= G_RW[1] * rw):
        return "fall speed not like a ball (gravity)"
    Tin = T[m["inl"]]
    t_first, t_last = float(Tin.min()), float(Tin.max())
    if t_last - t_first < 0.4:
        return "ball seen in the air too briefly"
    if c0 - c1 * c1 / (4 * c2) > rc[1] - 0.4 * rw:         # the arc has to rise above the rim
        return "arc never rises above the rim"
    disc = c1 * c1 - 4 * c2 * (c0 - rc[1])
    if disc < 0:
        return "arc never comes down to rim height"
    tcr = (-c1 + np.sqrt(disc)) / (2 * c2)                  # when the ball comes back down to rim height
    if not (t_first - 0.3 <= tcr <= t_last + 1.0):
        return "reaches the rim outside the seen flight"
    dx = float((np.polyval(pu, tcr) - rc[0]) / rw)
    if abs(dx) > 3.5:
        return "passes more than 3.5 rim widths from the rim"
    after = (T > tcr) & (T < tcr + 0.9)
    below = int(((np.abs(U - rc[0]) < 0.9 * rw) & (V > rc[1] + 0.4 * rw) & (V < rc[1] + 6 * rw) & after).sum())
    rise = int(((T > tcr + 0.15) & (T < tcr + 0.9) & (V < rc[1] - 0.6 * rw) & (np.abs(U - rc[0]) < 3 * rw)).sum())
    if abs(dx) <= 0.5:
        made = not (rise >= 1 and below == 0)
    elif abs(dx) <= 0.9:
        made = below >= 1 and rise == 0
    else:
        made = False
    clear = (abs(dx) <= 0.3 and below >= 1) or abs(dx) >= 1.2
    conf = "high" if (m["nf"] >= 6 and clear) else "low"
    return dict(tcr=float(tcr), dx=dx, made=bool(made), conf=conf, nf=int(m["nf"]), below=below, rise=rise, t_first=t_first)

def in_region(bb, x, y):
    x1, y1, x2, y2 = bb
    w, h = x2 - x1, y2 - y1
    return x1 - 0.5 * w <= x <= x2 + 0.5 * w and y1 - 0.4 * h <= y <= y1 + 0.8 * h

bd_by_frame = {int(f): g for f, g in bd.groupby("frame")}

def find_release(m, fc, tc, t_first):
    """Walk the fitted path backwards from the first time we saw the ball. Players whose space the path passes through are
    candidates. The shooter is the candidate the ball was actually seen with just before, then the one the path stays with longest."""
    f0 = snap_frame(tc + t_first)
    cand = {}
    for k in range(int(1.3 / DT) + 1):
        fk = f0 - k * STRIDE
        if fk not in mats:
            break
        Tk = fk / FPS - tc
        loc = np.array([[np.polyval(m["pu"], Tk), np.polyval(m["pv"], Tk)]])
        p = _between(fc, fk, loc)[0]
        for pid_, bb in boxes_by_frame_pid.get(fk, {}).items():
            if in_region(bb, p[0], p[1]):
                c = cand.setdefault(pid_, dict(first=fk, steps=0, support=0, off=abs(p[0] - (bb[0] + bb[2]) / 2) / (bb[2] - bb[0])))
                c["steps"] += 1
    if not cand:
        return None, None
    for pid_, c in cand.items():                         # ball seen with this player in the 0.8 s before the flight
        for j in range(1, int(0.8 / DT) + 1):
            fj = f0 - j * STRIDE
            bb = boxes_by_frame_pid.get(fj, {}).get(pid_)
            if bb is None or fj not in bd_by_frame:
                continue
            c["support"] += sum(1 for q in bd_by_frame[fj].itertuples() if in_region(bb, q.x, q.y))
    pid_, c = max(cand.items(), key=lambda kv: (kv[1]["support"], kv[1]["steps"], -kv[1]["off"]))
    return c["first"], pid_

def possession(pid_, t_rel):
    """How long the shooter had the ball before the shot, and whether he dribbled."""
    sub = bd[(bd.t >= t_rel - 4.0) & (bd.t <= t_rel + 0.05)]
    near = []
    for r in sub.itertuples():
        f = int(r.frame)
        bb = boxes_by_frame_pid.get(f, {}).get(pid_)
        if bb is None:
            continue
        x1, y1, x2, y2 = bb
        w, h = x2 - x1, y2 - y1
        if x1 - 0.5 * w <= r.x <= x2 + 0.5 * w and y1 - 0.3 * h <= r.y <= y2:
            near.append((r.t, r.y > y1 + 0.55 * h))
    if not near:
        return None, None
    near.sort()
    if t_rel - near[-1][0] > 0.7:
        return None, None
    chain = [near[-1]]
    for item in reversed(near[:-1]):
        if chain[-1][0] - item[0] > 0.9:
            break
        chain.append(item)
    return chain[-1][0], any(low for _, low in chain)

events = []
ARC_PTS = {}   # v4.9: the ball sightings on each accepted shot arc, for teaching the ball model
# v4.11: which basket is each rim click? (worked out again here, in case step 2 was rerun after step 3)
for _j, _r in enumerate(RIMS):
    if "hoop" not in _r:
        _f = snap_frame(_r["sec"])
        _c = (np.array(_r["left"], float) + np.array(_r["right"], float)) / 2
        _r["hoop"] = 0 if hmap(mats[_f], [_c])[0][0] < 47 else 1
_one_rim = sorted({RIMS[j]["hoop"]: j for j in range(len(RIMS))}.values())   # several rim clicks on the same basket = one basket
print("Watching " + " and ".join("the " + ("left" if RIMS[j]["hoop"] == 0 else "right") + " basket" for j in _one_rim) + ".")
if len(_one_rim) < 2:
    print("  Only one basket has a rim click. If both baskets are in the film, add a rim click at the other end in step 2.")
for i in _one_rim:
    anc = []
    for f, g in mv.groupby("frame"):
        c, w = rim_in_frame(i, int(f))
        if (np.hypot(g.x.to_numpy() - c[0], g.y.to_numpy() - c[1]) / w < NEAR_RIM).any():
            anc.append(int(f))
    groups, cur = [], anc[:1]
    for f in anc[1:]:
        if f - cur[-1] > 1.2 * FPS:
            groups.append(cur)
            cur = [f]
        else:
            cur.append(f)
    if cur:
        groups.append(cur)
    for grp in groups:
        fc = grp[len(grp) // 2]
        tc = fc / FPS
        sel = (mv_frames >= grp[0] - 2.2 * FPS) & (mv_frames <= grp[-1] + 0.8 * FPS)
        pts = mv[sel]
        _why[i]["times the ball came near this rim"] += 1
        if len(pts) < MIN_FRAMES:
            _why[i]["too few ball sightings around that moment"] += 1
            continue
        loc = _from_ref(fc, pts[["u0", "v0"]].to_numpy())
        T, U, V = pts.t.to_numpy() - tc, loc[:, 0], loc[:, 1]
        rc, rw = rim_in_frame(i, fc)
        alive = np.ones(len(T), bool)
        for _round in range(2):
            idx = np.where(alive)[0]
            if len(idx) < MIN_FRAMES:
                break
            m = ransac_flight(T[idx], U[idx], V[idx], rw)
            if m is None:
                _why[i]["no ball arc fits (ball seen in too few frames, or the points don't form an arc)"] += 1
                break
            alive[idx[m["inl"]]] = False
            m["inl"] = np.isin(np.arange(len(T)), idx[m["inl"]])
            ev = evaluate_flight(m, T, U, V, rc, rw)
            if isinstance(ev, str):
                _why[i][ev] += 1
                continue
            _why[i]["accepted as a shot"] += 1
            f_rel, pid_ = find_release(m, fc, tc, ev["t_first"])
            t_rel = None if f_rel is None else f_rel / FPS
            catch_t, dribble = (None, None) if pid_ is None else possession(pid_, t_rel)
            ARC_PTS[(int(i), round(float(tc + ev["tcr"]), 2))] = pts[m["inl"]][["frame", "x", "y", "w", "h", "conf"]].to_numpy().tolist()
            events.append(dict(t=t_rel, t_cross=tc + ev["tcr"], rim=i, made=ev["made"], conf=ev["conf"], dx_rw=round(ev["dx"], 2), below=ev["below"], rise=ev["rise"],
                               frames_seen=ev["nf"], shooter_pid=pid_, catch_t=None if dribble else catch_t,
                               shot_type=("unknown" if dribble is None else "off the dribble" if dribble else "catch and shoot"),
                               possession_s=None if catch_t is None else round(t_rel - catch_t, 2)))

events.sort(key=lambda e: e["t_cross"])
kept = []
for e in events:                                    # one shot can be found twice: keep the better-seen one
    if kept and e["rim"] == kept[-1]["rim"] and e["t_cross"] - kept[-1]["t_cross"] < 1.0:
        if e["frames_seen"] > kept[-1]["frames_seen"]:
            kept[-1] = e
        continue
    kept.append(e)
auto_shots = pd.DataFrame(kept)
print("What happened near each basket:")
for i in _one_rim:
    side = "left" if RIMS[i].get("hoop", 0) == 0 else "right"
    print(f"  {side} basket:", dict(_why[i]) or "the ball never came near it")
if len(auto_shots) == 0:
    _bd = pd.DataFrame(ball_dets)
    print("---- Why no shots were found ----")
    print(f"Ball detections: {len(ball_dets)} in {_bd.frame.nunique() if len(_bd) else 0} of {n_proc} frames.")
    print(f"Clip length processed: {(END_FRAME - START_FRAME) / FPS:.0f} s. A 60 s window of a real game often holds only 1 to 3 shots, so set MAX_SECONDS higher (180 to 300) or START_SECONDS near a possession at the basket.")
    print("Rim carried into the first/last frame (pixels):", [tuple(np.round(rim_in_frame(r, f)[0], 0)) for r in range(len(RIMS)) for f in (min(mats), max(mats))])
    print("Look at the court-check pictures in step 4: if the green circles are not on the real hoops at every time, the shot finder cannot work.")
    print("Fix: in the click picker (step 2b) click court points and the rim at a later time too (for example 20 s, 40 s, 60 s), then rerun from step 2c.")
    raise RuntimeError("No shots were found. Usually the ball was seen too rarely (see the ball line in step 3), the rim points are off at that time, or the window had no shot near the hoop.")
auto_shots.insert(0, "sid", range(1, len(auto_shots) + 1))
n_noshooter = int(auto_shots.shooter_pid.isna().sum())
if len(auto_shots) and globals().get("LEARNED"):
    if LEARNED.get("made") is not None and {"dx_rw", "below", "rise"} <= set(auto_shots.columns):
        _X = np.c_[auto_shots.dx_rw.abs().fillna(9), (auto_shots.below.fillna(0) > 0), (auto_shots.rise.fillna(0) > 0)].astype(float)
        auto_shots["made"] = LEARNED["made"].predict(_X).astype(bool)
    if LEARNED.get("catch_max_s") is not None and "possession_s" in auto_shots.columns:
        _ps = auto_shots.possession_s
        auto_shots.loc[_ps.notna(), "shot_type"] = np.where(_ps[_ps.notna()] <= LEARNED["catch_max_s"], "catch and shoot", "off the dribble")
    print("Used what past reviews taught it:", ", ".join(k for k, v in LEARNED.items() if v is not None and k != "open_ft") or "nothing yet")
print(f"Found {len(auto_shots)} shots: {int(auto_shots.made.sum())} look like makes, {int((~auto_shots.made).sum())} like misses; "
      f"{int((auto_shots.conf == 'low').sum())} are low confidence; {n_noshooter} with no shooter identified.")
auto_shots'''

# ------------------------------------------------------------------ pick the athlete + review
MD_PICK = r'''## 7. Pick your athlete

Below is one card per player ID that took a shot, with up to three pictures of that player at release. Find your athlete and note his **player ID(s)**. If he shows up under more than one ID (he left the picture and came back), list all of them. Then set `ATHLETE_PIDS` in the next cell.'''

CODE_SHEET = r'''def crop_at(f, pid_, pad=0.25):
    bb = boxes_by_frame_pid.get(f, {}).get(pid_)
    if bb is None:
        return None
    x1, y1, x2, y2 = bb
    w, h = x2 - x1, y2 - y1
    fr = read_frame(f)
    c = fr[int(max(0, y1 - pad * h)):int(min(H, y2 + pad * h)), int(max(0, x1 - pad * w)):int(min(W, x2 + pad * w))]
    return cv2.resize(c, (96, 192)) if c.size else None

sh = auto_shots[auto_shots.shooter_pid.notna()].copy()
sh["shooter_pid"] = sh.shooter_pid.astype(int)
summ = sh.groupby("shooter_pid").agg(shots=("sid", "size"), makes=("made", "sum"))
summ["group"] = [cluster_of_pid.get(p, -1) for p in summ.index]
summ = summ.sort_values(["group", "shots"], ascending=[True, False])
if len(summ) == 0:
    raise RuntimeError(
        f"No shot has a shooter yet: step 6 found {len(auto_shots)} shot(s), and none could be tied to a player. "
        "Look at step 6's printout. With 0 shots, the clip is probably too short (set MAX_SECONDS to 180-300) or the rim is off "
        "in the court check (step 4). With shots but no shooter, the shooter was not on a team in step 5 "
        "(check the strips, or fix them with CLUSTER_OVERRIDE).")

cols = 6
rows = int(np.ceil(len(summ) / cols))
fig, axs = plt.subplots(rows, cols, figsize=(2.9 * cols, 3.6 * rows), squeeze=False)
for ax in axs.ravel():
    ax.axis("off")
for ax, (p, r) in zip(axs.ravel(), summ.iterrows()):
    crops = []
    for t_ in sh[sh.shooter_pid == p].t.head(3):
        cr = crop_at(snap_frame(t_), p)
        if cr is not None:
            crops.append(cr)
    ax.imshow(cv2.cvtColor(np.hstack(crops), cv2.COLOR_BGR2RGB) if crops else np.zeros((192, 96, 3), np.uint8))
    ax.set_title(f"player ID {p}  |  group {int(r.group)}\n{int(r.shots)} shots, {int(r.makes)} look made", fontsize=9)
plt.tight_layout()
plt.show()'''

CODE_ATHLETE = r'''ATHLETE_NAME = "Athlete"     # used in titles
ATHLETE_PIDS = []            # player ID(s) from the sheet above, e.g. [7, 12]

if not ATHLETE_PIDS:
    raise ValueError("Set ATHLETE_PIDS to your athlete's player ID(s) from the sheet above, then run this cell again.")
mine = auto_shots[auto_shots.shooter_pid.isin(ATHLETE_PIDS)]
print(f"{len(mine)} shots found for {ATHLETE_NAME}: {int(mine.made.sum())} look made, {int((mine.conf == 'low').sum())} low confidence.")'''

MD_REVIEW = r'''## 8. Review the athlete's shots

Each row is one shot: on the left the shooter at release (yellow box), on the right a close-up of the rim with the ball's detected positions (dots, early = blue, late = red) and the rim (green circle). **Check three things:** is that really your athlete, did the ball really go in (or miss) as stated, and is it a real shot. Low-confidence shots are marked.

Then fix mistakes in the cell after this, using the shot numbers (`#`) in the titles.'''

CODE_REVIEW = r'''def review_sheet(df, per_fig=4):
    for k0 in range(0, len(df), per_fig):
        sub = df.iloc[k0:k0 + per_fig]
        fig, axs = plt.subplots(len(sub), 2, figsize=(13, 3.7 * len(sub)), squeeze=False)
        for axr, r in zip(axs, sub.itertuples()):
            f1 = snap_frame(r.t)
            fr = read_frame(f1).copy()
            bb = boxes_by_frame_pid.get(f1, {}).get(int(r.shooter_pid))
            if bb is not None:
                cv2.rectangle(fr, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), (0, 255, 255), 4)
            axr[0].imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            axr[0].set_title(f"#{r.sid}   release at {r.t:.1f}s   player ID {int(r.shooter_pid)}", fontsize=10)
            axr[0].axis("off")
            f2 = snap_frame(r.t_cross)
            fr2 = read_frame(f2).copy()
            c, w = rim_in_frame(int(r.rim), f2)
            axr[1].imshow(cv2.cvtColor(fr2, cv2.COLOR_BGR2RGB))
            axr[1].add_patch(plt.Circle((c[0], c[1]), max(3, w / 2), fill=False, color="lime", lw=2))
            near = bd[(bd.frame >= f2 - 6 * STRIDE) & (bd.frame <= f2 + 4 * STRIDE)]
            if len(near):
                # show where each of those detections was, in this frame's pixels
                pts = []
                for q in near.itertuples():
                    pts.append(hmap(Ginv_of(f2), [[q.u0, q.v0]])[0])
                pts = np.array(pts)
                axr[1].scatter(pts[:, 0], pts[:, 1], c=near.frame.to_numpy(), cmap="coolwarm", s=22, zorder=5)
            axr[1].set_xlim(c[0] - 7 * w, c[0] + 7 * w)
            axr[1].set_ylim(c[1] + 6 * w, c[1] - 8 * w)
            axr[1].set_title(f"auto call: {'MADE' if r.made else 'MISSED'} ({r.conf} confidence; ball passed {r.dx_rw:+.1f} rim-widths from the center)", fontsize=10)
            axr[1].axis("off")
        plt.tight_layout()
        plt.show()

review_sheet(mine)'''

CODE_FIXES = r'''# Fix mistakes here, using the shot numbers (#) from the titles above. Examples:
#   FIXES = {3: dict(made=False), 5: dict(drop=True), 7: dict(shooter=12)}
#     made=False / True : the ball result was wrong      drop=True : not a real shot      shooter=12 : that player ID took it
# ADD_SHOTS are shots the finder missed (read the time off the video): dict(t=123.4, made=True, pid=7)
# To also correct shots by other players, they are fixed the same way (use the # from auto_shots above).
FIXES = {}
ADD_SHOTS = []'''

# ------------------------------------------------------------------ measure
MD_ANALYZE = r'''## 9. Measure each shot

For each shot: where it was taken, the nearest defender at release (in feet), and whether it was open or contested. If no defender is visible, or the shooter is at the edge of the frame, the shot is marked **unknown** rather than guessed. This runs for every shot the finder found (teammates' shots become the comparison group) and then the athlete's shots are pulled out.'''

CODE_ANALYZE = r'''if not globals().get("ATHLETE_PIDS"):
    raise RuntimeError("Finish step 7 first: put your athlete's ID(s) in ATHLETE_SEED and rerun that cell.")
WINDOW = 1              # average positions over +-1 processed frame around the release
DEFENSE_GROUP = None    # None = automatic (largest group that is not the shooter's team)

if "mine" not in globals():
    raise RuntimeError("Pick your athlete first (step 7).")

group_counts = tracks[tracks.on_court & (tracks.cluster >= 0)].groupby("cluster").size()

def analyze_shot(s):
    f0 = snap_frame(s["t"])
    frames = [f0 + k * STRIDE for k in range(-WINDOW, WINDOW + 1)]
    sub = tracks[tracks.frame.isin(frames) & tracks.on_court]
    out = dict(sid=s["sid"], t=round(s["t"], 2), shooter=s["shooter"], made=bool(s["made"]), conf=s["conf"], src=s["src"],
               shot_type=s["shot_type"], rim=s["rim"])
    sh_ = sub[sub.pid == s["shooter"]]
    if sh_.empty:
        return {**out, "status": "shooter not tracked at release"}
    team = int(sh_.cluster.iloc[0])
    if team < 0:
        return {**out, "status": "shooter is in an ignored group"}
    sx, sy = float(sh_.cx.median()), float(sh_.cy.median())
    zone, dist, hx, hy = classify_zone(sx, sy)
    pts_sb = s.get("pts")
    if pts_sb == 3 and "3" not in zone:            # the scoreboard says three: trust it over the feet
        zone = "Corner 3" if hx <= 14 else ("Top 3" if abs(hy - 25) <= 9 else "Wing 3")
    elif pts_sb == 2 and "3" in zone:
        zone = "Mid-range"
    if DEFENSE_GROUP is not None:
        dg = DEFENSE_GROUP
    else:
        cands = group_counts.drop(labels=[team], errors="ignore")
        dg = int(cands.idxmax()) if len(cands) else None
    d = sub[(sub.cluster == dg) & (sub.pid != s["shooter"])] if dg is not None else sub.iloc[0:0]
    pos = d.groupby("pid")[["cx", "cy"]].median()
    dists = np.hypot(pos.cx - sx, pos.cy - sy) if len(pos) else pd.Series(dtype=float)
    px, py = float(sh_.px.median()), float(sh_.py.median())
    edge = px < 0.06 * W or px > 0.94 * W or py > 0.97 * H
    nearest = float(dists.min()) if len(dists) else None
    if nearest is None:
        status = "unknown"
    elif nearest < OPEN_FT:
        status = "contested"
    elif edge:
        status = "unknown"
    else:
        status = "open"
    catch = s.get("catch_t")
    return {**out, "team": team, "zone": zone, "dist_hoop_ft": round(dist, 1), "x_ft": round(hx, 1), "y_ft": round(hy, 1),
            "nearest_def_ft": None if nearest is None else round(nearest, 1),
            "defender_id": None if nearest is None else int(dists.idxmin()),
            "defenders_seen": int(len(dists)), "edge": bool(edge), "status": status,
            "catch_to_shot_s": None if catch is None else round(s["t"] - catch, 2)}

pool = []
for r in auto_shots.itertuples():
    fx = FIXES.get(r.sid, {})
    if fx.get("drop") or pd.isna(r.shooter_pid) or pd.isna(r.t) or getattr(r, "shot_kind", "field goal") == "free throw":
        continue
    _pt = getattr(r, "sb_points", np.nan)
    pool.append(dict(sid=int(r.sid), t=float(r.t), shooter=int(fx.get("shooter", r.shooter_pid)), made=bool(fx.get("made", r.made)),
                     catch_t=None if pd.isna(r.catch_t) else float(r.catch_t), conf=r.conf, shot_type=r.shot_type, rim=int(r.rim),
                     src="fixed" if fx else ("scoreboard" if "scoreboard" in str(getattr(r, "src_note", "")) else "auto"),
                     pts=None if pd.isna(_pt) or fx.get("made") is False else int(_pt)))
for k, a in enumerate(ADD_SHOTS):
    pool.append(dict(sid=1000 + k, t=float(a["t"]), shooter=int(a["pid"]), made=bool(a["made"]), catch_t=a.get("catch_t"),
                     conf="manual", shot_type="unknown", rim=0, src="manual"))
all_df = pd.DataFrame([analyze_shot(s) for s in pool])
all_df["is_athlete"] = all_df.shooter.isin(ATHLETE_PIDS)
shots_df = all_df[all_df.is_athlete].reset_index(drop=True)
print(f"Measured {len(all_df)} shots in total, {len(shots_df)} by {ATHLETE_NAME}.")
shots_df'''

# ------------------------------------------------------------------ results
MD_SUMMARY = r'''## 10. Results: tables and shot chart

Percentages from fewer than 8 attempts are flagged as small samples. One game rarely has enough shots per zone, so use this on several games before trusting any single number. The teammate rows are automatic and unreviewed: use them as context only.'''

CODE_SUMMARY = r'''from IPython.display import display

MIN_ATT = 8
ok = shots_df[shots_df.zone.notna()].copy() if "zone" in shots_df else shots_df.iloc[0:0].copy()
bad = shots_df[~shots_df.index.isin(ok.index)]
if len(bad):
    print("Shots that could not be measured:")
    display(bad[["sid", "t", "shooter", "status"]])

def table(by, frame=None):
    fr = ok if frame is None else frame
    t = fr.assign(made_i=fr.made.astype(int)).groupby(by).agg(attempts=("made_i", "size"), makes=("made_i", "sum"))
    t["fg_pct"] = (100 * t.makes / t.attempts).round(1)
    t["note"] = np.where(t.attempts < MIN_ATT, "small sample", "")
    return t

if len(ok):
    ok["all"] = "All shots"
    print(f"{ATHLETE_NAME}: overall"); display(table("all"))
    print("Open vs contested (open = nearest defender at least %.1f ft away)" % OPEN_FT); display(table("status"))
    print("By zone"); display(table("zone"))
    print("By shot type (an estimate from how long he had the ball)"); display(table("shot_type"))
    c2s = ok.catch_to_shot_s.dropna()
    if len(c2s):
        print(f"Catch-to-shot: average {c2s.mean():.2f} s over {len(c2s)} catch-and-shoot attempts")
    team_ids = sorted(set(ok.team.dropna().astype(int)))
    mates = all_df[(~all_df.is_athlete) & all_df.zone.notna() & all_df.team.isin(team_ids)].copy()
    if len(mates):
        mates["all"] = "Teammates (automatic, unreviewed)"
        print("Teammates, for context"); display(table("all", mates))
        print("Teammates, open vs contested"); display(table("status", mates))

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
    print("No shots could be measured. Check the athlete's player IDs and the review step.")'''

MD_CLIPS = r'''## 11. Export clips and results

One clip per shot, 3 seconds either side of the release, with the shooter and nearest defender boxed, the ball detections as dots, and the measurement on screen. These are the "proof" behind each number.'''

CODE_CLIPS = r'''import shutil
CLIP_PAD = 3.0
shutil.rmtree("clips", ignore_errors=True)
os.makedirs("clips")
bd_by_frame = {int(f): g for f, g in bd.groupby("frame")}

def box_near(pid_, pf):
    """Box for a player at a processed frame, or the closest one within a few frames (detectors miss people briefly)."""
    for k in (0, -1, 1, -2, 2):
        bb = boxes_by_frame_pid.get(pf + k * STRIDE, {}).get(int(pid_))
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
    banner = f"{str(r.status).upper()} | {dtxt} | {r.zone} | {r.shot_type}"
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
        if pf in bd_by_frame:
            for q in bd_by_frame[pf].itertuples():
                cv2.circle(fr, (int(q.x), int(q.y)), 5, (0, 165, 255), -1)
        if pf in mats and len(RIMS):
            c, w = rim_in_frame(int(r.rim), pf)
            if 0 <= c[0] < W and 0 <= c[1] < H:
                cv2.circle(fr, (int(c[0]), int(c[1])), int(max(4, w / 2)), (0, 255, 0), 2)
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
all_df.to_csv("all_shots_automatic.csv", index=False)
shutil.make_archive("shot_clips", "zip", "clips")
print("Wrote shots.csv (athlete), all_shots_automatic.csv (everyone), shot_clips.zip, and", len(made_files), "clips in the clips folder (see the Files panel).")'''

from athlete import MD_PICK4, CODE_ATHLETE4
from review import MD_REVIEW4, CODE_REVIEW4, CODE_APPLY4
from learn import MD_LEARN, CODE_LEARN
from debugzip import MD_DEBUGZIP, CODE_DEBUGZIP
CODE_ATHLETE4 = "import sys, subprocess\n" + CODE_ATHLETE4
CODE_FIXES = """# Shots the finder missed entirely: read the release time off the video and add them here, e.g.
#   ADD_SHOTS = [dict(t=123.4, made=True, pid=7)]       (pid = one of your athlete's player IDs)
# Everything else (made/missed, wrong player, not a shot, zone, open/contested, catch/dribble) is fixed in the review screen (step 9).
FIXES = {}
ADD_SHOTS = []"""
assert "## 9. Measure each shot" in MD_ANALYZE
MD_ANALYZE = MD_ANALYZE.replace("## 9. Measure each shot", "## 8. Measure each shot")


import v48, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'coach'))
import build_coach as _coach
CODE_LEARN13 = v48.make_learn13(_coach.CODE_TRAIN)
CODE_REVIEW48 = v48.FLAG_CODE + CODE_REVIEW4.replace('print(f"Making {len(shots_df)} review clips...")\nfor r in shots_df.itertuples():',
    'print(f"Making {len(_to_review)} review clips...")\nfor r in _to_review.itertuples():').replace(
    "dfd=None if", "why=str(r.flags), dfd=None if").replace(
    "`<div><div class=\"hd\">Shot #${c.sid} at ${c.t}s`", "`<div><div class=\"hd\">Shot #${c.sid} at ${Math.floor(c.t/60)}:${(c.t%60).toFixed(1).padStart(4,'0')}`")
CODE_REVIEW48 = CODE_REVIEW48.replace('(c.dist!==null ? ` | ${c.dist.toFixed(1)} ft from the hoop` : "") +',
    '(c.dist!==null ? ` | ${c.dist.toFixed(1)} ft from the hoop` : "") + (c.why ? `<div style="color:#c2410c;font-weight:600">Check: ${c.why}</div>` : "") +', 1)
assert "_to_review.itertuples" in CODE_REVIEW48 and "Check: ${c.why}" in CODE_REVIEW48
CODE_REVIEW48 = "if len(shots_df) and 'flags' not in shots_df: pass\n" + CODE_REVIEW48
CODE_APPLY48 = CODE_APPLY4.replace(
    'if not _rv:\n    raise RuntimeError("No review found. In the review screen click \'Save review\' (or paste its text into REVIEW_JSON), then run this cell.")',
    'if not _rv and len(globals().get("_to_review", [])):\n    print("No saved review: the flagged shots keep their automatic labels. (In the review screen click \'Save review\', then run this cell again.)")')
assert CODE_APPLY48 != CODE_APPLY4
# 7b: the old click cards, only when the automatic pick failed or you want to correct it
_ath = CODE_ATHLETE4
for line in ['ATHLETE_NAME = "Athlete"     # used in titles\n', 'ATHLETE_NUMBER = None        # e.g. "23": picks your athlete by the numbers step 5c read\n']:
    assert line in _ath, line
    _ath = _ath.replace(line, "")
_ath = _ath.replace("ATHLETE_PIDS = []            # optional: list every player ID yourself instead of clicking",
                    "ATHLETE_PIDS = []            # optional: list every player ID yourself instead of clicking\nATHLETE_SEED = list(ATHLETE_SEED) or list(globals().get('ATHLETE_STRONG', []))")
_old_pick = """if not ATHLETE_PIDS:
    ATHLETE_PIDS = seeds if _clicked else seeds + suggested"""
assert _old_pick in _ath
_ath = _ath.replace(_old_pick, """if _clicked:
    ATHLETE_PIDS = seeds                 # your clicks replace the automatic pick
elif not ATHLETE_PIDS:
    ATHLETE_PIDS = list(_auto_pids) or seeds + suggested""")
_ath = _ath.replace("ATHLETE_PIDS = []            # optional: list every player ID yourself instead of clicking",
                    "ATHLETE_PIDS = []            # optional: list every player ID yourself instead of clicking\n_auto_pids = list(globals().get('_AUTO_PIDS_SAVED', []))")
import textwrap
_ath = ("SHOW_CARDS = False           # True = show the click cards even though step 7 found him\n"
        "_AUTO_PIDS_SAVED = list(globals().get('_AUTO_PIDS_SAVED') or [])\n"
        "if globals().get('ATHLETE_AUTO_OK') and not SHOW_CARDS and not os.path.exists('athlete_picks.json'):\n"
        "    ATHLETE_PIDS = list(_AUTO_PIDS_SAVED)\n    mine = auto_shots[auto_shots.shooter_pid.isin(ATHLETE_PIDS)] if len(auto_shots) else auto_shots\n"
        "    print(f'Step 7 found {ATHLETE_NAME} automatically ({len(ATHLETE_PIDS)} pieces), so no cards. Set SHOW_CARDS = True to see them.')\n"
        "else:\n" + textwrap.indent(_ath, "    "))
MD_PICK48 = """## 7b. Only if step 7 couldn't find your athlete, or picked someone else

Shows a card for each player. Click every card that is your athlete (they turn green and save themselves), run again for suggestions, then go on. Clicking here replaces step 7's automatic pick."""

CELLS = [
    ("markdown", MD_INTRO),
    ("code", CODE_INSTALL),
    ("markdown", MD_SETTINGS),
    ("code", CODE_SETTINGS),
    ("code", CODE_LOAD),
    ("code", CODE_COURT),
    ("markdown", MD_TIMELINE),
    ("code", CODE_TIMELINE),
    ("markdown", pc.MD_PICK),
    ("code", pc.CODE_PICKER),
    ("markdown", pc.MD_FIT),
    ("code", pc.CODE_FIT),
    ("markdown", MD_TRACK),
    ("code", CODE_MODEL),
    ("code", CODE_TRACK),
    ("code", CODE_VIEW),
    ("code", CODE_HELPERS),
    ("markdown", MD_CHECK),
    ("code", CODE_CHECK),
    ("markdown", MD_TEAMS),
    ("code", CODE_TEAMS),
    ("markdown", MD_MERGE),
    ("code", CODE_MERGE),
    ("markdown", v48.MD_FINGER),
    ("code", v48.CODE_FINGER),
    ("markdown", v48.MD_ROSTER2),
    ("code", v48.CODE_ROSTER2),
    ("markdown", MD_LEARN),
    ("code", CODE_LEARN),
    ("markdown", MD_AUTO),
    ("code", CODE_AUTO),
    ("markdown", v46.MD_SCORE),
    ("code", v46.CODE_SCORE),
    ("markdown", v48.MD_DEADBALL),
    ("code", v48.CODE_DEADBALL),
    ("markdown", v46.MD_GRADE),
    ("code", v46.CODE_GRADE),
    ("markdown", MD_DEBUGZIP),
    ("code", CODE_DEBUGZIP),
    ("markdown", v48.MD_AUTOATH),
    ("code", v48.CODE_AUTOATH),
    ("markdown", MD_PICK48),
    ("code", _ath),
    ("markdown", MD_ANALYZE),
    ("code", CODE_ANALYZE),
    ("markdown", v48.MD_AUTOREVIEW),
    ("code", CODE_REVIEW48),
    ("code", CODE_APPLY48),
    ("markdown", MD_SUMMARY),
    ("code", CODE_SUMMARY),
    ("markdown", MD_CLIPS),
    ("code", CODE_CLIPS),
    ("markdown", v48.MD_REPORT),
    ("code", v48.CODE_REPORT),
    ("markdown", v46.MD_TOCOACH),
    ("code", v46.CODE_TOCOACH),
    ("markdown", v48.MD_LEARN13),
    ("code", CODE_LEARN13),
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
