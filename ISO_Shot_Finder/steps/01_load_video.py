# Notebook cell 4, copied as-is for reading. Cells share global variables, so this file does not run alone.

import os, subprocess
import cv2, numpy as np, pandas as pd
import matplotlib.pyplot as plt

import shutil
# Detect the GPU without importing torch here: importing it before the install settles can leave it half-loaded and break ultralytics.
DEVICE = 0 if shutil.which("nvidia-smi") else "cpu"
if IMGSZ is None:
    IMGSZ = 960 if DEVICE != "cpu" else 640
MODEL_NAME = "yolov8m.pt" if DEVICE != "cpu" else "yolov8n.pt"
HALF = bool(HALF) and DEVICE != "cpu"
if BALL_IMGSZ is None:
    BALL_IMGSZ = 1280 if DEVICE != "cpu" else 960

if not os.path.exists(VIDEO):
    raise FileNotFoundError(f"{VIDEO} not found. Drag the clip into the Files panel (left sidebar) and match the name in the settings cell.")

# Re-encode once into a clean, seekable file (steady frame rate, a keyframe every half second, at most 1280 px wide).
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

cap = cv2.VideoCapture(VIDEO)
FPS = cap.get(cv2.CAP_PROP_FPS) or 30
NFRAMES = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# The frame count in the file header can be wrong (damaged or half-uploaded files, some web downloads). Find the last frame that really reads.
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

START_FRAME = int(round(START_SECONDS * FPS))
END_FRAME = min(NFRAMES, START_FRAME + int(MAX_SECONDS * FPS))

def to_h264(src, dst):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vcodec", "libx264", "-pix_fmt", "yuv420p", dst], check=True)

def read_frame(idx):
    # the frame count in a file's header is often a few frames too long; step back until a frame reads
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
    return fr

def snap_frame(sec):
    """Nearest frame on the processing grid (every STRIDE frames from the start)."""
    k = max(0, int(round((sec * FPS - START_FRAME) / STRIDE)))
    return START_FRAME + k * STRIDE

print(f"{VIDEO}: {W}x{H}, {FPS:.0f} fps, {NFRAMES / FPS:.0f} s | device: {DEVICE} | model: {MODEL_NAME}")
print(f"Will process {(END_FRAME - START_FRAME) / FPS:.0f} s starting at t={START_SECONDS}s, every {STRIDE} frame(s)")
print(f"Video {VIDEO}: {W}x{H}, {FPS:.1f} fps, {NFRAMES} readable frames = {NFRAMES / FPS:.1f} s long")
