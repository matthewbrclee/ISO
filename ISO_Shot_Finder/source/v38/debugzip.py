MD_DEBUGZIP = r'''### 6b. (Optional) Pack this game up for debugging

If the shot finder misses shots you can see on the video, run this cell. It makes `debug_for_claude.zip` with the ball detections, the camera numbers, the player boxes, and a short piece of the video (`DEBUG_FROM` to `DEBUG_TO` seconds). Download it from the Files panel and upload it to Claude. Pick a stretch that has a few shots in it, ideally one you know was made.'''

CODE_DEBUGZIP = r'''import zipfile, json, subprocess
DEBUG_FROM = START_SECONDS          # seconds: pick a stretch with a few shots in it
DEBUG_TO = START_SECONDS + 60

with zipfile.ZipFile("debug_for_claude.zip", "w", zipfile.ZIP_DEFLATED) as z:
    pd.DataFrame(ball_dets).to_csv("dbg_ball.csv", index=False); z.write("dbg_ball.csv")
    cols = [c for c in ["frame", "t", "id", "pid", "x1", "y1", "x2", "y2", "cx", "cy", "cluster", "on_court"] if c in tracks.columns]
    tracks[cols].to_csv("dbg_tracks.csv", index=False); z.write("dbg_tracks.csv")
    info = dict(W=W, H=H, FPS=FPS, STRIDE=STRIDE, START_FRAME=START_FRAME, END_FRAME=END_FRAME, COURT_TYPE=COURT_TYPE,
                CAM_C=list(map(float, CAM_C)), CAM_UP=float(CAM_UP),
                CAM_P={str(k): list(map(float, v)) for k, v in CAM_P.items()},
                CAM_ANCHORS={str(k): list(map(float, v)) for k, v in CAM_ANCHORS.items()},
                RIMS=[{k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in r.items()} for r in RIMS],
                why={str(k): dict(v) for k, v in _why.items()},
                shots=auto_shots.astype(object).where(auto_shots.notna(), None).to_dict("records") if len(auto_shots) else [],
                DEBUG_FROM=float(DEBUG_FROM))
    json.dump(info, open("dbg_info.json", "w"), default=float); z.write("dbg_info.json")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(DEBUG_FROM), "-i", VIDEO, "-t", str(DEBUG_TO - DEBUG_FROM),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-an", "dbg_clip.mp4"], check=True)
    z.write("dbg_clip.mp4")
print(f"Made debug_for_claude.zip ({os.path.getsize('debug_for_claude.zip') / 1e6:.1f} MB). Download it from the Files panel and upload it to Claude.")'''
