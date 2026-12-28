# Notebook cell 13, copied as-is for reading. Cells share global variables, so this file does not run alone.

from ultralytics import YOLO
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
print("Ball class ids used:", BALL_CLASSES)
