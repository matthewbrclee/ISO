# Notebook cell 57, copied as-is for reading. Cells share global variables, so this file does not run alone.

LEARN_FROM_THIS_GAME = True   # False = film you aren't allowed to keep: nothing is saved
TRAIN_NOW = "auto"            # "auto" = train once enough new pictures built up; True = train now; False = never
NEW_PICS_TO_TRAIN = 300       # new pictures needed before an automatic retrain
MAX_PICS_PER_GAME = 400
import glob, shutil, time, re, json, collections
from ultralytics import YOLO
ISO = "/content/drive/MyDrive/ISO" if os.path.isdir("/content/drive/MyDrive") else os.path.abspath("ISO")
DATA, IMG_DIR, WORK = f"{ISO}/ball_dataset", f"{ISO}/ball_dataset/all_images", "/content/iso_work" if os.path.isdir("/content") else os.path.abspath("iso_work")
for d in (DATA, IMG_DIR, WORK):
    os.makedirs(d, exist_ok=True)
GPU = DEVICE != "cpu"
def load_json(p, default):
    try:
        return json.load(open(p))
    except Exception:
        return default
def game_name(fn):
    return re.sub(r"[^a-z0-9]+", "_", os.path.splitext(fn)[0].lower()).strip("_")[:40] or "game"
G_BASE = GAME_NAME
G_ISO = G_BASE + "_iso"

# ---------- 1. harvest this game's trusted ball positions ----------
n_new = 0
if LEARN_FROM_THIS_GAME and globals().get("ARC_PTS"):
    _rv_ = globals().get("_rv") or {}
    want = {}                                   # frame -> (x, y, r, interpolated?)
    n_arcs = 0
    for r in auto_shots.itertuples():
        if pd.isna(getattr(r, "t_cross", np.nan)):
            continue
        d = _rv_.get(int(r.sid)) or {}
        if d.get("reviewed") and d.get("value", {}).get("real") == "false":
            continue                            # you said this wasn't a shot
        trusted = (d.get("reviewed") or (getattr(r, "sb_side", None) is not None and getattr(r, "sb_side", None) == getattr(r, "sb_side", None))
                   or str(r.conf) == "high")
        if not trusted:
            continue
        key = min(ARC_PTS, key=lambda k: (k[0] != int(r.rim), abs(k[1] - float(r.t_cross))), default=None)
        if key is None or key[0] != int(r.rim) or abs(key[1] - float(r.t_cross)) > 0.1:
            continue
        P = np.array(ARC_PTS[key], float)       # frame, x, y, w, h, conf
        if len(P) < 4:
            continue
        n_arcs += 1
        for f, x, y, w, h, c in P:
            want[int(f)] = (x, y, max(3.0, max(w, h) / 2), False)
        # fill the frames in between, including the ones where the model missed the ball
        F = P[:, 0]
        px, py = np.polyfit(F, P[:, 1], 2), np.polyfit(F, P[:, 2], 2)
        res = np.hypot(np.polyval(px, F) - P[:, 1], np.polyval(py, F) - P[:, 2])
        rad = float(np.median(np.maximum(P[:, 3], P[:, 4]) / 2))
        if np.median(res) < 0.6 * rad and np.max(res) < 2 * rad:
            filled = 0
            for f in range(int(F.min()) + 1, int(F.max())):
                if f not in want and filled < 25 and np.min(np.abs(F - f)) <= 3 * STRIDE:
                    want[f] = (float(np.polyval(px, f)), float(np.polyval(py, f)), max(3.0, rad), True)
                    filled += 1
    LABELS_FILE = f"{DATA}/{G_ISO}_labels.json"
    labels = load_json(LABELS_FILE, {})
    todo = sorted(f for f in want if f"{G_ISO}_{f:06d}.jpg" not in labels)
    if len(todo) > MAX_PICS_PER_GAME:
        interp = [f for f in todo if want[f][3]]; seen_ = [f for f in todo if not want[f][3]]
        keep = interp[:MAX_PICS_PER_GAME // 2]
        keep += seen_[::max(1, len(seen_) // (MAX_PICS_PER_GAME - len(keep)))][:MAX_PICS_PER_GAME - len(keep)]
        todo = sorted(keep)
    cap = cv2.VideoCapture(VIDEO)
    for f in todo:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        if not ok:
            continue
        x, y, rr, it = want[f]
        if not (0 <= x < fr.shape[1] and 0 <= y < fr.shape[0]):
            continue
        name = f"{G_ISO}_{f:06d}.jpg"
        cv2.imwrite(os.path.join(IMG_DIR, name), fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        labels[name] = {"ball": [float(x), float(y), float(rr)], "auto": True, "from": "analyzer" + (" (filled in)" if it else "")}
        n_new += 1
    cap.release()
    json.dump(labels, open(LABELS_FILE, "w"))
    n_fill = sum(1 for f in todo if want[f][3])
    print(f"Saved {n_new} ball pictures from {n_arcs} trusted shot arcs ({n_fill} are frames where the model had missed the ball).")
elif LEARN_FROM_THIS_GAME:
    print("No shot arcs from step 6 in this session, so nothing to learn from. (Run steps 3-6 first.)")

# ---------- 2. is it time to retrain? ----------
all_labels = {}
for fn in glob.glob(f"{DATA}/*_labels.json"):
    all_labels.update(load_json(fn, {}))
human = sum(1 for v in all_labels.values() if not v.get("auto"))
STATE = f"{ISO}/training/state.json"
st = load_json(STATE, {})
since = len(all_labels) - int(st.get("n", 0))
go = TRAIN_NOW is True or (TRAIN_NOW == "auto" and since >= NEW_PICS_TO_TRAIN)
print(f"Ball pictures: {len(all_labels)} in total, {since} new since the last training, {human} labeled by hand (the test set).")
if go and human < 50:
    print("Not training yet: there are under 50 hand-labeled pictures to test a new model on, so it couldn't tell if the new model is better. "
          "Label one game in the ISO Ball Coach once (step 3 there) to make that test set.")
    go = False
if go and not GPU and TRAIN_NOW != True:
    print("Not training now: no GPU in this session (training would take hours). It will train in a later game that runs on a GPU.")
    go = False
if not go:
    if TRAIN_NOW == "auto" and since < NEW_PICS_TO_TRAIN:
        print(f"Next upgrade after about {NEW_PICS_TO_TRAIN - since} more new pictures (roughly {max(1, round((NEW_PICS_TO_TRAIN - since) / max(1, n_new or 150)))} more game(s)).")
else:
    # ---------- 3. build the training set ----------
    # hand-labeled pictures from the last 20% of each game = the test set. Pictures this analyzer saved from a
    # game that also has hand labels are left out, so the test can't be "seen" during training.
    DS = f"{WORK}/ball_train"
    shutil.rmtree(DS, ignore_errors=True)
    by_game = collections.defaultdict(list)
    for name in all_labels:
        if os.path.exists(os.path.join(IMG_DIR, name)):
            g, f = name.rsplit("_", 1)
            by_game[g].append((int(f.split(".")[0]), name))
    human_games = {g for g, L in by_game.items() if any(not all_labels[n].get("auto") for _, n in L)}
    counts = {"train": 0, "val": 0}
    for g, lst in by_game.items():
        if g.endswith("_iso") and g[:-4] in human_games:
            print(f"  (left out the analyzer's pictures of {g[:-4]}: that game is in the test set)")
            continue
        lst.sort()
        cut = lst[int(0.8 * len(lst))][0] if len(lst) >= 10 else 10 ** 12
        for f, name in lst:
            split = "val" if f >= cut else "train"
            if split == "val" and all_labels[name].get("auto"):
                if g in human_games:
                    continue
                split = "train"
            for sub in ("images", "labels"):
                os.makedirs(f"{DS}/{sub}/{split}", exist_ok=True)
            src = os.path.join(IMG_DIR, name)
            shutil.copy(src, f"{DS}/images/{split}/{name}")
            h_, w_ = cv2.imread(src).shape[:2]
            b = all_labels[name].get("ball")
            with open(f"{DS}/labels/{split}/{name[:-4]}.txt", "w") as fh:
                if b:
                    fh.write(f"0 {b[0] / w_:.6f} {b[1] / h_:.6f} {2 * b[2] / w_:.6f} {2 * b[2] / h_:.6f}\n")
            counts[split] += 1
    open(f"{DS}/data.yaml", "w").write(f"path: {DS}\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n")
    print(f"Learning from {counts['train']} pictures, testing on {counts['val']} hand-labeled ones it never sees.")
    # 2. train (starting from a model that already knows basketball broadcasts)
    RUNS = f"{ISO}/training"
    STATE = f"{RUNS}/state.json"
    st = load_json(STATE, {})
    last = f"{RUNS}/run/weights/last.pt"
    dev = 0 if GPU else "cpu"
    if st.get("status") == "running" and st.get("n") == len(all_labels) and os.path.exists(last):
        print("Continuing the training that was interrupted...")
        res = YOLO(last).train(resume=True)
    else:
        shutil.rmtree(f"{RUNS}/run", ignore_errors=True)
        os.makedirs(RUNS, exist_ok=True)
        start = "yolov8n.pt"
        try:
            from huggingface_hub import list_repo_files, hf_hub_download
            _rep = "GabrieleGiudici/E-BARD-detection-models"
            start = hf_hub_download(_rep, [f for f in list_repo_files(_rep) if f.endswith(".pt")][0])
        except Exception as e:
            print("(Starting from the general model:", e, ")")
        json.dump({"status": "running", "n": len(all_labels)}, open(STATE, "w"))
        print("Training on the", "GPU" if GPU else "CPU (slow, keep this tab open)", "...")
        res = YOLO(start).train(data=f"{DS}/data.yaml", imgsz=1280 if GPU else 960, epochs=60 if GPU else 25, patience=15,
                                batch=-1 if GPU else 8, device=dev, project=RUNS, name="run", exist_ok=True,
                                workers=2, plots=False, verbose=False)
    best = f"{RUNS}/run/weights/best.pt"
    if os.path.exists(f"{ISO}/iso_ball.pt"):
        shutil.copy(f"{ISO}/iso_ball.pt", f"{ISO}/iso_ball_previous.pt")
    shutil.copy(best, f"{ISO}/iso_ball.pt")
    json.dump({"status": "done", "n": len(all_labels), "when": time.strftime("%Y-%m-%d %H:%M")}, open(STATE, "w"))

    # 3. report card on the test pictures
    def score(path):
        m = YOLO(path)
        ids = [i for i, n in m.names.items() if "ball" in str(n).lower()] or None
        found = has = false = 0
        for ip in glob.glob(f"{DS}/images/val/*.jpg"):
            img = cv2.imread(ip)
            r = m.predict(img, classes=ids, conf=0.25, imgsz=1280 if GPU else 960, device=dev, verbose=False)[0]
            bx = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
            bx = bx[(bx[:, 1] + bx[:, 3]) / 2 < 0.82 * img.shape[0]] if len(bx) else bx
            b = all_labels[os.path.basename(ip)].get("ball")
            hit = np.zeros(len(bx), bool)
            if b:
                has += 1
                if len(bx):
                    hit = np.hypot((bx[:, 0] + bx[:, 2]) / 2 - b[0], (bx[:, 1] + bx[:, 3]) / 2 - b[1]) < max(8, 1.5 * b[2])
                found += bool(hit.any())
            false += int((~hit).sum())
        return found, has, false
    print("\nREPORT CARD (pictures the model never trained on)")
    f_, h_, x_ = score(f"{ISO}/iso_ball.pt")
    print(f"  Your new model: found the ball in {f_} of {h_} ({100 * f_ / max(1, h_):.0f}%), {x_} false alarms")
    if os.path.exists(f"{ISO}/iso_ball_previous.pt"):
        f2, h2, x2 = score(f"{ISO}/iso_ball_previous.pt")
        print(f"  Your previous model: {f2} of {h2} ({100 * f2 / max(1, h2):.0f}%), {x2} false alarms")
        if f2 - 0.5 * x2 > f_ - 0.5 * x_:
            shutil.copy(f"{ISO}/iso_ball_previous.pt", f"{ISO}/iso_ball.pt")
            print("  The previous model scored better, so it stays in use. Label more pictures and train again.")
    print("\nSaved in Google Drive > ISO > iso_ball.pt. The analyzer will use it automatically.")
    print("Step 12-13 done. The next game you analyze uses whichever ball model scored best.")
