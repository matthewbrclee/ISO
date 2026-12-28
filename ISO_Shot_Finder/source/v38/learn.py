MD_LEARN = r'''## 6a. Learn from past reviews (it gets smarter the more you review)

Every time you save a review (step 9), the shots you checked are stored as labels, along with the numbers behind each automatic call: how far the ball passed from the rim center, how far the nearest defender was, how long the shooter held the ball. This cell reads every review you've saved, from every game, and re-tunes three calls:

- **Made or missed**
- **Open or contested** (how far away a defender must be to count as open)
- **Catch-and-shoot or off the dribble**

It only switches to a learned rule when that rule agrees with your past corrections clearly better than the default. Until you've reviewed about 30 shots it changes nothing.

Colab deletes files when the session ends. To keep your labels between sessions, set `USE_DRIVE = True` so they're stored in your Google Drive. The labels hold no video unless you turn on `SAVE_TRAINING_FRAMES` in step 9.'''

CODE_LEARN = r'''import glob, json
USE_DRIVE = False                          # True = keep labels in your Google Drive so they survive between sessions
DRIVE_DIR = "/content/drive/MyDrive/ISO_labels"
LABELS_DIR = "labels"
MIN_LABELS = 30                            # reviewed shots needed before a rule is changed

if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    LABELS_DIR = DRIVE_DIR
os.makedirs(LABELS_DIR, exist_ok=True)

recs = []
for fn in sorted(glob.glob(os.path.join(LABELS_DIR, "*_shots.json"))):
    try:
        recs += json.load(open(fn))
    except Exception as e:
        print("Could not read", fn, e)
recs = [r for r in recs if r.get("human") and r.get("evidence")
        and r["human"].get("real") != "false" and r["human"].get("athlete", "true") != "false"]
print(f"{len(recs)} reviewed shots from {len({r['game'] for r in recs})} game(s) in {LABELS_DIR}.")
LEARNED = {"made": None, "open_ft": None, "catch_max_s": None}

# ---- made or missed: a small model on the ball's path at the rim ----
_mm = [(abs(r["evidence"]["dx_rw"]), (r["evidence"].get("below") or 0) > 0, (r["evidence"].get("rise") or 0) > 0,
        r["human"]["made"] == "true", r["auto"]["made"] == "true")
       for r in recs if r["evidence"].get("dx_rw") is not None]
if len(_mm) >= MIN_LABELS:
    A_ = np.array(_mm, float)
    X_, y_, ya_ = A_[:, :3], A_[:, 3].astype(int), A_[:, 4].astype(int)
    if min(y_.sum(), len(y_) - y_.sum()) >= 8:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_predict
        pred_ = cross_val_predict(LogisticRegression(), X_, y_, cv=5)
        acc_new, acc_old = (pred_ == y_).mean(), (ya_ == y_).mean()
        print(f"Made/missed: the built-in rule matched you {100 * acc_old:.0f}% of the time; a learned rule matches {100 * acc_new:.0f}% (tested on shots it did not learn from).")
        if acc_new > acc_old + 0.02:
            LEARNED["made"] = LogisticRegression().fit(X_, y_)
            print("   -> using the learned made/missed rule.")
    else:
        print("Made/missed: needs at least 8 reviewed makes and 8 misses.")
else:
    print(f"Made/missed: waiting for {MIN_LABELS} reviewed shots (has {len(_mm)}).")

# ---- open or contested: the defender distance that best matches your calls ----
_oc = [(r["evidence"]["nearest_def_ft"], r["human"]["status"] == "open") for r in recs
       if r["evidence"].get("nearest_def_ft") is not None and r["human"].get("status") in ("open", "contested")]
if len(_oc) >= MIN_LABELS:
    d_ = np.array([a for a, _ in _oc]); lab_ = np.array([b for _, b in _oc])
    cands_ = np.arange(2.0, 8.01, 0.25)
    accs_ = np.array([((d_ >= c) == lab_).mean() for c in cands_])
    best_ = float(cands_[int(np.argmax(accs_))])
    acc_old = ((d_ >= OPEN_FT) == lab_).mean()
    print(f"Open/contested: at {OPEN_FT:.2f} ft it matched you {100 * acc_old:.0f}% of the time; at {best_:.2f} ft, {100 * accs_.max():.0f}%.")
    if accs_.max() > acc_old + 0.02:
        LEARNED["open_ft"] = best_
        OPEN_FT = best_
        print(f"   -> open now means the nearest defender is at least {best_:.2f} ft away.")
else:
    print(f"Open/contested: waiting for {MIN_LABELS} reviewed shots with a defender in view (has {len(_oc)}).")

# ---- catch-and-shoot or off the dribble: how long the shooter held the ball ----
_cd = [(r["evidence"]["possession_s"], r["human"]["shot_type"] == "catch and shoot", r["auto"]["shot_type"] == r["human"]["shot_type"])
       for r in recs if r["evidence"].get("possession_s") is not None and r["human"].get("shot_type") in ("catch and shoot", "off the dribble")]
if len(_cd) >= MIN_LABELS:
    p_ = np.array([a for a, _, _ in _cd]); lab_ = np.array([b for _, b, _ in _cd]); acc_old = np.mean([c for _, _, c in _cd])
    cands_ = np.arange(0.3, 3.01, 0.1)
    accs_ = np.array([((p_ <= c) == lab_).mean() for c in cands_])
    best_ = float(cands_[int(np.argmax(accs_))])
    print(f"Catch/dribble: the built-in rule matched you {100 * acc_old:.0f}% of the time; 'held it {best_:.1f} s or less = catch and shoot' matches {100 * accs_.max():.0f}%.")
    if accs_.max() > acc_old + 0.02:
        LEARNED["catch_max_s"] = best_
        print("   -> using the learned catch/dribble rule.")
else:
    print(f"Catch/dribble: waiting for {MIN_LABELS} reviewed shots (has {len(_cd)}).")'''
