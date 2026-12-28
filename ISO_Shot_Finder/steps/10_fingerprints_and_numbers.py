# Notebook cell 24, copied as-is for reading. Cells share global variables, so this file does not run alone.

FINGERPRINTS = True
READ_NUMBERS_ALL = True
try:
    import torch
    _GPU = torch.cuda.is_available()
except Exception:
    torch, _GPU = None, False
PICS_PER_PLAYER = 10 if _GPU else 6
MIN_BOX_PX = 60
import collections, subprocess, sys

# ---------- the fingerprint model ----------
FP_KIND = None
def _load_fp():
    global FP_KIND
    if torch is None:
        return None
    dev = "cuda" if _GPU else "cpu"
    try:
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval().to(dev)
        FP_KIND = "dinov2"; return m
    except Exception as e:
        print("DINOv2 not available (" + str(e)[:80] + "), trying a smaller model...")
    try:
        import torchvision
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        m.fc = torch.nn.Identity()
        FP_KIND = "resnet18"; return m.eval().to(dev)
    except Exception as e:
        print("No vision model could be loaded (" + str(e)[:80] + "); using color fingerprints (weaker).")
    FP_KIND = "color"
    return None
FP_MODEL = _load_fp() if FINGERPRINTS else None
_MEAN, _STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
def fingerprint(crops):
    """crops: list of BGR pictures -> unit-length vectors"""
    if not crops:
        return np.zeros((0, 8))
    if FP_MODEL is None:
        out = []
        for c in crops:
            hsv = cv2.cvtColor(cv2.resize(c, (32, 64)), cv2.COLOR_BGR2HSV)
            v = np.concatenate([cv2.calcHist([hsv[a:b]], [0, 1], None, [8, 4], [0, 180, 0, 256]).ravel() for a, b in ((0, 21), (21, 42), (42, 64))])
            out.append(v / (np.linalg.norm(v) + 1e-9))
        return np.array(out)
    dev = next(FP_MODEL.parameters()).device
    X = np.stack([(cv2.cvtColor(cv2.resize(c, (112, 224)), cv2.COLOR_BGR2RGB) / 255.0 - _MEAN) / _STD for c in crops]).transpose(0, 3, 1, 2)
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            f = FP_MODEL(torch.tensor(X[i:i + 64], dtype=torch.float32, device=dev))
            outs.append(f.float().cpu().numpy())
    F = np.concatenate(outs)
    return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)

# ---------- the number reader ----------
OCR_OK = False
if READ_NUMBERS_ALL:
    try:
        import easyocr
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "easyocr"], check=False)
        try:
            import easyocr
        except ImportError:
            easyocr = None
    if easyocr is not None:
        if "OCR_READER" not in globals():
            OCR_READER = easyocr.Reader(["en"], gpu=_GPU, verbose=False)
        OCR_OK = True
def read_number(crop):
    h_, w_ = crop.shape[:2]
    t = crop[int(0.12 * h_):int(0.58 * h_), int(0.15 * w_):int(0.85 * w_)]
    if t.shape[0] < 8 or t.shape[1] < 8:
        return None
    t = cv2.resize(t, None, fx=140.0 / t.shape[0], fy=140.0 / t.shape[0], interpolation=cv2.INTER_CUBIC)
    try:
        res = [(bb, s, c) for bb, s, c in OCR_READER.readtext(t, allowlist="0123456789", detail=1, paragraph=False) if s and c >= 0.35]
    except Exception:
        return None
    if not res:
        return None
    res.sort(key=lambda r: min(q[0] for q in r[0]))
    s = "".join(x for _, x, _ in res)[:2]
    return s if 1 <= len(s) <= 2 and float(np.mean([c for _, _, c in res])) >= 0.45 else None

# ---------- pick each player's clearest pictures (nobody overlapping him), spread over time ----------
def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)
_boxes_f = collections.defaultdict(list)
for r in tracks[["frame", "id", "x1", "y1", "x2", "y2"]].itertuples(index=False):
    _boxes_f[int(r.frame)].append((int(r.id), (r.x1, r.y1, r.x2, r.y2)))
_T = tracks[tracks.on_court & (tracks.cluster >= 0)].copy()
_T["bh"] = _T.y2 - _T.y1
_T = _T[(_T.bh >= MIN_BOX_PX) & (_T.x1 > 2) & (_T.x2 < W - 2) & (_T.y1 > 2) & (_T.y2 < H - 2)]
_clean = [all(_iou((r.x1, r.y1, r.x2, r.y2), bb) < 0.10 for i_, bb in _boxes_f[int(r.frame)] if i_ != int(r.id)) for r in _T.itertuples()]
_T = _T[np.array(_clean, bool)] if len(_T) else _T
_req = collections.defaultdict(list)
for p_, g in _T.groupby("pid"):
    g = g.sort_values("t")
    if len(g) > PICS_PER_PLAYER:
        idx = np.linspace(0, len(g) - 1, PICS_PER_PLAYER * 3).astype(int)
        cand = g.iloc[np.unique(idx)]
        cuts = np.linspace(0, len(cand), PICS_PER_PLAYER + 1).astype(int)
        g = pd.concat([cand.iloc[a:b_].loc[[cand.iloc[a:b_].bh.idxmax()]] for a, b_ in zip(cuts[:-1], cuts[1:]) if b_ > a])
    for r in g.itertuples():
        _req[int(r.frame)].append((int(p_), float(r.t), (r.x1, r.y1, r.x2, r.y2)))
print(f"{FP_KIND or 'no'} fingerprints; reading {sum(len(v) for v in _req.values())} clear pictures of {_T.pid.nunique()} player IDs"
      + (" (and their numbers)" if OCR_OK else "") + "...")
SIGHT = collections.defaultdict(list)    # pid -> [(t, crop, number or None)]
_cap = cv2.VideoCapture(VIDEO)
_fs = sorted(_req)
if _fs:
    _cap.set(cv2.CAP_PROP_POS_FRAMES, _fs[0]); _cur = _fs[0]
for fneed in _fs:
    while _cur < fneed:
        _cap.grab(); _cur += 1
    ok, fr = _cap.read(); _cur += 1
    if not ok:
        break
    for p_, t_, (x1, y1, x2, y2) in _req[fneed]:
        c = fr[int(max(0, y1)):int(min(H, y2)), int(max(0, x1)):int(min(W, x2))]
        if c.shape[0] < 20 or c.shape[1] < 8:
            continue
        SIGHT[p_].append((t_, c.copy(), read_number(c) if OCR_OK else None))
_cap.release()
_allc = [(p_, k) for p_, L in SIGHT.items() for k in range(len(L))]
_F = fingerprint([SIGHT[p_][k][1] for p_, k in _allc])
FPS_OF = collections.defaultdict(list)
for (p_, k), f in zip(_allc, _F):
    FPS_OF[p_].append(f)

# ---------- take the uniform out: every teammate wears the same jersey, so subtract the team's average look ----------
# (what's left is what differs between players: build, skin, hair, shoes, sleeves, number)
for c_ in (0, 1):
    _allf = [f for p, L in FPS_OF.items() if cluster_of_pid.get(p) == c_ for f in L]
    if len(_allf) >= 20:
        _mu = np.mean(_allf, axis=0)
        for p in [p for p in FPS_OF if cluster_of_pid.get(p) == c_]:
            FPS_OF[p] = [(f - _mu) / (np.linalg.norm(f - _mu) + 1e-9) for f in FPS_OF[p]]

# ---------- learn how alike two DIFFERENT players look in this game ----------
_span = tracks.groupby("pid").frame.agg(["min", "max"]).to_dict("index")
_frames = tracks.groupby("pid").frame.apply(lambda s: set(s.astype(int))).to_dict()
def _mean_fp(L):
    m = np.mean(L, axis=0); return m / (np.linalg.norm(m) + 1e-9)
_diff = []
_ps = [p for p in FPS_OF if len(FPS_OF[p]) >= 2]
for i, a in enumerate(_ps):
    for b in _ps[i + 1:]:
        if cluster_of_pid.get(a) == cluster_of_pid.get(b) and len(_frames[a] & _frames[b]) > 5:
            _diff.append(float(_mean_fp(FPS_OF[a]) @ _mean_fp(FPS_OF[b])))
_same = [float(np.mean([L[i] @ L[i + 1] for i in range(len(L) - 1)])) for L in (FPS_OF[p] for p in _ps) if len(L) >= 3]
if len(_diff) >= 10:
    FP_DIFF_MED, FP_SAME_TH, FP_SPLIT_TH = float(np.median(_diff)), float(np.percentile(_diff, 95)), float(np.percentile(_diff, 5))
    FP_HAND_TH = float(np.percentile(_diff, 80))
else:
    FP_DIFF_MED, FP_SAME_TH, FP_SPLIT_TH = 0.0, 0.5, -0.5
    FP_HAND_TH = 0.4
FP_GOOD = bool(_same) and len(_diff) >= 10 and float(np.median(_same)) > float(np.percentile(_diff, 75)) + 0.05
print(f"Fingerprint similarity in this game: two different teammates typically {FP_DIFF_MED:.2f} (95% of them below {FP_SAME_TH:.2f}); "
      f"the same player picture to picture {np.median(_same) if _same else float('nan'):.2f}.")
if not FP_GOOD:
    print("  Fingerprints alone can't safely tell players apart in this film, so IDs are only cut where the jersey number changes,"
          " and 5d leans on numbers and clean hand-offs.")

# ---------- split IDs whose fingerprints change partway (the tracker swapped people) ----------
n_split = 0
_next = int(tracks.pid.max()) + 1
for p_ in list(SIGHT):
    L = sorted(zip([s[0] for s in SIGHT[p_]], FPS_OF[p_], [s[2] for s in SIGHT[p_]], [s[1] for s in SIGHT[p_]]), key=lambda z: z[0])
    if len(L) < 6:
        continue
    E = np.array([z[1] for z in L])
    nums_ = [z[2] for z in L]
    best = None
    for i in range(3, len(L) - 2):
        a_n = [n for n in nums_[:i] if n]; b_n = [n for n in nums_[i:] if n]
        num_change = (len(a_n) >= 2 and len(b_n) >= 2 and collections.Counter(a_n).most_common(1)[0][0] != collections.Counter(b_n).most_common(1)[0][0]
                      and collections.Counter(a_n).most_common(1)[0][1] >= 2 and collections.Counter(b_n).most_common(1)[0][1] >= 2)
        s_ = float(_mean_fp(E[:i]) @ _mean_fp(E[i:])) - (10.0 if num_change else 0.0)
        if best is None or s_ < best[0]:
            best = (s_, i, num_change)
    if best and (best[2] or (FP_GOOD and best[0] < FP_SPLIT_TH and min(best[1], len(L) - best[1]) >= 3)):
        i = best[1]
        t_cut = (L[i - 1][0] + L[i][0]) / 2
        m = (tracks.pid == p_) & (tracks.t >= t_cut)
        tracks.loc[m, "pid"] = _next
        SIGHT[_next] = [(z[0], z[3], z[2]) for z in L[i:]]
        SIGHT[p_] = [(z[0], z[3], z[2]) for z in L[:i]]
        FPS_OF[_next] = [z[1] for z in L[i:]]
        FPS_OF[p_] = [z[1] for z in L[:i]]
        _next += 1; n_split += 1
if n_split:
    cluster_of_pid = tracks.groupby("pid").cluster.agg(lambda s: int(s.mode().iloc[0])).to_dict()
    boxes_by_frame_pid = {}
    for r in tracks[["frame", "pid", "x1", "y1", "x2", "y2"]].itertuples(index=False):
        boxes_by_frame_pid.setdefault(int(r.frame), {}).setdefault(int(r.pid), (r.x1, r.y1, r.x2, r.y2))
print(f"Split {n_split} player IDs that mixed two people.")

# ---------- numbers ----------
PID_READS = {p: [s[2] for s in L if s[2]] for p, L in SIGHT.items()}
PID_NUMBER = {}
for p_, reads in PID_READS.items():
    if reads:
        top, n = collections.Counter(reads).most_common(1)[0]
        if n >= 2 and n >= 0.5 * len(reads):
            PID_NUMBER[p_] = top
PID_FP = {p: _mean_fp(L) for p, L in FPS_OF.items() if len(L)}
PID_CROPS = {p: [s[1] for s in sorted(L, key=lambda z: z[0])] for p, L in SIGHT.items()}
for c_ in (0, 1):
    nums = sorted({n for p, n in PID_NUMBER.items() if cluster_of_pid.get(p) == c_}, key=lambda s: int(s))
    print(f"  team {'AB'[c_]} ({TEAM_A_COLOR if c_ == 0 else TEAM_B_COLOR}) numbers read: " + (", ".join("#" + n for n in nums) or "none readable"))
