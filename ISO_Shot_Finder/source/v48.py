"""v4.8: player fingerprints (split mixed IDs, group a clean roster), automatic athlete pick, automatic report PDF."""

MD_FINGER = r'''## 5c. Fingerprint every player (splits mixed-up IDs, reads jersey numbers)

For every player ID, this takes the clearest pictures (players overlapping someone else are skipped) and makes an **appearance fingerprint** with a small vision model: build, skin tone, hair, socks, sleeves, number. Pictures of the same person get similar fingerprints. It then:
- **splits IDs that mix two people**: if the fingerprints inside one ID suddenly change, the tracker swapped players there, so it cuts
- **reads jersey numbers** on the same pictures (EasyOCR)
- learns from **this game** how alike two *different* players look (players on the court at the same time are always different people), so step 5d knows how alike two pieces must be to be the same player

The first run downloads the models (about a minute). Nothing to set.'''

CODE_FINGER = r'''FINGERPRINTS = True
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
    print(f"  team {'AB'[c_]} ({TEAM_A_COLOR if c_ == 0 else TEAM_B_COLOR}) numbers read: " + (", ".join("#" + n for n in nums) or "none readable"))'''

MD_ROSTER2 = r'''## 5d. Group the pieces into a roster

Joins the pieces of each real player, using the fingerprints from 5c. Two pieces are joined only when **all** of these hold:
- they were **never on the court at the same time**
- their fingerprints are **more alike than 95% of pairs that are certainly different people** in this game (measured in 5c)
- they are **each other's best match** (not just "close enough"). A clean hand-off (one piece ends and the other starts within 3 s, a few feet away) counts in favor
- no different jersey numbers were read, and their heights agree

A wrongly joined card is worse than two cards for the same player, so when unsure it leaves them apart. Same jersey number = joined.'''

CODE_ROSTER2 = r'''GROUP_ROSTER = True
MIN_PIECE = 6           # pieces seen fewer times than this are left alone
HANDOFF_S = 3.0         # a piece that starts this soon after another ends, nearby, gets the benefit of the doubt
import collections
if GROUP_ROSTER and globals().get("PID_FP"):
    _num = globals().get("PID_NUMBER", {})
    _h = tracks.groupby("pid").h_ft.median().to_dict() if "h_ft" in tracks.columns else {}
    remap = {}
    for c_ in (0, 1):
        T_ = tracks[tracks.on_court & (tracks.cluster == c_)]
        G = []
        for p_, g in T_.groupby("pid"):
            p_ = int(p_)
            if len(g) < MIN_PIECE or cluster_of_pid.get(p_, -1) != c_ or p_ not in PID_FP:
                continue
            gs = g.sort_values("t")
            seg = (float(gs.t.iloc[0]), float(gs.t.iloc[-1]), (float(gs.cx.iloc[0]), float(gs.cy.iloc[0])), (float(gs.cx.iloc[-1]), float(gs.cy.iloc[-1])))
            G.append(dict(pids=[p_], n=len(g), frames=set(g.frame.astype(int)), fp=PID_FP[p_] * len(FPS_OF.get(p_, [1])),
                          k=len(FPS_OF.get(p_, [1])), h=_h.get(p_, np.nan), num=_num.get(p_), segs=[seg]))
        before = T_.pid.nunique()
        def ok_pair(a, b):
            if len(a["frames"] & b["frames"]) > 2:
                return False
            if a["num"] and b["num"] and a["num"] != b["num"]:
                return False
            if a["h"] == a["h"] and b["h"] == b["h"] and abs(a["h"] - b["h"]) > 0.6:
                return False
            return True
        sim = lambda a, b: float((a["fp"] / np.linalg.norm(a["fp"])) @ (b["fp"] / np.linalg.norm(b["fp"])))
        def handoff(a, b):
            # one piece ends and the other starts moments later, close by: the tracker lost him in a crowd
            for s1 in a["segs"]:
                for s2 in b["segs"]:
                    for e, st_ in ((s1, s2), (s2, s1)):
                        gap = st_[0] - e[1]
                        if 0 <= gap <= HANDOFF_S and np.hypot(st_[2][0] - e[3][0], st_[2][1] - e[3][1]) <= 4 + 15 * gap:
                            return True
            return False
        _bonus = max(0.0, FP_SAME_TH - globals().get('FP_HAND_TH', FP_SAME_TH))   # with a hand-off, 'more alike than 80% of different pairs' is enough
        def score(a, b):
            if a["num"] and a["num"] == b["num"]:
                return 2.0
            return sim(a, b) + (_bonus if handoff(a, b) else 0.0)
        while True:
            best = {}
            for i in range(len(G)):
                for j in range(len(G)):
                    if i != j and ok_pair(G[i], G[j]):
                        s_ = score(G[i], G[j])
                        if i not in best or s_ > best[i][0]:
                            best[i] = (s_, j)
            pairs = [(s_, i, j) for i, (s_, j) in best.items() if i < j and best.get(j, (0, -1))[1] == i and s_ >= FP_SAME_TH]
            if not pairs:
                break
            used = set()
            for s_, i, j in sorted(pairs, reverse=True):
                if i in used or j in used:
                    continue
                a, b = G[i], G[j]
                G[i] = dict(pids=a["pids"] + b["pids"], n=a["n"] + b["n"], frames=a["frames"] | b["frames"], fp=a["fp"] + b["fp"], k=a["k"] + b["k"], segs=a["segs"] + b["segs"],
                            h=np.nanmean([a["h"], b["h"]]) if (a["h"] == a["h"] or b["h"] == b["h"]) else np.nan, num=a["num"] or b["num"])
                G[j] = None
                used |= {i, j}
            G = [g for g in G if g is not None]
        for grp in G:
            main = max(grp["pids"], key=lambda p: (tracks.pid == p).sum())
            for p in grp["pids"]:
                if p != main:
                    remap[p] = main
        big = sum(1 for g in G if g["n"] >= 40)
        print(f"Team {'AB'[c_]} ({TEAM_A_COLOR if c_ == 0 else TEAM_B_COLOR}): {before} player IDs -> {len(G)} players with enough film ({big} seen a lot)")
    if remap:
        tracks["pid"] = tracks.pid.map(lambda p: remap.get(int(p), int(p))).astype(int)
        cluster_of_pid = tracks.groupby("pid").cluster.agg(lambda s: int(s.mode().iloc[0])).to_dict()
        boxes_by_frame_pid = {}
        for r in tracks[["frame", "pid", "x1", "y1", "x2", "y2"]].itertuples(index=False):
            boxes_by_frame_pid.setdefault(int(r.frame), {}).setdefault(int(r.pid), (r.x1, r.y1, r.x2, r.y2))
        for p, q in remap.items():
            PID_READS[q] = PID_READS.get(q, []) + PID_READS.pop(p, [])
            PID_CROPS[q] = PID_CROPS.get(q, []) + PID_CROPS.pop(p, [])
            FPS_OF[q] = FPS_OF.get(q, []) + FPS_OF.pop(p, [])
        PID_FP = {p: (lambda m: m / (np.linalg.norm(m) + 1e-9))(np.mean(L, axis=0)) for p, L in FPS_OF.items() if len(L)}
        PID_NUMBER = {remap.get(p, p): n for p, n in PID_NUMBER.items()}
        for p_, reads in PID_READS.items():
            if reads:
                top, n = collections.Counter(reads).most_common(1)[0]
                if n >= 2 and n >= 0.5 * len(reads):
                    PID_NUMBER[p_] = top
    print(f"Joined {len(remap)} pieces. Each shot found in step 6 is now credited to the whole player.")
elif GROUP_ROSTER:
    print("No fingerprints from step 5c, so pieces are only joined by jersey number.")'''

MD_REPORT = r'''## 11b. Make the report PDF (automatic)

Builds the athlete's report from the numbers above and saves it to your Drive (`ISO/reports`): headline numbers, shot chart, by zone, open vs contested, catch-and-shoot vs off the dribble, and the shot list with times so a coach can check any shot on the film. It also states how each number was verified (checked by a person, or confirmed by the scoreboard).'''

CODE_REPORT = r'''import matplotlib
from matplotlib.backends.backend_pdf import PdfPages
import datetime, re as _re
REPORT_DIR = "/content/drive/MyDrive/ISO/reports" if os.path.isdir("/content/drive/MyDrive") else "reports"
os.makedirs(REPORT_DIR, exist_ok=True)
INK, ORANGE, GREY, LINE = "#0A0A12", "#ED6822", "#55555F", "#E2E2E8"
S_ = shots_df[shots_df.zone.notna()].copy() if "zone" in shots_df else shots_df.iloc[0:0].copy()
_game = GAME_NAME.replace("_", " ")
_num_s = f"#{ATHLETE_NUMBER}" if globals().get("ATHLETE_NUMBER") else ""
_fname = os.path.join(REPORT_DIR, _re.sub(r"[^A-Za-z0-9]+", "_", f"{ATHLETE_NAME} {_game}").strip("_") + ".pdf")
if not len(S_):
    print("No measured shots for the athlete, so no report was made.")
else:
    fga, fgm = len(S_), int(S_.made.sum())
    is3 = S_.zone.astype(str).str.contains("3")
    tpa, tpm = int(is3.sum()), int((is3 & S_.made).sum())
    efg = (fgm + 0.5 * tpm) / fga * 100
    pct = lambda m, a: f"{100 * m / a:.1f}%" if a else "–"
    n_rev = int(S_.get("reviewed", pd.Series(False, index=S_.index)).sum())
    n_sb = int((S_.get("src", pd.Series("", index=S_.index)) == "scoreboard").sum())
    if "auto_shots" in globals() and "sb_side" in auto_shots.columns:
        n_sb = int(auto_shots[auto_shots.sid.isin(S_.sid) & auto_shots.sb_side.notna()].shape[0])
    def grp(col):
        t = S_.assign(m=S_.made.astype(int)).groupby(col).agg(a=("m", "size"), mk=("m", "sum"))
        return [(str(k), int(r.mk), int(r.a), pct(r.mk, r.a) + (" *" if r.a < 8 else "")) for k, r in t.sort_values("a", ascending=False).iterrows()]
    with PdfPages(_fname) as pdf:
        fig = plt.figure(figsize=(8.5, 11)); fig.patch.set_facecolor("white")
        fig.text(0.07, 0.955, "ISO", fontsize=20, fontweight="bold", color=INK)
        fig.text(0.16, 0.958, "Film-verified shooting report", fontsize=10, color=GREY)
        fig.add_artist(matplotlib.lines.Line2D([0.07, 0.93], [0.94, 0.94], color=ORANGE, lw=3))
        fig.text(0.07, 0.885, f"{ATHLETE_NAME} {_num_s}", fontsize=26, fontweight="bold", color=INK)
        fig.text(0.07, 0.858, f"{_game} · {fga} field-goal attempts charted", fontsize=11, color=GREY)
        tiles = [("FG", pct(fgm, fga), f"{fgm} of {fga}"), ("3PT", pct(tpm, tpa), f"{tpm} of {tpa}"), ("eFG%", f"{efg:.1f}%", "counts 3s as 1.5"),
                 ("OPEN", pct(int(S_[S_.status == 'open'].made.sum()), int((S_.status == 'open').sum())), f"{int((S_.status == 'open').sum())} shots")]
        for i, (lab, big, small) in enumerate(tiles):
            x = 0.07 + i * 0.218
            fig.add_artist(matplotlib.patches.FancyBboxPatch((x, 0.735), 0.2, 0.095, boxstyle="round,pad=0.005,rounding_size=0.01", fc="#F5F5F7", ec="none"))
            fig.text(x + 0.015, 0.805, lab, fontsize=8, fontweight="bold", color=GREY)
            fig.text(x + 0.015, 0.765, big, fontsize=19, fontweight="bold", color=INK)
            fig.text(x + 0.015, 0.745, small, fontsize=8, color=GREY)
        ax = fig.add_axes([0.05, 0.33, 0.48, 0.38])
        for ln in half_court_lines():
            ax.plot(ln[:, 1], ln[:, 0], color="#9A9AA6", lw=1)
        mk, ms = S_[S_.made], S_[~S_.made]
        ax.scatter(mk.y_ft, mk.x_ft, c=ORANGE, s=70, edgecolor="white", zorder=5, label=f"Made ({len(mk)})")
        ax.scatter(ms.y_ft, ms.x_ft, c="#9A9AA6", marker="x", s=55, linewidths=2, zorder=5, label=f"Missed ({len(ms)})")
        ax.set_xlim(-2, 52); ax.set_ylim(49, -3); ax.set_aspect("equal"); ax.axis("off")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False, fontsize=9)
        def table_at(y, title, rows):
            fig.text(0.58, y, title, fontsize=9, fontweight="bold", color=GREY)
            for k, (name, m_, a_, p_) in enumerate(rows[:6]):
                yy = y - 0.024 * (k + 1)
                fig.text(0.58, yy, name, fontsize=9.5, color=INK)
                fig.text(0.82, yy, f"{m_}/{a_}", fontsize=9.5, color=INK, ha="right")
                fig.text(0.93, yy, p_, fontsize=9.5, color=INK, ha="right", fontweight="bold")
            return y - 0.024 * (min(len(rows), 6) + 1) - 0.02
        y = table_at(0.70, "BY ZONE", grp("zone"))
        y = table_at(y, "OPEN VS CONTESTED", grp("status"))
        y = table_at(y, "SHOT TYPE", grp("shot_type"))
        fig.text(0.07, 0.30, "EVERY SHOT (video time, so any shot can be checked on the film)", fontsize=9, fontweight="bold", color=GREY)
        for k, r in enumerate(S_.sort_values("t").itertuples()):
            if k >= 30:
                fig.text(0.07, 0.275 - 0.017 * 10, f"... and {len(S_) - 30} more", fontsize=8, color=GREY); break
            col, row = divmod(k, 10)
            fig.text(0.07 + col * 0.29, 0.275 - 0.017 * row,
                     f"{int(r.t // 60)}:{r.t % 60:04.1f}  {'MADE' if r.made else 'miss'}  {r.zone}, {r.status}", fontsize=7.5, color=INK if r.made else GREY)
        fig.add_artist(matplotlib.lines.Line2D([0.07, 0.93], [0.075, 0.075], color=LINE, lw=1))
        fig.text(0.07, 0.055, f"How it was verified: {n_rev} of {fga} shots checked by a person against the film; {n_sb} makes confirmed by the scoreboard; "
                 f"the rest are automatic.  * = fewer than 8 attempts.", fontsize=7.5, color=GREY, wrap=True)
        fig.text(0.07, 0.035, f"Charted by ISO from game film · @statsbyiso · {datetime.date.today():%b %d, %Y}", fontsize=7.5, color=GREY)
        pdf.savefig(fig); plt.close(fig)
    print(f"Report saved: {_fname}")
    try:
        from google.colab import files as _cf
        _cf.download(_fname)
    except Exception:
        pass'''

MD_AUTOATH = r'''## 7. Your athlete (automatic)

Set the athlete's **jersey number** and **jersey color** (the customer sends these in the DM), then run. It finds every piece of film of that number on that team, then adds pieces that look like him (fingerprints from 5c) and were never on court at the same time as him. The strip of pictures below is everything it picked: glance at it. If a picture is clearly someone else, run step 7b and click.

Only if it can't find the number (blurry film), step 7b shows the click cards.'''

CODE_AUTOATH = r'''ATHLETE_NAME = "Athlete"     # used in titles and on the report
ATHLETE_NUMBER = "21"        # his jersey number, as text
ATHLETE_TEAM = "A"           # "A" or "B": the team rows in step 5 (A = TEAM_A_COLOR). None = look on both teams
ADD_LOOKALIKES = True        # also take pieces with no readable number that look like him
FIXES, ADD_SHOTS = {}, []    # kept for older cells; nothing to type here any more
import collections, base64
ATHLETE_AUTO_OK = False
ATHLETE_PIDS, ATHLETE_STRONG = [], []
_tix = {"A": 0, "B": 1}
_teams = [_tix[str(ATHLETE_TEAM).upper()]] if ATHLETE_TEAM else [0, 1]
_num = globals().get("PID_NUMBER", {})
_frames_of = tracks.groupby("pid").frame.apply(lambda s: set(s.astype(int))).to_dict()
_n_of = tracks.groupby("pid").size().to_dict()
if ATHLETE_NUMBER:
    strong = [p for p, n in _num.items() if n == str(ATHLETE_NUMBER) and cluster_of_pid.get(p) in _teams and p in _frames_of]
    # a number read on both teams: keep the team where it shows up most
    if len({cluster_of_pid[p] for p in strong}) > 1:
        best_t = max(_teams, key=lambda c: sum(_n_of.get(p, 0) for p in strong if cluster_of_pid[p] == c))
        strong = [p for p in strong if cluster_of_pid[p] == best_t]
    # two number pieces on court at the same time = one of them is a misread: keep the bigger
    strong.sort(key=lambda p: -_n_of.get(p, 0))
    kept = []
    for p in strong:
        if all(len(_frames_of[p] & _frames_of[q]) <= 2 for q in kept):
            kept.append(p)
    ATHLETE_STRONG = kept
    ATHLETE_PIDS = list(kept)
if ATHLETE_PIDS and ADD_LOOKALIKES and globals().get("PID_FP"):
    team_ = cluster_of_pid[ATHLETE_PIDS[0]]
    me = np.mean([PID_FP[p] for p in ATHLETE_PIDS if p in PID_FP], axis=0) if any(p in PID_FP for p in ATHLETE_PIDS) else None
    if me is not None:
        me = me / (np.linalg.norm(me) + 1e-9)
        used = set().union(*[_frames_of[p] for p in ATHLETE_PIDS])
        # Teammates seen on court at the same time as him are certainly not him. A piece is taken only if it
        # looks more like him than like every one of them of similar height, and its own height agrees.
        _h = tracks.groupby("pid").h_ft.median().to_dict() if "h_ft" in tracks.columns else {}
        my_h = np.nanmedian([_h.get(p, np.nan) for p in ATHLETE_PIDS]) if _h else np.nan
        margin = max(0.002, 0.25 * (FP_SAME_TH - FP_DIFF_MED))
        for _round in range(3):
            notme = [q for q in PID_FP if cluster_of_pid.get(q) == team_ and q not in ATHLETE_PIDS
                     and len(_frames_of.get(q, set()) & used) > 5]
            added = False
            for p, f in sorted(PID_FP.items(), key=lambda kv: -float(kv[1] @ me)):
                if p in ATHLETE_PIDS or p in notme or cluster_of_pid.get(p) != team_ or _n_of.get(p, 0) < 6:
                    continue
                if (_num.get(p) and _num[p] != str(ATHLETE_NUMBER)) or len(_frames_of[p] & used) > 2:
                    continue
                if my_h == my_h and _h.get(p, np.nan) == _h.get(p, np.nan) and abs(_h[p] - my_h) > 0.4:
                    continue
                s_me = float(f @ me)
                hp = _h.get(p, np.nan)
                rivals = [q for q in notme if not (hp == hp and _h.get(q, np.nan) == _h.get(q, np.nan) and abs(_h[q] - hp) > 0.4)]
                s_other = max([float(f @ PID_FP[q]) for q in rivals] or [-1.0])
                if s_me >= FP_DIFF_MED and s_me - s_other >= margin:
                    ATHLETE_PIDS.append(p); used |= _frames_of[p]; added = True
            if not added:
                break
ATHLETE_AUTO_OK = bool(ATHLETE_PIDS)
_AUTO_PIDS_SAVED = list(ATHLETE_PIDS)
if ATHLETE_AUTO_OK:
    mine = auto_shots[auto_shots.shooter_pid.isin(ATHLETE_PIDS)] if len(auto_shots) else auto_shots
    secs = sum(_n_of.get(p, 0) for p in ATHLETE_PIDS) * STRIDE / FPS
    print(f"{ATHLETE_NAME} #{ATHLETE_NUMBER}: {len(ATHLETE_STRONG)} piece(s) by number + {len(ATHLETE_PIDS) - len(ATHLETE_STRONG)} by look "
          f"= about {secs / 60:.1f} min of court time, {len(mine)} shots found.")
    from IPython.display import HTML, display
    ims = []
    for p in ATHLETE_PIDS:
        for c in (globals().get("PID_CROPS", {}).get(p) or [])[:3]:
            ok_, b = cv2.imencode(".jpg", cv2.resize(c, (50, 100)), [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok_:
                tag = "#" + str(ATHLETE_NUMBER) if p in ATHLETE_STRONG else "look"
                ims.append(f'<div style="text-align:center;font:10px sans-serif"><img src="data:image/jpeg;base64,{base64.b64encode(b).decode()}"><br>{p} {tag}</div>')
    display(HTML('<div style="display:flex;flex-wrap:wrap;gap:3px;background:#fff;padding:6px">' + "".join(ims[:60]) + "</div>"))
    print("If every picture is him, go on. If some are someone else, set SHOW_CARDS = True in step 7b and click only his cards.")
    if len(mine) == 0:
        print("No shots credited to him yet. If he did shoot, his other pieces weren't recognized: in step 7b set SHOW_CARDS = True and click them.")
else:
    mine = auto_shots.iloc[0:0]
    print(f"Couldn't find #{ATHLETE_NUMBER} on team {ATHLETE_TEAM or 'A or B'} "
          f"(numbers read: {sorted(set(_num.values()), key=lambda s: int(s)) if _num else 'none'}). Run step 7b and click his cards.")'''

MD_AUTOREVIEW = r'''## 9. Check only the shots it's unsure about

Every shot it's sure of is accepted automatically: makes confirmed by the scoreboard, and clear misses by your athlete. Only the **flagged** shots get a clip card, each with the reason (for example "matched to him by look only" or "the score jumped but no shot was seen"). Watch the clip, fix the buttons, click **Save review**, then run the next cell. If nothing is flagged, there's nothing to do here.'''

FLAG_CODE = r'''REVIEW_ALL = False            # True = cards for every shot, like before
_A = auto_shots.set_index("sid") if len(auto_shots) else None
_sb_on = bool(globals().get("SB_EVENTS"))
def _flags(r):
    why = []
    a = _A.loc[r.sid] if _A is not None and r.sid in _A.index else None
    note = str(a.get("src_note", "")) if a is not None else ""
    if "check" in note:
        why.append("the score jumped but no clear shot was seen")
    dn = str(a.get("dead_note", "")) if a is not None else ""
    if dn:
        why.append(dn)
    if "guessed" in note:
        why.append("shooter guessed from the ball's path")
    if str(r.conf) not in ("high", "manual"):
        why.append("ball path unclear")
    if not _sb_on and bool(r.made):
        why.append("make not confirmed (no scoreboard)")
    if a is not None and a.get("shooter_pid") == a.get("shooter_pid") and int(a["shooter_pid"]) not in globals().get("ATHLETE_STRONG", []):
        why.append("matched to him by look only")
    if r.zone != r.zone or r.zone is None:
        why.append("couldn't place it on the court")
    return why
shots_df["flags"] = pd.Series(["; ".join(_flags(r)) for r in shots_df.itertuples()], index=shots_df.index, dtype=object)
_to_review = shots_df if (REVIEW_ALL or not len(shots_df)) else shots_df.loc[shots_df["flags"].astype(str) != ""]
print(f"{len(shots_df)} shots by {ATHLETE_NAME}: {len(shots_df) - len(_to_review)} accepted automatically, {len(_to_review)} to check.")
for r in _to_review.itertuples():
    print(f"   #{r.sid} at {int(r.t // 60)}:{r.t % 60:04.1f} ({'make' if r.made else 'miss'}): {r.flags}")
'''

MD_LEARN13 = r'''## 13. Teach the ball model from this game (automatic)

The analyzer now teaches itself, so you don't need the ISO Ball Coach notebook for normal use.

**Every game:** it takes the ball positions on the shot arcs it trusts (makes confirmed by the scoreboard, shots you checked, and clean arcs) and saves those pictures and labels to your Drive (`ISO/ball_dataset`). It also fills in the frames along each arc where the ball model **missed** the ball. Those are the most useful pictures to learn from. Only for film you're allowed to keep.

**Every few games:** once enough new pictures have built up (`NEW_PICS_TO_TRAIN`), it retrains, tests the new model on the pictures you labeled by hand in the Coach, and **only switches to it if it scores better**. Training takes about 20–40 minutes on a GPU, so it's a good step to walk away from. The next game uses the new model automatically.'''

CODE_LEARN13 = r'''LEARN_FROM_THIS_GAME = True   # False = film you aren't allowed to keep: nothing is saved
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
__TRAIN__
    print("Step 12-13 done. The next game you analyze uses whichever ball model scored best.")'''


def make_learn13(coach_train_src):
    body = coach_train_src[coach_train_src.index("# 2. train"):]
    body = "\n".join(("    " + l) if l.strip() else l for l in body.splitlines())
    return CODE_LEARN13.replace("__TRAIN__", body)

MD_DEADBALL = r'''## 6c-2. Shots after the whistle (automatic)

A shot only counts if the **game clock was running** when it was released. Shots taken after a whistle (the clock is stopped) are taken out and listed, nothing to check. A miss where the clock stops right after and free throws follow is a **shooting foul**: not a field-goal attempt, so it's taken out too (a make with a foul, an and-one, still counts).

This needs the 2 "Game clock" clicks in step 2 (once per game, saved). Without them it listens for the referee's whistle in the audio instead and only **flags** shots right after a whistle for you to check.'''

CODE_DEADBALL = r'''DROP_DEAD_BALL = True
DEAD_SHOTS = auto_shots.iloc[0:0].copy()
auto_shots["dead_note"] = ""
_cs = globals().get("CLOCK_SERIES") or []
def _rel_t(r):
    return float(r.t) if r.t == r.t else float(r.t_cross) - 1.0
if len(auto_shots) and len(_cs) >= 20 and np.mean([c for _, c in _cs]) > 0.15:
    _ct = np.array([t for t, _ in _cs]); _cc = np.array([c for _, c in _cs])
    def clock_ran(t0, t1):
        m = (_ct > t0) & (_ct <= t1)
        return bool(_cc[m].any()) if m.any() else None
    _ft = [e["t"] for e in globals().get("SB_EVENTS", []) if e.get("delta") == 1]
    drop = []
    for k, r in auto_shots.iterrows():
        if "check" in str(r.get("src_note", "")) or str(r.get("shot_kind", "")) == "free throw":
            continue
        t0 = _rel_t(r)
        live = clock_ran(t0 - 1.6, t0 + 0.6)
        if live is False:
            drop.append(k); auto_shots.at[k, "dead_note"] = "after the whistle (clock stopped)"
            continue
        if live and not bool(r.made):
            stopped_after = clock_ran(t0 + 0.9, t0 + 3.5) is False
            fts = [t for t in _ft if t0 < t <= t0 + 90]
            if stopped_after and len(fts) >= 2:
                drop.append(k); auto_shots.at[k, "dead_note"] = f"fouled on the shot ({len(fts)} free throws after): not an attempt"
    if DROP_DEAD_BALL and drop:
        DEAD_SHOTS = auto_shots.loc[drop].copy()
        auto_shots = auto_shots.drop(index=drop).reset_index(drop=True)
    print(f"Game clock read: {len(auto_shots)} live shots kept, {len(DEAD_SHOTS)} taken out.")
    for r in DEAD_SHOTS.itertuples():
        tt = _rel_t(r)
        print(f"   {int(tt // 60)}:{tt % 60:04.1f}  {r.dead_note}")
elif len(auto_shots):
    if _cs:
        print("The clock box didn't change enough to be the game clock (check the 2 'Game clock' clicks). Using the whistle in the audio instead.")
    # ---- fallback: the referee's whistle in the audio (a loud, pure tone around 2.5-4.5 kHz) ----
    import subprocess, wave
    WHISTLES = []
    try:
        _wav = "audio_16k.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", globals().get("ORIGINAL_VIDEO", VIDEO), "-vn", "-ac", "1", "-ar", "16000", _wav], check=True)
        with wave.open(_wav) as wf:
            a = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
        n, hop = 1024, 512
        win = np.hanning(n).astype(np.float32)
        frames_ = np.lib.stride_tricks.sliding_window_view(a, n)[::hop] * win
        S = np.abs(np.fft.rfft(frames_, axis=1))
        fr_ = np.fft.rfftfreq(n, 1 / 16000)
        band = (fr_ >= 2500) & (fr_ <= 4500)
        pk = S[:, band].max(axis=1); tot = S[:, (fr_ >= 300) & (fr_ <= 7000)].sum(axis=1) + 1e-6
        tonal = (pk / tot > 0.08) & (pk > np.percentile(pk, 97))
        tt = np.arange(len(tonal)) * hop / 16000
        run0 = None
        for i, on in enumerate(np.r_[tonal, False]):
            if on and run0 is None:
                run0 = i
            elif not on and run0 is not None:
                if tt[min(i, len(tt) - 1)] - tt[run0] >= 0.2:
                    WHISTLES.append(float(tt[run0]))
                run0 = None
    except Exception as e:
        print("Couldn't read the audio (" + str(e)[:80] + "), so shots after the whistle aren't checked.")
    if WHISTLES:
        w = np.array(WHISTLES)
        n_fl = 0
        for k, r in auto_shots.iterrows():
            t0 = _rel_t(r)
            if ((w > t0 - 5.0) & (w < t0 - 0.4)).any():
                auto_shots.at[k, "dead_note"] = "a whistle blew just before: maybe after the whistle"
                n_fl += 1
        print(f"Heard {len(WHISTLES)} whistles; {n_fl} shots came right after one and will be flagged for you to check in step 9.")
    else:
        print("No game clock and no whistles found, so shots after the whistle can't be caught automatically.")'''
