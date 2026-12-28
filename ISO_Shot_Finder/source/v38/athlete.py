MD_PICK4 = r'''## 7. Find your athlete (click, don't type)

1. Run the cell. It shows a card for each player ID on the court: four pictures from across the game, an estimated height, and how many shots they took. Set `ATHLETE_TEAM` ("A" or "B", the rows from step 5) to show only that team.
2. **Click every card that is your athlete.** Clicked cards turn green and save by themselves. Skip any card whose pictures show more than one person (it says "check: may mix players" when the heights inside it don't match).
3. Run the cell again. It now **suggests** more of your athlete's cards (orange): IDs never on the court at the same moment as the ones you clicked, with a similar height and similar shoe, sock and jersey colors. Click the ones that are right.
4. When the green cards are all your athlete, go on to step 8.

`ATHLETE_NUMBER` with `READ_NUMBERS = True` also tries to read jersey numbers (sharp, close-up film only).'''

CODE_ATHLETE4 = r'''ATHLETE_NAME = "Athlete"     # used in titles
ATHLETE_TEAM = None          # "A" or "B" (the rows in step 5). None = show both teams
ATHLETE_SEED = []            # optional: IDs you're sure of (clicking the cards does the same)
ATHLETE_PIDS = []            # optional: list every player ID yourself instead of clicking
PICKS_FILE_ATH = "athlete_picks.json"   # your clicks are saved here
MATCH_MIN = 0.55             # how alike a player ID must be to your seed to be suggested (0 to 1)
ATHLETE_NUMBER = None        # e.g. "23": picks your athlete by the numbers step 5c read
READ_NUMBERS = False         # True = try to read jersey numbers (sharp film only; installs EasyOCR the first time)
MIN_PID_DETS = 8             # player IDs seen fewer times than this are not shown

if "pid" not in tracks.columns:
    raise RuntimeError("Run step 5b (join broken tracks) first.")
_tix = {"A": 0, "B": 1}
_show = [_tix[str(ATHLETE_TEAM).upper()]] if ATHLETE_TEAM else [0, 1]
_T = tracks[tracks.on_court & tracks.cluster.isin(_show)]
_shots_by_pid = auto_shots.shooter_pid.dropna().astype(int).value_counts() if len(auto_shots) else pd.Series(dtype=int)
_ids_of_pid = tracks.groupby("pid").id.unique().to_dict()

def _ppf(f, x, y):
    """picture pixels per foot of height, standing at court spot (x, y) in frame f"""
    if "CAM_P" not in globals() or f not in CAM_P:
        return np.nan
    q = cam_project(CAM_P[f], [[x, y, 0.0], [x, y, CAM_UP * 6.0]])
    return float(np.hypot(*(q[1] - q[0]))) / 6.0

def _lower_lab(img):
    """median color of the lower legs and shoes in a player picture, floor colors left out"""
    h_ = img.shape[0]
    part = img[int(0.80 * h_):int(0.97 * h_), int(0.2 * img.shape[1]):int(0.8 * img.shape[1])]
    hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    keep = ~FLOOR_BINS[_HSVB(hsv)] if "FLOOR_BINS" in globals() else np.ones(len(hsv), bool)
    lab = cv2.cvtColor(part, cv2.COLOR_BGR2LAB).reshape(-1, 3)[keep]
    return np.median(lab, axis=0).astype(float) if len(lab) >= 10 else None

feat = {}
for p, g in _T.groupby("pid"):
    if len(g) < MIN_PID_DETS:
        continue
    gg = g[g.jc_occ == 0] if "jc_occ" in g.columns and (g.jc_occ == 0).any() else g
    hts = []
    for r in gg.sample(min(len(gg), 30), random_state=0).itertuples():
        k = _ppf(int(r.frame), r.cx, r.cy)
        if k == k and k > 0:
            hts.append((r.y2 - r.y1) / k)
    ims = [im for tid in _ids_of_pid.get(p, []) for im in thumbs.get(int(tid), [])]
    lows = [x for x in (_lower_lab(im) for im in ims) if x is not None]
    feat[int(p)] = dict(n=len(g), frames=set(g.frame.astype(int)), team=int(g.cluster.mode().iloc[0]),
                        height=float(np.median(hts)) if hts else np.nan, lab=g[["L", "a", "b"]].median().to_numpy(float),
                        low=np.median(lows, axis=0) if lows else None, t0=float(g.t.min()), t1=float(g.t.max()), ims=ims, reads=[])

# ---- optional: read jersey numbers ----
if globals().get("PID_READS"):                 # step 5c already read every player's number
    for p_, F_ in feat.items():
        F_["reads"] = list(PID_READS.get(int(p_), []))
elif READ_NUMBERS and ATHLETE_NUMBER:
    try:
        try:
            import easyocr
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "easyocr"], check=True)
            import easyocr
        import torch
        _rd = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
        for p, F in feat.items():
            g = _T[(_T.pid == p) & ((_T.jc_occ == 0) if "jc_occ" in _T.columns else True)]
            g = g.assign(hh=g.y2 - g.y1).sort_values("hh", ascending=False).head(8)
            for r in g.itertuples():
                fr = read_frame(int(r.frame))
                hh, ww = r.y2 - r.y1, r.x2 - r.x1
                c = fr[int(r.y1 + 0.12 * hh):int(r.y1 + 0.5 * hh), int(max(0, r.x1 + 0.1 * ww)):int(r.x2 - 0.1 * ww)]
                if c.size < 100:
                    continue
                big = cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                for _, txt, pr in _rd.readtext(big, allowlist="0123456789", detail=1):
                    if pr >= 0.3 and 1 <= len(txt) <= 2:
                        F["reads"].append(txt)
        print("Jersey numbers read:", {p: F["reads"] for p, F in feat.items() if F["reads"]} or "none (the film is probably too blurry)")
    except Exception as e:
        print("Could not read jersey numbers:", e)

# ---- the seed: what you clicked or typed (or, failing that, clear number matches) ----
import json as _json
_clicked = []
if os.path.exists(PICKS_FILE_ATH):
    try:
        _clicked = [int(x) for x in _json.load(open(PICKS_FILE_ATH))]
    except Exception:
        _clicked = []
seeds = list(dict.fromkeys(int(p) for p in list(ATHLETE_SEED) + _clicked if int(p) in feat))
if not seeds and ATHLETE_NUMBER:
    seeds = [p for p, F in feat.items() if F["reads"].count(str(ATHLETE_NUMBER)) >= 2 and F["reads"].count(str(ATHLETE_NUMBER)) >= 0.4 * len(F["reads"])]
    if seeds:
        print(f"Seed from jersey number {ATHLETE_NUMBER}: {seeds}")
for p in list(ATHLETE_SEED) + _clicked:
    if int(p) not in feat:
        print(f"Player ID {p} is not on the shown team or was seen too briefly; it is ignored as a seed.")

score, why = {}, {}
if seeds:
    S = [feat[p] for p in seeds]
    s_frames = set().union(*[F["frames"] for F in S])
    s_team = S[0]["team"]
    s_h = np.nanmedian([F["height"] for F in S]) if any(F["height"] == F["height"] for F in S) else np.nan
    s_lab = np.median([F["lab"] for F in S], axis=0)
    s_low = [F["low"] for F in S if F["low"] is not None]
    s_low = np.median(s_low, axis=0) if s_low else None
    for p, F in feat.items():
        if p in seeds:
            continue
        if F["team"] != s_team:
            score[p], why[p] = 0.0, "other team"
            continue
        if len(F["frames"] & s_frames) > 2:
            score[p], why[p] = 0.0, "on court at the same time as your athlete"
            continue
        sh_ = np.exp(-((F["height"] - s_h) / 0.35) ** 2) if (F["height"] == F["height"] and s_h == s_h) else 0.5
        sc_ = np.exp(-(np.linalg.norm(F["lab"] - s_lab) / 12.0) ** 2) if np.all(np.isfinite(F["lab"])) else 0.5
        sf_ = np.exp(-(np.linalg.norm(F["low"] - s_low) / 15.0) ** 2) if (F["low"] is not None and s_low is not None) else 0.5
        sc = 0.45 * sh_ + 0.20 * sc_ + 0.35 * sf_
        if ATHLETE_NUMBER and F["reads"]:
            if F["reads"].count(str(ATHLETE_NUMBER)) >= 1:
                sc += 0.3
            elif max(F["reads"].count(x) for x in set(F["reads"])) >= 2:
                sc -= 0.3
        score[p] = float(np.clip(sc, 0, 1))
        hq = "?" if F["height"] != F["height"] else f"{F['height']:.1f}"
        why[p] = f"height {hq} ft vs {s_h:.1f} ft, colors {sc_:.2f}, shoes {sf_:.2f}"
    # accept the best matches that never overlap in time with the athlete or with each other
    taken = set(s_frames)
    suggested = []
    for p in sorted(score, key=lambda q: -score[q]):
        if score[p] >= MATCH_MIN and len(feat[p]["frames"] & taken) <= 2:
            suggested.append(p)
            taken |= feat[p]["frames"]
else:
    suggested = []

# ---- cards: click to pick ----
import base64
def _mixed(p):
    if "h_ft" not in tracks.columns:
        return False
    sub = tracks[(tracks.pid == p) & tracks.h_ft.notna()]
    cnt = sub.groupby("id").size()
    hs = sub.groupby("id").h_ft.median()[cnt >= 6]
    return len(hs) >= 2 and float(hs.max() - hs.min()) > 0.6

def _thumb_b64(F, k=4):
    ims = F["ims"]
    if not ims:
        return []
    idx = np.linspace(0, len(ims) - 1, min(k, len(ims))).astype(int)
    out = []
    for i in idx:
        ok, buf = cv2.imencode(".jpg", cv2.resize(ims[i], (60, 120)), [cv2.IMWRITE_JPEG_QUALITY, 80])
        out.append("data:image/jpeg;base64," + base64.b64encode(buf).decode())
    return out

order_ = seeds + suggested + sorted([p for p in feat if p not in seeds and p not in suggested],
                                    key=lambda q: (-score.get(q, 0), -int(_shots_by_pid.get(q, 0)), -feat[q]["n"]))
order_ = order_[:60]
cards = []
for p in order_:
    F = feat[p]
    cards.append(dict(p=int(p), team="AB"[F["team"]] if F["team"] in (0, 1) else "?", h="" if F["height"] != F["height"] else f"~{F['height']:.1f} ft",
                      shots=int(_shots_by_pid.get(p, 0)), span=f"{F['t0']:.0f}-{F['t1']:.0f}s", ims=_thumb_b64(F),
                      sug=bool(p in suggested), mixed=bool(_mixed(p)), on=bool(p in seeds),
                      reads="/".join(sorted(set(F["reads"]))) if F["reads"] else ""))

def _save_ath(js):
    ids = [int(x) for x in _json.loads(js)]
    _json.dump(ids, open(PICKS_FILE_ATH, "w"))
    return {"n": len(ids)}
try:
    from google.colab import output as _co
    _co.register_callback("nb_save_athlete", _save_ath)
    _colab_ath = True
except Exception:
    _colab_ath = False

from IPython.display import HTML, display
_html_ath = """
<div style="font-family:system-ui,sans-serif;background:#fff;color:#111;padding:10px;border-radius:8px">
 <div id="ath_st" style="font-weight:600;margin-bottom:8px"></div>
 <div id="ath_grid" style="display:flex;flex-wrap:wrap;gap:10px"></div>
 <textarea id="ath_ta" style="display:none;width:100%;height:50px;margin-top:8px"></textarea>
</div>
<script>
(function(){
 const C = __CARDS__, COLAB = __COLAB__;
 const on = new Set(C.filter(c => c.on).map(c => c.p));
 const G = document.getElementById('ath_grid');
 function status(msg, bad){ const s = document.getElementById('ath_st'); s.style.color = bad ? '#b91c1c' : '#111'; s.textContent = msg; }
 function save(){
  const js = JSON.stringify([...on]);
  if (COLAB && window.google && google.colab && google.colab.kernel) {
   status('Saving...');
   google.colab.kernel.invokeFunction('nb_save_athlete', [js], {})
    .then(() => status(on.size + ' card(s) picked as your athlete. Saved. Run the cell again for suggestions, or go on to step 8.'))
    .catch(() => status('NOT SAVED: Colab disconnected. Run this cell again and click again.', true));
  } else { const t = document.getElementById('ath_ta'); t.style.display = 'block'; t.value = js; status('Not connected to Colab: copy this list into ATHLETE_PIDS.'); }
 }
 function draw(){
  G.innerHTML = '';
  C.forEach(c => {
   const b = document.createElement('button');
   const picked = on.has(c.p);
   b.style.cssText = 'border:3px solid ' + (picked ? '#16a34a' : (c.sug ? '#ea580c' : '#d1d5db')) + ';background:' + (picked ? '#dcfce7' : '#fff') +
     ';border-radius:8px;padding:6px;cursor:pointer;text-align:left;font:12px system-ui;color:#111';
   b.setAttribute('aria-pressed', picked ? 'true' : 'false');
   const imgs = c.ims.map(src => '<img src="' + src + '" width="60" height="120" style="display:block">').join('');
   b.innerHTML = '<div style="display:flex;gap:2px">' + imgs + '</div>' +
     '<div style="margin-top:4px"><b>ID ' + c.p + '</b> · team ' + c.team + (c.h ? ' · ' + c.h : '') + '</div>' +
     '<div>' + c.shots + ' shots · ' + c.span + (c.reads ? ' · reads ' + c.reads : '') + '</div>' +
     (picked ? '<div style="color:#15803d;font-weight:700">YOUR ATHLETE</div>' : (c.sug ? '<div style="color:#c2410c;font-weight:700">SUGGESTED: click if right</div>' : '')) +
     (c.mixed ? '<div style="color:#b91c1c;font-weight:700">check: may mix players</div>' : '');
   b.onclick = () => { if (on.has(c.p)) on.delete(c.p); else on.add(c.p); draw(); save(); };
   G.appendChild(b);
  });
 }
 draw();
 status(on.size ? on.size + ' card(s) picked. Click to add or remove.' : 'Click every card that shows your athlete.');
})();
</script>"""
display(HTML(_html_ath.replace("__CARDS__", _json.dumps(cards)).replace("__COLAB__", "true" if _colab_ath else "false")))
for p in suggested:
    print(f"  suggested ID {p}: match {score[p]:.2f} ({why[p]})")

if not ATHLETE_PIDS:
    ATHLETE_PIDS = seeds if _clicked else seeds + suggested
if not ATHLETE_PIDS:
    mine = auto_shots.iloc[0:0]
    print("\n>>> NEXT: click your athlete's cards above, then run this cell again for suggestions.")
else:
    mine = auto_shots[auto_shots.shooter_pid.isin(ATHLETE_PIDS)] if len(auto_shots) else auto_shots
    print(f"{ATHLETE_NAME} = player IDs {sorted(ATHLETE_PIDS)}: {len(mine)} shots found, {int(mine.made.sum()) if len(mine) else 0} look made.")
    if _clicked and suggested:
        print("Orange cards are suggestions: click the ones that are your athlete, then run this cell again.")
    print("The review screen (step 9) also lets you mark a shot as 'not my athlete'.")'''
