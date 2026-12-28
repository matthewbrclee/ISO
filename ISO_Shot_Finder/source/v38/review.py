MD_REVIEW4 = r'''## 9. Review screen: confirm or fix each of your athlete's shots

Each card plays a short clip around one shot: **yellow box** = who the notebook thinks shot it, **green circle** = the rim, **orange dots** = the ball. The auto labels are filled in under the clip.

For each shot, either click **Looks right**, or change what's wrong (made/missed, not my athlete, not a shot, zone, open/contested, catch/dribble). When you're done, click **Save review** at the bottom, then run the next cell. It applies your fixes to the report and saves them as labels.

This takes a few minutes per game, and it's what makes the stats *verified*: every number in the report has been checked by a person against the film.'''

CODE_REVIEW4 = r'''import base64, json
CLIP_BEFORE_S, CLIP_AFTER_S = 2.0, 2.5     # seconds of video before and after the release
CLIP_WIDTH = 640

if "shots_df" not in globals():
    raise RuntimeError("Run step 8 (measure each shot) first.")
_bd_by_frame = {int(f): g for f, g in bd.groupby("frame")}
_tcross = dict(zip(auto_shots.sid.astype(int), auto_shots.t_cross)) if "t_cross" in auto_shots.columns else {}

def _box_near(pid_, pf):
    for k in (0, -1, 1, -2, 2):
        bb = boxes_by_frame_pid.get(pf + k * STRIDE, {}).get(int(pid_))
        if bb is not None:
            return bb
    return None

def _review_clip(r):
    f0 = max(0, int(round((r.t - CLIP_BEFORE_S) * FPS)))
    f1 = min(NFRAMES - 1, int(round((max(r.t, _tcross.get(int(r.sid), r.t)) + CLIP_AFTER_S) * FPS)))
    sc = CLIP_WIDTH / W
    size = (CLIP_WIDTH, int(round(H * sc / 2)) * 2)
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    raw, fin = f"_rv_{int(r.sid)}_raw.mp4", f"_rv_{int(r.sid)}.mp4"
    out = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), FPS / 2, size)
    for f in range(f0, f1 + 1):
        ok_, fr = cap.read()
        if not ok_:
            break
        if (f - f0) % 2:
            continue
        pf = START_FRAME + ((f - START_FRAME) // STRIDE) * STRIDE
        bb = _box_near(r.shooter, pf)
        if bb is not None:
            cv2.rectangle(fr, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), (0, 255, 255), 3)
        if pf in _bd_by_frame:
            for q in _bd_by_frame[pf].itertuples():
                cv2.circle(fr, (int(q.x), int(q.y)), 6, (0, 140, 255), -1)
        if pf in mats and len(RIMS):
            c, w = rim_in_frame(int(r.rim), pf)
            if -50 < c[0] < W + 50 and -50 < c[1] < H + 50:
                cv2.circle(fr, (int(c[0]), int(c[1])), int(max(5, w / 2)), (0, 255, 0), 2)
        if f >= r.t * FPS:
            cv2.putText(fr, "release", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        out.write(cv2.resize(fr, size))
    out.release()
    cap.release()
    to_h264(raw, fin)
    data = base64.b64encode(open(fin, "rb").read()).decode()
    for x in (raw, fin):
        try:
            os.remove(x)
        except OSError:
            pass
    return data

_cards = []
print(f"Making {len(shots_df)} review clips...")
for r in shots_df.itertuples():
    _cards.append(dict(sid=int(r.sid), t=round(float(r.t), 1), video=_review_clip(r),
                       made=bool(r.made), zone=str(getattr(r, "zone", "") or ""), status=str(getattr(r, "status", "") or ""),
                       shot_type=str(getattr(r, "shot_type", "") or ""),
                       dist=None if pd.isna(getattr(r, "dist_hoop_ft", np.nan)) else float(r.dist_hoop_ft),
                       dfd=None if pd.isna(getattr(r, "nearest_def_ft", np.nan)) else float(r.nearest_def_ft)))

REVIEW = {}
def _save_review(js):
    global REVIEW
    REVIEW = {int(k): v for k, v in json.loads(js).items()}
    json.dump(REVIEW, open("review.json", "w"), indent=1)
    return {"saved": len(REVIEW)}
_colab = False
try:
    from google.colab import output as _co
    _co.register_callback("nb_save_review", _save_review)
    _colab = True
except Exception:
    pass

_html = """
<style>
.rv{font-family:system-ui,sans-serif;color:#111;max-width:1100px}
.rv .card{display:flex;gap:16px;border:1px solid #d1d5db;border-radius:10px;padding:12px;margin:10px 0;background:#fff;align-items:flex-start}
.rv .card.done{border-color:#16a34a;background:#f0fdf4}
.rv .card.changed{border-color:#d97706;background:#fffbeb}
.rv video{width:520px;max-width:55vw;border-radius:6px;background:#000}
.rv .f{display:grid;grid-template-columns:120px 1fr;gap:6px 10px;align-items:center;font-size:14px;min-width:330px}
.rv select{font-size:14px;padding:3px}
.rv button{font-size:14px;padding:6px 12px;border-radius:6px;border:1px solid #9ca3af;background:#f9fafb;cursor:pointer}
.rv button.ok{background:#16a34a;color:#fff;border-color:#15803d}
.rv .hd{font-weight:600;margin-bottom:6px}
.rv .bar{position:sticky;bottom:0;background:#fff;border-top:1px solid #d1d5db;padding:10px;display:flex;gap:12px;align-items:center}
.rv textarea{width:100%;height:80px;font-size:12px}
</style>
<div class="rv" id="rv"></div>
<script>
const CARDS = __CARDS__;
const COLAB = __COLAB__;
const OPTS = {made:[["true","Made"],["false","Missed"]], athlete:[["true","My athlete"],["false","Not my athlete"]],
  real:[["true","Real shot"],["false","Not a shot"]],
  zone:[["Paint","Paint"],["Mid-range","Mid-range"],["Corner 3","Corner 3"],["Wing 3","Wing 3"],["Top 3","Top 3"]],
  status:[["open","Open"],["contested","Contested"],["unknown","Can't tell"]],
  shot_type:[["catch and shoot","Catch and shoot"],["off the dribble","Off the dribble"],["unknown","Can't tell"]]};
const LABELS = {made:"Result", athlete:"Shooter", real:"Shot?", zone:"Zone", status:"Defense", shot_type:"Shot type"};
const state = {};
const root = document.getElementById("rv");
CARDS.forEach(c => {
  const auto = {made:String(c.made), athlete:"true", real:"true", zone:c.zone, status:c.status, shot_type:c.shot_type};
  state[c.sid] = {reviewed:false, auto:auto, value:Object.assign({}, auto)};
  const d = document.createElement("div"); d.className = "card"; d.id = "c"+c.sid;
  let f = `<div><div class="hd">Shot #${c.sid} at ${c.t}s` + (c.dist!==null ? ` | ${c.dist.toFixed(1)} ft from the hoop` : "") +
          (c.dfd!==null ? ` | nearest defender ${c.dfd.toFixed(1)} ft` : "") + `</div><div class="f">`;
  for (const k of Object.keys(OPTS)) {
    let opts = OPTS[k].map(o => `<option value="${o[0]}" ${o[0]===auto[k]?"selected":""}>${o[1]}</option>`).join("");
    if (!OPTS[k].some(o => o[0]===auto[k])) opts = `<option value="${auto[k]}" selected>${auto[k]||"(none)"}</option>` + opts;
    f += `<label>${LABELS[k]}</label><select data-k="${k}">${opts}</select>`;
  }
  f += `</div><div style="margin-top:10px"><button class="ok">Looks right</button></div></div>`;
  d.innerHTML = `<video controls loop muted playsinline src="data:video/mp4;base64,${c.video}"></video>` + f;
  root.appendChild(d);
  d.querySelectorAll("select").forEach(s => s.addEventListener("change", () => {
    state[c.sid].value[s.dataset.k] = s.value; state[c.sid].reviewed = true; paint(c.sid); }));
  d.querySelector("button.ok").addEventListener("click", () => { state[c.sid].reviewed = true; paint(c.sid); });
  d.querySelector("video").addEventListener("mouseenter", e => e.target.play());
});
function paint(sid){
  const s = state[sid], el = document.getElementById("c"+sid);
  const changed = Object.keys(s.auto).some(k => s.auto[k] !== s.value[k]);
  el.className = "card " + (s.reviewed ? (changed ? "changed" : "done") : "");
  count();
}
const bar = document.createElement("div"); bar.className = "bar";
bar.innerHTML = `<button id="rvsave" class="ok">Save review</button><span id="rvst"></span>`;
root.appendChild(bar);
const ta = document.createElement("textarea"); ta.style.display = "none"; root.appendChild(ta);
function count(){
  const n = Object.values(state).filter(s => s.reviewed).length;
  document.getElementById("rvst").textContent = `${n} of ${CARDS.length} shots reviewed`;
}
count();
document.getElementById("rvsave").addEventListener("click", () => {
  const out = {};
  for (const [sid, s] of Object.entries(state)) out[sid] = {reviewed:s.reviewed, auto:s.auto, value:s.value};
  const js = JSON.stringify(out);
  if (COLAB && window.google && google.colab && google.colab.kernel) {
    google.colab.kernel.invokeFunction("nb_save_review", [js], {})
      .then(() => { document.getElementById("rvst").textContent = "Saved. Now run the next cell."; })
      .catch(e => { ta.style.display = "block"; ta.value = js; document.getElementById("rvst").textContent = "Could not save automatically: copy the text below into REVIEW_JSON in the next cell."; });
  } else {
    ta.style.display = "block"; ta.value = js;
    document.getElementById("rvst").textContent = "Copy the text below into REVIEW_JSON in the next cell.";
  }
});
</script>
"""
from IPython.display import HTML, display
display(HTML(_html.replace("__CARDS__", json.dumps(_cards)).replace("__COLAB__", "true" if _colab else "false")))
print("Review each shot, click Save review at the bottom, then run the next cell.")'''

CODE_APPLY4 = r'''REVIEW_JSON = ""                 # only if saving did not work: paste the text from the review screen here
SAVE_TRAINING_FRAMES = False     # True = also keep the release frames as pictures for training. Only for film you have permission to keep
GAME_NAME = globals().get("GAME_NAME") or "game"

_rv = {}
if REVIEW_JSON.strip():
    _rv = {int(k): v for k, v in json.loads(REVIEW_JSON).items()}
elif globals().get("REVIEW"):
    _rv = REVIEW
elif os.path.exists("review.json"):
    _rv = {int(k): v for k, v in json.load(open("review.json")).items()}
if not _rv:
    raise RuntimeError("No review found. In the review screen click 'Save review' (or paste its text into REVIEW_JSON), then run this cell.")

_shots_before = shots_df.copy()
if "LABELS_DIR" not in globals():
    LABELS_DIR = "labels"
_fields = ["made", "zone", "status", "shot_type"]
wrong = {k: 0 for k in _fields + ["athlete", "real"]}
n_rev = 0
keep = []
for i, r in shots_df.iterrows():
    d = _rv.get(int(r.sid))
    if not d or not d.get("reviewed"):
        keep.append(i)
        continue
    n_rev += 1
    v, a = d["value"], d["auto"]
    for k in wrong:
        if str(v.get(k)) != str(a.get(k)):
            wrong[k] += 1
    if v.get("athlete") == "false" or v.get("real") == "false":
        continue
    shots_df.at[i, "made"] = v["made"] == "true"
    for k in ("zone", "status", "shot_type"):
        shots_df.at[i, k] = v[k]
    keep.append(i)
n_unrev = int(sum(1 for r in shots_df.itertuples() if not (_rv.get(int(r.sid)) or {}).get("reviewed")))
shots_df = shots_df.loc[keep].reset_index(drop=True)
shots_df["reviewed"] = [bool((_rv.get(int(s)) or {}).get("reviewed")) for s in shots_df.sid]
all_df = pd.concat([all_df[~all_df.is_athlete], shots_df.assign(is_athlete=True)], ignore_index=True)
ok = shots_df[shots_df.zone.notna()].copy()

print(f"Reviewed {n_rev} shots ({n_unrev} not reviewed; those keep their automatic labels). {len(shots_df)} shots are in the report.")
if n_rev:
    print("How often the automatic labels were wrong in this game (the number to drive down):")
    for k, lab in (("made", "made/missed"), ("athlete", "wrong player"), ("real", "not a real shot"), ("zone", "zone"),
                   ("status", "open/contested"), ("shot_type", "catch/dribble")):
        print(f"   {lab:16s} {wrong[k]} of {n_rev}")

# labels for training better models later
os.makedirs(LABELS_DIR, exist_ok=True)
_meas = {int(r.sid): r for r in _shots_before.itertuples()}
_lab = []
for r in auto_shots.itertuples():
    d = _rv.get(int(r.sid))
    if not d or not d.get("reviewed"):
        continue
    m_ = _meas.get(int(r.sid))
    _num = lambda v: None if v is None or (isinstance(v, float) and v != v) or pd.isna(v) else float(v)
    _lab.append(dict(game=GAME_NAME, sid=int(r.sid), t=float(r.t), t_cross=_num(getattr(r, "t_cross", None)),
                     shooter_pid=None if pd.isna(r.shooter_pid) else int(r.shooter_pid), auto=d["auto"], human=d["value"],
                     evidence=dict(dx_rw=_num(getattr(r, "dx_rw", None)), below=_num(getattr(r, "below", None)), rise=_num(getattr(r, "rise", None)),
                                   possession_s=_num(getattr(r, "possession_s", None)),
                                   nearest_def_ft=None if m_ is None else _num(m_.nearest_def_ft),
                                   dist_hoop_ft=None if m_ is None else _num(m_.dist_hoop_ft))))
    if SAVE_TRAINING_FRAMES:
        os.makedirs(f"{LABELS_DIR}/{GAME_NAME}", exist_ok=True)
        cv2.imwrite(f"{LABELS_DIR}/{GAME_NAME}/shot{int(r.sid)}_release.jpg", read_frame(snap_frame(float(r.t))))
json.dump(_lab, open(f"{LABELS_DIR}/{GAME_NAME}_shots.json", "w"), indent=1)
print(f"Saved {len(_lab)} labeled shots to {LABELS_DIR}/{GAME_NAME}_shots.json" + (" with release frames." if SAVE_TRAINING_FRAMES else " (labels only, no video frames)."))
print("Next game, the 'learn from past reviews' cell (step 6a) uses these to make better automatic calls.")'''
