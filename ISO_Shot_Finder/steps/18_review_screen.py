# Notebook cell 46, copied as-is for reading. Cells share global variables, so this file does not run alone.

if len(shots_df) and 'flags' not in shots_df: pass
REVIEW_ALL = False            # True = cards for every shot, like before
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
import base64, json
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
print(f"Making {len(_to_review)} review clips...")
for r in _to_review.itertuples():
    _cards.append(dict(sid=int(r.sid), t=round(float(r.t), 1), video=_review_clip(r),
                       made=bool(r.made), zone=str(getattr(r, "zone", "") or ""), status=str(getattr(r, "status", "") or ""),
                       shot_type=str(getattr(r, "shot_type", "") or ""),
                       dist=None if pd.isna(getattr(r, "dist_hoop_ft", np.nan)) else float(r.dist_hoop_ft),
                       why=str(r.flags), dfd=None if pd.isna(getattr(r, "nearest_def_ft", np.nan)) else float(r.nearest_def_ft)))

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
  let f = `<div><div class="hd">Shot #${c.sid} at ${Math.floor(c.t/60)}:${(c.t%60).toFixed(1).padStart(4,'0')}` + (c.dist!==null ? ` | ${c.dist.toFixed(1)} ft from the hoop` : "") + (c.why ? `<div style="color:#c2410c;font-weight:600">Check: ${c.why}</div>` : "") +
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
print("Review each shot, click Save review at the bottom, then run the next cell.")
