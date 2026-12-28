"""New front-end cells for the notebook: click picker, calibration fit with hard checks, teams with labeling."""

MD_PICK = r'''## 2. Show it where the court and the rim are (click, don't type)

Run the cell below. It shows a few frames from your clip. For each frame you can click **known spots on the court** (corners of the painted lane, the free-throw line, the center of the center circle, ...) and the **two edges of a rim**. Pick the spot name from the list, then click that spot in the picture. A small magnifier follows your mouse.

Tips that make it work:
- You only need to click what you can actually see. **4 spots is the minimum, 6+ spread out is much better** (the notebook measures its own error and refuses to continue if the clicks don't agree with each other).
- Use at least **one frame where a rim is visible** (click `Rim: left edge` and `Rim: right edge`).
- Use frames from different times. Every frame you click re-anchors the camera, which removes drift. A frame at tip-off (center circle) plus a frame near each basket is ideal.
- "Left" and "right" basket mean left and right **on your screen** when the camera is on the main sideline. "Near" sideline = the one closest to the camera. Just stay consistent.
- **Score graphic on screen?** Box each team's score: pick `Score box ... top-left corner`, click just above-left of the score digits, then `bottom-right corner` just below-right (wide enough for two digits, but not touching the team name or fouls). Do it on one frame only; the graphic doesn't move. This lets step 6c use the scoreboard to call makes and misses.
- Clicks are saved as you make them. When you're done, run the next cell.'''

CODE_PICKER = r'''import base64, json
from IPython.display import HTML, display

PICK_TIMES = None      # None = 8 frames spread over the clip. Or give a list of seconds, e.g. [0, 12, 30, 55]

# name: (label shown in the list, court x in feet, court y in feet). Court is 94 x 50 ft. Left basket at x=0, near sideline at y=0.
COURT_LM = {}
def _add(key, label, x, y):
    COURT_LM[key] = (label, float(x), float(y))
for side, sx, sgn in (("L", 0.0, 1), ("R", 94.0, -1)):
    nm = "Left" if side == "L" else "Right"
    _add(f"{side}_LANE_BASE_NEAR", f"{nm} lane: baseline end, near side", sx, 19)
    _add(f"{side}_LANE_BASE_FAR", f"{nm} lane: baseline end, far side", sx, 31)
    _add(f"{side}_FT_NEAR", f"{nm} lane: free-throw line, near corner", sx + sgn * 19, 19)
    _add(f"{side}_FT_FAR", f"{nm} lane: free-throw line, far corner", sx + sgn * 19, 31)
    _add(f"{side}_FT_CIRCLE_TOP", f"{nm} free-throw circle: the point farthest from the basket", sx + sgn * 25, 25)
    _add(f"{side}_CORNER_NEAR", f"{nm} baseline meets near sideline (corner)", sx, 0)
    _add(f"{side}_CORNER_FAR", f"{nm} baseline meets far sideline (corner)", sx, 50)
_add("C_CENTER", "Center of the center circle (jump-ball spot)", 47, 25)
_add("C_HALF_NEAR", "Half-court line meets the NEAR sideline", 47, 0)
_add("C_HALF_FAR", "Half-court line meets the FAR sideline", 47, 50)
_add("C_CIRC_NEAR", "Center circle meets half-court line, near side", 47, 19)
_add("C_CIRC_FAR", "Center circle meets half-court line, far side", 47, 31)
_add("C_CIRC_LEFT", "Center circle: leftmost point (on the line between baskets)", 41, 25)
_add("C_CIRC_RIGHT", "Center circle: rightmost point (on the line between baskets)", 53, 25)
RIM_LM = {"RIM_LEFT": "Rim: left edge of the orange ring (on screen)", "RIM_RIGHT": "Rim: right edge of the orange ring (on screen)"}
SCORE_LM = {"SCORE_A_TL": "Score box, team on the LEFT of the score graphic: top-left corner of its score digits",
            "SCORE_A_BR": "Score box, team on the LEFT: bottom-right corner (leave room for a 2nd digit)",
            "SCORE_B_TL": "Score box, team on the RIGHT of the score graphic: top-left corner of its score digits",
            "SCORE_B_BR": "Score box, team on the RIGHT: bottom-right corner (leave room for a 2nd digit)",
            "SCORE_CLOCK_TL": "Game clock (optional, drops shots after the whistle): top-left corner of the clock digits",
            "SCORE_CLOCK_BR": "Game clock: bottom-right corner of the clock digits"}

if PICK_TIMES is None:
    PICK_TIMES = [float(t) for t in np.linspace(START_SECONDS, START_SECONDS + max(1.0, MAX_SECONDS - 1.0), 8)
                  if t < NFRAMES / FPS]
_dur = NFRAMES / FPS
_win_end = min(_dur, START_SECONDS + MAX_SECONDS)
_outside = [t for t in PICK_TIMES if t < START_SECONDS or t > _win_end]
if _outside:
    print(f"HEADS UP: these frames are outside the part being analyzed ({START_SECONDS:.0f} s to {_win_end:.0f} s) and were removed: {_outside}. "
          f"To use them, raise MAX_SECONDS in the settings cell (for example to {int(max(_outside) - START_SECONDS) + 5}) and rerun from the settings cell.")
    PICK_TIMES = [t for t in PICK_TIMES if START_SECONDS <= t <= _win_end]
print(f"Readable clip length: {_dur:.1f} s ({NFRAMES} frames). Processing window: {START_SECONDS:.0f} s to {min(_dur, START_SECONDS + MAX_SECONDS):.0f} s.")
if _dur < 10:
    raise RuntimeError(f"The video being used ({ORIGINAL_VIDEO if 'ORIGINAL_VIDEO' in globals() else VIDEO}) is only {_dur:.1f} s long. "
                       "Check that VIDEO in the settings cell is the full game file in the Files panel, and that its upload has finished "
                       "(the Files panel shows a progress ring while uploading). Then rerun from the top.")
if len(PICK_TIMES) < 4:
    print("WARNING: only", len(PICK_TIMES), "frame(s) to pick from. Either the clip is much shorter than you think (the length above should match your video), "
          "or START_SECONDS / MAX_SECONDS in the settings are too small. You can also set PICK_TIMES = [0, 20, 40, 60] by hand at the top of this cell.")
frames_js = []
for t in PICK_TIMES:
    fr = read_frame(int(round(t * FPS)))
    sc = min(1.0, 1280.0 / fr.shape[1])
    if sc < 1.0:
        fr = cv2.resize(fr, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    frames_js.append(dict(sec=round(float(t), 2), img="data:image/jpeg;base64," + base64.b64encode(buf).decode(), scale=float(sc)))

# v4.8: every click is saved per game, here AND in your Drive (ISO/clicks), so a Colab reset never loses them
_game_c = GAME_NAME
PICKS_FILE = f"picks_{_game_c}.json"
PICKS_DRIVE = f"/content/drive/MyDrive/ISO/clicks/{_game_c}.json" if os.path.isdir("/content/drive/MyDrive") else None
PICKS = []        # filled by the picker: [{"sec": 12.0, "pts": [{"name": "L_FT_NEAR", "u": 512.0, "v": 301.5}, ...]}, ...]
_saved_before = []
for _src in [PICKS_FILE, PICKS_DRIVE]:
    if _src and os.path.exists(_src):
        try:
            _saved_before = json.load(open(_src))
            PICKS = _saved_before
            print(f"Reloaded {sum(len(p['pts']) for p in PICKS)} earlier click(s) on {len(PICKS)} frame(s) from {_src}. "
                  "Nothing to click unless you want to change them.")
            break
        except Exception:
            _saved_before = []

def _save_picks(js):
    global PICKS
    PICKS = json.loads(js)
    for _dst in (PICKS_FILE, PICKS_DRIVE):
        if _dst:
            try:
                os.makedirs(os.path.dirname(_dst) or ".", exist_ok=True)
                with open(_dst, "w") as fh:
                    json.dump(PICKS, fh)
            except OSError:
                pass
    return {"n": sum(len(p["pts"]) for p in PICKS)}

try:
    from google.colab import output as _co
    _co.register_callback("nb_save_picks", _save_picks)
    _HAS_COLAB = True
except Exception:
    _HAS_COLAB = False

_cfg = dict(frames=frames_js,
            court=[[k, v[0]] for k, v in COURT_LM.items()],
            rim=[[k, v] for k, v in RIM_LM.items()],
            score=[[k, v] for k, v in SCORE_LM.items()],
            colab=_HAS_COLAB, saved=_saved_before)
_html = r"""
<div id="pk" style="font-family:system-ui,sans-serif;max-width:1180px">
 <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:8px">
  <label>Frame <select id="pk_frame"></select></label>
  <label>Click this spot <select id="pk_lm" style="max-width:420px"></select></label>
  <button id="pk_undo">Undo last</button>
  <button id="pk_clear">Clear this frame</button>
  <span id="pk_status" style="color:#555"></span>
 </div>
 <div style="display:flex;gap:10px;align-items:flex-start">
  <canvas id="pk_cv" style="border:1px solid #888;cursor:crosshair;max-width:100%"></canvas>
  <div>
   <canvas id="pk_mag" width="160" height="160" style="border:1px solid #888;background:#222"></canvas>
   <div id="pk_list" style="font-size:12px;margin-top:6px;max-width:230px"></div>
  </div>
 </div>
 <details style="margin-top:6px"><summary>Backup: copy of your clicks (only needed if the cell below says it has none)</summary>
  <textarea id="pk_json" rows="4" style="width:100%"></textarea></details>
</div>
<script>
(function(){
 const CFG = __CFG__;
 const sel = (id)=>document.getElementById(id);
 const cv = sel('pk_cv'), ctx = cv.getContext('2d'), mag = sel('pk_mag'), mg = mag.getContext('2d');
 const imgs = CFG.frames.map(f=>{const i=new Image(); i.src=f.img; return i;});
 const store = CFG.frames.map((f,i)=>{
   const old = (CFG.saved||[]).find(p=>Math.abs(p.sec-f.sec)<0.01);
   return {sec:f.sec, pts: old ? old.pts.map(q=>({name:q.name, u:q.u, v:q.v, x:q.u*f.scale, y:q.v*f.scale})) : []};
 });
 const names = {}; CFG.court.forEach(c=>names[c[0]]=c[1]); CFG.rim.forEach(c=>names[c[0]]=c[1]); (CFG.score||[]).forEach(c=>names[c[0]]=c[1]);
 let cur = 0, mouse = null;
 CFG.frames.forEach((f,i)=>{const o=document.createElement('option'); o.value=i; o.textContent='t = '+f.sec+' s'; sel('pk_frame').appendChild(o);});
 function fillLM(){
  const s = sel('pk_lm'); s.innerHTML='';
  const g1=document.createElement('optgroup'); g1.label='Rim';
  CFG.rim.forEach(c=>{const o=document.createElement('option'); o.value=c[0]; o.textContent=c[1]; g1.appendChild(o);}); s.appendChild(g1);
  const g2=document.createElement('optgroup'); g2.label='Court';
  CFG.court.forEach(c=>{const o=document.createElement('option'); o.value=c[0]; o.textContent=c[1]; g2.appendChild(o);}); s.appendChild(g2);
  const g3=document.createElement('optgroup'); g3.label='Scoreboard (optional: much better make/miss)';
  (CFG.score||[]).forEach(c=>{const o=document.createElement('option'); o.value=c[0]; o.textContent=c[1]; g3.appendChild(o);}); s.appendChild(g3);
 }
 fillLM();
 function sync(){
  const data = store.filter(s=>s.pts.length).map(s=>({sec:s.sec, pts:s.pts.map(p=>({name:p.name,u:p.u,v:p.v}))}));
  const js = JSON.stringify(data); sel('pk_json').value = js;
  const n = data.reduce((a,s)=>a+s.pts.length,0);
  const st = sel('pk_status');
  if (CFG.colab && window.google && google.colab && google.colab.kernel){
    st.style.color=''; st.textContent = n+' point(s) on '+data.length+' frame(s). Saving...';
    google.colab.kernel.invokeFunction('nb_save_picks',[js],{})
      .then(()=>{ st.style.color='#15803d'; st.textContent = n+' point(s) on '+data.length+' frame(s). Saved.'; })
      .catch(e=>{ st.style.color='#b91c1c'; st.style.fontWeight='bold';
        st.textContent = 'NOT SAVED: the Colab runtime restarted or disconnected, so these clicks did not reach the notebook. Rerun this cell (clicks saved before this are reloaded) and click this frame again.'; });
  } else {
    st.textContent = n+' point(s) on '+data.length+' frame(s). (not connected to Colab: copy the backup text)';
  }
 }
 function draw(){
  const im = imgs[cur]; if(!im.complete||!im.naturalWidth){return;}
  cv.width = im.naturalWidth; cv.height = im.naturalHeight;
  cv.style.width = Math.min(960, im.naturalWidth)+'px';
  ctx.drawImage(im,0,0);
  const r = Math.max(5, im.naturalWidth/200);
  store[cur].pts.forEach(p=>{
   const rim = p.name.startsWith('RIM'), scb = p.name.startsWith('SCORE');
   ctx.lineWidth=2; ctx.strokeStyle = rim?'#00ff66':(scb?'#22d3ee':'#ffd400'); ctx.fillStyle=ctx.strokeStyle;
   ctx.beginPath(); ctx.arc(p.x,p.y,r,0,7); ctx.stroke();
   ctx.beginPath(); ctx.arc(p.x,p.y,1.5,0,7); ctx.fill();
   ctx.font = Math.round(r*2.4)+'px sans-serif'; ctx.lineWidth=3; ctx.strokeStyle='#000';
   const t = p.name.replace('_',' ').replace('_',' ').toLowerCase();
   ctx.strokeText(t,p.x+r+3,p.y-r); ctx.fillText(t,p.x+r+3,p.y-r);
  });
  const L = sel('pk_list'); L.innerHTML = '<b>Clicked on this frame:</b><br>' + (store[cur].pts.length? store[cur].pts.map(p=>'&bull; '+names[p.name]).join('<br>') : 'nothing yet');
  drawMag();
 }
 function drawMag(){
  mg.clearRect(0,0,160,160);
  if(!mouse) return;
  const s=40; mg.imageSmoothingEnabled=false;
  mg.drawImage(cv, mouse.x-s/2, mouse.y-s/2, s, s, 0,0,160,160);
  mg.strokeStyle='#ff3030'; mg.lineWidth=1; mg.beginPath(); mg.moveTo(80,0); mg.lineTo(80,160); mg.moveTo(0,80); mg.lineTo(160,80); mg.stroke();
 }
 function pos(e){const b=cv.getBoundingClientRect(); return {x:(e.clientX-b.left)*cv.width/b.width, y:(e.clientY-b.top)*cv.height/b.height};}
 cv.addEventListener('mousemove', e=>{mouse=pos(e); drawMag();});
 cv.addEventListener('click', e=>{
  const p = pos(e), name = sel('pk_lm').value;
  store[cur].pts = store[cur].pts.filter(q=>q.name!==name);
  const sc = CFG.frames[cur].scale;
  store[cur].pts.push({name:name, x:p.x, y:p.y, u:p.x/sc, v:p.y/sc});
  const s = sel('pk_lm'); if (s.selectedIndex < s.options.length-1) s.selectedIndex += 1;
  draw(); sync();
 });
 sel('pk_frame').addEventListener('change', e=>{cur=+e.target.value; draw();});
 sel('pk_undo').addEventListener('click', ()=>{store[cur].pts.pop(); draw(); sync();});
 sel('pk_clear').addEventListener('click', ()=>{store[cur].pts=[]; draw(); sync();});
 imgs.forEach((im,i)=>{im.onload=()=>{ if(i===cur) draw(); };});
 draw();
 window.__pk = {store, sync, draw, setFrame:(i)=>{cur=i; sel('pk_frame').value=i; draw();}, click:(x,y,name)=>{sel('pk_lm').value=name; cv.dispatchEvent(new MouseEvent('click',{clientX:cv.getBoundingClientRect().left+x*cv.getBoundingClientRect().width/cv.width, clientY:cv.getBoundingClientRect().top+y*cv.getBoundingClientRect().height/cv.height}));}};
})();
</script>
""".replace("__CFG__", json.dumps(_cfg))
display(HTML(_html))
print("Click the spots, then run the next cell.")'''

MD_FIT = r'''## 2b. Check the clicks (this is the safety net)

This turns your clicks into a court map, measures how well your clicks agree with each other (in feet), and **stops with a plain message if they don't**. It then draws the yellow court lines and the green rim circle on every frame you clicked. **Look at those pictures.** The lines must sit on the painted lines. If they don't, go back to the picker, fix the point it names, and run this cell again. Don't continue to tracking until this looks right.'''

CODE_FIT = r'''# ======================= camera model =======================
# A game camera sits on a fixed tripod: its position never changes, it only pans, tilts and zooms.
# So every frame is described by 4 numbers (3 for direction, 1 for zoom) plus ONE camera position shared by the whole clip.
# This can't produce a squashed or skewed court the way a free-form 8-number map can.
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as _Rot

_PPX, _PPY = W / 2.0, H / 2.0

def _K(f):
    return np.array([[f, 0, _PPX], [0, f, _PPY], [0, 0, 1.0]])

def cam_R(p):
    return _Rot.from_rotvec(np.asarray(p[:3], float)).as_matrix()

def cam_floorH(p, C=None):
    """court feet (x, y) on the floor -> picture pixels"""
    C = CAM_C if C is None else C
    R = cam_R(p)
    return _K(np.exp(p[3])) @ np.column_stack([R[:, 0], R[:, 1], -R @ C])

def cam_project(p, P3, C=None):
    """Nx3 points (x, y, internal height) -> pixels. Use height = CAM_UP * feet above the floor."""
    C = CAM_C if C is None else C
    q = (np.atleast_2d(P3) - C) @ cam_R(p).T @ _K(np.exp(p[3])).T
    return q[:, :2] / q[:, 2:3]

def cam_mat(p):
    """picture pixels -> court feet (the matrix the rest of the notebook uses)"""
    return np.linalg.inv(cam_floorH(p))

def _decompose(Hf):
    """court->pixel floor matrix -> (rotvec, log focal, camera position) or None"""
    T = np.array([[1, 0, -_PPX], [0, 1, -_PPY], [0, 0, 1.0]])
    h = T @ Hf
    h1, h2 = h[:, 0], h[:, 1]
    den = h1[2] * h2[2]
    if abs(den) < 1e-15:
        return None
    f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / den
    if not f2 > 0:
        return None
    f = float(np.sqrt(f2))
    A = np.linalg.inv(_K(f)) @ Hf
    lam = 2.0 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
    if (A @ np.array([47.0, 25.0, 1.0]))[2] * lam < 0:
        lam = -lam                                   # the court must be in front of the camera
    r1, r2, t = A[:, 0] * lam, A[:, 1] * lam, A[:, 2] * lam
    Rm = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(Rm)
    Rm = U @ Vt
    if np.linalg.det(Rm) < 0:
        return None
    C = -Rm.T @ t
    return np.r_[_Rot.from_matrix(Rm).as_rotvec(), np.log(f)], C

if not PICKS:
    raise RuntimeError("No clicks found. Run the picker cell above, click some points, then run this cell. "
                       "If you did click, open 'Backup' under the picture, copy the text, and set PICKS = json.loads(that text in quotes).")

MAX_MEAN_ERR_FT, MAX_ERR_FT = 1.5, 3.5

def hmap(Mx, pts):
    """Apply a 3x3 matrix to Nx2 points."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[pts, np.ones(len(pts))] @ np.asarray(Mx, float).T
    return q[:, :2] / q[:, 2:3]

def _fit_frame(sec, pts):
    cp = [(p["name"], p["u"], p["v"]) for p in pts if p["name"] in COURT_LM]
    if len(cp) < 4:
        return None, [f"only {len(cp)} court point(s); need at least 4"]
    names = [c[0] for c in cp]
    pix = np.float32([[c[1], c[2]] for c in cp])
    ct = np.float32([[COURT_LM[n][1], COURT_LM[n][2]] for n in names])
    notes = []
    sv = np.linalg.svd(ct - ct.mean(0), compute_uv=False)
    if sv[1] < 0.15 * sv[0] or sv[1] < 3:
        return None, ["points almost on one line: used only together with the other frames"]
    span = ct.max(0) - ct.min(0)
    if len(cp) == 4:
        Hm, _ = cv2.findHomography(pix, ct, 0)
        notes.append("exactly 4 points: this can't be checked against itself. Add 2 more if you can.")
    else:
        Hm, _ = cv2.findHomography(pix, ct, 0)          # plain least squares first, so errors are visible
    if Hm is None:
        raise RuntimeError(f"t={sec}s: could not compute a court map from those points. Check for a mis-click.")
    err = np.hypot(*(hmap(Hm, pix) - ct).T)
    if len(cp) >= 5:
        worst = int(np.argmax(err))
        if err.mean() > MAX_MEAN_ERR_FT or err.max() > MAX_ERR_FT:
            # try dropping the worst point once: a single bad click is the common failure
            keep = [i for i in range(len(cp)) if i != worst]
            if len(keep) >= 4:
                H2, _ = cv2.findHomography(pix[keep], ct[keep], 0)
                e2 = np.hypot(*(hmap(H2, pix[keep]) - ct[keep]).T)
                if H2 is not None and e2.mean() <= MAX_MEAN_ERR_FT and e2.max() <= MAX_ERR_FT:
                    raise RuntimeError(f"t={sec}s: the click for '{COURT_LM[names[worst]][0]}' disagrees with the others by "
                                       f"{err[worst]:.1f} ft. Re-click that point (or clear it) in the picker, then rerun this cell.")
            raise RuntimeError(f"t={sec}s: your clicks disagree with each other (average error {err.mean():.1f} ft, worst "
                               f"{err.max():.1f} ft at '{COURT_LM[names[worst]][0]}'). Usually a point is on the wrong spot or two "
                               "names were swapped (near/far, left/right). Fix it in the picker and rerun.")
    # sanity of the mapped frame
    ctr = hmap(Hm, [[W / 2, H / 2]])[0]
    diag = np.hypot(*(hmap(Hm, [[W, H]])[0] - hmap(Hm, [[0, 0]])[0]))
    if not (-30 < ctr[0] < 125 and -25 < ctr[1] < 75):
        raise RuntimeError(f"t={sec}s: the picture center maps to ({ctr[0]:.0f}, {ctr[1]:.0f}) ft, far off the court. "
                           "A near/far or left/right label is probably swapped.")
    if span[0] < 22 and span[1] < 22:
        notes.append(f"your points cover only {span[0]:.0f} x {span[1]:.0f} ft of court. Fine for anchoring this moment, but positions far away "
                     "from them will be rough until a later frame (with a lane or rim in view) re-anchors it.")
    return (Hm, float(err.mean()), float(err.max()), len(cp), ctr), notes

picks = sorted(PICKS, key=lambda p: p["sec"])
fitted = []
for p in picks:
    res, notes = _fit_frame(p["sec"], p["pts"])
    if res is not None:
        fitted.append((p["sec"], res, notes))
    else:
        for n in notes:
            print(f"t={p['sec']}s: no map on its own ({n}); its points still help the camera fit")
if not fitted:
    raise RuntimeError("No frame has 4 or more court points. Click at least 4 court spots (lane corners, free-throw line ends, "
                       "center circle) on one frame, then rerun.")

# the tracking window starts at the first calibrated frame
first_sec = fitted[0][0]
if abs(first_sec - START_SECONDS) > 1e-6:
    print(f"Moving START_SECONDS from {START_SECONDS} to {first_sec}: that is the first frame with a court map.")
START_SECONDS = first_sec
START_FRAME = int(round(START_SECONDS * FPS))
END_FRAME = min(NFRAMES, START_FRAME + int(MAX_SECONDS * FPS))

CALIBS, RIMS = [], []
print("Court map quality (average / worst disagreement between your clicks, in feet):")
for sec, (Hm, em, ex, n, ctr), notes in fitted:
    f = snap_frame(sec)
    if f > END_FRAME:
        print(f"  t={sec}s is beyond the processed part of the clip (MAX_SECONDS), ignored.")
        continue
    CALIBS.append((f, Hm))
    print(f"  t={sec:6.1f}s: {n} points, {em:.2f} / {ex:.2f} ft   picture center = ({ctr[0]:.0f}, {ctr[1]:.0f}) ft")
    for t_ in notes:
        print(f"      note: {t_}")
CALIBS.sort(key=lambda c: c[0])

for p in picks:
    d = {q["name"]: (q["u"], q["v"]) for q in p["pts"]}
    if "RIM_LEFT" in d and "RIM_RIGHT" in d:
        lx, rx = d["RIM_LEFT"][0], d["RIM_RIGHT"][0]
        if rx <= lx:
            raise RuntimeError(f"t={p['sec']}s: rim 'right edge' is left of 'left edge'. Re-click them.")
        if START_FRAME <= snap_frame(p["sec"]) <= END_FRAME:
            RIMS.append(dict(sec=p["sec"], left=d["RIM_LEFT"], right=d["RIM_RIGHT"]))
    elif "RIM_LEFT" in d or "RIM_RIGHT" in d:
        print(f"t={p['sec']}s: only one rim edge clicked there, ignored. Click both.")
if not RIMS:
    print("\nNOTE: no rim clicked yet. That's fine for checking the court now, but you must add one before tracking (step 3 will stop until you do).")
    print("To add it: in the picker above, use the Frame dropdown to switch to a frame where a rim is visible (do NOT rerun the picker cell, that would erase your clicks),")
    print("choose 'Rim: left edge' and click it, then 'Rim: right edge' and click it. Then rerun this cell. The frame doesn't need any court points.")

# ======================= fit ONE camera to every click on every frame =======================
_obs = []
for p in picks:
    f = snap_frame(p["sec"])
    if not (START_FRAME <= f <= END_FRAME):
        continue
    for q in p["pts"]:
        if q["name"] in COURT_LM:
            lm = COURT_LM[q["name"]]
            _obs.append((f, float(lm[1]), float(lm[2]), float(q["u"]), float(q["v"]), lm[0], p["sec"]))
_inits, _Cs = {}, []
for f, Hm in CALIBS:
    d = _decompose(np.linalg.inv(Hm))
    if d is not None:
        _inits[f] = d[0]
        _Cs.append(d[1])
if not _inits:
    raise RuntimeError("Could not work out the camera from your clicks. Make sure one frame has 5 or more court points that are not all on one line.")
CAM_C = np.median(np.array(_Cs), axis=0)
_ofr = sorted({o[0] for o in _obs})
_by = {f: [o for o in _obs if o[0] == f] for f in _ofr}

def _fit_one(f, starts, C):
    o = _by[f]
    X = np.array([[a[1], a[2], 0.0] for a in o]); U = np.array([[a[3], a[4]] for a in o])
    best = None
    for s in starts:
        r = least_squares(lambda p: (cam_project(p, X, C) - U).ravel(), s, loss="soft_l1", f_scale=4.0)
        if best is None or r.cost < best.cost:
            best = r
    return best.x

_P = {}
for f in _ofr:
    if len(_by[f]) < 2:
        print(f"  frame at t={_by[f][0][6]}s has only 1 court point, not used.")
        continue
    near = sorted(_inits, key=lambda g: abs(g - f))[:3]
    _P[f] = _fit_one(f, ([_inits[f]] if f in _inits else []) + [_inits[g] for g in near], CAM_C)
_fl = sorted(_P)
CAM_UP = 1.0 if CAM_C[2] > 0 else -1.0

# rim clicks on frames that also have court points pin down the camera height
_rimobs = []
for r in RIMS:
    f = snap_frame(r["sec"])
    if f in _P:
        uv = (np.array(r["left"], float) + np.array(r["right"], float)) / 2
        d0 = [np.linalg.norm(cam_project(_P[f], [[hx, 25.0, CAM_UP * 10.0]]) - uv) for hx in (5.25, 88.75)]
        _rimobs.append((f, 5.25 if d0[0] < d0[1] else 88.75, uv))

def _resid(x):
    C = x[:3]
    out = []
    for k, f in enumerate(_fl):
        p = x[3 + 4 * k: 7 + 4 * k]
        o = _by[f]
        X = np.array([[a[1], a[2], 0.0] for a in o]); U = np.array([[a[3], a[4]] for a in o])
        out.append((cam_project(p, X, C) - U).ravel())
    for f, hx, uv in _rimobs:
        k = _fl.index(f)
        out.append(cam_project(x[3 + 4 * k: 7 + 4 * k], [[hx, 25.0, CAM_UP * 10.0]], C).ravel() - uv)
    return np.concatenate(out)

_x0 = np.r_[CAM_C, np.concatenate([_P[f] for f in _fl])]
_sol = least_squares(_resid, _x0, loss="soft_l1", f_scale=4.0, x_scale="jac", max_nfev=4000)
CAM_C = _sol.x[:3]
CAM_UP = 1.0 if CAM_C[2] > 0 else -1.0
CAM_ANCHORS = {f: _sol.x[3 + 4 * k: 7 + 4 * k] for k, f in enumerate(_fl)}

# report: how far each click is from where the fitted camera puts it
print("\nCamera fit to all your clicks together:")
_bad = []
for f in _fl:
    o = _by[f]
    X = np.array([[a[1], a[2], 0.0] for a in o]); U = np.array([[a[3], a[4]] for a in o])
    e = np.hypot(*(cam_project(CAM_ANCHORS[f], X) - U).T)
    print(f"  t={o[0][6]:6.1f}s: {len(o)} points, average {e.mean():.1f} px, worst {e.max():.1f} px")
    for a, ee in zip(o, e):
        if ee > max(8.0, 0.008 * W):
            _bad.append((a[6], a[5], ee))
for f, hx, uv in _rimobs:
    e = float(np.linalg.norm(cam_project(CAM_ANCHORS[f], [[hx, 25.0, CAM_UP * 10.0]]) - uv))
    print(f"  rim at t={f / FPS:.1f}s: {e:.1f} px from your click")
    if e > max(10.0, 0.01 * W):
        _bad.append((round(f / FPS, 1), "rim (center of the two edges)", e))
_cam_ft = np.array([CAM_C[0], CAM_C[1], CAM_C[2] * CAM_UP])
print(f"Camera position: {_cam_ft[0]:.0f} ft along the court, {-_cam_ft[1]:.0f} ft back from the near sideline, {_cam_ft[2]:.0f} ft up.")
if not (0 < _cam_ft[2] < 120) or _cam_ft[1] > 0:
    print("WARNING: that camera position is not realistic (it should be above the floor and outside the court). "
          "A near/far or left/right point name is probably swapped. Check the clicks listed below.")
if _bad:
    print("These clicks disagree with the rest (likely a mis-click or a wrong point name). Re-click them or clear them:")
    for sec_, lab_, ee in sorted(_bad, key=lambda b: -b[2]):
        print(f"   t={sec_}s  {lab_}: {ee:.0f} px off")
else:
    print("All clicks agree with one camera. Good.")
CALIBS = sorted((f, cam_mat(p)) for f, p in CAM_ANCHORS.items())

# the rim picture must have a plausible size for its place on the court (a rim is 1.5 ft across)
for r in RIMS:
    f = snap_frame(r["sec"])
    Hm = [h for ff, h in CALIBS if ff <= f]
    if Hm:
        Hm = Hm[-1]
        c = np.float32([(r["left"][0] + r["right"][0]) / 2, (r["left"][1] + r["right"][1]) / 2])
        ft_per_px = np.hypot(*(hmap(Hm, [c + [1, 0]])[0] - hmap(Hm, [c])[0]))
        wft = (r["right"][0] - r["left"][0]) * ft_per_px
        if not (0.6 < wft < 4.0):
            print(f"WARNING: at t={r['sec']}s the rim you clicked is about {wft:.1f} ft wide by the court map (a rim is 1.5 ft). "
                  "That usually means the rim edges or the court clicks are off. The check pictures will show it.")

# draw the check pictures: court lines on every calibrated frame, rim circles on rim frames
fs = [c[0] for c in CALIBS]
fig, axs = plt.subplots(int(np.ceil(len(fs) / 2)), 2, figsize=(14, 4.2 * int(np.ceil(len(fs) / 2))), squeeze=False)
for ax in axs.ravel():
    ax.axis("off")
for ax, (f, Hm) in zip(axs.ravel(), CALIBS):
    fr = draw_court_on(read_frame(f).copy(), Hm)
    for r in RIMS:
        if snap_frame(r["sec"]) == f:
            (lx, ly), (rx, ry) = r["left"], r["right"]
            cv2.circle(fr, (int((lx + rx) / 2), int((ly + ry) / 2)), int(max(4, abs(rx - lx) / 2)), (0, 255, 0), 3)
    ax.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    ax.set_title(f"t = {f / FPS:.1f}s: yellow lines must sit on the painted lines")
plt.tight_layout()
plt.show()
print(f"{len(CALIBS)} calibrated frame(s), {len(RIMS)} rim(s). If the lines are on the paint" + (", continue." if RIMS else ", now add the rim (see the note above).") + " If not, fix the clicks and rerun this cell.")'''

MD_TEAMS = r'''## 5. Split players into teams, and drop referees, coaches and bench

**Easiest:** read the printed shirt colors, then set `TEAM_A_COLOR` and `TEAM_B_COLOR` (for example "white" and "black") at the top of the cell and rerun. Seated coaches and bench (box not tall enough) and anyone who barely moves are dropped automatically; a shirt with both team colors counts as a referee. (When colors are set, the group labels in the strips below are only for looking at the people.)

Only people who are **on the court** (inside the lines, most of the time they're seen) are considered. They're grouped by jersey color into several small groups, shown below as strips of thumbnails. Look at the strips:
- Two groups (sometimes three if lighting splits a team) are the two teams.
- Groups of referees, coaches or anyone else are ignored.

The notebook guesses the two teams. **If it guessed wrong, set `TEAM_A_GROUPS` and `TEAM_B_GROUPS` to the group numbers you see and rerun this cell.** Anything not listed is ignored.'''

CODE_TEAMS = r'''from sklearn.cluster import KMeans

if "tracks" not in globals():
    raise RuntimeError("Run the tracking cell in step 3 first.")

K_CLUSTERS = 6           # more groups than teams on purpose, so referees and coaches get their own group
MIN_TRACK_FRAMES = 8
MIN_ON_COURT_FRAC = 0.5  # a person must be inside the court lines at least this share of the time
TEAM_A_GROUPS = None     # e.g. [0, 3]. None = let the notebook guess
TEAM_B_GROUPS = None     # e.g. [2]
IGNORE_IDS = set()       # track IDs to drop, e.g. {14, 22}
CLUSTER_OVERRIDE = {}    # force a track to a team: {5: 0} = team A, {7: 1} = team B, {9: -1} = ignore
TEAM_A_COLOR = None      # EASIEST WAY: name the jersey colors you can see, e.g. "white" and "black". None = guess.
TEAM_B_COLOR = None      # choices: white black gray red orange yellow green blue purple pink
MIN_STANDING_RATIO = 1.7 # a standing player's box is at least this much taller than wide; seated coaches and bench are not
MIN_TRAVEL_FT = 5        # a person must move at least this far on the court (benches and coaches barely move)

inside = (tracks.cx.between(-0.5, 94.5)) & (tracks.cy.between(-0.5, 50.5))
frac_in = inside.groupby(tracks.id).mean()
oc = tracks[tracks.on_court & inside & tracks.L.notna()]
col = oc.groupby("id")[["L", "a", "b"]].median()
cnt = oc.groupby("id").size()
_tr = tracks[inside]
ratio = ((_tr.y2 - _tr.y1) / (_tr.x2 - _tr.x1).clip(lower=1)).groupby(_tr.id).median()
travel = (_tr.groupby("id").cx.agg(lambda v: v.quantile(0.9) - v.quantile(0.1)) ** 2
          + _tr.groupby("id").cy.agg(lambda v: v.quantile(0.9) - v.quantile(0.1)) ** 2) ** 0.5
looks_ok = {i: (ratio.get(i, 0) >= MIN_STANDING_RATIO) and (travel.get(i, 0) >= MIN_TRAVEL_FT or cnt.get(i, 0) < 3 * FPS / STRIDE) for i in col.index}
n_seated = sum(1 for i in col.index if ratio.get(i, 0) < MIN_STANDING_RATIO)
n_still = sum(1 for i in col.index if ratio.get(i, 0) >= MIN_STANDING_RATIO and not looks_ok[i])
print(f"Dropped {n_seated} seated or crouched people (coaches, bench) and {n_still} people who barely moved.")
elig = [i for i in col.index if cnt[i] >= MIN_TRACK_FRAMES and frac_in.get(i, 0) >= MIN_ON_COURT_FRAC and looks_ok[i]]

# ---- name each person's shirt color from their picture strips ----
COLOR_NAMES = ["white", "black", "gray", "red", "orange", "yellow", "green", "blue", "purple", "pink"]
def _hsv_bins(px):
    return (px[:, 0].astype(int) // 10) * 64 + (px[:, 1].astype(int) // 32) * 8 + (px[:, 2].astype(int) // 32)

# ---- learn the floor's colors: what shows at the edges of the pictures (floor) much more than in the middle (jersey) ----
_edge_c, _mid_c = np.zeros(18 * 64), np.zeros(18 * 64)
for _ths in thumbs.values():
    for _t in _ths:
        _b = cv2.cvtColor(_t[int(0.2 * _t.shape[0]): int(0.5 * _t.shape[0])], cv2.COLOR_BGR2HSV)
        _edge_c += np.bincount(_hsv_bins(np.r_[_b[:, :7].reshape(-1, 3), _b[:, -7:].reshape(-1, 3)]), minlength=18 * 64)
        _mid_c += np.bincount(_hsv_bins(_b[:, 14:-14].reshape(-1, 3)), minlength=18 * 64)
_ef, _mf = _edge_c / max(1, _edge_c.sum()), _mid_c / max(1, _mid_c.sum())
FLOOR_BINS = (_ef > 0.004) & (_ef > 1.6 * _mf)
print(f"Floor colors learned: {int(FLOOR_BINS.sum())} color bins are treated as floor and ignored when reading jerseys.")

_HUES = (("red", 345, 360), ("red", 0, 12), ("orange", 12, 40), ("yellow", 40, 70), ("green", 70, 170),
         ("blue", 170, 255), ("purple", 255, 300), ("pink", 300, 345))
def _pixel_names(hsv):
    hsv = hsv.astype(int)
    h, sat, v = hsv[:, 0] * 2, hsv[:, 1], hsv[:, 2]
    names = np.full(len(hsv), "", dtype=object)
    black = v < 70
    white = (~black) & (sat < 45) & (v > 170)
    gray = (~black) & (~white) & (sat < 60)
    names[black], names[white], names[gray] = "black", "white", "gray"
    col_ = (~black) & (~white) & (~gray)
    for name, lo, hi in _HUES:
        names[col_ & (h >= lo) & (h < hi)] = name
    return names

# colors that mostly come from the floor (wood, painted lane) are never read as a jersey color
_edge_names, _mid_names = [], []
for _ths in thumbs.values():
    for _t in _ths:
        _b = cv2.cvtColor(_t[int(0.2 * _t.shape[0]): int(0.5 * _t.shape[0])], cv2.COLOR_BGR2HSV)
        _edge_names.append(_pixel_names(np.r_[_b[:, :7].reshape(-1, 3), _b[:, -7:].reshape(-1, 3)]))
        _mid_names.append(_pixel_names(_b[:, 16:-16].reshape(-1, 3)))
_edge_names = np.concatenate(_edge_names) if _edge_names else np.array([], dtype=object)
_mid_names = np.concatenate(_mid_names) if _mid_names else np.array([], dtype=object)
FLOOR_NAMES = {n for n in COLOR_NAMES if n not in ("white", "black", "gray") and len(_edge_names)
               and (_edge_names == n).mean() >= 0.15 and (_edge_names == n).mean() > 1.5 * (_mid_names == n).mean()}
if TEAM_A_COLOR or TEAM_B_COLOR:
    FLOOR_NAMES -= {TEAM_A_COLOR, TEAM_B_COLOR}
print("Floor colors (ignored when reading jerseys):", sorted(FLOOR_NAMES) or "none",
      "| if a team really wears one of these, set TEAM_A_COLOR / TEAM_B_COLOR yourself.")

def shirt_color_fractions(img_bgr):
    t = img_bgr[int(0.2 * img_bgr.shape[0]): int(0.5 * img_bgr.shape[0]), 12:-12]
    names = _pixel_names(cv2.cvtColor(t, cv2.COLOR_BGR2HSV).reshape(-1, 3))
    names = names[~FLOOR_BINS[_hsv_bins(cv2.cvtColor(t, cv2.COLOR_BGR2HSV).reshape(-1, 3))]]
    names = names[~np.isin(names, list(FLOOR_NAMES))] if FLOOR_NAMES else names
    out = {n: 0.0 for n in COLOR_NAMES}
    if len(names) < 25:
        return out
    for n in COLOR_NAMES:
        out[n] = float((names == n).mean())
    return out
person_colors = {}
for i, ths in thumbs.items():
    if ths:
        fr = [shirt_color_fractions(t) for t in ths]
        person_colors[i] = {n: float(np.mean([f[n] for f in fr])) for n in COLOR_NAMES}
_tot = {n: 0.0 for n in COLOR_NAMES}
for i in elig:
    if i in person_colors:
        top = max(person_colors[i], key=person_colors[i].get)
        _tot[top] += 1
print("Shirt colors among people on the court:", {n: int(c) for n, c in _tot.items() if c})
if not (TEAM_A_COLOR and TEAM_B_COLOR):
    _rank = [n for n, c in sorted(_tot.items(), key=lambda kv: -kv[1]) if c > 0 and n != "gray"]   # gray = referees
    if len(_rank) >= 2:
        TEAM_A_COLOR, TEAM_B_COLOR = _rank[0], _rank[1]
        print(f"Guessing the jerseys: team A = {TEAM_A_COLOR}, team B = {TEAM_B_COLOR}. "
              "If that's wrong, set TEAM_A_COLOR and TEAM_B_COLOR at the top of this cell and rerun.")
big = col.loc[elig]
if len(big) < 4:
    raise RuntimeError("Fewer than 4 people were found on the court. Most likely the court map is wrong: go back to step 2b, "
                       "look at the check pictures, and fix the clicks.")
k = min(K_CLUSTERS, len(big))
km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(big.values)
group_of = dict(zip(big.index.tolist(), km.labels_.tolist()))
dets = pd.Series(group_of).map(lambda g: g).to_frame("g")
dets["n"] = [int(cnt[i]) for i in dets.index]
size = dets.groupby("g").n.sum().sort_values(ascending=False)
centers = km.cluster_centers_

if TEAM_A_GROUPS is None or TEAM_B_GROUPS is None:
    cand = [g for g in size.index if size[g] >= 0.12 * size.sum()] or list(size.index[:2])
    best, pair = -1, (cand[0], cand[1] if len(cand) > 1 else cand[0])
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            d = float(np.linalg.norm(centers[cand[i]] - centers[cand[j]]))
            if d > best:
                best, pair = d, (cand[i], cand[j])
    A_, B_ = [int(pair[0])], [int(pair[1])]
    if not (TEAM_A_COLOR and TEAM_B_COLOR):
        print(f"Guessing: team A = group {A_}, team B = group {B_} (the two big groups whose colors differ most).")
        print("If the strips show it differently, set TEAM_A_GROUPS and TEAM_B_GROUPS at the top of this cell and rerun.")
else:
    A_, B_ = list(TEAM_A_GROUPS), list(TEAM_B_GROUPS)

rest = col.drop(big.index)
rest = rest[[frac_in.get(i, 0) >= MIN_ON_COURT_FRAC for i in rest.index]]
if len(rest):
    group_of.update(dict(zip(rest.index.tolist(), km.predict(rest.values).tolist())))
team_of = {}
for i, g in group_of.items():
    team_of[i] = 0 if g in A_ else (1 if g in B_ else -1)
# people seen too briefly, or mostly off court, are not players
cluster_of = {int(i): t for i, t in team_of.items()}
if TEAM_A_COLOR and TEAM_B_COLOR:
    cluster_of = {}
    for i in elig:
        pc_ = person_colors.get(i)
        if not pc_:
            continue
        a_, b_ = pc_.get(TEAM_A_COLOR, 0), pc_.get(TEAM_B_COLOR, 0)
        g_, k_ = pc_.get("gray", 0), pc_.get("black", 0)
        if "gray" not in (TEAM_A_COLOR, TEAM_B_COLOR) and g_ >= 0.25 and k_ >= 0.25 and pc_.get("white", 0) < 0.3:
            cluster_of[int(i)] = -1          # gray-and-black stripes: a referee
            continue
        if "white" in (TEAM_A_COLOR, TEAM_B_COLOR) and "gray" not in (TEAM_A_COLOR, TEAM_B_COLOR) and k_ < 0.2:
            if TEAM_A_COLOR == "white":
                a_ += g_                     # a white jersey in shadow reads as gray
            else:
                b_ += g_
        if a_ >= 0.3 and b_ >= 0.3:
            cluster_of[int(i)] = -1          # both colors in one shirt (striped): a referee
        elif "gray" not in (TEAM_A_COLOR, TEAM_B_COLOR) and g_ >= 0.3 and g_ >= max(a_, b_) * 0.8:
            cluster_of[int(i)] = -1          # gray-and-black stripes: a referee
        elif a_ >= 0.4 and a_ > b_:
            cluster_of[int(i)] = 0
        elif b_ >= 0.4 and b_ > a_:
            cluster_of[int(i)] = 1
        else:
            cluster_of[int(i)] = -1
    print(f"Teams set by color: A = {TEAM_A_COLOR}, B = {TEAM_B_COLOR}. People who match neither (or both) are ignored.")
else:
    cluster_of = {i: (t if i in set(elig) else -1) for i, t in cluster_of.items()}
cluster_of.update(CLUSTER_OVERRIDE)
tracks["cluster"] = tracks.id.map(cluster_of).fillna(-1).astype(int)
tracks.loc[tracks.id.isin(IGNORE_IDS), "cluster"] = -1

if TEAM_A_COLOR and TEAM_B_COLOR:
    _rows = [("TEAM A (" + TEAM_A_COLOR + ")", 0), ("TEAM B (" + TEAM_B_COLOR + ")", 1), ("ignored (referees, unclear)", -1)]
    fig, axs = plt.subplots(3, 1, figsize=(14, 7.5), squeeze=False)
    for r_, (name_, t_) in enumerate(_rows):
        ids_t = sorted([i for i, tt in cluster_of.items() if tt == t_ and i in thumbs and thumbs[i]], key=lambda i: -int(cnt.get(i, 0)))
        row = [cv2.cvtColor(thumbs[i][0], cv2.COLOR_BGR2RGB) for i in ids_t[:14]]
        axs[r_, 0].imshow(np.hstack(row) if row else np.zeros((96, 48, 3), np.uint8))
        axs[r_, 0].axis("off")
        axs[r_, 0].set_title(f"{name_}  {len(ids_t)} tracks | IDs " + ", ".join(map(str, ids_t[:14])), loc="left")
    plt.tight_layout()
    plt.show()
    print("Anyone in the wrong row: put their ID in CLUSTER_OVERRIDE, e.g. {1076: 0} = team A, {1076: 1} = team B, {1076: -1} = ignore.")
fig, axs = plt.subplots(k, 1, figsize=(12, 2.5 * k), squeeze=False) if not (TEAM_A_COLOR and TEAM_B_COLOR) else (None, None)
for g in (range(k) if axs is not None else []):
    ids_g = sorted([i for i, gg in group_of.items() if gg == g and i in thumbs and thumbs[i]], key=lambda i: -int(cnt.get(i, 0)))
    row = [cv2.cvtColor(thumbs[i][0], cv2.COLOR_BGR2RGB) for i in ids_g[:10]]
    axs[g, 0].imshow(np.hstack(row) if row else np.zeros((96, 48, 3), np.uint8))
    axs[g, 0].axis("off")
    role = "TEAM A" if g in A_ else ("TEAM B" if g in B_ else "ignored")
    axs[g, 0].set_title(f"Group {g}  [{role}]  {sum(1 for v in group_of.values() if v == g)} tracks | IDs " + ", ".join(map(str, ids_g[:10])), loc="left")
if axs is not None:
    plt.tight_layout()
    plt.show()
print(tracks[tracks.on_court & (tracks.cluster >= 0)].groupby("cluster").agg(detections=("id", "size"), tracks=("id", "nunique")))
print("A typical game has 5 players per team on the court at a time. Many more tracks than that is normal (IDs break and rejoin).")'''
