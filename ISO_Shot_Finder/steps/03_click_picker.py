# Notebook cell 9, copied as-is for reading. Cells share global variables, so this file does not run alone.

import base64, json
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
print("Click the spots, then run the next cell.")
