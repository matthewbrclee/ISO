import json, sys

MD_INTRO = r'''# 🏀 ISO Ball Coach

This teaches the computer to find the basketball in **your** Hudl film. You do the part only a person can do (show it where the ball is), and it learns from that.

**How it works (no coding):** each step below has a ▶ play button on its left. Press them in order. Where there's a box to fill in, it's on the right side of the step.

| Step | What you do | Time |
|---|---|---|
| 1. Start | Press play, allow Google Drive | 1 min |
| 2. Mark shots | Watch the game, press **S** each time a shot goes up | 10–15 min |
| 3. Label the ball | Click the ball in each picture | 45–60 min |
| 4. Train | Press play and wait | 20 min – 3 hours |

**Before you start:** put your Hudl game files in your Google Drive, in a folder called **ISO**, inside a folder called **videos** (`My Drive > ISO > videos`). Step 1 makes these folders for you if they don't exist yet.

Everything is saved in your Google Drive, so you can stop anytime and come back. **Every new game you label makes the model better.** After training, the analyzer uses your model automatically.

*Faster training:* in the menu, **Runtime > Change runtime type > T4 GPU** (when Colab has one free). Without it, training still works, just slower.'''

CODE_START = r'''#@title ▶ Step 1: Start
#@markdown Press play. Allow access to your Google Drive when it asks.
import os, sys, json, glob, random, shutil, re, time, threading, subprocess
print("Getting ready (about a minute the first time)...")
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "ultralytics", "huggingface_hub"], check=False)
import numpy as np, cv2, torch
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ISO = "/content/drive/MyDrive/ISO"
    WORK = "/content/iso_work"
else:
    ISO = os.environ.get("ISO_ROOT", os.path.abspath("ISO"))
    WORK = os.environ.get("ISO_WORK", os.path.abspath("iso_work"))
VIDEOS, DATA, MARKS = f"{ISO}/videos", f"{ISO}/ball_dataset", f"{ISO}/shot_marks"
IMG_DIR = f"{DATA}/all_images"
for d in (VIDEOS, DATA, MARKS, IMG_DIR, WORK):
    os.makedirs(d, exist_ok=True)
GPU = torch.cuda.is_available()

def list_videos():
    return sorted(f for f in os.listdir(VIDEOS) if f.lower().endswith((".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm")))
def game_name(fn):
    return re.sub(r"[^a-z0-9]+", "_", os.path.splitext(fn)[0].lower()).strip("_")[:40] or "game"
def load_json(p, default):
    try:
        return json.load(open(p))
    except Exception:
        return default
def fmt(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"

# a small local web server so the browser can play the video and show frames
import http.server, socketserver
SERVE = {"video": None}
class _H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        try:
            if self.path.startswith("/video"):
                path, ctype = SERVE["video"], "video/mp4"
            elif self.path.startswith("/img/"):
                path, ctype = os.path.join(IMG_DIR, os.path.basename(self.path.split("?")[0])), "image/jpeg"
            else:
                self.send_error(404); return
            if not path or not os.path.exists(path):
                self.send_error(404); return
            size = os.path.getsize(path)
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            if rng:
                m = re.match(r"bytes=(\d*)-(\d*)", rng)
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                else:
                    start = size - int(m.group(2))
                end = min(end, start + 8 * 1024 * 1024 - 1, size - 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
PORT = 8765
if "_SERVER" not in globals():
    try:
        _SERVER = socketserver.ThreadingTCPServer(("127.0.0.1", PORT), _H)
        _SERVER.daemon_threads = True
        threading.Thread(target=_SERVER.serve_forever, daemon=True).start()
    except OSError:
        _SERVER = None   # already running from an earlier run

def status():
    vids = list_videos()
    print("\nYour games (Google Drive > ISO > videos):")
    if not vids:
        print("  None yet. Upload your Hudl game files to Google Drive > ISO > videos, then press play on Step 1 again.")
    for i, v in enumerate(vids, 1):
        g = game_name(v)
        nm = len(load_json(f"{MARKS}/{g}.json", []))
        lab = load_json(f"{DATA}/{g}_labels.json", {})
        print(f"  Game {i}: {v}   |   shots marked: {nm}   |   pictures labeled: {len(lab)}")
    print("\nYour ball model:", "trained ✓" if os.path.exists(f"{ISO}/iso_ball.pt") else "not trained yet")
    print("Training speed:", "GPU ✓ (fast)" if GPU else "no GPU (slow but works). For faster training: Runtime > Change runtime type > T4 GPU, then press play on Step 1 again.")
status()
print("\nReady. Go to Step 2.")'''

CODE_MARK = r'''#@title ▶ Step 2: Mark the shots
#@markdown Which game? Use the number from Step 1's list.
GAME_NUMBER = 1 #@param {type:"integer"}
#@markdown A player appears below. Play the game and press **S** (or the **Mark shot** button) the moment each shot leaves the shooter's hands. Aim for about **20 shots**: jump shots, 3s, layups in traffic, misses, both baskets, and only 2–4 free throws.
#@markdown
#@markdown *If the video won't play:* type the times here instead, as minutes:seconds separated by commas (like `0:25, 1:11, 12:34`), and press play again.
TYPE_TIMES_INSTEAD = "" #@param {type:"string"}
from IPython.display import HTML, display
vids = list_videos()
if not vids:
    raise SystemExit("No games found. Upload a game to Google Drive > ISO > videos, then press play on Step 1 again.")
if not 1 <= GAME_NUMBER <= len(vids):
    raise SystemExit(f"There's no Game {GAME_NUMBER}. Pick a number from 1 to {len(vids)} (see Step 1's list).")
VIDEO_FILE = vids[GAME_NUMBER - 1]
GAME = game_name(VIDEO_FILE)
LOCAL = os.path.join(WORK, GAME + os.path.splitext(VIDEO_FILE)[1].lower())
if not os.path.exists(LOCAL) or os.path.getsize(LOCAL) != os.path.getsize(os.path.join(VIDEOS, VIDEO_FILE)):
    print(f"Copying {VIDEO_FILE} from Drive (about a minute)...")
    shutil.copy(os.path.join(VIDEOS, VIDEO_FILE), LOCAL)
SERVE["video"] = LOCAL
MARKS_FILE = f"{MARKS}/{GAME}.json"
shots = load_json(MARKS_FILE, [])

def parse_times(s):
    out = []
    for tok in re.split(r"[,\s;]+", s.strip()):
        if not tok:
            continue
        try:
            parts = [float(p) for p in tok.split(":")]
        except ValueError:
            print(f"Couldn't read '{tok}', skipped. Use minutes:seconds like 1:11.")
            continue
        sec = 0.0
        for p in parts:
            sec = sec * 60 + p
        out.append(round(sec, 1))
    return out
if TYPE_TIMES_INSTEAD.strip():
    new = parse_times(TYPE_TIMES_INSTEAD)
    shots = sorted(set(shots) | set(new))
    json.dump(shots, open(MARKS_FILE, "w"))
    print(f"Added {len(new)} typed times. You can clear the box now.")

def _save_marks(js):
    global shots
    shots = sorted(set(round(float(t), 1) for t in json.loads(js)))
    json.dump(shots, open(MARKS_FILE, "w"))
    return {"n": len(shots)}
if IN_COLAB:
    from google.colab import output as _co
    _co.register_callback("iso_save_marks", _save_marks)

display(HTML("""
<div style="font-family:system-ui,sans-serif;background:#fff;color:#111;padding:10px;border-radius:10px;max-width:980px">
 <video id="mv" controls preload="metadata" style="width:100%;max-height:560px;background:#000;border-radius:6px"></video>
 <div style="display:flex;gap:8px;align-items:center;margin:8px 0;flex-wrap:wrap">
  <button id="mk" style="font-size:16px;padding:8px 16px;background:#16a34a;color:#fff;border:0;border-radius:6px;cursor:pointer">Mark shot (S)</button>
  <button id="b5">&laquo; 5 s</button><button id="f5">5 s &raquo;</button>
  <button id="un">Undo last</button>
  <span id="ms" style="font-weight:600"></span>
 </div>
 <div id="ml" style="display:flex;flex-wrap:wrap;gap:6px"></div>
 <div id="me" style="color:#b91c1c;font-weight:600"></div>
</div>
<script>
(async () => {
  const v = document.getElementById('mv'); let T = __SHOTS__; let last = null;
  const COLAB = __COLAB__;
  const f = t => Math.floor(t/60) + ':' + (t%60).toFixed(1).padStart(4,'0');
  function save(){ if (COLAB) google.colab.kernel.invokeFunction('iso_save_marks', [JSON.stringify(T)], {}).catch(()=>{
      document.getElementById('me').textContent = 'NOT SAVED: Colab disconnected. Press play on Step 1 and Step 2 again (marks saved before this are kept).'; }); }
  function draw(){
    document.getElementById('ms').textContent = T.length + ' shots marked' + (T.length < 15 ? ' (aim for about 20)' : ' ✓');
    const L = document.getElementById('ml'); L.innerHTML = '';
    T.slice().sort((a,b)=>a-b).forEach(t => {
      const c = document.createElement('span');
      c.style.cssText = 'background:' + (t===last?'#bbf7d0':'#e5e7eb') + ';padding:3px 8px;border-radius:12px;cursor:pointer;font-size:13px';
      c.innerHTML = f(t) + ' <b style="color:#b91c1c">&times;</b>';
      c.title = 'Click the time to jump there, the × to delete';
      c.onclick = e => { if (e.target.tagName === 'B') { T = T.filter(x => x !== t); save(); draw(); } else { v.currentTime = Math.max(0, t - 2); v.play(); } };
      L.appendChild(c);
    });
  }
  function mark(){ const t = Math.round(v.currentTime*10)/10; if (!T.some(x => Math.abs(x-t) < 0.5)) { T.push(t); last = t; save(); } draw(); }
  document.getElementById('mk').onclick = mark;
  document.getElementById('un').onclick = () => { if (last !== null) { T = T.filter(x => x !== last); last = null; save(); draw(); } };
  document.getElementById('b5').onclick = () => v.currentTime = Math.max(0, v.currentTime - 5);
  document.getElementById('f5').onclick = () => v.currentTime += 5;
  document.addEventListener('keydown', e => { if ((e.key === 's' || e.key === 'S') && !/INPUT|TEXTAREA/.test(document.activeElement.tagName)) { mark(); e.preventDefault(); } });
  v.onerror = () => { document.getElementById('me').textContent = "This video can't play here. Type the shot times in the box at the top of Step 2 instead, and press play again."; };
  draw();
  try { const base = COLAB ? await google.colab.kernel.proxyPort(__PORT__) : 'http://127.0.0.1:__PORT__/'; v.src = base.replace(/\\/?$/, '/') + 'video?g=__GAME__'; }
  catch (e) { v.onerror(); }
})();
</script>""".replace("__SHOTS__", json.dumps(shots)).replace("__COLAB__", "true" if IN_COLAB else "false")
           .replace("__PORT__", str(PORT)).replace("__GAME__", GAME)))
print(f"Game {GAME_NUMBER}: {VIDEO_FILE}. Marks save as you go. When you have about 20, go to Step 3.")'''

CODE_LABEL = r'''#@title ▶ Step 3: Label the ball
#@markdown Click the **center of the ball** in each picture. It moves to the next picture by itself.
#@markdown - **N** = no ball in this picture (or it's completely hidden)
#@markdown - **A** = accept the yellow guess (when it's right)
#@markdown - **[ ]** = make the circle smaller / bigger so it just covers the ball
#@markdown - **← →** = previous / next picture
#@markdown
#@markdown Labels save as you go. You can stop and come back anytime: press play on Steps 1, 2 and 3 again and it continues where you left off.
GUESSES = True #@param {type:"boolean"}
#@markdown **AUTO_ACCEPT**: guesses the model is very sure of are labeled for you, so you only see the hard pictures. Turn it off if you see wrong auto labels.
AUTO_ACCEPT = True #@param {type:"boolean"}
AUTO_MIN = 0.6 #@param {type:"slider", min:0.4, max:0.9, step:0.05}
from IPython.display import HTML, display
if "GAME" not in globals():
    raise SystemExit("Press play on Step 2 first (it picks the game).")
shots = load_json(MARKS_FILE, [])
if not shots:
    raise SystemExit("No shots marked for this game yet. Mark them in Step 2 first.")
cap = cv2.VideoCapture(LOCAL)
FPS = cap.get(cv2.CAP_PROP_FPS) or 30.0
NF = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
want = set()
for t in shots:
    for f in range(int((t - 1.0) * FPS), int((t + 2.0) * FPS) + 1, 3):
        if 0 <= f < NF:
            want.add(f)
rng = random.Random(GAME)
want |= set(rng.sample(range(NF), min(150, NF)))
want = sorted(want)
LABELS_FILE = f"{DATA}/{GAME}_labels.json"
labels = load_json(LABELS_FILE, {})
SUG_FILE = f"{DATA}/{GAME}_guesses.json"
sug = load_json(SUG_FILE, {})

guess_model = None
if GUESSES:
    try:
        from ultralytics import YOLO
        if os.path.exists(f"{ISO}/iso_ball.pt"):
            guess_model = YOLO(f"{ISO}/iso_ball.pt")
        else:
            from huggingface_hub import list_repo_files, hf_hub_download
            _rep = "GabrieleGiudici/E-BARD-detection-models"
            guess_model = YOLO(hf_hub_download(_rep, [f for f in list_repo_files(_rep) if f.endswith(".pt")][0]))
        guess_ids = [i for i, n in guess_model.names.items() if "ball" in str(n).lower()] or None
    except Exception as e:
        print("Guesses are off (", e, "). Labeling still works.")
        guess_model = None

items, todo = [], [f for f in want if not os.path.exists(os.path.join(IMG_DIR, f"{GAME}_{f:06d}.jpg"))]
if todo:
    print(f"Pulling {len(todo)} pictures from the game{' and making guesses' if guess_model else ''} (a few minutes)...")
for k, f in enumerate(want):
    name = f"{GAME}_{f:06d}.jpg"
    path = os.path.join(IMG_DIR, name)
    fr = None
    if not os.path.exists(path):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        if not ok:
            continue
        cv2.imwrite(path, fr, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if guess_model is not None and name not in sug and name not in labels:
        fr = fr if fr is not None else cv2.imread(path)
        r = guess_model.predict(fr, classes=guess_ids, conf=0.3, imgsz=1280, device=0 if GPU else "cpu", verbose=False)[0]
        s = None
        if r.boxes is not None and len(r.boxes):
            bb, bc = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
            j = int(np.argmax(bc)); x1, y1, x2, y2 = bb[j]
            if max(x2 - x1, y2 - y1) < 60 and (y1 + y2) / 2 < 0.82 * fr.shape[0]:
                s = [float((x1 + x2) / 2), float((y1 + y2) / 2), float(max(x2 - x1, y2 - y1) / 2), float(bc[j])]
        sug[name] = s
        if k % 50 == 0:
            json.dump(sug, open(SUG_FILE, "w"))
    items.append(dict(name=name, t=round(f / FPS, 1), sug=(sug.get(name) or [None])[:3] if sug.get(name) else None, lab=labels.get(name)))
cap.release()
json.dump(sug, open(SUG_FILE, "w"))
n_auto = 0
if AUTO_ACCEPT:
    for it in items:
        s_ = sug.get(it["name"])
        if it["lab"] is None and s_ and len(s_) >= 4 and s_[3] >= AUTO_MIN:
            labels[it["name"]] = {"ball": s_[:3], "auto": True}
            it["lab"] = labels[it["name"]]
            n_auto += 1
    json.dump(labels, open(LABELS_FILE, "w"))
_left = sum(1 for it in items if it["lab"] is None)
print(f"{len(items)} pictures: {n_auto} labeled for you (model very sure), {_left} left for you to check.")

def _save_labels(js):
    labels.update(json.loads(js))
    json.dump(labels, open(LABELS_FILE, "w"))
    return {"n": len(labels)}
if IN_COLAB:
    from google.colab import output as _co
    _co.register_callback("iso_save_ball", _save_labels)

display(HTML("""
<div style="font-family:system-ui,sans-serif;color:#111;background:#fff;padding:10px;border-radius:10px">
 <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:6px">
  <b id="bl_pos"></b><span id="bl_t"></span>
  <button id="bl_prev">&larr; Back</button><button id="bl_next">Skip &rarr;</button>
  <button id="bl_none" style="background:#fee2e2">No ball (N)</button>
  <button id="bl_acc" style="background:#fef9c3">Yellow guess is right (A)</button>
  <button id="bl_todo">Next unlabeled</button>
  <label>circle size <input id="bl_r" type="range" min="3" max="40" value="10"></label>
 </div>
 <div style="height:10px;background:#e5e7eb;border-radius:5px;margin-bottom:6px"><div id="bl_bar" style="height:10px;background:#16a34a;border-radius:5px;width:0"></div></div>
 <div id="bl_st" style="font-weight:600;margin-bottom:6px"></div>
 <div style="display:flex;gap:10px;align-items:flex-start">
  <canvas id="bl_cv" tabindex="0" style="border:1px solid #999;cursor:crosshair;width:min(1100px,75vw);outline:none"></canvas>
  <div><div style="font-size:12px;color:#555">zoom</div><canvas id="bl_mag" width="220" height="220" style="border:1px solid #999"></canvas></div>
 </div>
</div>
<script>
(async () => {
const D = __DATA__, COLAB = __COLAB__;
const S = {}; D.forEach(d => { if (d.lab) S[d.name] = d.lab; });
const cv = document.getElementById('bl_cv'), ctx = cv.getContext('2d');
const mag = document.getElementById('bl_mag'), mctx = mag.getContext('2d');
const R = document.getElementById('bl_r');
let base = '';
try { base = (COLAB ? await google.colab.kernel.proxyPort(__PORT__) : 'http://127.0.0.1:__PORT__/').replace(/\\/?$/, '/'); } catch (e) {}
let i = D.findIndex(d => !S[d.name]); if (i < 0) i = 0;
let img = new Image(), mouse = null;
const cache = {};
function get(k){ if (k < 0 || k >= D.length) return null; if (!cache[k]) { const im = new Image(); im.src = base + 'img/' + D[k].name; cache[k] = im; } return cache[k]; }
function load(){ img = get(i); const go = () => { cv.width = img.naturalWidth; cv.height = img.naturalHeight; draw(); };
  if (img.complete && img.naturalWidth) go(); else img.onload = go;
  get(i + 1); get(i + 2);
  document.getElementById('bl_pos').textContent = 'Picture ' + (i + 1) + ' of ' + D.length;
  document.getElementById('bl_t').textContent = '(' + Math.floor(D[i].t / 60) + ':' + (D[i].t % 60).toFixed(1).padStart(4, '0') + ' in the game)';
  cv.focus(); }
function draw(){
  if (!img.naturalWidth) return;
  ctx.drawImage(img, 0, 0);
  const d = D[i], lab = S[d.name];
  if (d.sug && !lab) { ctx.strokeStyle = '#facc15'; ctx.setLineDash([5,4]); ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(d.sug[0], d.sug[1], Math.max(6, d.sug[2] + 4), 0, 7); ctx.stroke(); ctx.setLineDash([]); }
  if (lab && lab.ball) { ctx.strokeStyle = '#22c55e'; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(lab.ball[0], lab.ball[1], lab.ball[2], 0, 7); ctx.stroke(); }
  if (lab && !lab.ball) { ctx.fillStyle = 'rgba(220,38,38,.9)'; ctx.font = 'bold 40px system-ui'; ctx.fillText('NO BALL', 20, 50); }
  if (mouse) { ctx.strokeStyle = 'rgba(59,130,246,.95)'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(mouse.x, mouse.y, +R.value, 0, 7); ctx.stroke();
    mctx.imageSmoothingEnabled = false; mctx.clearRect(0, 0, 220, 220);
    mctx.drawImage(cv, mouse.x - 27.5, mouse.y - 27.5, 55, 55, 0, 0, 220, 220); }
  const n = Object.keys(S).length;
  document.getElementById('bl_bar').style.width = (100 * n / D.length) + '%';
  const st = document.getElementById('bl_st');
  if (!st.dataset.err) st.textContent = n + ' of ' + D.length + ' labeled' + (n >= D.length ? ' - all done! Go to Step 4.' : '');
}
function save(){
  if (!COLAB) return;
  google.colab.kernel.invokeFunction('iso_save_ball', [JSON.stringify(S)], {}).catch(() => {
    const st = document.getElementById('bl_st'); st.dataset.err = 1; st.style.color = '#b91c1c';
    st.textContent = 'NOT SAVED: Colab disconnected. Press play on Steps 1, 2 and 3 again to continue (earlier labels are kept).'; });
}
function go(k){ i = Math.max(0, Math.min(D.length - 1, i + k)); load(); }
function setLab(v){ S[D[i].name] = v; save(); draw(); setTimeout(() => go(1), 120); }
function pos(e){ const b = cv.getBoundingClientRect(); return {x: (e.clientX - b.left) * cv.width / b.width, y: (e.clientY - b.top) * cv.height / b.height}; }
cv.addEventListener('mousemove', e => { mouse = pos(e); draw(); });
cv.addEventListener('mouseleave', () => { mouse = null; draw(); });
cv.addEventListener('click', e => { const p = pos(e); setLab({ball: [p.x, p.y, +R.value]}); });
document.getElementById('bl_prev').onclick = () => go(-1);
document.getElementById('bl_next').onclick = () => go(1);
document.getElementById('bl_none').onclick = () => setLab({ball: null});
document.getElementById('bl_acc').onclick = () => { const s = D[i].sug; if (s) { R.value = Math.round(Math.max(4, s[2])); setLab({ball: s}); } };
document.getElementById('bl_todo').onclick = () => { const j = D.findIndex((d, k) => k > i && !S[d.name]); if (j >= 0) { i = j; load(); } };
R.addEventListener('input', draw);
cv.addEventListener('keydown', e => {
  if (e.key === 'ArrowRight') { go(1); e.preventDefault(); }
  else if (e.key === 'ArrowLeft') { go(-1); e.preventDefault(); }
  else if (e.key === 'n' || e.key === 'N') setLab({ball: null});
  else if (e.key === 'a' || e.key === 'A') document.getElementById('bl_acc').onclick();
  else if (e.key === ']') { R.value = +R.value + 1; draw(); }
  else if (e.key === '[') { R.value = Math.max(3, +R.value - 1); draw(); }
});
load();
})();
</script>""".replace("__DATA__", json.dumps(items)).replace("__COLAB__", "true" if IN_COLAB else "false").replace("__PORT__", str(PORT))))
print(f"{len(items)} pictures for this game ({len([x for x in items if x['lab']])} already labeled). Click inside the picture once so the keys work.")'''

CODE_TRAIN = r'''#@title ▶ Step 4: Train your ball model
#@markdown Press play and wait. It learns from **every game you've labeled so far**.
#@markdown - With a GPU: about 20–40 minutes. Without: about 1–3 hours. Keep this tab open.
#@markdown - If Colab disconnects, press play on Step 1 and then this step again: it continues where it stopped.
#@markdown
#@markdown When it finishes, your model is saved in Google Drive (ISO > iso_ball.pt) and the analyzer uses it automatically.
from ultralytics import YOLO
all_labels = {}
for fn in glob.glob(f"{DATA}/*_labels.json"):
    all_labels.update(load_json(fn, {}))
n_ball = sum(1 for v in all_labels.values() if v.get("ball"))
if n_ball < 100:
    raise SystemExit(f"Only {n_ball} pictures with a ball are labeled. Label at least about 100 (better: 400+) in Step 3 first.")

# 1. build the training set (the last 20% of each game is kept aside as a test)
DS = f"{WORK}/ball_train"
shutil.rmtree(DS, ignore_errors=True)
by_game = {}
for name in all_labels:
    if os.path.exists(os.path.join(IMG_DIR, name)):
        g, f = name.rsplit("_", 1)
        by_game.setdefault(g, []).append((int(f.split(".")[0]), name))
counts = {"train": 0, "val": 0}
for g, lst in by_game.items():
    lst.sort()
    cut = lst[int(0.8 * len(lst))][0] if len(lst) >= 10 else 10 ** 12
    for f, name in lst:
        split = "val" if f >= cut else "train"
        if split == "val" and all_labels[name].get("auto"):
            continue                     # the test set is only pictures a person checked, so the report card stays honest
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
print(f"Learning from {counts['train']} pictures, testing on {counts['val']} it never sees. Games: {', '.join(by_game)}")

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
print("\nSaved in Google Drive > ISO > iso_ball.pt. The analyzer will use it automatically.")'''

def main(out):
    cells = [("markdown", MD_INTRO), ("code", CODE_START), ("code", CODE_MARK), ("code", CODE_LABEL), ("code", CODE_TRAIN)]
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"provenance": []}}, "cells": []}
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            c["metadata"] = {"cellView": "form"}
            c.update(outputs=[], execution_count=None)
        nb["cells"].append(c)
    json.dump(nb, open(out, "w"), indent=1)
    print("wrote", out)
if __name__ == "__main__":
    main(sys.argv[1])
