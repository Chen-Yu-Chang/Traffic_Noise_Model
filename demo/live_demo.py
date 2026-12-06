"""Bus or car? - live demo page.

    python3 demo/live_demo.py            laptop, no hardware: the page plays the quiz clips and shows
                                         what the model hears in each one (computed from the files)
    python3 demo/live_demo.py --mic      Jetson: listen to the ESP32 microphone live; the page can still
                                         play the quiz clips (through the laptop's speaker -> into the mic)

Then open http://localhost:8050 (from the laptop: see demo/laptop_demo.sh, which tunnels the port over SSH).
Needs only numpy (+ pyserial and the project's noise_monitor package for --mic).
"""
import argparse
import json
import sys
import threading
import time
import wave
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import features as Fz  # noqa: E402


def read_wav(path):
    with wave.open(str(path)) as w:
        sr, sw, ch, n = w.getframerate(), w.getsampwidth(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float64) / 32768
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        x = ((b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)) << 8 >> 8) / 2 ** 23
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float64) / 2 ** 31
    else:
        raise ValueError(f"{path}: unsupported sample width {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    if sr != Fz.SR:
        raise ValueError(f"{path}: sample rate {sr}, expected {Fz.SR}")
    return x


# ---------------------------------------------------------------- clips (offline analysis of each file)
class Clips:
    def __init__(self, folder, model, gate_db):
        self.dir = Path(folder)
        self.items, self.timelines = [], {}
        ans = {}
        f = self.dir / "answers.json"
        if f.exists():
            ans = {c["file"]: c for c in json.loads(f.read_text())["clips"]}
        for p in sorted(self.dir.glob("*.wav")):
            x = read_wav(p)
            states, _ = Fz.run_on_clip(model, x, gate_db=gate_db)
            self.timelines[p.name] = states
            a = ans.get(p.name, {})
            pass_s = len(x) / Fz.SR / 2                        # clips are centred on the pass
            sc = model.score(Fz.centre_features(x, pass_s))
            self.items.append(dict(file=p.name, seconds=round(len(x) / Fz.SR, 2), label=a.get("label"), pass_s=pass_s,
                                   model="BUS" if sc >= model.thr else "CAR", model_prob=round(model.prob(sc), 3)))
        print(f"{len(self.items)} clips in {self.dir}")


# ---------------------------------------------------------------- live microphone
class MicListener(threading.Thread):
    def __init__(self, model, port, baud, gate_db):
        super().__init__(daemon=True)
        self.model, self.port, self.baud, self.gate_db = model, port, baud, gate_db
        self.lock = threading.Lock()
        self.history = deque(maxlen=240)          # 2 minutes of 0.5 s steps
        self.verdicts = deque(maxlen=20)
        self.current = None
        self.status = "starting"
        self.stats = {}
        self.ring = np.zeros(0)                   # last 20 s of audio
        self.ring_t = 0.0                         # arrival time of the newest sample
        self.clip = None                          # quiz clip playing: name, pass time, verdict
        self.latency_s = 0.25

    def mark(self, name, pass_s):
        """The page started playing a clip now; its pass is pass_s seconds into it."""
        with self.lock:
            self.clip = dict(name=name, start=time.time(), pass_s=pass_s, verdict=None)

    def _check_clip(self):
        c = self.clip
        if c is None or c["verdict"] is not None:
            return
        centre = c["start"] + self.latency_s + c["pass_s"]          # when the pass reaches the microphone
        if self.ring_t < centre + 1.6:
            return
        end = len(self.ring) - int(round((self.ring_t - (centre + 1.5)) * Fz.SR))
        if end - 3 * Fz.SR < 0:
            return
        sc = self.model.score(Fz.features_from_mel(Fz.mel_frames(self.ring[end - 3 * Fz.SR:end])))
        c["verdict"] = dict(t=time.time(), label="BUS" if sc >= self.model.thr else "CAR",
                            prob=self.model.prob(sc), score=sc, clip=c["name"])
        self.verdicts.append(c["verdict"])

    def run(self):
        from noise_monitor.aud1 import AUD1Error, FULL_SCALE, FrameParser, open_stream
        from noise_monitor.audio import find_serial_port
        while True:
            port = self.port if self.port != "auto" else find_serial_port()
            try:
                if not port:
                    raise AUD1Error("no USB serial device found - is the ESP32 plugged in?")
                s = open_stream(port, self.baud)
            except Exception as e:                                   # noqa: BLE001
                self.status = f"mic not available: {e}"
                print(self.status, flush=True)
                time.sleep(3)
                continue
            self.status = f"listening on {port}"
            print(self.status, flush=True)
            parser, det = FrameParser(), Fz.Detector(self.model, gate_db=self.gate_db)
            w, hop = int(Fz.WIN_S * Fz.SR), Fz.SR // 2
            buf = np.zeros(0)
            since = 0
            try:
                while True:
                    data = s.read(4096)
                    for fr in parser.feed(data):
                        parts = []
                        if fr.reboot:
                            buf, det = np.zeros(0), Fz.Detector(self.model, gate_db=self.gate_db)
                        elif 0 < fr.gap < 2 * Fz.SR:
                            parts.append(np.zeros(fr.gap))               # lost samples -> silence, keeps time right
                        parts.append(fr.samples / FULL_SCALE)
                        new = np.concatenate(parts)
                        buf = np.concatenate([buf, new])[-w:]
                        self.ring = np.concatenate([self.ring, new])[-20 * Fz.SR:]
                        self.ring_t = time.time()
                        since += len(new)
                        while since >= hop and len(buf) >= w:
                            since -= hop
                            st = det.step(time.time(), buf)
                            with self.lock:
                                self.current = st
                                self.history.append(dict(t=st["t"], prob=st["prob"], level=st["level_dbfs"],
                                                         present=st["present"]))
                                if st["final"]:
                                    self.verdicts.append(st["final"])
                    with self.lock:
                        self._check_clip()
                    self.stats = dict(frames=parser.frames, lost=parser.lost, crc=parser.crc_errors)
            except Exception as e:                                   # noqa: BLE001
                self.status = f"mic stream lost ({e}); reconnecting"
                print(self.status, flush=True)
                try:
                    s.close()
                except Exception:                                    # noqa: BLE001
                    pass
                time.sleep(1)

    def snapshot(self, since):
        with self.lock:
            return dict(mode="mic", status=self.status, stats=self.stats, current=self.current, clip=self.clip,
                        history=[h for h in self.history if h["t"] > since],
                        verdicts=list(self.verdicts))


# ---------------------------------------------------------------- web server
def make_handler(model, clips, mic):
    page = PAGE.replace("__MODEL_INFO__", json.dumps({k: v for k, v in model.info.items() if not isinstance(v, list)}))

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype="application/json", code=200):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path, _, q = self.path.partition("?")
            if path == "/":
                return self.send(page, "text/html; charset=utf-8")
            if path == "/clips":
                return self.send(dict(mode="mic" if mic else "offline", clips=clips.items if clips else []))
            if path.startswith("/clip/") and clips:
                f = clips.dir / Path(path[6:]).name
                if f.exists():
                    return self.send(f.read_bytes(), "audio/wav")
            if path.startswith("/timeline/") and clips:
                tl = clips.timelines.get(Path(path[10:]).name)
                if tl is not None:
                    return self.send(tl)
            if path == "/mark" and mic:
                from urllib.parse import parse_qs
                qs = parse_qs(q)
                mic.mark(qs.get("clip", [""])[0], float(qs.get("pass", ["5"])[0]))
                return self.send({"ok": True})
            if path == "/state":
                since = float(q.split("=", 1)[1]) if q.startswith("since=") else 0.0
                if mic:
                    return self.send(mic.snapshot(since))
                return self.send(dict(mode="offline"))
            self.send({"error": "not found"}, code=404)

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mic", action="store_true", help="listen to the ESP32 microphone (run on the Jetson)")
    ap.add_argument("--port", default="auto", help="serial port of the ESP32 (default: auto)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--model", default=str(HERE / "bus_model.json"))
    ap.add_argument("--clips", default=str(HERE / "clips"))
    ap.add_argument("--gate-db", type=float, default=6.0,
                    help="a vehicle is 'passing' when the loudest moment is this many dB above the median of the last 3 s")
    ap.add_argument("--latency", type=float, default=0.25,
                    help="seconds from pressing Play until the sound reaches the microphone (speaker + USB delay)")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to open the page from other computers")
    ap.add_argument("--http-port", type=int, default=8050)
    a = ap.parse_args()

    model = Fz.BusModel(a.model)
    print(f"model: {model.info.get('name')} (test AUC {model.info.get('test_auc')})")
    clips = Clips(a.clips, model, a.gate_db) if Path(a.clips).is_dir() else None
    mic = None
    if a.mic:
        mic = MicListener(model, a.port, a.baud, a.gate_db)
        mic.latency_s = a.latency
        mic.start()
    srv = ThreadingHTTPServer((a.host, a.http_port), make_handler(model, clips, mic))
    print(f"Demo page: http://localhost:{a.http_port}   (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bus or Car?</title>
<style>
:root{--ink:#1E2132;--muted:#6B7088;--line:#DFE2EE;--bg:#F4F5FA;--card:#fff;--bus:#C8741A;--car:#1C7C8C;--navy:#2B2858}
*{box-sizing:border-box}body{margin:0;font-family:Calibri,"Segoe UI",Helvetica,Arial,sans-serif;background:var(--bg);color:var(--ink)}
header{background:var(--navy);color:#fff;padding:18px 28px;display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px}
header h1{margin:0;font-size:30px}header .sub{color:#C9CCEA;font-size:16px}
main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:20px;padding:20px 28px}
@media (max-width:900px){main{grid-template-columns:1fr;padding:16px}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px}
#verdict{display:flex;align-items:center;gap:28px;min-height:190px}
#big{font-size:110px;font-weight:700;line-height:1;min-width:300px;color:var(--muted)}
#big.bus{color:var(--bus)}#big.car{color:var(--car)}#big.wait{font-size:46px}
#meter{flex:1}#meter .lab{font-size:15px;color:var(--muted);margin-bottom:6px}
.bar{height:34px;background:#ECEEF5;border-radius:6px;position:relative;overflow:hidden}
.bar i{position:absolute;left:0;top:0;bottom:0;background:var(--bus);transition:width .25s}
.bar b{position:absolute;left:50%;top:-4px;bottom:-4px;border-left:2px dashed var(--ink)}
.scale{display:flex;justify-content:space-between;font-size:13px;color:var(--muted);margin-top:4px}
#pct{font-size:26px;font-weight:700;margin-top:8px}
#chart{width:100%;height:280px;display:block}
h2{margin:0 0 10px;font-size:19px}
.clip{display:flex;align-items:center;gap:8px;padding:8px 0;border-top:1px solid var(--line)}
.clip:first-of-type{border-top:0}
button{font:inherit;border:1px solid var(--line);background:#fff;border-radius:6px;padding:6px 10px;cursor:pointer}
button.play{background:var(--navy);color:#fff;border-color:var(--navy);min-width:84px}
button:disabled{opacity:.45;cursor:default}
.ans{font-size:14px;flex:1;text-align:right}.ans .ok{color:#1b7f3b;font-weight:700}.ans .no{color:#b3261e;font-weight:700}
#tally{font-size:15px;color:var(--muted);margin-top:10px}
.foot{font-size:13px;color:var(--muted);margin-top:10px;line-height:1.4}
#status{font-size:14px}
</style></head><body>
<header><div><h1>Bus or car? Listening with a roadside microphone</h1>
<div class="sub">Trained on camera labels, runs on sound alone</div></div><div class="sub" id="status"></div></header>
<main>
<section>
 <div class="card" id="verdict"><div id="big" class="wait">Listening…</div>
  <div id="meter"><div class="lab">Bus score (dashed line = decision threshold)</div>
   <div class="bar"><i id="fill" style="width:0"></i><b></b></div>
   <div class="scale"><span>car</span><span>bus</span></div><div id="pct">&nbsp;</div></div></div>
 <div class="card" style="margin-top:20px"><h2>Bus score over time</h2><canvas id="chart"></canvas>
  <div class="foot">Orange line: what the model hears every 0.5 s (above the dashed line = sounds like a bus).
  Grey: sound level.
  The verdict uses the 3 s centred on the pass, like the training clips.</div></div>
</section>
<aside class="card"><h2>Quiz clips</h2><div class="foot" id="howto" style="margin:0 0 8px"></div>
 <div id="clips"></div><div id="tally"></div>
 <div class="foot" id="minfo"></div></aside>
</main>
<script>
const MODEL = __MODEL_INFO__;
let MODE = "offline", hist = [], lastT = 0, playing = null, revealed = {};
const audio = new Audio();
const $ = id => document.getElementById(id);
$("minfo").textContent = `Model: ${MODEL.name}. Test set (never used in training): AUC ${MODEL.test_auc}, buses found ${MODEL.test_buses_found}, cars called bus ${MODEL.test_cars_flagged}.`;

function show(label, prob, sure){
  const b = $("big");
  if(!label){ b.textContent = "Listening…"; b.className = "wait"; }
  else { b.textContent = label === "BUS" ? "BUS" : "Car"; b.className = label === "BUS" ? "bus" : "car"; b.style.opacity = sure ? 1 : .55; }
  if(label && prob != null){ $("fill").style.width = (prob*100).toFixed(0) + "%"; $("pct").textContent = `${(prob*100).toFixed(0)}% bus` + (sure ? "" : "  (still listening)"); }
  else { $("fill").style.width = "0"; $("pct").innerHTML = "&nbsp;"; }
}

function draw(){
  const c = $("chart"), dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
  c.width = W*dpr; c.height = H*dpr; const g = c.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0,0,W,H);
  const L = 46, R = 10, T = 10, B = 26, now = performance.now()/1000, span = 30;
  const x = t => L + (W-L-R) * (1 - (now - t)/span), y = p => T + (H-T-B) * (1-p);
  g.font = "12px Calibri, Arial"; g.fillStyle = "#6B7088"; g.strokeStyle = "#E6E8F0";
  for(const p of [0, .25, .5, .75, 1]){ g.beginPath(); g.moveTo(L, y(p)); g.lineTo(W-R, y(p)); g.stroke(); g.fillText((p*100)+"%", 6, y(p)+4); }
  for(let s = 0; s <= span; s += 5){ g.fillText(s === 0 ? "now" : `-${s}s`, x(now-s)-12, H-8); }
  const pts = hist.filter(h => now - h.w < span);
  g.fillStyle = "#ECEDF5";
  const bw = (W-L-R) * 0.5 / span + 1;
  const line = (val) => { g.beginPath(); let prev = null;
    for(const h of pts){ const X = x(h.w), Y = y(val(h)); (prev === null || h.w - prev > 1.5) ? g.moveTo(X, Y) : g.lineTo(X, Y); prev = h.w; } g.stroke(); };
  g.strokeStyle = "#B9BDCC"; g.lineWidth = 1.5; line(h => Math.min(1, Math.max(0, (h.level + 90)/80)));
  g.setLineDash([6,5]); g.strokeStyle = "#1E2132"; g.lineWidth = 1.5; g.beginPath(); g.moveTo(L, y(.5)); g.lineTo(W-R, y(.5)); g.stroke(); g.setLineDash([]);
  g.strokeStyle = "#C8741A"; g.lineWidth = 3; line(h => h.prob);
  requestAnimationFrame(draw);
}

async function loadClips(){
  const r = await (await fetch("/clips")).json(); MODE = r.mode;
  $("howto").textContent = MODE === "mic"
    ? "Press Play: the clip comes out of this computer's speaker, and the Jetson's microphone hears it."
    : "Offline mode: the clip plays here and the page shows what the model hears in the file.";
  $("status").textContent = MODE === "mic" ? "Live microphone" : "Offline (clips only)";
  const box = $("clips"); box.innerHTML = "";
  if(!r.clips.length){ box.innerHTML = '<div class="foot">No clips found in demo/clips (run prepare_demo.py).</div>'; }
  r.clips.forEach((c, i) => {
    const d = document.createElement("div"); d.className = "clip";
    d.innerHTML = `<button class="play">▶ Clip ${i+1}</button><button class="rev">Reveal</button><span class="ans"></span>`;
    d.querySelector(".play").onclick = () => play(c, d);
    d.querySelector(".rev").onclick = () => reveal(c, d);
    box.appendChild(d);
  });
}

let clipOn = null;      // the quiz clip being played: {clip, verdict, endedAt}
async function play(c, d){
  audio.pause(); audio.src = "/clip/" + c.file; playing = null;
  if(MODE === "offline"){ playing = {clip: c, tl: await (await fetch("/timeline/" + c.file)).json(), i: 0}; }
  else { c.heard = null; }
  clipOn = {clip: c, verdict: null, endedAt: null};
  show(null);
  audio.onplaying = () => { if(MODE === "mic") fetch(`/mark?clip=${encodeURIComponent(c.file)}&pass=${c.pass_s}`); audio.onplaying = null; };
  audio.currentTime = 0; audio.play();
  document.querySelectorAll("button.play").forEach(b => b.disabled = true);
  audio.onended = () => { clipOn && (clipOn.endedAt = performance.now()/1000);
    document.querySelectorAll("button.play").forEach(b => b.disabled = false); playing = null; };
}

function reveal(c, d){
  revealed[c.file] = c;
  const said = MODE === "offline" ? c.model : (c.heard || null);
  const cam = c.label ? c.label.toUpperCase() : "?";
  let txt = `camera: <b>${cam}</b>`;
  if(said){ const ok = said.toLowerCase() === (c.label || "").toLowerCase(); txt += ` · mic: <span class="${ok ? "ok" : "no"}">${said === "BUS" ? "BUS" : "Car"} ${ok ? "✓" : "✗"}</span>`; }
  d.querySelector(".ans").innerHTML = txt; tally();
}
function tally(){
  const rs = Object.values(revealed).filter(c => c.label && (MODE === "offline" ? c.model : c.heard));
  if(rs.length){ const ok = rs.filter(c => (MODE === "offline" ? c.model : c.heard).toLowerCase() === c.label.toLowerCase()).length;
    $("tally").textContent = `Microphone right on ${ok} of ${rs.length} revealed clips`; }
}

function tickOffline(){
  if(!playing) return;
  const t = audio.currentTime, c = playing.clip;
  while(playing.i < playing.tl.length && playing.tl[playing.i].t <= t){
    const st = playing.tl[playing.i++]; hist.push({w: performance.now()/1000, prob: st.prob, level: st.level_dbfs, present: st.present});
  }
  // the verdict: the 3 s centred on the pass, available 1.5 s after the pass
  if(t >= c.pass_s + 1.5) show(c.model, c.model_prob, true); else show(null);
}

let serverOffset = null;
async function pollMic(){
  try{
    const r = await (await fetch("/state?since=" + lastT)).json();
    $("status").textContent = r.status + (r.stats && r.stats.frames ? ` · lost ${r.stats.lost} · crc ${r.stats.crc}` : "");
    if(serverOffset === null && r.history.length) serverOffset = performance.now()/1000 - Math.max(...r.history.map(h => h.t));
    for(const h of r.history){
      hist.push({w: h.t + serverOffset, prob: h.prob, level: h.level, present: h.present}); lastT = Math.max(lastT, h.t); }
    if(clipOn){
      const v = r.clip && r.clip.name === clipOn.clip.file ? r.clip.verdict : null;
      if(v){ clipOn.clip.heard = v.label; show(v.label, v.prob, true); } else if(!clipOn.clip.heard) show(null);
      if(clipOn.endedAt && performance.now()/1000 - clipOn.endedAt > 6) clipOn = null;
    } else if(r.current) show(r.current.show.label, r.current.show.prob, r.current.show.sure);
  }catch(e){ $("status").textContent = "lost connection to the Jetson"; }
}
loadClips().then(() => { requestAnimationFrame(draw);
  if(MODE === "mic"){ setInterval(pollMic, 250); } else { setInterval(tickOffline, 50); } });
setInterval(() => { const n = performance.now()/1000; hist = hist.filter(h => n - h.w < 40); }, 2000);
</script></body></html>
"""

if __name__ == "__main__":
    main()
