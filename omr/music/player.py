"""Interactive score player: the recognised score, re-engraved, follows the performance."""
from __future__ import annotations

import html
import json
import os
import shutil
from dataclasses import replace
from typing import Dict, List, Optional

from .midi import Score, expand_repeats


def _expanded(score: Score) -> Score:
    return Score(parts=[replace(p, events=expand_repeats(p.events)) for p in score.parts], tempo=score.tempo,
                 title=score.title, composer=score.composer)


def _timemap(tk) -> List[Dict]:
    tm = tk.renderToTimemap({"includeMeasures": True, "includeRests": False})
    if isinstance(tm, str):
        tm = json.loads(tm)
    return tm or []


def write_player(score: Score, out_html: str, audio_path: Optional[str] = None, performance=None, timeline=None,
                 analysis=None, title: Optional[str] = None, page_width: int = 2100, scale: int = 40) -> str:
    import verovio
    from .analysis import analyze
    from .musicxml import write_musicxml
    from .performance import perform
    from .timeline import build_timeline

    tl = timeline or build_timeline(score)
    an = analysis or analyze(tl)
    perf = performance or perform(tl, "natural", analysis=an)
    tm = perf.tempo_map
    out_dir = os.path.dirname(os.path.abspath(out_html))
    os.makedirs(out_dir, exist_ok=True)
    xml_path = os.path.splitext(out_html)[0] + "_player.musicxml"
    write_musicxml(_expanded(score), xml_path, title=title or score.title)
    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": page_width, "pageHeight": 2970, "scale": scale, "adjustPageHeight": True,
                   "breaks": "auto", "footer": "none", "header": "auto", "svgViewBox": True,
                   "pageMarginLeft": 50, "pageMarginRight": 50, "pageMarginTop": 40, "pageMarginBottom": 40})
    with open(xml_path, "r", encoding="utf-8") as f:
        if not tk.loadData(f.read()):
            raise RuntimeError("Verovio could not load the score")
    pages = [tk.renderToSVG(p) for p in range(1, tk.getPageCount() + 1)]
    events = []
    for e in _timemap(tk):
        q = float(e.get("qstamp", 0.0))
        events.append({"t": round(tm.seconds(q), 4), "q": q, "on": e.get("on", []), "off": e.get("off", []),
                       "m": e.get("measureOn")})
    chords = [{"t": round(tm.seconds(c.start), 3), "e": round(tm.seconds(c.end), 3), "rn": c.roman, "sym": c.symbol,
               "key": c.key.name, "fn": c.function} for c in an.chords]
    phrases = [{"t": round(tm.seconds(p.start), 3), "e": round(tm.seconds(p.end), 3), "n": k + 1,
                "bars": f"{an.bar_label(p.first_measure)}-{an.bar_label(p.last_measure)}", "cad": p.cadence or ""}
               for k, p in enumerate(an.phrases)]
    tension = [{"t": round(tm.seconds(s.start), 3), "v": round(float(v), 3)} for s, v in zip(an.slots, an.tension)]
    bars = [{"t": round(tm.seconds(float(m.start)), 3), "n": m.number} for m in tl.measures]
    melody = []
    for s, p in zip(an.slots, an.melody_part):
        name = tl.parts[p].instrument if p is not None and p < len(tl.parts) else ""
        if not melody or melody[-1]["who"] != name:
            melody.append({"t": round(tm.seconds(s.start), 3), "who": name})
    duration = tm.seconds(float(tl.length)) + 1.0
    audio_rel = ""
    if audio_path and os.path.exists(audio_path):
        dst = os.path.join(out_dir, os.path.basename(audio_path))
        if os.path.abspath(dst) != os.path.abspath(audio_path):
            shutil.copyfile(audio_path, dst)
        audio_rel = os.path.basename(audio_path)
    data = {"events": events, "chords": chords, "phrases": phrases, "tension": tension, "bars": bars, "melody": melody,
            "duration": duration, "key": an.key.name, "profile": perf.profile_name,
            "tempo": [round(min(tm.bpm), 1), round(max(tm.bpm), 1)]}
    page = _HTML.replace("__TITLE__", html.escape(title or score.title or "Score")) \
                .replace("__AUDIO__", html.escape(audio_rel)) \
                .replace("__PAGES__", "\n".join(f'<div class="page" data-page="{i + 1}">{svg}</div>' for i, svg in enumerate(pages))) \
                .replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(page)
    return out_html


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#f6f5f1;--panel:#ffffff;--ink:#1d1d1f;--muted:#6b6b70;--accent:#c2410c;--accent2:#2563eb;--line:#e4e2dc;--note:#1d1d1f}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#17171a;--panel:#212126;--ink:#ececf0;--muted:#a0a0a8;--accent:#fb923c;--accent2:#60a5fa;--line:#33333a;--note:#ececf0}}
:root[data-theme="dark"]{--bg:#17171a;--panel:#212126;--ink:#ececf0;--muted:#a0a0a8;--accent:#fb923c;--accent2:#60a5fa;--line:#33333a;--note:#ececf0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--panel);border-bottom:1px solid var(--line);padding:10px 16px}
.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
h1{font-size:17px;margin:0;font-weight:650}
button{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:8px 14px;font-weight:600;cursor:pointer;font-size:14px}
button.ghost{background:transparent;color:var(--ink);border:1px solid var(--line)}
.time{font-variant-numeric:tabular-nums;color:var(--muted)}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
.chip{background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:13px}
.chip b{color:var(--accent)}
canvas{width:100%;height:46px;display:block;margin-top:8px;cursor:pointer;border-radius:6px;background:var(--bg)}
main{max-width:1200px;margin:0 auto;padding:16px}
.page{background:#fff;border-radius:10px;margin:0 0 16px;padding:8px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.page svg{width:100%;height:auto;display:block}
g.note.playing, g.note.playing *{fill:#c2410c !important;stroke:#c2410c !important}
g.note{cursor:pointer}
.legend{color:var(--muted);font-size:12px;margin-top:6px}
@media (max-width:600px){h1{font-size:15px}.chip{font-size:12px}}
</style></head>
<body>
<header>
 <div class="row"><h1>__TITLE__</h1>
  <button id="play">▶ Play</button><button class="ghost" id="restart">⟲</button>
  <span class="time" id="time">0:00</span>
  <button class="ghost" id="theme" title="theme">◐</button></div>
 <div class="chips">
  <span class="chip">Bar <b id="bar">–</b></span><span class="chip">Key <b id="key">–</b></span>
  <span class="chip">Chord <b id="chord">–</b></span><span class="chip">Phrase <b id="phrase">–</b></span>
  <span class="chip">Melody <b id="melody">–</b></span><span class="chip">Tension <b id="tens">–</b></span>
 </div>
 <canvas id="curve" width="1200" height="46"></canvas>
 <div class="legend" id="legend"></div>
 <audio id="audio" src="__AUDIO__" preload="auto"></audio>
</header>
<main id="score">__PAGES__</main>
<script>
const D = __DATA__;
const audio = document.getElementById('audio');
const hasAudio = !!audio.getAttribute('src');
let playing = false, t0 = 0, startWall = 0, idx = 0, active = new Set();
document.getElementById('legend').textContent =
  `Performance: ${D.profile} · tempo ${D.tempo[0]}–${D.tempo[1]} BPM · key ${D.key}` + (hasAudio ? '' : ' · (no audio file: silent follow)');
const byId = id => document.getElementById(id);
function now(){ return hasAudio ? audio.currentTime : (playing ? t0 + (performance.now() - startWall) / 1000 : t0); }
function fmt(s){ s = Math.max(0, s); return Math.floor(s/60) + ':' + String(Math.floor(s%60)).padStart(2,'0'); }
function find(arr, t){ let lo = 0, hi = arr.length - 1, r = -1; while (lo <= hi){ const m = (lo+hi)>>1; if (arr[m].t <= t){ r = m; lo = m+1; } else hi = m-1; } return r; }
function clearActive(){ active.forEach(id => { const el = byId(id); if (el) el.classList.remove('playing'); }); active.clear(); }
function seekState(t){
  clearActive(); idx = find(D.events, t) + 1;
  // notes sounding at t
  for (let k = Math.max(0, idx - 400); k < idx; k++){ const e = D.events[k];
    e.on.forEach(id => active.add(id)); e.off.forEach(id => active.delete(id)); }
  active.forEach(id => { const el = byId(id); if (el) el.classList.add('playing'); });
}
let lastScroll = null;
function follow(){
  const t = now();
  while (idx < D.events.length && D.events[idx].t <= t){
    const e = D.events[idx++];
    e.off.forEach(id => { const el = byId(id); if (el) el.classList.remove('playing'); active.delete(id); });
    e.on.forEach(id => { const el = byId(id); if (el) el.classList.add('playing'); active.add(id); });
    if (e.on.length){ const el = byId(e.on[0]); if (el){ const sys = el.closest('g.system') || el;
      if (sys !== lastScroll){ lastScroll = sys; const r = sys.getBoundingClientRect();
        if (r.top < 140 || r.bottom > innerHeight - 20) sys.scrollIntoView({behavior:'smooth', block:'center'}); } } }
  }
  const b = D.bars[find(D.bars, t)], c = D.chords[find(D.chords, t)], p = D.phrases[find(D.phrases, t)];
  const tn = D.tension[find(D.tension, t)], mel = D.melody[find(D.melody, t)];
  byId('bar').textContent = b ? b.n : '–';
  byId('key').textContent = c ? c.key : D.key;
  byId('chord').textContent = c ? `${c.rn}  (${c.sym})` : '–';
  byId('phrase').textContent = p ? `${p.n} · bars ${p.bars}${p.cad ? ' · ' + p.cad : ''}` : '–';
  byId('melody').textContent = mel ? mel.who : '–';
  byId('tens').textContent = tn ? Math.round(tn.v * 100) + '%' : '–';
  byId('time').textContent = fmt(t) + ' / ' + fmt(D.duration);
  draw(t);
  if (!hasAudio && playing && t >= D.duration){ playing = false; byId('play').textContent = '▶ Play'; }
  if (playing) requestAnimationFrame(follow);
}
const cv = byId('curve'), cx = cv.getContext('2d');
function draw(t){
  const W = cv.width = cv.clientWidth * devicePixelRatio, H = cv.height = 46 * devicePixelRatio;
  cx.clearRect(0,0,W,H);
  const css = getComputedStyle(document.documentElement);
  cx.fillStyle = css.getPropertyValue('--line'); D.phrases.forEach((p,k) => { if (k % 2) cx.fillRect(p.t/D.duration*W, 0, (p.e-p.t)/D.duration*W, H); });
  cx.beginPath(); cx.strokeStyle = css.getPropertyValue('--accent2'); cx.lineWidth = 2 * devicePixelRatio;
  D.tension.forEach((s,k) => { const x = s.t/D.duration*W, y = H - 4 - s.v*(H-8); k ? cx.lineTo(x,y) : cx.moveTo(x,y); }); cx.stroke();
  cx.fillStyle = css.getPropertyValue('--accent'); cx.fillRect(t/D.duration*W - devicePixelRatio, 0, 2*devicePixelRatio, H);
}
function setTime(t){ t = Math.max(0, Math.min(D.duration, t)); if (hasAudio) audio.currentTime = t; t0 = t; startWall = performance.now(); seekState(t); follow(); }
byId('play').onclick = () => {
  if (playing){ playing = false; if (hasAudio) audio.pause(); else t0 = now(); byId('play').textContent = '▶ Play'; return; }
  playing = true; byId('play').textContent = '❚❚ Pause'; startWall = performance.now();
  if (hasAudio) audio.play().catch(() => {}); requestAnimationFrame(follow);
};
byId('restart').onclick = () => setTime(0);
audio.onended = () => { playing = false; byId('play').textContent = '▶ Play'; };
cv.onclick = ev => { const r = cv.getBoundingClientRect(); setTime((ev.clientX - r.left) / r.width * D.duration); };
const firstOn = {}; D.events.forEach(e => e.on.forEach(id => { if (!(id in firstOn)) firstOn[id] = e.t; }));
document.querySelectorAll('g.note').forEach(g => g.addEventListener('click', () => { if (g.id in firstOn) setTime(firstOn[g.id]); }));
document.addEventListener('keydown', ev => { if (ev.code === 'Space'){ ev.preventDefault(); byId('play').click(); } });
byId('theme').onclick = () => { const r = document.documentElement; r.dataset.theme = r.dataset.theme === 'dark' ? 'light' : 'dark'; draw(now()); };
addEventListener('resize', () => draw(now()));
seekState(0); follow();
</script></body></html>
"""
