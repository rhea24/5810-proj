"""Page-follow player: the pages as read, with a red bar sweeping over the notes as the audio plays.

    python -m omr.music.page_player --json output/score.json --audio output/score.wav --out output/score_pages.html
"""
from __future__ import annotations

import base64
import html
import json
import os
import shutil
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .midi import Part, Score
from .semantic import parse_sequence

EMBED_AUDIO_MAX_BYTES = 12 * 1024 * 1024  # embedded so the page plays when opened alone
JPEG_QUALITY = 85
_MIME = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".flac": "audio/flac", ".m4a": "audio/mp4"}


@dataclass
class PageStaff:
    crop_box: Tuple[int, int, int, int]
    x_positions: List[int]
    system: int = 0


@dataclass
class PageImage:
    image: np.ndarray
    staves: List[PageStaff]


def encode_page(image: np.ndarray, max_width: int) -> Tuple[str, float, int, int]:
    h, w = image.shape[:2]
    scale = min(1.0, max_width / float(w)) if w > 0 else 1.0
    img = image
    if scale < 1.0:
        img = cv2.resize(image, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("could not JPEG-encode a page image")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"), scale, img.shape[1], img.shape[0]


def note_anchors(score: Score, pages: Sequence, timeline, performance, scales: Sequence[float]) -> List[Dict]:
    """One anchor per performed note read on a page, sorted by time; x / y in the downscaled page's pixels."""
    out: List[Dict] = []
    seen = set()
    for i, n in enumerate(timeline.notes):
        if n.source_idx is None or n.part >= len(score.parts):
            continue
        events = score.parts[n.part].events
        origin = events[n.source_idx].extra.get("origin") if n.source_idx < len(events) else None
        if origin is None:
            continue
        p, s, k = origin
        if not (0 <= p < len(pages) and 0 <= s < len(pages[p].staves)):
            continue
        staff = pages[p].staves[s]
        if not 0 <= k < len(staff.x_positions):
            continue
        t = performance.note_times(timeline, i)[0]
        key = (round(t, 3), n.part, p, s, k)
        if key in seen:
            continue
        seen.add(key)
        sc = scales[p]
        x0, y0, x1, y1 = staff.crop_box
        x = min(max(int(staff.x_positions[k]), x0), x1)
        bar = timeline.measures[n.measure].number if n.measure < len(timeline.measures) else n.measure + 1
        out.append({"t": round(t, 3), "p": p, "s": s, "x": round(x * sc, 1), "y0": round(y0 * sc, 1), "y1": round(y1 * sc, 1),
                    "part": n.part, "bar": bar})
    out.sort(key=lambda a: (a["t"], a["part"], a["x"]))
    return out


def write_page_player(tr, out_html: str, audio_path: Optional[str], timeline, performance, title: Optional[str] = None,
                      max_width: int = 1400) -> str:
    """Write the page-follow player for ``tr`` (anything with ``pages`` and ``score``); returns ``out_html``."""
    out_dir = os.path.dirname(os.path.abspath(out_html))
    os.makedirs(out_dir, exist_ok=True)
    uris, scales, pages_data = [], [], []
    for page in tr.pages:
        uri, sc, w, h = encode_page(page.image, max_width)
        uris.append(uri)
        scales.append(sc)
        pages_data.append({"w": w, "h": h, "staves": [{"y0": round(s.crop_box[1] * sc, 1), "y1": round(s.crop_box[3] * sc, 1),
                                                       "sys": int(s.system)} for s in page.staves]})
    anchors = note_anchors(tr.score, tr.pages, timeline, performance, scales)
    sources: List[Tuple[str, str]] = []
    if audio_path and os.path.exists(audio_path):
        dst = os.path.join(out_dir, os.path.basename(audio_path))
        if os.path.abspath(dst) != os.path.abspath(audio_path):
            shutil.copyfile(audio_path, dst)
        mime = _MIME.get(os.path.splitext(audio_path)[1].lower(), "audio/wav")
        if os.path.getsize(audio_path) <= EMBED_AUDIO_MAX_BYTES:
            with open(audio_path, "rb") as f:
                sources.append((f"data:{mime};base64," + base64.b64encode(f.read()).decode("ascii"), mime))
        sources.append((os.path.basename(audio_path), mime))
    data = {"pages": pages_data, "anchors": anchors, "parts": [p.name for p in tr.score.parts],
            "duration": round(performance.tempo_map.seconds(float(timeline.length)) + 1.0, 3),
            "profile": performance.profile_name}
    pages_html = "\n".join(f'<div class="page" data-page="{i}"><img src="{uri}" width="{pd["w"]}" height="{pd["h"]}" '
                           f'alt="page {i + 1}"><div class="bar"></div></div>' for i, (uri, pd) in enumerate(zip(uris, pages_data)))
    page = (_HTML.replace("__TITLE__", html.escape(title or tr.score.title or "Score"))
                 .replace("__SOURCES__", "".join(f'<source src="{html.escape(src, quote=True)}" type="{m}">' for src, m in sources))
                 .replace("__PAGES__", pages_html)
                 .replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(page)
    return out_html


def pages_from_json(doc: Dict, json_dir: str) -> List[PageImage]:
    pages: List[PageImage] = []
    for k, pg in enumerate(doc.get("pages", [])):
        name = pg.get("image")
        if not name:
            raise FileNotFoundError(f"page {k + 1} of the JSON names no image file (an export older than the page player)")
        img = cv2.imread(os.path.join(json_dir, name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"cannot read page image {name!r} next to the JSON")
        pages.append(PageImage(image=img, staves=[PageStaff(crop_box=tuple(int(v) for v in s["crop_box"]),
                                                            x_positions=[int(x) for x in s.get("x_positions", [])],
                                                            system=int(s.get("system", 0))) for s in pg.get("staves", [])]))
    return pages


def score_from_json(doc: Dict, title: Optional[str] = None) -> Score:
    summary = doc.get("summary") or {}
    insts = summary.get("instruments") or []
    tokens = doc.get("part_tokens") or []
    origins = doc.get("part_origins") or [None] * len(tokens)
    parts = []
    for i, toks in enumerate(tokens):
        g = insts[i] if i < len(insts) else {}
        parts.append(Part(name=g.get("name") or f"Part {i + 1}", events=parse_sequence(toks, origins[i]),
                          program=int(g.get("program") or 0), transpose=int(g.get("transpose") or 0),
                          group=g.get("group"), staff_role=g.get("staff_role") or ""))
    tempo = int((summary.get("tempo") or {}).get("bpm") or 100)
    return Score(parts=parts, tempo=tempo, title=title or "Score")


def main(argv=None):
    import argparse
    from .performance import perform
    from .timeline import build_timeline, literal_performance

    ap = argparse.ArgumentParser(description="Rebuild the page-follow player from a transcription's exported JSON "
                                             "(the exported token lists performed again in the recorded style)")
    ap.add_argument("--json", required=True, help="<out>.json written by omr.inference.full")
    ap.add_argument("--audio", default="", help="<out>.wav rendered with it; omitted = silent follow")
    ap.add_argument("--out", default="", help="output HTML (default: <out>_pages.html next to the JSON)")
    ap.add_argument("--style", default=None, help="performance style the audio was rendered with (literal | natural | "
                                                  "baroque | ... | a profile .json); default: the one recorded in the JSON, "
                                                  "else literal")
    ap.add_argument("--title", default=None)
    ap.add_argument("--max-width", type=int, default=1400, help="pages are downscaled to this width in pixels")
    args = ap.parse_args(argv)
    with open(args.json, encoding="utf-8") as f:
        doc = json.load(f)
    pages = pages_from_json(doc, os.path.dirname(os.path.abspath(args.json)))
    score = score_from_json(doc, args.title)
    tl = build_timeline(score)
    style = args.style or ((doc.get("studio") or {}).get("performance") or {}).get("profile") or "literal"
    perf = literal_performance(tl) if style == "literal" else perform(tl, style)
    out = args.out or os.path.splitext(args.json)[0] + "_pages.html"
    print(write_page_player(SimpleNamespace(pages=pages, score=score), out, args.audio or None, tl, perf,
                            title=args.title, max_width=args.max_width))


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#f6f5f1;--panel:#ffffff;--ink:#1d1d1f;--muted:#6b6b70;--accent:#c2410c;--line:#e4e2dc;--bar:#e11d48}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#17171a;--panel:#212126;--ink:#ececf0;--muted:#a0a0a8;--accent:#fb923c;--line:#33333a}}
:root[data-theme="dark"]{--bg:#17171a;--panel:#212126;--ink:#ececf0;--muted:#a0a0a8;--accent:#fb923c;--line:#33333a}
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
.legend{color:var(--muted);font-size:12px;margin-top:6px}
main{max-width:1400px;margin:0 auto;padding:16px}
.page{position:relative;background:#fff;border-radius:10px;margin:0 0 16px;box-shadow:0 1px 3px rgba(0,0,0,.08);cursor:pointer;overflow:hidden}
.page img{width:100%;height:auto;display:block}
.bar{position:absolute;width:3px;margin-left:-1px;background:var(--bar);opacity:.7;border-radius:2px;display:none;pointer-events:none}
@media (max-width:600px){h1{font-size:15px}.chip{font-size:12px}}
</style></head>
<body>
<header>
 <div class="row"><h1>__TITLE__</h1>
  <button id="play">▶ Play</button><button class="ghost" id="restart">⟲</button>
  <span class="time" id="time">0:00</span>
  <button class="ghost" id="theme" title="theme">◐</button></div>
 <div class="chips">
  <span class="chip">Bar <b id="bar">–</b></span><span class="chip">Part <b id="part">–</b></span>
  <span class="chip">Page <b id="pg">–</b></span>
 </div>
 <div class="legend" id="legend"></div>
 <audio id="audio" preload="auto">__SOURCES__</audio>
</header>
<main id="pages">__PAGES__</main>
<script>
const D = __DATA__;
const A = D.anchors, audio = document.getElementById('audio'), byId = id => document.getElementById(id);
const pageEls = [...document.querySelectorAll('.page')], bars = pageEls.map(p => p.querySelector('.bar'));
const hasAudio = audio.querySelector('source') !== null;
let playing = false, t0 = 0, wall = 0, lastSystem = null;
byId('legend').textContent = `${A.length} notes located on ${D.pages.length} page(s) · performance: ${D.profile}` +
  (hasAudio ? ' · space = play / pause, ←/→ = 5 s, click a staff to seek' : ' · (no audio file: silent follow)');
function now(){ return hasAudio ? audio.currentTime : (playing ? t0 + (performance.now() - wall) / 1000 : t0); }
function total(){ return hasAudio && isFinite(audio.duration) && audio.duration > 0 ? audio.duration : D.duration; }
function fmt(s){ s = Math.max(0, s); return Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0'); }
function find(t){ let lo = 0, hi = A.length - 1, r = -1; while (lo <= hi){ const m = (lo + hi) >> 1; if (A[m].t <= t){ r = m; lo = m + 1; } else hi = m - 1; } return r; }
function system(a){ return D.pages[a.p].staves[a.s].sys; }
function place(a, x){
  const pd = D.pages[a.p], el = pageEls[a.p], f = el.clientWidth / pd.w;      // page pixels -> CSS pixels
  let y0 = 1e9, y1 = -1e9;                                                   // the whole system of the note
  for (const s of pd.staves) if (s.sys === system(a)){ y0 = Math.min(y0, s.y0); y1 = Math.max(y1, s.y1); }
  const m = 0.1 * (y1 - y0) + 6, b = bars[a.p];
  bars.forEach(o => { if (o !== b) o.style.display = 'none'; });
  b.style.display = 'block'; b.style.left = (x * f) + 'px'; b.style.top = ((y0 - m) * f) + 'px'; b.style.height = ((y1 - y0 + 2 * m) * f) + 'px';
  const key = a.p + ':' + system(a);
  if (key !== lastSystem){ lastSystem = key; const r = b.getBoundingClientRect();
    if (r.top < 130 || r.bottom > innerHeight - 20) scrollTo({top: scrollY + r.top - innerHeight * 0.3, behavior: 'smooth'}); }
}
function follow(){
  const t = now(), i = find(t);
  if (i < 0){ bars.forEach(b => b.style.display = 'none'); ['bar', 'part', 'pg'].forEach(k => byId(k).textContent = '–'); }
  else {
    const a = A[i], n = A[i + 1]; let x = a.x;
    // glide toward the next note when it is further right on the same system of the same page; otherwise snap
    if (n && n.p === a.p && system(n) === system(a) && n.t > a.t && n.x > a.x) x += (n.x - a.x) * Math.min(1, (t - a.t) / (n.t - a.t));
    place(a, x);
    byId('bar').textContent = a.bar; byId('part').textContent = D.parts[a.part] || ('part ' + (a.part + 1));
    byId('pg').textContent = (a.p + 1) + ' / ' + D.pages.length;
  }
  byId('time').textContent = fmt(t) + ' / ' + fmt(total());
  if (!hasAudio && playing && t >= D.duration){ playing = false; byId('play').textContent = '▶ Play'; }
  if (playing) requestAnimationFrame(follow);
}
function setTime(t){ t = Math.max(0, Math.min(total(), t)); if (hasAudio) audio.currentTime = t; t0 = t; wall = performance.now(); follow(); }
byId('play').onclick = () => {
  if (playing){ playing = false; if (hasAudio) audio.pause(); else t0 = now(); byId('play').textContent = '▶ Play'; return; }
  playing = true; byId('play').textContent = '❚❚ Pause'; wall = performance.now();
  if (hasAudio) audio.play().catch(() => {}); requestAnimationFrame(follow);
};
byId('restart').onclick = () => setTime(0);
audio.onended = () => { playing = false; byId('play').textContent = '▶ Play'; };
pageEls.forEach((el, p) => el.addEventListener('click', ev => {
  const r = el.getBoundingClientRect(), f = D.pages[p].w / r.width, x = (ev.clientX - r.left) * f, y = (ev.clientY - r.top) * f;
  const st = D.pages[p].staves;
  if (!st.length) return;
  // the clicked staff band (the nearest band when the click falls between staves), then its nearest note by x;
  // a staff without located notes (rests only) falls back to the notes of its system
  let s = 0, best = 1e9;
  st.forEach((b, k) => { const d = y < b.y0 ? b.y0 - y : (y > b.y1 ? y - b.y1 : 0); if (d < best){ best = d; s = k; } });
  let cand = A.filter(a => a.p === p && a.s === s);
  if (!cand.length) cand = A.filter(a => a.p === p && system(a) === st[s].sys);
  if (!cand.length) return;
  setTime(cand.reduce((u, v) => Math.abs(v.x - x) < Math.abs(u.x - x) ? v : u).t);
}));
document.addEventListener('keydown', ev => {
  if (ev.code === 'Space'){ ev.preventDefault(); byId('play').click(); }
  else if (ev.code === 'ArrowRight') setTime(now() + 5);
  else if (ev.code === 'ArrowLeft') setTime(now() - 5);
});
// a button still focused from a mouse click would fire its own click on the space key-up (Firefox) and undo the toggle
document.addEventListener('keyup', ev => { if (ev.code === 'Space') ev.preventDefault(); });
byId('theme').onclick = () => { const r = document.documentElement; r.dataset.theme = r.dataset.theme === 'dark' ? 'light' : 'dark'; };
addEventListener('resize', follow);
follow();
</script></body></html>
"""


if __name__ == "__main__":
    main()
