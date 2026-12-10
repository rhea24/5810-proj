"""Real-instrument rendering of a performance MIDI from recorded samples (numpy only).

    python -m omr.music.sampler performance.mid out.wav [--reverb 0.3] [--hall medium]
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import struct
import wave
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SR = 44100
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAMPLES = os.path.join(ROOT, "assets", "samples")
SALAMANDER = os.path.join(SAMPLES, "salamander", "SalamanderGrandPianoV3_44.1khz16bit")
IOWA_DIR = os.path.join(SAMPLES, "iowa_violin")
IOWA_BANK = os.path.join(IOWA_DIR, "bank_v2.npz")

NOTE_RE = re.compile(r"^([A-G])([#b]?)(-?\d)$")
PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def name_to_midi(s: str) -> int:
    m = NOTE_RE.match(s)
    if not m:
        raise ValueError(s)
    l, acc, octv = m.groups()
    return 12 * (int(octv) + 1) + PC[l] + (1 if acc == "#" else -1 if acc == "b" else 0)


def _ext80(b: bytes) -> float:
    exp, mant = struct.unpack(">HQ", b)
    sign = -1.0 if exp & 0x8000 else 1.0
    exp &= 0x7FFF
    return sign * mant * 2.0 ** (exp - 16383 - 63)


def read_aiff(path: str) -> Tuple[np.ndarray, int]:
    d = open(path, "rb").read()
    if d[:4] != b"FORM" or d[8:12] not in (b"AIFF", b"AIFC"):
        raise ValueError(f"not an AIFF file: {path}")
    i, ch, n, bits, sr, data = 12, 1, 0, 16, 44100.0, b""
    while i + 8 <= len(d):
        cid = d[i:i + 4]
        sz = struct.unpack(">I", d[i + 4:i + 8])[0]
        body = d[i + 8:i + 8 + sz]
        if cid == b"COMM":
            ch, n, bits = struct.unpack(">hIh", body[:8])
            sr = _ext80(body[8:18])
        elif cid == b"SSND":
            off = struct.unpack(">I", body[:4])[0]
            data = body[8 + off:]
        i += 8 + sz + (sz & 1)
    if bits == 16:
        x = np.frombuffer(data[:n * ch * 2], ">i2").astype(np.float32) / 32768.0
    elif bits == 24:
        a = np.frombuffer(data[:n * ch * 3], np.uint8).reshape(-1, 3).astype(np.int32)
        v = (a[:, 0] << 16) | (a[:, 1] << 8) | a[:, 2]
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"{bits}-bit AIFF not supported: {path}")
    return x.reshape(-1, ch), int(round(sr))


def read_wav(path: str) -> Tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        a = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"{8 * sw}-bit WAV not supported: {path}")
    return x.reshape(-1, ch), sr


def write_wav16(path: str, audio: np.ndarray, sr: int = SR, seed: int = 7) -> str:
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    rng = np.random.default_rng(seed)
    d = (rng.random(x.shape) - rng.random(x.shape)) / 32768.0
    pcm = np.clip(np.round((x + d) * 32767.0), -32768, 32767).astype("<i2")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def read_at(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Cubic (Catmull-Rom) interpolation of ``x`` at fractional positions ``pos``; zero outside."""
    n = x.shape[0]
    i = np.floor(pos).astype(np.int64)
    f = (pos - i).astype(np.float32)
    if x.ndim == 2:
        f = f[:, None]

    def g(k):
        k = np.clip(k, 0, n - 1)
        return x[k]

    p0, p1, p2, p3 = g(i - 1), g(i), g(i + 1), g(i + 2)
    out = p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))
    bad = (i < 0) | (i >= n - 1)
    if bad.any():
        out[bad] = 0
    return out.astype(np.float32)


@dataclass
class MNote:
    on: float
    off: float
    pitch: int
    vel: int
    channel: int


@dataclass
class Channel:
    program: int = 0
    notes: List[MNote] = field(default_factory=list)
    cc: Dict[int, List[Tuple[float, int]]] = field(default_factory=dict)

    def cc_at(self, num: int, t: float, default: int) -> int:
        v = default
        for tt, val in self.cc.get(num, []):
            if tt <= t + 1e-9:
                v = val
            else:
                break
        return v

    def cc_curve(self, num: int, times: np.ndarray, default: int) -> np.ndarray:
        pts = self.cc.get(num, [])
        if not pts:
            return np.full(len(times), float(default), np.float32)
        ts = np.array([p[0] for p in pts])
        vs = np.array([p[1] for p in pts], np.float32)
        k = np.searchsorted(ts, times, side="right") - 1
        out = np.where(k >= 0, vs[np.clip(k, 0, len(vs) - 1)], float(default))
        return out.astype(np.float32)


def read_midi(path: str) -> Dict[int, Channel]:
    import mido

    mid = mido.MidiFile(path)
    chans: Dict[int, Channel] = {}
    open_notes: Dict[Tuple[int, int], List[Tuple[float, int]]] = {}
    t = 0.0
    for msg in mid:                       # merged tracks, msg.time in seconds
        t += msg.time
        if msg.is_meta or not hasattr(msg, "channel"):
            continue
        ch = chans.setdefault(msg.channel, Channel())
        if msg.type == "program_change":
            ch.program = msg.program
        elif msg.type == "control_change":
            ch.cc.setdefault(msg.control, []).append((t, msg.value))
        elif msg.type == "note_on" and msg.velocity > 0:
            open_notes.setdefault((msg.channel, msg.note), []).append((t, msg.velocity))
        elif msg.type in ("note_off", "note_on"):
            lst = open_notes.get((msg.channel, msg.note))
            if lst:
                t0, v = lst.pop(0)
                ch.notes.append(MNote(t0, max(t, t0 + 0.005), msg.note, v, msg.channel))
    for (c, p), lst in open_notes.items():
        for t0, v in lst:
            chans[c].notes.append(MNote(t0, t0 + 0.5, p, v, c))
    for ch in chans.values():
        ch.notes.sort(key=lambda n: (n.on, -n.pitch))
        for k in ch.cc:
            ch.cc[k].sort()
    return chans


@dataclass
class Region:
    sample: str
    lokey: int
    hikey: int
    lovel: int = 1
    hivel: int = 127
    keycenter: int = 60
    tune: float = 0.0
    volume: float = 0.0
    veltrack: float = 73.0
    release: float = 1.0
    rt_decay: float = 0.0
    trigger: str = "attack"


def _parse_sfz(path: str) -> List[Region]:
    regions: List[Region] = []
    group: Dict[str, str] = {}
    for raw in open(path, encoding="latin-1"):
        line = raw.split("//")[0].strip()
        if not line:
            continue
        for tag, body in re.findall(r"<(\w+)>([^<]*)", line):
            kv = dict(re.findall(r"(\w+)=(\S+)", body))
            if tag == "group":
                group = kv
            elif tag == "region":
                d = {**group, **kv}
                if "sample" not in d or d.get("lokey") == "-1":
                    continue
                key = int(d.get("key", -1))
                lo = int(d.get("lokey", key))
                hi = int(d.get("hikey", key))
                regions.append(Region(sample=d["sample"].replace("\\", os.sep), lokey=lo, hikey=hi,
                                      lovel=int(d.get("lovel", 1)), hivel=int(d.get("hivel", 127)),
                                      # sfz: pitch_keycenter defaults to key=, else 60, not lokey
                                      keycenter=int(d.get("pitch_keycenter", key if key >= 0 else 60)),
                                      tune=float(d.get("tune", 0)),
                                      volume=float(d.get("volume", 0)), veltrack=float(d.get("amp_veltrack", 100)),
                                      release=float(d.get("ampeg_release", 0.0)), rt_decay=float(d.get("rt_decay", 0)),
                                      trigger=d.get("trigger", "attack")))
    return regions


class Piano:
    """Salamander Grand Piano V3 (Yamaha C5, Alexander Holm, CC-BY 3.0)."""

    def __init__(self, root: str = SALAMANDER):
        sfz = os.path.join(root, "SalamanderGrandPianoV3Retuned.sfz")
        if not os.path.exists(sfz):
            raise FileNotFoundError(f"Salamander piano not found under {root}")
        self.root = root
        self.regions = _parse_sfz(sfz)
        self.attack = [r for r in self.regions if r.trigger == "attack"]
        self.release = [r for r in self.regions if r.trigger == "release"]
        self._cache: Dict[str, np.ndarray] = {}
        self.pedal_down = sorted(glob.glob(os.path.join(root, "44.1khz16bit", "pedalD*.wav")))
        self.pedal_up = sorted(glob.glob(os.path.join(root, "44.1khz16bit", "pedalU*.wav")))

    def load(self, rel: str) -> np.ndarray:
        if rel not in self._cache:
            x, sr = read_wav(os.path.join(self.root, rel))
            if x.shape[1] == 1:
                x = np.repeat(x, 2, axis=1)
            if sr != SR:
                x = read_at(x, np.arange(0, len(x) - 1, sr / SR))
            self._cache[rel] = x
        return self._cache[rel]

    def region(self, key: int, vel: int, pool: Sequence[Region]) -> Optional[Region]:
        best = None
        for r in pool:
            if r.lokey <= key <= r.hikey and r.lovel <= vel <= r.hivel:
                return r
            if r.lokey <= key <= r.hikey:
                best = best or r
        return best

    @staticmethod
    def damper_tau(key: int) -> float:
        x = min(1.0, max(0.0, (key - 21) / 67.0))
        return 0.32 - 0.25 * x

    def render(self, ch: Channel, length: float) -> np.ndarray:
        n_total = int((length + 6.0) * SR)
        out = np.zeros((n_total, 2), np.float32)
        ped = ch.cc.get(64, [])

        def pedal_release_after(t: float) -> float:
            down = ch.cc_at(64, t, 0) >= 64
            if not down:
                return t
            for tt, v in ped:
                if tt > t and v < 64:
                    return tt
            return length + 3.0

        notes = sorted(ch.notes, key=lambda n: n.on)
        next_strike: Dict[int, List[float]] = {}
        for n in notes:
            next_strike.setdefault(n.pitch, []).append(n.on)
        for n in notes:
            r = self.region(n.pitch, n.vel, self.attack)
            if r is None:
                continue
            x = self.load(r.sample)
            ratio = 2.0 ** ((n.pitch - r.keycenter) / 12.0 + r.tune / 1200.0)
            damped = n.pitch < 89
            t_damp = pedal_release_after(n.off) if damped else n.on + len(x) / SR / ratio
            later = [t for t in next_strike[n.pitch] if t > n.on + 1e-4]
            t_restrike = later[0] if later else None
            t_end = t_damp + (6 * self.damper_tau(n.pitch) if damped else 0.0)
            if t_restrike is not None and t_restrike < t_end:
                t_end = t_restrike + 0.06
            n_len = int(min(t_end - n.on, len(x) / SR / ratio) * SR)
            if n_len <= 0:
                continue
            seg = read_at(x, np.arange(n_len) * ratio)
            t = np.arange(n_len) / SR
            env = np.ones(n_len, np.float32)
            if damped:
                k0 = int((t_damp - n.on) * SR)
                if k0 < n_len:
                    tt = t[k0:] - t[k0]
                    env[k0:] = np.exp(-tt / self.damper_tau(n.pitch))
            if t_restrike is not None:
                k1 = int((t_restrike - n.on) * SR)
                if k1 < n_len:
                    tt = t[k1:] - t[k1]
                    env[k1:] *= np.exp(-tt / 0.03)
            gain_db = r.volume + r.veltrack / 100.0 * 40.0 * math.log10(max(1, n.vel) / 127.0)
            seg *= (env * 10 ** (gain_db / 20.0))[:, None]
            s0 = int(n.on * SR)
            e0 = min(n_total, s0 + n_len)
            out[s0:e0] += seg[:e0 - s0]
            if damped:
                held = t_damp - n.on
                for rr in self.release:
                    if not (rr.lokey <= n.pitch <= rr.hikey and n.vel >= rr.lovel):
                        continue
                    y = self.load(rr.sample)
                    rat = 2.0 ** ((n.pitch - rr.keycenter) / 12.0) if rr.hikey > rr.lokey else 1.0
                    m = int(min(len(y) / rat, 2.5 * SR))
                    seg2 = read_at(y, np.arange(m) * rat)
                    g = rr.volume - rr.rt_decay * held + rr.veltrack / 100.0 * 40.0 * math.log10(max(1, n.vel) / 127.0)
                    g -= 6.0
                    s1 = int(t_damp * SR)
                    e1 = min(n_total, s1 + m)
                    if e1 > s1:
                        out[s1:e1] += seg2[:e1 - s1] * np.float32(10 ** (g / 20.0))
        last = 0
        for i, (tt, v) in enumerate(ped):
            state = 1 if v >= 64 else 0
            if state == last or tt > length:
                last = state
                continue
            files = self.pedal_down if state else self.pedal_up
            if files:
                y = self.load(os.path.relpath(files[i % len(files)], self.root))
                s1 = int(tt * SR)
                e1 = min(n_total, s1 + len(y))
                out[s1:e1] += y[:e1 - s1] * np.float32(10 ** (-30 / 20.0))
            last = state
        return out


STRINGS = {"G": 55, "D": 62, "A": 69, "E": 76}
DYN_ORDER = ["pp", "mf", "ff"]


def _frames_rms(x: np.ndarray, hop: int) -> np.ndarray:
    n = len(x) // hop
    return np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)


def _f0_yin(x: np.ndarray, sr: int, fmin: float = 170.0, fmax: float = 3600.0) -> float:
    w = len(x) // 2
    tmax = int(sr / fmin)
    tmin = int(sr / fmax)
    if w <= tmax + 2:
        return 0.0
    x = x - x.mean()
    size = 1 << int(math.ceil(math.log2(2 * len(x))))
    ac = np.fft.irfft(np.fft.rfft(x, size) * np.conj(np.fft.rfft(x[:w], size)), size)[:tmax + 2]
    cs = np.concatenate([[0.0], np.cumsum(x ** 2)])
    e0 = cs[w]
    d = np.array([e0 + (cs[t + w] - cs[t]) - 2 * ac[t] for t in range(tmax + 2)])
    d[0] = 0
    cm = d[1:] * np.arange(1, len(d)) / (np.cumsum(d[1:]) + 1e-12)
    cm = np.concatenate([[1.0], cm])
    tau = None
    for t in range(tmin, tmax):
        if cm[t] < 0.12 and cm[t] <= cm[t + 1]:
            tau = t
            break
    if tau is None:
        tau = tmin + int(np.argmin(cm[tmin:tmax]))
        if cm[tau] > 0.35:
            return 0.0
    a, b, c = cm[tau - 1], cm[tau], cm[tau + 1]
    den = a - 2 * b + c
    off = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
    return sr / (tau + off)


def _cents_track(x: np.ndarray, sr: int, a: int, b: int, ref_hz: float) -> np.ndarray:
    out = []
    win = 2048
    for s in range(a, max(a + 1, b - win), int(0.02 * sr)):
        f = _f0_yin(x[s:s + win], sr, fmin=ref_hz / 1.6, fmax=ref_hz * 1.6)
        if f > 0:
            out.append(1200 * math.log2(f / ref_hz))
    return np.array(out)


def _split_by_pitch(mono: np.ndarray, sr: int, hop: int, a: int, b: int, f_lo: float, f_hi: float):
    step = max(1, int(0.05 * sr / hop))
    ks, ps = [], []
    for k in range(a, max(a + 1, b - int(2048 / hop)), step):
        f = _f0_yin(mono[k * hop:k * hop + 2048], sr, fmin=f_lo, fmax=f_hi)
        p = None
        if f > 0:
            mf = 69 + 12 * math.log2(f / 440.0)
            if abs(mf - round(mf)) < 0.4:
                p = int(round(mf))
        ks.append(k)
        ps.append(p)
    for i in range(1, len(ps) - 1):
        if ps[i - 1] == ps[i + 1] and ps[i] != ps[i - 1]:
            ps[i] = ps[i - 1]
    out, cur = [], None
    for k, p in zip(ks, ps):
        if cur is not None and p == cur[2]:
            cur[1] = k + step
            continue
        if cur is not None and cur[2] is not None:
            out.append(cur)
        cur = [k, k + step, p]
    if cur is not None and cur[2] is not None:
        out.append(cur)
    out = [(x, min(y, b), p) for x, y, p in out if min(y, b) - x >= int(0.35 * sr / hop)]
    return out


def build_iowa_bank(src_dir: str = IOWA_DIR, out_path: str = IOWA_BANK, verbose: bool = True) -> str:
    files = sorted(glob.glob(os.path.join(src_dir, "Violin.arco.*.stereo.aif")))
    if not files:
        raise FileNotFoundError(f"no Iowa violin recordings in {src_dir}")
    arrays: Dict[str, np.ndarray] = {}
    index: List[Dict] = []
    hop = int(0.01 * SR)
    for f in files:
        m = re.match(r"Violin\.arco\.(pp|mf|ff)\.sul([GDAE])\.([A-G]b?\d)([A-G]b?\d)?\.stereo\.aif", os.path.basename(f))
        if not m:
            continue
        dyn, string, lo_s, hi_s = m.groups()
        lo = name_to_midi(lo_s)
        hi = name_to_midi(hi_s) if hi_s else lo
        x, sr = read_aiff(f)
        mono = x.mean(axis=1).astype(np.float32)
        env = _frames_rms(mono, hop)
        # the recordings are edited: notes are separated by digital silence
        on = env > 1e-4
        runs: List[List[int]] = []
        s = None
        for k, v in enumerate(on):
            if v and s is None:
                s = k
            elif not v and s is not None:
                runs.append([s, k])
                s = None
        if s is not None:
            runs.append([s, len(on)])
        bridged: List[List[int]] = []
        for a, b in runs:
            if bridged and a - bridged[-1][1] < 5:
                bridged[-1][1] = b
            else:
                bridged.append([a, b])
        merged: List[List[int]] = []
        for a, b in bridged:
            e = env[a:b]
            if len(e) < 30:
                continue
            loud = np.nonzero(e >= e.max() * 0.1)[0]
            a2, b2 = a + int(loud[0]), a + int(loud[-1]) + 1
            if b2 - a2 >= 30:
                merged.append([a2, b2])
        f_lo = 440.0 * 2 ** ((lo - 1.5 - 69) / 12)
        f_hi = 440.0 * 2 ** ((hi + 1.5 - 69) / 12)
        got: Dict[int, Dict] = {}
        pieces = []
        for a0, b0 in merged:
            for a, b, _p in _split_by_pitch(mono, sr, hop, a0, b0, f_lo, f_hi):
                pieces.append((a, b, b >= b0 - 5))
        for a, b, run_end in pieces:
            mid = (a + b) // 2
            seg_mid = mono[mid * hop - 4096: mid * hop + 4096] if mid * hop > 4096 else mono[:8192]
            f0 = _f0_yin(seg_mid, sr, fmin=f_lo, fmax=f_hi)
            if f0 <= 0:
                continue
            midi_f = 69 + 12 * math.log2(f0 / 440.0)
            p = int(round(midi_f))
            if not lo - 1 <= p <= hi + 1:
                continue
            ref = 440.0 * 2 ** ((p - 69) / 12)
            e = env[a:b]
            p75 = float(np.percentile(e, 75))
            att = a + int(np.argmax(e >= 0.7 * p75))
            above = np.nonzero(e >= 0.5 * p75)[0]
            rel = a + int(above[-1]) if len(above) else b
            ct = _cents_track(mono, sr, att * hop, rel * hop, ref)
            if len(ct) < 3:
                continue
            cents = float(np.median(ct))
            vib = float(np.std(ct - np.convolve(ct, np.ones(9) / 9, mode="same"))) if len(ct) > 12 else 0.0
            info = {"dyn": dyn, "string": string, "pitch": p, "cents": round(cents, 2), "vib_cents": round(vib, 1),
                    "dur": round((b - a) * 0.01, 3)}
            if p in got and got[p]["_len"] >= b - a:
                continue
            start = max(0, a * hop - int(0.01 * SR))
            end = min(len(mono), b * hop + int(0.05 * SR)) if run_end else max(start + 1, b * hop - int(0.03 * SR))
            y = mono[start:end].copy()
            k_fade = min(len(y) // 4, int(0.05 * SR))
            y[-k_fade:] *= np.linspace(1, 0, k_fade, dtype=np.float32)
            sus = y[(att * hop - start):(rel * hop - start)]
            rms = float(np.sqrt((sus ** 2).mean())) if len(sus) else float(np.sqrt((y ** 2).mean()))
            y *= 0.1 / max(rms, 1e-6)
            info.update({"onset": a * hop - start, "sus": att * hop - start, "rel": rel * hop - start, "_len": b - a,
                         "_y": y})
            got[p] = info
        for p, info in sorted(got.items()):
            key = f"{info['dyn']}_{info['string']}_{p}"
            arrays[key] = info.pop("_y")
            info.pop("_len")
            info["key"] = key
            index.append(info)
        if verbose:
            print(f"{os.path.basename(f)}: {len(got)} notes of {hi - lo + 1} ({lo}-{hi})")
    np.savez_compressed(out_path, **arrays)
    with open(out_path.replace(".npz", ".json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1)
    return out_path


class Violin:
    """A solo violin from the Iowa recordings."""

    def __init__(self, bank: str = IOWA_BANK):
        if not os.path.exists(bank):
            build_iowa_bank(out_path=bank, verbose=False)
        z = np.load(bank)
        self.data = {k: z[k] for k in z.files}
        self.index = json.load(open(bank.replace(".npz", ".json"), encoding="utf-8"))
        self.by = {(i["dyn"], i["string"], i["pitch"]): i for i in self.index}

    @staticmethod
    def string_for(p: int) -> List[str]:
        order = []
        for s in ("E", "A", "D", "G"):
            if p >= STRINGS[s]:
                order.append(s)
        return order or ["G"]

    def pick(self, p: int, dyn: str, prefer: Optional[str] = None):
        dyns = [dyn] + [d for d in sorted(DYN_ORDER, key=lambda d: abs(DYN_ORDER.index(d) - DYN_ORDER.index(dyn)))
                        if d != dyn]
        strings = self.string_for(p)
        if prefer in strings:
            strings = [prefer] + [s for s in strings if s != prefer]
        for d in dyns:
            for s in strings:
                info = self.by.get((d, s, p))
                if info:
                    return info, 0
        for shift in (1, -1, 2, -2):
            for d in dyns:
                for s in self.string_for(p + shift):
                    info = self.by.get((d, s, p + shift))
                    if info:
                        return info, -shift
        info = min(self.index, key=lambda i: (abs(i["pitch"] - p), abs(DYN_ORDER.index(i["dyn"]) - DYN_ORDER.index(dyn))))
        return info, p - info["pitch"]

    @staticmethod
    def dyn_for(vel: float) -> str:
        # the pp recordings are breathy and thin: a written p is nearer the mf layer played softer
        return "pp" if vel < 34 else "mf" if vel < 96 else "ff"

    def render(self, ch: Channel, length: float, expression: bool = True) -> np.ndarray:
        n_total = int((length + 4.0) * SR)
        out = np.zeros(n_total, np.float32)
        voices = self._voices(ch.notes)
        for vnotes in voices:
            self._render_voice(vnotes, ch, out, expression)
        return out

    @staticmethod
    def _voices(notes: Sequence[MNote]) -> List[List[MNote]]:
        voices: List[List[MNote]] = [[]]
        groups: List[List[MNote]] = []
        for n in sorted(notes, key=lambda n: (n.on, -n.pitch)):
            if groups and abs(n.on - groups[-1][0].on) < 0.012:
                groups[-1].append(n)
            else:
                groups.append([n])
        for g in groups:
            g.sort(key=lambda n: -n.pitch)
            for k, n in enumerate(g):
                while len(voices) <= k:
                    voices.append([])
                v = voices[k]
                if v and v[-1].off > n.on and k > 0:
                    voices.append([n])
                    continue
                v.append(n)
        return [v for v in voices if v]

    def _render_voice(self, notes: List[MNote], ch: Channel, out: np.ndarray, expression: bool) -> None:
        # a slurred group is one bow and one recording layer, so the timbre does not flip between notes
        chain_of, chains = [], []
        for i, n in enumerate(notes):
            if i > 0 and notes[i - 1].off >= n.on - 0.004:
                chains[-1].append(i)
            else:
                chains.append([i])
            chain_of.append(len(chains) - 1)
        chain_vel = [float(np.mean([notes[k].vel for k in c])) for c in chains]
        chain_start = 0.0
        prev_string = None
        for i, n in enumerate(notes):
            prev = notes[i - 1] if i > 0 else None
            nxt = notes[i + 1] if i + 1 < len(notes) else None
            legato_in = prev is not None and prev.off >= n.on - 0.004
            legato_out = nxt is not None and n.off >= nxt.on - 0.004
            if not legato_in:
                chain_start = n.on
            dur = n.off - n.on
            cv = chain_vel[chain_of[i]]
            v_eff = 0.6 * n.vel + 0.4 * cv
            dyn = self.dyn_for(cv)
            info, shift = self.pick(n.pitch, dyn, prefer=prev_string if legato_in else None)
            prev_string = info["string"]
            y = self.data[info["key"]]
            ratio = 2.0 ** ((shift * 100.0 - info["cents"]) / 1200.0)
            ioi = (nxt.on - n.on) if nxt is not None else dur
            xf_in = 0.0
            if legato_in:
                xf_in = min(0.035, max(0.006, 0.3 * min(dur, n.on - prev.on)))
            xf_out = min(0.035, max(0.006, 0.3 * min(dur, ioi))) if legato_out else 0.0
            if legato_out:
                rel = xf_out
            else:
                gap = (nxt.on - n.off) if nxt is not None else 1.0
                if dur < 0.16 or gap > 0.05 and dur < 0.3:
                    rel = 0.045
                elif gap > 0.25 or nxt is None:
                    rel = 0.22
                else:
                    rel = 0.07
            if legato_in:
                elapsed = max(0.0, n.on - chain_start)
                pos0 = info["sus"] + elapsed * SR
                if info["rel"] - info["sus"] < 0.55 * SR:
                    # a short recording has no sustain loop: read from its sustain's start, not past its end
                    pos0 = info["sus"]
            else:
                pos0 = max(0, info["onset"] - int(0.004 * SR))
            sus_end = info["rel"]
            pre = xf_in
            n_len = int((dur + rel + pre) * SR)
            if n_len <= 8:
                continue
            t_abs = n.on - pre + np.arange(n_len) / SR
            vib = self._vibrato(t_abs, n, dur, legato_in, prev)
            if 77 in ch.cc:              # CC77 = vibrato depth, 64 = as built in
                vib = vib * (ch.cc_at(77, n.on + 1e-4, 64) / 64.0)
            if legato_in and prev.pitch != n.pitch and ch.cc_at(65, n.on + 1e-4, 0) >= 64:
                vib = vib + self._slide(t_abs, n, dur, prev)     # CC65 on = portamento
            inc = ratio * np.power(2.0, vib / 1200.0)
            idx = self._positions(info, pos0 - pre * SR, inc, sus_end, len(y))
            seg = self._read_looped(y, info, idx, sus_end)
            seg *= (1.0 + 0.0022 * vib).astype(np.float32)
            env = np.ones(n_len, np.float32)
            k_pre = int(pre * SR)
            if k_pre > 0:
                env[:k_pre] = np.sin(0.5 * np.pi * np.linspace(0, 1, k_pre, dtype=np.float32))
            elif not legato_in:
                k = int(0.003 * SR)
                env[:k] = np.linspace(0, 1, k, dtype=np.float32)
            k_rel = int(rel * SR)
            k_body = n_len - k_rel
            if k_rel > 0:
                if legato_out:
                    env[k_body:] *= np.cos(0.5 * np.pi * np.linspace(0, 1, k_rel, dtype=np.float32))
                else:
                    tt = np.linspace(0, 1, k_rel, dtype=np.float32)
                    env[k_body:] *= np.exp(-5.0 * tt) * (1 - tt) ** 0.5
            g_db = 32.0 * math.log10(max(v_eff, 8) / 100.0)
            if dur > 0.6 and not legato_out:
                tt = np.clip((t_abs - n.on) / dur, 0, 1)
                env *= (1.0 + 0.08 * np.sin(np.pi * tt) - 0.05 * tt).astype(np.float32)
            if expression:
                cc11 = ch.cc_curve(11, t_abs, 100)
                cc11 = _smooth(cc11, int(0.04 * SR))
                g = (10 ** (g_db / 20.0)) * np.power(np.maximum(cc11, 20) / 100.0, 1.6)
            else:
                g = np.full(n_len, 10 ** (g_db / 20.0), np.float32)
            seg *= env * g.astype(np.float32)
            s0 = int(round((n.on - pre) * SR))
            if s0 < 0:
                seg = seg[-s0:]
                s0 = 0
            e0 = min(len(out), s0 + len(seg))
            out[s0:e0] += seg[:e0 - s0]

    # the recordings are straight tone: vibrato is added here
    VIB_RATE = 5.7          # Hz
    VIB_DEPTH = 17.0        # cents, half the extent
    VIB_DELAY = 0.16        # s

    def _vibrato(self, t_abs: np.ndarray, n: MNote, dur: float, legato_in: bool, prev: Optional[MNote]) -> np.ndarray:
        w1, w2 = 2 * math.pi * 0.11, 2 * math.pi * 0.27
        f0 = self.VIB_RATE
        phase = 2 * math.pi * (f0 * t_abs) - 0.25 * 2 * math.pi / w1 * np.cos(w1 * t_abs + 0.7) \
            - 0.15 * 2 * math.pi / w2 * np.cos(w2 * t_abs + 2.1)
        loud = min(1.25, max(0.7, 0.7 + 0.55 * (n.vel - 40) / 80.0))
        high = 1.0 + 0.15 * max(0.0, min(1.0, (n.pitch - 76) / 20.0))
        depth = self.VIB_DEPTH * loud * high
        if dur < 0.12:
            depth *= 0.35 if legato_in else 0.0
        elif dur < 0.25:
            depth *= 0.6 if legato_in else 0.3
        t = t_abs - n.on
        if legato_in:
            ramp = np.clip(0.65 + t / 0.25, 0.0, 1.0)
        else:
            ramp = np.clip((t - min(self.VIB_DELAY, 0.3 * dur)) / 0.3, 0.0, 1.0)
        ramp = ramp * ramp * (3 - 2 * ramp)
        width = 1.0 + 0.15 * min(1.0, max(0.0, (dur - 0.8) / 1.5))
        return (depth * width * ramp * np.sin(phase)).astype(np.float64)

    SLIDE_S = 0.12

    def _slide(self, t_abs: np.ndarray, n: MNote, dur: float, prev: MNote) -> np.ndarray:
        T = min(self.SLIDE_S, 0.45 * dur)
        x = np.clip((t_abs - n.on) / max(T, 1e-3), 0.0, 1.0)
        return (prev.pitch - n.pitch) * 100.0 * (1.0 - x * x * (3 - 2 * x))

    @staticmethod
    def _positions(info: Dict, start: float, inc, sus_end: int, size: int) -> np.ndarray:
        inc = np.asarray(inc, dtype=np.float64)
        return start + np.concatenate([[0.0], np.cumsum(inc[:-1])])

    LOOP_XF = 0.12          # s, the crossfade at the end of the sustain loop

    @classmethod
    def _read_looped(cls, y: np.ndarray, info: Dict, pos: np.ndarray, sus_end: int) -> np.ndarray:
        size = len(y)
        lo = float(info["sus"]) + 0.15 * SR
        hi = float(sus_end) - 0.05 * SR
        X = cls.LOOP_XF * SR
        span = hi - lo
        if span < 0.4 * SR or lo - X < 0:
            return read_at(y, np.clip(pos, 0, size - 2))
        pm = np.where(pos >= lo, lo + np.mod(pos - lo, span), pos)
        seg = read_at(y, np.clip(pm, 0, size - 2))
        zone = pm >= hi - X
        if zone.any():
            w = ((pm[zone] - (hi - X)) / X).astype(np.float32)
            other = read_at(y, np.clip(pm[zone] - span, 0, size - 2))
            seg[zone] = np.sqrt(1.0 - w) * seg[zone] + np.sqrt(w) * other
        return seg


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < 3:
        return x
    k = min(k, len(x))
    c = np.cumsum(np.concatenate([[x[0]] * k, x]).astype(np.float64))
    return ((c[k:] - c[:-k]) / k).astype(np.float32)


HALLS = {
    # name: (RT60 at 125 Hz, 1 kHz, 4 kHz, 10 kHz), predelay s, early reflections span s
    "small": ((1.4, 1.2, 0.9, 0.5), 0.012, 0.030),
    "medium": ((2.1, 1.8, 1.3, 0.7), 0.020, 0.050),
    "large": ((2.8, 2.3, 1.6, 0.8), 0.028, 0.070),
}


def hall_ir(name: str = "medium", seed: int = 5810) -> np.ndarray:
    rt, pre, er = HALLS.get(name, HALLS["medium"])
    rng = np.random.default_rng(seed)
    n = int((max(rt) * 1.1 + pre + 0.1) * SR)
    nfft, hop = 1024, 256
    freqs = np.fft.rfftfreq(nfft, 1 / SR)
    rt_f = np.interp(np.log10(np.maximum(freqs, 60)), np.log10([125, 1000, 4000, 10000]), rt)
    frames = n // hop + 4
    t_fr = np.arange(frames) * hop / SR
    ir = np.zeros((n, 2))
    win = np.hanning(nfft)
    for c in range(2):
        spec = (rng.standard_normal((frames, len(freqs))) + 1j * rng.standard_normal((frames, len(freqs))))
        decay = np.exp(-6.9078 * t_fr[:, None] / rt_f[None, :])
        build = 1 - np.exp(-t_fr / 0.025)
        spec *= decay * build[:, None]
        spec[:, freqs < 40] *= 0.2
        sig = np.zeros(frames * hop + nfft)
        for k in range(frames):
            sig[k * hop:k * hop + nfft] += np.fft.irfft(spec[k], nfft) * win
        tail = sig[:n]
        er_sig = np.zeros(n)
        for _ in range(14):
            d = pre + rng.uniform(0.002, er)
            g = rng.uniform(0.25, 0.7) * math.exp(-d / 0.08) * (1 if rng.random() > 0.3 else -1)
            k = int(d * SR)
            if k < n - 3:
                er_sig[k:k + 3] += g * np.array([0.25, 0.5, 0.25])
        tail_shift = np.zeros(n)
        k0 = int(pre * SR)
        tail_shift[k0:] = tail[:n - k0]
        tail_shift /= np.sqrt((tail_shift ** 2).sum()) + 1e-12
        er_sig /= np.sqrt((er_sig ** 2).sum()) + 1e-12
        ir[:, c] = 0.82 * tail_shift + 0.45 * er_sig
    ir /= np.sqrt((ir ** 2).sum(axis=0, keepdims=True)) + 1e-12
    return ir


def _fft_conv(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    n, L = len(x), len(h)
    size = 1 << int(math.ceil(math.log2(n + L)))
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(h, size), size)[:n + L - 1]


def concert_hall(dry: np.ndarray, wet: float = 0.3, hall: str = "medium", width: float = 1.0) -> np.ndarray:
    """``dry`` stereo (n, 2) in a hall; ``wet`` = share of reverberant energy in the mix (0..1)."""
    ir = hall_ir(hall)
    x = dry.astype(np.float64)
    rev = np.stack([_fft_conv(x[:, c], ir[:, c]) for c in range(2)], axis=1)
    if width != 1.0:
        mid = rev.mean(axis=1, keepdims=True)
        rev = mid + (rev - mid) * width
    out = np.zeros_like(rev)
    out[:len(x)] = x * math.sqrt(1 - wet)
    out += rev * math.sqrt(wet)
    return out.astype(np.float32)


def _biquad(x: np.ndarray, b, a) -> np.ndarray:
    from scipy.signal import lfilter
    return lfilter(b, a, x, axis=0).astype(np.float32)


def high_pass(x: np.ndarray, fc: float = 30.0) -> np.ndarray:
    from scipy.signal import butter
    b, a = butter(2, fc / (SR / 2), btype="high")
    return _biquad(x, b, a)


def shelf(x: np.ndarray, fc: float, gain_db: float, high: bool = True) -> np.ndarray:
    """RBJ shelving filter."""
    A = 10 ** (gain_db / 40)
    w = 2 * math.pi * fc / SR
    cw, sw = math.cos(w), math.sin(w)
    alpha = sw / 2 * math.sqrt(2)
    sa = 2 * math.sqrt(A) * alpha
    if high:
        b = [A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sa)]
        a = [(A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sa]
    else:
        b = [A * ((A + 1) - (A - 1) * cw + sa), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sa)]
        a = [(A + 1) + (A - 1) * cw + sa, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sa]
    return _biquad(x, np.array(b) / a[0], np.array(a) / a[0])


def peaking(x: np.ndarray, fc: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    A = 10 ** (gain_db / 40)
    w = 2 * math.pi * fc / SR
    alpha = math.sin(w) / (2 * q)
    b = [1 + alpha * A, -2 * math.cos(w), 1 - alpha * A]
    a = [1 + alpha / A, -2 * math.cos(w), 1 - alpha / A]
    return _biquad(x, np.array(b) / a[0], np.array(a) / a[0])


def limit(x: np.ndarray, ceiling_db: float = -1.0, release: float = 0.25, lookahead: float = 0.004) -> np.ndarray:
    c = 10 ** (ceiling_db / 20)
    peak = np.abs(x).max(axis=1)
    need = np.minimum(1.0, c / np.maximum(peak, 1e-9))
    la = max(1, int(lookahead * SR))
    from scipy.ndimage import minimum_filter1d
    need = minimum_filter1d(need, size=2 * la + 1, origin=0)
    g = np.empty_like(need)
    a = math.exp(-1.0 / (release * SR))
    cur = 1.0
    for i, v in enumerate(need):
        cur = v if v < cur else v + (cur - v) * a
        g[i] = cur
    return (x * g[:, None]).astype(np.float32)


def master(mix: np.ndarray, target_peak_db: float = -1.0, max_gain_reduction_db: float = 4.0) -> np.ndarray:
    x = high_pass(mix, 28.0)
    peak = float(np.abs(x).max()) or 1.0
    p = float(np.percentile(np.abs(x).max(axis=1), 99.95)) or peak
    gain = 10 ** (target_peak_db / 20) / p
    gain = min(gain, 10 ** ((target_peak_db + max_gain_reduction_db) / 20) / peak)
    x = x * gain
    x = limit(x, target_peak_db)
    nz = np.nonzero(np.abs(x).max(axis=1) > 10 ** (-70 / 20))[0]
    end = int(nz[-1]) + int(0.1 * SR) if len(nz) else len(x)
    x = x[:min(len(x), end)]
    k = min(len(x), int(0.4 * SR))
    x[-k:] *= np.linspace(1, 0, k, dtype=np.float32)[:, None] ** 2
    return x


PIANO_PROGRAMS = set(range(0, 8))
VIOLIN_PROGRAMS = {40, 110}


def render_performance(midi_path: str, wav_path: str, reverb: float = 0.3, hall: str = "medium",
                       soundfont: str = "", pan: Optional[Dict[int, float]] = None, report: Optional[Dict] = None) -> str:
    chans = read_midi(midi_path)
    length = max((n.off for c in chans.values() for n in c.notes), default=0.0)
    mix = np.zeros((int((length + 8.0) * SR), 2), np.float32)
    used = {}
    fallback = []
    piano = violin = None
    for num, ch in sorted(chans.items()):
        if not ch.notes:
            continue
        if ch.program in PIANO_PROGRAMS:
            piano = piano or Piano()
            y = piano.render(ch, length)
            y = shelf(y, 9000, -1.5)
            used[num] = "salamander-piano"
        elif ch.program in VIOLIN_PROGRAMS:
            violin = violin or Violin()
            yv = violin.render(ch, length)
            yv = peaking(yv, 3200, -1.5, 0.8)
            yv = shelf(yv, 8000, -3.0)
            p = (pan or {}).get(num, -0.08)
            gl, gr = math.cos((p + 1) * math.pi / 4), math.sin((p + 1) * math.pi / 4)
            y = np.stack([yv * gl * math.sqrt(2), yv * gr * math.sqrt(2)], axis=1)
            used[num] = "iowa-violin"
        else:
            fallback.append(num)
            continue
        m = min(len(mix), len(y))
        mix[:m] += y[:m]
    if fallback:
        sf_audio = _render_channels_soundfont(midi_path, fallback, soundfont)
        if sf_audio is not None:
            m = min(len(mix), len(sf_audio))
            mix[:m] += sf_audio[:m] * 0.5
            for c in fallback:
                used[c] = "soundfont"
    wet = concert_hall(mix, wet=reverb, hall=hall) if reverb > 0 else mix
    out = master(wet)
    write_wav16(wav_path, out)
    if report is not None:
        report.update({"engine": "samples", "channels": used, "seconds": round(len(out) / SR, 2), "hall": hall,
                       "reverb": reverb})
    return wav_path


def _render_channels_soundfont(midi_path: str, channels: Sequence[int], soundfont: str = "") -> Optional[np.ndarray]:
    try:
        import mido
        import tempfile
        from .audio import render_midi_soundfont
        mid = mido.MidiFile(midi_path)
        keep = set(channels)
        for tr in mid.tracks:
            carry = 0
            msgs = []
            for msg in tr:
                if hasattr(msg, "channel") and msg.channel not in keep:
                    carry += msg.time
                    continue
                msgs.append(msg.copy(time=msg.time + carry))
                carry = 0
            tr[:] = msgs
        with tempfile.TemporaryDirectory() as td:
            mp = os.path.join(td, "f.mid")
            wp = os.path.join(td, "f.wav")
            mid.save(mp)
            render_midi_soundfont(mp, wp, soundfont, sr=SR)
            x, _ = read_wav(wp)
        return x
    except Exception:
        return None


def available() -> Dict[str, bool]:
    return {"piano": os.path.exists(os.path.join(SALAMANDER, "SalamanderGrandPianoV3Retuned.sfz")),
            "violin": bool(glob.glob(os.path.join(IOWA_DIR, "Violin.arco.*.aif"))) or os.path.exists(IOWA_BANK)}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("midi")
    ap.add_argument("wav")
    ap.add_argument("--reverb", type=float, default=0.3)
    ap.add_argument("--hall", default="medium", choices=sorted(HALLS))
    ap.add_argument("--build-bank", action="store_true", help="(re)build the Iowa violin note bank first")
    a = ap.parse_args(argv)
    if a.build_bank:
        build_iowa_bank()
    rep: Dict = {}
    render_performance(a.midi, a.wav, reverb=a.reverb, hall=a.hall, report=rep)
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
