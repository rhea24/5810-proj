"""Tiny dependency-free synthesizer: Score to WAV."""
from __future__ import annotations

import math
import os
import wave
from typing import Tuple

import numpy as np

from .midi import Score, render_part


def _family(program: int) -> str:
    if program < 8:
        return "piano"
    if program < 16:
        return "mallet"
    if program < 24:
        return "organ"
    if program < 32:
        return "guitar"
    if program < 40:
        return "bass"
    if program < 48:
        return "strings"
    if program < 56:
        return "ensemble"
    if program < 64:
        return "brass"
    if program < 72:
        return "reed"
    if program < 80:
        return "pipe"
    return "synth"


TIMBRES = {
    "piano":    ([1.0, 0.5, 0.3, 0.2, 0.1, 0.05], 0.005, 0.6, 0.25, 0.25),
    "mallet":   ([1.0, 0.1, 0.4, 0.05, 0.02], 0.002, 0.5, 0.0, 0.2),
    "organ":    ([1.0, 0.6, 0.4, 0.3, 0.2, 0.1], 0.02, 0.05, 0.9, 0.08),
    "guitar":   ([1.0, 0.6, 0.35, 0.2, 0.1], 0.004, 0.8, 0.2, 0.2),
    "bass":     ([1.0, 0.5, 0.2, 0.1], 0.01, 0.5, 0.4, 0.15),
    "strings":  ([1.0, 0.55, 0.4, 0.3, 0.2, 0.15, 0.1], 0.08, 0.2, 0.8, 0.2),
    "ensemble": ([1.0, 0.5, 0.35, 0.25, 0.15, 0.1], 0.12, 0.2, 0.85, 0.25),
    "brass":    ([1.0, 0.8, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1], 0.04, 0.15, 0.8, 0.12),
    "reed":     ([1.0, 0.2, 0.6, 0.15, 0.3, 0.1, 0.1], 0.05, 0.1, 0.85, 0.1),
    "pipe":     ([1.0, 0.25, 0.1, 0.05], 0.06, 0.1, 0.9, 0.12),
    "synth":    ([1.0, 0.7, 0.5, 0.3, 0.2], 0.01, 0.2, 0.7, 0.15),
}


def _adsr(n: int, sr: int, a: float, d: float, s: float, r: float) -> np.ndarray:
    na, nd, nr = int(a * sr), int(d * sr), int(r * sr)
    env = np.ones(n, dtype=np.float32) * s
    if na > 0:
        env[:na] = np.linspace(0, 1, min(na, n), dtype=np.float32)
    if nd > 0 and na < n:
        seg = min(nd, n - na)
        env[na:na + seg] = np.linspace(1, s, seg, dtype=np.float32)
    if nr > 0:
        seg = min(nr, n)
        env[n - seg:] *= np.linspace(1, 0, seg, dtype=np.float32)
    return env


def render_score(score: Score, sr: int = 22050, max_seconds: float = 300.0) -> np.ndarray:
    beat = 60.0 / max(score.tempo, 1)
    total_len = 0.0
    rendered = []
    for part in score.parts:
        notes, _, length = render_part(part.events)
        rendered.append((part, notes))
        total_len = max(total_len, float(length) * beat + 1.0)
    total_len = min(total_len, max_seconds)
    out = np.zeros(int(total_len * sr) + sr, dtype=np.float32)
    for part, notes in rendered:
        harm, a, d, s, r = TIMBRES[_family(part.program)]
        for n in notes:
            start = float(n.start) * beat
            dur = float(n.duration) * beat * (0.5 if n.staccato else 0.95)
            if start > total_len:
                break
            midi = n.midi + (0 if part.is_percussion else part.transpose)
            f0 = 440.0 * 2 ** ((midi - 69) / 12.0)
            length = int((dur + r) * sr)
            if length <= 0:
                continue
            t = np.arange(length, dtype=np.float32) / sr
            vel = n.velocity / 127.0
            bright = 0.5 + 0.5 * vel
            sig = np.zeros(length, dtype=np.float32)
            for k, amp in enumerate(harm, start=1):
                if f0 * k > sr / 2:
                    break
                sig += (amp * (bright ** (k - 1))) * np.sin(2 * math.pi * f0 * k * t)
            sig *= _adsr(length, sr, a, d, s, r) * (0.15 + 0.6 * vel ** 1.5)
            i0 = int(start * sr)
            i1 = min(len(out), i0 + length)
            out[i0:i1] += sig[: i1 - i0]
    peak = float(np.abs(out).max()) if out.size else 1.0
    if peak > 0:
        out = out / peak * 0.9
    return out


def write_wav(samples: np.ndarray, path: str, sr: int = 22050) -> str:
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1 if pcm.ndim == 1 else int(pcm.shape[1]))
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(pcm).tobytes())
    return path


REVERB_RT60 = 1.8          # seconds to -60 dB
REVERB_PREDELAY_MS = 20.0
REVERB_LOWPASS_HZ = 2000.0
REVERB_PEAK_DBFS = -1.0


def _one_pole_lowpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    n = x.shape[0]
    a = 1.0 - math.exp(-2.0 * math.pi * cutoff_hz / sr)
    size = 1 << int(math.ceil(math.log2(max(2, 2 * n))))
    w = 2.0 * math.pi * np.arange(size // 2 + 1) / size
    h = a / (1.0 - (1.0 - a) * np.exp(-1j * w))
    y = np.fft.irfft(np.fft.rfft(x, size, axis=0) * h[:, None], size, axis=0)
    return y[:n]


def hall_impulse_response(sr: int, rt60: float = REVERB_RT60, predelay_ms: float = REVERB_PREDELAY_MS,
                          lowpass_hz: float = REVERB_LOWPASS_HZ, seed: int = 20361) -> np.ndarray:
    """Synthetic stereo hall, shape (length, 2); each channel has unit energy, so the wet share is a crossfade."""
    rng = np.random.default_rng(seed)
    n = int(rt60 * sr)
    t = np.arange(n) / sr
    env = np.exp(-6.9078 * t / rt60)  # 20 * log10(e^-6.9078) = -60 dB
    tail = _one_pole_lowpass(rng.standard_normal((n, 2)) * env[:, None], sr, lowpass_hz)
    pre = np.zeros((int(predelay_ms * 1e-3 * sr), 2))
    ir = np.concatenate([pre, tail], axis=0)
    ir /= np.sqrt((ir ** 2).sum(axis=0, keepdims=True)) + 1e-12
    return ir


def _fft_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    n, L = int(x.shape[0]), int(h.shape[0])
    out = np.zeros(n + L - 1, dtype=np.float32)
    size = 1 << int(math.ceil(math.log2(max(2 * L, 1 << 15))))
    block = size - L + 1
    H = np.fft.rfft(h.astype(np.float64), size)
    for s in range(0, n, block):
        seg = x[s:s + block].astype(np.float64)
        y = np.fft.irfft(np.fft.rfft(seg, size) * H, size)[:len(seg) + L - 1]
        out[s:s + len(y)] += y.astype(np.float32)
    return out


def hall_reverb(audio: np.ndarray, sr: int, wet: float = 0.25, rt60: float = REVERB_RT60,
                predelay_ms: float = REVERB_PREDELAY_MS, lowpass_hz: float = REVERB_LOWPASS_HZ,
                peak_dbfs: float = REVERB_PEAK_DBFS) -> np.ndarray:
    """Concert-hall reverb: ``wet`` in 0..1 is the room's share, the result is float32 stereo (n + tail, 2)."""
    if wet <= 0:
        return audio
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    wet = min(1.0, float(wet))
    ir = hall_impulse_response(sr, rt60, predelay_ms, lowpass_hz)
    out = np.stack([_fft_convolve(x[:, c], ir[:, c]) for c in range(2)], axis=1) * np.float32(wet)
    out[:x.shape[0]] += np.float32(1.0 - wet) * x
    peak = float(np.abs(out).max()) if out.size else 0.0
    if peak > 0:
        out *= np.float32(10 ** (peak_dbfs / 20.0) / peak)
    return out.astype(np.float32)


def score_to_wav(score: Score, path: str, sr: int = 22050) -> str:
    return write_wav(render_score(score, sr), path, sr)


DEFAULT_SOUNDFONTS = [
    "assets/soundfonts/FluidR3_GM.sf2",
    "assets/soundfonts/FluidR3GM.sf2",
    "assets/soundfonts/fluid-soundfont-3.1/FluidR3_GM.sf2",
]


def find_soundfont(path: str = "") -> str:
    import glob
    if path and os.path.exists(path):
        return path
    for p in DEFAULT_SOUNDFONTS:
        if os.path.exists(p):
            return p
    hits = glob.glob("assets/soundfonts/**/*.sf2", recursive=True)
    return hits[0] if hits else ""


def render_midi_soundfont(midi_path: str, wav_path: str, soundfont: str = "", sr: int = 44100,
                          gain_db: float = -6.0, tail_seconds: float = 1.5, reverb: float = 0.0) -> str:
    try:
        import tinysoundfont
    except ImportError as e:
        raise RuntimeError("tinysoundfont is not installed") from e
    sf = find_soundfont(soundfont)
    if not sf:
        raise RuntimeError("no SoundFont (.sf2) found under assets/soundfonts")
    synth = tinysoundfont.Synth(gain=gain_db, samplerate=sr)
    synth.sfload(sf)
    seq = tinysoundfont.Sequencer(synth)
    seq.midi_load(midi_path)
    chunks = []
    block = 4096
    quiet_blocks = 0
    max_blocks = int(sr * 600 / block)
    for _ in range(max_blocks):
        buf = synth.generate(block)
        arr = np.frombuffer(bytes(buf), dtype=np.float32).reshape(-1, 2)
        chunks.append(arr.copy())
        if seq.is_empty():
            if float(np.abs(arr).max()) < 1e-4:
                quiet_blocks += 1
            else:
                quiet_blocks = 0
            if quiet_blocks * block >= sr * tail_seconds:
                break
    audio = np.concatenate(chunks, axis=0) if chunks else np.zeros((1, 2), np.float32)
    if reverb > 0:
        audio = hall_reverb(audio, sr, wet=reverb)
    else:
        peak = float(np.abs(audio).max()) if audio.size else 1.0
        if peak > 0.98:
            audio = audio / peak * 0.98
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return wav_path


def render_best(score: Score, midi_path: str, wav_path: str, soundfont: str = "", reverb: float = 0.0) -> Tuple[str, str]:
    """Render with the SoundFont when possible, else the built-in synth; returns (wav_path, engine)."""
    try:
        render_midi_soundfont(midi_path, wav_path, soundfont, reverb=reverb)
        return wav_path, "soundfont"
    except Exception:
        sr = 22050
        samples = render_score(score, sr)
        if reverb > 0:
            samples = hall_reverb(samples, sr, wet=reverb)
        write_wav(samples, wav_path, sr)
        return wav_path, "builtin"
