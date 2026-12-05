"""Original background track for the pitch film, synthesized from scratch (no samples, no licences needed).
A-minor ambient electronic at 96 bpm: pad + arpeggio, then sub bass, then soft drums; outro without drums.
usage: python3 showcase/film/make_music.py [seconds]  ->  showcase/film/music.wav"""
import sys, os, wave
import numpy as np
from scipy.signal import fftconvolve

SR = 44100; DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 170.0
BPM = 96; BEAT = 60 / BPM; BAR = 4 * BEAT
N = int(SR * DUR); t = np.arange(N) / SR
rng = np.random.default_rng(7)
mid = lambda m: 440.0 * 2 ** ((m - 69) / 12)
# progression (2 bars each): Am, F, C, G ; MIDI voicings
CH = [[57, 60, 64, 69], [53, 57, 60, 65], [48, 55, 60, 64], [55, 59, 62, 67]]
ROOT = [45, 41, 48, 43]
chord_at = lambda sec: int(sec // (2 * BAR)) % 4
L = np.zeros(N); R = np.zeros(N)


def env_section(a, b, fade=4.0):
    """0..1 gain that is on between a and b seconds with fades."""
    g = np.clip((t - a) / fade, 0, 1) * np.clip((b - t) / fade, 0, 1)
    return g


# ---- pad: additive soft saw, detuned, per-chord crossfaded
pad = np.zeros(N); padR = np.zeros(N)
seg = 2 * BAR
for k in range(int(DUR / seg) + 2):
    s0 = k * seg; ch = CH[k % 4]
    a, b = int(max(0, (s0 - 0.6)) * SR), int(min(DUR, s0 + seg + 0.6) * SR)
    if a >= N: break
    tt = t[a:b] - s0
    e = np.clip((tt + 0.6) / 1.2, 0, 1) * np.clip((seg + 0.6 - tt) / 1.2, 0, 1)
    for m in ch:
        for det, side in [(-0.07, 0), (0.07, 1)]:
            f = mid(m) * 2 ** (det / 12)
            w = sum(np.sin(2 * np.pi * f * h * t[a:b] + h) / h ** 1.6 for h in range(1, 6))
            (pad if side == 0 else padR)[a:b] += 0.05 * e * w
lfo = 0.75 + 0.25 * np.sin(2 * np.pi * t / 9)
L += pad * lfo; R += padR * lfo

# ---- arpeggio: 8th-note plucks over the chord, two octaves, ping-pong delay
arp = np.zeros(N); step = BEAT / 2; pattern = [0, 1, 2, 3, 2, 1, 3, 2]
arp_gain = env_section(6, DUR - 6, 8) * (0.6 + 0.4 * env_section(40, DUR - 22, 10))
for i in range(int(DUR / step)):
    s0 = i * step; ch = CH[chord_at(s0)]; m = ch[pattern[i % 8]] + (12 if (i // 8) % 2 else 0)
    a = int(s0 * SR); b = min(N, a + int(0.5 * SR))
    tt = t[a:b] - s0; f = mid(m)
    arp[a:b] += (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)) * np.exp(-tt / 0.16) * 0.09
arp *= arp_gain
d = int(0.75 * BEAT * SR)
arpL = arp.copy(); arpR = np.zeros(N); arpR[d:] += 0.45 * arp[:-d]; arpL[2 * d:] += 0.25 * arp[:-2 * d]
L += arpL; R += arpR + 0.6 * arp

# ---- sub bass: root on each beat, from 20 s
bass = np.zeros(N)
for i in range(int(DUR / BEAT)):
    s0 = i * BEAT; f = mid(ROOT[chord_at(s0)] - 12)
    a = int(s0 * SR); b = min(N, a + int(BEAT * SR)); tt = t[a:b] - s0
    bass[a:b] += np.sin(2 * np.pi * f * tt) * np.clip(tt / 0.02, 0, 1) * np.exp(-tt / 0.45) * 0.22
bass *= env_section(20, DUR - 14, 6); L += bass; R += bass

# ---- drums: soft kick on beats, hats on off-beats, 40 s .. DUR-24 s
dr = env_section(40, DUR - 24, 3)
kick = np.zeros(N); hat = np.zeros(N)
for i in range(int(DUR / BEAT)):
    s0 = i * BEAT; a = int(s0 * SR); b = min(N, a + int(0.35 * SR)); tt = t[a:b] - s0
    ph = 2 * np.pi * np.cumsum(45 + 75 * np.exp(-tt / 0.03)) / SR
    kick[a:b] += np.sin(ph) * np.exp(-tt / 0.12) * 0.35
    a2 = int((s0 + BEAT / 2) * SR); b2 = min(N, a2 + int(0.06 * SR))
    if a2 < N:
        nz = np.diff(rng.standard_normal(b2 - a2 + 1)); hat[a2:b2] += nz * np.exp(-(t[a2:b2] - s0 - BEAT / 2) / 0.015) * 0.035
L += (kick + hat) * dr; R += (kick + 0.8 * hat) * dr

# ---- reverb (exponential noise tail) and master
ir_n = int(2.2 * SR); ir = rng.standard_normal(ir_n) * np.exp(-np.arange(ir_n) / SR / 0.55); ir /= np.abs(ir).sum() / 6
L = L + 0.35 * fftconvolve(L, ir)[:N]; R = R + 0.35 * fftconvolve(R, ir[::-1].copy())[:N]
master = np.clip(t / 2.0, 0, 1) * np.clip((DUR - t) / 5.0, 0, 1)
X = np.stack([L, R], 1) * master[:, None]
X = np.tanh(1.2 * X / np.abs(X).max()) * 0.85
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "music.wav")
with wave.open(out, "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((X * 32767).astype(np.int16).tobytes())
print("wrote", out, f"{DUR:.1f}s")
