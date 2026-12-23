// Call Room's ears: turns raw microphone samples into the things a sales coach would hear.
// Everything here is plain signal processing, written from scratch. No libraries, no network.

export const RATE = 16000, HOP = 160, STEP = HOP / RATE; // one frame every 10 ms
const WIN = 400, FFT = 512, LONG = 1024;
const MELS = 26, CEPS = 13;
export const SPAN = 25; // the filler model looks 250 ms each way

// ---------- Maths ----------
const twiddles = new Map();
function fft(re, im) {
  const n = re.length;
  if (!twiddles.has(n)) twiddles.set(n, [0, 1].map((s) => Float64Array.from({ length: n / 2 }, (_, i) => s ? -Math.sin(2 * Math.PI * i / n) : Math.cos(2 * Math.PI * i / n))));
  const [cos, sin] = twiddles.get(n);
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let size = 2; size <= n; size *= 2) {
    const half = size / 2, skip = n / size;
    for (let s = 0; s < n; s += size) for (let k = 0; k < half; k++) {
      const c = cos[k * skip], d = sin[k * skip], a = s + k, b = a + half;
      const x = re[b] * c - im[b] * d, y = re[b] * d + im[b] * c;
      re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
    }
  }
}
const hann = (n) => Float64Array.from({ length: n }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n));
const shortWindow = hann(WIN), longWindow = hann(LONG);

// The autocorrelation of the window itself, used to correct the pitch search.
const windowEcho = (() => {
  const re = new Float64Array(LONG * 2), im = new Float64Array(LONG * 2);
  re.set(longWindow); fft(re, im);
  for (let i = 0; i < re.length; i++) { re[i] = re[i] ** 2 + im[i] ** 2; im[i] = 0; }
  fft(re, im);
  return re.map((v) => v / re[0]);
})();

// Triangular filters spaced the way ears hear pitch: narrow at the bottom, wide at the top.
const melFilters = (() => {
  const mel = (f) => 1127 * Math.log(1 + f / 700), inv = (m) => 700 * (Math.exp(m / 1127) - 1);
  const lo = mel(80), hi = mel(7600);
  const at = Array.from({ length: MELS + 2 }, (_, i) => inv(lo + (hi - lo) * i / (MELS + 1)) * FFT / RATE);
  return Array.from({ length: MELS }, (_, m) => {
    const bins = [];
    for (let b = Math.ceil(at[m]); b < at[m + 2]; b++) {
      bins.push([b, b < at[m + 1] ? (b - at[m]) / (at[m + 1] - at[m]) : (at[m + 2] - b) / (at[m + 2] - at[m + 1])]);
    }
    return bins;
  });
})();
const cosines = Array.from({ length: CEPS }, (_, c) => Float64Array.from({ length: MELS }, (_, m) => Math.cos(Math.PI * c * (m + 0.5) / MELS)));

// Microphones run at 44.1 or 48 kHz. This streams them down to 16 kHz with a low-pass filter.
export class Resampler {
  constructor(from) { this.ratio = from / RATE; this.pos = 0; this.tail = new Float32Array(0); this.reach = Math.ceil(8 * Math.max(1, this.ratio)); }
  push(input) {
    if (this.ratio === 1) return input;
    const all = new Float32Array(this.tail.length + input.length);
    all.set(this.tail); all.set(input, this.tail.length);
    const out = [], cut = 0.92 / Math.max(1, this.ratio), R = this.reach;
    let p = this.pos;
    for (; p + R < all.length; p += this.ratio) {
      const mid = Math.floor(p);
      let sum = 0, norm = 0;
      for (let i = Math.max(0, mid - R + 1); i <= mid + R; i++) {
        const x = i - p, a = Math.PI * x * cut;
        const w = (Math.abs(a) < 1e-9 ? 1 : Math.sin(a) / a) * (0.5 + 0.5 * Math.cos(Math.PI * x / (R + 1)));
        sum += all[i] * w; norm += w;
      }
      out.push(sum / norm);
    }
    const keep = Math.max(0, Math.floor(p) - R);
    this.tail = all.slice(keep); this.pos = p - keep;
    return Float32Array.from(out);
  }
}

// ---------- The listener ----------
// push() takes 16 kHz samples and returns finished frames. A frame describes 10 ms of sound.
export class Listener {
  constructor() {
    this.buffer = new Float32Array(0);
    this.frames = [];
    this.floor = null;           // how loud the room is, in dB
    this.level = null;           // how loud the speaker usually is, in dB
    this.mean = new Float64Array(CEPS);
    this.heard = 0;              // voiced frames so far, for learning this voice
    this.pitchMid = Math.log2(150);
  }

  push(samples) {
    const all = new Float32Array(this.buffer.length + samples.length);
    all.set(this.buffer); all.set(samples, this.buffer.length);
    const fresh = [];
    let s = 0;
    for (; s + LONG <= all.length; s += HOP) fresh.push(this.frame(all.subarray(s, s + LONG)));
    this.buffer = all.slice(s);
    this.frames.push(...fresh);
    return fresh;
  }

  frame(x) {
    // Loudness and mel spectrum from the middle 25 ms
    const re = new Float64Array(FFT), im = new Float64Array(FFT), start = (LONG - WIN) / 2;
    let power = 0;
    for (let i = 0; i < WIN; i++) {
      const v = x[start + i];
      power += v * v;
      re[i] = (v - 0.97 * x[start + i - 1]) * shortWindow[i];
    }
    const db = 10 * Math.log10(power / WIN + 1e-9);
    fft(re, im);
    const mel = new Float64Array(MELS);
    for (let m = 0; m < MELS; m++) {
      let e = 0;
      for (const [b, w] of melFilters[m]) e += w * (re[b] ** 2 + im[b] ** 2);
      mel[m] = Math.log(e + 1e-7);
    }
    let vowels = 0; // energy between about 330 Hz and 3 kHz, where vowels live
    for (let m = 5; m < 19; m++) vowels += mel[m];
    const ceps = cosines.map((row) => { let t = 0; for (let m = 0; m < MELS; m++) t += row[m] * mel[m]; return t / MELS; });

    // Pitch: a voiced sound repeats, so it matches a delayed copy of itself. Find the delay.
    const pr = new Float64Array(LONG * 2), pi = new Float64Array(LONG * 2);
    let dc = 0;
    for (let i = 0; i < LONG; i++) dc += x[i];
    for (let i = 0; i < LONG; i++) pr[i] = (x[i] - dc / LONG) * longWindow[i];
    fft(pr, pi);
    for (let i = 0; i < pr.length; i++) { pr[i] = pr[i] ** 2 + pi[i] ** 2; pi[i] = 0; }
    fft(pr, pi);
    let best = 0, lag = 0;
    if (pr[0] > 1e-9) for (let l = 40; l <= 229; l++) { // 70 to 400 Hz
      const r = pr[l] / pr[0] / windowEcho[l] - 0.0004 * l; // a small push toward higher pitch avoids octave slips
      if (r > best && pr[l] > pr[l - 1] && pr[l] >= pr[l + 1]) { best = r; lag = l; }
    }

    // Learn the room and the voice as they go.
    this.floor = this.floor === null ? db : db < this.floor ? this.floor + 0.2 * (db - this.floor) : this.floor + 0.012;
    const loud = db > this.floor + 9 && db > -65;
    if (this.level === null) this.level = this.floor + 25;
    if (loud) this.level += (db - this.level) * (db > this.level ? 0.02 : 0.004);
    const speech = loud && db > this.level - 26;
    const voiced = speech && best > 0.5;
    if (voiced) {
      this.heard++;
      const rate = 1 / Math.min(this.heard + 20, 3000);
      for (let c = 0; c < CEPS; c++) this.mean[c] += rate * (ceps[c] - this.mean[c]);
      this.pitchMid += rate * (Math.log2(RATE / lag) - this.pitchMid);
    }
    return {
      db, rel: db - this.level, speech, voiced, clarity: Math.min(1, best),
      pitch: voiced ? RATE / lag : 0,
      tone: voiced ? 12 * (Math.log2(RATE / lag) - this.pitchMid) : 0, // semitones from this speaker's usual
      ceps: ceps.map((v, c) => v - this.mean[c]),
      mel, loud: vowels / 14,
    };
  }
}

// ---------- What the filler model sees ----------
// "Um" and "uh" are long, steady vowels with a flat pitch. These 164 numbers describe that:
// 47 summaries of the last half second, then nine snapshots of the sound itself.
export function describe(frames, t) {
  const from = t - 12, to = t + 12, out = [];
  if (t - SPAN < 0 || t + SPAN >= frames.length) return null;
  const n = to - from + 1;
  for (let c = 1; c < CEPS; c++) {
    let mean = 0, sq = 0, a = 0, b = 0;
    for (let i = from; i <= to; i++) { const v = frames[i].ceps[c]; mean += v; sq += v * v; if (i < t) a += v; else if (i > t) b += v; }
    mean /= n;
    out.push(mean, Math.sqrt(Math.max(0, sq / n - mean * mean)), (b - a) / 12);
  }
  let rel = 0, relSq = 0, clear = 0, flux = 0, voiced = 0, tone = 0, toneSq = 0, first = null, last = 0;
  for (let i = from; i <= to; i++) {
    const f = frames[i];
    rel += f.rel; relSq += f.rel ** 2; clear += f.clarity;
    let d = 0;
    for (let c = 1; c < 8; c++) d += (f.ceps[c] - frames[i - 1].ceps[c]) ** 2;
    flux += Math.sqrt(d);
    if (f.voiced) { voiced++; tone += f.tone; toneSq += f.tone ** 2; first ??= f.tone; last = f.tone; }
  }
  rel /= n;
  const v = Math.max(1, voiced), tm = tone / v;
  let before = 0, after = 0;
  for (let i = 13; i <= SPAN; i++) { before += frames[t - i].speech; after += frames[t + i].speech; }
  out.push(Math.max(-30, rel) / 10, Math.sqrt(Math.max(0, relSq / n - rel * rel)) / 5, clear / n, flux / n, voiced / n,
    Math.max(-12, Math.min(12, tm)) / 5, Math.min(6, Math.sqrt(Math.max(0, toneSq / v - tm * tm))) / 2,
    Math.max(-8, Math.min(8, last - (first ?? 0))) / 4, before / 13, after / 13, frames[t].mel[0] / 5);
  for (let i = t - 24; i <= t + 24; i += 6) for (let c = 0; c < CEPS; c++) out.push(c ? frames[i].ceps[c] : Math.max(-30, frames[i].rel) / 10);
  return out;
}
