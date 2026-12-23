// Call Room's judgement: takes what listen.js hears and finds pace, pauses, tone and filler words.
import { Listener, describe, STEP, SPAN } from './listen.js';
import { MODEL } from './model.js';

export const PAUSE = 0.5; // seconds of silence that count as a pause

// ---------- The filler model: a small neural network ----------
const unpack = (text, scale) => Float32Array.from(atob(text), (c) => ((c.charCodeAt(0) << 24) >> 24) * scale);
const W1 = unpack(MODEL.w1, MODEL.s1), W2 = unpack(MODEL.w2, MODEL.s2);
const IN = MODEL.mean.length, HIDDEN = W2.length;

export function fillerChance(x) {
  let out = MODEL.b2;
  for (let h = 0; h < HIDDEN; h++) {
    let sum = MODEL.b1[h];
    for (let i = 0; i < IN; i++) sum += W1[h * IN + i] * (x[i] - MODEL.mean[i]) / MODEL.sd[i];
    if (sum > 0) out += W2[h] * sum;
  }
  return 1 / (1 + Math.exp(-out));
}

// ---------- Syllable beats ----------
// Each syllable is a small hill of loudness on a voiced sound, with a real dip before it.
export function beats(frames, dip = 0.35) {
  const n = frames.length, smooth = new Float64Array(n), found = [];
  for (let i = 0; i < n; i++) {
    let sum = 0, count = 0;
    for (let j = Math.max(0, i - 3); j <= Math.min(n - 1, i + 3); j++) { sum += frames[j].loud; count++; }
    smooth[i] = sum / count;
  }
  let peak = -1, low = Infinity;
  for (let i = 1; i < n - 1; i++) {
    low = Math.min(low, smooth[i]);
    if (smooth[i] < smooth[i - 1] || smooth[i] < smooth[i + 1] || !frames[i].voiced) continue;
    if (peak < 0 || smooth[peak] - low > dip) {
      if (smooth[i] - low > dip) { found.push(i); peak = i; low = smooth[i]; }
    } else if (smooth[i] > smooth[peak]) { found[found.length - 1] = i; peak = i; low = smooth[i]; }
  }
  return found;
}

// ---------- The coach ----------
export class Coach {
  constructor() { this.listener = new Listener(); this.chance = []; this.fillers = []; this.at = 0; }
  get frames() { return this.listener.frames; }
  get seconds() { return this.frames.length * STEP; }

  // Feed 16 kHz samples. Returns any filler words found since the last call.
  push(samples) {
    this.listener.push(samples);
    const { frames, chance } = this, news = [];
    for (let t = chance.length * 2; t + SPAN < frames.length; t += 2) {
      const seen = frames[t].voiced ? describe(frames, t) : null;
      chance.push(seen ? fillerChance(seen) : 0);
    }
    // A filler is a peak: the highest chance within 300 ms either side, averaged over 100 ms.
    const mean = (i) => (i < 2 ? 0 : (chance[i - 2] + chance[i - 1] + chance[i] + chance[i + 1] + chance[i + 2]) / 5);
    for (; this.at + 18 < chance.length; this.at++) {
      const here = mean(this.at);
      if (here < MODEL.threshold) continue;
      let top = true;
      for (let j = Math.max(0, this.at - 15); j <= this.at + 15 && top; j++) top = j < this.at ? mean(j) < here : mean(j) <= here;
      if (!top) continue;
      let a = this.at, b = this.at;
      while (a > 0 && chance[a - 1] > 0.25 && this.at - a < 25) a--;
      while (b < chance.length - 1 && chance[b + 1] > 0.25 && b - this.at < 25) b++;
      const filler = { from: a * 2 * STEP, to: (b + 1) * 2 * STEP, chance: here };
      const before = this.fillers.at(-1);
      if (before && filler.from < before.to + 0.05) { before.to = Math.max(before.to, filler.to); continue; } // one long um, not two
      this.fillers.push(filler); news.push(filler);
    }
    return news;
  }

  finish() { return this.push(new Float32Array(16000 * 0.8)); }

  // Everything a coach would write down.
  report(upTo = this.frames.length) {
    const frames = this.frames.slice(0, upTo), pauses = [];
    let first = -1, last = -1, run = 0, spoken = 0;
    // Silence is anything well below this voice, judged against how quiet this room gets.
    const sorted = (list) => list.map((f) => f.db).sort((a, b) => a - b);
    const all = sorted(frames), own = sorted(frames.filter((f) => f.voiced));
    const quietest = all[Math.floor(all.length * 0.05)], usual = own[Math.floor(own.length * 0.8)];
    const line = usual - Math.max(12, 0.55 * (usual - quietest));
    // Clicks shorter than 60 ms are not speech.
    for (let i = 0; i < frames.length; i++) {
      if (!(frames[i].db > line)) { run = 0; continue; }
      if (++run < 6) continue;
      const start = i - 5;
      if (first < 0) first = start;
      else if ((start - last - 1) * STEP >= PAUSE) pauses.push({ from: (last + 1) * STEP, to: start * STEP });
      last = i;
    }
    if (first < 0) return { talking: 0, pauses, words: 0, pace: null, tone: null, fillers: 0, rate: null };
    const quiet = pauses.reduce((s, p) => s + p.to - p.from, 0);
    const talking = (last - first + 1) * STEP - quiet;
    const words = beats(frames).length * MODEL.wordsPerBeat;
    const tones = frames.filter((f) => f.voiced).map((f) => f.tone).sort((a, b) => a - b);
    // Spread of the middle 80% of pitch, in semitones. The ends are dropped because they are often errors.
    if (tones.length > 50) spoken = tones[Math.floor(tones.length * 0.9)] - tones[Math.floor(tones.length * 0.1)];
    return {
      talking, pauses, words, first: first * STEP, last: last * STEP,
      pace: talking > 3 ? words / talking * 60 : null,
      tone: talking > 3 ? spoken : null,
      fillers: this.fillers.length,
      rate: talking > 10 ? this.fillers.length / talking * 60 : null,
    };
  }
}
