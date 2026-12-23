// node check.mjs : checks the listening code on sounds whose answers are known exactly.
import assert from 'node:assert/strict';
import { Listener, Resampler, RATE } from './listen.js';
import { Coach } from './coach.js';

// A buzz with a chosen pitch and loudness at every moment, a rough stand-in for a voice.
let seed = 1;
const noise = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.0006;
function buzz(seconds, rate, pitch, loud) {
  const out = new Float32Array(Math.round(seconds * rate));
  let phase = 0;
  for (let i = 0; i < out.length; i++) {
    const t = i / rate;
    phase += 2 * Math.PI * pitch(t) / rate;
    let v = 0;
    for (let h = 1; h <= 20 && h * pitch(t) < 3800; h++) v += Math.sin(h * phase) / h;
    out[i] = 0.12 * v * loud(t) + noise();
  }
  return out;
}

for (const rate of [16000, 44100, 48000]) for (const hz of [90, 140, 230]) {
  const listener = new Listener();
  // Half a second of sound, a quarter of silence: a sound that never stops is treated as room noise.
  listener.push(new Resampler(rate).push(buzz(3, rate, () => hz, (t) => (t % 0.75 < 0.5 ? 1 : 0))));
  const heard = listener.frames.filter((f) => f.voiced).map((f) => f.pitch).sort((a, b) => a - b);
  const middle = heard[heard.length >> 1];
  assert(heard.length > 120 && Math.abs(middle / hz - 1) < 0.01, `${hz} Hz heard as ${middle}`);
}
console.log('Pitch is right to within 1% from 16, 44.1 and 48 kHz microphones');

// Four syllables a second, with silence from 4 to 5.2 s and from 8 to 8.8 s.
const talking = (t) => !(t >= 4 && t < 5.2) && !(t >= 8 && t < 8.8) && t < 12;
const speech = buzz(13, RATE, (t) => 130 + 25 * Math.sin(t * 2), (t) => (talking(t) ? 0.04 + 0.96 * Math.sin(Math.PI * 4 * t) ** 2 : 0));
const whole = new Coach();
whole.push(speech); whole.finish();
const report = whole.report();
assert.equal(report.pauses.length, 2);
const gaps = report.pauses.map((p) => p.to - p.from);
assert(Math.abs(gaps[0] - 1.2) < 0.2 && Math.abs(gaps[1] - 0.8) < 0.2, String(gaps));
console.log(`Two pauses found, ${gaps.map((g) => g.toFixed(2)).join(' and ')} seconds (made as 1.2 and 0.8)`);

// The answer must not depend on how the microphone chops up the sound.
const pieces = new Coach();
for (let i = 0; i < speech.length; i += 743) pieces.push(speech.slice(i, i + 743));
pieces.finish();
assert.deepEqual(pieces.fillers, whole.fillers);
assert.equal(pieces.report().words, report.words);
console.log('Same result live and all at once');

const silent = new Coach();
silent.push(new Float32Array(RATE * 3)); silent.finish();
assert.equal(silent.report().talking, 0);
console.log('Silence is silence\n\nAll checks passed.');
