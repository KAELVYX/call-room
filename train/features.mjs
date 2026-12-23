// Step 2. Run the browser's own listening code over the audio, so training sees what the page sees.
// Usage: node train/features.mjs train 0 4   (part 0 of 4; run the parts side by side)
import fs from 'node:fs';
import { Listener, describe, HOP } from '../listen.js';

const [split, part, parts] = [process.argv[2], +process.argv[3], +process.argv[4]];
const index = JSON.parse(fs.readFileSync(`data/${split}.json`)), audio = fs.openSync(`data/${split}.pcm`);
const groups = Map.groupBy(index.map((r, i) => ({ ...r, i })), (r) => r.meeting + r.speaker);
const where = [], out = fs.openSync(`data/x_${split}_${part}.f32`, 'w');
let g = 0;
for (const clips of groups.values()) {
  if (g++ % parts !== part) continue;
  const listener = new Listener(), spans = [];
  let position = 0;
  for (const r of clips) {
    const bytes = Buffer.alloc(r.samples * 4);
    fs.readSync(audio, bytes, 0, bytes.length, r.offset);
    listener.push(new Float32Array(bytes.buffer, bytes.byteOffset, r.samples));
    spans.push([r.i, Math.round(position / HOP), Math.round((position + r.samples) / HOP)]);
    position += r.samples;
  }
  const { frames } = listener;
  for (const [i, from, to] of spans) {
    const rows = [];
    for (let t = from + (from & 1); t < Math.min(to, frames.length); t += 2) {
      const seen = frames[t].voiced && describe(frames, t);
      if (seen) { rows.push(...seen); where.push(i, t - from); }
    }
    if (rows.length) fs.writeSync(out, Buffer.from(new Float32Array(rows).buffer));
  }
}
fs.writeFileSync(`data/w_${split}_${part}.i32`, Buffer.from(new Int32Array(where).buffer));
console.log(split, part, where.length / 2, 'moments');
