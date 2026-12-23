// Step 4. Run the finished coach on real recordings, exactly as the page does, and score it.
// node train/evaluate.mjs test 300    scores up to 5 minutes from each test speaker
// node train/evaluate.mjs people 150  writes data/bands.json, the "how people compare" bands
import fs from 'node:fs';
import { Coach } from '../coach.js';

const split = process.argv[2], most = +process.argv[3];
const index = JSON.parse(fs.readFileSync(`data/${split}.json`)), audio = fs.openSync(`data/${split}.pcm`);
const people = [];
for (const [speaker, clips] of Map.groupBy(index, (r) => r.speaker)) {
  const coach = new Coach(), spans = [];
  let seconds = 0;
  for (const r of clips) {
    const words = r.text.split(' ').length;
    if (words < 5) continue; // "yeah" and "okay" are not pitches
    if (seconds + r.samples / 16000 > most) break;
    const bytes = Buffer.alloc(r.samples * 4);
    fs.readSync(audio, bytes, 0, bytes.length, r.offset);
    spans.push([seconds, seconds += r.samples / 16000, r.fillers, words]);
    coach.push(new Float32Array(bytes.buffer, bytes.byteOffset, r.samples));
  }
  if (seconds < 30) continue; // too little to judge
  coach.finish();
  const report = coach.report(), sum = (i) => spans.reduce((s, x) => s + x[i], 0);
  // A filler counts as right when the same clip's transcript has one for it to match.
  const right = spans.reduce((s, [a, b, said]) => s + Math.min(said, coach.fillers.filter((f) => (f.from + f.to) / 2 >= a && (f.from + f.to) / 2 < b).length), 0);
  people.push({ speaker, seconds, right, said: sum(2), heard: coach.fillers.length, spoken: sum(3), ...report });
}
const total = (k) => people.reduce((s, p) => s + p[k], 0);
const middle = (list) => { const s = list.sort((a, b) => a - b); return (s[(s.length - 1) >> 1] + s[s.length >> 1]) / 2; };
console.log(`${people.length} people, ${Math.round(total('seconds') / 60)} minutes, ${total('said')} fillers in the transcripts, ${total('heard')} heard`);
console.log(`right when it says filler: ${(total('right') / total('heard') * 100).toFixed(0)}%`);
console.log(`fillers it catches: ${(total('right') / total('said') * 100).toFixed(0)}%`);
console.log(`word count, typical error per person: ${(middle(people.map((p) => Math.abs(p.words - p.spoken) / p.spoken)) * 100).toFixed(0)}%`);
if (split === 'people') {
  const bands = {};
  for (const k of ['pace', 'rate', 'tone']) {
    const v = people.map((p) => p[k]).filter((x) => x !== null).sort((a, b) => a - b);
    bands[k] = [0.1, 0.25, 0.5, 0.75, 0.9].map((q) => +v[Math.round(q * (v.length - 1))].toFixed(1));
  }
  fs.writeFileSync('data/bands.json', JSON.stringify(bands));
}
