import { Resampler, RATE, STEP } from './listen.js';
import { Coach } from './coach.js';
import { PEOPLE } from './model.js';

const $ = (id) => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const LIMIT = 180;      // seconds in one take
const VIEW = 7;         // seconds on screen while you talk
const KENNEDY = 'https://cdn.jsdelivr.net/gh/ggml-org/whisper.cpp@v1.7.4/samples/jfk.wav';
const PROMPTS = [
  'Pitch the last thing you bought, in 30 seconds.',
  'You have 20 seconds before they hang up. Say who you are and why you called.',
  'They said "just send me an email". Answer them out loud.',
  'Explain what you do to someone who has never heard of your industry.',
  'They said "we already have someone for that". Keep them on the line.',
];
const time = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const count = (n, one, many = one + 's') => `${n} ${n === 1 ? one : many}`;

let coach, audio, stopSource = () => {}, phase = 'ready';
let voice = [];          // every 16 kHz sample of the take, kept in memory for replay
let summary = null, playing = null, prompt = 0;
let view = { from: 0, to: VIEW }, zoom = null;

function setPhase(p) { phase = document.body.dataset.phase = p; }
function say(title, lead) { $('title').textContent = title; $('lead').textContent = lead; }
function buttons(...list) {
  $('controls').replaceChildren(...list.map(([text, act, kind = '']) => {
    const b = document.createElement('button');
    b.textContent = text; b.className = kind; b.onclick = act;
    return b;
  }));
}

// ---------- The voice line ----------
const canvas = $('voice'), pen = canvas.getContext('2d');
const INK = '#171200', UM = '#d3122e', LINE = '#d9ae00', PAGE = '#ffd21c';
let W = 0, H = 0;
new ResizeObserver(() => {
  const r = canvas.getBoundingClientRect(), d = Math.min(devicePixelRatio, 2);
  W = r.width; H = r.height; canvas.width = W * d; canvas.height = H * d;
  pen.setTransform(d, 0, 0, d, 0, 0); draw();
}).observe(canvas);

// Before you speak, the page draws a voice of its own so you can see what to expect.
function ghost(now) {
  const t = now / 1000, mid = H * 0.52;
  pen.fillStyle = INK;
  pen.beginPath();
  const edge = [];
  for (let x = -10; x <= W + 10; x += 4) {
    const s = x / 105 - t * 0.9, word = Math.max(0, Math.sin(s * 1.3) + 0.55 * Math.sin(s * 3.1 + 1)) * Math.max(0, Math.sin(s * 0.42 + 2) + 0.5);
    const y = mid - Math.sin(s * 0.8) * H * 0.16 - Math.sin(s * 2.1) * H * 0.05, w = 1.5 + word * H * 0.1;
    edge.push([x, y, w]);
  }
  edge.forEach(([x, y, w]) => pen.lineTo(x, y - w)); edge.reverse().forEach(([x, y, w]) => pen.lineTo(x, y + w));
  pen.fill();
}

// What one 10 ms frame wants the brush to do: [height in semitones, thickness 0 to 1]
const shape = (frames, i, held = 0) => {
  const f = frames[i];
  return [f.voiced && f.clarity > 0.6 ? Math.max(-8, Math.min(10, f.tone)) : held, f.speech ? Math.max(0, Math.min(1.3, (f.rel + 24) / 24)) * (f.voiced ? 1 : 0.35) : 0];
};
const xOf = (s) => (s - view.from) / (view.to - view.from) * W;
function draw(now = performance.now()) {
  if (!W) return;
  pen.clearRect(0, 0, W, H);
  if (!coach) return ghost(calm ? 0 : now);
  if (zoom) {
    const k = calm ? 1 : Math.min(1, (now - zoom.start) / 650), e = 1 - (1 - k) ** 4;
    view = { from: zoom.a.from + (zoom.b.from - zoom.a.from) * e, to: zoom.a.to + (zoom.b.to - zoom.a.to) * e };
    if (k === 1) zoom = null;
  } else if (phase === 'live') {
    const end = Math.max(VIEW, coach.seconds + 0.25);
    view = { from: end - VIEW, to: end };
  }
  const { frames } = coach, mid = H * 0.5, scale = H * 0.034, span = view.to - view.from;
  const first = Math.max(0, Math.floor(view.from / STEP) - 5), last = Math.min(frames.length, Math.ceil(view.to / STEP) + 5);
  const step = Math.max(1, Math.floor(span / STEP / W / 0.7));

  pen.strokeStyle = LINE; pen.lineWidth = 2;
  pen.beginPath(); pen.moveTo(0, mid); pen.lineTo(W, mid); pen.stroke();

  // One brush stroke per stretch of speech: height is pitch, thickness is loudness.
  // Blurring forwards and then backwards keeps the line smooth without shifting it in time.
  const n = last - first, up = new Float32Array(n), wide = new Float32Array(n);
  const ease = Math.min(0.5, 0.16 / Math.max(1, (span / VIEW) ** 0.5));
  let h = frames[first] ? shape(frames, first)[0] : 0, w = 0;
  for (let i = 0; i < n; i++) { const [y, t] = shape(frames, first + i, h); h += (y - h) * ease * 0.55; w += (t - w) * ease; up[i] = h; wide[i] = w; }
  for (let i = n - 1; i >= 0; i--) { h += (up[i] - h) * ease * 0.55; w += (wide[i] - w) * ease; up[i] = h; wide[i] = w; }
  pen.fillStyle = INK;
  let stroke = [];
  const flush = () => {
    if (stroke.length > 1) {
      pen.beginPath();
      for (const [x, y, t] of stroke) pen.lineTo(x, y - t);
      for (let i = stroke.length - 1; i >= 0; i--) pen.lineTo(stroke[i][0], stroke[i][1] + stroke[i][2]);
      pen.fill();
    }
    stroke = [];
  };
  for (let i = 0; i < n; i++) {
    if (wide[i] < 0.045) { flush(); continue; }
    if ((first + i) % step === 0) stroke.push([xOf((first + i) * STEP), mid - up[i] * scale, 0.8 + (wide[i] - 0.045) * H * 0.15]);
  }
  flush();

  for (const u of coach.fillers) {
    const x = xOf((u.from + u.to) / 2);
    if (x < -40 || x > W + 40) continue;
    const f = frames[Math.round((u.from + u.to) / 2 / STEP)], y = mid - Math.max(-9, Math.min(11, f?.tone ?? 0)) * scale;
    u.born ??= now;
    const age = calm ? 1 : Math.min(1, (now - u.born) / 380), pop = 1 + 0.5 * Math.sin(age * Math.PI) * (1 - age) + (age - 1) * 0.6;
    const r = Math.max(9, Math.min(H * 0.13, (u.to - u.from) / span * W * 0.62 + 5)) * pop;
    pen.beginPath(); pen.arc(x, y, r + 3, 0, 7); pen.fillStyle = PAGE; pen.fill();
    pen.beginPath(); pen.arc(x, y, r, 0, 7); pen.fillStyle = UM; pen.fill();
    if (r > 17) { pen.fillStyle = '#fff'; pen.font = `800 ${Math.min(19, r * 0.72)}px Archivo, sans-serif`; pen.textAlign = 'center'; pen.textBaseline = 'middle'; pen.fillText('um', x, y); }
  }

  if (summary) {
    pen.font = '600 14px Archivo, sans-serif'; pen.textAlign = 'center'; pen.textBaseline = 'alphabetic'; pen.fillStyle = INK;
    let right = -99;
    for (const p of summary.pauses) {
      const a = xOf(p.from), b = xOf(p.to), text = `${(p.to - p.from).toFixed(1)}s`, m = (a + b) / 2;
      if (p.to - p.from < 1 || b - a < 34 || m - 18 < right || m < 18 || m > W - 18) continue;
      pen.fillText(text, m, mid + 22); right = m + 18;
    }
  }
  if (playing) {
    const x = xOf(playing.from + (audio.currentTime - playing.at));
    pen.fillStyle = UM; pen.fillRect(x - 1.5, 0, 3, H);
  }
}
(function loop(now) { if (phase !== 'done' || zoom || playing) draw(now); requestAnimationFrame(loop); })(performance.now());

// ---------- Readings ----------
const READINGS = [
  { key: 'pace', name: 'Pace', unit: 'words a minute while talking', show: (v) => Math.round(v / 5) * 5, max: 290, min: 90,
    note: (v, p) => v > p[3] ? 'Faster than most people. Slow down on your price and your question.' : v < p[1] ? 'Slower than most people. Fine for a big point, heavy for a whole call.' : 'In the range where most people talk.' },
  { key: 'rate', name: 'Um and uh', unit: 'heard so far', max: 16, min: 0,
    note: (v, p) => v > p[3] ? 'More than most people. Try a silent breath instead.' : v < p[1] ? 'Fewer than most people. Clean.' : 'About as many as most people.' },
  { key: 'tone', name: 'Tone', unit: 'semitones of movement', show: (v) => v.toFixed(1), max: 15, min: 0,
    note: (v, p) => v > p[3] ? 'Livelier than most people.' : v < p[1] ? 'Flatter than most people. Let the important word jump.' : 'Moves about as much as most people.' },
  { key: 'pauses', name: 'Pauses', unit: 'over half a second', show: (v) => v },
];
$('readings').innerHTML = READINGS.map((r) => `<div class="reading" id="r-${r.key}"><h2>${r.name}</h2><output class="value none">0</output><div class="unit">${r.unit}</div>${
  r.max ? `<div class="strip"><i></i><b class="none"></b></div>` : ''}<p></p></div>`).join('');
for (const r of READINGS) if (r.max) {
  const p = PEOPLE[r.key], x = (v) => (v - r.min) / (r.max - r.min) * 100, band = $(`r-${r.key}`).querySelector('i');
  band.style.left = `${x(p[1])}%`; band.style.width = `${x(p[3]) - x(p[1])}%`;
}

function showReadings(s) {
  for (const r of READINGS) {
    const box = $(`r-${r.key}`), v = !s ? null : r.key === 'pauses' ? (s.talking ? s.pauses.length : null) : s[r.key];
    const out = box.querySelector('.value'), tick = box.querySelector('b'), note = box.querySelector('p');
    if (r.key === 'rate') {
      out.classList.toggle('none', !s?.fillers); out.textContent = s?.fillers ?? 0;
      box.querySelector('.unit').textContent = v === null ? 'heard so far' : `about ${v.toFixed(v < 10 ? 1 : 0)} a minute`;
    } else { out.classList.toggle('none', v === null); out.textContent = v === null ? '0' : r.show(v); }
    if (r.max) {
      tick.classList.toggle('none', v === null);
      if (v !== null) tick.style.left = `${Math.max(0, Math.min(100, (v - r.min) / (r.max - r.min) * 100))}%`;
      note.textContent = v === null ? 'The pale band is the middle half of 70 real people, recorded in meetings.' : r.note(v, PEOPLE[r.key]);
    } else {
      const long = s?.pauses.reduce((m, p) => Math.max(m, p.to - p.from), 0);
      note.textContent = !v ? 'Silence after a question is a tool. Use it.' : `Longest: ${long.toFixed(1)} seconds.`;
    }
  }
}

// ---------- Listening ----------
let sample = false;
function begin() {
  stopReplay();
  coach = new Coach(); voice = []; summary = null; zoom = null; view = { from: 0, to: VIEW };
  $('moments').hidden = true; showReadings(null); setPhase('live');
}
let beat = 0;
function hear(samples) {
  if (phase !== 'live') return;
  voice.push(samples);
  const news = coach.push(samples);
  $('clock').textContent = time(coach.seconds);
  if (news.length || performance.now() - beat > 500) { beat = performance.now(); showReadings(coach.report()); }
  if (news.length) { const box = $('r-rate'); box.classList.remove('bump'); void box.offsetWidth; box.classList.add('bump'); }
  if (coach.seconds >= LIMIT) stop();
}

async function wakeAudio() { audio ??= new AudioContext(); await audio.resume(); }

const TAP = `registerProcessor('tap', class extends AudioWorkletProcessor {
  constructor() { super(); this.box = new Float32Array(2048); this.n = 0; }
  process([input]) {
    if (input[0]) for (const v of input[0]) { this.box[this.n++] = v; if (this.n === 2048) { this.port.postMessage(this.box.slice()); this.n = 0; } }
    return true;
  }
})`;

async function talk() {
  let stream;
  try {
    await wakeAudio();
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    if (!audio.tapReady) { await audio.audioWorklet.addModule(URL.createObjectURL(new Blob([TAP], { type: 'text/javascript' }))); audio.tapReady = true; }
  } catch (error) {
    stream?.getTracks().forEach((t) => t.stop());
    say('The microphone is off', error.name === 'NotFoundError' ? 'No microphone was found. Plug one in, or use a recording instead.' : 'Allow the microphone for this site in your browser settings, then try again. You can also use a recording.');
    return ready();
  }
  begin(); sample = false;
  const from = audio.createMediaStreamSource(stream), tap = new AudioWorkletNode(audio, 'tap', { numberOfOutputs: 0, channelCount: 1, channelCountMode: 'explicit' });
  const resampler = new Resampler(audio.sampleRate);
  tap.port.onmessage = (e) => hear(resampler.push(e.data));
  from.connect(tap);
  stopSource = () => { from.disconnect(); tap.port.onmessage = null; stream.getTracks().forEach((t) => t.stop()); };
  say('Listening', PROMPTS[prompt]);
  buttons(['Stop', stop, 'main stop'], ['Another prompt', () => { prompt = (prompt + 1) % PROMPTS.length; $('lead').textContent = PROMPTS[prompt]; }]);
}

// Plays a recording out loud and listens to it at the same speed.
async function listenTo(load, title, lead) {
  let buffer;
  try {
    await wakeAudio();
    buffer = await audio.decodeAudioData(await load());
  } catch {
    say('That recording would not open', 'Try an MP3, M4A or WAV file.');
    return ready();
  }
  begin(); say(title, lead); sample = title === 'Ask not';
  const from = audio.createBufferSource(), resampler = new Resampler(buffer.sampleRate);
  from.buffer = buffer; from.connect(audio.destination); from.start();
  const mix = new Float32Array(buffer.length), start = audio.currentTime;
  for (let c = 0; c < buffer.numberOfChannels; c++) { const d = buffer.getChannelData(c); for (let i = 0; i < d.length; i++) mix[i] += d[i] / buffer.numberOfChannels; }
  let fed = 0;
  const timer = setInterval(() => {
    const upTo = Math.min(mix.length, Math.floor((audio.currentTime - start) * buffer.sampleRate));
    if (upTo > fed) { hear(resampler.push(mix.slice(fed, upTo))); fed = upTo; }
    if (fed >= mix.length) stop();
  }, 40);
  stopSource = () => { clearInterval(timer); try { from.stop(); } catch {} };
  buttons(['Stop', stop, 'main stop']);
}

function stop() {
  if (phase !== 'live') return;
  stopSource(); setPhase('done');
  const length = coach.frames.length;
  coach.finish(); coach.listener.frames.length = length;
  const now = { ...view };
  summary = coach.report(length);
  if (summary.talking < 3) {
    say('That was too short to judge', 'Talk for at least three seconds, close to the microphone.');
    showReadings(null); return ready('Try again');
  }
  zoom = { a: now, b: { from: Math.max(0, summary.first - 0.4), to: Math.min(coach.seconds, summary.last + 0.4) }, start: performance.now() };
  verdict(); ready('Go again');
}

function verdict() {
  const { pace, tone, talking } = summary, p = PEOPLE, n = coach.fillers.length;
  const rate = summary.rate, odd = [
    rate !== null && rate > p.rate[3] && 'Swap the ums for silence',
    pace > p.pace[3] && 'Slow it down',
    tone < p.tone[1] && 'Let your voice move',
    pace < p.pace[1] && 'Pick up the pace',
  ].find(Boolean);
  const silence = Math.round((1 - talking / (summary.last - summary.first)) * 100);
  say(sample ? `${silence}% of it is silence` : odd || 'That sounds like a person', `${sample ? 'Kennedy' : 'You'} talked for ${count(Math.round(talking), 'second')} with ${count(summary.pauses.length, 'pause')} and ${n ? 'about ' + count(n, 'um or uh', 'ums and uhs') : 'no ums that I heard'}. Tap anywhere on the line to hear that moment.`);
  showReadings(summary);
  const pauses = summary.pauses.filter((x) => x.to - x.from >= 1).map((x) => ({ at: x.from, from: x.from - 1.2, to: x.to + 0.8, text: `${(x.to - x.from).toFixed(1)} second pause` }));
  const ums = coach.fillers.map((u) => ({ at: u.from, from: u.from - 1, to: u.to + 0.8, text: 'Um or uh', filler: u }));
  const all = [...pauses, ...ums].sort((a, b) => a.at - b.at);
  $('moments').hidden = !all.length;
  $('momentsTitle').textContent = 'Hear yourself back';
  $('momentsNote').textContent = ums.length ? 'It gets some ums wrong. If one is not an um, remove it and the count updates.' : sample ? 'The long gaps, where the crowd waits.' : 'The long gaps in your pitch.';
  $('list').replaceChildren(...all.map((m) => {
    const li = document.createElement('li'), label = document.createElement('span'), play = document.createElement('button');
    label.textContent = `${m.at.toFixed(1)}s  ${m.text}`; play.textContent = 'Play'; play.setAttribute('aria-label', `Play ${m.text} at ${time(m.at)}`);
    play.onclick = () => replay(m.from, m.to);
    li.append(label);
    if (m.filler) {
      const no = document.createElement('button');
      no.className = 'plain'; no.textContent = 'Not an um';
      no.onclick = () => { li.classList.add('gone'); setTimeout(() => { coach.fillers = coach.fillers.filter((u) => u !== m.filler); summary = coach.report(); verdict(); draw(); }, calm ? 0 : 260); };
      li.append(no);
    }
    li.append(play);
    return li;
  }));
}

// ---------- Replay ----------
function stopReplay() { if (playing) { playing.node.onended = null; playing.node.stop(); playing = null; } }
async function replay(from, to) {
  stopReplay(); await wakeAudio();
  const total = voice.reduce((s, v) => s + v.length, 0), all = new Float32Array(total);
  let p = 0; for (const v of voice) { all.set(v, p); p += v.length; }
  const a = Math.max(0, Math.floor(from * RATE)), b = Math.min(total, Math.floor(to * RATE));
  if (b <= a) return;
  const buffer = audio.createBuffer(1, b - a, RATE); buffer.copyToChannel(all.subarray(a, b), 0);
  const node = audio.createBufferSource(); node.buffer = buffer; node.connect(audio.destination);
  node.onended = () => { playing = null; draw(); };
  node.start(); playing = { node, from: a / RATE, at: audio.currentTime };
}
canvas.onclick = (e) => { if (phase === 'done' && summary?.talking >= 3) replay(view.from + e.offsetX / W * (view.to - view.from), view.to); };
canvas.onkeydown = (e) => { if (phase === 'done' && summary?.talking >= 3 && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); playing ? (stopReplay(), draw()) : replay(view.from, view.to); } };

$('file').onchange = (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) listenTo(() => f.arrayBuffer(), 'Listening to your recording', f.name); };
function ready(first = 'Start talking') {
  buttons([first, talk, 'main'], ['Use a recording', () => $('file').click()],
    ['Try it on Kennedy, 1961', () => listenTo(async () => { const r = await fetch(KENNEDY); if (!r.ok) throw r; return r.arrayBuffer(); }, 'Ask not', 'Eleven seconds of the inaugural address. Watch how much of it is silence.')]);
}
showReadings(null); ready();
