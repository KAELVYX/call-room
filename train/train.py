"""Step 3. Train the filler model and write model.js.

The transcripts say which words were spoken but not when. So the model starts from clips that are
nothing but "um" or "uh", then repeatedly finds the most um-like moment near each filler in longer
clips, adds those to its examples, and retrains.
"""
import base64, glob, json, os, re, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings('ignore')
INPUTS, HIDDEN, THRESHOLD = 164, 12, 0.5
FILLER = re.compile(r'^(UM|UH|ER|ERM)$')

clips = json.load(open('data/train.json'))
parts = sorted(glob.glob('data/w_train_*.i32'))
where = np.concatenate([np.fromfile(p, np.int32).reshape(-1, 2) for p in parts])
X = np.concatenate([np.fromfile(p.replace('w_', 'x_').replace('.i32', '.f32'), np.float32).reshape(-1, INPUTS) for p in parts])

# One speaker in six is held back. They were used to compare model sizes, never to train.
held = set(sorted({c['speaker'] for c in clips})[::6])
edges = np.r_[0, np.flatnonzero(np.diff(where[:, 0])) + 1, len(where)]
spans = [(a, b, clips[where[a, 0]]) for a, b in zip(edges[:-1], edges[1:])]
spans = [s for s in spans if s[2]['speaker'] not in held]


def smooth(p, t):
    out = p.copy()
    for d in (1, 2):
        near = (t[d:] - t[:-d]) == 2 * d
        out[d:] += np.where(near, p[:-d], 0)
        out[:-d] += np.where(near, p[d:], 0)
    return out / 5


def fit(rows, labels, hidden, rounds=25):
    mean, sd = X[rows].mean(0), X[rows].std(0) + 1e-6
    net = (MLPClassifier((hidden,), alpha=1e-3, learning_rate_init=3e-3, batch_size=256, max_iter=rounds, random_state=0)
           if hidden else LogisticRegression(C=0.3, max_iter=500))
    return net.fit((X[rows] - mean) / sd, labels), mean, sd


rng = np.random.default_rng(0)
never = np.concatenate([np.arange(a, b) for a, b, c in spans if not c['fillers']])
yes = np.concatenate([np.arange(a, b)[(b - a) // 5:max(1, (b - a) * 4 // 5)] for a, b, c in spans if c['text'].strip() in ('UM', 'UH')])
no = rng.choice(never, min(len(never), len(yes) * 12), replace=False)

for turn in range(6):
    rows = np.r_[yes, no]
    labels = np.r_[np.ones(len(yes)), np.zeros(len(no))]
    net, mean, sd = fit(rows, labels, 0 if turn == 0 else HIDDEN, 40 if turn == 5 else 25)
    print('turn', turn, len(yes), 'filler moments')
    if turn == 5:
        break
    p = net.predict_proba((X - mean) / sd)[:, 1]
    found = []
    for a, b, clip in spans:
        if not clip['fillers']:
            continue
        words, t, seconds = clip['text'].split(), where[a:b, 1], clip['samples'] / 16000
        ends = np.cumsum([0] + [len(w) + 1 for w in words])
        s = smooth(p[a:b], t)
        for j, word in enumerate(words):
            if FILLER.match(word):
                guess = (ends[j] + ends[j + 1]) / 2 / ends[-1]  # roughly where this word falls in the clip
                near = np.exp(-0.5 * ((t / 100 / seconds - guess) / (0.12 + 0.15 / seconds)) ** 2)
                i = (s * near).argmax()
                if s[i] > 0.3:
                    found += list(a + np.flatnonzero((np.abs(t - t[i]) <= 6) & (p[a:b] > 0.3)))
                    s[np.abs(t - t[i]) <= 20] = 0
    yes = np.unique(found)
    # Four in ten of the "no" examples are the mistakes it is most sure about.
    worst = np.argsort(-p[never] + rng.random(len(never)) * 0.35)[:len(yes) * 4]
    no = np.r_[never[worst], rng.choice(never, len(yes) * 6)]


def pack(a):
    scale = float(np.abs(a).max() / 127)
    return base64.b64encode(np.round(a / scale).astype(np.int8).tobytes()).decode(), float(f'{scale:.6g}')


short = lambda a: [float(f'{x:.3g}') for x in a]
w1, s1 = pack(net.coefs_[0].T.ravel())
w2, s2 = pack(net.coefs_[1].ravel())
model = dict(threshold=THRESHOLD, wordsPerBeat=0.947, mean=short(mean), sd=short(sd),
             b1=short(net.intercepts_[0]), b2=short(net.intercepts_[1])[0], s1=s1, s2=s2, w1=w1, w2=w2)
people = json.load(open('data/bands.json')) if os.path.exists('data/bands.json') else dict(pace=[0] * 5, rate=[0] * 5, tone=[0] * 5)
open('model.js', 'w').write(
    "// Written by train/train.py. The filler model's numbers, and how real people compare.\n"
    'export const MODEL = ' + json.dumps(model, separators=(',', ':')) + ';\n'
    '// 10th, 25th, 50th, 75th and 90th percentile of the people in the training recordings.\n'
    'export const PEOPLE = ' + json.dumps(people) + ';\n')
