# Call Room

**Say it before you dial it.** Pitch out loud and watch your voice the way a prospect hears it: your pace, your pauses, your tone, and every um.

**[Try it live](https://kaelvyx.github.io/call-room/)**. It needs a microphone, or you can use a recording, or try it on eleven seconds of Kennedy.

[![Call Room listening to Kennedy's inaugural address](screenshot.png)](https://kaelvyx.github.io/call-room/)

I make sales calls for a living, and nobody can hear their own bad habits while they are talking. So I built something that can.

## What it does

- Draws your voice live as one brush stroke. Height is pitch, thickness is loudness.
- Catches "um" and "uh" with a small neural network I trained from real speech.
- Measures pace, pauses and tone, and shows where you sit next to 70 real people.
- Lets you tap any moment to hear it back.
- Runs fully in the browser. Your voice is never uploaded. There is no server and no API key.

## How good is it?

On 79 minutes of speech from 16 people it had never heard:

| | |
| --- | --- |
| When it says "um", it is right | 79% of the time |
| Real ums and uhs it catches | 61% |
| Word count estimate, typical error | 9% |

So treat the um count as a good hint, not a verdict. Every um it hears can be played back and removed if it is wrong.

## What is inside

| File | Job |
| --- | --- |
| `listen.js` | Turns sound into pitch, loudness and tone. Fourier transform and pitch finding written from scratch. |
| `coach.js` | Finds syllables, pauses and fillers, and writes the report. |
| `model.js` | The trained filler model, about 5 KB. |
| `app.js`, `index.html`, `style.css` | The page. |
| `train/` | Everything needed to train and test the model again. |
| `check.mjs` | Checks the listening code on sounds with known answers. |

There are no libraries in the page. The full explanation, in plain words, is in [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

It is a different tool from my [objection-coach](https://github.com/KAELVYX/objection-coach). That one reads what the customer typed. This one listens to how you talk.

## Run it

```
python3 -m http.server
```

Then open `http://localhost:8000`. To check the listening code, run `node check.mjs`.

To train it again (Python 3, Node 22), download files from the `ihm` part of [the AMI dataset](https://huggingface.co/datasets/edinburghcstr/ami) into `data/ami`. I used every fourth training file, starting from number 1 of 42, and all four test files.

```
pip install -r train/requirements.txt
for s in train test people; do python train/prepare.py $s; done
for k in 0 1 2 3; do node train/features.mjs train $k 4 & done; wait
python train/train.py
node train/evaluate.mjs people 150 && python train/train.py
node train/evaluate.mjs test 300
```

## Credits

Trained and tested on the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/), licensed CC BY 4.0. The sample is from John F. Kennedy's 1961 inaugural address, which is in the public domain. The typeface is Archivo.

Built with help from Claude. MIT licence.
