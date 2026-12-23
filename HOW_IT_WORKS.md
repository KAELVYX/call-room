# How Call Room works

This is the plain version. Every number here can be checked by running the code.

## The idea

A phone turns you into a voice. The person on the other end cannot see you smile or see your slides. They hear how fast you talk, where you stop, whether your voice moves, and how often you say "um". Call Room measures those four things and draws them while you speak.

It does not turn your speech into text. It never knows which words you said, only how you said them. That is why it can run in a browser tab with no server and no API key.

## From microphone to picture

The microphone gives between 44,100 and 48,000 numbers a second. `listen.js` does this:

1. **Slow it down.** Everything becomes 16,000 numbers a second, so every microphone looks the same to the rest of the code.
2. **Cut it into frames.** One frame every 10 milliseconds.
3. **Find the pitch.** A voiced sound like "ah" repeats itself. The code slides a copy of the sound along until it lines up with the original. The distance it had to slide is one vibration of your vocal cords, and that gives the pitch. This is called autocorrelation.
4. **Find the shape of the sound.** A Fourier transform splits the sound into low and high parts, 26 bands spaced the way ears hear them. Those are squeezed into 13 numbers, called cepstral coefficients, that describe the shape of your mouth more than the pitch of your voice.
5. **Get used to you.** It keeps a running idea of how quiet the room is, how loud you usually are, and how you usually sound. Everything after that is measured against your own normal.

On the page, the height of the line is your pitch and the thickness is your loudness.

## The four readings

**Pace.** Each syllable is a small hill of loudness with a dip before it. The code counts the hills and multiplies by 0.947, a number worked out from recordings where the words are known. It is an estimate, so the page rounds it to the nearest 5. Pauses are left out, so it is your speed while talking. That makes it higher than the words per minute you may have seen elsewhere.

**Pauses.** Any gap of half a second or more. "Quiet" is judged against your voice and your room, so it still works with some background noise.

**Tone.** How far your pitch moves, in semitones, the steps between piano keys. The top and bottom tenth are dropped because pitch errors live there.

**Um and uh.** This is the machine learning part.

## The filler model

An "um" has a sound of its own. The mouth holds still, the pitch goes flat, and it is often longer than a normal vowel. So the model looks at half a second around each moment, described by 164 numbers, and gives a chance from 0 to 1 that it is hearing a filler.

The model is a small neural network: 164 inputs, 12 hidden units, one output, 1,993 weights in total. `coach.js` runs it in about ten lines.

### Teaching it without exact labels

The training recordings come with transcripts, but the transcripts only say *which* words were spoken, not *when*. So the training goes in rounds:

1. Start with the clips that are nothing but "um" or "uh". No guessing is needed there.
2. Train a simple model on those.
3. Use it on longer clips that have an "um" somewhere in the transcript. Find the most um-like moment near where the word should fall.
4. Add those moments to the examples and train again. Include the model's own worst mistakes as examples of what is *not* an um.
5. Repeat.

Each round the examples get better, so the model gets better, so the next examples get better.

## How good is it?

On 79 minutes of speech from 16 people it had never heard:

| | |
| --- | --- |
| When it says "um", it is right | 79% of the time |
| Real ums and uhs it catches | 61% |
| Word count estimate, typical error | 9% |

"Right" is counted by clip: if the transcript of a clip has two fillers and the coach hears three, two are right and one is wrong. The transcripts do not give exact times, so it is possible for a match to be luck.

## What it cannot do

- It gets some ums wrong, which is why every one has a "Not an um" button.
- It learned from people in meetings, mostly in European offices, wearing headset microphones. A noisy room or a very different accent will be harder.
- It cannot tell whether your pitch is any good. It hears how, never what.
- The comparison is with meeting speech, not with sales calls. There is no public set of sales calls that I could use honestly.
- Loud music or a second voice will confuse it.

## Questions you might get asked

**Why not use Whisper or a cloud speech service?** Most speech-to-text models tidy up the text and drop the ums, which is the very thing I wanted to count. A cloud service would also mean sending people's voices to a server and paying for it.

**Why so small?** A network with 24 hidden units was tested and was no better on people it had not heard. The small one keeps the whole model at about 5 KB.

**How do you know it did not just memorise the speakers?** The test speakers are not in the training recordings at all.

**What would you improve first?** More kinds of voices and microphones in the training data. After that, exact times for each filler.
