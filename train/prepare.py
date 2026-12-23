"""Step 1. Turn the AMI Meeting Corpus into raw audio plus an index.

Download the 'ihm' parquet files from huggingface.co/datasets/edinburghcstr/ami into data/ami first.
Usage: python train/prepare.py train, then test, then people.
'train' leaves out most clips without a filler, to save time. 'people' is an even sample of the same
speakers, up to 150 seconds each, and is only used to work out how people compare.
"""
import glob, json, random, re, sys
import pyarrow.parquet as pq

split = sys.argv[1]
random.seed(1)
FILLER = re.compile(r'\b(UM|UH|ER|ERM)\b')
index, position, taken = [], 0, {}
with open(f'data/{split}.pcm', 'wb') as out:
    for path in sorted(glob.glob(f'data/ami/{"test" if split == "test" else "train"}-*')):
        for batch in pq.ParquetFile(path).iter_batches(500):
            for row in batch.to_pylist():
                fillers = len(FILLER.findall(row['text']))
                seconds = row['end_time'] - row['begin_time']
                if not 0.35 <= seconds <= 25:
                    continue
                if split == 'train' and not fillers and random.random() > 0.3:
                    continue  # most clips have no filler, so keep a sample of those
                if split == 'people':
                    if len(row['text'].split()) < 5 or taken.get(row['speaker_id'], 0) > 150:
                        continue
                    taken[row['speaker_id']] = taken.get(row['speaker_id'], 0) + seconds
                wav = row['audio']['bytes']  # 32-bit float, 16 kHz, one channel
                audio = wav[wav.find(b'data') + 8:]
                audio = audio[:len(audio) // 4 * 4]
                index.append(dict(meeting=row['meeting_id'], speaker=row['speaker_id'], start=row['begin_time'],
                                  text=row['text'], fillers=fillers, offset=position, samples=len(audio) // 4))
                out.write(audio)
                position += len(audio)
index.sort(key=lambda r: (r['meeting'], r['speaker'], r['start']))
json.dump(index, open(f'data/{split}.json', 'w'))
print(split, len(index), 'clips')
