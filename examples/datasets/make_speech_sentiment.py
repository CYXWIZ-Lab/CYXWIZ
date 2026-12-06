"""Prepare the speech sentiment sample for call_center_sentiment.cyxgraph.

The example classifies the tone of a speaker from the raw audio, with no
transcription: positive, neutral or negative. It trains on CREMA-D, the
Crowd-sourced Emotional Multimodal Actors Dataset (91 actors, 7,442 clips of
12 sentences spoken in six emotions, 16 kHz mono WAV), downloaded here and
arranged as one folder per sentiment:

  positive/   happy (HAP)
  neutral/    neutral (NEU)
  negative/   anger (ANG), disgust (DIS), fear (FEA), sadness (SAD)

The label is the emotion the actor was asked to act (the third part of the
file name, e.g. 1001_DFA_ANG_XX.wav), not the crowd's rating.

CREMA-D: H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova,
R. Verma, "CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset",
IEEE Transactions on Affective Computing, 2014.
github.com/CheyneyComputerScience/CREMA-D. Open Database License (ODbL 1.0);
the clips under the Database Contents License (DbCL 1.0). The clips are not
in the repository: this script downloads them over HTTPS, no sign-in.

    python examples/datasets/make_speech_sentiment.py [--out FOLDER]
        [--max-per-class N | --all] [--workers N]

By default every class gets as many clips as the smallest one (neutral, 1,087),
about 230 MB; --max-per-class 150 makes a quick sample (about 30 MB), --all
keeps every clip (negative then has four times the clips of the others).
Clips already in the folder are kept; a rerun fetches only what is missing.
Only the standard library is needed.
"""

import argparse
import concurrent.futures
import csv
import io
import os
import random
import sys
import time
import urllib.error
import urllib.request
import wave

USER_AGENT = "cyxwiz-example-data/1.0 (speech sentiment sample builder)"
REPO = "https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/"
# The WAV files are stored with Git LFS: raw.githubusercontent.com serves only
# the pointer, media.githubusercontent.com the audio.
AUDIO = "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/"
SOURCE_PAGE = "https://github.com/CheyneyComputerScience/CREMA-D"
LICENCE = "ODbL 1.0 (database), DbCL 1.0 (contents)"

SENTIMENT = {"HAP": "positive", "NEU": "neutral", "ANG": "negative", "DIS": "negative",
             "FEA": "negative", "SAD": "negative"}
EMOTION_NAME = {"HAP": "happy", "NEU": "neutral", "ANG": "anger", "DIS": "disgust",
                "FEA": "fear", "SAD": "sadness"}
CLASSES = ("positive", "neutral", "negative")


def fetch(url):
    """GET `url`, retrying a few times on a dropped connection or a busy server."""
    for attempt in range(5):
        if attempt:
            time.sleep(min(30, 2 ** attempt))
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 4:
                raise
    raise RuntimeError("unreachable")


def clip_names():
    """Every clip's name (without .wav), from the dataset's own summary table."""
    table = fetch(REPO + "processedResults/summaryTable.csv").decode("utf-8")
    names = [row["FileName"].strip() for row in csv.DictReader(io.StringIO(table))]
    return sorted(name for name in names if name.count("_") == 3 and name.split("_")[2] in SENTIMENT)


def is_audio(data):
    """True for a readable WAV with sound in it (one CREMA-D clip, 1076_MTI_SAD_XX,
    is all zeros; the Engine would skip it and the class would be one short)."""
    try:
        with wave.open(io.BytesIO(data)) as clip:
            samples = clip.readframes(clip.getnframes())
    except (wave.Error, EOFError):
        return False
    return any(samples)


def candidates(names, seed):
    """Per sentiment, the clips in the order they are taken: shuffled (so a small
    sample spans the actors), negative taking its four emotions in turn."""
    rng = random.Random(seed)
    by_emotion = {}
    for name in names:
        by_emotion.setdefault(name.split("_")[2], []).append(name)
    for clips in by_emotion.values():
        rng.shuffle(clips)
    order = {}
    for sentiment in CLASSES:
        lists = [by_emotion.get(code, []) for code in sorted(SENTIMENT) if SENTIMENT[code] == sentiment]
        interleaved = []
        for i in range(max(len(clips) for clips in lists)):
            interleaved += [clips[i] for clips in lists if i < len(clips)]
        order[sentiment] = interleaved
    return order


def download(name, path):
    """Fetches one clip to `path`; False when the clip is missing or has no audio
    (the summary table names a few clips the audio folder does not hold)."""
    try:
        data = fetch(AUDIO + name + ".wav")
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise
    if not is_audio(data):
        return False
    with open(path + ".part", "wb") as f:  # a failed fetch leaves no clip behind
        f.write(data)
    os.replace(path + ".part", path)
    return True


def main():
    parser = argparse.ArgumentParser(description="Download CREMA-D and arrange it as positive/ neutral/ negative/ folders.")
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--out", default=os.path.join(here, "speech_sentiment"),
                        help="folder to fill (default: examples/datasets/speech_sentiment, where the example looks)")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--max-per-class", type=int, default=0,
                      help="clips per class (default: the smallest class's count, so the classes are balanced)")
    size.add_argument("--all", action="store_true", help="keep every clip (the classes are then unbalanced)")
    parser.add_argument("--workers", type=int, default=8, help="parallel downloads (default 8)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the clip order (default 0)")
    args = parser.parse_args()

    out = os.path.abspath(args.out)
    names = clip_names()
    order = candidates(names, args.seed)
    if args.all:
        wanted = {sentiment: len(order[sentiment]) for sentiment in CLASSES}
    else:
        smallest = min(len(order[sentiment]) for sentiment in CLASSES)
        limit = args.max_per_class if args.max_per_class > 0 else smallest
        wanted = {sentiment: min(limit, len(order[sentiment])) for sentiment in CLASSES}
    print(f"CREMA-D: {len(names)} clips listed; taking", ", ".join(f"{wanted[s]} {s}" for s in CLASSES))

    credits = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for sentiment in CLASSES:
            folder = os.path.join(out, sentiment)
            os.makedirs(folder, exist_ok=True)
            kept, queue = [], list(order[sentiment])
            # Take clips in order until the class is full; an empty clip is
            # skipped and the next one in the order takes its place.
            while len(kept) < wanted[sentiment] and queue:
                batch, queue = queue[:wanted[sentiment] - len(kept)], queue[wanted[sentiment] - len(kept):]
                jobs = {}
                for name in batch:
                    path = os.path.join(folder, name + ".wav")
                    if os.path.exists(path):
                        jobs[name] = None
                    else:
                        jobs[name] = pool.submit(download, name, path)
                for name in batch:
                    if jobs[name] is None or jobs[name].result():
                        kept.append(name)
                    else:
                        print(f"  {name}.wav is missing or has no audio; skipped")
                print(f"  {sentiment}: {len(kept)} of {wanted[sentiment]}")
            for name in kept:
                code = name.split("_")[2]
                credits.append((f"{sentiment}/{name}.wav", EMOTION_NAME[code], SOURCE_PAGE, LICENCE))

    # Clips of an earlier, larger run that this run did not take stay where
    # they are; say so, so the counts above are not misread.
    for sentiment in CLASSES:
        present = len([f for f in os.listdir(os.path.join(out, sentiment)) if f.endswith(".wav")])
        if present != wanted[sentiment]:
            print(f"note: {sentiment}/ holds {present} clips (an earlier run left more)")

    with open(os.path.join(out, "ATTRIBUTION.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "acted_emotion", "source", "licence"])
        writer.writerows(credits)
    print("done:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
