"""Prepare the recordings for cyxgraph/speech/real_voice.cyxgraph.

The example learns one real voice. It trains on LJSpeech 1.1: 13,100 short
recordings of one woman reading non-fiction books in English, 22,050 Hz, with
what she says. This script downloads the archive over HTTPS, no sign-in, checks
its SHA-256, and keeps the recordings that are

  - at most 6 seconds long (--seconds), so that a card of 4 GB can hold a batch
  - written with letters and , . ; : ? ! ' - only: a text with digits or
    abbreviations does not say how they are spoken

  <out>/wavs/<clip>.wav     5,024 recordings, 5.9 hours
  <out>/utterances.csv      file, text (lower case, no quotation marks or brackets)

LJSpeech: K. Ito and L. Johnson, "The LJ Speech Dataset", 2017,
https://keithito.com/LJ-Speech-Dataset. Public domain. The recordings are not
in the repository.

    python examples/datasets/make_ljspeech_voice.py [--out FOLDER]
        [--archive FILE] [--seconds 6]

2.7 GB are downloaded, and the kept recordings take 1 GB. The archive is
deleted once they are written; --archive names one that is there already, which
is only read. Reading it takes some minutes. Only the standard library is
needed.
"""

import argparse
import csv
import hashlib
import io
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import wave

USER_AGENT = "cyxwiz-example-data/1.0 (speech sample builder)"
URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
SHA256 = "be1a30453f28eb8dd26af4101ae40cbf2c50413b1bb21936cbcdc6fae3de8aa5"
CLIPS = 13100
CLIP = re.compile(r"LJSpeech-1\.1/wavs/(LJ\d{3}-\d{4})\.wav")
SAID = re.compile(r"[a-z ,.;:?!'\"()\-]+")


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, path):
    """Fetches `url` to `path`; a dropped connection goes on where it stopped."""
    for attempt in range(8):
        if attempt:
            time.sleep(min(30, 2 ** attempt))
        done = os.path.getsize(path) if os.path.isfile(path) else 0
        headers = {"User-Agent": USER_AGENT}
        if done:
            headers["Range"] = f"bytes={done}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                if done and response.status != 206:
                    done = 0  # the server sends it from the start
                size = done + int(response.headers.get("Content-Length") or 0)
                told = done * 20 // size if size else 0
                with open(path, "ab" if done else "wb") as f:
                    for block in iter(lambda: response.read(1 << 20), b""):
                        f.write(block)
                        done += len(block)
                        if size and done * 20 // size > told:
                            told = done * 20 // size
                            print(f"  {told * 5} % of {size / 1e9:.1f} GB", flush=True)
                if size and done != size:
                    raise ConnectionError(f"{done} of {size} bytes came")
                return
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 7:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 7:
                raise


def seconds_of(data):
    with wave.open(io.BytesIO(data)) as sound:
        return sound.getnframes() / sound.getframerate()


def unpack(archive, folder, most_seconds):
    """Writes the recordings short enough into `folder`; their seconds by clip, and what each clip says."""
    seconds, texts, seen = {}, [], 0
    # Read member by member: only the recordings are written, under names made here.
    with tarfile.open(archive, "r|bz2") as members:
        for member in members:
            if member.name == "LJSpeech-1.1/metadata.csv":
                for line in members.extractfile(member).read().decode("utf-8").rstrip("\n").split("\n"):
                    clip, _, said = line.split("|")
                    texts.append((clip, said.strip().lower()))
                continue
            name = CLIP.fullmatch(member.name)
            if not name or not member.isfile():
                continue
            seen += 1
            if seen % 1310 == 0:
                print(f"  {seen * 100 // CLIPS} % of the recordings read", flush=True)
            data = members.extractfile(member).read()
            length = seconds_of(data)
            if length <= most_seconds:
                with open(os.path.join(folder, name[1] + ".wav"), "wb") as f:
                    f.write(data)
                seconds[name[1]] = length
    if seen != CLIPS or len(texts) != CLIPS:
        sys.exit(f"error: the archive gave {seen} recordings and {len(texts)} texts, not {CLIPS}")
    return seconds, texts


def main():
    parser = argparse.ArgumentParser(description="Download LJSpeech and keep the short recordings the example trains on.")
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--out", default=os.path.join(here, "ljspeech"),
                        help="folder to fill (default: examples/datasets/ljspeech, where the example looks)")
    parser.add_argument("--archive", help="LJSpeech-1.1.tar.bz2, when it is there already")
    parser.add_argument("--seconds", type=float, default=6.0, help="the longest recording to keep (default: 6)")
    args = parser.parse_args()

    out = os.path.abspath(args.out)
    table = os.path.join(out, "utterances.csv")
    if os.path.exists(table):
        sys.exit(f"{table} is there already. Delete the folder to make it again.")
    os.makedirs(out, exist_ok=True)
    # All in a folder of its own until it is whole: nothing half made is left where the example looks.
    with tempfile.TemporaryDirectory(dir=out, prefix="making-") as work:
        archive = args.archive
        if not archive:
            archive = os.path.join(work, "LJSpeech-1.1.tar.bz2")
            print("downloading", URL)
            download(URL, archive)
        print("checking the archive")
        found = sha256_of(archive)
        if found != SHA256:
            sys.exit(f"error: {archive} is not the published archive (SHA-256 {found}, expected {SHA256}). "
                     "Nothing was unpacked from it.")
        wavs = os.path.join(work, "wavs")
        os.makedirs(wavs)
        seconds, texts = unpack(archive, wavs, args.seconds)

        rows = []
        for clip, said in texts:
            if clip in seconds and SAID.fullmatch(said):
                rows.append((clip, re.sub(r"\s+", " ", re.sub(r'["()]', "", said)).strip()))
        kept = {clip for clip, _ in rows}
        for clip in seconds:
            if clip not in kept:
                os.remove(os.path.join(wavs, clip + ".wav"))
        if os.path.isdir(os.path.join(out, "wavs")):  # of a run that was stopped before the table
            shutil.rmtree(os.path.join(out, "wavs"))
        os.replace(wavs, os.path.join(out, "wavs"))
        part = os.path.join(work, "utterances.csv")
        with open(part, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["file", "text"])
            writer.writerows((f"wavs/{clip}.wav", said) for clip, said in rows)
        os.replace(part, table)
    hours = sum(seconds[clip] for clip, _ in rows) / 3600
    print(f"done: {len(rows)} recordings, {hours:.1f} hours, in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
