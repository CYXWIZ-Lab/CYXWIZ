"""Prepare the voices for cyxgraph/speaker_verification: one folder per person.

The example learns to tell people apart by voice. It trains on Mini
LibriSpeech, two small parts of LibriSpeech (people reading books aloud,
16 kHz, FLAC): dev-clean-2 (26 people, 1,089 clips) and train-clean-5
(28 people, 1,519 clips). No person is in both. This script downloads the two
archives over HTTPS, no sign-in, checks their SHA-256, and writes

  <out>/<person>/<person>-<chapter>-<clip>.flac     54 people, 2,608 clips
  <out>/clips.csv                                   every clip, its person and archive

A person is a LibriSpeech reader number, such as 1272.

LibriSpeech: V. Panayotov, G. Chen, D. Povey, S. Khudanpur, "Librispeech: an
ASR corpus based on public domain audio books", ICASSP 2015. Mini LibriSpeech:
https://www.openslr.org/31, CC BY 4.0. The clips are not in the repository.

    python examples/datasets/make_librispeech_voices.py [--out FOLDER]
        [--archives FOLDER]

About 440 MB are downloaded, and the clips take as much again. The archives are
deleted once their clips are written; --archives names a folder that has them
already, which is only read. A rerun downloads only an archive of which a clip is
missing. Only the standard library is needed.
"""

import argparse
import csv
import hashlib
import os
import re
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request

USER_AGENT = "cyxwiz-example-data/1.0 (speaker verification sample builder)"
SOURCE = "https://www.openslr.org/resources/31/"
# name, SHA-256, people, clips
ARCHIVES = (
    ("dev-clean-2", "176ec501490eced2d6c1f89f4f0ddc7dfe799e649e5322f8ba49fe3ff50c8012", 26, 1089),
    ("train-clean-5", "47805806c8b15f7549f3c51bd6b7da72ec0128a34d32830c8014a88658c0292d", 28, 1519),
)
# LibriSpeech/dev-clean-2/1272/128104/1272-128104-0000.flac
CLIP = re.compile(r"LibriSpeech/(?P<set>[\w-]+)/(?P<person>\d+)/\d+/(?P<name>(?P=person)-\d+-\d+\.flac)")
LIST = "clips.csv"


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(path, expected):
    """`path`, when its content is the published archive's."""
    found = sha256_of(path)
    if found != expected:
        sys.exit(f"error: {path} is not the published archive (SHA-256 {found}, expected {expected}). "
                 "Nothing was unpacked from it. Delete it and try again.")
    return path


def download(url, path):
    """Fetches `url` to `path`, from the start again when the connection drops."""
    for attempt in range(5):
        if attempt:
            time.sleep(min(30, 2 ** attempt))
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, open(path, "wb") as f:
                size = int(response.headers.get("Content-Length") or 0)
                done = told = 0
                for block in iter(lambda: response.read(1 << 20), b""):
                    f.write(block)
                    done += len(block)
                    if size and done * 10 // size > told:
                        told = done * 10 // size
                        print(f"  {told * 10} % of {size / 1e6:.0f} MB")
                if size and done != size:
                    raise ConnectionError(f"{done} of {size} bytes came")
                return
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 4:
                raise


def unpack(archive, out):
    """Writes the archive's clips into a folder per person; (person, name, bytes) of each."""
    clips = []
    # Read member by member: only the clips are written, under names made here.
    with tarfile.open(archive, "r|gz") as members:
        for member in members:
            clip = CLIP.fullmatch(member.name)
            if not clip or not member.isfile():
                continue
            folder = os.path.join(out, clip["person"])
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, clip["name"])
            data = members.extractfile(member).read()
            with open(path + ".part", "wb") as f:  # stopped halfway: no clip is cut short
                f.write(data)
            os.replace(path + ".part", path)
            clips.append((clip["person"], clip["name"], len(data)))
    return clips


def listed(out):
    """The clips an earlier run wrote, by archive, of those that are all still there."""
    path = os.path.join(out, LIST)
    by_archive = {}
    if os.path.isfile(path):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                person, name = row["file"].split("/")
                by_archive.setdefault(row["archive"], []).append((person, name, int(row["bytes"])))

    def there(clip):
        path = os.path.join(out, clip[0], clip[1])
        return os.path.isfile(path) and os.path.getsize(path) == clip[2]

    return {archive: clips for archive, clips in by_archive.items() if all(there(clip) for clip in clips)}


def main():
    parser = argparse.ArgumentParser(description="Download Mini LibriSpeech and arrange it as one folder per person.")
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--out", default=os.path.join(here, "librispeech_voices"),
                        help="folder to fill (default: examples/datasets/librispeech_voices, where the example looks)")
    parser.add_argument("--archives", help="folder that has dev-clean-2.tar.gz and train-clean-5.tar.gz already")
    args = parser.parse_args()

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    have = listed(out)
    written = {}
    for name, sha256, people, count in ARCHIVES:
        file = name + ".tar.gz"
        if len(have.get(name, [])) == count:
            print(f"{name}: its {count} clips are there")
            written[name] = have[name]
            continue
        if args.archives:
            clips = unpack(checked(os.path.join(args.archives, file), sha256), out)
        else:
            with tempfile.TemporaryDirectory(dir=out, prefix="download-") as folder:
                print(f"{name}: downloading {SOURCE + file}")
                path = os.path.join(folder, file)
                download(SOURCE + file, path)
                clips = unpack(checked(path, sha256), out)
        if len(clips) != count or len({person for person, _, _ in clips}) != people:
            sys.exit(f"error: {file} gave {len(clips)} clips, not {count} of {people} people")
        print(f"{name}: {count} clips of {people} people")
        written[name] = clips

    with open(os.path.join(out, LIST), "w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(["file", "person", "archive", "bytes", "source", "licence"])
        for archive, clips in written.items():
            rows.writerows([f"{person}/{name}", person, archive, size, "https://www.openslr.org/31", "CC BY 4.0"]
                           for person, name, size in sorted(clips))
    print("done:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
