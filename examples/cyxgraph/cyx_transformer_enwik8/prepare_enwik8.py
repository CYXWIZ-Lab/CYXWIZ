"""enwik8 as a CyxWiz causal-LM corpus for the Cyx Transformer Decoder example.

enwik8 is the first 100,000,000 bytes of an English Wikipedia XML dump
(Matt Mahoney's Large Text Compression Benchmark). It is not part of the
repository: this script reads a copy you already have (--source) or downloads
enwik8.zip from the benchmark site, then writes data/enwik8_corpus.csv next to
this script. The data/ folder is ignored by git.

The CSV has the columns the Tokenizer's causal_windows output needs:

  document_id  doc000001, doc000002, ...
  split        train for every row (a vocabulary fitted in the graph must see
               train rows only; the graph's Data Split node makes validation
               and test from the windows)
  text         about --doc-chars characters, cut at a line end

Only the first --chars characters are used (default 5,000,000, a twentieth
of enwik8), so one epoch takes minutes, not hours; --chars 0 uses all of it.

  py -3.12 -I prepare_enwik8.py [--source <enwik8 or enwik8.zip>] [--chars 5000000]
"""
import argparse
import collections
import csv
import io
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "http://mattmahoney.net/dc/enwik8.zip"
SIZE = 100_000_000

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--source", type=Path, help="enwik8 or enwik8.zip you already have; omitted = download " + URL)
parser.add_argument("--out", type=Path, default=HERE / "data" / "enwik8_corpus.csv")
parser.add_argument("--chars", type=int, default=5_000_000, help="characters used from the start of enwik8; 0 = all")
parser.add_argument("--doc-chars", type=int, default=2000, help="characters per document (row)")
args = parser.parse_args()


def read_enwik8(source):
    if source is None:
        zipped = HERE / "data" / "enwik8.zip"
        if not zipped.exists():
            zipped.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {URL} (36 MB) to {zipped}")
            urllib.request.urlretrieve(URL, zipped)
        source = zipped
    raw = source.read_bytes()
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            raw = archive.read("enwik8")
    if len(raw) != SIZE:
        raise SystemExit(f"{source}: {len(raw):,} bytes, expected enwik8's {SIZE:,}")
    return raw.decode("utf-8", errors="replace")


text = read_enwik8(args.source)
if args.chars:
    text = text[:args.chars]

# Documents of about --doc-chars characters, each ending at a line end.
documents, start = [], 0
while start < len(text):
    end = min(start + args.doc_chars, len(text))
    if end < len(text):
        cut = text.rfind("\n", start + args.doc_chars // 2, end)
        end = cut + 1 if cut != -1 else end
    documents.append(text[start:end])
    start = end

args.out.parent.mkdir(parents=True, exist_ok=True)
with args.out.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle, quoting=csv.QUOTE_MINIMAL)
    writer.writerow(["document_id", "split", "text"])
    for index, document in enumerate(documents, 1):
        writer.writerow([f"doc{index:06d}", "train", document])

counts = collections.Counter(text)
# The graph's vocabulary is 256: 4 special tokens and the 252 most frequent
# characters; the rest become the unknown token.
top = sum(n for _, n in counts.most_common(252))
print(f"{len(documents):,} documents, {len(text):,} characters, {len(counts):,} distinct characters; "
      f"the 252 most frequent cover {top / len(text):.4%} -> {args.out}")
