#!/usr/bin/env python3
# TOFIX113
"""Writes cyxwiz-backend/src/algorithms/tokenizer/unicode_tables.inc: the Unicode data the split patterns of
tokenizer files and NFC need (general categories, white space, canonical decompositions, compositions, combining classes).

The tables follow the Unicode version of the Python that runs this script. The version the tokenizer library (0.22) uses
is 16.0: another one is refused, so that a rerun does not change token ids unseen.

Run: python scripts/tokenizer/generate_unicode_tables.py [--check]
"""
import sys
import unicodedata
from pathlib import Path

VERSION = "16.0.0"
OUTPUT = Path(__file__).resolve().parents[2] / "cyxwiz-backend/src/algorithms/tokenizer/unicode_tables.inc"
# The order of unicode_text.h's Category
CATEGORIES = "Lu Ll Lt Lm Lo Mn Mc Me Nd Nl No Pc Pd Ps Pe Pi Pf Po Sm Sc Sk So Zs Zl Zp Cc Cf Cs Co Cn".split()
WHITE_SPACE = [*range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000]


def ranges(items):
    """[(first, last, value)] of neighbours with the same value."""
    out = []
    for code, value in items:
        if out and out[-1][1] == code - 1 and out[-1][2] == value:
            out[-1][1] = code
        else:
            out.append([code, code, value])
    return out


def table(kind, name, rows):
    lines, line = [], "   "
    for row in rows:
        cell = " {" + ", ".join(f"0x{v:X}" for v in row) + "},"
        if len(line) + len(cell) > 118:
            lines.append(line)
            line = "   "
        line += cell
    return f"constexpr {kind} {name}[] = {{\n" + "\n".join([*lines, line]) + "\n};\n"


def main() -> int:
    if unicodedata.unidata_version != VERSION:
        print(f"this Python has Unicode {unicodedata.unidata_version}; the tables are of {VERSION}")
        return 2
    codes = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    categories = ranges((c, CATEGORIES.index(unicodedata.category(chr(c)))) for c in codes
                        if unicodedata.category(chr(c)) != "Cn")
    classes = ranges((c, unicodedata.combining(chr(c))) for c in codes if unicodedata.combining(chr(c)))
    decompositions, compositions = [], []
    for c in codes:
        text = unicodedata.decomposition(chr(c))
        if not text or text.startswith("<"):
            continue
        parts = [int(p, 16) for p in text.split()]
        decompositions.append((c, parts[0], parts[1] if len(parts) > 1 else 0))
        if len(parts) > 1 and unicodedata.normalize("NFC", chr(c)) == chr(c):
            compositions.append((parts[0], parts[1], c))
    text = (f"// Unicode {VERSION}, written by scripts/tokenizer/generate_unicode_tables.py; do not edit.\n"
            + table("ValueRange", "kCategories", categories)
            + table("CodeRange", "kWhiteSpace", [r[:2] for r in ranges((c, 0) for c in WHITE_SPACE)])
            + table("ValueRange", "kCombiningClasses", classes)
            + table("Decomposition", "kDecompositions", decompositions)
            + table("Composition", "kCompositions", sorted(compositions)))
    if "--check" in sys.argv[1:]:
        same = OUTPUT.is_file() and OUTPUT.read_text(encoding="utf-8") == text
        print("unicode tables are current" if same else "unicode tables differ: run this script")
        return 0 if same else 1
    OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.name}: {len(categories)} category ranges, {len(classes)} class ranges, "
          f"{len(decompositions)} decompositions, {len(compositions)} compositions, {len(text)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
