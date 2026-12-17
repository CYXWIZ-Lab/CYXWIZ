#!/usr/bin/env python3
"""The grouped split (split_partitioning.h, AssignGroupedSplitPartitions) worked
out in Python without the Engine: rows kept together by group (a speaker, a
recording, a group column), every row of a group in one part.

The rule, ported line by line:
  1. a group is a value of the row's group number; a number below 0 is a group
     of its row alone;
  2. each part's row total is the unstratified split's (counts_per_class with
     one class, imported from generate_data_parity_fixtures.py: the same port
     the other split fixtures use);
  3. shuffled: the groups by number (rows alone after them, by row), then
     Fisher-Yates on std::mt19937_64(seed) (portable_random.py); unshuffled:
     in order of their first row;
  4. each group to the part asked for (share above 0) furthest below its
     total; ties Train, Validation, Test;
  5. while a part asked for has no group, the part with the most groups (at
     least two; ties the first) gives it its smallest group (ties the one
     placed last).

Writes fixtures/grouped_split_reference.json: per case the group number of
every row, the shares, shuffle, seed, and each row's part (0 train,
1 validation, 2 test). The rows' groups are drawn here from a portable
generator, so the file does not depend on numpy's.

    python generate_grouped_split_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from generate_data_parity_fixtures import counts_per_class
from portable_random import MT19937_64, below, shuffle

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "grouped_split_reference.json"


def grouped_split(group_of_row: list[int], shares, shuffled: bool, seed: int) -> list[int]:
    """AssignGroupedSplitPartitions."""
    rows = len(group_of_row)
    if rows == 0:
        return []
    target = counts_per_class([rows], shares, seed)[0]
    # The shares in float32, as split_partition_detail::Normalize computes them.
    s = [np.float32(x) for x in shares]
    total32 = s[0] + s[1] + s[2]
    asked = [float(x / total32) > 0.0 for x in s] if total32 > 0 else [True, True, True]

    groups: list[dict] = []
    index_of: dict[int, int] = {}
    for row, number in enumerate(group_of_row):
        if number < 0:
            groups.append({"number": -1, "first": row, "members": [row]})
            continue
        if number not in index_of:
            index_of[number] = len(groups)
            groups.append({"number": number, "first": row, "members": []})
        groups[index_of[number]]["members"].append(row)

    order = list(range(len(groups)))
    if shuffled:
        order.sort(key=lambda g: (groups[g]["number"] < 0,
                                  groups[g]["number"] if groups[g]["number"] >= 0 else 0,
                                  groups[g]["first"]))
        shuffle(order, MT19937_64(seed))

    part_of = [0] * len(groups)
    position_of = [0] * len(groups)
    rows_in = [0, 0, 0]
    groups_in = [0, 0, 0]
    for k, g in enumerate(order):
        best, best_deficit = -1, 0
        for p in range(3):
            if not asked[p]:
                continue
            deficit = target[p] - rows_in[p]
            if best < 0 or deficit > best_deficit:
                best, best_deficit = p, deficit
        part_of[g] = best
        position_of[g] = k
        rows_in[best] += len(groups[g]["members"])
        groups_in[best] += 1

    while True:
        empty = next((p for p in range(3) if asked[p] and groups_in[p] == 0), -1)
        if empty < 0:
            break
        donor = -1
        for p in range(3):
            if groups_in[p] >= 2 and (donor < 0 or groups_in[p] > groups_in[donor]):
                donor = p
        if donor < 0:
            break
        smallest = -1
        for g in range(len(groups)):
            if part_of[g] != donor:
                continue
            size = len(groups[g]["members"])
            if (smallest < 0 or size < len(groups[smallest]["members"])
                    or (size == len(groups[smallest]["members"]) and position_of[g] > position_of[smallest])):
                smallest = g
        moved = len(groups[smallest]["members"])
        part_of[smallest] = empty
        rows_in[donor] -= moved
        rows_in[empty] += moved
        groups_in[donor] -= 1
        groups_in[empty] += 1

    out = [0] * rows
    for g, group in enumerate(groups):
        for row in group["members"]:
            out[row] = part_of[g]
    return out


def drawn_groups(rows: int, groups: int, seed: int, alone_every: int = 0) -> list[int]:
    """Each row's group, drawn: sizes vary, rows of a group are scattered."""
    rng = MT19937_64(seed)
    out = []
    for row in range(rows):
        if alone_every and row % alone_every == alone_every - 1:
            out.append(-1)
        else:
            # Squaring the draw makes low numbers (large groups) more likely.
            u = below(rng, groups * groups)
            out.append(int(u ** 0.5))
    return out


def speakers(per_speaker: int, speaker_count: int, classes: int) -> list[int]:
    """Rows in class-folder order (class, then speaker, then take), as the
    spoken digits set lists them; the group is the speaker."""
    out = []
    for _ in range(classes):
        for s in range(speaker_count):
            out.extend([s] * (per_speaker // classes))
    return out


def main() -> None:
    cases = [
        ("four_speakers", speakers(100, 4, 10), (0.8, 0.1, 0.1), True, 42),
        ("four_speakers_unshuffled", speakers(100, 4, 10), (0.8, 0.1, 0.1), False, 42),
        ("drawn_40_groups", drawn_groups(500, 40, 2286), (0.7, 0.15, 0.15), True, 7),
        ("drawn_40_groups_unshuffled", drawn_groups(500, 40, 2286), (0.7, 0.15, 0.15), False, 7),
        ("drawn_with_rows_alone", drawn_groups(300, 25, 11, alone_every=7), (0.6, 0.2, 0.2), True, 3),
        ("one_large_group", [0] * 200 + list(range(1, 51)), (0.8, 0.1, 0.1), True, 5),
        ("two_groups_three_parts", [0] * 30 + [1] * 10, (0.8, 0.1, 0.1), True, 1),
        ("no_validation", drawn_groups(120, 12, 9), (0.8, 0.0, 0.2), True, 9),
        ("ratios_not_summing_to_one", drawn_groups(90, 15, 4), (0.7, 0.2, 0.2), True, 4),
    ]
    fixture = {"schema_version": SCHEMA_VERSION, "cases": {}}
    for name, groups, shares, shuffled, seed in cases:
        partition = grouped_split(groups, shares, shuffled, seed)
        fixture["cases"][name] = {"groups": groups, "shares": list(shares), "shuffle": shuffled, "seed": seed,
                                  "partition": partition}
        print(f"{name}: {len(groups)} rows, {len(set(g for g in groups if g >= 0))} groups -> "
              f"{[partition.count(p) for p in range(3)]}")
    OUTPUT.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
