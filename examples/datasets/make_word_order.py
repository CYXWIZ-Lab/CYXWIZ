#!/usr/bin/env python3
"""Writes word_order.csv: made-up sentences whose class only the order of the
words tells, for the text CNN example
(cyxgraph/branching/text_cnn_word_order.cyxgraph).

Each sentence has two parts, one with "always" and one with "never", and two
opposite adjectives:

  the guests always found it good at the weekend and the critics never found
  it bad during the winter                                         positive
  the guests always found it bad at the weekend and the critics never found
  it good during the winter                                        negative

"always good" and "never bad" are positive, "always bad" and "never good"
negative; the two parts always agree. Each sentence is written with its twin,
where the adjectives change places: the same words, the other class. So a
model that only counts words cannot do better than a guess.

From "always" or "never" to its adjective is a phrase of 3, 4 or 5 words
("always felt good", "always found it good", "always said it was good"), a
third of the pairs each. Both parts have the same words in between, so only a
window over the whole phrase tells which adjective goes with which word. Six
words stand between the adjective of the first part and the "always" or
"never" of the second.

The same file comes out on every machine (a fixed seed). Python 3.8 or later,
nothing to install:

    python examples/datasets/make_word_order.py [file]
"""

import csv
import random
import sys
from pathlib import Path

SEED = 2514
PAIRS = 900

ADJECTIVES = [("good", "bad"), ("great", "awful"), ("pleasant", "dull"), ("perfect", "poor")]
# The words between "always" / "never" and the adjective, by the phrase's length.
MIDDLES = {
    3: ["felt", "looked", "seemed"],
    4: ["found it", "called it", "thought it"],
    5: ["said it was", "wrote it was", "felt it was"],
}
SUBJECTS = {
    3: ["the rooms", "the food", "the music", "the service", "the garden", "the beach"],
    4: ["the guests", "the critics", "the students", "the visitors", "our friends", "our neighbours"],
    5: ["the guests", "the critics", "the students", "the visitors", "our friends", "our neighbours"],
}
TIMES = ["at the weekend", "in the morning", "during the winter", "after the storm", "before the holidays",
         "on that street"]


def write(path):
    rng = random.Random(SEED)

    def pick(items):
        return items[int(rng.random() * len(items))]

    def two(items):
        first = pick(items)
        return first, pick([item for item in items if item != first])

    rows, seen = [], set()
    while len(rows) < 2 * PAIRS:
        length = 3 + (len(rows) // 2) % 3
        subjects, times = two(SUBJECTS[length]), two(TIMES)
        middle = pick(MIDDLES[length])
        words = ("always", "never") if rng.random() < 0.5 else ("never", "always")
        good, bad = pick(ADJECTIVES)

        def sentence(first, second):
            return (f"{subjects[0]} {words[0]} {middle} {first} {times[0]} and "
                    f"{subjects[1]} {words[1]} {middle} {second} {times[1]}")

        pair = sentence(good, bad), sentence(bad, good)
        if pair[0] in seen:
            continue
        seen.add(pair[0])
        always_first = words[0] == "always"
        rows.append((pair[0], "positive" if always_first else "negative"))
        rows.append((pair[1], "negative" if always_first else "positive"))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["sentence", "opinion"])
        writer.writerows(rows)
    print(f"{path}: {len(rows)} sentences")


if __name__ == "__main__":
    write(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("word_order.csv"))
