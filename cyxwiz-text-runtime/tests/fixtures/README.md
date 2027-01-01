# Fixed cases for the module's own tests

Each `*.case` file is one small model: its plan, how its weights are filled,
a text, and the scores the model gives. The Engine's tests write these files
from the model's own layers and the plain reference that runs a plan
(`test_text_runtime_module --write-cases <this folder>`), and check on every
run that the files here are what they would write. The module's tests read
them without the Engine, so the module is compared with the model without
linking it.

Do not edit a case by hand: write the files again.

## The file

Text, UTF-8, lines end with `\n`. Numbers are written with `%.9g` (32-bit
floats) or `%.17g` (scores), whole numbers in full.

```
text runtime case 1
name <words without a space>
seed <whole number below 2^64>
fill <weight name> <offset> <amplitude>
...                                         one line for each weight of the plan, in the plan's order
tokens <count> : <token> <token> ...
scores <position> : <number> <number> ...   the scores after the tokens 0 .. position; one line for each position checked
...
plan
<the plan's text, to the end of the file>
```

## How a weight is filled

Number `i` of a weight counts through the plan's shape of it with the last
dimension changing fastest (number (r, c) of a `[rows, columns]` weight is
`i = r * columns + c`). All arithmetic on whole numbers is 64-bit unsigned and
wraps.

```
h      = FNV-1a 64 of the weight's name (offset basis 14695981039346656037, prime 1099511628211), xor seed
x      = h + i
x      = x + 0x9E3779B97F4A7C15
x      = (x xor (x >> 30)) * 0xBF58476D1CE4E5B9
x      = (x xor (x >> 27)) * 0x94D049BB133111EB
x      = x xor (x >> 31)
u      = (x >> 11) / 2^53                    as a double, in [0, 1)
value  = float(offset + amplitude * (2 * u - 1))
```

`offset` and `amplitude` are read as doubles, and the sum is rounded to a
32-bit float once, at the end. Every number of a weight is filled this way,
also the row of a token whose value the plan says is zeros: the plan's
`zeros for token` decides what that token gives, not the row.

## What a test checks

The module, given the plan and the weights filled this way, reads the tokens
and must give each `scores` line within 1e-4, with the same best score. It
must give the same when the text is read whole, one token at a time, and
again after an earlier position is given anew.
