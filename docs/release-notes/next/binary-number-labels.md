kind: changed
area: training
page: user-guide/training/labels-and-targets.md

A binary loss (BCE, BCE with Logits) now reads a number label column the way it reads a text one. Values between 0 and 1 are kept as they are (0 / 1, or probabilities); exactly two other whole values (1 and 2, or -1 and +1) are numbered 0 and 1 in number order; anything else (a third value, a value outside 0..1 that is not one of two whole values) stops the run, naming the column and the values, as PyTorch's BCE refuses a target outside [0, 1]. Before, such numbers were the targets as they were: a 1 / 2 column trained on targets 1 and 2 (BCE with Logits gave a negative loss) and a 0 / 1 / 2 column trained without a word, so results change for these graphs. A table loaded in memory is checked when the graph compiles too.
