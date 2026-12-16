kind: fixed
area: training
page: user-guide/training/labels-and-targets.md

A binary loss (BCE, BCE with Logits) on image or audio class folders with other than two classes is refused when the run starts, naming the classes, with the message the compile already showed on an image Data Input. Before, an audio set of three classes trained on the targets 0, 1 and 2 with no word, and an image set was refused only at compile.
