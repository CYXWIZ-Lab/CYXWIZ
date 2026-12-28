kind: added
area: engine
page: user-guide/training/speech-data.md

**A Mel to Audio node names the sound of a speech model.** Wire it from the layer trained against the recordings' Mel: it says which output Speak turns into sound, and holds the settings Speak starts from (Griffin-Lim steps, momentum, Mel refinement). Compile checks the wire and names the layer to use when it is wrong. The node takes no part in training: a run gives the same weights with and without it, and adding it does not stop a run from being resumed. The Speak window reads it from the trained checkpoint.
