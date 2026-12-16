kind: added
area: training
page: user-guide/training/speech-data.md

A paired speech model that does not read the audio, such as a durations model on the text, now compiles. Link the Data Loader's audio pin to a Mel Spectrogram (or a Spectrogram or MFCC) and leave its output unlinked: the model does not read it, and its settings give each recording's frames, which the durations are counted in. Compile says so in an Info line on the node, and its card in Properties says it gives the frames. A Normalize after such a node is not applied. Two such nodes are refused by name, as Compile cannot tell which one counts the frames; beside a feature node the model reads, an unread one is named as not read. A graph with no feature node on the audio pin is still refused, now in words that say what to link.
