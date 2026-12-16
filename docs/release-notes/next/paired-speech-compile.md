kind: added
area: graph-editor
page: user-guide/training/speech-data.md

A graph on a paired speech Data Input's pins now compiles: Compile binds the text, speaker, audio and durations pins each to an input of the model, the loss's target or nothing, and builds the model as a graph with several inputs. It refuses by name what a run cannot read: the speaker pin without a speaker column, the durations pin in Align mode, a padded part as the target, a pin both into the model and the targets, the Data Loader's Data or Labels wired, a wired Validation or Test set, speakers with no Train rows on a wired speaker pin, and an Embedding smaller than the text's tokens or the speakers. Train and Run Test still refuse such a graph: this build cannot train or test it yet. Two Data Inputs into one model are refused with new words that point to one Data Input's pins.
