kind: added
area: graph-editor
page: user-guide/training/speech-data.md

On a paired speech Data Input each padded pin carries its own lengths: the text's reach the layers the text pin feeds and the audio's the layers after its Mel Spectrogram, so an LSTM, attention, Transformer Encoder or Global Avg / Max Pool reads each row up to its own pin's length. The speaker has none, and a speaker broadcast over every token passes none on. A layer that reads lengths and that two padded pins reach is refused at Compile, naming it and both pins ("is reached by the text and the audio lengths: a layer masks by one"). The Data Input's Properties names, per padded pin, the layers that read its lengths, and a layer's Sequence lengths row names the pin they come from.
