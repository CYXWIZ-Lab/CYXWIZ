kind: added
area: training
page: user-guide/training/speech-data.md

The PyTorch code export now writes a graph on a paired speech Data Input's pins: its `forward` takes one argument per pin the model reads, named after the pin and in pin order (`forward(self, text, speaker)`), and the node each pin feeds reads its own argument. Each padded part's lengths reach only the layers its pin feeds: the text's are counted from its pad id 0, with its own key padding for an attention or Transformer Encoder, and the audio's come beside it as `audio_lengths=None`. The audio argument is the feature node's frames, which the Engine's batches compute. The example training loop unpacks each batch in the same order. Before, such a graph exported as one input `x` given to every pin. TensorFlow, Keras and PyCyxWiz now refuse it by name. A graph with one input exports as before.
