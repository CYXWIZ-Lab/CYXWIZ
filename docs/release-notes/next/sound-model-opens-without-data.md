kind: fixed
area: deployment
page: concepts/model-formats.md

**A saved model of recordings opens where its data set is not loaded.** A `.cyxmodel` package with a recurrent, Conv1D, attention or pooling layer on a Mel Spectrogram, MFCC or Spectrogram, or a Conv1D on the raw waveform, was refused with "Shape mismatch for layer0..." or "Conv1D ... needs its [L, C] input sample" unless its recordings were loaded, noise removal, speaker and matching pairs models among them. So was one with a Tensor Sum, Mean, Max, Min, Prod, Var or Std over the frames, or a Tensor Index Select of a frame. How many values a frame has is now taken from the feature node's settings, and the package gives back the weights it was saved with. A model with a Flatten still needs its data set, because its size follows from how long a recording is; the message now names the layer and the data set. The PyTorch code export of a Conv1D with a Batch Norm no longer needs the recordings loaded either.
