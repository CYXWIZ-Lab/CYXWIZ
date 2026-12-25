kind: added
area: extending
page: sdk/cpp-api/cyxwiz/audio_dsp.md

`cyxwiz/audio_dsp.h` adds `KaldiFbank(waveforms, spec)`, Kaldi's log mel filterbank features as `torchaudio.compliance.kaldi.fbank` computes them without dither, with a second form that takes each clip's own length, `KaldiFbankSpec`, `ValidateKaldiFbank` and `KaldiFrameCount`; and `Preemphasis(waveforms, coefficient = 0.97)`, torchaudio's `preemphasis`, also with lengths. For features that match a model trained with Kaldi, multiply waveforms in -1 to 1 by 32768 first. Additive: the plugin API version does not change.
