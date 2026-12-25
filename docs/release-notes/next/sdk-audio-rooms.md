kind: added
area: extending
page: sdk/cpp-api/cyxwiz/audio_dsp.md

`cyxwiz/audio_dsp.h` adds what noise and room mixing need, on the device and batched over clips: `Convolve(waveforms, kernels)` (torchaudio's `fftconvolve`, up to 2^20 taps, working memory about one more copy of the clips), `AddRoomEcho(waveforms, responses, lengths)` (a room impulse response's echo added to each clip; the direct sound is the clip itself, sample for sample, so the clean clip stays an exact training target), `MakeRoomResponses(taps, sample_rate, rooms)` (rooms made from noise that dies away, from a decay time, a direct-to-echo ratio and a key) and `RecordingPieces(recordings, pieces, samples)` (pieces of noise recordings held in one vector, for `AddNoise`). Additive: the plugin API version does not change.
