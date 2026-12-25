kind: added
area: extending
page: sdk/sdk-contents.md

`cyxwiz/audio_dsp.h`: `GriffinLim` takes a last argument `on_step`, and `MelToAudioOptions` holds one: a `GriffinLimCallback`, `bool(int step, int steps)`, called before each step once the device has finished the step before it. Use it for a progress line; return false to stop, and the result is an empty array. Without it nothing changes. `cyxwiz/sequential.h`: `LengthRegulatorModule::SpeakDurations` refuses predictions that are not finite numbers on a real token (`std::domain_error`) and a row of more than `max_frames` frames (`std::length_error`, 1048576 unless given), before anything of that length is made; the frames of ordinary predictions are unchanged. `SetDurationScale`, `SetMaxSpeakFrames` and `LastDurations` set and read them on a module already built. The two position modules, `PositionalEncodingModule` and `LearnedPositionalEmbeddingModule`, name the sequence's length and their limit when it is too long.
