kind: added
area: extending
page: sdk/cpp-api/cyxwiz/audio_dsp.md

`cyxwiz/audio_dsp.h` adds `VoiceActivity(waveforms, lengths, spec, activity)`, which marks the frames of each clip that stand out from the clip's own background noise, with a hold time so soft beginnings and ends stay, and `TrimSilence(waveforms, lengths, activity, spec, trim, kept)`, which takes away the silence at the ends or everywhere and gives the new lengths. It finds sound, not speech: music passes, and a sound that goes on through the whole clip counts as background. Additive: the plugin API version does not change.
