kind: added
area: extending
page: sdk/cpp-api/cyxwiz/sequential.md

`cyxwiz/sequential.h` adds `DurationAverageModule`: one value per frame (a pitch, say) averaged over each token's frames, on the device. It reads Values and optional Weights per frame and whole Durations per token, and gives `[batch, tokens, 1]`; a token whose weights sum to 0 gets 0. It is the way back from what `LengthRegulatorModule` does. When Values is empty, as when a model speaks, its Predicted input passes through instead, plus the shift set with `SetPredictedShift`. No gradient flows to any of its inputs.
