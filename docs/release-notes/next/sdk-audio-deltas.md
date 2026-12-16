kind: added
area: extending
page: sdk/sdk-contents.md

`cyxwiz/audio_dsp.h` adds `ComputeDeltas(features, win_length = 5)`, torchaudio's `compute_deltas` (replicate padding) along the frames of `(bins, frames, clips)` features on the device: `d_t = sum_{k=1..N} k (c_{t+k} - c_{t-k}) / (2 sum k^2)`, `N = (win_length - 1) / 2`, so an even window computes as one frame less, as in torchaudio; a window below 3 throws. Call it again on its result for the delta-deltas. A second form, `ComputeDeltas(features, lengths, win_length)`, takes each clip's own frame count: the frame repeated past the end is the clip's own last frame, the frames after it are 0, and nothing after it is read (NaN or infinity there changes nothing). It runs one pass per `k` (`N` passes, each evaluated before the next), so its time grows with the window and its memory beside the input and output stays at two shifted copies.
