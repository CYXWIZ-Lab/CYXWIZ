#pragma once

// A sound of any length through a model that takes a piece at a time (Clean a
// Recording): the pieces overlap, and each fades into the next, so no seam is
// heard and the memory the model needs does not grow with the sound.
//
// Pure: no ImGui, no device.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace cyxwiz {

// Where a sound is cut. Every piece has `piece` samples but the last, which
// ends with the sound; a sound no longer than `piece` is one piece.
//
// Of the samples two pieces share, a quarter at each end comes from one of them
// alone, so what a model makes of a piece's first and last moments, where it
// has not heard what is beside them, is not used; the half between fades from
// one into the other. The two shares add up to 1 at every sample.
struct SoundPieces {
    int64_t piece = 0;
    int64_t step = 0;  // from one piece's first sample to the next one's

    // Pieces of `piece` samples that share at least `overlap` of them, each
    // starting a multiple of `hop` samples into the sound: on its frames, so a
    // frame inside a piece is the frame of the whole sound. Throws
    // std::invalid_argument when that leaves no step.
    static SoundPieces Of(int64_t piece, int64_t overlap, int64_t hop);

    size_t Count(int64_t samples) const;
    int64_t First(size_t index) const { return static_cast<int64_t>(index) * step; }
    // The samples of piece `index` of a sound of `samples`.
    int64_t Length(size_t index, int64_t samples) const;
};

// What a model makes of `count` pieces of `samples` samples, one after another
// in `pieces`: as many values, in the same order.
using PieceModel =
    std::function<std::vector<float>(const std::vector<float>& pieces, size_t count, int64_t samples)>;

// `sound` through `model`, sample for sample as long as it went in. Pieces of
// one length go together, `at_once` of them at most. `go_on` is asked before
// each such batch, with the pieces done and all there are; false ends it.
// False: it was ended, and `made` holds nothing of use.
bool RunInPieces(const std::vector<float>& sound, const SoundPieces& pieces, size_t at_once, const PieceModel& model,
                 const std::function<bool(size_t done, size_t count)>& go_on, std::vector<float>& made);

}  // namespace cyxwiz
