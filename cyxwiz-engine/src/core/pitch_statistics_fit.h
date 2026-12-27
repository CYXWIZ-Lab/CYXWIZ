#pragma once

// Fitting the scale of a paired speech set's pitch on its recordings
// (pitch_statistics.h). Apart from it because a saved model only reads the
// scale back, and that needs no reader of recordings.

#include "pitch_statistics.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace cyxwiz {

class PreparedAudioReader;

// Fitted on `train`'s rows as `reader` (a PitchFeatureOf reader) gives them,
// 0 Hz left out. `speaker`: each of those rows' speaker id, of `speakers`; no
// speakers: the whole set's pair alone. Throws "stopped ..." when `stopped`
// says so, and when no Train frame has a pitch, naming the range.
PitchStatistics FitPitchStatistics(PreparedAudioReader& reader, const std::vector<size_t>& train,
                                   const std::vector<int32_t>& speaker, size_t speakers,
                                   const std::function<bool()>& stopped = {});

}  // namespace cyxwiz
