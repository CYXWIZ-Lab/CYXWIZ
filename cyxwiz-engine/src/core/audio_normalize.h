#pragma once

// Normalize on audio features, applied and undone: the formula and its inverse
// side by side, for the batches a model trains on (PreparedAudioReader) and for
// the Mel a speech model makes (SpeakModel). Features are (bins, frames, clips)
// on the calling thread's ArrayFire device.

#include "fitted_step.h"

namespace af {
class array;
}

namespace cyxwiz {

// Same: one mean and one standard deviation for every bin. `std_dev` as
// NormalizeDivisor gives it (never 0).
af::array NormalizeAudio(const af::array& features, float mean, float std_dev);
af::array UndoNormalizeAudio(const af::array& normalized, float mean, float std_dev);

// Per bin: each bin by its own, (bins) values each (AudioBinValues).
af::array NormalizeAudio(const af::array& features, const af::array& mean, const af::array& std_dev);
af::array UndoNormalizeAudio(const af::array& normalized, const af::array& mean, const af::array& std_dev);

// The fitted statistics as the device reads them: float32 (bins), the means
// and the standard deviations.
void AudioBinValues(const AudioBinStatistics& statistics, af::array& mean, af::array& std_dev);

}  // namespace cyxwiz
