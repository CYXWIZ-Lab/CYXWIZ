#pragma once

// The scale of a paired speech set's pitch (TOFIX251 251.20b): the model reads
// z = (ln Hz - mean) / std, the mean and std over the voiced frames of the Train
// recordings, each speaker by their own or one pair for the whole set. Fitted
// once and kept with the model (fitted_step.h, kAudioPitchStatistics). A frame
// with no pitch (0 Hz: silence, noise, an unvoiced sound) is in no statistic
// and stays 0. Equal steps of z are equal steps in the ear: a shift by s
// semitones is s ln 2 / 12 / std.

#include "fitted_step.h"

#include <arrayfire.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyxwiz {

class PreparedAudioReader;

struct PitchStatistics {
    struct Part {
        double mean = 0.0;  // of ln Hz
        double std = 1.0;   // population; 1 when the pitch never changes
        size_t frames = 0;  // the voiced Train frames they are over
        bool operator==(const Part&) const = default;
    };
    Part whole;                  // every speaker together
    std::vector<Part> speakers;  // by speaker id; empty: `whole` scales every recording

    // What scales a recording of `speaker`: their own, or the whole set's for
    // a speaker the Train rows do not have (-1) or never heard voiced.
    const Part& Of(int32_t speaker) const {
        return speaker >= 0 && static_cast<size_t>(speaker) < speakers.size() &&
                       speakers[static_cast<size_t>(speaker)].frames > 0
                   ? speakers[static_cast<size_t>(speaker)]
                   : whole;
    }
};

// Fitted on `train`'s rows as `reader` (a PitchFeatureOf reader) gives them,
// 0 Hz left out. `speaker`: each of those rows' speaker id, of `speakers`; no
// speakers: the whole set's pair alone. Throws "stopped ..." when `stopped`
// says so, and when no Train frame has a pitch, naming the range.
PitchStatistics FitPitchStatistics(PreparedAudioReader& reader, const std::vector<size_t>& train,
                                   const std::vector<int32_t>& speaker, size_t speakers,
                                   const std::function<bool()>& stopped = {});

// `hz` (1, frames, clips), 0 where unvoiced, as the model reads it: clip c by
// scale[c], 0 where unvoiced. `voiced` gets 1 where there is a pitch, 0
// elsewhere.
af::array NormalizePitch(const af::array& hz, const std::vector<PitchStatistics::Part>& scale, af::array& voiced);

FittedStep PitchStatisticsStep(const PitchStatistics& statistics, const std::string& node, size_t clips);
// Throws when the state is not one.
PitchStatistics PitchStatisticsOf(const FittedStep& step);

}  // namespace cyxwiz
