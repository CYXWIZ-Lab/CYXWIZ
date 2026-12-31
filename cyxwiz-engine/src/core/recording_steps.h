#pragma once

// What a run does once to every recording, whole, before a clip is cut from it:
// a Voice Activity takes its silence out, an Even Out the Level brings it to
// one level, in the order the graph has them. The one place that does it, for
// the prepared audio set, the clips Data Studio shows and a cleaned recording.
// No node: nothing is done.

#include "prepared_audio_set.h"  // PreparedAudioActivity

#include <arrayfire.h>

#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz {

bool HasRecordingSteps(const AudioPreprocessingConfig& config);

// Every setting of the steps, in words, a line each in their order: another
// text is another sound. Empty without steps.
std::string RecordingStepsText(const AudioPreprocessingConfig& config, int sample_rate);
// The line of each alone.
std::string VoiceActivityText(const AudioVoiceActivity& activity, int sample_rate);
std::string LevelStepText(const AudioLevel& level);

// Why recordings at this rate cannot go through the steps; empty when they can.
std::string RecordingStepsRefusal(const AudioPreprocessingConfig& config, int sample_rate);

// The samples a batch must be long at least for the steps.
int64_t RecordingStepsLeastSamples(const AudioPreprocessingConfig& config, int sample_rate);

// Working memory of the steps for a recording of `samples`, beside it.
uint64_t RecordingStepsBytes(const AudioPreprocessingConfig& config, uint64_t samples);

// The recordings `waves` (samples, clips) after the steps: each one's `own`
// samples in, and what is left of them out, at the front. A recording a Voice
// Activity finds nothing in stays as it is: taking its row out would change the
// split. `counted` is told what the Voice Activity left; `gains`, when given,
// gets the factor each recording was multiplied by (1 without the step).
af::array RunRecordingSteps(const af::array& waves, std::vector<int32_t>& own, int sample_rate,
                            const AudioPreprocessingConfig& config, PreparedAudioActivity& counted,
                            std::vector<float>* gains = nullptr);

}  // namespace cyxwiz
