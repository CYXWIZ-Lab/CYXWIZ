#pragma once

#include "data_registry.h"
#include "graph_compiler.h"
#include "pins_batcher.h"
#include "pitch_statistics.h"
#include "prepared_audio_reader.h"
#include "sample_split.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

class RecordingsSound;

/**
 * RecordingsBatcher: the batches of a set of recordings with their texts, a
 * table whose columns are Sound, Text, Category and Number list, joined by the
 * one batcher of a Data Loader's pins. Only the wired pins are read. What is
 * the set's own:
 *
 *   a Sound        Float32 [B, frames, bins]  the graph's feature node on the
 *                  whole recording (PreparedAudioReader, prepared once), then
 *                  its Normalize (per bin or same), 0 after each row's own
 *                  frames, on the device
 *   a Number list  the durations, made Mel frames and fitted to the row's own
 *                  frames (within 2, the rest to the last character)
 *   pitch, voiced  Float32 [B, frames, 1], after the pins, when the graph has a
 *                  Pitch node: the recording's pitch on the sound's frames,
 *                  scaled by the speaker's or the whole set's mean and std of
 *                  ln Hz (pitch_statistics.h), and 1 where there is a pitch; 0
 *                  where there is none
 *
 * Texts and speakers are the table's own readers'. A row's class for the Data
 * Loader's order is its speaker, its length the recording's seconds. Nothing
 * is drawn: no window, no augmentation.
 */
class RecordingsBatcher final : public PinsBatcher {
public:
    RecordingsBatcher(PinsSource source, std::shared_ptr<const AudioManifest> manifest,
                      std::shared_ptr<RecordingsSound> sound);
    ~RecordingsBatcher() override;

    // Rows by number, as a Validation pass reads them.
    std::optional<Batch> GetSourceSamples(const std::vector<size_t>& indices) override;
    std::string SourceSampleName(size_t index) const override;

    // The prepared audio set and pitch set; null until PrepareData, and
    // without a Pitch node.
    const PreparedAudioSet* PreparedSet() const;
    const PreparedAudioSet* PreparedPitch() const;
    const AudioFeatureShape& FeatureShape() const;

private:
    std::shared_ptr<const AudioManifest> manifest_;
    std::shared_ptr<RecordingsSound> sound_;
};

// The batcher training, Run Test, the preview and the debugger read for
// recordings with their texts: `config`'s pins (LoaderPins::recordings) over
// `entry`'s set divided by `split`, with its feature node, Normalize and Data
// Loader. Throws, saying what to do, for a set that cannot be read this way: no
// recordings with texts, a clip mode other than Whole, no feature node, the
// Audio Augmentation, Normalize per clip (a generated clip has no statistics of
// its own to undo it with), a pin whose column is gone. Preparing it refuses
// durations more than 2 frames from their rows' frames (SpeechDurationsRefusal)
// and, for a graph with a Monotonic Alignment, a row with fewer frames than
// characters (SpeechAlignRefusal).
std::shared_ptr<RecordingsBatcher> MakeRecordingsBatcher(const DataRegistry::AudioDatasetEntry& entry,
                                                         const TrainingConfiguration& config, int batch_size,
                                                         const SampleSplitSettings& split);

}  // namespace cyxwiz
