#pragma once

// The reader of a Sound pin (part_reader.h): a table's column whose cells name
// sound files. The different files are decoded once, however many rows name
// them: what each holds is kept in cache/audio (audio_manifest.h), and so are
// the features the pin's own sound nodes make of it (LoaderPins::sounds,
// prepared_audio_set.h). A row is its recording whole, [frames, bins] on the
// device, scaled there by its Normalize, 0 after its own frames.
//
// Beside it, for a graph with a Pitch node, the parts "pitch" and "voiced"
// (PartReader::MakePart): the recording's pitch on the same frames, scaled by
// its speaker's or the whole set's mean and std of ln Hz (pitch_statistics.h),
// and 1 where there is a pitch; 0 where there is none. A row's speaker is its
// value of the Category pin that is read, else of the first there is.

#include "audio_manifest.h"
#include "data_registry.h"
#include "part_reader.h"

#include <arrow/type_fwd.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

class PreparedAudioSet;
struct AudioPreprocessingConfig;
struct HeardSounds;

// The sounds a column names.
struct ColumnSounds {
    // Its different files, read whole at one rate, and what decoding each one
    // found (a row of the manifest a file). Without a manifest: no cell names a
    // file that is there.
    DataRegistry::AudioDatasetEntry entry;
    std::vector<uint32_t> of_row;  // each row's file, by its place in them; kNoName: it names none that is there
    std::vector<std::pair<std::string, uint32_t>> of_name;  // each different cell's
    // What decoding them found for their index (sound_index.h), which takes it
    // out: no file is decoded again for it. Null, or without the ones known before.
    std::shared_ptr<HeardSounds> heard;

    // Row `row`'s file, when it can be read; null: it cannot.
    const AudioManifestRow* Of(size_t row) const {
        if (row >= of_row.size() || !entry.manifest || of_row[row] >= entry.manifest->rows.size()) return nullptr;
        const AudioManifestRow& file = entry.manifest->rows[of_row[row]];
        return file.Usable() ? &file : nullptr;
    }
};

// Those of `column`, whose relative names lie in `folder`; a name is a path
// inside it, with or without its extension, or the bare name of a file anywhere
// under it. `rate`: the samples a second they are read at; 0: the rate most of
// them have. Files not known yet are decoded once, on every core, and the last
// few columns asked about are kept; `look_again`: asks whether the files are
// still the same. Who asks for sounds that another caller is reading waits for
// them, so this is for a worker. Throws for names that fit more than one file,
// for a relative name when no folder is known, and "stopped" when `progress`
// ends it, also while it waits; what was decoded until then is kept.
std::shared_ptr<const ColumnSounds> SoundsOfColumn(const std::shared_ptr<arrow::ChunkedArray>& column, const std::string& folder, int rate,
                                                   const AudioManifestProgress& progress = {}, bool look_again = false);
// What SoundsOfColumn knows of them, at once and on any thread: no file is
// looked at. A column that names some of the files of one it knows is known too
// (the rows that a Row Filter left), but not to read its sounds by. Null: they
// were not read yet, or are being read. Throws what SoundsOfColumn threw, other
// than "stopped", when it was asked last.
std::shared_ptr<const ColumnSounds> KnownSoundsOfColumn(const std::shared_ptr<arrow::ChunkedArray>& column, const std::string& folder, int rate);
// Why row `row` of `column` has no sound that can be read ("row 3 names
// 'a.wav', which is not there"); empty when it has one.
std::string WhyNoSound(const ColumnSounds& sounds, const arrow::ChunkedArray& column, size_t row);

// Each file's frames as the pin's feature node makes them, before any file is
// prepared; 0 for one that cannot be read. A Voice Activity may leave fewer.
std::vector<int32_t> SoundFrames(const ColumnSounds& sounds, const AudioPreprocessingConfig& features);

std::unique_ptr<PartReader> MakeSoundReader(const PartSource& source);

// The prepared recordings of a Sound pin's reader, and their pitch; null for
// another type's reader, before it is prepared, and without a Pitch node.
const PreparedAudioSet* PreparedSoundsOf(const PartReader* reader);
const PreparedAudioSet* PreparedPitchOf(const PartReader* reader);

}  // namespace cyxwiz
