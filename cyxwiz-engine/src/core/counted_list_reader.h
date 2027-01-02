#pragma once

// The reader of a Number list whose numbers count something in the sound of
// their row (ColumnReadings: counted_in), as the durations of a text's
// characters do. They become steps of the sound's pin, whatever they were
// counted in, and each row's add up to the steps its sound has: 1 or 2 more or
// fewer go to the last number, a run with a row further off is refused. A row
// whose numbers are no lengths, or not one for each character of its text, is
// left out of its part.

#include "audio_clip_mode.h"
#include "paired_speech_text.h"
#include "part_reader.h"

#include <arrow/type_fwd.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

// Whether a column read so counts something, and then what. Throws, naming the
// setting, for one that cannot be used.
bool CountsInASound(const std::map<std::string, std::string>& reading, AudioDurationsCount& count);

// The lists of a counted column that can be used, without their sounds' frames yet.
struct CountedCells {
    CountedLists lists;
    std::vector<uint32_t> left_out;  // ascending: the rows whose numbers cannot be used
    std::string why;                 // the first of them: "row 4: it has 5 numbers for the 6 characters of its text"
};
// Those of the rows a run reads, but for the ones in `lost` (one a row), whose
// sound cannot be read. `text`: whose characters the numbers are for; null: not
// known. False: it was stopped.
bool ReadCountedCells(const arrow::ChunkedArray& column, const arrow::ChunkedArray* text, AudioDurationsUnit unit, const PartPreparation& preparation,
                      const std::vector<bool>& lost, CountedCells& cells);

// The pin whose sounds, or texts, the numbers of a column read so count in, or
// for: the one the setting names, else the only one, else the only wired one.
// Null: there is none. Throws when several could be meant.
const PartSource::PinBeside* PinCountedBeside(const PartSource& source, const char* setting, const char* type);

std::unique_ptr<PartReader> MakeCountedListReader(const PartSource& source);

}  // namespace cyxwiz
