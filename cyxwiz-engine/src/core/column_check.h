#pragma once

// What Apply finds when it reads the cells of a table's columns (TOFIX222):
// sound files that cannot be opened, empty texts, durations that do not add up
// to their recording. Each type of data says what it checks (TypeOfData::check),
// so a screen shows the facts and knows no type.

#include "data_parts.h"

#include <arrow/type_fwd.h>

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

struct AudioPreprocessingConfig;

enum class CheckTone { Plain, Ok, Warning, Error };

struct ColumnFact {
    std::string name;     // "Checked", "Vocabulary"
    std::string value;    // "360 of 360 files can be read"
    std::string example;  // the first row that fails, with its reason; empty: none
    CheckTone tone = CheckTone::Plain;
};

// A setting that the check found to fit the cells, where the chosen one does not.
struct ReadingHint {
    std::map<std::string, std::string> settings;  // of ColumnReadings
    std::string words;                            // why, in one sentence
    std::string button;                           // "Use one frame every 256 samples at 22050 Hz"
};

struct ColumnCheck {
    size_t rows = 0, usable = 0;
    std::vector<ColumnFact> facts;
    std::vector<ReadingHint> hints;
};

struct ColumnCheckRequest {
    std::shared_ptr<arrow::Table> table;
    SetColumns columns;       // those in use are checked
    ColumnReadings readings;
    std::string folder;       // where the files its cells name are
    // The feature node after the sounds; null: none, so nothing counted in its
    // frames can be checked.
    const AudioPreprocessingConfig* feature = nullptr;
    std::function<bool()> stopped;  // asked now and then; may be empty
};

struct TableCheck {
    size_t rows = 0, usable = 0;  // a row is usable when every column in use is
    std::map<std::string, ColumnCheck> columns;
    bool stopped = false;
};

// Reads the cells, and opens the files they name. For a worker thread.
TableCheck CheckColumns(const ColumnCheckRequest& request);

}  // namespace cyxwiz
