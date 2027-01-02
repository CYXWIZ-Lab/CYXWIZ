#include "column_check.h"

#include "arrow_number.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "column_checks.h"
#include "count_text.h"
#include "counted_list_reader.h"
#include "data_types.h"
#include "datasets/class_order.h"
#include "graph_compiler.h"
#include "paired_speech_text.h"
#include "sound_reader.h"
#include "table_part_reader.h"

#include <arrow/api.h>
#include <fmt/format.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace cyxwiz {

namespace {

constexpr const char* kChecked = "Checked";
constexpr size_t kMostValues = 24;       // of a Category, said one by one
constexpr size_t kMostCharacters = 60;   // of a Text

std::string Counted(size_t n, const char* one, const char* more) { return CountText(n) + " " + (n == 1 ? one : more); }

PartPreparation EveryRow(const ColumnToCheck& of) {
    PartPreparation preparation;
    preparation.stopped = of.request.stopped;
    return preparation;
}

// The rows without a value, as training counts and refuses them (missing_values.h).
struct Missing {
    size_t rows = 0, first = 0;

    void Add(size_t row, std::vector<bool>& usable) {
        if (rows++ == 0) first = row;
        usable[row] = false;
    }
};

// "No empty text in 360 rows", or how many there are and what to do. `filled`: a
// step can give such a column a value.
ColumnFact MissingFact(const Missing& missing, size_t rows, const std::string& column, const char* what, bool filled) {
    if (missing.rows == 0) return {kChecked, std::string("No empty ") + what + " in " + Counted(rows, "row", "rows"), "", CheckTone::Ok};
    return {kChecked,
            CountText(missing.rows) + " of " + Counted(rows, "row", "rows") + (missing.rows == 1 ? " has" : " have") + " an empty " + what + ", and training does not start. " +
                (filled ? "Fill them with a Missing Value step, leave" : "Leave") + " the rows out with a Row Filter (" + column + " IS NOT EMPTY), or fix the file.",
            "row " + std::to_string(missing.first), CheckTone::Error};
}

Missing MissingCells(const arrow::ChunkedArray& cells, std::vector<bool>& usable) {
    Missing missing;
    if (IsText(cells)) {
        (void)ForEachText(cells, {}, [&](int64_t row, std::string_view cell) {
            if (cell.empty()) missing.Add(static_cast<size_t>(row), usable);
        });
        return missing;
    }
    const bool fractions = arrow::is_floating(cells.type()->id());
    size_t row = 0;
    for (const auto& chunk : cells.chunks())
        for (int64_t i = 0; i < chunk->length(); ++i, ++row)
            if (chunk->IsNull(i) || (fractions && std::isnan(ArrowNumberAt(*chunk, i)))) missing.Add(row, usable);
    return missing;
}

std::shared_ptr<arrow::ChunkedArray> ColumnNamed(const arrow::Table& table, const std::string& name) {
    const std::vector<int> places = table.schema()->GetAllFieldIndices(name);
    return places.empty() ? nullptr : table.column(places.front());
}

const std::map<std::string, std::string>& ReadingOf(const ColumnCheckRequest& request, const std::string& column) {
    static const std::map<std::string, std::string> kNone;
    const auto found = request.readings.find(column);
    return found == request.readings.end() ? kNone : found->second;
}

// The sounds of the column `name`: decoded once, however many columns ask.
std::shared_ptr<const ColumnSounds> SoundsNamed(const ColumnCheckRequest& request, const std::string& name, bool look_again = false) {
    const auto column = ColumnNamed(*request.table, name);
    if (!IsText(*WithoutDictionary(column)))
        throw std::runtime_error("'" + name + "' is stored as " + column->type()->ToString() + ", and Sound reads the names of sound files. Choose another type.");
    return SoundsOfColumn(column, request.folder, WholeNumberReading(ReadingOf(request, name), kSampleRateReading).value_or(0),
                          [&](size_t, size_t) { return !(request.stopped && request.stopped()); }, look_again);
}

// The table's one Sound column in use; none when there is another, or its
// sounds cannot be found (its own check says why).
std::shared_ptr<const ColumnSounds> TheSounds(const ColumnToCheck& of) {
    const SetColumn* sound = nullptr;
    for (const SetColumn& column : of.request.columns) {
        if (!column.in_use || column.type != kSoundType) continue;
        if (sound) return nullptr;
        sound = &column;
    }
    if (!sound) return nullptr;
    try {
        return SoundsNamed(of.request, sound->name);
    } catch (const std::exception&) {
        return nullptr;
    }
}

// The column as a pin of its own beside one for each other column in use: what
// its numbers count in is found as a run finds it.
PartSource AsPins(const ColumnToCheck& of) {
    PartSource source;
    source.table = of.request.table;
    source.folder = of.request.folder;
    source.reading = of.Reading();
    const auto pin = [](const SetColumn& column) {
        DataPin made;
        made.name = column.name;
        made.type = column.type;
        made.columns = {column.name};
        return made;
    };
    source.pin = pin(of.column);
    for (const SetColumn& column : of.request.columns)
        if (const std::vector<int> places = of.request.table->schema()->GetAllFieldIndices(column.name); column.in_use && !column.type.empty() && !places.empty())
            source.beside.push_back({pin(column), {places.front()}, false});
    return source;
}

void CheckPlainLists(const ColumnToCheck& of, const arrow::ChunkedArray& cells, std::vector<bool>& usable, ColumnCheck& found) {
    const Missing missing = MissingCells(cells, usable);
    size_t lists = 0, no_lists = 0;
    std::string first;
    if (!ForEachNumberList(cells, EveryRow(of), [&](size_t row, const std::vector<double>* numbers, std::string_view cell) {
            if (!usable[row]) return;
            if (numbers) {
                ++lists;
                return;
            }
            usable[row] = false;
            if (no_lists++ == 0) first = "row " + std::to_string(row) + " holds '" + std::string(cell.substr(0, 60)) + "'";
        }))
        return;
    if (missing.rows > 0) found.facts.push_back(MissingFact(missing, usable.size(), of.column.name, "cell", false));
    found.facts.push_back({kChecked, CountText(lists) + " of " + Counted(lists + no_lists, "cell is a list", "cells are lists") + " of numbers", first,
                           no_lists > 0 ? CheckTone::Error : CheckTone::Ok});
}

// What `lists` add up to against the steps of their sounds, and the frames that
// fit where these do not.
void CheckSums(const CountedLists& lists, const AudioDurationsCount& count, int hop, int rate, const ColumnSounds& sounds, std::vector<bool>& usable, ColumnCheck& found) {
    const SpeechDurationsCheck check = CheckSpeechDurations(lists, count, hop, rate);
    for (const SpeechDurationsCheck::Off& off : check.off) usable[off.row] = false;
    std::string first;
    if (!check.off.empty()) {
        const SpeechDurationsCheck::Off& off = check.off.front();
        const AudioManifestRow* file = sounds.Of(off.row);
        first = "row " + std::to_string(off.row) + (file ? " '" + file->path + "'" : std::string()) + ": " + Counted(static_cast<size_t>(off.sum), "frame", "frames") + " and " +
                CountText(static_cast<size_t>(off.frames)) + " in the recording";
    }
    found.facts.push_back({kChecked, CountText(check.checked - check.off.size()) + " of " + Counted(check.checked, "row adds", "rows add") + " up to their recording", first,
                           check.off.empty() && check.checked > 0 ? CheckTone::Ok : CheckTone::Error});
    if (!check.off.empty())
        found.facts.push_back({kChecked, Counted(check.off.size(), "recording is", "recordings are") + " more than " + std::to_string(kSpeechDurationsTolerance) +
                                             " frames off, so training does not start", "", CheckTone::Error});
    if (check.moved > 0) found.facts.push_back({kChecked, Counted(check.moved, "row", "rows") + " moved by 1 or 2 frames to fit", "", CheckTone::Plain});
    if (check.emptied > 0) found.facts.push_back({kChecked, Counted(check.emptied, "number is", "numbers are") + " left with 0 frames", "", CheckTone::Plain});
    if (check.off.empty()) return;
    const auto fits = SuggestSpeechDurationsCount(lists, hop, rate);
    if (!fits) return;
    const std::string samples = std::to_string(fits->hop), hertz = std::to_string(fits->rate);
    found.hints.push_back({{{kCountedInReading, AudioDurationsUnitWord(AudioDurationsUnit::Frames)}, {kCountedHopReading, samples}, {kCountedRateReading, hertz}},
                           fmt::format("Every row adds up at {} samples and {} Hz ({:.2f} ms a frame).", samples, hertz, 1000.0 * fits->hop / fits->rate),
                           "Use one frame every " + samples + " samples at " + hertz + " Hz"});
}

}  // namespace

const std::map<std::string, std::string>& ColumnToCheck::Reading() const { return ReadingOf(request, column.name); }

void CheckSoundCells(const ColumnToCheck& of, std::vector<bool>& usable, ColumnCheck& found) {
    const auto sounds = SoundsNamed(of.request, of.column.name);
    const auto cells = WithoutDictionary(of.cells);
    const Missing missing = MissingCells(*cells, usable);
    std::vector<uint32_t> name_of;
    const size_t names = DifferentNames(*cells, {}, name_of).size();
    std::vector<bool> lost(names, false);
    size_t unread = 0;
    std::string first;
    for (size_t row = 0; row < usable.size(); ++row) {
        if (!usable[row] || sounds->Of(row)) continue;
        usable[row] = false;
        if (first.empty()) first = WhyNoSound(*sounds, *cells, row);
        if (name_of[row] == kNoName || lost[name_of[row]]) continue;
        lost[name_of[row]] = true;
        ++unread;
    }
    if (missing.rows > 0) found.facts.push_back(MissingFact(missing, usable.size(), of.column.name, "cell", false));
    if (missing.rows == usable.size()) return;
    found.facts.push_back({kChecked, CountText(names - unread) + " of " + Counted(names, "file", "files") + " can be read" + (unread > 0 && unread < names ? "; the rows of the others are left out" : ""),
                           first, first.empty() && names > 0 ? CheckTone::Ok : unread < names ? CheckTone::Warning : CheckTone::Error});
    if (!sounds->entry.manifest || unread == names) return;
    double seconds = 0.0;
    for (const AudioManifestRow& file : sounds->entry.manifest->rows)
        if (file.Usable()) seconds += file.Seconds();
    found.facts.push_back({"", fmt::format("{:.1f} seconds in all, read at {} Hz", seconds, sounds->entry.target_sr), "", CheckTone::Plain});
}

void CheckTextCells(const ColumnToCheck& of, std::vector<bool>& usable, ColumnCheck& found) {
    const auto cells = WithoutDictionary(of.cells);
    if (!IsText(*cells)) throw std::runtime_error("It is stored as " + cells->type()->ToString() + ", and Text reads texts. Choose another type.");
    const Missing missing = MissingCells(*cells, usable);
    Missing spaces;  // a value, with nothing to read in it
    const auto& reading = of.Reading();
    const auto lower = reading.find(kLowerCaseReading);
    const bool lowercase = lower == reading.end() || lower->second != "false";  // as a run reads it (run_pins.cpp)
    CharacterCounts counts;
    size_t shortest = static_cast<size_t>(-1), longest = 0;
    if (!ForEachText(*cells, EveryRow(of), [&](int64_t row, std::string_view cell) {
            const std::string_view text = TrimmedSpeechText(cell);
            if (text.empty()) {
                if (!cell.empty()) spaces.Add(static_cast<size_t>(row), usable);
                return;
            }
            counts.Add(text);
            const size_t length = SpeechCharacterCount(text);
            shortest = std::min(shortest, length);
            longest = std::max(longest, length);
        }))
        return;
    if (counts.Texts() > 0) {
        constexpr size_t kSpecial = 4;  // padding, unknown, start and end
        const CharacterVocabulary vocabulary = CharacterVocabularyOf(counts.Fit(lowercase, of.column.name));
        const size_t characters = vocabulary.tokens.size() - kSpecial;
        found.facts.push_back({"Vocabulary", Counted(characters, "character", "characters") + ", plus padding, unknown, start and end", "", CheckTone::Plain});
        std::string shown;
        for (size_t i = 0; i < std::min(characters, kMostCharacters); ++i) {
            const std::string& token = vocabulary.tokens[kSpecial + i];
            shown += (i ? " " : "") + (token == " " ? std::string("space") : token);
        }
        if (characters > kMostCharacters) shown += " and " + CountText(characters - kMostCharacters) + " more";
        found.facts.push_back({"By count", shown, "", CheckTone::Plain});
        found.facts.push_back({"Length", (shortest == longest ? "" : CountText(shortest) + " to ") + Counted(longest, "character", "characters"), "", CheckTone::Plain});
    }
    if (missing.rows > 0 || spaces.rows == 0) found.facts.push_back(MissingFact(missing, usable.size(), of.column.name, "text", false));
    if (spaces.rows > 0)
        found.facts.push_back({kChecked,
                               CountText(spaces.rows) + " of " + Counted(usable.size(), "row", "rows") + (spaces.rows == 1 ? " has" : " have") +
                                   " a text of spaces alone, and training does not start. Leave the rows out before the Data Split (a SQL Query step can), or fix the file.",
                               "row " + std::to_string(spaces.first), CheckTone::Error});
}

void CheckCategoryCells(const ColumnToCheck& of, std::vector<bool>& usable, ColumnCheck& found) {
    const auto cells = WithoutDictionary(of.cells);
    const Missing missing = MissingCells(*cells, usable);
    const auto sounds = TheSounds(of);
    if (of.Stopped()) return;
    struct Value {
        size_t rows = 0;
        double seconds = 0.0;
    };
    const auto add = [&](Value& value, size_t row) {
        ++value.rows;
        if (const AudioManifestRow* file = sounds ? sounds->Of(row) : nullptr) value.seconds += file->Seconds();
    };
    std::vector<std::pair<std::string, Value>> values;  // in the order of their class numbers
    if (IsText(*cells)) {
        std::unordered_map<std::string_view, Value> of_text;
        if (!ForEachText(*cells, EveryRow(of), [&](int64_t row, std::string_view cell) {
                if (!cell.empty()) add(of_text[cell], static_cast<size_t>(row));
            }))
            return;
        std::vector<std::string> names;
        names.reserve(of_text.size());
        for (const auto& [name, value] : of_text) names.emplace_back(name);
        SortClassNames(names);
        for (std::string& name : names) {
            const Value value = of_text.at(name);
            values.emplace_back(std::move(name), value);
        }
    } else {
        std::map<double, Value> of_number;
        size_t row = 0;
        for (const auto& chunk : cells->chunks())
            for (int64_t i = 0; i < chunk->length(); ++i, ++row) {
                if (row % kRowsBetweenStops == 0 && of.Stopped()) return;
                if (usable[row]) add(of_number[ArrowNumberAt(*chunk, i)], row);
            }
        for (const auto& [number, value] : of_number) {
            if (number != std::floor(number))
                throw std::runtime_error(fmt::format("It holds {}, and a category is a whole number or a text. Read the column as Numbers, or round it with a step.", number));
            values.emplace_back(fmt::format("{}", number), value);
        }
    }
    if (!values.empty()) {
        std::string each;
        for (size_t i = 0; i < std::min(values.size(), kMostValues); ++i) {
            const auto& [name, value] = values[i];
            each += (i ? "\n" : "") + name.substr(0, 60) + " " + Counted(value.rows, "row", "rows") + (sounds ? fmt::format(", {:.1f} s", value.seconds) : std::string());
        }
        if (values.size() > kMostValues) each += "\nand " + CountText(values.size() - kMostValues) + " more";
        found.facts.push_back({Counted(values.size(), "value", "values"), each, "", CheckTone::Plain});
    }
    found.facts.push_back(MissingFact(missing, usable.size(), of.column.name, "cell", true));
}

void CheckNumberListCells(const ColumnToCheck& of, std::vector<bool>& usable, ColumnCheck& found) {
    const auto cells = WithoutDictionary(of.cells);
    AudioDurationsCount count;
    if (!CountsInASound(of.Reading(), count)) {
        CheckPlainLists(of, *cells, usable, found);
        return;
    }
    const PartSource pins = AsPins(of);
    const PartSource::PinBeside* sound = PinCountedBeside(pins, kCountedSoundReading, kSoundType);
    if (!sound) throw std::runtime_error("Its numbers count something in the sound of their row, and no Sound column is in use. Turn one on, or set Counted in to Only numbers.");
    const AudioPreprocessingConfig* feature = of.request.feature;
    if (feature && feature->voice_activity) throw std::runtime_error(kSpeechSilenceDurationsRefusal);
    std::shared_ptr<arrow::ChunkedArray> text;
    if (const PartSource::PinBeside* of_text = PinCountedBeside(pins, kCountedTextReading, kTextType)) {
        text = WithoutDictionary(of.request.table->column(of_text->columns.front()));
        if (!IsText(*text)) text.reset();  // its own check says so
    }
    const Missing missing = MissingCells(*cells, usable);
    const auto sounds = SoundsNamed(of.request, sound->pin.name);
    std::vector<bool> lost(usable.size());
    for (size_t row = 0; row < lost.size(); ++row) lost[row] = !usable[row] || !sounds->Of(row);
    CountedCells read;
    if (!ReadCountedCells(*cells, text.get(), count.unit, EveryRow(of), lost, read)) return;
    for (const uint32_t row : read.left_out) usable[row] = false;
    if (missing.rows > 0) found.facts.push_back(MissingFact(missing, usable.size(), of.column.name, "cell", false));
    if (!read.left_out.empty())
        found.facts.push_back({kChecked, "The numbers of " + Counted(read.left_out.size(), "row", "rows") + " cannot be used; " + (read.left_out.size() == 1 ? "it is" : "they are") + " left out",
                               read.why, CheckTone::Warning});
    if (read.lists.rows.empty()) return;  // the sounds' own check, or the fact above, says why
    const int rate = sounds->entry.target_sr;
    if (!feature || !feature->has_feature_node || rate < 1) {
        found.facts.push_back({kChecked, "Whether they add up to their recording is known with a Mel Spectrogram after the sounds", "", CheckTone::Plain});
        return;
    }
    const std::vector<int32_t> frames = SoundFrames(*sounds, *feature);
    for (size_t i = 0; i < read.lists.rows.size(); ++i) read.lists.frames[i] = frames[sounds->of_row[read.lists.rows[i]]];
    CheckSums(read.lists, count, AudioFeatureHop(*feature, rate), rate, *sounds, usable, found);
}

TableCheck CheckColumns(const ColumnCheckRequest& request) {
    TableCheck table;
    if (!request.table) return table;
    table.rows = static_cast<size_t>(request.table->num_rows());
    const auto stopped = [&] { return request.stopped && request.stopped(); };
    std::vector<bool> usable(table.rows, true), of_column;
    // The files may be others than when they were read. Once, for every column that asks.
    for (const SetColumn& column : request.columns) {
        if (!column.in_use || column.type != kSoundType || !ColumnNamed(*request.table, column.name)) continue;
        try {
            (void)SoundsNamed(request, column.name, true);
        } catch (const std::exception&) {  // the column's own check says it
        }
    }
    for (const SetColumn& column : request.columns) {
        const auto cells = column.in_use ? ColumnNamed(*request.table, column.name) : nullptr;
        const auto type = cells ? TypesOfData::Instance().Find(column.type) : nullptr;
        if (!type || !type->check || table.columns.count(column.name)) continue;
        ColumnCheck found;
        found.rows = table.rows;
        of_column.assign(table.rows, true);
        try {
            type->check({request, column, cells}, of_column, found);
        } catch (const std::exception& e) {
            of_column.assign(table.rows, false);
            std::string said = e.what();
            if (!said.empty()) said[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(said[0])));
            found.facts.assign(1, ColumnFact{kChecked, said, "", CheckTone::Error});
            found.hints.clear();
        }
        // What was found until then is not the whole column's.
        if (table.stopped = stopped(); table.stopped) return table;
        for (size_t row = 0; row < table.rows; ++row) {
            if (of_column[row]) ++found.usable;
            else usable[row] = false;
        }
        table.columns.emplace(column.name, std::move(found));
    }
    table.usable = static_cast<size_t>(std::count(usable.begin(), usable.end(), true));
    return table;
}

}  // namespace cyxwiz
