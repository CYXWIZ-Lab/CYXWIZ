#include "counted_list_reader.h"

#include "data_parts.h"
#include "data_types.h"
#include "graph_compiler.h"
#include "paired_speech_text.h"
#include "path_text.h"
#include "table_part_reader.h"

#include <arrow/api.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

void Require(const arrow::Status& status) {
    if (!status.ok()) throw std::runtime_error("the lists of a column cannot be made: " + status.ToString());
}

const std::string* SettingOf(const std::map<std::string, std::string>& reading, const char* setting) {
    const auto found = reading.find(setting);
    return found == reading.end() || found->second.empty() ? nullptr : &found->second;
}

int FramesSetting(const std::map<std::string, std::string>& reading, const char* setting) {
    const std::optional<int> value = WholeNumberReading(reading, setting);
    if (!value) throw std::runtime_error(std::string("its numbers are counted in frames, and their ") + setting + " is not set on the Data Input");
    return *value;
}

// Why these numbers are no lengths; null: they are.
const char* NoLengths(const std::vector<double>* numbers, AudioDurationsUnit unit) {
    const bool whole = unit == AudioDurationsUnit::MelFrames || unit == AudioDurationsUnit::Frames;
    const auto length = [whole](double number) {
        return number >= 0.0 && number <= std::numeric_limits<int32_t>::max() && (!whole || number == std::floor(number));
    };
    if (numbers && std::all_of(numbers->begin(), numbers->end(), length)) return nullptr;
    return whole ? "its numbers are not whole numbers of 0 or more; seconds or milliseconds are chosen under Counted in"
                 : "its numbers are not numbers of 0 or more, such as 0.081";
}

class CountedListReader final : public TableReader {
public:
    explicit CountedListReader(const PartSource& source) : TableReader(source), whole_(MakeNumberListReader(source)) {
        try {
            (void)CountsInASound(source.reading, count_);
        } catch (const std::exception& e) {
            throw std::runtime_error(Here() + e.what());
        }
        const PartSource::PinBeside* sound = PinCountedBeside(source, kCountedSoundReading, kSoundType);
        if (!sound)
            throw std::runtime_error(Here() + "its numbers count something in the sound of their row, and no pin of the Data Loader gives one. Add a "
                                              "pin for the column of the sounds, or set Counted in to Only numbers on the Data Input.");
        sound_ = sound->pin.name;
        const SoundSteps* const steps = source.run ? source.run->loader_pins.SoundsOf(sound_) : nullptr;
        if (steps && steps->features.voice_activity) throw std::runtime_error(Here() + kSpeechSilenceDurationsRefusal);
        if (const PartSource::PinBeside* text = PinCountedBeside(source, kCountedTextReading, kTextType))
            text_ = WithoutDictionary(source.table->column(text->columns.front()));
        if (text_ && !IsText(*text_)) text_.reset();  // refused by its own reader
        if (pin_.cut_after > 0)
            throw std::runtime_error("The pin '" + pin_.name + "' is cut after " + std::to_string(pin_.cut_after) +
                                     " numbers, and each row's add up to its whole sound: set its Cut after to never.");
        format_ = whole_->Format();
    }

    std::vector<std::string> Reads() const override { return {sound_}; }
    void CountMissing(const PartPreparation& preparation, std::vector<MissingColumn>& missing) const override { whole_->CountMissing(preparation, missing); }

    bool Prepare(const PartPreparation& preparation) override {
        // Null: the sounds were not read yet. How many numbers a row has is known without them.
        const PartReader* const sound = preparation.prepared->at(sound_);
        std::vector<bool> lost(rows_, false);  // its sound is, and says so itself
        std::string ignored;
        if (sound)
            for (const uint32_t row : sound->RowsNotRead(ignored)) lost[row] = true;
        CountedCells read;
        if (!ReadCountedCells(Column(), text_.get(), count_.unit, preparation, lost, read)) return false;
        left_out_ = std::move(read.left_out);
        why_ = Here() + read.why;
        PartSource fitted;
        fitted.pin = pin_;
        fitted.table = Lists(read.lists, sound ? InSteps(read.lists, *sound) : std::vector<int32_t>(read.lists.numbers.size(), 0));
        fitted.columns = {0};
        lists_ = MakeNumberListReader(fitted);
        const bool whole = lists_->Prepare(preparation);
        format_ = lists_->Format();
        return whole;
    }

    void Lengths(const BatchRows& batch, int32_t* lengths) const override { lists_->Lengths(batch, lengths); }
    void Write(const BatchRows& batch, std::span<const int32_t> lengths, size_t steps, std::byte* out, PartScratch& scratch) const override {
        lists_->Write(batch, lengths, steps, out, scratch);
    }
    bool CanLoseRows() const override { return true; }
    std::vector<uint32_t> RowsNotRead(std::string& why) const override {
        why = left_out_.empty() ? std::string() : why_;
        return left_out_;
    }

private:
    // The numbers as steps of the sound that add up to each row's own.
    std::vector<int32_t> InSteps(CountedLists& lists, const PartReader& sound) const {
        const PartReader::TimeOfRows time = sound.Time({});
        if (time.step < 1 || time.rate < 1)
            throw std::runtime_error(Here() + "its numbers count something in the pin '" + sound_ + "', whose steps are no time. Set Counted in to Only numbers.");
        std::vector<int32_t> steps(lists.rows.size());
        sound.Lengths({lists.rows}, steps.data());
        std::copy(steps.begin(), steps.end(), lists.frames.begin());
        if (const std::string refusal = SpeechDurationsRefusal(lists, count_, time.step, time.rate, [&sound](size_t row) {
                const std::string file = PathText(PathFromText(sound.FileOfRow(row)).filename());
                return "row " + std::to_string(row) + (file.empty() ? "" : " ('" + file + "')");
            });
            !refusal.empty())
            throw std::runtime_error(Here() + refusal);
        std::vector<int32_t> fitted;
        fitted.reserve(lists.numbers.size());
        for (size_t i = 0; i < lists.rows.size(); ++i) {
            const auto of_row = FitSpeechDurations(SpeechDurationsToMelFrames(lists.Of(i), count_, time.step, time.rate), lists.frames[i]);
            if (!of_row) throw std::runtime_error(Here() + "row " + std::to_string(lists.rows[i]) + " has no numbers, and its sound has " + std::to_string(lists.frames[i]) + " frames.");
            fitted.insert(fitted.end(), of_row->begin(), of_row->end());
        }
        return fitted;
    }

    // One list a row of the set, none for a row without one; `values`, one after
    // another, or 0 when only how many there are is asked.
    std::shared_ptr<arrow::Table> Lists(const CountedLists& lists, const std::vector<int32_t>& values) const {
        auto numbers = std::make_shared<arrow::Int32Builder>();
        arrow::LargeListBuilder builder(arrow::default_memory_pool(), numbers);
        Require(builder.Reserve(static_cast<int64_t>(rows_)));
        Require(numbers->Reserve(static_cast<int64_t>(lists.numbers.size())));
        for (size_t row = 0, i = 0; row < rows_; ++row) {
            if (i == lists.rows.size() || lists.rows[i] != row) {
                Require(builder.AppendNull());
                continue;
            }
            Require(builder.Append());
            Require(numbers->AppendValues(values.data() + lists.starts[i], static_cast<int64_t>(lists.starts[i + 1] - lists.starts[i])));
            ++i;
        }
        std::shared_ptr<arrow::Array> made;
        Require(builder.Finish(&made));
        return arrow::Table::Make(arrow::schema({arrow::field(names_.front(), made->type())}), {made});
    }

    const std::unique_ptr<PartReader> whole_;  // the column as plain numbers: what it refuses, this one does
    std::string sound_;                        // the pin its numbers count in
    std::shared_ptr<arrow::ChunkedArray> text_;  // whose characters they are for; null: not known
    AudioDurationsCount count_;
    std::unique_ptr<PartReader> lists_;  // the fitted ones
    std::vector<uint32_t> left_out_;     // ascending
    std::string why_;                    // the first of them
};

}  // namespace

bool ReadCountedCells(const arrow::ChunkedArray& column, const arrow::ChunkedArray* text, AudioDurationsUnit unit, const PartPreparation& preparation,
                      const std::vector<bool>& lost, CountedCells& cells) {
    cells = {};
    std::vector<int32_t> characters;
    if (text) {
        characters.resize(static_cast<size_t>(text->length()));
        if (!ForEachText(*text, preparation, [&](int64_t row, std::string_view cell) {
                characters[static_cast<size_t>(row)] = static_cast<int32_t>(SpeechCharacterCount(TrimmedSpeechText(cell)));
            }))
            return false;
    }
    return ForEachNumberList(column, preparation, [&](size_t row, const std::vector<double>* numbers, std::string_view) {
        if (lost[row]) return;
        const char* no_lengths = NoLengths(numbers, unit);
        if (!no_lengths && (!text || numbers->size() == static_cast<size_t>(characters[row]))) {
            cells.lists.Add(row, *numbers, 0);
            return;
        }
        if (cells.left_out.empty())
            cells.why = "row " + std::to_string(row) + ": " +
                        (no_lengths ? std::string(no_lengths)
                                    : "it has " + std::to_string(numbers->size()) + " numbers for the " + std::to_string(characters[row]) + " characters of its text");
        cells.left_out.push_back(static_cast<uint32_t>(row));
    });
}

bool CountsInASound(const std::map<std::string, std::string>& reading, AudioDurationsCount& count) {
    const std::string* unit = SettingOf(reading, kCountedInReading);
    if (!unit) return false;
    if (!ReadAudioDurationsUnit(*unit, count.unit))
        throw std::runtime_error("what its numbers are counted in is '" + *unit + "', which is none of mel_frames, frames, seconds and milliseconds");
    if (count.unit == AudioDurationsUnit::Frames) {
        count.hop = FramesSetting(reading, kCountedHopReading);
        count.rate = FramesSetting(reading, kCountedRateReading);
    }
    return true;
}

const PartSource::PinBeside* PinCountedBeside(const PartSource& source, const char* setting, const char* type) {
    std::vector<const PartSource::PinBeside*> could, wired;
    const std::string* named = SettingOf(source.reading, setting);
    for (const PartSource::PinBeside& pin : source.beside) {
        if (pin.pin.type != type || pin.columns.empty()) continue;
        if (named && source.table->schema()->field(pin.columns.front())->name() == *named) return &pin;
        could.push_back(&pin);
        if (pin.wired) wired.push_back(&pin);
    }
    if (named || could.empty()) return nullptr;
    if (could.size() == 1) return could.front();
    const auto column = [&](const PartSource::PinBeside& pin) { return pin.columns.front(); };
    const auto& of = wired.empty() ? could : wired;
    if (std::all_of(of.begin(), of.end(), [&](const auto* pin) { return column(*pin) == column(*of.front()); })) return of.front();
    std::string names;
    for (const auto* pin : of) names += (names.empty() ? "'" : ", '") + pin->pin.name + "'";
    throw std::runtime_error("Pin '" + source.pin.name + "': its numbers could belong to the pins " + names + ". Say on the Data Input which column they are counted " +
                             (std::string_view(setting) == kCountedTextReading ? "for." : "in."));
}

std::unique_ptr<PartReader> MakeCountedListReader(const PartSource& source) { return std::make_unique<CountedListReader>(source); }

}  // namespace cyxwiz
