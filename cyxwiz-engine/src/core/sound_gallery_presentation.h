#pragma once

// Explore > Samples for recordings: what a recording has to show in the grid,
// the list, the side and the viewer, from the sound index alone (no file is
// read). Pure; gui/data_studio/sound_gallery_view draws it.

#include "sample_gallery_presentation.h"
#include "sound_index.h"
#include "sound_presentation.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::sound_gallery {

// " of the column 'audio'", after "recordings"; empty for no column.
std::string OfColumn(const std::string& column);

class Recordings : public samples::Source {
public:
    // `parts`: each recording's part of the graph's split, when it has one.
    explicit Recordings(std::shared_ptr<const SoundIndex> index, std::optional<samples::Category> parts = {});

    const char* One() const override { return "recording"; }
    const char* Many() const override { return "recordings"; }
    std::string Where() const override { return OfColumn(index_->column); }
    size_t Count() const override { return index_->Count(); }
    std::string_view File(size_t row) const override { return index_->File(row); }
    std::string Path(size_t row) const override;
    const std::vector<samples::Category>& Categories() const override { return categories_; }
    const std::vector<samples::Check>& Checks() const override { return SoundChecks(); }
    uint32_t Flags(size_t row) const override { return index_->checks[row]; }
    const std::vector<samples::Column>& Columns() const override;
    std::string Cell(size_t row, size_t column) const override;
    double Rank(size_t row, size_t column) const override;
    const std::vector<samples::Order>& Orders() const override;
    std::string Size(size_t row) const override;
    samples::Facts Detail(size_t row) const override;
    std::string_view Text(size_t row) const override { return index_->Text(row); }

    const SoundIndex& Index() const { return *index_; }

private:
    std::shared_ptr<const SoundIndex> index_;
    std::vector<samples::Category> categories_;
};


// "-49.6 dB"; "silent" at -infinity.
std::string LevelDbText(double db);
// "8 kHz", "22.05 kHz".
std::string RateText(int sample_rate);
// "one channel", "2 channels".
std::string ChannelCountText(int channels);
// "8 kHz, 16-bit, one channel"; `sample_format` (AudioFileHeader's) may be empty.
std::string FormatText(int sample_rate, int channels, const std::string& sample_format = {});

// What the checks say about a recording in words, with its groups: "Class 6,
// speaker theo. Very quiet: -49.6 dB, where most are near -24 dB."
std::string Sentence(const Recordings& recordings, size_t row);

// The part of a sound the viewer shows, in seconds.
struct Window {
    double from = 0.0, to = 0.0;
    double Length() const { return to - from; }
    bool Whole(double length) const { return from <= 0.0 && to >= length; }
};
// `factor` times as wide around the time `at`, which stays where it is on
// screen; within the sound, at least 10 ms wide.
Window Zoomed(const Window& window, double factor, double at, double length);
// Moved by `seconds`, within the sound.
Window Moved(const Window& window, double seconds, double length);
// Round times inside the window, each with its label ("0.25", ..., the last
// with its unit), at most `most`.
std::vector<TimeMark> MarksIn(const Window& window, size_t most);

}  // namespace cyxwiz::sound_gallery
