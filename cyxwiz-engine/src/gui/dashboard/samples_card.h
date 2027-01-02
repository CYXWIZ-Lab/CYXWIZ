#pragma once

// The Samples widget on screen (TOFIX222): a page of the rows, a sound with its
// wave and Play / Stop, a picture as its thumbnail, a text in its words, any
// other row in its values. core/dashboard/dashboard_samples says what a row has
// to show; the files are read by tasks and the thumbnails' own threads, never
// while drawing. UI thread only.

#include "../../core/dashboard/dashboard_samples.h"
#include "../../core/dashboard/dashboard_session.h"
#include "../../core/dashboard/sample_waves.h"
#include "../image_thumbnails.h"
#include "../sound_reader.h"

#include <imgui.h>

#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {
class AudioPlayer;
}

namespace cyxwiz::dashboard {

class SamplesCard {
public:
    // `id`: this widget's alone; its sounds have it in their names.
    explicit SamplesCard(std::string id) : id_(std::move(id)) {}
    ~SamplesCard() { Leave(); }
    SamplesCard(const SamplesCard&) = delete;
    SamplesCard& operator=(const SamplesCard&) = delete;

    // What the window knows of the widget's data.
    struct Data {
        const DatasetContract& contract;
        const ColumnLooks& looks;
        const std::string& table;   // its name in the catalog
        const std::string& source;  // the file it was read from
        const std::string& set;     // the loaded set whose index it is; empty: none's
        bool for_picture = false;   // Export PNG reads this frame: no buttons
    };
    // The page of `result` in `size`. Turns widget.samples.page; true when a
    // picked value changed `filters`.
    bool Draw(WidgetSpec& widget, const WidgetResult& result, const Data& data, const ImVec2& size, FilterState& filters);
    // It is no longer shown: what it plays stops.
    void Leave();
    // The files may have changed: they are read again when it is next drawn.
    void ReadAgain() { read_again_ = true; }
    int DrawnAt() const { return drawn_at_; }  // the frame

private:
    void MakePage(const std::string& folder, const WidgetResult& result, const Data& data);
    // One of the page's samples, `width` wide; `title`: how much of it the names
    // take. True when a picked value changed `filters`.
    bool Sound(const Sample& sample, float width, float title, bool for_picture, const std::string& widget_id, FilterState& filters);
    bool Picture(const Sample& sample, float side, const std::string& widget_id, FilterState& filters);
    bool Words(const Sample& sample, float width, const std::string& widget_id, FilterState& filters);
    void PlayOrStop(const Sample& sample);
    std::string SoundId(const Sample& sample) const { return id_ + '\n' + sample.path; }
    void Footer(WidgetSpec& widget, const SamplesSpec& shown, float width, bool for_picture);

    const std::string id_;
    int drawn_at_ = -1;
    bool read_again_ = false;
    std::string made_from_;  // what page_ was made from
    TypeOfData::Preview preview_ = TypeOfData::Preview::Value;
    SamplePage page_;
    int turned_to_ = 0;  // the page whose top was scrolled to
    std::vector<std::string> files_;  // the page's

    std::unique_ptr<::gui::ImageThumbnails> pictures_;  // made for the first picture
    SampleWaves waves_;
    std::weak_ptr<AudioPlayer> player_;
    SoundReader reader_;
    std::string reading_;  // the file reader_ was given
    bool play_when_read_ = false;
    std::string playing_;  // the id this card started
    std::string refused_;  // why the last one pressed did not play
};

}  // namespace cyxwiz::dashboard
