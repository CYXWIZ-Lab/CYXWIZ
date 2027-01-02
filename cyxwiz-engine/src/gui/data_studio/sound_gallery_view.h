#pragma once

// Recordings in Explore > Samples: a small wave with Play / Stop per tile, and
// the picked one's wave at its true level and its Mel, as the file has it and
// as the graph's model hears it, with where it plays. samples_view draws the
// page around them; core/sound_gallery_presentation says what a recording has
// to show, from the sound index. Sounds are read, resampled and made into Mels
// on workers.

#include "../../core/clip_preview.h"
#include "../../core/heard_clip.h"
#include "../../core/sound_gallery_presentation.h"
#include "../clip_view.h"
#include "../sound_reader.h"
#include "../sound_view.h"
#include "samples_view.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>

namespace cyxwiz {

class LiveGraphCompile;

class SoundGalleryView : public SampleKind {
public:
    ~SoundGalleryView() override;
    // The player outlives the view; the graph's Mel Spectrogram as it is now.
    void Connect(AudioPlayer* player, ClipView::GraphMelSource graph_mel) {
        player_ = player;
        graph_mel_ = std::move(graph_mel);
    }
    // The canvas graph's compile: its split, and what its model hears.
    void SetLiveCompile(const LiveGraphCompile* live_compile) { live_compile_ = live_compile; }

    bool Shows(const std::string& dataset) const override;
    void SetDataset(const std::string& dataset) override;
    uint64_t Refresh() override;
    const samples::Source* Source() const override { return recordings_.get(); }
    void RenderWaiting() override;
    void Leave() override;
    float TileHeight(float width) const override;
    bool Tile(size_t row, const ImVec2& size, const SampleTileText& text, bool selected, bool* opened) override;
    ImVec2 ListPictureSize() const override;
    bool ListPicture(size_t row, const ImVec2& size) override;
    void RenderPreview(size_t row, float width) override;
    float ViewerControlsWidth() const override { return 330.0f; }
    void RenderViewerControls() override;
    void RenderViewer(size_t row, const samples::Facts& detail, float strip_height, const std::function<void()>& strip) override;
    ImVec2 StripTileSize() const override;
    const char* SpaceHint() const override { return "the space bar plays it"; }
    void PressSpace(size_t row) override { PlayOrStop(row); }

private:
    // One of the two sounds of the picked recording: the file's, and what the
    // model hears of it.
    struct Voice {
        ~Voice() { Forget(); }
        void Forget();
        std::string id;                            // for the player
        std::shared_ptr<const clip::Sound> sound;  // null while it is read
        std::string what;                          // a line about it
        SoundView view;
        WaveformPeaks peaks;                       // of the window shown, at the true level
        sound_gallery::Window peaks_of;
        std::optional<clip::Mel> mel;
        std::string mel_key;                       // what mel, or the running task, is of
        uint64_t mel_task = 0;
        std::shared_ptr<int> mel_wanted;           // the Mel comes back on the UI thread while it lives
    };

    std::string Id(size_t row) const;
    // Reads the picked recording, and what the model hears of it when shown.
    void Show(size_t row);
    void ReadHeard(size_t row);
    void ReadMel(Voice& voice);
    void PlayOrStop(size_t row);
    void Play(const Voice& voice, double from = 0.0);
    bool PlayIcon(size_t row);
    void Wave(size_t row, const ImVec2& at, const ImVec2& size) const;
    void RenderCompare();
    // `zoom`: the wheel and a drag change the window.
    void RenderVoice(Voice& voice, const char* title, float wave_height, float mel_height, bool zoom);
    void RenderVoices(float wave_height, float mel_height, bool zoom);
    // Whether the graph on the canvas trains on this set.
    bool GraphReads() const { return !parts_key_.empty(); }
    // Whether what the model hears is shown alone.
    bool HeardIsShown() const { return compare_ == 1 && GraphReads(); }

    AudioPlayer* player_ = nullptr;
    ClipView::GraphMelSource graph_mel_;
    const LiveGraphCompile* live_compile_ = nullptr;

    std::string dataset_;
    std::shared_ptr<const SoundIndex> index_;
    std::unique_ptr<sound_gallery::Recordings> recordings_;
    uint64_t generation_ = 0;    // counts the recordings_ made
    std::string parts_key_;      // what the parts of recordings_ were made from
    std::unordered_set<size_t> left_out_;  // the rows the graph leaves out

    long long row_ = -1;         // the one read
    bool play_when_read_ = false;
    std::string playing_;        // the id this page started
    SoundReader reader_;
    Voice file_, heard_;
    std::string heard_key_;      // what heard_, or the running task, is of
    uint64_t heard_task_ = 0;
    std::shared_ptr<int> heard_wanted_;
    int compare_ = 0;            // Original, Model hears, Side by side
    sound_gallery::Window window_;  // the part shown; empty: all of it
    bool dragged_ = false;
};

}  // namespace cyxwiz
