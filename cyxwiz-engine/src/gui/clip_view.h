#pragma once

// A recording in the Asset Browser: Play / Stop, its facts, its waveform and
// its Mel (core/clip_preview.h). It reads the file and computes the Mel on
// workers and shows what is there; the file's sound stays when the Mel fails.

#include "../core/clip_preview.h"
#include "sound_view.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace cyxwiz {

class ClipView {
public:
    // The open graph's Mel Spectrogram as it is now; null when it has none.
    // Asked every frame.
    using GraphMelSource = std::function<const clip::GraphMel*()>;

    ~ClipView() { Close(); }
    // The player outlives the view.
    void Connect(AudioPlayer* player, GraphMelSource graph_mel) {
        player_ = player;
        graph_mel_ = std::move(graph_mel);
    }

    // Reads `path` in place of what is shown, whose sound stops.
    void Show(const std::string& path);
    // Plays it from the start, once it is read.
    void Play() { play_when_read_ = true; }
    void Close();
    bool Showing() const { return !path_.empty(); }
    void Render();

private:
    void ReadMel();
    void RenderFacts() const;
    void RenderMel(float height);

    AudioPlayer* player_ = nullptr;
    GraphMelSource graph_mel_;
    std::string path_;
    bool play_when_read_ = false;
    bool finer_ = false;  // the choice; without a graph Mel the finer one is shown

    // The results come back on the UI thread while their token lives.
    std::shared_ptr<int> sound_wanted_, mel_wanted_;
    uint64_t sound_task_ = 0, mel_task_ = 0;
    std::shared_ptr<const clip::Sound> sound_;
    std::optional<clip::Mel> mel_;
    std::string mel_key_;  // what mel_, or the running task, is of
    SoundView view_;
};

}  // namespace cyxwiz
