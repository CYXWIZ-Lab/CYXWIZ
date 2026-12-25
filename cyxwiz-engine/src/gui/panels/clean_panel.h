#pragma once

// Tools > Clean a Recording: a trained noise removal model takes the noise out
// of a recording. The work is core/clean_session.h's, the words
// core/clean_presentation.h's, and what it shares with the other windows that
// run a model gui/model_window.h's.

#include "../model_window.h"
#include "../sound_view.h"
#include "../../core/clean_presentation.h"
#include "../../core/clean_session.h"

#include <memory>
#include <optional>
#include <string>

namespace cyxwiz {

class CleanPanel : public ModelWindow {
public:
    // The player outlives the panel.
    explicit CleanPanel(AudioPlayer& player);
    ~CleanPanel() override;

    const char* GetIcon() const override { return "CR"; }

private:
    ModelWindowSession& Session() override { return session_; }
    ModelWindowSession::State Follow() override;  // another model, another result; starts what a changed wish asks for
    void RenderMain() override;
    void RenderSide() override;
    void Closed() override;

    CleanWish Wish() const;
    void TakeResult();
    // Plays the sound chosen (After or Before) from `from` seconds.
    void Hear(double from);
    void RenderRecordings();
    void RenderResult();
    void RenderComparison();

    AudioPlayer& player_;
    CleanSession session_;
    CleanSession::Status now_;  // this frame's
    bool working_ = false;      // a job runs, shown or not
    std::string busy_;          // DeviceBusy's while none does

    std::shared_ptr<const CleanModel::Facts> facts_;  // of the loaded model
    std::string long_recordings_;

    std::optional<clip::Recording> recording_, clean_;
    float noise_left_ = 0.0f;
    std::string refused_;  // why the last Clean did not start

    // The wish the session was asked for last, and when: another one is asked
    // for as soon as the session is free.
    CleanWish asked_;
    bool changing_ = false;
    bool clean_pressed_ = false;  // Clean was pressed while a change was mixed
    double changed_at_ = 0.0;

    std::shared_ptr<const Cleaned> result_;
    clean::ComparisonText compared_;
    std::string before_caption_, after_caption_, spectrum_caption_;
    WaveformPeaks before_peaks_, after_peaks_;  // drawn to one peak
    int heard_ = 0;                             // clean::Heard
    SoundView before_view_, after_view_;
    WavSaver saver_;
};

}  // namespace cyxwiz
