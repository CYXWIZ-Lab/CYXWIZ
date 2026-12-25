#pragma once

// Tools > Compare Voices: a trained speaker model says whether two voices are
// one person. The work is core/compare_session.h's, the words
// core/compare_presentation.h's, the picture gui/pair_scores_view.h's, and what
// it shares with the other windows that run a model gui/model_window.h's.

#include "../model_window.h"
#include "../sound_reader.h"
#include "../sound_view.h"
#include "../../core/compare_presentation.h"
#include "../../core/compare_session.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

class ComparePanel : public ModelWindow {
public:
    // The player outlives the panel.
    explicit ComparePanel(AudioPlayer& player);
    ~ComparePanel() override;

    const char* GetIcon() const override { return "CV"; }

private:
    // A recording in the list: its facts, and its sound to see and play.
    struct Row {
        clip::Recording recording;
        std::string id;  // to the player
        SoundReader sound;
        SoundView view;
        double Seconds() const;
    };
    using Rows = std::vector<std::unique_ptr<Row>>;

    ModelWindowSession& Session() override { return session_; }
    ModelWindowSession::State Follow() override;  // another model: its own threshold
    void RenderMain() override;
    void RenderSide() override;
    void Closed() override;

    // `voice`: 1 or 2.
    void RenderVoice(int voice);
    // False: its cross was pressed.
    bool RenderRow(Row& row);
    void RenderAnswer();
    // Adds the recordings chosen; `replace`: in place of those there are.
    void Take(int voice, bool replace);
    // What the lists hold changed.
    void ListsChanged();
    void Judge();  // the answer and the picture, for the threshold in use
    void StopPlaying();
    static std::vector<compare::Listed> ListOf(const Rows& rows);

    AudioPlayer& player_;
    CompareSession session_;
    CompareSession::Status now_;  // this frame's
    std::string busy_;            // DeviceBusy's while no job runs

    std::shared_ptr<const VoiceModel::Facts> facts_;  // of the loaded model
    std::string sample_rate_;
    std::vector<std::string> better_, threshold_texts_, how_sure_;

    Rows voice1_, voice2_;
    TwoVoices voices_;  // the two lists' files
    uint64_t next_row_ = 0;
    std::string not_taken_[2];  // why the last recordings chosen for a voice were not all taken
    std::string refused_;       // why the last Compare did not start
    TwoVoices asked_;           // what it was asked of

    compare::Threshold threshold_;
    double typed_ = 0.0;  // the field's; NaN: empty
    std::shared_ptr<const ComparedVoices> result_;
    compare::Answer answer_;
    PairScoresChart chart_;
};

}  // namespace cyxwiz
