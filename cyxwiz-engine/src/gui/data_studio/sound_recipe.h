#pragma once

// Prepare > Recipe for a graph that trains on recordings: each step's wave or
// features of a recording of the set, with Play, and beside the steps the
// recording as it is and as the model hears it. The steps are
// core/sound_recipe_presentation's; the sounds core/sound_recipe_preview's, the
// code that prepares a set, on a worker.

#include "../../core/sound_index.h"
#include "../../core/sound_recipe_presentation.h"
#include "../../core/sound_recipe_preview.h"
#include "../sound_view.h"
#include "recipe_view.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

class SoundRecipe : public RecipeKind {
public:
    ~SoundRecipe() override;
    // The player outlives the page.
    void SetPlayer(AudioPlayer* player) { player_ = player; }
    // The column of a table graph whose recordings have steps behind a pin of its
    // Data Loader; empty: it has none, or trains on a set of recordings.
    std::string TableColumn(const TrainingConfiguration& config) const;
    // Whether a table graph shows those steps: it has others besides.
    void ShowTable(bool show) { show_table_ = show; }

    bool Shows(const ::gui::NodeEditor& editor, const TrainingConfiguration* config) const override;
    std::shared_ptr<const recipe::Steps> Steps(const ::gui::NodeEditor& editor, const TrainingConfiguration* config) override;
    void Refresh(const TrainingConfiguration& config) override;
    void Leave() override;
    void Restart() override;
    std::string SampleText() const override;
    const char* NoSampleText() const override { return "The sounds show once the recordings are loaded and indexed."; }
    void NextSample() override;
    ImVec2 PictureSize() const override { return ImVec2(132.0f, 48.0f); }
    void Picture(const recipe::Row& row) override;
    void More(const recipe::Row& row, float right, float indent) override;
    float SideWidth() const override { return 340.0f; }
    void RenderSide() override;

private:
    using Preview = std::shared_ptr<const SoundRecipePreview>;
    // What a step on whole recordings leaves; null: `node_id` is none, or it is not made yet.
    const HeardClip* HeardAfter(int node_id) const;
    // The sound a row leaves; null: it leaves none (features), or it is not there yet.
    const clip::Sound* SoundOf(int node_id) const;
    void Wave(const clip::Sound& sound, const ImVec2& at, const ImVec2& size, const ImVec4& colour, float peak,
              const std::string& id) const;
    void Play(const std::string& id, const clip::Sound& sound);
    std::string Id(const std::string& what) const { return "recipe\n" + key_ + "\n" + what; }
    void Side(const char* title, const HeardClip& heard, const std::string& what, const ImVec4& colour, double longest, float peak);
    void Pick(size_t row);
    void Shown(Preview preview);

    AudioPlayer* player_ = nullptr;
    bool show_table_ = false;
    // Of the graph in this frame.
    std::string dataset_;
    const AudioPreprocessingConfig* audio_ = nullptr;  // in its compile
    std::vector<int> step_ids_;   // the steps on whole recordings
    std::vector<AudioPreprocessingConfig> through_;
    int augmentation_ = -1, feature_ = -1, normalize_ = -1;
    uint64_t serial_ = 0;         // the compile's

    std::shared_ptr<const SoundIndex> index_;
    std::vector<sound_recipe::Pick> picks_;
    long long row_ = -1;          // of the index
    bool left_out_ = false;       // the graph leaves it out
    std::string asked_;           // compile, set and row the key was made for
    std::vector<int> ids_;        // step_ids_ then: preview_->after's
    std::string key_;             // of the preview wanted
    Preview preview_;             // null while it is made
    std::string why_;             // the sentence under it
    // The last ones, so a step back to a recording is there at once.
    std::deque<std::pair<std::string, Preview>> kept_;
    uint64_t task_ = 0;
    std::shared_ptr<int> wanted_;
    std::string playing_;         // the id this page started
    SoundView features_view_;     // the two features side by side
    std::vector<std::unique_ptr<SoundView>> draw_views_;
};

}  // namespace cyxwiz
