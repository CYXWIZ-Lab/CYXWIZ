#pragma once

// Data Studio > Prepare > Recipe (TOFIX178 1.6, mockup 6A5BVo57245gev3cU466SR;
// TOFIX137 for recordings): the steps of the open graph between its Data Input
// and its model, as training runs them. Each row is the graph's own node: what
// it makes of a sample, its settings (Properties' editor), Show on canvas, Open
// dialog, Remove; rows drag to reorder their nodes; "+ Add" puts a step after a
// group's last row. Draws core/recipe_presentation. What a type of data brings
// is behind RecipeKind: picture_recipe for images, sound_recipe for recordings.

#include "../../core/recipe_presentation.h"
#include "../properties.h"

#include <imgui.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace gui {
class NodeEditor;
}

namespace cyxwiz {

class RecipeKind {
public:
    virtual ~RecipeKind() = default;

    // Whether the open graph trains on this type; `config`: its last compile, or null.
    virtual bool Shows(const ::gui::NodeEditor& editor, const TrainingConfiguration* config) const = 0;
    // The graph's steps as they are now. Called every frame.
    virtual std::shared_ptr<const recipe::Steps> Steps(const ::gui::NodeEditor& editor, const TrainingConfiguration* config) = 0;
    // The pictures of the picked sample follow the graph: started here, made on
    // a worker. After Steps, when there is a recipe.
    virtual void Refresh(const TrainingConfiguration& config) = 0;
    // The page is not drawn, or shows another graph: what plays stops.
    virtual void Leave() {}
    // Another graph is open: the first sample again.
    virtual void Restart() = 0;

    // "Sample 0_theo_3.wav", or what is being made of it; empty: no sample to show.
    virtual std::string SampleText() const = 0;
    virtual const char* NoSampleText() const = 0;
    virtual void NextSample() = 0;

    // What a step makes of the sample, at the cursor and of this size.
    virtual ImVec2 PictureSize() const = 0;
    virtual void Picture(const recipe::Row& row) = 0;
    // More of it, under or beside the row's words: other draws, Play.
    // `right`: the window-local x nothing runs past; `indent`: of a line of its own.
    virtual void More(const recipe::Row& /*row*/, float /*right*/, float /*indent*/) {}

    // A column beside the steps: the sample before and after all of them.
    // 0: none.
    virtual float SideWidth() const { return 0.0f; }
    virtual void RenderSide() {}
};

class RecipeView {
public:
    ~RecipeView() { Leave(); }
    // A type of data the page can show.
    void Add(std::unique_ptr<RecipeKind> kind) { kinds_.push_back(std::move(kind)); }

    // Whether the open graph has a recipe: Prepare shows this page instead of
    // the table steps.
    bool Shows(const ::gui::NodeEditor* editor) const { return KindOf(editor) != nullptr; }
    void Render(::gui::NodeEditor* editor);
    void Leave() {
        if (kind_) kind_->Leave();
    }

    // The page opens with a step for a finding, for the user to add or not.
    using Propose = std::function<recipe::Proposal(const recipe::Recipe&)>;
    void Proposes(Propose propose) {
        propose_ = std::move(propose);
        proposed_in_.reset();
    }

    // Show these nodes on the canvas (Data Studio's Show on canvas).
    std::function<void(const std::vector<int>&)> show_on_canvas;

private:
    RecipeKind* KindOf(const ::gui::NodeEditor* editor) const;
    void RenderHeader(const recipe::Recipe& recipe);
    void RenderProposal(::gui::NodeEditor* editor, const recipe::Recipe& recipe);
    void RenderGroup(::gui::NodeEditor* editor, const recipe::Recipe& recipe, recipe::Group group);
    void RenderRow(::gui::NodeEditor* editor, const recipe::Recipe& recipe, size_t index);
    void RenderAddMenu(::gui::NodeEditor* editor, const recipe::Recipe& recipe, const std::vector<recipe::Addition>& additions);
    void AddStep(::gui::NodeEditor* editor, const recipe::Recipe& recipe, const recipe::Addition& addition);
    void DropTarget(::gui::NodeEditor* editor, const recipe::Recipe& recipe, size_t index);
    void Say(std::string message, bool error = false) {
        message_ = std::move(message);
        message_error_ = error;
    }

    std::vector<std::unique_ptr<RecipeKind>> kinds_;
    RecipeKind* kind_ = nullptr;
    int open_settings_ = -1;  // the node whose settings show
    ::gui::Properties::SettingsRows settings_;
    std::string settings_key_;
    std::string message_;
    bool message_error_ = false;
    uint64_t graph_ = 0;      // the graph generation all of this is about
    std::vector<recipe::Filter> filters_;  // the graph's
    std::tuple<int, uint64_t, uint64_t> filters_read_{-1, 0, 0};  // from this Data Input, canvas and compile
    int added_before_ = -1;   // the editor's last added step when one was asked for
    bool open_added_ = false; // its dialog opens once it is on the canvas
    Propose propose_;
    std::optional<uint64_t> proposed_in_;  // the graph it is about, once it was drawn
};

}  // namespace cyxwiz
