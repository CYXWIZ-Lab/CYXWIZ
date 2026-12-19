// The Model window's Decision boundary tab (TOFIX134 decision boundary slice
// S3, approved mockup 2026-12-09 scenario 9): the trained network's decision
// boundary with the Plot window's own view and side panel (PlotWindow's
// RenderEmbedded), planned as the Plot node plans it (MakeNetworkBoundary on
// the canvas graph's output layer). Re-planned twice a second while the tab
// shows; a refusal or a training run shows an empty state instead, before
// any drawing starts; closing the window stops a drawing and waits for it.

#include "model_panel.h"

#include "../../core/graph_fingerprint.h"
#include "../../core/plot/plot_model.h"
#include "../../core/training_manager.h"
#include "../icons.h"
#include "../node_editor.h"
#include "../plot/plot_node_lane.h"
#include "../plot/plot_window.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../variables_view.h"

#include <arrow/api.h>
#include <imgui.h>

#include <algorithm>
#include <utility>

namespace cyxwiz {

namespace {

// A centred button under an empty state.
bool CentredButton(const char* label) {
    const float w = ui::ButtonWidth(label, ui::ButtonSize::Regular);
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), (ImGui::GetWindowContentRegionMax().x - w) * 0.5f));
    return ui::PrimaryButton(label);
}

}  // namespace

void ModelPanel::SetBoundaryActions(std::function<void()> train, std::function<void()> run_test,
                                    std::function<void(const std::string&)> open_dataset) {
    boundary_train_ = std::move(train);
    boundary_run_test_ = std::move(run_test);
    boundary_open_dataset_ = std::move(open_dataset);
}

void ModelPanel::PlanDecisionBoundary(bool fresh) {
    boundary_planned_at_ = ImGui::GetTime();
    // The canvas graph as the Plot node reads it (recipes lowered): its output
    // layer and its fingerprint against the model's.
    plot::NetworkOutput output;
    std::string fingerprint;
    if (node_editor_) {
        const auto& graph = node_editor_->PlotGraph(fresh);
        output = plot::PlanNetworkOutput(graph.nodes, graph.links);
        fingerprint = ModelGraphFingerprint(graph.nodes, graph.links);
    }
    const std::string model_node = output.layer_id >= 0 ? output.layer_name : std::string("the network's output");
    const plot::NetworkBoundaryInputs inputs =
        plot::ActiveNetworkInputs(output, model_node, fingerprint, plot::BoundaryPlace::ModelWindow);
    plot::NetworkBoundary planned = plot::MakeNetworkBoundary(inputs);
    // The same model and test: the drawn source stays (its rows are kept).
    const bool same = !fresh && boundary_plot_ && boundary_.boundary && planned.trained && planned.refusal.empty() &&
                      planned.serial == boundary_.serial && planned.test == boundary_.test && boundary_problem_.empty();
    if (same) {
        boundary_.changed = planned.changed;
        boundary_.tested = planned.tested;
        return;
    }
    boundary_ = std::move(planned);
    boundary_model_ = model_node;
    boundary_problem_.clear();
    boundary_note_.clear();
    if (!boundary_.trained || !boundary_.refusal.empty()) {
        boundary_plot_.reset();  // stops a drawing and waits for it
        return;
    }
    // The rows it was trained on: the table the plot reads.
    int64_t rows = 0;
    auto table = plot::PlotTable(inputs.dataset, rows);
    if (!table) {
        boundary_problem_ = "The rows the model was trained on (" + inputs.dataset +
                            ") are not loaded: open its Data Input and Apply, then Refresh.";
        boundary_.boundary.reset();
        boundary_plot_.reset();
        return;
    }
    if (!boundary_plot_) {
        boundary_plot_ = std::make_unique<plot::PlotWindow>("model_decision_boundary");
        plot::PlotSpec spec;  // session only: the boundary fields follow the Preferences defaults
        spec.kind = plot::Kind::DecisionBoundary;
        spec.title = "Decision boundary";
        boundary_plot_->SetSpec(spec);
        boundary_plot_->draw_header = [this]() { DrawBoundaryHeader(); };
        boundary_plot_->on_open_dataset = [this](const std::string& dataset) {
            if (boundary_open_dataset_) boundary_open_dataset_(dataset);
        };
    }
    boundary_plot_->SetBoundarySource(boundary_.boundary);
    boundary_plot_->SetArrowTable(inputs.dataset, table);
    boundary_dataset_ = inputs.dataset;
    boundary_rows_ = rows;
    boundary_read_at_ = ClockNow();
}

void ModelPanel::DrawBoundaryHeader() {
    const auto& t = ui::CurrentTokens();
    ImGui::PushStyleColor(ImGuiCol_Text, boundary_.changed ? t.warning : t.success);
    ImGui::Bullet();
    ImGui::PopStyleColor();
    ImGui::SameLine();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(("The trained network at " + boundary_model_).c_str());
    ImGui::TextColored(t.text_dim, "Trained on %s (%s rows) \xC2\xB7 read %s", boundary_dataset_.c_str(),
                       plot::Thousands(static_cast<long long>(boundary_rows_)).c_str(), boundary_read_at_.c_str());
    ImGui::PopTextWrapPos();
    ui::FlowRow row;
    row.Next(ui::ButtonWidth("Refresh", ui::ButtonSize::Small));
    // Asked only: planning here could drop the plot that is drawing this header.
    if (ui::SecondaryButton("Refresh##boundary_refresh", true, nullptr, ui::ButtonSize::Small)) boundary_refresh_ = true;
    if (ImGui::IsItemHovered()) ui::Tooltip("Reads the model and its rows again and draws the boundary.");
    if (node_editor_) {
        const char* put = "Put it on the canvas as a Plot node";
        row.Next(ImGui::CalcTextSize(put).x);
        if (ui::LinkButton(put)) {
            const plot::PlotSpec spec = boundary_plot_ ? boundary_plot_->Spec() : plot::PlotSpec{};
            const std::string trained = TrainingManager::Instance().GetActiveModelInfo().graph_fingerprint;
            boundary_note_failed_ = !node_editor_->AddDecisionBoundaryPlot(plot::SpecToJson(spec), trained, boundary_note_);
            boundary_note_until_ = ImGui::GetTime() + 8.0;
        }
        if (ImGui::IsItemHovered())
            ui::Tooltip("Adds a Plot node reading the network's output layer, with this view's settings: it draws this "
                        "boundary on the canvas and is saved with the graph. A Plot already reading that layer (or "
                        "the Output node it is linked into) is selected instead.");
    }
    // What was done is said for a moment only (the Plot may be deleted or the
    // click undone later); why it was refused stays until the next plan or click.
    if (!boundary_note_failed_ && ImGui::GetTime() >= boundary_note_until_) boundary_note_.clear();
    if (!boundary_note_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, boundary_note_failed_ ? t.warning : t.success);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(boundary_note_.c_str());
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
    }
    cyxwiz::plot::DrawNetworkBanner(plot::NetworkBannerFor(true, boundary_.changed, boundary_.tested), {}, boundary_train_,
                                    boundary_run_test_);
}

void ModelPanel::RenderDecisionBoundary() {
    if (TrainingManager::Instance().IsTrainingActive()) {
        boundary_plot_.reset();  // a new model is coming: stop drawing the old one
        boundary_ = {};
        boundary_refresh_ = false;
        ui::EmptyState(ICON_FA_DRAW_POLYGON, "Training...",
                       "The decision boundary is drawn when training ends: the trained network over two of its input "
                       "columns, with its test rows on top.");
        return;
    }
    // Planned here only, before the plot draws: a Refresh asked from inside
    // the plot's drawing (its header) is acted on now, on the next frame.
    const bool fresh = std::exchange(boundary_refresh_, false);
    if (fresh || boundary_planned_at_ < 0.0 || ImGui::GetTime() - boundary_planned_at_ >= 0.5) PlanDecisionBoundary(fresh);
    if (!boundary_.trained) {
        plot::DrawNetworkBanner(plot::NetworkBanner::NotTrained, boundary_.reason, boundary_train_, {});
        return;
    }
    if (!boundary_.refusal.empty()) {
        ui::EmptyState(ICON_FA_DRAW_POLYGON, "No decision boundary for this model", boundary_.refusal.c_str());
        if (boundary_.to_projector && CentredButton("Open the Projector tab")) open_tab_ = "projector";
        return;
    }
    if (!boundary_problem_.empty() || !boundary_plot_) {
        ui::EmptyState(ICON_FA_DRAW_POLYGON, "The training rows are not loaded", boundary_problem_.c_str());
        if (CentredButton("Refresh")) boundary_refresh_ = true;
        return;
    }
    // Nothing the plot calls while it draws (its header, Put it on the canvas,
    // the banner's Train / Run Test, Open the test results) plans or drops it.
    boundary_plot_->RenderEmbedded();
}

}  // namespace cyxwiz
