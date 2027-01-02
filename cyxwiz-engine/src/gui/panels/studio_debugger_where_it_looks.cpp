// Studio Debugger > Model > Layers > Where it looks (TOFIX178 6.3b, approved
// mockup board WhereItLooks): the run's model rebuilt from its capture
// (DebugModelSession, TOFIX202) in eval mode, its prediction for the picked
// item (owner decision 2026-11-09: the shown prediction and occlusion use
// the same evaluation pass), and two methods: occlusion of the input (image
// patches, tokens or features, each covered in turn, the picked output's
// score change drawn over the input) and saliency (6.3c, approved board
// Saliency: the gradient of the picked score with respect to the input,
// its size or gradient x input). All model work runs off the UI thread.

#include "studio_debugger_panel.h"
#include "../../core/debug_host_read.h"
#include "studio_debugger_colors.h"
#include "studio_evaluation_notice.h"
#include "studio_debugger_widgets.h"

#include "../../core/async_task_manager.h"
#include "../../core/debug_preparation.h"
#include "../../core/project_manager.h"
#include "../../core/studio_recording.h"
#include "../../core/training_snapshots_presentation.h"
#include <cstdio>
#include "../../core/debug_model_session.h"
#include "../../core/layer_tensor_reader.h"
#include "../../core/layer_view_presentation.h"
#include "../../core/live_graph_compile.h"
#include "../../core/occlusion.h"
#include "../../core/saliency.h"
#include "../../core/training_manager.h"
#include "../../core/where_it_looks_presentation.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"

#include <arrayfire.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cmath>

namespace cyxwiz {

namespace lv = layer_view;
namespace wl = where_it_looks;

namespace {

constexpr size_t kOcclusionChunk = 64;          // covered inputs a forward
constexpr size_t kChunkElements = size_t{8} << 20;  // ... and at most this many values

std::vector<float> HostRowMajor(const Tensor& t) {
    const af::array flat = t.GetRowMajorFlatArray();
    std::vector<float> values(static_cast<size_t>(flat.elements()));
    if (!values.empty()) ReadDebugValues(flat, values.data(), "WhereItLooks::HostRowMajor", "the item or the model's output");
    return values;
}

// One item of the model's input, with its batch dimension of 1.
Tensor ItemInput(const Tensor& input, size_t item, occlusion::InputKind kind) {
    Tensor one = lv::SampleOf(input, item);
    std::vector<size_t> shape = one.Shape();
    if (kind == occlusion::InputKind::Image)
        shape.push_back(1);
    else
        shape.insert(shape.begin(), 1);
    return Tensor::FromRowMajorFlatArray(one.GetRowMajorFlatArray(), shape);
}

void WrappedMuted(const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(DebuggerMuted(), "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

void WrappedFaint(const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(DebuggerFaint(), "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

void WrappedText(const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(DebuggerText(), "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

// The diverging scale (blue, the surface, red) between its two labels.
void DrawDivergingLegend(const std::string& low, const std::string& high) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::TextColored(DebuggerMuted(), "%s", low.c_str());
    ImGui::SameLine();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float width = std::clamp(ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(high.c_str()).x -
                                   ImGui::GetStyle().ItemSpacing.x, 12.0f, 160.0f), height = 10.0f;
    const float y = at.y + (ImGui::GetTextLineHeight() - height) * 0.5f;
    ImGui::Dummy(ImVec2(width, ImGui::GetTextLineHeight()));
    constexpr int kSteps = 48;
    for (int i = 0; i < kSteps; ++i) {
        const float v = static_cast<float>(i) / (kSteps - 1) * 2.0f - 1.0f;
        const float x0 = at.x + width * i / kSteps, x1 = at.x + width * (i + 1) / kSteps;
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(x0, y), ImVec2(x1, y + height), ui::ToU32(ui::DivergingAt(t, v)));
    }
    ImGui::SameLine();
    ImGui::TextColored(DebuggerMuted(), "%s", high.c_str());
}

// The Heat scale (the feature maps': black through red to yellow) between its labels.
void DrawHeatLegend(const std::string& low, const std::string& high) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::TextColored(DebuggerMuted(), "%s", low.c_str());
    ImGui::SameLine();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float width = std::clamp(ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(high.c_str()).x -
                                   ImGui::GetStyle().ItemSpacing.x, 12.0f, 160.0f), height = 10.0f;
    const float y = at.y + (ImGui::GetTextLineHeight() - height) * 0.5f;
    ImGui::Dummy(ImVec2(width, ImGui::GetTextLineHeight()));
    constexpr int kSteps = 48;
    for (int i = 0; i < kSteps; ++i) {
        const float v = static_cast<float>(i) / (kSteps - 1);
        const float x0 = at.x + width * i / kSteps, x1 = at.x + width * (i + 1) / kSteps;
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(x0, y), ImVec2(x1, y + height), ui::ToU32(ui::HeatAt(t, v)));
    }
    ImGui::SameLine();
    ImGui::TextColored(DebuggerMuted(), "%s", high.c_str());
}

std::string Number(double value) {
    char buffer[48];
    std::snprintf(buffer, sizeof(buffer), "%.6g", value);
    return buffer;
}

std::string SelectionKey(uint64_t capture, size_t item, int target, bool gradient) {
    return std::to_string(capture) + "/" + std::to_string(item) + "/" + std::to_string(target)
           + (gradient ? "/gradient" : "/cover");
}

std::string PositionName(size_t i, float value, bool token) {
    return token ? "Position " + std::to_string(i) + "   #" + Number(value)
                 : "x" + std::to_string(i) + "   " + Number(value);
}

// Draw only visible positions. Scores use model units or percentage points.
// Gradients are derivatives, never probability changes.
bool DrawPositions(const std::vector<float>& input, std::optional<float> pad, const std::vector<double>& values,
                   lv::OutputRule rule, bool gradient, bool product, size_t& selected) {
    const auto scale = wl::PositionScale(values, input, pad, gradient && !product);
    if (scale.empty()) return false;
    const bool magnitude = gradient && !product;
    const auto& theme = ui::CurrentTokens();
    bool picked = false;
    const float width = ImGui::GetContentRegionAvail().x;
    const bool stack = width < 315.0f;
    const float line = ImGui::GetTextLineHeight();
    const float height = line * (stack ? 2 : 1) + 13.0f;
    WrappedFaint(pad ? "Select a token to inspect its position. Padding is excluded."
                     : "Select a feature to inspect its value.");
    ImGuiListClipper clip;
    clip.Begin(static_cast<int>(values.size()), height + ImGui::GetStyle().ItemSpacing.y);
    while (clip.Step()) {
        for (int row = clip.DisplayStart; row < clip.DisplayEnd; ++row) {
            const size_t i = static_cast<size_t>(row);
            const bool excluded = pad && input[i] == *pad;
            const std::string label = PositionName(i, input[i], pad.has_value());
            const std::string number = excluded ? "PAD   excluded" :
                gradient ? wl::SaliencyValueText(values[i], product) : wl::ScoreText(values[i], rule, true);
            ImGui::PushID(row);
            const ImVec2 at = ImGui::GetCursorScreenPos();
            ImGui::BeginDisabled(excluded);
            if (ImGui::Selectable("##position", selected == i && !excluded, 0, ImVec2(width, height))) {
                selected = i;
                picked = true;
            }
            if (!excluded)
                ImGui::SetItemTooltip("%s\n%s\nOpen in Inspector", label.c_str(), number.c_str());
            ImGui::EndDisabled();
            auto* draw = ImGui::GetWindowDrawList();
            const auto ink = DebuggerU32(excluded ? DebuggerFaint() : DebuggerText());
            const float right = at.x + width - 4;
            draw->AddText(ImVec2(at.x + 4, at.y + 2), ink, label.c_str());
            draw->AddText(ImVec2(std::max(at.x, right - ImGui::CalcTextSize(number.c_str()).x),
                                 at.y + 2 + (stack ? line : 0)), ink, number.c_str());
            if (!excluded) {
                const float y = at.y + height - 7;
                const float start = at.x + 4;
                const float zero = magnitude ? start : (start + right) * 0.5f;
                const float end = zero + (right - zero) * scale[i];
                draw->AddRectFilled(ImVec2(start, y), ImVec2(right, y + 4), DebuggerU32(DebuggerFaint(), 0.2f), 2);
                const auto color = magnitude ? ui::HeatAt(theme, 0.55f + 0.45f * scale[i])
                                             : ui::DivergingAt(theme, scale[i] < 0 ? -1.0f : 1.0f);
                draw->AddRectFilled(ImVec2(std::min(zero, end), y), ImVec2(std::max(zero, end), y + 4),
                                    ui::ToU32(color), 2);
                if (!magnitude) draw->AddLine(ImVec2(zero, y - 2), ImVec2(zero, y + 6), DebuggerU32(DebuggerMuted()));
            }
            ImGui::PopID();
        }
    }
    return picked;
}

}  // namespace

struct StudioDebuggerPanel::WhereItLooksState {
    // The rebuilt model, for one capture (layer_capture_id_).
    uint64_t capture_id = 0;
    std::shared_ptr<DebugModelSession> session;
    bool building = false;
    std::string unavailable;  // why the model cannot be rebuilt
    // The canvas had no clean compile when the capture opened: try again once
    // it has one (the first compile after opening a project, or a fix).
    bool waiting_for_clean = false;
    bool loading_inputs = false;
    bool recheck_graph = false;

    // The evaluation pass for the picked item.
    size_t eval_item = std::numeric_limits<size_t>::max();
    std::vector<float> eval_output;
    bool evaluating = false;

    // The occlusion of one item and target.
    int target = -1;  // output index; -1 = the predicted class
    wl::Calculation job;
    std::shared_ptr<std::atomic<size_t>> done = std::make_shared<std::atomic<size_t>>(0);
    std::shared_ptr<std::atomic<size_t>> total = std::make_shared<std::atomic<size_t>>(0);
    occlusion::Plan plan;
    std::vector<occlusion::Piece> pieces;
    occlusion::Result result;
    std::vector<float> item_values;  // tokens: ids; features: values

    // The saliency of one item and target (6.3c).
    std::string context, reference, target_name;
    std::optional<float> pad;
    bool verified = false;
    size_t position = 0;
    uint64_t checked_capture = 0, checked_revision = 0;
    std::string checked_project, graph_issue;
    saliency::Result saliency;

    bool Busy() const { return building || evaluating || job.computing; }
};

void StudioDebuggerPanel::ModelInputsLoaded(const std::string& failed) {
    if (!where_it_looks_ || !where_it_looks_->loading_inputs) return;
    auto& s = *where_it_looks_;
    s.loading_inputs = false;
    if (s.capture_id != layer_capture_id_) return;
    if (!failed.empty()) {
        s.unavailable = "Could not reload " + failed + ". Check the source and reopen the run.";
        return;
    }
    // PollDataInputLoads invalidates the pre-load compile before notifying us.
    s.waiting_for_clean = true;
    s.recheck_graph = true;
}

void StudioDebuggerPanel::UpdateLayerModelSession() {
    if (!where_it_looks_) where_it_looks_ = std::make_shared<WhereItLooksState>();
    WhereItLooksState& s = *where_it_looks_;
    if (!layer_capture_ || layer_capture_->Layers().empty()) return;
    // Why there is no clean compile to rebuild from; it changes while the view waits.
    const auto no_clean_reason = [this]() -> std::string {
        if (!live_compile_ || live_compile_->CanvasEmpty())
            return "no graph is open on the canvas; open the run's graph and the model is rebuilt from it";
        if (!live_compile_->UpToDate())
            return "the canvas's graph is still compiling; the model is rebuilt from it when it finishes";
        return "the canvas's graph does not compile cleanly now; the run's model is rebuilt from it";
    };
    if (s.Busy()) {
        if (s.job.computing && (s.capture_id != layer_capture_id_ || s.eval_item != selected_layer_sample_))
            s.job.cancel.store(true);
        return;
    }
    const auto matches = [this]() {
        const int node = layer_capture_->Layers().front().node_id;
        return current_graph && MatchStudioGraph(Recording(), current_graph(), node).allowed;
    };
    if (s.capture_id != layer_capture_id_) {
        // The snapshot and its recorded graph are read by independent tasks.
        if (!shown_training_run_.empty() && !shown_training_read_) return;
        s.capture_id = layer_capture_id_;
        s.session.reset();
        s.unavailable.clear();
        s.waiting_for_clean = true;
        s.loading_inputs = false;
        s.recheck_graph = false;
        s.eval_item = std::numeric_limits<size_t>::max();
        s.eval_output.clear();
        s.job.result_key.clear();
        s.job.selection.clear();
        s.item_values.clear();
        s.job.stopped = false;
        s.job.error.clear();
        s.target = -1;
        // A reopened file can say "loaded" even though its schema is missing
        // from this process. Never take a source path from the recording.
        if (load_replay_data && !TrainingManager::Instance().IsTrainingActive() && matches()) {
            const auto loading = load_replay_data();
            if (!loading.empty()) {
                s.loading_inputs = true;
                s.waiting_for_clean = false;
                s.unavailable = "Reloading " + loading + " for the saved model.";
                return;
            }
        }
    }

    if (s.waiting_for_clean) {
        const TrainingConfiguration* clean = live_compile_ ? live_compile_->CleanConfig() : nullptr;
        if (!clean) {
            s.unavailable = no_clean_reason();
            return;
        }
        s.waiting_for_clean = false;
        if (s.recheck_graph && !matches()) {
            s.unavailable = "The graph changed while loading. Open the matching graph and reopen the run.";
            return;
        }
        s.unavailable.clear();
        s.building = true;
        struct Built {
            std::shared_ptr<DebugModelSession> session;
            std::string error;
        };
        auto built = std::make_shared<Built>();
        auto capture = layer_capture_;
        auto state = where_it_looks_;
        AsyncTaskManager::Instance().RunAsync(
            "Studio Debugger: rebuild the run's model",
            [built, capture, config = *clean](LambdaTask&) {
                try {
                    built->session = DebugModelSession::FromCapture(config, *capture, &built->error);
                } catch (const std::exception& e) {
                    built->error = std::string("Rebuild failed.\n") + e.what();
                }
            },
            nullptr,
            [state, built, key = layer_capture_id_](bool, const std::string&) {
                state->building = false;
                if (state->capture_id != key) return;
                state->session = built->session;
                if (!built->session) state->unavailable = built->error.empty() ? "it could not be rebuilt" : built->error;
            });
        return;
    }

    // The evaluation pass for the picked item.
    if (!s.session || s.eval_item == selected_layer_sample_) return;
    const CapturedLayer& first = layer_capture_->Layers().front();
    const CapturedTensor* input = first.Find(CapturedTensorRole::Input);
    if (!input || first.module_index != 0) {
        s.unavailable = "the run did not keep the model's input";
        return;
    }
    s.unavailable.clear();
    s.evaluating = true;
    s.eval_item = selected_layer_sample_;
    s.target = -1;
    s.position = 0;
    s.item_values.clear();
    s.job.selection.clear();
    s.job.result_key.clear();
    s.eval_output.clear();  // the item before's prediction is not this one's
    auto output = std::make_shared<std::vector<float>>();
    auto failed = std::make_shared<std::string>();
    auto values = std::make_shared<std::vector<float>>();
    auto state = where_it_looks_;
    const Tensor input_tensor = input->tensor;
    const size_t item = selected_layer_sample_;
    const bool spatial = input_tensor.Shape().size() == 4;
    AsyncTaskManager::Instance().RunAsync(
        "Studio Debugger: evaluation pass",
        [state, output, failed, values, input_tensor, item, spatial](LambdaTask&) {
            try {
                state->session->BindWorker();
                const Tensor one = ItemInput(input_tensor, item,
                                             spatial ? occlusion::InputKind::Image : occlusion::InputKind::Features);
                if (!spatial) *values = HostRowMajor(one);
                *output = HostRowMajor(state->session->Forward(one));
            } catch (const std::exception& e) {
                spdlog::warn("Studio Debugger: evaluation pass failed: {}", e.what());
                *failed = e.what();
            }
        },
        nullptr,
        [state, output, failed, values, item](bool, const std::string&) {
            state->evaluating = false;
            if (state->eval_item != item) return;
            state->item_values = std::move(*values);
            state->eval_output = std::move(*output);
            if (!failed->empty()) state->unavailable = "Prediction failed.\n" + *failed;
        });
}

bool StudioDebuggerPanel::LayerModelBuilding() const {
    return where_it_looks_ && where_it_looks_->capture_id == layer_capture_id_ && where_it_looks_->building;
}

std::shared_ptr<DebugModelSession> StudioDebuggerPanel::LayerModelSession() const {
    if (!where_it_looks_ || where_it_looks_->capture_id != layer_capture_id_) return nullptr;
    return where_it_looks_->session;
}

const std::vector<float>* StudioDebuggerPanel::EvalModelOutput() const {
    if (!where_it_looks_ || where_it_looks_->capture_id != layer_capture_id_ ||
        where_it_looks_->eval_item != selected_layer_sample_ || where_it_looks_->eval_output.empty())
        return nullptr;
    return &where_it_looks_->eval_output;
}

std::string StudioDebuggerPanel::EvalModelUnavailable() const {
    if (!where_it_looks_ || where_it_looks_->capture_id != layer_capture_id_) return {};
    return where_it_looks_->unavailable;
}

std::string StudioDebuggerPanel::WhereGraphIssue() {
    if (!where_it_looks_ || !layer_capture_ || layer_capture_->Layers().empty() ||
        layer_capture_run_id_ != (shown_training_run_.empty() ? session_.run_id : shown_training_run_) ||
        (!shown_training_run_.empty() && !shown_training_read_))
        return "Loading the selected recording...";
    if (!live_compile_ || !live_compile_->CleanConfig() || !current_graph)
        return "Open the recorded graph and wait for a clean compile.";
    auto& s = *where_it_looks_;
    const auto revision = live_compile_->GraphRevision();
    const auto& project = ProjectManager::Instance().GetProjectRoot();
    if (s.checked_capture != layer_capture_id_ || s.checked_revision != revision || s.checked_project != project) {
        s.checked_capture = layer_capture_id_;
        s.checked_project = project;
        s.checked_revision = revision;
        const auto match = MatchStudioGraph(Recording(), current_graph(), layer_capture_->Layers().front().node_id);
        s.graph_issue = match.allowed ? "" : match.reason + ". Open the graph that created this recording.";
    }
    return s.graph_issue;
}

void StudioDebuggerPanel::RenderWhereItLooks(uint32_t sample_texture, int sample_width, int sample_height) {
    UpdateLayerModelSession();
    WhereItLooksState& s = *where_it_looks_;
    const CapturedLayer& first = layer_capture_->Layers().front();
    const CapturedTensor* input = first.Find(CapturedTensorRole::Input);
    const StudioDebuggerSampleFacts& facts = ShownSampleFacts();
    const lv::OutputRule rule = lv::OutputRuleFromKey(facts.output_rule);

    if (const auto issue = WhereGraphIssue(); !issue.empty()) {
        if (s.job.computing) s.job.cancel.store(true);
        WrappedMuted(issue);
        return;
    }
    if (s.capture_id != layer_capture_id_) {
        WrappedMuted("Switching recordings...");
        return;
    }
    if (!s.unavailable.empty()) {
        RenderEvaluationNotice("WhereItLooks", s.unavailable);
        return;
    }
    if (s.building || !s.session) {
        WrappedMuted("Rebuilding the run's model from its capture...");
        return;
    }
    if (!input) {
        WrappedMuted("The run did not keep the model's input (Layer capture: keep activations).");
        return;
    }

    auto item_shape = input->tensor.Shape();
    if (item_shape.size() == 4) item_shape.back() = 1;
    else if (!item_shape.empty()) item_shape.front() = 1;
    const auto route = wl::ResolveInput(item_shape, Recording().Find(first.node_id), *live_compile_->CleanConfig());
    if (!route.kind) {
        WrappedMuted(route.problem);
        return;
    }
    const auto kind = route.kind;
    // Explain: the outputs, predicted and true first.
    const std::vector<float>* eval = EvalModelOutput();
    if (!eval) {
        WrappedMuted("Reading the model's prediction (evaluation pass)...");
        return;
    }
    const auto names = wl::OutputNames(rule, eval->size(), facts.class_names);
    const auto prediction = lv::Predict(*eval, rule, facts.class_names);
    const int predicted = prediction ? prediction->class_index : -1;
    const int truth = selected_layer_sample_ < facts.labels.size() ? facts.labels[selected_layer_sample_] : -1;
    const auto targets = wl::Targets(names, predicted, truth);
    if (targets.empty()) {
        WrappedMuted("The model's output has nothing to explain.");
        return;
    }
    if (s.target < 0 || static_cast<size_t>(s.target) >= names.size()) s.target = targets.front().index;

    occlusion::Plan plan;
    plan.kind = *kind;
    plan.sample_shape = item_shape;
    const bool tokens = *kind == occlusion::InputKind::Tokens;
    const bool features = *kind == occlusion::InputKind::Features;
    const auto& item_values = s.item_values;
    const float pad_id = route.pad.value_or(0.0f);
    s.pad = route.pad;
    if ((tokens || features) && (item_values.empty() || item_values.size() != item_shape.back() ||
        !std::all_of(item_values.begin(), item_values.end(), [tokens](float v) {
            return std::isfinite(v) && (!tokens || (v >= 0 && v <= 16777216 && std::floor(v) == v));
        }))) {
        WrappedMuted("The recorded input has invalid values or a different width. Capture this sample again.");
        return;
    }
    const size_t pads = tokens ? std::count(item_values.begin(), item_values.end(), pad_id) : 0;
    if (tokens && pads == item_values.size()) {
        WrappedMuted("This sample contains only padding. Select another item.");
        return;
    }
    s.context = training_snapshots::SnapshotName(layer_capture_label_) + "   Item " +
                std::to_string(selected_layer_sample_ + 1) + "   " +
                (tokens ? "Token IDs" : features ? "Features" : "Image") + "  " + lv::ShapeText(item_shape);
    WrappedMuted(s.context);
    ImGui::BeginDisabled(s.job.computing);
    ImGui::SetNextItemWidth(std::min(420.0f, ImGui::GetContentRegionAvail().x));
    const auto picked = std::find_if(targets.begin(), targets.end(), [&](const auto& t) { return t.index == s.target; });
    if (ImGui::BeginCombo("##ExplainOutput", picked == targets.end() ? "Choose output" : picked->label.c_str())) {
        for (const auto& t : targets) {
            ImGui::PushID(t.index);
            if (ImGui::Selectable(t.label.c_str(), t.index == s.target)) s.target = t.index;
            if (!t.why.empty()) ImGui::SetItemTooltip("%s", t.why.c_str());
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    s.target_name = names[static_cast<size_t>(s.target)];
    WrappedText(s.target_name + "   " + wl::ScoreText(occlusion::TargetScore(*eval, rule, s.target), rule, false));
    const auto settings = CaptureSettings();
    const bool was_saliency = settings.where_it_looks_method == core::WhereItLooksMethod::Saliency;
    int method = was_saliency ? 1 : 0;
    static const char* const methods[] = {"Occlusion", "Saliency"};
    SubViewSelector("WhereItLooksMethod", methods, 2, &method);
    const bool use_saliency = method == 1;
    if (use_saliency != was_saliency)
        ChangeSessionSettings([&](core::StudioDebuggerConfig& c) {
            c.where_it_looks_method = use_saliency ? core::WhereItLooksMethod::Saliency : core::WhereItLooksMethod::Occlusion;
        });
    if (use_saliency) {
        static const char* const modes[] = {"Gradient size", "Gradient \xC3\x97 input"};
        const int initial = settings.saliency_show == core::SaliencyShow::TimesInput ? 1 : 0;
        int show = initial;
        SubViewSelector("WhereItLooksShow", modes, 2, &show);
        if (show != initial)
            ChangeSessionSettings([&](core::StudioDebuggerConfig& c) {
                c.saliency_show = show ? core::SaliencyShow::TimesInput : core::SaliencyShow::Size;
            });
        WrappedMuted(std::string(tokens ? "At the embedding output. " : "At the captured input. ") +
                     "Derivative of " + wl::SaliencyOfText(rule, eval->size(), s.target, s.target_name) + ".");
    }
    RenderSaveViewDefaults("WhereItLooks", "Saved as your default explanation",
                           [](const core::StudioDebuggerConfig& session, core::StudioDebuggerConfig& defaults) {
                               defaults.where_it_looks_method = session.where_it_looks_method;
                               defaults.saliency_show = session.saliency_show;
                           });
    ImGui::EndDisabled();

    const auto* history = shown_training_run_.empty() ? session_.preparation.get() : training_preparation_.get();
    bool ready = true;
    if (features) {
        ready = history && history->reference.Valid() && history->reference.means.size() == item_values.size();
        if (!ready) {
            s.reference = !history ? "Preparation history is missing." :
                history->mapped && !history->train ? "The recorded training partition is empty." :
                history->reference.Valid() ? "The training reference has a different width." :
                "This recording has no verified training mean.";
            s.reference += " Capture a new run with a supported training split for occlusion.";
        } else {
            const auto& ref = history->reference;
            s.reference = "Mean over " + std::to_string(ref.used);
            if (ref.used != ref.available) s.reference += " of " + std::to_string(ref.available);
            s.reference += " recorded training rows.";
            if (history->train == ref.available)
                s.reference += " Excluded " + std::to_string(history->validation) + " validation and " +
                               std::to_string(history->test) + " test rows.";
            else s.reference += " Validation and test rows excluded.";
        }
    } else if (tokens) {
        s.reference = std::to_string(item_values.size() - pads) + " of " + std::to_string(item_values.size()) +
                      " positions included. PAD #" + Number(pad_id) + " excluded.";
    } else {
        s.reference = wl::CoverText(plan, "the image's mean per channel");
    }
    s.verified = ready;
    if (!use_saliency || !ready || tokens) WrappedMuted(s.reference);
    if (!ready && !use_saliency) {
        if (ui::SecondaryButton("Use saliency"))
            ChangeSessionSettings([](core::StudioDebuggerConfig& c) { c.where_it_looks_method = core::WhereItLooksMethod::Saliency; });
        return;
    }

    const auto key = SelectionKey(layer_capture_id_, selected_layer_sample_, s.target, use_saliency);
    if (s.job.computing) {
        if (s.job.cancel.load()) WrappedMuted("Stopping after the current pass...");
        else {
            if (ui::DangerButton("Stop")) s.job.cancel.store(true);
            ImGui::SetItemTooltip("Discard this calculation after the current device pass.");
            if (use_saliency) WrappedMuted("Computing the gradient...");
            else WrappedMuted(std::to_string(s.done->load()) + " of " + std::to_string(s.total->load()) + " covered");
        }
        return;
    }
    size_t elements = 1;
    for (size_t d : item_shape) elements *= d;
    const size_t chunk = std::clamp<size_t>(kChunkElements / std::max<size_t>(1, elements), 1, kOcclusionChunk);
    size_t count = 0;
    if (!use_saliency) {
        if (tokens || features) count = item_values.size() - pads;
        else {
            const auto grid = occlusion::PatchGrid(plan);
            count = grid.first * grid.second;
        }
    }
    const bool retry = s.job.Retry(key);
    if (retry) {
        if (s.job.stopped) WrappedMuted("Stopped. No partial result was kept.");
        else RenderEvaluationNotice("Explanation", s.job.error);
    }
    if (ui::PrimaryButton(retry ? "Retry" : s.job.result_key == key ? "Compute again" : "Compute",
                          use_saliency || count > 0, "Nothing in this input to cover")) {
        if (!use_saliency && features) plan.fill = history->reference.means;
        if (tokens) plan.fill = {pad_id};
        s.job.Start(key);
        s.done->store(0);
        s.total->store(count);
        struct Work {
            occlusion::Plan plan;
            std::vector<occlusion::Piece> pieces;
            occlusion::Result cover;
            saliency::Result gradient;
            std::string error;
        };
        auto work = std::make_shared<Work>();
        work->plan = std::move(plan);
        if (!use_saliency) work->pieces = occlusion::PiecesOf(work->plan, item_values, pad_id);
        AsyncTaskManager::Instance().RunAsync(
            "Studio Debugger: where it looks",
            [state = where_it_looks_, work, use_saliency, input_tensor = input->tensor, item = selected_layer_sample_,
             target = s.target, rule, chunk, embedding = first.module_index](LambdaTask&) {
                try {
                    if (state->job.cancel.load()) return;
                    state->session->BindWorker();
                    auto& p = work->plan;
                    const Tensor one = ItemInput(input_tensor, item, p.kind);
                    if (use_saliency) {
                        work->gradient = saliency::Run(*state->session, one, p.kind, rule, target, embedding);
                        return;
                    }
                    if (p.kind == occlusion::InputKind::Image) {
                        const auto v = HostRowMajor(one);
                        const size_t channels = p.sample_shape[2];
                        std::vector<double> sum(channels, 0.0);
                        for (size_t i = 0; i < v.size(); ++i) sum[i % channels] += v[i];
                        for (double channel : sum) p.fill.push_back(static_cast<float>(channel / (v.size() / channels)));
                    }
                    const auto lengths = state->session->HoldSequenceLengths(one);
                    work->cover = occlusion::Run(*state->session, one, p, work->pieces, rule, target, chunk,
                        [state](size_t done, size_t) { state->done->store(done); },
                        [state] { return state->job.cancel.load(); });
                } catch (const std::exception& e) {
                    work->error = e.what();
                }
            }, nullptr,
            [state = where_it_looks_, work](bool ok, const std::string& failure) {
                const auto reason = ok ? work->error : (failure.empty() ? "Calculation failed." : failure);
                if (!state->job.Finish(work->cover.cancelled, reason)) return;
                state->plan = std::move(work->plan);
                state->pieces = std::move(work->pieces);
                state->result = std::move(work->cover);
                state->saliency = std::move(work->gradient);
                if (state->pad && state->position < state->item_values.size() &&
                    state->item_values[state->position] == *state->pad) {
                    const auto& ids = state->item_values;
                    state->position = std::find_if(ids.begin(), ids.end(),
                        [&](float id) { return id != *state->pad; }) - ids.begin();
                }
            });
        return;
    }

    WrappedFaint(use_saliency ? wl::SaliencyPassesText() : wl::PassesText(plan, count, chunk));
    if (s.job.result_key != key) return;
    if (use_saliency) {
        RenderSaliency(*kind, item_values, pad_id, s.target_name, sample_texture, sample_width, sample_height);
        return;
    }

    // The result.
    const std::string target_name = names[static_cast<size_t>(s.target)];
    std::vector<std::string> piece_names;
    if (s.plan.kind == occlusion::InputKind::Tokens) {
        for (size_t i = 0; i < item_values.size(); ++i)
            piece_names.push_back("#" + Number(item_values[i]) + " at position " + std::to_string(i));
    } else if (s.plan.kind == occlusion::InputKind::Features) {
        for (size_t i = 0; i < s.item_values.size(); ++i) piece_names.push_back("feature " + std::to_string(i));
    }
    ImGui::Spacing();
    if (s.result.change.empty() || s.result.change.size() != s.pieces.size()) {
        WrappedMuted("No complete result. Compute this sample again.");
        return;
    }
    WrappedText(wl::Headline(s.plan, s.pieces, s.result, target_name, piece_names, rule));
    const auto scaled = *kind == occlusion::InputKind::Image ? wl::Scaled(s.result.change) : std::vector<float>{};
    const ui::Tokens& t = ui::CurrentTokens();
    const auto colour = [&](float v, float alpha) {
        ImVec4 c = ui::DivergingAt(t, v >= 0.0f ? 1.0f : -1.0f);
        c.w = alpha * std::min(1.0f, std::fabs(v));
        return ui::ToU32(c);
    };
    ImDrawList* dl = ImGui::GetWindowDrawList();

    if (s.plan.kind == occlusion::InputKind::Image) {
        const auto [grid_rows, grid_columns] = occlusion::PatchGrid(s.plan);
        const float side = std::min(280.0f, ImGui::GetContentRegionAvail().x * 0.45f);
        const float h = sample_width > 0 ? side * static_cast<float>(sample_height) / static_cast<float>(sample_width) : side;
        if (sample_texture) {
            ImGui::Image(static_cast<ImTextureID>(sample_texture), ImVec2(side, h));
            ImGui::SameLine(0.0f, 24.0f);
        }
        const ImVec2 at = ImGui::GetCursorScreenPos();
        ImGui::InvisibleButton("##WhereItLooksHeat", ImVec2(side, h));
        // The picture dimmed under the heat (as the mockup), so the colours read.
        if (sample_texture) dl->AddImage(static_cast<ImTextureID>(sample_texture), at, ImVec2(at.x + side, at.y + h));
        dl->AddRectFilled(at, ImVec2(at.x + side, at.y + h), DebuggerU32(DebuggerPanelBg(), 0.55f));
        const float cw = side / static_cast<float>(std::max<size_t>(1, grid_columns));
        const float ch = h / static_cast<float>(std::max<size_t>(1, grid_rows));
        for (size_t i = 0; i < scaled.size(); ++i) {
            const float x = at.x + cw * static_cast<float>(i % grid_columns);
            const float y = at.y + ch * static_cast<float>(i / grid_columns);
            dl->AddRectFilled(ImVec2(x, y), ImVec2(x + cw, y + ch), colour(scaled[i], 0.85f));
        }
        if (ImGui::IsItemHovered() && !scaled.empty()) {
            const ImVec2 m = ImGui::GetIO().MousePos;
            const size_t col = std::min(grid_columns - 1, static_cast<size_t>(std::max(0.0f, (m.x - at.x) / cw)));
            const size_t row = std::min(grid_rows - 1, static_cast<size_t>(std::max(0.0f, (m.y - at.y) / ch)));
            const size_t i = std::min(s.pieces.size() - 1, row * grid_columns + col);
            ImGui::SetTooltip("Covering %s: %s", wl::PieceText(s.plan, s.pieces[i], {}).c_str(),
                              wl::ScoreText(s.result.change[i], rule, true).c_str());
        }
    } else {
        std::vector<double> values(item_values.size(), 0.0);
        for (size_t i = 0; i < s.pieces.size(); ++i) values[s.pieces[i].position] = s.result.change.at(i);
        if (DrawPositions(item_values, route.pad, values, rule, false, false, s.position))
            show_inspector_ = inspector_pending_ = true;
    }
    DrawDivergingLegend("Lower", "Higher");
    WrappedMuted("Blue lowers the chosen score when covered. Red raises it. Probability changes are in percentage points (pp).");
}

void StudioDebuggerPanel::RenderSaliency(occlusion::InputKind kind, const std::vector<float>& item_values,
                                         float pad_id, const std::string& target_name, uint32_t sample_texture,
                                         int sample_width, int sample_height) {
    WhereItLooksState& s = *where_it_looks_;
    const bool times_input = CaptureSettings().saliency_show == core::SaliencyShow::TimesInput;
    // The result: one value per pixel, token or feature.
    const saliency::Result& r = s.saliency;
    const auto& values = times_input ? r.times_input : r.size;
    std::vector<std::string> piece_names;
    std::vector<size_t> considered;
    if (kind == occlusion::InputKind::Tokens) {
        for (size_t p = 0; p < item_values.size(); ++p) {
            piece_names.push_back("#" + Number(item_values[p]) + " at position " + std::to_string(p));
            if (item_values[p] != pad_id) considered.push_back(p);
        }
    } else if (kind == occlusion::InputKind::Features) {
        for (size_t i = 0; i < item_values.size(); ++i) piece_names.push_back("feature " + std::to_string(i));
    }
    ImGui::Spacing();
    WrappedText(wl::SaliencyHeadline(kind, r, times_input, considered, target_name, piece_names));
    const auto scaled = kind != occlusion::InputKind::Image ? std::vector<float>{}
                        : times_input ? wl::Scaled(values) : wl::ScaledSize(values);
    const ui::Tokens& t = ui::CurrentTokens();
    const auto colour = [&](float v, float alpha) {
        ImVec4 c = times_input ? ui::DivergingAt(t, v >= 0.0f ? 1.0f : -1.0f) : ui::HeatAt(t, v);
        c.w = alpha * std::min(1.0f, times_input ? std::fabs(v) : std::sqrt(v));
        return ui::ToU32(c);
    };
    ImDrawList* dl = ImGui::GetWindowDrawList();

    if (kind == occlusion::InputKind::Image && r.rows > 0 && r.columns > 0 && scaled.size() == r.rows * r.columns) {
        const float side = std::min(280.0f, ImGui::GetContentRegionAvail().x * 0.45f);
        const float h = sample_width > 0 ? side * static_cast<float>(sample_height) / static_cast<float>(sample_width) : side;
        if (sample_texture) {
            ImGui::Image(static_cast<ImTextureID>(sample_texture), ImVec2(side, h));
            ImGui::SameLine(0.0f, 24.0f);
        }
        const ImVec2 at = ImGui::GetCursorScreenPos();
        ImGui::InvisibleButton("##SaliencyHeat", ImVec2(side, h));
        if (sample_texture) dl->AddImage(static_cast<ImTextureID>(sample_texture), at, ImVec2(at.x + side, at.y + h));
        dl->AddRectFilled(at, ImVec2(at.x + side, at.y + h), DebuggerU32(DebuggerPanelBg(), 0.65f));
        const float cw = side / static_cast<float>(r.columns), ch = h / static_cast<float>(r.rows);
        for (size_t i = 0; i < scaled.size(); ++i) {
            const float x = at.x + cw * static_cast<float>(i % r.columns);
            const float y = at.y + ch * static_cast<float>(i / r.columns);
            dl->AddRectFilled(ImVec2(x, y), ImVec2(x + cw, y + ch), colour(scaled[i], 0.95f));
        }
        if (ImGui::IsItemHovered()) {
            const ImVec2 m = ImGui::GetIO().MousePos;
            const size_t col = std::min(r.columns - 1, static_cast<size_t>(std::max(0.0f, (m.x - at.x) / cw)));
            const size_t row = std::min(r.rows - 1, static_cast<size_t>(std::max(0.0f, (m.y - at.y) / ch)));
            const size_t i = row * r.columns + col;
            ImGui::SetTooltip("Row %zu, column %zu: %s", row, col, wl::SaliencyValueText(values[i], times_input).c_str());
        }
        WrappedMuted(times_input ? "Gradient \xC3\x97 input per pixel, summed over the channels."
                                 : "Gradient size per pixel: the largest over its channels.");
    } else if (DrawPositions(item_values, s.pad, values, lv::OutputRule::Unknown, true, times_input, s.position)) {
        show_inspector_ = inspector_pending_ = true;
    }
    ImGui::Spacing();
    if (times_input) {
        DrawDivergingLegend("Negative", "Positive");
        WrappedMuted("Blue: this element pulls the score down. Red: it pushes the score up. From the evaluation pass "
                     "(dropout off, BatchNorm on its running statistics).");
    } else {
        DrawHeatLegend("no effect", "strongest");
        WrappedMuted("Bright: a small change here moves the score most. The size says nothing about the direction; "
                     "Gradient \xC3\x97 input does.");
    }
}

void StudioDebuggerPanel::RenderWhereInspector() {
    ImGui::SeparatorText("Where it looks");
    if (const auto issue = WhereGraphIssue(); !issue.empty()) {
        WrappedMuted(issue);
        return;
    }
    const auto& s = *where_it_looks_;
    const auto settings = CaptureSettings();
    const bool gradient = settings.where_it_looks_method == core::WhereItLooksMethod::Saliency;
    if (s.capture_id != layer_capture_id_ || !EvalModelOutput() || s.target < 0 || !s.unavailable.empty()) {
        WrappedMuted("Select a captured sample and output in Workspace.");
        return;
    }
    const auto key = SelectionKey(layer_capture_id_, selected_layer_sample_, s.target, gradient);
    WrappedMuted(s.context);
    WrappedText(s.target_name + (gradient ? "   Saliency" : "   Occlusion"));
    if (s.job.result_key != key) {
        if (s.job.computing) WrappedMuted(s.job.cancel.load() ? "Stopping..." : "Computing...");
        else if (s.job.selection == key && s.job.stopped) WrappedMuted("Stopped. Retry this selection in Workspace.");
        else if (s.job.selection == key && !s.job.error.empty()) WrappedMuted("Calculation failed. Review the error in Workspace.");
        else if (!s.verified && !gradient) WrappedMuted(s.reference);
        else WrappedMuted("Choose Compute to explain this output.");
        return;
    }
    const auto i = s.position;
    if (s.plan.kind == occlusion::InputKind::Image) {
        WrappedMuted(gradient ? wl::SaliencyInspectorHint() : wl::InspectorHint());
        return;
    }
    if (i >= s.item_values.size() || (s.pad && s.item_values[i] == *s.pad)) return;
    ImGui::Separator();
    WrappedText(PositionName(i, s.item_values[i], s.pad.has_value()));
    if (gradient) {
        const bool product = settings.saliency_show == core::SaliencyShow::TimesInput;
        const auto& values = product ? s.saliency.times_input : s.saliency.size;
        if (i >= values.size()) return;
        WrappedMuted(product ? (s.pad ? "Gradient dot embedding" : "Gradient \xC3\x97 input") : "Gradient size");
        WrappedText(Number(values[i]));
        WrappedMuted(s.pad ? "Measured at the embedding output. Token IDs are discrete."
                            : "Measured at the captured input. No replacement was made.");
    } else {
        const auto found = std::find_if(s.pieces.begin(), s.pieces.end(), [i](const auto& p) { return p.position == i; });
        if (found == s.pieces.end()) return;
        const auto rule = lv::OutputRuleFromKey(ShownSampleFacts().output_rule);
        const double change = s.result.change.at(found - s.pieces.begin());
        WrappedMuted(s.pad ? "Replaced with PAD #" + Number(*s.pad) : "Training mean   " + Number(s.plan.fill.at(i)));
        WrappedText("Original   " + wl::ScoreText(s.result.baseline, rule, false));
        WrappedText("Replaced   " + wl::ScoreText(s.result.baseline + change, rule, false));
        WrappedText("Change   " + wl::ScoreText(change, rule, true));
    }
    ImGui::Separator();
    if (!gradient || s.pad || !s.verified) WrappedMuted(s.reference);
    if (layer_capture_label_ == kLocalDebugCaptureLabel) WrappedMuted("Local Debug uses starting weights.");
}

}  // namespace cyxwiz
