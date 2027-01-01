// Read-only inspection of Studio Debugger captures. Playback never dispatches
// a training command or maps an unverified historical node onto a live graph.
#include "studio_debugger_panel.h"
#include "studio_debugger_rolling.h"
#include "../../core/training_manager.h"
#include "../../core/studio_optimizer_presentation.h"
#include "../../core/studio_recording.h"
#include "studio_debugger_widgets.h"
#include "studio_debugger_scores.h"
#include "../../core/layer_tensor_reader.h"
#include "../../core/debug_numerics.h"
#include "../ui_widgets.h"
#include "studio_tensor_page.h"
#include <climits>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace cyxwiz {
namespace {

using Role = CapturedTensorRole;

bool Matches(const DebugTraceRecord& trace, const CapturedLayer& layer) {
    if (trace.phase != "Forward" || layer.node_id != trace.node_id) return false;
    const auto module = trace.payload.find("module_index");
    return module == trace.payload.end() || (module->is_number_integer() && module->get<size_t>() == layer.module_index);
}

void Tip(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) ImGui::SetTooltip("%s", text);
}

// A spatial thumbnail uses one actual channel. Flat outputs keep their
// row-major order. Read at most a small, bounded sample once per snapshot.
struct PreviewTile {
    bool loaded = false;
    std::vector<float> cells;
    int columns = 8;
    float peak = 0.000001f;
};

PreviewTile Thumbnail(const CapturedLayer& layer, size_t item) {
    PreviewTile tile;
    const auto* out = layer.Find(Role::Output);
    if (!out || out->tensor.NumElements() > 65536) return tile;
    try {
        const auto& shape = out->tensor.Shape();
        const auto sample = layer_view::SampleOf(out->tensor, item);
        const auto values = layer_view::ReadValues(sample);
        if (shape.size() == 4 && shape[0] && shape[1] && shape[2]) {
            const size_t rows = std::min<size_t>(8, shape[0]);
            const size_t cols = std::min<size_t>(8, shape[1]);
            tile.columns = static_cast<int>(cols);
            for (size_t y = 0; y < rows; ++y)
                for (size_t x = 0; x < cols; ++x)
                    tile.cells.push_back(values.at(((y * shape[0] / rows) * shape[1] + x * shape[1] / cols) * shape[2]));
        } else {
            tile.cells.assign(values.begin(), values.begin() + std::min<size_t>(64, values.size()));
        }
        for (float v : tile.cells) if (std::isfinite(v)) tile.peak = std::max(tile.peak, std::abs(v));
    } catch (const std::exception&) {
        // The selected tensor view gives the detailed read error.
        tile.cells.clear();
    }
    return tile;
}

bool RmseChoice(const TrainingRunRecord& run) {
    if (run.Metric() != RunMetric::Regression) return false;
    const auto key = ImGui::GetID("rmseCurve");
    auto* storage = ImGui::GetStateStorage();
    bool rmse = storage->GetBool(key);
    if (ImGui::Checkbox("Show RMSE", &rmse)) storage->SetBool(key, rmse);
    return rmse;
}

int Curve(const TrainingRunRecord& run, int epoch, bool loss, bool rmse, int* trace_tab = nullptr) {
    const auto kind = run.Metric();
    const char* title = loss ? "Loss" : rmse ? "RMSE" : RunMetricName(kind);
    const bool percent = !loss && ScoreIsPercent(kind);
    const auto metric = [percent](float value) {
        char label[48];
        if (percent) std::snprintf(label, sizeof(label), "%.2f%%", value * 100.f);
        else std::snprintf(label, sizeof(label), "%.5g", value);
        return std::string(label);
    };
    ImGui::PushID(title);
    const auto value = [loss, rmse](const TrainingEpochRecord& row, bool validation) -> std::optional<float> {
        if (!loss && rmse) return validation ? row.val_rmse : row.train_rmse;
        if (validation) return loss ? row.val_loss : row.val_metric;
        return loss ? row.train_loss : row.train_metric;
    };
    std::vector<int> epochs;
    float low = 0.f, high = 0.f;
    bool any = false, overlap = false;
    for (const auto& row : run.epochs) {
        epochs.push_back(row.epoch);
        if (row.epoch == epoch && value(row, false) && value(row, false) == value(row, true)) overlap = true;
        for (bool validation : {false, true}) {
            const auto v = value(row, validation);
            if (v && std::isfinite(*v)) {
                any = true;
                low = std::min(low, *v);
                high = std::max(high, *v);
            }
        }
    }
    if (!any) {
        ImGui::TextWrapped("%s not recorded", title);
        ImGui::PopID();
        return 0;
    }
    const float width = std::max(60.f, ImGui::GetContentRegionAvail().x);
    const float height = ImGui::GetTextLineHeight() * 8.f;
    const float margin = width > 220.f ? ImGui::CalcTextSize("-0.00000").x + 10.f : 0.f;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("##curve", ImVec2(width, height));
    const bool hover = ImGui::IsItemHovered();
    const int near_epoch = NearestReplayEpoch(epochs, (ImGui::GetIO().MousePos.x - p.x - 9 - margin) / (width - 18 - margin));
    int picked = ImGui::IsItemClicked() ? near_epoch : 0;
    const ImGuiID choice = ImGui::GetID("##seriesEpoch");
    auto* storage = ImGui::GetStateStorage();
    auto* draw = ImGui::GetWindowDrawList();
    const float first = static_cast<float>(epochs.front());
    const float span = static_cast<float>(std::max(1, epochs.back() - epochs.front()));
    const auto x = [&](int e) { return p.x + margin + 9 + (width - 18 - margin) * (e - first) / span; };
    const float top = p.y + ImGui::GetTextLineHeight() + 12.f;
    const float bottom = p.y + height - 11.f - ImGui::GetTextLineHeight();
    draw->AddRectFilled(p, ImVec2(p.x + width, p.y + height), DebuggerU32(DebuggerPanelBg()), 6.f);
    draw->AddText(ImVec2(p.x + 9, p.y + 5), DebuggerU32(DebuggerBright()), title);
    for (int i = 0; i <= 3; ++i) {
        const float y = top + (bottom - top) * static_cast<float>(i) / 3.f;
        draw->AddLine(ImVec2(p.x + 8 + margin, y), ImVec2(p.x + width - 8, y), ImGui::GetColorU32(ImGuiCol_Text, .09f));
        if (margin > 0.f && high > low) {
            char tick[32];
            const float v = i == 3 ? low : high - (high-low)*static_cast<float>(i)/3.f;
            std::snprintf(tick,sizeof tick,percent ? "%.1f%%" : "%.3g",percent ? 100.f*v : v);
            if (ImGui::CalcTextSize(tick).x < margin)
                draw->AddText({p.x+5.f,y-ImGui::GetTextLineHeight()*.5f},DebuggerU32(DebuggerMuted()),tick);
        }
    }
    for (bool validation : {false, true}) {
        const auto color = DebuggerU32(validation ? DebuggerAccentText() : DebuggerSuccess());
        bool connected = false;
        ImVec2 prev;
        for (const auto& row : run.epochs) {
            const auto v = value(row, validation);
            if (!v || !std::isfinite(*v)) { connected = false; continue; }
            const ImVec2 point(x(row.epoch), bottom - (*v - low) * (bottom - top) / std::max(.000001f, high - low));
            if (connected) {
                if (validation) {
                    const float dx = point.x - prev.x, dy = point.y - prev.y;
                    const float length = std::max(1.f, std::hypot(dx, dy));
                    for (float t = 0.f; t < length; t += 9.f) {
                        const float end = std::min(t + 5.f, length);
                        draw->AddLine({prev.x + dx*t/length, prev.y + dy*t/length},
                                      {prev.x + dx*end/length, prev.y + dy*end/length}, color, 1.8f);
                    }
                } else draw->AddLine(prev, point, color, 3.f);
            }
            const float radius = row.epoch == epoch ? 4.5f : 2.f;
            if (validation) draw->AddCircle(point, radius + 1.5f, color, 0, 1.6f);
            else draw->AddCircleFilled(point, radius, color);
            if (validation && row.epoch == run.scores.restored.epoch) {
                draw->AddQuad({point.x,point.y-8}, {point.x+8,point.y}, {point.x,point.y+8},
                              {point.x-8,point.y}, DebuggerU32(DebuggerWarning()), 2.f);
            }
            prev = point;
            connected = true;
        }
    }
    const int count = static_cast<int>(epochs.size());
    const float tick_width = ImGui::CalcTextSize(std::to_string(epochs.back()).c_str()).x + 14.f;
    const int ticks = std::min(count, std::max(1, int((width - margin) / tick_width)));
    float edge = p.x + margin;
    for (int i = 0; i < ticks; ++i) {
        const int e = epochs[static_cast<size_t>(std::lround(i * double(count - 1) / std::max(1, ticks - 1)))];
        const auto label = std::to_string(e);
        const float w = ImGui::CalcTextSize(label.c_str()).x;
        const float left = std::clamp(x(e) - w * .5f, p.x + 3.f, std::max(p.x + 3.f, p.x + width - w - 4.f));
        if (left < edge && i > 0) continue;
        if (i + 1 < ticks && left + w + tick_width > p.x + width) continue;
        draw->AddText({left, bottom+6.f}, DebuggerU32(DebuggerMuted()), label.c_str());
        edge = left + w + 6.f;
    }
    if (trace_tab) {
        const auto ordinate = [&](const TrainingEpochRecord& row, bool validation) -> float {
            const auto v = value(row, validation);
            if (!v || !std::isfinite(*v)) return NAN;
            return bottom - (*v - low) * (bottom-top) / std::max(.000001f, high-low);
        };
        for (const auto& row : run.epochs) {
            if (!picked || row.epoch != picked) continue;
            const auto hit = sample_trace::Point(ImGui::GetIO().MousePos.y, ordinate(row, false),
                                                  ordinate(row, true), ImGui::GetTextLineHeight());
            if (hit == sample_trace::Hit::Choose) {
                storage->SetInt(choice, picked);
                ImGui::OpenPopup("Select series");
                picked = 0;
            } else *trace_tab = hit == sample_trace::Hit::Training ? 0 : 2;
            break;
        }
        if (ImGui::BeginPopup("Select series")) {
            const int which = storage->GetInt(choice);
            ImGui::TextDisabled("%s   Epoch %d", title, which);
            for (const auto& row : run.epochs) if (row.epoch == which) {
                for (bool validation : {false, true}) {
                    if (const auto v = value(row, validation)) {
                        const std::string text = std::string(validation ? "Validation   " : "Training   ") + metric(*v);
                        if (ImGui::Selectable(text.c_str())) {
                            picked = which;
                            *trace_tab = validation ? 2 : 0;
                        }
                    }
                }
            }
            ImGui::EndPopup();
        }
    }
    if (epoch > 0) draw->AddLine(ImVec2(x(epoch), top), ImVec2(x(epoch), bottom), DebuggerU32(DebuggerMuted()));
    if (hover) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        ImGui::BeginTooltip();
        ImGui::Text("Epoch %d    Click to inspect", near_epoch);
        for (const auto& row : run.epochs) {
            if (row.epoch != near_epoch) continue;
            if (const auto v = value(row, false)) ImGui::Text("Train  %s", metric(*v).c_str());
            if (const auto v = value(row, true)) ImGui::Text("Validation  %s", metric(*v).c_str());
            else ImGui::TextUnformatted(!row.val_loss ? "Validation skipped" :
                                       row.val_no_pairs ? "No comparable validation pairs" : "Validation metric not recorded");
            if (row.epoch == run.scores.restored.epoch) ImGui::TextUnformatted("Restored checkpoint");
        }
        ImGui::EndTooltip();
    }
    for (const auto& row : run.epochs) {
        if (row.epoch != epoch) continue;
        const auto train = value(row, false), val = value(row, true);
        DrawMetricLine(std::string("Train ") +
                       (train ? metric(*train) : row.train_no_pairs ? "no comparable pairs" : "not recorded") +
                       "    Validation " +
                       (val ? metric(*val) : !row.val_loss ? "skipped" :
                        row.val_no_pairs ? "no comparable pairs" : "not recorded"));
        if (val && train) {
            ImGui::TextWrapped("Gap %+.5g%s%s", (*val - *train) * (percent ? 100.f : 1.f), percent ? " pp" : "",
                               overlap ? "    Series coincide" : "");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Validation minus training. Accuracy gaps use percentage points.");
        }
        break;
    }
    ImGui::PopID();
    return picked;
}

std::string EpochLine(const TrainingEpochRecord& row, RunMetric kind, bool validation) {
    if (validation && !row.val_loss) return "Validation skipped";
    RunScore score;
    score.loss = validation ? *row.val_loss : row.train_loss;
    score.value = validation ? row.val_metric : row.train_metric;
    score.rmse = validation ? row.val_rmse : row.train_rmse;
    score.no_pairs = validation ? row.val_no_pairs : row.train_no_pairs;
    return std::string(validation ? "Validation" : "Training") + "    Loss " + ScoreNumber(score.loss) +
           "    " + ScoreText(kind, score);
}

int RecordedResults(const TrainingRunRecord& record, int epoch, bool& original, bool& all, std::string& anchor) {
    int seek = 0;
    const auto& scores = record.scores;
    if (const int restored = scores.restored.epoch) {
        ImGui::TextWrapped("Diamond marks the restored checkpoint at epoch %d.", restored);
        const auto& rows = record.epochs;
        if (std::any_of(rows.begin(), rows.end(), [=](const auto& row) { return row.epoch == restored; })) {
            SameLineIfFits(145.f);
            if (ui::GhostButton("Go to restored")) seek = restored;
        }
    }
    if (ImGui::TreeNode("Run results and checkpoint")) {
        DrawRunScores(scores);
        ImGui::TreePop();
    }
    if (!ImGui::TreeNode("Training log")) {
        anchor.clear();
        return seek;
    }
    ImGui::Checkbox("Original messages", &original);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Show the exact epoch messages saved by this run");
    SameLineIfFits(118.f);
    ImGui::Checkbox("All epochs", &all);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Show the full log or only the selected epoch");
    const auto key = record.run_id + "/" + std::to_string(epoch) + (original ? "/original" : "/summary") +
                     (all ? "/all" : "/single") + "/" + std::to_string(int(ImGui::GetContentRegionAvail().x));
    const bool source = !original || std::any_of(record.epochs.begin(), record.epochs.end(),
                                                [](const auto& r) { return !r.log_line.empty(); });
    if (!source) ImGui::TextWrapped("Original epoch messages were not saved. Clear Original messages to read recorded metrics.");
    else if (epoch <= 0 && !all) ImGui::TextWrapped("Select an epoch above to see its messages.");
    else {
        if (ImGui::BeginChild("##epochMessages", {0, ImGui::GetTextLineHeightWithSpacing() * (all ? 11.f : 6.f)})) {
            for (const auto& row : record.epochs) {
                const bool selected = row.epoch == epoch;
                if (!all && !selected) continue;
                ImGui::PushID(row.epoch);
                ImGui::BeginGroup();
                const auto label = "Epoch " + std::to_string(row.epoch);
                if (ImGui::Selectable(label.c_str(), selected)) seek = row.epoch;
                if (original) {
                    DrawMetricLine(row.log_line.empty() ? "Original message not recorded" : row.log_line);
                } else {
                    for (bool validation : {false, true})
                        DrawMetricLine(EpochLine(row, record.Metric(), validation));
                    if (scores.best.epoch == row.epoch) DrawMetricLine(CheckpointText(scores.kind, scores.best));
                    if (scores.restored.epoch == row.epoch) ImGui::TextWrapped("Restored for evaluation");
                    if (scores.test.epoch == row.epoch)
                        DrawMetricLine("Held-out test    Loss " + ScoreNumber(scores.test.loss) +
                                       "    " + ScoreText(scores.kind, scores.test));
                }
                ImGui::EndGroup();
                if (selected && anchor != key) ImGui::SetScrollHereY(.5f);
                ImGui::PopID();
            }
            anchor = key;
        }
        ImGui::EndChild();
    }
    ImGui::TreePop();
    return seek;
}

std::string TensorKey(const CapturedTensor& tensor) {
    const std::string role = CapturedTensorRoleName(tensor.role);
    if (tensor.role == Role::Input || tensor.role == Role::Output)
        return tensor.name.empty() ? role : tensor.name;
    const bool weight = (tensor.role == Role::Gradient || tensor.role == Role::Parameter) && tensor.name == "weights";
    return role + "/" + (weight ? "weight" : tensor.name);
}

bool ComparableGradients(const CapturedLayer& current, const CapturedLayer& other) {
    if (!current.SameCall(other)) return false;
    size_t count = 0;
    for (const auto& t : current.tensors) {
        if (t.role != Role::Gradient) continue;
        const auto* prior = other.Find(t.role, t.name);
        if (!prior || prior->tensor.Shape() != t.tensor.Shape() ||
            prior->tensor.GetDataType() != t.tensor.GetDataType()) return false;
        ++count;
    }
    const auto other_count = std::count_if(other.tensors.begin(), other.tensors.end(),
                                            [](const auto& t) { return t.role == Role::Gradient; });
    return count && count == static_cast<size_t>(other_count);
}

}  // namespace

void StudioDebuggerPanel::InspectTensor(size_t layer, size_t tensor, int offset) {
    if (!layer_capture_ || layer >= layer_capture_->Layers().size()) return;
    const auto& tensors = layer_capture_->Layers()[layer].tensors;
    if (tensor >= tensors.size()) return;
    PickLayer(layer);
    replay_.preference = TensorKey(tensors[tensor]);
    replay_.tensor = static_cast<int>(tensor);
    if (offset >= 0) {
        auto axes = tensors[tensor].tensor.Shape();
        if (tensors[tensor].role == CapturedTensorRole::Output && axes.size() >= 2) {
            const bool spatial = axes.size() == 4;
            const size_t batch = spatial ? axes.back() : axes.front();
            const auto units = batch ? tensors[tensor].tensor.NumElements() / batch : 0;
            if (units) {
                selected_layer_sample_ = spatial ? offset % batch : offset / units;
                offset = static_cast<int>(spatial ? offset / batch : offset % units);
            }
            axes = layer_view::PerSampleShape(axes);
        }
        replay_.offset = offset;
        replay_.offsets[{replay_.preference, axes}] = offset;
    }
    SelectSection(StudioDebuggerSection::Model);
    section_view_[static_cast<int>(active_section_)] = studio_optimizer::kRecordedTensorView;
}

void StudioDebuggerPanel::RenderSavedPath() {
    RefreshLayerCaptureSource();
    const auto& graph = Recording();
    if (graph.nodes.empty()) {
        ImGui::TextWrapped("This run has no saved graph. Use Layers to inspect the calls that were recorded.");
        return;
    }
    size_t covered = 0;
    if (layer_capture_) for (const auto& node : graph.nodes)
        covered += std::any_of(layer_capture_->Layers().begin(), layer_capture_->Layers().end(),
                               [&](const auto& layer) { return layer.node_id == node.id; });
    ImGui::TextColored(DebuggerBright(), "Saved graph     %zu nodes     %zu links", graph.nodes.size(), graph.edges.size());
    if (layer_capture_) ImGui::TextWrapped("%zu nodes with layer records     %zu with graph links only",
                                           covered, graph.nodes.size() - covered);
    else ImGui::TextDisabled("No evaluation snapshot loaded");
    RenderRecordedGraph(true);
    const auto* selected = graph.Find(recorded_node_);
    if (!selected) return;
    ImGui::Spacing();
    ImGui::TextColored(DebuggerBright(), "%s  #%d", selected->name.c_str(), selected->id);
    bool found = false;
    if (layer_capture_) for (size_t i = 0; i < layer_capture_->Layers().size(); ++i) {
        const auto& layer = layer_capture_->Layers()[i];
        if (layer.node_id != selected->id) continue;
        found = true;
        ImGui::PushID(static_cast<int>(i));
        ImGui::Text("Step %zu    %zu tensors", i + 1, layer.tensors.size());
        SameLineIfFits(140.f);
        if (ui::SecondaryButton("Node Debug", !layer.tensors.empty())) {
            PickLayer(i);
            SelectSection(StudioDebuggerSection::Replay);
            replay_.detail = true;
        }
        Tip("Open the saved call without running the graph");
        ImGui::PopID();
    }
    if (!found) ImGui::TextWrapped("Graph links only. No layer record for this node in the selected snapshot.");
    int index = 0;
    for (const auto& edge : graph.edges) {
        const bool input = edge[2] == selected->id;
        if (!input && edge[0] != selected->id) continue;
        const auto* peer = graph.Find(input ? edge[0] : edge[2]);
        if (!peer) continue;
        ImGui::PushID(index++);
        ImGui::TextDisabled("%s %d", input ? "From pin" : "To pin", input ? edge[1] : edge[3]);
        SameLineIfFits(140.f);
        if (ui::LinkButton((peer->name + " #" + std::to_string(peer->id)).c_str())) {
            SelectRecordedGraphNode(peer->id);
        }
        ImGui::PopID();
    }
}

struct StudioDebuggerPanel::ReplayPreviews {
    struct Norms { std::optional<double> grad, weight, delta; std::string error; };
    std::shared_ptr<const LayerCapture> norm_reference;
    uint64_t norms_id = 0;
    std::vector<Norms> norms;
    uint64_t tiles_id = 0;
    size_t tiles_item = 0;
    std::vector<PreviewTile> tiles;
    float scale = 1.f;
};

void StudioDebuggerPanel::RenderRecordedPreview(size_t index) {
    if (!replay_.previews) replay_.previews = std::make_shared<ReplayPreviews>();
    auto& cache = *replay_.previews;
    const auto& layers = layer_capture_->Layers();
    if (cache.tiles_id != layer_capture_id_ || cache.tiles_item != selected_layer_sample_ || cache.tiles.size() != layers.size()) {
        cache.tiles_id = layer_capture_id_;
        cache.tiles_item = selected_layer_sample_;
        cache.tiles.assign(layers.size(), PreviewTile{});
    }
    const auto origin = ImGui::GetCursorScreenPos();
    const float size = 1.5f * ImGui::GetTextLineHeight();
    ImGui::InvisibleButton("##preview", ImVec2(size, size));
    if (ImGui::IsItemVisible()) {
        auto& tile = cache.tiles[index];
        if (!tile.loaded) {
            tile = Thumbnail(layers[index], cache.tiles_item);
            tile.loaded = true;
        }
        if (ImGui::IsItemClicked()) PickLayer(index);
        Tip(tile.cells.empty() ? "No small output preview. Open the layer to inspect its tensors."
                               : "Sampled output for this item. Spatial maps show channel zero.");
        auto* draw = ImGui::GetWindowDrawList();
        const float cell = size / 8.f;
        for (int k = 0; k < static_cast<int>(tile.cells.size()); ++k) {
            const float v = tile.cells[k];
            const float x = origin.x + (k % tile.columns) * cell;
            const float y = origin.y + (k / tile.columns) * cell;
            const float alpha = std::isfinite(v) ? .13f + .87f * std::abs(v) / tile.peak : .4f;
            draw->AddRectFilled(ImVec2(x, y), ImVec2(x + cell, y + cell),
                                DebuggerU32(v < 0 ? DebuggerWarning() : DebuggerSuccess(), alpha));
        }
    }
    ImGui::SameLine();
}

bool StudioDebuggerPanel::ViewingCaptureHistory() const {
    if (shown_training_run_.empty()) return false;
    const int view = section_view_[static_cast<int>(active_section_)];
    if (active_section_ == StudioDebuggerSection::Runtime && view == 7)
        return rolling_open_ && rolling_view_ && rolling_view_->show_archive &&
               !TrainingManager::Instance().IsTrainingActive();
    return active_section_ == StudioDebuggerSection::Replay ||
           (active_section_ == StudioDebuggerSection::Runtime && (view == 2 || view == 9 ||
             (view == 1 && timeline_page_ == 1))) ||
           (active_section_ == StudioDebuggerSection::Training && section_view_[static_cast<int>(active_section_)] != 2) ||
           (active_section_ == StudioDebuggerSection::Model &&
            (section_view_[static_cast<int>(active_section_)] == 0 ||
             section_view_[static_cast<int>(active_section_)] == 3 ||
             section_view_[static_cast<int>(active_section_)] == studio_optimizer::kRecordedTensorView)) ||
           (active_section_ == StudioDebuggerSection::Overview && section_view_[0] != 0);
}

void StudioDebuggerPanel::RenderTrainingHistory(bool gradients) {
    RefreshLayerCaptureSource();
    const auto& run = ShownTrainingRecord();
    if (!shown_training_read_ || layer_capture_loading_) {
        ImGui::TextDisabled("Reading the selected run...");
        return;
    }
    if (!replay_.epoch)
        for (const auto& row : shown_training_captures_)
            if (row.label == layer_capture_label_) replay_.epoch = row.epoch;
    if (!replay_.epoch && run && !run->epochs.empty() && shown_training_captures_.empty())
        replay_.epoch = run->epochs.back().epoch;
    ImGui::TextColored(DebuggerBright(), "Epoch %d", replay_.epoch);
    SameLineIfFits(180.f);
    ImGui::TextDisabled("%s", layer_capture_ ? "Recorded evaluation" : "Metrics only");
    SameLineIfFits(125.f);
    if (ui::SecondaryButton(ICON_FA_PLAY " Replay")) SelectSection(StudioDebuggerSection::Replay);
    Tip("Follow the selected epoch in the recorded pass");
    if (!shown_training_captures_.empty()) {
        SameLineIfFits(182.f);
        ImGui::SetNextItemWidth(std::min(ImGui::GetContentRegionAvail().x, 185.f));
        const auto preview = layer_capture_ ? "Epoch " + std::to_string(replay_.epoch) : std::string("Go to capture");
        if (ImGui::BeginCombo("##trainingCapture", preview.c_str())) {
            for (const auto& row : shown_training_captures_) {
                const auto label = "Epoch " + std::to_string(row.epoch);
                if (ImGui::Selectable(label.c_str(), row.epoch == replay_.epoch)) SeekReplayEpoch(row.epoch);
            }
            ImGui::EndCombo();
        }
        Tip("Jump directly to an epoch with saved layer tensors");
    }
    SameLineIfFits(160.f);
    if (ui::SecondaryButton(gradients ? "View curves" : "Compare gradients", gradients || bool(layer_capture_)))
        section_view_[static_cast<int>(StudioDebuggerSection::Training)] = gradients ? 0 : 1;
    if (!gradients) {
        if (!run || run->epochs.empty()) {
            ImGui::TextWrapped("No epoch metrics were saved with this capture.");
            return;
        }
        ImGui::Spacing();
        ImGui::TextColored(DebuggerSuccess(), "Training");
        ImGui::SameLine();
        ImGui::TextColored(DebuggerAccentText(), "Validation");
        SameLineIfFits(230.f);
        ImGui::TextWrapped("Select an epoch on either curve. Validation uses rings and dashes.");
        const bool rmse = RmseChoice(*run);
        const int columns = ImGui::GetContentRegionAvail().x >= 36 * ImGui::GetFontSize() ? 2 : 1;
        if (ImGui::BeginTable("##metrics", columns, ImGuiTableFlags_SizingStretchSame)) {
            for (bool loss : {true, false}) {
                ImGui::TableNextColumn();
                const int epoch = Curve(*run, replay_.epoch, loss, rmse);
                if (epoch > 0) SeekReplayEpoch(epoch);
            }
            ImGui::EndTable();
        }
        if (const int seek = RecordedResults(*run, replay_.epoch, original_log_, all_log_epochs_, log_anchor_))
            SeekReplayEpoch(seek);
        if (!layer_capture_) ImGui::TextWrapped("This epoch has metrics only. Select a saved evaluation to inspect tensors.");
        return;
    }
    if (!layer_capture_) {
        ImGui::TextWrapped("No layer snapshot at this epoch. Choose a recorded evaluation in Replay.");
        return;
    }
    if (!replay_.previews) replay_.previews = std::make_shared<ReplayPreviews>();
    auto& cache = *replay_.previews;
    const auto& layers = layer_capture_->Layers();
    if (layer_capture_labels_.size() > 1) RenderSnapshotComparison();
    if (cache.norms_id != layer_capture_id_ || cache.norm_reference != compare_capture_ || cache.norms.size() != layers.size()) {
        cache.norms_id = layer_capture_id_;
        cache.norm_reference = compare_capture_;
        cache.norms.clear();
        for (const auto& layer : layers) {
            ReplayPreviews::Norms values;
            try {
                for (const auto& t : layer.tensors) {
                    if (t.role != Role::Gradient && t.role != Role::Parameter) continue;
                    auto& norm = t.role == Role::Gradient ? values.grad : values.weight;
                    const auto summary = ScanDebugTensorNumerics(t.tensor, gui::NodeType::Dense);
                    norm = std::hypot(norm.value_or(0.), summary.l2_norm);
                }
                if (values.grad && compare_capture_) {
                    for (const auto& other : compare_capture_->Layers()) {
                        if (!ComparableGradients(layer, other)) continue;
                        double norm = 0.;
                        for (const auto& t : other.tensors)
                            if (t.role == Role::Gradient)
                                norm = std::hypot(norm, ScanDebugTensorNumerics(t.tensor, gui::NodeType::Dense).l2_norm);
                        values.delta = *values.grad - norm;
                        break;
                    }
                }
            } catch (const std::exception& e) { values.error = e.what(); }
            cache.norms.push_back(std::move(values));
        }
    }
    ImGui::TextWrapped("Evaluation gradients    Ratio divides gradient L2 by parameter L2.");
    if (run) {
        ImGui::PushID("trainingOptimizer");
        if (ImGui::CollapsingHeader("Optimizer checkpoint")) RenderOptimizer();
        ImGui::PopID();
    }
    double largest_ratio = 0.;
    for (const auto& v : cache.norms) {
        if (!v.error.empty() || !v.grad || !v.weight || *v.weight <= 0) continue;
        const double ratio = *v.grad / *v.weight;
        if (std::isfinite(ratio)) largest_ratio = std::max(largest_ratio, ratio);
    }
    const bool compare = !compare_label_.empty();
    if (compare) ImGui::TextWrapped("Change in gradient L2 from %s. Only matching calls, names and shapes are compared.", compare_label_.c_str());
    const bool compact = ImGui::GetContentRegionAvail().x < 34.f * ImGui::GetFontSize();
    if (ImGui::BeginTable("##capturedNorms", compact ? 1 : compare ? 5 : 4, ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn("Layer", ImGuiTableColumnFlags_WidthStretch, 1.6f);
        if (!compact) {
            for (const char* name : {"Gradient L2", "Parameter L2", "Ratio"}) ImGui::TableSetupColumn(name);
            if (compare) ImGui::TableSetupColumn("Change");
        }
        ImGui::TableHeadersRow();
        for (size_t i = 0; i < cache.norms.size(); ++i) {
            const auto& v = cache.norms[i];
            if (!v.grad && !v.weight && v.error.empty()) continue;
            ImGui::TableNextColumn();
            ImGui::PushID(static_cast<int>(i));
            const auto name = layers[i].node_name + " #" + std::to_string(layers[i].node_id);
            if (ImGui::Selectable(name.c_str(), selected_layer_ == i && !replay_.missing)) PickLayer(i);
            Tip("Select this layer to inspect its parameter gradients below");
            if (!v.error.empty()) {
                ImGui::TextWrapped("Could not read this snapshot.");
                if (ImGui::TreeNode("Details")) { ImGui::TextWrapped("%s", v.error.c_str()); ImGui::TreePop(); }
            }
            const auto cell = [&](const char* label, const std::optional<double>& value) {
                if (compact) { ImGui::TextDisabled("%s", label); SameLineIfFits(102.f); }
                else ImGui::TableNextColumn();
                if (value && v.error.empty()) ImGui::Text("%.5g", *value);
                else ImGui::TextDisabled("-");
            };
            cell("Gradient L2", v.grad);
            cell("Parameter L2", v.weight);
            cell("Ratio", v.grad && v.weight && *v.weight > 0 ? std::optional<double>(*v.grad / *v.weight) : std::nullopt);
            if (v.error.empty() && v.grad && v.weight && *v.weight > 0 && largest_ratio > 0) {
                const auto fraction = static_cast<float>(*v.grad / *v.weight / largest_ratio);
                if (std::isfinite(fraction)) {
                    ImGui::ProgressBar(fraction, ImVec2(-1.f, 4.f), "");
                    Tip("Relative to the largest finite ratio in this evaluation");
                }
            }
            if (compare) cell("Change", v.delta);
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (replay_.missing || selected_layer_ >= layers.size()) return;
    const auto& layer = layers[selected_layer_];
    ImGui::Spacing();
    ImGui::TextColored(DebuggerBright(), "%s  #%d", layer.node_name.c_str(), layer.node_id);
    if (ui::SecondaryButton("Open layer")) {
        SelectSection(StudioDebuggerSection::Model);
        section_view_[static_cast<int>(active_section_)] = 0;
    }
    SameLineIfFits(120.f);
    if (ui::SecondaryButton("Node Debug", !layer.tensors.empty())) {
        SelectSection(StudioDebuggerSection::Replay);
        replay_.detail = true;
    }
    bool any = false;
    for (size_t i = 0; i < layer.tensors.size(); ++i) {
        const auto& tensor = layer.tensors[i];
        if (tensor.role != Role::Gradient) continue;
        any = true;
        ImGui::PushID(static_cast<int>(i));
        ImGui::TextWrapped("%s    %s", tensor.name.c_str(), layer_view::ShapeText(tensor.tensor.Shape()).c_str());
        SameLineIfFits(168.f);
        if (ui::SecondaryButton("Inspect gradient")) InspectTensor(selected_layer_, i);
        Tip("Read this parameter gradient in the recorded tensor viewer");
        ImGui::PopID();
    }
    if (!any) ImGui::TextWrapped("No parameter gradient was recorded for this call.");
    if (layer_capture_->Truncated()) ImGui::TextWrapped("The capture budget was reached. Norms cover retained tensors only.");
}

void StudioDebuggerPanel::ResetReplay() {
    replay_ = {};
    selected_weight_ = 0;
    clicked_channel_layer_ = std::numeric_limits<size_t>::max();
    layer_keep_node_.reset();
    selected_layer_sample_ = 0;
    compare_label_.clear();
    compare_read_.clear();
    compare_capture_.reset();
    canvas_node_title_.clear();
}

void StudioDebuggerPanel::PickLayer(size_t index) {
    if (!layer_capture_ || index >= layer_capture_->Layers().size()) return;
    const auto& layer = layer_capture_->Layers()[index];
    if (selected_layer_ != index) {
        selected_channel_rank_ = 0;
        heatmap_row_begin_ = 0;
        heatmap_kernel_position_ = -1;
        selected_weight_ = 0;
    }
    selected_layer_ = index;
    layer_keep_node_.reset();
    replay_.missing = false;
    canvas_node_title_.clear();
    if (!shown_training_run_.empty()) {
        recorded_node_ = layer.node_id;
        center_recording_ = true;
        return;
    }
    selected_graph_node_ = layer.node_id;
    selected_trace_index_ = -1;
    for (size_t i = 0; i < session_.traces.size(); ++i) {
        if (!Matches(session_.traces[i], layer)) continue;
        selected_trace_index_ = static_cast<int>(i);
        break;
    }
}

void StudioDebuggerPanel::MatchTraceLayer() {
    if (!shown_training_run_.empty() || !layer_capture_) return;
    const auto& layers = layer_capture_->Layers();
    const int index = selected_trace_index_;
    const auto* trace = index >= 0 && index < static_cast<int>(session_.traces.size()) ? &session_.traces[index] : nullptr;
    if (selected_graph_node_ < 0 && (!trace || trace->phase != "Forward")) return;
    replay_.missing = true;
    for (size_t i = 0; i < layers.size(); ++i) {
        if (trace && trace->phase == "Forward" ? !Matches(*trace, layers[i]) :
            layers[i].node_id != selected_graph_node_) continue;
        selected_layer_ = i;
        replay_.missing = false;
        break;
    }
}

void StudioDebuggerPanel::SeekReplayEpoch(int epoch) {
    if (shown_training_run_.empty()) return;
    const auto& snapshots = shown_training_captures_;
    const auto it = std::find_if(snapshots.begin(), snapshots.end(), [epoch](const auto& row) {
        return row.epoch == epoch;
    });
    if (it == snapshots.end()) {
        // Keep the requested node for the next capture, but never display
        // the last epoch's tensors or accept an outstanding load for it.
        ShowLayerSnapshot({});
        layer_capture_listed_ = true;
        replay_.missing = true;
    } else {
        replay_.missing = false;
        ShowLayerSnapshot(it->label);
    }
    replay_.epoch = epoch;
}

void StudioDebuggerPanel::RenderReplay(bool inspector) {
    if (load_in_progress_) { ImGui::TextDisabled("Opening recording..."); return; }
    RefreshLayerCaptureSource();
    auto& cursor = replay_;
    const bool training = !shown_training_run_.empty();
    const auto& record = ShownTrainingRecord();
    const bool curves = record && !record->epochs.empty();
    const auto capture = layer_capture_; // keep this frame valid while an asynchronous seek starts
    const int count = capture ? static_cast<int>(capture->Layers().size()) : 0;
    const bool ready = !cursor.missing && selected_layer_ < static_cast<size_t>(count);
    if (training && curves && cursor.samples && (inspector || cursor.trace_tab==6)) {
        // The result trace owns keyboard navigation and keeps the playhead fixed.
        RenderSampleTrace(inspector);
        return;
    }
    if (training && curves && cursor.check_pair && !cursor.samples && inspector &&
        active_section_ == StudioDebuggerSection::Replay) {
        RenderPairedInputs(true);
        return;
    }
    if (training && curves && cursor.check_gradient && !cursor.samples && inspector &&
        active_section_ == StudioDebuggerSection::Replay) {
        RenderGradientCheck(true);
        return;
    }
    if (training && curves && cursor.experiment && !cursor.samples && inspector &&
        active_section_ == StudioDebuggerSection::Replay) {
        RenderControlledReplay(true);
        return;
    }
    if (inspector && !ready) {
        ImGui::TextWrapped("No saved tensor at this selection.");
        if (!training && selected_trace_index_ >= 0) RenderSelectedTraceDetails();
        return;
    }
    if (curves && !cursor.epoch && shown_training_captures_.empty()) cursor.epoch = record->epochs.back().epoch;
    if (training && !cursor.epoch && capture)
        for (const auto& row : shown_training_captures_)
            if (row.label == layer_capture_label_) cursor.epoch = row.epoch;
    const bool keys = !inspector && ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows) &&
                      !ImGui::GetIO().WantTextInput && !ImGui::IsAnyItemActive();
    if (!inspector) {
        if (training && curves) {
            const char* const views[] = {"Node replay", "Sample trace", "Controlled replay", "Gradient check", "Paired inputs"};
            int view = cursor.samples ? 1 : cursor.check_pair ? 4 : cursor.check_gradient ? 3 : cursor.experiment ? 2 : 0;
            SubViewSelector("##replayLens", views, IM_ARRAYSIZE(views), &view);
            if (cursor.samples != (view == 1) || cursor.experiment != (view == 2) ||
                cursor.check_gradient != (view == 3) || cursor.check_pair != (view == 4)) {
                cursor.samples = view == 1;
                cursor.experiment = view == 2;
                cursor.check_gradient = view == 3;
                cursor.check_pair = view == 4;
                if (!cursor.check_pair) cursor.paired.reset();
                if (!cursor.check_gradient) cursor.gradient.reset();
                if (!cursor.experiment) cursor.controlled.reset();
                cursor.playing = false;
                inspector_pending_ = view == 0 || inspector_beside_workspace_;
                if (view != 0) cursor.scope = 0;
            }
            Tip("Inspect calls, trace samples, check a derivative or compare two inputs under the same weights.");
            if (cursor.check_pair) {
                RenderPairedInputs(false);
                return;
            }
            if (cursor.check_gradient) {
                RenderGradientCheck(false);
                return;
            }
            if (cursor.experiment) {
                RenderControlledReplay(false);
                return;
            }
        }
        const bool events = !training && !session_.traces.empty();
        if ((!training || (shown_training_read_ && !curves)) && cursor.scope == 0) cursor.scope = 1;
        if (training && cursor.scope == 2) cursor.scope = 0;
        const bool can_play = cursor.scope == 0 ? curves && record->epochs.size() > 1 :
                              cursor.scope == 1 ? ready && count > 1 : events;
        const bool tick = cursor.playing && ImGui::GetTime() >= cursor.due && !layer_capture_loading_;
        if (tick) cursor.due = ImGui::GetTime() + 2.8 / (1 << cursor.speed);
        const auto step = [&](int direction) {
            const int from = static_cast<int>(selected_layer_);
            const int to = ReplayStep(from, direction, count);
            if (!ready || to < 0) { cursor.playing = false; return; }
            PickLayer(static_cast<size_t>(to));
        };
        const bool prev = ui::SecondaryButton(ICON_FA_BACKWARD_STEP " Previous node", ready && selected_layer_ > 0,
                                               "No earlier recorded layer");
        Tip("Previous recorded forward call. Left arrow. Weights stay unchanged.");
        SameLineIfFits(135.f);
        const bool next = ui::SecondaryButton(ICON_FA_FORWARD_STEP " Next node", ready && selected_layer_ + 1 < static_cast<size_t>(count),
                                               "No later recorded layer");
        Tip("Next captured forward call. Right arrow. Uncaptured operations are skipped.");
        // The visual event timeline steps through backward calls independently of forward layers.
        const bool layer_keys = keys && !(cursor.samples && cursor.trace_tab == 5);
        if (ready && (prev || next || (layer_keys && (ImGui::IsKeyPressed(ImGuiKey_LeftArrow) ||
                                                 ImGui::IsKeyPressed(ImGuiKey_RightArrow))))) {
            cursor.playing = false;
            cursor.samples = false;
            step(prev || ImGui::IsKeyPressed(ImGuiKey_LeftArrow) ? -1 : 1);
        }
        SameLineIfFits(115.f);
        if (ui::GhostButton(cursor.detail ? ICON_FA_ARROW_UP " Step Out" : ICON_FA_ARROW_DOWN " Step In",
                            ready, "Select a captured layer first", cursor.detail) ||
            (keys && ready && ImGui::IsKeyPressed(ImGuiKey_Enter))) {
            cursor.samples = false;
            cursor.detail = !cursor.detail;
        }
        Tip("Inspect the selected recorded tensors. Step Out returns to the same call.");
        SameLineIfFits(108.f);
        if (ui::PrimaryButton(cursor.playing ? ICON_FA_PAUSE " Pause" : ICON_FA_PLAY " Replay",
                              can_play || cursor.playing, "Choose an available recording and playback scope",
                              ui::ButtonSize::Small) || (keys && can_play && ImGui::IsKeyPressed(ImGuiKey_Space))) {
            cursor.playing = !cursor.playing;
            cursor.due = ImGui::GetTime() + 2.8 / (1 << cursor.speed);
            if (cursor.playing && cursor.scope == 1 && selected_layer_ + 1 == static_cast<size_t>(count)) PickLayer(0);
            if (cursor.playing && cursor.scope == 0 && curves && cursor.epoch == record->epochs.back().epoch)
                SeekReplayEpoch(record->epochs.front().epoch);
            if (cursor.playing && cursor.scope == 2 && selected_trace_index_ + 1 == static_cast<int>(session_.traces.size()))
                selected_trace_index_ = -1;
        }
        Tip("Play saved data at an illustrative speed. Training continues independently.");
        SameLineIfFits(208.f);
        ImGui::SetNextItemWidth(109.f);
        const char* modes[] = {"Epochs", "Nodes", "Events"};
        if (ImGui::BeginCombo("##scope", modes[cursor.scope])) {
            for (int i = 0; i < 3; ++i) {
                if ((i == 0 && !curves) || (i == 2 && !events)) continue;
                if (ImGui::Selectable(modes[i], cursor.scope == i)) {
                    cursor.scope = i;
                    cursor.playing = false;
                    if (i != 0) cursor.samples = false;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(83.f);
        ImGui::Combo("##rate", &cursor.speed, "0.5x\0" "1x\0" "2x\0" "4x\0");
        SameLineIfFits(110.f);
        if (ui::GhostButton("Exit replay") || (keys && ImGui::IsKeyPressed(ImGuiKey_Escape))) {
            if (cursor.detail && ImGui::IsKeyPressed(ImGuiKey_Escape)) cursor.detail = false;
            else {
                SelectSection(StudioDebuggerSection::Model);
                section_view_[static_cast<int>(active_section_)] = 0;
                return;
            }
        }
        Tip("Return to Model and keep this recording and layer selected");
        SameLineIfFits(82.f);
        if (ui::GhostButton("Guide")) ImGui::OpenPopup("Replay guide");
        Tip("How to read recordings and use keyboard shortcuts");
        if (ImGui::BeginPopup("Replay guide")) {
            ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 330.f);
            ImGui::TextUnformatted("Click a recorded curve to seek a saved evaluation. A point without a snapshot has metrics only.");
            ImGui::Spacing();
            ImGui::TextUnformatted("Left / Right    Previous or next recorded call\nEnter    Step In or Step Out\nEsc    Step Out, then exit replay\nSpace    Play or pause");
            ImGui::Spacing();
            ImGui::TextUnformatted("Playback uses recorded values at an illustrative speed. It never changes the model or pauses training.");
            ImGui::PopTextWrapPos();
            ImGui::EndPopup();
        }
        if (tick && cursor.playing) {
            if (cursor.scope == 1) step(1);
            else if (cursor.scope == 0 && curves) {
                const auto& rows = record->epochs;
                const auto next_row = std::find_if(rows.begin(), rows.end(), [&](const auto& e) { return e.epoch > cursor.epoch; });
                if (next_row == rows.end()) cursor.playing = false;
                else SeekReplayEpoch(next_row->epoch);
            } else if (cursor.scope == 2 && events) {
                if (selected_trace_index_ + 1 >= static_cast<int>(session_.traces.size())) cursor.playing = false;
                else {
                    const auto& t = session_.traces[++selected_trace_index_];
                    selected_graph_node_ = t.node_id;
                    if (t.phase == "Forward") MatchTraceLayer();
                    else cursor.missing = true;
                }
            } else cursor.playing = false;
        }
        ImGui::TextWrapped("%s   %s", cursor.samples ? "Sample trace" :
                           training ? (capture ? "Recorded evaluation" : "Training history") : "Local Debug",
                           training ? shown_training_run_.c_str() : layer_capture_run_id_.c_str());
        if (events && selected_trace_index_ >= 0 && selected_trace_index_ < static_cast<int>(session_.traces.size())) {
            const auto& t = session_.traces[selected_trace_index_];
            ImGui::TextDisabled("Event %d / %zu   %s   %s   %.3f ms", selected_trace_index_ + 1,
                                session_.traces.size(), t.phase.c_str(), t.node_name.c_str(), t.duration_ms);
        }
        if (curves && shown_training_read_) {
            if (cursor.samples) {
                const auto& epochs=record->epochs;
                const auto row=std::find_if(epochs.begin(),epochs.end(),[&](const auto& r){return r.epoch==cursor.epoch;});
                if (ui::SecondaryButton("Previous epoch",row!=epochs.end() && row!=epochs.begin())) {
                    cursor.playing=false;
                    SeekReplayEpoch((row-1)->epoch);
                }
                Tip("Keep the selected view and fixed evaluation item when moving back.");
                SameLineIfFits(130.f);
                if (ui::SecondaryButton("Next epoch",row!=epochs.end() && row+1!=epochs.end())) {
                    cursor.playing=false;
                    SeekReplayEpoch((row+1)->epoch);
                }
                Tip("The first training batch can contain different rows in each epoch.");
            }
            if (cursor.epoch) ImGui::TextColored(DebuggerBright(), "Epoch %d / %d", cursor.epoch, record->epochs.back().epoch);
            else ImGui::TextDisabled("Loading epoch...");
            SameLineIfFits(58.f);
            ImGui::TextColored(DebuggerSuccess(), "Train");
            SameLineIfFits(96.f);
            ImGui::TextColored(DebuggerAccentText(), "Validation");
            SameLineIfFits(210.f);
            ImGui::TextDisabled("%s", cursor.samples ? "Choose a point to inspect a pass" : "Click a curve to seek");
            const bool rmse = RmseChoice(*record);
            const bool split = ImGui::GetContentRegionAvail().x > 630.f;
            if (ImGui::BeginTable("##curves", split ? 2 : 1, ImGuiTableFlags_SizingStretchSame)) {
                for (bool loss : {true, false}) {
                    ImGui::TableNextColumn();
                    const int seek = Curve(*record, cursor.epoch, loss, rmse, cursor.samples ? &cursor.trace_tab : nullptr);
                    if (seek > 0) { cursor.playing = false; SeekReplayEpoch(seek); }
                }
                ImGui::EndTable();
            }
        }
        if (curves && shown_training_read_ && !cursor.samples) {
            if (const int seek = RecordedResults(*record, cursor.epoch, original_log_, all_log_epochs_, log_anchor_)) {
                cursor.playing = false;
                SeekReplayEpoch(seek);
            }
        }
        if (curves && training && cursor.samples) {
            RenderSampleTrace(false);
            return;
        }
        if (curves) {
            ImGui::PushID("optimizer");
            RenderOptimizer();
            ImGui::PopID();
        }
        if (capture != layer_capture_) return;
        if (!count && !Recording().nodes.empty()) {
            if (ui::GhostButton(cursor.reference ? "Hide reference canvas" : "Reference canvas")) {
                cursor.reference = !cursor.reference;
                cursor.playing = false;
            }
            if (cursor.reference) RenderRecordedGraph(true);
        }
        if (count > 0) {
            ImGui::TextColored(DebuggerBright(), ICON_FA_LAYER_GROUP "  Forward pass");
            SameLineIfFits(165.f);
            if (ui::GhostButton(cursor.reference ? "Layers" : "Reference canvas")) {
                cursor.reference = !cursor.reference;
                cursor.playing = false;
            }
            Tip("Explore this recording without changing the Studio graph");
            const auto& layers = capture->Layers();
            if (cursor.reference && !Recording().nodes.empty()) {
                RenderRecordedGraph(true);
            } else if (cursor.reference && !training && !view_graph_layout_.nodes.empty()) {
                const int old = selected_graph_node_;
                RenderGraphTraceView(206.f);
                if (selected_graph_node_ != old) MatchTraceLayer();
            } else {
                if (!cursor.previews) cursor.previews = std::make_shared<ReplayPreviews>();
                auto& previews = *cursor.previews;
                if (cursor.reference) {
                    if (ui::SecondaryButton(ICON_FA_MINUS "##zoomOut", previews.scale > .75f))
                        previews.scale = std::max(.75f, previews.scale - .25f);
                    Tip("Zoom out of recorded calls");
                    ImGui::SameLine();
                    ImGui::Text("%.0f%%", previews.scale * 100.f);
                    ImGui::SameLine();
                    if (ui::SecondaryButton(ICON_FA_PLUS "##zoomIn", previews.scale < 2.f))
                        previews.scale = std::min(2.f, previews.scale + .25f);
                    Tip("Zoom in on recorded calls");
                    ImGui::TextWrapped("Recorded call order only. Graph connections were not saved. Scroll to inspect more calls.");
                    ImGui::BeginChild("##callOrder", ImVec2(0, (36.f + 74.f * previews.scale) + 2.f * ImGui::GetTextLineHeight()),
                                      ImGuiChildFlags_None, ImGuiWindowFlags_HorizontalScrollbar);
                }
                const bool cards = cursor.reference || (!cursor.detail && count <= 12 && ImGui::GetContentRegionAvail().x >= 105.f * count);
                const float gap = ImGui::GetStyle().ItemSpacing.x;
                const float width = cursor.reference ? 148.f * previews.scale : (ImGui::GetContentRegionAvail().x + gap) / count - gap;
                if (cards && (previews.tiles.size() != layers.size() || previews.tiles_id != layer_capture_id_ || previews.tiles_item != selected_layer_sample_)) {
                    previews.tiles_id = layer_capture_id_;
                    previews.tiles_item = selected_layer_sample_;
                    previews.tiles.clear();
                    previews.tiles.resize(layers.size());
                }
                if (cursor.reference && ImGui::IsWindowHovered() && ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
                    ImGui::SetScrollX(ImGui::GetScrollX() - ImGui::GetIO().MouseDelta.x);
                }
                for (int i = 0; i < count; ++i) {
                    const auto& layer = layers[i];
                    ImGui::PushID(i);
                    const auto label = layer.node_name + " #" + std::to_string(layer.node_id);
                    const bool selected = !cursor.missing && selected_layer_ == static_cast<size_t>(i);
                    bool choose = false;
                    if (cards) {
                        if (i) ImGui::SameLine();
                        auto& tile = previews.tiles[i];
                        const auto a = ImGui::GetCursorScreenPos();
                        const float scale = cursor.reference ? previews.scale : 1.f;
                        const float h = 72.f * scale + 2.f * ImGui::GetTextLineHeight();
                        const ImVec2 b(a.x + width, a.y + h);
                        choose = ImGui::InvisibleButton("##call", ImVec2(width, h));
                        if (!ImGui::IsItemVisible()) { ImGui::PopID(); continue; }
                        if (!tile.loaded) {
                            tile = Thumbnail(layer, previews.tiles_item);
                            tile.loaded = true;
                        }
                        auto* draw = ImGui::GetWindowDrawList();
                        draw->AddRectFilled(a, b, DebuggerU32(selected ? DebuggerAccentText() : DebuggerPanelBg(),
                                                             selected ? .24f : 1.f), 6.f);
                        draw->PushClipRect(a, b, true);
                        draw->AddText(ImVec2(a.x + 6.f, a.y + 4.f), DebuggerU32(selected ? DebuggerAccentText() : DebuggerText()), label.c_str());
                        const auto* output = layer.Find(Role::Output);
                        const std::string shape = output ? layer_view::ShapeText(output->tensor.Shape()) : "No output";
                        draw->AddText(ImVec2(a.x + 6.f, b.y - ImGui::GetTextLineHeight() - 4.f), DebuggerU32(DebuggerMuted()), shape.c_str());
                        const float cell = 7.f * scale;
                        for (int k = 0; k < static_cast<int>(tile.cells.size()); ++k) {
                            const float v = tile.cells[k];
                            const float x = a.x + (width - tile.columns * cell) * .5f + (k % tile.columns) * cell;
                            const float y = a.y + ImGui::GetTextLineHeight() + 8.f + (k / tile.columns) * cell;
                            const float alpha = std::isfinite(v) ? .14f + .86f * std::abs(v) / tile.peak : .4f;
                            draw->AddRectFilled(ImVec2(x, y), ImVec2(x + cell - 1, y + cell - 1),
                                                DebuggerU32(v < 0 ? DebuggerWarning() : DebuggerSuccess(), alpha), 1.f);
                        }
                        draw->PopClipRect();
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s  |  %s\n%s", label.c_str(), shape.c_str(),
                            tile.cells.empty() ? "Open this layer for details" : output && output->tensor.Shape().size() == 4 ?
                            "Channel 0, sampled up to 8 x 8" : "First 64 values or fewer");
                    } else {
                        if (i) SameLineIfFits(ui::ButtonWidth(label.c_str(), ui::ButtonSize::Small));
                        choose = ui::GhostButton(label.c_str(), true, nullptr, selected);
                        Tip("Focus this call in the recorded forward pass");
                    }
                    if (choose) { cursor.playing = false; PickLayer(static_cast<size_t>(i)); }
                    ImGui::PopID();
                }
                if (cursor.reference) ImGui::EndChild();
            }
        }
        if (!capture || cursor.missing || !count) {
            ImGui::TextWrapped(layer_capture_loading_ ? "Reading saved layer values..." :
                               "No layer values were recorded for this selection. Open Saved runs or choose another capture.");
            if (ui::SecondaryButton("Saved runs")) { SelectSection(StudioDebuggerSection::Overview); section_view_[0] = 1; }
            return;
        }
    }
    if (!capture || selected_layer_ >= capture->Layers().size()) return;
    if (!inspector && !cursor.detail && inspector_beside_workspace_) {
        ImGui::TextDisabled("Choose a layer to inspect it. Step In opens tensors and values.");
        return;
    }
    const auto& layer = capture->Layers()[selected_layer_];
    if (inspector) ImGui::BeginChild("##nodeReplay");
    ImGui::TextColored(DebuggerBright(), "%s  %s #%d", inspector ? "Node Debug" : "Recorded layer",
                       layer.node_name.c_str(), layer.node_id);
    ImGui::TextWrapped("%s    Call %zu    Item %zu    Step %zu of %d",
                       layer.HasModule() ? "Module" : "Graph operation", layer.invocation + 1,
                       selected_layer_sample_ + 1, selected_layer_ + 1, count);
    for (const auto& port : layer.ports)
        if (!port.unavailable.empty()) ImGui::TextWrapped("%s    %s", port.tensor_name.c_str(), port.unavailable.c_str());
    const auto* in = layer.Find(Role::Input);
    const auto* out = layer.Find(Role::Output);
    if (in) ImGui::TextWrapped("Input     %s", layer_view::ShapeText(in->tensor.Shape()).c_str());
    if (out) ImGui::TextWrapped("Output   %s", layer_view::ShapeText(out->tensor.Shape()).c_str());
    if (layer.tensors.empty()) {
        ImGui::TextDisabled("No saved tensors.");
        if (inspector) ImGui::EndChild();
        return;
    }
    const auto key = TensorKey;
    if (cursor.cache_id != layer_capture_id_ || cursor.layer != selected_layer_ ||
        cursor.tensor >= static_cast<int>(layer.tensors.size())) {
        cursor.tensor = out ? int(out - layer.tensors.data()) : 0;
        int found = -1;
        for (int i = 0; i < int(layer.tensors.size()); ++i) {
            if (key(layer.tensors[i]) != cursor.preference) continue;
            if (found >= 0) { found = -1; break; }
            found = i;
        }
        if (found >= 0) cursor.tensor = found;
    }
    const auto tensor_name = [&layer](const CapturedTensor& t) {
        std::string name = CapturedTensorRoleName(t.role);
        if (t.role == Role::Input || t.role == Role::Output) {
            name = TensorKey(t);
            for (const auto& port : layer.ports)
                if (port.tensor_name == t.name && port.pin_id >= 0) name += "   pin " + std::to_string(port.pin_id);
        } else if (name != t.name) name += " " + t.name;
        const char* type = "Unknown type";
        switch (t.tensor.GetDataType()) {
            case DataType::Float32: type = "float32"; break;
            case DataType::Float64: type = "float64"; break;
            case DataType::Int32: type = "int32"; break;
            case DataType::Int64: type = "int64"; break;
            case DataType::UInt8: type = "uint8"; break;
        }
        return std::pair{name, layer_view::ShapeText(t.tensor.Shape()) + "   " + type};
    };
    const bool detail = !inspector && cursor.detail;
    if (detail) {
        ImGui::TextWrapped("%s", ReplayOperationHint(layer.node_name));
        if (ui::GhostButton("Tensors", true, nullptr, !cursor.values_tab)) cursor.values_tab = false;
        Tip("Show the signed map and statistics for this item");
        ImGui::SameLine();
        if (ui::GhostButton("Values", true, nullptr, cursor.values_tab)) cursor.values_tab = true;
        Tip("Inspect individual values in pages of 64");
    }
    const bool summary = inspector && cursor.detail && inspector_beside_workspace_ &&
                         active_section_ == StudioDebuggerSection::Replay;
    if (!summary) {
        const auto [name, metadata] = tensor_name(layer.tensors[cursor.tensor]);
        const auto full = name + "   " + metadata;
        // Leave room for the arrow and padding at the current font scale.
        const float room = ImGui::GetContentRegionAvail().x - ImGui::GetFrameHeight() -
                           2.f * ImGui::GetStyle().FramePadding.x - 1.f;
        const bool stacked = ImGui::CalcTextSize(full.c_str()).x > room;
        const bool long_name = stacked && ImGui::CalcTextSize(name.c_str()).x > room;
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##tensor", long_name ? "Tensor" : stacked ? name.c_str() : full.c_str())) {
            for (size_t i = 0; i < layer.tensors.size(); ++i) {
                ImGui::PushID(static_cast<int>(i));
                const auto [label, info] = tensor_name(layer.tensors[i]);
                if (ImGui::Selectable((label + "   " + info).c_str(), static_cast<int>(i) == cursor.tensor)) {
                    cursor.tensor = static_cast<int>(i);
                    cursor.preference = key(layer.tensors[i]);
                }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        if (stacked) ImGui::TextWrapped("%s", long_name ? full.c_str() : metadata.c_str());
    }
    const auto& tensor = layer.tensors[cursor.tensor];
    const auto selected = key(tensor);
    if (selected != cursor.preference)
        ImGui::TextWrapped("%s unavailable here. Showing %s.", cursor.preference.c_str(), selected.c_str());
    if (detail && layer_capture_labels_.size() > 1) RenderSnapshotComparison();
    auto axes = tensor.tensor.Shape();
    const bool activation = tensor.role == Role::Input || tensor.role == Role::Output;
    size_t count_values = tensor.tensor.NumElements();
    const bool hwcn = activation && axes.size() == 4;
    if (activation && axes.size() >= 2) {
        const auto batch = hwcn ? axes.back() : axes.front();
        count_values = batch ? count_values / batch : 0;
        axes.erase(hwcn ? axes.end()-1 : axes.begin());
    }
    if (!count_values || count_values > INT_MAX) {
        ImGui::TextWrapped("Empty or unsupported tensor size.");
        if (inspector) ImGui::EndChild();
        return;
    }
    auto& saved = cursor.offsets[{selected, axes}];
    if (cursor.selected_key != selected || cursor.layer != selected_layer_ ||
        cursor.cache_id != layer_capture_id_ || cursor.cached_tensor != cursor.tensor)
        cursor.offset = saved;
    cursor.selected_key = selected;
    cursor.offset = std::clamp(cursor.offset, 0, int(count_values)-1);
    if (!summary) {
        studio_page::Navigate(cursor.offset, int(count_values));
        if (hwcn && axes.back() > 1) {
            const int stride = int(axes.back());
            int ch = cursor.offset % stride;
            ImGui::TextDisabled("Channel");
            ImGui::SameLine();
            ui::NumberField("##channel", &ch, 0, stride - 1, 0, 76.f, "Zero-based feature map index");
            cursor.offset = cursor.offset / stride * stride + ch;
        }
    }
    // Preserve the small paired spatial maps. Other views read one bounded page.
    const bool map = hwcn && axes[0] <= 16 && axes[1] <= 16 && count_values <= 4096;
    const int base = map ? 0 : cursor.offset / 64 * 64;
    if (cursor.cache_id != layer_capture_id_ || cursor.layer != selected_layer_ ||
        cursor.cached_tensor != cursor.tensor || cursor.item != selected_layer_sample_ ||
        cursor.page_start != base || cursor.compared != compare_capture_) {
        cursor.cache_id = layer_capture_id_;
        cursor.layer = selected_layer_;
        cursor.cached_tensor = cursor.tensor;
        cursor.item = selected_layer_sample_;
        cursor.compared = compare_capture_;
        cursor.page_start = base;
        cursor.error.clear();
        cursor.values.clear();
        cursor.input.clear();
        cursor.comparison.clear();
        try {
            const auto read = [&](const CapturedTensor& t) {
                return map ? layer_view::ReadValues(layer_view::SampleOf(t.tensor, cursor.item))
                           : layer_view::ReadPage(t.tensor, base, activation, cursor.item);
            };
            cursor.values = read(tensor);
            cursor.stats = SummarizeReplayValues(cursor.values);
            if (in && tensor.role == Role::Output && in->tensor.Shape() == tensor.tensor.Shape())
                cursor.input = read(*in);
            if (cursor.compared) for (const auto& l : cursor.compared->Layers()) {
                if (!l.SameCall(layer)) continue;
                const auto* t = l.Find(tensor.role, tensor.name);
                if (t && t->tensor.Shape() == tensor.tensor.Shape() &&
                    t->tensor.GetDataType() == tensor.tensor.GetDataType()) cursor.comparison = read(*t);
            }
        } catch (const std::exception& e) { cursor.error = e.what(); }
    }
    const int n = int(cursor.values.size());
    int local = cursor.offset - base;
    if (!cursor.error.empty()) {
        ImGui::TextWrapped("Could not read the selected tensor.");
        if (ImGui::TreeNode("Details")) { ImGui::TextWrapped("%s", cursor.error.c_str()); ImGui::TreePop(); }
    }
    if (n > local) {
        if (summary) {
            const auto [name, metadata] = tensor_name(tensor);
            ImGui::TextWrapped("%s   %s", name.c_str(), metadata.c_str());
        }
        ImGui::TextWrapped("Offset %d  %s   %.9g", cursor.offset, studio_page::Coordinates(axes,cursor.offset).c_str(),
                           cursor.values[local]);
        if (!compare_label_.empty() && compare_label_ != layer_capture_label_) {
            if (cursor.comparison.size() == cursor.values.size()) {
                ImGui::TextWrapped("%s  %.9g", compare_label_.c_str(), cursor.comparison[local]);
                SameLineIfFits(ImGui::CalcTextSize("Difference  -0.123456789e-10").x);
                ImGui::Text("Difference  %+.9g", double(cursor.values[local])-cursor.comparison[local]);
                Tip("Selected value minus the value at the comparison epoch");
            }
            else ImGui::TextDisabled("No matching comparison loaded");
        }
        if (cursor.input.size() == cursor.values.size())
            ImGui::TextWrapped("Input %.9g  " ICON_FA_ARROW_RIGHT "  Output %.9g", cursor.input[local], cursor.values[local]);
    }
    if (!summary && n > 0) {
        if (detail) {
            ImGui::TextDisabled("%s  |  Row-major", map ? "Item statistics" : "Page statistics");
            const auto& s = cursor.stats;
            if (s.finite) ImGui::TextWrapped("Min %.5g    Max %.5g    Mean %.5g    Zeros %zu / %d",
                                            s.minimum, s.maximum, s.mean, s.zeros, n);
            if (s.finite < cursor.values.size())
                ImGui::TextColored(DebuggerWarning(), "%zu non-finite values", cursor.values.size() - s.finite);
        }
        if (detail && cursor.values_tab) {
            const int begin = local / 64 * 64;
            const int columns = std::clamp(static_cast<int>(ImGui::GetContentRegionAvail().x / 91.f), 1, 8);
            if (ImGui::BeginTable("##values", columns, ImGuiTableFlags_SizingStretchSame)) {
                for (int i = begin; i < std::min(n, begin + 64); ++i) {
                    ImGui::TableNextColumn();
                    ImGui::PushID(i);
                    char text[32];
                    std::snprintf(text, sizeof(text), "%.5g", cursor.values[i]);
                    if (ImGui::Selectable(text, local == i)) local = i;
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Offset %d   %.9g", base+i, cursor.values[i]);
                    ImGui::PopID();
                }
                ImGui::EndTable();
            }
        } else {
            const auto& shape = tensor.tensor.Shape();
            const bool spatial = (tensor.role == Role::Input || tensor.role == Role::Output) &&
                                 shape.size() == 4 && shape[0] <= 16 && shape[1] <= 16 &&
                                 shape[0] * shape[1] * shape[2] == cursor.values.size();
            const int stride = spatial ? static_cast<int>(shape[2]) : 1;
            const int cols = spatial ? static_cast<int>(shape[1]) : 8;
            const int rows = spatial ? static_cast<int>(shape[0]) : std::min(8, (n - local / 64 * 64 + 7) / 8);

            const int begin = spatial ? local % stride : local / 64 * 64;
            const bool paired = cursor.input.size() == cursor.values.size();
            const float width = ImGui::GetContentRegionAvail().x;
            const float size = std::clamp((paired ? width * .5f - 6.f : width) / cols, 2.f, detail ? 44.f : 21.f);
            const int end = std::min(n, begin + rows * cols * stride);
            float peak = .000001f;
            for (int i = begin; i < end; i += stride) {
                if (std::isfinite(cursor.values[i])) peak = std::max(peak, std::abs(cursor.values[i]));
                if (paired && std::isfinite(cursor.input[i])) peak = std::max(peak, std::abs(cursor.input[i]));
            }
            if (paired) ImGui::TextDisabled("Input   " ICON_FA_ARROW_RIGHT "   Output    Shared scale");
            if (detail) {
                ImGui::TextColored(DebuggerWarning(), "Negative");
                ImGui::SameLine();
                ImGui::TextColored(DebuggerSuccess(), "Positive");
                SameLineIfFits(180.f);
                ImGui::TextDisabled("Visible range  +/- %.5g", peak);
            }
            const auto grid = [&](const char* id, const std::vector<float>& values) {
                const ImVec2 at = ImGui::GetCursorScreenPos();
                ImGui::InvisibleButton(id, ImVec2(cols * size, rows * size));
                auto* draw = ImGui::GetWindowDrawList();
                for (int i = begin; i < end; i += stride) {
                    const int cell = (i - begin) / stride;
                    const float v = values[i];
                    const ImVec2 a(at.x + size * (cell % cols), at.y + size * (cell / cols));
                    const ImVec2 b(a.x + size - 1, a.y + size - 1);
                    auto color = v < 0 ? DebuggerWarning() : DebuggerSuccess();
                    color.w = std::isfinite(v) ? .14f + .86f * std::abs(v) / peak : .4f;
                    draw->AddRectFilled(a, b, DebuggerU32(color), 2.f);
                    if (local == i) draw->AddRect(a, b, DebuggerU32(DebuggerBright()), 2.f);
                    if (ImGui::IsItemHovered() && ImGui::IsMouseHoveringRect(a, b)) {
                        ImGui::SetTooltip("Offset %d   %.9g", base+i, v);
                        if (ImGui::IsMouseClicked(0)) local = i;
                    }
                }
            };
            if (paired) {
                grid("##inputHeat", cursor.input);
                ImGui::SameLine(0, 8.f);
            }
            grid("##heat", cursor.values);
            if (!spatial) ImGui::TextDisabled("Flat values %d-%d of %d", base+begin, base+end - 1, int(count_values));
        }
    }
    saved = cursor.offset = base + local;
    if (inspector || !inspector_beside_workspace_) {
        if (ui::SecondaryButton("Open layer views")) {
            if (tensor.role == Role::Output && n > 0) {
                if (const auto spatial = layer_view::AsSpatial(tensor.tensor.Shape()); spatial && spatial->channels) {
                    // Offset is row-major HWC. Layers sorts channels by strength.
                    NoteClickedChannel(selected_layer_, static_cast<size_t>(cursor.offset) % spatial->channels);
                    selected_layer_tab_ = 0;
                }
            }
            SelectSection(StudioDebuggerSection::Model);
            section_view_[static_cast<int>(active_section_)] = 0;
        }
        Tip("Open Model and inspect this layer in the workspace");
        if (inspector) ImGui::EndChild();
    }
}

}  // namespace cyxwiz
