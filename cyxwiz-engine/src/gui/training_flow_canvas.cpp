#include "training_flow_canvas.h"
#include "language_graph_panel.h"
#include "studio_geometry.h"

#include "node_editor.h"
#include "subgraph_presentation.h"
#include "ui_tokens.h"
#include "../core/dataset_catalog.h"
#include "../core/engine_config.h"
#include "../core/extension_node_registry.h"
#include "../core/live_graph_compile.h"
#include "../core/rl/rl_training_run.h"
#include "../core/rl_graph_compile.h"
#include "../core/training_executor.h"
#include "../plugin/engine_plugin_context.h"

#include <imnodes.h>

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace gui {

namespace tf = cyxwiz::training_flow;
namespace ui = cyxwiz::ui;

namespace {

// The mockup's sizes, in canvas units at 100 % zoom.
constexpr float kGlowWidth = 9.0f;      // the soft stroke under a moving wire
constexpr float kLightWidth = 2.4f;
constexpr float kDotRadius = 3.2f;      // a wire's glowing ends
constexpr float kNodeCorner = 6.0f;
constexpr float kUnderWire = 46.0f;     // half a node box and a little more
constexpr float kReadoutGap = 18.0f;    // from the node box to the readout

ImVec2 Bezier(const ImVec2* c, float s) {
    const float u = 1.0f - s;
    const float a = u * u * u, b = 3.0f * u * u * s, d = 3.0f * u * s * s, e = s * s * s;
    return ImVec2(a * c[0].x + b * c[1].x + d * c[2].x + e * c[3].x, a * c[0].y + b * c[1].y + d * c[2].y + e * c[3].y);
}

float Distance(const ImVec2& a, const ImVec2& b) { return std::hypot(b.x - a.x, b.y - a.y); }

}  // namespace

// ----- The run

void TrainingFlowCanvas::TakeModelRun(bool active, bool paused, const cyxwiz::TrainingRunLive& live) {
    model_ = {};
    if (!active) return;
    model_.active = true;
    model_.paused = paused;
    model_.waiting = !live.waiting_for_gpu.empty();
    model_.pass = live.pass == cyxwiz::TrainingRunPass::Validation ? tf::Pass::Validation
                  : live.pass == cyxwiz::TrainingRunPass::Test     ? tf::Pass::Test
                                                                   : tf::Pass::Train;
    model_.started = live.samples_trained > 0;
    // The Dashboard's first point sets the loss; until then nothing is reported.
    model_.reported = live.report_loss != 0.0f;
    model_.loss = live.report_loss;
    model_.accuracy = live.report_accuracy;
    model_.mean_absolute_error = live.train_mae;
}

tf::RunSnapshot TrainingFlowCanvas::ModelSnapshot(bool preparing) const {
    tf::RunSnapshot run;
    run.kind = tf::RunKind::Model;
    run.state = model_.paused                                       ? tf::RunState::Paused
                : model_.waiting                                    ? tf::RunState::WaitingForGpu
                : preparing || !model_.active || !model_.started    ? tf::RunState::Preparing
                                                                    : tf::RunState::Running;
    run.pass = model_.pass;
    if (model_.reported) {
        run.loss = model_.loss;
        run.accuracy = model_.accuracy;
        run.mean_absolute_error = model_.mean_absolute_error;
    }
    return run;
}

void TrainingFlowCanvas::StartRLRun() {
    rl_ = {};
    follower_.Reset();
}

void TrainingFlowCanvas::TakeRLReport(bool learned, float mean_return) {
    rl_.learned = rl_.learned || learned;
    if (std::isfinite(mean_return)) rl_.mean_return = mean_return;
}

tf::RunSnapshot TrainingFlowCanvas::RLSnapshot(bool paused, bool device_known, std::optional<bool> learning) const {
    tf::RunSnapshot run;
    run.kind = tf::RunKind::RL;
    run.state = paused          ? tf::RunState::Paused
                : device_known  ? tf::RunState::Running
                : rl_.waiting   ? tf::RunState::WaitingForGpu
                                : tf::RunState::Preparing;
    run.learned = rl_.learned;
    run.mean_return = rl_.mean_return;
    run.learning = learning;
    return run;
}

// ----- The graph

void TrainingFlowCanvas::SetGraph(const GraphKey& key, tf::FlowGraph graph) {
    has_graph_ = true;
    key_ = key;
    graph_ = std::move(graph);
    link_index_.clear();
    for (size_t i = 0; i < graph_.links.size(); ++i) link_index_[graph_.links[i].link_id] = i;
}

const tf::LinkFlow* TrainingFlowCanvas::Find(int link_id) const {
    const auto it = link_index_.find(link_id);
    return it == link_index_.end() ? nullptr : &graph_.links[it->second];
}

bool TrainingFlowCanvas::Glows(int node_id) const {
    return std::binary_search(graph_.backward_nodes.begin(), graph_.backward_nodes.end(), node_id);
}

// ----- Once a frame

bool TrainingFlowCanvas::Update(const tf::RunSnapshot& run, const Settings& settings, float delta_seconds) {
    boxes_.clear();
    tags_.clear();
    reserved_node_ = -1;
    canvas_draw_list_ = nullptr;
    settings_ = settings;
    if (run.kind == tf::RunKind::None || !has_graph_) {
        frame_ = {};
        clock_ = 0.0;  // the next run starts with its data going forward
        follower_.Reset();
        return false;
    }
    frame_ = tf::Present(graph_, run);
    const bool moving = frame_.active && frame_.moving && settings_.animate;
    // In real time, also at a few frames a second (a run that takes the whole
    // CPU); a longer stall moves the lights on by a quarter second only.
    if (moving) clock_ += std::min(static_cast<double>(delta_seconds), 0.25);
    // The run's own parts where it says and they last long enough to see
    if (!run.learning) follower_.Reset();
    else if (frame_.active && frame_.moving) follower_.Observe(*run.learning, clock_);
    moment_ = tf::MomentAt(graph_.kind, clock_, frame_.gradients, &follower_);
    return moving;
}

std::optional<TrainingFlowCanvas::LinkColours> TrainingFlowCanvas::ColoursFor(int link_id) const {
    if (!frame_.active) return std::nullopt;
    const tf::LinkFlow* link = Find(link_id);
    if (!link) return std::nullopt;
    const tf::Motion motion = tf::EffectiveMotion(*link, frame_);
    if (motion == tf::Motion::Still) return std::nullopt;  // off the path: the canvas's own colours
    const ui::Tokens& t = ui::CurrentTokens();
    ImVec4 base;
    if (!settings_.animate) {
        base = t.running;  // still, in the running colour
    } else {
        const bool back = !moment_.forward && motion == tf::Motion::ForwardAndBack;
        const bool idle = !moment_.forward && !back;
        base = ui::Mix(back || link->labels ? t.warning : t.success, t.bg_window, 0.45f);
        if (idle) base = ui::WithAlpha(base, 0.6f);
    }
    LinkColours colours;
    colours.base = ui::ToU32(base);
    colours.hovered = ui::ToU32(ui::Mix(base, t.text_bright, 0.3f));
    colours.selected = ui::ToU32(t.text_bright);
    return colours;
}

void TrainingFlowCanvas::NoteNodeBox(int node_id, const ImVec2& min, const ImVec2& max) {
    if (ImGui::IsRectVisible(min, max)) boxes_.push_back({node_id, min, max});
}

void TrainingFlowCanvas::ReserveBelow(int node_id, float screen_y) {
    reserved_node_ = node_id;
    reserved_y_ = screen_y;
}

void TrainingFlowCanvas::BeforeEndNodeEditor(float zoom, cyxwiz::studio_canvas::Detail level,
                                               const ImVec2& canvas_min, const ImVec2& canvas_max) {
    if (!frame_.active && (!settings_.show_values || level == cyxwiz::studio_canvas::Detail::Overview)) return;
    level_ = level;
    zoom_ = zoom;
    canvas_min_ = canvas_min;
    canvas_max_ = canvas_max;
    canvas_draw_list_ = ImGui::GetWindowDrawList();

    // The nodes the gradients pass back through glow amber, under the nodes
    // and the wires (ImNodes keeps channel 0 for the canvas and the links).
    if (frame_.active && settings_.animate && frame_.gradients && !moment_.forward && canvas_draw_list_->_Splitter._Count > 1) {
        const ui::Tokens& t = ui::CurrentTokens();
        const int channel = canvas_draw_list_->_Splitter._Current;
        canvas_draw_list_->ChannelsSetCurrent(0);
        const float pulse = 0.5f + 0.5f * static_cast<float>(std::sin(clock_ * 5.0));
        const float blur = (12.0f + 10.0f * pulse) * zoom_;
        constexpr float kLayerAlpha[] = {0.05f, 0.07f, 0.09f, 0.11f};  // outermost first
        for (const auto& box : boxes_) {
            if (!Glows(box.node_id)) continue;
            for (int layer = 0; layer < 4; ++layer) {
                const float grow = blur * static_cast<float>(4 - layer) / 4.0f;
                canvas_draw_list_->AddRectFilled(ImVec2(box.min.x - grow, box.min.y - grow),
                                                 ImVec2(box.max.x + grow, box.max.y + grow),
                                                 ui::ToU32(ui::WithAlpha(t.warning, kLayerAlpha[layer])),
                                                 kNodeCorner * zoom_ + grow);
            }
        }
        canvas_draw_list_->ChannelsSetCurrent(channel);
    }
    if (settings_.animate || settings_.show_values) ImNodes::EditorContextSetLinkDrawCallback(&DrawAlongLink, this);
}

void TrainingFlowCanvas::DrawAlongLink(int link_id, const ImVec2* curve, ImDrawList* draw_list, void* self) {
    auto* canvas = static_cast<TrainingFlowCanvas*>(self);
    const auto it = canvas->link_index_.find(link_id);
    if (it != canvas->link_index_.end()) canvas->DrawLink(it->second, curve, draw_list);
}

void TrainingFlowCanvas::Flatten(const ImVec2* curve) {
    const float rough = Distance(curve[0], curve[1]) + Distance(curve[1], curve[2]) + Distance(curve[2], curve[3]);
    const int segments = std::clamp(static_cast<int>(rough / (8.0f * std::max(zoom_, 0.25f))), 12, 48);
    points_.resize(static_cast<size_t>(segments) + 1);
    lengths_.resize(points_.size());
    float length = 0.0f;
    for (int i = 0; i <= segments; ++i) {
        points_[i] = Bezier(curve, static_cast<float>(i) / static_cast<float>(segments));
        if (i > 0) length += Distance(points_[i - 1], points_[i]);
        lengths_[i] = length;
    }
}

ImVec2 TrainingFlowCanvas::PointAt(float distance) const {
    const auto upper = std::lower_bound(lengths_.begin(), lengths_.end(), distance);
    if (upper == lengths_.begin()) return points_.front();
    if (upper == lengths_.end()) return points_.back();
    const size_t i = static_cast<size_t>(upper - lengths_.begin());
    const float span = lengths_[i] - lengths_[i - 1];
    const float f = span > 0.0f ? (distance - lengths_[i - 1]) / span : 0.0f;
    return ImVec2(points_[i - 1].x + (points_[i].x - points_[i - 1].x) * f,
                  points_[i - 1].y + (points_[i].y - points_[i - 1].y) * f);
}

void TrainingFlowCanvas::DrawLink(size_t index, const ImVec2* curve, ImDrawList* draw_list) {
    const tf::LinkFlow& link = graph_.links[index];
    const auto motion = frame_.active ? tf::EffectiveMotion(link, frame_) : link.motion;
    if (motion == tf::Motion::Still) return;
    const bool selected = link.from_node == settings_.selected_node || link.to_node == settings_.selected_node;
    using cyxwiz::studio_canvas::Detail;
    const bool detail = level_ == Detail::Full || (level_ == Detail::Preview && (selected || frame_.active));
    const bool tagged = settings_.show_values && (detail || (zoom_ >= .45f && link.labels)) &&
                        !tf::TagText(link, frame_).empty();
    if (!frame_.active && !tagged) return;
    // Off the screen: nothing to draw (the curve lies inside its four points).
    const float margin = kGlowWidth * zoom_;
    float min_x = FLT_MAX, min_y = FLT_MAX, max_x = -FLT_MAX, max_y = -FLT_MAX;
    for (int i = 0; i < 4; ++i) {
        min_x = std::min(min_x, curve[i].x), max_x = std::max(max_x, curve[i].x);
        min_y = std::min(min_y, curve[i].y), max_y = std::max(max_y, curve[i].y);
    }
    // (A tag may sit under the wire.)
    if (max_x + margin < canvas_min_.x || min_x - margin > canvas_max_.x ||
        max_y + margin + kUnderWire * zoom_ * 2.0f < canvas_min_.y || min_y - margin > canvas_max_.y)
        return;

    const ui::Tokens& t = ui::CurrentTokens();
    const bool back = frame_.active && !moment_.forward && motion == tf::Motion::ForwardAndBack;
    const bool idle = !moment_.forward && !back;  // gradients come back on other wires
    const bool lights = frame_.active && settings_.animate && !idle;
    if (lights || tagged) Flatten(curve);
    const float total = lengths_.empty() ? 0.0f : lengths_.back();

    if (frame_.active && settings_.animate) {
        const ImVec4 colour = back || link.labels ? t.warning : t.success;
        draw_list->AddBezierCubic(curve[0], curve[1], curve[2], curve[3],
                                  ui::ToU32(ui::WithAlpha(colour, idle ? 0.05f : 0.13f)), kGlowWidth * zoom_);
        if (lights && total > 0.0f) {
            const float gap = tf::kLightGap * zoom_;
            const float length = tf::kLightLength * zoom_;
            const ImU32 light = ui::ToU32(ui::WithAlpha(ui::Mix(colour, t.text_bright, 0.75f), 0.95f));
            for (float start = moment_.offset * zoom_ - gap; start < total; start += gap) {
                const float from = std::max(0.0f, start);
                const float to = std::min(total, start + length);
                if (to <= from) continue;
                dash_.clear();
                dash_.push_back(PointAt(from));
                for (size_t i = static_cast<size_t>(
                         std::upper_bound(lengths_.begin(), lengths_.end(), from) - lengths_.begin());
                     i < lengths_.size() && lengths_[i] < to; ++i)
                    dash_.push_back(points_[i]);
                dash_.push_back(PointAt(to));
                draw_list->AddPolyline(dash_.data(), static_cast<int>(dash_.size()), light, ImDrawFlags_None,
                                       kLightWidth * zoom_);
            }
        }
        // The glowing ends
        const ImVec4 dot = idle ? ui::Mix(colour, t.bg_window, 0.3f) : colour;
        const float r = kDotRadius * zoom_;
        for (const ImVec2& end : {curve[0], curve[3]}) {
            draw_list->AddCircleFilled(end, r * 3.2f, ui::ToU32(ui::WithAlpha(dot, 0.08f)));
            draw_list->AddCircleFilled(end, r * 2.2f, ui::ToU32(ui::WithAlpha(dot, 0.14f)));
            draw_list->AddCircleFilled(end, r * 1.5f, ui::ToU32(ui::WithAlpha(dot, 0.25f)));
            draw_list->AddCircleFilled(end, r, ui::ToU32(dot));
        }
    }
    if (!tagged) return;
    ImVec2 anchor = PointAt(total * .5f);
    if (link.labels && (anchor.y < canvas_min_.y || anchor.y > canvas_max_.y)) {
        // At high zoom the middle of the curve can fall below the footer.
        // Follow the nearest visible part instead of pinning a detached tag.
        float best = FLT_MAX;
        for (size_t i = 0; i < points_.size(); ++i) {
            const auto p = points_[i];
            if (p.x < canvas_min_.x || p.x > canvas_max_.x || p.y < canvas_min_.y || p.y > canvas_max_.y) continue;
            const float distance = std::abs(lengths_[i] - total * .5f);
            if (distance < best) {
                anchor = p;
                best = distance;
            }
        }
        if (best == FLT_MAX) return;
    }
    tags_.push_back({index, anchor, back});
}

void TrainingFlowCanvas::AfterEndNodeEditor(const ImVec2& map_min, const ImVec2& map_max) {
    ImNodes::EditorContextSetLinkDrawCallback(nullptr, nullptr);
    metric_bounds_.clear();
    // A menu beside its anchor should also avoid adjacent cards, even with values hidden.
    for (const auto& box : boxes_)
        metric_bounds_.push_back({box.min.x, box.min.y, box.max.x, box.max.y});
    if (!settings_.show_values || !canvas_draw_list_) return;
    const ui::Tokens& t = ui::CurrentTokens();
    ImFont* font = ImGui::GetFont();
    const float base = ImGui::GetFontSize();  // the Studio's text at 100 %
    ImDrawList* draw = canvas_draw_list_;      // the canvas's own list: above the nodes, under popups
    draw->PushClipRect(canvas_min_, canvas_max_, false);

    const ImU32 pill = ui::ToU32(ui::WithAlpha(t.bg_panel, 0.94f));
    const studio::Rect canvas{canvas_min_.x, canvas_min_.y, canvas_max_.x, canvas_max_.y};
    const studio::Rect map{map_min.x, map_min.y, map_max.x, map_max.y};
    const auto search = studio::SearchBox(canvas, map, std::max(28.f, ImGui::GetTextLineHeight() + 12.f));
    const float tag_size = std::clamp(base * .82f * zoom_, 11.f, 15.f);
    // Preserve the actual curve. When its center is crowded, move the
    // annotation above the cards. Hover still exposes omitted information.
    auto& occupied = metric_bounds_;
    const auto place = [&](float x, float y, float w, float h) {
        const studio::Rect r{x - w*.5f, y, x + w*.5f, y+h};
        if (r.left < canvas.left || r.right > canvas.right || r.top < canvas.top || r.bottom > canvas.bottom) return false;
        auto overlaps = [&](float left, float top, float right, float bottom) {
            return r.left < right+4 && r.right > left-4 && r.top < bottom+4 && r.bottom > top-4;
        };
        if (search.right > search.left && overlaps(search.left, search.top, search.right, search.bottom)) return false;
        for (const auto& prev : occupied)
            if (overlaps(prev.left, prev.top, prev.right, prev.bottom)) return false;
        occupied.push_back(r);
        return true;
    };
    const float tag_scale = tag_size / 11.5f;  // the mockup's tag at 11.5 px
    for (const auto& tag : tags_) {
        const std::string& text = tf::TagText(graph_.links[tag.index], frame_);
        if (text.empty()) continue;
        const ImVec2 size = font->CalcTextSizeA(tag_size, FLT_MAX, 0.0f, text.c_str());
        const float w = size.x + 22.0f * tag_scale, h = 19.0f * tag_scale;
        ImVec2 at = tag.at;
        const auto& link = graph_.links[tag.index];
        // Loss travels on the wire to the optimizer. Keep the tag clear
        // of the minimap header even when the wire crosses its corner.
        float top = at.y - h * 0.5f;
        if (link.labels && !studio::FitWireLabel(at.x, top, w, h, canvas)) continue;
        studio::AvoidMinimap(at.x, top, w, h, map.top - 5.0f, canvas, map);
        if (!place(at.x, top, w, h)) {
            if (link.labels || at.x < canvas.left || at.x > canvas.right) continue;
            for (const auto& box : boxes_)
                if (box.node_id == link.from_node || box.node_id == link.to_node)
                    top = std::min(top, box.min.y - h - 9);
            studio::AvoidMinimap(at.x, top, w, h, map.top - 5.f, canvas, map);
            if (!place(at.x, top, w, h)) continue;
            draw->AddLine(ImVec2(at.x, top + h), ImVec2(at.x, tag.at.y - 4), ui::ToU32(t.border));
        }
        at.y = top + h * .5f;
        const ImVec2 min(at.x - w * 0.5f, top), max(at.x + w * 0.5f, top + h);
        draw->AddRectFilled(min, max, pill, h * 0.5f);
        const ImVec4 dot = link.labels ? t.warning : !frame_.active ? t.info :
                           !settings_.animate ? t.running : tag.backward ? t.warning : t.success;
        draw->AddCircleFilled(ImVec2(min.x + 8.0f * tag_scale, at.y), 2.6f * tag_scale, ui::ToU32(dot));
        draw->AddText(font, tag_size, ImVec2(min.x + 14.0f * tag_scale, at.y - size.y * 0.5f), ui::ToU32(t.text), text.c_str());
    }

    // The readout under the loss or the learner
    const float readout_size = std::clamp(base * .93f * zoom_, 11.f, 17.f);
    if (!frame_.readout.empty() && zoom_ >= .35f) {
        for (const auto& box : boxes_) {
            if (box.node_id != graph_.readout_node) continue;
            const float k = readout_size / 13.0f;  // the mockup's readout at 13 px
            const ImVec2 size = font->CalcTextSizeA(readout_size, FLT_MAX, 0.0f, frame_.readout.c_str());
            const float w = size.x + 20.0f * k, h = 24.0f * k;
            float top = box.max.y + kReadoutGap * zoom_;
            if (reserved_node_ == box.node_id) top = std::max(top, reserved_y_ + 4.0f * zoom_);  // under the badge
            float cx = (box.min.x + box.max.x) * 0.5f;
            studio::AvoidMinimap(cx, top, w, h, box.min.y - 26.0f * zoom_, canvas, map);
            // The map can put accuracy on the same row as loss, with tensor
            // sizes one row higher. Look for a free line on that side of the card.
            const float step = (top < box.min.y ? -1.f : 1.f) * (h + 6);
            bool placed = false;
            for (int row = 0; row < 4 && !placed; ++row) {
                float x = cx, y = top + row * step;
                studio::AvoidMinimap(x, y, w, h, box.min.y - 26.0f * zoom_, canvas, map);
                // On the last row above a card, use the space directly under
                // Search before giving up. Keep checking nodes and wire tags.
                if (step < 0 && x + w * .5f > search.left && x - w * .5f < search.right &&
                    y + h > search.top && y < search.bottom + 5.f)
                    y = search.bottom + 5.f;
                if (place(x, y, w, h)) {
                    cx = x;
                    top = y;
                    placed = true;
                }
            }
            if (!placed) continue;
            draw->AddRectFilled(ImVec2(cx - w * .5f, top), ImVec2(cx + w * .5f, top + h), pill, h * .5f);
            draw->AddText(font, readout_size, ImVec2(cx - size.x * 0.5f, top + (h - size.y) * 0.5f),
                          ui::ToU32(t.text_bright), frame_.readout.c_str());
            break;
        }
    }
    draw->PopClipRect();
}

void TrainingFlowCanvas::LinkHoverTooltip(int link_id) const {
    if (!frame_.active) return;
    const tf::LinkFlow* link = Find(link_id);
    if (!link) return;
    const std::string line = tf::HoverLine(graph_, *link, frame_);
    if (line.empty()) return;
    ImGui::BeginTooltip();
    ImGui::TextUnformatted(line.c_str());
    ImGui::EndTooltip();
}

// ----- The Studio's side: the run and the graph as the canvas shows them

void NodeEditor::UpdateTrainingFlow() {
    // A run that compares its best policy with its last one has ended its training
    const bool rl_run = IsRLTrainingActive() && !rl_run_->Comparing();
    const bool model_run = is_training_ || training_flow_->ModelRunActive();
    tf::RunSnapshot run;
    if (cyxwiz::language_graph::panel::Active()) run = cyxwiz::language_graph::panel::FlowSnapshot();
    else if (model_run) run = training_flow_->ModelSnapshot(!training_flow_->ModelRunActive());
    else if (rl_run) {
        const auto* rl_config = rl_run_->Config();
        const bool ppo = rl_config && rl_config->algorithm == cyxwiz::RLAlgorithm::PPO;
        run = training_flow_->RLSnapshot(rl_run_->Paused(), rl_device_shown_,
                                         ppo ? std::optional<bool>(rl_run_->Learning()) : std::nullopt);
    }

    TrainingFlowCanvas::Settings settings;
    settings.selected_node = selected_node_id_;
    {
        const auto studio = cyxwiz::core::EngineConfig::Instance().GetStudio();
        settings.animate = studio.animate_training;
        settings.show_values = studio.wire_values;
        const auto* config = !live_compile_ ? nullptr :
            run.kind == tf::RunKind::None ? live_compile_->CleanConfig() : live_compile_->Config();
        const cyxwiz::RLTrainingConfiguration* rl = rl_run ? rl_run_->Config() : nullptr;
        TrainingFlowCanvas::GraphKey key;
        key.revision = live_compile_ ? live_compile_->GraphRevision() : 0;
        key.serial = live_compile_ ? live_compile_->ResultSerial() : 0;
        key.generation = graph_generation_;
        key.nodes = nodes_.size();
        key.links = links_.size();
        key.subgraphs = subgraphs_.size();
        key.expanded = static_cast<size_t>(
            std::count_if(subgraphs_.begin(), subgraphs_.end(), [](const SubgraphData& s) { return s.expanded; }));
        key.config = config;
        key.rl = rl;
        if (training_flow_->NeedsGraph(key)) {
            // The wires as the canvas draws them: a collapsed subgraph's end on its node.
            std::vector<NodeLink> shown;
            shown.reserve(links_.size());
            for (const auto& link : links_)
                if (const auto display = detail::DisplaySubgraphLink(link, nodes_, subgraphs_)) shown.push_back(*display);
            tf::GraphInputs in;
            in.nodes = &nodes_;
            in.shown_links = &shown;
            in.subgraphs = &subgraphs_;
            in.config = config;
            in.rl = rl;
            // Extension nodes the compiler trains as layers
            const auto note_extension = [&in](const MLNode& node) {
                if (node.type != NodeType::PluginCustom) return;
                const auto descriptor = cyxwiz::ExtensionNodeRegistry::Instance().Find(node.extension_type_id);
                if (descriptor && descriptor->kind == cyxwiz::ExtensionNodeKind::TensorLayer &&
                    descriptor->role == cyxwiz::ExtensionLayerRole::Layer)
                    in.learning_extensions.insert(node.id);
            };
            for (const auto& node : nodes_) {
                note_extension(node);
                // Asked of the catalog, not of the node: a dialog closed
                // before its load ended leaves the node without the count.
                if (node.type != NodeType::DataInput) continue;
                const auto name = node.parameters.find("dataset_name");
                if (name == node.parameters.end() || name->second.empty()) continue;
                if (const auto entry = cyxwiz::DatasetCatalog::Instance().Resolve(name->second))
                    in.input_rows[node.id] = static_cast<int64_t>(entry->rows);
            }
            for (const auto& data : subgraphs_)
                for (const auto& node : data.internal_nodes) note_extension(node);
            training_flow_->SetGraph(key, tf::BuildFlowGraph(in));
        }
    }
    if (training_flow_->Update(run, settings, ImGui::GetIO().DeltaTime))
        cyxwiz::plugin::EnginePluginContext::KeepFullFrameRate();  // the lights move while the canvas shows
}

}  // namespace gui
