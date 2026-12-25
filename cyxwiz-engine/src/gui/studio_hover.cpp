#include "node_editor.h"

#include "../core/audio_input_presentation.h"
#include "../core/extension_node_metadata.h"
#include "../core/live_graph_compile.h"
#include "../core/node_metadata_registry.h"
#include "../core/studio_hover.h"
#include "../core/training_trace_collector.h"
#include "appearance_settings.h"
#include "icons.h"
#include "node_documentation.h"
#include "subgraph_presentation.h"
#include "training_flow_canvas.h"
#include "ui_tokens.h"
#include <imnodes.h>

#include <algorithm>
#include <cfloat>
#include <cstdio>

namespace gui {
namespace {
namespace ui = cyxwiz::ui;
namespace hover = cyxwiz::studio_hover;

struct Row {
    std::string key, text;
    ImVec4 color;
};

struct Card {
    std::string title, subtitle, status, foot;
    ImVec4 tone;
    std::vector<Row> rows;
    std::optional<hover::Partition> split;
    float progress = 0;

    void Add(std::string key, std::string text, const ImVec4& color = ui::CurrentTokens().text) {
        if (!text.empty()) rows.push_back({std::move(key), std::move(text), color});
    }
};

void Training(Card& card, const cyxwiz::TrainingNodeProgress& active) {
    const auto& t = ui::CurrentTokens();
    card.Add("Task", active.task_name, t.running);
    card.Add("Stage", active.stage);
    card.Add({}, active.message);
    card.progress = std::clamp(active.task_progress, 0.f, 1.f);
    if (active.total_items)
        card.Add("Items", std::to_string(active.processed_items) + " / " + std::to_string(active.total_items));
    if (active.estimated_memory_bytes) {
        char size[48];
        std::snprintf(size, sizeof(size), "%.1f MiB", active.estimated_memory_bytes / 1048576.0);
        card.Add("Estimated memory", size);
    }
}

// Layout is measured at the normal interface font size, independent of canvas zoom.
void DrawCard(const Card& card, const char* icon, ImFont* font, ImVec4 accent,
              studio::Rect canvas, studio::Rect node, studio::Rect map,
              const std::vector<studio::Rect>& metrics) {
    const auto& t = ui::CurrentTokens();
    const float em = ImGui::GetFontSize();
    const float pad = std::round(em * .85f), gap = std::round(em * .36f);
    const auto* viewport = ImGui::GetWindowViewport();
    const auto work = viewport->WorkPos, area = viewport->WorkSize;
    const float width = std::min(area.x - 12, std::clamp(canvas.right - canvas.left - 12, em*17, em*24));
    if (width < em*12 || area.y < em*5) return;
    const float inner = width - 2*pad;
    const auto measure = [](const std::string& s) { return ImGui::CalcTextSize(s.c_str()).x; };
    const float badge = measure(card.status) + 2*gap;
    const float inset = em*2.3f;
    struct Line { float x, y, wrap; std::string words; ImVec4 color; };
    std::vector<Line> lines;
    float y = pad;
    const auto text = [&](float x, float wrap, const std::string& s, ImVec4 col) {
        lines.push_back({pad+x,y,wrap,s,col});
        return ImGui::CalcTextSize(s.c_str(), nullptr, false, wrap).y;
    };
    const bool stack = inner-inset-badge < 8*em;
    const float titleWidth = inner-inset-(stack ? 0 : badge+gap);
    y += text(inset, titleWidth, card.title, t.text_bright) + 2;
    y += text(inset, inner-inset, card.subtitle, t.text_dim) + gap;
    const float badgeY = stack ? y : pad;
    if (stack) y += em + 2*gap;
    y += gap;
    for (const auto& row : card.rows) {
        const float key = measure(row.key), value = measure(row.text);
        if (!row.key.empty() && value+key+2*gap < inner) {
            text(0, inner, row.key, t.text_dim);
            y += text(inner-value, value+1, row.text, row.color);
        } else {
            if (!row.key.empty()) y += text(0, inner, row.key, t.text_dim) + 2;
            y += text(0, inner, row.text, row.color);
        }
        y += gap;
    }
    const float bar = y;
    if (card.split || card.progress > 0) y += em*.45f + gap;
    if (card.split) {
        const auto& rows = card.split->rows;
        const std::string labels = "Train " + std::to_string(rows[0]) + "     Validation " +
            std::to_string(rows[1]) + "     Test " + std::to_string(rows[2]);
        y += text(0, inner, labels, t.text_bright) + gap;
    }
    const float rule = y + gap*.5f;
    y += 2*gap;
    y += text(0, inner, card.foot, t.text_dim) + pad;
    // Keep long instance notes and error reports readable on small viewports.
    // Page only the body. The mouse wheel always belongs to the canvas.
    const float height = std::min(y, std::min(area.y-12, em*23));
    const bool overflow = y > height;
    const float visible = height - pad - (overflow ? 2*em : 0.f);
    const float advance = std::max(em, visible-pad-2*em);
    const int pages = overflow ? 1 + static_cast<int>(std::ceil((y-pad-visible)/advance)) : 1;
    int page = 0;
    if (overflow) {
        auto* storage = ImGui::GetStateStorage();
        const auto key = ImGui::GetID("##canvas_hover_page");
        const auto target = ImGui::GetID("##canvas_hover_target");
        const int identity = static_cast<int>(ImGui::GetID((card.title + card.subtitle).c_str()));
        if (storage->GetInt(target) == identity) page = storage->GetInt(key);
        page += ImGui::IsKeyPressed(ImGuiKey_PageDown) - ImGui::IsKeyPressed(ImGuiKey_PageUp);
        page = std::clamp(page,0,pages-1);
        storage->SetInt(key,page);
        storage->SetInt(target,identity);
    }
    const auto search = studio::SearchBox(canvas, map, std::max(28.f, em+12));
    const studio::Rect workspace{work.x+6, work.y+6, work.x+area.x-6, work.y+area.y-6};
    if (width > canvas.right-canvas.left || height > canvas.bottom-canvas.top)
        canvas = workspace;
    auto pos = studio::PanelOverlay(canvas, node, map, metrics, width, height, search);
    // On a short canvas the search box and wire labels can block every
    // nearby slot. Allow the transient card over search before covering
    // its node or sending it to the far edge of the window.
    const bool overlaps = pos.left < node.right+4 && pos.right > node.left-4 &&
                          pos.top < node.bottom+4 && pos.bottom > node.top-4;
    const float distance = std::max({node.left-pos.right, pos.left-node.right,
                                     node.top-pos.bottom, pos.top-node.bottom});
    if (overlaps || distance > 6*em)
        pos = studio::PanelOverlay(workspace, node, map, metrics, width, height);
    const auto mouse = ImGui::GetMousePos();
    if (mouse.x >= pos.left-5 && mouse.x <= pos.right+5 && mouse.y >= pos.top-5 && mouse.y <= pos.bottom+5)
        pos = studio::PanelOverlay(workspace, {mouse.x-12,mouse.y-12,mouse.x+12,mouse.y+12},
                                   map, metrics, width, height);
    ImGui::SetNextWindowPos({pos.left,pos.top});
    ImGui::SetNextWindowSize({width,height});
    ImGui::PushStyleColor(ImGuiCol_PopupBg, t.bg_panel);
    ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, 8.f);
    ImGui::PushStyleVar(ImGuiStyleVar_PopupBorderSize, 0.f);
    if (ImGui::BeginTooltip()) {
        auto* draw = ImGui::GetWindowDrawList();
        const auto origin = ImGui::GetWindowPos();
        const float offset = std::min(page*advance, std::max(0.f, y-pad-visible));
        const auto at = [&](float x, float top) { return ImVec2(origin.x+x,origin.y+top-offset); };
        if (overflow) draw->PushClipRect({origin.x,origin.y+pad*.5f},
                                         {origin.x+width,origin.y+visible},true);
        const auto fill = [&](float x, float top, float w, float h, ImVec4 col, float radius = 0) {
            draw->AddRectFilled(at(x,top),at(x+w,top+h),ui::ToU32(col),radius);
        };
        fill(pad,pad,inset-gap,inset-gap,ui::Mix(t.bg_panel,accent,.16f),5);
        if (!font) font = ImGui::GetFont();
        const float sz = em*1.08f;
        auto size = font->CalcTextSizeA(sz, FLT_MAX, 0, icon);
        draw->AddText(font,sz,at(pad+(inset-gap-size.x)*.5f,pad+(inset-gap-sz)*.5f),ui::ToU32(accent),icon);
        const float bx = stack ? pad : width-pad-badge;
        fill(bx,badgeY-2,badge,em+4,ui::Mix(t.bg_panel,card.tone,.13f),4);
        draw->AddText(at(bx+gap,badgeY),ui::ToU32(card.tone),card.status.c_str());
        for (const auto& line : lines)
            draw->AddText(ImGui::GetFont(),em,at(line.x,line.y),ui::ToU32(line.color),
                          line.words.c_str(),nullptr,line.wrap);
        if (card.split) {
            const auto& rows = card.split->rows;
            const double total = double(rows[0])+double(rows[1])+double(rows[2]);
            const ImVec4 colors[] = {t.success,t.accent_text,t.warning};
            float x = pad;
            if (total > 0) for (size_t i=0; i<3; ++i) {
                float w = static_cast<float>(inner*double(rows[i])/total);
                if (w > 0) fill(x,bar,std::max(1.f,w-1),em*.4f,colors[i],2);
                x += w;
            }
        } else if (card.progress > 0) {
            fill(pad,bar,inner,em*.4f,t.bg_raised,2);
            fill(pad,bar,inner*card.progress,em*.4f,t.running,2);
        }
        fill(pad,rule,inner,1,t.border_soft);
        if (overflow) {
            draw->PopClipRect();
            const std::string hint = "PgUp / PgDn    " + std::to_string(page+1) + " of " + std::to_string(pages);
            draw->AddText({origin.x+pad,origin.y+height-pad-em},ui::ToU32(t.accent_text),hint.c_str());
        }
        ImGui::EndTooltip();
    }
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor();
}
} // namespace

void NodeEditor::RenderCanvasTooltip(const MLNode& node, const NodePin* pin,
                                     const cyxwiz::TrainingNodeProgress* active) {
    const auto& t = ui::CurrentTokens();
    const bool plugin = node.type == NodeType::PluginCustom;
    const auto extension = plugin ? cyxwiz::ResolveNodeMetadata(node) : std::nullopt;
    auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
    registry.Initialize();
    const auto* meta = plugin ? (extension ? &*extension : nullptr) : registry.GetMetadata(node.type);
    const auto* legacy = !meta && !plugin ? NodeDocumentationManager::Instance().GetDocumentation(node.type) : nullptr;
    const auto category = cyxwiz::GetCategoryDisplayName(meta ? meta->category : node.category);
    const auto type = meta ? meta->name : legacy ? legacy->title : category;
    const std::string name = node.name.empty() ? type : node.name;
    const auto number = " #" + std::to_string(node.id);
    const bool training = is_training_ || training_flow_->Shows();

    int count = 0;
    std::string peer, tag;
    bool mixed = false;
    for (const auto& link : links_) {
        const auto shown = detail::DisplaySubgraphLink(link, nodes_, subgraphs_);
        const auto& edge = shown ? *shown : link;
        const bool incoming = pin && pin->is_input;
        if (pin ? (incoming ? edge.to_pin : edge.from_pin) != pin->id : edge.from_node != node.id) continue;
        if (pin && !count) {
            const auto it = pin_lookup_.find(incoming ? edge.from_pin : edge.to_pin);
            if (it != pin_lookup_.end())
                peer = it->second.first->name + " · " + it->second.second->name;
        }
        const auto text = training_flow_->CompiledTag(link.id);
        if (!count) tag = text;
        else if (tag != text) mixed = true;
        ++count;
    }
    Card card;
    card.tone = t.accent_text;
    bool usable = true;
    if (pin) {
        const auto port = hover::Describe(node, *pin, meta, count);
        usable = port.usable;
        card.title = pin->name.empty() ? PinTypeName(pin->type) : pin->name;
        card.subtitle = name + number + (pin->is_input ? " · Input · " : " · Output · ") + PinTypeName(pin->type);
        card.status = port.state;
        card.tone = !usable || port.state=="Over limit" || port.state=="Incomplete" ? t.warning :
                    count ? t.success : pin->is_required ? t.caution : t.accent_text;
        card.Add({}, port.description);
        if (!pin->is_input && node.type == NodeType::DataLoader) {
            const auto labels = cyxwiz::audio_input_view::CanvasPinLabels(node, nodes_, links_);
            for (size_t i=0; i<labels.size() && i<node.outputs.size(); ++i) {
                if (node.outputs[i].id != pin->id) continue;
                card.Add({}, labels[i].hover_note, t.text_dim);
            }
        }
        if (!peer.empty()) {
            if (count > 1) peer += "  +" + std::to_string(count-1);
            card.Add(pin->is_input ? "From" : "To", peer, t.text_bright);
        } else card.Add("Connections", count ? std::to_string(count) : "Not connected");
        card.foot = port.contract;
        if (usable) card.foot += " · " + std::to_string(count) + (count == 1 ? " connection" : " connections");
    } else {
        card.title = name;
        card.subtitle = (name == type ? category : type) + " ·" + number;
        card.status = "Node";
        if (GetNodePinState(node.id) == NodePinState::CompilePassed) card.status = "Compiled";
        if (GetNodePinState(node.id) == NodePinState::Trained) card.status = "Trained";
        std::string brief = meta ? meta->brief_description : legacy ? legacy->description : "";
        if (node.type == NodeType::MultiHeadAttention)
            brief = "Uses the same sequence for query, key and value. Only Query needs a connection.";
        card.Add({}, brief);
        if (node.description != brief) card.Add({}, node.description, t.text_dim);
        if (meta) {
            const auto [key,value] = hover::Setting(node, *meta);
            card.Add(key, value, t.text_bright);
            if (!meta->badge.empty()) card.Add("Support", meta->badge, t.warning);
        }
        if (node.type == NodeType::MultiHeadAttention) card.foot = hover::AttentionSummary(node);
        if (card.foot.empty()) card.foot = "Info has the full reference";
    }
    if (usable && !mixed) card.Add(pin ? "Compiled" : "Compiled output", tag, t.text_bright);

    const bool split = node.type == NodeType::DataSplit && (!pin || (!pin->is_input && pin->name == "Partitions"));
    if (!training && hover_evidence_ && usable && (split || !pin || pin->type == PinType::Tensor)) {
        hover::Evidence evidence;
        evidence.allow_unmapped = pin && hover::UniqueTensor(node,pin->is_input);
        hover_evidence_(node,pin,evidence);
        if (split && evidence.split) {
            card.split = evidence.split;
            card.foot = "Local Debug · " + card.split->selection;
            if (!pin) card.status = "Traced";
        } else if (!evidence.shape.empty()) {
            card.Add(evidence.source,evidence.shape,t.text_bright);
            if (pin && !evidence.dtype.empty()) card.foot += " · " + evidence.dtype;
            if (!pin && node.type == NodeType::SQLQuery) {
                card.status = "Traced";
                card.foot = "Open Debugger for the selected output row";
            } else if (!pin) {
                card.status = "Captured";
            }
        }
    }
    if (!pin) {
        if (training && active && active->node_id == node.id) {
            card.status = "Training";
            card.tone = t.running;
            Training(card, *active);
        }
        const auto state = node_execution_states_.find(node.id);
        if (state != node_execution_states_.end()) {
            switch (state->second) {
            case NodeExecutionState::Pending: card.status = "Pending"; card.tone = t.pending; break;
            case NodeExecutionState::Executing: card.status = "Executing"; card.tone = t.running; break;
            case NodeExecutionState::Completed: card.status = "Completed"; card.tone = t.success; break;
            case NodeExecutionState::Error:
                card.status = "Error";
                card.tone = t.error;
                if (auto err=node_execution_errors_.find(node.id); err!=node_execution_errors_.end())
                    card.Add({},err->second,t.error);
                break;
            default: break;
            }
        }
        if (live_compile_ && live_compile_->UpToDate()) {
            const auto reason = live_compile_->NodeErrorMessage(node.id);
            if (!reason.empty()) {
                card.status = "Compile error";
                card.tone = t.caution;
                card.Add({}, reason, t.caution);
            }
        }
    }
    // ScreenSpacePos is the saved anchor. The node body is centered on it
    // using a grid-space offset that changes with the current detail level.
    const auto anchor = ImNodes::GetNodeScreenSpacePos(node.id);
    const auto offset = ImNodes::GetNodeDisplayOffset(node.id);
    const ImVec2 p(anchor.x + offset.x * zoom_, anchor.y + offset.y * zoom_);
    const auto size = ImNodes::GetNodeDimensions(node.id);
    const auto icon = pin ? (pin->is_input ? ICON_FA_ARROW_RIGHT : ICON_FA_ARROW_LEFT) : GetNodeIcon(node.type);
    ImFont* font = pin ? nullptr : NodeIconFont(static_cast<IconPack>(NodeIconPack()));
    const auto tint = pin ? PinTypeColour(pin->type) : NodeCategoryColour(node.category);
    DrawCard(card,icon,font,tint,
        {canvas_origin_.x+6,canvas_origin_.y+6,canvas_origin_.x+canvas_size_.x-6,canvas_origin_.y+canvas_size_.y-36},
        {p.x-8,p.y-5,p.x+size.x+8,p.y+size.y+24},
        {minimap_screen_min_.x,minimap_screen_min_.y,minimap_screen_max_.x,minimap_screen_max_.y},
        training_flow_->MetricBounds());
}
} // namespace gui
