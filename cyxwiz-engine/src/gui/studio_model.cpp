#include "studio_navigation.h"
#include "../core/live_graph_compile.h"
#include "../core/node_metadata_registry.h"
#include "../core/studio_inspector_presentation.h"
#include "../core/studio_model_presentation.h"
#include "../core/studio_architecture_presentation.h"
#include "subgraph_presentation.h"
#include "icons.h"
#include "node_editor.h"
#include "node_type_import_registry.h"
#include "patterns/pattern_library.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include <imnodes.h>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <numeric>

namespace gui {
namespace {
namespace model = cyxwiz::studio_model;
namespace ui = cyxwiz::ui;
using model::Glyph;
using model::Stage;
using model::Diagram;
using Params = std::map<std::string, std::string>;

std::size_t Positive(const Params& p, const char* key) {
    const auto it = p.find(key);
    if (it == p.end()) return 0;
    const auto& s = it->second;
    std::size_t n = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size() ? n : 0;
}

Glyph Symbol(NodeType type) {
    if (type == NodeType::DataInput) return Glyph::Input;
    if (type == NodeType::Dense) return Glyph::Dense;
    if (type == NodeType::TransformerEncoder || IsDecoderBlockNode(type)) return Glyph::Transformer;
    if (type == NodeType::MultiHeadAttention || type == NodeType::RNN || type == NodeType::LSTM ||
        type == NodeType::GRU || type == NodeType::SqueezeExcitation) return Glyph::Block;
    if (type == NodeType::Conv1D || type == NodeType::Conv2D || type == NodeType::Conv3D ||
        type == NodeType::ConvTranspose2D || type == NodeType::DepthwiseConv2D) return Glyph::Convolution;
    const auto* meta = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(type);
    if (meta && meta->category == NodeCategory::Activation) return Glyph::Activation;
    if (meta && meta->category == NodeCategory::Pooling) return Glyph::Pooling;
    return Glyph::Operation;
}

Stage MakeStage(int id, NodeType type, const std::string& name, const Params& params) {
    Stage stage{id, Symbol(type), name, {}, 0, type, params};
    const auto* meta = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(type);
    if (meta) {
        MLNode node{};
        node.type = type;
        node.category = meta->category;
        const auto group = cyxwiz::studio_inspector::Stage(node);
        stage.setup = group == cyxwiz::studio_inspector::Group::Pipeline ||
                      group == cyxwiz::studio_inspector::Group::Training;
    }
    if (type == NodeType::DataSplit || type == NodeType::DataLoader) stage.setup = true;
    if (type == NodeType::DataInput || type == NodeType::Output || type == NodeType::DataOutput) stage.setup = false;
    if (stage.glyph == Glyph::Dense) stage.units = Positive(params,"units");
    if (stage.glyph == Glyph::Convolution) {
        stage.units = Positive(params,"filters");
        if (!stage.units) stage.units = Positive(params,"out_channels");
        if (Positive(params,"stride") > 1) stage.step = type == NodeType::ConvTranspose2D ? -1 : 1;
    }
    if (stage.glyph == Glyph::Pooling && Positive(params,"stride") != 1 &&
        (Positive(params,"pool_size") > 1 || Positive(params,"stride") > 1 || !params.count("pool_size"))) stage.step = 1;
    if (type == NodeType::Upsample || type == NodeType::PixelShuffle) stage.step = -1;
    if (stage.units) stage.shape = std::to_string(stage.units) + (stage.glyph == Glyph::Dense ? " units" : " channels");
    model::ExplainBlock(stage);
    return stage;
}

Diagram Filtered(std::vector<Stage> stages, const std::vector<model::Edge>& links,
                 bool dense, bool architecture) {
    if (!architecture) return model::Arrange(std::move(stages),links,dense);
    // Do not turn the labels supplied to a training objective into a
    // shortcut from model input to output when the loss is folded away.
    std::set<int> labels, training;
    std::vector<std::string> hidden;
    for (const auto& s : stages) {
        if (s.type==NodeType::DataInput || s.type==NodeType::DataSplit || s.type==NodeType::DataLoader)
            labels.insert(s.id);
        if (!s.setup) continue;
        hidden.push_back(s.name);
        const auto* meta=cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(s.type);
        if (meta && meta->category==NodeCategory::Training) training.insert(s.id);
    }
    std::vector<model::Edge> routes;
    for (auto link : links)
        if (!labels.count(link.from) || !training.count(link.to)) routes.push_back(link);
    std::erase_if(stages, [](const Stage& s){ return s.setup; });
    auto result=model::GroupFeatures(model::Arrange(std::move(stages),routes,false));
    if (!hidden.empty()) {
        result.description="Hidden in Architecture";
        for (const auto& name:hidden) result.description+=" / "+name;
    }
    return result;
}

Diagram PatternDiagram(const patterns::Pattern& pattern, bool dense, bool architecture) {
    const auto& lib = patterns::PatternLibrary::Instance();
    Params defaults;
    for (const auto& p : pattern.parameters) defaults[p.name] = p.default_value;
    std::map<std::string, int> ids;
    std::vector<Stage> stages;
    std::vector<model::Edge> links;
    for (const auto& n : pattern.template_data.nodes) {
        const int id = static_cast<int>(stages.size());
        ids[n.id] = id;
        const auto type = ResolveNodeTypeImportName(lib.SubstituteParams(n.type, defaults));
        Params params;
        for (const auto& [k, v] : n.params) params[k] = lib.SubstituteParams(v, defaults);
        stages.push_back(MakeStage(id, type.value_or(NodeType::Unknown), lib.SubstituteParams(n.name.empty() ? n.type : n.name,defaults), params));
    }
    for (const auto& link : pattern.template_data.links) {
        const auto a = ids.find(link.from_node), b = ids.find(link.to_node);
        if (a != ids.end() && b != ids.end()) links.push_back({a->second, b->second});
    }
    return Filtered(std::move(stages), links, dense, architecture);
}

Diagram GraphDiagram(NodeEditor& e, const cyxwiz::TrainingConfiguration* config, bool dense,
                     bool architecture, const std::vector<SubgraphData>& groups) {
    std::vector<Stage> stages;
    std::vector<model::Edge> links;
    for (const auto& link : e.GetLinks()) {
        if (auto shown = detail::DisplaySubgraphLink(link,e.GetNodes(),groups))
            links.push_back({shown->from_node,shown->to_node});
    }
    auto add = [&](const MLNode& node, NodeType type, const Params& params) -> Stage& {
        stages.push_back(MakeStage(node.id, type, cyxwiz::studio_inspector::InstanceName(e.GetNodes(), node), params));
        return stages.back();
    };
    if (!config) {
        for (const auto& node : e.GetNodes()) {
            if (detail::IsExpandedSubgraph(node.id,groups)) continue;
            auto& stage = add(node,node.type,node.parameters);
            if (node.type != NodeType::Subgraph) continue;
            for (const auto& sub : groups) {
                if (sub.expanded || sub.subgraph_node_id != node.id) continue;
                std::vector<Stage> members;
                std::vector<model::Edge> internal;
                for (const auto& n : sub.internal_nodes)
                    members.push_back(MakeStage(n.id,n.type,n.name,n.parameters));
                for (const auto& l : sub.internal_links) internal.push_back({l.from_node,l.to_node});
                if (!members.empty()) stage.inside = std::make_shared<Diagram>(model::Arrange(std::move(members),internal,false));
            }
        }
    } else {
        if (const auto* input = e.GetNodeForConfiguration(config->data_source_node_id)) {
            auto& s = add(*input, NodeType::DataInput, input->parameters);
            s.units = model::InputWidth(config->input_shape, config->input_size);
            s.shape = s.units ? cyxwiz::FormatCompiledShape(config->input_shape) : "Width pending";
        }
        for (const auto& layer : config->layers) {
            const auto* node = e.GetNodeForConfiguration(layer.node_id);
            if (!node) continue;
            auto& s = add(*node, layer.type, layer.parameters);
            if (layer.type == NodeType::Dense && layer.units > 0) s.units = layer.units;
            if (layer.filters > 0 && s.glyph == Glyph::Convolution) s.units = layer.filters;
            if (!layer.output_shape.empty()) s.shape = cyxwiz::FormatCompiledShape(layer.output_shape);
            else if (s.units) s.shape = std::to_string(s.units);
        }
        for (int id : config->graph_op_node_ids) {
            const auto* node = e.GetNodeForConfiguration(id);
            if (!node) continue;
            auto& s = add(*node, node->type, node->parameters);
            const auto it = config->graph_op_output_shapes.find(id);
            if (it != config->graph_op_output_shapes.end())
                for (const auto& shape : it->second)
                    s.shape += (s.shape.empty() ? "" : " / ") + cyxwiz::FormatCompiledShape(shape);
        }
    }
    return Filtered(std::move(stages), links, dense, architecture);
}

ImVec4 Tone(Glyph glyph) {
    const auto& t = ui::CurrentTokens();
    switch (glyph) {
        case Glyph::Input: return t.info;
        case Glyph::Dense: return t.success;
        case Glyph::Activation: return t.warning;
        case Glyph::Convolution: return ui::NodeColour(t, ui::NodeHue::Layers);
        case Glyph::Pooling: return ui::SeriesColour(t, 4);
        case Glyph::Block:
        case Glyph::Transformer: return t.accent_text;
        default: return t.text_dim;
    }
}

std::string Label(const Stage& s, bool detail) {
    return s.name + (detail ? "  #" + std::to_string(s.id) : "") + (s.shape.empty() ? "" : "  " + s.shape);
}

void LayerTip(const Stage& s, bool sample, bool explanation) {
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 25);
    ImGui::TextColored(Tone(s.glyph), "%s", Label(s, !sample && !explanation).c_str());
    const char* help = "A stage in the model. Follow the incoming and outgoing links.";
    switch (s.glyph) {
        case Glyph::Input: help = "Features supplied to the network."; break;
        case Glyph::Dense: help = "Each unit combines inputs using learned weights and a bias. Dots are sampled."; break;
        case Glyph::Activation: help = "The plane applies an activation function to the incoming tensor."; break;
        case Glyph::Convolution: help = "Filters produce feature maps. The stack is a schematic sample."; break;
        case Glyph::Pooling: help = "Pooling summarizes regions of a feature map. The smaller stack represents the result."; break;
        case Glyph::Block: help = "Explore the configured operations inside this layer."; break;
        case Glyph::Transformer: help = "Inspect attention, residual paths, normalization and the feed-forward network."; break;
        default: break;
    }
    if (s.type != NodeType::Unknown || s.help.empty()) ImGui::TextWrapped("%s", help);
    if (!s.help.empty()) ImGui::TextWrapped("%s",s.help.c_str());
    if (s.inside) ImGui::TextDisabled("Double-click to expand");
    else if (explanation) ImGui::TextDisabled("Select to inspect this configured operation");
    else ImGui::TextDisabled("%s", sample ? "Select to explore this example" : "Select to inspect this node");
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

ImU32 Tint(ImVec4 c, float alpha = 1.f) {
    c.w *= alpha;
    return ImGui::GetColorU32(c);
}

void Grid(ImDrawList* draw, ImVec2 a, ImVec2 b, float zoom, bool show) {
    const auto& style = ImNodes::GetStyle();
    draw->AddRectFilled(a, b, style.Colors[ImNodesCol_GridBackground]);
    if (!show || !(style.Flags & ImNodesStyleFlags_GridLines)) return;
    const float step = std::max(2.f, style.GridSpacing * zoom);
    const auto line = style.Colors[ImNodesCol_GridLine];
    for (float x = a.x; x < b.x; x += step) draw->AddLine({x, a.y}, {x, b.y}, line);
    for (float y = a.y; y < b.y; y += step) draw->AddLine({a.x, y}, {b.x, y}, line);
}

void RouteLine(ImDrawList* d, ImVec2 a, ImVec2 b, ImU32 ink, float lift) {
    if (lift > 0) {
        const float y = std::min(a.y, b.y) - lift;
        d->AddBezierCubic(a, {a.x, y}, {b.x, y}, b, ink, 1.7f);
    } else d->AddLine(a, b, ink, 1.4f);
}

struct CameraView {
    float& zoom;
    float& x;
    float& y;
    void Scale(float amount, float dx=0, float dy=0) {
        const float target = std::clamp(zoom*amount,.2f,32.f);
        x = dx + (x-dx)*target/zoom;
        y = dy + (y-dy)*target/zoom;
        zoom = target;
    }
    void Input(ImVec2 origin, ImVec2 size, bool orbit) {
        const auto& io = ImGui::GetIO();
        if (ImGui::IsItemHovered()) {
            ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
            if (io.MouseWheel) Scale(std::pow(1.15f,io.MouseWheel),io.MousePos.x-origin.x-size.x/2,
                                    io.MousePos.y-origin.y-size.y/2);
        }
        if ((ImGui::IsItemHovered() || ImGui::IsItemFocused()) && !io.WantTextInput && !io.KeyCtrl &&
            ImGui::IsKeyPressed(ImGuiKey_F,false)) { zoom=1; x=y=0; }
        if (ImGui::IsItemActive() && ImGui::IsMouseDragging(0,4) && (!orbit || io.KeyShift)) {
            x += io.MouseDelta.x;
            y += io.MouseDelta.y;
        }
    }
};

void CenterText(ImDrawList* draw, const std::string& text, ImVec2 p, float size, float width, ImU32 ink) {
    if (text.empty() || width < 16) return;
    size=std::clamp(size,12.f,24.f);
    auto* font = ImGui::GetFont();
    const float measured = font->CalcTextSizeA(size,FLT_MAX,0,text.c_str()).x;
    if (measured > width) size *= width/measured;
    const float actual = std::min(width,measured);
    draw->AddText(font,size,{p.x-actual/2,p.y-size/2},ink,text.c_str());
}

int Structure(const Diagram& diagram, int selected, int& pressed, bool linear, bool sample,
              bool grid, bool connections, bool names, CameraView camera, float height, bool center) {
    const auto& t = ui::CurrentTokens();
    const auto& nodes = diagram.stages;
    auto slots = model::PlaceStages(diagram,linear);
    const auto pos = ImGui::GetCursorScreenPos();
    const ImVec2 size{std::max(1.f,ImGui::GetContentRegionAvail().x),height};
    ImGui::InvisibleButton("##Architecture",size,ImGuiButtonFlags_EnableNav);
    camera.Input(pos,size,false);
    const bool hovered = ImGui::IsItemHovered();
    auto* draw = ImGui::GetWindowDrawList();
    const ImVec2 end{pos.x+size.x,pos.y+size.y};
    draw->PushClipRect(pos,end,true);
    Grid(draw,pos,end,camera.zoom,grid);
    float top=0,bottom=0,right=0;
    const float half = diagram.explanation || linear ? 42.f : 63.f;
    const bool arcs=connections && std::any_of(diagram.edges.begin(),diagram.edges.end(),
        [&](auto e){return slots[e.to].rank != slots[e.from].rank+1;});
    if (!linear && diagram.explanation && diagram.second_row>0) {
        const float x=slots[diagram.second_row].x;
        for (size_t i=diagram.second_row;i<slots.size();++i) {
            slots[i].x-=x;
            slots[i].y+=410;
        }
    }
    for (const auto& p : slots) {
        top=std::min(top,p.y);
        bottom=std::max(bottom,p.y);
        right=std::max(right,p.x);
    }
    const float scale = std::min({size.x/(right+192),height/(bottom-top+2*half+(arcs?158:12)),1.4f})*camera.zoom;
    // A short dock limits the vertical distance between operation rows.
    // Keep the horizontal room for their names, including when focusing a step.
    const float horizontal = diagram.explanation
        ? std::min(std::min(size.x/(right+192), 1.4f)*camera.zoom, 2.5f*scale)
        : scale;
    if (center) for (size_t i=0;i<nodes.size();++i) if (nodes[i].id==selected) {
        camera.x=(right/2-slots[i].x)*horizontal;
        camera.y=((top+bottom)/2-slots[i].y)*scale;
    }
    auto point = [&](float x, float y) -> ImVec2 {
        return {pos.x+size.x/2+camera.x+(x-right/2)*horizontal,pos.y+height/2+camera.y+(y-(top+bottom)/2)*scale};
    };
    const float w=79*horizontal,h=half*scale;
    if (connections) for (auto e : diagram.edges) {
        const auto& u=slots[e.from];
        const auto& v=slots[e.to];
        const bool bypass=v.rank!=u.rank+1;
        const bool active=nodes[e.from].id==selected || nodes[e.to].id==selected;
        auto a=point(u.x,u.y), b=point(v.x,v.y);
        const auto ink=Tint(bypass ? t.warning : active ? t.success : e.folded ? t.accent_text : t.info,active?1.f:.83f);
        const float arrow=std::clamp(7*scale,2.f,10.f);
        if (!linear && diagram.second_row>0 && e.from<diagram.second_row && e.to>=diagram.second_row) {
            const bool residual=nodes[e.to].shape=="residual";
            const float rail=point(0,residual ? 292.f : 246.f).y;
            const float arrowX=b.x;
            const float arrowY=b.y-h;
            draw->AddLine({a.x,a.y+h},{a.x,rail},ink,1.6f);
            draw->AddLine({a.x,rail},{arrowX,rail},ink,1.6f);
            draw->AddLine({arrowX,rail},{arrowX,arrowY},ink,1.6f);
            if (residual && names) CenterText(draw,"Residual",{(a.x+b.x)/2,rail+10},14*scale,
                                                std::abs(a.x-b.x),ink);
            draw->AddTriangleFilled({arrowX,arrowY},{arrowX-arrow*.6f,arrowY-arrow},{arrowX+arrow*.6f,arrowY-arrow},ink);
        } else if (bypass) {
            bool under=diagram.explanation && u.y>0 && u.y<240;
            float dir=under ? 1.f : -1.f;
            a.y+=dir*h; b.y+=dir*h;
            float y=under ? std::max(a.y,b.y) : std::min(a.y,b.y);
            // After wrapping, the feed-forward section occupies the same
            // columns as attention. Only avoid stages in the current row.
            for (size_t j=0;j<slots.size();++j) {
                const auto& p=slots[j];
                if (p.x<=u.x || p.x>=v.x) continue;
                if (!linear && diagram.second_row>0 &&
                    (j<static_cast<size_t>(diagram.second_row))!=(e.from<diagram.second_row)) continue;
                const float limit=point(p.x,p.y).y+dir*h;
                y=under ? std::max(y,limit) : std::min(y,limit);
            }
            y+=dir*(28+6*(e.from%3))*scale;
            const bool side=diagram.explanation && std::any_of(slots.begin(),slots.end(),[&](const auto& other){
                return other.rank==v.rank && (under ? other.y>v.y : other.y<v.y);
            });
            if (side) { b=point(v.x,v.y); b.x-=w+9*scale; }
            draw->AddLine(a,{a.x,y},ink,1.6f);
            draw->AddLine({a.x,y},{b.x,y},ink,1.6f);
            draw->AddLine({b.x,y},b,ink,1.6f);
            if (side) draw->AddTriangleFilled({b.x+9*scale,b.y},{b.x,b.y-arrow*.6f},{b.x,b.y+arrow*.6f},ink);
            else draw->AddTriangleFilled(b,{b.x-arrow*.6f,b.y+dir*arrow},{b.x+arrow*.6f,b.y+dir*arrow},ink);
            const auto target=nodes[e.to].type;
            const bool skip=diagram.explanation ? nodes[e.to].shape=="residual" :
                (target==NodeType::Add || target==NodeType::Concatenate) && !nodes[e.from].setup;
            if (names && skip && std::abs(u.y-v.y)<1)
                CenterText(draw,diagram.explanation ? "Residual" : "Skip connection",
                           {(a.x+b.x)/2,y-std::max(8.f,11*scale)},14*scale,std::abs(a.x-b.x),ink);
        } else {
            a.x+=w; b.x-=w;
            const float mid=(a.x+b.x)/2;
            draw->AddBezierCubic(a,{mid,a.y},{mid,b.y},b,ink,1.7f);
            draw->AddTriangleFilled(b,{b.x-arrow,b.y-arrow*.55f},{b.x-arrow,b.y+arrow*.55f},ink);
        }
    }
    int hit=-1;
    for (size_t i=0;i<nodes.size();++i) {
        const auto& s=nodes[i];
        const auto p=point(slots[i].x,slots[i].y);
        const ImVec2 a{p.x-w,p.y-h},b{p.x+w,p.y+h};
        if (!ImGui::IsRectVisible(a,b)) continue;
        const bool over=hovered && ImGui::IsMouseHoveringRect(a,b);
        if (over) hit=s.id;
        const bool active=s.id==selected;
        const auto tone=Tone(s.glyph);
        draw->AddRectFilled(a,b,Tint(ui::Mix(t.bg_raised,active?t.accent_text:tone,active?.26f:over?.20f:.065f)),6);
        if (active || over) draw->AddRect(a,b,Tint(t.accent_text),6,0,2);
        float y=p.y;
        if (!linear && !diagram.explanation) {
            y+=std::max(10.f,19*scale);
            if (s.glyph==Glyph::Dense) {
                for (int j=0;j<24;++j)
                    draw->AddCircleFilled({p.x+(j%8-3.5f)*9*scale,p.y+(-32+j/8*10)*scale},2.9f*scale,Tint(tone),8);
            } else {
                const int planes=s.glyph==Glyph::Convolution || s.glyph==Glyph::Pooling || s.inside ? 4 : 1;
                for (int k=0;k<planes;++k) {
                    const float x=p.x+(k-(planes-1)*.5f)*6*scale, z=p.y+(-29-k*2)*scale;
                    ImVec2 q{x-21*scale,z-12*scale},r{x+21*scale,z-16*scale},u{r.x,z+12*scale},v{q.x,z+16*scale};
                    draw->AddQuadFilled(q,r,u,v,Tint(ui::Mix(t.bg_raised,tone,.26f)));
                    draw->AddQuad(q,r,u,v,Tint(tone));
                }
            }
        } else draw->AddRectFilled({a.x+5*scale,a.y+4*scale},{b.x-5*scale,a.y+7*scale},Tint(tone));
        if (s.inside) CenterText(draw,ICON_FA_PLUS,{b.x-12*scale,a.y+14*scale},14*scale,w,Tint(t.accent_text));
        if (names || active || over) {
            std::string detail=s.shape.empty() && s.inside ? std::string("Expand block") : s.shape;
            std::string title=s.name;
            if (scale<.68f && !diagram.explanation) {
                if (s.glyph==Glyph::Convolution && s.units>0) detail=std::to_string(s.units)+" ch";
                if (s.step<0) title="Up";
                if (s.type==NodeType::Concatenate) {title="Merge"; detail="Concat";}
                if (s.type==NodeType::Output) title="Output";
                if (s.inside && s.glyph==Glyph::Convolution) title=title.substr(0,title.find(" +"));
            }
            if (diagram.explanation && h<7) continue; // Keep the overview and hover details at very low zoom.
            if (h<(diagram.explanation ? 15.f : 13.f)) detail.clear();
            const float dy=std::max(6.5f,10*scale);
            CenterText(draw,title,{p.x,y-(detail.empty()?0:dy)},16*scale,w*1.86f,Tint(t.text));
            CenterText(draw,detail,{p.x,y+dy},14*scale,w*1.8f,Tint(tone));
        }
    }
    draw->PopClipRect();
    if (ImGui::IsItemActivated()) pressed=hit;
    if (ImGui::IsMouseDragging(0,4)) pressed=-1;
    if (hit>=0) {
        for (const auto& s:nodes) if (s.id==hit) { LayerTip(s, sample, diagram.explanation); break; }
        if (ImGui::IsItemDeactivated() && pressed==hit) { pressed=-1; return hit; }
    }
    return -1;
}

int Orbit(const Diagram& diagram, int selected, int& pressed, float& yaw, float& pitch,
          bool sample, bool grid, bool connections, CameraView view, float height, bool names) {
    const auto& t = ui::CurrentTokens();
    const auto& stages = diagram.stages;
    const auto focus = std::find_if(stages.begin(), stages.end(), [=](const auto& s) { return s.id == selected; });
    const auto limit = static_cast<std::size_t>(std::clamp(
        ImGui::GetContentRegionAvail().x / (2.5f * ImGui::GetFontSize()), 12.f, 48.f));
    const auto first = model::SectionStart(stages.size(), focus == stages.end() ? 0 : focus - stages.begin(), limit);
    const auto count = std::min(limit, stages.size() - first);
    auto slots = model::PlaceStages(diagram);
    float minX=slots[first].x,maxX=minX,minY=slots[first].y,maxY=minY;
    for (size_t j=first;j<first+count;++j) {
        minX=std::min(minX,slots[j].x); maxX=std::max(maxX,slots[j].x);
        minY=std::min(minY,slots[j].y); maxY=std::max(maxY,slots[j].y);
    }
    std::vector<model::Layer> layers;
    for (std::size_t j = first; j < first + count; ++j) {
        const auto& s = stages[j];
        const bool dots = s.glyph == Glyph::Dense || s.glyph == Glyph::Input;
        layers.push_back({s.id, dots && s.units ? s.units : 1,
                          (slots[j].x-(minX+maxX)/2)*1.18f,(slots[j].y-(minY+maxY)/2)*1.65f});
    }
    const auto a = ImGui::GetCursorScreenPos();
    const ImVec2 size{std::max(1.f, ImGui::GetContentRegionAvail().x), height};
    ImGui::InvisibleButton("##NetworkOrbit", size, ImGuiButtonFlags_EnableNav);
    view.Input(a,size,true);
    const bool hovered = ImGui::IsItemHovered();
    const bool dragging = ImGui::IsItemActive() && ImGui::IsMouseDragging(0, 4);
    if (dragging) pressed = -1;
    if (dragging && !ImGui::GetIO().KeyShift) {
        yaw += ImGui::GetIO().MouseDelta.x * .008f;
        pitch -= ImGui::GetIO().MouseDelta.y * .008f;
    }
    if (ImGui::IsItemFocused() && !ImGui::GetIO().KeyAlt && !ImGui::GetIO().WantTextInput) {
        for (ImGuiKey k : {ImGuiKey_LeftArrow, ImGuiKey_RightArrow, ImGuiKey_UpArrow, ImGuiKey_DownArrow})
            ImGui::SetItemKeyOwner(k);
        if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) yaw -= .1f;
        if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)) yaw += .1f;
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) pitch += .1f;
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) pitch -= .1f;
    }
    pitch = std::clamp(pitch, -1.35f, 1.35f);
    const auto scene = model::Project(layers, yaw, pitch,true);
    const model::Camera camera(yaw, pitch);
    auto* d = ImGui::GetWindowDrawList();
    const ImVec2 b{a.x + size.x, a.y + size.y};
    d->PushClipRect(a, b, true);
    Grid(d, a, b, view.zoom, grid);
    float ex = std::max(95.f, scene.extent_x), ey = std::max(110.f, scene.extent_y);
    std::vector<model::Point> centres;
    for (std::size_t j = 0; j < count; ++j) {
        const auto p = camera.ProjectPoint(layers[j].x, layers[j].y, 0, j);
        centres.push_back(p);
        if (scene.offsets[j+1] - scene.offsets[j] == 1) {
            ex = std::max(ex, std::abs(p.x) + 98.f);
            ey = std::max(ey, std::abs(p.y) + 118.f);
        }
    }
    const bool arcs = connections && std::any_of(diagram.edges.begin(), diagram.edges.end(),
        [](const model::Edge& edge) { return edge.to != edge.from + 1; });
    const float headroom = arcs ? .24f * size.y : 0.f;
    const float labelSpace=names && size.y>160 ? 24.f : 0.f;
    const float scale = view.zoom * .45f * std::min(size.x/ex, (size.y - headroom-labelSpace)/ey);
    const auto screen = [&](model::Point p) -> ImVec2 {
        return {a.x + size.x*.5f + p.x*scale + view.x, a.y + (size.y + headroom-labelSpace)*.5f + p.y*scale + view.y};
    };
    const auto mouse = ImGui::GetMousePos();
    const float radius = std::clamp(5.f * scale, 1.6f, 7.f);
    const float target = std::clamp(radius * 1.8f, 6.f, 14.f);
    int hit = -1;
    float nearest = target * target;
    if (connections) for (const auto& edge : diagram.edges) {
        if (std::size_t(edge.from) < first || std::size_t(edge.to) < first ||
            std::size_t(edge.from) >= first + count || std::size_t(edge.to) >= first + count) continue;
        const auto u = edge.from - first, v = edge.to - first;
        const bool active = layers[u].node == selected || layers[v].node == selected;
        if (v != u + 1) {
            const auto start = screen(centres[u]), end = screen(centres[v]);
            const float span = std::abs(start.x - end.x) / size.x;
            const float lift = std::min(std::min(start.y, end.y) - a.y - 2.f, size.y * (.17f + .33f * span));
            RouteLine(d, start, end, Tint(t.warning, active ? 1.f : .8f), lift);
            continue;
        }
        const auto n = scene.offsets[u+1] - scene.offsets[u], m = scene.offsets[v+1] - scene.offsets[v];
        if (n == 1 && m == 1) {
            RouteLine(d, screen(centres[u]), screen(centres[v]), Tint(active ? t.accent_text : t.info), 0);
            continue;
        }
        const auto ink = Tint(active ? t.accent_text : t.info, active ? .21f : .13f);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t k = 0; k < std::min(n, m == 1 ? n : std::size_t(5)); ++k) {
                const auto src = (i * 3 + (m == 1 ? k : k * 13)) % n;
                d->AddLine(screen(scene.points[scene.offsets[u]+src]), screen(scene.points[scene.offsets[v]+i]), ink);
            }
        }
    }
    std::vector<std::size_t> order(scene.points.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto i, auto j) { return scene.points[i].depth < scene.points[j].depth; });
    std::vector<float> bottom(count,a.y);
    for (auto index : order) {
        const auto j = scene.points[index].layer;
        const auto& s = stages[first+j];
        const bool active = s.id == selected;
        const auto tone = Tone(s.glyph);
        const auto p = screen(scene.points[index]);
        const float dx = mouse.x - p.x, dy = mouse.y - p.y, distance = dx*dx + dy*dy;
        if (hovered && distance <= nearest) { hit = s.id; nearest = distance; }
        if ((s.glyph == Glyph::Dense || s.glyph == Glyph::Input) && s.units) {
            bottom[j]=std::max(bottom[j],p.y+radius*1.65f);
            if (active) d->AddCircleFilled(p, radius * 1.65f, Tint(t.accent_text, .45f), 12);
            d->AddCircleFilled(p, radius, Tint(tone), 12);
            if (radius > 3) d->AddCircleFilled({p.x-radius*.28f,p.y-radius*.28f}, radius*.32f, Tint(t.text_bright,.8f), 8);
            continue;
        }
        const float half = s.glyph == Glyph::Pooling ? 47.f : 76.f;
        const int planes = s.glyph == Glyph::Convolution ? int(std::clamp<std::size_t>(s.units, 1, 6)) :
                           s.glyph == Glyph::Pooling ? 3 : s.inside ? 4 : 1;
        for (int i = 0; i < planes; ++i) {
            const float base = layers[j].x;
            const float x = base + (i - (planes-1)*.5f) * (camera.b < 0 ? -12.f : 12.f);
            auto corner = [&](float y, float z) { return screen(camera.ProjectPoint(x, y+layers[j].y, z, j)); };
            const auto q = corner(-half,-half), r = corner(-half,half), u = corner(half,half), v = corner(half,-half);
            bottom[j]=std::max({bottom[j],q.y,r.y,u.y,v.y});
            if (hovered && ImGui::IsMouseHoveringRect({std::min(q.x,r.x),std::min(q.y,r.y)},
                                                       {std::max(q.x,r.x),std::max(u.y,v.y)})) hit = s.id;
            d->AddQuadFilled(q, r, u, v, Tint(ui::Mix(t.bg_raised, tone, .32f), .9f));
            d->AddQuad(q, r, u, v, Tint(active ? t.accent_text : tone), active ? 2.f : 1.f);
            if (i == planes-1 && s.glyph != Glyph::Operation) {
                for (int k = 1; k < 5; ++k) {
                    const float z = half * (k * .4f - 1);
                    d->AddLine(corner(-half,z),corner(half,z),Tint(tone,.45f));
                    d->AddLine(corner(z,-half),corner(z,half),Tint(tone,.45f));
                }
            }
        }
    }
    if (names && scale>.38f) for (size_t j=0;j<count;++j) {
        auto pos=screen(centres[j]);
        pos.y=bottom[j]+13.f;
        CenterText(d,stages[first+j].name,pos,std::min(18.f,17*scale),155*scale,Tint(t.text));
    }
    if (count < stages.size()) {
        auto section = std::to_string(first+1) + " - " + std::to_string(first+count) + " / " +
                       std::to_string(stages.size()) + "    Linear shows the entire path";
        d->AddText({a.x+5,a.y+3}, Tint(t.text_dim), section.c_str());
    }
    d->PopClipRect();
    if (ImGui::IsItemActivated()) pressed = hit;
    if (!dragging && hit >= 0) {
        for (const auto& s : stages) if (s.id == hit) { LayerTip(s, sample, diagram.explanation); break; }
        if (ImGui::IsItemDeactivated() && pressed == hit) { pressed = -1; return hit; }
    }
    if (!ImGui::IsMouseDown(0)) pressed = -1;
    return -1;
}
} // namespace

void StudioNavigation::DrawModel(NodeEditor& editor) {
    const auto& t = ui::CurrentTokens();
    auto& library = patterns::PatternLibrary::Instance();
    if (!library.IsInitialized()) library.Initialize();
    const auto* live = editor.GetLiveCompile();
    const auto* compiled = live ? live->CleanConfig() : nullptr;
    const auto* pattern = pattern_id_.empty() ? nullptr : library.GetPattern(pattern_id_);
    if (!pattern) pattern_id_.clear();
    const auto available = ImGui::GetContentRegionAvail().x;
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const auto width = [](const char* text) { return ui::ButtonWidth(text, ui::ButtonSize::Small); };
    const float right = ImGui::GetCursorScreenPos().x + available;
    auto next = [&](const char* text) {
        if (ImGui::GetItemRectMax().x + gap + width(text) <= right) ImGui::SameLine();
    };
    const char* source = pattern ? pattern->name.c_str() : graph_structure_ ? "Graph structure" : filter_==Filter::Full ? "Current graph" : "Compiled model";
    ImGui::SetNextItemWidth(std::min(available, 15.f * ImGui::GetFontSize()));
    if (ImGui::BeginCombo("##DiagramSource", source, ImGuiComboFlags_HeightLarge)) {
        auto change = [&](const std::string& id, bool raw) {
            pattern_id_ = id;
            example_node_ = -1;
            LeaveBlock();
            graph_structure_ = raw;
            if (!raw && id.empty() && filter_==Filter::Full) filter_=Filter::Architecture;
            pattern = id.empty() ? nullptr : library.GetPattern(id);
        };
        if (ImGui::Selectable("Compiled model", !pattern && !graph_structure_)) change("", false);
        if (ImGui::Selectable("Graph structure", !pattern && graph_structure_)) change("", true);
        ImGui::SeparatorText("Patterns (read only)");
        auto choices = library.GetAllPatterns();
        std::sort(choices.begin(), choices.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
        for (const auto& item : choices) {
            ImGui::PushID(item.id.c_str());
            if (ImGui::Selectable(item.name.c_str(), pattern_id_ == item.id)) change(item.id, false);
            if (pattern_id_ == item.id) ImGui::SetItemDefaultFocus();
            if (ImGui::IsItemHovered()) {
                ImGui::BeginTooltip();
                ImGui::PushTextWrapPos(340.f);
                ImGui::TextWrapped("%s", item.description.c_str());
                if (!item.needs.empty()) ImGui::TextColored(t.warning, "%s", item.needs.c_str());
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Explore compiled layers, all graph nodes or a read-only Pattern Library example.");
    auto choice = [&](const char* text, const char* tip, bool active) {
        next(text);
        const bool pressed = ui::GhostButton(text, true, nullptr, active, ui::ButtonSize::Small,
                                             active ? &t.accent_text : nullptr);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
        return pressed;
    };
    auto setFilter = [&](Filter value) {
        if (value != filter_) { filter_ = value; LeaveBlock(); }
    };
    auto mode = [&](Layout value) {
        if (layout_ != value) { layout_ = value; FitModel(); }
    };
    if (choice("Architecture","Show model layers and boundaries. Hide data setup and training.",filter_==Filter::Architecture))
        setFilter(Filter::Architecture);
    if (choice("Full graph","Include the data pipeline and training nodes.",filter_==Filter::Full))
        setFilter(Filter::Full);
    if (choice("Dense only","Follow only model input and Dense layers.",filter_==Filter::Dense))
        setFilter(Filter::Dense);
    if (choice(ICON_FA_DIAGRAM_PROJECT " Structure","Follow branches, changes in scale and skip connections.",layout_==Layout::Structure))
        mode(Layout::Structure);
    if (choice(ICON_FA_CUBE " 3D","Drag to orbit. Shift-drag to pan.",layout_==Layout::Orbit))
        mode(Layout::Orbit);
    if (choice(ICON_FA_ARROW_RIGHT " Linear","Read all layers from left to right.",layout_==Layout::Linear))
        mode(Layout::Linear);
    if (choice(ICON_FA_GEAR " View","Change this visualization without editing the graph.",false))
        ImGui::OpenPopup("##ModelSettings");
    if (ImGui::BeginPopup("##ModelSettings")) {
        ImGui::MenuItem("Connections",nullptr,&connections_);
        ImGui::MenuItem("Layer names",nullptr,&labels_);
        ImGui::MenuItem("Studio grid",nullptr,&grid_);
        ImGui::MenuItem("Layer inspector",nullptr,&details_);
        if (ImGui::MenuItem("Restore view defaults")) {
            layout_=Layout::Structure;
            filter_=Filter::Architecture;
            grid_=connections_=labels_=details_=true;
            yaw_=.53f; pitch_=.29f;
            LeaveBlock();
        }
        ImGui::EndPopup();
    }
    const bool raw = graph_structure_ || filter_==Filter::Full;
    if (!pattern && !raw && !compiled) {
        if (editor.GetNodes().empty()) ImGui::TextWrapped("Open a graph or choose a read-only pattern above.");
        else if (live && live->State() == cyxwiz::LiveCompileState::Failed)
            ImGui::TextWrapped("Compile failed. Check the compile report in Studio or view the graph structure.");
        else ImGui::TextWrapped("Waiting for the current graph to compile. Graph structure is available while you wait.");
        if (!editor.GetNodes().empty() && ui::SecondaryButton("View graph structure")) graph_structure_ = true;
        return;
    }
    const bool sample = pattern!=nullptr, dense=filter_==Filter::Dense, architecture=filter_==Filter::Architecture;
    auto overview = sample ? PatternDiagram(*pattern,dense,architecture) :
        GraphDiagram(editor,raw ? nullptr : compiled,dense,architecture,editor.subgraphs_);
    if (sample && !pattern->needs.empty()) {
        ImGui::PushTextWrapPos(0);
        ImGui::TextColored(t.warning,"%s",pattern->needs.c_str());
        ImGui::PopTextWrapPos();
    }
    auto& roots = overview.stages;
    if (roots.empty() || (dense && std::none_of(roots.begin(),roots.end(),[](const Stage& s){return s.glyph==Glyph::Dense;}))) {
        ImGui::TextWrapped("%s",dense ? "This model has no Dense layers." : "No matching layers in this source.");
        if (ui::SecondaryButton("Show full graph")) setFilter(Filter::Full);
        return;
    }
    auto find = [](const Diagram& d,int id) -> const Stage* {
        for (const auto& s : d.stages) if (model::Contains(s,id)) return &s;
        return nullptr;
    };
    if (!sample && expanded_>=0 && editor.GetSelectedNodeId()>=0) {
        const auto* current=find(overview,editor.GetSelectedNodeId());
        if (!current || current->id!=expanded_) LeaveBlock();
    }
    const auto* owner = find(overview,expanded_);
    if (expanded_>=0 && (!owner || owner->id!=expanded_ || !owner->inside)) {
        LeaveBlock();
        owner=nullptr;
    }
    if (sample && !find(overview,example_node_)) {
        example_node_=roots.front().id;
        for (const auto& s : roots) if (s.inside) { example_node_=s.id; break; }
    }
    const auto& diagram=owner ? *owner->inside : overview;
    const auto& stages=diagram.stages;
    const int liveId=editor.GetSelectedNodeId();
    const auto* focus=find(diagram,owner ? operation_ : sample ? example_node_ : liveId);
    if (!focus && owner) focus=&stages.front();
    const int selected=focus ? focus->id : -1;
    auto pick = [&](int id) {
        if (owner) {
            operation_=id;
            if (diagram.explanation || sample || !editor.GetNodeForConfiguration(id)) return;
        }
        if (sample) example_node_=id;
        else {
            current_.page=StudioPage::Model;
            Activate(editor,inspector_page_==StudioPage::Debugger ? StudioPage::Debugger : StudioPage::Properties,id);
        }
    };
    auto expand = [&](const Stage& s) {
        expanded_=s.id;
        operation_=pressed_=-1;
        FitModel();
    };
    CameraView camera{magnification_,pan_x_,pan_y_};
    auto* storage=ImGui::GetStateStorage();
    const auto seek=ImGui::GetID("##CenterStage");
    const bool center=storage->GetBool(seek);
    storage->SetBool(seek,false);
    if (owner) {
        if (ui::SecondaryButton(ICON_FA_ARROW_LEFT " Overview")) LeaveBlock();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Collapse this block and return to the model.");
    } else if (sample) {
        if (ui::SecondaryButton(ICON_FA_ARROW_LEFT " Current model")) {
            pattern_id_.clear(); graph_structure_=false; LeaveBlock(); return;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Leave this read-only example. Studio selection is unchanged.");
    } else ImGui::TextDisabled("%zu stages / %zu routes",stages.size(),diagram.edges.size());
    if (choice(ICON_FA_EXPAND " Fit","Fit this diagram and reset panning (F).",false)) FitModel();
    if (choice(ICON_FA_MINUS,"Zoom out in this viewport.",false)) camera.Scale(1/1.15f);
    const auto percent=std::to_string(int(std::round(magnification_*100)))+"%";
    next(percent.c_str());
    ImGui::TextUnformatted(percent.c_str());
    if (choice(ICON_FA_PLUS,"Zoom in, or use the wheel over the diagram.",false)) camera.Scale(1.15f);
    if (choice(ICON_FA_CIRCLE_INFO " Inspector","Show details and follow incoming and outgoing links.",details_))
        details_=!details_;
    if (focus && focus->inside && !owner) {
        next("Expand block");
        if (ui::PrimaryButton("Expand block",true,nullptr,ui::ButtonSize::Small)) expand(*focus);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Inspect the internal structure without editing Studio.");
    }
    if (owner) {
        ImGui::TextWrapped("%s / %s  %s",owner->name.c_str(),diagram.explanation ? "Configuration preview" : "Graph members",
                           diagram.description.c_str());
    } else if (sample) ImGui::TextDisabled("Read-only pattern  /  %zu node%s  /  %zu stage%s  /  %zu visible route%s",
        pattern->template_data.nodes.size(),pattern->template_data.nodes.size()==1 ? "" : "s",
        stages.size(),stages.size()==1 ? "" : "s",diagram.edges.size(),diagram.edges.size()==1 ? "" : "s");
    else if (!focus && liveId>=0 && editor.GetNodeForConfiguration(liveId))
        ImGui::TextWrapped("%s #%d is outside this view. Choose Full graph to locate it.",
                           editor.GetNodeForConfiguration(liveId)->name.c_str(),liveId);
    const float font=ImGui::GetFontSize();
    const float row=font+8+ImGui::GetStyle().ItemSpacing.y;
    const float room=ImGui::GetContentRegionAvail().y-(sample?1:2)*row-9;
    const bool side=details_ && available>font*52 && room>row*6;
    const float minHeight=diagram.explanation && layout_!=Layout::Orbit ? std::max(102.f,font*7.f) : 74.f;
    const float height=std::max(minHeight,room-(details_ && !side ? row : 0));
    const float inspector=std::min(available*.24f,font*17);
    if (side) ImGui::BeginGroup();
    const float board=side ? available-inspector-gap : available;
    ImGui::BeginChild("##StageBoard",{std::max(board,1.f),height},ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);
    const auto picked=layout_==Layout::Orbit ?
        Orbit(diagram,selected,pressed_,yaw_,pitch_,sample,grid_,connections_,camera,height,labels_) :
        Structure(diagram,selected,pressed_,layout_==Layout::Linear,sample,grid_,connections_,labels_,camera,height,center);
    if (picked>=0) {
        pick(picked);
        if (!owner && ImGui::GetIO().MouseClickedLastCount[0]==2)
            if (const auto* s=find(diagram,picked); s && s->inside) expand(*s);
    }
    ImGui::EndChild();
    if (side) { ImGui::EndGroup(); ImGui::SameLine(); }
    auto drawDetails=[&] {
        if (!owner && !diagram.description.empty() && ImGui::TreeNode("Hidden nodes")) {
            ImGui::TextWrapped("%s",diagram.description.c_str());
            ImGui::TreePop();
        }
        if (!focus) { ImGui::TextWrapped("Select a stage to see its details and follow connected layers."); return; }
        ImGui::PushTextWrapPos(0);
        ImGui::TextColored(Tone(focus->glyph),"%s",focus->name.c_str());
        if (!focus->shape.empty()) ImGui::TextWrapped("%s",focus->shape.c_str());
        if (!focus->help.empty()) ImGui::TextWrapped("%s",focus->help.c_str());
        if (diagram.explanation) ImGui::TextDisabled("One layer / no live tensors");
        for (bool incoming : {true,false}) {
            bool shown=false;
            ImGui::PushID(incoming ? 1 : 0);
            for (const auto& e : diagram.edges) {
                if (stages[incoming ? e.to : e.from].id!=selected) continue;
                if (!shown) ImGui::SeparatorText(incoming ? "From" : "To");
                shown=true;
                const auto& other=stages[incoming ? e.from : e.to];
                ImGui::PushID(other.id);
                if (ImGui::Selectable(other.name.c_str())) {
                    pick(other.id);
                    if (magnification_>1) storage->SetBool(seek,true);
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Select %s",other.name.c_str());
                ImGui::PopID();
            }
            ImGui::PopID();
        }
        if (ImGui::CollapsingHeader("Details",ImGuiTreeNodeFlags_DefaultOpen)) {
            const auto& target=diagram.explanation ? *owner : *focus;
            if (!sample) ImGui::Text("Node #%d",target.id);
            for (const auto& [key,value] : target.params)
                if (!value.empty()) ImGui::TextWrapped("%s  %s",key.c_str(),value.c_str());
        }
        ImGui::PopTextWrapPos();
    };
    if (side) {
        if (ImGui::BeginChild("##LayerDetails",{0,height})) drawDetails();
        ImGui::EndChild();
    } else if (details_ && ImGui::CollapsingHeader("Layer details")) drawDetails();
    float needed = 0;
    for (const auto& s : stages) needed += width(Label(s, false).c_str()) + gap;
    if (!owner && needed - gap <= available) {
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (available - needed + gap)*.5f);
        for (const auto& s : stages) {
            if (&s != &stages.front()) ImGui::SameLine();
            ImGui::PushID(s.id);
            const auto tone = Tone(s.glyph);
            const auto label = Label(s, false);
            if (ui::GhostButton(label.c_str(), true, nullptr, selected == s.id, ui::ButtonSize::Small, &tone)) pick(s.id);
            if (ImGui::IsItemHovered()) LayerTip(s, sample, diagram.explanation);
            if (selected == s.id) {
                const auto end = ImGui::GetItemRectMax();
                ImGui::GetWindowDrawList()->AddLine({ImGui::GetItemRectMin().x,end.y},end,Tint(t.accent_text),2);
            }
            ImGui::PopID();
        }
        return;
    }
    const auto preview=focus ? Label(*focus,!sample && !diagram.explanation) : std::string("Find a stage...");
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##Layer",preview.c_str(),ImGuiComboFlags_HeightLarge)) {
        for (const auto& s:stages) {
            ImGui::PushID(s.id);
            if (ImGui::Selectable(Label(s,!sample && !diagram.explanation).c_str(),s.id==selected)) {
                pick(s.id);
                FitModel();
                if (layout_!=Layout::Orbit && stages.size()>8) {
                    magnification_=std::min(12.f,std::max(1.8f,stages.size()*.12f));
                    storage->SetBool(seek,true);
                }
            }
            if (ImGui::IsItemHovered()) LayerTip(s, sample, diagram.explanation);
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Find a stage by name and shape.");
}
} // namespace gui
