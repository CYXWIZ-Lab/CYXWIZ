#include "studio_groups.h"
#include "studio_geometry.h"
#include "node_editor.h"
#include "icons.h"
#include "subgraph_presentation.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"
#include <imnodes.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

namespace gui {
namespace ui = cyxwiz::ui;
namespace {
void Hint(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(340.f);
        ImGui::TextUnformatted(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

void Label(ImDrawList* draw, ImVec2 a, ImVec2 b, float font, ImU32 ink, const char* text) {
    if (b.x <= a.x || b.y <= a.y) return;
    const ImVec4 clip(a.x, a.y, b.x, b.y);
    const float width=b.x-a.x;
    ImFont* face=ImGui::GetFont();
    const ImVec2 pos(a.x,(a.y+b.y-font)*.5f);
    const char* end=nullptr;
    face->CalcTextSizeA(font,width,0,text,nullptr,&end);
    if (end && *end && width>font*2) {
        const float ellipsis=face->CalcTextSizeA(font,FLT_MAX,0,"...").x;
        const float used=face->CalcTextSizeA(font,width-ellipsis,0,text,nullptr,&end).x;
        draw->AddText(face,font,pos,ink,text,end,0,&clip);
        draw->AddText(face,font,{a.x+used,pos.y},ink,"...",nullptr,0,&clip);
    } else {
        draw->AddText(face,font,pos,ink,text,nullptr,0,&clip);
    }
}
}

void StudioGroups::Reset() { *this = StudioGroups{}; }

void StudioGroups::Reveal(int node) {
    if (auto it = hidden_.find(node); it != hidden_.end()) folded_.erase(it->second);
}

void StudioGroups::Toggle(NodeEditor& e, int id) {
    if (folded_.erase(id)) return;
    if (!boxes_.contains(id) || boxes_.at(id).ports.ambiguous) return;
    e.ClearSelection();
    folded_.insert(id);
}

void StudioGroups::Begin(NodeEditor& e, bool over_map) {
    over_map_ = over_map;
    captured_ = false;
    wires_.clear();
    if (toggle_ >= 0) Toggle(e, std::exchange(toggle_, -1));
    Reveal(e.pending_focus_node_id_);
    for (int id : e.pending_show_nodes_) Reveal(id);
    if (dragging_ < 0) return;
    captured_ = true;
    if (!ImGui::IsMouseDown(0)) {
        EndDrag(e);
        return;
    }
    if (!ImGui::IsMouseDragging(0)) return;
    auto now = e.GridAt(ImGui::GetMousePos());
    const float dx = now.x-press_.x, dy = now.y-press_.y;
    auto move = [&](ImVec2 pos) { return ImVec2(pos.x+dx, pos.y+dy); };
    for (auto [id,p] : starts_) e.pending_positions_[id] = move(p);
    for (auto& note : e.annotations_)
        if (note_starts_.contains(note.id)) note.position = move(note_starts_.at(note.id));
}

bool StudioGroups::RejectMove(NodeEditor& e,const std::map<int,ImVec2>& original) {
    struct Move { sg::Rect before, after; bool moved; };
    std::unordered_map<int,Move> moves;
    for (const auto& c : cards_) {
        auto at=e.cached_node_positions_.find(c.id);
        if (at==e.cached_node_positions_.end()) continue;
        const auto p=at->second;
        const auto start=original.contains(c.id)?original.at(c.id):p;
        auto place=[&](ImVec2 v){auto r=c.bounds; r.x+=v.x; r.y+=v.y; return r;};
        moves[c.id]={place(start),place(p),std::abs(start.x-p.x)+std::abs(start.y-p.y)>.5f};
    }
    const auto collides=[](const auto& items) {
        for (const auto& [id,a] : items) if (a.moved)
            for (const auto& [other,b] : items) if (id!=other && sg::Intersects(a.after,b.after) &&
                !sg::Intersects(a.before,b.before)) return true;
        return false;
    };
    std::unordered_map<int,Move> frames;
    for (auto& g : groups_) {
        std::vector<sg::Rect> before,after;
        bool moved=false;
        for (int id : g.members) if (moves.contains(id)) {
            const auto& m=moves.at(id);
            before.push_back(m.before);
            after.push_back(m.after);
            moved|=m.moved;
        }
        if (!before.empty()) frames[g.id]={sg::Enclose(before,g.padding,34),sg::Enclose(after,g.padding,34),moved};
    }
    if (!collides(moves) && !collides(frames)) return false;
    for (auto [id,p] : original) if (moves.contains(id) && moves.at(id).moved)
        e.cached_node_positions_[id]=e.pending_positions_[id]=p;
    blocked_until_=ImGui::GetTime()+2.5;
    return true;
}

void StudioGroups::EndDrag(NodeEditor& e) {
    if (dragging_ < 0) return;
    const int id = std::exchange(dragging_, -1);
    auto starts = std::exchange(starts_, {});
    auto notes = std::exchange(note_starts_, {});
    if (starts.empty() || !boxes_.contains(id)) return;
    auto [node, p] = *starts.begin();
    if (!e.cached_node_positions_.contains(node)) return;
    const auto pos = e.cached_node_positions_.at(node);
    if (pos.x == p.x && pos.y == p.y) return;
    if (RejectMove(e,starts)) {
        for (auto& n : e.annotations_) if (notes.contains(n.id)) n.position = notes.at(n.id);
        return;
    }
    auto undo = e.CaptureSnapshot();
    for (auto [key, start] : starts) undo.positions[key] = start;
    for (auto& n : undo.annotations) if (notes.contains(n.id)) n.position = notes.at(n.id);
    e.PushUndoSnapshot(std::move(undo));
}

bool StudioGroups::Internal(int a, int b) const {
    return Hidden(a) && Hidden(b) && hidden_.at(a)==hidden_.at(b);
}

float StudioGroups::NoteOffset(int group) const {
    return boxes_.contains(group) ? boxes_.at(group).clearance/scale_ : 0.f;
}

float StudioGroups::RowOffset(int node) const {
    return membership_.contains(node) ? NoteOffset(membership_.at(node)) : 0.f;
}

bool StudioGroups::Proxy(int id, ImVec2& offset, ImVec2& size) const {
    if (!Hidden(id)) return false;
    const auto r = boxes_.at(hidden_.at(id)).frame;
    const auto p = anchors_.at(id);
    offset = {r.x/scale_ - p.x, r.y/scale_ - p.y};
    size = {r.w, r.h};
    return true;
}

bool StudioGroups::ExtendBounds(int id, float& x0, float& y0, float& x1, float& y1) const {
    if (!membership_.contains(id)) return false;
    const auto r = boxes_.at(membership_.at(id)).frame;
    x0 = std::min(x0,r.x/scale_);
    y0 = std::min(y0,r.y/scale_);
    x1 = std::max(x1,(r.x+r.w)/scale_);
    y1 = std::max(y1,(r.y+r.h)/scale_);
    return true;
}

bool StudioGroups::Project(int id, int from, int to, int output, int input, ImU32 color, float bend) {
    if (!Hidden(from) && !Hidden(to)) return false;
    if (Internal(from,to)) return true;
    auto socket = [&](int node, bool out) {
        if (!Hidden(node)) return ImVec2();
        auto& box = boxes_.at(hidden_.at(node));
        const auto r = box.frame;
        const auto& ports = out ? box.ports.outgoing : box.ports.incoming;
        const size_t i = std::find(ports.begin(), ports.end(), id) - ports.begin();
        const float fraction = i < ports.size() ? float(i+1)/float(ports.size()+1) : .5f;
        return ImVec2(origin_.x+r.x+(out?r.w:0),origin_.y+r.y+box.head+(r.h-box.head)*fraction);
    };
    wires_.push_back({id,output,input,socket(from,true),socket(to,false),Hidden(from),Hidden(to),color,bend});
    return true;
}

void StudioGroups::DrawLinks() const {
    auto* draw = ImGui::GetWindowDrawList();
    for (const auto& w : wires_) {
        ImNodes::DrawProjectedLink(w.id,w.output,w.input,w.start?&w.a:nullptr,w.end?&w.b:nullptr,w.color,w.bend);
        auto dot = [&](ImVec2 p) {
            draw->AddCircleFilled(p,std::clamp(5.f*scale_,2.f,7.f),w.color);
            if (!over_map_ && ImGui::IsWindowHovered() &&
                ImGui::IsMouseHoveringRect({p.x-6,p.y-6},{p.x+6,p.y+6})) {
                for (const auto& edge : edges_) if (edge.id==w.id) {
                    ImGui::SetTooltip("Link #%d    Node #%d to #%d\nOutput pin #%d to input pin #%d\nExpand to edit the connection.",
                                      w.id,edge.from,edge.to,w.output,w.input);
                    break;
                }
            }
        };
        if (w.start) dot(w.a);
        if (w.end) dot(w.b);
    }
}

void StudioGroups::DrawCaption(int id) const {
    if (!captions_.contains(id)) return;
    const auto& c = captions_.at(id);
    const auto& t = ui::CurrentTokens();
    auto* draw = ImGui::GetWindowDrawList();
    ImVec2 end(c.pos.x+c.size.x,c.pos.y+c.size.y);
    if (c.font==0) {
        const float mid=c.pos.x+c.size.x*.5f;
        draw->AddRectFilled({mid-7,c.pos.y},{mid+7,end.y},ui::ToU32(t.accent_text),1.5f);
        if (ImGui::IsMouseHoveringRect(c.pos,{end.x,end.y+4}) && ImGui::IsWindowHovered()) {
            ImGui::BeginTooltip();
            ImGui::PushTextWrapPos(320.f);
            ImGui::TextUnformatted(c.text.c_str());
            ImGui::PopTextWrapPos();
            ImGui::EndTooltip();
        }
        return;
    }
    draw->AddRectFilled(c.pos,end,ui::ToU32(t.bg_panel),4.f);
    const ImVec4 clip(c.pos.x,c.pos.y,end.x,end.y);
    draw->AddText(ImGui::GetFont(), c.font, {c.pos.x+4,c.pos.y+3}, ui::ToU32(t.text),
                  c.text.c_str(),nullptr,c.size.x-8,&clip);
    if (ImGui::IsMouseHoveringRect(c.pos,end) && ImGui::IsWindowHovered()) {
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(320.f);
        ImGui::TextUnformatted(c.text.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

void StudioGroups::Draw(NodeEditor& e, const std::vector<cyxwiz::studio_canvas::Box>& bounds,
                        cyxwiz::studio_canvas::Detail level) {
    const float z = scale_ = e.zoom_;
    const auto pan = ImNodes::EditorContextGetPanning();
    origin_ = {e.canvas_origin_.x+pan.x,e.canvas_origin_.y+pan.y};
    hidden_.clear();
    boxes_.clear();
    membership_.clear();
    anchors_.clear();
    captions_.clear();
    cards_.clear();
    groups_.clear();
    edges_.clear();
    std::unordered_map<int,sg::Rect> rects;
    rects.reserve(e.nodes_.size());
    size_t index = 0;
    const float pin = std::clamp(5.f*z,2.f,8.f)*1.5f;
    for (const auto& node : e.nodes_) {
        if (detail::IsExpandedSubgraph(node.id,e.subgraphs_)) continue;
        const auto& b = bounds[index++];
        const auto anchor = b.fixed ? ImVec2(b.Left()/z,b.Top()/z) : ImVec2(b.cx/z-32,b.cy/z-32);
        anchors_[node.id] = anchor;
        sg::Rect r{b.Left()-pin,b.Top(),b.width+2*pin,b.height};
        const bool plot = node.type==NodeType::Plot || node.type==NodeType::Dashboard;
        const bool caption = !node.description.empty();
        if (caption && b.width>34 && level==cyxwiz::studio_canvas::Detail::Overview) {
            captions_[node.id] = {{origin_.x+b.Left(),origin_.y+b.Top()+b.height+1},
                                   {b.width,3.f},0,node.description};
            r.h+=4;
        }
        if (caption && b.width > 24.f && level!=cyxwiz::studio_canvas::Detail::Overview) {
            const bool tiny = b.width<76;
            const float font = std::clamp(13.f*z,11.f,18.f);
            const auto h = tiny ? font+6 : std::min(font*3,ImGui::GetFont()->CalcTextSizeA(
                font, FLT_MAX, b.width-8, node.description.c_str()).y)+6;
            captions_[node.id] = {{origin_.x+b.Left(),origin_.y+b.Top()+b.height+4},
                                   {b.width,h},font,node.description};
            r.h += h+4;
        }
        if (plot && captions_.contains(node.id)) {
            auto& c=captions_.at(node.id);
            r.y-=c.size.y+4;
            c.pos.y=origin_.y+r.y;
        }
        rects[node.id] = r;
        // Reserve detail dimensions even when the preview is opened from a tiny overview.
        sg::Rect size = b.fixed ? sg::Rect{-9,0,b.width/z+18,b.height/z+14} : sg::Rect{-67,-62,198,190};
        if (caption) {
            size.h += 56;
            if (plot) size.y -= 56;
        }
        cards_.push_back({node.id,size,anchor.y});
    }
    for (const auto& g : e.groups_) groups_.push_back({g.id,g.node_ids,g.padding});
    for (const auto& link : e.links_) {
        if (e.subgraphs_.empty()) edges_.push_back({link.id,link.from_node,link.to_node});
        else if (const auto display = detail::DisplaySubgraphLink(link, e.nodes_, e.subgraphs_))
            edges_.push_back({display->id, display->from_node, display->to_node});
    }
    auto* draw = ImGui::GetWindowDrawList();
    const auto saved_cursor = ImGui::GetCursorScreenPos();
    const auto mouse = ImGui::GetMousePos();
    std::vector<sg::Rect> rows(groups_.size());
    for (size_t i=0; i<groups_.size(); ++i) {
        const auto& g = e.groups_[i];
        std::vector<sg::Rect> members;
        for (int id : g.node_ids) if (rects.contains(id)) members.push_back(rects.at(id));
        if (members.empty()) continue;
        auto& box = boxes_[g.id];
        box.head = std::clamp(34.f*z,19.f,42.f);
        box.body = sg::Enclose(members,std::clamp(g.padding,4.f,80.f)*z,box.head);
        rows[i]=box.body;
    }
    // Reserve the header at every zoom, including when the action strip stops shrinking.
    // Compute this before folding so the rest of the graph does not jump.
    const auto shift=sg::RowClearance(rows,std::clamp(12.f*z,3.f,14.f));
    for (size_t i=0; i<groups_.size(); ++i) {
        const auto& g=e.groups_[i];
        if (!boxes_.contains(g.id)) continue;
        auto& box=boxes_.at(g.id);
        box.clearance=shift[i];
        box.frame=box.body;
        box.frame.y+=shift[i];
        box.ports = sg::Connections(groups_[i],groups_,edges_);
        for (int id : g.node_ids) if (!rects.contains(id)) box.ports.ambiguous = true;
        if (box.ports.ambiguous) folded_.erase(g.id);
        const bool folded = folded_.contains(g.id);
        for (int id : g.node_ids) {
            membership_[id] = g.id;
            if (captions_.contains(id)) captions_[id].pos.y+=shift[i];
            if (folded) hidden_[id] = g.id;
        }
        auto& r = box.frame;
        if (folded) {
            const float w = std::min(r.w,std::clamp(360.f*z,168.f,420.f));
            const float h = box.head+std::max(32.f,10.f*(1+std::max(box.ports.incoming.size(),box.ports.outgoing.size())));
            r = {r.x+(r.w-w)*.5f,r.y+(r.h-h)*.5f,w,h};
        }
        const ImVec2 a(origin_.x+r.x,origin_.y+r.y), b(a.x+r.w,a.y+r.h);
        if (!ImGui::IsRectVisible(a,b)) continue;
        const ImVec4 tint=ui::WithAlpha(g.color,1.f);
        if (!folded) draw->AddRectFilled(a,b,ui::ToU32(ui::WithAlpha(tint,.07f)),6.f);
        const float head=box.head, hit=std::min(head,r.w*.28f);
        if (guides_ && !folded) for (int id : g.node_ids) if (rects.contains(id)) {
            auto m=rects.at(id);
            m.y+=shift[i];
            draw->AddRect({origin_.x+m.x,origin_.y+m.y},{origin_.x+m.x+m.w,origin_.y+m.y+m.h},ui::ToU32(tint));
        }
        if (over_map_) continue;
        ImGui::SetCursorScreenPos(a);
        ImGui::PushID(g.id);
        ImGui::InvisibleButton("##group_header",{r.w,folded?r.h:head});
        if (ImGui::IsItemHovered()) {
            const bool arrow = mouse.x<a.x+hit && mouse.y<a.y+head;
            const bool more = mouse.x>b.x-hit && mouse.y<a.y+head;
            captured_ = true;
            if (ImGui::IsMouseClicked(1) || (more && ImGui::IsMouseClicked(0))) menu_ = g.id;
            else if (arrow && ImGui::IsMouseClicked(0) && !box.ports.ambiguous) toggle_=g.id;
            else if (ImGui::IsMouseDoubleClicked(0)) Edit(g);
            else if (ImGui::IsMouseClicked(0) && e.GetGraphReplacementBlockReason().empty()) {
                dragging_=g.id;
                press_=e.GridAt(mouse);
                for (int id : g.node_ids) if (anchors_.contains(id)) starts_[id]=anchors_.at(id);
                for (const auto& n : e.annotations_) if (n.follow_group==g.id) note_starts_[n.id]=n.position;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
                ImGui::BeginTooltip();
                ImGui::PushTextWrapPos(340.f);
                ImGui::Text("%s    %d nodes",g.name.c_str(),int(g.node_ids.size()));
                if (!g.description.empty()) ImGui::TextUnformatted(g.description.c_str());
                ImGui::TextUnformatted(more ? "Group settings and actions" : arrow ?
                    (box.ports.ambiguous ? "Resolve missing or shared members before folding." :
                     folded ? "Expand members" : "Fold the view only. Execution and links stay intact.") :
                    "Drag to move members. Right-click for actions. Double-click for settings.");
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }
        }
        ImGui::PopID();
    }
    std::erase_if(folded_,[&](int id){return !boxes_.contains(id);});
    ImGui::SetCursorScreenPos(saved_cursor);
}

// Place text and folded bodies in a foreground node channel. Wires continue
// through the background without striking through group names or counts.
void StudioGroups::Titles(const NodeEditor& e,int active) const {
    const auto& t=ui::CurrentTokens();
    auto* draw=ImGui::GetWindowDrawList();
    const float z=scale_;
    for (const auto& g : e.groups_) {
        if (!boxes_.contains(g.id)) continue;
        const auto& box=boxes_.at(g.id);
        const auto r=box.frame;
        const bool folded=folded_.contains(g.id);
        const ImVec2 a(origin_.x+r.x,origin_.y+r.y), b(a.x+r.w,a.y+r.h);
        if (!ImGui::IsRectVisible(a,b)) continue;
        const bool live = std::find(g.node_ids.begin(),g.node_ids.end(),active)!=g.node_ids.end();
        const ImVec4 tint = ui::WithAlpha(g.color,1.f);
        const auto band = ui::Mix(t.bg_panel,tint,.29f);
        const auto ink = ui::ToU32(ui::ReadableOn(t,band));
        const float head = box.head, font = std::clamp(15.f*z,12.f,19.f);
        if (folded) draw->AddRectFilled(a,b,ui::ToU32(t.bg_panel),6.f);
        draw->AddRectFilled(a,{b.x,a.y+head},ui::ToU32(band),6.f,ImDrawFlags_RoundCornersTop);
        draw->AddRect(a,b,ui::ToU32(live?t.accent_text:ui::WithAlpha(tint,.8f)),6.f,0,live?2.5f:1.4f);
        const float hit = std::min(head,r.w*.28f);
        Label(draw,{a.x+hit*.26f,a.y},{a.x+hit,a.y+head},font,ink,
              folded ? ICON_FA_CHEVRON_RIGHT : ICON_FA_CHEVRON_DOWN);
        Label(draw,{b.x-hit*.77f,a.y},{b.x,a.y+head},font,ink,ICON_FA_ELLIPSIS);
        const std::string count = std::to_string(g.node_ids.size())+
            (folded ? " hidden" : g.node_ids.size()==1 ? " node" : " nodes");
        const float room = r.w-2*hit;
        const float tag = room>font*14 ? font*5 : 0;
        const auto& name = g.name.empty() ? "Group "+std::to_string(g.id) : g.name;
        const auto name_w = ImGui::GetFont()->CalcTextSizeA(font,FLT_MAX,0,name.c_str()).x;
        Label(draw,{a.x+hit,a.y},{b.x-hit-tag-4,a.y+head},font,ink,name.c_str());
        if (tag) Label(draw,{b.x-hit-tag,a.y},{b.x-hit,a.y+head},font*.86f,ink,count.c_str());
        const float desc_x = a.x+hit+name_w+font*1.5f;
        if (z>=.60f && b.x-hit-tag-desc_x>font*8 && !g.description.empty())
            Label(draw,{desc_x,a.y},{b.x-hit-tag-6,a.y+head},font*.88f,ink,g.description.c_str());
        if (folded) {
            auto info = std::to_string(box.ports.incoming.size())+" in    "+std::to_string(box.ports.outgoing.size())+" out";
            if (!tag) info = std::to_string(g.node_ids.size())+" hidden    "+info;
            Label(draw,{a.x+10,a.y+head},{b.x-8,b.y},font,ui::ToU32(t.text),info.c_str());
        }
    }
}

// Keep a free or attached note readable beside a folded group. This offset
// never enters the document. A drag starts from the visible position.
float StudioGroups::NoteLeft(float x,float y,float width,float height) const {
    for (int id : folded_) if (boxes_.contains(id)) {
        const auto r=boxes_.at(id).frame;
        const sg::Rect box{origin_.x+r.x,origin_.y+r.y,r.w,r.h};
        if (sg::Intersects(box,{x,y,width,height}))
            x=(x+width*.5f<box.x+box.w*.5f) ? box.x-width-10 : box.x+box.w+10;
    }
    return x;
}

void StudioGroups::Edit(const NodeGroup& g) {
    edit_ = g.id;
    std::snprintf(name_,sizeof(name_),"%s",g.name.c_str());
    std::snprintf(description_,sizeof(description_),"%s",g.description.c_str());
    color_ = g.color;
    pad_ = int(std::clamp(g.padding,4.f,80.f));
}

void StudioGroups::GroupMenu(NodeEditor& e, NodeGroup& g) {
    ImGui::TextDisabled("%s",g.name.c_str());
    ImGui::Separator();
    const bool folded = folded_.contains(g.id);
    const bool ready = boxes_.contains(g.id);
    const bool safe = ready && !boxes_.at(g.id).ports.ambiguous;
    const auto block = e.GetGraphReplacementBlockReason();
    if (ImGui::MenuItem(ICON_FA_GEAR " Group settings...")) Edit(g);
    Hint("Edit the name, description, colour and space around the cards.");
    if (ImGui::MenuItem(ICON_FA_PEN " Rename...",nullptr,false,block.empty()))
        e.BeginRename(NodeEditor::RenameTarget::Group,g.id,g.name);
    if (ImGui::MenuItem(folded ? ICON_FA_CHEVRON_DOWN " Expand group" : ICON_FA_CHEVRON_RIGHT " Collapse group",
                        nullptr,false,safe)) toggle_ = g.id;
    Hint(safe ? "Changes this view only. Expand to edit pins and internal links." :
                "Check for empty groups, shared members or expanded subgraphs.");
    const bool focus=ImGui::MenuItem(ICON_FA_EXPAND " Focus members",nullptr,false,safe);
    Hint("Expand, select the members and fit them in the canvas.");
    if (ImGui::MenuItem("Select all members",nullptr,false,safe) || focus) {
        if (focus) {
            focus_=g.id;
            focus_passes_=4;
        }
        folded_.erase(g.id);
        e.ClearSelection();
        for (int id : g.node_ids) if (e.placed_this_frame_.contains(id)) {
            ImNodes::SelectNode(id);
            e.selected_node_ids_.push_back(id);
        }
    }
    Hint("Select the cards without moving the camera.");
    const auto selected=[&](int id){
        return std::find(e.selected_node_ids_.begin(),e.selected_node_ids_.end(),id)!=e.selected_node_ids_.end();
    };
    const size_t picked=std::count_if(g.node_ids.begin(),g.node_ids.end(),selected);
    if (ImGui::MenuItem("Release selected",nullptr,false,picked>0 && picked<g.node_ids.size() && block.empty())) {
        e.SaveUndoState();
        std::erase_if(g.node_ids,selected);
    }
    Hint("Remove selected members from the group and keep their connections. Use Ungroup for all members.");
    if (ImGui::MenuItem(ICON_FA_COMMENT " Add group note...",nullptr,false,ready && block.empty())) {
        const auto r = boxes_.at(g.id).body;
        ImVec2 place(r.x/scale_,(r.y+r.h)/scale_+24);
        for (const auto& n : e.annotations_) if (n.follow_group==g.id)
            place.x=std::max(place.x,n.position.x+n.size.x+28);
        e.BeginCanvasNote(place,g.id);
    }
    Hint("Put a note below this group and move it with the header.");
    if (ImGui::BeginMenu("Members",ready)) {
        for (int id : g.node_ids) if (auto* n=e.FindNodeById(id)) {
            const auto label = n->name+"   #"+std::to_string(id);
            if (ImGui::MenuItem(label.c_str())) e.pending_focus_node_id_=id;
        }
        ImGui::EndMenu();
    }
    ImGui::Separator();
    if (ImGui::MenuItem(ICON_FA_OBJECT_UNGROUP " Ungroup",nullptr,false,block.empty())) {
        folded_.erase(g.id);
        e.DeleteGroup(g.id);
    }
    Hint("Remove the frame and keep the nodes, notes and links.");
}

// Wait for the expanded cards, then measure again at the new scale. The
// previous folded bounds and the fixed height of the footer cannot be used.
void StudioGroups::Focus(NodeEditor& e) {
    if (!focus_passes_) return;
    if (!boxes_.contains(focus_) || folded_.contains(focus_) || viewport_.h < 80.f) {
        focus_passes_=0;
        return;
    }
    const auto r=boxes_.at(focus_).frame;
    Fit(e, {(r.x + r.w*.5f)/scale_, (r.y + r.h*.5f)/scale_}, r.w/scale_, r.h/scale_);
    --focus_passes_;
}

bool StudioGroups::UpdateViewport(float width, float height, sg::Rect map, float search_height) {
    const bool changed = map_.x != map.x || map_.y != map.y || map_.w != map.w || map_.h != map.h ||
                         viewport_.w != width || viewport_.h != height || search_height_ != search_height;
    viewport_ = {0, 0, width, height};
    map_ = map;
    search_height_ = search_height;
    return changed;
}

sg::Rect StudioGroups::FitArea(float width, float height) const {
    const studio::Rect canvas{0, 0, viewport_.w, viewport_.h};
    const studio::Rect map{map_.x, map_.y, map_.x + map_.w, map_.y + map_.h};
    const auto search = studio::SearchBox(canvas, map, search_height_);
    const auto r = studio::GraphArea(canvas, map, search, width, height);
    return {r.left, r.top, r.right - r.left, r.bottom - r.top};
}

void StudioGroups::Fit(NodeEditor& e, ImVec2 centre, float width, float height) const {
    const auto r = FitArea(width, height);
    if (r.w <= 0 || r.h <= 0) return;
    e.zoom_ = cyxwiz::studio_canvas::FitZoom(r.w, r.h, width, height);
    // At minimum zoom the graph may exceed the band beside the minimap.
    // Keep the outer edges reachable when the canvas itself is large enough.
    const auto align = [](float desired, float start, float end, float extent) {
        const float inset = extent * .5f + 2.f;
        if (start + inset >= end - inset) return (start + end) * .5f;
        return std::clamp(desired, start + inset, end - inset);
    };
    const float top = studio::SearchBox({0, 0, viewport_.w, viewport_.h},
        {map_.x, map_.y, map_.x + map_.w, map_.y + map_.h}, search_height_).bottom;
    const float x = align(r.x + r.w*.5f, 0.f, viewport_.w, width * e.zoom_);
    const float y = align(r.y + r.h*.5f, top, viewport_.h, height * e.zoom_);
    ImNodes::EditorContextResetPanning({x - centre.x*e.zoom_, y - centre.y*e.zoom_});
}

void StudioGroups::Controls(NodeEditor& e, bool compact) {
    const auto note = [&]() {
        e.BeginCanvasNote(e.FindEmptyPosition({240,128}));
    };
    if (!compact) {
        const float room = ImGui::GetContentRegionAvail().x;
        if (room>360) {
            if (ui::GhostButton(ICON_FA_COMMENT " Note")) note();
            Hint("Add a canvas note near the centre. Right-click the canvas to place one at the pointer.");
            ImGui::SameLine();
            if (ui::GhostButton(ICON_FA_DIAGRAM_PROJECT " Auto Arrange")) RequestArrange();
            Hint("Preview rows based on connections. Keep members together and change only positions.");
            ImGui::SameLine();
        }
        if (ui::GhostButton(room>430 ? ICON_FA_OBJECT_GROUP " Groups" : ICON_FA_OBJECT_GROUP))
            ImGui::OpenPopup("##group_list");
        Hint("Find groups, notes and layout tools.");
        if (!ImGui::BeginPopup("##group_list")) return;
        if (ImGui::MenuItem(ICON_FA_COMMENT " Add note...")) note();
    }
    if (ImGui::MenuItem(ICON_FA_DIAGRAM_PROJECT " Auto Arrange...")) RequestArrange();
    Hint("Choose row width, compare before and after, then apply or cancel.");
    if (!compact || ImGui::BeginMenu(ICON_FA_OBJECT_GROUP " Groups and notes")) {
        if (ImGui::MenuItem("Show card bounds",nullptr,guides_)) guides_=!guides_;
        Hint("Show the measured edges of cards, pins and descriptions inside each group.");
        if (ImGui::MenuItem("Expand all groups",nullptr,false,!folded_.empty())) RevealAll();
        ImGui::Separator();
        ImGui::TextDisabled("Groups    %d",int(e.groups_.size()));
        for (auto& g : e.groups_) {
            ImGui::PushID(g.id);
            const auto name = g.name.empty() ? "Group "+std::to_string(g.id) : g.name;
            const bool opened = ImGui::BeginMenu(name.c_str());
            if (!opened && ImGui::IsItemClicked(1)) {
                menu_=g.id;
                ImGui::CloseCurrentPopup();
            }
            if (opened) {
                GroupMenu(e,g);
                ImGui::EndMenu();
            }
            ImGui::PopID();
            if (opened && e.groups_.size()!=groups_.size()) break;
        }
        if (!e.annotations_.empty()) {
            ImGui::Separator();
            ImGui::TextDisabled("Notes    %d",int(e.annotations_.size()));
            for (const auto& n : e.annotations_) {
                ImGui::PushID(n.id);
                if (ImGui::MenuItem(n.title.empty()?"Untitled note":n.title.c_str())) {
                    e.ClearSelection();
                    e.selected_annotation_id_ = n.id;
                    e.CenterViewOn({n.position.x+n.size.x*.5f,n.position.y+NoteOffset(n.follow_group)+n.size.y*.5f});
                }
                Hint("Centre on this note.");
                ImGui::PopID();
            }
        }
        if (compact) ImGui::EndMenu();
    }
    if (!compact) ImGui::EndPopup();
}

void StudioGroups::Settings(NodeEditor& e) {
    if (edit_<0) return;
    const auto it = std::find_if(e.groups_.begin(),e.groups_.end(),[&](auto& g){return g.id==edit_;});
    if (it==e.groups_.end()) { edit_=-1; return; }
    constexpr auto id = "Group settings###StudioGroupSettings";
    if (!ImGui::IsPopupOpen(id)) ImGui::OpenPopup(id);
    const auto& t = ui::CurrentTokens();
    ImGui::SetNextWindowSizeConstraints({456,0},{580,FLT_MAX});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,{t.space_xl,t.space_lg});
    bool keep=true;
    const bool open=ImGui::BeginPopupModal(id,&keep,ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PopStyleVar();
    if (open) {
        ImGui::TextDisabled("%d nodes    Visual group",int(it->node_ids.size()));
        if (boxes_.contains(it->id)) {
            const auto& ports=boxes_.at(it->id).ports;
            ImGui::TextDisabled("%d incoming links    %d outgoing links",int(ports.incoming.size()),int(ports.outgoing.size()));
        }
        ui::FieldLabel("Name");
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(-FLT_MIN);
        ImGui::InputText("##name",name_,sizeof(name_));
        ImGui::TextDisabled("Studio Debugger uses this name in the layer list.");
        ui::FieldLabel("Description");
        ImGui::InputTextMultiline("##summary",description_,sizeof(description_),{-FLT_MIN,88});
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
            ImGui::BeginTooltip();
            ImGui::PushTextWrapPos(360.f);
            ImGui::TextUnformatted(description_[0] ? description_ : "Shown in the header when space allows.");
            ImGui::PopTextWrapPos();
            ImGui::EndTooltip();
        }
        ui::FieldLabel("Colour");
        for (int i=0;i<12;++i) {
            if (i) ImGui::SameLine(0,6);
            ImGui::PushID(i);
            auto c=t.node[i];
            if (ImGui::ColorButton("##tint",c,ImGuiColorEditFlags_NoTooltip,{26,26})) {
                c.w=color_.w;
                color_=c;
            }
            if (ui::ToU32(ui::WithAlpha(color_,1))==ui::ToU32(ui::WithAlpha(c,1)))
                ImGui::GetWindowDrawList()->AddRect(ImGui::GetItemRectMin(),ImGui::GetItemRectMax(),ui::ToU32(t.text),4,0,2);
            Hint("Use this theme colour for the header and outline.");
            ImGui::PopID();
        }
        ui::FieldLabel("Padding");
        ui::NumberField("##pad",&pad_,4,80,2,110.f,"Space around the measured cards in graph units.");
        ImGui::SameLine();
        ImGui::TextDisabled("graph units");
        const auto block=e.GetGraphReplacementBlockReason();
        if (!block.empty()) ImGui::TextWrapped("%s",block.c_str());
        ImGui::Spacing();
        const bool valid = std::string_view(name_).find_first_not_of(" \t\r\n")!=std::string_view::npos;
        if (ui::PrimaryButton("Save",valid && block.empty(),valid ? block.c_str() : "Enter a group name.")) {
            if (it->name!=name_ || it->description!=description_ || it->padding!=pad_ ||
                ui::ToU32(it->color)!=ui::ToU32(color_)) {
                e.SaveUndoState();
                it->name=name_;
                it->description=description_;
                it->color=color_;
                it->padding=float(pad_);
            }
            keep=false;
        }
        ImGui::SameLine();
        if (ui::SecondaryButton("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape)) keep=false;
        if (!keep) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (!keep) edit_=-1;
}

void StudioGroups::Dialogs(NodeEditor& e) {
    if (menu_>=0) {
        selected_=std::exchange(menu_,-1);
        ImGui::OpenPopup("##group_actions");
    }
    if (ImGui::BeginPopup("##group_actions")) {
        for (auto& g : e.groups_) if (g.id==selected_) {
            GroupMenu(e,g);
            break;
        }
        ImGui::EndPopup();
    }
    Settings(e);
    Preview(e);
    if (ImGui::GetTime()<blocked_until_) {
        const auto& t=ui::CurrentTokens();
        const ImVec2 a(e.canvas_origin_.x+12,e.canvas_origin_.y+12);
        constexpr auto message="Move cancelled. Leave space between cards and groups.";
        auto* d=ImGui::GetWindowDrawList();
        d->AddRectFilled(a,{a.x+ImGui::CalcTextSize(message).x+20,a.y+32},ui::ToU32(t.bg_panel),5);
        d->AddText({a.x+10,a.y+7},ui::ToU32(t.caution),message);
    }
}

void StudioGroups::Calculate(NodeEditor& e) {
    std::vector<sg::Note> notes;
    for (const auto& n : e.annotations_)
        notes.push_back({n.id,n.follow_group,n.size.x,n.is_minimized?24.f:n.size.y});
    const auto area = FitArea(viewport_.w, viewport_.h);
    plan_ = sg::Arrange(cards_,groups_,edges_,notes,wrap_,area.w,area.h);
    if (cards_.size()!=e.nodes_.size()) plan_.reason="Close expanded subgraphs before arranging.";
    if (!e.frames_.empty()) plan_.reason="Auto Arrange cannot move fixed frames. Use Grid or arrange the nodes manually.";
    if (const auto block=e.GetGraphReplacementBlockReason(); !block.empty()) plan_.reason=block;
}

void StudioGroups::Preview(NodeEditor& e) {
    constexpr auto id = "Auto Arrange###StudioArrange";
    if (arrange_) {
        arrange_=false;
        before_=false;
        Calculate(e);
        ImGui::OpenPopup(id);
    }
    if (!ImGui::IsPopupOpen(id)) return;
    const auto& t=ui::CurrentTokens();
    const auto work=ImGui::GetWindowViewport()->WorkSize;
    ImGui::SetNextWindowSize({std::min(960.f,work.x*.92f),std::min(640.f,work.y*.88f)});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,{t.space_xl,t.space_lg});
    bool keep=true;
    const bool open=ImGui::BeginPopupModal(id,&keep,ImGuiWindowFlags_NoResize);
    ImGui::PopStyleVar();
    if (!open) return;
    ImGui::TextWrapped("Arrange by connections. Branches stay together and groups can extend past the row target.");
    ImGui::Spacing();
    constexpr int widths[] = {0,6,10,14};
    for (int w : widths) {
        if (w) ImGui::SameLine();
        const auto label = w ? std::to_string(w)+" columns" : std::string("Auto width");
        if (ui::GhostButton(label.c_str(),true,nullptr,w==wrap_)) {
            wrap_=w;
            Calculate(e);
        }
        Hint(w ? "Target number of connected columns per row." : "Choose a row width that fits this canvas.");
    }
    if (ImGui::GetContentRegionAvail().x>640) ImGui::SameLine(ImGui::GetContentRegionMax().x-154);
    if (ui::GhostButton("Before",true,nullptr,before_)) before_=true;
    ImGui::SameLine();
    if (ui::GhostButton("Preview",true,nullptr,!before_)) before_=false;
    const bool allowed=plan_.reason.empty() && e.GetGraphReplacementBlockReason().empty();
    if (!allowed) ImGui::TextWrapped("%s",plan_.reason.empty() ? "Wait for the current operation to finish." : plan_.reason.c_str());
    else {
        ImGui::TextDisabled("%d nodes    %d links    %d groups    %d notes    %d proposed rows",
            int(cards_.size()),int(edges_.size()),int(groups_.size()),int(plan_.notes.size()),plan_.rows);
        const auto a=ImGui::GetCursorScreenPos();
        const auto avail=ImGui::GetContentRegionAvail();
        const ImVec2 area(avail.x,std::max(100.f,avail.y-76));
        auto* d=ImGui::GetWindowDrawList();
        d->AddRectFilled(a,{a.x+area.x,a.y+area.y},ui::ToU32(ui::Mix(t.bg_panel,t.text,.04f)),6);
        ImGui::Dummy(area);
        std::unordered_map<int,sg::Rect> blocks;
        std::vector<sg::Rect> all,notes;
        for (size_t i=0; i<cards_.size(); ++i) {
            const auto& c=cards_[i];
            const auto p=before_ ? anchors_.at(c.id) : ImVec2(plan_.cards[i].x,plan_.cards[i].y);
            auto r=c.bounds;
            r.x+=p.x;
            r.y+=p.y;
            blocks[c.id]=r;
            all.push_back(r);
        }
        for (const auto& n : e.annotations_) {
            auto p=n.position;
            if (!before_) for (const auto& v : plan_.notes) if (v.id==n.id) p={v.x,v.y};
            notes.push_back({p.x,p.y,n.size.x,n.is_minimized?24.f:n.size.y});
            all.push_back(notes.back());
        }
        std::vector<sg::Rect> frames;
        for (const auto& g : groups_) {
            std::vector<sg::Rect> inside;
            for (int member : g.members) if (blocks.contains(member)) inside.push_back(blocks.at(member));
            frames.push_back(sg::Enclose(inside,g.padding,34));
            all.push_back(frames.back());
        }
        const auto world=sg::Enclose(all,0,0);
        const float k=std::min((area.x-36)/std::max(1.f,world.w),(area.y-36)/std::max(1.f,world.h));
        auto pt=[&](float x,float y){return ImVec2(a.x+area.x*.5f+(x-world.x-world.w*.5f)*k,
                                                  a.y+area.y*.5f+(y-world.y-world.h*.5f)*k);};
        for (size_t i=0;i<frames.size();++i) {
            auto r=frames[i];
            auto tint=e.groups_[i].color;
            d->AddRectFilled(pt(r.x,r.y),pt(r.x+r.w,r.y+r.h),ui::ToU32(ui::WithAlpha(tint,.15f)),3);
            d->AddRect(pt(r.x,r.y),pt(r.x+r.w,r.y+r.h),ui::ToU32(ui::WithAlpha(tint,.88f)),3);
        }
        for (auto edge : edges_) if (blocks.contains(edge.from) && blocks.contains(edge.to)) {
            auto s=blocks.at(edge.from), v=blocks.at(edge.to);
            const auto x=pt(s.x+s.w,s.y+s.h*.5f), y=pt(v.x,v.y+v.h*.5f);
            const float bend=std::min(65.f,std::abs(y.x-x.x)*.5f);
            d->AddBezierCubic(x,{x.x+bend,x.y},{y.x-bend,y.y},y,ui::ToU32(t.text_dim),1);
        }
        for (const auto& [key,r] : blocks) {
            const auto left=pt(r.x,r.y),right=pt(r.x+r.w,r.y+r.h);
            d->AddRectFilled(left,right,ui::ToU32(t.accent_text),2);
            if (ImGui::IsMouseHoveringRect(left,right)) if (auto* n=e.FindNodeById(key))
                ImGui::SetTooltip("%s    #%d",n->name.c_str(),key);
        }
        for (auto n : notes) d->AddRectFilled(pt(n.x,n.y),pt(n.x+n.w,n.y+n.h),ui::ToU32(t.caution),2);
    }
    ImGui::Spacing();
    if (ui::PrimaryButton("Apply",allowed && !before_,before_?"Switch to Preview first.":plan_.reason.c_str())) {
        GraphSnapshot undo{};
        undo.positions = e.cached_node_positions_;
        for (const auto& [node_id, pos] : e.pending_positions_) undo.positions[node_id] = pos;
        undo.annotations = e.annotations_;
        undo.layout_zoom = e.zoom_;
        undo.layout_pan=ImNodes::EditorContextGetPanning();
        e.PushUndoSnapshot(std::move(undo));
        for (const auto& p : plan_.cards) e.cached_node_positions_[p.id]=e.pending_positions_[p.id]={p.x,p.y};
        e.pending_positions_frames_=2;
        fit_next_=true;
        for (auto& n : e.annotations_) for (const auto& p : plan_.notes)
            if (n.id==p.id) n.position={p.x,p.y};
        Fit(e, {plan_.width*.5f, plan_.height*.5f}, plan_.width, plan_.height);
        keep=false;
    }
    ImGui::SameLine();
    if (ui::SecondaryButton("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape)) keep=false;
    ImGui::SameLine();
    ImGui::TextDisabled("Undo restores positions and the previous view.");
    if (!keep) {
        ImGui::CloseCurrentPopup();
        plan_={};
    }
    ImGui::EndPopup();
}
} // namespace gui
