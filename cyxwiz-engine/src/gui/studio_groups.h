#pragma once
#include "../core/studio_groups_presentation.h"
#include "../core/studio_canvas_layout.h"
#include <imgui.h>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace gui {
class NodeEditor;
struct NodeGroup;
namespace sg = cyxwiz::studio_groups;
class StudioGroups {
public:
    void Reset();
    void Begin(NodeEditor& e, bool over_map);
    void Controls(NodeEditor& e, bool compact);
    void Edit(const NodeGroup& g);
    void RequestArrange() { arrange_ = true; }
    void Draw(NodeEditor& e, const std::vector<cyxwiz::studio_canvas::Box>& boxes,
              cyxwiz::studio_canvas::Detail level);
    void Titles(const NodeEditor& e, int active) const;
    // Transient geometry of a note pressed beside a group. The document
    // keeps just the note's position and size, independent of the view.
    struct NoteResize {
        sg::NoteHandle handle;
        ImVec2 original_size;
    } note_resize;
    float NoteLeft(float x,float y,float width,float height) const;
    bool TakeFit() { const bool fit=fit_next_; fit_next_=false; return fit; }
    float RowOffset(int id) const;
    float NoteOffset(int group) const;
    bool Proxy(int id, ImVec2& offset, ImVec2& size) const;
    bool Project(int id, int from, int to, int output, int input, ImU32 color, float bend);
    void DrawLinks() const;
    void Dialogs(NodeEditor& e);
    void Focus(NodeEditor& e);
    bool UpdateViewport(float width, float height, sg::Rect map, float search_height);
    float GraphHeight() const { return viewport_.h; }
    void Fit(NodeEditor& e, ImVec2 centre, float width, float height) const;
    bool Captured() const { return captured_; }
    bool Hidden(int id) const { return hidden_.contains(id); }
    bool HasGroup(int id) const { return membership_.contains(id); }
    bool Internal(int a, int b) const;
    void Reveal(int node);
    void RevealAll() { folded_.clear(); }
    void EndDrag(NodeEditor& e);
    bool RejectMove(NodeEditor& e, const std::map<int, ImVec2>& original);
    void DrawCaption(int id) const;
    bool ExtendBounds(int id, float& x0, float& y0, float& x1, float& y1) const;
private:
    sg::Rect FitArea(float width, float height) const;
    sg::Rect viewport_{}, map_{};
    float search_height_ = 0;
    struct Box {
        sg::Rect frame, body;
        float head = 0, clearance = 0;
        sg::Boundary ports;
    };
    struct Caption { ImVec2 pos, size; float font; std::string text; };
    struct Wire { int id, output, input; ImVec2 a,b; bool start,end; ImU32 color; float bend; };
    std::unordered_set<int> folded_;
    std::unordered_map<int,int> hidden_, membership_;
    std::unordered_map<int,Box> boxes_;
    std::unordered_map<int,ImVec2> anchors_;
    std::unordered_map<int,Caption> captions_;
    std::vector<Wire> wires_;
    std::vector<sg::Card> cards_;
    std::vector<sg::Group> groups_;
    std::vector<sg::Edge> edges_;
    ImVec2 origin_{};
    float scale_ = 1;
    bool over_map_ = false, captured_ = false, guides_ = false;
    int menu_ = -1, edit_ = -1, toggle_ = -1, dragging_ = -1, selected_ = -1;
    int focus_=-1, focus_passes_=0;
    ImVec2 press_{};
    double blocked_until_ = 0;
    std::map<int, ImVec2> starts_, note_starts_;
    char name_[256]{}, description_[4096]{};
    ImVec4 color_{};
    int pad_=20;
    bool arrange_=false, before_=false, fit_next_=false;
    int wrap_=0;
    sg::Plan plan_;
    void Toggle(NodeEditor& e, int id);
    void GroupMenu(NodeEditor& e, NodeGroup& g);
    void Settings(NodeEditor& e);
    void Preview(NodeEditor& e);
    void Calculate(NodeEditor& e);
};
} // namespace gui
