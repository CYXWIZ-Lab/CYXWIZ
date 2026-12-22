#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace gui {
class NodeEditor;
struct MLNode;

// Links reveal existing panels. Menu and sidebar commands still toggle them.
enum class StudioPage {
    Canvas, Outline, Model, System, Data, Properties, Info, Debugger, Training, Console, Panels
};

class StudioNavigation {
public:
    using Open = std::function<void(StudioPage)>;
    void Connect(Open open) { open_ = std::move(open); }
    using Inspector = std::function<void(StudioPage, const MLNode&, bool)>;
    void ConnectInspector(Inspector draw) { inspector_ = std::move(draw); }
    void FocusInspector(StudioPage page);
    StudioPage InspectorPage() const { return inspector_page_; }
    bool DrawInspector(NodeEditor&, const MLNode&);
    void DrawViewControls(NodeEditor&);
    bool TakeFit();
    void DrawCanvasLinks(NodeEditor&);
    void DrawPropertiesLinks(NodeEditor&, int node);
    void DrawDataLinks(NodeEditor&);
    void DrawOutline(NodeEditor&);
    void PrepareViewport();
    bool DrawViewport(NodeEditor&);
    bool BeginCanvas(NodeEditor&, float width, float height);
    void RememberCamera(float zoom, float x, float y, float width, float height, bool fitted);
    void RememberPlace(NodeEditor&, StudioPage source);
    void Activate(NodeEditor&, StudioPage, int id = -1);

private:
    struct Place {
        StudioPage page = StudioPage::Canvas;
        int id = -1;
        int type = -1;
        std::string extension;
        float zoom = 0, x = 0, y = 0;
        float width = 0, height = 0;
        bool fitted = false;
        float yaw = .53f, pitch = .29f;
    };
    void Sync(NodeEditor&);
    void Back(NodeEditor&);
    void OpenPlace(NodeEditor&, StudioPage, int id, bool restore);
    void DrawBar(NodeEditor&, StudioPage, int id);
    void DrawModel(NodeEditor&);
    Open open_;
    Inspector inspector_;
    StudioPage inspector_page_ = StudioPage::Properties;
    bool inspector_focus_ = false;
    int inspector_node_ = -1;
    double focus_time_ = -1;
    bool fit_requested_ = false;
    std::vector<Place> history_;
    Place current_;
    Place restore_;
    std::uint64_t generation_ = 0;
    bool outline_ = true;
    bool model_ = true;
    unsigned int viewport_home_ = 0, viewport_target_ = 0;
    char search_[128]{};
    float yaw_ = .53f, pitch_ = .29f;
    int pressed_ = -1;
    // The model view is per workspace. Pattern previews never select live graph IDs.
    enum class Layout { Structure, Orbit, Linear };
    enum class Filter { Architecture, Full, Dense };
    Layout layout_ = Layout::Structure;
    Filter filter_ = Filter::Architecture;
    bool connections_ = true, grid_ = true, labels_ = true, details_ = true;
    std::string pattern_id_;
    bool graph_structure_ = false;
    int example_node_ = -1;
    int expanded_ = -1, operation_ = -1;
    float magnification_ = 1.f, pan_x_ = 0, pan_y_ = 0;
    void FitModel() { magnification_ = 1.f; pan_x_ = pan_y_ = 0; }
    void LeaveBlock() { expanded_ = operation_ = pressed_ = -1; FitModel(); }
};
} // namespace gui
