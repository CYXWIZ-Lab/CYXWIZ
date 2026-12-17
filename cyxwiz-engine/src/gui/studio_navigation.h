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
    bool Narrow() const { return narrow_; }
    bool TakeFit();
    void DrawCanvasLinks(NodeEditor&);
    void DrawPropertiesLinks(NodeEditor&, int node);
    void DrawDataLinks(NodeEditor&);
    void DrawOutline(NodeEditor&);
    bool DrawViewport(NodeEditor&);
    void BeginCanvas(NodeEditor&);
    void RememberCamera(float zoom, float x, float y);
    void RememberPlace(NodeEditor&, StudioPage source);
    void Activate(NodeEditor&, StudioPage, int id = -1);

private:
    struct Place {
        StudioPage page = StudioPage::Canvas;
        int id = -1;
        int type = -1;
        std::string extension;
        float zoom = 0, x = 0, y = 0;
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
    bool narrow_ = false, fit_requested_ = false;
    Place wide_camera_;
    std::vector<Place> history_;
    Place current_;
    Place restore_;
    std::uint64_t generation_ = 0;
    bool outline_ = true;
    bool model_ = true;
    char search_[128]{};
    float yaw_ = .53f, pitch_ = .29f;
    int pressed_ = -1;
};
} // namespace gui
