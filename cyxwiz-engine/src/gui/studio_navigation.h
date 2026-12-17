#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace gui {
class NodeEditor;

// Links reveal existing panels. Menu and sidebar commands still toggle them.
enum class StudioPage {
    Canvas, Outline, Model, System, Data, Properties, Info, Debugger, Training, Console, Panels
};

class StudioNavigation {
public:
    using Open = std::function<void(StudioPage)>;
    void Connect(Open open) { open_ = std::move(open); }
    void DrawCanvasLinks(NodeEditor&);
    void DrawPropertiesLinks(NodeEditor&, int node);
    void DrawDataLinks(NodeEditor&);
    void DrawOutline(NodeEditor&);
    bool DrawViewport(NodeEditor&);
    void BeginCanvas(NodeEditor&);
    void RememberCamera(float zoom, float x, float y);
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
    std::vector<Place> history_;
    Place current_;
    Place restore_;
    std::uint64_t generation_ = 0;
    bool outline_ = false;
    bool model_ = true;
    char search_[128]{};
    float yaw_ = .53f, pitch_ = .29f;
    int pressed_ = -1;
};
} // namespace gui
