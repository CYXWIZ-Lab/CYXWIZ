#pragma once

#include "../../core/extension_node_presentation.h"
#include <map>
#include <optional>
#include <string>
#include "../panel.h"
#include "../../core/node_metadata.h"
#include "node_info_explainer.h"
#include <imgui.h>
#include <functional>

namespace gui {
struct MLNode;
}

namespace cyxwiz {

/**
 * NodeInfoPanel - Context-sensitive documentation panel for nodes
 * 
 * Displays detailed information about the currently selected/hovered node:
 * - Node name and category
 * - Brief and detailed description
 * - Input/output ports with types
 * - Parameters with defaults
 * - Example usage
 * - "View Full Docs" link
 * 
 * Updates automatically when:
 * - Node is hovered in Node Browser
 * - Node is selected in Node Editor canvas
 */
class NodeInfoPanel : public Panel {
public:
    NodeInfoPanel();
    ~NodeInfoPanel() override = default;

    void Render() override;
    void RenderBody(const gui::MLNode* instance = nullptr);
    const char* GetIcon() const override;

    /**
     * Set the node to display info for
     * @param type The node type to display (Unknown to clear)
     */
    void SetSelectedNode(NodeType type);

    /**
     * Hover preview: shown only while the pointer stays on a node (call it
     * every frame while hovering). Without it the pinned node is shown.
     */
    void PreviewNode(NodeType type);

    /**
     * Extension nodes (TOFIX125) share one NodeType; they are identified by
     * their type id "<provider_id>:<TypeName>".
     */
    void SetSelectedExtension(const std::string& type_id);
    void PreviewExtension(const std::string& type_id);

    /**
     * A node selected on the canvas: shown like a click in the Nodes panel,
     * and cleared by CanvasNodeRemoved when that node is gone (deleted,
     * undone). A click in the Nodes panel since then is kept.
     */
    // `node_id`: the canvas node, read each frame through the node lookup so
    // its parameters and "How it works" follow Properties edits (TOFIX249).
    void ShowCanvasNode(NodeType type, int node_id = -1);
    void ShowCanvasExtension(const std::string& type_id);
    void CanvasNodeRemoved();
    // Finds a canvas node by id (nullptr when it is gone).
    void SetNodeLookup(std::function<const gui::MLNode*(int)> lookup) { node_lookup_ = std::move(lookup); }

    /**
     * Clear the current selection (show placeholder)
     */
    void ClearSelection();

    /**
     * Get the currently displayed node type
     */
    NodeType GetSelectedNode() const { return selected_type_; }

    /**
     * Check if a node is currently selected
     */
    bool HasSelection() const { return selected_type_ != NodeType::Unknown; }

private:
    // Render sections
    void RenderHeader();
    void RenderSupport();
    void RenderPorts();
    void RenderParameters();
    void RenderExamples();
    void RenderPlaceholder();

    // Get color for pin type
    ImU32 GetPinTypeColor(PinType type) const;

    // Pinned node (clicked) and the node being displayed this frame.
    NodeType selected_type_ = NodeType::Unknown;
    const NodeMetadata* pinned_metadata_ = nullptr;
    const NodeMetadata* metadata_ = nullptr;
    // Hover preview, valid while PreviewNode is called each frame.
    NodeType preview_type_ = NodeType::Unknown;
    const NodeMetadata* preview_metadata_ = nullptr;
    int preview_frame_ = -10;

    // Extension nodes: copies taken when selected, so an unloaded plugin
    // leaves nothing dangling.
    struct ExtensionView {
        std::string type_id;
        NodeMetadata metadata;
        ExtensionInfoFacts facts;
    };
    static std::optional<ExtensionView> BuildExtensionView(const std::string& type_id);
    void RenderProvidedBy();
    std::optional<ExtensionView> pinned_extension_;
    std::optional<ExtensionView> preview_extension_;
    int preview_extension_frame_ = -10;
    const ExtensionInfoFacts* facts_ = nullptr;  // this frame's, when an extension node is shown
    bool from_canvas_ = false;  // the pinned node is a canvas node's

    // The canvas node shown (TOFIX249): its values over the type's defaults,
    // rebuilt each frame; null values_ = no node (a hover or a Nodes panel
    // click), so parameters show their defaults and How it works an example.
    int canvas_node_id_ = -1;
    std::function<const gui::MLNode*(int)> node_lookup_;
    const std::map<std::string, std::string>* values_ = nullptr;
    std::map<std::string, std::string> node_values_;
    void RenderMore();
    bool more_open_ = false;        // "More about this node": closed (owner 2026-12-06)
    bool how_open_ = true;          // "How it works"
    NodeInfoExplainer explainer_;
};

} // namespace cyxwiz
