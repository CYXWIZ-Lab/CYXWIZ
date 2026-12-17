// node_editor_add_search.cpp
// Node add search functionality - allows users to quickly find and add nodes via search box

#include "node_editor.h"
#include "icons.h"
#include "../core/node_metadata.h"
#include "../core/node_metadata_registry.h"
#include "../core/node_palette.h"
#include "../core/extension_node_registry.h"
#include "../core/extension_node_presentation.h"
#include "separate_windows.h"
#include "studio_geometry.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include <imgui.h>
#include <spdlog/spdlog.h>
#include <imnodes.h>
#include <algorithm>
#include <cctype>

namespace gui {

namespace {

// The OpenCV image steps (TOFIX178 1.3f) are done once with the images.
bool DoneOnceWithImages(NodeType type) {
    switch (type) {
        case NodeType::ImageContrast:
        case NodeType::ImageDenoise:
        case NodeType::ImageSharpen:
        case NodeType::ImageEdges:
        case NodeType::ImageSmooth:
        case NodeType::ImageWarp:
        case NodeType::ImagePyramid:
        case NodeType::ImageFilter:
        case NodeType::ImageGabor:
            return true;
        default:
            return false;
    }
}

const cyxwiz::SupportAxisDefinition* FindSupportAxis(
    const cyxwiz::NodeMetadata* metadata,
    const char* axis_name) {
    if (!metadata) return nullptr;
    auto it = std::find_if(
        metadata->support_axes.begin(),
        metadata->support_axes.end(),
        [axis_name](const cyxwiz::SupportAxisDefinition& axis) {
            return axis.name == axis_name;
        });
    return it != metadata->support_axes.end() ? &*it : nullptr;
}

std::string FirstSupportBlockReason(const cyxwiz::NodeMetadata* metadata) {
    if (!metadata) return {};

    if (const auto* support_state = FindSupportAxis(metadata, "Support State")) {
        if (!support_state->reason.empty() &&
            (!support_state->supported || support_state->value == "blocked")) {
            return support_state->reason;
        }
    }

    for (const auto& axis : metadata->support_axes) {
        if (!axis.supported && !axis.reason.empty()) {
            return axis.name + ": " + axis.reason;
        }
    }

    return metadata != nullptr && cyxwiz::IsNodeSupportBlocked(*metadata)
        ? std::string("Blocked by central support metadata")
        : std::string();
}

} // namespace

// Fuzzy match algorithm - returns a score (higher is better match, 0 = no match)
// Inspired by fzf/sublime text matching
int NodeEditor::FuzzyMatch(const std::string& pattern, const std::string& str) {
    if (pattern.empty()) return 1;  // Empty pattern matches everything
    if (str.empty()) return 0;

    // Convert both to lowercase for case-insensitive matching
    std::string pattern_lower, str_lower;
    pattern_lower.reserve(pattern.size());
    str_lower.reserve(str.size());

    for (char c : pattern) pattern_lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (char c : str) str_lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    int score = 0;
    size_t pattern_idx = 0;
    size_t last_match_idx = 0;
    bool consecutive = true;

    for (size_t i = 0; i < str_lower.size() && pattern_idx < pattern_lower.size(); ++i) {
        if (str_lower[i] == pattern_lower[pattern_idx]) {
            // Character matched
            score += 10;  // Base score for match

            // Bonus for consecutive matches
            if (consecutive && i == last_match_idx + 1) {
                score += 15;
            }

            // Bonus for matching at start of word (after space, underscore, or at beginning)
            if (i == 0 || str_lower[i-1] == ' ' || str_lower[i-1] == '_' || str_lower[i-1] == '/') {
                score += 20;
            }

            // Bonus for matching uppercase in original (CamelCase)
            if (i < str.size() && std::isupper(static_cast<unsigned char>(str[i]))) {
                score += 10;
            }

            last_match_idx = i;
            consecutive = true;
            pattern_idx++;
        } else {
            consecutive = false;
        }
    }

    // All pattern characters must be found
    if (pattern_idx < pattern_lower.size()) {
        return 0;  // No match
    }

    // Bonus for shorter strings (more relevant)
    score += static_cast<int>(100 - std::min(str.size(), size_t(100)));

    // Bonus for exact substring match
    if (str_lower.find(pattern_lower) != std::string::npos) {
        score += 50;
    }

    return score;
}

// Initialize the searchable nodes list with all available node types.
//
// As of 2026-04-17 this reads from `NodeMetadataRegistry` instead of a
// hand-coded list of ~300 addNode() calls — the registry is now the
// single source of truth for which nodes exist (see
// docs/plans/node_registration_unification.md). The old hand-coded
// list drifted from the browser (BarChart shipped but was invisible
// in the Nodes panel) and was the direct cause of the "registered in
// two of three places" bug class.
//
// Extension nodes (plugins) are registered at run time in
// ExtensionNodeRegistry, which doesn't flow through NodeMetadataRegistry.
void NodeEditor::InitializeSearchableNodes() {
    const uint64_t extension_generation = cyxwiz::ExtensionNodeRegistry::Instance().Generation();
    if (searchable_nodes_initialized_ &&
        searchable_nodes_extension_generation_ == extension_generation) {
        return;
    }
    searchable_nodes_extension_generation_ = extension_generation;

    all_searchable_nodes_.clear();

    auto join_keywords = [](const std::vector<std::string>& kws) {
        std::string out;
        for (size_t i = 0; i < kws.size(); ++i) {
            if (i) out.push_back(' ');
            out += kws[i];
        }
        return out;
    };

    // `cyxwiz::NodeImplementationStatus` (from node_metadata.h) and
    // `gui::NodeImplementationStatus` (from node_editor.h's SearchableNode)
    // are two parallel enums with overlapping values. Map across so the
    // search UI's click-handler can short-circuit on Template.
    auto to_gui_status = [](cyxwiz::NodeImplementationStatus s) {
        switch (s) {
            case cyxwiz::NodeImplementationStatus::Template:
                return NodeImplementationStatus::Template;
            case cyxwiz::NodeImplementationStatus::Deprecated:
                return NodeImplementationStatus::Deprecated;
            case cyxwiz::NodeImplementationStatus::External:
                // External plugins don't have a gui:: equivalent — treat as
                // Implemented so the click-handler doesn't block them. The
                // search UI has no "External" badge yet.
                return NodeImplementationStatus::Implemented;
            case cyxwiz::NodeImplementationStatus::Implemented:
            default:
                return NodeImplementationStatus::Implemented;
        }
    };

    auto& reg = cyxwiz::NodeMetadataRegistry::Instance();
    if (!reg.IsInitialized()) reg.Initialize();

    // Walk the registry directly so this surface cannot omit a category or
    // maintain a second node-type list. Templates stay visible but are
    // disabled by the click handler below.
    for (const auto* meta : reg.GetAllMetadata()) {
        if (!meta) continue;
        const auto placed = cyxwiz::palette::PlaceNode(*meta);
        if (placed.place == cyxwiz::palette::Place::Hidden) continue;
        SearchableNode node;
        node.advanced_group = placed.advanced_group;
        node.cant_run = placed.place == cyxwiz::palette::Place::CantRun;
        node.type = meta->type;
        node.name = meta->name;
        node.category = cyxwiz::GetCategoryDisplayName(meta->category);
        node.keywords = join_keywords(meta->keywords);
        node.status = to_gui_status(meta->status);
        node.description = meta->brief_description;
        node.tooltip = meta->help_text;
        node.support_blocked = cyxwiz::IsNodeSupportBlocked(*meta);
        if (const auto* support_state = FindSupportAxis(meta, "Support State")) {
            node.support_state = support_state->value;
        }
        node.support_reason = FirstSupportBlockReason(meta);
        if (!meta->made_by.empty()) {
            // Made another way (a Subgraph from grouping): listed, not added.
            node.support_blocked = true;
            node.support_reason = meta->made_by;
        }
        if (node.support_blocked && !node.support_reason.empty()) {
            node.tooltip = node.support_reason;
        }
        all_searchable_nodes_.push_back(std::move(node));
    }


    // Plugin-provided nodes
    try {
        const auto palette =
            cyxwiz::BuildExtensionPalette(cyxwiz::ExtensionNodeRegistry::Instance().All());
        for (const auto& entry : palette) {
            SearchableNode sn;
            sn.type = NodeType::PluginCustom;
            sn.name = entry.name;
            sn.category = entry.category_label;
            sn.keywords = entry.keywords;
            sn.description = entry.description;
            sn.tooltip = entry.pins_summary;
            sn.extension_type_id = entry.type_id;
            all_searchable_nodes_.push_back(std::move(sn));
        }
    } catch (const std::exception& e) {
        spdlog::warn("Failed to load plugin nodes into search: {}", e.what());
    } catch (...) {
        spdlog::warn("Unknown error loading plugin nodes into search");
    }

    searchable_nodes_initialized_ = true;
}

// Update filtered results based on current search query
void NodeEditor::UpdateNodeAddSearchResults() {
    filtered_nodes_.clear();
    node_add_search_.cant_run_matches = 0;

    std::string query(node_add_search_.search_buffer);

    // If query is empty, show all nodes
    if (query.empty()) {
        for (auto& node : all_searchable_nodes_) {
            if (!node.cant_run) filtered_nodes_.push_back({100, &node});  // Default score
        }
    } else {
        // Score each node
        for (auto& node : all_searchable_nodes_) {
            // Match against name, category, and keywords
            int name_score = FuzzyMatch(query, node.name);
            int category_score = FuzzyMatch(query, node.category) / 2;  // Lower weight for category
            int keyword_score = FuzzyMatch(query, node.keywords) / 2;   // Lower weight for keywords

            int total_score = std::max({name_score, category_score, keyword_score});

            if (total_score > 0) {
                filtered_nodes_.push_back({total_score, &node});
            }
        }

        // What runs first, then the table steps (Advanced operations), each
        // by score; what cannot run yet is counted, listed only after "Show".
        const auto rank = [](const SearchableNode* n) { return n->cant_run ? 2 : n->advanced_group.empty() ? 0 : 1; };
        std::stable_sort(filtered_nodes_.begin(), filtered_nodes_.end(), [&](const auto& a, const auto& b) {
            const int ra = rank(a.second), rb = rank(b.second);
            return ra != rb ? ra < rb : a.first > b.first;
        });
    }
    std::vector<std::pair<int, SearchableNode*>> cant_run;
    for (auto it = filtered_nodes_.begin(); it != filtered_nodes_.end();) {
        if (it->second->cant_run) {
            cant_run.push_back(*it);
            it = filtered_nodes_.erase(it);
        } else {
            ++it;
        }
    }
    node_add_search_.cant_run_matches = static_cast<int>(cant_run.size());

    // Limit to top 15 results, keeping room for up to 5 table steps so weak
    // matches of other nodes never push them out (then the ones that cannot
    // run yet, when shown).
    if (query.empty()) {
        if (filtered_nodes_.size() > 15) filtered_nodes_.resize(15);
    } else {  // sorted: what runs, then the table steps
        const auto first_advanced = std::find_if(filtered_nodes_.begin(), filtered_nodes_.end(),
                                                 [](const auto& n) { return !n.second->advanced_group.empty(); });
        std::vector<std::pair<int, SearchableNode*>> advanced(first_advanced, filtered_nodes_.end());
        filtered_nodes_.erase(first_advanced, filtered_nodes_.end());
        if (advanced.size() > 5) advanced.resize(5);
        const size_t room = 15 - advanced.size();
        if (filtered_nodes_.size() > room) filtered_nodes_.resize(room);
        filtered_nodes_.insert(filtered_nodes_.end(), advanced.begin(), advanced.end());
    }
    if (node_add_search_.show_cant_run)
        filtered_nodes_.insert(filtered_nodes_.end(), cant_run.begin(), cant_run.end());

    // Reset selection if out of bounds
    if (node_add_search_.selected_index >= static_cast<int>(filtered_nodes_.size())) {
        node_add_search_.selected_index = 0;
    }
}

// Render the node add search UI (top-right of canvas)
void NodeEditor::ShowNodeAddSearch() {
    const cyxwiz::ui::Tokens& t = cyxwiz::ui::CurrentTokens();
    // Initialize searchable nodes on first call
    if (!searchable_nodes_initialized_) {
        InitializeSearchableNodes();
        UpdateNodeAddSearchResults();
    }

    // Get the content region bounds (the actual canvas area inside the window)
    ImVec2 content_min = ImGui::GetWindowContentRegionMin();
    ImVec2 content_max = ImGui::GetWindowContentRegionMax();
    ImVec2 window_pos = ImGui::GetWindowPos();

    // Calculate canvas bounds in screen coordinates
    ImVec2 canvas_pos(window_pos.x + content_min.x, window_pos.y + content_min.y);
    ImVec2 canvas_size(content_max.x - content_min.x, content_max.y - content_min.y);

    // Position search box in top-right corner of the canvas content area
    const float search_height = std::max(28.0f, ImGui::GetTextLineHeight() + 12.0f);
    constexpr float margin = 10.0f;
    // The box is a window of its own: in a narrow Studio a fixed 250 px drew
    // it over the panel beside. It fits the canvas, or is left out.
    float search_width = std::min(250.0f, canvas_size.x - 2.0f * margin);
    if (search_width < 140.0f) return;

    ImVec2 search_pos(canvas_pos.x + canvas_size.x - search_width - margin, canvas_pos.y + 70.0f + margin);
    // Preserve the map's close target when larger text leaves a short canvas.
    if (show_minimap_) {
        float center = search_pos.x + search_width * 0.5f;
        studio::AvoidMinimap(center, search_pos.y, search_width, search_height, minimap_screen_min_.y - margin,
                             {canvas_origin_.x, canvas_origin_.y, canvas_origin_.x + canvas_size_.x, canvas_origin_.y + canvas_size_.y},
                             {minimap_screen_min_.x, minimap_screen_min_.y, minimap_screen_max_.x, minimap_screen_max_.y});
        search_pos.x = center - search_width * 0.5f;
    }

    // An overlay on the canvas, drawn over ImNodes and with the Studio window
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 5.0f);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_input);  // a search field: the input tone

    ImGuiWindowFlags search_window_flags =
        ImGuiWindowFlags_NoTitleBar |
        ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoScrollbar |
        ImGuiWindowFlags_NoScrollWithMouse |
        ImGuiWindowFlags_NoCollapse |
        ImGuiWindowFlags_NoSavedSettings |
        ImGuiWindowFlags_NoDocking;

    // Declare at function scope so it's accessible for the "close dropdown" check
    bool input_focused = false;

    if (::gui::BeginCanvasOverlay("##NodeSearchBox", search_pos.x, search_pos.y, search_width, search_height,
                                  search_window_flags)) {
        // Push style for search input
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 5.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(8, 6));
        ImGui::PushStyleColor(ImGuiCol_FrameBg, cyxwiz::ui::WithAlpha(t.bg_input, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, t.hover);
        ImGui::PushStyleColor(ImGuiCol_FrameBgActive, t.selection);

        // Search icon
        ImGui::SetCursorPos(ImVec2(8, 6));
        ImGui::TextColored(t.text_dim, ICON_FA_MAGNIFYING_GLASS);

        // Input field
        ImGui::SetCursorPos(ImVec2(28, 0));
        ImGui::SetNextItemWidth(search_width - 36);

    // Handle keyboard focus
    if (node_add_search_.just_activated) {
        ImGui::SetKeyboardFocusHere();
        node_add_search_.just_activated = false;
    }

    bool text_changed = ImGui::InputTextWithHint(
        "##node_add_search",
        "Search nodes...",
        node_add_search_.search_buffer,
        sizeof(node_add_search_.search_buffer),
        ImGuiInputTextFlags_EnterReturnsTrue
    );

    // Check if input is active
    bool input_active = ImGui::IsItemActive();
    input_focused = ImGui::IsItemFocused();  // Assign to function-scope variable

    // Update search state
    if (input_active || input_focused) {
        node_add_search_.is_active = true;
        node_add_search_.show_results = true;
    }

    // Debouncing logic: Start timer when text changes
    std::string current_query(node_add_search_.search_buffer);
    if (text_changed || ImGui::IsItemEdited()) {
        // Check if the query actually changed (prevents unnecessary updates)
        if (current_query != node_add_search_.last_search_query_) {
            node_add_search_.search_dirty_ = true;
            node_add_search_.search_debounce_timer_ = 0.15f;  // 150ms debounce delay
        }
    }

    // Decrement timer each frame
    if (node_add_search_.search_debounce_timer_ > 0.0f) {
        node_add_search_.search_debounce_timer_ -= ImGui::GetIO().DeltaTime;
    }

    // Execute search when timer expires and search is dirty
    if (node_add_search_.search_dirty_ && node_add_search_.search_debounce_timer_ <= 0.0f) {
        UpdateNodeAddSearchResults();
        node_add_search_.selected_index = 0;
        node_add_search_.search_dirty_ = false;
        node_add_search_.last_search_query_ = current_query;
    }

    // Handle keyboard navigation
    if (node_add_search_.is_active && node_add_search_.show_results) {
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) {
            node_add_search_.selected_index = std::min(
                node_add_search_.selected_index + 1,
                static_cast<int>(filtered_nodes_.size()) - 1
            );
        }
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) {
            node_add_search_.selected_index = std::max(node_add_search_.selected_index - 1, 0);
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            node_add_search_.show_results = false;
            node_add_search_.is_active = false;
            node_add_search_.search_buffer[0] = '\0';
        }
        if ((ImGui::IsKeyPressed(ImGuiKey_Enter) || text_changed) && !filtered_nodes_.empty()) {
            // Add the selected node
            SearchableNode* selected = filtered_nodes_[node_add_search_.selected_index].second;

            // Block template and centrally unsupported nodes.
            if (selected->status == NodeImplementationStatus::Template ||
                selected->support_blocked) {
                // Don't add unavailable nodes; the dropdown shows the reason.
            } else {
                // The free spot nearest the middle of the view, as from the
                // Nodes panel (the view centre ignored the zoom and other nodes).
                context_menu_pos_ = kPlaceInFreeSpot;

                // For plugin nodes, pass qualified name so CreateNode can look up the registry
                if (selected->type == NodeType::PluginCustom && !selected->extension_type_id.empty())
                    AddNode(selected->type, selected->extension_type_id);
                else
                    AddNode(selected->type, selected->name);

                // Reset search state
                node_add_search_.show_results = false;
                node_add_search_.is_active = false;
                node_add_search_.search_buffer[0] = '\0';
                UpdateNodeAddSearchResults();
            }
        }
    }

        ImGui::PopStyleColor(3);
        ImGui::PopStyleVar(2);
    }
    ::gui::EndCanvasOverlay();
    ImGui::PopStyleColor(1);
    ImGui::PopStyleVar(1);

    // Render dropdown results - only show when user has typed something
    std::string query(node_add_search_.search_buffer);
    bool has_search_text = !query.empty();

    const bool cant_run_footer = node_add_search_.cant_run_matches > 0;
    if (node_add_search_.show_results && has_search_text && (!filtered_nodes_.empty() || cant_run_footer)) {
        ImVec2 dropdown_pos(search_pos.x, search_pos.y + search_height + 2);
        float dropdown_width = search_width;
        float item_height = 40.0f;
        const float footer_height = cant_run_footer ? ImGui::GetFrameHeightWithSpacing() + 4.0f : 0.0f;
        float dropdown_height = std::min(item_height * filtered_nodes_.size() + 8 + footer_height, 400.0f);
        node_add_search_.dropdown_height = dropdown_height;

        // The result list: an overlay on the canvas under the box
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4, 4));
        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 5.0f);
        ImGui::PushStyleColor(ImGuiCol_ChildBg, cyxwiz::ui::WithAlpha(t.bg_panel, 0.96f));
        ImGui::PushStyleColor(ImGuiCol_Border, t.border);

        ImGuiWindowFlags dropdown_flags =
            ImGuiWindowFlags_NoTitleBar |
            ImGuiWindowFlags_NoResize |
            ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoCollapse |
            ImGuiWindowFlags_NoSavedSettings |
            ImGuiWindowFlags_NoDocking |
            ImGuiWindowFlags_NoFocusOnAppearing |
            ImGuiWindowFlags_NoNav;

        if (::gui::BeginCanvasOverlay("##NodeSearchDropdown", dropdown_pos.x, dropdown_pos.y, dropdown_width,
                                      dropdown_height, dropdown_flags, true)) {
            for (size_t i = 0; i < filtered_nodes_.size(); ++i) {
                SearchableNode* node = filtered_nodes_[i].second;
                bool is_selected = (static_cast<int>(i) == node_add_search_.selected_index);

                ImVec2 item_pos = ImGui::GetCursorScreenPos();
                ImVec2 item_size(dropdown_width - 8, item_height - 2);

                // Highlight selected item
                if (is_selected) {
                    ImDrawList* draw_list = ImGui::GetWindowDrawList();
                    draw_list->AddRectFilled(
                        item_pos,
                        ImVec2(item_pos.x + item_size.x, item_pos.y + item_size.y),
                        cyxwiz::ui::ToU32(t.selection),
                        3.0f
                    );
                }

                // Handle click - block template and centrally unsupported nodes
                bool is_template = (node->status == NodeImplementationStatus::Template);
                bool is_blocked = node->support_blocked;
                bool can_add = !is_template && !is_blocked;
                ImGui::InvisibleButton(("node_result_" + std::to_string(i)).c_str(), item_size);
                if (ImGui::IsItemClicked() && can_add) {
                    // Add the clicked node, in the free spot nearest the middle.
                    context_menu_pos_ = kPlaceInFreeSpot;

                    if (node->type == NodeType::PluginCustom &&
                        !node->extension_type_id.empty())
                        AddNode(node->type, node->extension_type_id);
                    else
                        AddNode(node->type, node->name);

                    // Reset search state
                    node_add_search_.show_results = false;
                    node_add_search_.is_active = false;
                    node_add_search_.search_buffer[0] = '\0';
                    UpdateNodeAddSearchResults();
                }
                if (ImGui::IsItemHovered()) {
                    node_add_search_.selected_index = static_cast<int>(i);
                    // Show central availability reason when a node cannot be added.
                    if (!can_add && !node->tooltip.empty()) {
                        ImGui::SetTooltip("%s", node->tooltip.c_str());
                    }
                }

                // Draw node name and category (with availability badge when blocked)
                ImGui::SetCursorScreenPos(ImVec2(item_pos.x + 8, item_pos.y + 4));
                if (!can_add) {
                    // Grayed out name for unavailable nodes.
                    ImGui::TextColored(t.text_faint, "%s", node->name.c_str());
                    ImGui::SameLine();
                    const ImVec4 badge_color = is_template
                        ? t.pending
                        : t.error;
                    ImGui::PushStyleColor(ImGuiCol_Text, badge_color);
                    ImGui::TextUnformatted(is_template ? " [Coming Soon]" : " [Blocked]");
                    ImGui::PopStyleColor();
                } else {
                    ImGui::TextColored(t.text_bright, "%s", node->name.c_str());
                    if (DoneOnceWithImages(node->type)) {
                        ImGui::SameLine();
                        ImGui::TextColored(t.success, "once");
                    }
                }

                ImGui::SetCursorScreenPos(ImVec2(item_pos.x + 8, item_pos.y + 18));
                if (!node->advanced_group.empty())
                    ImGui::TextColored(t.text_dim, "Advanced operation \xC2\xB7 %s", node->advanced_group.c_str());
                else
                    ImGui::TextColored(t.text_dim, "%s", node->category.c_str());

                if (is_blocked && !node->support_reason.empty()) {
                    ImGui::SetCursorScreenPos(ImVec2(item_pos.x + 8, item_pos.y + 31));
                    ImGui::TextColored(t.error,
                                       "%s", node->support_reason.c_str());
                }

                ImGui::SetCursorScreenPos(ImVec2(item_pos.x, item_pos.y + item_height));
            }
            // What matched but cannot run yet: counted, listed on request.
            if (cant_run_footer) {
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 8.0f);
                const int n = node_add_search_.cant_run_matches;
                const std::string label = node_add_search_.show_cant_run
                    ? std::string("Hide the ") + std::to_string(n) + " that can't run yet"
                    : std::to_string(n) + " more can't run yet \xC2\xB7 Show";
                if (cyxwiz::ui::LinkButton(label.c_str())) {
                    node_add_search_.show_cant_run = !node_add_search_.show_cant_run;
                    UpdateNodeAddSearchResults();
                }
            }
        }
        ::gui::EndCanvasOverlay();
        ImGui::PopStyleColor(2);
        ImGui::PopStyleVar(2);
    }

    // Close dropdown when clicking outside
    if (node_add_search_.show_results && !input_focused && ImGui::IsMouseClicked(0)) {
        ImVec2 mouse_pos = ImGui::GetMousePos();
        ImVec2 dropdown_check_pos(search_pos.x, search_pos.y);
        const float dropdown_height = node_add_search_.dropdown_height + search_height + 10;

        if (mouse_pos.x < dropdown_check_pos.x || mouse_pos.x > dropdown_check_pos.x + search_width ||
            mouse_pos.y < dropdown_check_pos.y || mouse_pos.y > dropdown_check_pos.y + dropdown_height) {
            node_add_search_.show_results = false;
            node_add_search_.is_active = false;
        }
    }
}

} // namespace gui
