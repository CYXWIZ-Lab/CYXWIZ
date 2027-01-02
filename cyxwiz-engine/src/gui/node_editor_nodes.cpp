#include "node_editor.h"
#include "graph_edit_state.h"
#include "ui_tokens.h"
#include "../core/graph_node_factory.h"
#include "properties.h"
#include "../core/node_metadata_registry.h"
#include "../core/extension_node_registry.h"
#include "../core/fitted_state_link.h"
#include "../core/column_role_store.h"
#include "../core/data_input_formats.h"
#include "../core/data_parts.h"
#include "../core/data_registry.h"
#include "../core/dataset_catalog.h"
#include "../core/graph_run_identity.h"
#include "../core/pipeline_executor.h"
#include "plot/plot_node_lane.h"
#include "loaders/data_loader.h"
#include <imgui.h>
#include <imnodes.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <optional>

namespace gui {

#ifndef CYXWIZ_NODE_FACTORY_ONLY
void NodeEditor::AddNode(NodeType type, const std::string& name) {
    if (!CanAddNodeToGraph(type, name)) {
        spdlog::warn("Blocked graph add for unsupported node '{}' (type={})",
                     name, static_cast<int>(type));
        return;
    }

    // Queue the node for deferred addition (after ImNodes::EndNodeEditor())
    pending_nodes_.push_back({type, name, context_menu_pos_});
    ClearValidationState();  // Graph changed — stale compile results
    spdlog::info("Queued node for addition: type={}, name={} at position x={} y={}",
                 static_cast<int>(type), name, context_menu_pos_.x, context_menu_pos_.y);
}

bool NodeEditor::CanAddNodeToGraph(NodeType type, const std::string& name) const {
    // Extension nodes share one NodeType; the catalog's single PluginCustom
    // entry is a preview and says nothing about a particular extension.
    if (type == NodeType::PluginCustom) {
        return cyxwiz::ExtensionNodeRegistry::Instance().Has(name);
    }

    auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
    registry.Initialize();
    const auto* metadata = registry.GetMetadata(type);
    return metadata == nullptr || cyxwiz::CanAddNodeToGraph(*metadata);
}
#endif

MLNode NodeEditor::CreateNodeWithIds(NodeType type,
                                     const std::string& name,
                                     int& next_node_id,
                                     int& next_pin_id) {
    return CreateGraphNode(type, name, next_node_id, next_pin_id);
}

MLNode NodeEditor::CreateNode(NodeType type, const std::string& name) {
    return CreateNodeWithIds(
        type, name, next_node_id_, next_pin_id_);
}

#ifndef CYXWIZ_NODE_FACTORY_ONLY
static void UnregisterInputDataset(const std::string& name) {
    auto& reg = cyxwiz::DataRegistry::Instance();
    reg.UnregisterTabularDataset(name);
    reg.UnregisterImageDataset(name);
    reg.UnregisterAudioDataset(name);
    reg.UnregisterTextDataset(name);
}

static void UnregisterNodeDatasetIfOwned(const MLNode& node) {
    if (node.type != NodeType::DataInput) return;
    const auto it = node.parameters.find("dataset_name");
    if (it != node.parameters.end() && !it->second.empty()) UnregisterInputDataset(it->second);
}

// The settings a Data Input's data is read with: not what this session holds,
// nor what the graph makes of its columns.
static nlohmann::json LoadSettings(const MLNode& node) {
    nlohmann::json entry = {{"type", static_cast<int>(node.type)}, {"parameters", node.parameters}};
    nlohmann::json graph = {{"nodes", nlohmann::json::array({std::move(entry)})}};
    nlohmann::json settings = cyxwiz::WithoutSessionState(std::move(graph))["nodes"][0]["parameters"];
    for (const char* key : {"event_column", "column_roles", cyxwiz::kColumnTypesParameter, cyxwiz::kColumnReadingParameter}) settings.erase(key);
    const auto saved = [&node](const char* key) {
        const auto it = node.parameters.find(key);
        return it == node.parameters.end() ? std::string() : it->second;
    };
    // The load of a delimited file is told which columns are texts or names.
    if (const std::string format = cyxwiz::data_input::ResolveFormat(saved("file_type"), saved("file_path")); format == "csv" || format == "tsv")
        settings["as_written"] = cyxwiz::ColumnsAsWritten(node.parameters);
    return settings;
}

// The project's record of its columns' roles follows the graph's: a node
// without any would take the old ones back from it.
static void KeepRolesOf(const MLNode& node, const std::string& dataset) {
    const auto entry = cyxwiz::DatasetCatalog::Instance().Resolve(dataset);
    const auto text = node.parameters.find("column_roles");
    const auto roles = cyxwiz::RolesFromText(text == node.parameters.end() ? std::string() : text->second);
    auto& store = cyxwiz::ProjectColumnRoles();
    if (!entry || !roles || !store.TakeRoles(cyxwiz::RoleSourceKey(entry->source_path, entry->Shown()), *roles)) return;
    if (std::string error; !store.Save(&error)) spdlog::warn("Column roles: {}", error);
}

void NodeEditor::SyncDataAfterSwap(const std::vector<MLNode>& before, const std::vector<SubgraphData>& collapsed) {
    // Every node now on the canvas or inside a collapsed subgraph.
    std::vector<MLNode*> after;
    after.reserve(nodes_.size());
    for (auto& node : nodes_) after.push_back(&node);
    for (auto& data : subgraphs_)
        if (!data.expanded) for (auto& node : data.internal_nodes) after.push_back(&node);
    const auto dataset_of = [](const MLNode& node) -> std::string {
        if (node.type != NodeType::DataInput) return "";
        const auto it = node.parameters.find("dataset_name");
        return it == node.parameters.end() ? "" : it->second;
    };
    std::map<int, const MLNode*> now;
    std::map<std::string, std::vector<nlohmann::json>> wanted;  // dataset name -> the settings it is to be read with
    for (const MLNode* node : after) {
        now[node->id] = node;
        if (const std::string name = dataset_of(*node); !name.empty()) wanted[name].push_back(LoadSettings(*node));
    }
    // Gone: a node no longer in the graph, or a Data Input whose undo went
    // back to another file or another way to read it. Its data and its run
    // results go.
    std::set<int> released;
    const auto release_old = [&](const MLNode& node) {
        const auto it = now.find(node.id);
        const std::string was = dataset_of(node);
        const bool same_name = it != now.end() && dataset_of(*it->second) == was;
        if (was.empty()) {
            if (!same_name) released.insert(node.id);
            return;
        }
        const auto roles_of = [](const MLNode& of) {
            const auto roles = of.parameters.find("column_roles");
            return roles == of.parameters.end() ? std::string() : roles->second;
        };
        if (same_name && roles_of(*it->second) != roles_of(node)) KeepRolesOf(*it->second, was);
        const auto& readings = wanted[was];
        const bool kept = std::find(readings.begin(), readings.end(), LoadSettings(node)) != readings.end();
        if (!same_name || !kept) released.insert(node.id);
        if (!kept) UnregisterNodeDatasetIfOwned(node);
    };
    for (const auto& node : before) release_old(node);
    for (const auto& data : collapsed)
        if (!data.expanded) for (const auto& node : data.internal_nodes) release_old(node);
    ReleaseRunData(released);
    // Back: a Data Input whose data is not held reads Not loaded (its Apply
    // reloads it), not the "loaded" its snapshot remembered.
    for (auto* restored : after) {
        auto& node = *restored;
        const std::string name = dataset_of(node);
        if (name.empty() || cyxwiz::loaders::GetByRegisteredDataset(name)) continue;
        if (node.parameters["data_loaded"] != "false") {
            node.parameters["data_loaded"] = "false";
            spdlog::info("{}: its data was released; Apply loads it again", node.name);
        }
    }
}

void NodeEditor::ForgetGoneHubSources() {
    if (hub_sources_.empty()) return;
    std::set<int> here;
    for (const auto& node : nodes_) here.insert(node.id);
    // The nodes of an expanded subgraph are on the canvas; its own copies can be of deleted ones
    for (const auto& data : subgraphs_)
        if (!data.expanded) for (const auto& node : data.internal_nodes) here.insert(node.id);
    std::erase_if(hub_sources_, [&here](const auto& source) { return !here.contains(source.first); });
}

void NodeEditor::ReleaseRunData(const std::set<int>& node_ids) {
    if (plot_lane_) plot_lane_->ReleaseNodes(node_ids);  // what plots' runs read for them
    // Their run facts go too: a later node can take the same id (undo, then
    // a new node) and must not show this run's outcome and tables.
    for (const int id : node_ids) {
        node_run_facts_.erase(id);
        run_settings_hash_.erase(id);
        node_execution_states_.erase(id);
        node_execution_errors_.erase(id);
        if (currently_executing_node_id_ == id) currently_executing_node_id_ = -1;
    }
    pending_run_release_.insert(node_ids.begin(), node_ids.end());
    ApplyPendingRunRelease();
}

void NodeEditor::ReleaseAllRunData() {
    if (plot_lane_) plot_lane_->ReleaseAll();
    node_run_facts_.clear();
    run_settings_hash_.clear();
    pending_run_release_all_ = true;
    ApplyPendingRunRelease();
}

void NodeEditor::ApplyPendingRunRelease() {
    // A replaced executor whose run has ended: its names go, not the ones
    // the current executor registered too. Not while the current run goes:
    // a node registers its output before it completes (and is owned).
    const bool current_running = pipeline_executor_ && pipeline_executor_->IsExecuting();
    for (auto it = retired_executors_.begin(); !current_running && it != retired_executors_.end();) {
        if ((*it)->IsExecuting()) {
            ++it;
            continue;
        }
        // Names a plot's run registered too stay with it.
        std::set<std::string> keep = pipeline_executor_ ? pipeline_executor_->OwnedNames() : std::set<std::string>{};
        if (plot_lane_) keep.merge(plot_lane_->OwnedNames());
        (*it)->ReleaseAll(keep);
        it = retired_executors_.erase(it);
    }
    if (pending_run_release_.empty() && !pending_run_release_all_) return;
    if (!pipeline_executor_) {
        pending_run_release_.clear();
        pending_run_release_all_ = false;
        return;
    }
    if (pipeline_executor_->IsExecuting()) return;  // when the run ends
    if (pending_run_release_all_) pipeline_executor_->ReleaseAll();
    else pipeline_executor_->ReleaseNodes(pending_run_release_);
    pending_run_release_.clear();
    pending_run_release_all_ = false;
}

void NodeEditor::DeleteNodes(const std::set<int>& selected, bool save_undo) {
    const auto plan = detail::PlanGraphRemoval(selected, nodes_, subgraphs_);
    if (plan.skipped_members)
        spdlog::warn("Cannot delete a subgraph member individually. Delete its Subgraph container instead.");
    if (plan.ids.empty()) return;
    if (save_undo) SaveUndoState();

    // Vector compaction also moves surviving nodes. Release dialog pointers first.
    if (properties_panel_) properties_panel_->ClearNodeReferences();
    ClearValidationState();
    detail::EraseGraphNodes(plan.ids, nodes_, links_, subgraphs_, groups_, cached_node_positions_, pending_positions_);
    for (int id : plan.ids) placed_this_frame_.erase(id);
    ForgetGoneHubSources();
    std::erase_if(selected_node_ids_, [&](int id) { return plan.ids.contains(id); });
    if (plan.ids.contains(selected_node_id_)) selected_node_id_ = -1;
    if (plan.ids.contains(frame_selected_subgraph_id_)) frame_selected_subgraph_id_ = -1;
    if (plan.ids.contains(pending_focus_node_id_)) pending_focus_node_id_ = -1;
    if (plan.ids.contains(deferred_focus_.node_id)) deferred_focus_ = {};
    RebuildPinLookup();
    for (const auto& name : plan.datasets) UnregisterInputDataset(name);
    ReleaseRunData(plan.ids);
    spdlog::info("Deleted {} nodes", plan.ids.size());
}

void NodeEditor::ClearGraph() {
    if (!CanReplaceGraph("clear the graph")) return;
    SaveUndoState();
    ResetGraphContents();
}

void NodeEditor::ResetGraphContents() {
    ++graph_generation_;
    // A replacement can reuse both the ID and type. The Info panel keeps
    // independent browser pins when the canvas selection is removed.
    PublishNodeSelection(nullptr, studio_cards::PanelAction::None);
    simulation_session_.ClearHistory();  // node ids of the next graph are not this one's Scopes
    ClearValidationState();  // Graph changed — stale compile results

    // IMPORTANT: Clear every properties/dialog node reference BEFORE clearing
    // nodes. Both the panel and active configuration dialog hold raw pointers.
    if (properties_panel_) {
        properties_panel_->ClearNodeReferences();
    }

    // Drop every data input node's registered dataset before we lose the
    // references in nodes_. Without this, "Clear All" leaves the datasets
    // orphaned in the registry.
    for (const auto& node : nodes_) {
        UnregisterNodeDatasetIfOwned(node);
    }

    for (const auto& data : subgraphs_) {
        if (!data.expanded) for (const auto& node : data.internal_nodes) UnregisterNodeDatasetIfOwned(node);
    }
    // And everything the runs registered: the next graph's node ids start at
    // 1 again, so an old run's copy would read as the new node's.
    ReleaseAllRunData();  // their run facts too: the next graph's ids start at 1
    // A completed task can remain in the task manager after its graph is
    // gone. Its tracker and canvas badges belong only to that graph.
    pipeline_task_.reset();
    pipeline_execution_tracker_.reset();
    pipeline_execution_active_ = false;
    pipeline_facts_final_ = true;
    recipe_step_ids_.clear();
    ClearExecutionStates();
    cyxwiz::ForgetLatestFittedStates();  // the fitted values those runs saved, too
    subgraphs_.clear();
    nodes_.clear();
    links_.clear();
    hub_sources_.clear();  // a download goes on; Background Tasks shows it
    next_node_id_ = 1;
    next_pin_id_ = 1;
    next_link_id_ = 1;

    // Reset selection state
    selected_node_id_ = -1;
    selected_node_ids_.clear();
    task_term_selected_.clear();  // the next graph's node ids are not this one's
    task_row_clicked_node_ = -1;
    task_add_pressed_node_ = -1;
    task_add_request_node_ = -1;

    // Request a full ImNodes context reset - this fully clears ImNodes' internal state
    // which prevents crashes from stale node references
    pending_context_reset_ = true;
    pending_context_keep_view_ = false;

    // Positions, frames and editing handles belong to this graph too.
    pending_positions_.clear();
    pending_positions_frames_ = 0;
    cached_node_positions_.clear();
    GraphSnapshot empty{};
    SwapFramesAndGroups(empty);
    annotations_.clear();
    next_annotation_id_ = 1;
    // Note state names notes of the graph that is gone (ids restart at 1).
    selected_annotation_id_ = -1;
    dragging_annotation_id_ = -1;
    editing_annotation_ = false;
    press_snapshot_.reset();
    note_menu_id_ = -1;

    // Clear pin lookup
    pin_lookup_.clear();

    spdlog::info("Cleared node graph");
}

std::string NodeEditor::InsertPattern(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                      PatternPlacement placement) {
    if (nodes.empty()) return "the pattern has no nodes";
    if (const auto reason = GetGraphReplacementBlockReason(); !reason.empty())
        return "the graph is in use: " + reason + ". Wait for it to finish or stop it, then insert again";

    SaveUndoState();
    if (placement == PatternPlacement::Replace) ResetGraphContents();

    // The pattern's own layout, moved as one piece; nodes with no place of
    // their own (a NAS suggestion) go in a row after it.
    bool has_layout = false;
    ImVec2 pattern_min(0.0f, 0.0f);
    for (const auto& node : nodes) {
        if (!node.has_initial_position) continue;
        pattern_min.x = has_layout ? std::min(pattern_min.x, node.initial_pos_x) : node.initial_pos_x;
        pattern_min.y = has_layout ? std::min(pattern_min.y, node.initial_pos_y) : node.initial_pos_y;
        has_layout = true;
    }
    // Where the canvas's graph is, from what was drawn (none after a replace).
    bool occupied = false;
    float left = 0.0f, top = 0.0f, right = 0.0f, bottom = 0.0f;
    for (const auto& node : nodes_) {
        const auto at = cached_node_positions_.find(node.id);
        if (at == cached_node_positions_.end()) continue;
        const ImVec2 p = at->second;
        left = occupied ? std::min(left, p.x) : p.x;
        top = occupied ? std::min(top, p.y) : p.y;
        right = occupied ? std::max(right, p.x) : p.x;
        bottom = occupied ? std::max(bottom, p.y) : p.y;
        occupied = true;
    }
    constexpr float kGap = 220.0f;  // about one node and a margin
    ImVec2 anchor(0.0f, 0.0f);
    if (occupied) {
        anchor = placement == PatternPlacement::Beside ? ImVec2(right + kGap + 100.0f, top)
                                                       : ImVec2(left, bottom + kGap);
    }
    const ImVec2 shift(anchor.x - pattern_min.x, anchor.y - pattern_min.y);

    std::map<int, ImVec2> positions;
    float row_y = anchor.y;
    for (const auto& node : nodes) {
        if (!node.has_initial_position) continue;
        positions[node.id] = ImVec2(node.initial_pos_x + shift.x, node.initial_pos_y + shift.y);
        row_y = std::max(row_y, positions[node.id].y + kGap);
    }
    float row_x = anchor.x;
    for (const auto& node : nodes) {
        if (node.has_initial_position) continue;
        positions[node.id] = ImVec2(row_x, has_layout ? row_y : anchor.y);
        row_x += kGap;
    }
    AddWithFreshIds(nodes, links, positions);

    spdlog::info("Inserted pattern with {} nodes and {} links ({})", nodes.size(), links.size(),
                 placement == PatternPlacement::Replace  ? "replacing the graph"
                 : placement == PatternPlacement::Beside ? "beside the graph"
                                                         : "below the graph");
    return {};
}

std::map<int, int> NodeEditor::AddWithFreshIds(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                               const std::map<int, ImVec2>& positions) {
    // Paste and Duplicate can reallocate nodes_ while a dialog points into it.
    if (!nodes.empty() && properties_panel_) properties_panel_->ClearNodeReferences();
    std::map<int, int> node_ids;
    std::map<int, int> pin_ids;
    for (const auto& source : nodes) {
        MLNode node = source;
        node.id = next_node_id_++;
        // Keyed by the source pin's id: the links below name those.
        for (auto* pins : {&node.inputs, &node.outputs}) {
            for (auto& pin : *pins) {
                const int fresh = next_pin_id_++;
                pin_ids[pin.id] = fresh;
                pin.id = fresh;
            }
        }
        node_ids[source.id] = node.id;
        const auto at = positions.find(source.id);
        if (at != positions.end()) pending_positions_[node.id] = at->second;
        nodes_.push_back(std::move(node));
    }
    for (const auto& source : links) {
        const auto from = node_ids.find(source.from_node);
        const auto to = node_ids.find(source.to_node);
        const auto from_pin = pin_ids.find(source.from_pin);
        const auto to_pin = pin_ids.find(source.to_pin);
        if (from == node_ids.end() || to == node_ids.end() || from_pin == pin_ids.end() || to_pin == pin_ids.end())
            continue;  // a link to a node that was not added
        NodeLink link = source;
        link.id = next_link_id_++;
        link.from_node = from->second;
        link.to_node = to->second;
        link.from_pin = from_pin->second;
        link.to_pin = to_pin->second;
        links_.push_back(link);
    }
    // ImNodes places a node only once it exists, so the positions are applied
    // over the next few frames.
    if (!pending_positions_.empty()) pending_positions_frames_ = 3;
    RebuildPinLookup();
    return node_ids;
}

void NodeEditor::ReplaceWithEditedGraphNextFrame(std::vector<MLNode> nodes, std::vector<NodeLink> links,
                                                 std::map<int, ImVec2> places, std::string what) {
    pending_edited_graph_ = PendingEditedGraph{std::move(nodes), std::move(links), std::move(places), std::move(what)};
}

void NodeEditor::ReplaceWithEditedGraph(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                        const std::map<int, ImVec2>& places, const char* what) {
    if (!CanReplaceGraph(what)) return;
    if (nodes.empty()) return;
    SaveUndoState();
    ClearValidationState();
    if (properties_panel_) properties_panel_->ClearNodeReferences();  // it points into nodes_

    std::map<int, const MLNode*> current;
    for (const auto& node : nodes_) current[node.id] = &node;

    // A node still on the canvas as the same type keeps its id (so its place
    // and group); a new or retyped one is built by CreateNode, which owns the
    // pins for its type, with the edited parameters on top.
    std::vector<MLNode> next;
    std::map<int, int> node_ids;
    std::map<int, int> pin_ids;
    std::vector<int> built;  // ids given by CreateNode
    for (const auto& node : nodes) {
        const auto it = current.find(node.id);
        if (it != current.end() && it->second->type == node.type) {
            next.push_back(node);
            node_ids[node.id] = node.id;
            for (const auto& pin : node.inputs) pin_ids[pin.id] = pin.id;
            for (const auto& pin : node.outputs) pin_ids[pin.id] = pin.id;
            // It stays where it is, unless the edit gave it a place (a node that grew moves the ones under it)
            if (const auto place = places.find(node.id); place != places.end()) pending_positions_[node.id] = place->second;
            continue;
        }
        MLNode fresh = CreateNode(node.type, node.name);
        for (const auto& [key, value] : node.parameters) fresh.parameters[key] = value;
        for (size_t i = 0; i < std::min(node.inputs.size(), fresh.inputs.size()); ++i)
            pin_ids[node.inputs[i].id] = fresh.inputs[i].id;
        for (size_t i = 0; i < std::min(node.outputs.size(), fresh.outputs.size()); ++i)
            pin_ids[node.outputs[i].id] = fresh.outputs[i].id;
        node_ids[node.id] = fresh.id;
        // A retyped node stays where it was; a new one may have been given its place.
        if (it != current.end()) {
            const auto was = cached_node_positions_.find(node.id);
            if (was != cached_node_positions_.end()) pending_positions_[fresh.id] = was->second;
        } else if (const auto place = places.find(node.id); place != places.end()) {
            pending_positions_[fresh.id] = place->second;
        }
        built.push_back(fresh.id);
        next.push_back(std::move(fresh));
    }

    std::vector<NodeLink> next_links;
    for (const auto& source : links) {
        const auto from = node_ids.find(source.from_node);
        const auto to = node_ids.find(source.to_node);
        const auto from_pin = pin_ids.find(source.from_pin);
        const auto to_pin = pin_ids.find(source.to_pin);
        if (from == node_ids.end() || to == node_ids.end() || from_pin == pin_ids.end() || to_pin == pin_ids.end())
            continue;
        NodeLink link = source;
        link.id = next_link_id_++;
        link.from_node = from->second;
        link.to_node = to->second;
        link.from_pin = from_pin->second;
        link.to_pin = to_pin->second;
        next_links.push_back(link);
    }

    // A new node goes midway between the nodes it links to, placed ones
    // first: two new nodes in a row take their places one after the other.
    // A place too near another node moves down until it is free.
    const auto place_of = [this](int id) -> std::optional<ImVec2> {
        if (const auto at = pending_positions_.find(id); at != pending_positions_.end()) return at->second;
        if (const auto at = cached_node_positions_.find(id); at != cached_node_positions_.end()) return at->second;
        return std::nullopt;
    };
    const auto taken = [&](const ImVec2& at) {
        const auto close_to = [&at](const ImVec2& other) {
            return std::abs(other.x - at.x) < 120.0f && std::abs(other.y - at.y) < 80.0f;
        };
        for (const auto& node : next) {
            const auto other = place_of(node.id);
            if (other && close_to(*other)) return true;
        }
        return false;
    };
    std::vector<int> waiting;
    for (const int id : built)
        if (!pending_positions_.count(id)) waiting.push_back(id);
    for (size_t pass = 0; pass < built.size() && !waiting.empty(); ++pass) {
        std::vector<int> still;
        for (const int id : waiting) {
            ImVec2 sum(0.0f, 0.0f);
            int count = 0;
            for (const auto& link : next_links) {
                const int other = link.to_node == id ? link.from_node : link.from_node == id ? link.to_node : 0;
                const auto at = other ? place_of(other) : std::nullopt;
                if (!at) continue;
                sum.x += at->x;
                sum.y += at->y;
                ++count;
            }
            if (!count) {
                still.push_back(id);
                continue;
            }
            ImVec2 at(sum.x / count, sum.y / count + 40.0f);
            for (int step = 0; step < 20 && taken(at); ++step) at.y += 90.0f;
            pending_positions_[id] = at;
        }
        if (still.size() == waiting.size()) break;  // linked to nothing placed
        waiting = std::move(still);
    }
    if (!pending_positions_.empty()) pending_positions_frames_ = 3;

    std::set<int> kept;
    for (const auto& node : next) kept.insert(node.id);
    for (auto& group : groups_) std::erase_if(group.node_ids, [&](int id) { return !kept.count(id); });

    const auto before = std::move(nodes_);
    nodes_ = std::move(next);
    links_ = std::move(next_links);
    RebuildPinLookup();
    ForgetGoneHubSources();
    SyncDataAfterSwap(before);
    spdlog::info("Replaced the graph with an edited copy ({}): {} nodes, {} links ({} new)", what, nodes_.size(),
                 links_.size(), built.size());
}

// ===== Undo/Redo System =====

const MLNode* NodeEditor::FindNodeById(int node_id) const {
    for (const auto& node : nodes_) {
        if (node.id == node_id) {
            return &node;
        }
    }
    return nullptr;
}

MLNode* NodeEditor::FindNodeById(int node_id) {
    for (auto& node : nodes_) {
        if (node.id == node_id) {
            return &node;
        }
    }
    return nullptr;
}

// ========== Colour coding ==========
// Node colours come from the theme tokens: each category takes one series
// colour (SeriesColour gives 18 distinct ones) in the fixed order below, so
// the canvas, the Node Browser and the node documentation agree.
ImVec4 NodeCategoryColour(NodeCategory category) {
    using cyxwiz::ui::NodeHue;
    NodeHue hue = NodeHue::Neutral;
    switch (category) {
        case NodeCategory::DataSources:
        case NodeCategory::Database:
        case NodeCategory::CloudStorage:
        case NodeCategory::BigData:        hue = NodeHue::DataSources; break;
        case NodeCategory::DataTransform:
        case NodeCategory::JsonXml:        hue = NodeHue::DataTransform; break;
        case NodeCategory::Analytics:
        case NodeCategory::Visualization:
        case NodeCategory::Reporting:      hue = NodeHue::Analytics; break;
        case NodeCategory::Layers:         hue = NodeHue::Layers; break;
        case NodeCategory::Activation:     hue = NodeHue::Activation; break;
        case NodeCategory::Pooling:        hue = NodeHue::Pooling; break;
        case NodeCategory::Normalization:  hue = NodeHue::Normalization; break;
        case NodeCategory::Attention:      hue = NodeHue::Attention; break;
        case NodeCategory::Recurrent:      hue = NodeHue::Recurrent; break;
        case NodeCategory::ShapeOps:       hue = NodeHue::ShapeOps; break;
        case NodeCategory::MergeOps:       hue = NodeHue::MergeOps; break;
        case NodeCategory::Upsampling:     hue = NodeHue::Upsampling; break;
        case NodeCategory::Training:
        case NodeCategory::ModelIO:
        case NodeCategory::MLServices:
        case NodeCategory::Explainability: hue = NodeHue::Training; break;
        case NodeCategory::Regularization: hue = NodeHue::Regularization; break;
        case NodeCategory::Preprocessing:  hue = NodeHue::Preprocessing; break;
        case NodeCategory::DataPipeline:   hue = NodeHue::DataPipeline; break;
        case NodeCategory::TextProcessing: hue = NodeHue::TextProcessing; break;
        case NodeCategory::TimeSeries:     hue = NodeHue::TimeSeries; break;
        case NodeCategory::Audio:          hue = NodeHue::Audio; break;
        case NodeCategory::DNN:            hue = NodeHue::DNN; break;
        case NodeCategory::LanguageTraining:
        case NodeCategory::RL:             hue = NodeHue::RL; break;
        case NodeCategory::Signal:         hue = NodeHue::Signal; break;
        case NodeCategory::Plugin:         hue = NodeHue::Plugin; break;
        default:                           hue = NodeHue::Neutral; break;  // Utility, Workflow, Widgets, Unknown
    }
    return cyxwiz::ui::NodeColour(cyxwiz::ui::CurrentTokens(), hue);
}

unsigned int NodeEditor::GetNodeColor(NodeType type) {
    return cyxwiz::ui::ToU32(NodeCategoryColour(GetNodeCategoryForType(type)));
}
#endif

} // namespace gui
