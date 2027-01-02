#pragma once

// Explore > Profile for an audio dataset, and the Data Input dialog's Profile
// tab: draws core/sound_profile_presentation from the sound index, the
// graph's features and Normalize (the live compile), and the prepared sets in
// cache/audio (read on a background task).

#include "../../core/sound_profile_presentation.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>

namespace cyxwiz {

class LiveGraphCompile;

class SoundProfileView {
public:
    ~SoundProfileView();

    void SetDataset(const std::string& dataset);
    void SetLiveCompile(const LiveGraphCompile* live_compile) { live_compile_ = live_compile; }
    // Writes a node's settings with an undo point; unset, Use in Normalize is
    // not offered.
    using NodeWriter = std::function<bool(int node_id, const std::map<std::string, std::string>& values)>;
    void SetNodeWriter(NodeWriter writer) { node_writer_ = std::move(writer); }
    // Selects a node on the canvas; unset, not offered.
    void SetShowNode(std::function<void(int node_id)> show) { show_node_ = std::move(show); }
    // Explore > Samples with a check's recordings; unset, not offered.
    void SetShowCheck(std::function<void(const std::string& check)> show) { show_check_ = std::move(show); }
    // Prepare with a step for these recordings proposed; unset, not offered.
    void SetFix(std::function<void(const std::string& check, size_t count)> fix) { fix_ = std::move(fix); }
    void Render();

private:
    void Refresh();
    std::string GraphKey() const;
    // Of a table, the one that names the recordings; empty: a set, or no index yet.
    std::string Column() const { return input_.index ? input_.index->column : std::string(); }
    void ListSets();  // the prepared sets, on a task
    void Measure();   // makes the set when there is none, then its statistics, on a task
    void Rebuild() { view_ = sound_profile::Build(input_); }
    void RenderGroups();
    void RenderFindings();
    void RenderBands();
    void RenderSets();

    std::string dataset_;
    const LiveGraphCompile* live_compile_ = nullptr;
    NodeWriter node_writer_;
    std::function<void(int)> show_node_;
    std::function<void(const std::string&)> show_check_;
    std::function<void(const std::string&, size_t)> fix_;
    int norm_node_id_ = -1;
    sound_profile::Input input_;
    sound_profile::View view_;
    uint64_t compile_seen_ = 0;       // the compile graph_key_ is of
    std::string graph_key_;           // GraphKey() then
    std::string measured_key_;        // the one the statistics are of
    bool sets_wanted_ = false;        // list them again
    uint64_t sets_task_ = 0;
    uint64_t stats_task_ = 0;
    bool stopped_ = false;            // the Stop button
    std::shared_ptr<std::atomic<bool>> measuring_;  // set by the task once the set is there
    std::shared_ptr<int> alive_ = std::make_shared<int>(0);
};

}  // namespace cyxwiz
