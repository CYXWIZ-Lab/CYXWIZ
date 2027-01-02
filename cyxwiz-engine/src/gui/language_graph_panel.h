#pragma once
#include "../core/language_graph.h"
#include <optional>
#include "../core/training_flow_presentation.h"

namespace cyxwiz::language_graph::panel {
struct Candidate {
  Method method;
  std::string checkpoint;
};
// UI thread only. The candidate belongs to the project session that trained it.
const Candidate* LatestCandidate();
bool Active();
training_flow::RunSnapshot FlowSnapshot();
bool Paused();
bool CanSave();
void Pause(bool);
void Stop(bool keep);
void Toolbar();
void Show();
void Shutdown();
struct DebugResult {
  uint64_t hash;
  std::string failure;
};
std::optional<DebugResult> Render();
bool Start(const std::vector<::gui::MLNode> &,
           const std::vector<::gui::NodeLink> &, const std::string &root,
           std::string &error, const std::string &restart = {},
           bool debug = false, uint64_t hash = 0);
} // namespace cyxwiz::language_graph::panel
