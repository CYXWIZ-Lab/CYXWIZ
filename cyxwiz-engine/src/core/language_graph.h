#pragma once
#include "graph_model.h"
#include "language_training_phase.h"
#include "grpo_trainer.h"
#include "language_ppo.h"
#include <algorithm>

namespace cyxwiz::language_graph {
inline bool IsNode(const ::gui::MLNode &n) {
  return ::gui::IsLanguageTrainingNode(n.type);
}
inline bool Present(const std::vector<::gui::MLNode> &nodes) {
  return std::any_of(nodes.begin(), nodes.end(), IsNode);
}
enum class Method { PPO, GRPO, Reward };
struct Plan {
  Method method = Method::PPO;
  rollout::Request input;
  lmppo::Plan ppo;
  grpo::Plan grpo;
  feedback::Options fit;
  std::string output, signature;
  int cycles = 1;
  int Passes() const {
    return method == Method::Reward ? fit.epochs : ppo.passes;
  }
  int Updates() const { return cycles * Passes(); }
};
struct Compilation {
  Plan plan;
  int node = -1;
  std::string error;
};
Compilation Compile(const std::vector<::gui::MLNode> &,
                    const std::vector<::gui::NodeLink> &,
                    const std::string &root = {});
bool LinkAllowed(const ::gui::MLNode &from, const ::gui::NodePin &source,
                 const ::gui::MLNode &to, const ::gui::NodePin &target);
void AppendWorkflow(Method, std::vector<::gui::MLNode> &,
                    std::vector<::gui::NodeLink> &, int &nextNode, int &nextPin,
                    int &nextLink);
struct Update {
  int cycle = 0, pass = 0, step = 0;
  uint32_t seed = 0;
  float reward = 0, loss = 0, value = 0, kl = 0;
  size_t clips = 0, actions = 0;
  std::string version;
};
struct Hooks {
  rollout::Hooks worker;
  std::function<bool()> save;
  std::function<void(const Update &, rollout::Result)> report;
  std::function<void(const std::string &)> checkpoint;
  std::function<void(Phase)> phase;
};
struct Result {
  std::string path;
  int updates = 0;
  bool restart = false;
};
Result Run(const Plan &, const Hooks &hooks = {},
           const std::string &restart = {}, bool debug = false);
} // namespace cyxwiz::language_graph
