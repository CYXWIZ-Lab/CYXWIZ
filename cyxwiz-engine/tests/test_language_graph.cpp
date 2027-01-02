#include "core/frozen_decoder.h"
#include "core/extension_node_document.h"
#include "core/graph_document.h"
#include "core/language_node_types.h"
#include "core/language_model_loader.h"
#include "core/training_flow_presentation.h"
#include "core/node_metadata_registry.h"
#include <nlohmann/json.hpp>
#include "core/graph_compiler.h"
#include "core/language_graph.h"
#include "core/training_checkpoint.h"
#include <iostream>
#include <set>

namespace lg = cyxwiz::language_graph;
using cyxwiz::feedback::frozen::Check;
namespace {
struct Graph {
  std::vector<gui::MLNode> nodes;
  std::vector<gui::NodeLink> links;
  Graph(lg::Method method, char **args) {
    int n = 1, p = 100, l = 500;
    lg::AppendWorkflow(method, nodes, links, n, p, l);
    for (auto &node : nodes) {
      auto &values = node.parameters;
      auto fill = [&](std::string k, int i) {
        if (values.count(k))
          values[k] = args ? args[i] : "fixture";
      };
      bool ref = node.type == gui::NodeType::LanguageReference;
      fill("graph", ref ? 3 : 1);
      fill("checkpoint", ref ? 4 : 2);
      fill("scorer", 6);
      fill("prompts", 7);
      fill("pairs", 7);
      fill("folder", 8);
      if (values.count("cycles")) {
        values["cycles"] = "2";
        values["passes"] = "2";
      }
      if (values.count("context_terminal"))
        values["context_terminal"] = "true";
    }
  }
  lg::Plan Plan(const std::string &root = {}) const {
    auto c = lg::Compile(nodes, links, root);
    Check(c.error.empty(), c.error);
    return c.plan;
  }
};
void Contract(lg::Method m) {
  Graph g(m, nullptr);
  auto plan = g.Plan();
  Check(plan.method == m, "Wrong route");
  cyxwiz::GraphCompiler compiler;
  auto result = compiler.Compile(g.nodes, g.links);
  Check(result.is_valid, result.error_message);
  auto by_id = [](const auto &items, int id) -> const auto & {
    auto it = std::find_if(items.begin(), items.end(),
                           [id](const auto &x) { return x.id == id; });
    Check(it != items.end(), "Missing workflow endpoint");
    return *it;
  };
  gui::MLNode ordinary;
  ordinary.type = gui::NodeType::Dense;
  for (const auto &link : g.links) {
    const auto &from = by_id(g.nodes, link.from_node);
    const auto &to = by_id(g.nodes, link.to_node);
    const auto &out = by_id(from.outputs, link.from_pin);
    auto in = by_id(to.inputs, link.to_pin);
    Check(lg::LinkAllowed(from, out, to, in), "Link rejected");
    Check(!lg::LinkAllowed(from, out, ordinary, in) &&
              !lg::LinkAllowed(ordinary, out, to, in),
          "Mixed language and ordinary link accepted");
    Check(!lg::LinkAllowed(to, in, from, out), "Reversed ports accepted");
    in.name += "_other";
    Check(!lg::LinkAllowed(from, out, to, in), "Wrong port name accepted");
    Check(lg::LinkAllowed(ordinary, out, ordinary, in),
          "Language rule interfered with ordinary links");
    in.name = out.name;
    in.type = out.type == gui::PinType::Tensor ? gui::PinType::Labels
                                               : gui::PinType::Tensor;
    Check(!lg::LinkAllowed(from, out, to, in), "Wrong port type accepted");
  }
  namespace tf = cyxwiz::training_flow;
  tf::GraphInputs in;
  in.nodes = &g.nodes;
  in.shown_links = &g.links;
  auto flow = tf::BuildFlowGraph(in);
  Check(flow.kind == tf::RunKind::Language && flow.readout_node >= 0, "Missing language flow");
  tf::RunSnapshot snapshot;
  snapshot.kind = tf::RunKind::Language;
  snapshot.phase = m == lg::Method::Reward ? lg::Phase::Fit : lg::Phase::Collect;
  auto frame = tf::Present(flow, snapshot);
  Check(frame.active && frame.moving && !frame.gradients, "Collection or fit motion");
  for (const auto& link : flow.links)
    if (link.route == tf::LinkFlow::Route::Input)
      Check(tf::EffectiveMotion(link, frame) == tf::Motion::Forward, "Missing input flow");
  snapshot.state = tf::RunState::Paused;
  Check(!tf::Present(flow, snapshot).moving, "Paused lights still moving");
  snapshot.state = tf::RunState::Running;
  snapshot.phase = lg::Phase::UpdatePolicy;
  snapshot.reward = .25f;
  frame = tf::Present(flow, snapshot);
  int trainable = 0;
  for (const auto &link : flow.links) {
    const auto motion = tf::EffectiveMotion(link, frame);
    if (motion == tf::Motion::ForwardAndBack) {
      ++trainable;
      Check(link.route == tf::LinkFlow::Route::Policy || link.route == tf::LinkFlow::Route::Batch,
            "Gradient on a frozen or reference wire");
    }
  }
  Check(trainable == (m == lg::Method::Reward ? 0 : 2), "Incorrect policy update route");
  if (trainable) Check(!frame.readout.empty() && !tf::MomentAt(flow.kind, .1, frame.gradients).forward,
                       "Policy update must show return motion");
  snapshot.phase = lg::Phase::Publish;
  frame = tf::Present(flow, snapshot);
  for (const auto &link : flow.links)
    Check((tf::EffectiveMotion(link, frame) == tf::Motion::Forward) ==
              (link.route == tf::LinkFlow::Route::Output), "Checkpoint flow");
  Check(!tf::Present(flow, {}).active, "Flow did not stop");

  using Json = nlohmann::json;
  Json doc = {{"nodes", Json::array()}, {"links", Json::array()}};
  auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
  Check(registry.GetByCategory(gui::NodeCategory::LanguageTraining).size() == 11,
        "Language catalog is incomplete");
  for (auto &node : g.nodes) {
    const auto* meta = registry.GetMetadata(node.type);
    Check(meta && meta->IsImplemented() && !meta->icon.empty() &&
          node.category == gui::NodeCategory::LanguageTraining && node.extension_type_id.empty() &&
          cyxwiz::WriteExtensionBlock(node).is_null(), "Language node still depends on a plugin");
    doc["nodes"].push_back({{"id",node.id},{"name",node.name},{"type",int(node.type)},
                            {"parameters",node.parameters}});
  }
  auto index = [&](int id, int pin, bool input) {
    for (auto& n : g.nodes) if (n.id == id) {
      auto& ports = input ? n.inputs : n.outputs;
      for (size_t i = 0; i < ports.size(); ++i) if (ports[i].id == pin) return int(i);
    }
    throw std::runtime_error("Missing test port");
  };
  for (auto& l : g.links)
    doc["links"].push_back({{"id",l.id},{"from_node",l.from_node},{"to_node",l.to_node},
        {"from_pin",l.from_pin},{"to_pin",l.to_pin},{"from_pin_index",index(l.from_node,l.from_pin,false)},
        {"to_pin_index",index(l.to_node,l.to_pin,true)}});
  auto check_document = [&] {
    cyxwiz::GraphDocument reopened;
    std::string error;
    Check(cyxwiz::ParseGraphDocument(doc.dump(), reopened, error), error);
    auto compiled = lg::Compile(reopened.nodes, reopened.links);
    Check(compiled.error.empty() && compiled.plan.signature == plan.signature, "Graph round trip " + compiled.error);
  };
  check_document();
  for (size_t i = 0; i < g.nodes.size(); ++i) {
    auto old = g.nodes[i];
    old.extension_type_id = "cyxwiz.language:" + std::string(lg::Role(old.type));
    old.type = gui::NodeType::PluginCustom;
    old.extension_version = "1";
    old.extension_content_hash = "language-v1";
    doc["nodes"][i]["type"] = int(old.type);
    doc["nodes"][i]["extension"] = cyxwiz::WriteExtensionBlock(old);
  }
  check_document();
  doc["nodes"][0]["extension"]["version"] = "unknown";
  cyxwiz::GraphDocument rejected;
  std::string error;
  Check(!cyxwiz::ParseGraphDocument(doc.dump(), rejected, error), "Stale extension accepted");
  auto bad = g;
  bad.links.pop_back();
  Check(!compiler.Compile(bad.nodes, bad.links).is_valid,
        "Missing connection accepted");
  bad = g;
  bad.links.push_back(g.links[0]);
  Check(!lg::Compile(bad.nodes, bad.links).error.empty(), "Duplicate link");
  bad = g;
  std::swap(bad.links[0].from_pin, bad.links[1].from_pin);
  Check(!lg::Compile(bad.nodes, bad.links).error.empty(), "Mismatched pins");
  auto setting = [&](const char *key, const char *text) {
    auto edited = g;
    bool found = false;
    for (auto &node : edited.nodes)
      if (node.parameters.count(key)) {
        node.parameters[key] = text;
        found = true;
      }
    Check(found, key);
    return lg::Compile(edited.nodes, edited.links).error.empty();
  };
  Check(setting("rate", "2.5e-4"), "Scientific learning rate rejected");
  for (auto invalid : {"", "+0.1", " 0.1", "0.1 ", "0,1", "0x1p-2",
                       "0.1junk", "nan", "1e400", "1e-400"})
    Check(!setting("rate", invalid), "Malformed learning rate accepted");
  Check(setting("seed", "4294967295") && !setting("seed", "-1") &&
            !setting("seed", "4294967296"),
        "Unsigned seed boundaries");
  if (m == lg::Method::Reward)
    return;
  Check(setting("kl", "0e-5") && !setting("kl", "1e-100"),
        "Zero and underflow must be distinct");
  for (auto key : {"cycles", "passes", "microbatch", "answers", "tokens",
                   "rate", "clip", "kl", "seed"}) {
    bad = g;
    for (auto &n : bad.nodes)
      if (n.parameters.count(key))
        n.parameters[key] = "nan";
    Check(!lg::Compile(bad.nodes, bad.links).error.empty(), key);
  }
  for (auto &n : g.nodes)
    if (n.parameters.count("answers"))
      n.parameters["answers"] = "1";
  Check(lg::Compile(g.nodes, g.links).error.empty() == (m == lg::Method::PPO),
        "Group minimum");
}
void Integration(lg::Method m, char **args) {
  Graph g(m, args);
  auto plan = g.Plan(args[5]);
  lg::Hooks h;
  std::vector<int> steps;
  std::vector<lg::Phase> phases;
  h.phase = [&](lg::Phase phase) { phases.push_back(phase); };
  std::set<std::string> ids;
  std::string boundary;
  int stopAt = -1;
  h.report = [&](auto &u, cyxwiz::rollout::Result b) {
    Check(u.seed == plan.input.seed + u.cycle - 1 &&
              u.version == b->snapshot.policy,
          "Stale input");
    Check(std::isfinite(u.loss) && std::isfinite(u.kl) && u.actions > 0,
          "Non-finite metric");
    steps.push_back(u.step);
    ids.insert(u.version);
    std::cout << b->snapshot.route << " cycle " << u.cycle << " pass " << u.pass
              << " step " << u.step << " reward " << u.reward << " loss "
              << u.loss << " KL " << u.kl << std::endl;
  };
  h.save = [&] { return steps.back() == stopAt; };
  h.checkpoint = [&](const std::string &path) {
    if (steps.back() == 2)
      boundary = path;
  };
  auto run = [&](const std::string &resume = "") {
    steps.clear();
    return lg::Run(plan, h, resume);
  };
  auto preview = lg::Run(plan, h, {}, true);
  Check(preview.path.empty() && preview.updates == 0 && steps == std::vector<int>{0},
        "Debug must stop before the first optimizer step");
  Check(std::find(phases.begin(), phases.end(), lg::Phase::UpdatePolicy) == phases.end(),
        "Debug should never report a policy update");
  phases.clear();
  auto full = run();
  Check(std::count(phases.begin(), phases.end(), lg::Phase::Collect) == 2 &&
        std::count(phases.begin(), phases.end(), lg::Phase::UpdatePolicy) == 4 &&
        std::count(phases.begin(), phases.end(), lg::Phase::Publish) == 2, "Missing training phases");
  {
    auto loaded = cyxwiz::LoadLanguageModel(cyxwiz::LanguageModelLoadRequest::Candidate(full.path, args[5]), {}, {});
    Check(loaded.model && loaded.tokenizer && loaded.graph_path.empty() && loaded.loader_node_id < 0,
          "Saved policy must load for generation without editing its graph");
  }
  Check(steps == std::vector<int>{0, 1, 2, 2, 3, 4} && ids.size() == 2 &&
            !full.restart && !boundary.empty(),
        "Cycle progression");
  auto original = boundary;
  stopAt = 3;
  auto interrupted = run();
  Check(interrupted.updates == 3 && interrupted.restart,
        "Missing private restart");
  auto changed = plan;
  changed.input.seed++;
  bool refused = false;
  try {
    lg::Run(changed, h, interrupted.path);
  } catch (const std::exception &) {
    refused = true;
  }
  Check(refused, "Changed seed accepted");
  stopAt = -1;
  for (auto &path : {interrupted.path, original}) {
    auto resumed = run(path);
    Check(steps.front() == (path == original ? 2 : 3) && resumed.updates == 4 &&
              !resumed.restart,
          "Resume position");
    std::string error;
    auto a = cyxwiz::OpenCheckpoint(full.path, error),
         b = cyxwiz::OpenCheckpoint(resumed.path, error);
    Check(a && b, error);
    Check(a->ModelPayloadDigest() == b->ModelPayloadDigest() &&
              a->Runtime().loss_history == b->Runtime().loss_history,
          "Model or history mismatch");
    if (m == lg::Method::PPO)
      Check(a->Runtime().plan.loss_parameters.at("critic") ==
                b->Runtime().plan.loss_parameters.at("critic"),
            "Value head mismatch");
    using cyxwiz::feedback::frozen::FileId;
    Check(FileId(a->Path() / "optimizer/state.bin") ==
              FileId(b->Path() / "optimizer/state.bin"),
          "Adam mismatch");
  }
  std::cout << (m == lg::Method::PPO ? "PPO" : "GRPO")
            << " exact cycle and mid-cycle restart passed" << std::endl;
}
} // namespace
int main(int argc, char **argv) try {
  for (auto m : {lg::Method::Reward, lg::Method::PPO, lg::Method::GRPO}) {
    Contract(m);
    if (argc == 10 && m == lg::Method::Reward) {
      Graph graph(m, argv);
      for (auto &n : graph.nodes) {
        if (n.parameters.count("pairs")) n.parameters["pairs"] = argv[9];
        if (n.parameters.count("epochs")) n.parameters["epochs"] = "2";
      }
      auto plan = graph.Plan(argv[5]);
      auto result = lg::Run(plan);
      namespace feedback = cyxwiz::feedback;
      auto scorer = feedback::Restore(feedback::Read(result.path));
      Check(result.updates == 2 && !scorer.weights.empty() &&
            scorer.decoder_id == feedback::frozen::Identity(plan.input.reference) &&
            std::isfinite(scorer.best.validation.loss), "Invalid graph reward model");
      std::cout << "Reward graph passed on " << scorer.device << std::endl;
    }
    if ((argc == 9 || argc == 10) && m != lg::Method::Reward)
      Integration(m, argv);
  }
  Check(argc == 1 || argc == 9 || argc == 10,
        "Expected graph, checkpoint, reference graph, reference checkpoint, "
        "project, scorer, prompts, output and optional reviewed pairs");
  std::cout << "Language graph checks passed" << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
