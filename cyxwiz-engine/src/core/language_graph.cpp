#include "language_graph.h"
#include "language_node_types.h"
#include "node_value_reader.h"
#include "node_metadata_registry.h"
#include "graph_node_factory.h"
#include "sha256_digest.h"
#include <charconv>
#include <cmath>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <type_traits>
namespace cyxwiz::language_graph {
namespace {
using ::gui::CreateGraphNode;
using ::gui::MLNode;
using ::gui::NodeLink;
using ::gui::NodePin;
using Ports = std::vector<PortDefinition>;
void Require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
using Nodes = std::vector<MLNode>;
template <class T> T Number(const MLNode &n, const char *key, T lo, T hi) {
  auto &v = n.parameters.at(key);
  T x{};
  bool valid;
  if constexpr (std::is_integral_v<T>) {
    const auto parsed = std::from_chars(v.data(), v.data() + v.size(), x);
    valid = parsed.ec == std::errc{} && parsed.ptr == v.data() + v.size();
  } else {
    // Floating from_chars requires macOS 26. Keep the saved decimal syntax
    // independent of locale and reject nonzero values that underflow to zero.
    valid = !v.empty() && v.front() != '+' &&
            v.find_first_not_of("0123456789eE.+-") == std::string::npos &&
            ReadNodeNumber(v, x) && std::isfinite(x) &&
            (x != 0 || v.find_first_of("123456789") >= v.find_first_of("eE"));
  }
  Require(valid && x >= lo && x <= hi,
          std::string("Check ") + key + " (" + std::to_string(lo) + " to " +
              std::to_string(hi) + ").");
  return x;
}
bool Flag(const MLNode &n, const char *k) {
  auto &v = n.parameters.at(k);
  Require(v == "true" || v == "false" || v == "1" || v == "0",
          std::string("Check ") + k);
  return v == "true" || v == "1";
}
} // namespace
bool LinkAllowed(const MLNode &from, const NodePin &source,
                 const MLNode &to, const NodePin &target) {
  // Use the editor's resolved endpoints, including a proposed input that
  // may not be in the graph yet. Ordinary links keep their own type rules.
  if (!IsNode(from))
    return !IsNode(to);
  return IsNode(to) && !source.is_input && target.is_input &&
         source.type == target.type && source.name == target.name;
}
void AppendWorkflow(Method method, Nodes &nodes, std::vector<NodeLink> &links,
                    int &ni, int &pi, int &li) {
  Require(nodes.empty() && links.empty(), "Open an empty canvas first.");
  NodeMetadataRegistry::Instance().Initialize();
  auto add = [&](const char *role, int x, int y) {
    const auto type = TypeForRole(role);
    const auto* metadata = NodeMetadataRegistry::Instance().GetMetadata(type);
    Require(metadata != nullptr, "Unknown language training role.");
    auto n = CreateGraphNode(type, metadata->name, ni, pi);
    n.initial_pos_x = float(40 + 295 * x);
    n.initial_pos_y = float(40 + 190 * y);
    nodes.push_back(std::move(n));
  };
  if (method == Method::Reward) {
    add("Pairs", 0, 0);
    add("Reference", 0, 1);
    add("FitReward", 1, 0);
    add("Output", 2, 0);
  } else {
    add("Prompts", 0, 0);
    add("Policy", 0, 1);
    add("Reference", 0, 2);
    add("Scorer", 1, 2);
    add("Rollouts", 1, 1);
    add("Adam", 2, 0);
    add(method == Method::PPO ? "PPO" : "GRPO", 2, 1);
    add("Output", 3, 1);
  }
  for (auto &dest : nodes)
    for (auto &input : dest.inputs)
      for (auto &src : nodes)
        for (auto &output : src.outputs)
          if (output.name == input.name)
            links.push_back({li++, src.id, output.id, dest.id, input.id});
}
Compilation Compile(const Nodes &nodes, const std::vector<NodeLink> &links,
                    const std::string &root) {
  Compilation c;
  auto &p = c.plan;
  auto &r = p.input;
  try {
    NodeMetadataRegistry::Instance().Initialize();
    std::map<std::string, const MLNode *> roles;
    std::set<int> ids, pins, used;
    std::map<int, std::pair<int, std::string>> outputs;
    nlohmann::json signature;
    Require(nodes.size() <= 8 && links.size() <= 8,
            "Use one language training workflow per graph.");
    for (auto &n : nodes) {
      c.node = n.id;
      const auto* metadata = NodeMetadataRegistry::Instance().GetMetadata(n.type);
      const std::string role_name(Role(n.type));
      Require(IsNode(n) && metadata && !role_name.empty(),
              "Use only language training nodes in this workflow.");
      Require(ids.insert(n.id).second && roles.emplace(role_name, &n).second,
              "Repeated node or role.");
      auto inspect = [&](const auto &actual, const Ports &expected, bool in) {
        Require(actual.size() == expected.size(),
                "Recreate the node to restore its ports.");
        for (size_t i = 0; i < actual.size(); ++i) {
          auto &pin = actual[i];
          Require(pin.is_input == in && pin.type == expected[i].type &&
                      pin.name == expected[i].name &&
                      pins.insert(pin.id).second,
                  "Invalid language port.");
          if (!in)
            outputs.emplace(pin.id, std::make_pair(n.id, pin.name));
        }
      };
      inspect(n.inputs, metadata->inputs, true);
      inspect(n.outputs, metadata->outputs, false);
      for (auto &spec : metadata->parameters)
        Require(n.parameters.count(spec.name) != 0,
                "Missing setting " + spec.name);
      signature[role_name] = n.parameters;
    }
    c.node = -1;
    Require(roles.count("PPO") + roles.count("GRPO") +
                    roles.count("FitReward") ==
                1,
            "Choose exactly one training objective.");
    p.method = roles.count("PPO")    ? Method::PPO
               : roles.count("GRPO") ? Method::GRPO
                                     : Method::Reward;
    bool fit = p.method == Method::Reward;
    Require(roles.size() == (fit ? 4 : 8) && roles.count("Output"),
            "Complete the language graph, including Training output.");
    for (auto &n : nodes)
      for (auto &pin : n.inputs) {
        c.node = n.id;
        auto it = std::find_if(links.begin(), links.end(), [&](auto &link) {
          return link.to_node == n.id && link.to_pin == pin.id;
        });
        Require(it != links.end(), "Connect " + pin.name + ".");
        auto src = outputs.find(it->from_pin);
        Require(src != outputs.end() && src->second.first == it->from_node &&
                    src->second.second == pin.name,
                "Wrong source for " + pin.name + ".");
        used.insert(it->id);
      }
    Require(used.size() == links.size(),
            "Remove duplicate or dangling connections.");
    auto role = [&](const char *name) -> const MLNode & {
      Require(roles.count(name) != 0, std::string("Missing ") + name);
      c.node = roles.at(name)->id;
      return *roles.at(name);
    };
    auto path = [&](const MLNode &n, const char *key, bool optional = false) {
      auto v = n.parameters.at(key);
      if (optional && v.empty())
        return std::string{};
      Require(!v.empty() && v.find('\0') == std::string::npos,
              std::string("Choose ") + key + ".");
      std::filesystem::path f(v);
      if (f.is_relative() && !root.empty())
        f = std::filesystem::path(root) / f;
      return f.lexically_normal().string();
    };
    p.output = path(role("Output"), "folder");
    auto &ref = role("Reference");
    r.reference.package = path(ref, "package", true);
    if (r.reference.package.empty()) {
      r.reference.graph = path(ref, "graph");
      r.reference.checkpoint = path(ref, "checkpoint");
    } else
      Require(ref.parameters.at("graph").empty() &&
                  ref.parameters.at("checkpoint").empty(),
              "Choose either package or graph and checkpoint.");
    r.reference.project_root = root;
    r.reward = r.reference;
    auto &data = role(fit ? "Pairs" : "Prompts");
    r.prompts = path(data, fit ? "pairs" : "prompts");
    r.seed = Number(data, "seed", 0u, UINT32_MAX);
    if (fit) {
      auto &head = role("FitReward");
      p.fit.epochs = Number(head, "epochs", 1, 1000);
      p.fit.rate = Number(head, "rate", 1.e-8f, 1.f);
    } else {
      auto &model = role("Policy");
      r.policy = {path(model, "graph"), path(model, "checkpoint"), root, {}};
      r.scorer = path(role("Scorer"), "scorer");
      auto &batch = role("Rollouts");
      r.per_group =
          Number(batch, "answers", p.method == Method::PPO ? 1 : 2, 64);
      r.max_tokens = Number(batch, "tokens", 1, 8192);
      auto &a = p.ppo;
      auto &g = p.grpo;
      a.rate = g.rate = Number(role("Adam"), "rate", 1.e-8f, 1.f);
      auto &t = role(p.method == Method::PPO ? "PPO" : "GRPO");
      p.cycles = Number(t, "cycles", 1, 1000);
      a.passes = g.passes = Number(t, "passes", 1, 12);
      a.microbatch = g.microbatch = Number(t, "microbatch", 1, 64);
      a.clip = g.clip = Number(t, "clip", .000001f, .999999f);
      a.beta = g.beta = Number(t, "kl", 0.f, 10.f);
      if (p.method == Method::PPO) {
        a.gamma = Number(t, "discount", .000001f, 1.f);
        a.lambda = Number(t, "lambda", 0.f, 1.f);
        a.value_clip = Number(t, "value_clip", 0.f, 1.f);
        a.value_weight = Number(t, "value_weight", .000001f, 10.f);
        a.normalize = Flag(t, "normalize");
        a.bootstrap_limit = Flag(t, "bootstrap");
        a.context_terminal = Flag(t, "context_terminal");
      } else
        g.per_token = Flag(t, "per_token");
    }
    signature["schema"] = 1;
    signature["root"] = root;
    Sha256Hasher hash;
    std::string error;
    if (!hash.Update(signature.dump(), error) || !hash.Finish(p.signature, error))
      throw std::runtime_error(error);
    c.node = -1;
  } catch (const std::exception &e) {
    c.error = e.what();
  }
  return c;
}
} // namespace cyxwiz::language_graph
