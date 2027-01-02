#include "frozen_decoder.h"
#include "language_cycle_internal.h"
#include "language_graph.h"
#include "language_ppo_step.h"
#include "language_rollout_internal.h"
#include "optimizer_step.h"
#include <chrono>
#include <cyxwiz/optimizers/adam.h>
#include <fstream>
#include <optional>

namespace cyxwiz::language_graph {
namespace {
using feedback::frozen::Check;
using feedback::frozen::FileId;
namespace fs = std::filesystem;
using Json = nlohmann::json;
void Poll(const Hooks &h) {
  if (h.worker.cancelled && h.worker.cancelled())
    throw std::runtime_error("Language training stopped.");
}
std::string Inputs(const Plan &p, const std::string &route, const std::string &policy,
                   const std::string &reference, const std::string &scorer) {
  const auto &r = p.input;
  return feedback::Digest(
      Json::array({p.signature, route, policy,
                   reference, scorer, FileId(r.prompts),
                   p.cycles, p.Passes(), r.seed, r.per_group, r.max_tokens,
                   lmppo::Contract(p.ppo), p.grpo.per_token})
          .dump());
}
void SafeOutput(const Plan &p, const fs::path &out) {
  for (auto d : {&p.input.policy, &p.input.reference})
    if (!d->checkpoint.empty()) {
      const auto source = fs::canonical(d->checkpoint);
      const auto target = fs::weakly_canonical(out);
      auto rel = target.lexically_relative(source);
      if (rel.empty()) continue; // separate Windows volumes
      Check(*rel.begin() == "..",
            "Choose an output folder outside source checkpoints.");
    }
}
Result Fit(const Plan &p, const Hooks &h, const fs::path &out, bool debug) {
  const auto &req = p.input;
  auto pairs = feedback::Import(feedback::Read(req.prompts), req.seed);
  auto issue = feedback::Describe(pairs).Blocker();
  Check(issue.empty(), issue);
  if (debug) {
    feedback::frozen::Encoder model(req.reference,
                                    {h.worker.cancelled, {}, {}});
    for (auto &pair : pairs) {
      Poll(h);
      model.Encode(pair.prompt);
      model.Encode(pair.first);
      model.Encode(pair.second);
    }
    return {};
  }
  if (h.phase) h.phase(Phase::Fit);
  int epoch = 0;
  auto scorer = feedback::Train(req.reference, pairs, p.fit,
                                {h.worker.cancelled,
                                 [&](const std::string &s) {
                                   if (h.worker.progress)
                                     h.worker.progress(s, epoch, p.fit.epochs);
                                 },
                                 [&](const feedback::Epoch &e) {
                                   ++epoch;
                                   Update u;
                                   u.cycle = 1;
                                   u.pass = u.step = epoch;
                                   u.loss = float(e.train.loss);
                                   u.value = float(e.validation.loss);
                                   u.reward = float(e.validation.margin);
                                   if (h.report)
                                     h.report(u, {});
                                 }});
  Poll(h);
  if (h.worker.progress)
    h.worker.progress("Evaluating selected scorer on held-out pairs", epoch, p.fit.epochs);
  if (h.phase) h.phase(Phase::Verify);
  scorer.test = feedback::Evaluate(req.reference, pairs, scorer,
                                   {h.worker.cancelled, {}, {}});
  auto artifact = feedback::Freeze(scorer);
  Poll(h);
  Check(fs::create_directory(out), "Run directory already exists.");
  auto file = out / "reward.json";
  if (h.phase) h.phase(Phase::Publish);
  feedback::Write(file.string(), artifact);
  return {file.string(), epoch, false};
}
struct Stage {
  fs::path path;
  ~Stage() {
    if (!path.empty()) {
      std::error_code ec;
      fs::remove_all(path, ec);
    }
  }
};
} // namespace
Result Run(const Plan &p, const Hooks &h, const std::string &restart,
           bool debug) {
  Poll(h);
  const bool ppo = p.method == Method::PPO;
  const auto &r = p.input;
  Check(!p.signature.empty() && p.cycles >= 1 && p.cycles <= 1000 &&
            p.Passes() > 0 && p.Passes() <= 1000,
        "Invalid training graph.");
  Check(!p.output.empty() && fs::is_directory(p.output),
        "Choose an existing output folder.");
  const std::string id =
      std::string(ppo                        ? "ppo-"
                  : p.method == Method::GRPO ? "grpo-"
                                             : "reward-") +
      std::to_string(
          std::chrono::system_clock::now().time_since_epoch().count());
  auto out = fs::canonical(p.output) / id;
  SafeOutput(p, out);
  auto ctx = feedback::frozen::SelectDevice();
  ScopedActiveExecutionDeviceContext active;
  ScopedExecutionDeviceContext scope(ctx);
  if (p.method == Method::Reward) {
    Check(restart.empty(), "Reward fitting starts a new run.");
    return Fit(p, h, out, debug);
  }
  Check(p.Passes() <= 12 && (ppo || p.grpo.passes == p.ppo.passes),
        "Invalid pass count.");
  int step = 0;
  auto status = [&](const std::string &s) {
    Poll(h);
    if (h.worker.progress)
      h.worker.progress(s, step, p.Updates());
  };
  status("Loading policy and frozen sources");
  feedback::frozen::Encoder policy(r.policy, {h.worker.cancelled, status, {}});
  using feedback::frozen::Identity;
  const auto reference = Identity(r.reference);
  const auto scorer = FileId(r.scorer);
  const auto key = Inputs(p, ctx.route_identity, policy.id, reference, scorer);
  auto collect = rollout::MakeCollector(
      r, rollout::ReadPrompts(feedback::Read(r.prompts)));
  auto &model = *policy.loaded.model;
  auto &layers = *policy.layers;
  Tensor critic;
  AdamOptimizer adam(p.ppo.rate);
  TrainingCheckpointState state;
  std::string error, prior, expected;
  auto restore = [&](const std::string &path, int required) {
    auto view = OpenCheckpoint(path, error);
    if (!view)
      throw std::runtime_error(error);
    const auto &rt = view->Runtime();
    auto &meta = rt.plan.loss_parameters;
    Check(meta.at("graph_inputs") == key &&
              meta.at("status") == "graph restart" &&
              view->Identity().loss_type == (ppo ? "PPO" : "GRPO") &&
              rt.plan.epochs == p.Updates() && rt.optimizer_step_count > 0 &&
              rt.optimizer_step_count < p.Updates() &&
              int(rt.loss_history.size()) == rt.optimizer_step_count &&
              (required < 0 || required == rt.optimizer_step_count),
          "Restart does not match this graph, device or run position.");
    if (!view->LoadTrainingState(model, adam, state, error))
      throw std::runtime_error(error);
    if (ppo)
      critic = lmppo::Critic(*view);
    grpo::RequireFinite(model.GetTrainableParameters());
    state.identity.run_id = id;
  };
  int skip = 0;
  if (!restart.empty()) {
    status("Validating restart");
    auto view = OpenCheckpoint(restart, error);
    if (!view)
      throw std::runtime_error(error);
    const auto &rt = view->Runtime();
    const auto &meta = rt.plan.loss_parameters;
    Check(meta.at("graph_inputs") == key &&
              meta.at("status") == "graph restart" &&
              rt.optimizer_step_count > 0 &&
              rt.optimizer_step_count < p.Updates(),
          "Inputs or device changed since this restart.");
    step = rt.optimizer_step_count;
    skip = step % p.Passes();
    if (skip) {
      // Regenerate the exact behavior batch using the cycle's initial weights.
      // Never predict old probabilities or PPO targets with the updated policy.
      prior = meta.at("cycle_origin");
      expected = meta.at("last_batch");
      if (step > skip) {
        Check(!prior.empty(), "Missing cycle checkpoint.");
        restore(prior, step - skip);
      }
    } else {
      prior = fs::canonical(restart).string();
      restore(prior, step);
    }
  }
  auto forward = [&](const std::string &s, size_t n, size_t total) {
    status(s + (total ? "  " + std::to_string(n) + "/" + std::to_string(total)
                      : ""));
  };
  rollout::Hooks worker{h.worker.cancelled, forward};
  for (int k = step / p.Passes(); k < p.cycles; ++k) {
    if (h.phase) h.phase(Phase::Collect);
    status("Collecting cycle " + std::to_string(k + 1));
    // Bind replay to the preceding policy payload, even when two runs
    // shared a recipe, device and cycle number.
    const auto version = k ? feedback::Digest(key + "-" + std::to_string(k) +
                         FileId(fs::path(prior) / "model/parameters.bin")) : policy.id;
    auto batch = collect(policy, version, r.seed + uint32_t(k), worker);
    const auto &s = batch->snapshot;
    Check(s.policy == version && s.route == ctx.route_identity &&
              s.tokenizer == policy.loaded.tokenizer->Sha256() &&
              s.seed == r.seed + uint32_t(k) &&
              s.reference == reference &&
              s.scorer == scorer && s.reward_decoder == s.reference,
          "Rollout identity changed.");
    if (h.phase) h.phase(Phase::Verify);
    status("Verifying fresh responses");
    // The collector already verified the seal, masks, random streams and replay
    // KL.
    if (skip)
      Check(batch->seal == expected,
            "Cannot reproduce the saved rollout. No update applied.");
    auto issue =
        ppo ? lmppo::Problem(p.ppo, *batch) : grpo::Problem(p.grpo, *batch);
    Check(issue.empty(), issue);
    if (ppo && p.ppo.bootstrap_limit)
      for (auto &group : batch->groups)
        for (auto &answer : group.answers)
          Check(answer.stop != rollout::Stop::Limit ||
                    group.prompt_ids.size() + answer.actions.size() < s.context,
                "No continuation available for token-limit bootstrap.");
    if (!k) {
      state = ppo ? lmppo::Candidate(r, *batch, p.ppo, id, critic)
                  : grpo::Candidate(r, *batch, p.grpo, id);
      state.runtime.plan.epochs = p.Updates();
      state.runtime.plan.loss_parameters["graph_inputs"] = key;
      state.runtime.plan.loss_parameters["cycles"] = std::to_string(p.cycles);
    }
    auto layout = ppo ? grpo::Pack(*batch, p.ppo.microbatch)
                      : grpo::Prepare(*batch, p.grpo);
    lmppo::Frozen frozen;
    if (ppo)
      frozen = lmppo::Freeze(layers, critic, *batch, layout, p.ppo, worker);
    if (skip)
      restore(restart, step);
    bool saving = false;
    for (int i = skip; i <= p.Passes(); ++i) {
      status(i ? "Measuring policy update"
               : "Checking initial likelihood ratios");
      grpo::Gradients gradients;
      auto grad = i < p.Passes() && !debug ? &gradients : nullptr;
      if (h.phase) h.phase(grad ? Phase::UpdatePolicy : Phase::Verify);
      Update u{k + 1,  i, step, s.seed, float(batch->metrics.reward),
               0,      0, 0,    0,      batch->metrics.actions,
               version};
      float low, high;
      if (ppo) {
        auto m = lmppo::Replay(layers, critic, *batch, layout, frozen, p.ppo,
                               worker, grad)
                     .metrics;
        u.loss = m.policy;
        u.value = m.value;
        u.kl = m.drift;
        u.clips = m.clipped;
        low = m.low;
        high = m.high;
        if (i > skip)
          state.runtime.loss_history.push_back(m.loss);
      } else {
        auto m = grpo::Replay(model, layout, s, p.grpo, worker, grad).metrics;
        u.loss = m.loss;
        u.kl = m.kl;
        u.clips = m.clipped;
        low = m.low;
        high = m.high;
        if (i > skip)
          state.runtime.loss_history.push_back(m.loss);
      }
      if (!i)
        Check(std::max(std::abs(low - 1), std::abs(high - 1)) <= 1e-5f,
              "Initial policy ratio differs from one.");
      if (h.report)
        h.report(u, batch);
      Poll(h);
      if (debug)
        return {};
      saving = step > 0 && step < p.Updates() && h.save && h.save();
      if (i == p.Passes() || saving)
        break;
      status("Applying Adam update");
      auto params = model.GetTrainableParameters();
      if (ppo)
        Check(params.emplace(lmppo::critic_key, critic).second,
              "Conflicting value head.");
      Check(!params.empty() && gradients.size() == params.size(),
            "Incomplete gradient set.");
      for (auto &[name, t] : params)
        Check(gradients.count(name) && gradients.at(name).Shape() == t.Shape(),
              "Gradient mismatch in " + name);
      grpo::RequireFinite(gradients);
      if (ppo) {
        adam.Step(params, gradients);
        grpo::RequireFinite(params);
        critic = std::move(params.at(lmppo::critic_key));
        params.erase(lmppo::critic_key);
        model.SetParameters(params);
      } else {
        ApplyOptimizerStep(model, adam, gradients, {});
        grpo::RequireFinite(model.GetTrainableParameters());
      }
      state.runtime.completed_epoch = state.runtime.optimizer_step_count =
          ++step;
    }
    skip = 0;
    if (h.phase) h.phase(Phase::Publish);
    status("Checking sources and publishing checkpoint");
    Check(Inputs(p, ctx.route_identity, Identity(r.policy), Identity(r.reference), FileId(r.scorer)) == key,
          "Source files changed during training.");
    if (!fs::exists(out))
      Check(fs::create_directory(out), "Cannot create run folder.");
    const bool final = step == p.Updates();
    auto &meta = state.runtime.plan.loss_parameters;
    meta["status"] = final ? "unevaluated candidate" : "graph restart";
    meta["cycle_origin"] = step % p.Passes() ? prior : "";
    meta["last_batch"] = batch->seal;
    meta["last_behavior_policy"] = version;
    meta["last_seed"] = std::to_string(s.seed);
    if (!ppo) meta["batches"] = std::to_string(p.cycles);
    if (ppo)
      meta["critic"] =
          Json(lmppo::Download(critic.GetRowMajorFlatArray(), true)).dump();
    auto temp = out / "pending";
    Check(fs::create_directory(temp),
          "Cannot create a private checkpoint stage.");
    Stage stage{temp};
    if (!SaveTrainingCheckpoint(temp / "checkpoint",
                                final ? CheckpointKind::Best
                                      : CheckpointKind::Resume,
                                model, adam, state, error))
      throw std::runtime_error(error);
    Poll(h);
    auto dest = out / (final    ? "candidate"
                       : saving ? "restart"
                                : "cycle-" + std::to_string(k + 1));
    fs::rename(temp, dest);
    stage.path.clear();
    prior = (dest / "checkpoint").string();
    if (h.checkpoint)
      h.checkpoint(prior);
    if (final || saving)
      return {prior, step, !final};
  }
  throw std::runtime_error("No policy updates.");
}
} // namespace cyxwiz::language_graph
