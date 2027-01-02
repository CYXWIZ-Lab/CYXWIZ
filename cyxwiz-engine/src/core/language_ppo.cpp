#include "language_ppo_step.h"
#include "language_rollout_internal.h"
#include "frozen_decoder.h"
#include "language_cycle_internal.h"
#include <cyxwiz/optimizers/adam.h>
#include <chrono>
#include <fstream>

namespace cyxwiz::lmppo {
using feedback::frozen::Check;
using feedback::frozen::FileId;
using Json = nlohmann::json;
namespace fs = std::filesystem;
static void Poll(const rollout::Hooks &h) {
    if (h.cancelled && h.cancelled()) throw std::runtime_error("PPO stopped. Candidate discarded.");
}
std::string Contract(const Plan &p) {
    return Json{{"version", 1},
                {"passes", p.passes},
                {"microbatch", p.microbatch},
                {"clip", p.clip},
                {"value_clip", p.value_clip},
                {"gamma", p.gamma},
                {"lambda", p.lambda},
                {"beta", p.beta},
                {"value_weight", p.value_weight},
                {"normalize", p.normalize},
                {"bootstrap_limit", p.bootstrap_limit},
                {"context_terminal", p.context_terminal},
                {"rate", p.rate}}
        .dump();
}
Tensor Critic(const CheckpointView &);
TrainingCheckpointState Candidate(const rollout::Request &r, const rollout::Batch &b, const Plan &p,
                                  const std::string &id, Tensor &critic) {
    std::string error;
    auto source = OpenCheckpoint(r.policy.checkpoint, error);
    if (!source) throw std::runtime_error(error);
    critic = Critic(*source);
    TrainingCheckpointState state;
    state.identity = source->Identity();
    state.preparation = source->Preparation();
    state.tokenizer = source->Tokenizer();
    auto &identity = state.identity;
    auto &runtime = state.runtime;
    auto &plan = runtime.plan;
    auto &s = b.snapshot;
    identity.run_id = id;
    identity.loss_type = plan.loss = "PPO";
    identity.optimizer_type = plan.optimizer = "Adam";
    identity.scheduler_type.clear();
    std::map<std::string, std::string> files, hashes;
    if (!r.prompts.empty()) {
        files.emplace("prompts", r.prompts);
        hashes.emplace("prompts", feedback::frozen::FileId(r.prompts));
    }
    identity.dataset_manifest_json = DataFilesManifestJson(files, hashes);
    identity.dataset_fingerprint = feedback::Digest(identity.dataset_manifest_json);
    identity.partition_fingerprint = s.prompt_set;
    runtime.initialized_from = r.policy.checkpoint;
    plan.execution_device = s.route;
    plan.strict = true;
    plan.batch_size = p.microbatch;
    plan.learning_rate = p.rate;
    plan.epochs = p.passes;
    plan.loss_parameters = {{"ppo_contract", Contract(p)},
                            {"policy", s.policy},
                            {"reference", s.reference},
                            {"scorer", s.scorer},
                            {"reward_decoder", s.reward_decoder},
                            {"tokenizer", s.tokenizer},
                            {"prompt_set", s.prompt_set},
                            {"seed", std::to_string(s.seed)},
                            {"batch", b.seal},
                            {"route", s.route},
                            {"status", "unevaluated candidate"}};
    return state;
}
Tensor Critic(const CheckpointView &view) {
    if (view.Identity().loss_type != "PPO") return {};
    const auto &settings = view.Runtime().plan.loss_parameters;
    Check(settings.count("ppo_contract") && settings.count("critic"), "Incompatible PPO value head.");
    auto w = Json::parse(settings.at("critic")).get<std::vector<float>>();
    Check(!w.empty() && w.size() <= 1048576 &&
              std::all_of(w.begin(), w.end(), [](float x) { return std::isfinite(x); }),
          "Invalid PPO value head.");
    return Tensor({w.size()}, w.data(), DataType::Float32);
}
void SaveFrozen(const fs::path &root, const rollout::Batch &batch, const Frozen &f, TrainingRunPlan &plan) {
    const auto &t = *f.display;
    const auto file = root / "targets.bin", data = root / "rollout.json";
    std::ofstream out(file, std::ios::binary);
    for (const auto *v : {&t.reward, &t.old_value, &t.returns, &t.advantage})
        out.write(reinterpret_cast<const char *>(v->data()), std::streamsize(v->size() * sizeof(float)));
    out.close();
    Check(bool(out), "Could not write PPO targets.");
    std::ofstream stream(data, std::ios::binary);
    stream << rollout::Export(batch, batch.snapshot.policy);
    stream.close();
    Check(bool(stream), "Could not write PPO rollout.");
    plan.loss_parameters["targets_sha256"] = FileId(file);
    plan.loss_parameters["rollout_sha256"] = FileId(data);
}
// Only immutable data from the same verified behavior batch may accompany a restart.
Frozen LoadFrozen(const fs::path &root, const grpo::Layout &layout, const TrainingRunPlan &plan) {
    const auto &meta = plan.loss_parameters;
    auto file = root / "targets.bin";
    Check(fs::file_size(file) == 4 * layout.actions * sizeof(float) &&
              FileId(file) == meta.at("targets_sha256") &&
              FileId(root / "rollout.json") == meta.at("rollout_sha256"),
          "PPO restart payload changed.");
    auto d = std::make_shared<Targets>();
    d->offsets = layout.offsets;
    std::ifstream in(file, std::ios::binary);
    auto read = [&](std::vector<float> &values) {
        values.resize(layout.actions);
        in.read(reinterpret_cast<char *>(values.data()), std::streamsize(values.size() * sizeof(float)));
        Check(bool(in) && std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }),
              "Invalid PPO target payload.");
        return af::array(dim_t(values.size()), values.data());
    };
    return {read(d->reward), read(d->old_value), read(d->returns), read(d->advantage), d};
}
std::string Problem(const Plan &p, const rollout::Batch &b) {
    if (b.groups.empty() || b.snapshot.per_group < 1) return "Collect at least one response per prompt.";
    if (p.passes < 1 || p.passes > 12 || p.microbatch < 1 || p.microbatch > 64)
        return "Use 1–12 passes and 1–64 answers per microbatch.";
    if (!(p.clip > 0 && p.clip < 1 && p.value_clip >= 0 && p.value_clip <= 1 && p.rate > 0 && p.rate <= 1))
        return "Check policy clip, value clip and Adam learning rate.";
    if (!(p.gamma > 0 && p.gamma <= 1 && p.lambda >= 0 && p.lambda <= 1 && p.beta >= 0 && p.beta <= 10 &&
          p.value_weight > 0 && p.value_weight <= 10))
        return "Check discount, GAE, KL weight and value weight.";
    if (b.metrics.context && !p.context_terminal)
        return "Declare full context a task boundary or collect shorter answers.";
    return {};
}
Result Train(const rollout::Request &r, rollout::Result first, const Plan &p, const std::string &parent,
             const Hooks &hooks, const std::string &restart) {
    auto &h = hooks.worker;
    Poll(h);
    Check(first && !r.policy.checkpoint.empty() && r.policy.package.empty(),
          "Train from a policy graph and checkpoint.");
    Check(!parent.empty() && fs::is_directory(parent), "Choose a parent folder for PPO.");
    auto id = "ppo-" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    auto directory = fs::canonical(parent) / id;
    const auto &start = first->snapshot;
    auto valid = rollout::Validate(*first, start.policy);
    auto problem = Problem(p, *first);
    Check(problem.empty(), problem);
    Check(!valid.context || p.context_terminal, "Ambiguous context boundary.");
    if (p.bootstrap_limit)
        for (const auto &g : first->groups)
            for (const auto &a : g.answers)
                Check(a.stop != rollout::Stop::Limit ||
                          g.prompt_ids.size() + a.actions.size() < start.context,
                      "No continuation at full context. Use a task horizon or collect fewer tokens.");
    rollout::CheckSources(*first, r, directory.string());
    auto ctx = feedback::frozen::SelectDevice();
    ScopedActiveExecutionDeviceContext active;
    ScopedExecutionDeviceContext scope(ctx);
    Check(ctx.route_identity == start.route, "Device changed. Recollect on this device.");
    Tensor critic;
    auto state = Candidate(r, *first, p, id, critic);
    auto &runtime = state.runtime;
    auto status = [&](const std::string &text) {
        Poll(h);
        if (h.progress) h.progress(text, runtime.optimizer_step_count, p.passes);
    };
    feedback::frozen::Encoder policy(r.policy, {h.cancelled, status, {}});
    Check(policy.id == start.policy && policy.loaded.tokenizer->Sha256() == start.tokenizer,
          "Policy changed. Collect again.");
    auto &model = *policy.loaded.model;
    auto &layers = *policy.layers;
    auto layout = grpo::Pack(*first, p.microbatch);
    AdamOptimizer adam(p.rate);
    Frozen frozen;
    std::string error;
    if (restart.empty()) {
        status("Freezing critic and response targets");
        frozen = Freeze(layers, critic, *first, layout, p, h);
    } else {
        status("Verifying restart and restoring Adam");
        auto saved = OpenCheckpoint(restart, error);
        if (!saved) throw std::runtime_error(error);
        const auto &previous = saved->Runtime();
        const auto &meta = previous.plan.loss_parameters;
        Check(saved->Identity().loss_type == "PPO" && meta.at("status") == "ppo restart" &&
                  previous.optimizer_step_count > 0 && previous.optimizer_step_count < p.passes,
              "Choose an unfinished PPO restart.");
        for (const auto &[key, value] : runtime.plan.loss_parameters)
            if (key != "status")
                Check(meta.count(key) && meta.at(key) == value,
                      "Restart mismatch in " + key + ". Reopen the same batch and settings.");
        frozen = LoadFrozen(saved->Path().parent_path(), layout, previous.plan);
        critic = Critic(*saved);
        TrainingCheckpointState restored;
        if (!saved->LoadTrainingState(model, adam, restored, error)) throw std::runtime_error(error);
        runtime.optimizer_step_count = runtime.completed_epoch = previous.optimizer_step_count;
        runtime.loss_history = previous.loss_history;
        grpo::RequireFinite(model.GetTrainableParameters());
    }
    Result result;
    const int begin = runtime.optimizer_step_count;
    for (int i = begin; i <= p.passes; ++i) {
        status(i ? "Measuring updated policy and value" : "Checking replay and initial values");
        grpo::Gradients grad;
        auto report = std::make_shared<Report>(
            Replay(layers, critic, *first, layout, frozen, p, h, i < p.passes ? &grad : nullptr));
        auto &m = report->metrics;
        m.pass = i;
        if (!i)
            Check(std::max(std::abs(1.f - m.low), std::abs(m.high - 1.f)) <= 1e-5f,
                  "Initial PPO ratio differs from one. Recollect before training.");
        if (i > begin) runtime.loss_history.push_back(m.loss);
        result.last = report;
        if (hooks.report) hooks.report(report);
        Poll(h);
        if (i == p.passes || (i > 0 && hooks.save && hooks.save())) break;
        status("Applying actor and critic update");
        auto parameters = model.GetTrainableParameters();
        Check(!parameters.empty() && parameters.emplace(critic_key, critic).second,
              "Missing trainable policy or conflicting value head.");
        for (auto &[name, tensor] : parameters)
            Check(grad.count(name) && grad.at(name).Shape() == tensor.Shape(),
                  "Missing or mismatched PPO gradient for " + name);
        grpo::RequireFinite(grad);
        adam.Step(parameters, grad);
        grpo::RequireFinite(parameters);
        critic = std::move(parameters.at(critic_key));
        parameters.erase(critic_key);
        model.SetParameters(parameters);
        runtime.completed_epoch = ++runtime.optimizer_step_count;
    }
    const bool saving = runtime.optimizer_step_count < p.passes;
    status("Rechecking frozen sources");
    rollout::CheckSources(*first, r, directory.string());
    Check(fs::create_directory(directory), "Run folder already exists.");
    const auto stage = directory / "pending";
    Check(fs::create_directory(stage), "Cannot create PPO staging folder.");
    // Only the freshly created staging directory belongs to this run. A late
    // cancellation must not leave reversible tokens or unpublished weights.
    struct Pending {
        fs::path stage;
        bool published = false;
        ~Pending() {
            if (published) return;
            std::error_code ignored;
            fs::remove_all(stage, ignored);
            fs::remove(stage.parent_path(), ignored);
        }
    } pending{stage};
    auto &settings = runtime.plan.loss_parameters;
    settings["critic"] = Json(Download(critic.GetRowMajorFlatArray(), true)).dump();
    if (saving) {
        settings["status"] = "ppo restart";
        SaveFrozen(stage, *first, frozen, runtime.plan);
    }
    status(saving ? "Saving private restart" : "Saving unevaluated candidate");
    auto kind = saving ? CheckpointKind::Resume : CheckpointKind::Best;
    if (!SaveTrainingCheckpoint(stage / "checkpoint", kind, model, adam, state, error))
        throw std::runtime_error(error);
    Poll(h);
    auto destination = directory / (saving ? "restart" : "candidate");
    fs::rename(stage, destination);
    pending.published = true;
    (saving ? result.restart : result.candidate) = (destination / "checkpoint").string();
    result.updates = runtime.optimizer_step_count;
    return result;
}
} // namespace cyxwiz::lmppo
