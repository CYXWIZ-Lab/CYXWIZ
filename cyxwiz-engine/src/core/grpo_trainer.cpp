#include "grpo_step.h"
#include "language_rollout_internal.h"
#include "frozen_decoder.h"
#include "optimizer_step.h"
#include "language_cycle_internal.h"
#include <chrono>

namespace cyxwiz::grpo {
using feedback::frozen::Check;
namespace fs = std::filesystem;
static void Poll(const rollout::Hooks& h) {
    if (h.cancelled && h.cancelled()) throw std::runtime_error("GRPO stopped. Candidate discarded.");
}
TrainingCheckpointState Candidate(const rollout::Request& r, const rollout::Batch& b, const Plan& p,
                                  const std::string& id) {
    std::string error;
    auto source = OpenCheckpoint(r.policy.checkpoint, error);
    if (!source) throw std::runtime_error(error);
    TrainingCheckpointState state;
    state.identity = source->Identity();
    state.preparation = source->Preparation();
    state.tokenizer = source->Tokenizer();
    auto& identity = state.identity;
    auto& runtime = state.runtime;
    auto& plan = runtime.plan;
    auto& s = b.snapshot;
    identity.run_id = id;
    identity.loss_type = plan.loss = "GRPO";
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
    plan.epochs = p.batches * p.passes;
    plan.loss_parameters = {{"status", "unevaluated candidate"},
                            {"clip", std::to_string(p.clip)},
                            {"beta", std::to_string(p.beta)},
                            {"weight", p.per_token ? "token" : "answer"},
                            {"normalization", "population, zero if sd <= 1e-8"},
                            {"passes", std::to_string(p.passes)},
                            {"batches", std::to_string(p.batches)},
                            {"seed", std::to_string(s.seed)},
                            {"per_group", std::to_string(s.per_group)},
                            {"max_tokens", std::to_string(s.max_tokens)},
                            {"policy", s.policy},
                            {"reference", s.reference},
                            {"reward_decoder", s.reward_decoder},
                            {"scorer", s.scorer},
                            {"tokenizer", s.tokenizer},
                            {"prompt_set", s.prompt_set},
                            {"first_batch", b.seal}};
    return state;
}
Result Train(const rollout::Request& r, rollout::Result first, const Plan& p, const std::string& parent,
             const rollout::Hooks& h, const std::function<void(Trace)>& report) {
    Poll(h);
    Check(first && !r.policy.checkpoint.empty() && r.policy.package.empty(),
          "Train from a policy graph and checkpoint.");
    Check(!parent.empty() && fs::is_directory(parent), "Choose a folder for the new GRPO run.");
    auto id = "grpo-" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    auto directory = fs::canonical(parent) / id;
    const auto& start = first->snapshot;
    rollout::Validate(*first, start.policy);
    auto issue = Problem(p, *first);
    Check(issue.empty(), issue);
    rollout::CheckSources(*first, r, directory.string());
    auto ctx = feedback::frozen::SelectDevice();
    ScopedActiveExecutionDeviceContext active;
    ScopedExecutionDeviceContext scope(ctx);
    Check(ctx.route_identity == start.route, "Device changed. Recollect on this device.");
    auto state = Candidate(r, *first, p, id);
    auto& runtime = state.runtime;
    auto status = [&](const std::string& text) {
        Poll(h);
        if (h.progress) h.progress(text, runtime.optimizer_step_count, runtime.plan.epochs);
    };
    feedback::frozen::Encoder policy(r.policy, {h.cancelled, status, {}});
    Check(policy.id == start.policy && policy.loaded.tokenizer->Sha256() == start.tokenizer,
          "Policy changed. Collect again.");
    auto& model = *policy.loaded.model;
    // Keep deterministic evaluation semantics for likelihoods and backpropagation.
    // Adam owns only the private policy. Resampling never borrows its reference weights.
    AdamOptimizer adam(p.rate);
    auto collect = p.batches > 1 ? rollout::MakeCollector(r, *first) : rollout::Collector{};
    Result result;
    auto batch = first;
    for (int k = 0; k < p.batches; ++k) {
        if (k) {
            status("Collecting fresh responses");
            const auto version =
                feedback::Digest(id + ":" + std::to_string(runtime.optimizer_step_count) + ":" + batch->seal);
            batch = collect(policy, version, start.seed + uint32_t(k), h);
            const auto& s = batch->snapshot;
            Check(s.policy == version && s.reference == start.reference &&
                      s.reward_decoder == start.reward_decoder && s.scorer == start.scorer &&
                      s.prompt_set == start.prompt_set && s.tokenizer == start.tokenizer &&
                      s.route == start.route,
                  "Frozen rollout inputs changed. Update discarded.");
        }
        auto layout = Prepare(*batch, p);
        for (int i = 0; i <= p.passes; ++i) {
            status(i ? "Evaluating updated policy" : "Checking initial likelihood ratios");
            Gradients gradients;
            auto trace = std::make_shared<Report>(
                Replay(model, layout, batch->snapshot, p, h, i < p.passes ? &gradients : nullptr));
            trace->batch = batch;
            auto& m = trace->metrics;
            m.batch = k + 1;
            m.pass = i;
            m.reward = float(batch->metrics.reward);
            if (!i)
                Check(std::max(std::abs(1.f - m.low), std::abs(m.high - 1.f)) <= 1e-5f,
                      "Initial ratio differs from one. Recollect before training.");
            else
                runtime.loss_history.push_back(m.loss);
            result.last = trace;
            if (report) report(trace);
            Poll(h);
            if (i == p.passes) break;
            status("Applying one Adam update");
            RequireFinite(gradients);
            for (auto& [name, tensor] : model.GetTrainableParameters())
                Check(gradients.count(name) > 0, "Missing gradient for " + name);
            ApplyOptimizerStep(model, adam, gradients, {});
            RequireFinite(model.GetTrainableParameters());
            runtime.completed_epoch = ++runtime.optimizer_step_count;
        }
    }
    status("Rechecking frozen sources");
    rollout::CheckSources(*first, r, directory.string());
    runtime.plan.loss_parameters["last_batch"] = batch->seal;
    Poll(h);
    Check(fs::create_directory(directory), "Run folder already exists.");
    auto path = directory / "candidate";
    std::string error;
    if (!SaveTrainingCheckpoint(path, CheckpointKind::Best, model, adam, state, error))
        throw std::runtime_error(error);
    result.candidate = path.string();
    result.updates = runtime.optimizer_step_count;
    return result;
}
} // namespace cyxwiz::grpo