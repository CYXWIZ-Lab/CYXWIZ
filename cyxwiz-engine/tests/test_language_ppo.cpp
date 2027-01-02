#include "core/language_ppo_step.h"
#include "core/language_ppo_presentation.h"
#include <cyxwiz/sequential.h>
#include "core/training_checkpoint.h"
#include "core/language_model_loader.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
using namespace cyxwiz;
namespace {
void Check(bool ok, const char *error) {
    if (!ok) throw std::runtime_error(error);
}
template <class F> void Reject(F fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("Invalid PPO input accepted.");
}
void Near(float a, float b) {
    Check(std::abs(a - b) < 2e-5f, "PPO numerical mismatch.");
}

using namespace lmppo;
af::array Array(const std::vector<float> &x) {
    return af::array(dim_t(x.size()), x.data());
}
void CheckObjective() {
    Plan p;
    // Two independent rows in time-major storage, non-zero values and a continuing row.
    for (size_t length : {1u, 2u, 5u, 17u})
        for (float lambda : {0.f, .6f, 1.f}) {
            p.lambda = lambda;
            p.gamma = .93f;
            std::vector<float> r(2 * length), v(2 * length);
            for (size_t i = 0; i < r.size(); ++i) {
                r[i] = .1f * std::sin(float(i));
                v[i] = .02f * float(i);
            }
            auto result = Download(Gae(Array(r), Array(v), Array({0, .43f}), 2, length, p));
            for (int row = 0; row < 2; ++row) {
                double gae = 0, next = row ? .43 : 0;
                for (int i = int(length) - 1; i >= 0; --i) {
                    auto k = 2 * i + row;
                    gae = r[k] + p.gamma * next - v[k] + p.gamma * lambda * gae;
                    Near(result[k], float(gae));
                    next = v[k];
                }
            }
        }
    Reject([&] { Gae(Array({1, 2}), Array({0, 0}), Array({0}), 2, 1, p); });
    std::vector<float> logp, adv, value, old, targets;
    for (float sign : {-1.f, 1.f})
        for (float ratio : {.6f, .9f, 1.1f, 1.5f})
            for (float now : {-.06f, .01f, .06f}) {
                logp.push_back(std::log(ratio));
                adv.push_back(sign);
                value.push_back(now);
                old.push_back(0);
                targets.push_back(sign * .12f);
            }
    for (float vc : {0.f, .02f}) {
        p.value_clip = vc;
        auto t = lmppo::Objective(Array(logp), Array(value), Array(old), Array(targets), Array(adv), p);
        auto dl = Download(t.dlogp), dv = Download(t.dvalue), pl = Download(t.policy), vl = Download(t.value);
        for (size_t i = 0; i < dl.size(); ++i) {
            auto loss = [&](double x, double y) {
                double ratio = std::exp(x), v = vc ? std::clamp(y, -double(vc), double(vc)) : y;
                double err = y - targets[i], bound = v - targets[i];
                return -std::min(ratio * adv[i], std::clamp(ratio, 1. - p.clip, 1. + p.clip) * adv[i]) +
                       .5 * p.value_weight * std::max(err * err, bound * bound);
            };
            double x = logp[i], y = value[i], h = 1e-5;
            Near(float(loss(x, y)), pl[i] + p.value_weight * vl[i]);
            Near(float((loss(x + h, y) - loss(x - h, y)) / (2 * h)), dl[i]);
            Near(float((loss(x, y + h) - loss(x, y - h)) / (2 * h)), dv[i]);
        }
    }
    rollout::Batch b;
    b.snapshot.per_group = 1;
    b.snapshot.vocabulary = 5;
    b.snapshot.eos = 4;
    for (int i = 0; i < 2; ++i) {
        auto &g = b.groups.emplace_back();
        g.prompt_ids = {1};
        auto &ans = g.answers.emplace_back();
        ans.actions = {{2, -1, -1, -1}};
        ans.reward = .25f;
    }
    SequentialModel model;
    Tensor critic;
    auto layout = grpo::Pack(b, 2);
    auto frozen = Freeze(model, critic, b, layout, p, {});
    for (float a : frozen.display->advantage)
        Near(a, .25f);
    auto &answer = b.groups[0].answers[0];
    Near(Credit(answer, 0, p).score, .25f);
    p.bootstrap_limit = true;
    Near(Credit(answer, 0, p).score, 0.f);
    answer.stop = rollout::Stop::Eos;
    Near(Credit(answer, 0, p).score, .25f);
    p.beta = NAN;
    Check(!Problem(p, b).empty(), "Invalid beta");
    p.beta = .04f;
    b.metrics.context = 1;
    Check(!Problem(p, b).empty(), "Ambiguous stop");
    p.context_terminal = true;
    Check(Problem(p, b).empty(), "Explicit context horizon");
    std::cout << "GAE, clipping, gradients and single-response checks passed" << std::endl;
}
void Integration(char **argv) {
    rollout::Request request;
    request.policy = {argv[1], argv[2], argv[5], {}};
    request.reference = {argv[3], argv[4], argv[5], {}};
    request.reward = request.reference;
    request.scorer = argv[6];
    request.prompts = argv[7];
    auto batch = rollout::Collect(request);
    std::cout << "Device " << batch->snapshot.route << std::endl;

    Plan p;
    p.passes = 4;
    if (batch->metrics.context) {
        Check(!Problem(p, *batch).empty(), "Undeclared context boundary accepted");
        // This integration fixture scores the capped answer as the complete task.
        p.context_terminal = true;
    }
    auto before = rollout::Export(*batch, batch->snapshot.policy);
    auto execute = [&](const Plan &config, int pause, const std::string &restart = "") {
        Hooks h;
        int step = -1;
        h.report = [&](Trace t) {
            const auto &m = t->metrics;
            step = m.pass;
            std::cout << "step " << step << " policy " << m.policy << " value " << m.value << " drift "
                      << m.drift << " clips " << m.clipped << " value clips " << m.value_clipped << " ratios "
                      << m.low << ".." << m.high << " actions " << m.actions << " chunks " << m.chunks
                      << " peak_logits " << m.peak_logits << std::endl;
            Check(m.actions == batch->metrics.actions && t->targets->returns.size() == m.actions,
                  "Missing PPO targets");
            if (!step) {
                Near(m.low, 1);
                Near(m.high, 1);
                for (float x : t->value)
                    Near(x, 0);
                for (auto &g : batch->groups)
                    for (auto &a : g.answers) {
                        auto i = t->targets->offsets[(&g - batch->groups.data()) * g.answers.size() +
                                                     (&a - g.answers.data())];
                        for (size_t j = 0; j < a.actions.size(); j++) {
                            auto &token = a.actions[j];
                            auto expected = config.beta * (token.reference_logp - token.old_logp);
                            if (j + 1 == a.actions.size()) expected += a.reward;
                            Near(expected, t->targets->reward[i + j]);
                        }
                    }
            }
        };
        h.save = [&] { return step == pause; };
        auto start = std::chrono::steady_clock::now();
        auto run = Train(request, batch, config, argv[8], h, restart);
        std::cout << "split " << config.microbatch << " seconds "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                  << std::endl;
        return run;
    };
    auto full = execute(p, -1);
    Check(full.updates == 4 && full.last->metrics.high > 1.00001f && full.last->metrics.value > 0,
          "No policy or critic update");
    auto paused = execute(p, 2);
    Check(paused.updates == 2 && paused.candidate.empty() && !paused.restart.empty(),
          "Restart was not published");
    auto changed = p;
    changed.gamma = .71f;
    Reject([&] { execute(changed, -1, paused.restart); });
    auto resumed = execute(p, -1, paused.restart);
    std::string error;
    auto a = OpenCheckpoint(full.candidate, error), b = OpenCheckpoint(resumed.candidate, error);
    if (!a || !b) throw std::runtime_error(error);
    Check(a->Identity().loss_type == "PPO" && b->Runtime().optimizer_step_count == 4, "Bad candidate");
    Check(a->ModelPayloadDigest() == b->ModelPayloadDigest(),
          "Resumed actor differs from uninterrupted weights");
    Check(a->Runtime().plan.loss_parameters.at("critic") == b->Runtime().plan.loss_parameters.at("critic"),
          "Resumed critic differs");
    Check(full.last->logp == resumed.last->logp && full.last->value == resumed.last->value,
          "Resumed predictions differ");
    std::cout << "Exact restart passed. Candidate " << full.candidate << std::endl;
    auto split = p;
    split.microbatch = 1;
    split.passes = 1;
    auto single = execute(split, -1);
    Near(single.last->metrics.loss, float(a->Runtime().loss_history.front()));
    auto next = request;
    next.policy.checkpoint = full.candidate;
    auto fresh = rollout::Collect(next);
    Check(fresh->snapshot.policy != batch->snapshot.policy, "Candidate unchanged.");
    auto again = Train(next, fresh, split, argv[8]);
    Check(std::any_of(again.last->targets->old_value.begin(), again.last->targets->old_value.end(),
                      [](float v) { return v != 0.f; }),
          "Critic reset on warm start");
    // Keep a valid continuation after the first sampled action. A frozen,
    // nonzero value head must supply the tail without the full-answer score.
    std::vector<rollout::Prompt> short_prompts;
    for (const auto &g : batch->groups)
        if (g.prompt_ids.size() + 1 < batch->snapshot.context)
            short_prompts.push_back({g.id, g.prompt, batch->snapshot.format});
    if (!short_prompts.empty()) {
        next.prompts.clear();
        next.max_tokens = 1;
        auto short_batch = rollout::Collect(next, short_prompts);
        Plan cut;
        cut.passes = 1;
        cut.bootstrap_limit = true;
        auto boot = Train(next, short_batch, cut, argv[8]);
        auto &targets = *boot.last->targets;
        bool nonzero = false;
        size_t i = 0;
        for (const auto &group : short_batch->groups)
            for (const auto &answer : group.answers) {
                const auto &tok = answer.actions.front();
                Near(targets.reward[i], cut.beta * (tok.reference_logp - tok.old_logp));
                nonzero |= std::abs(targets.reward[i] - targets.returns[i]) > 1.e-6f;
                ++i;
            }
        Check(nonzero, "Missing continuation value");
        std::cout << "Nonzero bootstrap passed" << std::endl;
    }
    Hooks cancel;
    bool stop = false;
    cancel.worker.cancelled = [&] { return stop; };
    cancel.report = [&](Trace t) { stop = t->metrics.pass == 1; };
    Reject([&] { Train(request, batch, p, argv[8], cancel); });
    Check(stop, "Cancellation not exercised");
    // Exercise cancellation during staged publication.
    bool publishing = false;
    Hooks late;
    late.worker.progress = [&](const std::string &stage, size_t, size_t) {
        if (stage == "Saving private restart") publishing = true;
    };
    late.worker.cancelled = [&] { return publishing; };
    late.save = [] { return true; };
    auto pending = std::filesystem::path(argv[8]) / ("cancel-" + std::to_string(
                       std::chrono::steady_clock::now().time_since_epoch().count()));
    Check(std::filesystem::create_directory(pending), "Missing cancellation folder");
    Reject([&] { Train(request, batch, p, pending.string(), late); });
    Check(publishing && std::filesystem::is_empty(pending), "Unpublished PPO run left files behind");
    std::filesystem::remove(pending);
    Reject([&] { Train(request, batch, p, request.policy.checkpoint); });
    Check(before == rollout::Export(*batch, batch->snapshot.policy), "Original batch changed.");
}
} // namespace
int main(int argc, char **argv) try {
    CheckObjective();
    if (argc != 1) {
        Check(argc == 9, "Pass policy graph/checkpoint, reference graph/checkpoint, project, scorer, "
                         "prompts, output folder.");
        Integration(argv);
    }
    std::cout << "PPO checks passed" << std::endl;
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
