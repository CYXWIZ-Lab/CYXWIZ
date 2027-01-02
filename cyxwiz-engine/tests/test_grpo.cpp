#include "core/grpo_step.h"
#include "core/training_checkpoint.h"
#include "core/language_model_loader.h"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
using namespace cyxwiz;
namespace {
void Check(bool ok, const char* error) {
    if (!ok) throw std::runtime_error(error);
}
template <class F> void Reject(F fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Invalid GRPO input accepted.");
}
void Near(float a, float b) {
    Check(std::abs(a - b) < 2e-5f, "GRPO numerical mismatch.");
}
void Objective() {
    rollout::Batch b;
    auto& s = b.snapshot;
    s.per_group = 2;
    s.vocabulary = 5;
    s.eos = 4;
    s.blocked = {0};
    for (int i = 0; i < 2; ++i) {
        auto& g = b.groups.emplace_back();
        g.prompt_ids = {1, 2};
        for (int j = 0; j < 2; ++j) {
            auto& a = g.answers.emplace_back();
            a.reward = float(i * 20 + j);
            auto lp = -std::log(3.f);
            a.actions.push_back({uint32_t(j + 1), lp, lp, lp});
            if (j) a.actions.push_back({4, -std::log(4.f), -std::log(4.f), -std::log(4.f)});
        }
    }
    grpo::Plan p;
    auto run = [&](bool clipped) {
        auto layout = grpo::Prepare(b, p);
        grpo::Pass pass(layout, s, p);
        for (auto& c : layout.chunks) {
            size_t rows = c.rows.size(), t = c.length + 1;
            std::vector<float> x(rows * t * 5, 0);
            auto grad = pass.Evaluate(c, Tensor({rows, t, 5}, x.data(), DataType::Float32), true);
            auto a = grad.GetRowMajorFlatArray();
            Check(size_t(a.elements()) == x.size(), "Gradient size");
            a.host(x.data());
            for (size_t row = 0; row < rows; ++row) {
                auto d = x.data() + row * t * 5;
                for (int j = 0; j < 5; ++j)
                    Near(d[j], 0);
                Near(d[5], 0);
                Near(d[9], 0);
                float w = p.per_token ? 1.f / 6.f : 1.f / (4 * c.length);
                float sign = c.length == 1 ? 1.f : -1.f;
                Near(d[5 + c.indices[row] % 5], clipped ? 0.f : sign * w * 2.f / 3);
                Near(d[8], clipped ? 0.f : -sign * w / 3);
                if (c.length == 2) Near(d[14], -w * .75f);
            }
        }
        auto result = pass.Finish();
        Check(result.metrics.actions == 6 && result.metrics.clipped == (clipped ? 4 : 0),
              "Wrong clipping branch.");
        Near(result.metrics.kl, 0);
        if (!clipped) Near(result.metrics.loss, p.per_token ? -1.f / 3.f : 0.f);
        for (int i = 0; i < 4; ++i)
            Near(result.advantages[i], i % 2 ? 1.f : -1.f);
    };
    run(false);
    p.microbatch = 1;
    run(false);
    p.per_token = true;
    run(false);
    for (auto& g : b.groups) {
        g.answers[0].actions[0].old_logp -= std::log(.5f);
        g.answers[1].actions[0].old_logp -= std::log(1.5f);
    }
    run(true);
    // Reorder whole prompts and answer slots. A flat group contributes only KL,
    // including when the reward surrogate for its siblings is clipped.
    std::swap(b.groups.front(), b.groups.back());
    run(true);
    std::swap(b.groups[0].answers[0], b.groups[0].answers[1]);
    for (auto& answer : b.groups[1].answers) {
        answer.reward = .3f;
        answer.actions[0].reference_logp = std::log(.5f);
    }
    b.metrics.constant_groups = 1;
    p.microbatch = 3;
    auto mixed = grpo::Prepare(b, p);
    grpo::Pass evaluate(mixed, s, p);
    for (auto& c : mixed.chunks) {
        const auto rows = c.rows.size(), t = c.length + 1;
        std::vector<float> logits(rows * t * 5, 0);
        auto grad = evaluate.Evaluate(c, Tensor({rows, t, 5}, logits.data(), DataType::Float32), true);
        grad.GetRowMajorFlatArray().host(logits.data());
        for (size_t j = 0; j < rows; ++j)
            if (c.rows[j] >= 2) {
                const size_t chosen = c.indices[j] % 5;
                Near(logits[(j * t + 1) * 5 + chosen], -p.beta * .5f * (2.f / 3) / 6);
            }
    }
    auto report = evaluate.Finish();
    Near(report.advantages[0], 1);
    Near(report.advantages[1], -1);
    Near(report.advantages[2], 0);
    Near(report.advantages[3], 0);
    Near(report.metrics.kl, (.5f - std::log(1.5f)) / 3);
    Check(report.metrics.clipped == 2, "Flat answers counted as clipped.");
    p.clip = NAN;
    Reject([&] { grpo::Prepare(b, p); });
    p.clip = .2f;
    b.metrics.constant_groups = 2;
    Reject([&] { grpo::Prepare(b, p); });
    b.metrics.constant_groups = 0;
    b.groups[1].answers.back().reward = NAN;
    Reject([&] { grpo::Prepare(b, p); });
    b.groups[1].answers.pop_back();
    Reject([&] { grpo::Prepare(b, p); });
}
void Integration(char** argv) {
    rollout::Request request;
    request.policy = {argv[1], argv[2], argv[5], {}};
    request.reference = {argv[3], argv[4], argv[5], {}};
    request.reward = request.reference;
    request.scorer = argv[6];
    request.prompts = argv[7];
    auto batch = rollout::Collect(request);
    std::cout << "Device " << batch->snapshot.route << std::endl;
    grpo::Plan plan;
    plan.passes = 2;
    const auto original = rollout::Export(*batch, batch->snapshot.policy);
    std::vector<float> previous;
    for (int split : {1, 4}) {
        plan.microbatch = split;
        auto begin = std::chrono::steady_clock::now();
        std::vector<float> current;
        auto result = grpo::Train(request, batch, plan, argv[8], {}, [&](grpo::Trace trace) {
            auto& m = trace->metrics;
            std::cout << "pass " << m.pass << " loss " << m.loss << " ratio " << m.low << ".." << m.high
                      << " peak_logits " << m.peak_logits << " chunks " << m.chunks << std::endl;
            current.push_back(m.loss);
        });
        std::cout << "split " << split << " seconds "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count()
                  << std::endl;
        Check(result.updates == 2 && current.size() == 3 && result.last->metrics.high > 1.00001f,
              "Missing update.");
        if (split > 1)
            for (size_t i = 0; i < current.size(); ++i)
                Near(current[i], previous[i]);
        previous = current;
        std::string error;
        auto checkpoint = OpenCheckpoint(result.candidate, error);
        if (!checkpoint) throw std::runtime_error(error);
        Check(checkpoint->Identity().loss_type == "GRPO" && checkpoint->Runtime().optimizer_step_count == 2,
              "Checkpoint state");
        std::cout << "Candidate " << result.candidate << std::endl;
        auto next = request;
        next.policy.checkpoint = result.candidate;
        auto replay = rollout::Collect(next);
        Check(replay->snapshot.policy != batch->snapshot.policy, "Candidate unchanged.");
    }
    plan.batches = 2;
    plan.passes = 1;
    auto fresh = grpo::Train(request, batch, plan, argv[8]);
    Check(fresh.updates == 2 && fresh.last->batch->snapshot.seed != batch->snapshot.seed &&
              fresh.last->batch->snapshot.reference == batch->snapshot.reference,
          "Resampling failed.");
    bool stop = false;
    rollout::Hooks h;
    h.cancelled = [&] { return stop; };
    Reject([&] {
        grpo::Train(request, batch, plan, argv[8], h,
                    [&](grpo::Trace trace) { stop = trace->metrics.pass == 1; });
    });
    Check(stop, "Cancellation not exercised.");
    Reject([&] { grpo::Train(request, batch, plan, request.policy.checkpoint); });
    request.seed++;
    Reject([&] { grpo::Train(request, batch, plan, argv[8]); });
    Check(original == rollout::Export(*batch, batch->snapshot.policy), "Batch mutated.");
}
} // namespace
int main(int argc, char** argv) try {
    Objective();
    if (argc != 1) {
        Check(argc == 9, "Pass policy graph/checkpoint, reference graph/checkpoint, project, scorer, "
                         "prompts, output folder.");
        Integration(argv);
    }
    std::cout << "GRPO checks passed" << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}