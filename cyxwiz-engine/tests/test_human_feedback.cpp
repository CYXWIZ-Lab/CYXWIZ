#include "core/human_feedback.h"
#include "core/reward_fit.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace f = cyxwiz::feedback;
void Check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template <class Work> void Reject(Work work) {
    try {
        work();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Invalid input accepted");
}
int main(int argc, char** argv) try {
    const std::string rows =
        R"({"id":"x","prompt":"when","a":"now","b":"later","source":"lab","template":"raw-v1","split":"train"}
{"id":"y","prompt":"which","chosen":"two","rejected":"one","source":"lab","template":"raw-v1","split":"validation"}
{"id":"z","prompt":"what","chosen":"three","rejected":"zero","source":"lab","template":"raw-v1","split":"test"}
)";
    size_t remaining = 0;
    auto pairs = f::Import(rows, 12, &remaining);
    const auto budget = remaining + f::Export(pairs).size();
    Reject([&] { f::Import(std::string(rows).insert(rows.find("\"chosen\""), R"("reviewer":" ",)"), 0); });
    Reject([&] { f::Import(std::string(rows).insert(rows.find("\"chosen\""), R"("time":"",)"), 0); });
    Check(!f::Describe(pairs).Blocker().empty(), "pending pairs should not count");
    auto& p = pairs.front();
    size_t full = 1;
    Reject([&] { f::Record(p, "first", f::Choice::Second, "test", &full); });
    Check(p.history.empty() && full == 1, "rejected edit changed the review log");
    f::Record(p, "first", f::Choice::Second, "test\n\"quote\"", &remaining);
    f::Record(p, "second", f::Choice::First, "", &remaining);
    Check(f::Export(pairs).size() + remaining == budget, "review log byte accounting");
    Check(f::Decision(p) == f::Choice::Conflict, "conflicting reviewers");
    f::Record(p, "second", f::Choice::Abstain, "");
    Check(f::Decision(p) == f::Choice::Second, "superseded vote counted");
    f::Record(p, "first", f::Choice::Tie, "");
    Check(f::Describe(pairs).ties == 1, "tie not counted");
    f::Record(p, "first", f::Choice::First, "new");
    Check(f::Describe(pairs).Blocker().empty(), "complete data");
    auto updated = f::Describe(pairs);
    updated.Replace(f::Split::Train, f::Choice::First, f::Choice::Conflict);
    Check(updated.conflicts == 1 && updated.ranked[0] == 0 && updated.saved == 3, "stale live counts");
    updated.Replace(f::Split::Train, f::Choice::Conflict, f::Choice::Second);
    Check(updated.ranked == f::Describe(pairs).ranked && !updated.conflicts, "vote resolution");
    const auto log = f::Export(pairs);
    Check(f::Export(f::Import(log, 69)) == log, "round trip lost candidate identity or history");
    const auto cut = rows.find('\n');
    size_t space = 0;
    auto queue = f::Import(rows.substr(0, cut), 17, &space);
    const auto start = space;
    Reject([&] { f::Append(queue, rows.substr(cut) + rows, 17, &space); });
    Check(queue.size() == 1 && space == start, "failed append left partial reviews");
    Reject([&] {
        f::Append(queue, std::string(rows.substr(cut)).replace(rows.find("which") - cut, 5, "when"), 17,
                  &space);
    });
    f::Append(queue, rows.substr(cut), 17, &space);
    Check(queue.size() == 3 && space + f::Export(queue).size() == budget, "append omitted reviews");
    Reject([&] { f::Import(rows + rows, 0); });
    Reject([&] { f::Import(rows + "{}", 0); });
    Reject([&] { f::Import(std::string(rows).replace(rows.find("which"), 5, "when"), 0); });
    Reject([&] { f::Import(std::string(rows).replace(rows.find("later"), 5, "now"), 0); });
    Reject([&] { f::Record(p, " ", f::Choice::First, ""); });
    f::Scorer frozen;
    frozen.decoder_id = f::Digest("weights");
    frozen.dataset_id = f::Digest(log);
    frozen.tokenizer_id = f::Digest("tokenizer");
    frozen.format = "raw-v1";
    frozen.epoch = 1;
    frozen.weights = {0.125f, -0.75f};
    frozen.best.train.count = frozen.best.validation.count = 1;
    Reject([&] { f::Freeze(frozen); });
    frozen.test.count = 1;
    auto payload = f::Freeze(frozen);
    Check(f::Restore(payload).weights == frozen.weights, "scorer round trip");
    payload[payload.find("0.125") + 4] = '6';
    Reject([&] { f::Restore(payload); });
    // Two columns of signed final-state differences. At w=0 the
    // logistic gradient is -mean(x)/2. Validation has the reverse order,
    // so the first epoch must win even though training keeps improving.
    const float x[] = {2, 0, 0, 4};
    const float lengths[] = {1, -1};
    f::detail::Features train{af::array(2, 2, x), af::array(2, lengths), 2};
    f::detail::Features val{-train.x, train.length, 2};
    f::Scorer learned;
    learned.options = {4, 0.1f};
    f::detail::Fit(train, val, learned, {});
    Check(learned.epoch == 1 && learned.weights.size() == 2, "best epoch selection");
    Check(std::abs(learned.weights[0] - 0.05f) < 1e-6 && std::abs(learned.weights[1] - 0.1f) < 1e-6,
          "logistic step differs from independent derivative");
    Check(learned.best.train.wins == 2 && learned.best.validation.wins == 0 &&
              learned.best.train.longer == 1 && learned.best.train.unequal == 2,
          "incorrect rank or bias");
    const double expected = (std::log1p(std::exp(-0.1)) + std::log1p(std::exp(-0.4))) / 2;
    Check(std::abs(learned.best.train.loss - expected) < 1e-6, "wrong pair loss");
    f::Hooks stop;
    stop.cancelled = [] { return true; };
    Reject([&] {
        f::Scorer next;
        f::detail::Fit(train, val, next, stop);
    });
    const float single[] = {100, 200};
    const float same[] = {0};
    f::detail::Features one{af::array(2, 1, single), af::array(1, same), 1};
    f::Scorer extreme;
    extreme.options = {2, 1.f};
    f::detail::Fit(one, one, extreme, {});
    Check(extreme.best.train.wins == 1 && extreme.best.train.unequal == 0 &&
              std::isfinite(extreme.best.train.loss),
          "single-pair saturated score failed");
    if (argc == 6) {
        // Optional integration with a real Engine SFT graph and its checkpoint.
        f::Decoder decoder{argv[1], argv[2], argv[3], {}};
        const auto input = f::Import(f::Read(argv[4]), 24);
        int epochs = 0;
        f::Hooks hooks;
        hooks.status = [](const std::string& s) { std::cout << s << std::endl; };
        hooks.epoch = [&](const f::Epoch& epoch) {
            ++epochs;
            std::cout << "epoch " << epochs << " train " << epoch.train.loss << " validation "
                      << epoch.validation.loss << std::endl;
        };
        auto result = f::Train(decoder, input, {10, 0.05f}, hooks);
        Check(epochs == 10 && result.epoch > 0, "incomplete training");
        Check(result.best.train.loss < std::log(2.0), "no training improvement");
        result.test = f::Evaluate(decoder, input, result, hooks);
        f::Write(argv[5], f::Freeze(result));
        const auto copy = f::Restore(f::Read(argv[5]));
        auto replay = f::Evaluate(decoder, input, copy);
        Check(replay.wins == result.test.wins && std::abs(replay.loss - result.test.loss) < 1e-5,
              "metrics changed after reload");
        auto score = f::Score(decoder, copy, input.front().prompt, input.front().first);
        Check(std::isfinite(score), "non-finite score");
        std::cout << "Selected epoch " << result.epoch << " test " << result.test.wins << "/"
                  << result.test.count << " loss " << replay.loss << " score " << score << std::endl;
    } else {
        Check(argc == 1, "expected graph, checkpoint, project, JSONL and output");
    }
    std::cout << "Human feedback checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
