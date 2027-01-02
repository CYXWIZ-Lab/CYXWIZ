#include "core/rollout_presentation.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace cyxwiz::rollout {
std::string Seal(const Batch&);
}
using namespace cyxwiz;
using cyxwiz::rollout::Answer;
using cyxwiz::rollout::Group;
using cyxwiz::rollout::Hooks;
using cyxwiz::rollout::ReadPrompts;
using cyxwiz::rollout::Request;
using cyxwiz::rollout::Stop;
using cyxwiz::rollout::StreamSeed;
void Assert(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
template <class F> void Reject(F fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Invalid rollout accepted");
}

int main(int argc, char** argv) try {
    const std::string text = R"({"id":"p1","template":"plain","prompt":"Example"})";
    Assert(ReadPrompts(text).size() == 1, "JSONL");
    Reject([&] { ReadPrompts(text + "\n" + text); });
    Reject([] { ReadPrompts("{}"); });
    Reject([] { ReadPrompts(" "); });
    Assert(StreamSeed(286, 0, 0) == 286 && StreamSeed(286, 1, 0) != StreamSeed(286, 0, 1), "streams");
    Request request;
    Reject([&] { Collect(request, Hooks{[] { return true; }, {}}); });
    cyxwiz::rollout::Batch wrong;
    Reject([&] { Validate(wrong, "v1"); });
    if (argc == 1) {
        // Small immutable response for the record and validation path.

        cyxwiz::rollout::Batch b;
        auto& s = b.snapshot;
        s.policy = "v1";
        s.eos = 3;
        s.context = 6;
        s.vocabulary = 12;
        s.per_group = 1;
        s.max_tokens = 2;
        Group g;
        g.id = "p";
        g.prompt_ids = {4, 5};
        Answer a;
        a.actions = {{7, -1, -1, -2}, {3, -2, -2, -2}};
        a.stop = Stop::Eos;
        g.answers.push_back(a);
        b.groups.push_back(g);
        Assert(!g.Mask(0, a) && !g.Mask(1, a) && g.Mask(2, a) && g.Mask(3, a) && !g.Mask(4, a),
               "action mask");
        Assert(cyxwiz::rollout::presentation::Summary(g).eos == 1 &&
                   cyxwiz::rollout::presentation::Ratio(a.actions[0]) == 1 &&
                   cyxwiz::rollout::presentation::Coordinate(0, {}) == .5f &&
                   *cyxwiz::rollout::presentation::Blocker(request),
               "rollout presentation");
        b.seal = cyxwiz::rollout::Seal(b);
        auto m = Validate(b, "v1");
        for (int i = 1; i <= 7; ++i) {
            auto failure = cyxwiz::rollout::presentation::FailurePreview(b, i);
            Assert(!failure.empty() && failure != "Unexpected acceptance" &&
                       failure.find("contents") == std::string::npos,
                   "invalid diagnostic");
        }
        Assert(cyxwiz::rollout::presentation::FailurePreview(b, 0).empty() && Validate(b, "v1").actions == 2,
               "preview modified original");
        Assert(cyxwiz::rollout::presentation::Preview("abc", 2) == "ab…", "bounded preview");
        Assert(m.actions == 2 && m.ratio_error == 0 && m.eos == 1, "valid rollout");
        auto reject = [&](auto fn) {
            auto copy = b;
            fn(copy.groups[0].answers[0]);
            Reject([&] { Validate(copy, "v1"); });
        };
        reject([](auto& x) { x.seed++; });
        reject([](auto& x) { x.actions[0].old_logp -= .1f; });
        reject([](auto& x) { x.actions[0].reference_logp -= .1f; });
        reject([](auto& x) { x.actions.clear(); });
        reject([](auto& x) { x.reward = NAN; });
        reject([](auto& x) { x.stop = Stop::Context; });
        reject([](auto& x) { x.replay_kl = .1f; });
        Reject([&] { Export(b, "v2"); });
        b.groups[0].answers.clear();
        Reject([&] { Validate(b, "v1"); });
    } else {
        Assert(argc == 9, "expected policy graph/checkpoint, reference graph/checkpoint, project, scorer, "
                          "prompts and output");
        request.policy = {argv[1], argv[2], argv[5], {}};
        request.reference = {argv[3], argv[4], argv[5], {}};
        request.reward = request.reference;
        request.scorer = argv[6];
        request.prompts = argv[7];
        int done = 0;
        Hooks hooks;
        hooks.progress = [&](const std::string&, size_t i, size_t) { done = static_cast<int>(i); };
        auto batch = Collect(request, hooks);
        Assert(batch->metrics.responses == size_t(done) && done > 0, "incomplete collection");
        ExportFile(*batch, request, argv[8]);
        auto exported = nlohmann::json::parse(feedback::Read(argv[8]));
        Assert(exported.at("groups").size() == batch->groups.size(), "export");
        std::cout << "Device " << batch->snapshot.route << " actions " << batch->metrics.actions
                  << " ratio gap " << batch->metrics.ratio_error << " replay KL " << batch->metrics.replay_kl
                  << " reference KL " << batch->metrics.reference_kl << std::endl;
        auto identical = request;
        identical.policy = request.reference;
        identical.per_group = 2;
        identical.max_tokens = 3;
        auto one = ReadPrompts(feedback::Read(request.prompts));
        one.resize(1);
        auto same = Collect(identical, one);
        Assert(same->metrics.reference_kl < 1e-6, "identical policy KL");
        done = 0;
        hooks.cancelled = [&] { return done > 0; };
        Reject([&] { Collect(identical, one, hooks); });
        Assert(done == 1, "cancellation between responses");
    }
    std::cout << "Rollout checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
