// LiveGraphCompile scheduling (TOFIX123, fix found in TOFIX125 2026-10-17):
// a compile made while training ran skips the parameter count. Once training
// ends the same graph is compiled again with the count, so Properties does
// not keep showing "Learnable parameters: not counted" until the next edit.
// A compile that already asked for the count is not repeated (no loop when
// the count cannot be made).
#include "../src/core/extension_node_registry.h"
#include "../src/core/live_graph_compile.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/rl/engine_terms.h"

#include <cyxwiz/sequential.h>

#include <chrono>
#include <map>
#include <memory>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = cyxwiz::LiveGraphCompile::Clock;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

class StubFactory : public cyxwiz::ITensorNodeFactory {
public:
    cyxwiz::ExtensionShapeResult InferOutputShape(const std::vector<size_t>& shape,
                                                  const std::map<std::string, std::string>&) const override {
        return {true, shape, {}};
    }
    std::unique_ptr<cyxwiz::Module> CreateModule(const std::vector<size_t>&,
                                                 const std::map<std::string, std::string>&,
                                                 std::string& error) const override {
        error = "not used";
        return nullptr;
    }
};

// Calls Update until the running compile has been collected.
void Finish(cyxwiz::LiveGraphCompile& live, const std::vector<gui::MLNode>& nodes,
            const std::vector<gui::NodeLink>& links, bool count, Clock::time_point& now) {
    // A minute at most: 6 s was too short with other tests on the same threads.
    for (int i = 0; i < 6000 && live.ParametersCounting(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        now += std::chrono::milliseconds(10);
        live.Update(nodes, links, count, now);
    }
    Check(!live.ParametersCounting(), "the compile finishes");
}

}  // namespace

int main() {
    gui::MLNode dense;
    dense.id = 1;
    dense.type = gui::NodeType::Dense;
    dense.name = "Dense";
    dense.parameters["units"] = "4";
    const std::vector<gui::MLNode> nodes{dense};
    const std::vector<gui::NodeLink> links;

    {
        using cyxwiz::LiveGraphCompile;
        auto next = dense;
        next.id = 8;
        const gui::NodeLink first{1, 1, 2, 8, 9};
        const gui::NodeLink second{2, 1, 3, 8, 10};
        const auto original = LiveGraphCompile::HashGraph({dense, next}, {first, second});
        Check(original == LiveGraphCompile::HashGraph({next, dense}, {second, first}),
              "node and link storage order do not change the hash");
        auto edited = second;
        ++edited.to_pin;
        Check(original != LiveGraphCompile::HashGraph({dense, next}, {first, edited}),
              "changing a destination pin invalidates the hash");
        next.parameters["units"] = "8";
        Check(original != LiveGraphCompile::HashGraph({next, dense}, {second, first}),
              "editing parameters on a reordered graph invalidates the hash");

        auto custom = dense;
        custom.type = gui::NodeType::PluginCustom;
        custom.extension_type_id = "test:one";
        custom.inputs.push_back({17, gui::PinType::Tensor, "Predictions", true});
        const auto key = LiveGraphCompile::HashGraph({custom}, {});
        auto changed = custom;
        changed.inputs.front().name = "Targets";
        Check(key != LiveGraphCompile::HashGraph({changed}, {}), "pin roles affect compile results");
        changed = custom;
        changed.inputs.front().type = gui::PinType::Labels;
        Check(key != LiveGraphCompile::HashGraph({changed}, {}), "pin type changes invalidate compile results");
        changed = custom;
        changed.outputs = std::move(changed.inputs);
        Check(key != LiveGraphCompile::HashGraph({changed}, {}), "pin direction has a separate boundary");
        changed = custom;
        changed.extension_type_id = "test:two";
        Check(key != LiveGraphCompile::HashGraph({changed}, {}), "extension identity matters with the same title");
        changed = custom;
        changed.extension_load_note = "incompatible";
        Check(key != LiveGraphCompile::HashGraph({changed}, {}), "extension load errors invalidate the compile");
        changed = custom;
        std::string& text = changed.parameters["text"] = "\"path\" NOT IN ('a/1.wav', 'b/2.wav')";
        std::set<uint64_t> texts{LiveGraphCompile::HashGraph({changed}, {})};
        const size_t length = text.size();
        for (size_t at = 0; at < length; ++at) {
            ++text[at];
            texts.insert(LiveGraphCompile::HashGraph({changed}, {}));
            --text[at];
            texts.insert(LiveGraphCompile::HashGraph({changed}, {}));
        }
        for (size_t at = 0; at < length; ++at) {
            text.pop_back();
            texts.insert(LiveGraphCompile::HashGraph({changed}, {}));
        }
        Check(texts.size() == 1 + 2 * length, "each character of a long text counts, and its length");
        changed = custom;
        changed.initial_pos_x += 25.0f;
        changed.inputs.front().description = "tooltip";
        Check(key == LiveGraphCompile::HashGraph({changed}, {}), "visual edits leave compile results current");
    }

    // The first worker must not publish pin colours for a different canvas.
    {
        cyxwiz::LiveGraphCompile changing;
        auto tick = Clock::now();
        changing.Update(nodes, links, false, tick);
        tick += changing.debounce + std::chrono::milliseconds(1);
        changing.Update(nodes, links, false, tick);
        Check(changing.ParametersCounting(), "first revision in flight");
        auto edited = nodes;
        edited.front().parameters["units"] = "19";
        for (int i = 0; i < 600 && changing.ParametersCounting(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            changing.Update(edited, links, false, tick);  // hold the debounce clock still
        }
        Check(!changing.ParametersCounting() && changing.ResultSerial() == 0 && !changing.Config(),
              "a late completion cannot reach the edited canvas");
        tick += changing.debounce + std::chrono::milliseconds(1);
        changing.Update(edited, links, false, tick);
        Finish(changing, edited, links, false, tick);
        Check(changing.UpToDate() && changing.ResultSerial() == 1, "the new graph publishes normally");
        changing.project_root = "other-project";
        changing.Update(edited, links, false, tick);
        Check(!changing.UpToDate(), "changing the project invalidates relative paths");
        tick += changing.debounce + std::chrono::milliseconds(1);
        changing.Update(edited, links, false, tick);
        Finish(changing, edited, links, false, tick);
        changing.Update(edited, links, false, tick);
        Check(changing.UpToDate() && changing.ResultSerial() == 2 && !changing.ParametersCounting(),
              "the new project recompiles once");
    }

    cyxwiz::LiveGraphCompile live;
    Clock::time_point now = Clock::now();

    // While training: compiled without the count.
    live.Update(nodes, links, false, now);
    now += live.debounce + std::chrono::milliseconds(1);
    live.Update(nodes, links, false, now);
    Check(live.ParametersCounting(), "a compile starts after the debounce");
    Finish(live, nodes, links, false, now);
    Check(live.Config() != nullptr, "the compile result is kept");
    Check(!live.ParametersCounted(), "no count while training");
    Check(live.CaptureRequests().empty(), "never reuse a stale plan during a count-free compile");
    const auto serial = live.ResultSerial();

    // Still training, graph unchanged: nothing new.
    live.Update(nodes, links, false, now);
    Check(!live.ParametersCounting(), "an unchanged graph is not compiled again while training");

    // Training ended, graph unchanged: compiled once more, with the count.
    live.Update(nodes, links, true, now);
    Check(live.ParametersCounting(), "the same graph is compiled again with the count after training");
    Finish(live, nodes, links, true, now);
    Check(live.ResultSerial() == serial + 1, "one more compile");

    // That compile asked for the count: no repeat, even if the count failed.
    for (int i = 0; i < 5; ++i) {
        now += live.debounce + std::chrono::milliseconds(1);
        live.Update(nodes, links, true, now);
        Check(!live.ParametersCounting(), "a compile that asked for the count is not repeated");
    }
    Check(live.ResultSerial() == serial + 1, "no further compiles");

    // An extension registered (a plugin loaded, a bundle approved) changes
    // what the graph compiles to: compiled again without an edit.
    {
        cyxwiz::ExtensionNodeRegistry::Registration registration;
        registration.descriptor.provider_id = "com.test.live";
        registration.descriptor.type_name = "Stub";
        registration.descriptor.kind = cyxwiz::ExtensionNodeKind::TensorLayer;
        registration.descriptor.metadata.inputs.emplace_back("Input");
        registration.descriptor.metadata.outputs.emplace_back("Output");
        registration.tensor_factory = std::make_shared<StubFactory>();
        std::string error;
        Check(cyxwiz::ExtensionNodeRegistry::Instance().Register(std::move(registration), error),
              "an extension registers: " + error);
    }
    now += live.debounce + std::chrono::milliseconds(1);
    live.Update(nodes, links, true, now);
    now += live.debounce + std::chrono::milliseconds(1);
    live.Update(nodes, links, true, now);
    Check(live.ParametersCounting(), "a registry change compiles the graph again");
    Finish(live, nodes, links, true, now);
    cyxwiz::ExtensionNodeRegistry::Instance().RemoveByProvider("com.test.live");
    Finish(live, nodes, links, true, now);
    for (int i = 0; i < 3; ++i) {
        now += live.debounce + std::chrono::milliseconds(1);
        live.Update(nodes, links, true, now);
        Finish(live, nodes, links, true, now);
    }
    // So does a task term of a Python bundle (read again, or its code approved)
    const auto before_terms = live.ResultSerial();
    cyxwiz::rl::EngineTermRegistry::Instance().Set({}, {});
    for (int i = 0; i < 3; ++i) {
        now += live.debounce + std::chrono::milliseconds(1);
        live.Update(nodes, links, true, now);
        Finish(live, nodes, links, true, now);
    }
    Check(live.ResultSerial() == before_terms + 1, "the task terms read again compile the graph again, once");
    const auto settled = live.ResultSerial();

    // Data Input may finish before the catalog notification. The same
    // frame's update must hide the old schema even during the debounce.
    Check(live.UpToDate(), "the previous compile is current before the load");
    live.Invalidate();
    live.Update(nodes, links, true, now);
    Check(!live.UpToDate() && !live.CleanConfig(), "a waiting view cannot use the pre-load compile");
    Check(live.CaptureRequests().empty(), "changing graphs hides the previous capture plan");
    now += live.debounce + std::chrono::milliseconds(1);
    live.Update(nodes, links, true, now);
    Finish(live, nodes, links, true, now);
    Check(live.UpToDate() && live.ResultSerial() == settled + 1, "Invalidate compiles the graph once more");

    // A profile (or a table a run made) the Normalize column check can read
    // now: compiled again, once, so its notes follow without an edit.
    const auto before_profile = live.ResultSerial();
    const auto profiled = std::make_shared<int>(0);
    cyxwiz::KeepProfiledColumns("live_profiled", profiled, {}, 0);
    for (int i = 0; i < 3; ++i) {
        now += live.debounce + std::chrono::milliseconds(1);
        live.Update(nodes, links, true, now);
        Finish(live, nodes, links, true, now);
    }
    Check(live.ResultSerial() == before_profile + 1, "a profile kept for the column check compiles the graph again");

    std::cout << "test_live_graph_compile: all checks passed\n";
    return 0;
}
