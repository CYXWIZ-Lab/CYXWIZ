#include "core/debug_run_paths.h"
#include "core/layer_capture_store.h"
#include "core/studio_regression.h"
#include "gui/panels/studio_debugger_regression.h"
#include "oracle/training_oracle_test.h"
#include <arrayfire.h>
#include <chrono>
#include <cstring>
#include <imgui_internal.h>
#include <iostream>
#include <stdexcept>

namespace rg = cyxwiz::regression;
namespace cr = cyxwiz::controlled;
using namespace cyxwiz;
void Verify(bool value, const std::string& why) {
    if (!value) throw std::runtime_error(why);
}

void CheckReopen(const rg::Definition& d, const rg::Report& report) {
    namespace fs = std::filesystem;
    const auto root =
        fs::temp_directory_path() /
        ("cyx-regression-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    {
        ScopedDebugRunRootOverrideForTesting dir(root);
        Verify(!rg::Load(rg::LastTest()), "empty slot");
        Verify(rg::Save(d), "atomic save");
        auto invalid = d;
        invalid.tolerance = 1;
        Verify(!rg::Save(invalid), "invalid overwrite");
        auto view = std::make_shared<rg::View>();
        view->Open(true);
        Verify(view->test && rg::Encode(*view->test) == rg::Encode(d) && !view->reviewed && !view->report,
               "reopen pristine");
        view->report = report;
        view->expanded = true;
        ImGui::CreateContext();
        auto& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = {1480, 1080};
        unsigned char* pixels = nullptr;
        int w = 0, h = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
        for (int width : {320, 414, 1250, 320}) {
            for (int frame = 0; frame < 5; ++frame) {
                ImGui::NewFrame();
                ImGui::SetNextWindowPos({0, 0});
                ImGui::SetNextWindowSize({float(width), 998});
                ImGui::Begin("Regression");
                Verify(!view->Draw("", {}), "unrequested navigation");
                ImGui::End();
                ImGui::Render();
            }
            for (const auto* win : ImGui::GetCurrentContext()->Windows) {
                if (!win->Active || std::strstr(win->Name, "##preview")) continue;
                Verify(win->ScrollMax.x == 0, std::string("unexpected horizontal scroll ") + win->Name +
                                                  " at " + std::to_string(width) + " by " +
                                                  std::to_string(win->ScrollMax.x));
            }
        }
        ImGui::DestroyContext();
        view->Close();
        Verify(!view->report && !view->test, "closed preview");
    }
    fs::remove_all(root);
}

int main(int argc, char** argv) try {
    if (!test::BeginTrainingOracleTest("test_studio_regression")) return 1;
    const auto route = af::getActiveBackend();
    const std::string device = std::string(route == AF_BACKEND_CUDA     ? "CUDA "
                                           : route == AF_BACKEND_OPENCL ? "OpenCL "
                                                                        : "CPU ") +
                               std::to_string(af::getDevice());
    std::atomic_bool stop{false};
    rg::Definition d;
    d.path = {{2, 20, 21, -1, false}, {3, 30, 31, 2, true}, {4, 40, 41, 3, false}, {5, 50, 51, 3, false}};
    d.device = device;
    d.edit = {cr::Mode::Mask, 4, 40};
    d.watch = 5;
    d.pin = 51;
    auto trial = [&](size_t offset) {
        const auto raw = rg::Encode(d);
        auto read = rg::Decode(raw);
        Verify(read.has_value(), "round trip");
        auto result = rg::Run(*read, {}, nullptr, stop);
        Verify(result.control && result.control->status == rg::Status::Failed && result.control->first &&
                   result.control->first->index == offset,
               "negative control " + result.current.message);
        Verify(result.current.status == rg::Status::Passed && !result.current.first &&
                   result.current.compared == (d.rule == rg::Rule::ZeroWeight ? 7u : 6u),
               "corrected check");
        Verify(result.device == device, "route");
        std::cout << device << " first difference " << offset << " checked " << result.current.compared << '\n';
    };
    trial(0);
    CheckReopen(d, rg::Run(d, {}, nullptr, stop));
    auto raw = rg::Encode(d);
    Verify(!rg::Decode(raw.substr(0, raw.size() - 1) + R"(,"extra":"private"})"), "unknown key");
    Verify(!rg::Decode(raw.substr(0, raw.size() - 1) + R"(,"dtype":"float32"})"), "duplicate key");
    Verify(!rg::Decode(std::string(34000, 'x')), "size cap");
    auto invalid = d;
    invalid.path.back().parent = 5;
    Verify(rg::Encode(invalid).empty(), "cycle");
    invalid = d;
    invalid.tolerance = -1;
    Verify(rg::Encode(invalid).empty(), "negative tolerance");
    invalid = d;
    invalid.pin = 41;
    Verify(rg::Encode(invalid).empty(), "wrong output");
    invalid = d;
    invalid.device = "CUDA 99";
    Verify(rg::Run(invalid, {}, nullptr, stop).current.status == rg::Status::Skipped, "missing accelerator");
    stop = true;
    Verify(rg::Run(d, {}, nullptr, stop).current.status == rg::Status::Cancelled, "cancel");
    stop = false;
    d.rule = rg::Rule::Bias;
    d.watch = 4;
    d.pin = 41;
    trial(2);
    d.rule = rg::Rule::ZeroWeight;
    d.edit = {cr::Mode::Weight, 6, -1, 0};
    d.path.pop_back();
    trial(0);
    if (argc >= 3) {
        ScopedDebugRunRootOverrideForTesting root(argv[1]);
        cr::Request req;
        req.run = argv[2];
        req.label = EpochCaptureLabel(3);
        auto record = LoadTrainingRunRecord(req.run);
        Verify(bool(record), "record");
        req.recipe.graph = StudioRecording::Decode(record->studio_graph);
        req.recipe.losses[9]["loss_weight"] = "1";
        req.recipe.losses[11]["loss_weight"] = "0.3";
        for (auto edit : {cr::Edit{cr::Mode::Mask, 6, 13}, cr::Edit{cr::Mode::Mask, 10, 22},
                          cr::Edit{cr::Mode::Weight, 11, -1, 0}}) {
            req.edit = edit;
            auto result = cr::Read(req, stop);
            auto choices = rg::Describe(req, result, 3);
            Verify(!choices.tests.empty(), "no checks " + choices.reason + " " + result.error);
            for (auto& t : choices.tests) {
                const auto json = rg::Encode(t);
                Verify(!json.empty() && json.find(req.run) == std::string::npos &&
                           json.find("Dense") == std::string::npos,
                       "redacted");
                Verify(bool(rg::Decode(json)), "read local");
                auto out = rg::Run(t, req.run, &req.recipe.graph, stop);
                Verify(out.current.status == rg::Status::Passed, "local " + out.current.message);
                Verify(rg::Run(t, "missing", nullptr, stop).current.status == rg::Status::Blocked,
                       "dependency");
                auto graph = req.recipe.graph;
                graph.edges.pop_back();
                Verify(rg::Run(t, req.run, &graph, stop).current.status == rg::Status::Blocked, "revision");
                auto synthetic = rg::Run(rg::Portable(t), {}, nullptr, stop);
                Verify(synthetic.current.status == rg::Status::Passed && synthetic.control &&
                           synthetic.control->first,
                       "portable");
                std::cout << device << " local checks " << out.current.compared << " definition bytes "
                          << json.size() << '\n';
            }
            result.applied = false;
            Verify(rg::Describe(req, result, 3).tests.empty(), "unapplied trial");
        }
    }
    std::cout << "Studio regression tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
