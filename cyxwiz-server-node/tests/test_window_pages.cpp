// The window's own pages, drawn by ImGui without a screen, against a node that answers
// what the test says: nothing is cut in a small window, a page begins at its top, only
// what is in sight is made, and every icon that is used is loaded.
#include "fake_node.h"
#include "gui/job_views.h"
#include "gui/log_lines.h"
#include "gui/look.h"
#include "gui/server_main_window.h"
#include "gui/server_probe.h"
#include "gui/settings_edit.h"
#include "gui/texture.h"
#include "gui/window_icons.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <httplib.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <thread>

using namespace cyxwiz::servernode;
using namespace cyxwiz::servernode::gui;

// The window's own ones ask the graphics card and look beside the program
namespace cyxwiz::servernode::gui {
bool LoadTexture(const std::string&, Texture&) { return false; }
std::string FindResourceFile(const std::string& file_name) { return std::string(CYXWIZ_NODE_RESOURCES "/") + file_name; }
}  // namespace cyxwiz::servernode::gui

namespace {

using Clock = std::chrono::steady_clock;
constexpr const char* kPages[] = {"Overview", "Devices", "Jobs", "Models", "Logs", "Settings"};

// ImGui as the window sets it up, with nothing behind it
struct Screen {
    explicit Screen(float wide = 1280.0f, float high = 800.0f, float scale = 1.0f) {
        ImGui::CreateContext();
        ImNodes::CreateContext();
        auto& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.DisplaySize = {wide * scale, high * scale};
        LoadFaces(scale, 1.0f);
        ApplyLook(false);
        unsigned char* pixels = nullptr;
        int width = 0, height = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
        io.Fonts->SetTexID(1);
        io.Fonts->ClearTexData();  // as the window does it once the graphics card has them
    }
    ~Screen() {
        ImNodes::DestroyContext();
        ImGui::DestroyContext();
    }
    void Draw(const std::function<void()>& draw) {
        MakeFrame([] { ImGui::GetIO().DeltaTime = 0.02f; }, draw);
    }
};

ImGuiWindow* Find(const std::string& part) {
    for (ImGuiWindow* window : ImGui::GetCurrentContext()->Windows) {
        if (window->Active && std::string(window->Name).find(part) != std::string::npos) return window;
    }
    return nullptr;
}

// The front door of a CyxWiz server that says whether its services are up
struct FrontDoor {
    FrontDoor() {
        server.Get("/health", [this](const httplib::Request&, httplib::Response& response) {
            response.set_content(up ? R"({"services":{"central":"up","gateway":"up","api":"up"}})" : "", "application/json");
        });
        port = server.bind_to_any_port("127.0.0.1");
        thread = std::thread([this] { server.listen_after_bind(); });
        server.wait_until_ready();
    }
    ~FrontDoor() {
        server.stop();
        thread.join();
    }
    std::string Address() const { return "http://127.0.0.1:" + std::to_string(port); }

    httplib::Server server;
    std::atomic<bool> up{true};
    int port = 0;
    std::thread thread;
};

// The settings page looks whether its server answers
struct Node : FakeNode {
    Node() { file.set_cyxwiz_server(door.Address()); }
    FrontDoor door;
};

// The window of the node at that address
struct Window {
    explicit Window(const std::string& address, float wide = 1280.0f, float high = 800.0f, float scale = 1.0f)
        : screen(wide, high, scale), watch({address, {}, [] {}}), main(watch, settings) {}

    void Frame() {
        main.Update(true, true);
        screen.Draw([this] { main.Draw(); });
        std::this_thread::sleep_for(5ms);
    }
    bool Until(const std::function<bool()>& there, std::chrono::milliseconds limit = 60s) {
        for (const auto end = Clock::now() + limit; Clock::now() < end;) {
            Frame();
            if (there()) return true;
        }
        return false;
    }
    void For(std::chrono::milliseconds time) {
        Until([] { return false; }, time);
    }
    // The control with this name in the area with this name
    void Press(const std::string& area, const char* control) {
        ImGuiWindow* window = Find(area);
        INFO(area << " / " << control);
        REQUIRE(window);
        REQUIRE_FALSE(window->SkipItems);  // it is in view
        ImGui::ActivateItemByID(window->GetID(control));
        Frame();
        Frame();
    }
    void Go(const char* page) { Press("##navigation", page); }
    bool Asks(const char* question) const { return ImGui::IsPopupOpen(ImHashStr(question, 0, Find("##page")->ID), ImGuiPopupFlags_None); }

    Screen screen;
    core::WindowSettings settings;
    ipc::NodeWatch watch;
    ServerMainWindow main;
};

// What reaches farther to the right than the area that shows it, but one that scrolls there
std::string Cut() {
    std::string cut;
    for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows) {
        if (!window->Active || window->Hidden || (window->Flags & ImGuiWindowFlags_HorizontalScrollbar)) continue;
        if (window->DC.CursorMaxPos.x > window->InnerRect.Max.x + 1.0f) cut += std::string(window->Name) + "\n";
    }
    return cut;
}

std::string Read(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    std::stringstream all;
    all << in.rdbuf();
    return all.str();
}

}  // namespace

TEST_CASE("No page is cut in a small window", "[window_pages]") {
    Node node;
    node.ended_jobs = 40;
    node.served = 2;
    node.log_lines = 30;
    node.has_icon = true;  // the longest of the words about it
    node.card.set_check(wire::DEVICE_CHECK_PASSED);
    node.card.set_closed_in_path("OpenCL");
    node.card.set_closed_in_tried(true);
    node.card.set_open_path("CUDA");
    for (const float scale : {1.0f, 1.25f, 2.0f}) {
        Window window(node.Address(), 1280.0f, 480.0f, scale);
        REQUIRE(window.Until([&] { return window.watch.Runs(); }));
        for (const char* page : kPages) {
            window.Go(page);
            window.For(200ms);
            for (const float wide : {720.0f, 973.0f, 1280.0f}) {
                ImGui::GetIO().DisplaySize.x = wide * scale;
                window.Frame();
                window.Frame();
                INFO(page << " at " << wide << " x " << scale);
                CHECK(Cut() == "");
            }
        }
    }
}

TEST_CASE("A page begins at its top", "[window_pages]") {
    Node node;
    node.ended_jobs = 100;
    Window window(node.Address(), 720.0f, 300.0f);
    REQUIRE(window.Until([&] { return window.watch.Runs(); }));
    window.Go("Devices");
    REQUIRE(window.Until([&] { return Find("##page")->ScrollMax.y > 0.0f; }));
    window.Go("Jobs");
    REQUIRE(window.Until([&] { return Find("##page")->ScrollMax.y > 3000.0f; }));
    ImGui::SetScrollY(Find("##page"), 3000.0f);
    window.For(50ms);
    REQUIRE(Find("##page")->Scroll.y == 3000.0f);
    window.For(50ms);
    CHECK(Find("##page")->Scroll.y == 3000.0f);  // the same page stays where it is

    window.Go("Devices");  // whose height is known by now
    REQUIRE(Find("##page")->ScrollMax.y > 0.0f);
    CHECK(Find("##page")->Scroll.y == 0.0f);
}

TEST_CASE("Every page says that the node does not answer", "[window_pages]") {
    Node node;
    node.served = 1;
    Window window(node.Address());
    REQUIRE(window.Until([&] { return window.watch.Runs(); }));
    // Where what is below the title begins
    const auto top = [&] {
        float highest = 1e9f;
        for (const ImGuiWindow* one : ImGui::GetCurrentContext()->Windows) {
            if (one->Active && one->ParentWindow == Find("##page")) highest = std::min(highest, one->Pos.y);
        }
        return highest;
    };
    std::map<std::string, float> before;
    for (const char* page : kPages) {
        window.Go(page);
        window.For(200ms);
        before[page] = top();
    }
    node.slow = 60s;
    REQUIRE(window.Until([&] { return window.watch.Answers().node == core::NodeAnswers::Node::Late; }));
    for (const char* page : kPages) {
        INFO(page);
        window.Go(page);
        window.For(50ms);
        CHECK(top() > before[page] + 10.0f);
    }
}

TEST_CASE("Only the rows in sight are made", "[window_pages]") {
    Screen screen(1280.0f, 600.0f);
    int made = 0;
    const auto draw = [&] {
        ImGui::SetNextWindowPos({0.0f, 0.0f});
        ImGui::SetNextWindowSize({1000.0f, 600.0f});
        ImGui::Begin("page");
        BeginCard("##ended", 900.0f);
        EndedJobRows(200, [&](int i) {
            ++made;
            core::EndedJob job;
            job.id = std::to_string(i);
            job.name = "Flowers";
            return job;
        }, false);
        EndCard();
        ImGui::End();
    };
    screen.Draw(draw);
    screen.Draw(draw);
    CHECK(Find("##ended")->Size.y == 200 * 40.0f + 2 * 18.0f);  // and the page scrolls through them all
    made = 0;
    screen.Draw(draw);
    CHECK(made > 10);
    CHECK(made < 25);
}

TEST_CASE("A card that grows is not cut in the frame that shows it", "[window_pages]") {
    Screen screen;
    float holds = 100.0f;
    const auto draw = [&] {
        ImGui::Begin("page");
        BeginCard("##card", 300.0f);
        Gap(holds);
        EndCard();
        ImGui::End();
    };
    for (int i = 0; i < 3; ++i) screen.Draw(draw);
    CHECK(Find("##card")->Size.y == 136.0f);
    holds = 220.0f;
    screen.Draw(draw);
    CHECK(Find("##card")->Size.y == 256.0f);
}

TEST_CASE("A device that does not work closed in asks its owner first", "[window_pages][closed_in]") {
    constexpr const char* kDialog = "Lend it without closing jobs in?";
    constexpr const char* kCloseIn = "Close them in";
    Node node;
    node.card.set_check(wire::DEVICE_CHECK_PASSED);
    node.card.set_open_path("CUDA");
    node.card.set_open_because("the card cannot be opened");
    node.card.mutable_choice()->set_device_type(wire::DEVICE_TYPE_GPU);
    node.card.mutable_choice()->set_vram_total_mb(8000);
    node.card.mutable_choice()->set_vram_allocated_mb(6000);
    const bool other_path = GENERATE(false, true);  // that works closed in
    if (other_path) {
        node.card.set_closed_in_path("OpenCL");
        node.card.set_closed_in_tried(true);
        node.card.mutable_choice()->set_is_enabled(true);
    }
    const char* const lend = other_path ? "Use CUDA all the same" : "Lend it";
    Window window(node.Address());
    REQUIRE(window.Until([&] { return window.watch.Runs(); }));
    window.Go("Devices");
    REQUIRE(window.Until([&] { return Find("##device") != nullptr; }));
    window.For(50ms);
    const auto asks = [&] { return ImGui::IsPopupOpen(Find("##device")->GetID(kDialog), ImGuiPopupFlags_None); };
    const float height = Find("##device")->Size.y;
    if (!other_path) {
        window.Press("##device", "Why");
        window.For(50ms);
        CHECK(Find("##device")->Size.y > height);  // the reason is there
        window.Press("##device", "Hide why");
    }

    window.Press("##device", lend);
    CHECK(asks());
    window.Press(kDialog, "Cancel");
    CHECK_FALSE(asks());
    CHECK(Find("##changed") == nullptr);  // nothing to apply
    window.Press("##device", lend);
    window.Press(kDialog, "Lend it all the same");
    window.For(50ms);
    window.Press("##changed", "Apply");
    REQUIRE(window.Until([&] { return node.applied == 1; }));
    CHECK(node.Card().choice().is_enabled());
    CHECK(node.Card().choice().not_closed_in());

    REQUIRE(window.Until([&] { return Find("##changed") == nullptr; }));
    window.Press("##device", kCloseIn);
    window.For(50ms);
    window.Press("##changed", "Apply");
    // The last device is not lent any more where nothing of it works closed in: that is another request
    REQUIRE(window.Until([&] { return other_path ? node.applied == 2 : node.taken_out == 1; }));
    if (other_path) {
        CHECK(node.Card().choice().is_enabled());
        CHECK_FALSE(node.Card().choice().not_closed_in());
    }
}

TEST_CASE("The question about a model goes with it", "[window_pages]") {
    Node node;
    node.served = 1;
    Window window(node.Address());
    REQUIRE(window.Until([&] { return window.watch.Runs(); }));
    window.Go("Models");
    REQUIRE(window.Until([&] { return Find("##model_") != nullptr; }));
    window.Press("##model_", "Stop");
    CHECK(window.Asks("Stop this model?"));
    node.served = 0;
    REQUIRE(window.Until([&] { return window.watch.Answers().models && window.watch.Answers().models->models().empty(); }));
    window.For(50ms);
    CHECK_FALSE(window.Asks("Stop this model?"));
    node.served = 1;
    REQUIRE(window.Until([&] { return Find("##model_") != nullptr; }));
    window.For(50ms);
    CHECK_FALSE(window.Asks("Stop this model?"));  // nobody pressed it again
}

TEST_CASE("Who switches serving off is asked while models answer", "[window_pages]") {
    Node node;
    node.served = 2;
    Window window(node.Address(), 1280.0f, 1600.0f);  // all settings are in view
    REQUIRE(window.Until([&] { return window.watch.Runs(); }));
    window.Go("Settings");
    REQUIRE(window.Until([&] { return Find("##models") != nullptr; }));
    window.Press("##models", "##serve");
    window.Press("##changes", "Save");
    REQUIRE(Find("Stop serving models?"));
    CHECK(node.saves == 0);
    window.Press("Stop serving models?", "Stop serving");
    REQUIRE(window.Until([&] { return node.saves == 1; }));
    CHECK_FALSE(node.File().serve_models());

    // On again costs nothing, and off with no model neither
    REQUIRE(window.Until([&] { return Find("##changes") == nullptr; }));
    window.Press("##models", "##serve");
    window.Press("##changes", "Save");
    REQUIRE(window.Until([&] { return node.saves == 2; }));
    node.served = 0;
    REQUIRE(window.Until([&] { return window.watch.Answers().status.active_deployments() == 0 && Find("##changes") == nullptr; }));
    window.Press("##models", "##serve");
    window.Press("##changes", "Save");
    CHECK(window.Until([&] { return node.saves == 3; }));
}

TEST_CASE("What is in the node's file is not called unsaved", "[window_pages]") {
    Node node;
    Window window(node.Address(), 1280.0f, 1600.0f);  // all settings are in view
    REQUIRE(window.Until([&] { return window.watch.Runs(); }));
    window.Go("Settings");
    REQUIRE(window.Until([&] { return Find("##models") != nullptr; }));
    window.Press("##models", "##serve");
    REQUIRE(Find("##changes"));

    SECTION("the answer to Save did not come in time") {
        node.save_answers = false;
        window.Press("##changes", "Save");
        REQUIRE(window.Until([&] { return node.saves == 1; }));
        CHECK(window.Until([&] { return Find("##changes") == nullptr; }, 2s));
    }
    SECTION("saved, and something does not work with it") {
        node.problem = "The port for the models is not free.";
        window.Press("##changes", "Save");
        REQUIRE(window.Until([&] { return node.saves == 1; }));
        CHECK(window.Until([&] { return Find("##changes") == nullptr; }, 2s));
    }
    SECTION("refused: what the owner chose stays") {
        node.refusal = "Not this one.";
        window.Press("##changes", "Save");
        REQUIRE(window.Until([&] { return node.saves == 1; }));
        window.For(300ms);
        CHECK(Find("##changes"));
        node.refusal.clear();
        window.Press("##changes", "Save");
        REQUIRE(window.Until([&] { return node.saves == 2; }));
        CHECK_FALSE(node.File().serve_models());
    }
}

TEST_CASE("The owner says whether others may have the machine beside their own work", "[window_pages]") {
    Node node;
    SECTION("where the node sees the owner's programs") {
        node.file.set_sees_own_use(true);
        node.file.set_offered_while_in_use(false);
        Window window(node.Address(), 1280.0f, 1600.0f);
        REQUIRE(window.Until([&] { return window.watch.Runs(); }));
        window.Go("Settings");
        REQUIRE(window.Until([&] { return Find("##training") != nullptr; }));
        window.Press("##training", "##own_use");
        window.Press("##changes", "Save");
        REQUIRE(window.Until([&] { return node.saves == 1; }));
        CHECK(node.File().offered_while_in_use());
        CHECK_FALSE(node.settings.has_training_enabled());  // what was not changed is not sent
    }
    SECTION("where it does not, there is nothing to choose") {
        Window window(node.Address(), 1280.0f, 1600.0f);
        REQUIRE(window.Until([&] { return window.watch.Runs(); }));
        window.Go("Settings");
        REQUIRE(window.Until([&] { return Find("##training") != nullptr; }));
        window.Press("##training", "##own_use");
        CHECK_FALSE(Find("##changes"));
    }
}

TEST_CASE("The settings of the node and the changes of its owner meet", "[window_pages]") {
    wire::GetConfigResponse were;
    were.set_node_name("Laptop");
    were.set_region("Berlin");
    were.set_max_concurrent_jobs(2);
    were.set_serve_models(true);
    auto edited = were, now = were;
    edited.set_region("");  // cleared on the page
    edited.set_serve_models(false);
    now.set_node_name("Tower");  // from a terminal, meanwhile
    now.set_max_concurrent_jobs(3);
    const auto met = WithChanges(now, were, edited);
    CHECK(met.node_name() == "Tower");
    CHECK(met.max_concurrent_jobs() == 3);
    CHECK(met.region().empty());
    CHECK_FALSE(met.serve_models());
    CHECK(Same(WithChanges(now, were, were), now));
}

TEST_CASE("A frame that looks the same is known as such", "[window_pages]") {
    Node node;
    Window window(node.Address());
    REQUIRE(window.Until([&] { return window.watch.Runs(); }));
    window.Go("Settings");
    window.For(500ms);
    // The processor's use changes with every answer, and shows on the overview only
    const auto settings = NumberOfPicture();
    const int before = node.statuses;
    node.processor = 0.42f;
    REQUIRE(window.Until([&] { return node.statuses > before + 1; }));
    CHECK(NumberOfPicture() == settings);

    window.Go("Overview");
    window.For(500ms);
    const auto overview = NumberOfPicture();
    window.For(50ms);
    CHECK(NumberOfPicture() == overview);
    node.processor = 0.77f;
    CHECK(window.Until([&] { return NumberOfPicture() != overview; }, 3s));
}

TEST_CASE("The logs ask for the new lines only", "[window_pages]") {
    SECTION("the lines") {
        const auto answer = [](std::uint64_t from, std::uint64_t to) {
            wire::GetLogsResponse lines;
            for (auto number = from; number <= to; ++number) lines.add_entries()->set_number(number);
            return lines;
        };
        LogLines lines;
        CHECK(lines.Question("info").after() == 0);
        CHECK(lines.Question("info").level_filter() == "info");
        CHECK_FALSE(lines.Known());
        REQUIRE(lines.Take(lines.Round(), answer(1, 400)));
        CHECK(lines.Question("").after() == 400);
        REQUIRE(lines.Take(lines.Round(), answer(401, 600)));
        CHECK(lines.Lines().size() == LogLines::kMost);
        CHECK(lines.Lines().front().number() == 101);
        CHECK(lines.Lines().back().number() == 600);
        REQUIRE(lines.Take(lines.Round(), {}));  // nothing new
        CHECK(lines.Lines().size() == LogLines::kMost);

        // Another level: the lines stay until the others come, and take their place
        const int before = lines.Round();
        lines.Restart(false);
        CHECK(lines.Lines().size() == LogLines::kMost);
        CHECK(lines.Question("error").after() == 0);
        CHECK_FALSE(lines.Take(before, answer(601, 610)));  // asked before that
        CHECK(lines.Lines().back().number() == 600);
        REQUIRE(lines.Take(lines.Round(), answer(7, 9)));
        CHECK(lines.Lines().size() == 3);

        // Another node: its numbers begin anew
        lines.Restart(true);
        CHECK(lines.Lines().empty());
        CHECK_FALSE(lines.Known());
        REQUIRE(lines.Take(lines.Round(), answer(1, 2)));
        CHECK(lines.Question("").after() == 2);
    }
    SECTION("the page, with a node that starts again") {
        Node node;
        node.log_lines = 900;
        Window window(node.Address());
        REQUIRE(window.Until([&] { return window.watch.Runs(); }));
        window.Go("Logs");
        REQUIRE(window.Until([&] { return node.logs_after == 0; }));
        REQUIRE(window.Until([&] { return node.logs_after == 900; }, 5s));
        node.log_lines = 12;
        node.uptime = 1;
        REQUIRE(window.Until([&] { return node.logs_after == 0; }, 5s));
        CHECK(window.Until([&] { return node.logs_after == 12; }, 5s));
    }
}

TEST_CASE("Whether a server answers is asked again", "[window_pages]") {
    const auto until = [](ServerProbe& probe, const std::string& address, cyxwiz::protocol::ServiceReach reach, bool* gap = nullptr) {
        for (const auto end = Clock::now() + 20s; Clock::now() < end; std::this_thread::sleep_for(10ms)) {
            probe.Update(address, true);
            const auto now = probe.ReachFor(address).api;
            if (now == reach) return true;
            if (gap && now == cyxwiz::protocol::ServiceReach::Checking) *gap = true;
        }
        return false;
    };
    using cyxwiz::protocol::ServiceReach;
    FrontDoor server;
    const std::string address = server.Address();
    ServerProbe probe(300ms);
    REQUIRE(until(probe, address, ServiceReach::Reachable));
    server.up = false;
    bool gap = false;
    CHECK(until(probe, address, ServiceReach::NotReachable, &gap));
    CHECK_FALSE(gap);  // what it said stays while it is asked again

    probe.Forget();
    probe.Update(address, true);
    CHECK(probe.ReachFor(address).api == ServiceReach::Checking);  // but not when its owner asks
}

TEST_CASE("Every icon that is used is loaded, and no other", "[window_pages]") {
    Screen screen;
    // Their names and letters, from the header that has them all
    std::map<std::string, std::string> letters;
    const std::string header = Read(std::filesystem::path(CYXWIZ_ENGINE_SOURCES) / "gui/icons.h");
    const std::regex defined(R"re(#define (ICON_FA_\w+)\s+"((?:\\x[0-9a-fA-F]{2})+)")re");
    for (auto it = std::sregex_iterator(header.begin(), header.end(), defined); it != std::sregex_iterator(); ++it) {
        std::string bytes;
        const std::string code = (*it)[2];
        for (size_t i = 2; i < code.size(); i += 4) bytes += static_cast<char>(std::stoi(code.substr(i, 2), nullptr, 16));
        letters[(*it)[1]] = bytes;
    }
    REQUIRE(letters.size() > 50);

    // Every source file of the window, with the header beside it
    std::set<std::string> used;
    std::stringstream sources(CYXWIZ_WINDOW_SOURCES);
    int files = 0;
    for (std::string source; std::getline(sources, source, '|');) {
        for (const char* ending : {".cpp", ".h"}) {
            const auto text = Read(std::filesystem::path(source).replace_extension(ending));
            files += !text.empty();
            const std::regex name(R"(ICON_FA_\w+)");
            for (auto it = std::sregex_iterator(text.begin(), text.end(), name); it != std::sregex_iterator(); ++it) used.insert(it->str());
        }
    }
    CHECK(files > 50);
    REQUIRE(used.count("ICON_FA_MAGNIFYING_GLASS") == 1);  // of a widget of the Engine
    std::set<std::string> loaded(std::begin(kWindowIcons), std::end(kWindowIcons));
    for (const auto& icon : used) {
        INFO(icon << " is used; gui/window_icons.h must have it");
        REQUIRE(letters.count(icon) == 1);
        CHECK(loaded.erase(letters[icon]) == 1);
        unsigned int letter = 0;
        ImTextCharFromUtf8(&letter, letters[icon].c_str(), nullptr);
        for (const Face face : {Face::Body, Face::Strong, Face::Small, Face::Title}) CHECK(FaceOf(face)->FindGlyphNoFallback(static_cast<ImWchar>(letter)));
    }
    CHECK(loaded.empty());  // the rest of the list is used by nobody
}

TEST_CASE("The font texture has what the window shows, and not more", "[window_pages]") {
    const auto megabytes = [] { return ImGui::GetIO().Fonts->TexWidth * ImGui::GetIO().Fonts->TexHeight * 4 / (1024 * 1024); };
    {
        Screen screen;
        CHECK(megabytes() <= 32);
        // Names of devices, jobs, models, files and servers come in more than English
        for (const Face face : {Face::Body, Face::Strong, Face::Small, Face::Title, Face::Mono, Face::Address}) {
            for (const int letter : {0x00FC, 0x0141, 0x03A9, 0x0416}) CHECK(FaceOf(face)->FindGlyphNoFallback(static_cast<ImWchar>(letter)));
        }
        for (const Face face : {Face::Brand, Face::Page, Face::Head, Face::Code}) {
            for (const int letter : {0x41, 0x7A, 0x2026}) CHECK(FaceOf(face)->FindGlyphNoFallback(static_cast<ImWchar>(letter)));
        }
    }
    Screen screen(1280.0f, 800.0f, 2.0f);
    CHECK(megabytes() <= 64);
}
