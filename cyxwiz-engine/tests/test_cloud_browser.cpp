// The Cloud Browser against a gateway and an account server on the loopback
// address, signed in through the Engine's own sign-in: who can see a dataset,
// sharing by email, undo, deletion, an older server, and that nothing of one
// account, dialog or answer ends up in another; and that data from there, also
// another account's, can be applied in a Data Input. It draws every state into
// an ImGui context without a window and reads the text back.
#include "auth/auth_client.h"
#include "core/async_task_manager.h"
#include "core/cloud_connection.h"
#include "core/cloud_dataset_file_format.h"
#include "core/one_line_text.h"
#include "core/user_folders.h"
#include "gui/node_config_dialog.h"
#include "gui/icons.h"
#include "gui/node_editor.h"
#include "gui/panels/cloud_browser.h"
#include "gui/panels/cloud_dataset_manager.h"
#include "network/datastream_client.h"
#include "support/cloud_gateway_fixture.h"

#include <httplib.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

namespace view = cyxwiz::cloud_datasets_view;
using namespace std::chrono_literals;
using cyxwiz::auth::AuthClient;

namespace gui {
struct CloudBrowserTestAccess {
    using Kind = CloudBrowserPanel::DialogKind;
    CloudBrowserPanel& p;

    void Gateway(const std::string& address) {
        p.gateway_source_ = [address] { return address; };
    }
    void Update() { p.Update(); }
    bool Idle() const { return p.running_ == 0; }
    const std::vector<network::CloudDatasetInfo>& Mine() const { return p.mine_; }
    const std::vector<network::PublicDatasetInfo>& Public() const { return p.public_; }
    const network::CloudDatasetInfo* Find(const std::string& id) const {
        for (const auto& d : p.mine_)
            if (d.id == id) return &d;
        return nullptr;
    }
    void Show(bool visible) { p.SetVisible(visible); }
    std::string Who(const std::string& id) const {
        const auto* d = Find(id);
        return d ? view::WhoCell(*d, std::time(nullptr)).text : "(not listed)";
    }
    const std::string& Notice() const { return p.notice_; }
    bool Bad() const { return p.notice_bad_; }
    auto& Dialog() { return p.dialog_; }
    bool Open(Kind kind) const { return p.dialog_.kind == kind && !p.dialog_.close; }
    void Refresh() { p.RefreshMine(); p.RefreshPublic(); }
    void RefreshMine() { p.RefreshMine(); }
    void Use(const std::string& id, const std::string& name) { p.UseForTraining(id, name); }
    void Details(const std::string& id) { p.ShowDetails(*Find(id)); }
    void Verify(const std::string& id) { p.Verify(*Find(id)); }
    void AskWho(const std::string& id) { p.AskWhoCanSee(*Find(id)); }
    void Save() { p.SaveWhoCanSee(); }
    void Stop(size_t i) { p.StopSharing(p.dialog_.shares.at(i)); }
    void MakePrivate(const std::string& id) { p.MakePrivateAgain(*Find(id)); }
    void AskRemove(const std::string& id) { p.AskRemove(*Find(id)); }
    void Remove() { p.Remove(); }
    void Report(const std::string& id, const std::string& name) { p.Report(id, name); }
    void FindUser(std::function<cyxwiz::auth::UserLookup(const std::string&)> find) { p.find_user_ = std::move(find); }
    void EndReads() { p.EndReads(); }
    void Close() { p.CloseDialog(); }
    // The public rows are the gateway's answer to what is in the search field.
    bool Answered() const { return p.public_answered_ == view::Trimmed(p.search_); }
    void Search(const char* text) {
        std::snprintf(p.search_, sizeof(p.search_), "%s", text);
        p.rows_changed_ = true;
    }
};
// The CyxCloud part of a Data Input's dialog.
struct CloudLifetimeTestAccess {
    DataInputDialog& d;
    void List() {
        d.CheckCloudAccount();
        d.RefreshCloudDatasets();
    }
    bool CanApply() const { return d.cloud_can_apply_; }
    const std::string& WhyNot() const { return d.cloud_apply_blocked_reason_; }
    bool Listed() {
        d.PollCloudLists();
        return !d.cloud_datasets_task_ && !d.cloud_files_task_;
    }
    cyxwiz::cloud_source_view::View View() const { return cyxwiz::cloud_source_view::Build(d.CloudInput()); }
    const std::vector<cyxwiz::cloud_source_view::DatasetRow>& Rows() const { return d.cloud_datasets_; }
    const std::string& Chosen() const { return d.cloud_selected_dataset_; }
    void Draw() {
        d.CheckCloudAccount();
        d.RenderCloudSource();
    }
    void Choose(const std::string& dataset, const std::string& file) {
        d.cloud_selected_dataset_ = dataset;
        d.cloud_selected_file_ = file;
        d.RefreshCloudFiles(dataset);
    }
    void Apply() { d.ApplyCloudSource(); }
};
// The node that "Use for training" queued, as the node editor makes it in the
// next frame.
struct SavedGraphTestAccess {
    static MLNode Queued(NodeEditor& editor) {
        const auto& pending = editor.pending_nodes_.back();
        MLNode node = editor.CreateNode(pending.type, pending.name);
        for (const auto& [key, value] : pending.initial_parameters) node.parameters[key] = value;
        return node;
    }
};
}  // namespace gui

namespace {

using Access = gui::CloudBrowserTestAccess;
using Kind = Access::Kind;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::_Exit(1);  // workers may still be inside a call
    }
}
void Same(const std::string& got, const std::string& expected, const std::string& what) {
    Check(got == expected, what + ": expected \"" + expected + "\", got \"" + got + "\"");
}
bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// ---- The account server

struct Accounts {
    httplib::Server server;
    std::thread worker;
    std::atomic<int> logins{0};
    std::string next_user = "ana";
    std::string last_lookup, last_authorization;
    std::atomic<bool> older{false};
    std::atomic<bool> asked_slow{false}, answer_slow{false};
    std::string base;

    Accounts() {
        server.Post("/api/auth/login", [this](const auto&, auto& res) {
            const std::string token = "token-" + next_user + "-" + std::to_string(++logins);
            res.set_content(nlohmann::json{{"token", token},
                                           {"user", {{"id", next_user}, {"username", next_user},
                                                     {"email", next_user + "@example.com"}}}}.dump(),
                            "application/json");
        });
        server.Post("/api/users/find", [this](const httplib::Request& req, auto& res) {
            if (older) {
                res.status = 404;
                return;
            }
            last_authorization = req.get_header_value("Authorization");
            last_lookup = nlohmann::json::parse(req.body).at("email");
            if (last_lookup == "ben@example.com") {
                res.set_content(R"({"id":"ben","username":"ben"})", "application/json");
                return;
            }
            if (last_lookup == "slow@example.com") {
                asked_slow = true;
                while (!answer_slow) std::this_thread::sleep_for(1ms);
                res.set_content(R"({"id":"slow","username":"slow"})", "application/json");
                return;
            }
            if (last_lookup == "page@example.com") {  // not the account server, but it answers
                res.set_content("<html>Welcome</html>", "text/html");
                return;
            }
            res.status = last_lookup == "busy@example.com" ? 429 : 404;
            res.set_content(res.status == 429 ? R"({"error":"Too many searches. Wait an hour and try again."})"
                                              : R"({"error":"No CyxWiz account uses this email."})",
                            "application/json");
        });
        const int port = server.bind_to_any_port("127.0.0.1");
        Check(port > 0, "the account server starts");
        worker = std::thread([this] { server.listen_after_bind(); });
        server.wait_until_ready();
        base = "http://127.0.0.1:" + std::to_string(port) + "/api";
        AuthClient::Instance().SetApiBaseUrl(base);
    }
    ~Accounts() {
        server.stop();
        worker.join();
    }
    void SignIn(const std::string& user) {
        next_user = user;
        Check(AuthClient::Instance().LoginWithEmail(user + "@example.com", "fixture").get().success, "sign in " + user);
    }
};

// ---- Drawing without a window

std::string g_drawn;

void StartDrawing() {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(1280, 900);
    io.DeltaTime = 1.0f / 60.0f;
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    ImGui::GetPlatformIO().Platform_SetClipboardTextFn = [](ImGuiContext*, const char* text) { g_drawn += text; };
}

// Every word on the screen. ImGui ends its log with the first window that
// ends, so of a dialog's frame this is the text up to that dialog's end.
std::string Drawn(cyxwiz::Panel& panel, float width = 1200.0f, const char* window = "###CloudBrowser") {
    g_drawn.clear();
    for (int frame = 0; frame < 3; ++frame) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetWindowSize(window, ImVec2(width, 800));
        if (frame == 2) ImGui::LogToClipboard(0);
        panel.Render();
        ImGui::Render();
        Check(ImGui::GetDrawData()->TotalVtxCount > 0, "something is drawn");
        Check(ImGui::GetCurrentContext()->ColorStack.empty() && ImGui::GetCurrentContext()->StyleVarStack.empty(),
              "every pushed style is taken back");
    }
    return g_drawn;
}

// 0: My Datasets, 1: Public Datasets. The panel's tab bar is the only one.
void ShowTab(int index) {
    ImGuiTabBar* tabs = ImGui::GetCurrentContext()->TabBars.GetByIndex(0);
    ImGui::TabBarQueueFocus(tabs, &tabs->Tabs[index]);
}

// The dialog that was told to close takes ImGui's popup with it: one left
// behind would keep every other window from being clicked.
void Closed(gui::CloudBrowserPanel& panel) {
    Drawn(panel);
    Check(Access{panel}.Dialog().kind == Kind::None && ImGui::GetCurrentContext()->OpenPopupStack.empty(),
          "the dialog is closed");
}

bool Until(gui::CloudBrowserPanel& panel, const std::function<bool()>& done) {
    const auto deadline = std::chrono::steady_clock::now() + 8s;
    Access a{panel};
    for (;;) {
        cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
        a.Update();
        if (done()) return true;
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(1ms);
    }
}
void Settle(gui::CloudBrowserPanel& panel, const std::string& what) {
    Check(Until(panel, [&] { return Access{panel}.Idle(); }), "answered in time: " + what);
}

// ---- The checks

void SignInFirst(Accounts& accounts, cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    int asked = 0;
    panel.SetSignInCallback([&asked] { ++asked; });
    a.Update();
    std::string text = Drawn(panel);
    Check(Has(text, "Sign in to see cloud datasets") && Has(text, "Not signed in") && Has(text, "Sign in"),
          "signed out: the screen asks to sign in: " + text);
    Check(!Has(text, "Refresh") && !Has(text, "Search"), "signed out: nothing to use");
    Check(gateway.service.calls == 0, "signed out: CyxCloud is not asked");

    accounts.SignIn("ana");
    Settle(panel, "the first lists");
    text = Drawn(panel);
    for (const char* word : {"Cloud datasets", "1.8 GB of 5 GB used", "My Datasets", "Public Datasets", "Refresh", "Upload",
                             "Any trust level", "Show shared", "Who can see it", "Trust", "Size", "Files", "Created",
                             "factory-valves", "Only you", "412 MB", "You and one person", "3,204",
                             "Everyone with an account", "Shared with you", "Unknown source", "Use", "Actions"})
        Check(Has(text, word), std::string("on the screen: ") + word + "\n" + text);
    Check(a.Mine().size() == 5 && a.Public().size() == 2, "own, shared and public data arrived");
    Drawn(panel, 390.0f);  // a narrow window draws too
    a.Search("PUMP");
    text = Drawn(panel);
    Check(Has(text, "pump-sounds") && !Has(text, "factory-valves"), "the search filters the rows");
    a.Search("nothing-like-it");
    Check(Has(Drawn(panel), "No dataset matches"), "no match says so");
    a.Search("");
}

void PublicList(gui::CloudBrowserPanel& panel) {
    Access a{panel};
    ShowTab(1);
    std::string text = Drawn(panel);
    for (const char* word : {"Version", "License", "Shared by", "Size", "short-commands", "One-word voice commands",
                             "You", "bearing-vibration", "cyxwiz", "CC BY 4.0", "640 MB", "Use for training", "Details",
                             "Report"})
        Check(Has(text, word), std::string("on the public tab: ") + word + "\n" + text);
    Check(!Has(text, "Upload") && !Has(text, "Show shared") && !Has(text, "factory-valves"),
          "only what belongs to public data: " + text);
    Drawn(panel, 390.0f);
    a.Search("VIBRATION");
    text = Drawn(panel);
    Check(Has(text, "bearing-vibration") && !Has(text, "short-commands"), "the search filters public data too");
    a.Search("");
    ShowTab(0);
    Check(Has(Drawn(panel), "factory-valves"), "back on My Datasets");
}

// The gateway answers the newest 500 public datasets, and searches them all.
void PublicSearch(cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    const auto before = gateway.service.With([](auto& g) {
        const auto all = g.datasets;
        for (int i = 0; i < 600; ++i) {
            cloud_fixture::Dataset d;
            d.id = "pub-" + std::to_string(i);
            d.name = i == 0 ? "\xC3\x96lpumpe" : "set-" + std::to_string(i);
            d.owner = d.username = "cyxwiz";
            d.is_public = true;
            d.published = 1 + i;
            g.datasets.push_back(d);
        }
        return all;
    });
    const auto asked = [&] { return gateway.service.With([](auto& g) { return g.public_searches; }); };
    const auto answered = [&](const std::string& what) {
        Check(Until(panel, [&] { return a.Answered() && a.Idle(); }), "answered in time: " + what);
    };
    const auto wait = [&](std::chrono::milliseconds time) {
        const auto start = std::chrono::steady_clock::now();
        Until(panel, [&] { return std::chrono::steady_clock::now() - start > time; });
    };
    a.Refresh();
    Settle(panel, "a long public list");
    ShowTab(1);
    std::string text = Drawn(panel);
    Check(a.Public().size() == 500 && a.Public()[0].name == "set-599", "the newest 500");
    Check(Has(text, "The newest 500 public datasets are listed here, and there may be more."), "and the screen says so: " + text);

    // Typing asks nothing, and then once. Until the answer nobody says that there is no such data.
    const size_t first = asked().size();
    for (const char* typed : {"T", "TEST", " TEST MOTOR"}) {
        a.Search(typed);
        a.Update();
    }
    Check(asked().size() == first, "nothing is sent while the user types");
    text = Drawn(panel);
    Check(Has(text, "Searching all public datasets...") && !Has(text, "No dataset matches"), "it is still searching: " + text);
    answered("a search in the descriptions");
    Check(asked().size() == first + 1 && asked().back() == "TEST MOTOR", "one call, with all that was typed");
    text = Drawn(panel);
    Check(a.Public().size() == 1 && Has(text, "bearing-vibration") && !Has(text, "may be more"),
          "a row that was not among the 500 is found: " + text);

    // One call at a time, and the last search wins.
    gateway.service.With([](auto& g) {
        for (auto& d : g.datasets)
            if (d.id == "bearing") d.license = "CC0 1.0";
    });
    gateway.service.Hold("ListPublicDatasets");
    a.Search("set-1");
    a.Refresh();  // goes out with this search
    Check(Until(panel, [&] { return gateway.service.Waiting() == 1; }), "a slow refresh");
    a.Search("TEST MOTOR");  // taken back
    a.Update();
    gateway.service.Release();
    wait(500ms);
    Check(asked().size() == first + 3 && asked().back() == "TEST MOTOR", "the refresh is made for what is typed now");
    Check(a.Public().size() == 1 && a.Public()[0].license == "CC0 1.0", "and the row is the new one");
    gateway.service.Hold("ListPublicDatasets");
    a.Search("set-1");
    Check(Until(panel, [&] { return gateway.service.Waiting() == 1; }), "a slow search");
    a.Search("set-59");
    wait(500ms);
    Check(asked().size() == first + 4, "the next one waits until it is answered");
    gateway.service.Release();
    answered("the next search");
    Check(asked().size() == first + 5 && asked().back() == "set-59", "then it is sent");
    Check(a.Public().size() == 11 && a.Public().back().name == "set-59", "and its rows are the ones on the screen");

    a.Search("nothing-like-it");
    answered("a search without a match");
    text = Drawn(panel);
    Check(Has(text, "No dataset matches") && Has(text, "Clear the search to see the list again."), "no match says so: " + text);
    a.Search("\xC3\xB6LPUMPE");  // the gateway knows more letters than this screen
    answered("a search with an accent");
    Check(Has(Drawn(panel), "lpumpe"), "what the gateway found is shown");
    a.Search("set-");
    answered("a search with many matches");
    Check(Has(Drawn(panel), "The newest 500 matches are listed here, and there may be more."), "a long answer says so too");

    // A search that fails says so, and is not repeated by itself.
    gateway.service.Refuse("ListPublicDatasets", grpc::StatusCode::UNAVAILABLE, "Socket closed");
    a.Search("leaf");
    const size_t failing = asked().size();
    Check(Until(panel, [&] { return asked().size() > failing && a.Idle(); }), "a search without an answer");
    wait(500ms);
    Check(asked().size() == failing + 1, "it is asked once");
    text = Drawn(panel);
    Check(Has(text, "The list could not be loaded") && Has(text, "Try again") && !Has(text, "No dataset matches"),
          "nobody knows whether there is a match: " + text);
    Check(a.Bad() && Has(a.Notice(), "The public datasets could not be refreshed."), "and it is said: " + a.Notice());
    a.Refresh();
    answered("the same search again");
    Check(Has(Drawn(panel), "No dataset matches"), "now it is known");
    Same(a.Notice(), "", "a refresh that worked takes the words back");
    gateway.service.Refuse("ListDatasets", grpc::StatusCode::UNAVAILABLE, "Socket closed");
    a.RefreshMine();
    Settle(panel, "a refresh without an answer");
    Check(a.Bad() && Has(a.Notice(), "Your datasets could not be refreshed."), "one's own list says so too: " + a.Notice());
    a.RefreshMine();
    Settle(panel, "refresh");
    Same(a.Notice(), "", "and takes it back");

    // One's own list is whole, so its search is not the gateway's.
    ShowTab(0);
    Drawn(panel);
    const size_t other = asked().size();
    a.Search("motor");
    wait(500ms);
    Check(asked().size() == other, "a search in My Datasets asks nothing");
    ShowTab(1);
    Drawn(panel);
    answered("the search of the other tab");
    Check(a.Public().size() == 1, "the tab asks when it is opened");
    // A change keeps the search.
    a.Refresh();
    Settle(panel, "refresh");
    Check(a.Public().size() == 1 && asked().back() == "motor", "a refresh keeps the search");
    a.Search("");
    answered("the whole list");
    Check(a.Public().size() == 500, "clearing the search shows the list again");
    ShowTab(0);
    Drawn(panel);
    gateway.service.With([&](auto& g) { g.datasets = before; });
    a.Refresh();
    Settle(panel, "refresh");
}

// What other people typed is one line of text, whatever the gateway let through.
void TextOfOthers(cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    const std::string sent = "a\nb\tc\x1b[2Jd\x7f" "e\xC2\x9B" "f", clean = "a b c [2Jd e f";
    const std::string id = "val\tves";  // an id is no text: it goes back as it came
    const auto before = gateway.service.With([&](auto& g) {
        const auto all = g.datasets;
        for (auto& d : g.datasets) d.name = d.description = d.license = d.username = sent;
        g.datasets[0].source_path = g.datasets[0].paths[2].mutable_path_in_dataset()->assign(sent + ".parquet");
        g.datasets[0].id = id;
        g.datasets[0].paths[2].set_id("f\t3");
        g.datasets[1].shares["ben"].set_label(sent);
        g.datasets[4].verified_by = sent;
        g.datasets[4].id = "bea\tring";
        return all;
    });
    a.Refresh();
    Settle(panel, "refresh");
    Check(a.Mine().size() == 5 && a.Public().size() == 2, "the lists arrive");
    for (const auto& d : a.Mine()) {
        Same(d.name, clean, "a name");
        Same(d.description, clean, "a description");
    }
    for (const auto& d : a.Public()) {
        for (const std::string& text : {d.name, d.description, d.license, d.published_by}) Same(text, clean, "public data");
        if (!d.verified_by.empty()) {
            Same(d.verified_by[0], clean, "who verified it");
            Same(d.id, "bea\tring", "a public id");
            Same(d.cached_dataset_id, d.id, "the id to train from");
        }
    }
    Check(a.Find(id) != nullptr, "an id is as the gateway sent it");
    Check(!Has(Drawn(panel), "\x1b"), "the screen has no control characters");
    a.Details(id);
    Settle(panel, "details");
    Same(a.Dialog().error, "", "the gateway knows the id");
    Same(a.Dialog().files.at(2).id, "f\t3", "a file's id");
    Same(a.Dialog().dataset.source_path, clean + ".parquet", "the path in Drive");
    Same(a.Dialog().files.at(2).path, clean + ".parquet", "a file's path");
    a.Close();
    Closed(panel);
    a.AskWho("leaves");
    Settle(panel, "ask who can see it");
    Same(a.Dialog().shares.at(0).label, clean, "a share's label");
    a.Close();
    Closed(panel);
    gateway.service.Refuse("GetDatasetInfo", grpc::StatusCode::NOT_FOUND, sent);
    a.Use("valves", clean);
    Settle(panel, "a refusal");
    Same(a.Notice(), clean + ".", "the server's sentence");
    Same(cyxwiz::cloud::Client()->GetLastError(), "GetDatasetInfo failed: " + clean, "and in the log");
    gateway.service.With([&](auto& g) { g.datasets = before; });
    a.Refresh();
    Settle(panel, "refresh");
}

void Publishing(cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    a.AskWho("valves");
    Settle(panel, "ask who can see it");
    a.Dialog().form.who = view::Who::Everyone;
    Drawn(panel);
    const int before = gateway.service.calls;
    a.Save();
    Check(gateway.service.calls == before && a.Open(Kind::Access), "nothing is sent before the form is complete");
    a.Dialog().form.about = " \n Readings from\na\tvalve.\r\n ";
    a.Dialog().form.license = "CC BY 4.0";
    a.Dialog().form.rights = true;

    gateway.service.Refuse("SetDatasetVisibility", grpc::StatusCode::FAILED_PRECONDITION,
                           "These files are locked with your own key, so nobody else could read them.");
    a.Save();
    Settle(panel, "a refused publication");
    Check(a.Open(Kind::Access), "a refusal leaves the dialog open");
    Same(a.Dialog().error, "These files are locked with your own key, so nobody else could read them.", "the server's sentence");
    Same(a.Dialog().form.license, "CC BY 4.0", "what was typed stays");
    Drawn(panel);

    a.Save();
    Settle(panel, "a publication");
    Check(!a.Open(Kind::Access), "the dialog closes");
    Same(a.Notice(), "factory-valves is public. You can undo this for 24 hours.", "after publishing");
    Same(a.Who("valves"), "Everyone, undo for 24 hours", "the row after publishing");
    Check(a.Public().size() == 3, "the public list has it");
    gateway.service.With([](auto& g) {
        Same(g.last_publish.description(), "Readings from a valve.", "description sent");
        Same(g.last_publish.license(), "CC BY 4.0", "license sent");
        Check(g.last_publish.rights_confirmed(), "rights sent");
    });
    Drawn(panel);

    gateway.service.Refuse("ListDatasets", grpc::StatusCode::UNAVAILABLE, "Socket closed");
    a.MakePrivate("valves");
    Settle(panel, "an undo, and no list after it");
    Check(Has(a.Notice(), "factory-valves is private again. Your datasets could not be refreshed."),
          "it is said that the row shows what was before: " + a.Notice());
    Same(a.Who("valves"), "Everyone, undo for 24 hours", "the row is old");
    a.RefreshMine();
    Settle(panel, "refresh");
    Same(a.Notice(), "", "and the words go with the next list");
    for (const char* call : {"SetDatasetVisibility", "ListDatasets"})
        gateway.service.Refuse(call, grpc::StatusCode::UNAVAILABLE, "Socket closed");
    a.MakePrivate("valves");
    Settle(panel, "a change that fails, and no list after it");
    const std::string failed = a.Notice();
    a.RefreshMine();
    Settle(panel, "refresh");
    Check(a.Bad() && !failed.empty(), "a change that failed is said");
    Same(a.Notice(), failed, "and a list that arrives does not take that back");
    a.Refresh();
    Settle(panel, "refresh");
    Same(a.Who("valves"), "Only you", "the row after the undo");
    Check(a.Public().size() == 2, "the public list lost it");

    // An account can have 100 public datasets.
    const auto datasets = gateway.service.With([](auto& g) {
        const auto all = g.datasets;
        g.datasets.insert(g.datasets.end(), 99, all[2]);
        return all;
    });
    a.AskWho("valves");
    Settle(panel, "ask who can see it");
    a.Dialog().form = {view::Who::Everyone, "", true, true, "Readings from a valve.", "MIT", true};
    a.Save();
    Settle(panel, "one public dataset too many");
    Same(a.Dialog().error, "An account can have 100 public datasets.", "the server's limit");
    a.Close();
    Closed(panel);
    gateway.service.With([&](auto& g) { g.datasets = datasets; });
    a.Refresh();
    Settle(panel, "refresh");

    a.MakePrivate("words");  // an old row on the screen: the server decides
    Settle(panel, "undo too late");
    Same(a.Notice(), "The 24 hours are over: this data stays public. Only CYXWIZ can take it down.", "too late");
    Check(a.Bad(), "shown as a failure");
}

void Sharing(Accounts& accounts, cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    a.AskWho("valves");
    Settle(panel, "ask who can see it");
    a.Dialog().form.who = view::Who::OnePerson;
    a.Dialog().form.email = "nobody@example.com";
    a.Save();
    Settle(panel, "an unknown email");
    Check(a.Open(Kind::Access), "an unknown email leaves the dialog open");
    Same(a.Dialog().error, "No CyxWiz account uses this email.", "the account server's sentence");
    a.Dialog().form.email = "busy@example.com";
    a.Save();
    Settle(panel, "too many searches");
    Same(a.Dialog().error, "Too many searches. Wait an hour and try again.", "the account server's limit");
    a.Dialog().form.email = "page@example.com";
    a.Save();
    Settle(panel, "an answer that names nobody");
    Same(a.Dialog().error, "The CyxWiz account server could not look up this email. Try again later.",
         "an answer without an account shares with nobody");
    accounts.older = true;
    a.Save();
    Settle(panel, "an older account server");
    Same(a.Dialog().error, "This CyxWiz account server does not support finding people by email yet.", "no lookup there");
    accounts.older = false;

    a.Dialog().form.email = " ben@example.com ";
    a.Dialog().form.download = false;
    a.Save();
    Settle(panel, "a share");
    Same(accounts.last_lookup, "ben@example.com", "the lookup gets the bare address");
    Same(accounts.last_authorization, "Bearer " + AuthClient::Instance().GetJwtToken(), "the lookup is signed in");
    gateway.service.With([](auto& g) {
        Same(g.last_share.share_with_user_id(), "ben", "shared with the account that was found");
        Same(g.last_share.label(), "ben@example.com", "the label is what the owner typed");
        Check(g.last_share.permissions_size() == 1 && g.last_share.permissions(0) == "stream", "training only");
    });
    Same(a.Notice(), "factory-valves is shared with ben@example.com.", "after sharing");
    Same(a.Who("valves"), "You and one person", "the row after sharing");

    // The owner sees with whom, and stops it.
    a.AskWho("valves");
    Settle(panel, "the people");
    Check(a.Open(Kind::Access) && a.Dialog().shares.size() == 1, "the dialog lists the person");
    Drawn(panel);
    a.Stop(0);
    Settle(panel, "stop sharing");
    Check(a.Open(Kind::Access) && a.Dialog().shares.empty() && a.Dialog().error.empty(), "the person is gone from the dialog");
    Same(a.Who("valves"), "Only you", "the row after stopping");
    a.Close();
    Closed(panel);

    // Only me takes everyone away.
    a.AskWho("leaves");
    Settle(panel, "the people of leaf-photos");
    a.Dialog().form.who = view::Who::OnlyMe;
    a.Save();
    Settle(panel, "only me");
    Same(a.Notice(), "leaf-photos is private.", "after Only me");
    gateway.service.With([](auto& g) { Check(g.datasets[1].shares.empty(), "CyxCloud has no share left"); });
    Same(a.Who("leaves"), "Only you", "the row after Only me");
}

// A call that breaks off ends itself only: the public list is still asked for once at a time.
void BrokenCall(cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    const auto asked = [&] { return gateway.service.With([](auto& g) { return g.public_searches.size(); }); };
    a.AskWho("valves");
    Settle(panel, "ask who can see it");
    gateway.service.Hold("ListPublicDatasets");
    a.Refresh();
    Check(Until(panel, [&] { return gateway.service.Waiting() == 1; }), "a slow public list");
    a.FindUser([](const std::string&) -> cyxwiz::auth::UserLookup { throw std::runtime_error("made to fail"); });
    a.Dialog().form.who = view::Who::OnePerson;
    a.Dialog().form.email = "ben@example.com";
    a.Save();
    Check(Until(panel, [&] { return !a.Dialog().busy; }), "a call that breaks off is answered");
    Same(a.Notice(), "CyxCloud could not do this. Try again later.", "and says so");
    const size_t one = asked();
    a.Refresh();
    const auto start = std::chrono::steady_clock::now();
    Until(panel, [&] { return std::chrono::steady_clock::now() - start > 300ms; });
    Check(asked() == one, "the next public list waits for the slow one");
    gateway.service.Release();
    Settle(panel, "both public lists");
    Check(asked() == one + 1, "then it is asked for");
    a.FindUser([](const std::string& email) { return AuthClient::Instance().FindUserByEmail(email); });
    a.Close();
    Closed(panel);
}

// The row on the screen may be old: meanwhile the website or the command line
// published the dataset, or changed whom it is shared with.
void ChangedElsewhere(cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    const auto publish = [&](int64_t undo_until) {
        gateway.service.With([&](auto& g) {
            g.datasets[0].is_public = undo_until >= 0;
            g.datasets[0].license = "MIT";
            g.datasets[0].undo_until = std::max<int64_t>(undo_until, 0);
        });
    };
    const std::string take_back =
        "factory-valves is public. To take it back, choose Actions > Make private again on its row.";

    // Published before the dialog opens.
    Same(a.Who("valves"), "Only you", "the row before");
    publish(std::time(nullptr) + 3600);
    a.AskWho("valves");
    Settle(panel, "published elsewhere");
    Check(!a.Open(Kind::Access) && a.Bad(), "no dialog that says it is private");
    Same(a.Notice(), take_back, "what is true, and what to do");
    Same(a.Who("valves"), "Everyone, undo for 1 hour", "the row is brought up to date");
    Check(a.Public().size() == 3, "and so is the public list");

    // Published while the dialog is open, with people to stop sharing with and without.
    for (const bool shared : {false, true}) {
        publish(-1);
        gateway.service.With([&](auto& g) {
            if (shared) g.datasets[0].shares["ben"].set_share_id("share-ben");
        });
        a.Refresh();
        Settle(panel, "refresh");
        a.AskWho("valves");
        Settle(panel, "ask who can see it");
        Check(a.Open(Kind::Access) && a.Dialog().shares.size() == (shared ? 1u : 0u), "the dialog opens");
        a.Dialog().form.who = view::Who::OnlyMe;
        publish(shared ? 0 : std::time(nullptr) + 3600);
        a.Save();
        Settle(panel, "Only me on public data");
        Check(!Has(a.Notice(), "is private") && a.Open(Kind::Access), "public data is never called private: " + a.Notice());
        Same(a.Dialog().error, shared ? "factory-valves is public, and it stays public. Only CYXWIZ can take it down." : take_back,
             "the dialog says so");
        Check(a.Dialog().shares.empty(), "and no longer lists who was removed");
        Same(a.Who("valves"), shared ? "Everyone with an account" : "Everyone, undo for 1 hour", "the row is brought up to date");
        a.Close();
        Closed(panel);
    }
    // Made public from here and there: what the other one wrote stays.
    publish(-1);
    a.Refresh();
    Settle(panel, "refresh");
    a.AskWho("valves");
    Settle(panel, "ask who can see it");
    a.Dialog().form = {view::Who::Everyone, "", true, true, "Written here.", "CC0", true};
    publish(std::time(nullptr) + 3600);
    a.Save();
    Settle(panel, "publishing what is public");
    Same(a.Dialog().error, "This data is already public.", "nothing is changed without a word");
    Same(a.Find("valves")->license, "MIT", "the row has what is true");
    a.Close();
    Closed(panel);
    publish(-1);
    a.Refresh();
    Settle(panel, "refresh");

    // Shared elsewhere, then stopped elsewhere.
    Same(a.Who("valves"), "Only you", "the row before");
    gateway.service.With([](auto& g) { g.datasets[0].shares["ben"].set_label("ben@example.com"); });
    a.AskWho("valves");
    Settle(panel, "shared elsewhere");
    Check(a.Dialog().shares.size() == 1 && a.Dialog().form.who == view::Who::OnePerson, "the dialog knows the person");
    Check(Has(Drawn(panel), "ben@example.com"), "and shows them");
    a.Close();
    Closed(panel);
    a.Refresh();
    Settle(panel, "refresh");
    Same(a.Who("valves"), "You and one person", "the row before");
    gateway.service.With([](auto& g) { g.datasets[0].shares.clear(); });
    a.AskWho("valves");
    Settle(panel, "stopped elsewhere");
    a.Dialog().form.who = view::Who::OnePerson;
    const std::string text = Drawn(panel);
    Check(Has(text, "Their account email") && !Has(text, "Shared with now") && !Has(text, "Loading"),
          "nobody is left, and nothing is waited for: " + text);
    Check(!Has(view::MakeAccess(a.Dialog().dataset, {}, a.Dialog().shares.size(), "").only_me_hint, "stops sharing"),
          "Only me has nobody to stop sharing with");
    a.Close();
    Closed(panel);
    a.Refresh();
    Settle(panel, "refresh");

    gateway.service.Refuse("GetDatasetInfo", grpc::StatusCode::NOT_FOUND, "This dataset does not exist.");
    a.AskWho("valves");
    Settle(panel, "deleted elsewhere");
    Check(!a.Open(Kind::Access), "no dialog for a dataset that is gone");
    Same(a.Notice(), "This dataset does not exist.", "deleted elsewhere");
}

// CyxCloud did it, and its answer came too late.
void LateAnswers(cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    const std::string late = "CyxCloud did not answer. This may have been done: check the list before you try again.";
    const auto lose = [&](const char* call) {
        gateway.service.Refuse(call, grpc::StatusCode::DEADLINE_EXCEEDED, "Deadline Exceeded");
    };
    const auto cut = [&](const char* call) {  // the connection was lost before the answer came
        gateway.service.Refuse(call, grpc::StatusCode::UNAVAILABLE, "Socket closed");
    };
    a.AskWho("valves");
    Settle(panel, "ask who can see it");
    a.Dialog().form = {view::Who::Everyone, "", true, true, "Readings from a valve.", "MIT", true};
    gateway.service.With([](auto& g) {
        g.datasets[0].is_public = true;
        g.datasets[0].undo_until = std::time(nullptr) + 3600;
    });
    lose("SetDatasetVisibility");
    a.Save();
    Settle(panel, "a publication without an answer");
    Same(a.Dialog().error, late, "a publication");
    Same(a.Who("valves"), "Everyone, undo for 1 hour", "the row says that it was done");
    Check(a.Public().size() == 3, "and so does the public list");
    a.Close();
    Closed(panel);
    cut("SetDatasetVisibility");
    a.MakePrivate("valves");
    Settle(panel, "an undo without an answer");
    Same(a.Notice(), late, "an undo");
    a.MakePrivate("valves");
    Settle(panel, "undo");

    a.AskWho("valves");
    Settle(panel, "ask who can see it");
    a.Dialog().form.who = view::Who::OnePerson;
    a.Dialog().form.email = "ben@example.com";
    gateway.service.With([](auto& g) { g.datasets[0].shares["ben"].set_share_id("share-ben"); });
    lose("ShareDataset");
    a.Save();
    Settle(panel, "a share without an answer");
    Same(a.Dialog().error, late, "a share");
    Check(a.Dialog().shares.size() == 1, "the dialog says that it was done");
    a.Save();
    Settle(panel, "a share");
    a.AskWho("valves");
    Settle(panel, "ask who can see it");
    lose("RemoveDatasetShare");
    a.Stop(0);
    Settle(panel, "stop sharing without an answer");
    Same(a.Dialog().error, late, "stop sharing");
    gateway.service.Refuse("ListDatasetShares", grpc::StatusCode::UNAVAILABLE, "gone");
    a.Stop(0);
    Settle(panel, "stop sharing");
    Check(a.Dialog().shares.empty() && a.Dialog().error.empty(), "the person is gone, also when the list does not come");
    a.Close();
    Closed(panel);

    cut("DeleteDataset");
    cut("ListPublicDatasets");  // the lists that are asked for after it do not hide what it says
    a.AskRemove("valves");
    Settle(panel, "ask to delete");
    a.Remove();
    Settle(panel, "a deletion without an answer");
    Same(a.Notice(), late, "a deletion");
    Closed(panel);
    // What changes nothing cannot have been done.
    for (const auto& how : {std::function<void(const char*)>(lose), std::function<void(const char*)>(cut)}) {
        how("GetDatasetInfo");
        a.Use("valves", "factory-valves");
        Settle(panel, "a question without an answer");
        Same(a.Notice(), "CyxCloud did not answer. Check your connection and try again.", "a question");
    }
}

// The Dataset Manager. Its schema comes with the dataset, not with the list.
// Test Stream: why CyxCloud refuses is on the screen, to the end of the
// sentence. The stream has its own thread, which must not touch what the
// screen reads.
void DatasetManager() {
    const std::string why = "A batch holds at most 256 MB: ask for a batch size of at most 12 with this dataset";
    const char* window = "###DatasetManager";
    cloud_fixture::Server gateway;
    gateway.service.With([](auto& g) { g.datasets[0].schema = "{\"type\": \"table\"}"; });
    network::DataStreamClient client;
    Check(client.Connect(gateway.address), "connected");
    client.SetAuthToken("token-ana");
    gui::CloudDatasetManagerPanel panel;
    panel.SetVisible(true);
    panel.SetDataStreamClient(&client);
    network::AccountDatasets account;
    Check(client.ListDatasets(account) && account.datasets.at(0).id == "valves" && account.datasets[0].schema_json.empty(),
          "a dataset of the list");
    panel.SetDataset(account.datasets[0]);
    Drawn(panel, 420.0f, window);
    ImGuiTabBar* tabs = ImGui::GetCurrentContext()->TabBars.GetByIndex(0);
    ImGui::TabBarQueueFocus(tabs, &tabs->Tabs[1]);
    const std::string schema = Drawn(panel, 420.0f, window);
    Check(Has(schema, "Dataset Schema") && Has(schema, "{\"type\": \"table\"}"), "the dataset's schema: " + schema);
    const ImGuiID streaming = tabs->Tabs.back().ID;
    ImGui::TabBarQueueFocus(tabs, &tabs->Tabs.back());
    Check(Has(Drawn(panel, 420.0f, window), "Test Stream"), "the Streaming tab");
    const float width = ImGui::FindWindowByName(window)->ContentSize.x;

    gateway.service.Refuse("StreamBatches", grpc::StatusCode::INVALID_ARGUMENT, why);
    ImGui::ActivateItemByID(ImHashStr(ICON_FA_PLAY " Test Stream", 0, streaming));
    Drawn(panel, 420.0f, window);
    const auto deadline = std::chrono::steady_clock::now() + 8s;
    while (client.IsStreaming() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
    client.StopStreaming();  // its thread has ended
    Check(gateway.service.calls == 3, "the stream was asked for");
    Check(!Has(Drawn(panel, 420.0f, window), why), "the stream's thread leaves the screen alone");
    cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
    const std::string text = Drawn(panel, 420.0f, window);
    Check(Has(text, why), "the server's sentence: " + text);
    Check(ImGui::FindWindowByName(window)->ContentSize.x == width, "it wraps in a narrow panel");
}

// Shared with ana later than all that is there: the newest come first.
void AddShared(cloud_fixture::Gateway& gateway, int count) {
    std::vector<cloud_fixture::Dataset> shared(count);
    for (int i = 0; i < count; ++i) {
        shared[i].id = shared[i].name = "theirs-" + std::to_string(i);
        shared[i].owner = "eve";
        shared[i].shares["ana"].set_share_id("share-ana");
    }
    gateway.datasets.insert(gateway.datasets.begin(), shared.begin(), shared.end());
}

gui::MLNode DataInputFor(const std::string& dataset, const std::string& file) {
    gui::NodeEditor editor;
    editor.AddDataInputFromCloud(dataset, dataset, file, "table.parquet", 10);
    return gui::SavedGraphTestAccess::Queued(editor);
}

void AddOwn(cloud_fixture::Gateway& gateway, int count) {
    for (int i = 0; i < count; ++i) {
        cloud_fixture::Dataset d;
        d.id = d.name = "own-" + std::to_string(i);
        d.owner = "ana";
        d.paths = {cloud_fixture::File("own-file", "table.parquet", 10)};
        gateway.datasets.push_back(d);
    }
}

void ApplyInDataInput(cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    gui::NodeEditor editor;
    panel.SetDatasetSelectedCallback([&](const network::CloudDatasetInfo& d, const network::CloudFileInfo& f) {
        editor.AddDataInputFromCloud(d.id, d.name, f.id, cyxwiz::CloudFileName(f.path), static_cast<uint64_t>(f.size_bytes));
    });
    a.Use("bearing", "bearing-vibration");  // another account's, neither own nor shared
    Settle(panel, "use for training");
    gui::MLNode node = gui::SavedGraphTestAccess::Queued(editor);
    Same(node.parameters["cloud_dataset_id"], "bearing", "the new Data Input");
    Same(node.parameters["dataset_name"], "", "it has no name for a job before Apply");

    gui::DataInputDialog dialog(&node);
    gui::CloudLifetimeTestAccess input{dialog};
    const auto list = [&](gui::CloudLifetimeTestAccess& of) {
        of.List();
        Check(Until(panel, [&] { return of.Listed(); }), "the Data Input's lists arrive");
    };
    for (const char* time : {"first", "after a refresh"}) {
        list(input);
        const auto shown = input.View();
        Check(shown.can_apply, std::string("public data can be applied, ") + time + ": " + shown.apply_blocked_reason);
        Check(std::count_if(input.Rows().begin(), input.Rows().end(), [&](const auto& row) {
                  return row.id == input.Chosen() && row.name == "bearing-vibration" && row.trust == "Unknown source";
              }) == 1, "it is chosen in the list, and not called one's own");
        Same(shown.dataset_name, "bearing-vibration", "and its name is in the field");
    }
    input.Apply();
    Same(node.parameters["dataset_name"], "readings", "a job needs this name");
    Same(node.parameters["configured"], "true", "applied");
    Same(node.parameters["cloud_file_id"], "f5", "the file");

    gateway.service.With([](auto& g) { g.datasets[4].is_public = false; });  // taken down
    list(input);
    Check(!input.View().can_apply, "data that is gone cannot be applied");
    Same(input.View().datasets_hint, "The dataset of this Data Input is not available. This dataset does not exist.", "and it says why");
    // Another one is chosen and applied: what was wrong with the first is past.
    gateway.service.Refuse("GetDatasetInfo", grpc::StatusCode::FAILED_PRECONDITION, "This dataset is being deleted.");
    input.Choose("valves", "f3");
    Check(Until(panel, [&] { return input.Listed(); }), "a refusal arrives");
    Same(input.View().files_hint, "Could not list files: This dataset is being deleted.", "the server's sentence for the files");
    input.Choose("valves", "f3");
    Check(Until(panel, [&] { return input.Listed(); }), "the files of another dataset arrive");
    Check(Has(input.View().datasets_hint, "is not available"), "until Apply the Data Input still uses the first");
    input.Apply();
    Same(node.parameters["cloud_dataset_id"], "valves", "another dataset is applied");
    Check(!Has(input.View().datasets_hint, "is not available"), "nothing is missing now: " + input.View().datasets_hint);
    gateway.service.With([](auto& g) { g.datasets[4].is_public = true; });
    gateway.service.Refuse("ListDatasets", grpc::StatusCode::UNAVAILABLE, "Socket closed");
    list(input);
    Same(input.View().datasets_hint, "Could not list datasets: CyxCloud did not answer. Check your connection and try again.",
         "a sentence for the list too");

    // However much others share, and lately, all of the account's own data is there, and first.
    const auto before = gateway.service.With([](auto& g) {
        const auto all = g.datasets;
        AddShared(g, 150);
        AddOwn(g, 120);
        return all;
    });
    gui::MLNode own = DataInputFor("own-119", "own-file");
    gui::DataInputDialog own_dialog(&own);
    gui::CloudLifetimeTestAccess own_input{own_dialog};
    list(own_input);
    const auto& rows = own_input.Rows();
    const auto is_own = [](const auto& row) { return row.trust == "Self"; };
    Check(own_input.View().can_apply && std::count_if(rows.begin(), rows.end(), is_own) == 4 + 120, "every own dataset");
    Check(std::is_partitioned(rows.begin(), rows.end(), is_own), "before what others share");
    Check(rows.size() == 4 + 120 + 1 + 150, "which is all there too");
    gateway.service.With([&](auto& g) { g.datasets = before; });
}

void DrawDataInput(gui::CloudLifetimeTestAccess& input) {
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2(900, 500));
    ImGui::Begin("###DataInput");
    ImGui::TextUnformatted("Source");
    input.Draw();
    ImGui::End();
    ImGui::Render();
}

// The Data Input's dataset field with a long list: it opens, and the row that is
// clicked is the one that is chosen.
void PickFirst(gui::CloudBrowserPanel& panel, gui::CloudLifetimeTestAccess& input) {
    const std::string dataset = input.Rows().at(0).id, name = input.Rows()[0].name;
    Check(input.Chosen() != dataset, "another one is chosen before");
    const auto draw = [&] { DrawDataInput(input); };
    draw();
    const ImGuiID table = ImHashStr("##cloud_pick", 0, ImGui::FindWindowByName("###DataInput")->ID);
    ImGui::ActivateItemByID(ImHashStr("##cloud_dataset", 0, table));
    for (int frame = 0; frame < 3; ++frame) draw();
    auto& open = ImGui::GetCurrentContext()->OpenPopupStack;
    Check(open.Size == 1 && open.back().Window, "the list is open");
    ImGui::ActivateItemByID(ImHashStr(name.c_str(), 0, ImHashStr(dataset.c_str(), 0, open.back().Window->ID)));
    for (int frame = 0; frame < 3; ++frame) draw();
    Same(input.Chosen(), dataset, "the row that was clicked");
    Check(Until(panel, [&] { return input.Listed(); }), "its files arrive");
    Same(input.View().dataset_name, name, "and its name is in the field");
}

// The files' paths with the bucket's name (valves) and without it (leaves).
void UseAndDetails(cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    std::string used;
    panel.SetDatasetSelectedCallback([&](const network::CloudDatasetInfo& d, const network::CloudFileInfo& f) {
        used = d.id + "/" + d.name + "/" + f.id;
    });
    a.Use("valves", "factory-valves");
    Settle(panel, "use for training");
    Same(used, "valves/factory-valves/f3", "the largest trainable file, a path with the bucket's name");
    Same(a.Notice(), "factory-valves is ready to use in the graph.", "after Use");
    a.Use("leaves", "leaf-photos");
    Settle(panel, "use for training");
    Same(used, "leaves/leaf-photos/f4", "the largest trainable file, a path without it");
    used.clear();
    a.Use("words", "short-commands");
    Settle(panel, "nothing to train from");
    Check(used.empty() && a.Bad() && Has(a.Notice(), "no Arrow IPC or Parquet file"), "no trainable file says so");
    a.Use("gone", "gone");
    Settle(panel, "a dataset that is gone");
    Same(a.Notice(), "This dataset does not exist.", "the server's sentence, not its code");

    a.Details("valves");
    Check(a.Dialog().busy, "the details open at once and load the files");
    Drawn(panel);
    Settle(panel, "details");
    Check(a.Dialog().files.size() == 3 && !a.Dialog().busy, "the files are listed");
    Drawn(panel);
    a.Close();
    Closed(panel);

    a.Verify("valves");
    Settle(panel, "verification");
    Check(a.Dialog().verified && a.Dialog().verified->passed, "verified");
    gateway.service.With([](auto& g) { Check(g.last_verify_full, "every file is looked at, not only the list"); });
    Drawn(panel);
    a.Close();
    Closed(panel);
    // Closing the window ends the check.
    gateway.service.Hold("VerifyDataset");
    a.Verify("valves");
    Check(Until(panel, [&] { return gateway.service.Waiting(); }), "a slow check is running");
    a.Close();
    Check(Until(panel, [&] { return a.Idle() && gateway.service.cancelled == 1; }), "closing ends the check");
    gateway.service.Release();
    Drawn(panel);
}

void Reporting(cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    gateway.service.Refuse("ReportDataset", grpc::StatusCode::RESOURCE_EXHAUSTED, "Too many reports today.");
    a.Report("bearing", "bearing-vibration");
    Settle(panel, "a refused report");
    Same(a.Notice(), "Too many reports today.", "a refused report says why");
    a.Report("bearing", "bearing-vibration");
    Settle(panel, "a report");
    Same(a.Notice(), "Thank you. CYXWIZ will look at bearing-vibration.", "after a report");
    gateway.service.With([](auto& g) { Check(g.reports == std::vector<std::string>{"ana:bearing"}, "reported once"); });
    // Its owner made it private after the list was loaded.
    a.Report("pumps", "pump-sounds");
    Settle(panel, "a report of private data");
    Same(a.Notice(), "Only public data can be reported.", "the server decides");
}

void Removing(cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    a.AskRemove("notes");
    Settle(panel, "ask to delete data from Drive");
    Drawn(panel);
    Check(a.Open(Kind::Removal), "it asks first");
    Same(a.Dialog().removal.text, "The files stay in your Drive. Nobody else can read them any more.", "from Drive");
    a.Remove();
    Settle(panel, "delete data from Drive");
    Same(a.Notice(), "example-notes is deleted. Its files are still in your Drive.", "after deleting it");
    Closed(panel);

    // The dialog comes for the last question only, and not when the panel was closed meanwhile.
    gateway.service.Hold("GetDatasetInfo");
    a.AskRemove("words");
    Check(Until(panel, [&] { return gateway.service.Waiting(); }), "the answer takes its time");
    a.Show(false);
    gateway.service.Release();
    Settle(panel, "an answer for nobody");
    Check(!a.Open(Kind::Removal), "no dialog waits in a closed panel");
    a.Show(true);
    gateway.service.Hold("GetDatasetInfo");
    a.AskRemove("words");
    Check(Until(panel, [&] { return gateway.service.Waiting(); }), "the first question is held");
    a.AskRemove("valves");
    Check(Until(panel, [&] { return a.Open(Kind::Removal); }), "the second one is answered");
    Same(a.Dialog().dataset.id, "valves", "with its own dialog");
    a.Close();
    Closed(panel);
    gateway.service.Release();
    Settle(panel, "the first answer comes late");
    Check(!a.Open(Kind::Removal), "and opens nothing");

    a.AskRemove("words");
    Settle(panel, "ask to remove public data");
    Same(a.Dialog().removal.title, "Remove short-commands from your list?", "public for longer than 24 hours");
    Check(Has(a.Dialog().removal.text, "still counts towards your 5 GB"), "it still counts");
    Drawn(panel);
    a.Remove();
    Settle(panel, "remove public data");
    Same(a.Notice(), "short-commands left your list. It is still public.", "after removing it");
    Check(!a.Find("words") && a.Public().size() == 2, "off the list, still public");
    Drawn(panel);

    // The gateway's clock decides, not the row on the screen: the row says it
    // can be undone, meanwhile it cannot.
    gateway.service.With([](auto& g) {
        g.datasets[0].is_public = true;
        g.datasets[0].license = "MIT";
        g.datasets[0].undo_until = std::time(nullptr) + 3600;
    });
    a.Refresh();
    Settle(panel, "refresh");
    Same(a.Who("valves"), "Everyone, undo for 1 hour", "one hour left");
    gateway.service.With([](auto& g) { g.datasets[0].undo_until = 1; });
    a.AskRemove("valves");
    Settle(panel, "ask again");
    Same(a.Dialog().removal.button, "Remove from my list", "the dialog has what is true now");
    a.Close();
    Closed(panel);
    gateway.service.With([](auto& g) {
        g.datasets[0].is_public = false;
        g.datasets[0].undo_until = 0;
    });
    a.Refresh();
    Settle(panel, "refresh");

    gateway.service.Refuse("DeleteDataset", grpc::StatusCode::UNAVAILABLE, "tcp handshaker shutdown");
    a.AskRemove("valves");
    Settle(panel, "ask to delete");
    Same(a.Dialog().removal.button, "Delete everywhere", "private data");
    a.Remove();
    Settle(panel, "a deletion that fails");
    Check(a.Bad() && !Has(a.Notice(), "handshaker") && a.Find("valves"), "a failed deletion says so and keeps the row");
    Drawn(panel);
}

// A dialog holds its own dataset: the list may change under it.
void ListsChangeUnderADialog(cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    a.AskWho("leaves");
    Settle(panel, "ask who can see it");
    gateway.service.With([](auto& g) {
        cloud_fixture::Dataset extra;
        extra.id = "new";
        extra.name = "new-data";
        extra.owner = "ana";
        g.datasets.insert(g.datasets.begin(), 40, extra);
        for (int i = 0; i < 40; ++i) g.datasets[static_cast<size_t>(i)].id = "new-" + std::to_string(i);
    });
    a.Refresh();
    Settle(panel, "a longer list");
    a.Dialog().form.who = view::Who::OnePerson;
    a.Dialog().form.email = "ben@example.com";
    a.Save();
    Settle(panel, "a share after the list changed");
    gateway.service.With([](auto& g) {
        Same(g.last_share.dataset_id(), "leaves", "the dataset the dialog was opened for");
        g.datasets.erase(g.datasets.begin(), g.datasets.begin() + 40);
    });

    // A slow, older list never replaces a newer one.
    a.Refresh();
    Settle(panel, "refresh");
    gateway.service.Hold("ListDatasets");
    a.RefreshMine();
    Check(Until(panel, [&] { return gateway.service.Waiting(); }), "the old listing is held");
    gateway.service.With([](auto& g) {
        cloud_fixture::Dataset extra;
        extra.id = "late";
        extra.name = "late-data";
        extra.owner = "ana";
        g.datasets.push_back(extra);
    });
    a.RefreshMine();
    Check(Until(panel, [&] { return a.Find("late") != nullptr; }), "the newer listing arrives first");
    gateway.service.Release();
    Settle(panel, "the old listing");
    Check(a.Find("late") != nullptr, "the older answer does not replace it");
    gateway.service.With([](auto& g) { g.datasets.pop_back(); });
}

void ManyDatasets(cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    gateway.service.With([](auto& g) {
        for (int i = 0; i < 250; ++i) {
            cloud_fixture::Dataset d;
            d.id = "many-" + std::to_string(i);
            d.name = "set-" + std::to_string(i);
            d.owner = "ana";
            g.datasets.push_back(d);
        }
    });
    const size_t before = a.Mine().size();
    a.RefreshMine();
    Settle(panel, "a list of 250 more");
    Check(a.Mine().size() >= 250 && a.Find("many-249") && a.Mine().size() > before, "every dataset is listed");
    Check(!Has(Drawn(panel), "are listed here"), "the list is whole, and nothing says otherwise");

    // More than the screen lists: it says so, also when a search finds
    // nothing, and leaves out what others share.
    const size_t listed = a.Mine().size();
    const auto own = std::count_if(a.Mine().begin(), a.Mine().end(), [](const auto& d) { return d.owned; });
    const auto all = gateway.service.With([&](auto& g) {
        const auto now = g.datasets;
        AddShared(g, static_cast<int>(5350 - listed));
        return now;
    });
    a.RefreshMine();
    Settle(panel, "a very long list");
    const std::string cut = "Only 5,000 of your 5,350 datasets are listed here.";
    Check(a.Mine().size() == 5000, "the list ends");
    Check(std::count_if(a.Mine().begin(), a.Mine().end(), [](const auto& d) { return d.owned; }) == own,
          "with all of one's own datasets in it");
    Check(Has(Drawn(panel), cut), "and the screen says so");
    a.Search("theirs-5090");
    Check(Has(Drawn(panel), cut), "a search that finds nothing says so too");
    a.Search("");
    // The Data Input's list ends there too, and says it with the same words.
    gui::MLNode node = DataInputFor("many-249", "own-file");
    gui::DataInputDialog dialog(&node);
    gui::CloudLifetimeTestAccess input{dialog};
    input.List();
    Check(Until(panel, [&] { return input.Listed(); }), "the Data Input's list arrives");
    Check(input.Rows().size() == 5000 && std::count_if(input.Rows().begin(), input.Rows().end(), [](const auto& row) {
              return row.trust == "Self";
          }) == own, "a long list ends, with all of one's own datasets in it");
    Check(Has(input.View().datasets_hint, cut) && !Has(input.View().datasets_hint, "search"),
          "and the dialog says so: " + input.View().datasets_hint);
    PickFirst(panel, input);
    ShowTab(1);
    Check(!Has(Drawn(panel), "are listed here"), "it is about one's own list");
    ShowTab(0);
    gateway.service.With([&](auto& g) {
        g.datasets = all;
        g.datasets.resize(g.datasets.size() - 250);
    });
    a.RefreshMine();
    Settle(panel, "refresh");
}

void OtherAccount(Accounts& accounts, cloud_fixture::Server& gateway, gui::CloudBrowserPanel& panel) {
    Access a{panel};
    // A renewed token of the same account is used, and nothing is loaded again.
    const size_t rows = a.Mine().size();
    accounts.SignIn("ana");
    a.Update();
    Check(a.Mine().size() == rows && a.Idle(), "a renewed sign-in keeps the lists");
    a.Refresh();
    Settle(panel, "refresh");
    Same(gateway.service.LastToken(), "Bearer " + AuthClient::Instance().GetJwtToken(), "the renewed token is sent");

    // A Data Input's dialog that stays open over the change of account
    gui::MLNode node = DataInputFor("leaves", "f4");
    gui::DataInputDialog dialog(&node);
    gui::CloudLifetimeTestAccess input{dialog};
    const auto has = [&](const std::string& id) {
        return std::any_of(input.Rows().begin(), input.Rows().end(), [&](const auto& row) { return row.id == id; });
    };
    DrawDataInput(input);
    Check(Until(panel, [&] { return input.Listed(); }), "the Data Input's lists arrive");
    DrawDataInput(input);
    Check(has("valves") && !input.Chosen().empty() && input.View().can_apply, "the first account's own data is there");

    a.AskWho("valves");
    Settle(panel, "ask who can see it");
    a.Dialog().form.email = "somebody@example.com";
    gateway.service.Hold("ListDatasets");
    a.RefreshMine();
    Check(Until(panel, [&] { return gateway.service.Waiting(); }), "a listing is on its way");
    AuthClient::Instance().Logout();
    a.Update();
    Check(a.Mine().empty() && a.Public().empty() && a.Idle(), "signing out empties the lists at once");
    Check(!a.Open(Kind::Access) && a.Dialog().form.email.empty(), "and closes the dialog with what was typed");
    DrawDataInput(input);
    Check(input.Rows().empty() && input.Chosen().empty() && !input.CanApply(), "the Data Input forgets them too");
    Check(!input.WhyNot().empty(), "and the grey Apply says why");
    gateway.service.Release();
    std::this_thread::sleep_for(50ms);
    Settle(panel, "nothing");
    Check(a.Mine().empty(), "the answer on its way is dropped");
    const std::string text = Drawn(panel);
    Check(Has(text, "Sign in to see cloud datasets") && !Has(text, "factory-valves"), "signed out: no data");
    if (const auto client = cyxwiz::cloud::Client()) Check(!client->HasAuthToken(), "the shared connection forgets the token");

    accounts.SignIn("ben");
    Settle(panel, "the other account");
    Check(a.Find("pumps") && !a.Find("valves"), "only the other account's data");
    Check(a.Dialog().kind == Kind::None || a.Dialog().close, "no dialog of the last account");
    DrawDataInput(input);
    Check(Until(panel, [&] { return input.Listed(); }), "the Data Input asks again");
    Check(has("pumps") && !has("valves"), "and lists the other account's data only");
    AuthClient::Instance().Logout();
    a.Update();
}

void OlderServer(Accounts& accounts) {
    cloud_fixture::Server gateway;
    gateway.service.older = true;
    gui::CloudBrowserPanel panel;
    Access a{panel};
    a.Gateway(gateway.address);
    accounts.SignIn("ana");
    Settle(panel, "an older server's lists");
    Check(a.Mine().size() == 5 && a.Public().size() == 2, "the lists work");
    Same(a.Who("valves"), "Not known", "it does not say who can see it");
    // Nor whose it is: it calls everything "Self", also what another account shares.
    Check(view::MakeRow(*a.Find("valves"), 0).can_remove, "one's own can be deleted");
    Check(!view::MakeRow(*a.Find("pumps"), 0).can_remove, "another account's cannot");
    Same(view::MakeRow(*a.Find("pumps"), 0).trust.text, "Unknown source", "nor is it one's own upload");
    std::string text = Drawn(panel);
    Check(!Has(text, "used"), "it does not say how much is stored: " + text);
    a.AskWho("valves");
    Check(a.Dialog().kind == Kind::None && a.Bad(), "no empty dialog");
    Same(a.Notice(), "This CyxCloud server does not support this yet.", "one plain sentence");
    Check(Has(Drawn(panel), "This CyxCloud server does not support this yet."), "and it is on the screen");
    a.Report("bearing", "bearing-vibration");
    Settle(panel, "a report");
    Same(a.Notice(), "This CyxCloud server does not support this yet.", "a call it does not know");
    a.MakePrivate("words");
    Settle(panel, "an undo");
    Same(a.Notice(), "This CyxCloud server does not support this yet.", "a call it does not know");
    a.AskRemove("valves");
    Settle(panel, "ask to delete");
    Check(a.Open(Kind::Removal) && !Has(a.Dialog().removal.text, "erased"), "no promise to erase");
    a.Remove();
    Settle(panel, "delete");
    Same(a.Notice(), "factory-valves is deleted.", "after deleting");

    a.Details("leaves");
    Settle(panel, "details");
    for (const auto& fact : view::DetailFacts(a.Dialog().dataset, 0))
        if (fact.key == "Trust") Same(fact.value, "Self", "one's own in its details");
    a.Close();
    Closed(panel);
    // Its list comes in pages. The Data Input's own dataset past the first one, and another account's.
    gateway.service.With([](auto& g) { AddOwn(g, 220); });
    a.RefreshMine();
    Settle(panel, "a list of three pages");
    Check(a.Mine().size() == 4 + 220 && a.Find("own-219"), "every page is listed");
    for (const auto& [dataset, trust] : {std::pair{"own-219", "Self"}, std::pair{"bearing", "Unknown source"}}) {
        gui::MLNode node = DataInputFor(dataset, "own-file");
        gui::DataInputDialog dialog(&node);
        gui::CloudLifetimeTestAccess input{dialog};
        input.List();
        Check(Until(panel, [&] { return input.Listed(); }), "the Data Input's lists arrive");
        const auto& rows = input.Rows();
        Check(rows.size() == 4 + 220 + (dataset == std::string("bearing") ? 1u : 0u), "every page is in the Data Input");
        const auto row = std::find_if(rows.begin(), rows.end(), [&](const auto& r) { return r.id == dataset; });
        Check(row != rows.end(), std::string("the Data Input's dataset is listed: ") + dataset);
        Same(row->trust, trust, std::string("whose it is: ") + dataset);
    }
    gateway.service.With([](auto& g) { g.datasets.resize(g.datasets.size() - 220); });
    a.RefreshMine();
    Settle(panel, "refresh");
    // An account that has only what another one shares.
    gateway.service.With([](auto& g) { g.datasets[0].shares["dora"].set_share_id("share-dora"); });
    accounts.SignIn("dora");
    Settle(panel, "an account without data of its own");
    Check(a.Mine().size() == 1 && !a.Mine()[0].owned, "nothing in the list is its own");
    accounts.SignIn("ana");
    Settle(panel, "the first account again");

    // It stops answering: the rows stay, with a word about it.
    gateway.Stop();
    a.Refresh();
    Settle(panel, "a server that is gone");
    Check(a.Mine().size() == 4 && a.Bad() && Has(a.Notice(), "did not answer"), "the rows stay and it says why: " + a.Notice());
    AuthClient::Instance().Logout();
}

void ServerChangesAndCloses(Accounts& accounts) {
    auto first = std::make_unique<cloud_fixture::Server>();
    cloud_fixture::Server second;
    second.service.With([](auto& g) { g.datasets.resize(1); });
    auto panel = std::make_unique<gui::CloudBrowserPanel>();
    Access a{*panel};
    network::DataStreamClient* told = nullptr;
    int times = 0;
    panel->SetConnectedCallback([&](network::DataStreamClient* client) { told = client; ++times; });
    a.Gateway(first->address);
    accounts.SignIn("ana");
    Settle(*panel, "the first server");
    Check(times == 1 && told && cyxwiz::cloud::Client().get() == told, "the Engine gets the connection");
    // Preferences > Servers: the main window disconnects the client.
    a.Gateway(second.address);
    told->Disconnect();
    a.Update();
    Check(a.Mine().empty(), "nothing of the last server stays");
    Settle(*panel, "the second server");
    Check(a.Mine().size() == 1 && times == 2, "the new server's data");

    // Closing the Engine does not wait for a call.
    second.service.Hold("ListDatasets");
    a.RefreshMine();
    Check(Until(*panel, [&] { return second.service.Waiting(); }), "a listing is running");
    const auto start = std::chrono::steady_clock::now();
    panel.reset();
    Check(std::chrono::steady_clock::now() - start < 1s, "closing does not wait for the server");
    Check(!cyxwiz::cloud::Client(), "the connection is no longer offered");
    while (second.service.cancelled == 0 && std::chrono::steady_clock::now() - start < 5s) std::this_thread::sleep_for(1ms);
    Check(second.service.cancelled == 1, "closing ends the call, so the Engine does not wait for it either");
    second.service.Release();
    std::this_thread::sleep_for(50ms);
    cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();  // reaches no closed panel
    AuthClient::Instance().Logout();
}

// The Engine's own order: the window prepares, the background work stops
// (that waits for running tasks), and only then the panels go. What only asks
// ends at once.
void ClosingEndsQuestions(Accounts& accounts) {
    cloud_fixture::Server gateway;
    auto panel = std::make_unique<gui::CloudBrowserPanel>();
    Access a{*panel};
    a.Gateway(gateway.address);
    accounts.SignIn("ana");
    Settle(*panel, "the lists");
    gateway.service.Hold("ListDatasets");
    gateway.service.Hold("ListPublicDatasets");
    a.Refresh();
    Check(Until(*panel, [&] { return gateway.service.Waiting() == 2; }), "both lists are on their way");
    const auto start = std::chrono::steady_clock::now();
    a.EndReads();
    const auto tasks = cyxwiz::AsyncTaskManager::Instance().Shutdown(5s);
    Check(tasks.drained && std::chrono::steady_clock::now() - start < 1s, "closing the Engine waits for neither");
}

// What was asked for just before is still done, with all its steps.
void ClosingFinishesChanges(Accounts& accounts) {
    struct Change {
        const char* what;
        const char* held;  // the call that is on its way when the Engine closes; none: the account's lookup
        std::function<void(Access&)> ask;
        std::function<bool(cloud_fixture::Gateway&)> done;
    };
    const auto only_me = [](Access& a) {
        a.Dialog().form.who = view::Who::OnlyMe;
        a.Save();
    };
    const auto nobody = [](auto& g) { return g.datasets[0].shares.empty(); };
    const Change changes[] = {
        {"Make private again", "SetDatasetVisibility", [](Access& a) { a.MakePrivate("fresh"); },
         [](auto& g) { return !g.datasets[1].is_public; }},
        {"Delete", "DeleteDataset", [](Access& a) { a.Dialog().dataset = *a.Find("fresh"); a.Remove(); },
         [](auto& g) { return g.datasets.size() == 1; }},
        {"Stop sharing", "RemoveDatasetShare", [](Access& a) { a.Stop(0); },
         [](auto& g) { return g.datasets[0].shares.size() == 2; }},
        {"Only me, removing the first of three", "RemoveDatasetShare", only_me, nobody},
        {"Only me, before the first", "ListDatasetShares", only_me, nobody},
        {"Share", "ShareDataset",
         [](Access& a) {
             a.Dialog().form.email = "ben@example.com";
             a.Save();
         },
         [](auto& g) { return g.datasets[0].shares.count("ben") == 1; }},
        {"Share, while the account is looked up", "",
         [](Access& a) {
             a.Dialog().form.email = "slow@example.com";
             a.Save();
         },
         [](auto& g) { return g.datasets[0].shares.count("slow") == 1; }},
        {"Make public", "SetDatasetVisibility",
         [](Access& a) {
             a.Dialog().form = {view::Who::Everyone, "", true, true, "Readings from a valve.", "MIT", true};
             a.Save();
         },
         [](auto& g) { return g.datasets[0].is_public; }},
        {"Report", "ReportDataset", [](Access& a) { a.Report("fresh", "fresh"); },
         [](auto& g) { return g.reports.size() == 1; }},
    };
    accounts.SignIn("ana");
    for (const Change& change : changes) {
        accounts.asked_slow = false;
        accounts.answer_slow = false;
        cloud_fixture::Server gateway;
        gateway.service.With([](auto& g) {
            g.datasets.resize(2);
            for (const char* person : {"cara", "dora", "eve"})
                g.datasets[0].shares[person].set_share_id(std::string("share-") + person);
            g.datasets[1].id = g.datasets[1].name = "fresh";
            g.datasets[1].is_public = true;
            g.datasets[1].undo_until = std::time(nullptr) + 3600;
        });
        auto panel = std::make_unique<gui::CloudBrowserPanel>();
        Access a{*panel};
        a.Gateway(gateway.address);
        Settle(*panel, "the lists");
        a.AskWho("valves");
        Settle(*panel, "ask who can see it");
        gateway.service.Hold(change.held);
        change.ask(a);
        Check(Until(*panel, [&] { return gateway.service.Waiting() || accounts.asked_slow; }),
              std::string("on its way: ") + change.what);
        a.EndReads();
        std::thread server([&] {
            std::this_thread::sleep_for(100ms);
            gateway.service.Release();
            accounts.answer_slow = true;
        });
        const auto tasks = cyxwiz::AsyncTaskManager::Instance().Shutdown(5s);
        server.join();
        Check(tasks.drained && gateway.service.cancelled == 0, std::string("it is waited for: ") + change.what);
        Check(gateway.service.With(change.done), std::string("it is done: ") + change.what);
    }

    // Servers that do not answer hold the Engine for no longer than that: the
    // time is for everything that is on its way together.
    accounts.asked_slow = false;
    accounts.answer_slow = false;
    cloud_fixture::Server gateway;
    auto panel = std::make_unique<gui::CloudBrowserPanel>();
    Access a{*panel};
    a.Gateway(gateway.address);
    Settle(*panel, "the lists");
    for (const char* call : {"DeleteDataset", "SetDatasetVisibility", "ReportDataset"}) gateway.service.Hold(call);
    a.Dialog().dataset = *a.Find("notes");
    a.Remove();
    a.MakePrivate("words");
    a.Report("bearing", "bearing-vibration");
    a.AskWho("valves");
    Check(Until(*panel, [&] { return a.Open(Kind::Access); }), "ask who can see it");
    a.Dialog().form.who = view::Who::OnePerson;
    a.Dialog().form.email = "slow@example.com";
    a.Save();
    Check(Until(*panel, [&] { return gateway.service.Waiting() == 3 && accounts.asked_slow; }), "four changes are on their way");
    const auto start = std::chrono::steady_clock::now();
    a.EndReads();
    const auto tasks = cyxwiz::AsyncTaskManager::Instance().Shutdown(1s);
    panel.reset();
    const auto took = std::chrono::steady_clock::now() - start;
    Check(!tasks.drained && tasks.unfinished_tasks.size() == 4, "none of them was given up early");
    Check(took >= 1s && took < 2s, "one second for the four of them");
    while (gateway.service.cancelled < 3 && std::chrono::steady_clock::now() - start < 5s) std::this_thread::sleep_for(1ms);
    Check(gateway.service.cancelled == 3, "and the calls go with the panel");
    accounts.answer_slow = true;
    std::this_thread::sleep_for(200ms);  // the lookup nobody waits for ends
    Check(gateway.service.With([](auto& g) { return g.datasets[0].shares.empty(); }), "and nothing is shared after that");
}

}  // namespace

int main() {
    Check(cyxwiz::user_folders_detail::TestRootOverride().has_value(), "isolated user folders required");
    StartDrawing();
    DatasetManager();
    ImGui::DestroyContext();
    StartDrawing();
    ImNodes::CreateContext();
    {
        Accounts accounts;
        {
            cloud_fixture::Server gateway;
            gui::CloudBrowserPanel panel;
            Access{panel}.Gateway(gateway.address);
            SignInFirst(accounts, gateway, panel);
            PublicList(panel);
            PublicSearch(gateway, panel);
            TextOfOthers(gateway, panel);
            Publishing(gateway, panel);
            Sharing(accounts, gateway, panel);
            BrokenCall(gateway, panel);
            ChangedElsewhere(gateway, panel);
            LateAnswers(gateway, panel);
            UseAndDetails(gateway, panel);
            ApplyInDataInput(gateway, panel);
            Reporting(gateway, panel);
            Removing(gateway, panel);
            ListsChangeUnderADialog(gateway, panel);
            ManyDatasets(gateway, panel);
            OtherAccount(accounts, gateway, panel);
        }
        OlderServer(accounts);
        ServerChangesAndCloses(accounts);
        ClosingEndsQuestions(accounts);
        ClosingFinishesChanges(accounts);
    }
    ImNodes::DestroyContext();
    ImGui::DestroyContext();
    std::cout << "cloud browser: all checks passed" << std::endl;
    std::_Exit(0);  // like the Engine: a worker that was given up may still be ending
}
