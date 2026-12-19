// The programs plugins bring (plugin.json "programs"): what may be listed,
// who may start one, what a program gets, and what ends with whom. The child
// is plugin_program_child, copied into made-up plugin folders.

#include "../src/core/user_folders.h"
#include "../src/plugin/plugin_programs.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>

namespace fs = std::filesystem;
using namespace cyxwiz::plugin;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

template <typename Done>
bool Eventually(Done done) {
    for (int i = 0; i < 2000; ++i) {
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return done();
}

std::string FileText(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// {"windows": path, "linux": path, "macos": path}
std::string Entry(const std::string& path) {
    return R"({"windows": ")" + path + R"(", "linux": ")" + path + R"(", "macos": ")" + path + R"("})";
}

std::string Program(const std::string& id, const std::string& entry, const std::string& more = {}) {
    return R"({"id": ")" + id + R"(", "name": "Name of )" + id + R"(", "entry": )" + entry + more + "}";
}

fs::path Plugin(const fs::path& root, const std::string& folder, const std::string& programs) {
    const fs::path dir = root / folder;
    fs::create_directories(dir);
    std::ofstream(dir / "plugin.json") << R"({"id": "x")" << (programs.empty() ? "" : R"(, "programs": )") << programs
                                       << "}";
    return dir;
}

void TestDeclarations(const fs::path& root) {
    std::vector<PluginProgram> programs;
    std::string error;
    Check(ReadPluginPrograms(Plugin(root, "none", ""), programs, error) && programs.empty(), "no programs is fine");

    const std::string good = "[" + Program("a.b-1", Entry("programs/a.b-1/bin/run.exe"),
                                           R"(, "stays_open": true, "used_by": ["org.other"])") +
                             "]";
    Check(ReadPluginPrograms(Plugin(root, "good", good), programs, error) && programs.size() == 1 &&
              programs[0].name == "Name of a.b-1" && programs[0].entry == "programs/a.b-1/bin/run.exe" &&
              programs[0].stays_open && programs[0].used_by == std::vector<std::string>{"org.other"},
          "a full declaration is read: " + error);

    const std::string elsewhere = "[" + Program("p", R"({"some-other-system": "programs/p/p"})") + "]";
    Check(ReadPluginPrograms(Plugin(root, "elsewhere", elsewhere), programs, error) && programs.size() == 1 &&
              programs[0].entry.empty(),
          "a program for another system is listed without an entry: " + error);

    const struct {
        const char* what;
        std::string programs;
    } wrong[] = {
        {"not a list", R"({"id": "p"})"},
        {"no id", R"([{"name": "n", "entry": {}}])"},
        {"an id with a slash", "[" + Program("a/b", Entry("programs/a/b/x")) + "]"},
        {"the id ..", "[" + Program("..", Entry("programs/../x")) + "]"},
        {"an id that ends with a dot", "[" + Program("a.", Entry("programs/a./x")) + "]"},
        {"an id twice", "[" + Program("p", Entry("programs/p/x")) + "," + Program("p", Entry("programs/p/y")) + "]"},
        {"no name", R"([{"id": "p", "name": "", "entry": {"windows": "programs/p/x"}}])"},
        {"no entry", R"([{"id": "p", "name": "n"}])"},
        {"an entry outside its folder", "[" + Program("p", Entry("bin/x")) + "]"},
        {"an entry that climbs out", "[" + Program("p", Entry("programs/p/../../x")) + "]"},
        {"a full path", "[" + Program("p", Entry("C:/Windows/notepad.exe")) + "]"},
        {"a backslash", "[" + Program("p", Entry(R"(programs/p/..\\..\\x)")) + "]"},
        {"a batch file", "[" + Program("p", Entry("programs/p/run.BAT")) + "]"},
        {"another batch file", "[" + Program("p", Entry("programs/p/run.cmd")) + "]"},
        {"a name that ends with a space", "[" + Program("p", Entry("programs/p/run.cmd ")) + "]"},
        {"a name that ends with a dot", "[" + Program("p", Entry("programs/p/run.")) + "]"},
        {"an entry that is a text", "[" + Program("p", R"("programs/p/x")") + "]"},
        {"an entry for no system", "[" + Program("p", "{}") + "]"},
        {"a folder", "[" + Program("p", Entry("programs/p/x/")) + "]"},
        {"stays_open as text", "[" + Program("p", Entry("programs/p/x"), R"(, "stays_open": "yes")") + "]"},
    };
    for (const auto& c : wrong) {
        error.clear();
        Check(!ReadPluginPrograms(Plugin(root, "wrong", c.programs), programs, error) && !error.empty(),
              std::string("refused: ") + c.what);
    }
}

void TestRuns(const fs::path& root, const fs::path& child) {
    const std::string owner = "org.owner", user = "org.user", stranger = "org.stranger";
    const auto entry = [&](const std::string& id) { return Entry("programs/" + id + "/" + child.filename().string()); };
    const fs::path dir = Plugin(root, "owner",
                                "[" + Program("helper", entry("helper"), R"(, "used_by": ["org.user"])") + "," +
                                    Program("app", entry("app"), R"(, "stays_open": true, "used_by": ["org.user"])") +
                                    "," + Program("own", entry("own")) + "," + Program("gone", entry("gone")) + "]");
    for (const char* id : {"helper", "app", "own"}) {
        fs::create_directories(dir / "programs" / id);
        fs::copy_file(child, dir / "programs" / id / child.filename(), fs::copy_options::overwrite_existing);
    }
    std::vector<PluginProgram> declared;
    std::string error;
    Check(ReadPluginPrograms(dir, declared, error), "the owner's programs are read: " + error);

    auto& programs = PluginPrograms::Instance();
    const auto state = [&](const std::string& caller, const std::string& program) {
        return programs.Status(caller, program).state;
    };
    Check(state(user, "org.owner/helper") == PluginProgramState::NotAvailable &&
              !programs.Status(user, "org.owner/helper").message.empty(),
          "a program of a plugin that is not there is not available, and says so");
    programs.Register(owner, dir, declared);
    const auto offered = programs.OfferedTo(user);
    Check(offered.size() == 2 && offered[0].id == "helper" && offered[1].id == "app" &&
              programs.OfferedTo(owner).empty() && programs.OfferedTo(stranger).empty(),
          "a plugin is offered the programs that name it");
    Check(state(owner, "helper") == PluginProgramState::Stopped, "a plugin sees its own program");
    Check(state(owner, "org.owner/helper") == PluginProgramState::Stopped, "also by its full name");
    Check(state(user, "org.owner/helper") == PluginProgramState::Stopped, "a plugin it names sees it too");
    Check(state(stranger, "org.owner/helper") == PluginProgramState::NotAvailable, "another plugin does not");
    Check(state(user, "org.owner/own") == PluginProgramState::NotAvailable, "nor one that lists nobody");
    Check(state(user, "helper") == PluginProgramState::NotAvailable, "a short name is the caller's own");

    const auto start = [&](const std::string& caller, const std::string& program, std::vector<std::string> arguments,
                           std::vector<std::pair<std::string, std::string>> environment = {}) {
        error.clear();
        return programs.Start(caller, {program, std::move(arguments), std::move(environment)}, error);
    };
    Check(!start(stranger, "org.owner/helper", {}) && !error.empty(), "a stranger cannot start it");
    Check(!start(owner, "gone", {}) && error.find("missing") != std::string::npos, "a missing file says so: " + error);
    Check(!start(owner, "own", {std::string("a\0b", 3)}), "an argument with a zero character is refused");
    Check(!start(owner, "own", {}, {{"A=B", "c"}}) && !start(owner, "own", {}, {{"", "c"}}),
          "a wrong environment name is refused");

    // A link in place of the file, or of its folder, leads nowhere (making one can need a right we lack).
    std::error_code no_link;
    fs::create_directories(dir / "programs" / "gone");
    fs::create_symlink(child, dir / "programs" / "gone" / child.filename(), no_link);
    if (!no_link)
        Check(!start(owner, "gone", {}) && error.find("link") != std::string::npos, "a link is refused: " + error);

    // What it gets, and where it runs.
    Check(start(owner, "own", {"report", "two words"}, {{"CYXWIZ_TEST_PROGRAM", "secret"}}), "it starts: " + error);
    Check(Eventually([&] { return state(owner, "own") == PluginProgramState::Ended; }), "it ends by itself");
    Check(programs.Status(owner, "own").exit_code == 5, "its exit code comes back");
    const fs::path data = programs.DataDir(owner, "own");
    const std::string log = FileText(data / "output.log");
    Check(log.find("two words") != std::string::npos && log.find("secret") != std::string::npos,
          "its output is in its data folder: " + log);
    Check(fs::exists(data / "written_here.txt"), "its working folder is its data folder");
    size_t files = 0;
    for (const auto& item : fs::directory_iterator(programs.ProgramDir(owner, "own"))) files += item.exists();
    Check(files == 1, "nothing was written beside the program");
    Check(programs.DataDir(stranger, "org.owner/own").empty(), "a stranger gets no folder");

    // One copy, stopping, and starting again.
    Check(start(user, "org.owner/helper", {"wait"}), "a named plugin starts it: " + error);
    Check(state(owner, "helper") == PluginProgramState::Running, "both see the same run");
    Check(!start(owner, "helper", {"wait"}) && error.find("already running") != std::string::npos,
          "one copy at a time: " + error);
    programs.Stop(user, "org.owner/helper");
    Check(state(user, "org.owner/helper") == PluginProgramState::Ended, "Stop ends a helper at once");
    Check(programs.Status(user, "org.owner/helper").exit_code == -1, "and it says that it did not end by itself");
    Check(start(user, "org.owner/helper", {"wait"}), "it can start again: " + error);

    // The starter stops: its helper ends, its application stays and is found again.
    Check(start(user, "org.owner/app", {"wait"}), "the application starts: " + error);
    programs.RemoveByPlugin(user);
    Check(state(owner, "helper") == PluginProgramState::Stopped, "a helper ends with the plugin that started it");
#ifdef _WIN32
    // Windows keeps the file of a running program.
    const fs::path helper = dir / "programs" / "helper" / child.filename();
    std::error_code gone;
    Check(fs::remove(helper, gone), "its process is gone: " + gone.message());
    fs::copy_file(child, helper);
#endif
    Check(state(owner, "app") == PluginProgramState::Running, "an application does not");
    programs.RemoveByPlugin(owner);
    Check(state(owner, "app") == PluginProgramState::NotAvailable, "a stopped plugin offers nothing");
    programs.Register(owner, dir, declared);
    Check(state(owner, "app") == PluginProgramState::Running, "started again, it finds its application running");
    // Let the application end by itself.
    std::ofstream(programs.DataDir(owner, "app") / "go") << "go";
    Check(Eventually([&] { return state(owner, "app") == PluginProgramState::Ended; }), "the application ends");

    // The owner stops: a helper another plugin started ends too.
    Check(start(user, "org.owner/helper", {"wait"}), "the helper starts once more: " + error);
    programs.RemoveByPlugin(owner);
    programs.Register(owner, dir, declared);
    Check(state(user, "org.owner/helper") == PluginProgramState::Stopped, "a helper ends with the plugin that has it");
    programs.RemoveByPlugin(owner);
}

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_plugin_programs_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    {
        const cyxwiz::ScopedUserFoldersOverrideForTesting profile(root / "profile");
        TestDeclarations(root);
        TestRuns(root, fs::path(PROGRAM_CHILD));
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    if (failures) return 1;
    std::cout << "plugin programs: declarations, who may start one, folders, one copy, what ends with whom. OK\n";
    return 0;
}
