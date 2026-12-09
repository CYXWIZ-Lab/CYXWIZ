// The add-on catalog the Engine was started with goes to the CyxWiz
// Installer its add-on buttons open (core/installer_catalog_arguments): read
// from the Engine's command line (a relative folder from the launch folder,
// the arguments taken so they are not opened as a project), and appended to
// the Installer's arguments; a normal Engine passes nothing.

#include "../src/core/installer_catalog_arguments.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    if (!ok) ++failures;
}

using cyxwiz::core::InstallerCatalog;
namespace fs = std::filesystem;

std::vector<std::string> Base() { return {"--runtime-root", "R", "--select", "pack"}; }

}  // namespace

int main() {
    const fs::path launch = fs::path("D:/work");
    std::vector<bool> consumed;
    std::string problem;

    // A normal Engine: nothing read, nothing passed
    const std::vector<std::string> plain = {"engine", "D:/projects/demo"};
    const InstallerCatalog none = cyxwiz::core::ReadInstallerCatalog(plain, launch, consumed, problem);
    Check(none.metadata_root.empty() && !none.offline && problem.empty(), "a normal Engine has no catalog");
    Check(consumed == std::vector<bool>{false, false}, "and takes no argument");
    Check(cyxwiz::core::WithInstallerCatalog(Base(), none) == Base(), "the Installer gets its arguments unchanged");

    // A test catalog, offline, with a project after it
    const std::vector<std::string> test = {"engine", "--metadata-root", "catalog/runtime", "--offline", "D:/projects/demo"};
    const InstallerCatalog offline = cyxwiz::core::ReadInstallerCatalog(test, launch, consumed, problem);
    Check(offline.metadata_root == (launch / "catalog/runtime").lexically_normal() && offline.offline && problem.empty(),
          "a relative --metadata-root is taken from the launch folder, with --offline");
    Check(consumed == std::vector<bool>{false, true, true, true, false}, "both flags and the folder are taken, the project is not");
    const auto args = cyxwiz::core::WithInstallerCatalog(Base(), offline);
    const std::vector<std::string> expected = {"--runtime-root", "R", "--select", "pack", "--metadata-root",
                                               (launch / "catalog/runtime").lexically_normal().string(), "--offline"};
    Check(args == expected, "the Installer gets --metadata-root <folder> --offline after its own arguments");

    // An absolute folder, online
    const fs::path elsewhere = (fs::current_path() / "catalog").lexically_normal();  // absolute on every system
    const std::vector<std::string> absolute = {"engine", "--metadata-root", elsewhere.string()};
    const InstallerCatalog online = cyxwiz::core::ReadInstallerCatalog(absolute, launch, consumed, problem);
    Check(online.metadata_root == elsewhere && !online.offline,
          "an absolute folder stays as it is");
    // A folder given with a trailing separator (and a space) is passed without it
    const fs::path trailing = fs::current_path() / "test catalog" / "";
    const std::vector<std::string> with_separator = {"engine", "--metadata-root", trailing.string()};
    const InstallerCatalog stripped = cyxwiz::core::ReadInstallerCatalog(with_separator, launch, consumed, problem);
    Check(stripped.metadata_root == (fs::current_path() / "test catalog").lexically_normal() &&
              stripped.metadata_root.has_filename(),
          "a trailing separator is dropped: " + stripped.metadata_root.string());
    const auto online_args = cyxwiz::core::WithInstallerCatalog(Base(), online);
    Check(online_args.size() == 6 && online_args[4] == "--metadata-root", "without --offline only the folder is passed");

    // What the Installer would refuse is not passed on
    const std::vector<std::string> alone = {"engine", "--offline"};
    const InstallerCatalog lonely = cyxwiz::core::ReadInstallerCatalog(alone, launch, consumed, problem);
    Check(!lonely.offline && lonely.metadata_root.empty() && problem.find("--offline needs --metadata-root") == 0,
          "--offline without a metadata root is dropped, with the reason: " + problem);
    Check(consumed == std::vector<bool>{false, true}, "and still taken");
    Check(cyxwiz::core::WithInstallerCatalog(Base(), lonely) == Base(), "the Installer gets nothing extra");
    const std::vector<std::string> missing = {"engine", "--metadata-root"};
    const InstallerCatalog no_folder = cyxwiz::core::ReadInstallerCatalog(missing, launch, consumed, problem);
    Check(no_folder.metadata_root.empty() && problem.find("--metadata-root needs a folder") == 0,
          "--metadata-root without a folder is dropped, with the reason: " + problem);

    // The process-wide value the buttons read
    Check(cyxwiz::core::EngineInstallerCatalog().metadata_root.empty(), "before start the Engine has no catalog");
    cyxwiz::core::SetEngineInstallerCatalog(offline);
    Check(cyxwiz::core::EngineInstallerCatalog().metadata_root == offline.metadata_root &&
              cyxwiz::core::EngineInstallerCatalog().offline,
          "the catalog set at start is the one the buttons read");

    if (failures == 0) std::printf("test_installer_catalog_arguments: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
