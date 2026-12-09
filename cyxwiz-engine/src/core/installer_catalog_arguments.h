#pragma once

// The add-on catalog the Engine was started with, passed on to the CyxWiz
// Installer its add-on buttons open (Preferences > Installed packs, the
// Plugin Manager's Repair). An Engine started with a test or local catalog
// (--metadata-root <folder>, and --offline for packages from that folder
// only) gives the Installer the same; a normal Engine passes nothing, and the
// Installer uses its own catalog. GUI-free.

#include <filesystem>
#include <string>
#include <vector>

namespace cyxwiz::core {

struct InstallerCatalog {
    std::filesystem::path metadata_root;  // absolute; empty: the Installer's own catalog
    bool offline = false;                 // passed only with a metadata root (the Installer needs one)
};

// Reads --metadata-root <folder> and --offline from the Engine's arguments
// (args[0] is the program). A relative folder is taken from launch_dir, the
// folder the Engine was started in. consumed[i] is set for each argument they
// take, so it is not read as a project or a file to open. problem says what
// was ignored (a --metadata-root without a folder, --offline without a
// metadata root); empty when nothing was.
InstallerCatalog ReadInstallerCatalog(const std::vector<std::string>& args, const std::filesystem::path& launch_dir,
                                      std::vector<bool>& consumed, std::string& problem);

// The Installer's arguments with the catalog's appended.
std::vector<std::string> WithInstallerCatalog(std::vector<std::string> arguments, const InstallerCatalog& catalog);

// The catalog this Engine was started with (set once at start).
void SetEngineInstallerCatalog(InstallerCatalog catalog);
const InstallerCatalog& EngineInstallerCatalog();

}  // namespace cyxwiz::core
