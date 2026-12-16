#include "installer_catalog_arguments.h"

#include <utility>

namespace cyxwiz::core {

namespace {
InstallerCatalog g_engine_catalog;
}  // namespace

InstallerCatalog ReadInstallerCatalog(const std::vector<std::string>& args, const std::filesystem::path& launch_dir,
                                      std::vector<bool>& consumed, std::string& problem) {
    InstallerCatalog catalog;
    consumed.assign(args.size(), false);
    problem.clear();
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--offline") {
            catalog.offline = true;
            consumed[i] = true;
        } else if (args[i] == "--metadata-root") {
            consumed[i] = true;
            if (i + 1 >= args.size() || args[i + 1].empty()) {
                problem = "--metadata-root needs a folder; the Installer keeps its own catalog";
                continue;
            }
            consumed[++i] = true;
            std::filesystem::path root(args[i]);
            if (root.is_relative()) root = launch_dir / root;
            root = root.lexically_normal();
            // No trailing separator: a folder passed on as "D:\a folder\" would
            // read back with its closing quote escaped
            if (!root.has_filename() && root.has_relative_path()) root = root.parent_path();
            catalog.metadata_root = root;
        }
    }
    if (catalog.offline && catalog.metadata_root.empty()) {
        catalog.offline = false;
        if (problem.empty()) problem = "--offline needs --metadata-root <folder>; the Installer keeps its own catalog";
    }
    return catalog;
}

std::vector<std::string> WithInstallerCatalog(std::vector<std::string> arguments, const InstallerCatalog& catalog) {
    if (catalog.metadata_root.empty()) return arguments;
    arguments.push_back("--metadata-root");
    arguments.push_back(catalog.metadata_root.string());
    if (catalog.offline) arguments.push_back("--offline");
    return arguments;
}

void SetEngineInstallerCatalog(InstallerCatalog catalog) { g_engine_catalog = std::move(catalog); }

const InstallerCatalog& EngineInstallerCatalog() { return g_engine_catalog; }

}  // namespace cyxwiz::core
