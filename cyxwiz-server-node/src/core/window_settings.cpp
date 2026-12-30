#include "core/window_settings.h"

#include "node_data_dir.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <string>

namespace cyxwiz::servernode::core {

namespace fs = std::filesystem;

fs::path WindowSettingsFile() {
    const auto folder = NodeUserDir();
    return folder.empty() ? folder : folder / "window.json";
}

WindowSettings ReadWindowSettings(const fs::path& file) {
    WindowSettings settings;
    std::ifstream in(file);
    // What is no object has nothing to find: the settings stay as they are
    const auto saved = nlohmann::json::parse(in, nullptr, false);
    if (const auto look = saved.find("appearance"); look != saved.end()) settings.light = *look == "light";
    if (const auto knows = saved.find("knows_node_goes_on"); knows != saved.end()) settings.knows_node_goes_on = *knows == true;
    return settings;
}

bool WriteWindowSettings(const fs::path& file, const WindowSettings& settings) {
    if (file.empty()) return false;
    std::error_code ec;
    fs::create_directories(file.parent_path(), ec);
    std::ofstream out(file, std::ios::trunc);
    out << nlohmann::ordered_json{{"appearance", settings.light ? "light" : "dark"},
                                  {"knows_node_goes_on", settings.knows_node_goes_on}}
               .dump(2)
        << "\n";
    return static_cast<bool>(out.flush());
}

}  // namespace cyxwiz::servernode::core
