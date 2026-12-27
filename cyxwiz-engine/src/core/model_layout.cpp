#include "model_layout.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <system_error>

namespace cyxwiz::model_layout {

// resources/model_layouts/*.json, written into the build by cmake/CyxWizTrainingCore.cmake
struct Shipped {
    const char* file;
    const char* json;
};
extern const Shipped kShipped[];
extern const size_t kShippedCount;

namespace {

using Json = nlohmann::json;

void KnownKeys(const Json& object, const std::string& place, std::initializer_list<std::string_view> keys) {
    if (!object.is_object()) throw std::invalid_argument(place + " is not an object");
    for (const auto& [key, value] : object.items())
        if (std::find(keys.begin(), keys.end(), key) == keys.end())
            throw std::invalid_argument(place + " has an unknown setting \"" + key + "\"");
}

std::string Text(const Json& object, const char* key, const std::string& place) {
    const auto found = object.find(key);
    if (found == object.end() || !found->is_string() || found->get_ref<const std::string&>().empty())
        throw std::invalid_argument(place + " has no \"" + key + "\"");
    return found->get<std::string>();
}

Entry ReadEntry(const Json& value, const std::string& place) {
    Entry entry;
    if (value.is_string() && !value.get_ref<const std::string&>().empty()) {
        entry.name = value.get<std::string>();
        return entry;
    }
    KnownKeys(value, place, {"entry", "part", "of", "transpose"});
    entry.name = Text(value, "entry", place);
    const auto count = [&](const char* key, size_t otherwise) {
        const auto found = value.find(key);
        if (found == value.end()) return otherwise;
        if (!found->is_number_unsigned()) throw std::invalid_argument(place + ": \"" + key + "\" is not a whole number");
        return found->get<size_t>();
    };
    entry.part = count("part", 0);
    entry.parts = count("of", 1);
    if (value.contains("part") != value.contains("of") || entry.part >= entry.parts)
        throw std::invalid_argument(place + ": \"part\" needs an \"of\" above it");
    if (const auto found = value.find("transpose"); found != value.end()) {
        if (!found->is_boolean()) throw std::invalid_argument(place + ": \"transpose\" is not true or false");
        entry.transpose = found->get<bool>();
    }
    return entry;
}

struct Layouts {
    std::mutex mutex;
    std::shared_ptr<const std::vector<Layout>> all;
};

Layouts& Current() {
    static Layouts layouts;
    return layouts;
}

void AddShipped(std::vector<Layout>& layouts) {
    const size_t own = layouts.size();
    for (size_t i = 0; i < kShippedCount; ++i) {
        Layout layout;
        std::string error;
        if (!Read(kShipped[i].json, layout, error)) {
            spdlog::error("Model layout {}: {}", kShipped[i].file, error);
            continue;
        }
        const auto end = layouts.begin() + static_cast<std::ptrdiff_t>(own);
        if (std::any_of(layouts.begin(), end, [&](const Layout& mine) { return mine.name == layout.name; })) continue;
        layout.source = "built in";
        layouts.push_back(std::move(layout));
    }
}

}  // namespace

bool Read(std::string_view json, Layout& layout, std::string& error) {
    try {
        const Json file = Json::parse(json);
        KnownKeys(file, "the layout", {"format", "name", "weights"});
        if (const std::string format = Text(file, "format", "the layout"); format != "cyxwiz-model-layout-v1")
            throw std::invalid_argument("the format \"" + format + "\"; this version reads cyxwiz-model-layout-v1");
        Layout read;
        read.name = Text(file, "name", "the layout");
        const auto weights = file.find("weights");
        if (weights == file.end() || !weights->is_object() || weights->empty())
            throw std::invalid_argument("the layout has no \"weights\"");
        for (const auto& [parameter, value] : weights->items())
            read.weights.emplace(parameter, ReadEntry(value, "weights \"" + parameter + "\""));
        layout = std::move(read);
        return true;
    } catch (const std::exception& reason) {
        error = reason.what();
        return false;
    }
}

std::shared_ptr<const std::vector<Layout>> All() {
    auto& current = Current();
    const std::lock_guard lock(current.mutex);
    if (!current.all) {
        std::vector<Layout> layouts;
        AddShipped(layouts);
        current.all = std::make_shared<const std::vector<Layout>>(std::move(layouts));
    }
    return current.all;
}

void SetUserFolder(const std::filesystem::path& folder, std::vector<std::string>* problems) {
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec))
        if (it->path().extension() == ".json") files.push_back(it->path());
    std::sort(files.begin(), files.end());

    std::vector<Layout> layouts;
    for (const auto& path : files) {
        const auto utf8 = path.filename().u8string();
        const std::string name(utf8.begin(), utf8.end());
        std::ifstream file(path, std::ios::binary);
        const std::string text{std::istreambuf_iterator<char>(file), {}};
        Layout layout;
        std::string error;
        if (!Read(text, layout, error)) {
            spdlog::warn("Model layout {} is left out: {}", name, error);
            if (problems) problems->push_back(name + ": " + error);
            continue;
        }
        layout.source = name;
        layouts.push_back(std::move(layout));
    }
    AddShipped(layouts);
    auto& current = Current();
    const std::lock_guard lock(current.mutex);
    current.all = std::make_shared<const std::vector<Layout>>(std::move(layouts));
}

}  // namespace cyxwiz::model_layout
