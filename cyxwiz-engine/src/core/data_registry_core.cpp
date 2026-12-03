#include "data_registry.h"
#include "annotation_manager.h"
#include "../preprocessing/preprocessing_config.h"

#include <spdlog/spdlog.h>

namespace cyxwiz {

DataRegistry& DataRegistry::Instance() {
    static DataRegistry instance;
    return instance;
}

std::string DataRegistry::GenerateUniqueName(const std::string& base_name) {
    std::string name = base_name;
    if (name.empty()) {
        name = "dataset";
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (datasets_.find(name) == datasets_.end()) {
        return name;
    }

    int suffix = 1;
    while (datasets_.find(name + "_" + std::to_string(suffix)) != datasets_.end()) {
        suffix++;
    }
    return name + "_" + std::to_string(suffix);
}

void DataRegistry::ForgetTabularSourcePathUnlocked(const std::string& name) {
    auto it = tabular_source_paths_by_name_.find(name);
    if (it == tabular_source_paths_by_name_.end()) return;
    InvalidateTabularPublicationUnlocked(name);
    auto reverse = tabular_dataset_by_source_path_.find(it->second);
    if (reverse != tabular_dataset_by_source_path_.end() && reverse->second == name) {
        tabular_dataset_by_source_path_.erase(reverse);
    }
    tabular_source_paths_by_name_.erase(it);
}

// Here with the other lookups (not with the loaders): training's dispatch asks
// it to name an older registered dataset it refuses, and links only the core.
bool DataRegistry::HasDataset(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return datasets_.find(name) != datasets_.end();
}

bool DataRegistry::IsSparseFeatureDataset(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sparse_feature_datasets_.find(name) !=
        sparse_feature_datasets_.end();
}

void DataRegistry::UnloadAll() {
    std::lock_guard<std::mutex> lock(mutex_);

    std::vector<std::string> names;
    names.reserve(datasets_.size());
    for (const auto& [name, _] : datasets_) {
        names.push_back(name);
    }

    tabular_publication_tokens_.clear();
    datasets_.clear();

    for (const auto& name : names) {
        if (on_unloaded_) {
            on_unloaded_(name);
        }
    }

    spdlog::info("Unloaded all datasets");
}

} // namespace cyxwiz
