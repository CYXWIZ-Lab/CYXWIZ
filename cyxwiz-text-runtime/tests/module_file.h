#pragma once

// A module file, loaded by its name as a program does, and its functions.

#include "cyxwiz_text_runtime.h"

#include <cstdint>
#include <memory>
#include <string>

struct ModuleFile {
    ~ModuleFile();

    // From the folder of this program. Null, with the reason, when it cannot be loaded.
    static std::unique_ptr<ModuleFile> Load(const std::string& level, std::string& why);
    static std::unique_ptr<ModuleFile> LoadPath(const std::string& path, std::string& why);

    void* handle = nullptr;
    std::string path;

    decltype(&cyxwiz_text_runtime_abi) abi = nullptr;
    decltype(&cyxwiz_text_runtime_info_get) info_get = nullptr;
    decltype(&cyxwiz_text_runtime_device_count) device_count = nullptr;
    decltype(&cyxwiz_text_runtime_device_get) device_get = nullptr;
    decltype(&cyxwiz_text_runtime_set_log) set_log = nullptr;
    decltype(&cyxwiz_text_runtime_sizes_get) sizes_get = nullptr;
    decltype(&cyxwiz_text_runtime_create) create = nullptr;
    decltype(&cyxwiz_text_runtime_weight) weight = nullptr;
    decltype(&cyxwiz_text_runtime_ready) ready = nullptr;
    decltype(&cyxwiz_text_runtime_next) next = nullptr;
    decltype(&cyxwiz_text_runtime_held) held = nullptr;
    decltype(&cyxwiz_text_runtime_clear) clear = nullptr;
    decltype(&cyxwiz_text_runtime_facts_get) facts_get = nullptr;
    decltype(&cyxwiz_text_runtime_destroy) destroy = nullptr;
};

// The folder of the running program, with a separator at its end.
std::string ProgramFolder();
