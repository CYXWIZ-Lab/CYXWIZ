#pragma once

// The files of the text runtime module that are beside the program
// (cyxwiz-text-runtime-cpu-<level>). Each is loaded by its path and asked
// through its C header; nothing links one.

#include <cyxwiz_text_runtime.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

// A loaded file. Unloaded when the last runtime made with it is gone.
class TextModuleFile {
public:
    // `path` is a full path. Asks the file its interface number first, and what
    // it is; nothing else of a file that this computer cannot run. Throws
    // std::runtime_error with the reason it is not one this program can use.
    explicit TextModuleFile(const std::filesystem::path& path);
    ~TextModuleFile();
    TextModuleFile(const TextModuleFile&) = delete;
    TextModuleFile& operator=(const TextModuleFile&) = delete;

    const std::string& Name() const { return name_; }  // the file's name
    const cyxwiz_text_runtime_info& Info() const { return info_; }

    decltype(&cyxwiz_text_runtime_device_get) device_get = nullptr;
    decltype(&cyxwiz_text_runtime_sizes_get) sizes_get = nullptr;
    decltype(&cyxwiz_text_runtime_create) create = nullptr;
    decltype(&cyxwiz_text_runtime_weight) weight = nullptr;
    decltype(&cyxwiz_text_runtime_ready) ready = nullptr;
    decltype(&cyxwiz_text_runtime_next) next = nullptr;
    decltype(&cyxwiz_text_runtime_clear) clear = nullptr;
    decltype(&cyxwiz_text_runtime_facts_get) facts_get = nullptr;
    decltype(&cyxwiz_text_runtime_destroy) destroy = nullptr;

private:
    template <typename Function>
    void Take(Function& function, const char* symbol);
    void Close();

    std::string name_;
    cyxwiz_text_runtime_info info_{};
    void* handle_ = nullptr;
};

struct TextModuleFiles {
    std::vector<std::shared_ptr<const TextModuleFile>> usable;  // the best for this processor first
    struct Other {
        std::string name;
        std::string why;
        bool for_another_processor = false;  // nothing is wrong with the file
    };
    std::vector<Other> others;
};

// Every module file in `folder`. One that cannot be used is told, never thrown.
TextModuleFiles FindTextModuleFiles(const std::filesystem::path& folder);

}  // namespace cyxwiz
