#pragma once

#include "asset_preview.h"

#include <memory>
#include <optional>

namespace cyxwiz::assets {

struct PreviewResult {
    FilePeek peek;
    std::string dataset_name;
    std::vector<std::string> column_types;
    std::weak_ptr<const void> source;
};

// Main-thread handle for one selection. Each submission owns an independent
// mailbox. Neither the worker nor its completion callback retains the panel.
class PreviewTask {
public:
    PreviewTask() = default;
    PreviewTask(const PreviewTask&) = delete;
    PreviewTask& operator=(const PreviewTask&) = delete;

    void Start(const std::string& path, const std::string& registered_name);
    void Cancel();
    bool Pending() const { return pending_ != nullptr; }
    std::optional<PreviewResult> TakeReady();

private:
    struct Mailbox {
        PreviewResult result;
        bool ready = false;  // set by the main-thread completion callback
    };
    std::shared_ptr<Mailbox> pending_;
    std::uint64_t id_ = 0;
};

}  // namespace cyxwiz::assets
