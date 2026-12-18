#include "asset_preview_task.h"

#include "async_task_manager.h"
#include "data_preview_service.h"
#include "data_registry.h"

#include <utility>

namespace cyxwiz::assets {

void PreviewTask::Cancel() {
    pending_.reset();
    if (id_) AsyncTaskManager::Instance().Cancel(std::exchange(id_, 0));
}

void PreviewTask::Start(const std::string& path, const std::string& registered_name) {
    Cancel();
    pending_ = std::make_shared<Mailbox>();
    const std::weak_ptr<Mailbox> owner = pending_;
    id_ = AsyncTaskManager::Instance().RunAsync(
        "Reading file preview",
        [owner, path, registered_name](LambdaTask& task) {
            PeekLimits limits;
            limits.cancel_requested = [&] { return task.ShouldStop() || owner.expired(); };
            if (limits.cancel_requested()) return;
            PreviewResult result;
            auto& peek = result.peek;
            if (!registered_name.empty()) {
                DataPreviewRequest request;
                request.dataset_name = registered_name;
                request.row_limit = limits.max_rows;
                request.cancel_requested = limits.cancel_requested;
                auto page = DataPreviewService::PreviewRegisteredTabular(DataRegistry::Instance(), request);
                result.source = page.source;
                if (page.ok) {
                    result.dataset_name = registered_name;
                    peek.ok = peek.table = true;
                    peek.total_rows = page.total_rows;
                    peek.columns.reserve(page.schema.size());
                    result.column_types.reserve(page.schema.size());
                    for (auto& column : page.schema) {
                        peek.columns.push_back(std::move(column.name));
                        result.column_types.push_back(std::move(column.type));
                    }
                    peek.rows = std::move(page.rows);
                }
            }
            if (!peek.ok && !limits.cancel_requested()) {
                peek = PeekFile(path, limits);
                result.column_types.reserve(peek.numeric.size());
                for (bool numeric : peek.numeric) result.column_types.emplace_back(numeric ? "num" : "text");
            }
            if (auto mailbox = owner.lock()) mailbox->result = std::move(result);
        },
        nullptr,
        [owner](bool success, const std::string& error) {
            if (auto mailbox = owner.lock()) {
                if (!success) {
                    mailbox->result = {};
                    mailbox->result.peek.error = error.empty() ? "Preview cancelled." : error;
                }
                mailbox->ready = true;
            }
        }, owner);
}

std::optional<PreviewResult> PreviewTask::TakeReady() {
    if (!pending_ || !pending_->ready) return std::nullopt;
    id_ = 0;
    auto mailbox = std::move(pending_);
    return std::move(mailbox->result);
}

}  // namespace cyxwiz::assets
