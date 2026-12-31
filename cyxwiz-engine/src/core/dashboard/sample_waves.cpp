#include "sample_waves.h"

#include "../async_task_manager.h"
#include "../path_text.h"

#include <filesystem>
#include <string_view>
#include <system_error>

namespace cyxwiz::dashboard {

void ReadWaves(const std::vector<std::string>& files, const SoundIndex* index, const std::function<bool()>& stopped,
               const std::function<void(const std::string& file, const SoundFacts& facts)>& found) {
    // The files the set has: one pass over its names, not a map of the set.
    std::vector<int64_t> row_of(files.size(), -1);
    if (index) {
        std::unordered_multimap<std::string, size_t> wanted;  // by the file's name alone
        for (size_t i = 0; i < files.size(); ++i) wanted.emplace(PathText(PathFromText(files[i]).filename()), i);
        std::string name;
        for (size_t row = 0, left = files.size(); row < index->Count() && left > 0; ++row) {
            name = index->File(row);
            const auto [first, last] = wanted.equal_range(name);
            for (auto at = first; at != last; ++at) {
                if (row_of[at->second] >= 0 || PathText(index->Path(row)) != files[at->second]) continue;
                row_of[at->second] = static_cast<int64_t>(row);
                --left;
            }
        }
    }
    for (size_t i = 0; i < files.size(); ++i) {
        if (row_of[i] >= 0) {
            found(files[i], index->facts[static_cast<size_t>(row_of[i])]);
            continue;
        }
        if (stopped && stopped()) return;
        const std::filesystem::path file = PathFromText(files[i]);
        std::error_code error;
        if (std::filesystem::exists(file, error)) {
            found(files[i], ReadSoundFacts(file));
        } else {
            SoundFacts missing;
            missing.error = "the file is not there";
            found(files[i], missing);
        }
    }
}

void SampleWaves::Stop() {
    if (task_) AsyncTaskManager::Instance().Cancel(std::exchange(task_, 0));
    found_.reset();
}

void SampleWaves::Forget() {
    Stop();
    kept_.clear();
    order_.clear();
}

void SampleWaves::Show(const std::vector<std::string>& files, std::shared_ptr<const SoundIndex> index) {
    Take();
    Stop();
    std::vector<std::string> wanted;
    for (const std::string& file : files)
        if (!Find(file)) wanted.push_back(file);
    if (wanted.empty()) return;
    found_ = std::make_shared<Found>();
    const std::string name = wanted.size() == 1 ? "Reading a recording's wave" : "Reading the waves of " + std::to_string(wanted.size()) + " recordings";
    task_ = AsyncTaskManager::Instance().RunAsync(name, [wanted = std::move(wanted), index = std::move(index), out = found_](LambdaTask& task) {
        ReadWaves(wanted, index.get(), [&task] { return task.ShouldStop(); }, [&out](const std::string& file, const SoundFacts& facts) {
            const std::lock_guard<std::mutex> lock(out->mutex);
            out->files.emplace_back(file, facts);
        });
    });
}

void SampleWaves::Take() {
    if (!found_) return;
    std::vector<std::pair<std::string, SoundFacts>> files;
    {
        const std::lock_guard<std::mutex> lock(found_->mutex);
        files.swap(found_->files);
    }
    for (auto& file : files) {
        if (kept_.contains(file.first)) continue;  // named twice on the page
        order_.push_front(std::move(file));
        kept_.emplace(order_.front().first, order_.begin());
    }
    while (order_.size() > kKept) {
        kept_.erase(order_.back().first);
        order_.pop_back();
    }
}

const SoundFacts* SampleWaves::Find(const std::string& file) {
    const auto at = kept_.find(file);
    if (at == kept_.end()) return nullptr;
    order_.splice(order_.begin(), order_, at->second);
    return &at->second->second;
}

}  // namespace cyxwiz::dashboard
