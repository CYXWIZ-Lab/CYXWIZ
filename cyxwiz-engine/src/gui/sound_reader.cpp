#include "sound_reader.h"

#include "../core/async_task_manager.h"

#include <string>
#include <utility>

namespace cyxwiz {

void SoundReader::Forget() {
    if (task_) AsyncTaskManager::Instance().Cancel(std::exchange(task_, 0));
    wanted_.reset();
    sound_.reset();
}

void SoundReader::Read(const std::filesystem::path& file, std::function<void()> read) {
    Forget();
    wanted_ = std::make_shared<int>();
    auto made = std::make_shared<std::shared_ptr<const clip::Sound>>();
    task_ = AsyncTaskManager::Instance().RunAsync(
        "Reading a recording",
        [file, made](LambdaTask&) { *made = std::make_shared<const clip::Sound>(clip::ReadSound(file)); },
        nullptr,
        [this, made, read = std::move(read)](bool, const std::string& error) {
            task_ = 0;
            sound_ = *made;
            if (!sound_) {  // stopped from Tasks
                clip::Sound none;
                none.error = error.empty() ? "The recording was not read." : error;
                sound_ = std::make_shared<const clip::Sound>(std::move(none));
            }
            if (read) read();
        },
        wanted_);
}

}  // namespace cyxwiz
