#include "compare_session.h"

#include "path_text.h"

#include <algorithm>
#include <memory>
#include <system_error>
#include <utility>

namespace cyxwiz {

bool HoldsRecording(const std::vector<std::filesystem::path>& files, const std::filesystem::path& file) {
    return std::any_of(files.begin(), files.end(), [&file](const std::filesystem::path& there) {
        std::error_code error;
        return there == file || std::filesystem::equivalent(there, file, error);
    });
}

std::string VoicesRefusal(const TwoVoices& voices) {
    if (voices.voice1.empty()) return "Add a recording of Voice 1";
    if (voices.voice2.empty()) return "Choose a recording for Voice 2";
    for (const auto& file : voices.voice2)
        if (HoldsRecording(voices.voice1, file))
            return PathText(file.filename()) + " is in both voices, and a recording always fits itself: take it out of one";
    return {};
}

CompareSession::CompareSession(ModelProgress watch)
    : ModelSession({"Compare Voices", "a speaker model"}, std::move(watch)) {}

std::string CompareSession::Compare(const TwoVoices& voices) {
    if (const std::string refusal = VoicesRefusal(voices); !refusal.empty()) return refusal;
    return Run("Comparing two voices", [voices](VoiceModel& model, const ModelCancel& cancel,
                                                const ModelProgress& progress) -> std::shared_ptr<const ComparedVoices> {
        // Together, so they share the batches.
        std::vector<std::filesystem::path> recordings = voices.voice1;
        recordings.insert(recordings.end(), voices.voice2.begin(), voices.voice2.end());
        std::vector<std::vector<float>> heard = model.Embed(recordings, cancel, progress);
        if (heard.empty()) return nullptr;  // stopped
        const auto second = heard.begin() + static_cast<std::ptrdiff_t>(voices.voice1.size());
        auto made = std::make_shared<ComparedVoices>();
        made->voices = voices;
        made->score = model.Score({heard.begin(), second}, {second, heard.end()});
        return made;
    });
}

}  // namespace cyxwiz
