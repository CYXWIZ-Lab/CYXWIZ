#include "clean_session.h"

#include "path_text.h"
#include "sound_gain.h"
#include "sound_spectrum.h"
#include "waveform_batch.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

constexpr const char* kReader = "CleanSession";

// A recording at `rate`; null: stopped.
SoundSamples ReadSound(const std::filesystem::path& file, const AudioFileFacts& facts, int rate,
                       const std::string& stage, const ModelCancel& cancel, const ModelProgress& progress) {
    auto samples = std::make_shared<std::vector<float>>(
        ReadWholeRecording(kReader, file, facts, rate, [&](int done, int count) {
            if (cancel && cancel()) return false;
            if (progress) progress(stage, done, count);
            return true;
        }));
    return samples->empty() ? nullptr : SoundSamples(std::move(samples));
}

// Fills `made`'s comparison with the clean recording its wish names. False: stopped.
bool Compare(const CleanModel& model, Cleaned& made, const Cleaned* last, const ModelCancel& cancel,
             const ModelProgress& progress) {
    const std::filesystem::path& file = made.wish.clean_recording;
    if (file.empty()) return true;
    CleanComparison& with = made.comparison.emplace();
    const CleanedRecording& recording = *made.recording;
    const int rate = recording.sample_rate;
    // A clean recording that cannot be read, or a sound too long for the
    // device's memory, leaves the cleaned sound as it is.
    try {
        if (last && last->clean && last->wish.clean_recording == file) {
            made.clean = last->clean;
            with = *last->comparison;
            with.error.clear();
        } else {
            const AudioFileFacts facts = AudioProcessing::CheckAudio(file);
            made.clean = ReadSound(file, facts, rate, "Reading the clean recording", cancel, progress);
            if (!made.clean) return false;
            with.name = PathText(file.filename());
            with.file_rate = facts.sample_rate;
            with.seconds = static_cast<double>(made.clean->size()) / rate;
        }
        if (progress) progress("Comparing with the clean recording", 0, 1);
        const size_t both = std::min(made.clean->size(), recording.before->size());
        with.compared_seconds = static_cast<double>(both) / rate;
        const bool zero_mean = model.About().zero_mean;
        with.before_db = SiSdrOf(*recording.before, *made.clean, both, zero_mean);
        with.after_db = with.before_db ? SiSdrOf(*made.after, *made.clean, both, zero_mean) : std::nullopt;
    } catch (const std::exception& e) {
        with.error = e.what();
    }
    return true;
}

// `recording` for `wish`: what the window hears, sees and compares. Null: stopped.
std::shared_ptr<const Cleaned> For(const CleanModel& model, std::shared_ptr<const CleanedRecording> recording,
                                   const CleanWish& wish, const Cleaned* last, const ModelCancel& cancel,
                                   const ModelProgress& progress) {
    model.UseDevice();
    auto made = std::make_shared<Cleaned>();
    made->recording = std::move(recording);
    made->wish = wish;
    const CleanedRecording& of = *made->recording;
    if (last && last->wish.noise_left == wish.noise_left) {
        made->after = last->after;
        made->after_peaks = last->after_peaks;
        made->after_spectrum = last->after_spectrum;
    } else {
        if (progress) progress("Drawing the cleaned sound", 0, 1);
        made->after = WithNoiseLeft(of.before, of.cleaned, wish.noise_left);
        made->after_peaks = PeaksOf(*made->after);
        made->after_spectrum = SpectrumPictureOf(SpectrumOf(*made->after, of.sample_rate), of.highest_power);
    }
    if (cancel && cancel()) return nullptr;
    if (!Compare(model, *made, last, cancel, progress)) return nullptr;
    return made;
}

}  // namespace

SoundSamples WithNoiseLeft(const SoundSamples& before, const SoundSamples& cleaned, float percent) {
    if (!before || !cleaned || before->size() != cleaned->size())
        throw std::invalid_argument("noise can be left in a sound that is as long as the recording only");
    if (percent <= 0.0f) return cleaned;
    if (percent >= 100.0f) return before;
    const float share = percent / 100.0f;
    auto mixed = std::make_shared<std::vector<float>>(cleaned->size());
    std::transform(before->begin(), before->end(), cleaned->begin(), mixed->begin(),
                   [share](float heard, float clean) { return clean + share * (heard - clean); });
    return mixed;
}

CleanSession::CleanSession(ModelProgress watch)
    : ModelSession({"Clean a Recording", "a noise removal model"}, std::move(watch)) {}

std::string CleanSession::Clean(const std::filesystem::path& recording, const CleanWish& wish) {
    return Run("Cleaning a recording", [recording, wish](CleanModel& model, const ModelCancel& cancel,
                                                         const ModelProgress& progress) {
        model.UseDevice();
        auto made = std::make_shared<CleanedRecording>();
        made->file = recording;
        made->sample_rate = model.About().sample_rate;
        if (progress) progress("Reading the recording", 0, 1);
        made->file_facts = AudioProcessing::CheckAudio(recording);
        made->before = ReadSound(recording, made->file_facts, made->sample_rate, "Reading the recording", cancel, progress);
        if (!made->before) return std::shared_ptr<const Cleaned>();

        std::vector<float> cleaned;
        const SoundPieces& pieces = model.About().pieces;
        if (!model.Clean(*made->before, pieces, cleaned, cancel, progress)) return std::shared_ptr<const Cleaned>();
        made->pieces = pieces.Count(static_cast<int64_t>(made->before->size()));
        made->cleaned = std::make_shared<const std::vector<float>>(std::move(cleaned));

        if (progress) progress("Drawing the recording", 0, 1);
        made->before_peaks = PeaksOf(*made->before);
        const SpectrumColumns spectrum = SpectrumOf(*made->before, made->sample_rate);
        made->highest_power = spectrum.highest;
        made->before_spectrum = SpectrumPictureOf(spectrum, spectrum.highest);
        return For(model, std::move(made), wish, nullptr, cancel, progress);
    });
}

std::string CleanSession::Change(const CleanWish& wish) {
    const auto last = Now().result;
    if (!last) return "Clean a recording first";
    return Run("Mixing a cleaned recording", [last, wish](CleanModel& model, const ModelCancel& cancel,
                                                          const ModelProgress& progress) {
        return For(model, last->recording, wish, last.get(), cancel, progress);
    });
}

}  // namespace cyxwiz
