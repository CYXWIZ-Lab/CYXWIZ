#include "model_window_presentation.h"

#include "path_text.h"
#include "sound_presentation.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace cyxwiz::model_window {

namespace {

constexpr const char* kDot = " \xC2\xB7 ";

}  // namespace

ModelName NameOf(const std::filesystem::path& checkpoint) {
    const std::filesystem::path folder =
        checkpoint.has_filename() ? checkpoint : checkpoint.parent_path();  // "run/best-0012/"
    ModelName model;
    model.name = PathText(folder.filename());
    for (const auto& [prefix, kind] :
         {std::pair{"best-", "best checkpoint, epoch "}, {"resume-", "checkpoint, epoch "}}) {
        const std::string start = prefix;
        if (model.name.rfind(start, 0) != 0) continue;
        std::string epoch;
        for (size_t i = start.size(); i < model.name.size() && std::isdigit(static_cast<unsigned char>(model.name[i]));
             ++i)
            epoch += model.name[i];
        if (epoch.empty()) break;
        epoch.erase(0, std::min(epoch.find_first_not_of('0'), epoch.size() - 1));
        model.kind = kind + epoch;
        if (const auto run = PathText(folder.parent_path().filename()); !run.empty()) model.name = run;
        break;
    }
    return model;
}

std::string LoadedLine(const Description& model) {
    std::string text = model.line + kDot + "loaded";
    if (!model.checks.empty()) text += ", " + Counted(static_cast<int64_t>(model.checks.size()), "check") + " passed";
    return text;
}

std::string WaitingLine(const std::filesystem::path& wanted, const std::string& device_busy) {
    return NameOf(wanted).name + " loads when the device is free" +
           (device_busy.empty() ? "." : ": " + device_busy + ".");
}

Stage StageOf(const ModelWindowSession::State& now) {
    using Job = ModelWindowSession::Job;
    Stage stage;
    if (now.job == Job::None || now.job == Job::Closing) return stage;
    if (now.stopping) {
        stage.text = "Stopping";
    } else if (now.stage.empty()) {
        stage.text = "Starting";
    } else {
        stage.text = now.stage;
        // Steps are counted only where there are many (Griffin-Lim's).
        if (now.job == Job::Running && now.steps > 1)
            stage.text += ", " + std::to_string(now.step) + " of " + std::to_string(now.steps);
    }
    if (now.steps > 0) stage.fraction = std::clamp(static_cast<float>(now.step) / now.steps, 0.0f, 1.0f);
    return stage;
}

std::string RunBlocker(const ModelWindowSession::State& now, const std::string& model, const std::string& input,
                       const std::string& device_busy, const std::string& run) {
    using Job = ModelWindowSession::Job;
    if (now.stopping) return "Stopping";
    if (now.job == Job::Loading) return "The model is loading";
    if (now.job != Job::None) return "Already working";
    if (!now.loaded) return "Load " + model + " first";
    if (!input.empty()) return input;
    if (!device_busy.empty()) return device_busy + "; " + run + " when it ends";
    return {};
}

std::string SavedText(const AudioWriteResult& written, const std::filesystem::path& file) {
    const std::string name = PathText(file.filename());
    if (!written.valid)
        return name + " was not saved: " + (written.error_message.empty() ? "it was stopped" : written.error_message);
    std::string text = "Saved " + name;
    if (written.clipped > 0)
        text += kDot + Counted(written.clipped, "sample") + " beyond full scale, written at full scale";
    return text;
}

}  // namespace cyxwiz::model_window
