#pragma once

// The window of a tool that runs a trained model (Speak, Clean a Recording,
// Compare Voices):
// which model it uses (the session's last trained one, or the folder of a run
// or checkpoint), its strip and Details, the empty window while none is loaded,
// the run's button, progress and error, and the settings beside the rest, or
// under it in a narrow window. The work is core/model_window_session.h's, the
// words core/model_window_presentation.h's. A tool's window derives from it and
// draws its own parts.

#include "../core/clip_preview.h"
#include "../core/model_window_presentation.h"
#include "../core/model_window_session.h"
#include "panel.h"

#include <imgui.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

class ModelWindow : public Panel {
public:
    // Shows the window. One without a model takes the session's last trained
    // model, or else the one it had last; a model loaded or loading stays.
    void Open();
    void Render() final;

protected:
    struct Words {
        std::string none;     // "No speech model loaded"
        std::string folder;   // the folder dialog's title
        std::string which;    // the runs it takes, shown while no model is loaded
        std::string working;  // a run in one word: "Generating"
    };
    ModelWindow(const char* name, Words words, ImVec2 first_size);

    virtual ModelWindowSession& Session() = 0;
    // The session's news, each frame before anything is drawn: the window keeps
    // its Status and gives back the State in it. A new model is described with
    // ShowModel.
    virtual ModelWindowSession::State Follow() = 0;
    virtual void RenderMain() = 0;  // the wide column
    virtual void RenderSide() = 0;  // the settings
    // Under the model's facts and checks in Details.
    virtual void RenderMoreDetails() {}
    // The window was closed: what it showed is let go; the model is already.
    virtual void Closed() = 0;

    void ShowModel(model_window::Description model);

    // The run's button: `label` (true when it is pressed), or Cancel while a
    // run goes on; one width for both. `blocker`: why it is off, or "".
    bool RunButton(const char* label, const std::string& blocker);
    static float RunButtonWidth(const char* label);
    // The run's stage while it goes on, or why the last one gave nothing.
    void RenderRun();

    // A block one tone away from the window, without an outline. Ends with
    // ImGui::EndChild.
    static void BeginBlock(const char* id, ImVec2 size = ImVec2(0.0f, 0.0f));
    static void Wrapped(const ImVec4& colour, const std::string& text);

private:
    // The session's active model, when it is one this window has not seen.
    void TakeSessionModel();
    void ChooseModel();
    void FollowModel();
    void RenderEmpty();
    void RenderModelBar();
    void RenderDetails();

    const Words words_;
    const ImVec2 first_size_;
    ModelWindowSession::State state_;  // this frame's
    bool open_ = false;                // the window was visible last frame

    std::filesystem::path wanted_;  // loads as soon as nothing blocks it
    std::filesystem::path last_;    // the model loaded last, for the next opening
    uint64_t seen_serial_ = 0;      // the session's model taken last

    model_window::Description model_;  // the loaded one
    model_window::ModelName name_;
    std::string line_;
    std::string origin_;  // "trained in this session", ...
    bool details_open_ = false;
};

// The recording chosen in the system's dialog; nullopt when none was.
std::optional<clip::Recording> ChooseRecording(const char* title);
// The recordings chosen there, one or more; empty when none was.
std::vector<std::filesystem::path> ChooseRecordings(const char* title);

// Save WAV...: a sound written to the file chosen, on a worker.
class WavSaver {
public:
    // The button, at the right end of the row. Pressed, it asks for the file;
    // `suggested` is its name in the dialog. `question`: what to ask before
    // the file chosen is replaced, "" for nothing (the system's dialog has
    // asked about a file that exists).
    void Button(const char* title, const std::string& suggested,
                const std::shared_ptr<const std::vector<float>>& samples, int sample_rate,
                const std::function<std::string(const std::filesystem::path&)>& question = {});
    // What the last one did, under it.
    void RenderResult() const;
    // Another sound: what is said of the last one's file goes.
    void Clear() { saved_.clear(); }

private:
    void Save(const std::filesystem::path& file, std::shared_ptr<const std::vector<float>> samples, int sample_rate);

    bool saving_ = false, wrong_ = false;
    std::string saved_;
    // The file asked about, the question, and the sound it was asked for.
    std::filesystem::path asked_;
    std::string question_;
    std::shared_ptr<const std::vector<float>> asked_samples_;
    int asked_rate_ = 0;
    std::shared_ptr<int> alive_ = std::make_shared<int>();
};

}  // namespace cyxwiz
