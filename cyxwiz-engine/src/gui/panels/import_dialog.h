#pragma once

#include "../panel.h"
#include "../../core/model_format.h"
#include "../../core/published_model_import.h"
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cyxwiz {

/**
 * Open Model File (File > Open Model File..., Ctrl+I): reads a model file on a
 * worker, shows what it holds, and opens its graph in Studio. The weights are
 * not loaded. A published language model (a .safetensors file with its
 * config.json and tokenizer.json) is imported into one .cyxmodel instead.
 */
class ImportDialog : public Panel {
public:
    ImportDialog();
    ~ImportDialog() override;

    void Render() override;

    void Open();
    void Close();
    bool IsOpen() const { return is_open_; }

    // Called with the file's graph; returns false when Studio could not open it.
    using OpenGraphCallback = std::function<bool(
        const ProbeResult& probe,
        const std::string& graph_json,
        const std::string& input_path)>;
    void SetOpenGraphCallback(OpenGraphCallback callback) { open_graph_callback_ = std::move(callback); }
    // A trained RL policy's file (TOFIX195 S5): loads and plays it; false with
    // the reason when it cannot.
    using PlayPolicyCallback = std::function<bool(const std::string& input_path, std::string& error)>;
    void SetPlayPolicyCallback(PlayPolicyCallback callback) { play_policy_callback_ = std::move(callback); }
    // Opens the chat on an imported package.
    using ChatCallback = std::function<void(const std::string& package_path)>;
    void SetChatCallback(ChatCallback callback) { chat_callback_ = std::move(callback); }

private:
    // One read of a file on a worker: a probe, or the graph's extraction. The
    // worker writes only into its job, so a reopened dialog never races it.
    struct Job {
        std::string path;
        bool extract = false;
        std::atomic<bool> done{false};
        ProbeResult probe;
        PublishedModel published;  // of a .safetensors file
        std::string graph_json;  // of a job that opens the graph; empty: it has none
    };
    // An import on a task: the published model it reads, and what it made.
    struct Import {
        std::string name;
        std::vector<std::string> steps;
        std::filesystem::path package;
        std::atomic<size_t> step{0};
        std::atomic<bool> done{false};
        std::mutex mutex;
        ModelFacts facts;   // Guarded by mutex, as is the error.
        std::string error;  // Empty when it is imported.
        uint64_t task_id = 0;
        bool cancelled = false;  // asked for; it ends after the step it is in
    };

    void RenderFileField();
    void RenderPublished();
    void RenderImport();
    void RenderPublishedButtons();
    void RenderImportButtons();
    void StartImport();
    // The published model of the file on screen; null: something else is.
    const PublishedModel* Published() const;
    std::filesystem::path PackagePath() const;
    void RenderFile();
    void RenderButtons();

    void StartJob(const std::string& path, bool extract);
    void CollectJob();

    bool is_open_ = false;
    char input_path_[512] = "";

    // The probed file (probed_path_ is the file probe_ describes).
    std::string probed_path_;
    ProbeResult probe_;
    PublishedModel published_;
    std::string save_as_;     // relative: to the project, or to the model's folder without one
    size_t context_ = 0;      // tokens
    double next_look_ = 0.0;  // when a file it waits for is looked for again
    std::shared_ptr<Import> import_;
    std::string error_;  // a failed graph extraction or open

    std::shared_ptr<Job> job_;
    std::vector<std::pair<std::thread, std::shared_ptr<Job>>> workers_;

    OpenGraphCallback open_graph_callback_;
    PlayPolicyCallback play_policy_callback_;
    ChatCallback chat_callback_;
};

} // namespace cyxwiz
