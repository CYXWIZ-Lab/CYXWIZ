#pragma once

// The Data Loader's dialog, eight tabs: Pins, See a batch, Training, Batches,
// Balance, Checkpoints, Generation, Advanced. What a tab shows is data
// (core/data_loader_presentation.h, core/batch_view_presentation.h); the node
// is changed by Apply alone, and only by what the user changed.

#include "../core/batch_view_presentation.h"
#include "../core/data_loader_facts.h"
#include "../core/data_loader_presentation.h"
#include "../core/weight_report_presentation.h"
#include "data_loader_generation_tab.h"
#include "data_loader_run_hooks.h"
#include "node_config_dialog.h"

#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace gui {

class DataLoaderDialog : public NodeConfigDialog {
public:
    explicit DataLoaderDialog(MLNode* node);
    ~DataLoaderDialog() override;

    void SetRunHooks(DataLoaderRunHooks hooks) { hooks_ = std::move(hooks); }

    void Apply() override;
    void Reset() override;
    ImVec2 GetDefaultSize() const override { return ImVec2(1240, 780); }
    bool ReadsLiveCompile() const override { return true; }
    bool CanApply() const override { return apply_problem_.empty(); }
    const char* ApplyBlockedReason() const override { return apply_problem_.empty() ? nullptr : apply_problem_.c_str(); }

protected:
    void RenderContent() override;
    void OnClose() override;

private:
    using Clock = std::chrono::steady_clock;

    // What the node has now, without what was edited over it.
    void Load();
    // Takes what changed outside the dialog, and what is known of the data (once
    // a second).
    void Follow();
    const cyxwiz::loader_view::Facts& Facts() const { return facts_.Facts(); }

    void RenderTraining();
    void RenderBatchSize();
    void RenderBatches();
    void RenderBalance();
    void RenderAdvanced();
    // A setting's row: its label, the field the caller draws while it lives, the
    // words after it, and why it does nothing for this data (dimmed then).
    struct Row {
        Row(const DataLoaderDialog& dialog, const char* label, const char* key, const char* after = nullptr);
        ~Row();
        Row(const Row&) = delete;
        Row& operator=(const Row&) = delete;
        const cyxwiz::loader_view::Meaning meaning;
        const char* const after;
        std::string& said;  // the reason of the row above: not written twice
    };
    // `zero`: the word that stands for 0 ("all").
    void Whole(const char* label, const char* key, int min, int max, const char* after, const char* zero = nullptr);
    void Tick(const char* label, const char* key, const char* after = nullptr);

    // Pins (data_loader_dialog_pins.cpp).
    void RenderPins();
    void RenderPinRow(const cyxwiz::loader_view::PinRow& row);
    void RenderUnusedColumns();
    void RenderMatch();
    void BuildPinsView();

    // See a batch (data_loader_dialog_batch.cpp).
    void RenderBatch();
    void OpenBatch(size_t number);
    void RenderBatchTable();
    void RenderBatchCell(size_t row, size_t column);

    // Checkpoints (data_loader_dialog_checkpoints.cpp).
    void LoadStartFrom();
    // Of the two places to start from only the one chosen stays set.
    void KeepOneStart();
    void RenderCheckpoints();
    void RenderStartFrom();
    void RenderWeightsCard();
    void RenderWeightsReport();

    DataLoaderRunHooks hooks_;
    cyxwiz::loader_view::Settings settings_;
    cyxwiz::loader_view::PinsDraft pins_;
    cyxwiz::loader_view::NodePins node_pins_;  // as the node has them
    cyxwiz::loader_view::PinsView pins_view_;  // of pins_
    std::string waited_for_data_;              // of the last run
    cyxwiz::DataLoaderFacts facts_;
    Clock::time_point facts_time_{};
    std::string apply_problem_;

    // Pins: a change of the list made while it is drawn, taken after it; what
    // "Match to the data again" would do, while it is asked about.
    std::optional<cyxwiz::PinsChange> change_;
    struct Match {
        cyxwiz::PinsChange change;
        std::vector<std::string> lines;
    };
    std::optional<Match> match_;
    bool match_taken_ = false;
    std::string name_problem_;
    mutable std::string reason_said_;  // by the row drawn before (Row::said)
    std::vector<std::string> removed_links_;  // by the last Apply

    // See a batch: the reader, what it was opened for, and the batch as drawn.
    struct BatchDrawn;
    cyxwiz::batch_view::BatchPreview preview_;
    std::string BatchesOf() const;  // the graph, its data and its settings
    std::string preview_key_;
    std::optional<bool> preview_similar_;  // chosen here, to compare; empty: as the setting is
    std::shared_ptr<BatchDrawn> drawn_;
    // The filler over the epoch in the order of the data and by similar
    // lengths, as last measured; below 0: not yet.
    double filler_[2] = {-1.0, -1.0};

    // "Find the largest that fits", shared with its worker.
    struct SizeSearch;
    std::shared_ptr<SizeSearch> size_search_;
    void StopSizeSearch();

    // Start from: 0 random weights, 1 a checkpoint of an earlier run, 2 a weights file.
    int start_from_ = 0;
    // The weights file read and matched to the compiled graph off the UI
    // thread; the state is shared with the worker, so closing the dialog
    // mid-read is safe.
    struct WeightsProbe;
    std::shared_ptr<WeightsProbe> weights_probe_;
    std::string weights_probe_key_;  // the file and compile the shown result is of
    bool weights_view_ready_ = false;
    cyxwiz::WeightReportView weights_view_;
    std::string weights_error_;
    bool weights_report_open_ = false;
    int weights_report_filter_ = 0;

    DataLoaderGenerationTab generation_tab_;
    std::map<std::string, std::string> generation_loaded_;  // the tab's settings as it read them
    bool generation_changed_ = false;
    GenerationTabDataset generation_dataset_;
    bool generation_dataset_resolved_ = false;
};

}  // namespace gui
