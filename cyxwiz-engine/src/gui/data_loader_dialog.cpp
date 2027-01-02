// The Data Loader's dialog: what it holds until Apply, and the tabs of plain
// settings. Pins, See a batch and Checkpoints have files of their own.

#include "data_loader_dialog.h"

#include "../core/async_task_manager.h"
#include "../core/data_parts.h"
#include "../core/live_graph_compile.h"
#include "../core/training_parameter_contract.h"
#include "data_loader_widgets.h"
#include "node_editor.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <cyxwiz/device.h>

#include <algorithm>
#include <climits>
#include <iterator>
#include <mutex>

namespace gui {

namespace view = cyxwiz::loader_view;
namespace keys = cyxwiz::loader_keys;
namespace ui = cyxwiz::ui;
using data_loader_ui::Field;

// ##pins: a size remembered from before the Pins tab would cut its columns.
DataLoaderDialog::DataLoaderDialog(MLNode* node) : NodeConfigDialog("Data Loader##pins", node) { Load(); }

DataLoaderDialog::~DataLoaderDialog() { StopSizeSearch(); }

void DataLoaderDialog::OnClose() {
    preview_.Close();
    StopSizeSearch();
}

void DataLoaderDialog::Load() {
    if (!node_) return;
    settings_ = view::Settings(node_->parameters);
    node_pins_ = {};
    pins_ = {};
    facts_time_ = {};
    match_.reset();
    match_taken_ = false;
    name_problem_.clear();
    removed_links_.clear();
    LoadStartFrom();
    generation_tab_.Load(node_->parameters);
    generation_loaded_.clear();
    generation_tab_.Store(generation_loaded_);
    generation_changed_ = false;
}

void DataLoaderDialog::Follow() {
    const bool changed = settings_.Follow(node_->parameters);  // Undo, Properties
    const auto now = Clock::now();
    if (!changed && facts_time_ != Clock::time_point{} && now - facts_time_ < std::chrono::seconds(1)) return;
    const bool first = facts_time_ == Clock::time_point{};
    facts_time_ = now;
    if (node_editor_) {
        const cyxwiz::LiveGraphCompile* live = node_editor_->GetLiveCompile();
        std::vector<NodeLink> links;
        facts_.Refresh(*node_, {node_editor_->GetNodes(), node_editor_->LinksOn(node_->id, links), live ? live->CleanConfig() : nullptr, live ? live->Config() : nullptr,
                                [this](int id) { return node_editor_->LastRunResult(id).value_or(std::string()); }});
    }
    view::NodePins pins = view::PinsOf(*node_, facts_.Facts());
    // The node got another list elsewhere (Undo, Properties): it wins over the
    // edits, whose positions are the old list's. A node without a list only has
    // what its data says, which changes nothing the user did.
    const bool other = pins.pins != node_pins_.pins || pins.saved != node_pins_.saved;
    if (first || (other && (pins.saved || node_pins_.saved || !pins_.Changed()))) {
        pins_ = view::PinsDraft(pins.pins);
        match_.reset();
    }
    node_pins_ = std::move(pins);
    if (hooks_.waited_for_data) waited_for_data_ = hooks_.waited_for_data(node_->id);
    BuildPinsView();
}

void DataLoaderDialog::Apply() {
    if (!node_) return;
    KeepOneStart();
    std::map<std::string, std::string> after = node_->parameters;
    settings_.WriteTo(after);
    if (generation_changed_) generation_tab_.Store(after);
    // A list that could not be read is replaced by the one on the screen.
    const bool pins = pins_.Changed() || (node_pins_.saved && !node_pins_.problem.empty() && match_taken_);
    if (after != node_->parameters || pins) {
        if (pins && node_editor_) {
            removed_links_ = node_editor_->ApplyPinsChange(node_->id, pins_.Change());  // one Undo step for all of it
        } else if (node_editor_) {
            node_editor_->RememberForUndo();
        }
        settings_.WriteTo(node_->parameters);
        if (generation_changed_) generation_tab_.Store(node_->parameters);
        node_->description = view::DescriptionText(view::Settings(node_->parameters));
    }
    const auto removed = std::move(removed_links_);
    CommitApplied();
    Load();
    removed_links_ = removed;
    has_changes_ = false;
}

void DataLoaderDialog::Reset() {
    Load();
    has_changes_ = false;
}

// --- Rows -----------------------------------------------------------------

DataLoaderDialog::Row::Row(const DataLoaderDialog& dialog, const char* label, const char* key, const char* words)
    : meaning(view::MeaningOf(key, dialog.settings_, dialog.Facts())), after(words), said(dialog.reason_said_) {
    ImGui::PushID(key);
    ImGui::BeginDisabled(meaning.locked);
    if (*label) Field(label);
}

DataLoaderDialog::Row::~Row() {
    if (after) {
        ImGui::SameLine();
        ImGui::TextDisabled("%s", after);
    }
    ImGui::EndDisabled();
    if (!meaning.reason.empty() && meaning.reason != said) {
        ImGui::Indent();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", meaning.reason.c_str());
        ImGui::PopTextWrapPos();
        ImGui::Unindent();
    }
    said = meaning.reason;
    ImGui::PopID();
}

void DataLoaderDialog::Whole(const char* label, const char* key, int min, int max, const char* after, const char* zero) {
    const Row row(*this, label, key, after);
    const int saved = settings_.Int(key);
    double value = saved;
    // The range in words: with a word for 0 the field's own hint would say it as numbers.
    const std::string range = zero ? "0 to " + std::to_string(max) + "; 0: " + zero : std::string();
    ui::NumberFieldOptions options;
    if (!zero) {
        options.min = min;
        options.max = max;
    }
    options.step = 1.0;
    options.format = zero && saved == 0 ? zero : "%.0f";
    options.hint = zero ? range.c_str() : nullptr;
    if (ui::NumberField("##value", &value, options))
        settings_.Set(key, static_cast<int>(std::clamp(value, static_cast<double>(min), static_cast<double>(max))));
}

void DataLoaderDialog::Tick(const char* label, const char* key, const char* after) {
    const Row row(*this, "", key, after);
    bool on = settings_.On(key);
    if (ImGui::Checkbox(label, &on)) settings_.Set(key, on);
}

// --- Training -------------------------------------------------------------

// Shared with its worker, so closing the dialog mid-search is safe.
struct DataLoaderDialog::SizeSearch {
    std::atomic<bool> stop{false}, done{false};
    std::atomic<int> trying{0};
    int before = 0;                                 // the size it started from
    DataLoaderRunHooks::BatchSizeSearch::Found found;  // read once `done`
    bool taken = false;
    std::string unavailable;
};

void DataLoaderDialog::StopSizeSearch() {
    if (size_search_) size_search_->stop = true;
    size_search_.reset();
}

void DataLoaderDialog::RenderBatchSize() {
    const auto& t = ui::CurrentTokens();
    Whole("Batch size", "batch_size", 1, 100000, nullptr);
    const bool running = size_search_ && size_search_->unavailable.empty() && !size_search_->done;
    ImGui::SameLine();
    if (ui::SecondaryButton("Find the largest that fits", hooks_.find_largest_batch && !running,
                            running ? "It is being looked for" : "This window was given no way to try a batch size")) {
        StopSizeSearch();
        size_search_ = std::make_shared<SizeSearch>();
        size_search_->before = settings_.Int("batch_size");
        auto search = hooks_.find_largest_batch(node_->id, size_search_->before);
        if (!search.run) {
            size_search_->unavailable = search.unavailable.empty() ? "It cannot be tried now." : search.unavailable;
        } else {
            cyxwiz::AsyncTaskManager::Instance().RunAsync(
                "Finding the largest batch that fits", [state = size_search_, run = std::move(search.run)](cyxwiz::LambdaTask& task) {
                    cyxwiz::Device::ActivateProcessDeviceOnThisThread();
                    try {
                        state->found = run([&] { return state->stop.load() || task.ShouldStop(); }, [&](int size) { state->trying = size; });
                    } catch (const std::exception& e) {
                        state->found.words = std::string("The search ended: ") + e.what();
                    }
                    state->done = true;
                });
        }
    }
    if (const std::string batches = view::BatchesAnEpochText(settings_, Facts()); !batches.empty()) {
        ImGui::SameLine();
        ImGui::TextColored(t.text_dim, "%s", batches.c_str());
    }
    if (!size_search_) return;
    SizeSearch& search = *size_search_;
    ImGui::Indent();
    if (!search.unavailable.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.warning, "%s", search.unavailable.c_str());
        ImGui::PopTextWrapPos();
    } else if (!search.done) {
        const int trying = search.trying;
        ImGui::AlignTextToFramePadding();
        if (trying > 0) ImGui::TextColored(t.running, "Trying %d rows with real steps of this graph...", trying);
        else ImGui::TextColored(t.running, "Preparing the graph and its data...");
        ImGui::SameLine();
        if (ui::LinkButton("Stop")) search.stop = true;
    } else {
        if (!search.taken) {
            search.taken = true;
            if (search.found.batch_size > 0) settings_.Set("batch_size", search.found.batch_size);
        }
        ImGui::PushTextWrapPos(0.0f);
        if (search.found.batch_size > 0)
            ImGui::TextColored(t.success, "%s It was %d.", search.found.words.c_str(), search.before);
        else
            ImGui::TextColored(t.warning, "%s", search.found.words.empty() ? "No size was found." : search.found.words.c_str());
        ImGui::PopTextWrapPos();
    }
    ImGui::Unindent();
}

void DataLoaderDialog::RenderTraining() {
    const auto& t = ui::CurrentTokens();
    Whole("Epochs", "epochs", 1, 100000, nullptr);
    Field("Stop after");
    data_loader_ui::StopAfterEditor(settings_);
    ImGui::SameLine();
    const std::string also = view::AlsoStopsAfter(settings_);
    ImGui::TextDisabled("%s", also.empty() ? "or a number of steps, or minutes: whichever comes first" : also.c_str());
    Whole("Validate every", "validation_freq", 1, 100000, "epoch (the last one always validates)");
    RenderBatchSize();
    {
        const char* const values[] = {"all", "share", "one_batch"};
        const char* const words[] = {"All", "A share", "One batch"};
        const std::string now = settings_.Text(keys::kRowsToUse);
        int choice = static_cast<int>(std::find(std::begin(values), std::end(values), now) - std::begin(values));
        const Row row(*this, "Rows to use", keys::kRowsToUse,
                      choice == 1   ? "of the Train rows, the same ones every epoch"
                      : choice == 2 ? "again and again, to see that the model can learn at all"
                                    : "or a share, for a quick try; or one batch only, to see that the model can learn at all");
        ImGui::SetNextItemWidth(130.0f);
        if (ImGui::Combo("##rows", &choice, words, 3)) settings_.Set(keys::kRowsToUse, values[choice]);
        if (choice == 1) {
            double share = settings_.Number(keys::kRowsShare);
            ui::NumberFieldOptions options;
            options.min = 0.0001;
            options.max = 1.0;
            options.step = 0.05;
            options.format = "%.4g";
            options.hint = "0.1 is one row in ten";
            ImGui::SameLine();
            if (ui::NumberField("##share", &share, options)) settings_.Set(keys::kRowsShare, share);
        }
    }
    Whole("Batches an epoch", keys::kBatchesPerEpoch, 0, 100000000, "all, or fewer for a quick try on a large set", "all");
    Whole("Batch size to validate", keys::kValidationBatchSize, 0, 100000, "no gradients are kept there, so more rows fit", "same");
    Whole("Seed", "seed", 0, INT_MAX, "batch order, balancing, augmentation");
    Whole("Model seed", "model_seed", -1, INT_MAX, "weights and dropout; -1 draws one and records it");
    if (settings_.Int("model_seed") < -1) ImGui::TextColored(t.error, "The model seed must be -1 or nonnegative.");
    Tick("Shuffle every epoch", "shuffle");
    Tick("Drop the last short batch", "drop_last");
    ImGui::Spacing();
    ImGui::TextColored(t.text_faint, "Generation previews have their own tab; logging, workers and pin memory are under Advanced.");
}

// --- Batches, Balance, Advanced -------------------------------------------

void DataLoaderDialog::RenderBatches() {
    namespace contract = cyxwiz::training_contract;
    Whole("Accumulate gradients", contract::kGradientAccumulationStepsKey, contract::kGradientAccumulationStepsMinimum,
          contract::kGradientAccumulationStepsMaximum, "batches per optimizer step (one more at each epoch's end)");
    Whole("Prefetch", "prefetch_factor", 0, 64,
          settings_.Int("prefetch_factor") > 0 ? "batches queued ahead" : "0 = no queue ahead");
    {
        const Row row(*this, "Count by", keys::kBatchBy, "or total length: a batch holds so many seconds or tokens");
        const char* const words[] = {"Rows", "Length"};
        int choice = settings_.Text(keys::kBatchBy) == "length" ? 1 : 0;
        ImGui::SetNextItemWidth(130.0f);
        if (ImGui::Combo("##by", &choice, words, 2)) settings_.Set(keys::kBatchBy, choice == 1 ? "length" : "rows");
    }
    {
        const Row row(*this, "Length of a batch", keys::kBatchLength, "rows x the longest of them; never more rows than Batch size");
        double length = settings_.Number(keys::kBatchLength);
        ui::NumberFieldOptions options;
        options.min = 0.0;
        options.max = 1e9;
        options.format = "%.6g";
        options.width = 100.0f;
        options.hint = "Seconds of sound, or tokens of text";
        if (ui::NumberField("##length", &length, options)) settings_.Set(keys::kBatchLength, length);
    }
    const std::string similar = view::SimilarLengthsText(filler_[0], filler_[1]);
    Tick("Similar lengths together", keys::kSimilarLengths, similar.c_str());
    Whole("Rows per class", keys::kRowsPerClass, 0, 100000, "for losses that compare rows of a class: so many of each class in a batch",
          "any");
    Whole("Views of a row", keys::kViewsPerRow, 1, 64,
          "2 = each row twice in a batch, changed differently by the random steps; for learning without labels");
}

void DataLoaderDialog::RenderBalance() {
    {
        const Row row(*this, "", "balance_classes");
        bool on = settings_.On("balance_classes");
        if (ImGui::Checkbox("Balance training classes", &on)) view::ChooseBalanceMode(settings_, on ? "oversample" : "none");
    }
    ImGui::TextDisabled("Training batches only; validation and test keep their distribution.");
    {
        const char* const values[] = {"none", "oversample", "undersample", "weighted_sampler"};
        const char* const words[] = {"None", "Oversample minority", "Undersample majority", "Weighted sampler"};
        const Row row(*this, "Mode", "balance_mode");
        const std::string now = view::BalanceMode(settings_);
        int choice = static_cast<int>(std::find(std::begin(values), std::end(values), now) - std::begin(values));
        ImGui::SetNextItemWidth(200.0f);
        if (ImGui::Combo("##mode", &choice, words, 4)) view::ChooseBalanceMode(settings_, values[choice]);
    }
    {
        const char* const values[] = {"max", "median", "min"};
        const char* const words[] = {"max", "median", "min", "custom number"};
        const Row row(*this, "Target per class", "balance_target");
        const std::string now = settings_.Text("balance_target");
        int rows = 0;
        const bool number = !now.empty() && now.find_first_not_of("0123456789") == std::string::npos;
        int choice = number ? 3 : static_cast<int>(std::find(std::begin(values), std::end(values), now) - std::begin(values)) % 3;
        if (number) rows = settings_.Int("balance_target");
        ImGui::SetNextItemWidth(200.0f);
        if (ImGui::Combo("##target", &choice, words, 4)) {
            if (choice < 3) settings_.Set("balance_target", values[choice]);
            else if (!number) settings_.Set("balance_target", 1);
        }
        if (number) {
            ImGui::SameLine();
            if (ui::NumberField("##rows", &rows, 1, INT_MAX, 1, 80.0f, "Rows of each class in an epoch")) settings_.Set("balance_target", rows);
        }
    }
    Whole("Balance seed", "balance_seed", 0, INT_MAX, nullptr);
    ImGui::Spacing();
    {
        const Row row(*this, "Weight column", keys::kWeightColumn, "a number column says how often a row is drawn");
        const std::string now = settings_.Text(keys::kWeightColumn);
        const auto& columns = Facts().number_columns;
        const bool there = now.empty() || !Facts().loaded || std::find(columns.begin(), columns.end(), now) != columns.end();
        const std::string shown = now.empty() ? "None" : there ? now : now + " (not in the data)";
        ImGui::SetNextItemWidth(200.0f);
        if (ImGui::BeginCombo("##weight", shown.c_str())) {
            if (ImGui::Selectable("None", now.empty())) settings_.Set(keys::kWeightColumn, "");
            for (size_t i = 0; i < columns.size(); ++i) {
                ImGui::PushID(static_cast<int>(i));
                if (ImGui::Selectable(columns[i].c_str(), columns[i] == now)) settings_.Set(keys::kWeightColumn, columns[i]);
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
    }
}

void DataLoaderDialog::RenderAdvanced() {
    const auto& t = ui::CurrentTokens();
    const int workers = settings_.Int("num_workers");
    const auto& pins = pins_.Pins();
    const bool files = (Facts().loaded && !Facts().table) ||
                       std::any_of(pins.begin(), pins.end(), [](const cyxwiz::DataPin& pin) { return pin.type == cyxwiz::kPictureType || pin.type == cyxwiz::kSoundType; });
    Whole("Worker threads", "num_workers", 0, 64,
          files         ? "threads that read the files when they are prepared; 0 = every CPU core"
          : workers > 1 ? "CPU column conversion"
                        : "Inline conversion (0 or 1); more = converted on several CPU threads");
    ui::Tooltip(files ? "Pictures and sounds are read once and kept. Prefetch makes their batches ahead with any number of worker threads."
                      : "Arrow and Parquet split numeric feature columns across CPU threads.\n"
                        "0 or 1 converts inline. Prefetch can still run in the background.");
    const bool asked = settings_.On("pin_memory");
    Field("Pin memory");
    ImGui::TextColored(asked ? t.warning : t.text_dim, "%s",
                       asked ? "not supported on this device (this graph asks for it; ignored)" : "not supported on this device");
    Whole("Report every", "log_interval", 0, 100000,
          "batches between loss and metric reads (a NaN loss stops at the next); 0 = first and last");
    Field("Waited for data");
    ImGui::TextUnformatted(waited_for_data_.empty() ? "-" : waited_for_data_.c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("the share of the time the model waited in the last run; from 10 %% on, the Training Dashboard says what helps");
}

// --- The window -----------------------------------------------------------

void DataLoaderDialog::RenderContent() {
    const auto& t = ui::CurrentTokens();
    if (!node_) {
        ImGui::TextUnformatted("This Data Loader is no longer in the graph.");
        return;
    }
    Follow();
    if (!ImGui::BeginTabBar("##data_loader_tabs", ImGuiTabBarFlags_DrawSelectedOverline)) return;
    const auto tab = [&](const char* label, void (DataLoaderDialog::*render)()) {
        if (!ImGui::BeginTabItem(label)) return;
        ImGui::Spacing();
        reason_said_.clear();
        (this->*render)();
        ImGui::EndTabItem();
    };
    tab("Pins", &DataLoaderDialog::RenderPins);
    tab("See a batch", &DataLoaderDialog::RenderBatch);
    tab("Training", &DataLoaderDialog::RenderTraining);
    tab("Batches", &DataLoaderDialog::RenderBatches);
    tab("Balance", &DataLoaderDialog::RenderBalance);
    tab("Checkpoints", &DataLoaderDialog::RenderCheckpoints);
    if (ImGui::BeginTabItem("Generation")) {
        ImGui::Spacing();
        // The dataset is read once per dialog: Properties sets the editor after construction.
        if (!generation_dataset_resolved_ && node_editor_) {
            generation_dataset_ = ResolveGenerationTabDataset(node_editor_, node_->id);
            generation_dataset_resolved_ = true;
        }
        if (generation_tab_.Render(generation_dataset_, node_editor_, node_)) {
            std::map<std::string, std::string> now;
            generation_tab_.Store(now);
            generation_changed_ = now != generation_loaded_;
        }
        ImGui::EndTabItem();
    }
    tab("Advanced", &DataLoaderDialog::RenderAdvanced);
    ImGui::EndTabBar();

    apply_problem_ = pins_.Changed() ? cyxwiz::PinsProblem(pins_.Pins()) : std::string();
    has_changes_ = settings_.Changed() || pins_.Changed() || generation_changed_;
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    if (const std::string conflict = view::Conflict(settings_); !conflict.empty()) ImGui::TextColored(t.warning, "%s", conflict.c_str());
    for (const std::string& link : removed_links_) ImGui::TextColored(t.warning, "%s", link.c_str());
    ImGui::TextColored(t.text_faint, "This node reads the Data Split's partitions and is the one place batching is "
                                     "set: a batch size on the optimizer is ignored (a warning says so at training "
                                     "start).");
    ImGui::PopTextWrapPos();
}

}  // namespace gui
