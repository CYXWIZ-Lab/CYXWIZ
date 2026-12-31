#include "folds_view.h"

#include "../../core/file_dialogs.h"
#include "../../core/project_manager.h"
#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_fonts.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../variables_view.h"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <filesystem>
#include <fstream>

namespace cyxwiz {

namespace {

void Wrapped(const ImVec4& colour, const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

void Label(const char* text) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", text);
    ImGui::SameLine();
}

// A table that may be wider than the panel: it scrolls sideways (the Repeat
// and Fold columns stay in view) and is as tall as its rows, so no column is
// ever cut off at a narrow width.
constexpr ImGuiTableFlags kWideTable = ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_ScrollX;

ImVec2 WideTableSize(size_t body_rows) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const float row = ImGui::GetTextLineHeight() + 2.0f * style.CellPadding.y;
    return ImVec2(0.0f, static_cast<float>(body_rows + 1) * row + style.ScrollbarSize + 2.0f * style.CellPadding.y);
}

}  // namespace

FoldsView::FoldsView(Mode mode) : mode_(mode) {}

bool FoldsView::IsRunning() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return running_;
}

void FoldsView::Started() {
    std::lock_guard<std::mutex> lock(mutex_);
    running_ = true;
    started_ = std::chrono::steady_clock::now();
    fold_clock_ = {};
    progress_ = {};
    live_.clear();
    note_.clear();
    added_node_ = AddedNode::None;
    // A new run: the card belonged to the last one.
    run_fingerprint_.clear();
    run_fingerprint_with_node_.clear();
    add_on_run_graph_ = false;
    all_rows_ = AllRowsState::Closed;
    all_rows_line_.clear();
}

void FoldsView::RunFingerprint(std::string fingerprint) {
    std::lock_guard<std::mutex> lock(mutex_);
    run_fingerprint_ = std::move(fingerprint);
    run_fingerprint_with_node_.clear();
    add_on_run_graph_ = false;
}

void FoldsView::AllRowsStarted(int64_t train_rows, int64_t test_rows, int epochs) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (all_rows_ != AllRowsState::Starting) return;  // closed, or a new run meanwhile
    all_rows_ = AllRowsState::Started;
    all_rows_line_ = outcome_ ? folds_view::AllRowsStartedLine(*outcome_, train_rows, test_rows, epochs) : std::string();
    all_rows_failed_ = false;
}

void FoldsView::AllRowsNotStarted(const std::string& why) {
    std::lock_guard<std::mutex> lock(mutex_);
    all_rows_ = AllRowsState::Ended;
    all_rows_line_ = why;
    all_rows_failed_ = true;
}

void FoldsView::AllRowsFitted(const AllRowsFit& fit) {
    const folds_view::AllRowsFitLine line = folds_view::AllRowsFittedLine(fit);
    std::lock_guard<std::mutex> lock(mutex_);
    all_rows_ = AllRowsState::Ended;
    all_rows_line_ = line.text;
    all_rows_failed_ = line.failed;
}

void FoldsView::Progress(const CrossValidationProgress& progress) {
    std::lock_guard<std::mutex> lock(mutex_);
    progress_ = progress;
    fold_clock_.Progress(progress, std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count());
}

void FoldsView::FoldDone(const CrossValidationRun& done) {
    std::lock_guard<std::mutex> lock(mutex_);
    live_.push_back(done);
}

void FoldsView::Finished(CrossValidationOutcome outcome) {
    LastRun last{folds_view::FinishedRun(outcome, mode_ == Mode::LearningCurve), ClockNow(),
                 std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
                     .count()};
    std::lock_guard<std::mutex> lock(mutex_);
    running_ = false;
    outcome_ = std::move(outcome);
    last_run_ = std::move(last);
    ++outcome_version_;
}

std::optional<FoldsView::LastRun> FoldsView::LastFinished() const {
    const std::string open_graph = graph_identity ? graph_identity() : std::string();
    std::lock_guard<std::mutex> lock(mutex_);
    if (!folds_view::OutcomeBelongs(run_graph_, open_graph)) return std::nullopt;
    return last_run_;
}

void FoldsView::DropOtherGraphsOutcome() {
    if (running_ || !graph_identity || (!outcome_ && !last_run_)) return;
    if (folds_view::OutcomeBelongs(run_graph_, graph_identity())) return;
    outcome_.reset();
    last_run_.reset();
    live_.clear();
    note_.clear();
    added_node_ = AddedNode::None;
    run_graph_.clear();
    run_fingerprint_.clear();
    run_fingerprint_with_node_.clear();
    add_on_run_graph_ = false;
    all_rows_ = AllRowsState::Closed;
    all_rows_line_.clear();
    ++outcome_version_;
}

CrossValidationSettings FoldsView::Settings() {
    CrossValidationSettings s;
    s.folds = folds_;
    s.seed = static_cast<uint32_t>(std::max(seed_, 0));
    if (mode_ == Mode::LearningCurve) {
        folds_view::ParseShares(shares_text_, s.train_shares, shares_error_);
        return s;
    }
    s.repeats = repeats_;
    s.stratified = stratified_ == 0;
    // A fitted model (a model step before the Data Split of a graph that
    // trains nothing) has no epochs to pick, and its control is not shown: the
    // default (auto: none for such a graph) runs, and is what Add to the
    // graph writes, so a loss added later keeps the default.
    s.validation_part = target_.fitted || validation_part_ < 0 ? ValidationPart::ByTarget
                        : validation_part_ == 0                ? ValidationPart::On
                                                               : ValidationPart::Off;
    // Only a C-index is scored inside strata; the picker shows for it alone.
    if (target_.kind == CrossValidationTarget::TimeToEvent) s.strata_column = strata_;
    return s;
}

void FoldsView::Render() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        DropOtherGraphsOutcome();
        RenderLocked();
    }
    // Run and Cancel call into MainWindow, which reports back into this view:
    // after the lock is let go.
    if (pending_run_) {
        const CrossValidationSettings settings = *pending_run_;
        pending_run_.reset();
        {
            // The run (or the reason it cannot start) belongs to the graph open now.
            const std::string open_graph = graph_identity ? graph_identity() : std::string();
            std::lock_guard<std::mutex> lock(mutex_);
            run_graph_ = open_graph;
        }
        if (run) run(settings);
    }
    if (pending_cancel_) {
        pending_cancel_ = false;
        if (cancel) cancel();
    }
    // Train on all rows: MainWindow may say at once that it did not start
    // (AllRowsNotStarted); otherwise the card waits in Starting (the spinner)
    // until the training really started (AllRowsStarted) or stopped.
    if (pending_all_rows_) {
        const AllRowsRequest request = *pending_all_rows_;
        pending_all_rows_.reset();
        const std::string refused = train_all_rows ? train_all_rows(request) : all_rows_card_.unavailable;
        std::lock_guard<std::mutex> lock(mutex_);
        if (all_rows_ == AllRowsState::Starting) {
            if (!refused.empty()) {
                all_rows_ = AllRowsState::Ended;
                all_rows_line_ = refused;
                all_rows_failed_ = true;
            } else if (all_rows_card_.fitted) {
                all_rows_ = AllRowsState::Fitting;
                all_rows_line_.clear();
            }
        }
    }
    if (pending_all_rows_cancel_) {
        pending_all_rows_cancel_ = false;
        if (cancel_all_rows) cancel_all_rows();
    }
    if (pending_dashboard_) {
        pending_dashboard_ = false;
        if (open_dashboard) open_dashboard();
    }
}

void FoldsView::RenderLocked() {
    const ui::Tokens& t = ui::CurrentTokens();
    // A graph that trains nothing: its model steps are fitted per fold
    // (target_ is the open graph's, read by the settings row each frame).
    Wrapped(t.text_dim, mode_ == Mode::CrossValidation && target_.fitted ? folds_view::FittedFoldsSentence(*target_.fitted)
                        : mode_ == Mode::CrossValidation
                            ? "Trains the open graph once per fold with fresh weights, each time on the other folds, and scores "
                              "the fold it did not see. Epochs, batch size, optimiser and device come from the graph; the "
                              "graph's own test rows stay out."
                            : "Trains the open graph on shares of each fold's training rows and scores those rows and the fold, "
                              "to show whether more rows would help. Loss and accuracy per epoch of a run are in the Training "
                              "Dashboard.");
    RenderSettings(running_);
    if (running_) {
        RenderRunning();
    } else if (outcome_) {
        const CrossValidationOutcome& o = *outcome_;
        if (o.cancelled) {
            Wrapped(t.text_dim, "Cancelled; nothing was kept. Run starts again.");
        } else if (!o.ok) {
            Wrapped(t.error, "Could not finish: " + o.error);
        } else if (mode_ == Mode::CrossValidation) {
            RenderAllRows();
            RenderCrossValidation(o);
        } else {
            RenderLearningCurve(o);
        }
    }
    if (!note_.empty()) Wrapped(note_failed_ ? t.error : t.success, note_);
    ImGui::Spacing();
    // A graph that trains nothing runs its data steps, not a training.
    Wrapped(t.text_faint, target_.fitted
                              ? "Runs the graph's data steps once per fold; the model in use, its checkpoints and the "
                                "Training Dashboard stay as they are. It waits while Train runs."
                              : "Trains on the selected device; the trained model in use, its checkpoints and the Training "
                                "Dashboard stay as they are. It waits while Train runs.");
}

void FoldsView::RenderSettings(bool running) {
    const ui::Tokens& t = ui::CurrentTokens();
    target_ = graph_target ? graph_target() : folds_view::GraphTarget{};
    const bool time_to_event = target_.kind == CrossValidationTarget::TimeToEvent;
    // The graph's node holds the settings when it has one.
    const std::optional<GraphNode> node = graph_node ? graph_node() : std::nullopt;
    // The "Added ..." word stays while its node is in the graph.
    if (added_node_ == AddedNode::Waiting && node) {
        added_node_ = AddedNode::Seen;
        // The node hands the rows on as they are: the run also stands for
        // the graph with it (Train on all rows needs no new run).
        if (add_on_run_graph_ && graph_fingerprint) run_fingerprint_with_node_ = graph_fingerprint();
        add_on_run_graph_ = false;
    }
    if (added_node_ == AddedNode::Seen && !node) {
        note_.clear();
        added_node_ = AddedNode::None;
    }
    if (node) {
        const std::string line = folds_view::NodeSettingsLine(node->name, node->settings, target_, mode_ == Mode::LearningCurve);
        Wrapped(node->error.empty() ? t.text : t.error, node->error.empty() ? line : "The graph's node \"" + node->name + "\": " + node->error);
        ImGui::Spacing();
        const std::string blocker = running ? std::string("It is running") : run_blocker ? run_blocker() : std::string();
        const std::string why = !blocker.empty()       ? blocker
                                : !node->error.empty() ? node->error
                                                       : folds_view::FoldSettingsBlocker(target_, node->settings);
        if (ui::PrimaryButton(outcome_ && !running ? "Run again" : "Run", why.empty() && run, why.c_str()) || (run_requested_ && why.empty()))
            pending_run_ = node->settings;
        run_requested_ = false;
        if (running && cancel) {
            ImGui::SameLine();
            if (ui::SecondaryButton("Cancel")) pending_cancel_ = true;
        }
        if (outcome_ && outcome_->ok && !running) {
            ImGui::SameLine();
            if (ui::SecondaryButton("Export CSV...", true, nullptr, ui::ButtonSize::Small)) Export();
            RenderAllRowsButton();
        }
        ImGui::Spacing();
        return;
    }
    ui::FlowRow row;
    const float field = ui::ButtonWidth("+", ui::ButtonSize::Small) * 2.0f + 60.0f;
    row.Next(ImGui::CalcTextSize("Folds").x + field);
    Label("Folds");
    ui::NumberField("##folds", &folds_, 2, 20, 1, 40.0f, "Folds, 2 to 20");
    if (mode_ == Mode::CrossValidation) {
        row.Next(ImGui::CalcTextSize("Repeats").x + field);
        Label("Repeats");
        ui::NumberField("##repeats", &repeats_, 1, kMaxCrossValidationRepeats, 1, 40.0f,
                        "Repeats, 1 to 10: each draws new folds and trains every fold again");
        // Numbers have no shares to keep.
        if (target_.kind != CrossValidationTarget::Numbers) {
            static const char* const kShares[] = {"Yes", "No"};
            const char* label = time_to_event ? "Keep event shares" : "Keep class shares";
            row.Next(ImGui::CalcTextSize(label).x + ui::SegmentedControlWidth(kShares, 2) + 16.0f);
            Label(label);
            ui::SegmentedControl("##stratified", kShares, 2, &stratified_);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%s", time_to_event
                                            ? "Each fold keeps the table's share of events (stratified by the event column). In a "
                                              "graph that fits a model step and whose data steps make that column, by the Data "
                                              "Input's own Event column; with none, the folds are not stratified"
                                        : target_.fitted
                                            ? "Classes: each fold keeps the table's class shares (stratified by the model's target "
                                              "column). When the data steps make that column, by the Data Input's own Label column; "
                                              "with none, the folds are not stratified"
                                            : "Classes: each fold keeps the table's class shares (stratified)");
        }
        // The validation part: on by default for time to event (owner D6). A
        // fitted model has no epochs to pick, so none.
        if (!target_.fitted) {
            const std::string share = target_.validation_share > 0.0
                                          ? std::to_string(static_cast<int>(std::lround(target_.validation_share * 100.0))) + "%"
                                          : std::string("On");
            const char* const parts[] = {share.c_str(), "Off"};
            int part = validation_part_ >= 0 ? validation_part_ : UsesValidationPart(ValidationPart::ByTarget, target_.kind) ? 0 : 1;
            row.Next(ImGui::CalcTextSize("Validation part").x + ui::SegmentedControlWidth(parts, 2) + 16.0f);
            Label("Validation part");
            if (ui::SegmentedControl("##validation_part", parts, 2, &part)) validation_part_ = part;
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip(time_to_event
                                      ? "Each fold keeps part of its training rows to pick the best epoch by its C-index (and "
                                        "stop early as the graph does); the fold is scored with that epoch. It takes %s of the "
                                        "fold's training rows: the Data Split's validation share of its training and "
                                        "validation rows"
                                      : "Each fold keeps part of its training rows to pick the best epoch by its loss (and stop "
                                        "early as the graph does); the fold is scored with that epoch. It takes %s of the "
                                        "fold's training rows: the Data Split's validation share of its training and "
                                        "validation rows",
                                  share.c_str());
        }
        if (time_to_event) {
            // The strata the C-index is scored inside: the Cox Loss's until chosen.
            const std::string current = strata_.value_or(target_.loss_strata_column);
            const std::string shown = current.empty() ? std::string("None") : current;
            row.Next(ImGui::CalcTextSize("Strata column").x + 150.0f);
            Label("Strata column");
            ImGui::SetNextItemWidth(140.0f);
            if (ImGui::BeginCombo("##strata", shown.c_str())) {
                if (ImGui::Selectable("None", current.empty())) strata_ = std::string();
                for (const auto& column : target_.columns)
                    if (ImGui::Selectable(column.c_str(), column == current)) strata_ = column;
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Scores are also given per value of this column%s; None: one score per fold. The list holds "
                                  "the Data Input's columns once its rows are loaded, or the columns of the data steps' table once "
                                  "the steps have run (until a step or the Data Split is changed, or a later run of them fails)",
                                  target_.loss_strata_column.empty() ? "" : " (it starts at the Cox Loss's)");
        }
    }
    row.Next(ImGui::CalcTextSize("Seed").x + 90.0f);
    Label("Seed");
    ui::NumberField("##seed", &seed_, 0, 999999, 0, 70.0f, "Draws the folds (and the learning curve's subsets)");
    if (mode_ == Mode::LearningCurve) {
        row.Next(ImGui::CalcTextSize("Training rows").x + 230.0f);
        Label("Training rows");
        ImGui::SetNextItemWidth(220.0f);
        if (ImGui::InputText("##shares", shares_text_, sizeof(shares_text_))) {
            std::vector<double> shares;
            shares_error_.clear();
            folds_view::ParseShares(shares_text_, shares, shares_error_);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Shares of each fold's training rows, e.g. 10%%, 25%%, 50%%, 100%%");
    }
    ImGui::Spacing();
    const std::string blocker = running ? std::string("It is running") : run_blocker ? run_blocker() : std::string();
    const std::string why = !blocker.empty()        ? blocker
                            : !shares_error_.empty() ? shares_error_
                                                     : folds_view::FoldSettingsBlocker(target_, Settings());
    if (ui::PrimaryButton(outcome_ && !running ? "Run again" : "Run", why.empty() && run, why.c_str()) || (run_requested_ && why.empty())) {
        CrossValidationSettings settings = Settings();
        if (shares_error_.empty() && run) pending_run_ = settings;
    }
    run_requested_ = false;
    if (!running && add_to_graph) {
        ImGui::SameLine();
        if (ui::SecondaryButton("Add to the graph", shares_error_.empty(), shares_error_.c_str(), ui::ButtonSize::Small)) {
            note_ = add_to_graph(Settings());
            note_failed_ = note_.rfind("Added", 0) != 0;
            added_node_ = note_failed_ ? AddedNode::None : AddedNode::Waiting;
            add_on_run_graph_ = !note_failed_ && graph_fingerprint && !run_fingerprint_.empty() &&
                                graph_fingerprint() == run_fingerprint_;
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("A %s node with these settings after the Data Input: the graph keeps them, and its second "
                              "output is the last run's table",
                              mode_ == Mode::CrossValidation ? "Cross-Validation" : "Learning Curves");
    }
    if (running && cancel) {
        ImGui::SameLine();
        if (ui::SecondaryButton("Cancel")) pending_cancel_ = true;
    }
    if (outcome_ && outcome_->ok && !running) {
        ImGui::SameLine();
        if (ui::SecondaryButton("Export CSV...", true, nullptr, ui::ButtonSize::Small)) Export();
        RenderAllRowsButton();
    }
    if (!shares_error_.empty() && mode_ == Mode::LearningCurve) Wrapped(t.error, shares_error_);
    ImGui::Spacing();
}

std::string FoldsView::AllRowsWhy() {
    // The graph's model as it is now against the one the run trained.
    const bool changed = graph_fingerprint && folds_view::GraphChangedSinceRun(graph_fingerprint(), run_fingerprint_,
                                                                               run_fingerprint_with_node_);
    if (!outcome_) return all_rows_card_.unavailable;
    return folds_view::AllRowsBlocker(*outcome_, changed, run_blocker ? run_blocker() : std::string(),
                                      all_rows_ == AllRowsState::Fitting);
}

void FoldsView::RenderAllRowsButton() {
    if (mode_ != Mode::CrossValidation || !train_all_rows || !outcome_) return;
    if (all_rows_card_version_ != outcome_version_) {
        all_rows_card_version_ = outcome_version_;
        all_rows_card_ = folds_view::BuildAllRowsCard(*outcome_);
    }
    const std::string why = AllRowsWhy();
    ImGui::SameLine();
    if (ui::SecondaryButton(all_rows_card_.button.c_str(), why.empty(), why.c_str(), ui::ButtonSize::Small)) {
        all_rows_ = AllRowsState::Open;
        all_rows_epochs_ = all_rows_card_.epochs;
        all_rows_line_.clear();
    }
    if (why.empty() && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", all_rows_card_.button_hint.c_str());
}

void FoldsView::RenderAllRows() {
    if (all_rows_ == AllRowsState::Closed || all_rows_card_version_ != outcome_version_) return;
    const ui::Tokens& t = ui::CurrentTokens();
    const folds_view::AllRowsCard& card = all_rows_card_;
    // A tinted card inside the view, no wider than a comfortable line.
    ui::BeginCard("##all_rows", false, std::min(720.0f, ImGui::GetContentRegionAvail().x));
    ui::CardHeader(card.title.c_str());
    Wrapped(t.text, card.paragraph);
    ImGui::Spacing();
    const bool editable = all_rows_ == AllRowsState::Open;
    if (ImGui::BeginTable("##all_rows_facts", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_NoSavedSettings)) {
        float key_width = 0.0f;
        for (const std::string* key : {&card.epochs_key, &card.rows_key, &card.settings_key})
            key_width = std::max(key_width, ImGui::CalcTextSize(key->c_str()).x);
        ImGui::TableSetupColumn("key", ImGuiTableColumnFlags_WidthFixed, key_width + 12.0f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        const auto key = [&t](const std::string& text) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(t.text_dim, "%s", text.c_str());
            ImGui::TableNextColumn();
        };
        // A graph that trains nothing has no epochs and no training settings.
        if (!card.fitted) {
            key(card.epochs_key);
            if (editable) {
                ui::NumberField("##all_rows_epochs", &all_rows_epochs_, 1, 100000, 1, 60.0f, card.epochs_hint.c_str());
            } else {
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted(std::to_string(all_rows_epochs_).c_str());
            }
            ImGui::SameLine();
            ImGui::AlignTextToFramePadding();
            Wrapped(t.text_dim, card.epochs_note);
        }
        key(card.rows_key);
        Wrapped(t.text, card.rows);
        if (!card.fitted) {
            key(card.settings_key);
            Wrapped(t.text, card.settings);
        }
        ImGui::EndTable();
    }
    ImGui::Spacing();
    Wrapped(t.warning, card.warning);
    ImGui::Spacing();
    if (all_rows_ == AllRowsState::Open) {
        const std::string why = AllRowsWhy();
        if (ui::PrimaryButton(card.action.c_str(), why.empty(), why.c_str())) {
            all_rows_ = AllRowsState::Starting;
            pending_all_rows_ = AllRowsRequest{all_rows_epochs_, outcome_ ? outcome_->strata_column : std::string()};
        }
        if (why.empty() && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", card.action_hint.c_str());
        ImGui::SameLine();
        if (ui::SecondaryButton(card.cancel.c_str(), true, nullptr, ui::ButtonSize::Regular))
            all_rows_ = AllRowsState::Closed;
    } else if (all_rows_ == AllRowsState::Starting || all_rows_ == AllRowsState::Fitting) {
        // The spinner until it started (or the fit ended), with its Cancel.
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.accent_text, ICON_FA_SPINNER " %s", card.busy.c_str());
        ImGui::SameLine();
        if (ui::SecondaryButton(card.cancel.c_str(), static_cast<bool>(cancel_all_rows), card.unavailable.c_str(),
                                ui::ButtonSize::Regular))
            pending_all_rows_cancel_ = true;
    } else {
        Wrapped(all_rows_failed_ ? t.error : t.success, all_rows_line_);
        if (all_rows_ == AllRowsState::Started) {
            if (ui::SecondaryButton(card.open_dashboard.c_str(), static_cast<bool>(open_dashboard),
                                    card.unavailable.c_str(), ui::ButtonSize::Regular))
                pending_dashboard_ = true;
            ImGui::SameLine();
        }
        if (ui::SecondaryButton(card.close.c_str(), true, nullptr, ui::ButtonSize::Regular))
            all_rows_ = AllRowsState::Closed;
    }
    ui::EndCard();
}

void FoldsView::RenderRunning() {
    const ui::Tokens& t = ui::CurrentTokens();
    const double elapsed =
        fold_clock_.InFolds(std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count());
    if (progress_.runs == 0) {
        // A graph that trains nothing is not compiled: its data loads, then
        // its folds are planned.
        ImGui::TextColored(t.text_dim, "%s",
                           target_.fitted ? ICON_FA_SPINNER " Loading the graph's data and planning the folds..."
                                          : ICON_FA_SPINNER " Compiling the graph and preparing its data...");
        return;
    }
    ImGui::TextColored(t.accent_text, ICON_FA_SPINNER " %s", folds_view::ProgressLine(progress_, elapsed, live_).c_str());
    const float done = (static_cast<float>(progress_.run - 1) +
                        (progress_.epochs > 0 ? static_cast<float>(progress_.epoch) / static_cast<float>(progress_.epochs) : 0.0f)) /
                       static_cast<float>(std::max(1, progress_.runs));
    ImGui::PushStyleColor(ImGuiCol_PlotHistogram, t.accent_text);
    ImGui::ProgressBar(std::clamp(done, 0.0f, 1.0f), ImVec2(-FLT_MIN, 0.0f), "");
    ImGui::PopStyleColor();
    if (live_.empty()) return;
    const folds_view::LiveTable live = folds_view::BuildLiveTable(live_, progress_, mode_ == Mode::LearningCurve);
    if (ImGui::BeginTable("##live", static_cast<int>(live.headers.size()), kWideTable, WideTableSize(live.rows.size()))) {
        ImGui::TableSetupScrollFreeze(live.frozen_columns, 0);
        for (const auto& h : live.headers) ImGui::TableSetupColumn(h.c_str());
        ImGui::TableHeadersRow();
        for (const auto& r : live.rows) {
            ImGui::TableNextRow();
            for (const auto& cell : r) {
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(cell.c_str());
            }
        }
        ImGui::EndTable();
    }
}

void FoldsView::RenderCrossValidation(const CrossValidationOutcome& o) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (drawn_version_ != outcome_version_ || drawn_filter_ != repeat_filter_) {
        if (drawn_version_ != outcome_version_) repeat_filter_ = 0;
        drawn_version_ = outcome_version_;
        drawn_filter_ = repeat_filter_;
        cv_ = folds_view::BuildCrossValidationView(o, single_test ? single_test() : std::nullopt, repeat_filter_);
    }
    {
        ui::FontScope heading(ui::Font::Heading);
        ImGui::TextUnformatted(cv_.headline.c_str());
    }
    ui::FlowRow chips;
    for (const auto& pill : cv_.pills) {
        chips.Next(ui::ChipWidth(pill.c_str()));
        ui::Chip(pill.c_str(), t.text_dim);
    }
    Wrapped(t.text, cv_.sentence);
    if (!cv_.rows_line.empty()) Wrapped(t.text_dim, cv_.rows_line);
    // M1: which repeat the table shows; its mean row follows.
    if (!cv_.filters.empty()) {
        std::vector<const char*> labels;
        for (const auto& f : cv_.filters) labels.push_back(f.c_str());
        Label("Show");
        int filter = cv_.filter;
        if (ui::SegmentedControl("##repeat_filter", labels.data(), static_cast<int>(labels.size()), &filter)) repeat_filter_ = filter;
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_faint, "The table's mean row follows this choice.");
    }
    ImGui::Spacing();
    const bool side = ImGui::GetContentRegionAvail().x > 760.0f;
    const ImGuiTableFlags split = ImGuiTableFlags_SizingStretchSame;
    if (side && !ImGui::BeginTable("##cv_split", 2, split)) return;
    if (side) ImGui::TableNextColumn();
    const float plot_h = 220.0f;
    if (!cv_.bars.empty() && ImPlot::BeginPlot("##fold_bars", ImVec2(-1, plot_h), ImPlotFlags_NoMenus | ImPlotFlags_NoLegend)) {
        // Every training's bar: those the filter leaves out dimmed, a fold
        // that stands apart in the warning colour.
        const double k = cv_.percent ? 100.0 : 1.0;
        std::vector<double> shown_x, shown_y, flagged_x, flagged_y, dim_x, dim_y, all;
        for (size_t i = 0; i < cv_.bars.size(); ++i) {
            const double x = static_cast<double>(i + 1), y = cv_.bars[i] * k;
            all.push_back(y);
            const bool in_filter = i >= cv_.bar_shown.size() || cv_.bar_shown[i];
            const bool flagged = i < cv_.bar_flagged.size() && cv_.bar_flagged[i];
            (in_filter ? (flagged ? flagged_x : shown_x) : dim_x).push_back(x);
            (in_filter ? (flagged ? flagged_y : shown_y) : dim_y).push_back(y);
        }
        const auto [lo, hi] = std::minmax_element(all.begin(), all.end());
        const double pad = std::max((*hi - *lo) * 0.6, cv_.percent ? 2.0 : std::abs(*hi) * 0.05 + 1e-9);
        ImPlot::SetupAxes(cv_.filters.empty() ? "fold" : "training",
                          cv_.percent ? (cv_.bars_label + " (%)").c_str() : cv_.bars_label.c_str());
        ImPlot::SetupAxisLimits(ImAxis_X1, 0.4, static_cast<double>(all.size()) + 0.6, ImPlotCond_Always);
        ImPlot::SetupAxisLimits(ImAxis_Y1, std::max(0.0, *lo - pad), cv_.percent ? std::min(100.0, *hi + pad * 0.5) : *hi + pad * 0.5,
                                ImPlotCond_Always);
        ImPlot::SetupAxisTicks(ImAxis_X1, 1.0, static_cast<double>(all.size()), static_cast<int>(all.size()));
        const auto bars = [](const char* id, const std::vector<double>& xs, const std::vector<double>& ys, const ImVec4& colour) {
            if (xs.empty()) return;
            ImPlot::SetNextFillStyle(colour);
            ImPlot::PlotBars(id, xs.data(), ys.data(), static_cast<int>(xs.size()), 0.6);
        };
        bars("##shown", shown_x, shown_y, ui::WithAlpha(t.series[0], 0.75f));
        bars("##flagged", flagged_x, flagged_y, ui::WithAlpha(t.warning, 0.85f));
        bars("##dimmed", dim_x, dim_y, ui::WithAlpha(t.series[0], 0.2f));
        const double mean = cv_.bars_mean * k;
        ImPlot::SetNextLineStyle(t.caution, 1.5f);
        ImPlot::PlotInfLines("mean", &mean, 1, ImPlotInfLinesFlags_Horizontal);
        ImPlot::EndPlot();
    }
    if (!cv_.filters.empty())
        ImGui::TextColored(t.text_faint, "Repeat 1, then repeat 2 and on, folds 1-%d each; the line is the mean of all.", o.folds);
    if (side) ImGui::TableNextColumn();
    if (ImGui::BeginTable("##folds", static_cast<int>(cv_.headers.size()), kWideTable, WideTableSize(cv_.rows.size() + 1))) {
        ImGui::TableSetupScrollFreeze(cv_.frozen_columns, 0);
        for (const auto& h : cv_.headers) ImGui::TableSetupColumn(h.c_str());
        ImGui::TableHeadersRow();
        const auto line = [&](const folds_view::FoldRow& r, bool total) {
            ImGui::TableNextRow();
            for (size_t i = 0; i < r.cells.size(); ++i) {
                ImGui::TableNextColumn();
                const bool watch = r.flagged && static_cast<int>(i) == cv_.watch_column;
                ImGui::TextColored(watch ? t.warning : total ? t.text_dim : t.text, "%s", r.cells[i].c_str());
            }
        };
        for (const auto& r : cv_.rows) line(r, false);
        line(cv_.mean, true);
        ImGui::EndTable();
    }
    if (!cv_.note.empty()) Wrapped(t.caution, cv_.note);
    if (side) ImGui::EndTable();
}

void FoldsView::RenderLearningCurve(const CrossValidationOutcome& o) {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto scores = folds_view::CurveScores(o.kind);
    score_ = std::clamp(score_, 0, static_cast<int>(scores.size()) - 1);
    Label("Score");
    ImGui::SetNextItemWidth(140.0f);
    if (ImGui::BeginCombo("##score", folds_view::CurveScoreName(scores[static_cast<size_t>(score_)]))) {
        for (int i = 0; i < static_cast<int>(scores.size()); ++i)
            if (ImGui::Selectable(folds_view::CurveScoreName(scores[static_cast<size_t>(i)]), i == score_)) score_ = i;
        ImGui::EndCombo();
    }
    if (drawn_version_ != outcome_version_ || drawn_score_ != score_) {
        drawn_version_ = outcome_version_;
        drawn_score_ = score_;
        curve_ = folds_view::BuildLearningCurveView(o, scores[static_cast<size_t>(score_)]);
    }
    const bool side = ImGui::GetContentRegionAvail().x > 760.0f;
    if (side && !ImGui::BeginTable("##curve_split", 2, ImGuiTableFlags_SizingStretchProp)) return;
    if (side) {
        ImGui::TableSetupColumn("plot", 0, 1.3f);
        ImGui::TableSetupColumn("table", 0, 1.0f);
        ImGui::TableNextColumn();
    }
    const double k = curve_.percent ? 100.0 : 1.0;
    std::vector<double> x, train, val, train_lo, train_hi, val_lo, val_hi;
    for (const auto& p : curve_.points) {
        x.push_back(p.rows);
        train.push_back(p.train_mean * k);
        val.push_back(p.val_mean * k);
        // A share's band stays inside 0 .. 100%.
        const auto clip = [&](double y) { return curve_.percent ? std::clamp(y, 0.0, 100.0) : y; };
        train_lo.push_back(clip((p.train_mean - p.train_sd) * k));
        train_hi.push_back(clip((p.train_mean + p.train_sd) * k));
        val_lo.push_back(clip((p.val_mean - p.val_sd) * k));
        val_hi.push_back(clip((p.val_mean + p.val_sd) * k));
    }
    const std::string y_label = curve_.score_name + (curve_.percent ? " (%)" : "");
    if (ImPlot::BeginPlot("##curve", ImVec2(-1, 260.0f), ImPlotFlags_NoMenus)) {
        ImPlot::SetupAxes("training rows", y_label.c_str(), ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        const int n = static_cast<int>(x.size());
        ImPlot::SetNextFillStyle(t.series[0], 0.18f);
        ImPlot::PlotShaded("##train_band", x.data(), train_lo.data(), train_hi.data(), n);
        ImPlot::SetNextFillStyle(t.series[2], 0.18f);
        ImPlot::PlotShaded("##val_band", x.data(), val_lo.data(), val_hi.data(), n);
        ImPlot::SetNextLineStyle(t.series[0], 2.0f);
        ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 4.0f);
        ImPlot::PlotLine("training", x.data(), train.data(), n);
        ImPlot::SetNextLineStyle(t.series[2], 2.0f);
        ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 4.0f);
        ImPlot::PlotLine("validation", x.data(), val.data(), n);
        ImPlot::EndPlot();
    }
    ImGui::TextColored(t.text_faint, "Mean of %d folds; the band is one standard deviation.", o.folds);
    if (side) ImGui::TableNextColumn();
    if (ImGui::BeginTable("##curve_table", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit)) {
        for (const char* c : {"rows", "training", "validation", "gap"}) ImGui::TableSetupColumn(c);
        ImGui::TableHeadersRow();
        for (const auto& r : curve_.table) {
            ImGui::TableNextRow();
            for (const auto& cell : r) {
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(cell.c_str());
            }
        }
        ImGui::EndTable();
    }
    Wrapped(t.text, curve_.sentence);
    Wrapped(t.text_dim, curve_.advice);
    if (side) ImGui::EndTable();
}

void FoldsView::Export() {
    if (!outcome_) return;
    const std::string root = ProjectManager::Instance().GetProjectRoot();
    const std::string folder = root.empty() ? std::string() : (std::filesystem::path(root) / "exports").string();
    const char* name = mode_ == Mode::CrossValidation ? "cross_validation.csv" : "learning_curve.csv";
    const auto path = FileDialogs::SaveFile("Export", {{"CSV Files", "csv"}, {"All Files", "*"}}, folder.empty() ? nullptr : folder.c_str(), name);
    if (!path) return;
    std::ofstream out(*path, std::ios::binary);
    out << folds_view::OutcomeCsv(*outcome_);
    note_failed_ = !out.good();
    note_ = note_failed_ ? "Could not write " + *path : "Saved " + *path;
    added_node_ = AddedNode::None;
}

}  // namespace cyxwiz
