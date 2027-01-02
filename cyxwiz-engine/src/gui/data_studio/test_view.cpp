#include "test_view.h"

#include "explore_plots.h"

#include "../../core/arrow_dataset.h"
#include "../../core/arrow_number.h"
#include "../../core/column_role_store.h"
#include "../../core/compiled_node_presentation.h"
#include "../../core/data_registry.h"
#include "../../core/dataset_catalog.h"
#include "../../core/file_dialogs.h"
#include "../../core/project_manager.h"
#include "../../core/test_regression_rows.h"
#include "../../core/test_results_export.h"
#include "../../core/test_rows_table.h"
#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_fonts.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../measure_table.h"
#include "../model_images.h"
#include "../pair_scores_view.h"
#include "../../core/test_predictions_metrics.h"

#include <cyxwiz/data_transform.h>

#include <arrow/api.h>
#include <implot.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <cstdio>
#include <filesystem>
#include <map>
#include <utility>

namespace cyxwiz {

namespace {

ImVec4 MetricColour(float value) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (value >= 0.9f) return t.success;
    if (value >= 0.7f) return t.warning;
    if (value >= 0.5f) return t.caution;
    return t.error;
}

void Wrapped(const ImVec4& colour, const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

// Where exports go first: the project's exports folder.
std::string ExportsFolder() {
    const std::string root = ProjectManager::Instance().GetProjectRoot();
    return root.empty() ? std::string() : (std::filesystem::path(root) / "exports").string();
}

// The dataset row shown for test row i: 1-based, "" when not recorded.
std::string DatasetRow(const TestingMetrics& m, size_t i, size_t samples) {
    if (m.row_ids.size() != samples || i >= samples || m.row_ids[i] < 0) return {};
    return std::to_string(DatasetRowNumber(m.row_ids[i]));
}

std::string Fixed(double v, int decimals) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.*f", decimals, v);
    return text;
}

std::shared_ptr<arrow::Table> RegisteredTable(const std::string& name) {
    const auto dataset = DataRegistry::Instance().GetArrowDataset(name);
    return dataset ? dataset->GetArrowTable() : nullptr;
}

// Enumerate datasets or schema fields only while the picker is open.
template <typename Options>
bool Pick(const char* id, std::string& value, Options&& options, const char* none = nullptr,
          float width = 200.0f) {
    bool changed = false;
    ImGui::SetNextItemWidth((std::min)(width, ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo(id, value.empty() && none ? none : value.c_str())) {
        if (none && ImGui::Selectable(none, value.empty())) {
            changed = !value.empty();
            value.clear();
        }
        for (const auto& option : options())
            if (ImGui::Selectable(option.c_str(), option == value)) {
                changed = changed || option != value;
                value = option;
            }
        ImGui::EndCombo();
    }
    return changed;
}

void Label(const char* text) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", text);
    ImGui::SameLine();
}

}  // namespace

ImVec4 TestToneColour(test_report::Tone tone) {
    const ui::Tokens& t = ui::CurrentTokens();
    switch (tone) {
        case test_report::Tone::Ok: return t.success;
        case test_report::Tone::Warning: return t.warning;
        case test_report::Tone::Error: return t.error;
        case test_report::Tone::Info: return t.info;
        case test_report::Tone::Neutral: return t.text_dim;
    }
    return t.text_dim;
}

void TestView::SetResults(const TestingMetrics& results, std::shared_ptr<const TestingMetrics> snapshot, std::shared_ptr<TestedRows> rows) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (test_report::IsFailedRun(results)) {
        // The last successful results stay (and stay what Comparison compares).
        failure_ = results.status_message;
        spdlog::warn("Results > Test: the test failed: {}", results.status_message);
    } else {
        if (results_) comparison_ = test_report::CompareRuns(*results_, results);
        results_ = snapshot.get() == &results ? std::move(snapshot) : std::make_shared<const TestingMetrics>(results);
        results_rows_ = std::move(rows);
        failure_.clear();
    }
    source_ = Source::Latest;
    note_.clear();
    dirty_ = true;
}

bool TestView::HasResults() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<bool>(results_);
}

std::optional<folds_view::SingleTest> TestView::LatestScore() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!results_) return std::nullopt;
    return folds_view::SingleTestOf(*results_);
}

void TestView::LoadKept(const KeptTest& test, const std::string& root) {
    source_ = Source::Kept;
    dirty_ = true;
    kept_answer_ = nullptr;
    kept_job_.Reset();  // Reselecting the same path also retries a failed read.
    kept_name_ = test.name;
    kept_root_ = root;
    kept_path_ = test.path.string();
    kept_display_path_ = test.path.lexically_relative(root).generic_string();
    if (kept_display_path_.empty()) kept_display_path_ = kept_path_;
    kept_job_.Ask("Opening kept test", kept_path_, [path = kept_path_](LambdaTask& task) {
        TableAnswer a;
        try {
            const auto rows = ReadKeptTest(path, a.error);
            if (task.ShouldStop()) {
                a.error = "Cancelled.";
            } else if (!rows || !MetricsFromPredictionsTable(*rows, a.metrics, a.error)) {
                if (a.error.empty()) a.error = "The file has no readable test results.";
            }
        } catch (const std::exception& e) {
            a.error = e.what();
        }
        return a;
    });
}

void TestView::ShowComparison() {
    std::lock_guard<std::mutex> lock(mutex_);
    source_ = Source::Latest;  // Comparison is the latest run and the one before
    select_comparison_ = true;
    dirty_ = true;
}

void TestView::ShowTable() {
    std::lock_guard<std::mutex> lock(mutex_);
    source_ = Source::Table;
    dirty_ = true;
}

bool TestView::ExportReport() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!Shown()) return false;
    Export(true);
    return true;
}

std::shared_ptr<const TestingMetrics> TestView::Shown() const {
    if (source_ == Source::Latest) return results_;
    const auto& answer = source_ == Source::Kept ? kept_answer_ : table_answer_;
    if (!answer) return {};
    // The job owns the table answer. Share its metrics with the ranking worker
    // without copying the rows or leaving a pointer into an invalidated job.
    return std::shared_ptr<const TestingMetrics>(answer, &answer->metrics);
}

void TestView::Rebuild() {
    const auto m = Shown();
    ResetRegressionOrder();
    dirty_ = false;
    ++shown_version_;
    // These caches belong to the old view. A later classification run
    // may never visit the regression plots or the ID picker again.
    std::vector<double>().swap(truth_);
    std::vector<double>().swap(predicted_);
    std::vector<double>().swap(residuals_);
    ResetExportIds();
    ReleaseThumbnails();
    curves_ = {};
    curves_key_.clear();
    calibration_ = {};
    calibration_key_.clear();
    keep_message_.clear();  // it spoke of the results before these
    by_value_.SetRows(nullptr);
    row_errors_loaded_ = false;
    row_errors_.Leave();
    row_shown_ = -1;
    if (!m) {
        view_ = test_report::View{};
        return;
    }
    view_ = test_report::BuildUnrankedView(*m, nullptr);
    const int classes = static_cast<int>(m->per_class_metrics.size());
    if (positive_ >= classes) positive_ = -1;
}

void TestView::Render() {
    std::lock_guard<std::mutex> lock(mutex_);
    const ui::Tokens& t = ui::CurrentTokens();
    if (source_ == Source::Latest && !failure_.empty()) {
        ImGui::TextColored(t.error, ICON_FA_CIRCLE_XMARK " The test failed");
        Wrapped(t.text, failure_);
        Wrapped(t.text_dim, results_ ? "The last successful run's results are below."
                                         : "Background Tasks shows the failed testing task; the Engine log has the details.");
        ImGui::Dummy(ImVec2(0.0f, t.space_sm));
    }
    RenderSource();
    if (source_ == Source::Kept) {
        if (auto answer = kept_job_.TakeAnswer(kept_path_)) {
            kept_answer_ = std::move(answer);
            dirty_ = true;
        }
    } else if (!kept_path_.empty()) {
        kept_answer_.reset();
        kept_job_.Reset();
        kept_path_.clear();
    }
    if (source_ == Source::Table) {
        if (auto answer = table_job_.TakeAnswer("table")) {
            table_answer_ = std::move(answer);
            dirty_ = true;
        }
    } else if (table_selection_.ForgetRead()) {
        table_job_.Reset();
        table_answer_.reset();
    }
    if (dirty_) Rebuild();
    const auto m = Shown();
    if (!m) {
        if (source_ == Source::Latest && failure_.empty())
            ui::EmptyState(ICON_FA_GAUGE, "No test results yet",
                           "Train the graph, then Train > Test > Run Test (F8). Or show A table... of predictions.");
        if (source_ == Source::Kept) {
            if (kept_job_.Running()) ImGui::TextColored(t.text_dim, ICON_FA_SPINNER " Opening kept test...");
            else if (!kept_job_.Error().empty())
                Wrapped(t.error, "Cannot open the kept test " + kept_path_ + ": " + kept_job_.Error());
            else Wrapped(t.text_dim, "Opening cancelled. Select the kept test again to retry.");
        }
        return;
    }
    RenderHeader(*m);
    const bool classification = view_.classification;
    const bool curves = classification && !m->metric_learning_mode && m->roc && m->roc->success && m->pr && m->pr->success;
    const float footer_h = ui::ButtonHeight(ui::ButtonSize::Regular) + ImGui::GetStyle().ItemSpacing.y * 2.0f;
    if (ImGui::BeginTabBar("##test_sections", ImGuiTabBarFlags_FittingPolicyScroll | ImGuiTabBarFlags_DrawSelectedOverline)) {
        const auto section = [&](const char* label, const auto& body, ImGuiTabItemFlags flags = 0) {
            if (!ImGui::BeginTabItem(label, nullptr, flags)) return;
            // Fills the job above the buttons; in a short dock it keeps a
            // usable height and the job scrolls to the buttons.
            ImGui::BeginChild("##section", ImVec2(0.0f, (std::max)(ImGui::GetContentRegionAvail().y - footer_h, 300.0f)));
            body();
            ImGui::EndChild();
            ImGui::EndTabItem();
        };
        section("Overview###overview", [&] { RenderOverview(); });
        if (classification) {
            section("Confusion matrix###matrix", [&] { RenderMatrix(); });
            section("Classes###classes", [&] { RenderClasses(); });
            if (!m->metric_learning_mode) section("Errors###errors", [&] { RenderErrors(*m); });
            if (!m->metric_learning_mode) section("Curves###curves", [&] { RenderCurves(*m); });
            if (curves) section("Threshold###threshold", [&] { RenderThreshold(*m); });
            if (!m->metric_learning_mode && m->probability_classes >= 2)
                section("Calibration###calibration", [&] { RenderCalibration(*m); });
            section("Predictions###predictions", [&] { RenderPredictions(*m); });
        } else if (m->regression_mode) {
            section("Plots###plots", [&] { RenderRegressionPlots(*m); });
            if (!m->row_errors.empty()) section("Errors###row_errors", [&] { RenderRowErrors(*m); });
            section("Predictions###predictions", [&] { RenderRegressionRows(*m); },
                    go_to_row_ ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None);
        }
        if (!m->causal_lm_mode && (m->regression_mode ? !m->regression_truth.empty() : !m->ground_truth.empty())) {
            section("By column value###by_value", [&] {
                if (!row_errors_loaded_) {
                    by_value_.SetRows(PredictionsTableFromMetrics(*m));
                    row_errors_loaded_ = true;
                }
                by_value_.Render();
            });
        }
        if (!RowPredictionChoices(*m).empty())
            section("Export predictions###export_predictions", [&] { RenderExportPredictions(*m); });
        if (source_ == Source::Latest)
            section("Comparison###comparison", [&] { RenderComparison(); },
                    select_comparison_ ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None);
        select_comparison_ = false;
        ImGui::EndTabBar();
    }
    RenderFooter(*m);
}

// Showing: the latest test, a kept test (results/tests in the project), or a table.
void TestView::RenderSource() {
    const ui::Tokens& t = ui::CurrentTokens();
    const std::string& root = ProjectManager::Instance().GetProjectRoot();
    if (source_ == Source::Kept && root != kept_root_) {
        source_ = Source::Latest;
        dirty_ = true;
    }
    Label("Showing");
    ImGui::SetNextItemWidth((std::min)(300.0f, ImGui::GetContentRegionAvail().x));
    const std::string current = source_ == Source::Kept    ? "Kept: " + kept_name_
                                : source_ == Source::Table ? std::string("A table...")
                                                           : std::string(results_ ? "Latest test" : "Latest test (none yet)");
    if (ImGui::BeginCombo("##showing", current.c_str())) {
        if (ImGui::Selectable(results_ ? "Latest test" : "Latest test (none yet)", source_ == Source::Latest)) {
            source_ = Source::Latest;
            dirty_ = true;
        }
        if (ImGui::Selectable("A table...", source_ == Source::Table)) {
            source_ = Source::Table;
            dirty_ = true;
        }
        if (!root.empty()) {
            // One scan per opening. Keep the source choices above the list
            // so a late directory read cannot move them under the pointer.
            if (ImGui::IsWindowAppearing()) kept_list_.Reset();
            kept_list_.Ask("Listing kept tests", root, [root](LambdaTask&) {
                KeptList list;
                try {
                    list.tests = ListKeptTests(KeptTestsFolder(root));
                } catch (const std::exception& e) {
                    list.error = e.what();
                }
                return list;
            });
            if (const auto* list = kept_list_.Answer(root)) {
                for (const auto& k : list->tests) {
                    const std::string label = "Kept: " + k.name + "##" + k.path.string();
                    if (ImGui::Selectable(label.c_str(), source_ == Source::Kept && kept_path_ == k.path.string()))
                        LoadKept(k, root);
                }
                if (list->tests.empty()) ImGui::TextColored(t.text_faint, "No kept tests yet (Keep as node keeps one)");
            } else if (!kept_list_.Error().empty()) {
                Wrapped(t.error, kept_list_.Error());
            } else {
                ImGui::TextColored(t.text_faint, "Looking for kept tests...");
            }
        }
        ImGui::EndCombo();
    }
    if (source_ == Source::Kept && !kept_path_.empty()) {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_faint, "%s", kept_display_path_.c_str());
    }
    if (source_ == Source::Table) RenderTableChoices();
    ImGui::Dummy(ImVec2(0.0f, t.space_xs));
}

// A table read as a test: the table, classes or numbers, the true, predicted
// and score columns (a first guess by name), read in the background.
void TestView::RenderTableChoices() {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::SameLine();
    Pick("##table", table_name_, [] {
        std::vector<std::string> tables;
        for (const auto& entry : DatasetCatalog::Instance().List())
            if (DataRegistry::Instance().GetArrowDataset(entry.name)) tables.push_back(entry.name);
        return tables;
    }, "Pick a table", 240.0f);
    const auto table = table_name_.empty() ? nullptr : RegisteredTable(table_name_);
    auto& columns = table_selection_.Select(table_name_, table);
    const auto update_request = [&] {
        const auto action = table_selection_.Update();
        if (action != TestTableSelection::Action::Keep) {
            table_answer_ = nullptr;
            table_job_.Reset();  // retire the old answer and ignore late completion
            dirty_ = true;
        }
        return action;
    };
    if (!table) {
        update_request();
        Wrapped(t.text_dim, "Pick a table with true and predicted columns. If the list is empty, load a Data Input "
                            "or run a step that produces a table.");
        return;
    }
    const auto names = [&] { return table->ColumnNames(); };
    ui::FlowRow row;
    static const char* const kKinds[] = {"Classes", "Numbers"};
    int kind = columns.numbers ? 1 : 0;
    row.Next(ImGui::CalcTextSize("Classes Numbers").x + 40.0f);
    if (ui::SegmentedControl("##kind", kKinds, 2, &kind)) {
        columns.numbers = kind == 1;
        if (columns.numbers) columns.scores.clear();
        columns.positive.clear();
    }
    row.Next(ImGui::CalcTextSize("True").x + 200.0f);
    Label("True");
    if (Pick("##truth", columns.truth, names, "pick", 180.0f)) columns.positive.clear();
    row.Next(ImGui::CalcTextSize("Predicted").x + 200.0f);
    Label("Predicted");
    if (Pick("##predicted", columns.predicted, names, "pick", 180.0f)) columns.positive.clear();
    if (!columns.numbers) {
        // Scores: none, one per class (score_<class>), or one column (two classes).
        std::vector<std::string> per_class;
        const auto options = [&] {
            std::vector<std::string> choices;
            for (const auto& field : table->schema()->fields()) {
                if (!IsArrowNumber(field->type()->id())) continue;
                const auto& name = field->name();
                if (name == columns.truth || name == columns.predicted) continue;
                if (IsClassScoreColumn(name)) per_class.push_back(name);
                choices.push_back(name);
            }
            if (per_class.size() >= 2) choices.insert(choices.begin(), "score_ (one per class)");
            return choices;
        };
        std::string scores = columns.scores.empty() ? std::string() : columns.scores.size() == 1 ? columns.scores[0]
                                                                                                    : "score_ (one per class)";
        row.Next(ImGui::CalcTextSize("Scores").x + 220.0f);
        Label("Scores");
        if (Pick("##scores", scores, options, "none (no curves)", 200.0f)) {
            columns.positive.clear();
            if (scores.empty()) columns.scores.clear();
            else if (scores == "score_ (one per class)") columns.scores = per_class;
            else columns.scores = {scores};
        }
    }

    const auto action = update_request();
    if (columns.truth.empty() || columns.predicted.empty()) {
        Wrapped(t.text_dim, "Pick the true column and the predicted column.");
        return;
    }
    if (action == TestTableSelection::Action::Read) {
        table_job_.Ask("Reading a table as a test", "table", [table, columns](LambdaTask&) {
            TableAnswer a;
            if (!MetricsFromColumns(*table, columns, a.metrics, a.left_out, a.error) && a.error.empty())
                a.error = "the columns cannot be read as a test";
            return a;
        });
    }
    if (table_job_.Running()) {
        ImGui::TextColored(t.text_dim, ICON_FA_SPINNER " Reading the table...");
    } else if (!table_job_.Error().empty()) {
        Wrapped(t.error, table_job_.Error());
    } else if (const auto& a = table_answer_) {
        const auto& m = a->metrics;
        // One score for two classes: whose score it is.
        if (columns.scores.size() == 1 && m.per_class_metrics.size() == 2) {
            std::vector<std::string> classes = {test_report::ClassName(m, 0), test_report::ClassName(m, 1)};
            std::string of = columns.positive.empty() ? classes[1] : columns.positive;
            Label("The score is the chance of");
            if (Pick("##score_of", of, [&]() -> const auto& { return classes; }, nullptr, 160.0f)) columns.positive = of;
        }
        if (a->left_out > 0)
            Wrapped(t.text_dim, FormatCompiledCount(a->left_out) + " rows without a true or predicted value (or score) are left out.");
    }
}

void TestView::RenderHeader(const TestingMetrics& m) {
    const ui::Tokens& t = ui::CurrentTokens();
    (void)m;
    {
        ui::FontScope heading(ui::Font::Heading);
        ImGui::TextColored(TestToneColour(view_.headline_tone), "%s", view_.headline.c_str());
    }
    Wrapped(t.text_dim, view_.subtitle);
    if (!view_.note.empty()) Wrapped(TestToneColour(view_.note_tone), view_.note);
    ui::FlowRow chips;
    for (const auto& chip : view_.chips) {
        chips.Next(ui::ChipWidth(chip.text.c_str()));
        ui::Chip(chip.text.c_str(), TestToneColour(chip.tone));
    }
    ImGui::Dummy(ImVec2(0.0f, t.space_xs));
}

void TestView::RenderOverview() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (view_.measure_table) {
        {
            ui::FontScope medium(ui::Font::Medium);
            ImGui::TextColored(t.text_bright, "%s", view_.measure_table->title.c_str());
        }
        ui::MeasureTable("##measure_table", *view_.measure_table);
        ImGui::Dummy(ImVec2(0.0f, t.space_sm));
    }
    // The model's own measure: its name, the value and what it is over.
    if (!view_.measure_tiles.empty()) {
        ui::FlowRow tiles;
        for (const auto& tile : view_.measure_tiles) {
            float w = 0.0f;
            {
                ui::FontScope heading(ui::Font::Heading);
                w = ImGui::CalcTextSize(tile.value.c_str()).x;
            }
            w = (std::max)({w, ImGui::CalcTextSize(tile.name.c_str()).x, ImGui::CalcTextSize(tile.detail.c_str()).x}) +
                t.space_lg;
            tiles.Next(w);
            ImGui::BeginGroup();
            ImGui::TextColored(t.text_dim, "%s", tile.name.c_str());
            {
                ui::FontScope heading(ui::Font::Heading);
                ImGui::TextUnformatted(tile.value.c_str());
            }
            ImGui::TextColored(t.text_dim, "%s", tile.detail.c_str());
            ImGui::EndGroup();
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::Dummy(ImVec2(t.space_lg, 0.0f));
        }
        ImGui::NewLine();
        ImGui::Dummy(ImVec2(0.0f, t.space_sm));
    }
    RenderPairScores();
    if (!view_.tiles.empty()) {
        ui::FlowRow tiles;
        for (const auto& tile : view_.tiles) {
            float w = 0.0f;
            {
                ui::FontScope medium(ui::Font::Medium);
                w = ImGui::CalcTextSize(tile.value.c_str()).x;
            }
            w = (std::max)(w, ImGui::CalcTextSize(tile.label.c_str()).x) + t.space_lg;
            tiles.Next(w);
            ImGui::BeginGroup();
            {
                ui::FontScope medium(ui::Font::Medium);
                ImGui::TextUnformatted(tile.value.c_str());
            }
            ImGui::TextColored(t.text_dim, "%s", tile.label.c_str());
            ImGui::EndGroup();
            if (!tile.help.empty()) ui::Tooltip(tile.help.c_str());
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::Dummy(ImVec2(t.space_lg, 0.0f));
        }
        ImGui::NewLine();
        ImGui::Dummy(ImVec2(0.0f, t.space_sm));
    }
    if (view_.facts.empty()) return;
    if (ImGui::BeginTable("##facts", 2, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("key", ImGuiTableColumnFlags_WidthStretch, 0.35f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        for (const auto& [key, value] : view_.facts) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            Wrapped(t.text_dim, key);
            ImGui::TableNextColumn();
            Wrapped(key.rfind("Worst", 0) == 0 ? t.error : key == "Best class" ? t.success : t.text, value);
        }
        ImGui::EndTable();
    }
}

// Pair Metrics over every pair: the scores of the two kinds of pairs, with
// the threshold between them.
void TestView::RenderPairScores() {
    const PairScoresChart& chart = view_.pair_scores;
    if (chart.Empty()) return;
    const ui::Tokens& t = ui::CurrentTokens();
    pair_scores_view::Key(chart);
    pair_scores_view::Plot("##pair_scores", chart, 170.0f);
    if (!chart.note.empty()) Wrapped(t.text_dim, chart.note);
    ImGui::Dummy(ImVec2(0.0f, t.space_sm));
}

void TestView::RenderMatrix() {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto& mx = view_.matrix;
    if (mx.counts.empty()) {
        ImGui::TextColored(t.text_dim, "No confusion matrix for this run.");
        return;
    }
    static const char* const kModes[] = {"Counts", "Share of each true class"};
    ui::SegmentedControl("##matrix_mode", kModes, 2, &matrix_mode_);
    if (!mx.largest_confusion.empty()) Wrapped(t.text_dim, mx.largest_confusion);
    ImGui::Dummy(ImVec2(0.0f, t.space_xs));

    const int n = static_cast<int>(mx.counts.size());
    if (n > 60) {
        Wrapped(t.text_dim, std::to_string(n) + " classes are too many to draw as a grid; Classes lists each one's figures.");
        return;
    }
    const ImGuiTableFlags flags = ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingFixedFit;
    if (!ImGui::BeginTable("##confusion", n + 1, flags)) return;
    ImGui::TableSetupScrollFreeze(1, 1);
    ImGui::TableSetupColumn("true \\ predicted");
    for (int j = 0; j < n; ++j) ImGui::TableSetupColumn(mx.names[static_cast<size_t>(j)].c_str());
    ImGui::TableHeadersRow();
    for (int i = 0; i < n; ++i) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextColored(t.text_dim, "%s", mx.names[static_cast<size_t>(i)].c_str());
        const int64_t total = mx.row_totals[static_cast<size_t>(i)];
        for (int j = 0; j < n; ++j) {
            ImGui::TableNextColumn();
            const auto& row = mx.counts[static_cast<size_t>(i)];
            const int64_t value = static_cast<size_t>(j) < row.size() ? row[static_cast<size_t>(j)] : 0;
            const float intensity = mx.max_count > 0 ? static_cast<float>(value) / static_cast<float>(mx.max_count) : 0.0f;
            const ImVec4 cell = i == j ? ui::Mix(t.bg_raised, t.success, 0.25f + 0.55f * intensity)
                                       : ui::Mix(t.bg_raised, t.error, value > 0 ? 0.15f + 0.6f * intensity : 0.0f);
            ImGui::TableSetBgColor(ImGuiTableBgTarget_CellBg, ImGui::GetColorU32(cell));
            char label[32];
            if (matrix_mode_ == 1)
                std::snprintf(label, sizeof(label), "%.2f",
                              total > 0 ? static_cast<double>(value) / static_cast<double>(total) : 0.0);
            else std::snprintf(label, sizeof(label), "%lld", static_cast<long long>(value));
            ImGui::TextColored(ui::ReadableOn(t, cell), "%s", label);
            if (ImGui::IsItemHovered()) {
                ImGui::BeginTooltip();
                ImGui::Text("True %s, predicted %s", mx.names[static_cast<size_t>(i)].c_str(), mx.names[static_cast<size_t>(j)].c_str());
                ImGui::Text("%lld of %lld (%.1f%% of the true class)", static_cast<long long>(value),
                            static_cast<long long>(total),
                            total > 0 ? 100.0 * static_cast<double>(value) / static_cast<double>(total) : 0.0);
                ImGui::EndTooltip();
            }
        }
    }
    ImGui::EndTable();
}

void TestView::RenderClasses() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (view_.classes.empty()) {
        ImGui::TextColored(t.text_dim, "No per-class metrics for this run.");
        return;
    }
    ImGui::SetNextItemWidth((std::min)(240.0f, ImGui::GetContentRegionAvail().x));
    ImGui::InputTextWithHint("##filter", "Filter classes", filter_, sizeof(filter_));
    // Fit to the headers and numbers; a narrow panel scrolls sideways.
    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_Sortable | ImGuiTableFlags_ScrollY |
                                  ImGuiTableFlags_ScrollX | ImGuiTableFlags_SizingFixedFit;
    if (!ImGui::BeginTable("##classes", 7, flags)) return;
    ImGui::TableSetupScrollFreeze(1, 1);
    ImGui::TableSetupColumn("Class", ImGuiTableColumnFlags_DefaultSort);
    for (const char* column : {"Precision", "Recall", "F1", "Found", "False alarms", "Support"}) ImGui::TableSetupColumn(column);
    ImGui::TableHeadersRow();
    if (ImGuiTableSortSpecs* specs = ImGui::TableGetSortSpecs(); specs && specs->SpecsCount > 0) {
        static const test_report::ClassSort kColumns[] = {
            test_report::ClassSort::Name, test_report::ClassSort::Precision, test_report::ClassSort::Recall,
            test_report::ClassSort::F1,   test_report::ClassSort::Found,     test_report::ClassSort::FalseAlarms,
            test_report::ClassSort::Support};
        const auto& spec = specs->Specs[0];
        sort_by_ = kColumns[std::clamp(static_cast<int>(spec.ColumnIndex), 0, 6)];
        sort_ascending_ = spec.SortDirection == ImGuiSortDirection_Ascending;
    }
    for (const auto& row : test_report::SortClasses(view_.classes, sort_by_, sort_ascending_, filter_)) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(row.name.c_str());
        if (row.never_predicted && ImGui::IsItemHovered()) ImGui::SetTooltip("Never predicted in this run.");
        ImGui::TableNextColumn();
        ImGui::TextColored(MetricColour(row.precision), "%.4f", row.precision);
        ImGui::TableNextColumn();
        ImGui::TextColored(MetricColour(row.recall), "%.4f", row.recall);
        ImGui::TableNextColumn();
        ImGui::TextColored(MetricColour(row.f1), "%.4f", row.f1);
        ImGui::TableNextColumn();
        ImGui::Text("%lld", static_cast<long long>(row.found));
        ImGui::TableNextColumn();
        ImGui::Text("%lld", static_cast<long long>(row.false_alarms));
        ImGui::TableNextColumn();
        ImGui::Text("%lld", static_cast<long long>(row.support));
    }
    ImGui::EndTable();
}

// The positive class (two classes) or the class against the rest, by name.
void TestView::RenderPositiveClass(const TestingMetrics& m) {
    const int classes = static_cast<int>(m.per_class_metrics.size());
    const int shown = positive_ >= 0 ? positive_ : classes == 2 ? 1 : 0;
    Label(classes == 2 ? "Positive class" : "Class against the rest");
    ImGui::SetNextItemWidth((std::min)(200.0f, ImGui::GetContentRegionAvail().x));
    const std::string current = test_report::ClassName(m, shown);
    if (ImGui::BeginCombo("##positive", current.c_str())) {
        for (int c = 0; c < classes; ++c) {
            ImGui::PushID(c);
            if (ImGui::Selectable(test_report::ClassName(m, c).c_str(), c == shown)) positive_ = c;
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
}

bool TestView::EnsureCurves(const TestingMetrics& m) {
    const int classes = static_cast<int>(m.per_class_metrics.size());
    const int positive = positive_ >= 0 ? positive_ : classes == 2 ? 1 : 0;
    const std::string key = std::to_string(shown_version_) + ":" + std::to_string(positive);
    if (key != curves_key_) {
        curves_key_ = key;
        curves_error_.clear();
        if (!CurvesForClass(m, positive, curves_, curves_error_) && curves_error_.empty()) curves_error_ = "no curve for this class";
    }
    return curves_error_.empty();
}

void TestView::RenderCurves(const TestingMetrics& m) {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto& roc = m.roc;
    const auto& pr = m.pr;
    if (!roc || !roc->success || !pr || !pr->success) {
        ui::EmptyState(ICON_FA_CHART_AREA, "No curves for this run",
                       m.curves_note.empty() ? "Run the test again to compute ROC and precision-recall." : m.curves_note.c_str());
        return;
    }
    const bool multiclass = !roc->class_auc.empty();
    {
        ui::FontScope heading(ui::Font::Heading);
        ImGui::Text("AUC %.4f", roc->auc);
        ImGui::SameLine(0.0f, 24.0f);
        ImGui::Text("AP %.4f", pr->average_precision);
    }
    Wrapped(t.text_dim, multiclass ? "One-vs-rest per class; AUC and AP are the macro means. The ring marks the picked class at the threshold."
                                   : "The ring marks the threshold (Threshold sets it); the curves show every threshold.");
    if (!m.curves_note.empty()) Wrapped(t.caution, m.curves_note);
    RenderPositiveClass(m);
    const bool have = EnsureCurves(m);
    if (!have) Wrapped(t.caution, curves_error_);
    const test_report::ThresholdFigures at =
        have ? test_report::AtThreshold(curves_.roc, curves_.positives, curves_.negatives, threshold_) : test_report::ThresholdFigures{};
    ImGui::Spacing();

    const float plot_height = (std::max)(ImGui::GetContentRegionAvail().y - ImGui::GetStyle().ItemSpacing.y, 220.0f);
    if (!ImGui::BeginTable("##curves", 2, ImGuiTableFlags_SizingStretchSame)) return;
    const int picked = positive_ >= 0 ? positive_ : static_cast<int>(m.per_class_metrics.size()) == 2 ? 1 : 0;
    const auto ring = [&](double x, double y) {
        ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 6.0f, ImVec4(0, 0, 0, 0), 2.0f, t.text);
        ImPlot::PlotScatter("##threshold", &x, &y, 1);
    };
    ImGui::TableNextColumn();
    if (ImPlot::BeginPlot("ROC", ImVec2(-1, plot_height), ImPlotFlags_NoMenus)) {
        ImPlot::SetupAxes("False positive rate", "True positive rate");
        ImPlot::SetupAxesLimits(-0.02, 1.02, -0.02, 1.02, ImPlotCond_Always);
        const double diagonal[] = {0.0, 1.0};
        ImPlot::SetNextLineStyle(ui::WithAlpha(t.text_dim, 0.6f));
        ImPlot::PlotLine("##chance", diagonal, diagonal, 2);
        if (multiclass) {
            for (size_t c = 0; c < roc->class_fpr.size(); ++c) {
                if (roc->class_fpr[c].empty()) continue;  // no test sample of the class
                char label[160];
                std::snprintf(label, sizeof(label), "%s (AUC %.3f)", test_report::ClassName(m, static_cast<int>(c)).c_str(),
                              roc->class_auc[c]);
                ImPlot::SetNextLineStyle(ui::SeriesColour(t, c), static_cast<int>(c) == picked ? 3.0f : 1.5f);
                ImPlot::PlotLine(label, roc->class_fpr[c].data(), roc->class_tpr[c].data(), static_cast<int>(roc->class_fpr[c].size()));
            }
        } else if (have) {
            ImPlot::SetNextLineStyle(t.series[1], 2.0f);
            ImPlot::PlotLine("ROC", curves_.roc.fpr.data(), curves_.roc.tpr.data(), static_cast<int>(curves_.roc.fpr.size()));
        }
        if (at.ok) ring(static_cast<double>(at.fp) / curves_.negatives, at.recall);
        ImPlot::EndPlot();
    }
    ImGui::TableNextColumn();
    if (ImPlot::BeginPlot("Precision-recall", ImVec2(-1, plot_height), ImPlotFlags_NoMenus)) {
        ImPlot::SetupAxes("Recall", "Precision");
        ImPlot::SetupAxesLimits(-0.02, 1.02, -0.02, 1.02, ImPlotCond_Always);
        // Steps, so the area is AP (precision at a recall holds back to the recall before).
        const auto stairs = [](const char* label, std::vector<double> recall, std::vector<double> precision) {
            std::reverse(recall.begin(), recall.end());
            std::reverse(precision.begin(), precision.end());
            ImPlot::PlotStairs(label, recall.data(), precision.data(), static_cast<int>(recall.size()), ImPlotStairsFlags_PreStep);
        };
        if (multiclass) {
            for (size_t c = 0; c < pr->class_recall.size(); ++c) {
                if (pr->class_recall[c].empty()) continue;
                char label[160];
                std::snprintf(label, sizeof(label), "%s (AP %.3f)", test_report::ClassName(m, static_cast<int>(c)).c_str(),
                              pr->class_ap[c]);
                ImPlot::SetNextLineStyle(ui::SeriesColour(t, c), static_cast<int>(c) == picked ? 3.0f : 1.5f);
                stairs(label, pr->class_recall[c], pr->class_precision[c]);
            }
        } else if (have) {
            ImPlot::SetNextLineStyle(t.series[0], 2.0f);
            stairs("PR", curves_.pr.recall, curves_.pr.precision);
        }
        if (at.ok && at.tp + at.fp > 0) ring(at.recall, at.precision);
        ImPlot::EndPlot();
    }
    ImGui::EndTable();
}

// The figures at a threshold, read off the class's ROC (no pass over the rows).
void TestView::RenderThreshold(const TestingMetrics& m) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (m.per_class_metrics.size() > 2) RenderConfidenceFloor(m);
    Wrapped(t.text_dim, m.per_class_metrics.size() > 2
                            ? "One class against the rest: that class is predicted when its score reaches the threshold."
                            : "A yes / no model says yes when its probability reaches the threshold. 0.5 is a habit, not a rule.");
    RenderPositiveClass(m);
    if (!EnsureCurves(m)) {
        Wrapped(t.caution, curves_error_);
        return;
    }
    const std::string positive = test_report::ClassName(m, positive_ >= 0 ? positive_ : m.per_class_metrics.size() == 2 ? 1 : 0);
    const bool two = m.per_class_metrics.size() == 2;
    const std::string rest = two ? test_report::ClassName(m, positive_ == 0 ? 1 : 0) : "the rest";
    ImGui::SameLine();
    Label("Threshold");
    ui::NumberFieldOptions options;
    options.min = 0.0;
    options.max = 1.0;
    options.step = 0.01;
    options.format = "%.3f";
    options.hint = "The class is predicted when its score is at least this";
    ui::NumberField("##threshold", &threshold_, options);
    ImGui::SameLine();
    const double best = test_report::BestF1Threshold(curves_.roc, curves_.positives, curves_.negatives);
    if (ui::SecondaryButton("Best F1", std::isfinite(best), "No threshold gives a positive", ui::ButtonSize::Small))
        threshold_ = best;
    // Pick by a recall target, or by the cost of each error.
    ImGui::SameLine();
    Label("Recall at least");
    ui::NumberFieldOptions target;
    target.min = 0.0;
    target.max = 1.0;
    target.step = 0.05;
    target.format = "%.2f";
    target.width = 60.0f;
    target.hint = "The share of the positives to find";
    ui::NumberField("##recall_target", &recall_target_, target);
    ImGui::SameLine();
    const double for_recall = test_report::ThresholdForRecall(curves_.roc, curves_.positives, curves_.negatives, recall_target_);
    if (ui::SecondaryButton("Use##recall", std::isfinite(for_recall), "No threshold reaches that recall", ui::ButtonSize::Small))
        threshold_ = for_recall;
    ImGui::SameLine();
    if (ui::SecondaryButton("Cost of each error...", true, nullptr, ui::ButtonSize::Small)) ImGui::OpenPopup("##threshold_cost");
    if (ImGui::BeginPopup("##threshold_cost")) {
        ui::NumberFieldOptions cost;
        cost.min = 0.0;
        cost.max = 1e9;
        cost.format = "%g";
        cost.width = 90.0f;
        ui::FieldLabel(("A false alarm (" + rest + " called " + positive + ")").c_str());
        ui::NumberField("##cost_fp", &cost_fp_, cost);
        ui::FieldLabel(("A miss (" + positive + " not found)").c_str());
        ui::NumberField("##cost_fn", &cost_fn_, cost);
        const double cheapest = test_report::LowestCostThreshold(curves_.roc, curves_.positives, curves_.negatives, cost_fp_, cost_fn_);
        if (ui::PrimaryButton("Use the lowest cost", std::isfinite(cheapest), "No threshold")) {
            threshold_ = cheapest;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    const test_report::ThresholdFigures f = test_report::AtThreshold(curves_.roc, curves_.positives, curves_.negatives, threshold_);
    if (!f.ok) {
        Wrapped(t.text_dim, "The test needs samples of " + positive + " and of " + rest + ".");
        return;
    }
    Wrapped(t.text_dim, "At " + Fixed(threshold_, 3) + ": " + positive + " when its score is at least " + Fixed(threshold_, 3) +
                            ". AUC " + Fixed(curves_.roc.auc, 4) + ", AP " + Fixed(curves_.pr.average_precision, 4) + ".");
    ImGui::Spacing();
    if (ImGui::BeginTable("##threshold_split", 2, ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextColumn();
        ExploreFigures("##threshold_figures", {{"precision", Fixed(f.precision, 4)},
                                               {"recall (found)", Fixed(f.recall, 4)},
                                               {"specificity", Fixed(f.specificity, 4)},
                                               {"F1", Fixed(f.f1, 4)},
                                               {"balanced accuracy", Fixed(f.balanced_accuracy, 4)},
                                               {"MCC", Fixed(f.mcc, 4)},
                                               {"accuracy", Fixed(f.accuracy, 4)}});
        ImGui::TableNextColumn();
        if (ImGui::BeginTable("##threshold_counts", 3, ImGuiTableFlags_SizingFixedFit)) {
            ImGui::TableSetupColumn("");
            ImGui::TableSetupColumn(("predicted " + positive).c_str());
            ImGui::TableSetupColumn(("predicted " + rest).c_str());
            ImGui::TableHeadersRow();
            const auto line = [&](const std::string& name, int a, int b, bool positive_row) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextColored(t.text_dim, "actual %s", name.c_str());
                ImGui::TableNextColumn();
                ImGui::TextColored(positive_row ? t.success : t.warning, "%d", a);
                ImGui::TableNextColumn();
                ImGui::TextColored(positive_row ? t.warning : t.success, "%d", b);
            };
            line(positive, f.tp, f.fn, true);
            line(rest, f.fp, f.tn, false);
            ImGui::EndTable();
        }
        Wrapped(t.text_dim, std::to_string(f.fp) + " of " + rest + " called " + positive + ", " + std::to_string(f.fn) + " " +
                                positive + " missed, of " + FormatCompiledCount(static_cast<int64_t>(f.tp) + f.fp + f.tn + f.fn) + ".");
        ImGui::EndTable();
    }
    if (two && keep_decision && source_ == Source::Latest) {
        if (ui::SecondaryButton(("Keep " + Fixed(threshold_, 3) + " with the model").c_str())) {
            ModelDecision part;
            part.has_threshold = true;
            part.threshold = threshold_;
            part.positive = positive_ >= 0 ? positive_ : 1;
            keep_message_ = keep_decision(part, true, false);
            keep_failed_ = !keep_message_.empty();
            if (keep_message_.empty()) keep_message_ = "Kept: Test, a checkpoint and an export now use " + Fixed(threshold_, 3) + ".";
        }
    }
    RenderKeptDecision(m);
    // Precision, recall and F1 by threshold, the threshold in use marked.
    const auto sweep = test_report::SweepThresholds(curves_.roc, curves_.positives, curves_.negatives);
    if (sweep.thresholds.size() >= 2 &&
        ImPlot::BeginPlot("##threshold_sweep", ImVec2(-1, 240.0f), ImPlotFlags_NoMenus)) {
        ImPlot::SetupAxes("threshold", "", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_None);
        ImPlot::SetupAxisLimits(ImAxis_Y1, 0.0, 1.05, ImPlotCond_Always);
        const int n = static_cast<int>(sweep.thresholds.size());
        ImPlot::SetNextLineStyle(t.series[0], 2.0f);
        ImPlot::PlotStairs("precision", sweep.thresholds.data(), sweep.precision.data(), n);
        ImPlot::SetNextLineStyle(t.series[1], 2.0f);
        ImPlot::PlotStairs("recall", sweep.thresholds.data(), sweep.recall.data(), n);
        ImPlot::SetNextLineStyle(t.series[2], 2.0f);
        ImPlot::PlotStairs("F1", sweep.thresholds.data(), sweep.f1.data(), n);
        ImPlot::SetNextLineStyle(t.text_dim, 1.0f);
        ImPlot::PlotInfLines("threshold", &threshold_, 1);
        ImPlot::EndPlot();
    }
}

void TestView::RenderConfidenceFloor(const TestingMetrics& m) {
    const ui::Tokens& t = ui::CurrentTokens();
    ui::BeginCard("confidence_floor");
    ImGui::TextColored(t.text_bright, "Confidence floor");
    Wrapped(t.text_dim, "A model with several classes gets a confidence floor: below it a row is left for a person.");
    ui::NumberFieldOptions options;
    options.min = 0.0;
    options.max = 0.99;
    options.step = 0.05;
    options.format = "%.2f";
    options.width = 60.0f;
    options.hint = "Answer only when the top probability is at least this";
    Label("Floor");
    ui::NumberField("##floor", &floor_, options);
    const auto at = test_report::AtConfidenceFloor(m, floor_);
    char line[200];
    std::snprintf(line, sizeof(line), "At %.2f: %.1f %% of the rows answered (%d of %d), %.2f %% of those right.", floor_,
                  at.answered_share * 100.0, at.answered, at.total, at.accuracy * 100.0);
    Wrapped(t.text, line);
    const auto curve = test_report::ConfidenceFloorCurve(m);
    std::vector<double> floors, answered, accuracy;
    for (const auto& c : curve) {
        floors.push_back(c.floor);
        answered.push_back(c.answered_share);
        accuracy.push_back(c.answered ? c.accuracy : NAN);
    }
    if (ImPlot::BeginPlot("##floor_curve", ImVec2(-1, 180.0f), ImPlotFlags_NoMenus)) {
        ImPlot::SetupAxes("floor", "", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_None);
        ImPlot::SetupAxisLimits(ImAxis_Y1, 0.0, 1.05, ImPlotCond_Always);
        ImPlot::SetupLegend(ImPlotLocation_SouthWest);  // both lines sit near the top
        ImPlot::SetNextLineStyle(t.series[0], 2.0f);
        ImPlot::PlotLine("rows answered", floors.data(), answered.data(), static_cast<int>(floors.size()));
        ImPlot::SetNextLineStyle(t.series[2], 2.0f);
        ImPlot::PlotLine("right among them", floors.data(), accuracy.data(), static_cast<int>(floors.size()));
        ImPlot::SetNextLineStyle(t.text_dim, 1.0f);
        ImPlot::PlotInfLines("floor", &floor_, 1);
        ImPlot::EndPlot();
    }
    ui::EndCard();
}

void TestView::RenderCalibration(const TestingMetrics& m) {
    const ui::Tokens& t = ui::CurrentTokens();
    const bool yes_no = m.probability_classes == 2;
    if (yes_no) {
        static const char* const kMethods[] = {"Platt", "Isotonic", "Temperature"};
        Label("Method");
        ui::SegmentedControl("##calibration_method", kMethods, 3, &calibration_method_);
    }
    const auto method = !yes_no || calibration_method_ == 2 ? test_report::CalibrationMethod::Temperature
                        : calibration_method_ == 0          ? test_report::CalibrationMethod::Platt
                                                            : test_report::CalibrationMethod::Isotonic;
    const int positive = positive_ >= 0 ? positive_ : 1;
    const std::string key = std::to_string(shown_version_) + "/" + std::to_string(static_cast<int>(method)) + "/" +
                            std::to_string(positive);
    if (key != calibration_key_) {
        calibration_key_ = key;
        calibration_ = test_report::Calibrate(m, method, positive);
    }
    if (!calibration_.ok) {
        Wrapped(t.text_dim, calibration_.error);
        return;
    }
    if (!calibration_.headline.empty()) Wrapped(t.text, calibration_.headline);
    Wrapped(t.text_dim, calibration_.detail);
    ImGui::Spacing();
    static const char* const kViews[] = {"Before", "After"};
    ui::SegmentedControl("##calibration_view", kViews, 2, &calibration_view_);
    const Reliability& r = calibration_view_ == 0 ? calibration_.before : calibration_.after;
    std::vector<double> centres, accuracy, diagonal = {0.0, 1.0};
    for (const auto& bin : r.bins) {
        centres.push_back((bin.low + bin.high) / 2.0);
        accuracy.push_back(bin.count ? bin.accuracy : 0.0);
    }
    if (ImPlot::BeginPlot("##reliability", ImVec2(-1, 260.0f), ImPlotFlags_NoMenus | ImPlotFlags_NoLegend)) {
        ImPlot::SetupAxes(yes_no ? "the model's probability" : "the model's confidence",
                          yes_no ? "share that is it" : "share right", ImPlotAxisFlags_None, ImPlotAxisFlags_None);
        ImPlot::SetupAxisLimits(ImAxis_X1, 0.0, 1.0, ImPlotCond_Always);
        ImPlot::SetupAxisLimits(ImAxis_Y1, 0.0, 1.05, ImPlotCond_Always);
        ImPlot::SetNextFillStyle(ui::WithAlpha(t.series[0], 0.75f));
        ImPlot::PlotBars("accuracy", centres.data(), accuracy.data(), static_cast<int>(centres.size()), 0.08);
        ImPlot::SetNextLineStyle(t.text_dim, 1.0f);
        ImPlot::PlotLine("perfect", diagonal.data(), diagonal.data(), 2);
        for (const auto& bin : r.bins) {
            if (bin.count == 0) continue;
            ImPlot::Annotation((bin.low + bin.high) / 2.0, bin.accuracy, t.text_dim, ImVec2(0, -8), true, "%d", bin.count);
        }
        ImPlot::EndPlot();
    }
    Wrapped(t.text_faint, "Bars: the share right of the rows in each probability band (their counts above); the "
                          "line is perfect calibration. Several classes: temperature scaling. Yes / no: Platt (a "
                          "logistic fit) or isotonic. Fitted on the even test rows and shown on the odd ones.");
    if (keep_decision && source_ == Source::Latest) {
        const char* label = calibration_.method == test_report::CalibrationMethod::Temperature ? "Keep the temperature with the model"
                            : calibration_.method == test_report::CalibrationMethod::Platt    ? "Keep Platt's sigmoid with the model"
                                                                                               : "Keep the isotonic fit with the model";
        // A test that already used a kept calibration measured calibrated
        // probabilities: fitting on them again would stack two fits.
        const bool can_keep = !m.decision_calibrated;
        if (ui::SecondaryButton(label, can_keep,
                                "This test already used the kept calibration: Forget it and run Test again to fit a new one.")) {
            ModelDecision part;
            part.positive = positive;
            if (calibration_.method == test_report::CalibrationMethod::Temperature) {
                part.calibration = ModelDecision::Calibration::Temperature;
                part.temperature = calibration_.temperature;
            } else if (calibration_.method == test_report::CalibrationMethod::Platt) {
                part.calibration = ModelDecision::Calibration::Platt;
                part.platt_a = calibration_.platt.a;
                part.platt_b = calibration_.platt.b;
            } else {
                part.calibration = ModelDecision::Calibration::Isotonic;
                part.isotonic_x = calibration_.isotonic.x;
                part.isotonic_y = calibration_.isotonic.y;
            }
            const auto before = kept_decision ? kept_decision() : std::nullopt;
            const bool had_threshold = before && before->has_threshold;
            keep_message_ = keep_decision(part, false, true);
            keep_failed_ = !keep_message_.empty();
            if (keep_message_.empty())
                keep_message_ = std::string("Kept: the next Test, a checkpoint and an export use it.") +
                                (had_threshold ? " The threshold kept before was picked on the uncalibrated scores, so it "
                                                 "is forgotten: pick it again after the next Test."
                                               : "");
        }
    }
    RenderKeptDecision(m);
}

void TestView::RenderPredictions(const TestingMetrics& m) {
    const ui::Tokens& t = ui::CurrentTokens();
    const size_t samples = std::min(m.predictions.size(), m.ground_truth.size());
    if (samples == 0) {
        ImGui::TextColored(t.text_dim, "No predictions were kept for this run.");
        return;
    }
    if (samples > static_cast<size_t>((std::numeric_limits<int>::max)())) {
        ImGui::TextColored(t.caution, "Too many test rows for the interactive predictions list.");
        return;
    }
    const std::string all = "All " + FormatCompiledCount(static_cast<long long>(samples));
    const std::string mistakes =
        "Only mistakes " + FormatCompiledCount(static_cast<long long>(view_.mistakes.size())) + ", most confident first";
    const char* modes[] = {all.c_str(), mistakes.c_str()};
    ui::SegmentedControl("##predictions_mode", modes, 2, &predictions_mode_);
    // Images name each sample's file (TOFIX178 1.5); tables give its row.
    const bool by_file = m.row_files.size() == samples;
    const bool by_dataset = by_file || m.row_ids.size() == samples;
    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp;
    if (!ImGui::BeginTable("##predictions", by_dataset ? 5 : 4, flags)) return;
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("#", 0, 0.5f);
    if (by_dataset) ImGui::TableSetupColumn(by_file ? "File" : "Dataset row", 0, by_file ? 1.6f : 0.8f);
    ImGui::TableSetupColumn("Predicted", 0, 1.2f);
    ImGui::TableSetupColumn("Actual", 0, 1.2f);
    ImGui::TableSetupColumn("Confidence", 0, 1.2f);
    ImGui::TableHeadersRow();
    // The clipper walks the rows that are shown, so scrolling stays even with only the mistakes.
    const bool only_mistakes = predictions_mode_ == 1;
    ImGuiListClipper clipper;
    clipper.Begin(only_mistakes ? static_cast<int>(view_.mistakes.size()) : static_cast<int>(samples));
    while (clipper.Step()) {
        for (int r = clipper.DisplayStart; r < clipper.DisplayEnd; ++r) {
            const size_t i = static_cast<size_t>(only_mistakes ? view_.mistakes[static_cast<size_t>(r)] : r);
            const int predicted = m.predictions[i];
            const int actual = m.ground_truth[i];
            const float confidence = i < m.confidences.size() ? m.confidences[i] : 0.0f;
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::Text("%zu", i);
            if (by_file) {
                ImGui::TableNextColumn();
                const std::string& path = m.row_files[i];
                ImGui::TextUnformatted(std::filesystem::path(path).filename().string().c_str());
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", path.c_str());
            } else if (by_dataset) {
                ImGui::TableNextColumn();
                const std::string row = DatasetRow(m, i, samples);
                ImGui::TextUnformatted(row.c_str());
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Row %s of '%s' (1 is its first row)", row.c_str(), m.source_dataset.c_str());
            }
            ImGui::TableNextColumn();
            ImGui::TextColored(predicted == actual ? t.success : t.error, "%s", test_report::ClassName(m, predicted).c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(test_report::ClassName(m, actual).c_str());
            ImGui::TableNextColumn();
            char overlay[16];
            std::snprintf(overlay, sizeof(overlay), "%.0f%%", confidence * 100.0f);
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, confidence > 0.8f ? t.success : confidence > 0.5f ? t.warning : t.caution);
            ImGui::ProgressBar(confidence, ImVec2(-FLT_MIN, 0.0f), overlay);
            ImGui::PopStyleColor();
        }
    }
    ImGui::EndTable();
}

void TestView::ResetRegressionOrder() {
    regression_order_.Reset();
    ranking_requested_ = false;
    std::vector<int>().swap(view_.largest_errors);
}

// Called from the Predictions tab in ranked mode and from Errors. The job ticket is
// invalidated on every rebuild and when the user returns to original order.
bool TestView::PrepareRegressionOrder(size_t samples) {
    if (view_.largest_errors.size() == samples) return true;
    if (!ranking_requested_) {
        ranking_requested_ = true;
        regression_order_.Ask("Ranking regression errors", "rank", [input = Shown(), samples](LambdaTask& task) {
            RankedRows result;
            test_report::RankRegressionRows(*input, test_report::KeptRegressionRows(*input), samples, result.order, [&task] { return task.ShouldStop(); });
            if (task.ShouldStop()) result.error = "Cancelled.";
            else if (result.order.size() != samples) result.error = "Incomplete regression row order.";
            return result;
        });
    }
    if (auto ready = regression_order_.TakeAnswer("rank"); ready && ready->order.size() == samples) {
        view_.largest_errors = std::move(ready->order);
        return true;
    }
    const auto& t = ui::CurrentTokens();
    if (regression_order_.Running()) {
        Wrapped(t.text_dim, "Ranking regression errors...");
    } else {
        const auto& error = regression_order_.Error();
        Wrapped(t.warning, error.empty() ? "Ranking stopped before it finished." : error);
        if (ui::SecondaryButton("Try again##rank")) ResetRegressionOrder();
    }
    return false;
}

// Each row's error, its picture or its columns, for a model whose answer is a row.
void TestView::RenderRowErrors(const TestingMetrics& m) {
    if (!PrepareRegressionOrder(m.row_errors.size())) return;
    row_errors_.show_in_table = [this](int row) {
        row_shown_ = row;
        go_to_row_ = true;
    };
    const bool latest = source_ == Source::Latest;
    row_errors_.Render({m, view_.largest_errors, shown_version_, latest ? results_rows_ : nullptr,
                        source_ == Source::Kept ? "A kept test holds its rows' errors, not the rows: run the test again to see them beside the model's answers."
                        : latest                ? "The rows of this test cannot be read again."
                                                : "The table holds the rows' errors, not the rows: run the test to see them beside the model's answers."});
}

void TestView::RenderRegressionRows(const TestingMetrics& m) {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto kept = test_report::KeptRegressionRows(m);
    const bool go = std::exchange(go_to_row_, false);
    // Rows with an error of their own; their values are not kept when each has
    // many (regression_note).
    const bool row_errors = !m.row_errors.empty();
    const size_t samples = row_errors ? m.row_errors.size() : kept.count;
    const size_t width = static_cast<size_t>(std::max(m.regression_width, 0));
    if (kept.problem || !test_report::RegressionRows{0, samples}.FitsView()) {
        Wrapped(t.warning, kept.problem ? kept.problem : "Too many regression rows for the results table.");
        return;
    }
    const bool values = kept.count > 0 && kept.count == samples;
    if (!values) Wrapped(t.text_dim, m.regression_note.empty() ? "No rows were kept for this run." : m.regression_note);
    if (samples == 0) return;
    const std::string all = "All " + FormatCompiledCount(static_cast<long long>(samples));
    const char* modes[] = {all.c_str(), "Largest errors first"};
    if (ui::SegmentedControl("##regression_rows_mode", modes, 2, &regression_rows_mode_) && regression_rows_mode_ == 0)
        ResetRegressionOrder();
    const bool largest = regression_rows_mode_ == 1;
    if (largest && !PrepareRegressionOrder(samples)) return;
    if (width > 1)
        Wrapped(t.text_dim, std::to_string(width) + (row_errors ? " values a row: the first is shown. Row error is the root of the row's mean squared error over all of them, and the order."
                                                                : " targets: the first is shown; the order uses each row's mean |error| over all of them."));
    const bool by_dataset = m.row_ids.size() == samples;
    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp;
    if (!ImGui::BeginTable("##regression_rows", 1 + (by_dataset ? 1 : 0) + (row_errors ? 1 : 0) + (values ? 3 : 0), flags)) return;
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("#", 0, 0.5f);
    if (by_dataset) ImGui::TableSetupColumn("Dataset row", 0, 0.8f);
    if (row_errors) ImGui::TableSetupColumn("Row error", 0, 1.0f);
    if (values) {
        ImGui::TableSetupColumn("True", 0, 1.0f);
        ImGui::TableSetupColumn("Predicted", 0, 1.0f);
        ImGui::TableSetupColumn("Error", 0, 1.0f);
    }
    ImGui::TableHeadersRow();
    ImGuiListClipper clipper;
    const int count = static_cast<int>(samples);
    clipper.Begin(count);
    int go_to = -1;  // the line of the row Errors showed
    if (go) {
        const std::vector<int>& order = view_.largest_errors;
        go_to = largest ? static_cast<int>(std::find(order.begin(), order.end(), row_shown_) - order.begin()) : row_shown_;
        if (go_to >= 0 && go_to < count) clipper.IncludeItemByIndex(go_to);
    }
    while (clipper.Step()) {
        for (int r = std::max(0, clipper.DisplayStart); r < std::min(clipper.DisplayEnd, count); ++r) {
            const int row = largest ? view_.largest_errors[static_cast<size_t>(r)] : r;
            if (row < 0 || row >= count) continue;
            const size_t i = static_cast<size_t>(row);
            ImGui::TableNextRow();
            if (row == row_shown_) ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1, ui::ToU32(t.selection));
            ImGui::TableNextColumn();
            if (r == go_to) ImGui::SetScrollHereY();
            ImGui::Text("%zu", i);
            if (by_dataset) {
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(DatasetRow(m, i, samples).c_str());
            }
            if (row_errors) {
                ImGui::TableNextColumn();
                if (std::isfinite(m.row_errors[i])) ImGui::TextColored(t.warning, "%.4g", m.row_errors[i]);
            }
            if (!values) continue;
            const double truth = m.regression_truth[i * width];
            const double predicted = m.regression_predictions[i * width];
            ImGui::TableNextColumn();
            if (std::isfinite(truth)) ImGui::Text("%.4g", truth);
            ImGui::TableNextColumn();
            if (std::isfinite(predicted)) ImGui::Text("%.4g", predicted);
            ImGui::TableNextColumn();
            if (std::isfinite(predicted) && std::isfinite(truth))
                ImGui::TextColored(t.warning, "%+.4g", predicted - truth);
        }
    }
    ImGui::EndTable();
}

// Predicted vs actual, residuals vs predicted, the residual histogram (first
// target), drawn as Explore > Regression draws its plots.
void TestView::RenderRegressionPlots(const TestingMetrics& m) {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto rows = test_report::KeptRegressionRows(m);
    if (rows.problem || !rows.FitsView()) {
        Wrapped(t.warning, rows.problem ? rows.problem : "Too many regression rows for the plots.");
        return;
    }
    const size_t width = rows.width, samples = rows.count;
    if (samples == 0) {
        Wrapped(t.text_dim, m.regression_note.empty() ? "No rows were kept for this run." : m.regression_note);
        return;
    }
    if (plotted_version_ != shown_version_) {
        plotted_version_ = shown_version_;
        truth_.clear();
        predicted_.clear();
        residuals_.clear();
        truth_.reserve(samples);
        predicted_.reserve(samples);
        residuals_.reserve(samples);
        plot_bias_ = 0.0;
        for (size_t i = 0; i < samples; ++i) {
            const double truth = m.regression_truth[i * width];
            const double predicted = m.regression_predictions[i * width];
            if (!std::isfinite(truth) || !std::isfinite(predicted)) continue;
            truth_.push_back(truth);
            predicted_.push_back(predicted);
            residuals_.push_back(predicted - truth);
            plot_bias_ += residuals_.back();
        }
        if (!residuals_.empty()) {
            plot_bias_ /= static_cast<double>(residuals_.size());
            const auto [lo, hi] = std::minmax_element(residuals_.begin(), residuals_.end());
            bins_lo_ = *lo;
            bins_hi_ = *hi;
            bins_ = DataTransform::Histogram(residuals_, 24, bins_lo_, bins_hi_);
        }
    }
    if (residuals_.empty()) {
        Wrapped(t.text_dim, "No measured and predicted pairs for the first target.");
        return;
    }
    if (residuals_.size() != samples)
        Wrapped(t.text_dim, std::to_string(samples - residuals_.size()) + " rows without a complete first target were omitted.");
    static const char* const kPlots[] = {"Predicted vs actual", "Residuals vs predicted", "Residual histogram"};
    ui::SegmentedControl("##regression_plot", kPlots, 3, &plot_);
    if (width > 1) Wrapped(t.text_dim, std::to_string(width) + " targets: the first is drawn.");
    const float w = ImGui::GetContentRegionAvail().x;
    const float h = std::clamp(ImGui::GetContentRegionAvail().y - ImGui::GetTextLineHeightWithSpacing() * 3.0f, 140.0f, 420.0f);
    switch (plot_) {
        case 1:
            explore_plot::Scatter(predicted_, residuals_, w, h, nullptr, 1, "predicted", "residual (predicted - actual)");
            Wrapped(t.text_dim, "Points spread evenly around 0, with no funnel or curve, mean the errors are about the same size everywhere.");
            break;
        case 2:
            explore_plot::Bars(bins_, bins_lo_, bins_hi_, w, h * 0.8f);
            Wrapped(t.text_dim, "Residuals (predicted - actual); their mean, the bias, is " + Fixed(plot_bias_, 4) + ".");
            break;
        default:
            explore_plot::Scatter(truth_, predicted_, w, h, nullptr, 2, "actual", "predicted");
            Wrapped(t.text_dim, "On the line: right. Above it: predicted too high; below: too low.");
            break;
    }
}

void TestView::RenderComparison() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (comparison_.rows.empty()) {
        Wrapped(t.text_dim, comparison_.note.empty() ? "One run so far. Run a second test to compare it with this one."
                                                     : comparison_.note);
        return;
    }
    Wrapped(t.text_dim, "The run before beside the latest run. Change is latest minus before; for loss, MAE and RMSE a negative "
                        "change is an improvement.");
    if (ImGui::BeginTable("##comparison", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Metric", 0, 1.4f);
        ImGui::TableSetupColumn("Before", 0, 1.0f);
        ImGui::TableSetupColumn("Latest", 0, 1.0f);
        ImGui::TableSetupColumn("Change", 0, 1.0f);
        ImGui::TableHeadersRow();
        for (const auto& row : comparison_.rows) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(row.metric.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(row.previous.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(row.latest.c_str());
            ImGui::TableNextColumn();
            ImGui::TextColored(TestToneColour(row.change_tone), "%s", row.change.c_str());
        }
        ImGui::EndTable();
    }
    if (!comparison_.note.empty()) Wrapped(t.text_dim, comparison_.note);
}

void TestView::RenderFooter(const TestingMetrics& m) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    ui::FlowRow row;
    row.Next(ui::ButtonWidth("Export CSV...", ui::ButtonSize::Small));
    if (ui::SecondaryButton("Export CSV...", true, nullptr, ui::ButtonSize::Small)) Export(false);
    row.Next(ui::ButtonWidth("Export JSON...", ui::ButtonSize::Small));
    if (ui::SecondaryButton("Export JSON...", true, nullptr, ui::ButtonSize::Small)) Export(true);
    const bool latest = source_ == Source::Latest;
    if (latest && keep) {
        const std::string blocker = keep_blocker ? keep_blocker() : std::string();
        row.Next(ui::ButtonWidth("Keep as node...", ui::ButtonSize::Small));
        if (ui::SecondaryButton("Keep as node...", blocker.empty(), blocker.c_str(), ui::ButtonSize::Small)) keep();
    }
    if (latest) {
        row.Next(ui::ButtonWidth("Clear", ui::ButtonSize::Small));
        if (ui::DangerButton("Clear", true, nullptr, ui::ButtonSize::Small)) ImGui::OpenPopup("Clear the latest test?");
    }
    if (open_decision_boundary && latest && m.Classifies()) {
        // D-d: the trained network's classes over two input columns, this test's rows on top.
        row.Next(ImGui::CalcTextSize("Decision boundary").x);
        if (ui::LinkButton("Decision boundary")) open_decision_boundary();
        if (ImGui::IsItemHovered())
            ui::Tooltip("Opens the Model window on Decision boundary: the trained network's classes over two of its "
                        "input columns, with this test's rows on top and the wrong ones ringed.");
    }
    if (run_test && latest) {
        row.Next(ui::ButtonWidth("Run test again", ui::ButtonSize::Regular));
        if (ui::PrimaryButton("Run test again")) run_test();
    }
    if (!note_.empty()) Wrapped(note_failed_ ? t.error : t.success, note_);
    if (ImGui::BeginPopupModal("Clear the latest test?", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        ImGui::TextUnformatted("The latest test and the one before it are cleared from Results.");
        ImGui::TextColored(t.text_dim, "Kept tests stay; test_predictions stays until the next test.");
        ImGui::Spacing();
        if (ui::DangerButton("Clear")) {
            results_.reset();
            results_rows_.reset();
            comparison_ = {};
            failure_.clear();
            note_.clear();
            dirty_ = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ui::SecondaryButton("Cancel")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
}

void TestView::Export(bool json) {
    const auto m = Shown();
    if (!m) return;
    const std::string folder = ExportsFolder();
    const auto path = json ? FileDialogs::SaveFile("Export Test Results", {{"JSON Files", "json"}, {"All Files", "*"}},
                                                   folder.empty() ? nullptr : folder.c_str(), "test_results.json")
                           : FileDialogs::SaveFile("Export Test Results", {{"CSV Files", "csv"}, {"All Files", "*"}},
                                                   folder.empty() ? nullptr : folder.c_str(), "test_results.csv");
    if (!path) return;
    std::string error;
    note_failed_ = !(json ? WriteTestResultsJson(*m, *path, &error) : WriteTestResultsCsv(*m, *path, &error));
    note_ = note_failed_ ? "Could not export: " + error : "Saved " + *path;
}

// ---- Export predictions (TOFIX269 269.4) -----------------------------------------

void TestView::RenderExportPredictions(const TestingMetrics& m) {
    const ui::Tokens& t = ui::CurrentTokens();
    const std::vector<RowPrediction> choices = RowPredictionChoices(m);
    if (const std::string& root = ProjectManager::Instance().GetProjectRoot(); root != export_picked_project_) {
        // Another project's table of the same name is another table.
        export_picked_project_ = root;
        export_id_picked_.clear();
        export_version_ = UINT64_MAX;
    }
    if (export_version_ != shown_version_ || export_columns_.empty()) {
        // Another run, or a tested table not loaded yet (read again each
        // frame until it is): its columns, starting on the ID column picked
        // for this table before while it has that one, else on its own. A
        // failed ID read is forgotten when the table comes back.
        const bool new_run = export_version_ != shown_version_;
        export_version_ = shown_version_;
        export_columns_ = TestedTableColumns(m.source_dataset);
        if (new_run || !export_columns_.empty()) {
            ResetExportIds();
            std::map<std::string, ColumnRole> roles;
            if (const auto entry = DatasetCatalog::Instance().Resolve(m.source_dataset))
                roles = ProjectColumnRoles().RolesFor(RoleSourceKey(entry->source_path, entry->Shown()));
            export_id_column_ = DefaultRowIdColumn(export_columns_, roles, m.source_dataset, export_id_picked_);
        }
        if (new_run && std::find(choices.begin(), choices.end(), export_kind_) == choices.end())
            export_kind_ = choices.front();
    }
    Wrapped(t.text_dim, std::string("Any model. Writes <id>,prediction: one line per test row, the tested table's ID "
                                    "column and the model's prediction") +
                            (m.time_to_event_mode ? "; for a time-to-event model the prediction is the risk score (higher = "
                                                    "event expected sooner)."
                                                  : "."));
    ImGui::Spacing();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "ID column");
    ImGui::SameLine();
    ImGui::SetNextItemWidth((std::min)(280.0f, ImGui::GetContentRegionAvail().x * 0.6f));
    const char* kRowNumber = "(dataset row)";
    if (ImGui::BeginCombo("##export_id_column", export_id_column_.empty() ? kRowNumber : export_id_column_.c_str())) {
        const auto pick = [this, &m](const std::string& column) {
            export_id_column_ = column;
            export_id_picked_[m.source_dataset] = column;
        };
        if (ImGui::Selectable(kRowNumber, export_id_column_.empty())) pick({});
        for (const auto& c : export_columns_)
            if (ImGui::Selectable(c.c_str(), c == export_id_column_)) pick(c);
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered())
        ui::Tooltip("The tested table's column written first on each line. Starts on the column with the ID role "
                    "(Data Studio > Profile), else one named id or ending in _id. What you pick stays for the next "
                    "tests of the same tested table; another table starts on its own ID column. (dataset row) writes "
                    "each row's number in the table, from 1.");
    if (export_columns_.empty() && !m.source_dataset.empty())
        Wrapped(t.text_faint, "The tested table '" + m.source_dataset + "' is not loaded; load it (its Data Input) to pick an ID column.");
    if (choices.size() > 1) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "Prediction");
        ImGui::SameLine();
        static const char* const kKinds[] = {"Class", "Probability"};
        int kind = export_kind_ == RowPrediction::Probability ? 1 : 0;
        if (ui::SegmentedControl("##export_kind", kKinds, 2, &kind))
            export_kind_ = kind == 1 ? RowPrediction::Probability : RowPrediction::Class;
        if (ImGui::IsItemHovered())
            ui::Tooltip("Class: the predicted class. Probability: P(class 1) for two classes, one column per class for more.");
    }
    if (const std::string problem = RowPredictionsProblem(m, export_kind_); !problem.empty()) {
        Wrapped(t.warning, "Cannot export: " + problem + ".");
        return;
    }
    // The IDs, read from the tested table at the test rows (the rows are
    // copied for the task only when the key changes, not each frame).
    const std::string key = std::to_string(shown_version_) + "|" + export_id_column_;
    if (export_id_column_.empty()) {
        if (!export_ids_key_.empty()) ResetExportIds();
    } else if (key != export_ids_key_) {
        export_ids_key_ = key;
        const std::string source = m.source_dataset, column = export_id_column_;
        const auto row_ids = std::make_shared<const std::vector<int64_t>>(m.row_ids);
        export_ids_.Ask("Export predictions: read " + column, key, [source, column, row_ids](LambdaTask& task) {
            RowIds out;
            studio::GatheredColumn values;
            if (GatherTestedColumn(source, column, *row_ids, task, values, out.error, /*exact_integers=*/true)) {
                out.ids = studio::GatheredTexts(values);
                out.missing = MissingRowIds(out.ids);
            }
            return out;
        });
    }
    // The dataset row (from 1): the preview's rows only; Export writes all.
    constexpr size_t kPreviewRows = 6;
    std::vector<std::string> row_numbers;
    const std::vector<std::string>* ids = nullptr;
    size_t missing_ids = 0;
    if (export_id_column_.empty()) {
        for (size_t i = 0; i < m.row_ids.size() && i < kPreviewRows; ++i)
            row_numbers.push_back(DatasetRow(m, i, m.row_ids.size()));
        missing_ids = MissingRowIds(row_numbers);
        ids = &row_numbers;
    } else if (const RowIds* read = export_ids_.Answer(key)) {
        ids = &read->ids;
        missing_ids = read->missing;
    } else {
        if (!export_ids_.Error().empty()) {
            Wrapped(t.error, "Could not read '" + export_id_column_ + "': " + export_ids_.Error());
            if (ui::SecondaryButton("Try again##export_ids")) ResetExportIds();
        } else {
            Wrapped(t.text_dim, std::string(ICON_FA_SPINNER) + " Reading '" + export_id_column_ + "'...");
        }
        return;
    }
    const std::string id_header = export_id_column_.empty() ? std::string("row") : export_id_column_;
    const std::string preview = RowPredictionsCsv(m, export_kind_, id_header, *ids, kPreviewRows);
    if (preview.empty()) {
        Wrapped(t.warning, "Cannot preview predictions. Check the row IDs and model outputs for missing or nonfinite values.");
        return;
    }
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_input);
    const float lines = static_cast<float>(std::count(preview.begin(), preview.end(), '\n'));
    ImGui::BeginChild("##export_preview", ImVec2(0.0f, ImGui::GetTextLineHeightWithSpacing() * (lines + 0.6f)),
                      ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::TextUnformatted(preview.c_str());
    ImGui::EndChild();
    ImGui::PopStyleColor();
    Wrapped(t.text_faint, "The first lines of " + std::to_string(RowPredictionRows(m, export_kind_)) + " test rows.");
    // IDs missing in the column (counted once, when read): the export refused.
    const std::string missing = MissingRowIdsText(missing_ids, export_id_column_);
    if (!missing.empty()) Wrapped(t.warning, missing + ".");
    ImGui::Spacing();
    if (ui::PrimaryButton("Export CSV...##export_predictions", missing.empty(), "Some test rows have no ID"))
        ExportPredictions(m);
}

void TestView::ResetExportIds() {
    export_ids_.Reset();
    export_ids_key_.clear();
}

void TestView::ExportPredictions(const TestingMetrics& m) {
    std::vector<std::string> row_numbers;
    const std::vector<std::string>* ids = nullptr;
    const std::string key = std::to_string(shown_version_) + "|" + export_id_column_;
    if (export_id_column_.empty()) {
        row_numbers.reserve(m.row_ids.size());
        for (size_t i = 0; i < m.row_ids.size(); ++i) row_numbers.push_back(DatasetRow(m, i, m.row_ids.size()));
        ids = &row_numbers;
    } else if (const RowIds* read = export_ids_.Answer(key)) {
        ids = &read->ids;
    }
    if (!ids) return;
    const std::string folder = ExportsFolder();
    const auto path = FileDialogs::SaveFile("Export predictions", {{"CSV Files", "csv"}, {"All Files", "*"}},
                                            folder.empty() ? nullptr : folder.c_str(), "predictions.csv");
    if (!path) return;
    std::string error;
    const std::string id_header = export_id_column_.empty() ? std::string("row") : export_id_column_;
    note_failed_ = !WriteRowPredictionsCsv(m, export_kind_, id_header, *ids, *path, &error);
    note_ = note_failed_ ? "Could not export: " + error : "Saved " + *path;
}

// ---- Errors (TOFIX129 D11) ----------------------------------------------------

TestView::~TestView() { ReleaseThumbnails(); }

void TestView::ReleaseThumbnails() {
    for (auto& [sample, texture] : thumbnails_) model_images::ReleaseTexture(texture);
    thumbnails_.clear();
}

void TestView::RenderErrors(const TestingMetrics& m) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (thumbnails_version_ != shown_version_) {
        thumbnails_version_ = shown_version_;
        errors_pair_ = -1;
        errors_message_.clear();
    }
    Wrapped(t.text, test_report::ErrorsHeadline(m, view_));
    if (view_.mistakes.empty()) return;

    std::map<int, const TestingMetrics::KeptInput*> kept;
    for (const auto& input : m.kept_inputs) kept[input.sample] = &input;
    const int first = view_.mistakes.front();
    const bool can_explain = explain_sample && kept.count(first) && source_ == Source::Latest;
    if (ui::SecondaryButton("Explain the first in the Model window", can_explain,
                            source_ != Source::Latest ? "Explain shows the latest test's rows with the model in use."
                                                      : "The test did not keep this row's input."))
        explain_sample(first);
    ImGui::SameLine();
    if (ui::SecondaryButton("Save the wrong rows as a table")) {
        errors_message_ = SaveTestRows(m, view_.mistakes, "test_wrong_rows");
        if (errors_message_.empty())
            errors_message_ = "Saved " + FormatCompiledCount(static_cast<long long>(view_.mistakes.size())) +
                              " wrong rows as the session table 'test_wrong_rows' (Data Studio lists it).";
    }
    if (!errors_message_.empty()) Wrapped(t.text_dim, errors_message_);

    // Mistakes by pair.
    ImGui::Spacing();
    ImGui::TextColored(t.text_dim, "Mistakes by pair");
    const auto pairs = test_report::MistakePairs(m);
    const std::string all = std::to_string(view_.mistakes.size());
    if (ui::FilterChip("##pair_all", "All", all.c_str(), errors_pair_ < 0)) errors_pair_ = -1;
    for (size_t p = 0; p < pairs.size() && p < 12; ++p) {
        const std::string label = test_report::ClassName(m, pairs[p].truth) + " \xE2\x86\x92 " +
                                  test_report::ClassName(m, pairs[p].predicted);
        const std::string count = std::to_string(pairs[p].count);
        const float width = ui::FilterChipWidth(label.c_str(), count.c_str());
        ImGui::SameLine();
        if (ImGui::GetContentRegionAvail().x < width) ImGui::NewLine();
        ImGui::PushID(static_cast<int>(p));
        if (ui::FilterChip("##pair", label.c_str(), count.c_str(), errors_pair_ == static_cast<int>(p)))
            errors_pair_ = errors_pair_ == static_cast<int>(p) ? -1 : static_cast<int>(p);
        ImGui::PopID();
    }

    // The most confident mistakes (of the pair), with their inputs.
    ImGui::Spacing();
    const std::vector<size_t>& shape = m.kept_input_shape;
    const bool images = shape.size() == 3;
    const float card = images ? 150.0f : 220.0f;
    const int columns = std::max(1, static_cast<int>(ImGui::GetContentRegionAvail().x / (card + 12.0f)));
    int shown = 0;
    if (ImGui::BeginTable("##worst_errors", columns, ImGuiTableFlags_SizingFixedFit)) {
        for (int i : view_.mistakes) {
            if (shown >= 24) break;
            const size_t s = static_cast<size_t>(i);
            if (errors_pair_ >= 0 && static_cast<size_t>(errors_pair_) < pairs.size() &&
                (m.ground_truth[s] != pairs[errors_pair_].truth || m.predictions[s] != pairs[errors_pair_].predicted))
                continue;
            ++shown;
            ImGui::TableNextColumn();
            ImGui::PushID(i);
            const auto input = kept.find(i);
            if (images && input != kept.end()) {
                unsigned int& texture = thumbnails_[i];
                if (!texture)
                    texture = model_images::Upload(model_images::InputPicture(input->second->values, shape[0], shape[1],
                                                                              shape[2], static_cast<int>(card)));
                if (texture) ImGui::Image(static_cast<ImTextureID>(static_cast<intptr_t>(texture)), ImVec2(card, card));
            } else if (input != kept.end()) {
                std::string values;
                for (size_t v = 0; v < input->second->values.size() && v < 6; ++v) {
                    char text[24];
                    std::snprintf(text, sizeof(text), "%s%.3g", v ? ", " : "", input->second->values[v]);
                    values += text;
                }
                if (input->second->values.size() > 6) values += ", ...";
                ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + card);
                ImGui::TextColored(t.text_dim, "%s", values.c_str());
                ImGui::PopTextWrapPos();
            }
            const std::string row = s < m.row_ids.size() ? "row " + std::to_string(DatasetRowNumber(m.row_ids[s])) : "sample " + std::to_string(i);
            ImGui::TextUnformatted(row.c_str());
            ImGui::TextColored(t.caution, "%s, read as %s",
                               WithArticle(test_report::ClassName(m, m.ground_truth[s])).c_str(),
                               test_report::ClassName(m, m.predictions[s]).c_str());
            ImGui::TextColored(t.text_dim, "%.1f %% sure", (s < m.confidences.size() ? m.confidences[s] : 0.0f) * 100.0f);
            if (explain_sample && input != kept.end() && source_ == Source::Latest && ui::LinkButton("Explain"))
                explain_sample(i);
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    Wrapped(t.text_faint, "The most confident mistakes" +
                              std::string(view_.mistakes.size() > 24 ? " (24 shown; Predictions lists them all)" : "") +
                              ". A table model shows a row's first values instead of an image.");
}

void TestView::RenderKeptDecision(const TestingMetrics& m) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (!m.decision_applied.empty()) Wrapped(t.text_dim, "This test used the model's kept " + m.decision_applied + ".");
    if (kept_decision && source_ == Source::Latest) {
        const auto kept = kept_decision();
        if (kept && !kept->Empty()) {
            std::vector<std::string> names;
            for (size_t c = 0; c < m.per_class_metrics.size(); ++c) names.push_back(test_report::ClassName(m, static_cast<int>(c)));
            Wrapped(t.text, "Kept with the model: " + DescribeModelDecision(*kept, names) + ".");
            ImGui::SameLine();
            if (keep_decision && ui::LinkButton("Forget")) {
                keep_message_ = keep_decision(ModelDecision{}, false, false);
                keep_failed_ = !keep_message_.empty();
                if (keep_message_.empty()) keep_message_ = "Forgotten: the next Test uses the model's own scores.";
            }
        }
    }
    if (!keep_message_.empty()) Wrapped(keep_failed_ ? t.warning : t.text_dim, keep_message_);
}

}  // namespace cyxwiz
