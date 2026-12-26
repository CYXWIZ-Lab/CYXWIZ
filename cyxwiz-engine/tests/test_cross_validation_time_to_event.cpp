// Cross-validation of a time-to-event graph (Cox Loss; TOFIX272 272.2). The
// graph is a Dense log risk trained with the Cox Loss on a made-up table
// (time, event, three measures, a strata column); the runner trains it fold
// by fold and scores each held-out fold by its C-index. Checked: each fold
// keeps the event share (within a row), early stopping by the validation
// C-index stops a fold, the fold is scored with the restored best epoch,
// 5 folds x 3 repeats give 15 trainings with new folds in each repeat, the
// table and the CSV hold C-index columns and no accuracy, and the refusals
// (given folds with repeats, a learning curve, too few events, too few in a
// validation part) are in words. A validation part keeps the event share
// even when the folds are not stratified, and a fold's checkpoints are gone
// once it is scored. Last, the Data Split's Stratified for a time-to-event
// graph keeps each part's share of events (owner D7), with the same parts
// for the table in memory and on disk.
#include "oracle/training_oracle_test.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/cross_validation_presentation.h"
#include "../src/core/cross_validation_runner.h"
#include "../src/core/graph_training_job.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_input_preparation.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/io/file.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <set>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

// A fixed pseudo-random stream (the same rows on every platform).
struct Stream {
    uint64_t state;
    double Next() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>((state >> 11) & ((1ull << 53) - 1)) / static_cast<double>(1ull << 53);
    }
    double Normal() {
        const double u = std::max(Next(), 1e-12), v = Next();
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
    }
};

// `rows` made-up rows: an id; x1, x2, x3; a log risk 0.8 x1 - 0.5 x2; an
// exponential time to the event, censored at a follow-up of 20 to 220 (a
// shorter one gives few events); variant A / B.
std::shared_ptr<arrow::Table> MakeRows(int rows, double follow_scale = 1.0) {
    Stream r{269};
    arrow::DoubleBuilder x1, x2, x3, duration;
    arrow::Int64Builder event, id;
    arrow::StringBuilder variant;
    for (int i = 0; i < rows; ++i) {
        const double a = r.Normal(), b = r.Normal(), c = r.Normal();
        const double rate = 0.01 * std::exp(0.8 * a - 0.5 * b);
        const double time = -std::log(std::max(r.Next(), 1e-12)) / rate;
        const double follow = (20.0 + 200.0 * r.Next()) * follow_scale;
        (void)id.Append(i);
        (void)x1.Append(a);
        (void)x2.Append(b);
        (void)x3.Append(c);
        (void)duration.Append(std::max(std::round(std::min(time, follow) * 10.0) / 10.0, 0.1));
        (void)event.Append(time <= follow ? 1 : 0);
        (void)variant.Append(r.Next() < 0.5 ? "A" : "B");
    }
    std::vector<std::shared_ptr<arrow::Array>> arrays(7);
    (void)id.Finish(&arrays[0]);
    (void)x1.Finish(&arrays[1]);
    (void)x2.Finish(&arrays[2]);
    (void)x3.Finish(&arrays[3]);
    (void)duration.Finish(&arrays[4]);
    (void)event.Finish(&arrays[5]);
    (void)variant.Finish(&arrays[6]);
    return arrow::Table::Make(arrow::schema({arrow::field("id", arrow::int64()), arrow::field("x1", arrow::float64()),
                                             arrow::field("x2", arrow::float64()), arrow::field("x3", arrow::float64()),
                                             arrow::field("duration", arrow::float64()), arrow::field("event", arrow::int64()),
                                             arrow::field("variant", arrow::utf8())}),
                              arrays);
}

bool WriteParquet(const std::shared_ptr<arrow::Table>& table, const fs::path& path) {
    auto out = arrow::io::FileOutputStream::Open(path.string());
    return out.ok() && parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *out, 1000).ok() && (*out)->Close().ok();
}

// Data Input (time `duration`, event `event`, id an Id, variant a Group) ->
// Data Split 70 / 15 / 15 -> Loader (full batch; early stopping after
// `patience` epochs without a better validation C-index, 0 never) -> Dense 1
// -> Cox Loss -> SGD.
nlohmann::json CoxGraph(int epochs, int batch, const std::string& strata, int patience, bool stratified) {
    using gui::NodeType;
    nlohmann::json nodes = nlohmann::json::array();
    const auto add = [&nodes](int id, NodeType type, const char* name, nlohmann::json parameters) {
        nodes.push_back({{"id", id}, {"type", static_cast<int>(type)}, {"name", name}, {"parameters", parameters}});
    };
    add(1, NodeType::DataInput, "Rows",
        {{"dataset_name", "tte_rows"}, {"file_category", "tabular"}, {"file_type", "parquet"}, {"label_column", "duration"},
         {"event_column", "event"}, {"column_roles", R"({"id":"id","variant":"group"})"}});
    add(2, NodeType::DataSplit, "Split",
        {{"seed", "7"}, {"train_ratio", "0.7"}, {"val_ratio", "0.15"}, {"test_ratio", "0.15"},
         {"stratified", stratified ? "true" : "false"}});
    add(3, NodeType::DataLoader, "Loader",
        {{"batch_size", std::to_string(batch)}, {"epochs", std::to_string(epochs)}, {"shuffle", "false"}, {"seed", "7"},
         {"model_seed", "7"}, {"early_stopping_patience", std::to_string(patience)}});
    add(4, NodeType::Dense, "Log risk", {{"units", "1"}});
    add(5, NodeType::CoxLoss, "Cox Loss", {{"ties", "breslow"}, {"strata_column", strata}});
    add(6, NodeType::SGD, "SGD", {{"learning_rate", "0.1"}});
    nlohmann::json links = nlohmann::json::array();
    int link_id = 1;
    const auto link = [&](int from, int from_index, int to, int to_index) {
        links.push_back({{"id", link_id}, {"from_node", from}, {"from_pin", 100 + link_id}, {"from_pin_index", from_index},
                         {"to_node", to}, {"to_pin", 200 + link_id}, {"to_pin_index", to_index}, {"link_type", 0}});
        ++link_id;
    };
    link(1, 0, 2, 0);
    link(2, 0, 3, 0);
    link(3, 0, 4, 0);
    link(4, 0, 5, 0);
    link(3, 1, 5, 1);
    link(5, 0, 6, 0);
    return {{"version", "1.0"}, {"data_boundary_version", 2}, {"nodes", nodes}, {"links", links}};
}

struct Prepared {
    cyxwiz::PreparedGraphJob job;
    std::shared_ptr<cyxwiz::ArrowDataset> table;
    std::string error;
};

Prepared Prepare(const fs::path& parquet, int epochs, int batch, const std::string& strata, int patience = 0,
                 bool stratified = false) {
    Prepared p;
    cyxwiz::GraphTrainingJobRequest request;
    request.graph_json = CoxGraph(epochs, batch, strata, patience, stratified).dump();
    request.dataset_files["tte_rows"] = parquet.string();
    const auto refused = cyxwiz::PrepareGraphJob(request, p.job);
    if (!refused.error.empty()) {
        p.error = refused.error;
        return p;
    }
    const auto it = p.job.datasets.find("tte_rows");
    if (it != p.job.datasets.end()) p.table = it->second;
    else p.error = "the prepared job has no table";
    return p;
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_cross_validation_time_to_event")) return 1;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_cross_validation_time_to_event";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    const fs::path parquet = work / "tte_rows.parquet";
    const auto rows = MakeRows(400);
    Check(WriteParquet(rows, parquet), "rows written (" + std::to_string(rows->num_rows()) + ")");

    // The ids of a fold's table (its "id" column).
    const auto ids_of = [](const std::shared_ptr<arrow::Table>& table) {
        std::vector<int64_t> ids;
        const auto column = table ? table->GetColumnByName("id") : nullptr;
        if (!column) return ids;
        for (const auto& chunk : column->chunks()) {
            const auto values = std::static_pointer_cast<arrow::Int64Array>(chunk);
            for (int64_t i = 0; i < values->length(); ++i) ids.push_back(values->Value(i));
        }
        return ids;
    };

    std::cout << "each fold keeps the event share; the fold is scored with the restored best epoch\n";
    {
        const int epochs = 60;
        const Prepared p = Prepare(parquet, epochs, 280, "variant");
        Check(p.error.empty() && p.table, "graph prepared" + (p.error.empty() ? "" : ": " + p.error));
        if (p.table) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 5;
            std::vector<cyxwiz::CrossValidationFoldData> data;
            cyxwiz::CrossValidationCallbacks callbacks;
            callbacks.on_fold_data = [&data](const cyxwiz::CrossValidationFoldData& d) { data.push_back(d); };
            const auto r = cyxwiz::RunCrossValidation(p.job.config, p.table, "duration", epochs, 280, settings, callbacks);
            Check(r.ok && r.runs.size() == 5 && data.size() == 5,
                  "five folds trained and scored" + (r.error.empty() ? "" : ": " + r.error));
            Check(r.kind == cyxwiz::CrossValidationTarget::TimeToEvent && r.validation_part && r.strata_column == "variant",
                  "scored as time to event, with a validation part (on by default) and the Cox Loss's strata");
            int64_t held_out_events = 0;
            for (const auto& run : r.runs) {
                // Each fold's share of events within one row of the table's.
                const double expected = static_cast<double>(r.events) * static_cast<double>(run.val_rows) / static_cast<double>(r.rows);
                Check(std::abs(static_cast<double>(run.val.events) - expected) <= 1.0 + 1e-9,
                      "fold " + std::to_string(run.fold) + ": " + std::to_string(run.val.events) + " events in " +
                          std::to_string(run.val_rows) + " held-out rows (table's share: " + std::to_string(expected) + ")");
                held_out_events += run.val.events;
                Check(run.val.c_index && *run.val.c_index > 0.6 && run.val.strata.size() == 2,
                      "fold " + std::to_string(run.fold) + ": C-index " + run.val.c_index_text);
                Check(run.fit_val_rows > 0 && run.best_epoch >= 1 && run.best_epoch <= epochs && run.epochs == epochs,
                      "fold " + std::to_string(run.fold) + ": " + std::to_string(run.fit_val_rows) + " validation rows, best epoch " +
                          std::to_string(run.best_epoch) + " of " + std::to_string(run.epochs) + " (no early stopping)");
            }
            Check(held_out_events == r.events, "every event is held out once (" + std::to_string(r.events) + ")");
            for (size_t i = 0; i < data.size() && i < r.runs.size(); ++i) {
                const auto& d = data[i];
                const auto first_best = std::max_element(d.val_c_index_history.begin(), d.val_c_index_history.end());
                const int argmax = first_best == d.val_c_index_history.end()
                                       ? 0
                                       : static_cast<int>(first_best - d.val_c_index_history.begin()) + 1;
                Check(d.restored_epoch == r.runs[i].best_epoch && d.restored_epoch == argmax &&
                          r.runs[i].best_val_c_index &&
                          std::abs(*r.runs[i].best_val_c_index - *first_best) < 1e-6,
                      "fold " + std::to_string(d.fold) + ": the restored epoch (" + std::to_string(d.restored_epoch) +
                          ") is the first with the best validation C-index (" + std::to_string(argmax) + ")");
                Check(d.validated_rows == r.runs[i].fit_val_rows, "fold " + std::to_string(d.fold) + ": its validation part is validated");
            }
            // The scored weights are the best epoch's: the same folds trained
            // for that many epochs score the fold the same.
            size_t k = 0;
            while (k < r.runs.size() && r.runs[k].best_epoch >= epochs) ++k;
            Check(k < r.runs.size(), "a fold whose best epoch comes before the last");
            if (k < r.runs.size()) {
                const int best = r.runs[k].best_epoch;
                const Prepared shorter = Prepare(parquet, best, 280, "variant");
                const auto again = shorter.table ? cyxwiz::RunCrossValidation(shorter.job.config, shorter.table, "duration", best,
                                                                              280, settings)
                                                 : cyxwiz::CrossValidationOutcome{};
                Check(again.ok && again.runs.size() == r.runs.size() && again.runs[k].val.c_index && r.runs[k].val.c_index &&
                          std::abs(*again.runs[k].val.c_index - *r.runs[k].val.c_index) < 1e-6,
                      "fold " + std::to_string(k + 1) + " scored with epoch " + std::to_string(best) + " of " +
                          std::to_string(epochs) + ": " + r.runs[k].val.c_index_text + ", trained for " +
                          std::to_string(best) + " epochs: " + (again.runs.size() > k ? again.runs[k].val.c_index_text : again.error));
            }
            // The table and the CSV: C-index columns, no accuracy.
            const auto table = cyxwiz::CrossValidationTable(r);
            std::set<std::string> names;
            if (table)
                for (const auto& field : table->schema()->fields()) names.insert(field->name());
            for (const char* name : {"repeat", "fold", "train_rows", "fit_val_rows", "val_rows", "best_epoch", "val_events",
                                     "val_c_index", "val_c_index_A", "val_c_index_B", "best_val_c_index"})
                Check(names.count(name) == 1, std::string("the table has ") + name);
            for (const char* name : {"val_accuracy", "val_macro_f1", "val_loss", "val_mae", "val_rmse", "val_r2"})
                Check(names.count(name) == 0, std::string("the table has no ") + name);
            const std::string csv = cyxwiz::folds_view::OutcomeCsv(r);
            const std::string header = csv.substr(0, csv.find('\n'));
            Check(header.find("val_c_index") != std::string::npos && header.find("accuracy") == std::string::npos &&
                      header.find("macro_f1") == std::string::npos && header.find("loss") == std::string::npos,
                  "the CSV's columns: " + header);
            Check(csv.find("# kind,time_to_event") != std::string::npos && csv.find("# strata column,variant") != std::string::npos,
                  "the CSV names the kind and the strata column");
        }
    }

    std::cout << "early stopping by the validation C-index stops a fold\n";
    {
        const int epochs = 400;
        const Prepared p = Prepare(parquet, epochs, 280, "", 3);
        if (p.table) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 4;
            const auto r = cyxwiz::RunCrossValidation(p.job.config, p.table, "duration", epochs, 280, settings);
            Check(r.ok && r.runs.size() == 4 && r.strata_column.empty(), "four folds, no strata" + (r.error.empty() ? "" : ": " + r.error));
            int stopped = 0;
            for (const auto& run : r.runs) {
                if (run.epochs < epochs && run.epochs <= run.best_epoch + 3) ++stopped;
                Check(run.val.strata.empty(), "fold " + std::to_string(run.fold) + ": one C-index, " + run.val.c_index_text);
            }
            Check(stopped >= 1, std::to_string(stopped) + " of 4 folds stopped 3 epochs after their best validation C-index");
        }
    }

    std::cout << "5 folds x 3 repeats: 15 trainings, new folds in each repeat\n";
    {
        const Prepared p = Prepare(parquet, 10, 280, "variant");
        if (p.table) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 5;
            settings.repeats = 3;
            std::map<int, std::map<int64_t, int>> fold_of_id;  // repeat -> id -> fold
            std::map<int, size_t> held_out_rows;
            // A fold's checkpoints leave once it is scored: when a training
            // starts, no earlier one's folder is left in the run's scratch.
            const auto started = fs::file_time_type::clock::now() - std::chrono::seconds(1);
            int leftover = 0, checked = 0;
            bool own_folder_seen = false;
            cyxwiz::CrossValidationCallbacks callbacks;
            callbacks.on_progress = [&](const cyxwiz::CrossValidationProgress& progress) {
                if (progress.epoch != 0 || progress.run < 2) return;
                ++checked;
                std::error_code walk;
                const fs::path root = fs::temp_directory_path() / "cyxwiz_cross_validation";
                // This process's folders: another one may be cross-validating too.
#ifdef _WIN32
                const std::string own = std::to_string(_getpid()) + "_";
#else
                const std::string own = std::to_string(getpid()) + "_";
#endif
                bool found = false;
                for (auto it = fs::directory_iterator(root, walk); !walk && it != fs::directory_iterator(); it.increment(walk)) {
                    if (it->path().filename().string().rfind(own, 0) != 0) continue;
                    if (!it->is_directory(walk) || fs::last_write_time(it->path(), walk) < started) continue;
                    found = true;
                    for (int earlier = 1; earlier < progress.run; ++earlier)
                        if (fs::exists(it->path() / ("run_" + std::to_string(earlier)), walk)) ++leftover;
                }
                own_folder_seen = own_folder_seen || found;
            };
            callbacks.on_fold_data = [&](const cyxwiz::CrossValidationFoldData& d) {
                for (const int64_t id : ids_of(d.held_out)) {
                    fold_of_id[d.repeat][id] = d.fold;
                    ++held_out_rows[d.repeat];
                }
            };
            const auto r = cyxwiz::RunCrossValidation(p.job.config, p.table, "duration", 10, 280, settings, callbacks);
            Check(r.ok && r.runs.size() == 15 && r.repeats == 3, "15 trainings" + (r.error.empty() ? "" : ": " + r.error));
            for (int repeat = 1; repeat <= 3; ++repeat) {
                std::set<int> folds;
                for (const auto& run : r.runs)
                    if (run.repeat == repeat) folds.insert(run.fold);
                Check(folds.size() == 5 && fold_of_id[repeat].size() == static_cast<size_t>(r.rows) &&
                          held_out_rows[repeat] == static_cast<size_t>(r.rows),
                      "repeat " + std::to_string(repeat) + ": 5 folds hold out each of the " + std::to_string(r.rows) +
                          " rows once");
            }
            const auto moved = [&](int a, int b) {
                size_t differ = 0;
                for (const auto& [id, fold] : fold_of_id[a]) differ += fold_of_id[b][id] != fold;
                return differ;
            };
            Check(moved(1, 2) > 0 && moved(2, 3) > 0 && moved(1, 3) > 0,
                  "each repeat draws new folds (" + std::to_string(moved(1, 2)) + " rows change fold from repeat 1 to 2)");
            const auto view = cyxwiz::folds_view::BuildCrossValidationView(r);
            Check(view.headline.find("over 5 folds \xC3\x97 3 repeats") != std::string::npos, "headline: " + view.headline);
            Check(own_folder_seen, "the folds' checkpoints are in a folder of this process");
            Check(checked == 14 && leftover == 0, "no earlier fold's checkpoints are left when a fold starts (" +
                                                      std::to_string(checked) + " starts checked, " + std::to_string(leftover) + " left)");
        }
    }

    std::cout << "the validation part keeps the event share with the folds unstratified\n";
    {
        const Prepared p = Prepare(parquet, 3, 280, "");
        if (p.table) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 4;
            settings.stratified = false;
            std::vector<cyxwiz::CrossValidationFoldData> data;
            cyxwiz::CrossValidationCallbacks callbacks;
            callbacks.on_fold_data = [&data](const cyxwiz::CrossValidationFoldData& d) { data.push_back(d); };
            const auto r = cyxwiz::RunCrossValidation(p.job.config, p.table, "duration", 3, 280, settings, callbacks);
            Check(r.ok && data.size() == 4, "four unstratified folds" + (r.error.empty() ? "" : ": " + r.error));
            for (const auto& d : data) {
                const auto column = d.train ? d.train->GetColumnByName(cyxwiz::kSplitPartitionColumn) : nullptr;
                const auto events = d.train ? d.train->GetColumnByName("event") : nullptr;
                double part_rows = 0.0, part_events = 0.0, all_events = 0.0;
                if (column && events) {
                    auto marks = arrow::compute::Cast(column, arrow::int64());
                    for (int64_t i = 0; marks.ok() && i < d.train->num_rows(); ++i) {
                        const auto mark = std::static_pointer_cast<arrow::Int64Scalar>(*marks->chunked_array()->GetScalar(i));
                        const auto event = std::static_pointer_cast<arrow::Int64Scalar>(*events->GetScalar(i));
                        all_events += static_cast<double>(event->value);
                        if (mark->value == 1) {
                            part_rows += 1.0;
                            part_events += static_cast<double>(event->value);
                        }
                    }
                }
                const double expected = all_events * part_rows / static_cast<double>(d.train ? d.train->num_rows() : 1);
                Check(part_rows > 0.0 && std::abs(part_events - expected) <= 1.0 + 1e-9,
                      "fold " + std::to_string(d.fold) + ": its validation part holds " + std::to_string(static_cast<int>(part_events)) +
                          " events in " + std::to_string(static_cast<int>(part_rows)) + " rows (its training rows' share: " +
                          std::to_string(expected) + ")");
            }
        }
    }

    std::cout << "refusals in words\n";
    {
        const Prepared p = Prepare(parquet, 5, 280, "variant");
        if (p.table) {
            cyxwiz::CrossValidationSettings given;
            given.folds = 5;
            given.repeats = 2;
            given.fold_of_row.assign(static_cast<size_t>(p.table->GetArrowTable()->num_rows()), 1);
            const auto r = cyxwiz::RunCrossValidation(p.job.config, p.table, "duration", 5, 280, given);
            Check(!r.ok && r.error.find("set Repeats to 1") != std::string::npos, "a fold column with repeats: " + r.error);
            cyxwiz::CrossValidationSettings curve;
            curve.folds = 5;
            curve.train_shares = {0.5, 1.0};
            const auto c = cyxwiz::RunCrossValidation(p.job.config, p.table, "duration", 5, 280, curve);
            Check(!c.ok && c.error.find("C-index") != std::string::npos && c.error.find("learning curve") != std::string::npos,
                  "a time-to-event learning curve: " + c.error);
            // A strata column the table does not have (a graph saved before
            // By strata kept "(none)"): refused before anything trains.
            cyxwiz::CrossValidationSettings missing;
            missing.folds = 5;
            missing.strata_column = std::string("(none)");
            int trained = 0;
            cyxwiz::CrossValidationCallbacks count;
            count.on_run = [&trained](const cyxwiz::CrossValidationRun&) { ++trained; };
            const auto m = cyxwiz::RunCrossValidation(p.job.config, p.table, "duration", 5, 280, missing, count);
            Check(!m.ok && trained == 0 &&
                      m.error == "the Cross-Validation strata column '(none)' is not a column of the prepared table: pick one "
                                 "of its columns, or turn By strata off",
                  "a strata column not in the table: " + m.error);
        }
        // A short follow-up: few events.
        const fs::path few = work / "few_events.parquet";
        const auto rows_few = MakeRows(400, 0.02);
        Check(WriteParquet(rows_few, few), "rows with few events written");
        const Prepared q = Prepare(few, 5, 280, "");
        if (q.table) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 10;
            const auto r = cyxwiz::RunCrossValidation(q.job.config, q.table, "duration", 5, 280, settings);
            Check(!r.ok && r.error.rfind("Too few events for 10 folds: the smallest fold would hold", 0) == 0,
                  "too few events: " + r.error);
            // Enough in each fold, too few in a validation part: refused before
            // anything trains.
            settings.folds = 2;
            int trained = 0;
            cyxwiz::CrossValidationCallbacks count;
            count.on_run = [&trained](const cyxwiz::CrossValidationRun&) { ++trained; };
            const auto v = cyxwiz::RunCrossValidation(q.job.config, q.table, "duration", 5, 280, settings, count);
            Check(!v.ok && trained == 0 && v.error.rfind("Too few events in a validation part: fold ", 0) == 0,
                  "too few events in a validation part: " + v.error);
        }
    }

    std::cout << "the Data Split's Stratified keeps each part's share of events\n";
    {
        const Prepared p = Prepare(parquet, 1, 280, "", 0, true);
        Check(p.error.empty() && p.table, "stratified graph prepared" + (p.error.empty() ? "" : ": " + p.error));
        if (p.table) {
            cyxwiz::TrainingConfiguration config = p.job.config;
            config.prefetch_factor = 0;
            Check(config.stratified, "the split is stratified");
            const auto table = p.table->GetArrowTable();
            std::vector<int64_t> events;
            for (const auto& chunk : table->GetColumnByName("event")->chunks()) {
                const auto values = std::static_pointer_cast<arrow::Int64Array>(chunk);
                for (int64_t i = 0; i < values->length(); ++i) events.push_back(values->Value(i));
            }
            const double all = static_cast<double>(std::count(events.begin(), events.end(), int64_t{1}));
            const double n = static_cast<double>(events.size());
            cyxwiz::TrainingBatcherSet batchers = cyxwiz::BuildArrowTrainingBatchers(config, p.table, "duration", 280);
            const std::pair<const char*, cyxwiz::IBatcher*> parts[] = {
                {"training", batchers.train}, {"validation", batchers.val}, {"test", batchers.test}};
            for (const auto& [name, batcher] : parts) {
                size_t part_rows = 0, part_events = 0;
                if (batcher) {
                    batcher->Reset();
                    while (!batcher->IsEpochComplete()) {
                        const cyxwiz::Batch batch = batcher->GetNextBatch();
                        if (!batch.IsValid()) break;
                        for (const int64_t row : batch.row_ids) {
                            ++part_rows;
                            if (events.at(static_cast<size_t>(row)) == 1) ++part_events;
                        }
                    }
                }
                const double expected = all * static_cast<double>(part_rows) / n;
                Check(part_rows > 0 && std::abs(static_cast<double>(part_events) - expected) <= 1.0 + 1e-9,
                      std::string(name) + ": " + std::to_string(part_events) + " events in " + std::to_string(part_rows) +
                          " rows (the table's share: " + std::to_string(expected) + ")");
            }
            // The same table on disk (Parquet) gives the same parts.
            const auto rows_of = [](cyxwiz::IBatcher* batcher) {
                std::set<int64_t> rows;
                if (!batcher) return rows;
                batcher->Reset();
                while (!batcher->IsEpochComplete()) {
                    const cyxwiz::Batch batch = batcher->GetNextBatch();
                    if (!batch.IsValid()) break;
                    rows.insert(batch.row_ids.begin(), batch.row_ids.end());
                }
                return rows;
            };
            const auto disk = cyxwiz::ParquetBackedDataset::Open(parquet.string(), "tte_rows_on_disk");
            Check(disk != nullptr, "the rows open from Parquet");
            if (disk) {
                cyxwiz::TrainingBatcherSet on_disk = cyxwiz::BuildParquetTrainingBatchers(config, disk, "duration", 280);
                const std::pair<const char*, std::pair<cyxwiz::IBatcher*, cyxwiz::IBatcher*>> both[] = {
                    {"training", {batchers.train, on_disk.train}},
                    {"validation", {batchers.val, on_disk.val}},
                    {"test", {batchers.test, on_disk.test}}};
                for (const auto& [name, pair] : both) {
                    const auto memory_rows = rows_of(pair.first), disk_rows = rows_of(pair.second);
                    size_t disk_events = 0;
                    for (const int64_t row : disk_rows)
                        if (events.at(static_cast<size_t>(row)) == 1) ++disk_events;
                    Check(!disk_rows.empty() && disk_rows == memory_rows,
                          std::string(name) + " on disk: the same " + std::to_string(disk_rows.size()) + " rows as in memory (" +
                              std::to_string(disk_events) + " events)");
                }
            }
        }
        // The pipeline run marks the rows by the same rule: by the event column.
        gui::MLNode input{}, split{}, cox{};
        input.id = 1;
        input.type = gui::NodeType::DataInput;
        input.parameters = {{"label_column", "duration"}, {"event_column", "event"}};
        split.id = 2;
        split.type = gui::NodeType::DataSplit;
        split.parameters = {{"stratified", "true"}, {"train_ratio", "0.7"}, {"val_ratio", "0.15"}, {"test_ratio", "0.15"}};
        cox.id = 3;
        cox.type = gui::NodeType::CoxLoss;
        gui::NodePin out{}, in{};
        out.id = 11;
        in.id = 21;
        in.is_input = true;
        input.outputs = {out};
        split.inputs = {in};
        gui::NodeLink link{};
        link.id = 1;
        link.from_node = 1;
        link.from_pin = 11;
        link.to_node = 2;
        link.to_pin = 21;
        const auto policy = cyxwiz::TrainingSplitPolicyOf({input, split, cox}, {link});
        Check(policy && policy->stratified && policy->stratify_column == "event" && !policy->continuous_target,
              "the pipeline's split is stratified by the event column");
    }

    fs::remove_all(work, ec);
    const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
    Check(device_problem.empty(), "every fold on the requested device: " + device_problem);
    std::cout << (g_failures == 0 ? "cross-validation time to event: OK\n" : "cross-validation time to event: FAILED\n");
    return g_failures == 0 ? 0 : 1;
}
