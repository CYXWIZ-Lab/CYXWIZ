// Cross-validation and learning curves that train the graph (TOFIX129 D4),
// against PyTorch training the same graph on the same folds
// (reference/generate_cross_validation_fixtures.py, several seeds a fold):
// each fold's validation accuracy and loss fall inside the spread of real
// training, the learning curve's training and validation accuracy at each
// share likewise, and the row counts are exact. Then the runner's own folds:
// the graph's test rows are left out, every row used is validated once, class
// shares stay, the same seed gives the same folds, and bad settings are
// refused. A time-to-event graph (Cox Loss; TOFIX272 272.2) against PyTorch
// and lifelines on given event-stratified folds and validation parts
// (reference/generate_cross_validation_time_to_event_fixtures.py): each
// fold's held-out C-index, plain and inside the strata, falls inside the
// spread of real training with the best epoch by validation C-index
// restored, and the row and event counts are exact. Every fold starts from
// the oracle's fixed weights, so its validation C-index after each epoch,
// its best epoch, best validation C-index and held-out C-index are checked
// against PyTorch's run from the same weights. Last, the nodes: their
// settings, data passing through, the run's table on pin 1.
#include "../oracle/training_oracle_test.h"
#include "../../src/core/arrow_dataset.h"
#include "../../src/core/cross_validation_runner.h"
#include "../../src/core/graph_node_factory.h"
#include "../../src/core/graph_training_job.h"
#include "../../src/core/node_executors/training_evaluation_operator.h"
#include "../route_qualification_test_fixture.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#ifndef CYXWIZ_CROSS_VALIDATION_FIXTURE
#error "CYXWIZ_CROSS_VALIDATION_FIXTURE must name cross_validation_pytorch.json"
#endif
#ifndef CYXWIZ_CROSS_VALIDATION_TTE_FIXTURE
#error "CYXWIZ_CROSS_VALIDATION_TTE_FIXTURE must name cross_validation_time_to_event.json"
#endif

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

// The Engine against PyTorch from the same starting weights (float32 against
// float64 training): the validation C-index after each epoch and the best,
// and the held-out C-index.
constexpr double kExactHistory = 2e-3;
constexpr double kExactHeldOut = 2e-3;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

std::string Num(double v) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.4f", v);
    return text;
}

bool WritePenguins(const nlohmann::json& fixture, const fs::path& path) {
    arrow::DoubleBuilder x[4];
    arrow::Int64Builder y;
    for (const auto& row : fixture.at("x"))
        for (int c = 0; c < 4; ++c)
            if (!x[c].Append(row.at(static_cast<size_t>(c)).get<double>()).ok()) return false;
    for (const auto& label : fixture.at("y"))
        if (!y.Append(label.get<int64_t>()).ok()) return false;
    std::vector<std::shared_ptr<arrow::Array>> arrays(5);
    for (int c = 0; c < 4; ++c)
        if (!x[c].Finish(&arrays[static_cast<size_t>(c)]).ok()) return false;
    if (!y.Finish(&arrays[4]).ok()) return false;
    const auto table = arrow::Table::Make(
        arrow::schema({arrow::field("bill_length", arrow::float64()), arrow::field("bill_depth", arrow::float64()),
                       arrow::field("flipper_length", arrow::float64()), arrow::field("body_mass", arrow::float64()),
                       arrow::field("species", arrow::int64())}),
        arrays);
    auto out = arrow::io::FileOutputStream::Open(path.string());
    return out.ok() && parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *out, 1000).ok() && (*out)->Close().ok();
}

// How the graph splits: no Data Split (the default 80 / 10 / 10 shares, so a
// 10% test share), a Data Split with no test share (every row goes to the
// folds, as the oracle's folds name every row), or 70 / 10 / 20.
enum class Split { None, NoTest, Test20 };

// Data Input -> [Split] -> Loader -> Dense 16 -> ReLU -> Dense 3 -> cross
// entropy -> Adam -> Output, as the oracle's graph.
nlohmann::json PenguinsGraph(Split split, int epochs) {
    const bool with_split = split != Split::None;
    using gui::NodeType;
    nlohmann::json nodes = nlohmann::json::array();
    const auto add = [&nodes](int id, NodeType type, const char* name, nlohmann::json parameters) {
        nodes.push_back({{"id", id}, {"type", static_cast<int>(type)}, {"name", name}, {"parameters", parameters}});
    };
    add(1, NodeType::DataInput, "Penguins",
        {{"dataset_name", "penguins"}, {"file_category", "tabular"}, {"file_type", "parquet"}, {"label_column", "species"}});
    if (split == Split::NoTest)
        add(2, NodeType::DataSplit, "Split",
            {{"seed", "42"}, {"stratified", "true"}, {"train_ratio", "0.9"}, {"val_ratio", "0.1"}, {"test_ratio", "0"}});
    else
        add(2, NodeType::DataSplit, "Split",
            {{"seed", "42"}, {"stratified", "true"}, {"train_ratio", "0.7"}, {"val_ratio", "0.1"}, {"test_ratio", "0.2"}});
    add(3, NodeType::DataLoader, "Loader",
        {{"batch_size", "32"}, {"epochs", std::to_string(epochs)}, {"shuffle", "true"}, {"seed", "11"}, {"model_seed", "7"}});
    add(4, NodeType::Dense, "Dense 16", {{"units", "16"}});
    add(5, NodeType::ReLU, "ReLU", nlohmann::json::object());
    add(6, NodeType::Dense, "Classes", {{"units", "3"}});
    add(7, NodeType::CrossEntropyLoss, "Cross entropy", nlohmann::json::object());
    add(8, NodeType::Adam, "Adam", {{"learning_rate", "0.01"}});
    add(9, NodeType::Output, "Output", {{"num_classes", "3"}});
    nlohmann::json links = nlohmann::json::array();
    int link_id = 1;
    const auto link = [&](int from, int from_index, int to, int to_index) {
        links.push_back({{"id", link_id}, {"from_node", from}, {"from_pin", 100 + link_id}, {"from_pin_index", from_index},
                         {"to_node", to}, {"to_pin", 200 + link_id}, {"to_pin_index", to_index}, {"link_type", 0}});
        ++link_id;
    };
    if (with_split) {
        link(1, 0, 2, 0);
        link(2, 0, 3, 0);
    } else {
        link(1, 0, 3, 0);
    }
    link(3, 0, 4, 0);
    link(4, 0, 5, 0);
    link(5, 0, 6, 0);
    link(6, 0, 7, 0);
    link(3, 1, 7, 1);
    link(7, 0, 8, 0);
    link(8, 0, 9, 0);
    if (!with_split) nodes.erase(nodes.begin() + 1);  // no Split node
    return {{"version", "1.0"}, {"data_boundary_version", 2}, {"nodes", nodes}, {"links", links}};
}

struct Prepared {
    cyxwiz::PreparedGraphJob job;
    std::shared_ptr<cyxwiz::ArrowDataset> table;
    std::string error;
};

Prepared Prepare(const fs::path& parquet, Split split, int epochs) {
    Prepared p;
    cyxwiz::GraphTrainingJobRequest request;
    request.graph_json = PenguinsGraph(split, epochs).dump();
    request.dataset_files["penguins"] = parquet.string();
    const auto refused = cyxwiz::PrepareGraphJob(request, p.job);
    if (!refused.error.empty()) {
        p.error = refused.error;
        return p;
    }
    const auto it = p.job.datasets.find("penguins");
    if (it != p.job.datasets.end()) p.table = it->second;
    else p.error = "the prepared job has no penguins table";
    return p;
}

// The time-to-event oracle's rows: id, x1..x3, duration, event, group, variant.
bool WriteTimeToEvent(const nlohmann::json& fixture, const fs::path& path) {
    const auto& columns = fixture.at("columns");
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (const char* name : {"id", "x1", "x2", "x3", "duration", "event", "group", "variant"}) {
        const auto& values = columns.at(name);
        std::shared_ptr<arrow::Array> array;
        const std::string column = name;
        if (column == "id" || column == "group" || column == "variant") {
            arrow::StringBuilder builder;
            for (const auto& v : values)
                if (!builder.Append(v.get<std::string>()).ok()) return false;
            if (!builder.Finish(&array).ok()) return false;
            fields.push_back(arrow::field(column, arrow::utf8()));
        } else if (column == "event") {
            arrow::Int64Builder builder;
            for (const auto& v : values)
                if (!builder.Append(v.get<int64_t>()).ok()) return false;
            if (!builder.Finish(&array).ok()) return false;
            fields.push_back(arrow::field(column, arrow::int64()));
        } else {
            arrow::DoubleBuilder builder;
            for (const auto& v : values)
                if (!builder.Append(v.get<double>()).ok()) return false;
            if (!builder.Finish(&array).ok()) return false;
            fields.push_back(arrow::field(column, arrow::float64()));
        }
        arrays.push_back(array);
    }
    const auto table = arrow::Table::Make(arrow::schema(fields), arrays);
    auto out = arrow::io::FileOutputStream::Open(path.string());
    return out.ok() && parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *out, 1000).ok() && (*out)->Close().ok();
}

// One batch of the graph's training share of the rows (the compiler's
// largest): every fold trains on fewer rows, in one batch, as the oracle.
int TimeToEventBatch(const nlohmann::json& fixture) {
    const double rows = static_cast<double>(fixture.at("columns").at("id").size());
    return static_cast<int>(std::floor(rows * fixture.at("graph").at("train_ratio").get<double>() + 1e-9));
}

// Data Input (time `duration`, event `event`; id, group and variant kept out
// of the features) -> Data Split 85 / 15 / 0 -> Loader (one batch of the
// training share, so each fold's rows are one batch; every epoch: no early
// stopping) -> Dense 1 -> Cox Loss (Breslow; its strata
// column scores the C-index) -> SGD 0.1 without momentum, as the oracle's graph.
Prepared PrepareTimeToEvent(const fs::path& parquet, const nlohmann::json& fixture, const std::string& strata) {
    using gui::NodeType;
    const auto& graph = fixture.at("graph");
    nlohmann::json nodes = nlohmann::json::array();
    const auto add = [&nodes](int id, NodeType type, const char* name, nlohmann::json parameters) {
        nodes.push_back({{"id", id}, {"type", static_cast<int>(type)}, {"name", name}, {"parameters", parameters}});
    };
    add(1, NodeType::DataInput, "Rows",
        {{"dataset_name", "tte_rows"}, {"file_category", "tabular"}, {"file_type", "parquet"}, {"label_column", "duration"},
         {"event_column", "event"}, {"column_roles", R"({"id":"id","group":"ignore","variant":"ignore"})"}});
    add(2, NodeType::DataSplit, "Split",
        {{"seed", "42"}, {"train_ratio", Num(graph.at("train_ratio").get<double>())},
         {"val_ratio", Num(graph.at("val_ratio").get<double>())}, {"test_ratio", Num(graph.at("test_ratio").get<double>())}});
    add(3, NodeType::DataLoader, "Loader",
        {{"batch_size", std::to_string(TimeToEventBatch(fixture))}, {"epochs", std::to_string(graph.at("epochs").get<int>())}, {"shuffle", "false"},
         {"seed", "7"}, {"model_seed", "7"}, {"early_stopping_patience", "0"}});
    // Named as the oracle's starting weights name it ("risk.weight").
    add(4, NodeType::Dense, "risk", {{"units", "1"}});
    add(5, NodeType::CoxLoss, "Cox Loss", {{"ties", "breslow"}, {"strata_column", strata}});
    // Plain SGD as the oracle's torch.optim.SGD (the node's momentum is 0.9
    // unless set).
    add(6, NodeType::SGD, "SGD", {{"learning_rate", Num(graph.at("learning_rate").get<double>())}, {"momentum", "0"}});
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
    Prepared p;
    cyxwiz::GraphTrainingJobRequest request;
    request.graph_json = nlohmann::json{{"version", "1.0"}, {"data_boundary_version", 2}, {"nodes", nodes}, {"links", links}}.dump();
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

double Accuracy(const cyxwiz::CrossValidationRun& run) { return run.val.accuracy; }
double TrainAccuracy(const cyxwiz::CrossValidationRun& run) { return run.train.accuracy; }

}  // namespace

int main() {
    std::ifstream in(CYXWIZ_CROSS_VALIDATION_FIXTURE);
    if (!in.good()) {
        std::cerr << "cannot open " << CYXWIZ_CROSS_VALIDATION_FIXTURE << "\n";
        return 1;
    }
    const nlohmann::json fixture = nlohmann::json::parse(in);
    // Every fold trains on the requested device (qualified, Strict).
    if (!cyxwiz::test::BeginTrainingOracleTest("test_computation_truth_cross_validation")) return 1;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_cross_validation_truth";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    const fs::path parquet = work / "penguins.parquet";
    Check(WritePenguins(fixture, parquet), "penguins written (" + std::to_string(fixture.at("y").size()) + " rows)");
    const int epochs = fixture.at("graph").at("epochs").get<int>();
    const int batch = fixture.at("graph").at("batch_size").get<int>();
    const std::vector<int> folds = fixture.at("fold").get<std::vector<int>>();

    std::cout << "cross-validation on the oracle's folds\n";
    {
        const Prepared p = Prepare(parquet, Split::NoTest, epochs);
        Check(p.error.empty() && p.table, "graph prepared" + (p.error.empty() ? "" : ": " + p.error));
        if (p.table) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 5;
            settings.fold_of_row = folds;
            int highest_epoch = 0, last_epoch = 0;
            cyxwiz::CrossValidationCallbacks callbacks;
            callbacks.on_progress = [&](const cyxwiz::CrossValidationProgress& progress) {
                highest_epoch = std::max(highest_epoch, progress.epoch);
                last_epoch = progress.epoch;
            };
            const auto r = cyxwiz::RunCrossValidation(p.job.config, p.table, "species", epochs, batch, settings, callbacks);
            Check(r.ok && r.runs.size() == 5, "five folds trained" + (r.error.empty() ? "" : ": " + r.error));
            Check(highest_epoch == epochs && last_epoch == epochs,
                  "progress counts epochs 1.." + std::to_string(epochs) + " (highest " + std::to_string(highest_epoch) + ")");
            Check(r.rows == static_cast<int64_t>(folds.size()) && r.test_rows_left_out == 0 &&
                      r.kind == cyxwiz::CrossValidationTarget::Classes && !r.validation_part,
                  "every row used, none held out (a Split with no test share)");
            for (size_t k = 0; k < r.runs.size() && k < 5; ++k) {
                const auto& want = fixture.at("folds").at(k);
                const auto& run = r.runs[k];
                const double mean = want.at("accuracy_mean").get<double>(), sd = want.at("accuracy_sd").get<double>();
                const double band = std::max(3.0 * sd, 0.03);
                Check(run.train_rows == want.at("train_rows").get<int64_t>() && run.val_rows == want.at("val_rows").get<int64_t>(),
                      "fold " + std::to_string(k + 1) + ": " + std::to_string(run.train_rows) + " / " + std::to_string(run.val_rows) + " rows");
                Check(std::abs(run.val.accuracy - mean) <= band,
                      "fold " + std::to_string(k + 1) + ": accuracy " + Num(run.val.accuracy) + " in PyTorch's " + Num(mean) + " +- " + Num(band));
                const double loss = want.at("loss_mean").get<double>(), loss_band = std::max(4.0 * want.at("loss_sd").get<double>(), 0.06);
                Check(std::abs(run.val.loss - loss) <= loss_band,
                      "fold " + std::to_string(k + 1) + ": loss " + Num(run.val.loss) + " in PyTorch's " + Num(loss) + " +- " + Num(loss_band));
                Check(run.epochs == epochs, "fold " + std::to_string(k + 1) + ": trained every epoch (no early stop)");
            }
            const auto summary = cyxwiz::SummariseRuns(r.runs, 1.0, &Accuracy);
            Check(summary.count == 5 && summary.low <= summary.mean && summary.mean <= summary.high, "summary: mean " + Num(summary.mean));
        }
    }

    std::cout << "learning curve on the oracle's folds\n";
    {
        const Prepared p = Prepare(parquet, Split::NoTest, epochs);
        if (p.table) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 5;
            settings.fold_of_row = folds;
            for (const auto& point : fixture.at("learning_curve")) settings.train_shares.push_back(point.at("share").get<double>());
            const auto r = cyxwiz::RunCrossValidation(p.job.config, p.table, "species", epochs, batch, settings);
            Check(r.ok && r.runs.size() == 15, "three shares x five folds trained" + (r.error.empty() ? "" : ": " + r.error));
            for (const auto& point : fixture.at("learning_curve")) {
                const double share = point.at("share").get<double>();
                const auto sizes = point.at("train_rows").get<std::vector<int64_t>>();
                bool sizes_ok = true;
                for (const auto& run : r.runs)
                    if (std::abs(run.share - share) < 1e-9) sizes_ok = sizes_ok && run.train_rows == sizes.at(static_cast<size_t>(run.fold - 1));
                Check(sizes_ok, "share " + Num(share) + ": training rows as the oracle's");
                const auto val = cyxwiz::SummariseRuns(r.runs, share, &Accuracy);
                const auto train = cyxwiz::SummariseRuns(r.runs, share, &TrainAccuracy);
                const double val_mean = point.at("val_accuracy_mean").get<double>();
                const double val_band = std::max(2.0 * point.at("val_accuracy_sd").get<double>(), 0.04);
                const double train_mean = point.at("train_accuracy_mean").get<double>();
                const double train_band = std::max(2.0 * point.at("train_accuracy_sd").get<double>(), 0.04);
                Check(std::abs(val.mean - val_mean) <= val_band,
                      "share " + Num(share) + ": validation " + Num(val.mean) + " in PyTorch's " + Num(val_mean) + " +- " + Num(val_band));
                Check(std::abs(train.mean - train_mean) <= train_band,
                      "share " + Num(share) + ": training " + Num(train.mean) + " in PyTorch's " + Num(train_mean) + " +- " + Num(train_band));
            }
        }
    }

    std::cout << "without a Data Split, the default test share is left out\n";
    {
        const Prepared p = Prepare(parquet, Split::None, 2);
        Check(p.error.empty() && p.table, "graph without a Split prepared" + (p.error.empty() ? "" : ": " + p.error));
        if (p.table) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 4;
            settings.seed = 3;
            const auto r = cyxwiz::RunCrossValidation(p.job.config, p.table, "species", 2, batch, settings);
            const int64_t n = static_cast<int64_t>(folds.size());
            Check(r.ok, "trained" + (r.error.empty() ? "" : ": " + r.error));
            Check(r.test_rows_left_out > 0 && std::abs(static_cast<double>(r.test_rows_left_out) - 0.1 * static_cast<double>(n)) <= 2.0 &&
                      r.rows + r.test_rows_left_out == n,
                  "the default 10% test rows are left out: " + std::to_string(r.test_rows_left_out) + " of " + std::to_string(n));
        }
    }

    std::cout << "the runner's own folds, with the graph's test split\n";
    {
        const Prepared p = Prepare(parquet, Split::Test20, 2);
        Check(p.error.empty() && p.table, "graph with a Split prepared" + (p.error.empty() ? "" : ": " + p.error));
        if (p.table) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 4;
            settings.seed = 3;
            const auto a = cyxwiz::RunCrossValidation(p.job.config, p.table, "species", 2, batch, settings);
            const auto b = cyxwiz::RunCrossValidation(p.job.config, p.table, "species", 2, batch, settings);
            Check(a.ok && b.ok, "trained twice" + (a.error.empty() ? "" : ": " + a.error));
            const int64_t n = static_cast<int64_t>(folds.size());
            Check(a.test_rows_left_out > 0 && std::abs(static_cast<double>(a.test_rows_left_out) - 0.2 * static_cast<double>(n)) <= 3.0 &&
                      a.rows + a.test_rows_left_out == n,
                  "the graph's 20% test rows are left out: " + std::to_string(a.test_rows_left_out) + " of " + std::to_string(n));
            int64_t validated = 0, smallest = n, largest = 0;
            bool same = a.runs.size() == b.runs.size();
            for (size_t k = 0; k < a.runs.size(); ++k) {
                validated += a.runs[k].val_rows;
                smallest = std::min(smallest, a.runs[k].val_rows);
                largest = std::max(largest, a.runs[k].val_rows);
                Check(a.runs[k].train_rows + a.runs[k].val_rows == a.rows, "fold " + std::to_string(k + 1) + ": the rest trains");
                same = same && a.runs[k].val_rows == b.runs[k].val_rows;
            }
            Check(validated == a.rows, "every row used is validated once (" + std::to_string(validated) + ")");
            Check(largest - smallest <= 3, "stratified folds of near-equal size (" + std::to_string(smallest) + " .. " + std::to_string(largest) + ")");
            Check(same, "the same seed gives the same folds");

            cyxwiz::CrossValidationSettings bad = settings;
            bad.folds = 1;
            Check(!cyxwiz::RunCrossValidation(p.job.config, p.table, "species", 2, batch, bad).ok, "one fold is refused");
            bad = settings;
            bad.fold_of_row = {1, 2, 3};
            const auto wrong = cyxwiz::RunCrossValidation(p.job.config, p.table, "species", 2, batch, bad);
            Check(!wrong.ok && wrong.error.find("given folds") != std::string::npos, "given folds of the wrong length: " + wrong.error);
            bad = settings;
            bad.train_shares = {0.0};
            Check(!cyxwiz::RunCrossValidation(p.job.config, p.table, "species", 2, batch, bad).ok, "a share of 0 is refused");
            // A graph on a paired speech Data Loader's named pins: refused by
            // name, not as a table that is not in memory.
            cyxwiz::TrainingConfiguration paired = p.job.config;
            paired.dataset_name = "speech";
            cyxwiz::CompiledFieldPin text;
            text.name = "text";
            text.role = cyxwiz::FieldRole::Input;
            paired.fields = {text};
            const auto speech = cyxwiz::RunCrossValidation(paired, nullptr, "species", 2, batch, settings);
            Check(!speech.ok && speech.error == "'speech' is paired speech, given on its Data Loader's named pins, and "
                                                "cross-validation folds the rows of a prepared table: train it with "
                                                "Train and its Data Split",
                  "a paired speech graph is refused by name: " + speech.error);
            int calls = 0;
            cyxwiz::CrossValidationCallbacks stop;
            stop.should_cancel = [&calls] { return ++calls > 3; };
            const auto cancelled = cyxwiz::RunCrossValidation(p.job.config, p.table, "species", 2, batch, settings, stop);
            Check(!cancelled.ok && cancelled.cancelled, "Cancel stops it");
        }
    }

    std::cout << "time to event on the oracle's folds and validation parts\n";
    {
        std::ifstream tin(CYXWIZ_CROSS_VALIDATION_TTE_FIXTURE);
        Check(tin.good(), std::string("time-to-event fixture: ") + CYXWIZ_CROSS_VALIDATION_TTE_FIXTURE);
        const nlohmann::json tte = tin.good() ? nlohmann::json::parse(tin) : nlohmann::json::object();
        const fs::path tte_parquet = work / "time_to_event.parquet";
        if (tte.contains("columns") && WriteTimeToEvent(tte, tte_parquet)) {
            const int tte_epochs = tte.at("graph").at("epochs").get<int>();
            const int tte_batch = TimeToEventBatch(tte);
            cyxwiz::CrossValidationSettings settings;
            settings.folds = static_cast<int>(tte.at("folds").size());
            settings.fold_of_row = tte.at("fold").get<std::vector<int>>();
            settings.validation_rows_of_fold = tte.at("validation_rows").get<std::vector<std::vector<int>>>();
            for (const std::string mode : {"plain", "strata"}) {
                const std::string strata = mode == "strata" ? tte.at("strata_column").get<std::string>() : std::string();
                const Prepared p = PrepareTimeToEvent(tte_parquet, tte, strata);
                Check(p.error.empty() && p.table, mode + ": graph prepared" + (p.error.empty() ? "" : ": " + p.error));
                if (!p.table) continue;
                // Every fold starts from the oracle's fixed weights (its "exact" run).
                cyxwiz::TrainingConfiguration config = p.job.config;
                config.initialize_from_weights_file =
                    (fs::path(CYXWIZ_CROSS_VALIDATION_TTE_FIXTURE).parent_path() / tte.at("init").at("file").get<std::string>())
                        .string();
                std::vector<cyxwiz::CrossValidationFoldData> histories;
                cyxwiz::CrossValidationCallbacks callbacks;
                callbacks.on_fold_data = [&histories](const cyxwiz::CrossValidationFoldData& d) { histories.push_back(d); };
                const auto r = cyxwiz::RunCrossValidation(config, p.table, "duration", tte_epochs, tte_batch, settings, callbacks);
                Check(r.ok && r.runs.size() == tte.at("folds").size() && r.kind == cyxwiz::CrossValidationTarget::TimeToEvent &&
                          r.validation_part && r.strata_column == strata,
                      mode + ": five folds trained, each with its validation part" + (r.error.empty() ? "" : ": " + r.error));
                for (size_t k = 0; k < r.runs.size() && k < tte.at("folds").size(); ++k) {
                    const auto& want = tte.at("folds").at(k);
                    const auto& oracle = want.at(mode);
                    const auto& run = r.runs[k];
                    const std::string fold = mode + " fold " + std::to_string(k + 1);
                    Check(run.train_rows == want.at("train_rows").get<int64_t>() &&
                              run.fit_val_rows == want.at("fit_val_rows").get<int64_t>() &&
                              run.val_rows == want.at("val_rows").get<int64_t>() &&
                              run.val.events == want.at("val_events").get<int64_t>(),
                          fold + ": " + std::to_string(run.train_rows) + " / " + std::to_string(run.fit_val_rows) + " / " +
                              std::to_string(run.val_rows) + " rows, " + std::to_string(run.val.events) + " held-out events");
                    const double mean = oracle.at("c_index_mean").get<double>();
                    const double band = std::max(3.0 * oracle.at("c_index_sd").get<double>(), 0.01);
                    const double c = run.val.c_index.value_or(-1.0);
                    Check(std::abs(c - mean) <= band,
                          fold + ": C-index " + Num(c) + " in PyTorch's " + Num(mean) + " +- " + Num(band));
                    // The best epoch and the best validation C-index move with the draw of
                    // the initial weights (PyTorch's seeds: epochs 2 .. 50 in one fold), so
                    // they are checked against the oracle's run from the same weights: the
                    // validation C-index after every epoch, the best epoch (or one whose
                    // PyTorch C-index ties the best), the best and the held-out C-index.
                    const auto& exact = oracle.at("exact");
                    const auto want_history = exact.at("val_c_index_history").get<std::vector<double>>();
                    const std::vector<double> got_history =
                        k < histories.size() ? histories[k].val_c_index_history : std::vector<double>{};
                    double history_gap = got_history.size() == want_history.size() ? 0.0 : 1.0;
                    size_t widest = 0;
                    for (size_t e = 0; e < got_history.size() && e < want_history.size(); ++e) {
                        const double gap = std::abs(got_history[e] - want_history[e]);
                        if (gap > history_gap) {
                            history_gap = gap;
                            widest = e;
                        }
                    }
                    Check(history_gap <= kExactHistory,
                          fold + ": validation C-index after each of " + std::to_string(got_history.size()) + " epochs within " +
                              Num(history_gap) + " of PyTorch's from the same weights (at most " + Num(kExactHistory) +
                              "; widest at epoch " + std::to_string(widest + 1) + ": " +
                              Num(widest < got_history.size() ? got_history[widest] : -1.0) + " against " +
                              Num(widest < want_history.size() ? want_history[widest] : -1.0) + ")");
                    const int want_epoch = exact.at("best_epoch").get<int>();
                    const double want_best = exact.at("best_val_c_index").get<double>();
                    const bool tied = run.best_epoch >= 1 && static_cast<size_t>(run.best_epoch) <= want_history.size() &&
                                      want_history[static_cast<size_t>(run.best_epoch) - 1] >= want_best - kExactHistory;
                    const double best_gap = std::abs(run.best_val_c_index.value_or(-1.0) - want_best);
                    Check((run.best_epoch == want_epoch || tied) && best_gap <= kExactHistory,
                          fold + ": best epoch " + std::to_string(run.best_epoch) + " (PyTorch's " + std::to_string(want_epoch) +
                              "), best validation C-index " + Num(run.best_val_c_index.value_or(-1.0)) + " (PyTorch's " +
                              Num(want_best) + ", " + Num(best_gap) + " apart)");
                    const double held_gap = std::abs(c - exact.at("c_index").get<double>());
                    Check(held_gap <= kExactHeldOut, fold + ": held-out C-index " + Num(c) + " (PyTorch's from the same weights " +
                                                         Num(exact.at("c_index").get<double>()) + ", " + Num(held_gap) + " apart)");
                    for (const auto& [name, value] : exact.at("strata").items()) {
                        std::optional<double> index;
                        for (const auto& s : run.val.strata)
                            if (s.stratum == name) index = s.index;
                        const double gap = index ? std::abs(*index - value.get<double>()) : 1.0;
                        Check(gap <= kExactHeldOut, fold + ": " + strata + " " + name + " held-out C-index " +
                                                        Num(index.value_or(-1.0)) + " (PyTorch's from the same weights " +
                                                        Num(value.get<double>()) + ", " + Num(gap) + " apart)");
                    }
                    if (oracle.contains("strata")) {
                        for (const auto& [name, stratum] : oracle.at("strata").items()) {
                            std::optional<double> index;
                            for (const auto& s : run.val.strata)
                                if (s.stratum == name) index = s.index;
                            const double smean = stratum.at("mean").get<double>();
                            const double sband = std::max(3.0 * stratum.at("sd").get<double>(), 0.015);
                            Check(index && std::abs(*index - smean) <= sband,
                                  fold + ": " + strata + " " + name + " C-index " + Num(index.value_or(-1.0)) + " in PyTorch's " +
                                      Num(smean) + " +- " + Num(sband));
                        }
                    }
                }
            }
        }
    }

    std::cout << "the Cross-Validation and Learning Curves nodes\n";
    {
        using cyxwiz::TrainingEvaluationOperator;
        cyxwiz::CrossValidationSettings s;
        std::string table, error;
        Check(TrainingEvaluationOperator::SettingsFromParameters(false, {{"folds", "7"}, {"stratified", "false"}, {"seed", "3"}}, s, table,
                                                                 error) &&
                  s.folds == 7 && !s.stratified && s.seed == 3 && table == "cross_validation_results",
              "cross-validation settings read from the node");
        cyxwiz::CrossValidationSettings curve;
        curve.folds = 4;
        curve.seed = 9;
        curve.train_shares = {0.25, 0.5, 1.0};
        const auto params = TrainingEvaluationOperator::ParametersFromSettings(true, curve, "curve_here");
        Check(TrainingEvaluationOperator::SettingsFromParameters(true, params, s, table, error) && s.folds == 4 && s.seed == 9 &&
                  s.train_shares.size() == 3 && s.train_shares[0] == 0.25 && table == "curve_here",
              "learning-curve settings round trip: " + params.at("train_sizes"));
        Check(TrainingEvaluationOperator::SettingsFromParameters(
                  false, {{"folds", "5"}, {"repeats", "3"}, {"validation_part", "on"}, {"strata_column", "variant"}}, s, table,
                  error) &&
                  s.repeats == 3 && s.validation_part == cyxwiz::ValidationPart::On && s.strata_column == std::string("variant"),
              "repeats, validation part and strata column read from the node");
        cyxwiz::CrossValidationSettings none;
        none.strata_column = std::string();
        none.validation_part = cyxwiz::ValidationPart::Off;
        const auto none_params = TrainingEvaluationOperator::ParametersFromSettings(false, none, "");
        Check(none_params.at("by_strata") == "false" &&
                  TrainingEvaluationOperator::SettingsFromParameters(false, none_params, s, table, error) && s.strata_column &&
                  s.strata_column->empty() && s.validation_part == cyxwiz::ValidationPart::Off &&
                  TrainingEvaluationOperator::SettingsFromParameters(false, {}, s, table, error) && !s.strata_column &&
                  s.validation_part == cyxwiz::ValidationPart::ByTarget && s.repeats == 1,
              "no strata (by_strata " + none_params.at("by_strata") + ") and the defaults round trip");
        Check(TrainingEvaluationOperator::SettingsFromParameters(false, {{"by_strata", "false"}, {"strata_column", "variant"}}, s,
                                                                 table, error) &&
                  s.strata_column && s.strata_column->empty(),
              "By strata off: no strata, whatever the column says");
        Check(!TrainingEvaluationOperator::SettingsFromParameters(false, {{"repeats", "11"}}, s, table, error) &&
                  error.find("'repeats' must be a whole number from 1 to 10") != std::string::npos,
              "eleven repeats refused");
        Check(!TrainingEvaluationOperator::SettingsFromParameters(false, {{"folds", "1"}}, s, table, error) &&
                  error.find("'folds' must be a whole number from 2 to 20") != std::string::npos,
              "one fold refused");
        Check(!TrainingEvaluationOperator::SettingsFromParameters(true, {{"train_sizes", "50%"}}, s, table, error) &&
                  error.find("two shares") != std::string::npos,
              "one share refused");

        // Data passes through; pin 1 is the published table (the Engine's lookup).
        cyxwiz::CrossValidationOutcome outcome;
        for (int k = 1; k <= 3; ++k) {
            cyxwiz::CrossValidationRun run;
            run.fold = k;
            run.train_rows = 20;
            run.val_rows = 10;
            run.val.accuracy = 0.9;
            outcome.runs.push_back(run);
        }
        const auto published = cyxwiz::CrossValidationTable(outcome);
        Check(published && published->num_rows() == 3 && published->schema()->GetFieldIndex("val_accuracy") >= 0 &&
                  published->schema()->GetFieldIndex("train_accuracy") < 0,
              "the run's table: one row per fold, validation scores");
        TrainingEvaluationOperator::SetResultsLookup([published](const std::string& name) {
            return name == "cross_validation_results" ? published : nullptr;
        });
        TrainingEvaluationOperator op(false);
        Check(op.Configure({}, error), "defaults configure");
        arrow::Int64Builder xs;
        std::shared_ptr<arrow::Array> column;
        Check(xs.Append(1).ok() && xs.Finish(&column).ok(), "input column");
        const auto input = arrow::Table::Make(arrow::schema({arrow::field("x", arrow::int64())}), {column});
        const auto out = op.Apply(input);
        Check(out.ok() && *out == input, "the data passes through unchanged");
        Check(op.ExtraOutputs().size() == 1 && op.ExtraOutputs()[0] == published, "pin 1 is the last run's table");
        Check(op.OutcomeSummary().find("last run: 3 trainings") != std::string::npos, "summary: " + op.OutcomeSummary());
        TrainingEvaluationOperator::SetResultsLookup(nullptr);
        Check(op.Apply(input).ok() && op.ExtraOutputs()[0] == nullptr && op.OutcomeSummary().find("not run yet") != std::string::npos,
              "before a run pin 1 has no result");
    }

    fs::remove_all(work, ec);
    const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
    Check(device_problem.empty(), "every fold on the requested device: " + device_problem);
    std::cout << (g_failures == 0 ? "cross-validation truth: OK\n" : "cross-validation truth: FAILED\n");
    return g_failures == 0 ? 0 : 1;
}
