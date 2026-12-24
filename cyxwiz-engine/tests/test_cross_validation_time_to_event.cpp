// Cross-validation of a time-to-event graph (Cox Loss; TOFIX272 272.2). The
// graph is a Dense log risk trained with the Cox Loss on a made-up table
// (time, event, three measures, a strata column); the runner trains it fold
// by fold and scores each held-out fold by its C-index.
#include "oracle/training_oracle_test.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/cross_validation_runner.h"
#include "../src/core/graph_training_job.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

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
nlohmann::json CoxGraph(int epochs, int batch, const std::string& strata, int patience) {
    using gui::NodeType;
    nlohmann::json nodes = nlohmann::json::array();
    const auto add = [&nodes](int id, NodeType type, const char* name, nlohmann::json parameters) {
        nodes.push_back({{"id", id}, {"type", static_cast<int>(type)}, {"name", name}, {"parameters", parameters}});
    };
    add(1, NodeType::DataInput, "Rows",
        {{"dataset_name", "tte_rows"}, {"file_category", "tabular"}, {"file_type", "parquet"}, {"label_column", "duration"},
         {"event_column", "event"}, {"column_roles", R"({"id":"id","variant":"group"})"}});
    add(2, NodeType::DataSplit, "Split", {{"seed", "7"}, {"train_ratio", "0.7"}, {"val_ratio", "0.15"}, {"test_ratio", "0.15"}});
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

Prepared Prepare(const fs::path& parquet, int epochs, int batch, const std::string& strata, int patience = 0) {
    Prepared p;
    cyxwiz::GraphTrainingJobRequest request;
    request.graph_json = CoxGraph(epochs, batch, strata, patience).dump();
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

    std::cout << "a time-to-event graph is cross-validated\n";
    {
        const Prepared p = Prepare(parquet, 20, 280, "variant");
        Check(p.error.empty() && p.table, "graph prepared" + (p.error.empty() ? "" : ": " + p.error));
        if (p.table) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 5;
            const auto r = cyxwiz::RunCrossValidation(p.job.config, p.table, "duration", 20, 280, settings);
            Check(r.ok && r.runs.size() == 5, "five folds trained and scored" + (r.error.empty() ? "" : ": " + r.error));
        }
    }

    fs::remove_all(work, ec);
    const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
    Check(device_problem.empty(), "every fold on the requested device: " + device_problem);
    std::cout << (g_failures == 0 ? "cross-validation time to event: OK\n" : "cross-validation time to event: FAILED\n");
    return g_failures == 0 ? 0 : 1;
}
