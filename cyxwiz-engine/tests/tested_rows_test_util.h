#pragma once

// For the tests of a finished test's rows read again (core/tested_rows.h) and of
// the view that shows them: a table of numbers, lists and pictures' files, a set
// of pictures, small models that learn their own input, their test, and the
// reader of its rows as the Engine makes it.

#include "data_column_test_util.h"
#include "oracle/training_oracle_test.h"
#include "paired_speech_graph_test_util.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/data_registry.h"
#include "../src/core/label_policy.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/model_builder.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/path_text.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/run_resolver.h"
#include "../src/core/test_executor.h"
#include "../src/core/tested_rows.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"
#include "../src/gui/loaders/data_loader.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>

namespace tested_rows_test {

namespace fs = std::filesystem;
using namespace data_columns_test;
using cyxwiz::test::paired_graph::Graph;
using cyxwiz::test::paired_graph::Params;
using cyxwiz::test::paired_graph::T;

constexpr const char* kSet = "tested_rows";
constexpr const char* kPictureSet = "tested_pictures";
constexpr int kRows = 60, kPictures = 24, kHigh = 4, kWide = 6, kLong = 200;
inline fs::path root;

// --- The sets --------------------------------------------------------------

inline std::string PictureName(int picture) { return "set/" + std::string(picture % 2 ? "one" : "two") + "/p" + std::to_string(10 + picture) + ".ppm"; }
inline uint8_t Shade(int picture, int y, int x, int k) { return static_cast<uint8_t>(20 + 25 * x + 9 * y + 15 * k + 2 * picture + (x * picture) % 7); }
// 4 high and 6 wide, no two corners, sides or channels alike; `more` brightens it.
inline void WritePicture(int picture, int more = 0) {
    const fs::path path = root / PictureName(picture);
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << kWide << " " << kHigh << "\n255\n";
    for (int y = 0; y < kHigh; ++y)
        for (int x = 0; x < kWide; ++x)
            for (int k = 0; k < 3; ++k) out.put(static_cast<char>(Shade(picture, y, x, k) + more));
}

inline double Cell(int row, int column) {
    const double u = std::sin(1.7 * row), v = std::cos(0.9 * row + 0.3);
    const double made[] = {100.0 + 20.0 * u, v, u + v, 1000.0 * (u - v), 0.5 * u, 7.0};
    return made[column];
}
inline double Long(int row, int at) { return std::sin(0.05 * at + row) + 0.01 * at; }
// Six numbers of very different sizes, one of them the same in every row, a
// picture's file and a list of 200 numbers. `more` is added to column a.
inline std::shared_ptr<arrow::Table> Rows(int rows = kRows, double more = 0.0) {
    std::vector<std::vector<std::optional<double>>> numbers(6);
    std::vector<std::optional<std::string>> file;
    std::vector<std::optional<std::vector<double>>> list;
    for (int i = 0; i < rows; ++i) {
        for (int k = 0; k < 6; ++k) numbers[static_cast<size_t>(k)].push_back(Cell(i, k) + (k == 0 ? more : 0.0));
        file.push_back(PictureName(i % kPictures));
        std::vector<double> values;
        for (int at = 0; at < kLong; ++at) values.push_back(Long(i, at));
        list.push_back(std::move(values));
    }
    std::vector<std::pair<std::string, Column>> columns;
    for (int k = 0; k < 6; ++k) columns.push_back({std::string(1, static_cast<char>('a' + k)), Reals(numbers[static_cast<size_t>(k)])});
    columns.push_back({"file", Texts(file)});
    columns.push_back({"list", Lists<arrow::DoubleBuilder, double>(list)});
    return TableOf(columns);
}
inline void Register(std::shared_ptr<arrow::Table> table) { cyxwiz::DataRegistry::Instance().RegisterArrowTable(std::move(table), kSet); }

// --- Graphs ----------------------------------------------------------------

inline Params Units(int units) { return {{"units", std::to_string(units)}}; }
inline Params Filters(int filters, int kernel) { return {{"filters", std::to_string(filters)}, {"kernel_size", std::to_string(kernel)}, {"padding", "same"}}; }

struct Model {
    Graph g;
    int After(int from, T type, const std::string& name, const Params& params = {}) {
        const int to = g.Add(type, name, params);
        g.Link(from, to);
        return to;
    }
    int OnPin(const std::string& pin, T type, const std::string& name, const Params& params = {}) {
        const int to = g.Add(type, name, params);
        g.Field(pin, to);
        return to;
    }
    // The model's answer compared with what goes into it from `from`.
    void Learns(int prediction, int from) {
        const int loss = g.Add(T::MSELoss, "Error");
        g.Link(prediction, loss, 0, 0);
        g.Link(from, loss, 0, 1);
        g.Link(loss, g.Add(T::Adam, "Adam", {{"learning_rate", "0.02"}}));
    }
};

// The table -> Data Split (60 / 20 / 20) -> a Data Loader with these pins.
inline Model On(const std::string& pins) {
    Model m;
    const int data = m.g.Add(T::DataInput, "Rows", {{"dataset_name", kSet}, {"label_column", ""}, {"file_category", "tabular"}, {"data_loaded", "true"}, {"file_path", cyxwiz::PathText(root / "rows.csv")}});
    m.g.split = m.After(data, T::DataSplit, "Split", {{"train_ratio", "0.6"}, {"val_ratio", "0.2"}, {"test_ratio", "0.2"}, {"shuffle", "true"}, {"seed", "5"}, {"stratified", "false"}});
    m.g.loader = m.After(m.g.split, T::DataLoader, "Loader", {{"batch_size", "9"}, {"epochs", "6"}, {"shuffle", "true"}, {"seed", "11"}, {cyxwiz::kPinsParameter, pins}});
    return m;
}
// A pin of numbers through a Normalize of each column and a layer of 2.
inline Model OfNumbers(const std::string& pins, const std::string& pin, int width) {
    Model m = On(pins);
    const int scaled = m.OnPin(pin, T::Normalize, "Scale", {{"statistics", "training"}, {"per", "column"}});
    m.Learns(m.After(m.After(scaled, T::Dense, "Narrow", Units(2)), T::Dense, "Out", Units(width)), scaled);
    return m;
}
// Pictures, by the Data of a set of folders or by a table's pin, scaled, and a model of them.
inline Model OfPictures(bool by_pin, const Params& normalize, const std::function<int(Model&, int)>& layers) {
    Model m;
    int sized = -1;
    const Params exact = {{"width", std::to_string(kWide)}, {"height", std::to_string(kHigh)}, {"mode", "exact"}};
    if (by_pin) {
        m = On("picture: picture(file); x: numbers(a)");
        sized = m.OnPin("picture", T::Resize, "Resize", exact);
    } else {
        const int data = m.g.Add(T::DataInput, "Pictures", {{"dataset_name", kPictureSet}, {"file_category", "image"}, {"data_loaded", "true"}, {"folder_path", cyxwiz::PathText(root / "set")}, {"image_layout", "0"}});
        m.g.split = m.After(data, T::DataSplit, "Split", {{"train_ratio", "0.5"}, {"val_ratio", "0.25"}, {"test_ratio", "0.25"}, {"shuffle", "true"}, {"seed", "5"}, {"stratified", "false"}});
        m.g.loader = m.After(m.g.split, T::DataLoader, "Loader", {{"batch_size", "5"}, {"epochs", "6"}, {"shuffle", "true"}, {"seed", "11"}});
        sized = m.After(m.g.loader, T::Resize, "Resize", exact);
    }
    const int scaled = m.After(sized, T::Normalize, "Scale", normalize);
    m.Learns(layers(m, scaled), scaled);
    return m;
}
inline const Params kMeasured = {{"statistics", "training"}}, kTyped = {{"statistics", "same"}, {"mean", "0.5"}, {"std", "0.25"}};
inline int Maps(Model& m, int from) { return m.After(m.After(from, T::Conv2D, "Look", Filters(2, 3)), T::Conv2D, "Draw", Filters(3, 3)); }
inline int OneLayer(Model& m, int from) { return m.After(from, T::Conv2D, "Hand on", Filters(3, 1)); }
inline int OneRow(Model& m, int from) { return m.After(m.After(from, T::Flatten, "Flat"), T::Dense, "Hand on", Units(3 * kHigh * kWide)); }

// --- A test and its rows ---------------------------------------------------

inline cyxwiz::RunDatasets Data() {
    cyxwiz::RunDatasets data;
    data.arrow = [](const std::string& name) { return cyxwiz::DataRegistry::Instance().GetArrowDataset(name); };
    data.media = [](const cyxwiz::TrainingConfiguration&, const std::string& name) -> std::optional<cyxwiz::TrainingRecipe> {
        if (auto pictures = cyxwiz::DataRegistry::Instance().CopyImageDatasetEntry(name)) return cyxwiz::ImageTrainingRecipe(std::move(*pictures));
        return std::nullopt;
    };
    return data;
}

// A model, its test, and the reader of the test's rows as the Engine makes it.
struct Tested {
    cyxwiz::TestingMetrics metrics;
    std::shared_ptr<cyxwiz::TestedRows> rows;
    std::string error;
    // What the Engine has in use now.
    std::shared_ptr<cyxwiz::IExecutableModel> model;
    uint64_t serial = 7;
    bool training = false;
    int opened = 0;
};

// `change`: an untrained model with the weights it makes; null: the graph trained.
inline std::unique_ptr<Tested> Test(const Model& m, const std::function<void(cyxwiz::IExecutableModel&)>& change, int batch = 8) {
    auto test = std::make_unique<Tested>();
    Tested& t = *test;
    auto config = cyxwiz::GraphCompiler{}.Compile(m.g.nodes, m.g.links, true);
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error) t.error += "[" + issue.node_name + "] " + issue.message + " ";
    if (!t.error.empty()) return test;
    std::optional<cyxwiz::TrainedRun> trained;
    try {
        if (change) {
            auto built = cyxwiz::BuildExecutableFromConfig(config);
            t.error = built.error_message;
            if (!built.ok()) return test;
            change(*built.model);
            t.model = std::move(built.model);
        } else {
            auto training = config;
            training.epochs = 4, training.model_seed = 3, training.save_best_checkpoint = false, training.early_stopping_patience = 0;
            const auto recipe = cyxwiz::ResolveRun(training, Data());
            auto executor = recipe.make ? recipe.make(training, training.batch_size, t.error) : nullptr;
            if (!executor) return test;
            executor->Train(4, training.batch_size);
            trained = cyxwiz::TrainedRun{executor->GetConfig(), executor->GetLabelPolicy()};
            t.error = cyxwiz::TakeTrainedNormalization(trained->config.preprocessing, config.preprocessing);
            t.model = executor->ReleaseModel();
        }
        const auto device = cyxwiz::test::TrainingTestDevice();
        const auto busy = [&t] { return cyxwiz::ActiveModelBusy(t.training, false); };
        t.rows = std::make_shared<cyxwiz::TestedRows>(
            config, trained, batch, t.serial, cyxwiz::ProcessDeviceSelection{device.type, device.id},
            cyxwiz::TestedRows::Sources{[&t](const cyxwiz::TrainingConfiguration& tested) { ++t.opened; return cyxwiz::ResolveRun(tested, Data()); },
                                        [&t] { return cyxwiz::TestedRows::ModelInUse{t.model, t.serial}; }, busy,
                                        [&t] { return cyxwiz::ActiveModelUse::TryClaim("Errors", t.training, false, nullptr); }});
        cyxwiz::TestExecutor tester(config, cyxwiz::TestedRows::Noting(t.rows, cyxwiz::ResolveRun(config, Data()).make_test));
        tester.SetModel(t.model);
        if (trained) tester.SetTrainedRun(*trained);
        tester.Test(batch);
        t.metrics = tester.GetMetrics();
        if (!t.metrics.is_complete) t.error += t.metrics.status_message;
    } catch (const std::exception& e) {
        t.error += e.what();
    }
    return test;
}

inline cyxwiz::RowsReadAgain Page(Tested& t, size_t from = 0, size_t rows = 100, const std::function<bool()>& stopped = {}) {
    cyxwiz::RowsReadAgain none;
    none.error = "no test";
    if (!t.rows) return none;
    const size_t to = std::min(from + rows, t.metrics.row_errors.size());
    const auto at = [](const auto& all, size_t place) { return all.begin() + static_cast<std::ptrdiff_t>(place); };
    return t.rows->Read({at(t.metrics.row_ids, from), at(t.metrics.row_ids, to)}, {at(t.metrics.row_errors, from), at(t.metrics.row_errors, to)}, stopped);
}
inline bool Whole(const cyxwiz::RowsReadAgain& page, size_t rows) {
    return page.ok() && page.rows.size() == rows && std::all_of(page.rows.begin(), page.rows.end(), [](const auto& row) { return row.problem.empty(); });
}
inline std::string Said(const Tested& t, const cyxwiz::RowsReadAgain& page) {
    std::string words = t.error + page.error;
    for (const auto& row : page.rows)
        if (!row.problem.empty()) words += "\n        " + row.problem;
    return words;
}

// The sets of pictures and rows, in a folder of their own.
class Sets {
public:
    explicit Sets(const std::string& test) {
        root = fs::temp_directory_path() / ("cyxwiz_" + test + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);
        spdlog::set_level(spdlog::level::err);
        (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
        cyxwiz::SetProjectCacheRoot((root / "project").string());
        for (int i = 0; i < kPictures; ++i) WritePicture(i);
        Register(Rows());
        cyxwiz::DataRegistry::ImageDatasetEntry pictures;
        pictures.folder_path = (root / "set").string();
        pictures.num_images = kPictures, pictures.num_classes = 2, pictures.class_names = {"one", "two"};
        cyxwiz::DataRegistry::Instance().RegisterImageDataset(kPictureSet, pictures);
    }
    ~Sets() {
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }
};

}  // namespace tested_rows_test
