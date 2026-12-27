// Cross-validation of a graph that fits a model step, or a blend of them.
// Such a graph (TOFIX274 274.2c, 274.4b) has no loss: each fold fits the model
// steps before the Data Split on its own training rows and is scored by the
// answer they give the rows it holds out.
//  - Against other packages
//    (reference/generate_cross_validation_model_steps_fixtures.py) on the same
//    rows and given folds: a Cox Model (lifelines), Gradient Boosting with a
//    time to event (xgboost) and with numbers (scikit-learn), a Decision Tree
//    (scikit-learn), a rank average of two risks and a mean of two numbers.
//  - Nonsense in the rows a fold holds out changes nothing its fit gives.
//  - The answer scored: the one no later step names (a chain, two answers, a
//    blend in a blend, a data column in a blend), and the refusals in words.
//  - A class the fit never saw is a wrong answer, a held-out row without a
//    label, number, time or answer is refused with the count, and the folds
//    keep the class shares.
//  - The outcome's columns per kind (no loss for classes), the notes of a
//    blend's Cox Models, and a fit on all rows per kind.
// The graph of one Cox Model is test_cross_validation_cox_model's.
#include "oracle/oracle_test.h"
#include "../src/core/concordance_index.h"
#include "../src/core/cross_validation_presentation.h"
#include "../src/core/cross_validation_runner.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_document.h"
#include "../src/core/split_partitioning.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/io/file.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

#ifndef CYXWIZ_CROSS_VALIDATION_MODEL_STEPS_FIXTURE
#error "CYXWIZ_CROSS_VALIDATION_MODEL_STEPS_FIXTURE must name cross_validation_model_steps.json"
#endif

namespace fs = std::filesystem;

namespace {

using cyxwiz::CrossValidationSettings;
using cyxwiz::CrossValidationTarget;

int g_failures = 0;
fs::path g_work;
cyxwiz::StepRunRoots g_roots;
// The files the graphs' Data Inputs read (a fold's run loads its Data Input
// from its file), by dataset name.
std::map<std::string, fs::path> g_files;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

std::string Num(double v, int decimals = 6) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.*f", decimals, v);
    return text;
}

bool Holds(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// ---- The rows ----

// The fixture's rows: its number columns by name (NaN: no value), the group
// and the given folds (1 .. 5).
struct Rows {
    std::map<std::string, std::vector<double>> numbers;
    std::vector<std::string> group;
    std::vector<int> fold;
};

Rows ReadRows(const nlohmann::json& fixture) {
    Rows rows;
    const auto names = fixture.at("feature_names").get<std::vector<std::string>>();
    for (const auto& row : fixture.at("features"))
        for (size_t k = 0; k < names.size(); ++k) rows.numbers[names[k]].push_back(row.at(k).get<double>());
    for (const char* name : {"time", "event", "number", "label"})
        rows.numbers[name] = fixture.at(name).get<std::vector<double>>();
    rows.group = fixture.at("group").get<std::vector<std::string>>();
    rows.fold = fixture.at("fold_of_row").get<std::vector<int>>();
    return rows;
}

std::shared_ptr<arrow::Table> TableOf(const Rows& rows) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (const auto& [name, values] : rows.numbers) {
        std::shared_ptr<arrow::Array> array;
        if (name == "event" || name == "label") {
            arrow::Int64Builder whole;
            for (const double v : values) (void)(std::isnan(v) ? whole.AppendNull() : whole.Append(static_cast<int64_t>(v)));
            (void)whole.Finish(&array);
        } else {
            arrow::DoubleBuilder number;
            for (const double v : values) (void)(std::isnan(v) ? number.AppendNull() : number.Append(v));
            (void)number.Finish(&array);
        }
        fields.push_back(arrow::field(name, array->type()));
        arrays.push_back(array);
    }
    arrow::StringBuilder text;
    for (const auto& value : rows.group) (void)text.Append(value);
    std::shared_ptr<arrow::Array> groups;
    (void)text.Finish(&groups);
    fields.push_back(arrow::field("group", arrow::utf8()));
    arrays.push_back(groups);
    return arrow::Table::Make(arrow::schema(fields), arrays);
}

// The rows as a dataset named `name`: a file for the runs, a table in memory.
std::string Source(const std::string& name, const Rows& rows) {
    const auto table = TableOf(rows);
    const fs::path path = g_work / (name + ".parquet");
    auto out = arrow::io::FileOutputStream::Open(path.string());
    Check(out.ok() && parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *out, 1000).ok() && (*out)->Close().ok(),
          "'" + name + "' written");
    g_files[name] = path;
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, name);
    return name;
}

std::vector<double> Doubles(const std::shared_ptr<arrow::Table>& table, const std::string& name) {
    std::vector<double> out;
    const auto column = table ? table->GetColumnByName(name) : nullptr;
    if (!column) return out;
    auto cast = arrow::compute::Cast(column, arrow::float64());
    if (!cast.ok()) return out;
    for (const auto& chunk : cast->chunked_array()->chunks()) {
        const auto values = std::static_pointer_cast<arrow::DoubleArray>(chunk);
        for (int64_t i = 0; i < values->length(); ++i) out.push_back(values->IsNull(i) ? NAN : values->Value(i));
    }
    return out;
}

// ---- The graphs ----

struct Step {
    gui::NodeType type;
    std::string name;
    nlohmann::json parameters;
};

Step Cox(const std::string& name, const std::string& answer, const std::string& features) {
    return {gui::NodeType::CoxModel, name,
            {{"target_col", "time"}, {"event_column", "event"}, {"feature_cols", features}, {"prediction_col", answer}}};
}

Step Boosted(const std::string& name, const std::string& objective, const std::string& target, const std::string& answer,
             const std::string& features) {
    nlohmann::json p = {{"objective", objective},  {"target_col", target},   {"feature_cols", features},
                        {"prediction_col", answer}, {"n_estimators", "10"}, {"max_depth", "2"}};
    if (objective == "time_to_event") p["event_column"] = "event";
    return {gui::NodeType::GradientBoostingClassifier, name, p};
}

Step Tree(const std::string& name, const std::string& target, const std::string& answer, const std::string& features) {
    return {gui::NodeType::DecisionTreeClassifier, name,
            {{"target_col", target}, {"feature_cols", features}, {"prediction_col", answer}, {"max_depth", "3"}}};
}

Step Forest(const std::string& name, const std::string& answer, const std::string& features) {
    return {gui::NodeType::RandomForestClassifier, name,
            {{"target_col", "label"}, {"feature_cols", features}, {"prediction_col", answer}, {"n_estimators", "5"},
             {"max_depth", "3"}}};
}

Step Neighbours(const std::string& name, const std::string& answer, const std::string& features) {
    return {gui::NodeType::KNNClassifier, name,
            {{"target_col", "label"}, {"feature_cols", features}, {"prediction_col", answer}}};
}

Step Clusters(const std::string& name, const std::string& features) {
    return {gui::NodeType::KMeansCluster, name, {{"feature_cols", features}, {"n_clusters", "3"}}};
}

Step Blend(const std::string& name, const std::string& columns, const std::string& output, const std::string& method) {
    return {gui::NodeType::CombinePredictions, name, {{"columns", columns}, {"method", method}, {"output_col", output}}};
}

nlohmann::json AllTrain() {
    return {{"seed", "42"}, {"train_ratio", "1"}, {"val_ratio", "0"}, {"test_ratio", "0"}};
}

// Data Input `dataset` -> <steps> -> Data Split and nothing after it. `input`:
// what the Data Input says beside its file (a label column, say).
cyxwiz::GraphDocument StepsGraph(const std::string& dataset, const std::vector<Step>& steps, const nlohmann::json& split,
                                 const nlohmann::json& input = nlohmann::json::object()) {
    nlohmann::json nodes = nlohmann::json::array();
    nlohmann::json links = nlohmann::json::array();
    nlohmann::json source = {{"dataset_name", dataset}, {"file_category", "tabular"}, {"source_type", "file"},
                             {"file_path", g_files[dataset].string()}, {"file_type", "parquet"}};
    source.update(input);
    nodes.push_back({{"id", 1}, {"type", static_cast<int>(gui::NodeType::DataInput)}, {"name", "Rows"}, {"parameters", source}});
    int id = 1;
    const auto add = [&](gui::NodeType type, const std::string& name, const nlohmann::json& parameters) {
        ++id;
        nodes.push_back({{"id", id}, {"type", static_cast<int>(type)}, {"name", name}, {"parameters", parameters}});
        links.push_back({{"id", id - 1}, {"from_node", id - 1}, {"from_pin", 100 + id}, {"from_pin_index", 0}, {"to_node", id},
                         {"to_pin", 200 + id}, {"to_pin_index", 0}, {"link_type", 0}});
    };
    for (const auto& step : steps) add(step.type, step.name, step.parameters);
    add(gui::NodeType::DataSplit, "Split", split);
    const nlohmann::json graph = {{"version", "1.0"}, {"data_boundary_version", 2}, {"classical_tree_table_contract_version", 2},
                                  {"nodes", nodes}, {"links", links}};
    cyxwiz::GraphDocument document;
    std::string error;
    if (!cyxwiz::ParseGraphDocument(graph.dump(), document, error)) Check(false, "the graph parses: " + error);
    return document;
}

cyxwiz::CrossValidationGraph Launched(const cyxwiz::GraphDocument& document) {
    return cyxwiz::CrossValidationGraph{document.nodes, document.links, g_roots};
}

// ---- The runs ----

// A cross-validation and each fold's tables.
struct Ran {
    cyxwiz::CrossValidationOutcome outcome;
    std::vector<cyxwiz::CrossValidationFoldData> folds;

    bool FiveFolds() const { return outcome.ok && outcome.runs.size() == 5 && folds.size() == 5; }
    std::string Why() const { return outcome.error.empty() ? std::string() : ": " + outcome.error; }
};

Ran RunFolds(const cyxwiz::GraphDocument& document, const CrossValidationSettings& settings) {
    Ran ran;
    cyxwiz::CrossValidationCallbacks callbacks;
    callbacks.on_fold_data = [&ran](const cyxwiz::CrossValidationFoldData& data) { ran.folds.push_back(data); };
    ran.outcome = cyxwiz::RunFittedModelCrossValidation(Launched(document), settings, callbacks);
    return ran;
}

Ran RunFolds(const std::string& dataset, const std::vector<Step>& steps, const CrossValidationSettings& settings) {
    return RunFolds(StepsGraph(dataset, steps, AllTrain()), settings);
}

CrossValidationSettings GivenFolds(const Rows& rows) {
    CrossValidationSettings settings;
    settings.fold_of_row = rows.fold;
    return settings;
}

std::optional<cyxwiz::FittedModelStep> AnswerOf(const std::vector<Step>& steps) {
    const auto document = StepsGraph("rows", steps, AllTrain());
    return cyxwiz::FittedModelStepOf(document.nodes, document.links);
}

// ---- The scores, by hand ----

double AccuracyOf(const std::vector<double>& truth, const std::vector<double>& predicted) {
    if (truth.empty() || truth.size() != predicted.size()) return NAN;
    size_t right = 0;
    for (size_t i = 0; i < truth.size(); ++i)
        if (truth[i] == predicted[i]) ++right;
    return static_cast<double>(right) / static_cast<double>(truth.size());
}

// Over the classes 0, 1 and 2: a class with no row and no prediction gives 0.
double MacroF1Of(const std::vector<double>& truth, const std::vector<double>& predicted) {
    if (truth.empty() || truth.size() != predicted.size()) return NAN;
    double sum = 0.0;
    for (const double c : {0.0, 1.0, 2.0}) {
        double hits = 0.0, counted = 0.0;  // both; the rows of the class + the rows given it
        for (size_t i = 0; i < truth.size(); ++i) {
            if (truth[i] == c && predicted[i] == c) hits += 1.0;
            counted += (truth[i] == c ? 1.0 : 0.0) + (predicted[i] == c ? 1.0 : 0.0);
        }
        if (counted > 0.0) sum += 2.0 * hits / counted;
    }
    return sum / 3.0;
}

double MaeOf(const std::vector<double>& truth, const std::vector<double>& predicted) {
    if (truth.empty() || truth.size() != predicted.size()) return NAN;
    double sum = 0.0;
    for (size_t i = 0; i < truth.size(); ++i) sum += std::abs(predicted[i] - truth[i]);
    return sum / static_cast<double>(truth.size());
}

// Every fold's C-index is that of the column `answer` on the rows it held out.
bool ScoredByRisk(const Ran& ran, const std::string& answer) {
    if (!ran.FiveFolds()) return false;
    for (size_t k = 0; k < 5; ++k) {
        const auto& held = ran.folds[k].held_out;
        const auto c = cyxwiz::ConcordanceIndex(Doubles(held, "time"), Doubles(held, "event"), Doubles(held, answer));
        const auto& got = ran.outcome.runs[k].val.c_index;
        if (!c.index || !got || std::abs(*c.index - *got) > 1e-12) return false;
    }
    return true;
}

// Every fold's accuracy and macro F1 are those of `answer` on its held-out rows.
bool ScoredByClass(const Ran& ran, const std::string& target, const std::string& answer) {
    if (!ran.FiveFolds()) return false;
    for (size_t k = 0; k < 5; ++k) {
        const auto truth = Doubles(ran.folds[k].held_out, target), predicted = Doubles(ran.folds[k].held_out, answer);
        const auto& got = ran.outcome.runs[k].val;
        if (!(std::abs(AccuracyOf(truth, predicted) - got.accuracy) <= 1e-6) ||
            !(std::abs(MacroF1Of(truth, predicted) - got.macro_f1) <= 1e-6))
            return false;
    }
    return true;
}

std::vector<std::string> ColumnNames(const cyxwiz::CrossValidationOutcome& outcome) {
    std::vector<std::string> names;
    for (const auto& column : cyxwiz::OutcomeColumns(outcome)) names.push_back(column.name);
    return names;
}

// ---- Against other packages ----

gui::NodeType TypeOf(const std::string& name) {
    static const std::map<std::string, gui::NodeType> types = {
        {"CoxModel", gui::NodeType::CoxModel},
        {"GradientBoostingClassifier", gui::NodeType::GradientBoostingClassifier},
        {"DecisionTreeClassifier", gui::NodeType::DecisionTreeClassifier},
        {"CombinePredictions", gui::NodeType::CombinePredictions}};
    return types.at(name);
}

std::vector<Step> StepsOf(const nlohmann::json& expected) {
    std::vector<Step> steps;
    for (const auto& step : expected.at("steps")) {
        const std::string type = step.at("type").get<std::string>();
        steps.push_back({TypeOf(type), "Step " + std::to_string(steps.size() + 1) + " " + type, step.at("parameters")});
    }
    return steps;
}

std::string AnswerColumn(const Step& step) {
    const char* key = step.type == gui::NodeType::CombinePredictions ? "output_col" : "prediction_col";
    return step.parameters.at(key).get<std::string>();
}

// One case: each fold's scores against the reference's.
Ran CheckCase(const nlohmann::json& expected, const Rows& rows) {
    const std::string what = expected.at("label").get<std::string>();
    const double tolerance = expected.at("tolerance").get<double>();
    std::cout << what << "\n";
    Ran ran = RunFolds("rows", StepsOf(expected), GivenFolds(rows));
    Check(ran.FiveFolds() && ran.outcome.fitted && !ran.outcome.validation_part, what + ": five folds fitted and scored" + ran.Why());
    if (!ran.FiveFolds()) return ran;
    double worst = 0.0;
    for (size_t k = 0; k < 5; ++k) {
        const auto& run = ran.outcome.runs[k];
        const std::map<std::string, double> got = {{"c_index", run.val.c_index.value_or(NAN)},
                                                   {"rmse", run.val.rmse},
                                                   {"mae", run.val.mae},
                                                   {"r2", run.val.r2},
                                                   {"accuracy", run.val.accuracy},
                                                   {"macro_f1", run.val.macro_f1}};
        const int64_t held = std::count(rows.fold.begin(), rows.fold.end(), static_cast<int>(k) + 1);
        bool close = run.val_rows == held && run.train_rows == static_cast<int64_t>(rows.fold.size()) - held && run.epochs == 0;
        std::string figures;
        for (const auto& item : expected.at("folds").at(k).items()) {
            const double value = got.at(item.key()), reference = item.value().get<double>();
            worst = (std::max)(worst, std::abs(value - reference));
            close = close && std::abs(value - reference) <= tolerance;
            figures += " " + item.key() + " " + Num(value, 9) + " (" + Num(reference, 9) + ")";
        }
        Check(close, what + ", fold " + std::to_string(k + 1) + ":" + figures);
    }
    std::printf("  worst difference %.2e (limit %.0e)\n", worst, tolerance);
    return ran;
}

// The answers a fold's fit gave its training rows, then its held-out rows.
std::vector<double> AnswersOf(const cyxwiz::CrossValidationFoldData& fold, const std::string& answer) {
    std::vector<double> values = Doubles(fold.train, answer);
    const std::vector<double> held = Doubles(fold.held_out, answer);
    values.insert(values.end(), held.begin(), held.end());
    return values;
}

// The targets of fold 1's rows replaced by nonsense: what fold 1's fit gives
// stays the same to the last bit (it never read them), and fold 2's, which
// learns from them, changes.
void CheckHeldOutNonsense(const nlohmann::json& expected, const Ran& base, const Rows& rows) {
    const auto steps = StepsOf(expected);
    const std::string answer = AnswerColumn(steps.back());
    const Ran changed = RunFolds("rows_nonsense", steps, GivenFolds(rows));
    const bool both = base.folds.size() >= 2 && changed.folds.size() >= 2;
    const auto fitted = both ? AnswersOf(base.folds[0], answer) : std::vector<double>{};
    Check(both && fitted.size() == rows.fold.size() && fitted == AnswersOf(changed.folds[0], answer) &&
              AnswersOf(base.folds[1], answer) != AnswersOf(changed.folds[1], answer),
          expected.at("label").get<std::string>() + ": nonsense in the rows fold 1 holds out changes no answer of its fit" +
              changed.Why());
}

// ---- The answer scored ----

void CheckArrangements(const Rows& rows) {
    std::cout << "The answer a graph is scored by\n";
    const auto settings = GivenFolds(rows);
    {
        // A chain: the later step names the earlier answer, so its own is scored.
        const std::vector<Step> steps = {Cox("Risk", "risk_a", "x1,x2"), Tree("Classes", "label", "class", "x1,x4,risk_a")};
        const auto step = AnswerOf(steps);
        Check(step && step->refusal.empty() && step->name == "Classes" && step->model == "Decision Tree" &&
                  step->kind == CrossValidationTarget::Classes && step->risk_column == "class" && step->target_column == "label" &&
                  step->members.size() == 1 && !step->IsBlend(),
              "Cox Model -> Decision Tree that names its risk: the tree's classes are scored");
        const Ran ran = RunFolds("rows", steps, settings);
        Check(ScoredByClass(ran, "label", "class"), "and each fold's accuracy and macro F1 are the tree's" + ran.Why());
    }
    {
        const std::vector<Step> steps = {Tree("Classes", "label", "class", "x1,x4"),
                                         Boosted("Trees", "time_to_event", "time", "risk_b", "x1,x2,class")};
        const auto step = AnswerOf(steps);
        Check(step && step->kind == CrossValidationTarget::TimeToEvent && step->risk_column == "risk_b" &&
                  step->time_column == "time" && step->event_column == "event" && step->model == "Gradient Boosting",
              "Decision Tree -> Gradient Boosting that names its class: the risk is scored");
        const Ran ran = RunFolds("rows", steps, settings);
        Check(ScoredByRisk(ran, "risk_b"), "and each fold's C-index is that risk's" + ran.Why());
    }
    {
        // A blend in a blend, of three risks.
        const std::vector<Step> steps = {Cox("A", "risk_a", "x1,x2"), Boosted("B", "time_to_event", "time", "risk_b", "x1,x3"),
                                         Blend("Inner", "risk_a, risk_b", "inner", "rank_average"),
                                         Cox("C", "risk_c", "x3,x4"), Blend("Outer", "inner, risk_c", "outer", "rank_average")};
        const auto step = AnswerOf(steps);
        std::string members;
        if (step)
            for (const auto& member : step->members) members += member.name;
        Check(step && step->refusal.empty() && step->IsBlend() && step->name == "Outer" && step->risk_column == "outer" &&
                  step->model == "Combine Predictions" && members == "ABC" && step->time_column == "time" &&
                  step->event_column == "event",
              "a blend in a blend: the outer one is scored, made from its three model steps (" + members + ")");
        const Ran ran = RunFolds("rows", steps, settings);
        Check(ScoredByRisk(ran, "outer") && ran.outcome.words.blend == "Outer" && ran.outcome.words.several,
              "and each fold's C-index is the outer blend's" + ran.Why());
    }
    {
        // A column of the data beside a model step's answer.
        const std::vector<Step> steps = {Cox("A", "risk_a", "x1,x2"), Blend("With a column", "risk_a, x3", "blend", "rank_average")};
        const auto step = AnswerOf(steps);
        Check(step && step->refusal.empty() && step->IsBlend() && step->risk_column == "blend" && step->members.size() == 1,
              "a data column in the blend is allowed");
        const Ran ran = RunFolds("rows", steps, settings);
        Check(ScoredByRisk(ran, "blend"), "and each fold's C-index is that blend's" + ran.Why());
    }
    {
        // A blend of the data's own columns is a data step.
        const auto alone = AnswerOf({Blend("Columns", "x1, x2", "blend", "rank_average")});
        Check(!alone, "a blend of data columns only: nothing is fitted");
        const auto after = AnswerOf({Cox("A", "risk_a", "x1,x2"), Blend("Columns", "x1, x2", "blend", "rank_average")});
        Check(after && after->refusal.empty() && after->risk_column == "risk_a", "and after a Cox Model the Cox Model is scored");
    }
    {
        // A step that learns from every row, and whose answer nothing reads,
        // is no reason to refuse the model step after it (CheckRefusals has
        // those whose answer is read).
        const auto step = AnswerOf({Neighbours("Neighbours", "near", "x1,x2"), Cox("A", "risk_a", "x1,x2")});
        Check(step && step->refusal.empty() && step->risk_column == "risk_a",
              "KNN -> Cox Model that does not read it: the Cox Model is scored");
        const auto marked = AnswerOf({Neighbours("Neighbours", "near", "x1,x2"), Cox("A", "risk_a", "")});
        Check(marked && marked->refusal.empty(), "nor does a Cox Model with no feature list read a KNN's class");
        // A tree that learns the cluster itself reads it as its target only.
        const auto surrogate = AnswerOf({Clusters("Groups", "x1,x2"), Tree("Classes", "cluster_id", "class", "")});
        Check(surrogate && surrogate->refusal.empty() && surrogate->target_column == "cluster_id",
              "a cluster id may be the target");
        // A column of the data that only begins like one of a mixture's.
        const Step mixture{gui::NodeType::GMMCluster, "Mixture", {{"feature_cols", "x1,x2"}, {"probabilities", "true"}}};
        for (const std::string own : {"probability_of_default", "probability_"}) {
            const auto beside = AnswerOf({mixture, Cox("A", "risk_a", "x1," + own)});
            Check(beside && beside->refusal.empty(), "'" + own + "' is no column of a Gaussian Mixture");
        }
        Step off = mixture;
        off.parameters["probabilities"] = "false";
        const auto without = AnswerOf({off, Cox("A", "risk_a", "x1,probability_0")});
        Check(without && without->refusal.empty(), "nor is 'probability_0' when it writes none");
        // Steps that hand their table on as it is rename nothing.
        const auto checked = AnswerOf({Clusters("Groups", "x1,x2"), {gui::NodeType::RowCountCheck, "Count", nlohmann::json::object()},
                                       {gui::NodeType::CrossValidationNode, "Folds", nlohmann::json::object()},
                                       Cox("A", "risk_a", "x1,x2")});
        Check(checked && checked->refusal.empty() && checked->risk_column == "risk_a",
              "a row count check between a K-Means and a Cox Model that does not read it is no reason to refuse" +
                  (checked ? ": " + checked->refusal : std::string()));
        // Mean reads no group column.
        Step mean = Blend("Mix", "risk_a, risk_b", "mix", "mean");
        mean.parameters["group_col"] = "cluster_id";
        const auto averaged = AnswerOf({Clusters("Groups", "x1,x2"), Cox("A", "risk_a", "x1"), Cox("B", "risk_b", "x2"), mean});
        Check(averaged && averaged->refusal.empty(), "nor is a group column that a mean does not read");
    }
    {
        // Only what a node shows decides its kind: an event column left from
        // another objective is not read.
        Step trees = Boosted("Trees", "classes", "label", "class", "x1,x4");
        trees.parameters["event_column"] = "event";
        const auto step = AnswerOf({trees});
        Check(step && step->kind == CrossValidationTarget::Classes && step->event_column.empty() && step->target_column == "label",
              "a hidden event column does not make classes a time to event");
        const auto forest = AnswerOf({Forest("Forest", "class", "x1,x4")});
        Check(forest && forest->kind == CrossValidationTarget::Classes && forest->model == "Random Forest",
              "a Random Forest is scored by its classes");
        const Ran ran = RunFolds("rows", {Forest("Forest", "class", "x1,x4")}, settings);
        Check(ScoredByClass(ran, "label", "class") && ran.outcome.kind == CrossValidationTarget::Classes,
              "and each fold's accuracy and macro F1 are the forest's" + ran.Why());
        const Ran boosted = RunFolds("rows", {trees}, settings);
        Check(ScoredByClass(boosted, "label", "class"), "Gradient Boosting with classes likewise" + boosted.Why());
    }
}

// ---- Refusals, in words ----

struct Refusal {
    std::string what;
    std::vector<Step> steps;
    std::vector<std::string> words;
};

void CheckRefusals(const Rows& rows) {
    std::cout << "Refusals\n";
    const auto numbers = [](const std::string& name, const std::string& answer) {
        return Boosted(name, "numbers", "number", answer, "x1,x2");
    };
    Step other_time = Cox("B", "risk_b", "x2");
    other_time.parameters["target_col"] = "number";
    Step other_event = Cox("B", "risk_b", "x2");
    other_event.parameters["event_column"] = "label";
    Step turned = Blend("Mix", "number_a, number_b", "mix", "mean");
    turned.parameters["lower_is_sooner"] = "number_a";
    Step turned_risk = Blend("Mix", "risk_a, risk_b", "mix", "rank_average");
    turned_risk.parameters["lower_is_sooner"] = "risk_b";
    const Step rename{gui::NodeType::RenameColumns, "Rename", {{"mapping", "near:other"}}};
    const Step line{gui::NodeType::LinearRegressionNode, "Line", {{"target_col", "number"}, {"feature_cols", "x1"}}};
    const std::string seen_rows = "has seen the rows a fold holds out";
    Step grouped = Blend("Mix", "risk_a, risk_b", "mix", "rank_average");
    grouped.parameters["group_col"] = "cluster_id";
    const Step map{gui::NodeType::UMAPNode, "Map", nlohmann::json::object()};
    const Step near_map{gui::NodeType::TSNENode, "Near map", {{"feature_cols", "x1,x2"}, {"n_components", "3"}}};
    const Step mixture{gui::NodeType::GMMCluster, "Mixture", {{"feature_cols", "x1,x2"}, {"probabilities", "true"}}};
    Step no_target = Boosted("Trees", "classes", "", "class", "x1,x4");
    Step no_time = Boosted("Trees", "time_to_event", "", "risk", "x1,x4");
    Step no_event = Boosted("Trees", "time_to_event", "time", "risk", "x1,x4");
    no_event.parameters["event_column"] = "";
    Step no_event_member = Cox("B", "risk_b", "x2");
    no_event_member.parameters["event_column"] = "";

    const std::vector<Refusal> refusals = {
        {"two answers", {Cox("A", "risk_a", "x1"), Cox("B", "risk_b", "x2")},
         {"hold 2 answers", "'A' (column 'risk_a') and 'B' (column 'risk_b')", "keep one model step before the Data Split",
          "combine them with a Combine Predictions node"}},
        {"a tree with no feature list uses no answer, so there are two",
         {Cox("A", "risk_a", "x1"), Tree("Classes", "label", "class", "")},
         {"hold 2 answers", "'Classes' (column 'class')"}},
        {"a step that learns from every row", {Neighbours("Neighbours", "near", "x1,x2")},
         {"the answer of 'Neighbours' comes from a step that learns from every row", "the rows a fold holds out too"}},
        {"a step that learns from every row after a Cox Model it names",
         {Cox("A", "risk_a", "x1"), Neighbours("Neighbours", "near", "x1,risk_a")},
         {"the answer of 'Neighbours' comes from a step that learns from every row"}},
        {"a blend with a step that learns from every row",
         {Cox("A", "risk_a", "x1"), Neighbours("Neighbours", "near", "x1,x2"), Blend("Mix", "risk_a, near", "mix", "rank_average")},
         {"'Mix' blends the answer of 'Neighbours' (KNN Classifier)", "learns from every row"}},
        // What a step that learns from every row gave, read on the way to the
        // answer: directly, through another model step or a blend, or maybe
        // under another name.
        {"a Cox Model that reads a KNN's class",
         {Neighbours("Neighbours", "near", "x1,x2"), Cox("A", "risk_a", "x1,near")},
         {"'A' reads the answer of 'Neighbours' (KNN Classifier)", seen_rows, "take that column out of 'A'"}},
        {"a model step that reads a tree that reads a KNN's class",
         {Neighbours("Neighbours", "near", "x1,x2"), Tree("Classes", "label", "class", "x1,near"),
          Boosted("Trees", "time_to_event", "time", "risk_b", "x1,class")},
         {"'Classes' reads the answer of 'Neighbours' (KNN Classifier)", seen_rows}},
        {"a blend of a risk that reads a KNN's class",
         {Neighbours("Neighbours", "near", "x1,x2"), Cox("A", "risk_a", "x1,near"), Cox("B", "risk_b", "x2"),
          Blend("Mix", "risk_a, risk_b", "mix", "rank_average")},
         {"'A' reads the answer of 'Neighbours' (KNN Classifier)", seen_rows}},
        {"a tree with no feature list, which takes a cluster id",
         {Clusters("Groups", "x1,x2"), Tree("Classes", "label", "class", "")},
         {"'Classes' has no Feature columns, so it reads the answer of 'Groups' (K-Means)", seen_rows,
          "name the features of 'Classes' without that answer, or take 'Groups' out"}},
        {"a tree with no feature list, which takes a UMAP's columns",
         {map, Tree("Classes", "label", "class", "")},
         {"'Classes' has no Feature columns, so it reads the answer of 'Map' (UMAP)", seen_rows}},
        {"a Cox Model that names a t-SNE's third column",
         {near_map, Cox("A", "risk_a", "x1,tsne_2")},
         {"'A' reads the answer of 'Near map'", seen_rows}},
        {"a tree that learns the cluster from the mixture's own probabilities",
         {mixture, Tree("Classes", "cluster_id", "class", "")},
         {"'Classes' has no Feature columns, so it reads the answer of 'Mixture'", seen_rows}},
        {"a Cox Model that names a mixture's probability",
         {mixture, Cox("A", "risk_a", "x1,probability_1")},
         {"'A' reads the answer of 'Mixture'", seen_rows}},
        {"a blend that ranks inside a K-Means' clusters",
         {Clusters("Groups", "x1,x2"), Cox("A", "risk_a", "x1"), Cox("B", "risk_b", "x2"), grouped},
         {"'Mix' ranks inside the groups of 'Groups' (K-Means)", seen_rows, "choose another column in Rank inside each"}},
        {"a line's residual, which gives the target back",
         {line, Boosted("Trees", "numbers", "number", "number_a", "prediction,residual")},
         {"'Trees' reads the answer of 'Line'", seen_rows}},
        {"a KNN's class that a data step may have renamed",
         {Neighbours("Neighbours", "near", "x1,x2"), rename, Tree("Classes", "label", "class", "x1,other")},
         {"'Neighbours' (KNN Classifier) learns from every row", "'Rename', between it and 'Classes'",
          "move 'Neighbours' after 'Classes'"}},
        {"a tree and a line that both write 'prediction'",
         {Tree("Classes", "label", "prediction", "x1,x4"), line},
         {"the Decision Tree's prediction column 'prediction' is in the data steps' table 2 times",
          "give each step's column a name of its own"}},
        {"a blend that turns a model step's risk round",
         {Cox("A", "risk_a", "x1"), Cox("B", "risk_b", "x2"), turned_risk},
         {"'Mix' turns the risk 'risk_b' round", "a higher risk means the event sooner already",
          "take it out of Lower means sooner"}},
        {"a blend of class labels",
         {Cox("A", "risk_a", "x1"), Forest("Forest", "class", "x1,x4"), Blend("Mix", "risk_a, class", "mix", "rank_average")},
         {"'Mix' blends the answer of 'Forest' (Random Forest), a class label", "class labels cannot be combined"}},
        {"a blend of a risk and a number",
         {Cox("A", "risk_a", "x1"), numbers("B", "number_b"), Blend("Mix", "risk_a, number_b", "mix", "rank_average")},
         {"'Mix' blends 'A' and 'B'", "the first gives a risk, the other a number", "blend model steps of one objective"}},
        {"a blend of two targets",
         {numbers("A", "number_a"), Boosted("B", "numbers", "x5", "number_b", "x1,x2"), Blend("Mix", "number_a, number_b", "mix", "mean")},
         {"they learn different target columns ('number' and 'x5')", "give them the same target column"}},
        {"a blend of two time columns",
         {Cox("A", "risk_a", "x1"), other_time, Blend("Mix", "risk_a, risk_b", "mix", "rank_average")},
         {"they learn different time columns ('time' and 'number')"}},
        {"a blend of two event columns",
         {Cox("A", "risk_a", "x1"), other_event, Blend("Mix", "risk_a, risk_b", "mix", "rank_average")},
         {"they learn different event columns ('event' and 'label')"}},
        {"a rank average of numbers",
         {numbers("A", "number_a"), numbers("B", "number_b"), Blend("Mix", "number_a, number_b", "mix", "rank_average")},
         {"'Mix' gives the rank average of predicted numbers", "no scale to compare with the target 'number'",
          "set its Combine by to mean"}},
        {"a mean that turns a number round", {numbers("A", "number_a"), numbers("B", "number_b"), turned},
         {"'Mix' turns the predicted number 'number_a' round", "take it out of Lower means sooner"}},
        {"no target column", {no_target}, {"'Trees' names no target column: choose the Target column in the Gradient Boosting"}},
        {"no time column", {no_time}, {"'Trees' names no time column: choose the Time column in the Gradient Boosting"}},
        {"no event column", {no_event}, {"'Trees' names no event column: choose the Event column in the Gradient Boosting"}},
        {"a blend with a model step that names no event column",
         {Cox("A", "risk_a", "x1"), no_event_member, Blend("Mix", "risk_a, risk_b", "mix", "rank_average")},
         {"'B' names no event column: choose the Event column in the Cox Model"}},
    };
    for (const auto& refusal : refusals) {
        const Ran ran = RunFolds("rows", refusal.steps, GivenFolds(rows));
        bool said = !ran.outcome.ok && ran.outcome.runs.empty();
        for (const auto& words : refusal.words) said = said && Holds(ran.outcome.error, words);
        Check(said, refusal.what + ran.Why());
    }

    const std::vector<Step> tree = {Tree("Classes", "label", "class", "x1,x4")};
    const std::vector<Step> blend = {Cox("A", "risk_a", "x1"), Cox("B", "risk_b", "x2"),
                                     Blend("Mix", "risk_a, risk_b", "mix", "rank_average")};
    CrossValidationSettings curve;
    curve.train_shares = {0.5, 1.0};
    const Ran tree_curve = RunFolds("rows", tree, curve), blend_curve = RunFolds("rows", blend, curve);
    Check(!tree_curve.outcome.ok && Holds(tree_curve.outcome.error, "learning curve") &&
              Holds(tree_curve.outcome.error, "this graph's Decision Tree is fitted, not trained") &&
              Holds(tree_curve.outcome.error, "scored by its accuracy"),
          "a learning curve of a tree" + tree_curve.Why());
    Check(!blend_curve.outcome.ok && Holds(blend_curve.outcome.error, "this graph's model steps are fitted, not trained") &&
              Holds(blend_curve.outcome.error, "'Mix' is scored by its C-index"),
          "a learning curve of a blend" + blend_curve.Why());
    CrossValidationSettings part;
    part.validation_part = cyxwiz::ValidationPart::On;
    const Ran tree_part = RunFolds("rows", tree, part);
    Check(!tree_part.outcome.ok && Holds(tree_part.outcome.error, "validation part") &&
              Holds(tree_part.outcome.error, "this graph's Decision Tree is fitted in one go"),
          "a validation part asked for" + tree_part.Why());
    CrossValidationSettings strata;
    strata.strata_column = "group";
    const Ran tree_strata = RunFolds("rows", tree, strata), number_strata = RunFolds("rows", {numbers("A", "number_a")}, strata);
    Check(!tree_strata.outcome.ok && Holds(tree_strata.outcome.error, "scored by its accuracy: turn By strata off"),
          "a strata column with classes" + tree_strata.Why());
    Check(!number_strata.outcome.ok && Holds(number_strata.outcome.error, "scored by its MAE: turn By strata off"),
          "a strata column with numbers" + number_strata.Why());
    // With a time to event the strata work whichever model gives the risk.
    strata.fold_of_row = rows.fold;
    const Ran risk_strata = RunFolds("rows", {Boosted("Trees", "time_to_event", "time", "risk", "x1,x2")}, strata);
    bool each = risk_strata.FiveFolds();
    for (const auto& run : risk_strata.outcome.runs) each = each && run.val.strata.size() == 2;
    Check(each, "and with boosted trees and a time to event it gives a C-index per group" + risk_strata.Why());
}

// ---- Rows without a value ----

void CheckRowsWithoutAValue(const Rows& rows) {
    std::cout << "A held-out row the score cannot read\n";
    // Two rows of fold 1 lose one column; the fits read their Train rows
    // only, so nothing but fold 1's score can refuse them.
    std::vector<size_t> holes;
    for (size_t i = 0; i < rows.fold.size() && holes.size() < 2; ++i)
        if (rows.fold[i] == 1) holes.push_back(i);
    const auto without = [&](const std::string& column) {
        Rows changed = rows;
        for (const size_t i : holes) changed.numbers[column][i] = NAN;
        return Source("rows_without_" + column, changed);
    };
    const std::string count =
        "fold 1: 2 of its " + std::to_string(std::count(rows.fold.begin(), rows.fold.end(), 1)) + " held-out rows have ";
    const auto refused = [&](const std::string& column, const std::vector<Step>& steps, const std::string& words) {
        const Ran ran = RunFolds(without(column), steps, GivenFolds(rows));
        Check(!ran.outcome.ok && Holds(ran.outcome.error, count + words), "no " + column + ran.Why());
    };
    refused("label", {Tree("Classes", "label", "class", "x1,x4")},
            "no label in 'label', or no predicted class (a feature with no value): fill or drop them before the Decision Tree");
    refused("number", {Boosted("Numbers", "numbers", "number", "number_a", "x1,x2")},
            "no number in 'number', or no predicted number (a feature with no value): fill or drop them before the Gradient "
            "Boosting");
    refused("time", {Boosted("Trees", "time_to_event", "time", "risk", "x1,x2")},
            "no time above 0, no event of 0 or 1, or no risk (a feature with no value): fill or drop them before the Gradient "
            "Boosting");
    refused("x1", {Cox("A", "risk_a", "x1"), Cox("B", "risk_b", "x2"), Blend("Mix", "risk_a, risk_b", "mix", "rank_average")},
            "no time above 0, no event of 0 or 1, or no combined value (a feature, a blended column or a group with no value): "
            "fill or drop them before the model steps");
}

// ---- Classes ----

void CheckClasses(const Rows& rows) {
    std::cout << "Classes\n";
    {
        // The class 2 is in fold 1's rows only: fold 1's fit never saw it, and
        // no other fold holds it. Every fold is scored over the three classes.
        Rows unseen = rows;
        auto& label = unseen.numbers["label"];
        bool third = false;
        for (size_t i = 0; i < label.size(); ++i) {
            label[i] = label[i] > 0.0 ? 1.0 : 0.0;
            if (rows.fold[i] != 1) continue;
            third = !third;
            if (third) label[i] = 2.0;
        }
        Source("rows_unseen_class", unseen);
        const Ran ran = RunFolds("rows_unseen_class", {Tree("Classes", "label", "class", "x1,x4")}, GivenFolds(rows));
        const auto predicted = ran.FiveFolds() ? Doubles(ran.folds[0].held_out, "class") : std::vector<double>{};
        Check(!predicted.empty() && std::count(predicted.begin(), predicted.end(), 2.0) == 0 &&
                  ran.outcome.runs[0].val.accuracy <= 0.5 && ScoredByClass(ran, "label", "class"),
              "a class the fit never saw is a wrong answer, and the macro F1 is over every class of the rows used" + ran.Why());
    }
    // Drawn folds keep each class's share, by the target or, when a step
    // makes the target, by the Data Input's own label column.
    const auto even = [](const Ran& ran, const std::string& target) {
        if (!ran.FiveFolds()) return false;
        for (const double c : {0.0, 1.0, 2.0}) {
            std::vector<double> in_fold;
            double all = 0.0;
            for (const auto& fold : ran.folds) {
                const auto labels = Doubles(fold.held_out, target);
                in_fold.push_back(static_cast<double>(std::count(labels.begin(), labels.end(), c)));
                all += in_fold.back();
            }
            for (const double n : in_fold)
                if (std::abs(n - all / 5.0) > 1.0) return false;
        }
        return true;
    };
    const Ran by_target = RunFolds("rows", {Tree("Classes", "label", "class", "x1,x4")}, CrossValidationSettings{});
    Check(even(by_target, "label"), "the folds keep the class shares by the model's target" + by_target.Why());
    const std::vector<Step> renamed = {{gui::NodeType::RenameColumns, "Rename", {{"mapping", "label:made"}}},
                                       Tree("Classes", "made", "class", "x1,x4")};
    const Ran by_input = RunFolds(StepsGraph("rows", renamed, AllTrain(), {{"label_column", "label"}}), CrossValidationSettings{});
    Check(even(by_input, "made") && ScoredByClass(by_input, "made", "class"),
          "a target the steps make: by the Data Input's own label column" + by_input.Why());

    // The column the folds keep the shares of.
    const auto table = TableOf(rows);
    const auto shares_of = [&](const std::vector<Step>& steps, const nlohmann::json& input) {
        const auto document = StepsGraph("rows", steps, AllTrain(), input);
        const auto step = cyxwiz::FittedModelStepOf(document.nodes, document.links);
        return step ? cyxwiz::FittedFoldSharesColumn(*table, *step, document.nodes.front()) : std::string("no model step");
    };
    Check(shares_of({Tree("Classes", "label", "class", "x1")}, {{"label_column", "group"}}) == "label" &&
              shares_of({Tree("Classes", "made", "class", "x1")}, {{"label_column", "group"}}) == "group" &&
              shares_of({Tree("Classes", "made", "class", "x1")}, nlohmann::json::object()).empty(),
          "the target when the Data Input holds it, else the Data Input's label, else none");
    Check(shares_of({Boosted("Numbers", "numbers", "number", "number_a", "x1")}, {{"label_column", "label"}}).empty() &&
              shares_of({Boosted("Trees", "time_to_event", "time", "risk", "x1")}, {{"label_column", "label"}}) == "event",
          "numbers keep no shares, a time to event those of its events");
}

// ---- The outcome ----

void CheckOutcomes(const std::map<CrossValidationTarget, Ran>& by_kind, const Rows& rows) {
    std::cout << "The outcome's columns\n";
    const std::vector<std::string> before = {"repeat", "fold", "share", "train_rows", "val_rows"};
    const std::map<CrossValidationTarget, std::vector<std::string>> scores = {
        {CrossValidationTarget::TimeToEvent, {"val_events", "val_c_index"}},
        {CrossValidationTarget::Numbers, {"val_mae", "val_rmse", "val_r2"}},
        {CrossValidationTarget::Classes, {"val_accuracy", "val_macro_f1"}}};
    for (const auto& [kind, columns] : scores) {
        const auto found = by_kind.find(kind);
        std::vector<std::string> want = before;
        want.insert(want.end(), columns.begin(), columns.end());
        want.push_back("seconds");
        std::string names;
        const auto got = found == by_kind.end() ? std::vector<std::string>{} : ColumnNames(found->second.outcome);
        for (const auto& name : got) names += " " + name;
        Check(got == want, "no epochs, no validation part and only the kind's scores:" + names);
        if (found == by_kind.end()) continue;
        const auto& outcome = found->second.outcome;
        const std::string csv = cyxwiz::folds_view::OutcomeCsv(outcome);
        const auto view = cyxwiz::folds_view::BuildCrossValidationView(outcome);
        Check(Holds(csv, columns.front()) && !Holds(csv, "loss") && !Holds(csv, "epoch") &&
                  std::find(view.headers.begin(), view.headers.end(), "val loss") == view.headers.end(),
              "Export CSV likewise, and the view: " + view.headline);
        for (const auto& run : outcome.runs) Check(run.note.empty(), "fold " + std::to_string(run.fold) + " has no note");
    }
    {
        // A fold whose numbers are all one value has no R-squared.
        Rows flat = rows;
        for (size_t i = 0; i < rows.fold.size(); ++i)
            if (rows.fold[i] == 1) flat.numbers["number"][i] = 3.0;
        Source("rows_flat", flat);
        const Ran ran = RunFolds("rows_flat", {Boosted("Numbers", "numbers", "number", "number_a", "x1,x2")}, GivenFolds(rows));
        Check(ran.FiveFolds() && std::isnan(ran.outcome.runs[0].val.r2) && std::isfinite(ran.outcome.runs[1].val.r2) &&
                  std::abs(MaeOf(Doubles(ran.folds[0].held_out, "number"), Doubles(ran.folds[0].held_out, "number_a")) -
                           ran.outcome.runs[0].val.mae) < 1e-9,
              "a fold whose numbers do not vary has a MAE and no R-squared" + ran.Why());
    }
    {
        // A column that varies in fold 2's rows only is constant in fold 2's
        // training rows: its Cox Model leaves it out and the note says so,
        // under the step's name for a blend.
        Rows flagged = rows;
        std::vector<double> flag(rows.fold.size(), 0.0);
        bool on = false;
        for (size_t i = 0; i < flag.size(); ++i) {
            if (rows.fold[i] != 2) continue;
            on = !on;
            flag[i] = on ? 1.0 : 0.0;
        }
        flagged.numbers["flag"] = flag;
        Source("rows_flagged", flagged);
        const Ran alone = RunFolds("rows_flagged", {Cox("A", "risk_a", "x1,flag")}, GivenFolds(rows));
        const Ran blend = RunFolds("rows_flagged",
                                   {Cox("A", "risk_a", "x1,flag"), Cox("B", "risk_b", "x2"),
                                    Blend("Mix", "risk_a, risk_b", "mix", "rank_average")},
                                   GivenFolds(rows));
        const std::string alone_note = alone.FiveFolds() ? alone.outcome.runs[1].note : std::string();
        const std::string blend_note = blend.FiveFolds() ? blend.outcome.runs[1].note : std::string();
        Check(Holds(alone_note, "'flag'") && !Holds(alone_note, "'A'") && alone.outcome.runs[0].note.empty(),
              "a Cox Model's note names the column it left out: " + alone_note + alone.Why());
        Check(blend_note == "'A': " + alone_note && blend.outcome.runs[0].note.empty(),
              "a blend's note names the step too: " + blend_note + blend.Why());
    }
}

// ---- Fit on all rows ----

void CheckAllRows() {
    std::cout << "Fit on all rows\n";
    const nlohmann::json split = {{"seed", "7"}, {"train_ratio", "0.7"}, {"val_ratio", "0.15"}, {"test_ratio", "0.15"}};
    const auto fit = [&](const std::vector<Step>& steps, const std::string& strata) {
        return cyxwiz::FitFittedModelOnAllRows(Launched(StepsGraph("rows", steps, split)), strata);
    };
    // A column's values on the graph's test rows (marked 2).
    const auto on_test = [](const cyxwiz::AllRowsFit& fitted, const std::string& column) {
        const auto parts = Doubles(fitted.table, cyxwiz::kSplitPartitionColumn), values = Doubles(fitted.table, column);
        std::vector<double> kept;
        for (size_t i = 0; i < parts.size() && i < values.size(); ++i)
            if (parts[i] == 2.0) kept.push_back(values[i]);
        return kept;
    };
    const auto whole = [](const cyxwiz::AllRowsFit& fitted, CrossValidationTarget kind) {
        return fitted.ok && fitted.kind == kind && fitted.rows + fitted.test_rows == 300 && fitted.test_rows > 20;
    };
    const auto why = [](const cyxwiz::AllRowsFit& fitted) { return fitted.error.empty() ? std::string() : ": " + fitted.error; };
    {
        const auto tree = fit({Tree("Classes", "label", "class", "x1,x4")}, "");
        const auto truth = on_test(tree, "label"), predicted = on_test(tree, "class");
        Check(whole(tree, CrossValidationTarget::Classes) && std::abs(AccuracyOf(truth, predicted) - tree.test.accuracy) <= 1e-6 &&
                  std::abs(MacroF1Of(truth, predicted) - tree.test.macro_f1) <= 1e-6 && !tree.test_c_index && tree.events == 0,
              "classes: the test rows' accuracy and macro F1: " + cyxwiz::folds_view::AllRowsFittedLine(tree).text + why(tree));
        const auto strata = fit({Tree("Classes", "label", "class", "x1,x4")}, "group");
        Check(!strata.ok && Holds(strata.error, "turn By strata off"), "and no strata" + why(strata));
    }
    {
        const auto numbers = fit({Boosted("Numbers", "numbers", "number", "number_a", "x1,x2")}, "");
        Check(whole(numbers, CrossValidationTarget::Numbers) &&
                  std::abs(MaeOf(on_test(numbers, "number"), on_test(numbers, "number_a")) - numbers.test.mae) <= 1e-9 &&
                  numbers.test.rmse >= numbers.test.mae && std::isfinite(numbers.test.r2),
              "numbers: the test rows' MAE, RMSE and R-squared: " + cyxwiz::folds_view::AllRowsFittedLine(numbers).text +
                  why(numbers));
    }
    {
        const auto blend = fit({Cox("A", "risk_a", "x1,x2"), Boosted("B", "time_to_event", "time", "risk_b", "x1,x3"),
                                Blend("Mix", "risk_a, risk_b", "mix", "rank_average")},
                               "");
        const auto c = cyxwiz::ConcordanceIndex(on_test(blend, "time"), on_test(blend, "event"), on_test(blend, "mix"));
        Check(whole(blend, CrossValidationTarget::TimeToEvent) && c.index && blend.test_c_index &&
                  std::abs(*c.index - *blend.test_c_index) <= 1e-12 && blend.words.blend == "Mix" && blend.events > 0,
              "a blend of risks: the test rows' C-index: " + cyxwiz::folds_view::AllRowsFittedLine(blend).text + why(blend));
        const auto refused = fit({Cox("A", "risk_a", "x1"), Cox("B", "risk_b", "x2")}, "");
        Check(!refused.ok && Holds(refused.error, "hold 2 answers"), "two answers are refused here too" + why(refused));
    }
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_cross_validation_model_steps")) return 1;
    g_work = fs::temp_directory_path() / "cyxwiz_cross_validation_model_steps";
    std::error_code ec;
    fs::remove_all(g_work, ec);
    const fs::path project = g_work / "project";
    fs::create_directories(project);
    g_roots = {project.string(), (project / "artifacts").string(), (project / "exports").string(),
               (project / "cache" / "ingestion").string()};

    nlohmann::json fixture;
    {
        std::ifstream in(CYXWIZ_CROSS_VALIDATION_MODEL_STEPS_FIXTURE);
        fixture = nlohmann::json::parse(in);
    }
    const Rows rows = ReadRows(fixture);
    Source("rows", rows);
    Rows nonsense = rows;
    for (size_t i = 0; i < rows.fold.size(); ++i) {
        if (rows.fold[i] != 1) continue;
        nonsense.numbers["time"][i] = 1.0 + static_cast<double>(rows.fold.size() - i);
        nonsense.numbers["event"][i] = 1.0 - rows.numbers.at("event")[i];
        nonsense.numbers["number"][i] = 1000.0 - rows.numbers.at("number")[i];
        nonsense.numbers["label"][i] = 2.0 - rows.numbers.at("label")[i];
    }
    Source("rows_nonsense", nonsense);

    std::map<CrossValidationTarget, Ran> by_kind;  // the first case of each kind
    for (const auto& expected : fixture.at("cases")) {
        Ran ran = CheckCase(expected, rows);
        CheckHeldOutNonsense(expected, ran, rows);
        if (ran.FiveFolds()) by_kind.emplace(ran.outcome.kind, std::move(ran));
    }
    Check(by_kind.size() == 3, "the cases hold a time to event, numbers and classes");

    CheckArrangements(rows);
    CheckRefusals(rows);
    CheckRowsWithoutAValue(rows);
    CheckClasses(rows);
    CheckOutcomes(by_kind, rows);
    CheckAllRows();

    fs::remove_all(g_work, ec);
    std::cout << (g_failures == 0 ? "cross-validation of model steps: OK\n" : "cross-validation of model steps: FAILED\n");
    return g_failures == 0 ? 0 : 1;
}
