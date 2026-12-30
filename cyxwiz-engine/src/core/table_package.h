#pragma once

// A table graph as a folder that scores new rows without the Engine
// (TOFIX188 188.1a): the steps before the Data Split and the models they
// fitted, written down in plan.json, and one Python program that carries the
// plan out with duckdb, pyarrow and numpy (python_tools/table_package). The
// steps run once here, as a cross-validation's folds do (CaptureStepRun), and
// the package keeps what that run did: each SQL step's query as it ran, with
// the values it was fitted with, each scaler's saved values and each model
// step's model file. A Data Input that reads a file another graph wrote is
// followed back to that graph, by the lineage the Engine keeps beside the file
// (dataset_lineage.h), so the package starts from the raw files. GUI-free; used
// by the --export-package command.

#include "graph_model.h"

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace cyxwiz {

// Which rows the steps learn from: the Data Split's Train rows, as Execute
// Pipeline, or every row but its test rows, as Fit on all rows.
enum class PackageFit { TrainRows, AllRows };

struct TablePackageRequest {
    std::filesystem::path graph;  // a .cyxgraph file
    std::filesystem::path out;    // a new or an empty folder
    std::string project_root;     // "": the folder of the graph, and for an earlier graph its own
    PackageFit fit = PackageFit::TrainRows;
    // Columns new rows may come without, besides the ones the model steps
    // learn (their Target, Time and Event columns): an answer a step before them
    // renames or makes a column from.
    std::vector<std::string> answer_columns;
    // Start at the files the graph's Data Inputs read, whatever wrote them.
    bool stop_at_table = false;
    // Given the chain, a line per step, when all is checked and before anything
    // is written.
    std::function<void(const std::vector<std::string>&)> before_writing;
};

struct TablePackageResult {
    bool ok = false;
    std::vector<std::string> refusals;  // why the graph cannot be exported, all of them
    std::string error;                  // the run or the writing failed
    std::vector<std::string> steps;     // the chain, a line per step, the earlier graphs' and the ones left out too
    std::string fit;                    // the rows the steps learned from: "the Train rows, 36 of 60"
    std::vector<std::string> outcomes;  // the fitted steps' outcome lines and what to know about the answer
};

// Writes the package at `out`, or nothing: it is made beside `out` and moved
// there when it is whole. `cancelled` stops the run of the steps. The graph's
// relative data paths are the project's (ResolveProjectDataPath); a caller
// that opens no graph in the editor sets the graph's own folder for them
// (SetGraphDataSearchDirectoryFromGraphFile). Here an earlier graph's are
// looked up from its own folder.
TablePackageResult ExportTablePackage(const TablePackageRequest& request, const std::function<bool()>& cancelled = {});

// How a step goes into a package, by its node's type. Every type the data
// pipeline runs has its row (test_table_package walks them): one without a
// translation is refused by the step's name, with why and what to do instead.
struct PackageStepRule {
    gui::NodeType type;
    // "source": a Data Input, whose file is new rows or another graph's table.
    // "sql": its query runs in the package. "scale": a scaler's saved values
    // are applied. "rename": columns get other names. "cox", "trees": the
    // arithmetic of the model it fitted. "skip": it changes no row, and is left
    // out. "": it is refused. (The plan has one kind more, "read": a Data Input
    // whose rows another graph of the package gives.)
    const char* kind;
    const char* reason;  // why it is left out, or why it is refused and what to do; "" for the others
};
const std::vector<PackageStepRule>& PackageStepRules();

// The parts of a query by which it can use the Train, Validation and Test marks
// of the rows it reads without naming them (a NATURAL join, COLUMNS(...)), each
// as the rest of a sentence that begins with the step's name: what it is, why a
// package cannot hold it and what to write instead. A query that has one is
// refused when a table it reads is marked.
std::vector<std::string> HiddenUsesOfMarks(const std::string& sql);

}  // namespace cyxwiz
