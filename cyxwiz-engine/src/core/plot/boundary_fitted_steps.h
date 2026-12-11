#pragma once

// The fitted steps between a classifier's rows and the model (TOFIX253 1.6):
// a Standard Scaler that fits on the training rows, say. The decision
// boundary runs every grid point through them, with the values they saved,
// then through the model, so its axes read real units. That holds when each
// step only shifts and scales its columns (or leaves complete rows alone);
// after a step that cannot be undone exactly (PCA, Quantile Transform) the
// axes show the values the model sees, labelled scaled.

#include "decision_boundary.h"
#include "../graph_model.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace arrow {
class Table;
}

namespace cyxwiz {
class ColumnTransformOperator;
}

namespace cyxwiz::plot {

struct BoundaryStep {
    gui::NodeType type = gui::NodeType::StandardScaler;
    std::string name;                               // the node's name
    std::map<std::string, std::string> parameters;  // its settings
    std::string state_path;                         // the fitted values its last run saved or used
};

// True for the steps a grid point can go through and still be read in real
// units: Standard, MinMax, Max-Abs and Robust Scaler (each column shifted and
// scaled), and Missing Value (a complete row stays as it is).
bool StepKeepsRealUnits(gui::NodeType type);

// The steps ready to take grid points: each step is set up once, in
// Transform Only with its saved values (read once), and then takes the rows
// a chunk at a time. A step's saved values can cover columns the model does
// not read (a scaler with empty Columns scales every numeric column, the
// label too): those columns go with each chunk, held at their median over
// the rows before the steps. They change nothing the model reads.
class BoundaryStepRunner {
public:
    BoundaryStepRunner();
    ~BoundaryStepRunner();
    BoundaryStepRunner(const BoundaryStepRunner&) = delete;
    BoundaryStepRunner& operator=(const BoundaryStepRunner&) = delete;

    // `raw_rows`: the rows before the steps (the held columns' medians).
    // False with `error` in words (a clause: "Standard Scaler: ...").
    bool Prepare(const std::vector<BoundaryStep>& steps, const std::vector<std::string>& features,
                 const arrow::Table& raw_rows, std::string& error);
    // Rows [n][features] through the steps: what the model sees.
    bool Apply(const BoundaryMatrix& rows, BoundaryMatrix& out, std::string& error);

private:
    std::vector<std::string> features_;
    std::vector<std::pair<std::string, double>> held_;  // columns only the steps read, and their value
    std::vector<std::unique_ptr<ColumnTransformOperator>> ops_;
    std::vector<std::string> names_;
};

// "Standard Scaler, fitted on the training rows"; several: "Missing Value,
// then Standard Scaler, fitted on the training rows".
std::string BoundaryStepsWords(const std::vector<BoundaryStep>& steps);

}  // namespace cyxwiz::plot
