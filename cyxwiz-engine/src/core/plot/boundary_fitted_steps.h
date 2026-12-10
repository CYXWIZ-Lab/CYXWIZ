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
#include <string>
#include <vector>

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

// Rows [n][features] through the steps in order, each in Transform Only with
// its saved values: what the model sees. False with `error` in words.
bool ApplyBoundarySteps(const std::vector<BoundaryStep>& steps, const std::vector<std::string>& features,
                        const BoundaryMatrix& rows, BoundaryMatrix& out, std::string& error);

// "Standard Scaler, fitted on the training rows"; several: "Missing Value,
// then Standard Scaler, fitted on the training rows".
std::string BoundaryStepsWords(const std::vector<BoundaryStep>& steps);

}  // namespace cyxwiz::plot
