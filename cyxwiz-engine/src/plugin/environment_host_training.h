#pragma once

#include <pybind11/pybind11.h>

namespace cyxwiz::plugin {

// The Engine's reinforcement learning in _cyxwiz_envs: Graph (a .cyxgraph
// file, compiled), Run (its training) and Policy (what it learned).
void BindHostTraining(pybind11::module_& m);

// Stops every run this module started and waits for its end. Called with the
// GIL held, before the plugins unload.
void StopHostRuns();

}  // namespace cyxwiz::plugin
