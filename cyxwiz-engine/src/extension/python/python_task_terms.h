#pragma once

// The Python side of a task's Engine terms (TOFIX258): a bundle's term as a
// kind a task node can pick, and the code of a run's terms behind
// rl::IEngineTerms. Describing a kind never runs code; making the terms
// imports each bundle's node.py, as a Python node does, and needs the
// interpreter running (PythonNodeRuntime::Ready).

#include "../../core/python_node_bundle.h"
#include "../../core/rl/engine_terms.h"

#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

// "py:<bundle id>/<Name>" with the term's settings from node.json. `changed`:
// not approved, but other code of this bundle was.
rl::EngineTermKind PythonTermKind(const PythonBundle& bundle, const PythonBundleTerm& term, bool approved, bool changed);

// The terms' objects, ready to answer (an rl::EngineTermsMaker). One call of
// Rewards takes the interpreter lock once for all of them.
std::unique_ptr<rl::IEngineTerms> MakePythonTerms(const std::vector<rl::EngineTerm>& terms, std::string& error);

}  // namespace cyxwiz
