#pragma once
#include "layer_capture_store.h"
#include "studio_controlled_replay.h"
#include <arrayfire.h>

// Private, verified execution plan shared by the fixed-evaluation readers.
namespace cyxwiz::controlled::detail {
struct Loaded {
    TrainingRunRecord run;
    std::shared_ptr<LayerCapture> capture;
    Source View() const { return {run, *capture}; }
};
using Values = std::vector<af::array>;
Loaded Open(const std::string& run, const std::string& label, const std::atomic_bool& cancel);
void Require(bool ok, const std::string& message);
void Check(const std::atomic_bool& cancel);
const Tensor& Get(const CapturedLayer&, CapturedTensorRole, const std::string&);
void Plan(Result&, const Recipe&, Source, bool gradient = false, bool outputs_only = false);
std::vector<float> ReadMatrix(Result&, const af::array&);
af::array Forward(const CapturedLayer&, const af::array&, bool relu);
Scores Score(Result&, const af::array&, float weight);
Values Baseline(Result&, Source, const std::atomic_bool&);
// Regression assertions need an independent observation even when the normal
// replay would reuse this call's baseline output.
Result EvaluateObserved(const Recipe&, Source, Edit, std::optional<Source>, const std::atomic_bool&, int node);
} // namespace cyxwiz::controlled::detail
