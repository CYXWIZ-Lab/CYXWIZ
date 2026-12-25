#pragma once

#include <string>

namespace cyxwiz {

// Keep actionable capture and graph explanations visible. Device exceptions
// can contain source paths, kernel diagnostics and a complete stack trace.
inline std::string EvaluationSummary(const std::string& reason) {
    if (reason.find("CUDA_ERROR_INVALID_CONTEXT") != std::string::npos)
        return "CUDA could not start evaluation. Check the selected GPU in Preferences.";
    if (reason.find_first_of("\r\n") != std::string::npos || reason.size() > 220 ||
        reason.find("ArrayFire") != std::string::npos || reason.find("CUDA") != std::string::npos)
        return "Evaluation failed. Open Details for the device or model error.";
    return {};
}

}  // namespace cyxwiz
