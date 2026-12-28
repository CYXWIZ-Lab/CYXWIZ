#pragma once

#include "code_export.h"

namespace cyxwiz {

// User-facing exports only return usable source. On refusal, return empty
// text and the original diagnostic. ExportGraphCode retains its diagnostic
// Python scripts for the existing callers that inspect them.
std::string ExportGraphCodeChecked(const std::vector<::gui::MLNode>& nodes,
                                   const std::vector<::gui::NodeLink>& links, CodeFramework framework,
                                   std::string& error, const CodeExportOptions& options = {});

}  // namespace cyxwiz
