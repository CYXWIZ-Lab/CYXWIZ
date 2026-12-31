#pragma once

namespace cyxwiz {
struct StudioDifferenceView;

// Read the active comparison cursor without copying or rereading saved tensors.
void RenderDifferenceInspector(const StudioDifferenceView& view);
}  // namespace cyxwiz
