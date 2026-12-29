#include "layer_capture_controls.h"
#include "studio_debugger_widgets.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/layer_capture_plan.h"

#include <imgui.h>

namespace cyxwiz {

bool RenderLayerCaptureControls(core::StudioDebuggerConfig& settings) {
    using core::LayerCaptureWhen;
    const auto before = settings;
    ImGui::TextUnformatted("When");
    const char* modes[]{"Off", "Local Debug", "Training"};
    int when = static_cast<int>(settings.capture_when);
    SubViewSelector("##capture_when", modes, 3, &when);
    settings.capture_when = static_cast<LayerCaptureWhen>(when);

    ImGui::PushTextWrapPos(0.0f);
    if (settings.capture_when == LayerCaptureWhen::Off) {
        ImGui::TextDisabled("Skip evaluation snapshots. Backward history is independent.");
    } else {
        if (settings.capture_when == LayerCaptureWhen::Training) {
            ImGui::TextUnformatted("Every N epochs");
            ui::NumberField("##capture_every", &settings.capture_every_epochs, 1, 1000, 1, 108.f,
                            "Include the last completed epoch even after early stopping.");
            ImGui::TextDisabled("Includes Local Debug and the final epoch.");
        } else
            ImGui::TextDisabled("One capture per Local Debug run.");
        ImGui::Spacing();
        ImGui::TextUnformatted("What to keep");
        ImGui::Checkbox("Activations", &settings.capture_activations);
        ImGui::SetItemTooltip("Inputs and outputs at each call. Disconnected pins are skipped.");
        ImGui::Checkbox("Parameters", &settings.capture_parameters);
        ImGui::SetItemTooltip("Weights, biases and kept state including BatchNorm running statistics.");
        ImGui::Checkbox("Parameter gradients", &settings.capture_gradients);
        ImGui::SetItemTooltip("Evaluation gradients require one training loss. Live backward history is separate.");
        if (!settings.capture_activations && !settings.capture_parameters && !settings.capture_gradients)
            ImGui::TextColored(ui::CurrentTokens().warning, "Choose a tensor type to enable capture.");
        ImGui::Spacing();
        ImGui::TextUnformatted("Evaluate on");
        const char* inputs[]{"Picked sample", "Batch of 8"};
        int input = settings.capture_batch ? 1 : 0;
        SubViewSelector("##capture_input", inputs, 2, &input);
        settings.capture_batch = input == 1;
        ImGui::TextDisabled("Start at the picked item. A batch takes up to seven more.");
        ImGui::Spacing();
        ImGui::TextUnformatted("Snapshot limit (KiB)");
        ui::NumberField("##capture_limit", &settings.capture_limit_kib, 1, layer_capture::kMaxKiB, 1, 132.f,
                        "Whole tensors only. Up to 256 MiB of tensor data per evaluation.");
        ImGui::TextUnformatted("Keep last N runs");
        ui::NumberField("##keep_capture_runs", &settings.keep_capture_runs, 1, 1000, 1, 108.f,
                        "Count saved capture runs in this project. Preserve training records and sample history.");
    }
    ImGui::PopTextWrapPos();
    return !(settings == before);
}
}  // namespace cyxwiz
