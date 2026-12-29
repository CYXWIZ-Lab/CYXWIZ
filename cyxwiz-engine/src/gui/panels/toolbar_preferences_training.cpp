// Preferences > Training: the user's defaults for training choices that new
// nodes start with. Engine-wide, applied and saved at once.

#include "toolbar.h"

#include "../../core/audio_clip_mode.h"
#include "../../core/audio_input_presentation.h"
#include "../../core/engine_config.h"
#include "../../core/rl/run_keeping.h"
#include "../ui_buttons.h"
#include "../ui_widgets.h"

#include <imgui.h>

namespace cyxwiz {

void ToolbarPanel::RenderTrainingPreferences() {
    auto& engine_config = core::EngineConfig::Instance();
    const core::TrainingDefaultsConfig saved = engine_config.GetTrainingDefaults();
    core::TrainingDefaultsConfig settings = saved;

    ImGui::Spacing();
    ImGui::Text("Fine-tuning");
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::TextUnformatted("A frozen BatchNorm");
    static const char* const kStatistics[] = {"Keeps its statistics", "Keeps updating statistics"};
    int statistics = settings.frozen_batchnorm_keeps_statistics ? 0 : 1;
    if (ui::SegmentedControl("##frozen_batchnorm_statistics", kStatistics, 2, &statistics))
        settings.frozen_batchnorm_keeps_statistics = statistics == 0;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("What a new BatchNorm node's \"When frozen\" setting starts as. Keeping its statistics uses "
                        "the loaded running mean and variance while the rest trains, the usual choice for "
                        "fine-tuning on a small dataset. Keeping them updating is what PyTorch does when only "
                        "requires_grad is off. Each node can still be set on its own in Properties.");
    ImGui::PopTextWrapPos();

    ImGui::Spacing();
    ImGui::Spacing();
    ImGui::Text("Resume checkpoints");
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("A new Data Loader keeps");
    ImGui::SameLine();
    ui::NumberField("##keep_resume_checkpoints", &settings.keep_resume_checkpoints,
                    core::TrainingDefaultsConfig::kMinKeepResumeCheckpoints,
                    core::TrainingDefaultsConfig::kMaxKeepResumeCheckpoints, 1, 44.0f,
                    "Resume checkpoints a run keeps in its folder");
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("per run");
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("What a new Data Loader node's \"Keep resume checkpoints\" starts as. A run writes one at each "
                        "epoch end and keeps the newest this many; Train > Resume a run... lists each one kept and "
                        "continues the one you pick. 0 keeps none: a stopped run then cannot be continued. Each Data Loader can still "
                        "be set on its own in Properties.");
    ImGui::PopTextWrapPos();

    // A new learner's Checkpoints settings (rl/run_keeping.h), in short rows:
    // none depends on the window's width
    ImGui::Spacing();
    ImGui::TextUnformatted("A new PPO, SAC, TD3 or DQN");
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("saves every");
    ImGui::SameLine();
    ui::NumberField("##rl_save_every_minutes", &settings.rl_save_every_minutes, 0, rl_keeping::kMaxSaveEveryMinutes, 1,
                    52.0f, "Minutes between two checkpoints of a run; 0 = only at Stop and at the end");
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("minutes");
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("keeps");
    ImGui::SameLine();
    ui::NumberField("##rl_keep_resume_checkpoints", &settings.rl_keep_resume_checkpoints, 0, rl_keeping::kMaxKeep, 1,
                    44.0f, "Resume checkpoints a run keeps in its folder; 0 = none");
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("per run");
    ImGui::Checkbox("compares best and last on", &settings.rl_compare_best_last);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("At a run's end its best policy and its last one play the same starts, and the better one "
                          "is kept. Off: the last one is kept.");
    ImGui::SameLine();
    ImGui::BeginDisabled(!settings.rl_compare_best_last);
    ui::NumberField("##rl_compare_starts", &settings.rl_compare_starts, rl_keeping::kMinCompareStarts,
                    rl_keeping::kMaxCompareStarts, 10, 52.0f, "Starts each of the two policies plays");
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("starts");
    ImGui::EndDisabled();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("What a new PPO, SAC, TD3 or DQN node's \"Checkpoints\" settings start as. A run writes a "
                        "checkpoint this often while it trains, at Stop and at its end, and keeps the newest ones; a "
                        "run that is cut off goes on from the last one. 0 minutes writes them only at Stop and at "
                        "the end; keeping 0 writes none. At its end a run plays its best policy and its last one on "
                        "the same starts and keeps the better one. Each node can still be set on its own in "
                        "Properties.");
    ImGui::PopTextWrapPos();

    ImGui::Spacing();
    ImGui::Spacing();
    ImGui::Text("Audio clips");
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::TextUnformatted("A Data Input reading audio cuts its clips by");
    int mode = 0;
    for (size_t i = 0; i < kAudioClipModeWords.size(); ++i)
        if (settings.audio_clip_mode == kAudioClipModeWords[i]) mode = static_cast<int>(i);
    if (ui::SegmentedControl("##audio_clip_mode", audio_input_view::kClipModeLabels, 4, &mode))
        settings.audio_clip_mode = kAudioClipModeWords[static_cast<size_t>(mode)];
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Length");
    ImGui::SameLine();
    ui::NumberFieldOptions length;
    length.min = core::TrainingDefaultsConfig::kMinAudioLengthSeconds;
    length.max = core::TrainingDefaultsConfig::kMaxAudioLengthSeconds;
    length.step = 0.5;
    length.format = "%.2f";
    length.width = 60.0f;
    length.hint = "The length cap of Head, Centre and Random";
    ui::NumberField("##audio_length_seconds", &settings.audio_length_seconds, length);
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("seconds");
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("What a Data Input's clip mode and length start as when it reads audio and has none set yet. "
                        "Head cuts each clip at the length from its start; Centre around its middle; Random (Train) "
                        "at a place drawn each epoch, the middle for Validation and Test; Whole clip keeps every clip "
                        "whole and carries its length. Each Data Input can still be set on its own.");
    ImGui::PopTextWrapPos();

    if (!(settings == saved)) {
        engine_config.SetTrainingDefaults(settings);
        engine_config.Save();
    }

    // How the Training Dashboard's charts start; its View options change
    // them for the session
    using TD = core::TrainingDashboardConfig;
    const TD saved_view = engine_config.GetTrainingDashboard();
    TD view = saved_view;
    ImGui::Spacing();
    ImGui::Spacing();
    ImGui::Text("Training Dashboard");
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("How the charts start each time the Engine starts. The dashboard's View options change them "
                        "for the session.");
    ImGui::PopTextWrapPos();
    ImGui::Checkbox("Auto scale", &view.auto_scale);
    ImGui::Checkbox("Follow the latest epoch", &view.follow_current_epoch);
    ImGui::SameLine();
    ImGui::BeginDisabled(!view.follow_current_epoch);
    ImGui::TextDisabled("epochs shown");
    ImGui::SameLine();
    ui::NumberField("##dash_epoch_window", &view.epoch_window, TD::kMinEpochWindow, TD::kMaxEpochWindow, 1, 44.0f);
    ImGui::EndDisabled();
    ImGui::Checkbox("Log loss axis", &view.log_loss_axis);
    ImGui::Checkbox("Smooth", &view.smooth);
    ImGui::SameLine();
    ImGui::BeginDisabled(!view.smooth);
    ImGui::TextDisabled("points in the moving average");
    ImGui::SameLine();
    ui::NumberField("##dash_smooth_window", &view.smooth_window, TD::kMinSmoothWindow, TD::kMaxSmoothWindow, 1,
                    44.0f);
    ImGui::EndDisabled();
    ImGui::Checkbox("Show each loss", &view.show_each_loss);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("A graph with several losses: the loss chart starts with each loss's line (its own value, "
                          "training solid and validation dashed) beside the total. Off: the total only; the chips "
                          "above the charts show a loss for the session.");
    if (!(view == saved_view)) {
        engine_config.SetTrainingDashboard(view);
        engine_config.Save();
    }
}

}  // namespace cyxwiz
