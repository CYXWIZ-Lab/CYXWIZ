#include <stdexcept>
#include "audio_loader.h"

#include "../../core/async_task_manager.h"
#include "../../core/audio_manifest.h"
#include "../../core/data_input_parameters.h"
#include "../../core/data_registry.h"
#include "../../core/dataset_audit.h"
#include "../../core/graph_compiler.h"  // PreprocessingDomain
#include "../../core/path_text.h"
#include "../../core/sound_index_service.h"

#include <spdlog/spdlog.h>

namespace cyxwiz::loaders {

namespace {

// "397 audio files, 10 classes; 3 more cannot be used and are left out";
// paired speech: "13100 recordings with text; ..."
std::string LoadedText(const cyxwiz::DataRegistry::AudioDatasetEntry& entry) {
    const size_t left_out = entry.manifest ? entry.manifest->rows.size() - entry.num_samples : 0;
    std::string text = entry.paired ? std::to_string(entry.num_samples) + " recordings with text"
                       : entry.Unlabeled() ? std::to_string(entry.num_samples) + " audio files, no labels"
                                    : std::to_string(entry.num_samples) + " audio files, " +
                                          std::to_string(entry.num_classes) + " classes";
    if (left_out > 0) text += "; " + std::to_string(left_out) + " more cannot be used and " + (left_out == 1 ? "is" : "are") + " left out";
    return text;
}

}  // namespace

bool AudioLoader::ValidateApplyContext(const ApplyContext& ctx,
                                       std::string& err) const {
    if (ctx.source_path.empty()) {
        err = ctx.audio_paired ? "Paired speech needs its CSV / TSV / pipe file" : "Audio load needs a folder path";
        return false;
    }
    if (ctx.dataset_name.empty()) {
        err = "Dataset name is empty";
        return false;
    }
    // Flat layout requires a labels CSV — cheap UI-thread precheck.
    if (!ctx.audio_paired && !ctx.audio_labeled_subdirs && !ctx.audio_unlabeled && ctx.audio_labels_csv.empty()) {
        err = "A flat folder needs a labels CSV: choose one, or set Labels from to Class folders. "
              "Noise or room recordings need none: set it to No labels";
        return false;
    }
    return true;
}

uint64_t AudioLoader::LaunchAsyncLoad(const ApplyContext& ctx,
                                      std::shared_ptr<AsyncLoadState> state) {
    if (!state) return 0;

    // A previous dataset under another name stays until this load succeeds:
    // PollAsyncLoadResult drops it then, and keeps it when this one fails.

    // Build the registry entry skeleton on the UI thread; the worker
    // fills num_samples / num_classes / class_names from a folder scan.
    // Captured by value — the dialog can close mid-load without racing.
    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.folder_path     = cyxwiz::PathFromText(ctx.source_path);
    entry.labeled_subdirs = ctx.audio_labeled_subdirs;
    if (!ctx.audio_labeled_subdirs && !ctx.audio_unlabeled) {
        entry.csv_path     = cyxwiz::PathFromText(ctx.audio_labels_csv);
        entry.filename_col = ctx.audio_filename_col;
        entry.label_col    = ctx.audio_label_col;
        entry.group_col    = ctx.audio_group_col;
    }
    entry.target_sr    = ctx.audio_target_sr;
    entry.max_duration = ctx.audio_max_duration > 0.0f ? ctx.audio_max_duration : 5.0f;
    entry.clip_mode    = ctx.audio_clip_mode;
    if (ctx.audio_paired) {
        // The recordings beside the file; each read whole (a sentence is
        // not cut to a length).
        const std::filesystem::path file = cyxwiz::PathFromText(ctx.source_path);
        entry.paired          = true;
        entry.labeled_subdirs = false;
        entry.csv_path        = file;
        entry.folder_path     = file.parent_path();
        entry.filename_col    = ctx.audio_filename_col;
        entry.group_col       = ctx.audio_group_col;
        entry.text_col        = ctx.audio_text_col;
        entry.speaker_col     = ctx.audio_speaker_col;
        entry.durations_col   = ctx.audio_durations_col;
        entry.durations_mode  = ctx.audio_durations_mode;
        entry.durations_count = ctx.audio_durations_count;
        entry.lowercase       = ctx.audio_lowercase;
        entry.delimiter       = ctx.delimiter;
        entry.has_header      = ctx.has_header;
        entry.quote           = ctx.quote_char;
        entry.clip_mode       = cyxwiz::AudioClipMode::Whole;
    }

    const std::string name   = ctx.dataset_name;

    state->dataset_name = name;
    state->previous_dataset_name = ctx.previous_dataset_name;
    state->source_path  = ctx.source_path;

    auto& mgr = cyxwiz::AsyncTaskManager::Instance();
    return mgr.RunAsync(
        "Loading audio " + name,
        [name, entry, state]
        (cyxwiz::LambdaTask& task) {
            try {
                task.ReportProgress(0.05f, "Listing the recordings");

                auto& reg = cyxwiz::DataRegistry::Instance();
                cyxwiz::DataRegistry::AudioDatasetEntry final_entry = entry;
                // Each file is decoded once, for the check and for the index.
                const auto heard = std::make_shared<cyxwiz::HeardSounds>();
                cyxwiz::LoadAudioManifest(final_entry, [&task](size_t done, size_t total) {
                    task.ReportProgress(0.05f + 0.85f * static_cast<float>(done) / static_cast<float>(total),
                                        "Checking recording " + std::to_string(done) + " of " + std::to_string(total));
                    return !task.ShouldStop();
                }, cyxwiz::HearWhileChecking(heard));

                task.ReportProgress(0.9f, "Registering dataset");
                // Only now that the recordings are read: a failed or stopped
                // Apply keeps the set that was loaded. A table under the same
                // name goes, so IsArrowDataset does not misroute training.
                reg.UnregisterTabularDataset(name);
                reg.RegisterAudioDataset(name, final_entry);
                cyxwiz::BuildSoundIndexInBackground(name, final_entry, false, heard);

                state->success      = true;
                state->backend      = 4;
                state->rows         = static_cast<int64_t>(final_entry.num_samples);
                state->cols         = 1;
                state->bytes        = 0;  // prepared into cache/audio when training starts
                state->num_classes  = final_entry.num_classes;
                state->unlabeled    = final_entry.Unlabeled();
                state->message      = "Loaded " + cyxwiz::PathText((entry.paired ? entry.csv_path : entry.folder_path).filename()) +
                    " (" + LoadedText(final_entry) + ")";
                auto audit = cyxwiz::DatasetAudit::AuditAudio(name, final_entry);
                state->audit_errors = audit.ErrorCount();
                state->audit_warnings = audit.WarningCount();
                state->audit_message = cyxwiz::FormatAuditSummary(audit);
                state->audit_issues = std::move(audit.issues);
            } catch (const std::exception& e) {
                state->success = false;
                state->message = std::string("Error loading audio: ") + e.what();
                spdlog::error("AudioLoader async: {}", state->message);
            }
            // Publish barrier — must be set LAST.
            state->done.store(true);
            // The dialog reads the published state; the task itself must also
            // end Failed (not Completed) so the Tasks panel tells the truth.
            if (!state->success && !task.ShouldStop()) {
                throw std::runtime_error(state->message.empty() ? std::string("Load failed") : state->message);
            }
        });
}

bool AudioLoader::IsRegistered(const std::string& name) const {
    return cyxwiz::DataRegistry::Instance().IsAudioDataset(name);
}

void AudioLoader::Unregister(const std::string& name) {
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset(name);
}

bool AudioLoader::RestoreFromRegistry(const std::string& name,
                                      const gui::MLNode& /*node*/,
                                      RestoreState& out) const {
    const auto entry = cyxwiz::DataRegistry::Instance().CopyAudioDatasetEntry(name);
    if (!entry) return false;

    out.found   = true;
    out.rows    = static_cast<int64_t>(entry->num_samples);
    out.classes = entry->Unlabeled() ? -1 : static_cast<int64_t>(entry->num_classes);
    out.cols    = 1;
    out.bytes   = 0;  // prepared into cache/audio when training starts
    out.backend = 4;
    out.memory_is_estimate = false;
    out.status_message = "Loaded " + name + " (" + LoadedText(*entry) + ")";
    return true;
}

CompletedLoadDescription AudioLoader::DescribeCompletedLoad(
    const AsyncLoadState& state) const {
    CompletedLoadDescription d;
    d.memory_is_estimate = false;
    // No classes: paired speech (recordings with their text).
    d.node_description_suffix =
        cyxwiz::AudioLoadSummary(state.rows, static_cast<int64_t>(state.num_classes), state.unlabeled);

    d.default_status_message = "Loaded audio from " +
        cyxwiz::PathText(cyxwiz::PathFromText(state.source_path).filename());
    return d;
}

cyxwiz::PreprocessingDomain AudioLoader::Domain(
    const std::string& /*file_category*/) const {
    return cyxwiz::PreprocessingDomain::Audio;
}

std::vector<ParamSchema> AudioLoader::NodeParams() const {
    return {
        {"audio_layout",        "0",     "0=ClassSubdirs, 1=FlatWithCSV, 2=NoLabels"},
        {"audio_labels_csv",    "",      "Labels CSV path (FlatWithCSV)"},
        {"audio_filename_col",  "",      "Filename column (auto-detect if empty)"},
        {"audio_label_col",     "",      "Label column (auto-detect if empty)"},
        {"audio_group_col",     "",      "Group column: its rows stay in one part of the split (none if empty)"},
        {"sample_rate",         "16000", "Target sample rate (Hz)"},
        {"max_duration",        "5",     "Length cap (seconds) of Head, Centre and Random"},
        {"audio_clip_mode",     "head",  "head, centre, random or whole"},
        // Paired speech (a table file of recordings with their text).
        {"audio_text_col",      "",      "Paired speech: the text column (found by name if empty)"},
        {"audio_speaker_col",   "",      "Paired speech: the speaker column (found by name if empty)"},
        {"audio_durations",     "align",
         "Paired speech: align (a Monotonic Alignment node finds them while training) or column"},
        {"audio_durations_col", "",      "Paired speech: the durations column (mode column)"},
        {"audio_durations_unit", "mel_frames",
         "Paired speech: what its numbers count: mel_frames, frames, seconds or milliseconds"},
        {"audio_durations_hop", "",      "Paired speech: samples per frame (unit frames)"},
        {"audio_durations_rate", "",     "Paired speech: the frames' sample rate in Hz (unit frames)"},
        {"audio_lowercase",     "true",  "Paired speech: read the texts in lower case"},
    };
}

SyntheticBatch AudioLoader::MakeSynthetic(
    const cyxwiz::TrainingConfiguration& config, uint32_t seed) const {
    return MakeSyntheticForDomain(
        config, cyxwiz::PreprocessingDomain::Audio, seed, "Audio");
}

}  // namespace cyxwiz::loaders
