#pragma once

#include "audio_manifest.h"
#include "audio_clip_policy.h"
#include "prepared_audio_set.h"
#include "path_text.h"
#include "prepared_image_set.h"
#include "replay_digest.h"
#include "training_recipe.h"

namespace cyxwiz::media_replay {

using Images = ImageSetSource;
using Audio = DataRegistry::AudioDatasetEntry;

inline std::string Describe(const Images& entry, ReplayDigest& hash, std::string& folder) {
    folder = ImageSetFingerprint(entry);
    const auto listing = ListImageSet(entry);
    if (listing.files.empty() || listing.files.size() != listing.labels.size())
        return "Image labels or files are unavailable.";
    hash.Add(std::to_string(entry.layout));
    hash.Strings(listing.class_names);
    hash.Array(listing.labels);
    if (!entry.labels_csv.empty()) hash.Add(hash.File(entry.labels_csv));
    for (const auto& path : listing.files) {
        hash.Add(path);
        hash.Add(hash.File(path));
    }
    if (folder != ImageSetFingerprint(entry)) return "Image files changed while checking the folder.";
    return {};
}

inline std::string Describe(const Audio& entry, ReplayDigest& hash, std::string& folder) {
    if (entry.paired || !entry.files.empty() || !entry.manifest || entry.manifest->rows.empty())
        return "Replay requires a loaded clip manifest without paired speech.";
    if (const auto changed = AudioManifestChange(entry); !changed.empty()) return changed;
    const auto& clips = *entry.manifest;
    folder = clips.fingerprint;
    hash.Add(std::to_string(entry.target_sr));
    hash.Add(std::to_string(static_cast<int>(entry.clip_mode)));
    hash.Add({reinterpret_cast<const char*>(&entry.max_duration), sizeof(entry.max_duration)});
    hash.Strings(clips.class_names);
    hash.Add(clips.group_column);
    hash.Strings(clips.group_names);
    if (!entry.csv_path.empty()) hash.Add(hash.File(entry.csv_path));
    for (const auto& row : clips.rows) {
        hash.Add(row.path);
        hash.Add(std::to_string(row.label));
        hash.Add(std::to_string(row.group));
        hash.Add(std::to_string(row.sample_rate));
        hash.Add(std::to_string(row.channels));
        hash.Add(std::to_string(row.frames));
        hash.Add(row.unusable);
        const auto file = entry.folder_path / PathFromText(row.path);
        if (!row.unusable.empty() && !std::filesystem::exists(file)) hash.Add("missing");
        else hash.Add(hash.File(file));
    }
    return AudioManifestChange(entry);
}

// Resolve cache paths only from the current graph and loaded entries. The
// recording task runs after PrepareData. Checking never decodes a missing set.
inline auto PreparedPath(const Images& entry, const TrainingConfiguration& config) {
    const auto spec = PreparedImageSpecFrom(config.image_preprocessing);
    const auto fixed = SplitFixedImageTransforms(config.image_augmentation, config.image_cv_steps).fixed;
    return [entry, spec, fixed] { return PreparedImageSetPath(PreparedImageSetKeyFor(entry, spec, fixed)); };
}

inline auto PreparedPath(const Audio& entry, const TrainingConfiguration& config) {
    auto features = config.audio_preprocessing;
    features.clip_mode = entry.clip_mode;
    return [entry, features] {
        PreparedAudioSpec spec;
        spec.features = features;
        spec.kind = PreparedAudioKindFor(entry.clip_mode, features);
        spec.sample_rate = entry.target_sr;
        spec.clip_mode = entry.clip_mode;
        spec.clip_samples = AudioSetClipSamples(entry);
        return PreparedAudioSetPath(PreparedAudioSetKey(entry, spec, PreparedAudioDeviceId()));
    };
}

// Freeze supplied sets only for a bound run. An ordinary search still
// resolves its roles at the beginning of each trial.
template<class Entry>
struct Roles {
    using Lookup = std::function<std::optional<Entry>(const DataRegistry&, const std::string&)>;
    Lookup lookup;
    bool bound;
    std::map<std::string, std::optional<Entry>> entries;
    std::vector<TrainingRecipe::ReplayInput> inputs;

    Roles(const TrainingConfiguration* run, const Entry& train, const char* kind, Lookup read)
        : lookup(read), bound(run != nullptr) {
        if (!run) return;
        const auto& roles = run->dataset_roles;
        const auto add = [&](const std::string& name, const char* role, const Entry& entry) {
            TrainingRecipe::ReplayInput input{name, role, {}, {}, {}};
            input.kind = kind;
            input.media = [entry, prepared = PreparedPath(entry, *run)](const std::filesystem::path& path, const std::function<bool()>& cancelled,
                                  std::string& content, std::string& folder) -> std::string {
                if (!std::filesystem::is_directory(path) || !std::filesystem::equivalent(path, entry.folder_path))
                    return "The loaded media folder does not match Data Input.";
                ReplayDigest hash(cancelled);
                if (auto error = Describe(entry, hash, folder); !error.empty()) return error;
                const auto cache = prepared();
                if (!std::filesystem::is_regular_file(cache))
                    return "The matching prepared media set is unavailable. Restore it before verifying.";
                hash.Add(hash.File(cache));
                content = hash.Finish();
                return {};
            };
            inputs.push_back(std::move(input));
        };
        add(run->dataset_name, "train", train);
        bool valid = !run->HasFields();
        for (const auto* role : {&roles.dev, &roles.test}) {
            if (!role->IsSupplied()) continue;
            if (role->joined_to_training) { valid = false; continue; }
            auto& entry = entries[role->dataset_name];
            entry = lookup(DataRegistry::Instance(), role->dataset_name);
            if (entry) add(role->dataset_name, role == &roles.dev ? "validation" : "test", *entry);
            else valid = false;
        }
        if (!valid) inputs.clear();
        lookup = {};  // the bound recipe keeps only the resolved sources
    }

    std::optional<Entry> Get(const std::string& name) const {
        if (!bound) return lookup(DataRegistry::Instance(), name);
        const auto it = entries.find(name);
        return it == entries.end() ? std::optional<Entry>{} : it->second;
    }
};

}  // namespace cyxwiz::media_replay
