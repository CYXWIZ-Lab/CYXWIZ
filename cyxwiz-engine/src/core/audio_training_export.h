#pragma once

#include "audio_features.h"
#include "loader_settings_export.h"
#include "speaker_layers.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace cyxwiz::sequence_export {

// The exporter filters non-model sources out of the linear chain. Keep
// their roles separately so graph pin identity survives that filtering.
struct AudioSources {
    int augmentation = -1;
    bool noise = false;
    bool rooms = false;
};

struct AudioPipeline {
    const gui::MLNode* split = nullptr;
    const gui::MLNode* loader = nullptr;
    const gui::MLNode* augment = nullptr;
    const gui::MLNode* feature = nullptr;
    const gui::MLNode* normalize = nullptr;

    // Dataset steps and waveform steps can both precede the encoder. Keep
    // the compiler's ordering constraints and refuse duplicate operations.
    bool Take(const gui::MLNode& node) {
        using T = gui::NodeType;
        const gui::MLNode** slot = nullptr;
        if (node.type == T::DataSplit) {
            if (loader) throw std::invalid_argument("Data Split must precede Data Loader");
            slot = &split;
        } else if (node.type == T::DataLoader) {
            slot = &loader;
        } else if (node.type == T::AudioAugmentation) {
            if (feature || normalize) throw std::invalid_argument("Place Audio Augmentation before features and Normalize");
            slot = &augment;
        } else if (IsAudioFeatureNode(node.type)) {
            if (normalize) throw std::invalid_argument("Place Normalize after audio features");
            slot = &feature;
        } else if (node.type == T::Normalize) {
            slot = &normalize;
        } else {
            return false;
        }
        if (*slot) throw std::invalid_argument("Duplicate audio preprocessing or data step: " + node.name);
        *slot = &node;
        return true;
    }

    void Write(const gui::MLNode& input, nlohmann::json& config, AudioSources sources) const {
        using namespace speaker_layer_detail;
        const SpeakerLayerParams empty;
        const auto& s = split ? split->parameters : empty;
        const auto& l = loader ? loader->parameters : empty;
        const auto flag = [](const SpeakerLayerParams& p, const char* key, const char* fallback) {
            const auto v = Text(p, key, fallback);
            if (v == "true" || v == "1") return "true";
            if (v == "false" || v == "0") return "false";
            throw std::invalid_argument(std::string(key) + " must be true or false");
        };
        const auto ratio = [&](const char* name, const char* fallback) {
            const auto value = Number(s, name, fallback, name);
            if (value < 0 || value > 1) throw std::invalid_argument("Audio split ratios must be in [0, 1]");
            return value;
        };
        const float train = ratio("train_ratio", "0.8");
        if (train <= 0) throw std::invalid_argument("Audio training needs a positive train ratio");
        config["ratios"] = {train, ratio("val_ratio", "0.1"), ratio("test_ratio", "0.1")};
        config["split"] = int(split != nullptr);
        config["grouped"] = int(!Text(input.parameters, "audio_group_col", "").empty());
        config["stratified"] = flag(s, "stratified", "false");
        config["split_shuffle"] = flag(s, "shuffle", "true");
        config["split_seed"] = Whole(s, "seed", "42", 0, "Split seed");
        if (Text(s, kSplitPartsOfParameter, kSplitPartsOfRows) != kSplitPartsOfRows)
            throw std::invalid_argument("Whole classes require a separate evaluation class map. Use Studio for this split");
        config["seed"] = Whole(l, "seed", "42", 0, "Loader seed");
        config["epochs"] = Whole(l, "epochs", "10", 1, "Epochs");
        config["batch_size"] = Whole(l, "batch_size", "32", 1, "Batch size");
        config["validation_freq"] = Whole(l, "validation_freq", "1", 1, "Validation frequency");
        config["shuffle"] = flag(l, "shuffle", "true");
        config["drop_last"] = flag(l, "drop_last", "false");
        const auto enabled = [&](const char* key) { return std::string(flag(l, key, "false")) == "true"; };
        if (Whole(l, "grad_accum_steps", "1", 1, "Gradient accumulation") != 1 ||
            enabled("balance_classes") || enabled("weighted_sampler") || enabled("oversample") || enabled("undersample"))
            throw std::invalid_argument("Audio export requires ordinary batches and one optimizer update per batch");
        if (const std::string refusal = ExportedBatchesRefusal(l); !refusal.empty()) throw std::invalid_argument(refusal);

        config["normalization"] = nlohmann::json::object();
        if (normalize) {
            const auto& p = normalize->parameters;
            const auto mode = Text(p, "statistics", "same");
            auto& norm = config["normalization"];
            norm["statistics"] = mode;
            if (mode == "same") {
                const float deviation = Number(p, "std", "1", "Normalize std");
                if (deviation <= 0) throw std::invalid_argument("Normalize std must be positive");
                norm["means"] = {Number(p, "mean", "0", "Normalize mean")};
                norm["deviations"] = {deviation};
            } else if (mode == "per_bin" && !feature) {
                throw std::invalid_argument("Per bin requires audio features. Use Per clip on waveforms");
            } else if (mode != "per_bin" && mode != "per_clip") {
                throw std::invalid_argument("Audio Normalize requires same, per_clip or per_bin");
            }
        }
        config["augmentation"] = nlohmann::json::object();
        config["augment_all"] = 0;
        if (sources.augmentation >= 0 && (!augment || augment->id != sources.augmentation))
            throw std::invalid_argument("Connect the recording sources to the active Audio Augmentation");
        if (augment) {
            AudioPreprocessingConfig read;
            if (auto error = ReadAudioAugmentationNode(*augment, read); !error.empty())
                throw std::invalid_argument(error);
            const auto& a = read.augmentation;
            const bool made = a.rooms == AudioRooms::Made;
            if (auto reason = MadeRoomsRefusal(a, config.at("audio").at("sample_rate").get<int>()); !reason.empty())
                throw std::invalid_argument(reason);
            if (a.OnFeatures() && !feature) throw std::invalid_argument("Audio masks require a feature node");
            config["augment_all"] = int(a.applies_to == AudioAppliesTo::AllParts);
            config["augmentation"] = {
                {"gain_probability", a.gain_probability}, {"gain_min_db", a.gain_min_db}, {"gain_max_db", a.gain_max_db},
                {"noise_probability", a.noise_probability}, {"snr_min_db", a.snr_min_db}, {"snr_max_db", a.snr_max_db},
                {"recorded_noise_probability", sources.noise ? a.recorded_noise_probability : 0.0f},
                {"recorded_snr_min_db", a.recorded_snr_min_db}, {"recorded_snr_max_db", a.recorded_snr_max_db},
                {"rooms", made ? "made" : "recorded"},
                {"room_probability", (made || sources.rooms) ? a.room_probability : 0.0f},
                {"echo_min_s", a.echo_min_s}, {"echo_max_s", a.echo_max_s},
                {"direct_min_db", a.direct_min_db}, {"direct_max_db", a.direct_max_db},
                {"freq_mask_probability", a.freq_mask_probability}, {"freq_masks", a.freq_masks},
                {"freq_mask_bins", a.freq_mask_bins}, {"time_mask_probability", a.time_mask_probability},
                {"time_masks", a.time_masks}, {"time_mask_frames", a.time_mask_frames}};
        }
    }
};

inline constexpr char kAudioPartitions[] = R"PY(

def _audio_parts(labels, groups):
    if groups is None:
        if CONFIG["grouped"]:
            raise ValueError("Provide group IDs in manifest order for this audio split")
        return partitions(labels)
    # AssignGroupParts keeps recordings of one group together. Negative
    # manifest IDs are singletons. Tie order is by group ID when shuffled.
    groups = np.asarray(groups)
    if groups.shape != labels.shape or groups.dtype.kind not in "iu":
        raise ValueError("Expected an integer group ID for each recording")
    by_group = {}
    for i, g in enumerate(groups):
        key = (0, int(g)) if g >= 0 else (1, i)
        by_group.setdefault(key, []).append(i)
    order = list(by_group)
    asked = [p for p, ratio in enumerate(CONFIG["ratios"]) if ratio > 0]
    if len(order) < len(asked):
        raise ValueError("Too few recording groups for the requested split")
    if CONFIG["split_shuffle"] == "true":
        order.sort()
        words = _split_words(CONFIG["split_seed"])
        for n in range(len(order), 1, -1):
            limit = _MASK - _MASK % n
            word = next(words)
            while word >= limit:
                word = next(words)
            j = word % n
            order[n-1], order[j] = order[j], order[n-1]
    target = _split_counts(np.array([len(labels)]), CONFIG["split_seed"])[0]
    assigned = [[], [], []]
    for k, key in enumerate(order):
        p = max(asked, key=lambda i: target[i])
        assigned[p].append(k)
        target[p] -= len(by_group[key])
    for p in asked:
        if not assigned[p]:
            donor = max(asked, key=lambda i: len(assigned[i]))
            k = min(assigned[donor], key=lambda j: (len(by_group[order[j]]), -j))
            assigned[donor].remove(k)
            assigned[p].append(k)
    result = np.empty(len(labels), dtype=np.int8)
    for p in asked:
        for k in assigned[p]:
            result[by_group[order[k]]] = p
    return result


def _audio_round(seed, epoch):
    z = _mix(seed + _GOLDEN * (epoch + 1))
    return ((seed ^ 0x9E3779B9) << 32) | ((z ^ (z >> 32)) & 0xFFFFFFFF)
)PY";

inline constexpr char kAudio[] = R"PY(
    def set_recordings(self, *, noise_paths=None, room_paths=None, storage="device"):
        """Keep recordings on device or use storage="stream" for on-demand reads in manifest order."""
        import os
        a = CONFIG["augmentation"]
        rate = CONFIG["audio"]["sample_rate"]
        banks, names = {}, set()
        # Do not keep an old source active if replacement fails.
        self._recordings = {}
        self._recording_paths = set()
        for name, paths, required in (
                ("noise", noise_paths, a.get("recorded_noise_probability", 0) > 0),
                ("room", room_paths, a.get("room_probability", 0) > 0 and a.get("rooms") == "recorded")):
            if required != (paths is not None):
                raise ValueError(f"Check {name}_paths against the active Audio Augmentation pins")
            if required:
                paths = list(paths)
                banks[name + "_bank"] = cx.AudioRecordings(paths, rate, rooms=name == "room", storage=storage)
                names.update(os.path.normcase(os.path.realpath(p)) for p in paths)
        self._recordings, self._recording_paths = banks, names

    def _check_recordings(self, paths):
        import os
        a = CONFIG["augmentation"]
        if (a.get("recorded_noise_probability", 0) > 0 and "noise_bank" not in self._recordings or
                a.get("room_probability", 0) > 0 and a.get("rooms") == "recorded" and "room_bank" not in self._recordings):
            raise ValueError("Call set_recordings with the Noise and/or Rooms recordings before training")
        if self._recording_paths and any(os.path.normcase(os.path.realpath(p)) in self._recording_paths for p in paths):
            raise ValueError("Keep the dataset, including held-out clips, separate from augmentation recordings")

    def load_audio(self, paths, *, row_ids=None, phase="predict", epoch=1, seed=None, clip_cache=None):
        """Read one batch. Use original row IDs for replay across shuffles."""
        if phase not in ("predict", "train", "validation", "test"):
            raise ValueError("Unknown audio phase")
        options = dict(CONFIG["audio"])
        if CONFIG["normalization"].get("statistics") == "per_bin":
            if self.audio_statistics is None:
                raise ValueError("Fit per-bin statistics on training clips or load a trained audio model")
            options.update(self.audio_statistics)
        else:
            options.update(CONFIG["normalization"])
        if phase == "train" or (phase in ("validation", "test") and CONFIG["augment_all"]):
            if row_ids is None:
                raise ValueError("Supply original row_ids for training or held-out augmentation")
            seed = CONFIG["seed"] if seed is None else seed
            if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (seed, epoch)):
                raise ValueError("Seed and epoch must be integers")
            seed, epoch = int(seed), int(epoch)
            if not 0 <= seed <= 0xFFFFFFFF or epoch < 1:
                raise ValueError("Use a 32-bit seed and one-based epoch")
            options.update(CONFIG["augmentation"])
            options.update(self._recordings)
            training = phase == "train"
            options.update(training=training, row_ids=list(row_ids),
                           draw_round=_audio_round(seed, epoch) if training else _MASK)
        return cx.AudioProcessing.load_batch(paths, clip_cache=clip_cache, **options)

    def predict_audio(self, paths, *, clip_cache=None):
        x, lengths = self.load_audio(paths, clip_cache=clip_cache)
        return self.predict(x, lengths)

    def _fit_audio(self, paths, rows, batch_size, clip_cache=None):
        # Clean, centre-cropped training recordings only. Merge real-frame
        # moments rather than giving short and long clips the same weight.
        self.audio_statistics = None
        if CONFIG["normalization"].get("statistics") != "per_bin":
            return
        count = 0
        mean = np.zeros(CONFIG["input_size"], dtype=np.float64)
        m2 = np.zeros_like(mean)
        for start in range(0, len(rows), batch_size):
            chunk = [paths[i] for i in rows[start:start + batch_size]]
            x, lengths = cx.AudioProcessing.load_batch(chunk, clip_cache=clip_cache, **CONFIG["audio"])
            avg, squares = cx.AudioProcessing.batch_moments(x, lengths).to_numpy()
            n = sum(lengths)
            delta = avg - mean
            mean += delta * (n / (count + n))
            m2 += squares + delta * delta * count * n / (count + n)
            count += n
        std = np.sqrt(m2 / count)
        if not np.isfinite(std).all() or not np.isfinite(mean).all():
            raise ValueError("Nonfinite training statistics")
        self.audio_statistics = dict(statistics="per_bin", means=mean.tolist(),
                                     deviations=np.where(std > 1e-12, std, 1.0).tolist())

    def save_audio(self, path):
        """Keep the fitted preprocessing with the model weights in a JSON sidecar."""
        import json
        if CONFIG["normalization"].get("statistics") == "per_bin" and self.audio_statistics is None:
            raise ValueError("No fitted training statistics")
        if not self.network.save(str(path)):
            raise OSError("Could not save audio model")
        with open(str(path) + ".audio.json", "w", encoding="utf-8") as f:
            json.dump(dict(config=CONFIG, statistics=self.audio_statistics), f, allow_nan=False)

    def load_trained_audio(self, path):
        import json
        with open(str(path) + ".audio.json", encoding="utf-8") as f:
            state = json.load(f)
        if state["config"] != CONFIG:
            raise ValueError("Saved audio model settings do not match this graph")
        stats = state["statistics"]
        if CONFIG["normalization"].get("statistics") == "per_bin":
            if not isinstance(stats, dict) or stats.get("statistics") != "per_bin":
                raise ValueError("Missing per-bin statistics")
            for key in ("means", "deviations"):
                v = np.asarray(stats.get(key), dtype=np.float32)
                if v.shape != (CONFIG["input_size"],) or not np.isfinite(v).all() or (key == "deviations" and min(v) <= 0):
                    raise ValueError("Invalid saved audio " + key)
            stats = {k: stats[k] for k in ("statistics", "means", "deviations")}
        if not self.network.load(str(path)):
            raise OSError("Could not load audio model")
        self.audio_statistics = stats

    def train_audio(self, paths, labels, *, groups=None, row_ids=None, pre_split=False, batch_size=None,
                    epochs=None, shuffle=None, seed=None, clip_cache=None):
        """Use manifest order. Return 0/1/2 for train/validation/test.

        Without a split node the engine defaults to shuffled 80/10/10.
        For a previously separated training set pass pre_split=True.
        If unusable rows were skipped, supply their surviving manifest row IDs.
        """
        paths = list(paths)
        labels = np.asarray(labels)
        if not paths or labels.shape != (len(paths),) or labels.dtype.kind not in "iu":
            raise ValueError("Supply one integer class ID per recording")
        if labels.min() < 0 or labels.max() >= CONFIG["units"]:
            raise ValueError("Class ID outside the output range")
        if row_ids is not None:
            row_ids = np.asarray(row_ids)
            if (row_ids.shape != labels.shape or row_ids.dtype.kind not in "iu" or row_ids.min() < 0
                    or int(row_ids.max()) > 2**63-1 or np.any(row_ids[1:] <= row_ids[:-1])):
                raise ValueError("Provide increasing nonnegative manifest row IDs in signed 64-bit range")

        def original(rows):
            return rows if row_ids is None else row_ids[rows]

        cfg = CONFIG.copy()
        for name, value in (("batch_size", batch_size), ("epochs", epochs), ("seed", seed)):
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                    raise ValueError(name + " must be an integer")
                cfg[name] = int(value)
        if shuffle is not None:
            if not isinstance(shuffle, bool):
                raise ValueError("shuffle must be a boolean")
            cfg["shuffle"] = "true" if shuffle else "false"
        size, epochs = cfg["batch_size"], cfg["epochs"]
        if size < 1 or epochs < 1 or not 0 <= cfg["seed"] <= 0xFFFFFFFF:
            raise ValueError("Use positive batch size and epochs and a 32-bit seed")
        if not isinstance(pre_split, bool) or (pre_split and (CONFIG["split"] or groups is not None)):
            raise ValueError("Use pre_split=True only with training rows and no split node or groups")
        parts = np.zeros(len(labels), dtype=np.int8) if pre_split else _audio_parts(labels, groups)
        train, val, test = (np.flatnonzero(parts == p) for p in range(3))
        if not len(train) or (cfg["drop_last"] == "true" and len(train) < size):
            raise ValueError("No training batches. Check drop_last and the split")
        self._check_recordings(paths)
        self.audio_metrics = []
        self._fit_audio(paths, train, size, clip_cache=clip_cache)

        def evaluate(rows, phase, epoch):
            if not len(rows):
                return
            correct = 0
            for start in range(0, len(rows), size):
                ids = rows[start:start + size]
                x, lengths = self.load_audio([paths[i] for i in ids], row_ids=original(ids), phase=phase,
                                             clip_cache=clip_cache)
                scores = self.predict(x, lengths).to_numpy()
                correct += int(np.sum(scores.argmax(axis=1) == labels[ids]))
            self.audio_metrics.append(dict(phase=phase, epoch=epoch, count=len(rows), accuracy=correct / len(rows)))

        for epoch in range(1, epochs + 1):
            for rows in train_batches(parts, epoch, cfg):
                x, lengths = self.load_audio([paths[i] for i in rows], row_ids=original(rows), phase="train",
                                             epoch=epoch, seed=cfg["seed"], clip_cache=clip_cache)
                targets = cx.Tensor.from_numpy(labels[rows].astype(np.int32, copy=False))
                self.train_batch(x, targets, lengths, epoch=epoch)
            if epoch % cfg["validation_freq"] == 0 or epoch == epochs:
                evaluate(val, "validation", epoch)
        evaluate(test, "test", epochs)
        return parts
)PY";

}  // namespace cyxwiz::sequence_export
