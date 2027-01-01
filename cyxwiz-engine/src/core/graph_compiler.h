#pragma once

#include "audio_augmentation.h"
#include "audio_clip_mode.h"
#include "bert_encoder_contract.h"
#include "class_part_counts.h"
#include "compiled_graph_plan.h"
#include "data_parts.h"
#include "dataset_partitions.h"
#include "fitted_step.h"
#include "metric_learning_graph_contract.h"
#include "metric_learning_batch.h"
#include "training_parameter_contract.h"
#include "learning_rate_range_test.h"
#include "loader_settings.h"
#include "loss_node_types.h"
#include "model_decision.h"
#include "training_scheduler_controller.h"
#include "training_generation_preview_settings.h"
#include <core/regression_target_transform.h>
#include "graph_model.h"
#include "image_cv_steps.h"
#include "image_split_counts.h"
#include "sample_split.h"
#include "token_lengths.h"
#include "../preprocessing/preprocessing_config.h"
#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/image_augmentation.h>
#include <cyxwiz/tensor.h>
#include <cyxwiz/layer.h>
#include <cyxwiz/optimizer.h>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>
#include <map>
#include <unordered_map>
#include <cstdio>
#include <string>
#include <string_view>
#include <optional>

namespace cyxwiz {

/**
 * Represents a compiled layer ready for execution
 */
struct RLTrainingConfiguration;  // rl_graph_compile.h

struct CompiledLayer {
    gui::NodeType type = gui::NodeType::Dense;
    int node_id = -1;
    std::string name;
    std::map<std::string, std::string> parameters;

    // For Dense layer
    int units = 0;              // Dense layer units

    // For Conv2D layer
    int filters = 0;            // Conv2D filters
    int kernel_size = 3;        // Conv2D kernel size
    int stride = 1;             // Conv2D/Pool stride
    int padding = 0;            // Conv2D padding

    // For Pooling layers
    int pool_size = 2;          // Pool window size

    // For BatchNorm
    float eps = 1e-5f;          // BatchNorm epsilon
    float momentum = 0.1f;      // BatchNorm momentum

    // For Dropout
    float dropout_rate = 0.0f;  // Dropout rate

    // For Activations
    float negative_slope = 0.01f; // LeakyReLU slope
    float alpha = 1.0f;         // ELU alpha

    // For ConvTranspose2D / Upsampling
    int in_channels = 0;        // ConvTranspose2D input channels
    int output_padding = 0;     // ConvTranspose2D output padding
    int scale_factor = 2;       // Upsample/PixelShuffle scale factor
    int upsample_mode = 0;      // 0=Nearest, 1=Bilinear

    // Computed shapes (after compilation)
    std::vector<size_t> input_shape;
    std::vector<size_t> output_shape;

    // For shape ops that need normalized dimension order at runtime.
    std::vector<int> dims;

    // Extension nodes (NodeType::PluginCustom, TOFIX125): the module comes
    // from the factory registered for this type id.
    std::string extension_type_id;
    std::string extension_version;

    // A Length Regulator (TOFIX251 251.16): the padded part whose frames its
    // output matches (the losses after it read it as their targets); its
    // lengths give the frame count. A Monotonic Alignment: the sound its Frames
    // come from. Empty for every other layer.
    std::string frames_part;
    // A Length Regulator that only trains a Monotonic Alignment (251.16a, the
    // aligner's prior): it repeats the Means the aligner reads, and another
    // regulator has the Predicted durations. It is never spoken.
    bool aligner_prior = false;
};

/**
 * Preprocessing domain — which kind of data the preprocessing graph is
 * operating on. Determined by the DataInput node's file_category parameter
 * and used to dispatch domain-specific preprocessing extractors.
 */
enum class PreprocessingDomain {
    Tabular,     // CSV / Arrow / Parquet numeric data
    Image,       // Image folders, CSV+images
    Audio,       // Audio files with feature extraction
    Text,        // Text corpora with tokenization
    TimeSeries,  // Windowed time-series from CSV
    General      // Domain-agnostic nodes (DataSplit, DataLoader)
};

/**
 * Tabular preprocessing configuration (the original v0.1 struct, kept for
 * backward compatibility). Extracted from Normalize /
 * OneHotEncode nodes.
 */
struct GraphPreprocessingConfig {
    bool has_normalization = false;
    float norm_mean = 0.0f;
    float norm_std = 1.0f;
    // Normalize's statistics (TOFIX178 1.4): "same" uses norm_mean / norm_std;
    // "per_channel" and "imagenet" one value per image channel (norm_channels).
    // Audio features (TOFIX251 251.7): "per_bin" one mean and std per feature
    // bin, fitted on the Train clips' real frames (a FittedStep); "per_clip"
    // each clip by the mean and std of its own real frames.
    std::string norm_statistics = "same";
    std::string norm_node_name;
    std::vector<float> norm_channel_mean, norm_channel_std;
    size_t norm_channels = 0;  // the images' channels where Normalize sits (image graphs)
    std::vector<std::string> norm_channel_names;  // what they are: R, G, B, edges, ...
    int norm_node_id = -1;
    // The named part of the batch it scales (TrainingConfiguration::fields);
    // empty: the batch's one input.
    std::string norm_part;
    // "training" (TOFIX253 Part B): measured at the start of each run on the
    // Train part (normalize_from_training.h) into norm_mean / norm_std, or per
    // channel (norm_per_channel) into norm_channel_mean / norm_channel_std,
    // and kept with the trained model. Until measured: 0 / 1.
    // Per column (norm_per_column, tables): one pair per feature column, in
    // the batches' column order, in norm_channel_mean / norm_channel_std
    // (norm_channel_names their columns); a constant column keeps std 1.
    bool norm_per_channel = false;
    bool norm_per_column = false;
    bool norm_measured = false;
    size_t norm_measured_samples = 0;  // the Train items measured
    size_t norm_measured_total = 0;    // of the items of every part
    std::string norm_measured_unit;    // images, rows, clips
    std::string norm_measured_at;      // "2026-12-10 14:02"
    // One value measured on a table whose columns' spreads differ by more
    // than kNormalizeColumnSpreadRatio (normalize_from_training.h): the note
    // that says so and points to Each column; empty otherwise. Said when the
    // run measures; not kept with the model.
    std::string norm_scale_note;
    // The values are not known yet: they are measured when a run starts.
    bool NormalizeMeasuresAtRunStart() const {
        return has_normalization && norm_statistics == "training" && !norm_measured;
    }

    bool has_onehot = false;
    size_t num_classes = 0;
};

// ImagePreprocessingConfig lives in preprocessing/preprocessing_config.h
// (already includes resize, CLAHE, denoising, sharpening, edge detection,
// morphology, blur, perspective, and pyramid). We reuse it directly rather
// than defining a second struct with the same name. The graph compiler's
// domain-specific extractors populate fields on it.

/**
 * Audio feature-extraction type. Driven by whichever preprocessing node
 * the user dropped on the canvas (Spectrogram / MelSpectrogram / MFCC /
 * KaldiFilterbank / Chroma).
 * None means no feature node was found; the compiler and the audio batcher
 * refuse that (CW-C-0205).
 */
enum class AudioFeatureType {
    None = 0,
    Spectrogram = 1,
    MelSpectrogram = 2,
    MFCC = 3,
    Pitch = 4,  // one value in Hz a frame of another feature, 0 where unvoiced (PitchFeatureOf)
    KaldiFilterbank = 5,
    Chroma = 6,
};

/**
 * What a graph asks of its recordings' pitch: how it is measured, on the
 * feature node's frames, and what its mean and std are taken over.
 */
struct AudioPitchConfig {
    audio::PitchSpec spec;
    bool per_speaker = true;  // each speaker by their own; false: one pair for the whole set
};

/**
 * The feature node's deltas (TOFIX251 251.10c): torchaudio's compute_deltas
 * along each clip's own frames, appended after the feature's values; with
 * DeltaDelta also the deltas of the deltas. A saved node without the setting
 * has None.
 */
enum class AudioDeltas {
    None = 0,
    Delta = 1,
    DeltaDelta = 2,
};

/**
 * Values a Spectrogram, Mel Spectrogram or MFCC node adds to every frame
 * after its own (TOFIX251 251.21c), one each, in this order. All off: none.
 */
struct AudioFrameValues {
    bool rms = false;
    bool zero_crossings = false;
    bool centroid = false;
    bool bandwidth = false;
    bool rolloff = false;
    float rolloff_share = 0.85f;  // read with rolloff only

    int Count() const { return int{rms} + int{zero_crossings} + int{centroid} + int{bandwidth} + int{rolloff}; }
    bool Spectral() const { return centroid || bandwidth || rolloff; }  // in Hz, from the frame's spectrum
};

/**
 * What one Row Filter over a set of recordings or pictures did
 * (media_row_filter.h), in the order the rows pass them.
 */
struct MediaRowFilterResult {
    int node_id = -1;
    std::string node;
    size_t read = 0;      // the rows the filters before it kept
    size_t left_out = 0;  // of these
};

/**
 * The Even Out the Level node's settings: the preparation brings each
 * recording, whole, to one level before a clip is cut from it.
 */
struct AudioLevel {
    audio::LevelSpec spec;
    // The node comes after a Voice Activity: the level is the sound's that is
    // left, not that of the recording with its silence.
    bool after_voice_activity = false;
};

/**
 * The Voice Activity node's settings (TOFIX251 251.21b): the preparation takes
 * the silence out of each recording, whole, before a clip is cut from it.
 */
struct AudioVoiceActivity {
    audio::VoiceActivitySpec spec;
    audio::SilenceTrim trim = audio::SilenceTrim::Ends;
};

/**
 * What a feature node computes beside its spec (TOFIX251 251.21c). As made:
 * nothing of it, so a graph saved before these settings reads as it did.
 */
struct AudioFeatureOptions {
    // Of the whole clip, before its frames (audio::Preemphasis); 0: none.
    float preemphasis = 0.0f;
    // Set: the node's Scale is PCEN, and the spec's scale is Linear.
    std::optional<audio::PcenSpec> pcen;
    AudioFrameValues frame_values;
    // KaldiFilterbank's: it reads nothing of the spec but the sample rate.
    audio::KaldiFbankSpec kaldi;
    bool kaldi_sixteen_bit = false;  // the samples times 32768, as Kaldi's own models read them
    // Chroma's: its frames are the spec's.
    int chroma_classes = 12;
    float chroma_tuning = 0.0f;
};

/**
 * Audio preprocessing configuration (Phase 2.1).
 *
 * Populated by audio-domain extractors in the graph compiler when a
 * feature node (AudioFeatureType) or an AudioAugmentation node is
 * present in the graph. Audio training needs a feature node; the
 * AudioDatasetEntry carries only the loading settings.
 *
 * audio_features.h reads the node's parameters into it, and gives the
 * features' shape and the computation.
 */
struct AudioPreprocessingConfig {
    // True iff a feature node was found (IsAudioFeatureNode, audio_features.h).
    bool has_feature_node = false;
    AudioFeatureType feature_type = AudioFeatureType::None;
    int feature_node_id = -1;

    // The node's parameters, as the DSP core computes them (TOFIX251 251.6).
    // Its sample rate and the clips' length are the Data Input's: they are
    // known once its recordings are loaded (clip_samples 0 until then). In
    // Whole clip mode clip_samples is the set's longest recording, and each
    // batch is as long as its own longest clip (audio_clip_policy.h).
    audio::AudioFeatureSpec spec;
    AudioDeltas deltas = AudioDeltas::None;
    int delta_win_length = 5;  // frames: odd, kMinDeltaWindow .. kMaxDeltaWindow (audio_features.h)
    AudioFeatureOptions options;
    // The Voice Activity node's (TOFIX251 251.21b); unset without one.
    std::optional<AudioVoiceActivity> voice_activity;
    // The Even Out the Level node's; unset without one.
    std::optional<AudioLevel> level;
    int64_t clip_samples = 0;
    AudioClipMode clip_mode = AudioClipMode::Head;

    // The Audio Augmentation node's (TOFIX251 251.9): its steps on the
    // clips' waveforms, masks on their features (audio_augmentation.h).
    bool has_augmentation = false;
    AudioAugmentationSpec augmentation;
    // The graph reads the sound itself beside its features (the parts of a
    // noise removal graph, noise_removal.h): the prepared set keeps waveforms.
    bool reads_waves = false;

    // Whether Validation and Test clips are changed too.
    bool AugmentsHeldOut() const { return has_augmentation && augmentation.applies_to == AudioAppliesTo::AllParts; }

    // Unset: the graph asks for no pitch, and none is measured.
    std::optional<AudioPitchConfig> pitch;
};

/**
 * Text shape contract the compiler reads from the graph: the reachable Text
 * Tokenizer's max_length or a vectorizer's max_features. Tokenizing itself
 * runs in the pipeline run before training.
 */
struct TextPreprocessingConfig {
    int max_length = 512;
};

// Sequence tagging / NER batch contract. Compile identifies the intended
// named payloads. Runtime training must enter through SequenceTrainingRecipe
// with a prebuilt sequence batcher; generic tabular dispatch still fails closed.
struct SequenceBatchConfig {
    // Runtime-only identity captured when preparing the active model.
    std::vector<std::string> expected_token_vocabulary;
    std::string tokenizer_config_json;
    std::string tokenizer_vocabulary_artifact;
    bool enabled = false;
    std::string token_column;
    std::string pos_column;
    std::string tag_column;
    std::string target_column;
    std::string sentence_id_column;
    bool batch_first = true;
    bool create_causal_lm_targets = false;
    int max_sequence_length = 0;
    int64_t word_pad_id = 0;
    int64_t pos_pad_id = 0;
    int ignore_index = -100;
    int target_ignore_index = -100;
};

inline std::string SequenceBatchRuntimeUnsupportedMessage() {
    return "Sequence/NER graph training requires a prebuilt sequence batcher. "
           "Use the Studio graph-training launcher or SequenceTrainingRecipe; "
           "generic tabular TrainingExecutor dispatch cannot consume named "
           "sequence payloads.";
}

/**
 * A single graph validation finding. Populated by GraphCompiler::Compile
 * during a Compile pass and surfaced to the user via the Compile popup.
 *
 * Tiered so the user can see at a glance which issues will block Train
 * and which are just hints. node_id is -1 for graph-level findings (e.g.
 * "no DataInput node"), otherwise it points at the offending node so the
 * UI can highlight it.
 */
enum class IssueLevel {
    Error,    // blocks Train; the graph cannot run as-is
    Warning,  // allowed to Train but the user should be aware
    Info      // pure FYI
};

struct ValidationIssue {
    IssueLevel level = IssueLevel::Error;
    int node_id = -1;                  // -1 == graph-level
    std::string node_name;             // empty for graph-level
    std::string message;
    std::string error_code;            // optional stable CW-* code
};

/**
 * Where the training objective obtains its target signal.
 *
 * A target is not necessarily a label column on the raw Data Input. Forecast
 * windows and self-supervised operators can generate targets inside the graph,
 * media loaders can derive them from dataset structure, and reinforcement
 * learning obtains them from environment transitions.
 */
enum class TargetOrigin {
    Unresolved,
    DatasetColumn,
    DatasetStructure,
    GraphGenerated,
    Environment,
    // Every loss compares the model with the rows it was given (TOFIX222,
    // input_as_answer.h): the batch has no label.
    Input
};

enum class TargetValueKind {
    Unspecified,
    Continuous,
    Categorical,
    TokenIds,
    EnvironmentSignal,
    // A time and an event column (TOFIX269 269.1): the label is the time, the
    // event column says whether the event happened (1) or the row is censored
    // (0). Read as Float [B, 2]; a time-to-event loss (Cox) decides it.
    TimeToEvent,
    // The clean clips of a noise removal run (TOFIX251 251.21d): the batch's
    // "clean" part, each clip over its own samples, whatever loss reads it.
    // Judged by the SI-SDR gain, never by an accuracy or an MAE.
    Sound,
    // Which rows of the batch are the same thing (TOFIX222): a named part whose
    // rows a Matching Pairs Loss compares with each other. No class and no
    // value of it is learned.
    Pairs
};

struct TargetContract {
    // False for target-free estimators/objectives. Current tensor loss nodes
    // require targets; future estimator and RL compilers can express their
    // different contracts without reintroducing a blanket label requirement.
    bool required_by_objective = false;
    TargetOrigin origin = TargetOrigin::Unresolved;
    TargetValueKind value_kind = TargetValueKind::Unspecified;
    int producer_node_id = -1;
    std::string producer_node_name;
    std::string primary_column;
    // A time-to-event target: the event column beside the time (the primary
    // column); empty for every other target.
    std::string event_column;
    size_t width = 0;

    bool IsResolved() const {
        return !required_by_objective ||
               origin != TargetOrigin::Unresolved;
    }

    bool IsGeneratedByGraph() const {
        return origin == TargetOrigin::GraphGenerated;
    }
};

namespace BackendPlacementStatus {
inline constexpr const char* Gpu = "gpu";
inline constexpr const char* Cpu = "cpu";
inline constexpr const char* Mixed = "mixed";
inline constexpr const char* Risk = "risk";
inline constexpr const char* Unsupported = "unsupported";
inline constexpr const char* Unknown = "unknown";
} // namespace BackendPlacementStatus

namespace BackendPlacementReason {
inline constexpr const char* ArrayFireTensorOpCapable =
    "arrayfire_tensor_op_capable";
inline constexpr const char* GraphRuntimeArrayFire =
    "graph_runtime_arrayfire";
inline constexpr const char* BackendCapabilityUnclassified =
    "backend_capability_unclassified";
inline constexpr const char* TimeDistributedSequenceWrapper =
    "timedistributed_sequence_wrapper";
inline constexpr const char* UnsupportedSequentialModelLayer =
    "unsupported_sequential_model_layer";
inline constexpr const char* NativeProviderSelected =
    "native_provider_selected";
inline constexpr const char* ExtensionModuleCode =
    "extension_module_code";
} // namespace BackendPlacementReason

// Whether a compute path (an entry's expected or planned path, a record's
// ran path) is a provider: its id, as against "arrayfire", "host" and "none".
// The one predicate for it.
inline bool IsProviderComputePath(const std::string& path) {
    return !path.empty() && path != "arrayfire" && path != "host" && path != "none";
}

// A provider in the words a person reads first ("the NVIDIA provider"); its
// id stays in the details, the log and the record. A provider this Engine
// does not ship (a plugin's) is named by its id.
inline std::string ComputeProviderDisplayName(const std::string& provider_id) {
    if (provider_id == "cyxwiz.nvidia-cublas-cell") return "the NVIDIA provider";
    if (provider_id == "cyxwiz.opencl-cell") return "the OpenCL provider";
    if (provider_id == "cyxwiz.oneapi-sycl-attention") return "the oneAPI provider";
    return "the provider " + provider_id;
}

struct BackendPlacementEntry {
    int node_id = -1;
    std::string node_name;
    std::string node_type;
    std::string requested_backend = "auto";
    std::string expected_backend = BackendPlacementStatus::Unknown;
    std::string fallback_backend;
    std::string status = BackendPlacementStatus::Unknown;
    std::string reason_code;
    std::string explanation;
    std::string suggested_action;
    // "<name>. <fix>" when the layer asks a native provider and none serves
    // the device because it is missing and can be supplied ("NVIDIA provider
    // not installed. Install the CUDA GPU pack."); the layer runs on
    // ArrayFire. Empty otherwise. Shown with the row's reason, not persisted.
    std::string missing_provider;
    // Run-time metadata of execution-plan entries (execution_placement_plan.h).
    std::string observation_device;
    std::string observation_dtype;
    std::string observation_probe_outcome;
    std::string observation_probe_scope;
    // GpuExecutionModeName of the owning operation family's declared mode
    // (cyxwiz/gpu_execution_modes.h); empty when the node has no audited
    // family yet.
    std::string declared_execution_mode;
    // The compute path standard. The operation family of the registry of
    // record this entry belongs to (GpuOperationFamilyName; empty when it has
    // none), the path the registry expects for it on the device family the
    // run was ASKED for, and the path this entry is placed on. A CUDA request
    // that recovered on the CPU is still judged as a CUDA run.
    std::string compute_family;
    std::string expected_path;         // a provider id, "arrayfire" or "host"
    std::string expected_path_status;  // "shipped", "experimental" or "planned"
    std::string planned_path;          // a provider id, "arrayfire", "host"; "" when the run decides
    // Why the planned path is not the expected one: a BackendFallbackReason
    // name, and its plain words with what to do (no ids or codes: a person
    // reads them first). Empty when it is the expected one.
    std::string path_reason;
    std::string path_detail;
    // Execution-plan entries: the device's physical identity (its
    // fingerprint; empty when unknown) and the device as the runtime that
    // computes the entry numbers it ("cuda:0"; for the OpenCL provider's own
    // GPU list, "opencl:1, provider GPU 0").
    std::string physical_device;
    std::string runtime_device;

    bool NeedsUserAttention() const {
        return status == BackendPlacementStatus::Cpu ||
               status == BackendPlacementStatus::Mixed ||
               status == BackendPlacementStatus::Risk ||
               status == BackendPlacementStatus::Unsupported ||
               status == BackendPlacementStatus::Unknown;
    }

    bool HasObservationMetadata() const {
        return !observation_device.empty() ||
               !observation_dtype.empty() ||
               !observation_probe_outcome.empty() ||
               !observation_probe_scope.empty();
    }
};

struct BackendPlacementSummary {
    size_t total = 0;
    size_t gpu = 0;
    size_t cpu = 0;
    size_t mixed = 0;
    size_t risk = 0;
    size_t unsupported = 0;
    size_t unknown = 0;

    bool HasCpuOrRisk() const {
        return cpu > 0 || risk > 0 || unsupported > 0;
    }

    bool HasNonGpu() const {
        return cpu > 0 || mixed > 0 || risk > 0 ||
               unsupported > 0 || unknown > 0;
    }
};

namespace PinMemoryTransferMode {
inline constexpr const char* RegularHostMemory = "regular_host_memory";
inline constexpr const char* PinnedHostMemory = "pinned_host_memory";
inline constexpr const char* PinnedRequestedButUnsupported =
    "pinned_requested_but_unsupported";
inline constexpr const char* PinnedRequestedButNotApplicable =
    "pinned_requested_but_not_applicable";
} // namespace PinMemoryTransferMode

namespace PinMemoryTransferReason {
inline constexpr const char* NotRequested = "pin_memory_not_requested";
inline constexpr const char* BackendUnavailable =
    "pinned_host_memory_backend_unavailable";
inline constexpr const char* CpuBackendNotApplicable =
    "pin_memory_cpu_backend_not_applicable";
inline constexpr const char* Active = "pinned_host_memory_active";
} // namespace PinMemoryTransferReason

struct PinMemoryTransferStatus {
    bool requested = false;
    int node_id = -1;
    std::string node_name;
    std::string backend = "auto";
    int batch_size = 0;
    std::vector<size_t> feature_shape;
    std::string effective_mode = PinMemoryTransferMode::RegularHostMemory;
    std::string reason_code = PinMemoryTransferReason::NotRequested;
    std::string message =
        "pin_memory was not requested; regular host memory will be used.";

    bool NeedsUserWarning() const {
        return effective_mode ==
                   PinMemoryTransferMode::PinnedRequestedButUnsupported ||
               effective_mode ==
                   PinMemoryTransferMode::PinnedRequestedButNotApplicable;
    }
};

// A Mel to Audio node as compiled (TOFIX251 251.18): the output of the model
// that Speak turns into sound, and the settings Speak starts from.
struct CompiledMelToAudio {
    int node_id = -1;
    std::string name;
    // What its Mel pin reads: the layer (past an Output node, which hands its
    // input on) and its output pin.
    enum class Reads { Nothing, Recording, Data, Model } reads = Reads::Nothing;
    int from_node_id = -1;
    int from_pin_id = -1;
    std::string from_name;
    size_t values = 0;    // per frame; 0: not known
    std::string problem;  // why Speak cannot use it, in Compile's words; empty when it can
    int griffin_lim_steps = 32;
    float momentum = 0.99f;
    int refine_steps = 50;
};

// One loss of the graph's objective (TOFIX251 251.15): the graph trains on
// the sum of each loss times its weight, one forward, one backward through
// the shared layers, one optimizer step. TrainingConfiguration::losses holds
// every loss, in node id order, one for a one-loss graph.
struct CompiledLoss {
    int node_id = -1;
    // The node's name, then the named part its targets read ("L1 Loss \xC2\xB7
    // audio"); " (#id)" added when two losses would read alike.
    std::string label;
    gui::NodeType type = gui::NodeType::CrossEntropyLoss;
    std::map<std::string, std::string> params;
    float weight = 1.0f;          // kLossWeightParameter; the objective multiplies by it
    int prediction_pin_id = -1;   // the loss node's Predictions pin
    // The named part its targets read (a paired speech set's); empty: the
    // Data Input's labels. kDataPart in a batch without named parts: the
    // rows the model reads (TOFIX222).
    std::string target_part;
    bool target_padded = false;   // that part (or the made target) is padded after each row's steps
    // Targets made inside the model (TOFIX251 251.16a): a Monotonic
    // Alignment's Durations or a Duration Average's pitch per character
    // (251.20b), read after each forward in place of a batch part (the
    // targets that do not leave the Data Loader, design tofix251_s16 section
    // 16). node_id -1: a batch part or the labels.
    struct MadeTarget {
        int node_id = -1;  // the node that makes it
        int pin_id = -1;   // its output pin
        std::string part;  // what it holds: kSpeechDurationsField or kSpeechPitchField
        std::string lengths_part;  // the batch part it has a value a step of (the text the aligner reads)
        explicit operator bool() const { return node_id >= 0; }
        bool operator==(const MadeTarget&) const = default;
    };
    MadeTarget target_made_by;
    // The part its targets are, from the batch or made; empty: the labels.
    const std::string& TargetPart() const { return target_made_by ? target_made_by.part : target_part; }
    bool continuous = false;      // numeric targets (MAE, RMSE); else classes (accuracy)
    size_t output_size = 0;       // the prediction's values per sample (its last axis)
    // An extension loss (TOFIX125 P7): it trains alone.
    std::string extension_type_id;
    std::string extension_version;
    std::string extension_name;

    bool operator==(const CompiledLoss&) const = default;
};

// What is done to the pictures of one pin before the model or a loss reads them,
// by the picture steps its wires go through: the Resize that says their size,
// then the others, as TrainingConfiguration's image_* fields say them of a set
// of pictures.
struct PictureSteps {
    ImagePreprocessingConfig size;
    image::ImageAugmentation changes;
    std::vector<CvImageStep> cv_steps;
    std::vector<int> node_ids;  // the steps, in the order of the wires

    image::ImageShape Shape() const;  // one picture after them: [H, W, C]
    std::vector<std::string> ChannelNames() const;
};

// What is made of the sounds of one pin before the model or a loss reads them, by
// the sound nodes its wires go through: what is done to every recording whole (a
// Voice Activity, an Even Out the Level), the feature node, and a Pitch node
// beside it.
struct SoundSteps {
    AudioPreprocessingConfig features;
    std::vector<int> node_ids;  // the nodes, in the order of the wires
    int64_t shortest = 0;       // of its sounds, in samples; 0: not known. The longest is features.clip_samples
};

// How a table's named parts are read: the pins of the run's Data Loader, the
// whole list, because what a pin reads depends on the others (ColumnsOfPin).
// Empty: the batch is Data and Labels.
struct LoaderPins {
    std::vector<DataPin> pins;
    std::map<std::string, std::string> column_types;  // chosen on the Data Input: column -> type id
    ColumnReadings readings;                          // and how their cells are read, by column
    std::map<std::string, PictureSteps> pictures;     // of each wired pin of pictures, by its name
    std::map<std::string, SoundSteps> sounds;         // of each pin of sounds that is read, by its name
    std::string folder;    // of the table's own file, where its cells' relative names lie; empty: not known
    std::string set_name;  // the Data Input's data set, whatever the steps before the Data Split make of it
    // The rows are a loaded set of recordings with their texts, whose sound its
    // own reader prepares (recordings_batcher.h).
    bool recordings = false;

    bool Empty() const { return pins.empty(); }
    bool OfTable() const { return !pins.empty() && !recordings; }
    const PictureSteps* PicturesOf(const std::string& pin) const {
        const auto found = pictures.find(pin);
        return found == pictures.end() ? nullptr : &found->second;
    }
    const SoundSteps* SoundsOf(const std::string& pin) const {
        const auto found = sounds.find(pin);
        return found == sounds.end() ? nullptr : &found->second;
    }
};

/**
 * Complete training configuration extracted from graph
 */
struct TrainingConfiguration {
    // Model architecture (in execution order)
    std::vector<CompiledLayer> layers;

    // Pin-aware selected training path. Passive until graph-runtime execution
    // lands; `layers` remains the source for current SequentialModel training.
    CompiledGraphPlan graph_plan;

    // The last activation the loss applies itself (a Softmax before Cross
    // Entropy / Focal, a Sigmoid before BCE with Logits; loss_prediction_form.h),
    // left out of `layers` with an Info issue on its node; -1 when none. Every
    // code export leaves the same node out, so both train one model.
    int output_activation_left_out_node_id = -1;

    // Opt-in graph-runtime nodes that are executable outside SequentialModel.
    // The compiler leaves this empty until a node group is deliberately
    // exposed. Focused backend tests may populate it directly.
    std::vector<int> graph_op_node_ids;
    // Each graph op's output sample shapes by node id (one per output pin),
    // from the compiler's shape walk; the Model window's Summary lists them.
    std::unordered_map<int, std::vector<size_t>> output_pin_shapes;  // per sample, graph execution
    std::map<int, std::vector<std::vector<size_t>>> graph_op_output_shapes;
    // Layers with several inputs (Cross Attention): the graph runtime runs
    // them, so the model is built as a graph even without graph ops.
    std::vector<int> multi_input_layer_node_ids;
    // A source with named parts (a paired speech set on its Data Loader's
    // pins, TOFIX251 251.13, 251.13b): each part's pin, what Compile bound it
    // to, in pin order; also in graph_plan.field_pins. Empty: the batch is one
    // input. Such a graph always runs on the graph runtime
    // (RunsOnGraphRuntime).
    std::vector<CompiledFieldPin> fields;
    // The node whose output pins carry those parts (the field node; also
    // graph_plan.field_node_id); -1 without parts.
    int field_node_id = -1;
    // How a table's parts are read, when they are its Data Loader's pins.
    LoaderPins loader_pins;
    // Their rows in Train, Validation and Test, as the Data Split divides
    // them; 0 until the data is loaded.
    std::array<size_t, 3> field_rows{};

    // Passive metric-learning graph contract. Populated when the selected
    // training path contains metric-learning nodes, but remains
    // executable=false until the graph executor and local inference routes are
    // implemented.
    MetricLearningGraphContract metric_learning_graph;
    // Passive BERT-style encoder contract. Populated when the selected graph
    // explicitly declares a BERT-style encoder path or uses an encoder with a
    // first-class token/CLS classifier head.
    BertEncoderGraphContract bert_encoder_graph;

    // Input/Output configuration
    std::vector<size_t> input_shape;    // e.g., [28, 28, 1] for MNIST; audio features: [frames, bins]
    // [L, C] when the input rows are channel-major sequences, torch's [N,C,L]
    // (time-series windows: [input_width, features]).
    // Conv1D, LSTM, GRU and RNN on the data read the rows as these steps.
    std::vector<size_t> sequence_input_shape;
    size_t input_size = 0;              // Flattened size
    size_t output_size = 0;             // Number of classes

    // Dataset configuration
    std::string dataset_name;           // Name of dataset in DataRegistry
    // The graph it was compiled from (ModelGraphFingerprint, graph_fingerprint.h;
    // "" when not known): kept with the trained model, so a later edit of the
    // model or its data shows the model as out of date.
    std::string graph_fingerprint;
    int data_source_node_id = -1;       // Selected DataInput node
    ResolvedDatasetPartitions dataset_roles;  // Typed partition resolution
    // Columns the Data Input's column roles keep out of the features (TOFIX129
    // D7a G1): the ID, Group, Weight and Ignore columns set in Explore >
    // Profile and written into the node as `column_roles` (dataset_contract.h
    // IsFeatureRole). The batchers skip them by name; the label is never among them.
    std::vector<std::string> excluded_feature_columns;
    // A step only the pipeline run applies (SQL, Text Clean ...) is on the
    // Training Dataset path: training trains on that run's result.
    bool training_data_needs_pipeline_run = false;
    TargetContract target;              // Objective target provenance
    RegressionTargetTransform regression_target_transform;

    // DataSplit configuration (from DataSplit node, or defaults if absent:
    // a graph without one is split by the same seeded rule at these shares).
    // The split's own Shuffle is dataset_roles.policy.shuffle.
    float train_ratio = 0.8f;
    float val_ratio = 0.1f;
    float test_ratio = 0.1f;
    int split_seed = 42;
    bool has_data_split = false;        // true if a DataSplit node was found
    int data_split_node_id = -1;        // that node (its compile messages and AS COMPILED card)
    // An image dataset's parts as training reads them (TOFIX178 1.5; known
    // once the images are indexed).
    ImageSplitCounts image_split;
    // A Validation / Test image dataset wired to the Data Split, counted whole.
    ImageSplitCounts image_split_dev, image_split_test;
    bool stratified = false;            // preserve label ratios when supported

    // DataLoader configuration (from DataLoader node, or defaults if absent).
    // epochs lives here too — DataLoader owns all training-loop hyperparams.
    int batch_size = 32;
    int epochs = 10;
    bool shuffle = true;                // the batch order each epoch; never the split
    bool drop_last = false;
    int loader_workers_requested = -1;
    int num_workers = 0;                // forwarded to supported batchers
    int prefetch_factor = 0;            // bounded async batch queue depth; 0 disables prefetch
    int log_interval = 10;              // batch metric/log cadence; 0 samples first/final only
    int validation_freq = 1;            // epoch-based validation cadence; final epoch always validates
    int model_seed = -1;               // optional model initialization/dropout seed; -1: the run draws one and records it
    int dataloader_seed = 42;           // deterministic DataLoader split/shuffle seed
    int grad_accum_steps = training_contract::kGradientAccumulationStepsDefault;
    TrainingGenerationPreviewSettings generation_preview;
    bool balance_classes = false;       // rebalance training split batches when supported
    std::string balance_mode = "none";  // none|oversample|undersample|weighted_sampler
    std::string balance_target = "max"; // max|median|min|number
    int balance_seed = 42;              // deterministic class balancing seed
    LoaderSettings loader;              // the rows and batches beyond those above (loader_settings.h)
    bool has_data_loader = false;       // true if a DataLoader node was found
    bool save_best_checkpoint = true;   // keep best validation epoch
    int early_stopping_patience = 5;    // stop after this many non-improving epochs
    std::string checkpoint_dir;         // optional override, defaults to run-local path
    // Resume checkpoints an Engine run keeps in its folder, written at each
    // epoch end (the newest N; 0: none). TOFIX242 2.6h, D6-14.
    int keep_resume_checkpoints = 1;
    // With them on, also one inside an epoch once this many minutes have
    // passed since the last (0: only at epoch ends).
    int resume_checkpoint_every_minutes = 15;
    std::string initialize_from_checkpoint; // warm start: model weights only (TOFIX143)
    // A published weight file (.pth / .pt state-dict, .safetensors): layers named
    // as the file's entries start from its weights, the others start fresh.
    std::string initialize_from_weights_file;
    PinMemoryTransferStatus pin_memory_transfer;

    // Preprocessing — tabular config (backward-compatible)
    GraphPreprocessingConfig preprocessing;

    // Preprocessing — domain detection. Set by Compile based on the
    // DataInput node's file_category. Drives dispatch to the right
    // batcher and the right set of preprocessing extractors.
    PreprocessingDomain preprocessing_domain = PreprocessingDomain::Tabular;

    // Preprocessing — image-specific (Phase 1). Populated by image-
    // domain extractors in the preprocessing table when
    // preprocessing_domain == Image.
    ImagePreprocessingConfig image_preprocessing;

    // The image transform nodes between Resize and Normalize, in graph
    // order: run by the image batcher on the device (Normalize after them).
    cyxwiz::image::ImageAugmentation image_augmentation;
    // The node each of image_augmentation.ops came from, in the same order (an
    // Augmentation Preset gives several): Data Studio's image recipe (TOFIX178
    // 1.6) shows training's own steps by node.
    std::vector<int> image_op_node_ids;
    // The OpenCV image steps (TOFIX178 1.3f), done once when the images are
    // prepared; each one's position places it among image_augmentation.ops.
    std::vector<cyxwiz::CvImageStep> image_cv_steps;
    // What the model input's channels are after those steps (image graphs):
    // R, G, B; grey; R, G, B, edges.
    cyxwiz::ImageChannelLayout image_channels;
    // The Advanced Augment node that set image_augmentation.mix (mixup / cutmix).
    int image_mix_node_id = -1;
    // The Quality Analyzer node (image graphs).
    int image_quality_node_id = -1;
    // The files of the training set that no part of the split holds, by the
    // paths its index lists: what a Quality Analyzer and the Row Filters leave
    // out of a set of pictures or recordings. They stay on disk.
    std::vector<std::string> excluded_files;
    std::vector<MediaRowFilterResult> row_filters;  // what each of those Row Filters did
    // The images the image index found unreadable (the training dataset's and
    // any wired role's): training leaves them out before the split, as the
    // compile counted, so its parts are the counted ones (TOFIX178 1.5).
    std::vector<std::string> image_unreadable_files;

    // Preprocessing — audio-specific (Phase 2.1). Populated by audio-
    // domain extractors in the preprocessing table when
    // preprocessing_domain == Audio.
    AudioPreprocessingConfig audio_preprocessing;
    // The steps fitted on the Train rows (fitted_step.h): a run fills them
    // when its batchers fit them, or takes its checkpoint's; Run Test of a
    // trained model reads the model's from here.
    std::vector<FittedStep> fitted_steps;

    // Preprocessing - text-specific legacy override bundle. Graph text
    // nodes now run in the pipeline run instead of this config.
    TextPreprocessingConfig text_preprocessing;
    // The Text Tokenizer's pad id when the model reads its token table
    // (output_mode wide): the batchers count each row's real tokens into
    // Batch::lengths (TOFIX242 2.5d). Unset: no tokenizer, no lengths.
    std::optional<TokenPadding> token_padding;

    // Structured sequence tagging / NER contract. Populated when the selected
    // training path advertises token/tag/POS sequence semantics.
    SequenceBatchConfig sequence_batch;

    // Phase 4 Time-Series: set to true when Compile finds a TimeSeriesWindow
    // node in the graph. Signals to the training dispatch that the batcher
    // should read labels as float (regression via MSELoss), that the
    // partition column must drive index selection instead of train_split
    // slicing, and that the label column is the auto-emitted `y` column.
    bool is_time_series = false;
    // Ordered target width emitted by TimeSeriesWindow. One preserves the
    // historical scalar `y`; wider outputs use `y`, `y_1`, ... in order.
    size_t time_series_target_width = 1;

    // Every loss of the graph, in node id order (TOFIX251 251.15). The fields
    // below are the first loss's (RunLosses reads a configuration made in
    // code, which names its one loss there).
    std::vector<CompiledLoss> losses;

    // The graph's Mel to Audio nodes, in node id order: one (Compile refuses
    // a second), or none. They are in no plan and no layer.
    std::vector<CompiledMelToAudio> mel_to_audio;

    // Loss function
    int loss_node_id = -1;              // Selected loss node
    gui::NodeType loss_type = gui::NodeType::CrossEntropyLoss;
    std::map<std::string, std::string> loss_params;
    // loss_type PluginCustom: the extension loss node (TOFIX125 P7).
    std::string loss_extension_type_id;
    std::string loss_extension_version;
    std::string loss_extension_name;    // its display name

    // Optimizer
    int optimizer_node_id = -1;         // Selected supported optimizer node
    gui::NodeType optimizer_type = gui::NodeType::Adam;
    float learning_rate = 0.001f;
    float momentum = 0.9f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float epsilon = 1e-8f;
    float rmsprop_alpha = 0.99f;
    float adadelta_rho = 0.9f;
    std::map<std::string, double> dense_options;
    float weight_decay = 0.0f;
    // Training recipe (optimizer node, all optimizers): per-update learning-rate
    // schedule, global-norm gradient clipping, AdamW weight-decay exclusions.
    std::string lr_schedule = "none";   // none | warmup_cosine | warmup_linear | warmup_constant | one_cycle
    float warmup_ratio = 0.02f;         // fraction of all optimizer updates spent warming up
    float min_lr_ratio = 0.1f;          // decay floor as a fraction of learning_rate
    float grad_clip_norm = 0.0f;        // 0 = off
    std::string weight_decay_exclude = "none";  // none | norms_and_biases | norms_biases_embeddings
    bool nesterov = false;              // SGD: Nesterov momentum
    // Scheduler node on the training optimizer (TOFIX140 A3). TrainingExecutor
    // attaches it unless a scheduler is configured on the executor directly.
    std::optional<TrainingSchedulerSpec> scheduler;
    int scheduler_node_id = -1;
    // A learning rate range test instead of a training (the Model window,
    // TOFIX129 D11): the rate rises every optimizer step, no validation, no
    // checkpoints, and the trained model in use is kept.
    LearningRateRangeSettings learning_rate_range;
    // The trained model's threshold and calibration, kept from Results >
    // Test (TOFIX129 D11): Test applies it; checkpoints and packages carry it.
    ModelDecision decision;
    // Regularization node between the loss and the optimizer (TOFIX140 A4):
    // penalty = l1 x sum(|w|) + l2 x sum(w^2) over every trainable parameter.
    float regularization_l1 = 0.0f;
    float regularization_l2 = 0.0f;
    int regularization_node_id = -1;
    // Pair / Triplet Dataset Builder + its loss (TOFIX140 A5): TrainingExecutor
    // wraps every batcher in a MetricBatchSampler, so the model runs once over
    // [firsts; seconds] or [anchors; positives; negatives] picked in-batch by
    // class id. Pair accuracy calls a pair similar at pair_decision_threshold
    // (Contrastive: distance below margin / 2; Cosine Embedding: cosine above
    // (1 + margin) / 2).
    MetricSampling metric_sampling = MetricSampling::None;
    // The builder's `mining`: random stacks seeded picks; hard / semi-hard
    // let the loss mine from the batch's embeddings.
    MetricMining metric_mining = MetricMining::Random;
    int metric_builder_node_id = -1;
    float pair_decision_threshold = 0.0f;
    // Pair / Retrieval Metrics nodes on the encoder output (TOFIX140 A5) or on
    // a layer before the class outputs (TOFIX251 251.21e): evaluated at
    // validated epochs, on the held-out test rows and in the Test step
    // (metric_learning_evaluation.h).
    bool pair_metrics = false;
    double pair_metric_threshold = 0.5;
    // The node's choices (speaker_layers.h). Every pair of the part gives the
    // equal error rate and its own threshold; pairs within each batch are
    // judged at pair_metric_threshold.
    bool pair_every_pair = false;
    bool pair_cosine = false;
    int pair_metrics_node_id = -1;
    // The layer the graph's side nodes (Pair / Retrieval Metrics, Embedding
    // Output, Pair Score Output) read: the model runs up to it for them
    // (ForwardEmbeddings, training_pass.h). -1: the model's own output.
    int embedding_node_id = -1;
    std::string embedding_layer;  // its name; empty with no side node
    size_t embedding_size = 0;    // the numbers it gives a row; 0: not known
    bool retrieval_metrics = false;
    size_t retrieval_k = 10;
    // Embedding Output: after training, the partition's embeddings are
    // written to embedding_output_path (made absolute in the project by the
    // host that starts training).
    bool embedding_output = false;
    std::string embedding_output_path;
    std::string embedding_output_partition = "all";
    bool embedding_output_metadata = true;
    // Pair Score Output: saved with the trained model as the inference
    // server's /v1/pair-score defaults.
    bool pair_score_output = false;
    std::string pair_score_mode = "distance";
    double pair_score_threshold = 0.5;

    // The classes in each part of the Data Split, when a Cosine Dense or whole
    // classes apart asked for them (class_part_counts.h).
    std::optional<ClassPartCounts> class_parts;

    // A reinforcement learning graph (Environment, Policy Head, Value Head,
    // PPO; TOFIX195 S4.3): set instead of the supervised fields above.
    std::shared_ptr<const RLTrainingConfiguration> rl;

    // Validation
    bool is_valid = false;
    std::string error_message;

    // Detailed validation findings collected during Compile. Includes errors
    // (which set is_valid=false), warnings, and informational notes. The
    // Compile popup renders all of these with severity icons; Train is
    // blocked iff any Error-level issue is present.
    std::vector<ValidationIssue> issues;

    // Backend placement preflight entries. This is the compiler-owned execution
    // placement contract that the UI/runtime can surface before training starts.
    std::vector<BackendPlacementEntry> backend_placements;
    // Deterministic identity of the compiler capability plan. Runtime
    // resolution produces a separate executable fingerprint after binding the
    // immutable execution-device context.
    std::string compiler_placement_fingerprint;

    // The strict execution policy (execution_policy.h): the run stays on the
    // selected device - no ArrayFire CPU recovery, the placement plan must be
    // fully on the device, no debug sample dumps.
    bool strict_execution = false;

    // Convenience: count issues by level. Used by UI gating logic.
    size_t CountIssues(IssueLevel level) const {
        size_t n = 0;
        for (const auto& i : issues) if (i.level == level) ++n;
        return n;
    }
    bool HasErrors() const { return CountIssues(IssueLevel::Error) > 0; }

    // The batch has named parts (fields above).
    bool HasFields() const { return !fields.empty(); }
    // The named part called `name`; null when the batch has none.
    const CompiledFieldPin* FieldNamed(const std::string& name) const {
        for (const auto& field : fields)
            if (field.name == name) return &field;
        return nullptr;
    }
    // The part that holds `type` (data_types.h), whatever its pin is called: a
    // wired one before one that is not; null when none does.
    const CompiledFieldPin* FieldOfType(std::string_view type) const {
        const CompiledFieldPin* found = nullptr;
        for (const auto& field : fields)
            if (field.type == type && (!found || (found->role == FieldRole::Unwired && field.role != FieldRole::Unwired)))
                found = &field;
        return found;
    }
    // The sound of a batch with several parts: a Sound pin's, or the one the
    // Engine takes apart itself (noise_removal.h).
    const CompiledFieldPin* SoundField() const {
        const CompiledFieldPin* found = FieldOfType(kSoundType);
        if (!found) found = FieldNamed("audio");
        return found && (found->type.empty() || found->type == kSoundType) ? found : nullptr;
    }
    // The sound whose frames a Monotonic Alignment gives to the characters.
    const CompiledFieldPin* AlignedSound(const CompiledLayer& aligner) const {
        const CompiledFieldPin* found = aligner.frames_part.empty() ? nullptr : FieldNamed(aligner.frames_part);
        return found ? found : SoundField();
    }
    // `loss` learns how many steps each step of a text lasts: a Number list's,
    // or those a Monotonic Alignment finds.
    bool LearnsDurations(const CompiledLoss& loss) const {
        if (loss.target_made_by) return loss.target_made_by.part == "durations";
        const CompiledFieldPin* field = FieldNamed(loss.target_part);
        return field && field->type == kNumberListType;
    }
    // The model is a GraphExecutableModel, not a layer stack: graph
    // operations, layers with several inputs, a source with named parts, or
    // several losses (a prediction per loss).
    bool RunsOnGraphRuntime() const {
        return !graph_op_node_ids.empty() || !multi_input_layer_node_ids.empty() || HasFields() ||
               losses.size() > 1;
    }

    BackendPlacementSummary SummarizeBackendPlacements() const {
        BackendPlacementSummary summary;
        summary.total = backend_placements.size();
        for (const auto& placement : backend_placements) {
            if (placement.status == BackendPlacementStatus::Gpu) {
                ++summary.gpu;
            } else if (placement.status == BackendPlacementStatus::Cpu) {
                ++summary.cpu;
            } else if (placement.status == BackendPlacementStatus::Mixed) {
                ++summary.mixed;
            } else if (placement.status == BackendPlacementStatus::Risk) {
                ++summary.risk;
            } else if (placement.status == BackendPlacementStatus::Unsupported) {
                ++summary.unsupported;
            } else {
                ++summary.unknown;
            }
        }
        return summary;
    }

    // Helper methods
    OptimizerType GetOptimizerType() const {
        switch (optimizer_type) {
            case gui::NodeType::SGD: return OptimizerType::SGD;
            case gui::NodeType::Adam: return OptimizerType::Adam;
            case gui::NodeType::AdamW: return OptimizerType::AdamW;
            case gui::NodeType::RMSprop: return OptimizerType::RMSprop;
            case gui::NodeType::Adagrad: return OptimizerType::AdaGrad;
            case gui::NodeType::NAdam: return OptimizerType::NAdam;
            case gui::NodeType::Adadelta: return OptimizerType::Adadelta;
            case gui::NodeType::LAMB: return OptimizerType::LAMB;
            case gui::NodeType::Lion: return OptimizerType::Lion;
            case gui::NodeType::Adamax: return OptimizerType::Adamax;
            case gui::NodeType::RAdam: return OptimizerType::RAdam;
            case gui::NodeType::Adafactor: return OptimizerType::Adafactor;
            case gui::NodeType::Muon: return OptimizerType::Muon;
            case gui::NodeType::ASGD: return OptimizerType::ASGD;
            case gui::NodeType::Rprop: return OptimizerType::Rprop;
            case gui::NodeType::LARS: return OptimizerType::LARS;
            default: return OptimizerType::Adam;
        }
    }

    std::string GetLossName() const { return LossNameOf(loss_type, loss_extension_name); }
    // A loss type's name (an extension loss: its extension's name); every
    // loss of a graph with several (TOFIX251 251.15) is named by it.
    static std::string LossNameOf(gui::NodeType loss_type, const std::string& loss_extension_name = {}) {
        switch (loss_type) {
            case gui::NodeType::MSELoss: return "MSE";
            case gui::NodeType::CrossEntropyLoss: return "CrossEntropy";
            case gui::NodeType::FocalLoss: return "Focal";
            case gui::NodeType::BCELoss: return "BCE";
            case gui::NodeType::BCEWithLogits: return "BCEWithLogits";
            case gui::NodeType::L1Loss: return "L1";
            case gui::NodeType::SmoothL1Loss: return "SmoothL1";
            case gui::NodeType::HuberLoss: return "SmoothL1";  // HuberLoss is alias
            case gui::NodeType::NLLLoss: return "NLL";
            case gui::NodeType::SoftDiceLoss: return "SoftDice";
            case gui::NodeType::TverskyLoss: return "Tversky";
            case gui::NodeType::JaccardLoss: return "Jaccard";
            case gui::NodeType::TripletLoss: return "Triplet";
            case gui::NodeType::ContrastiveLoss: return "Contrastive";
            case gui::NodeType::CosineEmbeddingLoss: return "CosineEmbedding";
            case gui::NodeType::AngularMarginLoss: return "AngularMargin";
            case gui::NodeType::MatchingPairsLoss: return "MatchingPairs";
            case gui::NodeType::PreferencePairLoss: return "PreferencePair";
            case gui::NodeType::CoxLoss: return "Cox";
            case gui::NodeType::SISDRLoss: return "SI-SDR";
            case gui::NodeType::MultiResolutionStftLoss: return "Multi-Resolution STFT";
            case gui::NodeType::PluginCustom: return loss_extension_name;
            default: return "CrossEntropy";
        }
    }

    std::string GetOptimizerName() const {
        switch (optimizer_type) {
            case gui::NodeType::SGD: return "SGD";
            case gui::NodeType::Adam: return "Adam";
            case gui::NodeType::AdamW: return "AdamW";
            case gui::NodeType::RMSprop: return "RMSprop";
            case gui::NodeType::Adagrad: return "Adagrad";
            case gui::NodeType::NAdam: return "NAdam";
            case gui::NodeType::Adadelta: return "Adadelta";
            case gui::NodeType::LAMB: return "LAMB";
            case gui::NodeType::Lion: return "Lion";
            case gui::NodeType::Adamax: return "Adamax";
            case gui::NodeType::RAdam: return "RAdam";
            case gui::NodeType::Adafactor: return "Adafactor";
            case gui::NodeType::Muon: return "Muon";
            case gui::NodeType::ASGD: return "ASGD";
            case gui::NodeType::Rprop: return "Rprop";
            case gui::NodeType::LARS: return "LARS";
            default: return "Adam";
        }
    }
};

inline bool UsesContinuousTargetMetrics(
    const TrainingConfiguration& config) {
    if (config.target.value_kind == TargetValueKind::Continuous) return true;
    if (config.target.value_kind != TargetValueKind::Unspecified) return false;
    return config.loss_type == gui::NodeType::MSELoss ||
           config.loss_type == gui::NodeType::L1Loss ||
           config.loss_type == gui::NodeType::SmoothL1Loss ||
           config.loss_type == gui::NodeType::HuberLoss;
}

// A time-to-event target (TOFIX269 269.1): the time and the event column,
// read as numbers (no label policy), Float [B, 2].
inline bool UsesTimeToEventTargets(const TrainingConfiguration& config) {
    return config.target.value_kind == TargetValueKind::TimeToEvent;
}

// The clean clips are the targets (TOFIX251 251.21d): no label is read.
inline bool UsesSoundTargets(const TrainingConfiguration& config) {
    return config.target.value_kind == TargetValueKind::Sound;
}

// The targets say which rows are the same thing (TOFIX222): no label is read.
inline bool UsesPairTargets(const TrainingConfiguration& config) {
    return config.target.value_kind == TargetValueKind::Pairs;
}

// Targets read as values, never as classes: a continuous target, a time and
// an event, a clean clip, or what says which rows are the same. The label policy and class balancing follow it. A
// stratified split keeps the quantile bins of a continuous label, and a
// time-to-event target's event shares by its event column (TOFIX272 D7,
// training_batcher_setup.cpp).
inline bool UsesValueTargets(const TrainingConfiguration& config) {
    return UsesContinuousTargetMetrics(config) || UsesTimeToEventTargets(config) || UsesSoundTargets(config) ||
           UsesPairTargets(config);
}

// The run's losses (TOFIX251 251.15): `losses` as Compile made them. A
// configuration made in code names its one loss in loss_type / loss_params:
// that one, of the weight its parameters give, its targets the part bound as
// the target (FieldRole::Target) when the batch has named parts.
inline std::vector<CompiledLoss> RunLosses(const TrainingConfiguration& config) {
    if (!config.losses.empty()) return config.losses;
    CompiledLoss loss;
    loss.node_id = config.loss_node_id;
    loss.type = config.loss_type;
    loss.params = config.loss_params;
    loss.weight = LossWeightOf(config.loss_params).value_or(1.0f);
    loss.continuous = UsesContinuousTargetMetrics(config);
    loss.output_size = config.output_size;
    loss.extension_type_id = config.loss_extension_type_id;
    loss.extension_version = config.loss_extension_version;
    loss.extension_name = config.loss_extension_name;
    for (const auto& field : config.fields) {
        if (field.role != FieldRole::Target) continue;
        loss.target_part = field.name;
        loss.target_padded = field.lengths_padded;
        break;
    }
    loss.label = config.GetLossName();
    return {loss};
}

// The run's loss by name: one loss's name as GetLossName gives it; a graph
// with several (TOFIX251 251.15) their names joined. Each weight other than 1
// goes before its loss ("MSE + 0.5 x L1", "0.5 x MSE"). The record a run, a
// saved model and an export keep.
inline std::string RunLossName(const TrainingConfiguration& config) {
    const std::vector<CompiledLoss> losses = RunLosses(config);
    if (losses.size() < 2 && (losses.empty() || losses.front().weight == 1.0f)) return config.GetLossName();
    std::string name;
    for (size_t i = 0; i < losses.size(); ++i) {
        if (i > 0) name += " + ";
        if (losses[i].weight != 1.0f) {
            char weight[32];
            std::snprintf(weight, sizeof(weight), "%g", static_cast<double>(losses[i].weight));
            name += std::string(weight) + " x ";
        }
        name += losses.size() == 1 ? config.GetLossName()
                                   : TrainingConfiguration::LossNameOf(losses[i].type, losses[i].extension_name);
    }
    return name;
}

// A feature that runs one loss (Local Debug, Smoke Run, the loss explainer,
// Explain), on a graph with several (TOFIX251 251.15, design section 21):
// its refusal, which names the feature and the graph's losses; empty when the
// graph has one loss.
inline std::string OneLossFeatureRefusal(const TrainingConfiguration& config, std::string_view feature) {
    const std::vector<CompiledLoss> losses = RunLosses(config);
    if (losses.size() < 2) return {};
    std::string names;
    for (size_t i = 0; i < losses.size(); ++i) names += (i == 0 ? "'" : ", '") + losses[i].label + "'";
    return std::string(feature) + " runs one loss; this graph has " + std::to_string(losses.size()) + " (" + names +
           "). It trains and tests in training and Run Test";
}

// How many target columns a continuous target has (0 for a class target):
// the label, then <label>_1 ... <label>_{width-1}, as the batchers read them.
inline size_t RegressionTargetWidth(const TrainingConfiguration& config) {
    if (!UsesContinuousTargetMetrics(config)) return 0;
    return config.target.width > 0 ? config.target.width
                                   : (config.is_time_series ? config.time_series_target_width
                                                            : std::max<size_t>(1, config.output_size));
}

// The label column the training batchers read: the target's own column, "y"
// for a time series (TimeSeriesWindow's target), else `label_column` (the
// Data Input's).
inline std::string TrainingLabelColumn(const TrainingConfiguration& config, const std::string& label_column) {
    if (config.target.origin == TargetOrigin::Input) return {};
    if (!config.target.primary_column.empty()) return config.target.primary_column;
    return config.is_time_series ? "y" : label_column;
}

// The target columns a batcher reads for `label_column`: the label itself,
// for a continuous target of width > 1 the ordered <label>_1 ... columns, and
// for a time-to-event target the event column after the time.
inline std::vector<std::string> TrainingTargetColumns(const TrainingConfiguration& config,
                                                      const std::string& label_column) {
    std::vector<std::string> columns;
    if (label_column.empty() || config.target.origin == TargetOrigin::Input) return columns;
    columns.push_back(label_column);
    if (UsesTimeToEventTargets(config)) {
        if (!config.target.event_column.empty()) columns.push_back(config.target.event_column);
        return columns;
    }
    for (size_t target = 1; target < RegressionTargetWidth(config); ++target)
        columns.push_back(label_column + "_" + std::to_string(target));
    return columns;
}

/**
 * GraphCompiler - Compiles visual node graph into executable training configuration
 *
 * Takes the node graph from NodeEditor and produces a TrainingConfiguration
 * that can be used by TrainingExecutor to run actual training.
 */
// A step that changes a picture: a Resize, a crop, a flip, a filter ...
bool IsPictureStepNode(gui::NodeType type);

// The [H, W, 3] image the image batcher decodes: the Resize target, or
// 224 x 224 without one. The image transforms start from this shape.
cyxwiz::image::ImageShape DecodedImageShape(const ImagePreprocessingConfig& size);
cyxwiz::image::ImageShape DecodedImageShape(const TrainingConfiguration& config);

// Makes the files a compiled graph names relative to its project absolute
// under `project_root`: an Embedding's weights file (a Word Embeddings node's
// saved vectors, artifacts/word_embeddings/...), the warm-start checkpoint, the
// Embedding Output file and the DataLoader's checkpoint folder. Everything that builds the model from the config
// (Train, the live compile's parameter count) calls it; empty root: no change.
void ResolveProjectRelativePaths(TrainingConfiguration& config, const std::string& project_root);

// A Data Split node's shares, seed, stratified and shuffle into `config`, as
// Compile reads them (a value that does not parse keeps the default). The
// Data Input dialog reads a linked split the same way to show its parts.
void ReadDataSplitParameters(const gui::MLNode& split_node, TrainingConfiguration& config);

// The Data Input a run trains on, as Compile picks it: the one on a Data
// Split's Training Dataset input that reaches the loss, else the first Data
// Input that reaches a loss, else the first connected one, else the first
// (nullptr: the graph has none). The data's domain (audio, images, a table)
// is this node's.
const gui::MLNode* FindTrainingDataInput(const std::vector<gui::MLNode>& nodes,
                                         const std::vector<gui::NodeLink>& links);

// A Text Tokenizer on the training path, as Compile reads it (what the
// training Data Input reaches on the way to a loss; every node without a
// Data Input): Compile then reads a table's rows as text, and a new
// Normalize does not start at Per: Each column.
bool TextTokenizerOnTrainingPath(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);

// The dataset a Data Input names (dataset_name, else dataset; "" without).
std::string DatasetNameFromNode(const gui::MLNode& node);

// The bounded, kept sample of a table Data Input's feature columns as
// training reads them (the label, a time-to-event loss's event column, the
// partition column and the columns its roles keep out left out;
// SampleTableColumns, normalize_from_training.h); with no label named, every
// numeric column but those; a table on disk (Parquet) through
// SampleParquetColumns. nullptr when it is not a loaded table (its
// file_category another kind of data), or names a label the table lacks.
// When the steps before the Data Split make the training table, the table a
// run of them made while it is still current (HeldTrainingInputTable,
// held_training_input.h); nullptr when none is held. With read_files false
// (the GUI thread) a table on disk gives only a profile or a sample kept
// before, no file is read. Compile takes it for the training Data Input,
// reading a file only when asked to (GraphCompiler::ReadTableFiles); the new
// Normalize default reads it (TableColumnsOfOneKind) with read_files false.
struct TableColumnSample;
std::shared_ptr<const TableColumnSample> TableColumnSampleOf(const std::vector<gui::MLNode>& nodes,
                                                             const std::vector<gui::NodeLink>& links,
                                                             const gui::MLNode& data_input, bool read_files);

// A Data Input's data kind from its file_category (Unknown without one).
DatasetModality DatasetModalityFromNode(const gui::MLNode& node);

// The Data Split's settings for the training dataset's audio rows: what the
// audio batchers (AudioEpochOrder) and the recordings' table split by, and what
// Compile splits a paired speech set by to check its Train rows (TOFIX251
// 251.13).
inline SampleSplitSettings AudioTrainingSplit(const TrainingConfiguration& config) {
    return {config.train_ratio, config.val_ratio, config.test_ratio, config.stratified,
            static_cast<uint32_t>(config.split_seed), config.dataset_roles.policy.shuffle,
            config.dataset_roles.policy.whole_classes};
}

// How a graph iterates its training data (see GraphCompiler::ReadLoopSettings).
struct GraphLoopSettings {
    int batch_size = TrainingConfiguration{}.batch_size;
    int epochs = TrainingConfiguration{}.epochs;
    bool from_data_loader = false;  // false: the graph has no Data Loader node, these are the defaults
};

class GraphCompiler {
public:
    GraphCompiler() = default;
    // CodeExport needs model semantics and validation, without a device
    // placement report or a local provider fingerprint for a future run.
    enum class Purpose { Training, ModelImport, CodeExport };

    // Whether Compile may read a table kept on disk (Parquet) for the note on
    // its columns' spreads (TableColumnSampleOf). Off by default: a compile on
    // the GUI thread (Compile, Train, the Debugger) uses only a profile or a
    // sample kept before. The canvas's background compile turns it on.
    GraphCompiler& ReadTableFiles(bool read) {
        read_table_files_ = read;
        return *this;
    }

    /**
     * Compile the node graph into a training configuration
     * @param nodes List of nodes from NodeEditor
     * @param links List of links from NodeEditor
     * @return TrainingConfiguration with is_valid flag and error_message if invalid
     */
    TrainingConfiguration Compile(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links,
        bool allow_unloaded_data = false,
        Purpose purpose = Purpose::Training
    );

    /**
     * Validate the graph without full compilation
     * @param nodes List of nodes from NodeEditor
     * @param links List of links from NodeEditor
     * @param error Output error message if invalid
     * @return true if graph is valid for training
     */
    bool ValidateGraph(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links,
        std::string& error
    );

    // The data domain of a preprocessing node the trainer applies itself
    // (Normalize, image transforms, audio features...), or nullopt.
    static std::optional<PreprocessingDomain> GetPreprocessingNodeDomain(gui::NodeType type);

    // Check if node is a model layer (trainable); also read by code export,
    // which refuses a model layer it does not write.
    bool IsModelLayer(gui::NodeType type) const;
    // The batch size and epochs Compile takes for this graph, without
    // compiling it: the values of the Data Loader node Compile reads, else
    // the defaults. A value that is not a number keeps its default (Compile
    // reports it).
    GraphLoopSettings ReadLoopSettings(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links) const;

private:
    // Compile's own work on the graph a run trains: without a Mel to Audio
    // node and the recordings an Audio Augmentation reads.
    TrainingConfiguration CompileRun(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                     bool allow_unloaded_data, Purpose purpose);

    // An RL graph: Environment -> layers -> Policy Head / Value Head -> PPO (rl_graph_compile.cpp)
    TrainingConfiguration CompileReinforcementLearning(const std::vector<gui::MLNode>& nodes,
                                                       const std::vector<gui::NodeLink>& links);

    // Topological sort for execution order
    std::vector<int> TopologicalSort(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links
    );

    // Node lookup helpers
    const gui::MLNode* FindNodeById(int id, const std::vector<gui::MLNode>& nodes) const;

    // Find connected nodes (outgoing edges)
    std::vector<int> GetConnectedNodes(
        int from_node_id,
        const std::vector<gui::NodeLink>& links
    ) const;

    // Find nodes feeding into this node (incoming edges)
    std::vector<int> GetInputNodes(
        int to_node_id,
        const std::vector<gui::NodeLink>& links
    ) const;

    // Find specific node types
    const gui::MLNode* FindLossNode(const std::vector<gui::MLNode>& nodes) const;
    const gui::MLNode* FindOptimizerNode(const std::vector<gui::MLNode>& nodes) const;
    const gui::MLNode* FindOutputNode(const std::vector<gui::MLNode>& nodes) const;

    bool IsTrainableExtensionLayer(const gui::MLNode& node) const;
    // A node of the model (a layer, activation, pooling, normalisation,
    // attention, recurrent, shape or merge op, upsampling, regularisation, or
    // a trainable extension layer), by its registered category: what Labels
    // may not reach, and what makes a paired speech part a model input.
    bool IsModelNode(const gui::MLNode& node) const;

    // Check if node is an activation function
    bool IsActivation(gui::NodeType type) const;

    // Check if node is preprocessing
    bool IsPreprocessing(gui::NodeType type) const;

    // Extract layer parameters from node
    CompiledLayer ExtractLayerConfig(const gui::MLNode& node) const;

    // Extract preprocessing config (table-driven, domain-aware)
    void ExtractPreprocessing(
        const gui::MLNode& node,
        TrainingConfiguration& config
    ) const;

    // Shape inference
    std::vector<size_t> InferOutputShape(
        const CompiledLayer& layer,
        const std::vector<size_t>& input_shape
    ) const;

    // Validation helpers
    bool HasCycle(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links
    ) const;

    bool IsFullyConnected(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links
    ) const;

    // Pin-connectivity checks added 2026-04-17 to make the canvas the
    // source of truth at compile time. Until the architectural
    // TrainingExecutor pin-walking fix lands (tofix.md), the runtime
    // still ignores topology — but at least these checks prevent users
    // from training a graph whose Loss has nothing wired into Targets,
    // or whose Targets pin is wired to a tensor source that never
    // touched a Labels output.
    void ValidateRequiredInputsConnected(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links,
        TrainingConfiguration& config
    ) const;

    void ValidateLossTargetsReachLabels(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links,
        TrainingConfiguration& config
    ) const;

    void ValidateLossPredictionsReachModel(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links,
        TrainingConfiguration& config
    ) const;

    // A paired speech Data Input's parts (TOFIX251 251.13) on the field
    // node's pins (`field_node`, the run's Data Loader, config.field_node_id,
    // 251.13b): each pin bound to a model input, a loss's targets or nothing
    // (config.fields, in pin order; each loss's target part in
    // config.losses, 251.15), and what a run cannot read refused by name: a
    // part the set lacks, durations in Align mode, a loss whose prediction is
    // made from its own target, a padded target into a loss that reads every
    // position, a wired Validation or Test Dataset, a wired speaker with
    // speakers not in Train, an Embedding smaller than the text's vocabulary
    // or the speaker count. Returns the text, durations and
    // speaker pins' sample shapes (the audio pin's comes from its feature
    // node). Nothing for any other source.
    std::map<int, std::vector<size_t>> CompileFieldBinding(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links,
        const gui::MLNode* dataset_node,
        const gui::MLNode* field_node,
        TrainingConfiguration& config
    ) const;

    // A Length Regulator in the shape walk (TOFIX251 251.16): its inputs
    // checked (R1 Durations unwired, R4 Encodings not one vector per
    // character, R5 Encodings or Durations not from the text's rows, R6
    // Predicted not one value per character, R7 its form against the loss
    // that trains the head, W1 Predicted unwired), the part whose frames it
    // makes found from the losses after it (R2 none, R3 two; `layer`'s
    // frames_part). Returns its output's sample shape, [frames, D].
    std::vector<size_t> CompileLengthRegulator(const gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                                               const std::vector<gui::NodeLink>& links,
                                               const std::unordered_map<int, std::vector<size_t>>& pin_shapes,
                                               TrainingConfiguration& config, CompiledLayer& layer) const;

    // A Monotonic Alignment in the shape walk (TOFIX251 251.16a): its Frames
    // from the audio through a feature node (A3), its Means as wide as the
    // Mel bins (A4), a prior loss that trains its Means (A5: a Length
    // Regulator of the same Means by these Durations into a loss on the
    // audio). Returns its output's sample shape, [characters]. (A6, its
    // Durations unread, is checked in Compile over every node: such an
    // aligner is off the training path.)
    std::vector<size_t> CompileMonotonicAlignment(const gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                                                  const std::vector<gui::NodeLink>& links,
                                                  const std::unordered_map<int, std::vector<size_t>>& pin_shapes,
                                                  TrainingConfiguration& config, CompiledLayer& layer) const;

    // The Pitch node of a graph on a pin of sounds (TOFIX251
    // 251.20b): config.audio_preprocessing.pitch, its two outputs as parts
    // "pitch" and "voiced" on the node's own pins, and what a run cannot read
    // refused by name. Its outputs go to a Duration Average only: the one way
    // the recordings' pitch may reach a prediction (one value a character).
    void CompilePitch(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                      const gui::MLNode* field_node, TrainingConfiguration& config) const;

    // A Duration Average in the shape walk (TOFIX251 251.20b): Values from a
    // Pitch node, Weights from its Voiced, the Durations and Predicted of one
    // text, a loss that trains Predicted. Returns its output's sample shape,
    // [characters, 1].
    std::vector<size_t> CompileDurationAverage(const gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                                               const std::vector<gui::NodeLink>& links,
                                               const std::unordered_map<int, std::vector<size_t>>& pin_shapes,
                                               TrainingConfiguration& config) const;

    // Each loss whose Targets are made in the model, by a Monotonic Alignment
    // (TOFIX251 251.16a) or a Duration Average (251.20b):
    // CompiledLoss::target_made_by, target_padded (0
    // after each row's characters); a loss that does not read each row's
    // length (LossReadsTargetLengths) is refused, as one whose prediction is
    // made from that node too (it would learn to copy its target). On a set
    // of named parts, a target made by any other node of the model is refused.
    void BindMadeLossTargets(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                             TrainingConfiguration& config) const;

    // A graph that trains on the sound itself (TOFIX251 251.21d;
    // noise_removal_compile.cpp): the parts of a plain audio set's batch it
    // reads (config.fields: "audio", what the model reads; "sound", for an
    // Apply Mask and the SI-SDR gain; "clean", the target), each loss on the
    // clean clips, and the
    // wires that cannot train refused by name. Returns the sample shapes of
    // the pins the sounds leave by. Nothing for a graph that reads none.
    std::map<int, std::vector<size_t>> CompileSoundParts(const std::vector<gui::MLNode>& nodes,
                                                         const std::vector<gui::NodeLink>& links,
                                                         TrainingConfiguration& config) const;

    // An Apply Mask in the shape walk: its mask made from a Spectrogram's
    // frames, one row a frame and as many values as its frequencies (twice for
    // Complex); that Spectrogram's frames kept with `layer`. Returns the
    // cleaned sound's sample shape, [samples, 1].
    std::vector<size_t> CompileApplyMask(const gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                                         const std::vector<gui::NodeLink>& links,
                                         const std::unordered_map<int, std::vector<size_t>>& pin_shapes,
                                         TrainingConfiguration& config, CompiledLayer& layer) const;

    // What such a run hears and how it is judged, in its finished
    // configuration with the Noise and Rooms recordings: nothing adds noise,
    // Validation and Test hear clean recordings, a loss whose settings or
    // resolutions do not fit the clips, no loss that sees the level.
    void CheckNoiseRemoval(const std::vector<gui::MLNode>& nodes, TrainingConfiguration& config) const;

    // The Data Loader's settings against the data, the model and the random
    // steps of the graph, in the finished configuration
    // (loader_settings_compile.cpp): a column that is not there, classes no row
    // has, copies that would be equal, a setting that does nothing here.
    void CheckLoaderSettings(const std::vector<gui::MLNode>& nodes, TrainingConfiguration& config) const;

    // Two encoders that learn matching pairs (TOFIX222;
    // matching_pairs_compile.cpp). A Paired Embeddings in the shape walk: its
    // settings, and one row of numbers of one size on A and on B. Returns its
    // sample shape, [2, numbers]; empty when it is refused or not known yet.
    std::vector<size_t> CompilePairedEmbeddings(const gui::MLNode& node, const std::vector<gui::NodeLink>& links,
                                                const std::unordered_map<int, std::vector<size_t>>& pin_shapes,
                                                TrainingConfiguration& config) const;

    // What such a run learns from: what feeds the Matching Pairs Loss, whose
    // form it takes, and what else reads the two sides; the part each side is
    // made from and the one that says which rows are the same; the rows of a
    // batch, of the last one and of Validation and Test. A saved model that is
    // opened trains no batch: nothing is said about those.
    void CheckMatchingPairs(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                            const gui::MLNode* dataset_node, Purpose purpose, TrainingConfiguration& config) const;

    // The Mel to Audio nodes (TOFIX251 251.18; mel_to_audio_compile.cpp) of a
    // graph compiled without them into `config`: config.mel_to_audio, and
    // what Speak could not use refused by name. Says which layer Speak hears
    // when it can.
    void CompileMelToAudio(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                           TrainingConfiguration& config) const;

    // A Labels pin may reach a loss's targets or a metric, through data and
    // preprocessing steps; one that reaches a node of the model is refused.
    void ValidateLabelsStayOutOfModel(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links,
        TrainingConfiguration& config
    ) const;

    void ValidateOptimizerReachesLoss(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links,
        TrainingConfiguration& config
    ) const;

    void ValidateRequiredOutputsConnected(
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links,
        TrainingConfiguration& config
    ) const;

    bool read_table_files_ = false;
};

} // namespace cyxwiz
