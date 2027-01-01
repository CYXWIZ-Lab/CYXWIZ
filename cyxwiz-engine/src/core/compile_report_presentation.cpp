#include "compile_report_presentation.h"

#include "compiled_node_presentation.h"
#include "normalize_statistics.h"
#include "run_notes.h"

#include <cyxwiz/error_codes.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string_view>

namespace cyxwiz::compile_report {

namespace {

std::string Number(double value, int decimals) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.*f", decimals, value);
    return text;
}

// 0.8 -> "0.8", 0.001 -> "0.001", 1e-05 -> "1e-05".
std::string Short(double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%g", value);
    return text;
}

std::string Shape(const std::vector<size_t>& shape) {
    std::string text;
    for (size_t i = 0; i < shape.size(); ++i) text += (i ? " x " : "") + std::to_string(shape[i]);
    return text;
}

Tone LevelTone(IssueLevel level) {
    switch (level) {
        case IssueLevel::Error: return Tone::Error;
        case IssueLevel::Warning: return Tone::Warning;
        case IssueLevel::Info: return Tone::Info;
    }
    return Tone::Info;
}

int LevelRank(IssueLevel level) {
    return level == IssueLevel::Error ? 0 : level == IssueLevel::Warning ? 1 : 2;
}

const char* LevelWord(IssueLevel level) {
    return level == IssueLevel::Error ? "Error" : level == IssueLevel::Warning ? "Warning" : "Note";
}

bool StartsWith(const std::string& text, const char* prefix) {
    return text.rfind(prefix, 0) == 0;
}

std::string RunsOn(const std::string& status) {
    if (status == BackendPlacementStatus::Gpu) return "GPU";
    if (status == BackendPlacementStatus::Cpu) return "CPU";
    if (status == BackendPlacementStatus::Mixed) return "GPU and CPU";
    if (status == BackendPlacementStatus::Risk) return "At risk";
    if (status == BackendPlacementStatus::Unsupported) return "Unsupported";
    return "Unknown";
}

Tone RunsOnTone(const std::string& status) {
    if (status == BackendPlacementStatus::Gpu) return Tone::Ok;
    if (status == BackendPlacementStatus::Unsupported) return Tone::Error;
    if (status == BackendPlacementStatus::Unknown) return Tone::Neutral;
    return Tone::Warning;  // CPU, mixed, at risk: worth a look
}

// The engine a layer runs on, in words: "ArrayFire", "NVIDIA provider". A
// provider's id stays in the row's details (Expected backend, Expected path).
std::string Engine(const BackendPlacementEntry& p) {
    const std::string& expected = p.expected_backend;
    static constexpr std::string_view kProvider = "native provider ";
    if (expected.rfind(kProvider, 0) == 0) {
        // "the NVIDIA provider" -> "NVIDIA provider"; a plugin's: "Provider <id>"
        std::string name = ComputeProviderDisplayName(expected.substr(kProvider.size()));
        if (name.rfind("the ", 0) == 0) name.erase(0, 4);
        if (!name.empty() && name[0] >= 'a' && name[0] <= 'z') name[0] = static_cast<char>(name[0] - 'a' + 'A');
        return name;
    }
    if (expected.find("ArrayFire") != std::string::npos) return "ArrayFire";
    if (expected == BackendPlacementStatus::Unknown || expected.empty()) return "";
    return expected;
}

std::string Why(const BackendPlacementEntry& p) {
    using namespace BackendPlacementReason;
    std::string why;
    if (p.reason_code == ArrayFireTensorOpCapable) why = "ArrayFire tensor operations on the selected device.";
    else if (p.reason_code == GraphRuntimeArrayFire) why = "An ArrayFire graph operation on the selected device.";
    else if (p.reason_code == NativeProviderSelected)
        // True under every policy: Compile does not know which the run will use
        why = "A native provider is installed and selected. If the provider fails, a Compatibility run continues on "
              "ArrayFire and a Strict or Strict + path run stops.";
    else if (p.reason_code == BackendCapabilityUnclassified) why = "No placement rule exists for this layer yet.";
    else if (p.reason_code == TimeDistributedSequenceWrapper)
        why = "Runs inside a time-distributed wrapper on the sequence path.";
    else if (p.reason_code == UnsupportedSequentialModelLayer) why = "The sequential model does not support this layer.";
    else why = p.explanation;
    // The layer asked for a native provider and none serves the device: the
    // actual path is ArrayFire, with the reason and what to do
    if (!p.missing_provider.empty() && why.find(p.missing_provider) == std::string::npos)
        why += (why.empty() ? "" : " ") + ("No native provider runs it: " + p.missing_provider);
    if (p.NeedsUserAttention() && !p.suggested_action.empty() && p.suggested_action != "No action needed.")
        why += (why.empty() ? "" : " ") + p.suggested_action;
    // The registry of record expects a provider here and the layer is placed
    // on something else: what each policy does about it
    if (IsProviderComputePath(p.expected_path) && !p.planned_path.empty() && p.planned_path != p.expected_path) {
        why += (why.empty() ? "" : " ") +
               ("The expected path on this device is " + ComputeProviderDisplayName(p.expected_path));
        why += p.expected_path_status == "shipped"
                   ? ": a Compatibility or Strict run goes on on ArrayFire, and a Strict + path run is refused."
                   : " (experimental: no policy requires it).";
    }
    return why;
}

std::vector<std::pair<std::string, std::string>> PlacementDetails(const BackendPlacementEntry& p) {
    std::vector<std::pair<std::string, std::string>> d;
    const auto add = [&](const char* key, const std::string& value) {
        if (!value.empty()) d.emplace_back(key, value);
    };
    add("Node type", p.node_type);
    add("Expected backend", p.expected_backend);
    add("Fallback", p.fallback_backend);
    add("Status", p.status);
    add("Reason code", p.reason_code);
    add("Explanation", p.explanation);
    add("Suggested action", p.suggested_action);
    add("Execution mode", p.declared_execution_mode);
    // The compute path standard: expected (the registry of record), planned, and why they differ
    add("Operation family", p.compute_family);
    if (!p.expected_path.empty())
        add("Expected path", p.expected_path + (p.expected_path_status.empty() ? "" : " (" + p.expected_path_status + ")"));
    if (!p.compute_family.empty()) add("Planned path", p.planned_path.empty() ? "decided at run time" : p.planned_path);
    add("Path reason", p.path_reason);
    add("Path detail", p.path_detail);
    add("Physical device", p.physical_device);
    add("Runtime device", p.runtime_device);
    add("Observed device", p.observation_device);
    add("Observed dtype", p.observation_dtype);
    add("Probe outcome", p.observation_probe_outcome);
    add("Probe scope", p.observation_probe_scope);
    return d;
}

std::string Title(Mode mode, const std::string& graph) {
    const std::string suffix = graph.empty() ? std::string() : ": " + graph;
    switch (mode) {
        case Mode::Compile: return "Compile" + suffix;
        case Mode::TrainBlocked: return "Cannot start training" + suffix;
        case Mode::DebugBlocked: return "Cannot run Local Debug" + suffix;
        case Mode::CheckpointBlocked: return "Cannot load the checkpoint" + suffix;
    }
    return "Compile" + suffix;
}

// A row for each setting of loader_settings.h that is on.
void AddLoaderRows(const LoaderSettings& s, ConfigGroup& group) {
    const auto add = [&group](const char* what, std::string value) { group.rows.emplace_back(what, std::move(value)); };
    const auto count = [](int n, const char* one, const char* many) { return Count(static_cast<size_t>(n), one, many); };
    if (std::string note = TryRunNote(s); !note.empty()) add("Rows used", std::move(note));
    if (s.batches_per_epoch > 0) add("Batches an epoch", std::to_string(s.batches_per_epoch));
    if (s.batch_by == LoaderSettings::CountBy::Length)
        add("A batch holds", "a length of " + Short(s.batch_length) + ", filler included, and never more rows than the batch size");
    if (s.similar_lengths) add("Similar lengths", "rows of about the same length share a batch");
    if (s.rows_per_class > 0) add("Rows per class", std::to_string(s.rows_per_class) + " in every batch");
    if (s.views_per_row > 1) add("Views of a row", std::to_string(s.views_per_row) + " in the same batch, each changed by the random steps");
    if (!s.weight_column.empty()) add("Weight column", s.weight_column + " (how often a row is drawn)");
    if (s.validation_batch_size > 0) add("Batches to validate", "batch size " + std::to_string(s.validation_batch_size));
    if (s.stop_after_steps > 0) add("Stop after steps", count(s.stop_after_steps, "optimizer step", "optimizer steps"));
    if (s.stop_after_minutes > 0) add("Stop after minutes", count(s.stop_after_minutes, "minute", "minutes") + " of training");
}

std::string BackingText(const ConfigFacts& c) {
    switch (c.backing) {
        case Backing::InMemoryArrow:
            return "in memory (Arrow), " + Number(c.backing_megabytes, 1) + " MB, " + FormatCompiledCount(c.rows) +
                   " rows";
        case Backing::DiskParquet:
            return "on disk (Parquet), " + Number(c.backing_megabytes, 1) + " MB, " + FormatCompiledCount(c.rows) +
                   " rows in " + FormatCompiledCount(c.row_groups) + " row groups";
        case Backing::OtherLoaded:
            return c.backing_label + (c.rows >= 0 ? ", " + FormatCompiledCount(c.rows) + " samples" : std::string());
        case Backing::NotLoaded: return "not loaded yet (Apply the Data Input, or Train loads it)";
        case Backing::Unknown: break;
    }
    return "";
}

void AddConfig(Report& r, const ConfigFacts& c) {
    r.tiles.push_back({std::to_string(c.layers), c.layers == 1 ? "layer" : "layers"});
    r.tiles.push_back({c.input_shape.empty() ? std::to_string(c.input_size) : Shape(c.input_shape), "input per sample"});
    r.tiles.push_back({std::to_string(c.output_size), "outputs"});
    if (c.parameters >= 0) {
        const auto count = static_cast<uint64_t>(c.parameters);
        const std::string bytes = count <= (std::numeric_limits<uint64_t>::max)() / 4
                                      ? FormatCompiledBytes(count * 4) : "float32 size out of range";
        r.tiles.push_back({FormatParameterCount(count), "parameters, " + bytes});
    }
    const ModelMemoryEstimate& m = c.memory;
    const bool too_large = m.available && m.device_memory_bytes > 0 && m.total_bytes > m.device_memory_bytes;
    if (m.available)
        r.tiles.push_back({"about " + FormatCompiledBytes(m.total_bytes),
                           too_large ? "per training step: more than the device has"
                                     : "per training step, batch " + std::to_string(m.batch_size)});

    ConfigGroup data{"Data", {}};
    data.rows.emplace_back("Dataset", c.dataset.empty() ? "not set in the Data Input" : c.dataset);
    if (const std::string backing = BackingText(c); !backing.empty()) data.rows.emplace_back("Where", backing);
    data.rows.emplace_back("Split", "train " + Short(c.train_ratio) + ", validation " + Short(c.val_ratio) + ", test " +
                                        Short(c.test_ratio) +
                                        (c.has_split ? (c.split_node.empty() ? std::string(" (from the Data Split)")
                                                                             : " (from " + c.split_node + ")")
                                                     : std::string(" (default: the graph has no Data Split)")));
    data.rows.emplace_back("Split order",
                           c.split_in_time_order
                               ? std::string("in time order")
                               : c.split_shuffled ? "shuffled, seed " + std::to_string(c.split_seed)
                                                  : std::string("in file order (the Data Split's Shuffle is off)"));
    r.config.push_back(std::move(data));

    ConfigGroup loop{c.has_loader ? (c.loader_node.empty() ? std::string("Training loop (from the Data Loader)")
                                                           : "Training loop (from " + c.loader_node + ")")
                                  : std::string("Training loop (defaults: the graph has no Data Loader)"),
                     {}};
    loop.rows.emplace_back("Batches", "batch size " + std::to_string(c.batch_size) + ", " +
                                          (c.shuffle ? "shuffled" : "in order") + ", " +
                                          (c.drop_last ? "drop the last short batch" : "keep the last short batch"));
    loop.rows.emplace_back("Epochs", std::to_string(c.epochs) + ", validation every " +
                                         Count(static_cast<size_t>(std::max(1, c.validation_freq)), "epoch", "epochs") +
                                         " (the last epoch always validates)");
    loop.rows.emplace_back("Metrics", "every " + Count(static_cast<size_t>(std::max(0, c.log_interval)), "batch", "batches"));
    if (c.num_workers > 0)
        loop.rows.emplace_back("Workers", std::to_string(c.num_workers) + " (threads: a table's rows each batch, files once when prepared)");
    if (c.prefetch_factor > 0)
        loop.rows.emplace_back("Prefetch", std::to_string(c.prefetch_factor) +
                                               " (batches made ahead of the model)");
    loop.rows.emplace_back("Seed", std::to_string(c.seed) + " (batch order, class balancing and augmentation each epoch)");
    loop.rows.emplace_back("Gradient accumulation", std::to_string(c.grad_accum_steps) +
                                                        (c.grad_accum_steps == 1 ? " (an optimizer step every backward pass)"
                                                                                 : " backward passes per optimizer step"));
    AddLoaderRows(c.loader, loop);
    r.config.push_back(std::move(loop));

    ConfigGroup learning{"Learning", {}};
    learning.rows.emplace_back("Loss", c.loss);
    learning.rows.emplace_back("Optimizer", c.optimizer + ", learning rate " + Short(c.learning_rate));
    if (c.normalize && c.norm_at_run) {
        const char* measured = c.norm_per_channel
                                   ? "from the training rows, each channel, measured when the run starts"
                               : c.norm_per_column ? "from the training rows, each column, measured when the run starts"
                                                   : "from the training rows, measured when the run starts";
        learning.rows.emplace_back("Normalize", measured);
    } else if (c.normalize && !c.norm_channel_mean.empty()) {
        learning.rows.emplace_back("Normalize", ChannelSummary(c.norm_imagenet ? "ImageNet" : "per channel",
                                                               c.norm_channel_mean, c.norm_channel_std));
    } else if (c.normalize) {
        learning.rows.emplace_back("Normalize", "mean " + Short(c.norm_mean) + ", std " + Short(c.norm_std));
    }
    if (c.one_hot) learning.rows.emplace_back("Labels", "one-hot, " + Count(static_cast<size_t>(c.num_classes), "class", "classes"));
    r.config.push_back(std::move(learning));

    if (m.available) {
        ConfigGroup memory{"Memory of a training step (estimate)", {}};
        memory.rows.emplace_back("Weights", FormatCompiledBytes(m.parameter_bytes) + " (" +
                                                FormatParameterCount(m.trained_elements) +
                                                " parameters)");
        memory.rows.emplace_back("Gradients", FormatCompiledBytes(m.gradient_bytes) +
                                                  (m.gradient_bytes > m.parameter_bytes
                                                       ? " (one per parameter; frozen layers keep theirs too)"
                                                       : " (one per parameter)"));
        memory.rows.emplace_back("Optimizer state",
                                 m.optimizer_tensors_per_parameter == 0
                                     ? std::string("none (") + c.optimizer + " keeps nothing per parameter)"
                                     : FormatCompiledBytes(m.optimizer_bytes) + " (" + c.optimizer + " keeps " +
                                           std::to_string(m.optimizer_tensors_per_parameter) + " per parameter)");
        if (m.state_elements > 0)
            memory.rows.emplace_back("Kept state", FormatCompiledBytes(m.state_bytes) +
                                                       " (kept but not trained: frozen layers and BatchNorm running statistics)");
        memory.rows.emplace_back("Activations", FormatCompiledBytes(m.activation_bytes) + " (batch " +
                                                    std::to_string(m.batch_size) +
                                                    ": each layer's output and what it keeps for the backward pass" +
                                                    (m.batches_ahead > 0 ? "; with the inputs of " +
                                                                               Count(static_cast<size_t>(m.batches_ahead),
                                                                                     "batch", "batches") + " made ahead"
                                                                         : std::string()) +
                                                    ")");
        std::string total = "about " + FormatCompiledBytes(m.total_bytes) + " at the peak, " +
                            (m.PeaksInOptimizerStep() ? "the optimizer step, which adds "
                                                      : "the backward pass, which adds ") +
                            FormatCompiledBytes((std::max)(m.backward_bytes, m.optimizer_step_bytes)) +
                            " to the above; the device runtime and the training data come on top";
        for (size_t i = 0; i < m.not_counted.size(); ++i)
            total += (i == 0 ? ". Not counted, their size is not known: " : ", ") + m.not_counted[i];
        memory.rows.emplace_back("Total", std::move(total));
        if (m.device_memory_bytes > 0) {
            const double share = static_cast<double>(m.total_bytes) / static_cast<double>(m.device_memory_bytes);
            memory.rows.emplace_back(
                "Device", m.device_name + ", " + FormatCompiledBytes(m.device_memory_bytes) + ": the estimate is " +
                              Number(share * 100.0, share < 0.1 ? 1 : 0) + "% of it" +
                              (too_large ? ". Lower the batch size or the input size, or train on a larger device"
                                         : ""));
        }
        r.config.push_back(std::move(memory));
    }
}

std::string CopyText(const Report& r) {
    std::ostringstream out;
    out << r.title << "\n" << r.verdict << "\n";
    if (!r.subtitle.empty()) out << r.subtitle << "\n";
    if (!r.missing_values.empty()) {
        out << "\nMissing values\n";
        for (const auto& card : r.missing_values)
            for (const auto& line : card.copy_lines) out << "  " << line << "\n";
    }
    out << "\nFindings\n";
    if (r.findings.empty()) out << "  none\n";
    for (const auto& f : r.findings) {
        out << "  " << LevelWord(f.level) << ": " << (f.node_name.empty() ? std::string() : f.node_name + ": ")
            << f.message << (f.code.empty() ? std::string() : " [" + f.code + "]") << "\n";
    }
    if (!r.placements.empty()) {
        out << "\nWhere each layer runs\n";
        if (!r.placement_sentence.empty()) out << "  " << r.placement_sentence << "\n";
        for (const auto& p : r.placements)
            out << "  " << p.layer << ": " << p.runs_on << (p.engine.empty() ? std::string() : " (" + p.engine + ")")
                << ". " << p.why << "\n";
    }
    if (!r.config.empty()) {
        out << "\nConfiguration\n";
        for (const auto& t : r.tiles) out << "  " << t.value << " " << t.label << "\n";
        for (const auto& g : r.config) {
            out << "  " << g.title << "\n";
            for (const auto& [key, value] : g.rows) out << "    " << key << ": " << value << "\n";
        }
    }
    return out.str();
}

}  // namespace

std::string Count(size_t n, const char* one, const char* many) {
    return FormatCompiledCount(static_cast<long long>(n)) + " " + (n == 1 ? one : many);
}

Report BuildReport(const Input& in) {
    Report r;
    r.title = Title(in.mode, in.graph_name);

    for (const auto& issue : in.issues) {
        if (issue.level == IssueLevel::Error) ++r.errors;
        else if (issue.level == IssueLevel::Warning) ++r.warnings;
        else ++r.notes;
        Finding f;
        f.level = issue.level;
        f.tone = LevelTone(issue.level);
        f.node_id = issue.node_id;
        f.node_name = issue.node_name;
        f.message = issue.message;
        f.code = issue.error_code == errors::Compiler::GenericIssue ? std::string() : issue.error_code;
        f.open_dialog = issue.node_id >= 0 && (issue.error_code == errors::Compiler::DataNotLoaded ||
                                               StartsWith(issue.message, "Could not load the data before training"));
        f.open_data_studio = issue.error_code == errors::Compiler::DataCheckSuggested;
        if (issue.node_id >= 0) {
            if (issue.error_code == errors::Compiler::TextNotTokenized) f.add_node = AddNodeFix::TextTokenizer;
            else if (issue.error_code == errors::Compiler::ImageNotResized) f.add_node = AddNodeFix::Resize;
            else if (issue.error_code == errors::Compiler::AudioFeaturesMissing) f.add_node = AddNodeFix::AudioFeatures;
        }
        r.findings.push_back(std::move(f));
    }
    std::stable_sort(r.findings.begin(), r.findings.end(),
                     [](const Finding& a, const Finding& b) { return LevelRank(a.level) < LevelRank(b.level); });
    r.ready = in.compiled_ok && r.errors == 0 && in.stop_reason.empty();

    switch (in.mode) {
        case Mode::Compile:
            if (r.ready) {
                r.verdict = r.warnings == 0 ? "Ready to train"
                                            : "Ready to train, with " + Count(r.warnings, "warning", "warnings");
                r.verdict_tone = r.warnings == 0 ? Tone::Ok : Tone::Warning;
            } else {
                r.verdict = "Not ready to train: " + Count(std::max<size_t>(r.errors, 1), "error", "errors");
                r.verdict_tone = Tone::Error;
            }
            break;
        case Mode::TrainBlocked:
            r.verdict = "Training did not start: " +
                        (in.stop_reason.empty() ? std::string("fix the errors below") : in.stop_reason);
            r.verdict_tone = Tone::Error;
            r.subtitle = "Nothing was trained and nothing changed in the graph.";
            break;
        case Mode::DebugBlocked:
            r.verdict = "Local Debug did not run: " +
                        (in.stop_reason.empty() ? std::string("fix the errors below") : in.stop_reason);
            r.verdict_tone = Tone::Error;
            break;
        case Mode::CheckpointBlocked:
            r.verdict = "The checkpoint was not loaded: " +
                        (in.stop_reason.empty() ? std::string("the open graph must compile first") : in.stop_reason);
            r.verdict_tone = Tone::Error;
            r.subtitle = "Open the graph the checkpoint was trained with, fix what is listed below, then load it again.";
            break;
    }

    r.chips.push_back({Count(r.errors, "error", "errors"), r.errors ? Tone::Error : Tone::Neutral});
    r.chips.push_back({Count(r.warnings, "warning", "warnings"), r.warnings ? Tone::Warning : Tone::Neutral});
    r.chips.push_back({Count(r.notes, "note", "notes"), r.notes ? Tone::Info : Tone::Neutral});

    // Where each layer runs.
    size_t gpu = 0, cpu = 0, mixed = 0, risk = 0, unsupported = 0, unknown = 0;
    std::string device;
    for (const auto& p : in.placements) {
        if (p.status == BackendPlacementStatus::Gpu) ++gpu;
        else if (p.status == BackendPlacementStatus::Cpu) ++cpu;
        else if (p.status == BackendPlacementStatus::Mixed) ++mixed;
        else if (p.status == BackendPlacementStatus::Risk) ++risk;
        else if (p.status == BackendPlacementStatus::Unsupported) ++unsupported;
        else ++unknown;
        if (device.empty()) device = p.observation_device;
        PlacementRow row;
        row.node_id = p.node_id;
        row.layer = p.node_name.empty() ? p.node_type : p.node_name;
        row.runs_on = RunsOn(p.status);
        row.tone = RunsOnTone(p.status);
        row.engine = Engine(p);
        row.why = Why(p);
        row.attention = p.NeedsUserAttention();
        row.details = PlacementDetails(p);
        r.placements.push_back(std::move(row));
    }
    std::stable_sort(r.placements.begin(), r.placements.end(),
                     [](const PlacementRow& a, const PlacementRow& b) { return a.attention && !b.attention; });
    if (!in.placements.empty()) {
        const size_t total = in.placements.size();
        const std::string on_device = device.empty() ? std::string() : " (" + device + ")";
        if (gpu == total) {
            r.placement_sentence = (total == 1 ? std::string("The layer runs") : "All " + std::to_string(total) + " layers run") +
                                   " on the GPU" + on_device + ". None falls back to the CPU.";
        } else {
            r.placement_sentence = std::to_string(gpu) + " of " + Count(total, "layer", "layers") + " run on the GPU" +
                                   on_device + "; the others are listed first with what to do.";
        }
        r.placement_chips = {{"GPU " + std::to_string(gpu), gpu ? Tone::Ok : Tone::Neutral},
                             {"CPU " + std::to_string(cpu), cpu ? Tone::Warning : Tone::Neutral},
                             {"Mixed " + std::to_string(mixed), mixed ? Tone::Warning : Tone::Neutral},
                             {"At risk " + std::to_string(risk), risk ? Tone::Warning : Tone::Neutral},
                             {"Unsupported " + std::to_string(unsupported), unsupported ? Tone::Error : Tone::Neutral},
                             {"Unknown " + std::to_string(unknown), Tone::Neutral}};
        r.chips.push_back({gpu == total ? Count(total, "layer on the GPU", "layers on the GPU")
                                        : std::to_string(gpu) + " of " + Count(total, "layer", "layers") + " on the GPU",
                           gpu == total ? Tone::Ok : Tone::Warning});
    }

    if (in.has_config) AddConfig(r, in.config);
    r.offer_train = in.mode == Mode::Compile && r.ready;

    // Missing values (the one-click fix, decision M-1): the cards replace the
    // verdict; each open card is an error.
    if (in.mode == Mode::TrainBlocked && !in.missing_values.empty()) {
        r.missing_values = in.missing_values;
        bool resolved = true;
        size_t columns = 0, open_cards = 0;
        for (const auto& card : r.missing_values) {
            columns += card.open_columns;
            r.missing_value_groups += missing_values_fix::GroupCount(card);
            if (card.resolved) continue;
            resolved = false;
            ++open_cards;
            if (card.fix_all_steps.empty())
                r.fix_and_train_blocked = "The missing values of " + card.input_name +
                                          " cannot be fixed with a step here: fix them in its file.";
        }
        r.errors += open_cards;
        r.chips.front() = {Count(r.errors, "error", "errors"), r.errors ? Tone::Error : Tone::Neutral};
        if (resolved) {
            r.verdict = r.missing_values.size() == 1 ? r.missing_values.front().resolved_verdict
                                                     : "Fixed: every input's missing values have their steps";
            r.verdict_tone = Tone::Ok;
            r.subtitle = r.missing_values.front().resolved_subtitle;
            r.offer_train = r.errors == 0;
        } else {
            r.verdict = r.missing_values.size() == 1
                            ? r.missing_values.front().verdict
                            : "Training did not start: " + Count(columns, "column has", "columns have") +
                                  " missing values";
            r.verdict_tone = Tone::Error;
            r.subtitle = r.missing_values.front().subtitle;
            r.offer_fix_and_train = true;
        }
    }
    r.copy_text = CopyText(r);
    return r;
}

MemoryRiskView BuildMemoryRiskView(const MemoryRiskInput& in) {
    MemoryRiskView v;
    const bool risky = in.risk == "risky";
    const std::string step = in.node_name.empty() ? std::string("this step") : "\"" + in.node_name + "\"";
    v.title = "Memory risk before training";
    v.verdict = risky ? "Preparing " + step + " may use most of the free memory"
                      : "Preparing " + step + " needs a large share of the free memory";
    v.tone = risky ? Tone::Error : Tone::Warning;
    v.subtitle = "Nothing has started yet.";
    if (!in.node_name.empty())
        v.rows.emplace_back("Step", in.node_name + (in.node_id >= 0 ? " (node " + std::to_string(in.node_id) + ")" : ""));
    v.rows.emplace_back("Estimate", "about " + FormatCompiledBytes(in.estimated_bytes));
    if (in.available_bytes) v.rows.emplace_back("Free memory now", FormatCompiledBytes(in.available_bytes));
    if (in.budget_bytes) v.rows.emplace_back("Safe budget", FormatCompiledBytes(in.budget_bytes));
    v.rows.emplace_back("Risk", risky ? "Risky: close to the free memory" : "Warning: above the warning line");
    v.estimate_share = in.available_bytes
                           ? std::min(1.0, static_cast<double>(in.estimated_bytes) / static_cast<double>(in.available_bytes))
                           : 0.0;
    v.advice = "Continuing may make Windows page to disk and slow everything down. A disk-backed Data Input (Memory tab) "
               "avoids it.";
    v.detail = in.detail;
    return v;
}

}  // namespace cyxwiz::compile_report
