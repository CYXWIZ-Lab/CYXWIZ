// The Python code a graph exports to (TOFIX228 1.5a, moved out of the Node
// Editor): see code_export.h.
#include "code_export_checked.h"
#include "csv_classifier_export.h"
#include "dense_optimizer_node.h"
#include "sequence_classifier_export.h"
#include "bert_classifier_export.h"

#include "activation_codegen_contract.h"
#include "prelu_configuration.h"
#include "audio_features.h"
#include "backend_placement_capabilities.h"
#include "data_types.h"
#include "extension_node_metadata.h"
#include "global_pool_statistics.h"
#include "graph_compiler.h"
#include "graph_compiler_dataset_hooks.h"
#include "graph_node_factory.h"
#include "graph_topology_utils.h"
#include "loader_settings_export.h"
#include "loss_node_types.h"
#include "loss_ignore_index.h"
#include "matching_pairs.h"
#include "media_row_filter.h"
#include "model_builder.h"
#include "node_metadata_registry.h"
#include "noise_removal.h"
#include "normalize_divisor.h"
#include "pipeline_runtime_capabilities.h"
#include "recurrent_configuration_policy.h"
#include "rl/engine_terms.h"
#include "rl_graph_compile.h"
#include "sequence_conv_section.h"
#include "sequence_length_readers.h"
#include "speaker_layers.h"
#include "sequence_paths.h"
#include "spatial_layer_shapes.h"
#include "tensor_index_select.h"
#include "transformer_configuration_policy.h"

#include <cyxwiz/layers/paired_embeddings.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cyxwiz {

using namespace gui;
using backend_placement::IsRecurrentLayer;

std::string LocalClockText(const char* format) {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char text[64] = {};
    std::strftime(text, sizeof(text), format, &local);
    return text;
}

namespace {

// A node type as the Node Browser names it ("Avg Pool 2D"), for refusals.
std::string NodeTypeLabel(NodeType type) {
    auto& registry = NodeMetadataRegistry::Instance();
    if (!registry.IsInitialized()) registry.Initialize();
    const auto* metadata = registry.GetMetadata(type);
    return metadata ? metadata->name : "these";
}

std::string TrimCopy(const std::string& value) {
    auto begin = std::find_if_not(value.begin(), value.end(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    });
    auto end = std::find_if_not(value.rbegin(), value.rend(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    }).base();

    if (begin >= end) {
        return "";
    }
    return std::string(begin, end);
}

std::string CsvToPythonListLiteral(const std::string& csv, const std::string& fallback) {
    std::stringstream ss(csv.empty() ? fallback : csv);
    std::string item;
    std::vector<std::string> values;

    while (std::getline(ss, item, ',')) {
        std::erase_if(item, [](char c) { return c == '[' || c == ']'; });  // the Engine reads "[64, 3]" too
        item = TrimCopy(item);
        if (!item.empty()) {
            values.push_back(item);
        }
    }

    if (values.empty()) {
        return "[" + fallback + "]";
    }

    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) out += ", ";
        out += values[i];
    }
    out += "]";
    return out;
}

std::string GetParamOrDefault(const MLNode& node, const std::string& key, const std::string& fallback) {
    auto it = node.parameters.find(key);
    if (it == node.parameters.end() || TrimCopy(it->second).empty()) {
        return fallback;
    }
    return TrimCopy(it->second);
}

std::string GetParamOrAliases(const MLNode& node,
                              std::initializer_list<const char*> keys,
                              const std::string& fallback) {
    for (const char* key : keys) {
        const auto it = node.parameters.find(key);
        if (it != node.parameters.end() && !TrimCopy(it->second).empty()) {
            return TrimCopy(it->second);
        }
    }
    return fallback;
}

std::string PythonBoolLiteral(const std::string& value) {
    std::string lower = TrimCopy(value);
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return (lower == "true" || lower == "1" || lower == "yes") ? "True" : "False";
}

std::string BlockedCodegenScript(
    const char* framework,
    const std::string& error) {
    std::string escaped_error;
    escaped_error.reserve(error.size());
    for (const char character : error) {
        switch (character) {
            case '\\': escaped_error += "\\\\"; break;
            case '\'': escaped_error += "\\\'"; break;
            case '\n': escaped_error += "\\n"; break;
            case '\r': escaped_error += "\\r"; break;
            case '\t': escaped_error += "\\t"; break;
            default: escaped_error += character; break;
        }
    }
    return std::string("# ") + framework +
        " export is blocked by Studio contract validation.\n"
        "raise ValueError('" + escaped_error + "')\n";
}

// The Engine hands the next layer the final step of a recurrent layer unless
// it returns sequences (return_sequences, false by default): the last step of
// one direction; of a bidirectional layer the forward direction at the last
// step joined with the reverse direction at the first (TOFIX242 2.5e).
// A packed layer's last step is each row's last real one (h_n).
std::string RecurrentLastStepLine(const MLNode& node, bool packed) {
    if (PythonBoolLiteral(GetParamOrDefault(node, "return_sequences", "false")) == "True") return {};
    if (PythonBoolLiteral(GetParamOrDefault(node, "bidirectional", "false")) == "True")
        return "        x = torch.cat([h_n[-2], h_n[-1]], dim=1)  # return_sequences=false: forward after the last "
               "step, reverse after the first\n";
    if (packed) return "        x = h_n[-1]  # return_sequences=false: each row's last real step\n";
    return "        x = x[:, -1, :]  # return_sequences=false: the last time step\n";
}

// `layer` (an LSTM, GRU or RNN module) run on x.
std::string RecurrentCallLine(const MLNode& node, const std::string& layer) {
    return std::string(node.type == NodeType::LSTM ? "        x, (h_n, c_n) = " : "        x, h_n = ") + layer + "(x)\n";
}

// A recurrent layer that reads the rows' lengths: the padded rows packed
// around it (each row runs its own steps; 0 past its length after).
// `lengths` and `steps` name the input's lengths and its steps (a named
// input's own, TOFIX251 251.13).
std::string PackedRecurrentLines(const std::string& call, const std::string& lengths = "lengths",
                                 const std::string& steps = "steps") {
    return "        x = nn.utils.rnn.pack_padded_sequence(x, " + lengths +
           ", batch_first=True, enforce_sorted=False)\n" + call +
           "        x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True, total_length=" + steps + ")\n";
}

// A simple RNN's activation as the frameworks spell it ('tanh' or 'relu');
// the node may say "Tanh".
std::string RecurrentNonlinearity(const MLNode& node) { return RnnNonlinearity(node.parameters); }

std::string PyNumber(double value) {
    char text[40];
    std::snprintf(text, sizeof(text), "%.7g", value);  // the settings are floats
    return text;
}

// The example loop's criterion: its setup line and its call's arguments.
struct PyTorchCriterion {
    std::string setup;
    std::string arguments = "output, target";
    bool takes_lengths = false;  // called with each row's length: criterion(output, target, lengths)
    std::string each_epoch;  // a line at the start of each epoch, "" for none
};

// Read the graph's Float32 settings through the same resolver as the trainer.
// The standalone module also supports per-position values, but the graph's
// training loop calls backward on a scalar.
std::string FocalCriterionSetup(const MLNode& node) {
    TrainingConfiguration config;
    config.loss_type = NodeType::FocalLoss;
    config.loss_params = node.parameters;
    const auto settings = ResolveLossConfiguration(config);
    if (settings.reduction == Reduction::None)
        throw std::invalid_argument("Focal Loss training requires reduction mean or sum");
    return "    criterion = FocalLoss(alpha=" + ActivationCodegenFloat(settings.alpha.value()) +
           ", gamma=" + ActivationCodegenFloat(settings.gamma.value()) + ", reduction='" +
           (settings.reduction == Reduction::Sum ? "sum" : "mean") + "')\n";
}

// per_token: the model ends in a per-token head (TimeDistributed), its output
// [batch, seq, classes] against [batch, seq] targets; the loss is over every
// token, so both are flattened (torch's class axis is the last one then).
// masked: a padded target (TOFIX251 251.14), so a regression criterion gives
// a value per element (reduction='none') and masked_loss reduces it.
// from_layer: what the loss takes from the layer it reads: an Angular Margin
// Loss its Cosine Dense's scale, a Matching Pairs Loss its Paired Embeddings'
// form.
// sample_rate: the recordings', for a loss whose windows are in milliseconds; 0
// when it is not known.
PyTorchCriterion PyTorchCriterionFor(const MLNode* node, bool per_token, bool masked,
                                     const std::string& from_layer = {}, int sample_rate = 0) {
    PyTorchCriterion out;
    const std::string token_arguments = "output.flatten(0, -2), target.flatten()";
    if (!node) {
        out.setup = "    criterion = nn.CrossEntropyLoss()  # no loss node in the graph\n";
        return out;
    }
    const std::string reduction =
        "reduction='" + (masked ? std::string("none") : GetParamOrDefault(*node, "reduction", "mean")) + "'";
    // Regression losses compare like shapes: a [batch, 1] output with a
    // [batch] target would broadcast to [batch, batch].
    const std::string regression = "output, target.view_as(output)";
    const auto ignore_index = [&] {
        const auto it = node->parameters.find("ignore_index");
        return std::to_string(it == node->parameters.end() || it->second.empty() ? -100
                                                                                : ParseLossIgnoreIndex(it->second));
    };
    switch (node->type) {
        case NodeType::CrossEntropyLoss: {
            out.setup = "    criterion = nn.CrossEntropyLoss(" + reduction + ", ignore_index=" +
                        ignore_index() + ", label_smoothing=" +
                        GetParamOrDefault(*node, "label_smoothing", "0.0") + ")\n";
            const std::string weights = GetParamOrDefault(*node, "class_weight", "none");
            if (weights != "none")
                out.setup += "    # class_weight=" + weights + ": pass the per-class weights as weight=torch.tensor([...])\n";
            if (per_token) out.arguments = token_arguments;
            break;
        }
        case NodeType::NLLLoss:
            out.setup = "    criterion = nn.NLLLoss(" + reduction + ", ignore_index=" +
                        ignore_index() + ")\n";
            if (per_token) out.arguments = token_arguments;
            break;
        case NodeType::FocalLoss:
            // Our criterion accepts class-last logits directly. Keeping the
            // axes also lets it reject transposed per-token labels.
            out.setup = FocalCriterionSetup(*node);
            break;
        case NodeType::MSELoss:
            out.setup = "    criterion = nn.MSELoss(" + reduction + ")\n";
            out.arguments = regression;
            break;
        case NodeType::L1Loss:
            out.setup = "    criterion = nn.L1Loss(" + reduction + ")\n";
            out.arguments = regression;
            break;
        case NodeType::SmoothL1Loss:
            out.setup = "    criterion = nn.SmoothL1Loss(" + reduction + ", beta=" + GetParamOrDefault(*node, "beta", "1.0") +
                        ")\n";
            out.arguments = regression;
            break;
        case NodeType::HuberLoss:
            out.setup = "    criterion = nn.HuberLoss(" + reduction + ", delta=" + GetParamOrDefault(*node, "beta", "1.0") +
                        ")\n";
            out.arguments = regression;
            break;
        case NodeType::BCELoss:
        case NodeType::BCEWithLogits: {
            const bool logits = node->type == NodeType::BCEWithLogits;
            const std::string pos_weight = GetParamOrDefault(*node, "pos_weight", "1.0");
            out.setup = std::string("    criterion = nn.") + (logits ? "BCEWithLogitsLoss(" : "BCELoss(") + reduction +
                        (logits && std::strtod(pos_weight.c_str(), nullptr) != 1.0
                             ? ", pos_weight=torch.tensor(" + pos_weight + ")"
                             : std::string()) +
                        ")\n";
            const std::string smoothing = GetParamOrDefault(*node, "label_smoothing", "0.0");
            if (std::strtod(smoothing.c_str(), nullptr) != 0.0)
                out.setup += "    label_smoothing = " + smoothing + "  # targets t * (1 - e) + e / 2, as CyxWiz trains\n";
            out.arguments = std::strtod(smoothing.c_str(), nullptr) != 0.0
                                ? "output, (target.view_as(output) * (1 - label_smoothing) + label_smoothing / 2)"
                                : "output, target.view_as(output).float()";
            break;
        }
        // The losses on a sound (TOFIX251 251.21d): classes of the script
        // (SoundLossClasses), each clip over its own samples.
        case NodeType::SISDRLoss: {
            bool zero_mean = false;
            ReadSiSdrLoss(node->parameters, zero_mean);
            out.setup = std::string("    criterion = SISDRLoss(zero_mean=") + (zero_mean ? "True" : "False") + ")\n";
            out.takes_lengths = true;
            break;
        }
        case NodeType::MultiResolutionStftLoss: {
            StftLossSettings settings;
            ReadStftLoss(node->parameters, settings);
            std::string windows;
            for (const StftLossSettings::Resolution& of : settings.resolutions)
                windows += (windows.empty() ? "(" : ", (") + PyNumber(of.window_ms) + ", " + PyNumber(of.hop_ms) + ")";
            out.setup = "    criterion = MultiResolutionStftLoss(sample_rate=" +
                        std::to_string(sample_rate > 0 ? sample_rate : 16000) + ", resolutions_ms=[" + windows +
                        "], convergence_weight=" + PyNumber(settings.options.convergence_weight) + ", magnitude_weight=" +
                        PyNumber(settings.options.magnitude_weight) + ")" +
                        (sample_rate > 0 ? "" : "  # set sample_rate to your recordings'") + "\n";
            out.takes_lengths = true;
            break;
        }
        case NodeType::AngularMarginLoss: {
            const AngularMarginSettings settings = ResolveAngularMargin(node->parameters);
            out.setup = "    criterion = AngularMarginLoss(scale=" + from_layer + ", margin=" +
                        PyNumber(settings.margin) + ")\n";
            // AngularMarginInEpoch, on the loop's epochs from 0.
            if (settings.grow_epochs > 1 && settings.margin > 0.0f)
                out.each_epoch = "criterion.margin = " + PyNumber(settings.margin) + " * min(epoch / " +
                                 std::to_string(settings.grow_epochs - 1) +
                                 ", 1.0)  # 0 in the first epoch, whole from epoch " +
                                 std::to_string(settings.grow_epochs) + " on; validate with the whole margin";
            break;
        }
        case NodeType::MatchingPairsLoss:
            out.setup = "    criterion = MatchingPairsLoss(form='" + from_layer + "')\n";
            break;
        // DPO needs the chosen and rejected windows and a frozen reference
        // model: no criterion call takes those.
        case NodeType::PreferencePairLoss:
            out.setup = "    criterion = None  # " + EffectiveNodeName(*node) +
                        ": preference tuning (DPO) is not exported; it scores the chosen answer against the "
                        "rejected one, each relative to a frozen reference model. Write it here\n";
            break;
        // The Cox partial likelihood reads a time and an event per row, and
        // the export reads one label column: not exported (TOFIX269 269.1).
        case NodeType::CoxLoss:
            out.setup = "    criterion = None  # " + EffectiveNodeName(*node) +
                        ": time to event (Cox partial likelihood, Breslow ties, mean over the batch's events) is not "
                        "exported; it reads a time and an event column per row. Write it here\n";
            break;
        default:
            out.setup = "    criterion = None  # " + EffectiveNodeName(*node) +
                        ": PyTorch has no built-in loss for it; write it here\n";
            break;
    }
    return out;
}

// `text` with every `word` (not part of a longer name) replaced by `by`.
std::string ReplaceWord(const std::string& text, const std::string& word, const std::string& by) {
    const auto name_char = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    std::string out;
    size_t at = 0;
    for (size_t found = text.find(word); found != std::string::npos; found = text.find(word, found + word.size())) {
        const bool starts = found == 0 || !name_char(text[found - 1]);
        const bool ends = found + word.size() == text.size() || !name_char(text[found + word.size()]);
        if (!starts || !ends) continue;
        out += text.substr(at, found - at) + by;
        at = found + word.size();
    }
    return out + text.substr(at);
}

// The names in a list of arguments, "text, audio".
std::set<std::string> ArgumentNames(const std::string& list) {
    std::set<std::string> names;
    for (size_t at = 0; at < list.size();) {
        size_t comma = list.find(", ", at);
        if (comma == std::string::npos) comma = list.size();
        names.insert(list.substr(at, comma - at));
        at = comma + 2;
    }
    return names;
}

// The Preference Loss and the Cox Loss have no export: a template that always
// compiles a cross-entropy says so, so the example does not train another loss
// unseen. The graph's losses (GraphCodeExporter::ExportLosses): the first such
// loss among them is named.
std::string UnexportedLossNote(const std::vector<const MLNode*>& losses, const std::string& indent,
                               bool placeholder = true) {
    const auto found = std::find_if(losses.begin(), losses.end(), [](const MLNode* n) {
        return n && (n->type == NodeType::PreferencePairLoss || n->type == NodeType::CoxLoss);
    });
    if (found == losses.end()) return {};
    const MLNode* node = *found;
    const char* what = node->type == NodeType::CoxLoss ? "time to event (Cox Loss)" : "preference tuning (DPO)";
    return indent + "# " + EffectiveNodeName(*node) + ": " + what + " is not exported" +
           (placeholder ? "; the cross-entropy below is a placeholder, not the graph's loss\n" : ".\n");
}


// Add / Multiply / Average / Concatenate: a node that combines its inputs
bool IsMergeNode(NodeType type) {
    return type == NodeType::Add || type == NodeType::Multiply || type == NodeType::Average ||
           type == NodeType::Concatenate;
}

// A data step the batch computes before the model sees the audio (its
// features, the Data Input's normalisation, its augmentation): a part read
// through it is still that part (TOFIX251 251.16).
bool IsAudioDataStep(NodeType type) {
    return IsAudioFeatureNode(type) || IsRecordingStepNode(type) || type == NodeType::Normalize ||
           type == NodeType::AudioAugmentation;
}

// The classes a script needs for a model that gives sound (TOFIX251 251.21d),
// each only where the graph has its node: the Engine's arithmetic clip by clip
// with torch.stft and torch.istft, so a clip counts the same whatever its batch
// and its padding.
constexpr const char* kPyTorchApplyMask =
    R"(class ApplyMask(nn.Module):
    # The model's mask on the noisy sound's spectrum, and back to sound, as the Engine computes it: each clip over its own
    # samples, 0 after them. mask: [batch, frames, bins], or twice the bins for a complex one (each bin's real part, then
    # each imaginary part); sound: [batch, samples, 1]. Returns the cleaned sound in the same shape.
    def __init__(self, n_fft, win_length, hop_length, window='hann', center=True, pad_mode='reflect', complex_mask=False):
        super().__init__()
        make = {'hann': torch.hann_window, 'hamming': torch.hamming_window, 'rectangular': torch.ones}[window]
        self.register_buffer('window', make(win_length), persistent=False)
        self.frames = dict(n_fft=n_fft, hop_length=hop_length, win_length=win_length, center=center)
        self.pad_mode, self.complex_mask = pad_mode, complex_mask

    def forward(self, mask, sound, sound_lengths=None):
        cleaned = torch.zeros_like(sound)
        for b in range(sound.size(0)):
            own = sound.size(1) if sound_lengths is None else int(sound_lengths[b])
            window = self.window.to(sound.dtype)
            spectrum = torch.stft(sound[b, :own, 0], window=window, pad_mode=self.pad_mode, return_complex=True, **self.frames)
            factor = mask[b, :spectrum.size(1)].transpose(0, 1)
            if self.complex_mask:
                factor = torch.complex(*factor.chunk(2, dim=0))
            cleaned[b, :own, 0] = torch.istft(spectrum * factor, window=window, length=own, **self.frames)
        return cleaned

)";
constexpr const char* kPyTorchSiSdrLoss =
    R"(class SISDRLoss(nn.Module):
    # SI-SDR (Le Roux et al. 2019) in dB with a minus sign, so lower is better: each clip over its own samples, then the
    # mean over the clips. A silent clean clip counts 0. It does not see how loud the prediction is.
    def __init__(self, zero_mean=False, eps=1e-8):
        super().__init__()
        self.zero_mean, self.eps = zero_mean, eps

    def forward(self, output, target, lengths=None):
        output, target = output.flatten(1), target.flatten(1).to(output.dtype)
        clips = []
        for b in range(output.size(0)):
            own = output.size(1) if lengths is None else int(lengths[b])
            sound, clean = output[b, :own], target[b, :own]
            if self.zero_mean:
                sound, clean = sound - sound.mean(), clean - clean.mean()
            power = (clean * clean).sum()
            if power <= self.eps:
                clips.append(0.0 * sound.sum())
                continue
            scaled = (sound * clean).sum() / (power + self.eps) * clean
            clips.append(-10.0 * torch.log10(((scaled ** 2).sum() + self.eps) / (((sound - scaled) ** 2).sum() + self.eps)))
        return torch.stack(clips).mean()

)";
constexpr const char* kPyTorchStftLoss =
    R"(class MultiResolutionStftLoss(nn.Module):
    # Parallel WaveGAN's loss (Yamamoto et al. 2020): at each resolution |S - E| / |S| + mean |log S - log E|, S and E the
    # magnitudes of the clean sound and the prediction; the mean over the resolutions, then over the clips, each clip over
    # its own samples. A clip too short for a window counts 0 there; so does the first term of a silent clean clip.
    def __init__(self, sample_rate, resolutions_ms, convergence_weight=1.0, magnitude_weight=1.0, power_floor=1e-7):
        super().__init__()
        self.convergence_weight, self.magnitude_weight = convergence_weight, magnitude_weight
        self.power_floor = power_floor
        self.resolutions = []  # n_fft, window and hop in samples; n_fft the next power of two at or above the window
        for window_ms, hop_ms in resolutions_ms:
            window, hop = (math.floor(ms * sample_rate / 1000.0 + 0.5) for ms in (window_ms, hop_ms))
            self.resolutions.append((2 ** math.ceil(math.log2(window)), window, hop))

    def magnitudes(self, sound, n_fft, window, hop):
        spectrum = torch.stft(sound, n_fft, hop, window, torch.hann_window(window, dtype=sound.dtype, device=sound.device),
                              return_complex=True)
        return torch.sqrt(spectrum.real ** 2 + spectrum.imag ** 2 + self.power_floor)

    def forward(self, output, target, lengths=None):
        output, target = output.flatten(1), target.flatten(1).to(output.dtype)
        clips = []
        for b in range(output.size(0)):
            own = output.size(1) if lengths is None else int(lengths[b])
            total = 0.0 * output[b, :own].sum()
            for n_fft, window, hop in self.resolutions:
                if own <= n_fft // 2:
                    continue
                e = self.magnitudes(output[b, :own], n_fft, window, hop)
                s = self.magnitudes(target[b, :own], n_fft, window, hop)
                if (s ** 2).mean() > 2 * self.power_floor:
                    total = total + self.convergence_weight * torch.linalg.vector_norm(s - e) / torch.linalg.vector_norm(s)
                total = total + self.magnitude_weight * (s.log() - e.log()).abs().mean()
            clips.append(total / len(self.resolutions))
        return torch.stack(clips).mean()

)";

// Two encoders that learn matching pairs (TOFIX222): the layer that ends them
// and its loss, with the Engine's arithmetic. verify_matching_pairs_code_export.py
// runs both texts on the cases the Engine's own are tested on.
constexpr const char* kPyTorchPairedEmbeddings =
    R"(class PairedEmbeddings(nn.Module):
    # Ends two encoders: each row of a and of b at length 1, side by side as [batch, 2, features], for MatchingPairsLoss. It
    # learns the scale of their scores, as its logarithm. With a start_bias (the Sigmoid form) it learns a bias too, kept as
    # one more number of a beside a 1 of b, so a row of a times a row of b is scale x cosine + bias.
    def __init__(self, start_scale, start_bias=None):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor([math.log(start_scale)]))
        self.bias = None if start_bias is None else nn.Parameter(torch.tensor([float(start_bias)]))

    def forward(self, a, b):
        a, b = self.log_scale.exp() * F.normalize(a, dim=1, eps=1e-6), F.normalize(b, dim=1, eps=1e-6)
        if self.bias is not None:
            ones = torch.ones_like(b[:, :1])
            a, b = torch.cat([a, self.bias * ones], dim=1), torch.cat([b, ones], dim=1)
        return torch.stack([a, b], dim=1)

)";
constexpr const char* kPyTorchMatchingPairsLoss =
    R"(class MatchingPairsLoss(nn.Module):
    # Row i of one side belongs to row i of the other, and the other rows of the batch are its wrong answers. Rows with the
    # same item (the same text) are no wrong answers for each other and are left out. 'softmax' (CLIP, Radford et al. 2021):
    # each row picks its partner among all the rows, the mean of both directions. 'sigmoid' (SigLIP, Zhai et al. 2023): each
    # pair matches or not on its own, summed over a row. The mean over the rows.
    def __init__(self, form):
        super().__init__()
        self.form = form

    def forward(self, output, items):
        a, b = output.unbind(dim=1)
        scores = a @ b.t()
        item = torch.unique(items, dim=0, return_inverse=True)[1].to(scores.device)  # one number for equal rows
        partner = torch.eye(len(item), dtype=torch.bool, device=scores.device)
        left_out = (item[:, None] == item[None, :]) & ~partner
        if self.form == 'softmax':
            scores, own = scores.masked_fill(left_out, float('-inf')), torch.arange(len(item), device=scores.device)
            return (F.cross_entropy(scores, own) + F.cross_entropy(scores.t(), own)) / 2
        return -F.logsigmoid(torch.where(partner, scores, -scores)).masked_fill(left_out, 0.0).sum(dim=1).mean()

)";

// A name or value in a comment stays on its line.
std::string OnOneLine(std::string text) {
    std::replace_if(text.begin(), text.end(), [](char c) { return c == '\n' || c == '\r'; }, ' ');
    return text;
}

// What a run does to the recordings before the model reads them, as comments
// above the code, which holds the model alone: each step in the run's order
// with the settings that are not their defaults (TOFIX251 251.21a). Empty for a
// graph without audio.
std::string AudioStepsNote(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links) {
    const auto place = [](NodeType type) {  // the order a run keeps, whatever the canvas shows
        return type == NodeType::FilterRows ? -1 : IsRecordingStepNode(type) ? 0 : type == NodeType::AudioAugmentation ? 1 : type == NodeType::Normalize ? 3 : 2;
    };
    std::vector<const MLNode*> steps;
    bool audio = false;
    for (const auto& node : nodes) {
        audio = audio || (node.type == NodeType::DataInput && GetParamOrDefault(node, "file_category", "") == "audio");
        if (!IsAudioDataStep(node.type) && !(node.type == NodeType::FilterRows && ReadsMediaFiles(node, nodes, links))) continue;
        audio = audio || (node.type != NodeType::Normalize && node.type != NodeType::FilterRows);
        if (std::any_of(links.begin(), links.end(), [&](const NodeLink& link) { return link.from_node == node.id; }))
            steps.push_back(&node);
    }
    if (!audio || steps.empty()) return {};
    std::stable_sort(steps.begin(), steps.end(),
                     [&](const MLNode* a, const MLNode* b) { return place(a->type) < place(b->type); });
    // The two steps on whole recordings run in the graph's own order.
    const auto whole = std::find_if(steps.begin(), steps.end(), [](const MLNode* step) { return IsRecordingStepNode(step->type); });
    if (steps.end() - whole > 1 && IsRecordingStepNode(whole[1]->type) &&
        std::any_of(links.begin(), links.end(), [&](const NodeLink& link) {
            return link.from_node == whole[1]->id && link.to_node == whole[0]->id;
        }))
        std::swap(whole[0], whole[1]);
    std::string note =
        "# The model below reads what these steps make of the recordings. The code does not do them; a setting that is not\n"
        "# named has its default.\n";
    for (const MLNode* step : steps) {
        note += "# - " + NodeTypeLabel(step->type) + " '" + OnOneLine(step->name) + "'";
        if (step->type == NodeType::AudioAugmentation &&
            GetParamOrDefault(*step, kAppliesToParameter, kAudioAppliesToWords.front()) == kAudioAppliesToWords.front())
            note += " (training clips only)";
        const auto* metadata = NodeMetadataRegistry::Instance().GetMetadata(step->type);
        std::string settings;
        for (const auto& param : metadata ? metadata->parameters : std::vector<ParameterDefinition>{}) {
            const std::string value = GetParamOrDefault(*step, param.name.c_str(), param.default_value);
            if (!value.empty() && value != param.default_value)
                settings += (settings.empty() ? ": " : ", ") + param.name + " = " + OnOneLine(value);
        }
        note += settings;
        for (const char* pin : {kNoisePin, kRoomsPin})
            if (const MLNode* recordings = RecordingsInputOf(*step, pin, nodes, links))
                note += "; its " + std::string(pin) + " pin reads '" + OnOneLine(recordings->name) + "'";
        note += "\n";
    }
    return note;
}

// A layer of several inputs the PyTorch export writes (TOFIX251 251.16 /
// 251.16a, design tofix251_s16 section 28; the Duration Average 251.20b;
// Apply Mask 251.21d; Paired Embeddings TOFIX222): each input read from its own
// source, as a merge's.
bool IsSeveralInputLayer(NodeType type) {
    return type == NodeType::LengthRegulator || type == NodeType::MonotonicAlignment ||
           type == NodeType::DurationAverage || type == NodeType::ApplyMask || type == NodeType::PairedEmbeddings;
}

// A layer, activation, pool, normalization, attention, recurrent, shape,
// merge, upsampling or dropout node: a chain export writes it wherever it
// sits, so one off the prediction's path still changes the chain
bool IsLayerCategoryNode(NodeType type) {
    auto& registry = NodeMetadataRegistry::Instance();
    if (!registry.IsInitialized()) registry.Initialize();
    const auto* metadata = registry.GetMetadata(type);
    if (!metadata) return false;
    switch (metadata->category) {
        case NodeCategory::Layers:
        case NodeCategory::Activation:
        case NodeCategory::Pooling:
        case NodeCategory::Normalization:
        case NodeCategory::Attention:
        case NodeCategory::Recurrent:
        case NodeCategory::ShapeOps:
        case NodeCategory::MergeOps:
        case NodeCategory::Upsampling:
        case NodeCategory::Regularization:
            return true;
        default:
            return false;
    }
}

// A layer that hands on the layout it reads (a feature map stays one)
bool KeepsLayout(NodeType type) {
    return spatial::IsShapePreservingLayer(type) || type == NodeType::BatchNorm || type == NodeType::LayerNorm ||
           type == NodeType::Dropout || type == NodeType::Identity || type == NodeType::Add ||
           type == NodeType::Concatenate || type == NodeType::Multiply || type == NodeType::Average ||
           type == NodeType::Normalize || type == NodeType::AudioAugmentation || IsRecordingStepNode(type) ||
           type == NodeType::SqueezeExcitation || type == NodeType::DataLoader || type == NodeType::DataSplit;
}

// A Global Avg / Max Pool over a sequence's steps, [batch, steps, features]
// -> [batch, F] ([batch, 2F] for mean + std), as the Engine's
// SequencePoolModule: with `masked`, over each row's own steps (`lengths`),
// the padding never read; the maximum's gradient goes to the first step
// holding it (max(dim), not amax, which splits a tie).
std::string SequencePoolLines(const MLNode& node, bool masked, const std::string& lengths = "lengths") {
    const SequencePoolStatistic statistic = GlobalPoolStatisticOr(node.type, node.parameters);
    const std::string eps = kSequencePoolStdEpsilonText;
    if (!masked) {
        if (statistic == SequencePoolStatistic::Max) return "        x = x.max(dim=1).values  # over time\n";
        if (statistic == SequencePoolStatistic::Mean) return "        x = x.mean(dim=1)  # over time\n";
        return "        x = torch.cat([x.mean(dim=1), torch.sqrt(x.var(dim=1, unbiased=False) + " + eps +
               ")], dim=1)  # over time: the means, then the stds\n";
    }
    std::string code =
        "        valid = (torch.arange(x.size(1), device=x.device)[None, :] < " + lengths +
        ".to(x.device)[:, None])[..., None]  # each row's own steps\n";
    if (statistic == SequencePoolStatistic::Max)
        return code + "        x = torch.where(valid, x, float('-inf')).max(dim=1).values\n";
    code += "        count = " + lengths + ".to(x.device).clamp(1, x.size(1))[:, None].to(x.dtype)\n";
    if (statistic == SequencePoolStatistic::Mean) return code + "        x = torch.where(valid, x, 0.0).sum(dim=1) / count\n";
    return code + "        mean = torch.where(valid, x, 0.0).sum(dim=1) / count\n"
                  "        x = torch.cat([mean, torch.sqrt(torch.where(valid, x - mean[:, None, :], 0.0).pow(2).sum(dim=1) / "
                  "count + " + eps + ")], dim=1)  # the means, then the stds\n";
}

bool IsSequenceSectionWindow(NodeType type) { return spatial::IsSequenceWindowLayer(type); }

// The Conv1D section's rows (TOFIX251 251.10b), [batch, channels, steps] as
// torch's Conv1d reads them, each row's own steps in `conv_lengths` when the
// run carries the lengths: the padding after them is filled before a window
// reads it (0 for Conv1D and Avg Pool 1D, as a row alone is zero-padded;
// -inf for Max Pool 1D, never the maximum), and after the window the row's
// steps are floor((L + 2p - d(k - 1) - 1) / s) + 1 (a row with none keeps
// none) and the ones after them 0, as the Engine's Conv1D and pools compute
// them (SequenceLengthAfterWindow).
std::string SequenceStepsMask() {
    return "torch.arange(x.size(2), device=x.device)[None, None, :] >= conv_lengths.to(x.device)[:, None, None]";
}

std::string SequenceWindowLines(const MLNode& node, const std::string& call, bool masked) {
    if (!masked) return "        x = " + call + "\n";
    const spatial::Geometry g = spatial::ResolveGeometry(node.type, node.parameters, 0);
    const std::string fill = node.type == NodeType::MaxPool1D ? "float('-inf')" : "0.0";
    const int shift = 2 * g.padding - g.dilation * (g.kernel - 1) - 1;
    return "        x = x.masked_fill(" + SequenceStepsMask() + ", " + fill +
           ")  # the padding after each row's own steps\n"
           "        x = " + call + "\n"
           "        conv_lengths = torch.where(conv_lengths > 0, (torch.div(conv_lengths " + (shift < 0 ? "- " : "+ ") +
           std::to_string(shift < 0 ? -shift : shift) + ", " + std::to_string(g.stride) +
           ", rounding_mode='floor') + 1).clamp(min=0), 0)  # each row's own steps after it (none stays none)\n"
           "        x = x.masked_fill(" + SequenceStepsMask() + ", 0.0)\n";
}

// The helper functions the lines of a model on sequence paths call
// (GraphCodeExporter::StepsLayerLines), written before the model when used.
struct StepsHelpers {
    bool after = false;   // steps_after
    bool past = false;    // past_steps
    bool attend = false;  // attend_steps
    bool encode = false;  // encode_steps
};

std::string StepsHelperText(const StepsHelpers& uses) {
    std::string code;
    if (uses.after) {
        code += "def steps_after(lengths, add, stride, shortest):\n";
        code += "    \"\"\"Each row's own steps after the convolutions and pools before a layer: floor((L + add) / stride),\n";
        code += "    none for a row of fewer than `shortest`.\"\"\"\n";
        code += "    return torch.where(lengths < shortest, 0, torch.div(lengths + add, stride, rounding_mode='floor'))\n\n";
    }
    if (uses.past) {
        code += "def past_steps(x, lengths):\n";
        code += "    \"\"\"[batch, steps], True after each row's own steps of x [batch, steps, features].\"\"\"\n";
        code += "    return torch.arange(x.size(1), device=x.device)[None, :] >= lengths.to(x.device)[:, None]\n\n";
    }
    if (uses.attend) {
        code += "def attend_steps(attention, x, hidden):\n";
        code += "    \"\"\"Self-attention, the `hidden` steps no keys. A row with every step hidden attends to nothing: its output\n";
        code += "    is the output projection of 0, its bias, as the Engine computes it (torch's softmax over no key is NaN).\"\"\"\n";
        code += "    none = hidden.all(dim=1)\n";
        code += "    out, _ = attention(x, x, x, key_padding_mask=hidden & ~none[:, None], need_weights=False)\n";
        code += "    bias = 0.0 if attention.out_proj.bias is None else attention.out_proj.bias\n";
        code += "    return torch.where(none[:, None, None], bias, out)\n\n";
    }
    if (uses.encode) {
        code += "def encode_steps(block, x, hidden):\n";
        code += "    \"\"\"An nn.TransformerEncoderLayer's own computation, its self-attention through attend_steps.\"\"\"\n";
        code += "    feed_forward = lambda h: block.dropout2(block.linear2(block.dropout(block.activation(block.linear1(h)))))\n";
        code += "    if block.norm_first:\n";
        code += "        x = x + block.dropout1(attend_steps(block.self_attn, block.norm1(x), hidden))\n";
        code += "        return x + feed_forward(block.norm2(x))\n";
        code += "    x = block.norm1(x + block.dropout1(attend_steps(block.self_attn, x, hidden)))\n";
        code += "    return block.norm2(x + feed_forward(x))\n\n";
    }
    return code;
}

// These training nodes share the backend's resolved Float32 settings across
// the full CSV recipe and the standalone model templates.
bool UsesCompiledOptimizer(NodeType type) {
    return type == NodeType::Adadelta || type == NodeType::LAMB || DenseOptimizerType(type).has_value();
}

csv_export::OptimizerSettings OptimizerForTarget(const TrainingConfiguration& config, CodeFramework framework) {
    const auto type = config.optimizer_type;
    const auto& p = config.dense_options;
    csv_export::OptimizerSettings out{config.optimizer_node_id, config.GetOptimizerName(), config.learning_rate, {}};
    const bool torch = framework == CodeFramework::PyTorch;
    const bool scheduled = config.lr_schedule != "none" || config.scheduler.has_value();
    if (!torch && (scheduled || config.grad_clip_norm != 0))
        throw std::invalid_argument(out.name + " export to this target requires a constant rate and no gradient clipping");
    if (type == NodeType::Adadelta) {
        out.options = {{"rho", config.adadelta_rho}, {torch ? "eps" : "epsilon", config.epsilon}};
    } else if (framework == CodeFramework::PyCyxWiz) {
        if (type == NodeType::LAMB) {
            out.options = {{"beta1", config.beta1}, {"beta2", config.beta2}, {"epsilon", config.epsilon},
                           {"weight_decay", config.weight_decay}};
        } else {
            out.options = p;
        }
    } else if (!torch) {
        throw std::invalid_argument(out.name + " has no matching TensorFlow/Keras export. Train in Studio or export "
                                               "a supported CSV graph to PyCyxWiz");
    } else {
        switch (type) {
            case NodeType::Adamax:
            case NodeType::RAdam:
                out.options = {{"betas", {p.at("beta1"), p.at("beta2")}}, {"eps", p.at("epsilon")},
                               {"weight_decay", p.at("weight_decay")}};
                break;
            case NodeType::Adafactor:
                if (p.at("clip_threshold") < 1.0)
                    throw std::invalid_argument("PyTorch Adafactor requires clip_threshold >= 1");
                out.options = {{"beta2_decay", -p.at("decay_rate")}, {"eps", {p.at("epsilon"), p.at("eps2")}},
                               {"d", p.at("clip_threshold")}, {"weight_decay", p.at("weight_decay")}};
                break;
            case NodeType::ASGD:
                // Stock ASGD saves the next eta before the scheduler advances.
                // The Engine computes eta from the rate of the current update.
                if (scheduled)
                    throw std::invalid_argument("PyTorch cannot reproduce scheduled ASGD. Use a constant rate "
                                                "or train in Studio");
                out.options = {{"lambd", p.at("lambd")}, {"alpha", p.at("power")}, {"t0", p.at("t0")},
                               {"weight_decay", p.at("weight_decay")}};
                break;
            case NodeType::Rprop:
                if (scheduled)
                    throw std::invalid_argument("PyTorch Rprop cannot reproduce the canvas's scheduled step scaling");
                out.options = {{"etas", {p.at("eta_minus"), p.at("eta_plus")}},
                               {"step_sizes", {p.at("min_step"), p.at("max_step")}}};
                break;
            default:
                throw std::invalid_argument(out.name + " has no matching PyTorch export. Train in Studio or export "
                                                       "a supported CSV graph to PyCyxWiz");
        }
    }
    return out;
}

}  // namespace

std::vector<std::string> ExportPartNames(const std::vector<std::string>& pins) {
    static const std::unordered_set<std::string> kTaken = {
        "False",  "None",   "True",     "and",    "as",       "assert", "async",     "await", "break",     "class",
        "continue", "def",  "del",      "elif",   "else",     "except", "finally",   "for",   "from",      "global",
        "if",     "import", "in",       "is",     "lambda",   "nonlocal", "not",     "or",    "pass",      "raise",
        "return", "try",    "while",    "with",   "yield",    "self",   "torch",     "nn",    "np",        "F",
        "x",      "model",  "optimizer", "criterion", "loss", "output", "target",    "epoch", "batch_idx", "train_loader",
        // What the forward's own lines give values to, or call.
        "valid",  "count",  "mean",     "real",   "own",      "steps",  "by_step",   "padded_steps", "h_n", "math",
        "encode_steps", "attend_steps"};
    std::vector<std::string> names;
    for (const std::string& pin : pins) {
        std::string name;
        for (const char c : pin) {
            const bool kept = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
            if (kept) name += c;
            else if (name.empty() || name.back() != '_') name += '_';
        }
        const auto digit = [&name](size_t at) { return at < name.size() && name[at] >= '0' && name[at] <= '9'; };
        // "<part>_lengths" is what the script calls a part's lengths, and "v12"
        // what node 12 gives.
        if (name.empty() || digit(0) || (name.front() == 'v' && digit(1)) || kTaken.count(name) > 0 || name == "_" || name.ends_with("_lengths"))
            name = "pin_" + name;
        const std::string base = name;
        for (size_t n = 2; std::find(names.begin(), names.end(), name) != names.end(); ++n) name = base + "_" + std::to_string(n);
        names.push_back(std::move(name));
    }
    return names;
}

namespace {

// A node the model's forward runs: not the loss, the Output, an optimizer, a
// scheduler or a penalty
bool IsForwardModelNode(const MLNode& n) {
    if (UsesCompiledOptimizer(n.type)) return false;
    if (IsBuiltInLossNodeType(n.type) || n.type == NodeType::Output || n.type == NodeType::SequenceTagOutput) return false;
    switch (n.type) {
        case NodeType::SGD: case NodeType::Adam: case NodeType::AdamW: case NodeType::RMSprop:
        case NodeType::Adagrad: case NodeType::NAdam: case NodeType::StepLR: case NodeType::CosineAnnealing:
        case NodeType::ReduceOnPlateau: case NodeType::ExponentialLR: case NodeType::WarmupScheduler:
        case NodeType::L1Regularization: case NodeType::L2Regularization: case NodeType::ElasticNet:
            return false;
        // They measure or write a layer's output beside the model.
        case NodeType::PairMetrics: case NodeType::RetrievalMetrics: case NodeType::EmbeddingOutput:
        case NodeType::PairScoreOutput:
            return false;
        default:
            return true;
    }
}

// One export: the graph it reads and the options; the members are the Node
// Editor's former generators, unchanged.
class GraphCodeExporter {
public:
    GraphCodeExporter(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                      const CodeExportOptions& options, std::string& error)
        : nodes_(nodes), links_(links), options_(options), error_(error) {
        nodes_by_id_.reserve(nodes.size());
        for (const auto& node : nodes) nodes_by_id_.emplace(node.id, &node);
        for (const auto& link : links) input_links_.emplace(std::make_pair(link.to_node, link.to_pin), &link);
    }

    GraphCodeExport Export(CodeFramework framework);
    bool ExportsAudioBatch() const { return audio_batch_; }
    void SetAudioSources(sequence_export::AudioSources sources) { audio_sources_ = sources; }

private:
    std::string StampText() const {
        return options_.timestamp ? LocalClockText("%Y-%m-%d %H:%M:%S") : std::string("(not stamped)");
    }

    std::string GeneratePyTorchCode(const std::vector<int>& sorted_ids);
    // PyTorch export of the optimizer node's training recipe (tofix112).
    const MLNode* FindExportOptimizerNode() const;
    // The graph's built-in losses in node id order, the order Compile
    // trains them in (TOFIX251 251.15); one for most graphs.
    std::vector<const MLNode*> ExportLosses() const;
    // The one loss's Weight as the code writes it ("0.5"), empty at 1: a graph
    // with one loss trains weight x loss.
    std::string OneLossWeight() const;
    const MLNode* FindExportSchedulerNode() const;
    std::string PyTorchOptimizerSetup() const;
    std::string PyTorchPenaltyLines() const;
    std::string PyTorchStepLines() const;
    // The example code's line that scales the data as the graph's Normalize
    // does: by its numbers where they are set or a trained model keeps them,
    // else a line that asks for them. `unpacked`: what the code has read, as the
    // loop unpacks it, the data first. Empty without a Normalize, and for audio,
    // whose steps the header names.
    std::string NormalizeLine(const std::string& indent, std::string unpacked, bool torch) const;
    std::string GenerateTensorFlowCode(const std::vector<int>& sorted_ids);
    std::string GenerateKerasCode(const std::vector<int>& sorted_ids);
    std::string GeneratePyCyxWizCode(const std::vector<int>& sorted_ids, const TrainingConfiguration* bert);
    std::optional<std::string> FindDenseActivationConfigurationError(const std::vector<int>& sorted_ids) const;
    std::optional<std::string> FindUnsupportedSequentialLayerError(const std::vector<int>& sorted_ids) const;
    // Why PyTorch cannot be written for a Squeeze-Excitation, an Attentive
    // Pool, a Cosine Dense, an Angular Margin Loss, a Paired Embeddings or a
    // Matching Pairs Loss of the graph: a setting, classes nobody counted, a
    // loss without the layer it takes something from.
    std::optional<std::string> FindLayerSettingError(const std::vector<int>& sorted_ids) const;
    // What a loss takes from the layer it reads (PyTorchCriterionFor's
    // from_layer): an Angular Margin Loss its Cosine Dense's scale, a Matching
    // Pairs Loss the form Compile found on its Paired Embeddings; "" for none.
    std::string TakenFromLayer(const MLNode& loss) const;
    // The form of each Matching Pairs Loss, by node id, from the compiled run.
    std::map<int, std::string> pair_forms_;
    // The script's names of the graph's Paired Embeddings ("layer6"): their
    // scale and bias take no weight decay and no penalty, and the scale is held
    // after every step.
    std::vector<std::string> PairedLayers() const {
        std::vector<std::string> names;
        for (const ExportedModule& module : modules_)
            if (const MLNode* node = FindNodeById(module.node_id); node && node->type == NodeType::PairedEmbeddings)
                names.push_back(module.name);
        return names;
    }
    // The Train classes of each Cosine Dense that has one output for each, by
    // node id, as the compile counted them; without the data there are none.
    std::map<int, int> counted_classes_;
    // The layers TensorFlow, Keras and PyCyxWiz do not write: the refusal
    // naming the first one, in `framework`'s words (a Length Regulator or
    // Monotonic Alignment, TOFIX251 251.16 / 251.16a, design tofix251_s16 E1;
    // a speaker graph's layers and loss and Squeeze-Excitation, 251.21e; a
    // Paired Embeddings and its loss, TOFIX222).
    std::optional<std::string> FindPyTorchOnlyLayerRefusal(const std::vector<int>& sorted_ids,
                                                           const char* framework) const;
    // TensorFlow, Keras and PyCyxWiz do not write the Conv1D section yet.
    std::optional<std::string> FindSequenceSectionRefusal(const std::vector<int>& sorted_ids) const;
    // The Conv1D section as the compiler resolves it (PyTorch writes it):
    // its first Conv1D, the Flatten / global pool closing it, and how the
    // input enters it. Read by ReadSequenceLayers; the refusal when a model's
    // 1-D layers cannot be written.
    struct SequenceSectionExport {
        int open_node = 0;
        int close_node = 0;
        bool from_rows = false;
        size_t row_channels = 1;  // the rows' channels (channel-major rows)
    };
    std::optional<SequenceSectionExport> sequence_section_;
    std::string sequence_section_refusal_;
    // The layers that read the data's rows as steps, by node id, and the rows'
    // channels: each row holds one channel's steps after another's
    // (ChainRowsAsSteps, CompiledGraphEdge::rows_as_steps).
    std::map<int, size_t> rows_as_steps_;
    // Every layer of a model on sequence paths (sequence_paths.h, TOFIX251
    // 251.20a), by node id; empty for any other model. The forward holds the
    // steps batch-first, and each reader works out its rows' own steps from
    // the length of the sequence they began at, never from a layer beside it.
    struct StepsLayer {
        SequencePath path;                // what reaches it
        SequenceLengthRule after;         // of what leaves it
        std::string width;                // its input's last axis, "" while unknown
        bool batch_norm = false;          // on steps: each channel over them
        bool flatten = false;             // on a Conv1D's steps: channel by channel
        bool pool = false;                // over the steps
    };
    std::map<int, StepsLayer> steps_layers_;
    // The first such layer, or reader of rows, in a graph that branches; -1.
    int graph_steps_node_ = -1;
    void ReadSequenceLayers(const std::function<const TrainingConfiguration&()>& compiled);
    // The forward's lines for `node`, one of steps_layers_; empty when it is
    // written as in any other model. `masked`: it reads its rows' lengths,
    // which `lengths` names.
    std::string StepsLayerLines(const MLNode& node, const StepsLayer& reads, bool masked, const std::string& lengths,
                                int& layer_idx, StepsHelpers& uses) const;

    // The model part of the graph as the forward reads it (TOFIX233 A19):
    // layers, tensor ops, merges and Split. Each input's source is a node and
    // its output pin, since a Split's two outputs are different tensors.
    struct ModelSource {
        int node = 0;  // 0: nothing linked
        size_t pin = 0;
    };
    struct ModelGraph {
        std::vector<int> order;                          // model nodes in forward order
        std::map<int, size_t> position;                  // node -> index in order
        std::map<int, std::vector<ModelSource>> inputs;  // node -> one source per input pin
        std::map<int, std::vector<int>> readers;         // node -> the model nodes reading it
        size_t entry_nodes = 0;                          // model nodes no model node feeds
    };
    ModelGraph ReadModelGraph(const std::vector<int>& sorted_ids) const;
    // The example loop of a graph with several losses (TOFIX251 251.15):
    // `made`, the Monotonic Alignments whose durations the forward returns
    // after the predictions (251.16a), in that order.
    std::string PyTorchSeveralLossesLoop(const std::vector<const MLNode*>& losses,
                                         const std::vector<ModelSource>& predictions,
                                         const std::vector<const MLNode*>& made, const std::string& batch) const;
    // The first model node, in forward order, where the model stops being one
    // straight chain: a merge, a Split, or a node two model nodes read. Null
    // for a chain. TensorFlow and Keras write chains only (A17).
    const MLNode* FirstBranchNode(const ModelGraph& graph) const;
    // What `reader` (a loss; null: the first loss, else the Output) reads as
    // the prediction
    ModelSource PredictionSource(const ModelGraph& graph, const MLNode* reader = nullptr) const;
    // The named part a loss's Targets read (its pin's name, straight or
    // through data steps such as the audio's Mel node), else "target": the
    // variable the example loop unpacks for it.
    std::string ExportTargetOf(const MLNode& loss) const;
    // Whether a loss learns the rows a Data Loader of Data and Labels gives the
    // model: its Targets come from the Data, or from a step on it.
    bool LearnsData(const MLNode& loss) const;
    // The same of the graph's first loss, in the example loops without named parts.
    bool LearnsData() const {
        const std::vector<const MLNode*> losses = ExportLosses();
        return !losses.empty() && LearnsData(*losses.front());
    }
    // What a loss compares with `prediction`, the loop's variable `target` of the
    // part `part`: a picture where the model gives one row of its values is laid
    // out as that row.
    std::string ComparedTarget(const MLNode& loss, const ModelSource& prediction, const std::string& part,
                               const std::string& target) const;
    // The Monotonic Alignment whose Durations a loss's Targets read (a
    // target made inside the model, TOFIX251 251.16a), or null.
    const MLNode* MadeTargetOf(const MLNode& loss) const;
    // True when `split` cuts image data: a feature map, or one flattened on
    // the way (the Engine holds both height, width, channel; torch channels
    // first, so the parts would differ)
    bool SplitsImageData(const MLNode& split) const;
    std::optional<std::string> FindBranchError(const std::vector<int>& sorted_ids, const char* framework) const;

    bool IsRLGraph(const std::vector<int>& sorted_ids) const;
    std::string GenerateRLCode(const std::vector<int>& sorted_ids) const;

    std::string NodeTypeToPythonLayer(const MLNode& node);
    // Width (last axis) of what reaches `node`'s first input, read from the
    // graph: back through layers that keep it (activations, Dropout,
    // normalization, Add) to the layer that sets it (embedding dim, dense
    // units, recurrent hidden size - doubled when bidirectional - or the
    // attention / transformer width). Empty when the data sets it (unknown
    // until the data is loaded).
    // The width given to the node's input `input` (its first by default).
    std::string InferredInputWidth(const MLNode& node, size_t input = 0, size_t depth = 0) const;
    // A recurrent layer's input_size: the graph's width, else the node's own
    // setting, else 512.
    std::string RecurrentInputSize(const MLNode& node) const;
    // True when `node` reads a feature map (a convolution or pool before it,
    // or rows reshaped to an image, through shape-keeping layers).
    enum class InputLayout { FeatureMap, Sequence, Unknown };
    InputLayout LayoutRead(const MLNode& node) const;
    bool ReadsFeatureMap(const MLNode& node) const;
    std::string NodeTypeToTensorFlowLayer(const MLNode& node, int layer_idx);
    std::string NodeTypeToKerasLayer(const MLNode& node);
    std::string NodeTypeToPyCyxWizLayer(const MLNode& node);

    std::vector<int> TopologicalSort();
    // The link that feeds `node_id`'s input pin `to_pin`, read through the
    // left-out activation (a reader of it reads what feeds it).
    const NodeLink* FeedingLink(int node_id, int to_pin) const;
    const MLNode* FindNodeById(int node_id) const {
        const auto it = nodes_by_id_.find(node_id);
        return it == nodes_by_id_.end() ? nullptr : it->second;
    }

    // A Cyx Transformer Decoder that repeats its block (TOFIX124): the export
    // then defines and uses RepeatedDecoderBlock.
    bool HasRepeatedDecoder() const {
        return std::any_of(nodes_.begin(), nodes_.end(), [](const MLNode& node) {
            return node.type == NodeType::CyxTransformerDecoder &&
                   std::strtol(GetParamOrDefault(node, "repeat", "1").c_str(), nullptr, 10) > 1;
        });
    }

    const std::vector<MLNode>& nodes_;
    const std::vector<NodeLink>& links_;
    const CodeExportOptions& options_;
    csv_export::Recipe csv_;
    std::optional<GraphPreprocessingConfig> normalize_;  // the graph's Normalize, which the example code scales by
    bool normalizes_pictures_ = false;
    std::optional<csv_export::OptimizerSettings> selected_optimizer_;
    float warmup_ratio_ = 0.0f;
    float min_lr_ratio_ = 0.0f;
    std::string& error_;
    std::string BlockedCodegenConfiguration(const char* framework, const std::string& reason) const {
        error_ = std::string(framework) + ": " + reason;
        return BlockedCodegenScript(framework, reason);
    }
    std::unordered_map<int, const MLNode*> nodes_by_id_;
    std::multimap<std::pair<int, int>, const NodeLink*> input_links_;

    // No trainable parameters, input width or loss can be inferred for a
    // stand-alone activation. Keep unrelated pipelines out of this exception.
    bool IsActivationOnlyGraph() const {
        bool found = false;
        for (const auto& node : nodes_) {
            if (node.type == NodeType::DataInput || node.type == NodeType::Output ||
                node.type == NodeType::SequenceTagOutput || node.id == left_out_node_id_) continue;
            if (!cyxwiz::IsExecutableActivationNode(node.type)) return false;
            found = true;
        }
        return found;
    }

    std::vector<ExportedModule> modules_;
    // The last activation the loss applies itself (TOFIX242 2.7b, G1): the
    // graph compiler leaves it out of the trained model, so every export
    // leaves it out too and both train one model. -1: none.
    int left_out_node_id_ = -1;

    // A graph on a Data Loader's named pins (TOFIX251
    // 251.13, 251.13b): that Data Loader, and the parts the model reads in pin
    // order (CodeExportOptions::named_inputs, else from one compile here).
    const MLNode* named_source_ = nullptr;
    // A plain audio set whose clean clips are the losses' targets (TOFIX251
    // 251.21d), and the first such loss: named_source_ is then the node the
    // clean clips leave by, and the parts leave by the Audio Augmentation and
    // the Spectrogram after it.
    const MLNode* clean_loss_ = nullptr;
    int sample_rate_ = 0;  // the recordings', when a loss's windows need it
    bool audio_batch_ = false;
    sequence_export::AudioSources audio_sources_;
    std::vector<ExportNamedInput> named_inputs_;
    // The lengths each Length Regulator makes and the layers that read them
    // (TOFIX251 251.16, CodeExportOptions::made_lengths).
    std::vector<ExportMadeLengths> made_lengths_;
    const ExportMadeLengths* MadeLengthsOf(int maker_node) const {
        for (const auto& made : made_lengths_)
            if (made.maker_node == maker_node) return &made;
        return nullptr;
    }
    const ExportNamedInput* NamedInputCalled(const std::string& name) const {
        for (const auto& input : named_inputs_)
            if (input.name == name) return &input;
        return nullptr;
    }
    const ExportNamedInput* NamedInputOf(const char* type) const {
        for (const auto& input : named_inputs_)
            if (input.type == type) return &input;
        return nullptr;
    }
    // The padded parts losses read by each row's length (TOFIX251 251.14,
    // 251.15; CodeExportOptions::padded_targets); empty for none.
    std::vector<std::string> padded_targets_;
    // The part a model node's input reads straight from the pin it leaves by:
    // the Data Loader's, the Pitch node's (TOFIX251 251.20b), or the Audio
    // Augmentation's and the Spectrogram's (251.21d); null for any other source.
    const ExportNamedInput* NamedInputAt(const ModelSource& source) const {
        const MLNode* node = named_source_ ? FindNodeById(source.node) : nullptr;
        if (!node || source.pin >= node->outputs.size()) return nullptr;
        for (const auto& input : named_inputs_)
            if (input.pin_id == node->outputs[source.pin].id) return &input;
        return nullptr;
    }
    // The example loop's name for a loss's target that layer `made` makes: a
    // Monotonic Alignment's durations, a Duration Average's values; with its
    // node id when the graph has several of its type.
    std::string MadeTargetName(const MLNode& made) const {
        const auto of_type = std::count_if(nodes_.begin(), nodes_.end(), [&](const MLNode& n) { return n.type == made.type; });
        return (made.type == NodeType::DurationAverage ? "average_pitch" : "aligned_durations") +
               (of_type == 1 ? std::string() : "_" + std::to_string(made.id));
    }
    // Why `framework` does not write this graph: on named pins (PyTorch,
    // given the parts the model reads), or with several losses (TOFIX251
    // 251.15: PyTorch); empty when it does.
    std::optional<std::string> FindExportRefusal(CodeFramework framework) const;
};

}  // namespace

void GraphCodeExporter::ReadSequenceLayers(const std::function<const TrainingConfiguration&()>& compiled) {
    sequence_section_.reset();
    sequence_section_refusal_.clear();
    rows_as_steps_.clear();
    steps_layers_.clear();
    graph_steps_node_ = -1;
    const auto any_node = [&](auto matches) {
        return std::any_of(nodes_.begin(), nodes_.end(), [&](const MLNode& n) { return matches(n.type); });
    };
    const bool windows = any_node([](NodeType type) { return IsSequenceSectionWindow(type); });
    const bool recurrent_on_series =
        any_node([](NodeType type) { return type == NodeType::TimeSeriesWindow; }) && any_node([](NodeType type) {
            return IsRecurrentLayer(type);
        });
    if (!windows && !recurrent_on_series) return;
    const TrainingConfiguration& config = compiled();
    for (const CompiledGraphEdge& edge : config.graph_plan.edges)
        if (edge.rows_as_steps.size() == 2) {
            rows_as_steps_[edge.to_node_id] = edge.rows_as_steps[1];
            graph_steps_node_ = edge.to_node_id;
        }
    if (const auto rows = ChainRowsAsSteps(config); !rows.empty()) rows_as_steps_[config.layers.front().node_id] = rows[1];
    // Without a loss the compiler has no plan of the branches, and nothing says
    // whose steps a layer reads.
    const bool no_plan = !config.graph_plan.available && FirstBranchNode(ReadModelGraph(TopologicalSort()));
    for (const MLNode& node : nodes_)
        if (no_plan && (IsSequenceSectionWindow(node.type) || IsRecurrentLayer(node.type))) {
            sequence_section_refusal_ = EffectiveNodeName(node) + ": code export cannot follow the steps it reads; "
                                                                  "give the graph a loss and compile it, then export";
            return;
        }
    if (!windows) return;
    if (RunsOnSequencePaths(config)) {
        const SequencePaths paths = ResolveSequencePaths(config);
        // Rows of one length may meet by any two rules that give them one count.
        const bool reads_lengths = RunHasSequenceLengths(config) || !options_.packed_layer_nodes.empty();
        if (reads_lengths && !paths.differences.empty()) {
            sequence_section_refusal_ = SequenceMergeRefusal(config, paths.differences.front());
            return;
        }
        for (size_t i = 0; i < config.layers.size(); ++i) {
            const CompiledLayer& layer = config.layers[i];
            const auto leaving = paths.outputs.find(layer.node_id);
            if (leaving == paths.outputs.end()) continue;  // the plan does not hold it
            StepsLayer reads;
            reads.path = paths.inputs[i];
            reads.after = leaving->second.rule;
            if (layer.input_shape.size() == 2 && layer.input_shape.back() > 0)
                reads.width = std::to_string(layer.input_shape.back());
            reads.batch_norm = BuildsSequenceBatchNorm(config, i);
            reads.flatten = BuildsSequenceStepsFlatten(config, i);
            reads.pool = PoolsSequenceSteps(config, i);
            if (layer.type == NodeType::PReLU && reads.path.steps &&
                cyxwiz::ReadPReLUConfiguration(layer.parameters).slopes > 1)
                sequence_section_refusal_ = layer.name + ": code export writes a PReLU on a sequence's steps with one "
                                                         "slope only; set its slopes to 1 or train it in Studio";
            steps_layers_[layer.node_id] = std::move(reads);
        }
        for (const MLNode& node : nodes_) {
            if (!IsSequenceSectionWindow(node.type)) continue;
            if (config.RunsOnGraphRuntime()) graph_steps_node_ = node.id;
            if (!steps_layers_.count(node.id))
                sequence_section_refusal_ = EffectiveNodeName(node) + ": code export cannot follow the steps it reads; "
                                                                      "link it into the path to the loss and compile "
                                                                      "the graph, then export";
        }
        return;
    }
    const auto section = ResolveSequenceConvSection(config);
    if (!section) return;
    SequenceSectionExport out;
    out.open_node = config.layers[section->open_index].node_id;
    if (section->close_index < config.layers.size()) out.close_node = config.layers[section->close_index].node_id;
    out.from_rows = section->from_rows;
    if (out.from_rows) {
        const std::vector<size_t> sample = SequenceInputSample(config);
        if (sample.size() != 2) {
            sequence_section_refusal_ = "code export cannot tell how the input rows split into channels and "
                                        "steps for the Conv1D; load the data and export again";
            return;
        }
        out.row_channels = sample[1];
    }
    sequence_section_ = out;
}

std::string GraphCodeExporter::StepsLayerLines(const MLNode& node, const StepsLayer& reads, bool masked,
                                               const std::string& lengths, int& layer_idx, StepsHelpers& uses) const {
    const auto own_steps = [&](const SequenceLengthRule& rule) {
        if (rule.KeepsEveryLength()) return lengths;
        uses.after = true;
        return "steps_after(" + lengths + ", " + std::to_string(rule.add) + ", " + std::to_string(rule.stride) + ", " +
               std::to_string(rule.shortest) + ")";
    };
    const auto past = [&](const SequenceLengthRule& rule) {
        uses.past = true;
        return "past_steps(x, " + own_steps(rule) + ")";
    };
    const auto layer = [&layer_idx] { return "self.layer" + std::to_string(layer_idx++); };
    const SequenceLengthRule& rule = reads.path.rule;

    if (IsSequenceSectionWindow(node.type)) {
        const std::string run =
            "        x = " + layer() + "(x.transpose(1, 2)).transpose(1, 2)  # over [batch, channels, steps]\n";
        if (!masked) return run;
        return "        x = x.masked_fill(" + past(rule) + "[..., None], " +
               (node.type == NodeType::MaxPool1D ? "float('-inf')" : "0.0") + ")  # the padding after each row's own steps\n" +
               run + "        x = x.masked_fill(" + past(reads.after) + "[..., None], 0.0)\n";
    }
    if (reads.batch_norm) {
        if (!masked)
            return "        x = " + layer() + "(x.transpose(1, 2)).transpose(1, 2)  # each channel over the batch's steps\n";
        return "        real = ~" + past(rule) + "\n        x = x.new_zeros(x.shape).index_put((real,), " + layer() +
               "(x[real]))  # each channel over the real steps only, 0 after them\n";
    }
    if (reads.flatten)
        return (masked ? "        x = x.masked_fill(" + past(rule) + "[..., None], 0.0)\n" : std::string()) +
               "        x = torch.flatten(x.transpose(1, 2), 1)  # one channel's steps after another's\n";
    if (!masked || rule.KeepsEveryLength()) return {};

    // The windows before it may leave a row no step at all: the Engine gives
    // 0 there and no gradient; torch refuses to pack such a row.
    const std::string own = "        own = " + own_steps(rule) + "  # each row's own steps here, 0 for a row too short\n";
    switch (node.type) {
        case NodeType::LSTM:
        case NodeType::GRU:
        case NodeType::RNN: {
            const bool every_step = PythonBoolLiteral(GetParamOrDefault(node, "return_sequences", "false")) == "True";
            return own + "        padded_steps = x.size(1)\n" +
                   PackedRecurrentLines(RecurrentCallLine(node, layer()), "own.clamp(min=1)", "padded_steps") +
                   RecurrentLastStepLine(node, true) + "        x = torch.where(own.to(x.device)[:, None" +
                   (every_step ? ", None" : "") + "] > 0, x, 0.0)  # a row with no step gives 0 and no gradient\n";
        }
        case NodeType::TransformerEncoder:
            uses.attend = uses.encode = true;
            return "        x = encode_steps(" + layer() + ", x, " + past(rule) + ")\n";
        case NodeType::MultiHeadAttention:
            uses.attend = true;
            return "        x = attend_steps(" + layer() + ", x, " + past(rule) + ")\n";
        case NodeType::AttentivePool:
        case NodeType::SqueezeExcitation:
            return "        x = " + layer() + "(x, " + own_steps(rule) + ")  # each row's own steps here\n";
        default:
            break;
    }
    if (!reads.pool) return {};
    return own + SequencePoolLines(node, true, "own") +
           (GlobalPoolStatisticOr(node.type, node.parameters) == SequencePoolStatistic::Max
                ? "        x = torch.where(own.to(x.device)[:, None] > 0, x, 0.0)  # a row with no step gives 0\n"
                : "");
}

std::optional<std::string> GraphCodeExporter::FindSequenceSectionRefusal(const std::vector<int>& sorted_ids) const {
    for (const int node_id : sorted_ids)
        if (const MLNode* node = FindNodeById(node_id); node && IsSequenceSectionWindow(node->type))
            return EffectiveNodeName(*node) + ": code export writes Conv1D and Max / Avg Pool 1D for PyTorch only "
                                              "yet; export PyTorch or train it in Studio";
    return std::nullopt;
}

GraphCodeExport GraphCodeExporter::Export(CodeFramework framework) {
    GraphCodeExport out;
    if (nodes_.empty()) {
        error_ = "No model nodes to export.";
        return out;
    }
    std::vector<int> sorted_ids = TopologicalSort();
    if (sorted_ids.empty()) {
        error_ = "Cannot order the graph. Check for cycles or invalid links.";
        spdlog::error("{}", error_);
        return out;
    }
    // The model the Engine trains: without the activation the loss applies
    // itself (loss_prediction_form.h), which the compiler decides; a caller
    // that compiled the graph already passes it.
    // At most one compile for what the caller did not give.
    std::optional<TrainingConfiguration> compile;
    const auto compiled = [&]() -> const TrainingConfiguration& {
        if (!compile)
            compile = GraphCompiler{}.Compile(nodes_, links_, /*allow_unloaded_data=*/true,
                                              GraphCompiler::Purpose::CodeExport);
        return *compile;
    };
    left_out_node_id_ = options_.output_activation_left_out_node_id ? *options_.output_activation_left_out_node_id
                                                                     : compiled().output_activation_left_out_node_id;
    sorted_ids.erase(std::remove(sorted_ids.begin(), sorted_ids.end(), left_out_node_id_), sorted_ids.end());
    // A Data Loader with pins of its own (TOFIX222): PyTorch takes each part
    // the model reads as an argument, from the caller's compile or from one here.
    named_source_ = nullptr;
    clean_loss_ = nullptr;
    sample_rate_ = 0;
    named_inputs_.clear();
    made_lengths_.clear();
    padded_targets_.clear();
    for (const int id : sorted_ids) {
        const MLNode* node = FindNodeById(id);
        if (!node || node->type != NodeType::DataLoader) continue;
        // Saved pins may also be a table's Data and Labels: the compile knows.
        if (node->parameters.count(kPinsParameter) > 0 && !compiled().loader_pins.Empty() && compiled().field_node_id == id) {
            named_source_ = node;
            break;
        }
    }
    for (const MLNode* loss : ExportLosses()) {
        if (named_source_ || !LossReadsTargetLengths(loss->type)) continue;
        if (const NodeLink* clips = ClipsWireInto(*loss, LossTargetsPin(*loss), nodes_, links_)) {
            named_source_ = FindNodeById(clips->from_node);
            clean_loss_ = loss;
        }
    }
    if (framework == CodeFramework::PyTorch &&
        std::any_of(nodes_.begin(), nodes_.end(),
                    [](const MLNode& n) { return n.type == NodeType::MultiResolutionStftLoss; }))
        if (const auto clips = GraphAudioClipsOf(compiled().dataset_name)) sample_rate_ = clips->sample_rate;
    if (named_source_ && framework == CodeFramework::PyTorch) {
        named_inputs_ = options_.named_inputs;
        made_lengths_ = options_.made_lengths;
        padded_targets_ = options_.padded_targets;
        if (named_inputs_.empty()) {
            CodeExportOptions found;
            AddSequenceLengthsToExport(compiled(), found);
            named_inputs_ = std::move(found.named_inputs);
            made_lengths_ = std::move(found.made_lengths);
            padded_targets_ = std::move(found.padded_targets);
        }
    }
    modules_.clear();
    counted_classes_.clear();
    for (const int id : sorted_ids) {
        const MLNode* node = framework == CodeFramework::PyTorch || framework == CodeFramework::PyCyxWiz
                                 ? FindNodeById(id) : nullptr;
        if (!node || node->type != NodeType::CosineDense ||
            GetParamOrDefault(*node, kCosineClassesParameter, "train") == kCosineClassesTyped)
            continue;
        for (const CompiledLayer& layer : compiled().layers)
            if (layer.node_id == id && layer.units > 0) counted_classes_[id] = layer.units;
    }
    pair_forms_.clear();
    for (const MLNode* loss : ExportLosses())
        if (framework == CodeFramework::PyTorch && LossComparesPairs(loss->type))
            for (const CompiledLoss& run : compiled().losses)
                if (const auto form = run.params.find(kPairFormParameter); run.node_id == loss->id && form != run.params.end())
                    pair_forms_[loss->id] = form->second;
    ReadSequenceLayers(compiled);
    const bool compiled_optimizer = std::any_of(nodes_.begin(), nodes_.end(),
                                               [](const MLNode& n) { return UsesCompiledOptimizer(n.type); });
    // All per-update schedules use the compiler's Float32 ratios. Rounding
    // the original text instead can select a different first learning rate.
    const auto* legacy = !compiled_optimizer && framework == CodeFramework::PyTorch ? FindExportOptimizerNode() : nullptr;
    if (compiled_optimizer || (legacy && GetParamOrDefault(*legacy, "lr_schedule", "none") != "none")) {
        const auto& config = compiled();
        const auto* selected = FindNodeById(config.optimizer_node_id);
        if (!selected || config.optimizer_type != selected->type ||
            (compiled_optimizer ? !UsesCompiledOptimizer(selected->type) : selected != legacy)) {
            out.code = BlockedCodegenConfiguration("Optimizer", "Connect one supported optimizer to the training loss");
            return out;
        }
        for (const auto& issue : config.issues) {
            if (issue.level != IssueLevel::Error) continue;
            // A second optimizer or scheduler carries its own diagnostic,
            // even when the selected optimizer itself is valid.
            const auto* failed = FindNodeById(issue.node_id);
            const auto state_pin = [](const NodePin& pin) { return pin.type == PinType::Optimizer; };
            if (issue.node_id == selected->id ||
                (failed && (std::any_of(failed->inputs.begin(), failed->inputs.end(), state_pin) ||
                            std::any_of(failed->outputs.begin(), failed->outputs.end(), state_pin)))) {
                out.code = BlockedCodegenConfiguration("Optimizer", config.GetOptimizerName() + ": " + issue.message);
                return out;
            }
        }
        warmup_ratio_ = config.warmup_ratio;
        min_lr_ratio_ = config.min_lr_ratio;
        if (compiled_optimizer) {
            try {
                selected_optimizer_ = OptimizerForTarget(config, framework);
            } catch (const std::invalid_argument& error) {
                out.code = BlockedCodegenConfiguration("Optimizer", error.what());
                return out;
            }
        }
    }
    // Preserve the compile that resolved the token classifier's shape,
    // loss, optimizer and padding readers.
    const TrainingConfiguration* bert = nullptr;
    if (framework == CodeFramework::PyCyxWiz) {
        const bool declared = std::any_of(nodes_.begin(), nodes_.end(), [](const MLNode& node) {
            return node.type == NodeType::DataInput && GetParamOrDefault(node, "model_family", "") == "bert_encoder";
        });
        if (declared || std::any_of(nodes_.begin(), nodes_.end(), [](const MLNode& node) {
                return node.type == NodeType::TransformerEncoder;
            })) {
            const auto& config = compiled();
            const auto& contract = config.bert_encoder_graph;
            if (declared || (contract.detected && contract.has_token_embedding)) bert = &config;
        }
    }
    if (!bert && sorted_ids.size() >= 6 && left_out_node_id_ < 0) {
        const auto* first = FindNodeById(sorted_ids.front());
        if (first && first->type == NodeType::DataInput && GetParamOrDefault(*first, "file_type", "") == "csv") {
            std::vector<const MLNode*> order;
            order.reserve(sorted_ids.size());
            for (int id : sorted_ids) {
                const auto* node = FindNodeById(id);
                if (!node) {
                    error_ = "CSV graph contains a missing node.";
                    return out;
                }
                order.push_back(node);
            }
            csv_ = csv_export::Read(order, links_, selected_optimizer_ ? &*selected_optimizer_ : nullptr, !named_source_);
            if (!csv_.error.empty()) {
                out.code = BlockedCodegenConfiguration("CSV training", csv_.error);
                return out;
            }
        }
    }
    // A script that reads the file scales by itself (csv_classifier_export.h).
    normalize_.reset();
    for (const MLNode& node : nodes_) {
        if (node.type != NodeType::Normalize || !csv_.settings.empty() || !AudioStepsNote(nodes_, links_).empty() ||
            std::none_of(links_.begin(), links_.end(), [&](const NodeLink& link) { return link.from_node == node.id; }))
            continue;
        normalize_ = compiled().preprocessing;
        if (!normalize_->has_normalization) normalize_->norm_node_name = node.name;
        normalizes_pictures_ = compiled().preprocessing_domain == PreprocessingDomain::Image ||
                               compiled().loader_pins.PicturesOf(normalize_->norm_part) != nullptr;
        const GraphPreprocessingConfig* kept = options_.trained_preprocessing;
        if (kept && kept->norm_measured && normalize_->NormalizeMeasuresAtRunStart() && kept->norm_statistics == "training" &&
            kept->norm_node_id == normalize_->norm_node_id && kept->norm_part == normalize_->norm_part &&
            kept->norm_per_channel == normalize_->norm_per_channel && kept->norm_per_column == normalize_->norm_per_column)
            normalize_ = *kept;
        break;
    }
    if (selected_optimizer_ && framework == CodeFramework::PyCyxWiz && csv_.settings.empty()) {
        out.code = BlockedCodegenConfiguration("PyCyxWiz", selected_optimizer_->name +
                                                " training export requires a supported dense CSV graph");
        return out;
    }
    switch (framework) {
        case CodeFramework::PyTorch: out.code = GeneratePyTorchCode(sorted_ids); break;
        case CodeFramework::TensorFlow: out.code = GenerateTensorFlowCode(sorted_ids); break;
        case CodeFramework::Keras: out.code = GenerateKerasCode(sorted_ids); break;
        case CodeFramework::PyCyxWiz: out.code = GeneratePyCyxWizCode(sorted_ids, bert); break;
    }
    for (const int id : sorted_ids)
        if (const MLNode* node = FindNodeById(id); node && node->type == NodeType::DataLoader) {
            out.code = LoaderSettingsComment(node->parameters) + out.code;
            break;
        }
    if (framework == CodeFramework::PyTorch) out.modules = modules_;
    return out;
}

std::optional<std::string> GraphCodeExporter::FindExportRefusal(CodeFramework framework) const {
    if (framework == CodeFramework::TensorFlow || framework == CodeFramework::Keras) {
        for (const auto& node : nodes_) {
            if (node.type == NodeType::TensorIndexSelect || node.type == NodeType::Squeeze)
                return EffectiveNodeName(node) + ": this exporter cannot write " + NodeTypeLabel(node.type) +
                       ". Use PyCyxWiz for inference or train in Studio.";
        }
    }
    if (clean_loss_) {
        const std::string loss = EffectiveNodeName(*clean_loss_);
        if (framework != CodeFramework::PyTorch)
            return loss + " compares sounds, and code export writes that for PyTorch only yet; export PyTorch or train it "
                          "in Studio";
        if (named_inputs_.empty())
            return loss + ": code export finds no sound that the model reads; compile the graph to see why";
    } else if (named_source_) {
        std::string pins;
        for (const auto& pin : named_source_->outputs) pins += (pins.empty() ? "" : ", ") + pin.name;
        if (framework != CodeFramework::PyTorch)
            return EffectiveNodeName(*named_source_) + ": code export writes a graph on a Data Loader's named pins (" +
                   pins + ") for PyTorch only yet; export PyTorch or train it in Studio";
        if (named_inputs_.empty())
            return EffectiveNodeName(*named_source_) + ": code export finds no named pin (" + pins +
                   ") that the model reads; wire a part to a model layer, and compile the graph to see why";
    }
    if (const MLNode* node = rows_as_steps_.empty() ? nullptr : FindNodeById(rows_as_steps_.begin()->first);
        node && framework != CodeFramework::PyTorch)
        return EffectiveNodeName(*node) + " reads the data's rows as time steps, and code export writes that for "
                                          "PyTorch only yet; export PyTorch or train it in Studio";
    // Several losses (an extension loss trains alone: Compile refuses it
    // beside another): PyTorch writes each loss and their weighted sum.
    const std::vector<const MLNode*> losses = ExportLosses();
    for (const MLNode* loss : losses) {
        if (loss->type != NodeType::FocalLoss) continue;
        if (framework != CodeFramework::PyTorch)
            return EffectiveNodeName(*loss) + " uses Focal Loss. Choose PyTorch export or train in Studio.";
        try {
            (void)FocalCriterionSetup(*loss);
        } catch (const std::exception& e) {
            return EffectiveNodeName(*loss) + ": " + e.what();
        }
    }
    if (losses.size() > 1 && framework != CodeFramework::PyTorch) {
        std::string listed;
        for (const MLNode* loss : losses) listed += (listed.empty() ? "'" : ", '") + EffectiveNodeName(*loss) + "'";
        return "code export writes a graph with several losses (" + std::to_string(losses.size()) + ": " + listed +
               ") for PyTorch only; export PyTorch or train it in Studio";
    }
    return std::nullopt;
}

// An RL graph: Environment, Policy Head, Value Head, PPO (TOFIX195 S4.3)
bool GraphCodeExporter::IsRLGraph(const std::vector<int>& sorted_ids) const {
    for (int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (node && cyxwiz::IsRLGraphNode(node->type)) return true;
    }
    return false;
}

namespace {

std::string PyString(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '\\' || c == '"') out += '\\';
        out += c;
    }
    return out + "\"";
}

// SB3 MlpPolicy takes the Dense widths and one activation function
std::string NetArch(const std::vector<cyxwiz::CompiledLayer>& layers, std::string& activation,
                    std::vector<std::string>& notes) {
    std::string widths;
    for (const auto& l : layers) {
        if (l.type == gui::NodeType::Dense) {
            widths += (widths.empty() ? "" : ", ") + std::to_string(l.units);
            continue;
        }
        const char* fn = l.type == gui::NodeType::Tanh        ? "nn.Tanh"
                         : l.type == gui::NodeType::ReLU      ? "nn.ReLU"
                         : l.type == gui::NodeType::LeakyReLU ? "nn.LeakyReLU"
                         : l.type == gui::NodeType::GELU      ? "nn.GELU"
                         : l.type == gui::NodeType::ELU       ? "nn.ELU"
                         : l.type == gui::NodeType::Sigmoid   ? "nn.Sigmoid"
                         : l.type == gui::NodeType::Swish     ? "nn.SiLU"
                                                              : nullptr;
        if (!fn) {
            notes.push_back(l.name + " has no MlpPolicy equivalent and is left out");
            continue;
        }
        if (activation.empty()) activation = fn;
        else if (activation != fn) notes.push_back(l.name + ": MlpPolicy uses one activation, " + activation);
    }
    return "[" + widths + "]";
}

// The environment lines every learner's script shares: the plugin that offers
// it (plugin_dir: its folder, empty when it is not loaded), the copies and the
// normalisation
std::string RLEnvironmentCode(const cyxwiz::RLTrainingConfiguration& rl, const std::string& plugin_dir,
                              uint64_t seed, bool norm_obs, bool norm_reward, float gamma) {
    const size_t colon = rl.environment_key.find(':');
    const std::string provider = colon == std::string::npos ? "" : rl.environment_key.substr(0, colon);
    std::string settings;
    std::string code;
    for (const auto& [k, v] : rl.environment_settings) {
        if (k == cyxwiz::rl::kEngineTermsSetting)  // run by the Engine, not by the environment
            code += "# The task's Python terms run in the Engine only: this script trains without them, so\n"
                    "# what it rewards, or what its policy observes, is not all that the graph's does.\n";
        else settings += ", " + k + "=" + PyString(v);
    }
    if (!provider.empty() && provider != "cyxwiz.builtin") {
        code += plugin_dir.empty() ? "# Load the plugin that offers it: rl.load_plugin(<its folder>)\n"
                                   : "rl.load_plugin(" + PyString(plugin_dir) + ")\n";  // escaped, so not raw
    }
    code += "env = make_vec_env(lambda: rl.Env(" + PyString(rl.environment.id) + settings + "), n_envs=" +
            std::to_string(rl.copies) + ", seed=" + std::to_string(seed) + ")\n";
    if (norm_obs || norm_reward)
        code += std::string("env = VecNormalize(env, norm_obs=") + (norm_obs ? "True" : "False") +
                ", norm_reward=" + (norm_reward ? "True" : "False") + ", gamma=" + PyNumber(gamma) + ")\n";
    return code + "\n";
}

// model.learn, stopping at the target return when one is set, then the saves
std::string RLLearnCode(const char* prefix, const std::string& environment, int64_t total_timesteps,
                        float target_return, bool normalized) {
    std::string code;
    if (!std::isnan(target_return)) {
        code += "\nclass StopAtReturn(BaseCallback):\n";
        code += "    \"\"\"Stop once the last 100 episodes average the target.\"\"\"\n\n";
        code += "    def _on_step(self):\n";
        code += "        buffer = self.model.ep_info_buffer\n";
        code += "        return not (len(buffer) >= 100 and sum(e[\"r\"] for e in buffer) / len(buffer) >= " +
                PyNumber(target_return) + ")\n\n\n";
        code += "model.learn(total_timesteps=" + std::to_string(total_timesteps) + ", callback=StopAtReturn())\n";
    } else {
        code += "model.learn(total_timesteps=" + std::to_string(total_timesteps) + ")\n";
    }
    code += "model.save(" + PyString(std::string(prefix) + "_" + environment) + ")\n";
    if (normalized)
        code += "env.save(" + PyString(std::string(prefix) + "_" + environment + "_vecnormalize.pkl") + ")\n";
    return code;
}

// What SAC's, TD3's and DQN's scripts open with: what they train, the
// imports (TD3's action noise adds numpy and NormalActionNoise), the
// environment and the notes on the layers
template <class Config>
std::string OffPolicyScriptStart(const char* learner, const cyxwiz::RLTrainingConfiguration& rl,
                                 const std::string& plugin_dir, const Config& c,
                                 const std::vector<std::string>& notes, bool action_noise = false) {
    std::string code;
    code += std::string("# ") + learner + " on " + rl.environment.id + " x " + std::to_string(rl.copies) +
            ", from the CyxWiz graph.\n";
    code += "# Stable-Baselines3 on the Engine's own environments (pycyxwiz.rl): the same physics,\n";
    code += std::string("# layers and settings as the graph's ") + learner + " node.\n";
    code += "# Needs numpy, gymnasium, torch and stable_baselines3 (the Engine's python-embed has them).\n\n";
    if (action_noise) code += "import numpy as np\n";
    code += "import torch.nn as nn\n";
    code += std::string("from stable_baselines3 import ") + learner + "\n";
    if (!std::isnan(c.target_return)) code += "from stable_baselines3.common.callbacks import BaseCallback\n";
    code += "from stable_baselines3.common.env_util import make_vec_env\n";
    if (action_noise) code += "from stable_baselines3.common.noise import NormalActionNoise\n";
    if (c.normalize_observations) code += "from stable_baselines3.common.vec_env import VecNormalize\n";
    code += "from pycyxwiz import rl\n\n";
    code += RLEnvironmentCode(rl, plugin_dir, c.seed, c.normalize_observations, false, c.gamma);
    for (const auto& n : notes) code += "# " + n + "\n";
    return code;
}

// model = <learner>( and the keyword arguments the three share, buffer_size to gradient_steps
template <class Config>
std::string OffPolicyModelStart(const char* learner, const Config& c) {
    std::string code = std::string("model = ") + learner + "(\n";
    code += "    \"MlpPolicy\",\n    env,\n";
    code += "    buffer_size=" + std::to_string(c.buffer_size) + ",\n";
    code += "    learning_starts=" + std::to_string(c.learning_starts) + ",\n";
    code += "    batch_size=" + std::to_string(c.batch_size) + ",\n";
    code += "    learning_rate=" + PyNumber(c.learning_rate) + ",\n";
    code += "    gamma=" + PyNumber(c.gamma) + ",\n";
    code += "    tau=" + PyNumber(c.tau) + ",\n";
    code += "    train_freq=" + std::to_string(c.train_freq) + ",\n";
    code += "    gradient_steps=" + std::to_string(c.gradient_steps) + ",\n";
    return code;
}

// Their last keyword arguments (the seed, the CPU, verbose), then learning
// and the saves; prefix names the saved files ("sac")
template <class Config>
std::string OffPolicyModelEnd(const char* prefix, const cyxwiz::RLTrainingConfiguration& rl, const Config& c,
                              const std::string& before_learning = {}) {
    std::string code = "    seed=" + std::to_string(c.seed) + ",\n";
    code += "    device=\"cpu\",\n    verbose=1,\n)\n\n";
    return code + before_learning +
           RLLearnCode(prefix, rl.environment.id, c.total_timesteps, c.target_return, c.normalize_observations);
}

// SAC's and TD3's policy_kwargs: the policy and Q widths with one activation
// (the policy's, as MlpPolicy has one)
std::string TwinQPolicyKwargs(const cyxwiz::RLTrainingConfiguration& rl, std::vector<std::string>& notes) {
    std::string policy_act, q_act;
    const std::string pi = NetArch(rl.policy_layers, policy_act, notes);
    const std::string qf = NetArch(rl.q_layers, q_act, notes);
    if (!q_act.empty() && !policy_act.empty() && q_act != policy_act)
        notes.push_back("the Q layers' " + q_act + " becomes " + policy_act + " (MlpPolicy has one activation)");
    const std::string activation = policy_act.empty() ? (q_act.empty() ? "nn.Identity" : q_act) : policy_act;
    return "    policy_kwargs=dict(net_arch=dict(pi=" + pi + ", qf=" + qf + "), activation_fn=" + activation + "),\n";
}

// Stable-Baselines3's SAC on the graph's environment, layers and settings
std::string SacCode(const cyxwiz::RLTrainingConfiguration& rl, const std::string& plugin_dir) {
    const auto& c = rl.sac;
    std::vector<std::string> notes;
    const std::string policy_kwargs = TwinQPolicyKwargs(rl, notes);
    std::string code = OffPolicyScriptStart("SAC", rl, plugin_dir, c, notes);
    // SB3: "auto" learns the weight from 1.0, "auto_<x>" from x; a number keeps it fixed
    const std::string ent_coef = !c.ent_coef_auto      ? PyNumber(c.ent_coef)
                                 : c.ent_coef == 1.0f ? std::string("\"auto\"")
                                                      : "\"auto_" + PyNumber(c.ent_coef) + "\"";
    code += OffPolicyModelStart("SAC", c);
    code += "    target_update_interval=" + std::to_string(c.target_update_interval) + ",\n";
    code += "    ent_coef=" + ent_coef + ",\n";
    code += "    target_entropy=" + (c.target_entropy_auto ? std::string("\"auto\"") : PyNumber(c.target_entropy)) +
            ",\n";
    code += policy_kwargs;
    return code + OffPolicyModelEnd("sac", rl, c);
}

std::string Td3Code(const cyxwiz::RLTrainingConfiguration& rl, const std::string& plugin_dir) {
    const auto& c = rl.td3;
    std::vector<std::string> notes;
    const std::string policy_kwargs = TwinQPolicyKwargs(rl, notes);
    std::string code = OffPolicyScriptStart("TD3", rl, plugin_dir, c, notes, c.action_noise);
    if (c.action_noise) {
        // SB3 adds it to the actions scaled to [-1, 1], one draw per copy
        code += "n_actions = env.action_space.shape[-1]\n";
        code += "action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=" + PyNumber(c.action_noise_std) +
                " * np.ones(n_actions))\n\n";
    }
    code += OffPolicyModelStart("TD3", c);
    code += "    policy_delay=" + std::to_string(c.policy_delay) + ",\n";
    code += "    target_policy_noise=" + PyNumber(c.target_policy_noise) + ",\n";
    code += "    target_noise_clip=" + PyNumber(c.target_noise_clip) + ",\n";
    code += std::string("    action_noise=") + (c.action_noise ? "action_noise" : "None") + ",\n";
    code += policy_kwargs;
    std::string warmup;
    if (c.actor_warmup_updates > 0) {
        // SB3 resets both rates per train() call. Count actual actor optimizer
        // steps so gradient_steps and policy_delay cannot change the ramp.
        warmup = "actor_warmup_updates = " + std::to_string(c.actor_warmup_updates) + "\n"
                 "def warm_up_actor(optimizer, args, kwargs):\n"
                 "    for group in optimizer.param_groups:\n"
                 "        step = group.get('actor_updates', 0) + 1\n"
                 "        group['actor_updates'] = step\n"
                 "        group['lr'] = model.learning_rate * min(1.0, step / actor_warmup_updates)\n\n"
                 "model.actor.optimizer.register_step_pre_hook(warm_up_actor)\n\n";
    }
    return code + OffPolicyModelEnd("td3", rl, c, warmup);
}

// Stable-Baselines3's DQN on the graph's environment, Q layers and settings
std::string DqnCode(const cyxwiz::RLTrainingConfiguration& rl, const std::string& plugin_dir) {
    const auto& c = rl.dqn;
    std::vector<std::string> notes;
    std::string q_act;
    const std::string qf = NetArch(rl.q_layers, q_act, notes);
    const std::string activation = q_act.empty() ? "nn.Identity" : q_act;
    std::string code = OffPolicyScriptStart("DQN", rl, plugin_dir, c, notes);
    code += OffPolicyModelStart("DQN", c);
    code += "    target_update_interval=" + std::to_string(c.target_update_interval) + ",\n";
    code += "    exploration_fraction=" + PyNumber(c.exploration_fraction) + ",\n";
    code += "    exploration_initial_eps=" + PyNumber(c.exploration_initial_eps) + ",\n";
    code += "    exploration_final_eps=" + PyNumber(c.exploration_final_eps) + ",\n";
    code += "    max_grad_norm=" + PyNumber(c.max_grad_norm) + ",\n";
    code += "    policy_kwargs=dict(net_arch=" + qf + ", activation_fn=" + activation + "),\n";
    return code + OffPolicyModelEnd("dqn", rl, c);
}

}  // namespace

// Stable-Baselines3's PPO (or SAC, TD3 or DQN) on the graph's environment (through pycyxwiz.rl,
// the Engine's own physics), layers and settings: the code of the run Train
// starts in the Engine.
std::string GraphCodeExporter::GenerateRLCode(const std::vector<int>& /*sorted_ids*/) const {
    cyxwiz::GraphCompiler compiler;
    const auto config = compiler.Compile(nodes_, links_, /*allow_unloaded_data=*/false,
                                         cyxwiz::GraphCompiler::Purpose::CodeExport);
    if (!config.rl) {
        std::string reasons;
        for (const auto& issue : config.issues)
            if (issue.level == cyxwiz::IssueLevel::Error)
                reasons += (reasons.empty() ? "" : "; ") + (issue.node_name.empty() ? "" : issue.node_name + ": ") +
                           issue.message;
        return BlockedCodegenConfiguration("PyTorch", "the RL graph does not compile yet: " + reasons);
    }
    const auto& rl = *config.rl;
    const size_t colon = rl.environment_key.find(':');
    const std::string provider = colon == std::string::npos ? "" : rl.environment_key.substr(0, colon);
    std::string plugin_dir;
    if (options_.plugin_dir) plugin_dir = options_.plugin_dir(provider);
    if (rl.algorithm == cyxwiz::RLAlgorithm::SAC) return SacCode(rl, plugin_dir);
    if (rl.algorithm == cyxwiz::RLAlgorithm::TD3) return Td3Code(rl, plugin_dir);
    if (rl.algorithm == cyxwiz::RLAlgorithm::DQN) return DqnCode(rl, plugin_dir);
    const auto& c = rl.ppo;
    std::vector<std::string> notes;
    std::string policy_act, value_act;
    const std::string pi = NetArch(rl.policy_layers, policy_act, notes);
    const std::string vf = NetArch(rl.value_layers, value_act, notes);
    if (!value_act.empty() && !policy_act.empty() && value_act != policy_act)
        notes.push_back("the value layers' " + value_act + " becomes " + policy_act + " (MlpPolicy has one activation)");
    const std::string activation = policy_act.empty() ? (value_act.empty() ? "nn.Identity" : value_act) : policy_act;

    std::string code;
    code += "# PPO on " + rl.environment.id + " x " + std::to_string(rl.copies) + ", from the CyxWiz graph.\n";
    code += "# Stable-Baselines3 on the Engine's own environments (pycyxwiz.rl): the same physics,\n";
    code += "# layers and settings the Engine's PPO trains with when you press Train.\n";
    code += "# Needs numpy, gymnasium, torch and stable_baselines3 (the Engine's python-embed has them).\n\n";
    code += "import torch.nn as nn\n";
    code += "from stable_baselines3 import PPO\n";
    if (!std::isnan(c.target_return)) code += "from stable_baselines3.common.callbacks import BaseCallback\n";
    code += "from stable_baselines3.common.env_util import make_vec_env\n";
    if (c.normalize_observations || c.normalize_rewards)
        code += "from stable_baselines3.common.vec_env import VecNormalize\n";
    code += "from pycyxwiz import rl\n\n";
    code += RLEnvironmentCode(rl, plugin_dir, c.seed, c.normalize_observations, c.normalize_rewards, c.gamma);
    for (const auto& n : notes) code += "# " + n + "\n";
    code += "model = PPO(\n";
    code += "    \"MlpPolicy\",\n    env,\n";
    code += "    n_steps=" + std::to_string(c.n_steps) + ",\n";
    code += "    batch_size=" + std::to_string(c.batch_size) + ",\n";
    code += "    n_epochs=" + std::to_string(c.n_epochs) + ",\n";
    code += "    learning_rate=" + PyNumber(c.learning_rate) + ",\n";
    code += "    gamma=" + PyNumber(c.gamma) + ",\n";
    code += "    gae_lambda=" + PyNumber(c.gae_lambda) + ",\n";
    code += "    clip_range=" + PyNumber(c.loss.clip_range) + ",\n";
    code += "    clip_range_vf=" + (c.loss.clip_range_vf > 0.0f ? PyNumber(c.loss.clip_range_vf) : std::string("None")) + ",\n";
    code += "    ent_coef=" + PyNumber(c.loss.ent_coef) + ",\n";
    code += "    vf_coef=" + PyNumber(c.loss.vf_coef) + ",\n";
    code += "    max_grad_norm=" + PyNumber(c.max_grad_norm > 0.0f ? c.max_grad_norm : 1e9) + ",\n";
    code += std::string("    normalize_advantage=") + (c.loss.normalize_advantage ? "True" : "False") + ",\n";
    code += "    policy_kwargs=dict(net_arch=dict(pi=" + pi + ", vf=" + vf + "), activation_fn=" + activation +
            (rl.environment.OneChoice() ? std::string() : ", log_std_init=" + PyNumber(c.log_std_init)) + "),\n";
    code += "    seed=" + std::to_string(c.seed) + ",\n";
    code += "    device=\"cpu\",\n    verbose=1,\n)\n\n";
    return code + RLLearnCode("ppo", rl.environment.id, c.total_timesteps, c.target_return,
                              c.normalize_observations || c.normalize_rewards);
}

std::optional<std::string>
GraphCodeExporter::FindDenseActivationConfigurationError(
    const std::vector<int>& sorted_ids) const {
    for (const int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (!node) continue;
        if (node->type == NodeType::PReLU) {
            const auto prelu = cyxwiz::ReadPReLUConfiguration(node->parameters);
            if (!prelu.error.empty()) return EffectiveNodeName(*node) + ": " + prelu.error;
        }
        if (const auto error =
                cyxwiz::ResolveInvalidDenseActivationConfigurationReason(
                    node->type, node->parameters)) {
            return EffectiveNodeName(*node) + ": " + *error;
        }
    }
    return std::nullopt;
}

std::optional<std::string>
GraphCodeExporter::FindUnsupportedSequentialLayerError(
    const std::vector<int>& sorted_ids) const {
    for (const int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (!node) continue;
        if (const char* reason =
                cyxwiz::ResolvePipelineUnsupportedSequentialModelLayerReason(
                    node->type)) {
            return EffectiveNodeName(*node) + ": " + reason;
        }
        if (node->type == NodeType::CrossAttention) {
            return EffectiveNodeName(*node) +
                   ": code export does not support Cross Attention (a two-input layer) yet; train it in Studio";
        }
        if (node->type == NodeType::LinearAttention) {
            return EffectiveNodeName(*node) +
                   ": code export does not support Linear Attention yet (frameworks have no built-in layer for it); "
                   "train it in Studio";
        }
        if (node->type == NodeType::Conv3D) {
            return EffectiveNodeName(*node) +
                   ": code export does not support Conv3D (volume rows) yet; train it in Studio";
        }
        if (auto refusal = cyxwiz::ExtensionCodeExportRefusal(*node)) return refusal;
        // A pool the Engine refuses to size is refused here too, with its reason.
        if (node->type == NodeType::MaxPool2D || node->type == NodeType::AvgPool2D ||
            node->type == NodeType::AdaptiveAvgPool || IsSequenceSectionWindow(node->type)) {
            try {
                spatial::ResolveGeometry(node->type, node->parameters, 0);
            } catch (const std::invalid_argument& error) {
                return EffectiveNodeName(*node) + ": " + error.what();
            }
        }
        switch (node->type) {
            case NodeType::CenterCrop:
            case NodeType::RandomCrop:
            case NodeType::HorizontalFlip:
            case NodeType::VerticalFlip:
            case NodeType::ImageRotate:
            case NodeType::ColorJitter:
            case NodeType::ImageGaussianBlur:
            case NodeType::Grayscale:
            case NodeType::MorphologyTransform:
            case NodeType::AdvancedAugment:
            case NodeType::AugmentationPreset:
            case NodeType::ImageContrast:
            case NodeType::ImageDenoise:
            case NodeType::ImageSharpen:
            case NodeType::ImageEdges:
            case NodeType::ImageSmooth:
            case NodeType::ImageWarp:
            case NodeType::ImagePyramid:
            case NodeType::ImageFilter:
            case NodeType::ImageGabor:
            case NodeType::RandomResizedCrop:
            case NodeType::RandomAffine:
            case NodeType::RandomPerspective:
            case NodeType::GaussianNoise:
            case NodeType::RandomGrayscale:
                return EffectiveNodeName(*node) +
                       ": code export does not include image transforms yet; train it in Studio";
            case NodeType::QualityAnalyzer:
                return EffectiveNodeName(*node) +
                       ": code export does not include the Quality Analyzer's filter yet; train it in Studio";
            case NodeType::FilterRows:
                // Of recordings: the code holds the model alone, and its note names the filter.
                if (ReadsMediaFiles(*node, nodes_, links_) &&
                    std::none_of(nodes_.begin(), nodes_.end(), [](const MLNode& n) {
                        return n.type == NodeType::DataInput && GetParamOrDefault(n, "file_category", "") == "audio";
                    }))
                    return EffectiveNodeName(*node) +
                           ": code export does not include a Row Filter over pictures yet; train it in Studio";
                break;
            default:
                break;
        }
    }
    return std::nullopt;
}

std::optional<std::string> GraphCodeExporter::FindPyTorchOnlyLayerRefusal(const std::vector<int>& sorted_ids,
                                                                          const char* framework) const {
    for (const int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (!node || !(IsSeveralInputLayer(node->type) || node->type == NodeType::Pitch ||
                       node->type == NodeType::SqueezeExcitation || node->type == NodeType::AttentivePool ||
                       node->type == NodeType::CosineDense || node->type == NodeType::AngularMarginLoss ||
                       LossComparesPairs(node->type)))
            continue;
        return EffectiveNodeName(*node) + ": " + framework + " export does not support " +
               (node->type == NodeType::Pitch ? "the recordings' pitch"
                : node->type == NodeType::MonotonicAlignment || node->type == NodeType::SqueezeExcitation
                    ? NodeTypeLabel(node->type)
                    : "the " + NodeTypeLabel(node->type)) +
               "; export to PyTorch, or train it in Studio";
    }
    return std::nullopt;
}

std::optional<std::string> GraphCodeExporter::FindLayerSettingError(const std::vector<int>& sorted_ids) const {
    for (const int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (!node) continue;
        try {
            if (node->type == NodeType::AttentivePool) {
                (void)ResolveAttentivePool(node->parameters);
            } else if (node->type == NodeType::SqueezeExcitation) {
                (void)spatial::ResolveSqueezeExcitation(1, node->parameters);
            } else if (node->type == NodeType::CosineDense) {
                if (ResolveCosineDense(node->parameters).counted && !counted_classes_.count(node->id))
                    return EffectiveNodeName(*node) + ": it has one output for each Train class, and code export cannot "
                                                      "count them; load the data, or set Classes to Typed and type "
                                                      "their number";
            } else if (node->type == NodeType::AngularMarginLoss) {
                (void)ResolveAngularMargin(node->parameters);
                if (TakenFromLayer(*node).empty())
                    return EffectiveNodeName(*node) + ": it reads the scores and the scale of a Cosine Dense, and none "
                                                      "is linked to its Predictions; put one before it";
            } else if (node->type == NodeType::PairedEmbeddings) {
                PairedEmbeddingsSettings settings;
                if (const std::string error = ReadPairedEmbeddings(node->parameters, settings); !error.empty())
                    return EffectiveNodeName(*node) + ": " + error;
            } else if (LossComparesPairs(node->type) && TakenFromLayer(*node).empty()) {
                return EffectiveNodeName(*node) + ": it reads both encoders and the form of a Paired Embeddings, and code "
                                                  "export finds none on its Predictions; compile the graph to see why";
            }
        } catch (const std::invalid_argument& error) {
            return EffectiveNodeName(*node) + ": " + error.what();
        }
    }
    return std::nullopt;
}

std::string GraphCodeExporter::TakenFromLayer(const MLNode& loss) const {
    if (const auto form = pair_forms_.find(loss.id); form != pair_forms_.end()) return form->second;
    if (loss.type != NodeType::AngularMarginLoss || loss.inputs.empty()) return {};
    const NodeLink* link = FeedingLink(loss.id, loss.inputs.front().id);
    const MLNode* source = link ? FindNodeById(link->from_node) : nullptr;
    return source && source->type == NodeType::CosineDense ? PyNumber(ResolveCosineDense(source->parameters).scale)
                                                           : std::string();
}

GraphCodeExporter::ModelGraph GraphCodeExporter::ReadModelGraph(const std::vector<int>& sorted_ids) const {
    ModelGraph graph;
    for (const int id : sorted_ids)
        if (const MLNode* n = FindNodeById(id); n && IsForwardModelNode(*n)) graph.order.push_back(id);
    for (size_t i = 0; i < graph.order.size(); ++i) graph.position[graph.order[i]] = i;
    for (const int id : graph.order) {
        const MLNode* n = FindNodeById(id);
        auto& sources = graph.inputs[id];
        sources.resize(n->inputs.size());
        bool fed = false;
        for (size_t i = 0; i < n->inputs.size(); ++i) {
            if (const NodeLink* link = FeedingLink(id, n->inputs[i].id)) {
                sources[i].node = link->from_node;
                if (const MLNode* from = FindNodeById(link->from_node))
                    for (size_t pin = 0; pin < from->outputs.size(); ++pin)
                        if (from->outputs[pin].id == link->from_pin) sources[i].pin = pin;
            }
            if (sources[i].node && graph.position.count(sources[i].node)) {
                graph.readers[sources[i].node].push_back(id);
                fed = true;
            }
        }
        if (!fed) ++graph.entry_nodes;
    }
    return graph;
}

const MLNode* GraphCodeExporter::FirstBranchNode(const ModelGraph& graph) const {
    // The nodes the prediction is computed from (all of them without a loss
    // or Output): a Plot or a statistics node beside them is not the model
    std::set<int> path;
    if (const ModelSource prediction = PredictionSource(graph); prediction.node) {
        std::vector<int> stack{prediction.node};
        while (!stack.empty()) {
            const int id = stack.back();
            stack.pop_back();
            if (!path.insert(id).second) continue;
            for (const ModelSource& source : graph.inputs.at(id))
                if (source.node && graph.position.count(source.node)) stack.push_back(source.node);
        }
    } else {
        path.insert(graph.order.begin(), graph.order.end());
    }
    const auto counts = [&](int id) { return path.count(id) || IsLayerCategoryNode(FindNodeById(id)->type); };
    for (const int id : graph.order) {
        const MLNode* n = FindNodeById(id);
        if (!counts(id)) continue;
        if (IsMergeNode(n->type) || n->type == NodeType::Split) return n;
        // Two model inputs (a Tensor Dot, a second Data Input) or two readers
        size_t sources = 0;
        for (const ModelSource& source : graph.inputs.at(id))
            if (source.node && graph.position.count(source.node)) ++sources;
        if (sources > 1) return n;
        size_t readers = 0;
        if (const auto r = graph.readers.find(id); r != graph.readers.end())
            for (const int reader : r->second)
                if (counts(reader)) ++readers;
        if (readers > 1) return n;
    }
    return nullptr;
}

GraphCodeExporter::ModelSource GraphCodeExporter::PredictionSource(const ModelGraph& graph,
                                                                   const MLNode* reader) const {
    if (!reader) {
        const std::vector<const MLNode*> losses = ExportLosses();
        if (!losses.empty()) reader = losses.front();
    }
    if (!reader)
        for (const auto& node : nodes_)
            if (node.type == NodeType::Output) reader = &node;
    if (!reader || reader->inputs.empty()) return {};
    const NodeLink* link = FeedingLink(reader->id, reader->inputs.front().id);
    if (!link) return {};
    ModelSource source;
    source.node = link->from_node;
    if (const MLNode* from = FindNodeById(link->from_node))
        for (size_t pin = 0; pin < from->outputs.size(); ++pin)
            if (from->outputs[pin].id == link->from_pin) source.pin = pin;
    return graph.position.count(source.node) ? source : ModelSource{};
}

std::string GraphCodeExporter::ExportTargetOf(const MLNode& loss) const {
    if (!named_source_ || loss.inputs.size() < 2) return "target";
    if (clean_loss_)
        return LossReadsTargetLengths(loss.type) && ClipsWireInto(loss, LossTargetsPin(loss), nodes_, links_) ? kCleanPart
                                                                                                              : "target";
    const NodeLink* link = FeedingLink(loss.id, loss.inputs[1].id);
    // Back through data steps (the audio's Mel node): the batch's part is
    // what they make of the pin (TOFIX251 251.16).
    for (size_t guard = 0; link && link->from_node != named_source_->id && guard < nodes_.size(); ++guard) {
        const MLNode* step = FindNodeById(link->from_node);
        if (!step || step->inputs.empty() || !IsAudioDataStep(step->type)) return "target";
        link = FeedingLink(step->id, step->inputs.front().id);
    }
    if (!link || link->from_node != named_source_->id) return "target";
    std::vector<std::string> pins;
    for (const auto& pin : named_source_->outputs) pins.push_back(pin.name);
    for (size_t i = 0; i < pins.size(); ++i)
        if (named_source_->outputs[i].id == link->from_pin) return ExportPartNames(pins)[i];
    return "target";
}

bool GraphCodeExporter::LearnsData(const MLNode& loss) const {
    const NodePin* targets = LossTargetsPin(loss);
    if (named_source_ || !targets || LossComparesPairs(loss.type) || IsSoundLossType(loss.type) ||
        (LossReadsTargetLengths(loss.type) && ClipsWireInto(loss, targets, nodes_, links_)))
        return false;
    const NodeLink* link = FeedingLink(loss.id, targets->id);
    for (size_t guard = 0; link && guard < nodes_.size(); ++guard) {
        const MLNode* from = FindNodeById(link->from_node);
        if (!from) return false;
        if (from->type == NodeType::DataLoader)
            return std::any_of(from->outputs.begin(), from->outputs.end(),
                               [&](const NodePin& pin) { return pin.id == link->from_pin && pin.type != PinType::Labels; });
        if (from->inputs.empty() || GraphCompiler{}.IsModelLayer(from->type)) return false;
        link = FeedingLink(from->id, from->inputs.front().id);
    }
    return false;
}

std::string GraphCodeExporter::ComparedTarget(const MLNode& loss, const ModelSource& prediction, const std::string& part,
                                              const std::string& target) const {
    bool picture = LearnsData(loss);
    // The target as the layers hold a picture: the model's first Reshape lays
    // out the rows it reads, and so the target.
    std::string pictured = target;
    for (const MLNode& node : nodes_) {
        if (!picture || (node.type != NodeType::Reshape && node.type != NodeType::View) || node.inputs.empty()) continue;
        const NodeLink* link = FeedingLink(node.id, node.inputs.front().id);
        const MLNode* from = link ? FindNodeById(link->from_node) : nullptr;
        const std::string shape = CsvToPythonListLiteral(GetParamOrDefault(node, "shape", "-1"), "-1");
        if (from && (from->type == NodeType::DataLoader || from->type == NodeType::Normalize) && std::count(shape.begin(), shape.end(), ',') == 2)
            pictured = target + (ReadsFeatureMap(node) ? ".movedim(1, -1)" : "") + ".reshape(" + target + ".size(0), *" + shape + ").permute(0, 3, 1, 2)";
    }
    if (named_source_) {
        std::vector<std::string> pins;
        for (const auto& pin : named_source_->outputs) pins.push_back(pin.name);
        pins = ExportPartNames(pins);
        for (size_t i = 0; i < pins.size(); ++i)
            picture = picture || (pins[i] == part && ::gui::SavedPinType(*named_source_, named_source_->outputs[i].id) == kPictureType);
    }
    // Back to the layer whose order of the values the prediction has.
    const bool flattens = std::any_of(nodes_.begin(), nodes_.end(), [](const MLNode& n) { return n.type == NodeType::Flatten; });
    int at = prediction.node;
    for (size_t guard = 0; picture && guard < nodes_.size(); ++guard) {
        const MLNode* layer = FindNodeById(at);
        if (!layer || layer->inputs.empty()) break;
        if (layer->type == NodeType::Flatten) return pictured + ".flatten(1)";
        if (layer->type == NodeType::Dense) return flattens && pictured == target ? target + ".flatten(1)" : target;
        if (layer->type == NodeType::Reshape || layer->type == NodeType::View)
            return pictured == target ? target + ".movedim(1, -1).flatten(1)" : target;
        if (!KeepsLayout(layer->type)) return pictured;
        const NodeLink* before = FeedingLink(layer->id, layer->inputs.front().id);
        if (!before) break;
        at = before->from_node;
    }
    return target;
}

const MLNode* GraphCodeExporter::MadeTargetOf(const MLNode& loss) const {
    if (loss.inputs.size() < 2) return nullptr;
    const NodeLink* link = FeedingLink(loss.id, loss.inputs[1].id);
    const MLNode* source = link ? FindNodeById(link->from_node) : nullptr;
    return source && (source->type == NodeType::MonotonicAlignment || source->type == NodeType::DurationAverage)
               ? source
               : nullptr;
}

const NodeLink* GraphCodeExporter::FeedingLink(int node_id, int to_pin) const {
    const auto it = input_links_.find({node_id, to_pin});
    const NodeLink* found = it == input_links_.end() ? nullptr : it->second;
    // A reader of the left-out activation reads what feeds it.
    if (found && found->from_node == left_out_node_id_ && left_out_node_id_ >= 0) {
        const MLNode* left_out = FindNodeById(left_out_node_id_);
        if (left_out && !left_out->inputs.empty()) return FeedingLink(left_out->id, left_out->inputs.front().id);
    }
    return found;
}

bool GraphCodeExporter::SplitsImageData(const MLNode& split) const {
    if (ReadsFeatureMap(split)) return true;
    const MLNode* at = &split;
    for (size_t guard = 0; guard < nodes_.size() && !at->inputs.empty(); ++guard) {
        const MLNode* source = nullptr;
        for (const auto& link : links_)
            if (link.to_node == at->id && link.to_pin == at->inputs.front().id) source = FindNodeById(link.from_node);
        if (!source) return false;
        if (source->type == NodeType::Flatten) return ReadsFeatureMap(*source);
        if (!KeepsLayout(source->type)) return false;
        at = source;
    }
    return false;
}

std::optional<std::string> GraphCodeExporter::FindBranchError(const std::vector<int>& sorted_ids,
                                                              const char* framework) const {
    const ModelGraph graph = ReadModelGraph(sorted_ids);
    const MLNode* branch = FirstBranchNode(graph);
    if (!branch) return std::nullopt;
    size_t sources = 0;
    for (const ModelSource& source : graph.inputs.at(branch->id))
        if (source.node && graph.position.count(source.node)) ++sources;
    const std::string what = branch->type == NodeType::Split ? "it splits a tensor in two"
                             : IsMergeNode(branch->type)     ? "it merges branches"
                             : sources > 1                   ? "it reads two tensors"
                                                             : "two layers read its output";
    return EffectiveNodeName(*branch) + ": code export writes " + framework +
           " only as a straight chain of layers, and the graph branches here (" + what +
           "); use the PyTorch export, or train it in Studio";
}

static void AppendTransformerHelpers(std::string& code) {
    code += "class PositionalEncoding(nn.Module):\n";
    code += "    def __init__(self, d_model, max_len=5000):\n";
    code += "        super().__init__()\n";
    code += "        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)\n";
    code += "        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))\n";
    code += "        encoding = torch.zeros(1, max_len, d_model)\n";
    code += "        encoding[0, :, 0::2] = torch.sin(position * div_term)\n";
    code += "        encoding[0, :, 1::2] = torch.cos(position * div_term[:encoding[0, :, 1::2].shape[-1]])\n";
    code += "        self.register_buffer('encoding', encoding)\n\n";
    code += "    def forward(self, x):\n";
    code += "        if x.size(1) > self.encoding.size(1):\n";
    code += "            raise ValueError('sequence length exceeds max_sequence_length')\n";
    code += "        return x + self.encoding[:, :x.size(1), :]\n\n";

    code += "def configure_ffn_dropout(block, probability):\n";
    code += "    block.dropout.p = probability\n";
    code += "    return block\n\n";
    code += "class CausalTransformerDecoderBlock(nn.Module):\n";
    code += "    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, norm_first=False, ffn_dropout=0.0):\n";
    code += "        super().__init__()\n";
    code += "        self.block = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True, norm_first=norm_first)\n";
    code += "        self.block.dropout.p = ffn_dropout\n\n";
    code += "    def forward(self, x):\n";
    code += "        causal_mask = torch.triu(torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool), diagonal=1)\n";
    code += "        return self.block(x, src_mask=causal_mask)\n\n";
    // Configurable decoder block (tofix112): RMSNorm / gated GLU-family FFN /
    // activation / biases / RoPE / QK-norm. Emitted as explicit PyTorch so exports
    // match the backend math (gelu = tanh approximation, SwiGLU = act(gate(x)) * up(x)).
    // verify_transformer_block_options.py executes exactly these lines as its
    // PyTorch reference, so keep them one `code +=` per source line.
    code += "class SquaredReLU(nn.Module):\n";
    code += "    def forward(self, x):\n";
    code += "        return torch.relu(x).square()\n";
    code += "\n";
    code += "class ConfigurableAttention(nn.Module):\n";
    code += "    # Self-attention with the CyxWiz options; returns (output, None) like nn.MultiheadAttention (key/value args unused).\n";
    code += "    def __init__(self, d_model, nhead, dropout=0.0, bias=True, num_kv_heads=0, causal=True, qk_norm=False,\n";
    code += "                 norm_eps=1e-5, position_encoding='none', rope_base=10000.0, rope_fraction=1.0,\n";
    code += "                 sliding_window=0, logit_softcap=0.0):\n";
    code += "        super().__init__()\n";
    code += "        self.nhead, self.kv_heads, self.head_dim = nhead, num_kv_heads or nhead, d_model // nhead\n";
    code += "        self.q_proj = nn.Linear(d_model, d_model, bias=bias)\n";
    code += "        self.k_proj = nn.Linear(d_model, self.kv_heads * self.head_dim, bias=bias)\n";
    code += "        self.v_proj = nn.Linear(d_model, self.kv_heads * self.head_dim, bias=bias)\n";
    code += "        self.out_proj = nn.Linear(d_model, d_model, bias=bias)\n";
    code += "        # QK-norm: per-head RMSNorm of queries and keys before the scores (OLMo 2, Gemma 3, Qwen3)\n";
    code += "        self.q_norm = nn.RMSNorm(self.head_dim, eps=norm_eps) if qk_norm else None\n";
    code += "        self.k_norm = nn.RMSNorm(self.head_dim, eps=norm_eps) if qk_norm else None\n";
    code += "        self.causal, self.position_encoding, self.rope_base = causal, position_encoding, rope_base\n";
    code += "        self.rope_dims = int(rope_fraction * self.head_dim / 2 + 1e-6) * 2\n";
    code += "        self.sliding_window, self.logit_softcap, self.dropout = sliding_window, logit_softcap, nn.Dropout(dropout)\n";
    code += "\n";
    code += "    def _rotary(self, x):\n";
    code += "        # half-split RoPE on the first rope_dims features: x*cos + rotate_half(x)*sin, base^(-2i/rope_dims)\n";
    code += "        seq, dim = x.size(-2), self.rope_dims\n";
    code += "        inv_freq = self.rope_base ** (-torch.arange(0, dim, 2, device=x.device, dtype=x.dtype) / dim)\n";
    code += "        angle = torch.arange(seq, device=x.device, dtype=x.dtype)[:, None] * inv_freq[None, :]\n";
    code += "        cos, sin = torch.cat([angle.cos(), angle.cos()], -1), torch.cat([angle.sin(), angle.sin()], -1)\n";
    code += "        rot, rest = x[..., :dim], x[..., dim:]\n";
    code += "        x1, x2 = rot[..., :dim // 2], rot[..., dim // 2:]\n";
    code += "        return torch.cat([rot * cos + torch.cat([-x2, x1], -1) * sin, rest], -1)\n";
    code += "\n";
    code += "    def _alibi_slopes(self):\n";
    code += "        # Press et al. 2022, including head counts that are not a power of two\n";
    code += "        power_of_two = lambda n: [(2.0 ** (-8.0 / n)) ** i for i in range(1, n + 1)]\n";
    code += "        closest = 2 ** math.floor(math.log2(self.nhead))\n";
    code += "        return power_of_two(closest) + power_of_two(2 * closest)[0::2][:self.nhead - closest]\n";
    code += "\n";
    code += "    def forward(self, x, key=None, value=None, need_weights=False, key_padding_mask=None):\n";
    code += "        batch, seq, width = x.shape\n";
    code += "        q = self.q_proj(x).view(batch, seq, self.nhead, self.head_dim).transpose(1, 2)\n";
    code += "        k = self.k_proj(x).view(batch, seq, self.kv_heads, self.head_dim).transpose(1, 2)\n";
    code += "        v = self.v_proj(x).view(batch, seq, self.kv_heads, self.head_dim).transpose(1, 2)\n";
    code += "        if self.q_norm is not None:\n";
    code += "            q, k = self.q_norm(q), self.k_norm(k)\n";
    code += "        if self.position_encoding == 'rope':\n";
    code += "            q, k = self._rotary(q), self._rotary(k)\n";
    code += "        groups = self.nhead // self.kv_heads\n";
    code += "        k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)\n";
    code += "        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)\n";
    code += "        if self.logit_softcap > 0:\n";
    code += "            scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)\n";
    code += "        pos = torch.arange(seq, device=x.device)\n";
    code += "        if self.position_encoding == 'alibi':\n";
    code += "            slopes = torch.tensor(self._alibi_slopes(), device=x.device, dtype=x.dtype)\n";
    code += "            scores = scores + slopes[:, None, None] * (pos[None, :] - pos[:, None]).to(x.dtype)\n";
    code += "        if self.causal:\n";
    code += "            hidden = pos[None, :] > pos[:, None]\n";
    code += "            if self.sliding_window > 0:\n";
    code += "                hidden = hidden | (pos[:, None] - pos[None, :] >= self.sliding_window)\n";
    code += "            scores = scores.masked_fill(hidden, float('-inf'))\n";
    code += "        if key_padding_mask is not None:  # True: a pad key, no attention\n";
    code += "            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float('-inf'))\n";
    code += "        context = self.dropout(torch.softmax(scores, -1)) @ v\n";
    code += "        return self.out_proj(context.transpose(1, 2).reshape(batch, seq, width)), None\n";
    code += "\n";
    code += "class ConfigurableCausalDecoderBlock(nn.Module):\n";
    code += "    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.0, norm_first=False, ffn_dropout=0.0,\n";
    code += "                 norm_type='layer_norm', norm_eps=1e-5, ffn_type='mlp', ffn_activation='relu', ffn_bias=True,\n";
    code += "                 position_encoding='external', rope_base=10000.0, attention_bias=True, qk_norm=False,\n";
    code += "                 rope_fraction=1.0, block_layout='sequential', sandwich_norm=False, residual_init_scale=1.0,\n";
    code += "                 attn_logit_softcap=0.0, sliding_window=0, num_kv_heads=0):\n";
    code += "        super().__init__()\n";
    code += "        self.norm_first, self.parallel = norm_first, block_layout == 'parallel'\n";
    code += "        self.self_attn = ConfigurableAttention(d_model, nhead, dropout, attention_bias, num_kv_heads, True, qk_norm,\n";
    code += "                                               norm_eps, 'none' if position_encoding == 'external' else position_encoding,\n";
    code += "                                               rope_base, rope_fraction, sliding_window, attn_logit_softcap)\n";
    code += "        make_norm = (lambda: nn.RMSNorm(d_model, eps=norm_eps)) if norm_type == 'rms_norm' else (lambda: nn.LayerNorm(d_model, eps=norm_eps))\n";
    code += "        self.norm1 = make_norm()\n";
    code += "        self.norm2 = None if self.parallel else make_norm()  # parallel blocks share norm1\n";
    code += "        # sandwich norm (Gemma 2/3): also normalize each sub-layer output before the residual add\n";
    code += "        self.post_attn_norm = make_norm() if sandwich_norm else None\n";
    code += "        self.post_ffn_norm = make_norm() if sandwich_norm else None\n";
    code += "        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=ffn_bias)  # up\n";
    code += "        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=ffn_bias)  # down\n";
    code += "        self.gate = nn.Linear(d_model, dim_feedforward, bias=ffn_bias) if ffn_type == 'gated' else None\n";
    code += "        self.act = {'relu': nn.ReLU(), 'gelu': nn.GELU(approximate='tanh'), 'gelu_exact': nn.GELU(), 'silu': nn.SiLU(),\n";
    code += "                    'mish': nn.Mish(), 'elu': nn.ELU(), 'selu': nn.SELU(), 'leaky_relu': nn.LeakyReLU(0.01),\n";
    code += "                    'sigmoid': nn.Sigmoid(), 'tanh': nn.Tanh(), 'hardswish': nn.Hardswish(),\n";
    code += "                    'squared_relu': SquaredReLU()}[ffn_activation]\n";
    code += "        self.dropout1, self.dropout3, self.ffn_dropout = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(ffn_dropout)\n";
    code += "        if residual_init_scale != 1.0:\n";
    code += "            with torch.no_grad():  # GPT-2 style scaled init of the residual output projections\n";
    code += "                self.self_attn.out_proj.weight.mul_(residual_init_scale)\n";
    code += "                self.linear2.weight.mul_(residual_init_scale)\n";
    code += "\n";
    code += "    def _ffn(self, x):\n";
    code += "        hidden = self.act(self.gate(x)) * self.linear1(x) if self.gate is not None else self.act(self.linear1(x))\n";
    code += "        return self.linear2(self.ffn_dropout(hidden))\n";
    code += "\n";
    code += "    def forward(self, x):\n";
    code += "        attend = lambda h: self.self_attn(h)[0]\n";
    code += "        if self.parallel:\n";
    code += "            h = self.norm1(x)\n";
    code += "            return x + self.dropout1(attend(h)) + self.dropout3(self._ffn(h))\n";
    code += "        if self.post_attn_norm is not None:\n";
    code += "            x = x + self.dropout1(self.post_attn_norm(attend(self.norm1(x))))\n";
    code += "            return x + self.dropout3(self.post_ffn_norm(self._ffn(self.norm2(x))))\n";
    code += "        if self.norm_first:\n";
    code += "            x = x + self.dropout1(attend(self.norm1(x)))\n";
    code += "            return x + self.dropout3(self._ffn(self.norm2(x)))\n";
    code += "        x = self.norm1(x + self.dropout1(attend(x)))\n";
    code += "        return self.norm2(x + self.dropout3(self._ffn(x)))\n";
    code += "\n";
    code += "class LearnedPositionalEncoding(nn.Module):\n";
    code += "    # GPT-2 learned absolute positions: x + weight[:seq_len]\n";
    code += "    def __init__(self, d_model, max_len=512):\n";
    code += "        super().__init__()\n";
    code += "        self.weight = nn.Parameter(torch.randn(max_len, d_model) * 0.02)\n";
    code += "\n";
    code += "    def forward(self, x):\n";
    code += "        return x + self.weight[:x.size(1)]\n\n";
}

// The native policy parses decimal integers such as "02". Render the parsed
// values because Python rejects leading zeroes on nonzero integer literals.
static std::string PyTorchAttentionLayer(const MLNode& node, const TransformerConfiguration& attention) {
    const std::string width = std::to_string(attention.model_width);
    const std::string heads = std::to_string(attention.num_heads);
    const std::string dropout = GetParamOrAliases(node, {"dropout", "dropout_rate"}, "0.0");
    const std::string bias = attention.use_bias ? "True" : "False";
    if (!attention.causal && !attention.qk_norm && attention.position_encoding == "none" &&
        !attention.num_kv_heads && !attention.sliding_window && attention.attn_logit_softcap == 0.0f) {
        return "nn.MultiheadAttention(embed_dim=" + width + ", num_heads=" + heads + ", dropout=" + dropout +
               ", bias=" + bias + ", batch_first=True)";
    }
    return "ConfigurableAttention(" + width + ", " + heads + ", dropout=" + dropout + ", bias=" + bias +
           ", num_kv_heads=" + std::to_string(attention.num_kv_heads) +
           ", causal=" + (attention.causal ? "True" : "False") +
           ", qk_norm=" + (attention.qk_norm ? "True" : "False") +
           ", position_encoding='" + attention.position_encoding + "', rope_base=" +
           GetParamOrDefault(node, "rope_base", "10000") + ", rope_fraction=" +
           GetParamOrDefault(node, "rope_fraction", "1.0") +
           ", sliding_window=" + std::to_string(attention.sliding_window) +
           ", logit_softcap=" + GetParamOrDefault(node, "attn_logit_softcap", "0") + ")";
}

std::string GraphCodeExporter::GeneratePyTorchCode(const std::vector<int>& sorted_ids) {
    // Check if this is an RL graph
    if (IsRLGraph(sorted_ids)) {
        return GenerateRLCode(sorted_ids);
    }
    if (const auto error = FindUnsupportedSequentialLayerError(sorted_ids)) {
        return BlockedCodegenConfiguration("PyTorch", *error);
    }
    if (const auto error = FindDenseActivationConfigurationError(sorted_ids)) {
        return BlockedCodegenConfiguration("PyTorch", *error);
    }
    if (!sequence_section_refusal_.empty()) return BlockedCodegenConfiguration("PyTorch", sequence_section_refusal_);
    if (const auto error = FindExportRefusal(CodeFramework::PyTorch))
        return BlockedCodegenConfiguration("PyTorch", *error);
    if (const auto error = FindLayerSettingError(sorted_ids)) return BlockedCodegenConfiguration("PyTorch", *error);
    // The Length Regulator, Monotonic Alignment, the Duration Average, Paired
    // Embeddings and Pitch read a Data Loader's named parts (TOFIX251 251.16 /
    // 251.16a / 251.20b, TOFIX222):
    // nowhere else can they be written.
    const auto has_type = [&](NodeType type) {
        return std::any_of(sorted_ids.begin(), sorted_ids.end(), [&](int id) {
            const MLNode* node = FindNodeById(id);
            return node && node->type == type;
        });
    };
    if (!named_source_)
        for (const int id : sorted_ids)
            if (const MLNode* node = FindNodeById(id);
                node && (IsSeveralInputLayer(node->type) || node->type == NodeType::Pitch))
                return BlockedCodegenConfiguration(
                    "PyTorch",
                    EffectiveNodeName(*node) + ": code export writes the " + NodeTypeLabel(node->type) + " only in a graph " +
                        (node->type == NodeType::ApplyMask
                             ? "whose losses compare its sound with the clean clips; compile the graph to see what is missing"
                             : "on a Data Loader's named pins; train it in Studio"));

    std::string code;

    // Header
    code += "# Auto-generated PyTorch model from CyxWiz Node Editor\n";
    code += "# Generated at: " + StampText() + "\n\n";
    code += "import torch\n";
    code += "import torch.nn as nn\n";
    code += "import torch.nn.functional as F\n";
    code += "import torch.optim as optim\n";
    code += csv_.settings.empty() ? "import math\n" : "import csv\n";
    code += "import numpy as np\n\n";

    // A padded target (TOFIX251 251.14), or one the model makes (251.16a):
    // the loss over each row's real steps, as the Engine trains it.
    const std::vector<const MLNode*> all_losses = ExportLosses();
    const bool made_masked = std::any_of(all_losses.begin(), all_losses.end(), [this](const MLNode* loss) {
        return MadeTargetOf(*loss) && LossReadsTargetLengths(loss->type);
    });
    // A loss on a sound reads the lengths itself.
    const bool per_element = std::any_of(all_losses.begin(), all_losses.end(), [](const MLNode* loss) {
        return LossReadsTargetLengths(loss->type) && !IsSoundLossType(loss->type);
    });
    if ((!padded_targets_.empty() && per_element) || made_masked) {
        code += "def masked_loss(criterion, output, target, lengths, reduction='mean'):\n";
        code += "    \"\"\"criterion with reduction='none'; only each row's first lengths[b] steps count.\"\"\"\n";
        code += "    steps = torch.arange(target.shape[1], device=target.device)\n";
        code += "    mask = (steps[None, :] < lengths.to(target.device)[:, None]).to(output.dtype)\n";
        code += "    mask = mask.view(mask.shape + (1,) * (output.dim() - 2))\n";
        code += "    per_element = criterion(output, target.view_as(output).to(output.dtype)) * mask\n";
        code += "    if reduction == 'sum':\n";
        code += "        return per_element.sum()\n";
        code += "    return per_element.sum() / (mask.sum() * output[0, 0].numel())\n\n";
    }

    // The numeric CSV recipe admits only dense layers, activations and dropout.
    if (csv_.settings.empty()) AppendTransformerHelpers(code);
    // Only where a Cyx Transformer Decoder repeats its block (TOFIX124), so
    // other exports keep their text. One block, applied `repeat` times;
    // verify_transformer_block_options.py executes these lines as its
    // reference, so keep them one `code +=` per source line.
    if (HasRepeatedDecoder()) {
        code += "class RepeatedDecoderBlock(nn.Module):\n";
        code += "    # Cyx Transformer Decoder: one block applied `repeat` times with one set of weights.\n";
        code += "    # step_embedding adds a learned vector (zero at start) before each pass;\n";
        code += "    # input_injection adds the block's input again before passes 2..repeat.\n";
        code += "    def __init__(self, block, repeat, step_signal='none', d_model=None):\n";
        code += "        super().__init__()\n";
        code += "        self.block, self.repeat, self.step_signal = block, repeat, step_signal\n";
        code += "        self.step_embedding = nn.Parameter(torch.zeros(repeat, d_model)) if step_signal == 'step_embedding' else None\n";
        code += "\n";
        code += "    def forward(self, x):\n";
        code += "        x0 = x\n";
        code += "        for k in range(self.repeat):\n";
        code += "            if self.step_embedding is not None:\n";
        code += "                x = x + self.step_embedding[k]\n";
        code += "            elif self.step_signal == 'input_injection' and k > 0:\n";
        code += "                x = x + x0\n";
        code += "            x = self.block(x)\n";
        code += "        return x\n\n";
    }
    // Only where a LayerNorm's width comes from the data (other exports keep
    // their text). Weights a checkpoint loaded before the first forward stay.
    const bool lazy_layer_norm = std::any_of(sorted_ids.begin(), sorted_ids.end(), [this](int id) {
        const MLNode* node = FindNodeById(id);
        return node && node->type == NodeType::LayerNorm &&
               GetParamOrDefault(*node, "normalized_shape", "AUTO") == "AUTO" && InferredInputWidth(*node).empty();
    });
    if (lazy_layer_norm) {
        code += "class LazyLayerNorm(nn.modules.lazy.LazyModuleMixin, nn.LayerNorm):\n";
        code += "    # LayerNorm over the last axis, its width read on the first forward pass (as nn.LazyLinear)\n";
        code += "    cls_to_become = nn.LayerNorm\n\n";
        code += "    def __init__(self, eps=1e-5, elementwise_affine=True):\n";
        code += "        super().__init__(0, eps=eps, elementwise_affine=False)\n";
        code += "        self.elementwise_affine = elementwise_affine\n";
        code += "        if elementwise_affine:\n";
        code += "            self.weight = nn.UninitializedParameter()\n";
        code += "            self.bias = nn.UninitializedParameter()\n\n";
        code += "    def reset_parameters(self):\n";
        code += "        if not self.has_uninitialized_params():\n";
        code += "            super().reset_parameters()\n\n";
        code += "    def initialize_parameters(self, input):\n";
        code += "        self.normalized_shape = (input.shape[-1],)\n";
        code += "        if self.has_uninitialized_params():\n";
        code += "            with torch.no_grad():\n";
        code += "                self.weight.materialize(self.normalized_shape)\n";
        code += "                self.bias.materialize(self.normalized_shape)\n";
        code += "                self.reset_parameters()\n\n";
    }

    // The Length Regulator, Monotonic Alignment and the Duration Average
    // (TOFIX251 251.16 / 251.16a, design tofix251_s16 section 28; 251.20b), only
    // where the graph has them (other exports keep their text): the Engine's
    // arithmetic, the regulator's Speak rounding halves up (not to even), the
    // alignment search and the average with no gradient.
    if (has_type(NodeType::LengthRegulator)) {
        code += "class LengthRegulator(nn.Module):\n";
        code += "    # FastSpeech's length regulator, as the Engine computes it: token t of row b repeated durations[b, t] times, by\n";
        code += "    # one alignment matrix [batch, frames, tokens] and one batched matmul (its backward carries the frames' gradient\n";
        code += "    # to the tokens). Training reads the durations (whole frames, 0 on padded tokens); Speak (durations None) reads\n";
        code += "    # the duration head: max(1, floor(frames x duration_scale + 0.5)) on each real token, 0 after the text (halves\n";
        code += "    # round up, as the Engine rounds them, not to even).\n";
        code += "    def __init__(self, predicted_form='log1p', duration_scale=1.0):\n";
        code += "        super().__init__()\n";
        code += "        self.predicted_form, self.duration_scale = predicted_form, duration_scale\n";
        code += "\n";
        code += "    def speak_durations(self, predicted, token_lengths=None):\n";
        code += "        p = predicted.reshape(predicted.size(0), predicted.size(1)).float()\n";
        code += "        frames = torch.expm1(p) if self.predicted_form == 'log1p' else p\n";
        code += "        frames = torch.floor(frames * self.duration_scale + 0.5).clamp(min=1.0)\n";
        code += "        if token_lengths is not None:\n";
        code += "            real = torch.arange(frames.size(1), device=frames.device)[None, :] < token_lengths.to(frames.device)[:, None]\n";
        code += "            frames = torch.where(real, frames, 0.0)\n";
        code += "        return frames.long()\n";
        code += "\n";
        code += "    def forward(self, encodings, durations=None, predicted=None, token_lengths=None, max_frames=None):\n";
        code += "        # The frames [batch, frames, features] and each row's own frames (its sum of durations, cut at the frame\n";
        code += "        # count): the frame count is max_frames (the recordings' padded length), else the longest row's sum.\n";
        code += "        if durations is None:\n";
        code += "            durations = self.speak_durations(predicted, token_lengths)\n";
        code += "        durations = durations.to(encodings.device).long()\n";
        code += "        end = durations.cumsum(1)\n";
        code += "        frames = max(int(end[:, -1].max()), 1) if max_frames is None else max_frames\n";
        code += "        steps = torch.arange(frames, device=encodings.device)[None, :, None]\n";
        code += "        alignment = ((steps >= (end - durations)[:, None, :]) & (steps < end[:, None, :])).to(encodings.dtype)\n";
        code += "        return torch.bmm(alignment, encodings), end[:, -1].clamp(0, frames).cpu()\n";
        code += "\n";
    }
    if (has_type(NodeType::MonotonicAlignment)) {
        code += "class MonotonicAlignment(nn.Module):\n";
        code += "    # Monotonic alignment search (Glow-TTS / VITS / Grad-TTS) as the Engine computes it, with no gradient (an\n";
        code += "    # argmax). The score of frame j under token t is Grad-TTS's unit-variance Gaussian log-likelihood in float32;\n";
        code += "    # the path starts on the first token at the first frame, ends on each row's last token at its last frame and\n";
        code += "    # moves on by at most one token a frame, a tie staying on the token. Returns each token's frames [batch, tokens],\n";
        code += "    # 0 on padded tokens; each row's sum is its frames.\n";
        code += "    def forward(self, means, frames, token_lengths=None, frame_lengths=None):\n";
        code += "        with torch.no_grad():\n";
        code += "            mu, y = means.float(), frames.float()\n";
        code += "            score = ((-0.5 * (y * y).sum(2))[:, :, None] + torch.bmm(y, mu.transpose(1, 2))\n";
        code += "                     + (-0.5 * (mu * mu).sum(2))[:, None, :] + (-0.5 * mu.size(2) * math.log(2.0 * math.pi)))\n";
        code += "            return self.best_path(score, token_lengths, frame_lengths)\n";
        code += "\n";
        code += "    @staticmethod\n";
        code += "    def best_path(score, token_lengths=None, frame_lengths=None):\n";
        code += "        # score [batch, frames, tokens] float32, each row cropped to its own tokens and frames (None: all)\n";
        code += "        batch, steps, tokens = score.shape\n";
        code += "        token = torch.arange(tokens, device=score.device)[None, :].expand(batch, tokens)\n";
        code += "        value = torch.where(token == 0, 0.0, -1e9)  # before the first frame: on the first token\n";
        code += "        moves = torch.zeros(batch, steps, tokens, dtype=torch.bool, device=score.device)\n";
        code += "        for j in range(steps):\n";
        code += "            prev = torch.cat([torch.full_like(value[:, :1], -1e9), value[:, :-1]], 1)  # from the token before\n";
        code += "            moves[:, j] = prev > value  # strict: a tie stays on the token\n";
        code += "            value = torch.where(token <= j, score[:, j] + torch.maximum(value, prev), -1e9)\n";
        code += "        rows = torch.arange(batch, device=score.device)\n";
        code += "        own_frames = torch.full((batch,), steps, device=score.device) if frame_lengths is None else frame_lengths.to(score.device)\n";
        code += "        index = (torch.full((batch,), tokens, device=score.device) if token_lengths is None\n";
        code += "                 else token_lengths.to(score.device).long()) - 1\n";
        code += "        durations = torch.zeros(batch, tokens, dtype=torch.long, device=score.device)\n";
        code += "        for j in range(steps - 1, -1, -1):  # back from each row's last token at its last frame\n";
        code += "            active = own_frames > j\n";
        code += "            durations[rows, index] += active.long()\n";
        code += "            index = index - (moves[rows, j, index] & (index > 0) & active).long()\n";
        code += "        return durations\n";
        code += "\n";
    }
    if (has_type(NodeType::ApplyMask)) code += kPyTorchApplyMask;
    if (has_type(NodeType::SISDRLoss)) code += kPyTorchSiSdrLoss;
    if (has_type(NodeType::FocalLoss)) {
        code += "class _FocalTerms(torch.autograd.Function):\n";
        code += "    # Class-last focal loss. Save only the first derivative of each term.\n";
        code += "    @staticmethod\n";
        code += "    def forward(ctx, output, target, alpha, gamma):\n";
        code += "        index = target.long().unsqueeze(-1)\n";
        code += "        selected = output.gather(-1, index)\n";
        code += "        peak = output.amax(dim=-1, keepdim=True)\n";
        code += "        other_exp = (output - peak).exp().scatter_(-1, index, 0.0)\n";
        code += "        others = other_exp.sum(dim=-1, keepdim=True)\n";
        code += "        target_exp = (selected - peak).exp()\n";
        code += "        denominator = target_exp + others\n";
        code += "        # The tail can be nonzero even when the target probability rounds to 1.\n";
        code += "        q = others / denominator\n";
        code += "        power = q.pow(gamma) if gamma else torch.ones_like(q)\n";
        code += "        log_sum = torch.log1p(torch.where(selected == peak, others, denominator - 1.0))\n";
        code += "        # Halve before subtracting opposite extreme logits, just as in Studio.\n";
        code += "        half_nll = (0.5 * peak - 0.5 * selected) + 0.5 * log_sum\n";
        code += "        if ctx.needs_input_grad[0]:\n";
        code += "            scale = power\n";
        code += "            if gamma:\n";
        code += "                # Factoring out q**gamma avoids differentiating a fractional\n";
        code += "                # power at zero. The limiting gradient there is zero.\n";
        code += "                p = target_exp / denominator\n";
        code += "                ratio = (p * half_nll / q.masked_fill(q == 0, 1.0)) * 2.0\n";
        code += "                scale = power + (gamma * power) * ratio\n";
        code += "            scale = alpha * scale\n";
        code += "            gradient = other_exp.mul_(scale / denominator).scatter_(-1, index, -scale * q)\n";
        code += "            ctx.save_for_backward(gradient)\n";
        code += "        return ((alpha * power * half_nll) * 2.0).squeeze(-1)\n";
        code += "\n";
        code += "    @staticmethod\n";
        code += "    @torch.autograd.function.once_differentiable\n";
        code += "    def backward(ctx, upstream):\n";
        code += "        gradient, = ctx.saved_tensors\n";
        code += "        return gradient * upstream.unsqueeze(-1), None, None, None\n";
        code += "\n";
        code += "\n";
        code += "class FocalLoss(nn.Module):\n";
        code += "    \"\"\"Float32 logits [C], [B,C] or [B,T,C] and one integer class ID per position.\"\"\"\n";
        code += "    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):\n";
        code += "        super().__init__()\n";
        code += "        def setting(value, name):\n";
        code += "            value = float(value)\n";
        code += "            with np.errstate(over='ignore', under='ignore'):\n";
        code += "                resolved = float(np.float32(value))\n";
        code += "            if not math.isfinite(resolved) or value < 0 or (value != 0 and resolved == 0):\n";
        code += "                raise ValueError(f'Focal Loss {name} must be a finite nonnegative Float32')\n";
        code += "            return resolved\n";
        code += "        self.alpha = setting(alpha, 'alpha')\n";
        code += "        self.gamma = setting(gamma, 'gamma')\n";
        code += "        if reduction not in ('mean', 'sum', 'none'):\n";
        code += "            raise ValueError('Focal Loss reduction must be mean, sum or none')\n";
        code += "        self.reduction = reduction\n";
        code += "\n";
        code += "    def forward(self, output, target):\n";
        code += "        if output.dtype != torch.float32 or target.dtype not in (torch.int32, torch.int64):\n";
        code += "            raise TypeError('Focal Loss needs Float32 logits and Int32 or Int64 labels')\n";
        code += "        if output.device != target.device:\n";
        code += "            raise ValueError('Focal Loss logits and labels must use the same device')\n";
        code += "        if output.ndim not in (1, 2, 3) or not 0 < output.numel() <= 2147483647:\n";
        code += "            raise ValueError('Focal Loss needs nonempty class-last logits with Int32 offsets')\n";
        code += "        if output.ndim == 1 and target.numel() == 1:\n";
        code += "            output, target = output.unsqueeze(0), target.reshape(1)\n";
        code += "        if output.ndim == 1 or target.shape != output.shape[:-1]:\n";
        code += "            raise ValueError('Focal Loss requires one label per position, in the same axis order')\n";
        code += "        invalid = (target < 0) | (target >= output.size(-1))\n";
        code += "        if invalid.any():\n";
        code += "            raise ValueError(f'Focal Loss target class {target[invalid][0].item()} is out of range')\n";
        code += "        terms = _FocalTerms.apply(output, target, self.alpha, self.gamma)\n";
        code += "        if self.reduction == 'none':\n";
        code += "            return terms\n";
        code += "        return terms.sum() if self.reduction == 'sum' else terms.mean()\n";
        code += "\n";
    }
    if (has_type(NodeType::MultiResolutionStftLoss)) code += kPyTorchStftLoss;
    if (has_type(NodeType::PairedEmbeddings)) code += kPyTorchPairedEmbeddings;
    if (has_type(NodeType::MatchingPairsLoss)) code += kPyTorchMatchingPairsLoss;
    if (has_type(NodeType::DurationAverage)) {
        code += "class DurationAverage(nn.Module):\n";
        code += "    # One value per token from one per frame (FastPitch's pitch per character), as the Engine computes it, with\n";
        code += "    # no gradient: the mean of each token's frames, every frame counted by its weight, 0 for a token without a\n";
        code += "    # weighted frame; the Length Regulator's alignment matrix, transposed, and one batched matmul. Speak has no\n";
        code += "    # frames (values None): the predictions themselves, 0 after the text. Returns [batch, tokens, 1].\n";
        code += "    def forward(self, values=None, weights=None, durations=None, predicted=None, token_lengths=None):\n";
        code += "        with torch.no_grad():\n";
        code += "            if values is None:\n";
        code += "                spoken = predicted.reshape(predicted.size(0), predicted.size(1), 1)\n";
        code += "                if token_lengths is None:\n";
        code += "                    return spoken\n";
        code += "                real = torch.arange(spoken.size(1), device=spoken.device)[None, :] < token_lengths.to(spoken.device)[:, None]\n";
        code += "                return torch.where(real[:, :, None], spoken, 0.0)\n";
        code += "            value = values.reshape(values.size(0), values.size(1))\n";
        code += "            weight = torch.ones_like(value) if weights is None else weights.reshape(value.shape).to(value.dtype)\n";
        code += "            durations = durations.to(value.device).long()\n";
        code += "            end = durations.cumsum(1)\n";
        code += "            steps = torch.arange(value.size(1), device=value.device)[None, :, None]\n";
        code += "            alignment = ((steps >= (end - durations)[:, None, :]) & (steps < end[:, None, :])).to(value.dtype)\n";
        code += "            weight = torch.where(alignment.sum(2) > 0, weight, 0.0)  # no token's frame: its value is not read\n";
        code += "            weighted = torch.where(weight != 0, value * weight, 0.0)\n";
        code += "            total = torch.bmm(alignment.transpose(1, 2), torch.stack([weighted, weight], 2))\n";
        code += "            return torch.where(total[:, :, 1:] != 0, total[:, :, :1] / total[:, :, 1:], 0.0)\n";
        code += "\n";
    }
    // The layers and the loss of a graph that tells people apart (TOFIX251
    // 251.21e), and Squeeze-Excitation, only where the graph has them. Their
    // text is run against the PyTorch fixtures of the Engine's own layers by
    // verify_speaker_code_export.py, so keep one `code +=` per source line.
    if (has_type(NodeType::SqueezeExcitation)) {
        code += "class SqueezeExcitation(nn.modules.lazy.LazyModuleMixin, nn.Module):\n";
        code += "    # Squeeze-Excitation on [batch, steps, channels], as the Engine computes it: each channel times a gate between 0 and 1\n";
        code += "    # worked out from every channel's mean over the row's own steps, and 0 after them. The hidden width is `squeeze`, or\n";
        code += "    # the channels / reduction. The channels are read on the first forward pass (as nn.LazyLinear reads its width).\n";
        code += "    def __init__(self, squeeze=None, reduction=16, activation='relu', gate='sigmoid', bias=True):\n";
        code += "        super().__init__()\n";
        code += "        self.squeeze, self.reduction = squeeze, reduction\n";
        code += "        self.activation = {'relu': F.relu, 'hardswish': F.hardswish, 'swish': F.silu}[activation]\n";
        code += "        self.gate = {'sigmoid': torch.sigmoid, 'hardsigmoid': F.hardsigmoid}[gate]\n";
        code += "        self.reduce_weight, self.expand_weight = nn.UninitializedParameter(), nn.UninitializedParameter()\n";
        code += "        self.reduce_bias = nn.UninitializedParameter() if bias else None\n";
        code += "        self.expand_bias = nn.UninitializedParameter() if bias else None\n";
        code += "\n";
        code += "    def initialize_parameters(self, x, lengths=None):\n";
        code += "        if self.has_uninitialized_params():\n";
        code += "            channels = x.shape[-1]\n";
        code += "            squeeze = self.squeeze or max(1, channels // self.reduction)\n";
        code += "            with torch.no_grad():\n";
        code += "                self.reduce_weight.materialize((squeeze, channels))\n";
        code += "                self.expand_weight.materialize((channels, squeeze))\n";
        code += "                nn.init.xavier_uniform_(self.reduce_weight)\n";
        code += "                nn.init.xavier_uniform_(self.expand_weight)\n";
        code += "                if self.reduce_bias is not None:\n";
        code += "                    self.reduce_bias.materialize((squeeze,))\n";
        code += "                    self.expand_bias.materialize((channels,))\n";
        code += "                    nn.init.zeros_(self.reduce_bias)\n";
        code += "                    nn.init.zeros_(self.expand_bias)\n";
        code += "\n";
        code += "    def forward(self, x, lengths=None):\n";
        code += "        own = x.new_full((x.size(0),), x.size(1)) if lengths is None else lengths.to(x.device)\n";
        code += "        real = (torch.arange(x.size(1), device=x.device)[None, :] < own[:, None])[..., None]  # each row's own steps\n";
        code += "        x = torch.where(real, x, 0.0)\n";
        code += "        mean = x.sum(dim=1) / own.clamp(1, x.size(1))[:, None].to(x.dtype)\n";
        code += "        hidden = self.activation(F.linear(mean, self.reduce_weight, self.reduce_bias))\n";
        code += "        return x * self.gate(F.linear(hidden, self.expand_weight, self.expand_bias))[:, None, :]\n";
        code += "\n";
    }
    if (has_type(NodeType::AttentivePool)) {
        code += "class AttentivePool(nn.modules.lazy.LazyModuleMixin, nn.Module):\n";
        code += "    # Attentive statistics pooling over the steps of [batch, steps, channels] (ECAPA-TDNN), as the Engine computes it: each\n";
        code += "    # channel's mean and std, its steps weighted by a softmax over the row's own steps. With the context a step is weighed\n";
        code += "    # against the row's plain mean and std too. Returns [batch, 2 x channels]: the means, then the stds; a row with no\n";
        code += "    # step gives 0. The channels are read on the first forward pass (as nn.LazyLinear reads its width).\n";
        code += "    def __init__(self, attention_size=128, context=True):\n";
        code += "        super().__init__()\n";
        code += "        self.attention_size, self.context = attention_size, context\n";
        code += "        self.attention_weight, self.attention_bias = nn.UninitializedParameter(), nn.UninitializedParameter()\n";
        code += "        self.score_weight, self.score_bias = nn.UninitializedParameter(), nn.UninitializedParameter()\n";
        code += "\n";
        code += "    def initialize_parameters(self, x, lengths=None):\n";
        code += "        if self.has_uninitialized_params():\n";
        code += "            channels = x.shape[-1]\n";
        code += "            with torch.no_grad():\n";
        code += "                self.attention_weight.materialize((self.attention_size, 3 * channels if self.context else channels))\n";
        code += "                self.attention_bias.materialize((self.attention_size,))\n";
        code += "                self.score_weight.materialize((channels, self.attention_size))\n";
        code += "                self.score_bias.materialize((channels,))\n";
        code += "                nn.init.xavier_uniform_(self.attention_weight)\n";
        code += "                nn.init.zeros_(self.attention_bias)\n";
        code += "                nn.init.xavier_uniform_(self.score_weight)\n";
        code += "                nn.init.zeros_(self.score_bias)\n";
        code += "\n";
        code += "    def forward(self, x, lengths=None):\n";
        code += "        own = x.new_full((x.size(0),), x.size(1)) if lengths is None else lengths.to(x.device)\n";
        code += "        real = (torch.arange(x.size(1), device=x.device)[None, :] < own[:, None])[..., None]  # each row's own steps\n";
        code += "        x = torch.where(real, x, 0.0)\n";
        code += "        seen = x\n";
        code += "        if self.context:\n";
        code += "            count = own.clamp(1, x.size(1))[:, None].to(x.dtype)\n";
        code += "            mean = x.sum(dim=1) / count\n";
        code += "            std = torch.sqrt(torch.where(real, x - mean[:, None, :], 0.0).pow(2).sum(dim=1) / count + 1e-5)\n";
        code += "            seen = torch.cat([x, mean[:, None, :].expand_as(x), std[:, None, :].expand_as(x)], dim=-1)\n";
        code += "        hidden = torch.tanh(F.linear(seen, self.attention_weight, self.attention_bias))\n";
        code += "        score = F.linear(hidden, self.score_weight, self.score_bias)\n";
        code += "        weights = torch.softmax(score.masked_fill(~real, torch.finfo(x.dtype).min), dim=1)\n";
        code += "        mean = (weights * x).sum(dim=1)\n";
        code += "        std = torch.sqrt((weights * (x - mean[:, None, :]).pow(2)).sum(dim=1) + 1e-5)\n";
        code += "        return torch.where(real.any(dim=1), torch.cat([mean, std], dim=1), 0.0)\n";
        code += "\n";
    }
    if (has_type(NodeType::CosineDense)) {
        code += "class CosineDense(nn.modules.lazy.LazyModuleMixin, nn.Module):\n";
        code += "    # scale x the cosine of the angle between a row and each class's own direction, as the Engine computes it: how long the\n";
        code += "    # row is does not matter. No bias. The width is read on the first forward pass (as nn.LazyLinear reads its own).\n";
        code += "    def __init__(self, classes, scale=30.0):\n";
        code += "        super().__init__()\n";
        code += "        self.classes, self.scale = classes, scale\n";
        code += "        self.weight = nn.UninitializedParameter()\n";
        code += "\n";
        code += "    def initialize_parameters(self, x):\n";
        code += "        if self.has_uninitialized_params():\n";
        code += "            with torch.no_grad():\n";
        code += "                self.weight.materialize((self.classes, x.shape[-1]))\n";
        code += "                nn.init.xavier_uniform_(self.weight)\n";
        code += "\n";
        code += "    def forward(self, x):\n";
        code += "        return self.scale * F.linear(F.normalize(x, dim=-1, eps=1e-6), F.normalize(self.weight, dim=-1, eps=1e-6))\n";
        code += "\n";
    }
    if (has_type(NodeType::AngularMarginLoss)) {
        code += "class AngularMarginLoss(nn.Module):\n";
        code += "    # Cross entropy where the right class has to win by an angle (ArcFace, AAM-Softmax), as the Engine computes it. The\n";
        code += "    # output is scale x the cosine of the angle to each class; the right class's cosine c becomes cos(angle + margin) or,\n";
        code += "    # past pi - margin, where that would rise again, c - margin x sin(margin). A target of -100 is left out.\n";
        code += "    def __init__(self, scale=30.0, margin=0.2):\n";
        code += "        super().__init__()\n";
        code += "        self.scale, self.margin = scale, margin\n";
        code += "\n";
        code += "    def forward(self, output, target):\n";
        code += "        if output.ndim not in (1, 2, 3) or not output.numel():\n";
        code += "            raise ValueError('AngularMarginLoss requires nonempty class-last scores')\n";
        code += "        if target.dtype not in (torch.int32, torch.int64):\n";
        code += "            raise ValueError('AngularMarginLoss requires integer class IDs')\n";
        code += "        if target.shape != output.shape[:-1] and not (output.ndim == 1 and target.numel() == 1):\n";
        code += "            raise ValueError('AngularMarginLoss needs one target per position')\n";
        code += "        scores = output.reshape(-1, output.shape[-1])\n";
        code += "        labels = target.reshape(-1).long()\n";
        code += "        active = labels != -100\n";
        code += "        if (active & ((labels < 0) | (labels >= scores.size(1)))).any():\n";
        code += "            raise ValueError('AngularMarginLoss target class out of range')\n";
        code += "        # Mask before the sine and log-softmax so padded NaNs have zero gradient.\n";
        code += "        scores = scores.masked_fill(~active[:, None], 0.0)\n";
        code += "        limits = torch.finfo(scores.dtype)\n";
        code += "        if (~torch.isfinite(scores) | (scores.abs() > min(limits.max, 1.01 * self.scale))).any():\n";
        code += "            raise ValueError('AngularMarginLoss expected finite scores within the Cosine Dense scale')\n";
        code += "        if self.margin == 0:\n";
        code += "            return F.cross_entropy(scores, labels)\n";
        code += "        # Use a wider intermediate only when scale squared or its floor cannot fit.\n";
        code += "        if self.scale**2 > limits.max or 1e-7 * self.scale**2 < limits.tiny:\n";
        code += "            scores = scores.double()\n";
        code += "        index = labels.masked_fill(~active, 0)[:, None]\n";
        code += "        x = scores.gather(1, index)\n";
        code += "        c, s = math.cos(self.margin), math.sin(self.margin)\n";
        code += "        sine2 = (self.scale - x) * (self.scale + x)\n";
        code += "        sine = sine2.clamp_min(1e-7 * self.scale**2).sqrt()\n";
        code += "        moved = torch.where(x > -self.scale * c, x * c - sine * s, x - self.scale * self.margin * s)\n";
        code += "        return F.cross_entropy(scores.scatter(1, index, moved), labels).to(output.dtype)\n";
        code += "\n";
    }

    // Model class; the helpers its steps' lines use go before it.
    const size_t before_model = code.size();
    StepsHelpers steps_helpers;
    code += "class GeneratedModel(nn.Module):\n";
    code += "    def __init__(self):\n";
    code += "        super(GeneratedModel, self).__init__()\n";

    // Generate layer definitions
    int layer_idx = 0;
    int embedding_layer_idx = -1;  // for tie_embedding on a TimeDistributed head
    bool plugin_code = false;      // an extension node wrote its own code
    std::set<int> windowed_attention;
    for (int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (!node) continue;

        // Skip Output nodes in __init__ (they don't have layers)
        if (node->type == NodeType::Output ||
            node->type == NodeType::SequenceTagOutput) {
            continue;
        }

        if (node->type == NodeType::PluginCustom) {
            const std::string comment = cyxwiz::SimulationNodeCodeComment(*node, "pytorch", "        ");
            plugin_code = plugin_code || !comment.empty();
            code += comment;
            continue;
        }
        std::string layer_code;
        if (node->type == NodeType::MultiHeadAttention) {
            TransformerConfiguration attention;
            if (const auto error = ResolveTransformerConfiguration(node->type, node->parameters, attention))
                return BlockedCodegenConfiguration("PyTorch", EffectiveNodeName(*node) + ": " + *error);
            if (attention.sliding_window > 0) windowed_attention.insert(node_id);
            layer_code = PyTorchAttentionLayer(*node, attention);
        } else {
            layer_code = NodeTypeToPythonLayer(*node);
        }
        if (!layer_code.empty()) {
            code += "        self.layer" + std::to_string(layer_idx) + " = " + layer_code + "\n";
            modules_.push_back({node->id, "layer" + std::to_string(layer_idx)});
            if (node->type == NodeType::Embedding) {
                embedding_layer_idx = layer_idx;
            }
            if (node->type == NodeType::TimeDistributed && embedding_layer_idx >= 0 &&
                PythonBoolLiteral(GetParamOrDefault(*node, "tie_embedding", "false")) == "True") {
                code += "        self.layer" + std::to_string(layer_idx) + ".weight = self.layer" +
                        std::to_string(embedding_layer_idx) + ".weight  # tied input/output embeddings\n";
            }
            layer_idx++;
        }
    }
    // A data or analysis pipeline (PCA, K-Means, a solver...) has no layers;
    // an extension node's own code is still written.
    const bool functional_model = layer_idx == 0 && !plugin_code && IsActivationOnlyGraph();
    if (layer_idx == 0 && !plugin_code && !functional_model) {
        return BlockedCodegenConfiguration(
            "PyTorch", "the graph has no model layers (it is a data or analysis pipeline): there is no PyTorch "
                       "model to write; run it in Studio");
    }

    code += "\n";

    // Word + POS fusion (the compiler's SequenceFeatureFusion route): a
    // Concatenate whose Input 1 and Input 2 are Embedding nodes. The model
    // input is the packed [batch, seq, 2] word/POS ids CyxWiz trains on.
    const auto fusion_input_embedding = [this](const MLNode& concat, size_t input_index) -> const MLNode* {
        if (concat.type != NodeType::Concatenate || concat.inputs.size() <= input_index) return nullptr;
        for (const auto& link : links_) {
            if (link.to_node != concat.id || link.to_pin != concat.inputs[input_index].id) continue;
            const MLNode* source = FindNodeById(link.from_node);
            return source && source->type == NodeType::Embedding ? source : nullptr;
        }
        return nullptr;
    };
    std::map<int, int> fusion_embedding_layer;  // Embedding node id -> layer index
    for (const auto& candidate : nodes_) {
        // Embeddings of two named parts joined are two inputs, not the fusion.
        if (!named_source_ && fusion_input_embedding(candidate, 0) && fusion_input_embedding(candidate, 1)) {
            fusion_embedding_layer[fusion_input_embedding(candidate, 0)->id] = -1;
            fusion_embedding_layer[fusion_input_embedding(candidate, 1)->id] = -1;
        }
    }

    // Branches (TOFIX228 1.5c, ORA-20): the forward carries `x` along the
    // chain; a node whose output is read again later (by two layers, by a
    // merge, or not by the very next layer) keeps it as v<id>, a layer that
    // reads another node's output takes it back, and Add / Multiply / Average
    // / Concatenate combine their inputs. A plain chain writes none of this,
    // so its code is as before. Graphs with the word + POS fusion or several
    // inputs keep the chain form.
    // A Split (A19) writes its two outputs as v<id>_0 and v<id>_1, and each
    // reader reads the output its link comes from.
    // A graph on a Data Loader's named pins (TOFIX251 251.13, 251.13b) takes
    // the branch form: each part is a forward argument, and the node a pin
    // feeds (or the data step after it, the audio's feature node) reads that
    // argument. The Data Loader, its Data Input and the data steps between
    // them (a Data Split: the run's rows and batches) are not the forward's,
    // nor is Pitch: the batches carry what it measures, two arguments more.
    const bool named = named_source_ != nullptr;
    ModelGraph graph = ReadModelGraph(sorted_ids);
    const bool follow_branches = named || (fusion_embedding_layer.empty() && graph.entry_nodes <= 1);
    std::set<int> off_forward;
    if (clean_loss_) {
        // The Engine makes both sounds and the features: every node up to the
        // pins the parts leave by.
        std::vector<int> up;
        for (const auto& node : nodes_)
            for (const auto& pin : node.outputs)
                if (std::any_of(named_inputs_.begin(), named_inputs_.end(),
                                [&](const ExportNamedInput& input) { return input.pin_id == pin.id; }))
                    up.push_back(node.id);
        while (!up.empty()) {
            const int id = up.back();
            up.pop_back();
            if (!off_forward.insert(id).second) continue;
            for (const auto& link : links_)
                if (link.to_node == id) up.push_back(link.from_node);
        }
    } else if (named) {
        off_forward.insert(named_source_->id);
        if (const MLNode* source = ::gui::DataInputUpstreamOf(*named_source_, nodes_, links_))
            off_forward.insert(source->id);
        for (const int id : graph.order) {
            bool fed = false, off = true;
            for (const ModelSource& source : graph.inputs[id]) {
                if (!source.node) continue;
                fed = true;
                off = off && off_forward.count(source.node) && !NamedInputAt(source);
            }
            if ((fed && off) || FindNodeById(id)->type == NodeType::Pitch) off_forward.insert(id);
        }
    }
    if (!follow_branches) {
        if (const MLNode* node = FindNodeById(graph_steps_node_)) {
            modules_.clear();
            return BlockedCodegenConfiguration(
                "PyTorch", EffectiveNodeName(*node) + ": code export writes a sequence's steps in a graph that branches "
                               "only with one input and no word + POS fusion; train it in Studio");
        }
        for (const int id : graph.order)
            if (const MLNode* n = FindNodeById(id); n->type == NodeType::Split) {
                modules_.clear();
                return BlockedCodegenConfiguration(
                    "PyTorch", EffectiveNodeName(*n) + ": code export writes a Split only in a graph with one input "
                               "and no word + POS fusion; train it in Studio");
            }
    }
    const auto is_split = [this](int id) {
        const MLNode* n = FindNodeById(id);
        return n && n->type == NodeType::Split;
    };
    std::set<int> saved;  // nodes whose output is kept as v<id>
    if (follow_branches) {
        // The forward's own order: a node off it (an unread feature node) is
        // not written, so it does not part a node from the next one.
        std::map<int, size_t> forward_position;
        for (const int id : graph.order)
            if (!off_forward.count(id)) forward_position.emplace(id, forward_position.size());
        for (const auto& [from, readers] : graph.readers) {
            if (is_split(from) || off_forward.count(from)) continue;  // read through v<id>_<pin>, or not the forward's
            bool keep = readers.size() > 1;
            for (const int reader : readers) {
                // A merge, or a layer of several inputs (TOFIX251 251.16),
                // reads each input by its own name.
                if (IsMergeNode(FindNodeById(reader)->type) || IsSeveralInputLayer(FindNodeById(reader)->type))
                    keep = true;
                const auto at = forward_position.find(reader);
                if (at == forward_position.end() || at->second != forward_position.at(from) + 1) keep = true;
            }
            if (keep) saved.insert(from);
        }
    }
    // Several losses (TOFIX251 251.15): each loss's prediction is kept and the
    // forward returns them all, in the losses' order.
    const std::vector<const MLNode*> losses = ExportLosses();
    std::vector<ModelSource> predictions;
    // What a Monotonic Alignment or a Duration Average makes as a loss's target
    // (TOFIX251 251.16a, 251.20b): the forward returns it after the predictions.
    std::vector<const MLNode*> made_targets;
    if (losses.size() > 1) {
        if (!follow_branches) {
            modules_.clear();
            return BlockedCodegenConfiguration(
                "PyTorch", "code export writes a graph with several losses only with one input and no word + POS "
                           "fusion; train it in Studio");
        }
        for (const MLNode* loss : losses) {
            const ModelSource source = PredictionSource(graph, loss);
            if (!source.node) {
                modules_.clear();
                return BlockedCodegenConfiguration(
                    "PyTorch", EffectiveNodeName(*loss) + ": code export finds no model layer on its Predictions");
            }
            predictions.push_back(source);
            if (!is_split(source.node) && !NamedInputAt(source)) saved.insert(source.node);
        }
        for (const MLNode* loss : losses)
            if (const MLNode* maker = MadeTargetOf(*loss);
                maker && graph.position.count(maker->id) &&
                std::find(made_targets.begin(), made_targets.end(), maker) == made_targets.end()) {
                made_targets.push_back(maker);
                saved.insert(maker->id);
            }
    } else if (const MLNode* maker = losses.size() == 1 ? MadeTargetOf(*losses.front()) : nullptr) {
        modules_.clear();
        return BlockedCodegenConfiguration(
            "PyTorch", EffectiveNodeName(*losses.front()) + ": code export writes a loss on the " +
                           (maker->type == NodeType::DurationAverage
                                ? "Duration Average's output only beside the loss that trains the Mel"
                                : "Monotonic Alignment's durations only beside the losses that train its Means") +
                           " (the one-loss loop has no target made by the model); train it in Studio");
    }
    const auto var = [](int id) { return "v" + std::to_string(id); };
    int current = 0;       // the node whose output `x` holds
    int pending_save = 0;  // a node to keep as v<id> before the next line
    // What a reader of `source` reads: a Split's output, a kept output, or x
    const auto read = [&](const ModelSource& source) -> std::string {
        if (const ExportNamedInput* input = NamedInputAt(source)) return input->name;
        if (is_split(source.node)) return var(source.node) + "_" + std::to_string(source.pin);
        return saved.count(source.node) ? var(source.node) : std::string("x");
    };
    const auto first_source = [&](const MLNode& n) {
        const auto& sources = graph.inputs[n.id];
        return sources.empty() ? ModelSource{} : sources.front();
    };

    // Forward pass
    const bool lengths_argument = !named && options_.lengths_argument && !options_.token_pad_id &&
                                  !options_.packed_layer_nodes.empty();
    // A named part's lengths come as an argument beside it unless they are
    // counted from its pad id (the text's).
    // A part's lengths are written when a layer reads them, packed or on a
    // slot (TOFIX251 251.16a: the aligner reads the audio's).
    const auto lengths_read = [](const ExportNamedInput& input) {
        return !input.packed_layer_nodes.empty() || !input.slot_reader_nodes.empty();
    };
    const auto lengths_given = [&](const ExportNamedInput& input) { return !input.pad_id && lengths_read(input); };
    // The named parts as the forward takes them: each in pin order, then the
    // lengths given beside them.
    std::string arguments;
    if (named) {
        for (const auto& input : named_inputs_) arguments += (arguments.empty() ? "" : ", ") + input.name;
        for (const auto& input : named_inputs_)
            if (lengths_given(input)) arguments += ", " + input.name + "_lengths";
        std::string signature = "    def forward(self";
        for (const auto& input : named_inputs_) signature += ", " + input.name;
        for (const auto& input : named_inputs_)
            if (lengths_given(input)) signature += ", " + input.name + "_lengths=None";
        code += signature + "):\n";
        code += clean_loss_
                    ? "        # audio: the noisy sound as the layers read it (after a feature node: its features, scaled by "
                      "Normalize when the graph has one)" +
                          std::string(NamedInputCalled(kSoundPart) ? "; sound: the same noisy sound, [batch, samples, 1]"
                                                                   : "") +
                          "\n"
                    : "        # One argument per part of the Data Input, in pin order, as the Engine's batches give them "
                      "(a part after a feature node: its features)\n";
        std::string pictures;
        for (const auto& input : named_inputs_)
            if (input.type == kPictureType) pictures += (pictures.empty() ? "" : ", ") + input.name;
        if (!pictures.empty())
            code += "        # " + pictures + ": [batch, channels, height, width], as torch's layers hold pictures (the Engine's batches keep the channels last), and so a target of pictures\n";
        // Pitch's: this script does not measure them (TOFIX251 251.20b).
        std::string measured;
        for (const int id : graph.order) {
            const MLNode* pitch = FindNodeById(id);
            if (pitch->type != NodeType::Pitch) continue;
            for (const auto& input : named_inputs_)
                if (std::any_of(pitch->outputs.begin(), pitch->outputs.end(),
                                [&](const auto& pin) { return pin.id == input.pin_id; }))
                    measured += (measured.empty() ? "" : ", ") + input.name;
        }
        if (!measured.empty())
            code += "        # " + measured + ": [batch, frames, 1] on the audio's frames, measured by the Engine's Pitch "
                    "node and not by this script: (ln Hz - mean) / std of the Train recordings' voiced frames, 0 where "
                    "unvoiced; voiced is 1 or 0\n";
    } else {
        code += lengths_argument ? "    def forward(self, x, lengths=None):\n" : "    def forward(self, x):\n";
    }
    // The named part whose lengths layer `id` reads, or null.
    const auto lengths_input = [&](int id) -> const ExportNamedInput* {
        for (const auto& input : named_inputs_)
            if (std::find(input.packed_layer_nodes.begin(), input.packed_layer_nodes.end(), id) !=
                input.packed_layer_nodes.end())
                return &input;
        return nullptr;
    };
    // The Length Regulator whose made lengths layer `id` reads (TOFIX251
    // 251.16): the frames after it; null for every other layer.
    const auto made_lengths_of = [&](int id) -> const ExportMadeLengths* {
        for (const auto& made : made_lengths_)
            if (std::find(made.reader_nodes.begin(), made.reader_nodes.end(), id) != made.reader_nodes.end())
                return &made;
        return nullptr;
    };
    // Rows padded at the end whose recurrent layers read each row's length
    const auto packed = [&](int id) {
        // Match MultiHeadAttentionModule::Forward even after temporal convolutions.
        // A causal window never reaches a pad from a real query. Combining it
        // with a padding mask can leave later padded queries with no key.
        if (windowed_attention.count(id)) return false;
        if (named) return lengths_input(id) != nullptr || made_lengths_of(id) != nullptr;
        return (options_.token_pad_id || lengths_argument) &&
               std::find(options_.packed_layer_nodes.begin(), options_.packed_layer_nodes.end(), id) !=
                   options_.packed_layer_nodes.end();
    };
    // What layer `id` reads its rows' lengths, the key padding and the steps
    // from: its named part's own, or the one input's.
    // A reader of a regulator's made lengths reads v<regulator>_lengths,
    // _key_padding and _steps, written after the regulator's line.
    const auto lengths_of = [&](int id) {
        if (const ExportMadeLengths* made = made_lengths_of(id)) return var(made->maker_node) + "_lengths";
        const ExportNamedInput* input = lengths_input(id);
        return input ? input->name + "_lengths" : std::string("lengths");
    };
    const auto key_padding_of = [&](int id) {
        if (const ExportMadeLengths* made = made_lengths_of(id)) return var(made->maker_node) + "_key_padding";
        const ExportNamedInput* input = lengths_input(id);
        return input ? input->name + "_key_padding" : std::string("key_padding");
    };
    const auto steps_of = [&](int id) {
        if (const ExportMadeLengths* made = made_lengths_of(id)) return var(made->maker_node) + "_steps";
        const ExportNamedInput* input = lengths_input(id);
        return input ? input->name + ".size(1)" : std::string("steps");
    };
    // A layer after windows that change its rows' steps works them out itself.
    const auto after_windows = [this](int id) {
        const auto found = steps_layers_.find(id);
        return found != steps_layers_.end() && !found->second.path.rule.KeepsEveryLength();
    };
    const auto reads_with_attention = [&](const std::vector<int>& ids) {
        bool attention = false;
        for (const int id : ids)
            if (const MLNode* n = FindNodeById(id); n && !after_windows(id) && !windowed_attention.count(id))
                attention = attention || n->type == NodeType::MultiHeadAttention ||
                            n->type == NodeType::TransformerEncoder;
        return attention;
    };
    const auto reads_recurrent = [&](const std::vector<int>& ids) {
        return std::any_of(ids.begin(), ids.end(), [&](int id) {
            const MLNode* n = FindNodeById(id);
            return n && !after_windows(id) && IsRecurrentLayer(n->type);
        });
    };
    // Each named part's lengths, and its key padding for the attention that
    // reads them: counted from the text's pad id as a token graph counts
    // them, or given beside the part (None: every step is real).
    for (const auto& input : named_inputs_) {
        if (!lengths_read(input)) continue;
        const std::string& part = input.name;
        if (input.pad_id) {
            const std::string pad = std::to_string(*input.pad_id);
            code += "        # Each " + part + " row's real tokens: padded at the end with " + pad +
                    " (the Engine reads the same lengths)\n";
            code += "        " + part + "_lengths = (" + part + " != " + pad + ").sum(dim=1).clamp(min=1).cpu()\n";
        } else {
            code += "        # Each " + part + " row's own steps: padded at the end to the batch's longest, and the "
                    "batch carries each row's length (the Engine reads the same lengths); None: every step is real\n";
            code += "        " + part + "_lengths = torch.full((" + part + ".size(0),), " + part +
                    ".size(1), dtype=torch.long) if " + part + "_lengths is None else " + part + "_lengths.cpu()\n";
        }
        if (reads_with_attention(input.packed_layer_nodes))
            code += "        " + part + "_key_padding = torch.arange(" + part + ".size(1), device=" + part +
                    ".device)[None, :] >= " + part + "_lengths.to(" + part +
                    ".device)[:, None]  # True: a pad key, no attention\n";
    }
    if (lengths_argument) {
        code += "        # Each row's own steps: the rows are padded at the end to the batch's longest, and the batch "
                "carries each row's length (the Engine reads the same lengths); None: every step is real\n";
        code += "        steps = x.size(1)\n";
        code += "        lengths = torch.full((x.size(0),), steps, dtype=torch.long) if lengths is None else "
                "lengths.cpu()\n";
    }
    if (!named && (lengths_argument || (options_.token_pad_id && !options_.packed_layer_nodes.empty()))) {
        if (!lengths_argument) {
            const std::string pad = std::to_string(*options_.token_pad_id);
            code += "        # Each row's real tokens: the rows are padded at the end with " + pad +
                    " (the Engine reads the same lengths)\n";
            code += "        lengths = ((x if x.dim() == 2 else x[..., 0]) != " + pad +
                    ").sum(dim=1).clamp(min=1).cpu()\n";
            code += "        steps = x.size(1)\n";
        }
        if (reads_with_attention(options_.packed_layer_nodes))
            code += "        key_padding = torch.arange(steps, device=x.device)[None, :] >= "
                    "lengths.to(x.device)[:, None]  # True: a pad key, no attention\n";
    }
    layer_idx = 0;
    std::string unwritten_layer;  // the first model layer the forward has no code for
    for (int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (!node) continue;

        if (follow_branches && graph.position.count(node->id)) {
            if (off_forward.count(node->id)) continue;
            if (pending_save) {
                code += "        " + var(pending_save) + " = x\n";
                pending_save = 0;
            }
            if (IsMergeNode(node->type)) {
                std::vector<std::string> parts;
                for (const ModelSource& source : graph.inputs[node->id])
                    if (source.node) parts.push_back(read(source));
                std::string expr;
                if (node->type == NodeType::Concatenate) {
                    std::string dim = GetParamOrDefault(*node, "dim", "1");
                    // Pictures are [batch, height, width, channel] for the node,
                    // and torch's layers hold them channels first.
                    const int at = ReadsFeatureMap(*node) ? spatial::ParseIntParam(node->parameters, "dim", 1) : 0;
                    if (const int axis = at < 0 ? at + 4 : at; axis >= 1 && axis <= 3) dim = axis == 3 ? "1" : std::to_string(axis + 1);
                    expr = "torch.cat([";
                    for (size_t i = 0; i < parts.size(); ++i) expr += (i ? ", " : "") + parts[i];
                    expr += "], dim=" + dim + ")";
                } else {
                    const std::string op = node->type == NodeType::Multiply ? " * " : " + ";
                    for (size_t i = 0; i < parts.size(); ++i) expr += (i ? op : std::string()) + parts[i];
                    if (node->type == NodeType::Average) expr = "(" + expr + ") / " + std::to_string(parts.size());
                }
                code += "        x = " + expr + "\n";
                current = node->id;
                if (saved.count(node->id)) pending_save = node->id;
                continue;
            }
            // A Length Regulator, a Monotonic Alignment (TOFIX251 251.16 /
            // 251.16a, design tofix251_s16 section 28), a Duration Average
            // (251.20b), an Apply Mask or a Paired Embeddings: each input read
            // from its source (an unwired one is None) and the parts' lengths it
            // reads by slot; after a regulator, the frames' lengths it makes,
            // with the key padding or the steps the layers after it read.
            if (IsSeveralInputLayer(node->type)) {
                const std::vector<ModelSource>& sources = graph.inputs[node->id];
                const auto input_at = [&](size_t i) {
                    return i < sources.size() && sources[i].node ? read(sources[i]) : std::string("None");
                };
                const auto part_lengths = [&](const ExportNamedInput* input) {
                    return input && lengths_read(*input) ? input->name + "_lengths" : std::string("None");
                };
                const std::string layer = "self.layer" + std::to_string(layer_idx++);
                if (node->type == NodeType::MonotonicAlignment) {
                    code += "        x = " + layer + "(" + input_at(0) + ", " + input_at(1) + ", " +
                            part_lengths(NamedInputOf(kTextType)) + ", " + part_lengths(NamedInputOf(kSoundType)) +
                            ")  # each character's frames, found with no gradient\n";
                } else if (node->type == NodeType::ApplyMask) {
                    code += "        x = " + layer + "(" + input_at(0) + ", " + input_at(1) + ", " +
                            part_lengths(NamedInputCalled(kSoundPart)) + ")  # the mask on the noisy sound's spectrum, back to sound\n";
                } else if (node->type == NodeType::PairedEmbeddings) {
                    code += "        x = " + layer + "(" + input_at(0) + ", " + input_at(1) +
                            ")  # both encoders' rows, for the loss\n";
                } else if (node->type == NodeType::DurationAverage) {
                    code += "        x = " + layer + "(" + input_at(0) + ", " + input_at(1) + ", " + input_at(2) + ", " +
                            input_at(3) + ", " + part_lengths(NamedInputOf(kTextType)) +
                            ")  # each character's mean over its frames, no gradient\n";
                } else {
                    const ExportMadeLengths* made = MadeLengthsOf(node->id);
                    const bool made_read = made && !made->reader_nodes.empty();
                    const std::string made_name = var(node->id);
                    // The frame count: the frames part's padded length when the
                    // forward has it, else the longest row's sum of durations.
                    const std::string frames = made && NamedInputCalled(made->frames_part)
                                                   ? ", max_frames=" + made->frames_part + ".size(1)"
                                                   : std::string();
                    code += "        x, " + (made_read ? made_name + "_lengths" : std::string("_")) + " = " + layer +
                            "(" + input_at(0) + ", " + input_at(1) + ", " + input_at(2) + ", " +
                            part_lengths(NamedInputOf(kTextType)) + frames +
                            ")  # each character's vector repeated by its durations\n";
                    if (made_read && reads_with_attention(made->reader_nodes))
                        code += "        " + made_name + "_key_padding = torch.arange(x.size(1), device=x.device)[None, :] >= " +
                                made_name + "_lengths.to(x.device)[:, None]  # True: a frame past the row's own, no attention\n";
                    if (made_read && reads_recurrent(made->reader_nodes))
                        code += "        " + made_name + "_steps = x.size(1)\n";
                }
                current = node->id;
                if (saved.count(node->id)) pending_save = node->id;
                continue;
            }
            const ModelSource from = first_source(*node);
            if (from.node && (NamedInputAt(from) || is_split(from.node) ||
                              (from.node != current && saved.count(from.node))))
                code += "        x = " + read(from) + "\n";
            if (node->type == NodeType::Split) {
                // Output 1 = the first split_size entries along dim, Output 2 =
                // the rest; dim counts the batch as 0, as torch does. The
                // parameters are read as the compiler reads them.
                int dim = 1, size = 1;
                std::string refused;
                try {
                    dim = spatial::ParseIntParam(node->parameters, "dim", 1);
                    size = spatial::ParseIntParam(node->parameters, "split_size", 1);
                    if (dim == 0)
                        refused = "Split dim 0 is the batch; split a sample dimension (dim 1 = features)";
                    else if (size < 1)
                        refused = "Split split_size must be at least 1";
                    else if (SplitsImageData(*node))
                        refused = "code export cannot write a Split of image data yet (the Engine holds it as "
                                  "height, width, channel, torch channels first, so the parts would differ); "
                                  "train it in Studio";
                } catch (const std::exception& error) {
                    refused = error.what();
                }
                if (!refused.empty()) {
                    modules_.clear();
                    return BlockedCodegenConfiguration("PyTorch", EffectiveNodeName(*node) + ": " + refused);
                }
                code += "        " + var(node->id) + "_0, " + var(node->id) + "_1 = torch.split(x, [" +
                        std::to_string(size) + ", x.size(" + std::to_string(dim) + ") - " + std::to_string(size) +
                        "], dim=" + std::to_string(dim) + ")\n";
                current = 0;  // x is the Split's input, not one of its outputs
                continue;
            }
            current = node->id;
            if (saved.count(node->id)) pending_save = node->id;
        }

        if (node->type == NodeType::Embedding && fusion_embedding_layer.count(node->id)) {
            fusion_embedding_layer[node->id] = layer_idx++;  // applied at the Concatenate
            continue;
        }
        if (const MLNode* word = fusion_input_embedding(*node, 0)) {
            if (const MLNode* pos = fusion_input_embedding(*node, 1)) {
                code += "        # Word + POS ids packed as [batch, seq, 2]\n";
                code += "        x = torch.cat([self.layer" + std::to_string(fusion_embedding_layer[word->id]) +
                        "(x[..., 0].long()), self.layer" + std::to_string(fusion_embedding_layer[pos->id]) +
                        "(x[..., 1].long())], dim=-1)\n";
                continue;
            }
        }

        const auto activation = BuildActivationCodegen(
            ActivationCodegenTarget::PyTorch,
            node->type,
            node->parameters,
            "x");
        if (activation.handled) {
            code += "        x = " + activation.expression + "\n";
            continue;
        }

        if (const auto rows = rows_as_steps_.find(node->id); rows != rows_as_steps_.end())
            code += "        x = x.reshape(x.size(0), " + std::to_string(rows->second) +
                    ", -1).transpose(1, 2)  # each row holds a channel's steps after another's: [batch, steps, channels]\n";

        if (const auto steps = steps_layers_.find(node->id); steps != steps_layers_.end()) {
            const std::string lines = StepsLayerLines(*node, steps->second, packed(node->id), lengths_of(node->id),
                                                      layer_idx, steps_helpers);
            if (!lines.empty()) {
                code += lines;
                continue;
            }
        }

        // The Conv1D section (TOFIX251 251.10b): its rows enter as
        // [batch, channels, steps], the windows read each row's own steps
        // when the run carries the lengths, and the close pools them.
        if (sequence_section_ && node->id == sequence_section_->open_node) {
            if (sequence_section_->from_rows)
                code += "        x = x.reshape(x.size(0), " + std::to_string(sequence_section_->row_channels) +
                        ", -1)  # the rows are channel-major: [batch, channels, steps]\n";
            else
                code += "        x = x.transpose(1, 2)  # [batch, channels, steps], as torch's Conv1d reads them\n";
            if (packed(node->id)) code += "        conv_lengths = " + lengths_of(node->id) + "  # each row's own steps\n";
        }
        if (IsSequenceSectionWindow(node->type)) {
            code += SequenceWindowLines(*node, "self.layer" + std::to_string(layer_idx++) + "(x)", packed(node->id));
            continue;
        }
        if (sequence_section_ && node->id == sequence_section_->close_node && spatial::IsGlobalPoolLayer(node->type)) {
            const bool masked = packed(node->id);
            code += "        x = x.transpose(1, 2)  # [batch, steps, channels]: pooled over the steps\n";
            code += SequencePoolLines(*node, masked, "conv_lengths");
            if (masked && GlobalPoolStatisticOr(node->type, node->parameters) == SequencePoolStatistic::Max)
                code += "        x = torch.where(conv_lengths.to(x.device)[:, None] > 0, x, 0.0)  # a row with no "
                        "steps left pools to 0, as the Engine\n";
            continue;
        }
        // A Batch Norm inside the Conv1D section reading the lengths (TOFIX251
        // 251.10d): BatchNorm1d over the batch's real steps only, gathered as
        // [real steps, channels] (its statistics and running estimates are
        // torch's over them), and 0 after each row's own steps, as the
        // Engine's SequenceBatchNormModule. Without the lengths it is
        // BatchNorm1d on [batch, channels, steps], written below.
        if (node->type == NodeType::BatchNorm && sequence_section_ && packed(node->id)) {
            const std::string layer = "self.layer" + std::to_string(layer_idx++);
            code += "        valid = torch.arange(x.size(2), device=x.device)[None, :] < conv_lengths.to(x.device)[:, "
                    "None]  # each row's own steps\n";
            code += "        by_step = x.transpose(1, 2)  # [batch, steps, channels]\n";
            code += "        x = by_step.new_zeros(by_step.shape).index_put((valid,), " + layer +
                    "(by_step[valid])).transpose(1, 2)  # normalised over the real steps only, 0 after them\n";
            continue;
        }

        switch (node->type) {

            case NodeType::Dense:
            case NodeType::CosineDense:
            case NodeType::PReLU:
                code += "        x = self.layer" + std::to_string(layer_idx++) + "(x)\n";
                break;

            case NodeType::AttentivePool:
                code += "        x = self.layer" + std::to_string(layer_idx++) + "(x" +
                        (packed(node->id) ? ", " + lengths_of(node->id) : std::string()) + ")\n";
                break;

            // On a sequence's steps, or on a feature map, whose places are its
            // steps: [batch, channels, height, width] there.
            case NodeType::SqueezeExcitation: {
                const InputLayout layout = LayoutRead(*node);
                const std::string layer = "self.layer" + std::to_string(layer_idx++);
                if (layout == InputLayout::Sequence)
                    code += "        x = " + layer + "(x" +
                            (packed(node->id) ? ", " + lengths_of(node->id) : std::string()) + ")\n";
                else if (layout == InputLayout::FeatureMap)
                    code += "        x = " + layer + "(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(x.shape)\n";
                else if (unwritten_layer.empty())
                    unwritten_layer = EffectiveNodeName(*node) +
                                      ": code export cannot tell whether it reads a feature map or a sequence here; "
                                      "train it in Studio";
                break;
            }

            case NodeType::Dropout:
                code += "        x = F.dropout(x, p=" +
                        GetParamOrDefault(*node, "rate", "0.5") +
                        ", training=self.training)\n";
                break;

            // A Reshape cuts a picture's numbers in the Engine's order: height,
            // width, channel. Other layers learn any order.
            case NodeType::Flatten: {
                const auto& readers = graph.readers[node->id];
                const bool cut = ReadsFeatureMap(*node) && std::any_of(readers.begin(), readers.end(), [&](int reader) {
                    const MLNode* next = FindNodeById(reader);
                    return next && (next->type == NodeType::Reshape || next->type == NodeType::View);
                });
                code += std::string("        x = torch.flatten(x") + (cut ? ".movedim(1, -1)" : "") + ", 1)\n";
                break;
            }

            // The node's shape is per sample: the batch stays first. Rows the
            // Engine reads as an image are height, width, channel; torch's
            // layers take channels first.
            case NodeType::Reshape:
            case NodeType::View: {
                const std::string shape = CsvToPythonListLiteral(GetParamOrDefault(*node, "shape", "-1"), "-1");
                bool image = std::count(shape.begin(), shape.end(), ',') == 2;
                if (image) {
                    image = false;
                    for (const int reader : graph.readers[node->id]) {
                        const MLNode* next = FindNodeById(reader);
                        if (next && (spatial::IsSpatialLayer(next->type) || spatial::IsGlobalPoolLayer(next->type)))
                            image = true;
                    }
                }
                const MLNode* source = FindNodeById(first_source(*node).node);
                const bool cut = source && (source->type == NodeType::Reshape || source->type == NodeType::View);
                code += std::string("        x = x") + (!cut && ReadsFeatureMap(*node) ? ".movedim(1, -1)" : "") + ".reshape(x.size(0), *" + shape + ")" +
                        (image ? ".permute(0, 3, 1, 2)  # rows are height, width, channel" : "") + "\n";
                break;
            }

            // The node's dim counts a sample's axes, as the compiler reads it;
            // torch counts the batch first.
            case NodeType::Unsqueeze: {
                try {
                    const int dim = spatial::ParseIntParam(node->parameters, "dim", 0);
                    code += "        x = x.unsqueeze(" + std::to_string(dim >= 0 ? dim + 1 : dim) +
                            ")  # the node's dim " + std::to_string(dim) + ", counted after the batch\n";
                } catch (const std::exception& error) {
                    if (unwritten_layer.empty()) unwritten_layer = EffectiveNodeName(*node) + ": " + error.what();
                }
                break;
            }

            case NodeType::Output:
            case NodeType::SequenceTagOutput:
                code += "        # Output layer\n";
                break;

            // ===== Transformer Layers =====
            case NodeType::TransformerEncoder:
                code += "        x = self.layer" + std::to_string(layer_idx++) +
                        (packed(node->id) ? "(x, src_key_padding_mask=" + key_padding_of(node->id) + ")\n"
                                          : std::string("(x)\n"));
                break;

            case NodeType::CyxTransformerDecoder:
            case NodeType::TransformerDecoder:
                code += "        x = self.layer" + std::to_string(layer_idx++) + "(x)\n";
                break;

            case NodeType::PositionalEncoding:
                code += "        x = self.layer" + std::to_string(layer_idx++) + "(x)\n";
                break;

            // ===== RNN Layers =====
            case NodeType::LSTM:
            case NodeType::GRU:
            case NodeType::RNN: {
                const std::string call = RecurrentCallLine(*node, "self.layer" + std::to_string(layer_idx++));
                code += packed(node->id) ? PackedRecurrentLines(call, lengths_of(node->id), steps_of(node->id)) : call;
                code += RecurrentLastStepLine(*node, packed(node->id));
                break;
            }

            // ===== Normalization Layers =====
            case NodeType::BatchNorm:
            case NodeType::LayerNorm:
            case NodeType::GroupNorm:
            case NodeType::InstanceNorm:
                code += "        x = self.layer" + std::to_string(layer_idx++) + "(x)\n";
                break;

            // ===== Embedding =====
            case NodeType::Embedding:
            case NodeType::TimeDistributed:
                code += "        x = self.layer" + std::to_string(layer_idx++) + "(x)\n";
                break;

            // ===== Attention =====
            case NodeType::MultiHeadAttention:
                // Token-derived lengths have a minimum of one. Supplied and
                // graph-produced lengths can instead hide every key in a row.
                if (packed(node->id) && (named || lengths_argument)) {
                    steps_helpers.attend = true;
                    code += "        x = attend_steps(self.layer" + std::to_string(layer_idx++) + ", x, " +
                            key_padding_of(node->id) + ")\n";
                    break;
                }
                code += "        x, _ = self.layer" + std::to_string(layer_idx++) +
                        (packed(node->id) ? "(x, x, x, key_padding_mask=" + key_padding_of(node->id) +
                                                ")  # self-attention, pad keys hidden\n"
                                          : std::string("(x, x, x)  # self-attention\n"));
                break;

            // ===== Signal / Control Nodes =====
            case NodeType::Constant: {
                std::string val = "0.0";
                auto it = node->parameters.find("value");
                if (it != node->parameters.end() && !it->second.empty()) val = it->second;
                code += "        signal_" + std::to_string(node->id) + " = " + val + "\n";
                break;
            }
            case NodeType::SignalSlider: {
                std::string val = "0.0";
                auto it = node->parameters.find("value");
                if (it != node->parameters.end() && !it->second.empty()) val = it->second;
                std::string mn = "-1.0", mx = "1.0";
                it = node->parameters.find("min");
                if (it != node->parameters.end() && !it->second.empty()) mn = it->second;
                it = node->parameters.find("max");
                if (it != node->parameters.end() && !it->second.empty()) mx = it->second;
                code += "        signal_" + std::to_string(node->id) + " = " + val + "  # slider [" + mn + ", " + mx + "]\n";
                break;
            }
            case NodeType::SineWave: {
                std::string amp = "1.0", freq = "1.0", phase = "0.0", offset = "0.0";
                auto it = node->parameters.find("amplitude");
                if (it != node->parameters.end() && !it->second.empty()) amp = it->second;
                it = node->parameters.find("frequency");
                if (it != node->parameters.end() && !it->second.empty()) freq = it->second;
                it = node->parameters.find("phase");
                if (it != node->parameters.end() && !it->second.empty()) phase = it->second;
                it = node->parameters.find("offset");
                if (it != node->parameters.end() && !it->second.empty()) offset = it->second;
                code += "        signal_" + std::to_string(node->id) + " = " + amp + " * np.sin(2 * np.pi * " + freq + " * t + " + phase + ") + " + offset + "\n";
                break;
            }
            case NodeType::StepSignal: {
                std::string step_t = "0.5", init = "0.0", final_v = "1.0";
                auto it = node->parameters.find("step_time");
                if (it != node->parameters.end() && !it->second.empty()) step_t = it->second;
                it = node->parameters.find("initial_value");
                if (it != node->parameters.end() && !it->second.empty()) init = it->second;
                it = node->parameters.find("final_value");
                if (it != node->parameters.end() && !it->second.empty()) final_v = it->second;
                code += "        signal_" + std::to_string(node->id) + " = " + final_v + " if t >= " + step_t + " else " + init + "\n";
                break;
            }
            case NodeType::RampSignal: {
                std::string start = "0.0", end = "1.0", dur = "5.0";
                auto it = node->parameters.find("start_value");
                if (it != node->parameters.end() && !it->second.empty()) start = it->second;
                it = node->parameters.find("end_value");
                if (it != node->parameters.end() && !it->second.empty()) end = it->second;
                it = node->parameters.find("duration");
                if (it != node->parameters.end() && !it->second.empty()) dur = it->second;
                code += "        signal_" + std::to_string(node->id) + " = " + start + " + np.clip(t / " + dur + ", 0.0, 1.0) * (" + end + " - " + start + ")\n";
                break;
            }
            case NodeType::SignalScope:
                code += "        # Scope: visualize connected signal\n";
                break;

            // ===== Reinforcement Learning Nodes (GenerateRLCode) =====
            case NodeType::RLEnvironment:
            case NodeType::PolicyHead:
            case NodeType::ValueHead:
            case NodeType::PPO:
            case NodeType::QHead:
            case NodeType::SAC:
            case NodeType::TD3:
            case NodeType::DQN:
                break;

            case NodeType::GlobalAvgPool:
            case NodeType::GlobalMaxPool:
                if (!NodeTypeToPythonLayer(*node).empty()) {
                    code += "        x = self.layer" + std::to_string(layer_idx++) + "(x)\n";
                } else if (LayoutRead(*node) == InputLayout::Sequence) {  // [batch, length, features]: over time
                    code += SequencePoolLines(*node, packed(node->id), lengths_of(node->id));
                } else if (GivesMeanAndStd(node->type, node->parameters) && ReadsFeatureMap(*node)) {
                    if (unwritten_layer.empty())
                        unwritten_layer = EffectiveNodeName(*node) +
                                          ": mean + std statistics pool a sequence over time, not a feature map; "
                                          "choose mean";
                } else if (unwritten_layer.empty()) {
                    // Pooled over the wrong axes, the script would train another network.
                    unwritten_layer = EffectiveNodeName(*node) +
                                      ": code export cannot tell whether it pools a feature map or a sequence here; "
                                      "train it in Studio";
                }
                break;

            // Every other node with a module in __init__ (Conv2D, the pools,
            // ...) is called on x. Without this the forward left them out and
            // the layers after them called the wrong self.layerN (ORA-26).
            // A model layer with no module here is not written at all: the
            // export is refused below, naming it, instead of writing a model
            // without it.
            default:
                if (node->type != NodeType::PluginCustom && !NodeTypeToPythonLayer(*node).empty())
                    code += "        x = self.layer" + std::to_string(layer_idx++) + "(x)\n";
                else if (node->type != NodeType::PluginCustom && GraphCompiler{}.IsModelLayer(node->type) &&
                         unwritten_layer.empty())
                    unwritten_layer = EffectiveNodeName(*node) + ": code export does not write " +
                                      NodeTypeLabel(node->type) + " layers yet; train it in Studio";
                break;
        }
    }
    // A model without one of its layers would run and train a different
    // network (LeNet-5 lost both average pools): say which, and stop.
    if (!unwritten_layer.empty()) {
        modules_.clear();  // no module of this graph is written
        return BlockedCodegenConfiguration("PyTorch", unwritten_layer);
    }
    code.insert(before_model, StepsHelperText(steps_helpers));
    if (!predictions.empty()) {
        // The last one computed is still x (its v<id> is written before a
        // next line only).
        std::string returned;
        for (const ModelSource& source : predictions)
            returned += (returned.empty() ? "" : ", ") +
                        (source.node == current && !is_split(source.node) ? std::string("x") : read(source));
        for (const MLNode* maker : made_targets)
            returned += ", " + (maker->id == current ? std::string("x") : read(ModelSource{maker->id, 0}));
        const bool averages = std::any_of(made_targets.begin(), made_targets.end(),
                                          [](const MLNode* maker) { return maker->type == NodeType::DurationAverage; });
        code += "        return " + returned +
                (made_targets.empty() ? "  # one prediction per loss, in the losses' order\n\n"
                 : averages           ? "  # one prediction per loss, in the losses' order, then the targets the model "
                                        "made (a pitch, or durations, per character)\n\n"
                                      : "  # one prediction per loss, in the losses' order, then the durations each "
                                        "aligner made (a loss's target)\n\n");
    } else {
        if (follow_branches) {
            const ModelSource prediction = PredictionSource(graph);
            if (prediction.node &&
                (is_split(prediction.node) || (prediction.node != current && saved.count(prediction.node))))
                code += "        x = " + read(prediction) + "\n";
        }
        code += "        return x\n\n";
    }

    if (!csv_.settings.empty()) return code + csv_export::Script(csv_, CodeFramework::PyTorch);
    // Functional activations have no parameters for an optimizer.
    if (functional_model) return code;

    // Training code
    code += "# Training setup\n";
    code += "if __name__ == '__main__':\n";
    code += "    # Create model\n";
    code += "    model = GeneratedModel()\n";
    code += "    print(model)\n\n";

    const bool per_token = std::any_of(nodes_.begin(), nodes_.end(),
                                       [](const MLNode& n) { return n.type == NodeType::TimeDistributed; });
    if (!predictions.empty())
        return code + PyTorchSeveralLossesLoop(losses, predictions, made_targets, named ? arguments : "data");
    const MLNode* loss_node = losses.empty() ? nullptr : losses.front();
    // A padded target into a loss that reads each row's length (TOFIX251
    // 251.14): the criterion gives a value per element, and masked_loss
    // averages (or sums) each row's real steps.
    const bool masked = !padded_targets_.empty() && loss_node && LossReadsTargetLengths(loss_node->type);
    const PyTorchCriterion criterion = PyTorchCriterionFor(
        loss_node, per_token, masked, loss_node ? TakenFromLayer(*loss_node) : std::string(), sample_rate_);
    code += "    # Loss (from the graph's loss node) and optimizer (from its optimizer node)\n";
    code += criterion.setup;
    code += PyTorchOptimizerSetup();

    code += "    # TODO: Add your training data here\n";
    code += "    # Example training loop:\n";
    code += "    # for epoch in range(num_epochs):\n";
    if (!criterion.each_epoch.empty()) code += "    #     " + criterion.each_epoch + "\n";
    // Each batch: the forward's arguments (data, or the named parts in pin
    // order and the lengths given beside them), then the target.
    // A padded target comes after the inputs, named after its part, with
    // its lengths; so does the part that says which rows are the same item,
    // unless the forward takes it already.
    const std::string batch = named ? arguments : std::string("data");
    std::string target = masked ? padded_targets_.front() : std::string("target");
    std::string compared = target;
    bool given = false;  // the forward takes it too
    if (loss_node && !masked) {
        const std::string part = LearnsData(*loss_node) ? batch : ExportTargetOf(*loss_node);
        given = ArgumentNames(batch).count(part) > 0;
        if (given || LossComparesPairs(loss_node->type)) target = part;
        compared = ComparedTarget(*loss_node, PredictionSource(graph), part, target);
    }
    const std::string unpacked = batch + (!given ? ", " + target : ArgumentNames(batch).size() == 1 ? "," : "") +
                                 (masked ? ", " + target + "_lengths" : std::string());
    code += "    #     for batch_idx, (" + unpacked + ") in enumerate(train_loader):\n";
    code += NormalizeLine("    #         ", unpacked, true);
    code += "    #         optimizer.zero_grad()\n";
    code += "    #         output = model(" + batch + ")\n";
    if (masked && LossTargetsLog1p(loss_node->parameters))
        code += "    #         " + target + " = torch.log1p(" + target + ".float())  # Targets: log(1 + target)\n";
    const std::string weight = OneLossWeight().empty() ? std::string() : OneLossWeight() + " * ";
    code += criterion.takes_lengths
                ? "    #         loss = " + weight + "criterion(output, " + target +
                      (masked ? ", " + target + "_lengths" : std::string()) + ")\n"
            : masked ? "    #         loss = " + weight + "masked_loss(criterion, output, " + target + ", " + target +
                         "_lengths, '" + GetParamOrDefault(*loss_node, "reduction", "mean") + "')\n"
                   : "    #         loss = " + weight + "criterion(" + ReplaceWord(criterion.arguments, "target", compared) +
                         ")\n";
    code += PyTorchPenaltyLines();
    code += "    #         loss.backward()\n";
    code += PyTorchStepLines();

    return code;
}

std::vector<const MLNode*> GraphCodeExporter::ExportLosses() const {
    std::vector<const MLNode*> losses;
    for (const auto& node : nodes_)
        if (IsBuiltInLossNodeType(node.type)) losses.push_back(&node);
    std::stable_sort(losses.begin(), losses.end(), [](const MLNode* a, const MLNode* b) { return a->id < b->id; });
    return losses;
}

std::string GraphCodeExporter::OneLossWeight() const {
    const std::vector<const MLNode*> losses = ExportLosses();
    if (losses.size() != 1) return {};
    const float weight = LossWeightOf(losses.front()->parameters).value_or(1.0f);
    return weight == 1.0f ? std::string() : PyNumber(weight);
}

// The example loop of a graph with several losses (TOFIX251 251.15): a
// criterion per loss, the forward's predictions in the losses' order, and the
// loss as the sum of each loss times its weight, the weights written so a
// reader sees them (1 included). Each loss and prediction is named after its
// target (its named part) when every loss reads its own part, else head1,
// head2, ... in the losses' order. A target the model makes (TOFIX251
// 251.16a: a Monotonic Alignment's durations; 251.20b: a Duration Average's
// pitch) comes from the forward after
// the predictions, with the text's lengths (one per character); a target that
// is also a forward argument (the durations a Length Regulator reads) is
// unpacked once.
std::string GraphCodeExporter::PyTorchSeveralLossesLoop(const std::vector<const MLNode*>& losses,
                                                        const std::vector<ModelSource>& predictions,
                                                        const std::vector<const MLNode*>& made,
                                                        const std::string& batch) const {
    struct Head {
        const MLNode* loss = nullptr;
        std::string target;  // the loop's variable
        std::string name{};
        bool masked = false;
        bool logged = false;  // reads log(1 + target)
        std::string read{};   // the variable its term reads: the target, or its log
        const MLNode* made = nullptr;  // the layer that makes it (MadeTargetOf)
    };
    const std::set<std::string> arguments = ArgumentNames(batch);
    std::vector<Head> heads;
    std::set<std::string> targets;
    for (const MLNode* loss : losses) {
        Head head{loss, LearnsData(*loss) ? "data" : ExportTargetOf(*loss)};
        head.made = MadeTargetOf(*loss);
        if (head.made) head.target = MadeTargetName(*head.made);
        head.masked = LossReadsTargetLengths(loss->type) &&
                      (head.made || std::find(padded_targets_.begin(), padded_targets_.end(), head.target) !=
                                        padded_targets_.end());
        targets.insert(head.target);
        heads.push_back(std::move(head));
    }
    const bool own_parts = targets.size() == heads.size() && !targets.count("target");
    for (size_t i = 0; i < heads.size(); ++i)
        heads[i].name = own_parts ? heads[i].target : "head" + std::to_string(i + 1);
    // A loss on log(1 + target) reads the target replaced by its log, or its
    // own <target>_log when another loss reads that target as it is, or the
    // forward reads it.
    for (Head& head : heads) head.logged = head.masked && LossTargetsLog1p(head.loss->parameters);
    for (Head& head : heads) {
        const bool shared = head.logged && (arguments.count(head.target) > 0 ||
                                            std::any_of(heads.begin(), heads.end(), [&](const Head& other) {
                                                return other.target == head.target && !other.logged;
                                            }));
        head.read = shared ? head.target + "_log" : head.target;
    }

    std::string code = "    # Losses (from the graph's loss nodes, in their order) and optimizer (from its optimizer node)\n";
    std::vector<std::string> terms;
    std::string each_epoch;
    for (size_t i = 0; i < heads.size(); ++i) {
        const Head& head = heads[i];
        const MLNode* output = FindNodeById(predictions[i].node);
        const bool per_token = output && output->type == NodeType::TimeDistributed;
        const PyTorchCriterion criterion =
            PyTorchCriterionFor(head.loss, per_token, head.masked, TakenFromLayer(*head.loss), sample_rate_);
        const std::string criterion_name = "criterion_" + head.name;
        if (!criterion.each_epoch.empty())
            each_epoch += "    #     " + ReplaceWord(criterion.each_epoch, "criterion", criterion_name) + "\n";
        // A loss's own smoothing variable (BCE writes one) is named apart;
        // Cross Entropy's label_smoothing= keyword stays as torch spells it.
        const bool own_smoothing = criterion.setup.find("    label_smoothing = ") != std::string::npos;
        const std::string smoothing_name = own_smoothing ? "label_smoothing_" + head.name : "label_smoothing";
        code += ReplaceWord(ReplaceWord(criterion.setup, "criterion", criterion_name), "label_smoothing", smoothing_name);
        const std::string prediction = head.name + "_pred";
        const std::string read = ComparedTarget(*head.loss, predictions[i], head.target, head.read);
        const std::string weight = PyNumber(LossWeightOf(head.loss->parameters).value_or(1.0f));
        terms.push_back(weight + " * " +
                        (criterion.takes_lengths
                             ? criterion_name + "(" + prediction + ", " + head.read +
                                   (head.masked ? ", " + head.target + "_lengths" : std::string()) + ")"
                         : head.masked ? "masked_loss(" + criterion_name + ", " + prediction + ", " + head.read + ", " +
                                           head.target + "_lengths, '" +
                                           GetParamOrDefault(*head.loss, "reduction", "mean") + "')"
                                     : criterion_name + "(" +
                                           ReplaceWord(ReplaceWord(ReplaceWord(criterion.arguments, "output", prediction),
                                                                   "target", read),
                                                       "label_smoothing", smoothing_name) +
                                           ")"));
    }
    code += PyTorchOptimizerSetup();

    // Each batch: the forward's arguments, then each target once in the
    // losses' order, a padded one with its lengths; a target the forward
    // already takes adds its lengths only, a made one nothing.
    std::string unpacked = batch;
    std::set<std::string> unpacked_targets;
    for (const Head& head : heads) {
        if (head.made || !unpacked_targets.insert(head.target).second) continue;
        if (!arguments.count(head.target)) unpacked += ", " + head.target;
        if (head.masked && !arguments.count(head.target + "_lengths")) unpacked += ", " + head.target + "_lengths";
    }
    if (unpacked.find(',') == std::string::npos) unpacked += ",";  // a batch of one part
    std::string outputs;
    for (const Head& head : heads) outputs += (outputs.empty() ? "" : ", ") + head.name + "_pred";
    for (const MLNode* maker : made) outputs += ", " + MadeTargetName(*maker);
    code += "    # TODO: Add your training data here\n";
    code += "    # Example training loop:\n";
    code += "    # for epoch in range(num_epochs):\n" + each_epoch;
    code += "    #     for batch_idx, (" + unpacked + ") in enumerate(train_loader):\n";
    code += NormalizeLine("    #         ", unpacked, true);
    code += "    #         optimizer.zero_grad()\n";
    code += "    #         " + outputs + " = model(" + batch + ")\n";
    // A made target's lengths: the text's, counted as the forward counts them.
    const ExportNamedInput* text = NamedInputOf(kTextType);
    for (const MLNode* maker : made) {
        const std::string name = MadeTargetName(*maker);
        code += "    #         " + name + "_lengths = " +
                (text && text->pad_id ? "(" + text->name + " != " + std::to_string(*text->pad_id) + ").sum(dim=1).clamp(min=1)"
                 : text              ? text->name + "_lengths"
                                     : std::string("None")) +
                "  # one per character: the text's lengths\n";
    }
    std::set<std::string> logged;
    for (const Head& head : heads)
        if (head.logged && logged.insert(head.read).second)
            code += "    #         " + head.read + " = torch.log1p(" + head.target +
                    ".float())  # Targets: log(1 + target)\n";
    std::string sum;
    for (const auto& term : terms) sum += (sum.empty() ? "" : " + ") + term;
    code += "    #         loss = " + sum + "\n";
    code += PyTorchPenaltyLines();
    code += "    #         loss.backward()\n";
    code += PyTorchStepLines();
    return code;
}

std::string GraphCodeExporter::NormalizeLine(const std::string& indent, std::string unpacked, bool torch) const {
    if (!normalize_) return {};
    if (unpacked.ends_with(',')) unpacked.pop_back();  // a batch of one part
    const GraphPreprocessingConfig& scale = *normalize_;
    const std::string node = "# Normalize '" + OnOneLine(scale.norm_node_name) + "'";
    std::string values = unpacked.substr(0, unpacked.find(','));
    if (named_source_) {
        std::vector<std::string> pins;
        for (const auto& pin : named_source_->outputs) pins.push_back(pin.name);
        const size_t at = static_cast<size_t>(std::find(pins.begin(), pins.end(), scale.norm_part) - pins.begin());
        values = at < pins.size() ? ExportPartNames(pins)[at] : std::string();
        if (!values.empty() && !ArgumentNames(unpacked).count(values)) return {};  // nothing in the code reads the part
    }
    if (!scale.has_normalization || values.empty())
        return indent + node + " is not in this code: compile the graph to see what it scales\n";
    const bool channels = scale.norm_per_channel || (!scale.norm_per_column && !scale.norm_channel_mean.empty());
    const auto number = [](float value) {  // the shortest text that reads back as it
        char text[32];
        return std::string(text, std::to_chars(text, text + sizeof(text), value).ptr);
    };
    std::string mean = "mean", std_dev = "std", note = node + (normalizes_pictures_ ? " on pixels of 0 to 1" : "");
    if (!scale.norm_channel_mean.empty() && scale.norm_channel_mean.size() == scale.norm_channel_std.size()) {
        mean.clear(), std_dev.clear();
        for (size_t i = 0; i < scale.norm_channel_mean.size(); ++i) {
            mean += (i ? ", " : "") + number(scale.norm_channel_mean[i]);
            std_dev += (i ? ", " : "") + number(NormalizeDivisor(scale.norm_channel_std[i]));
        }
        for (std::string* list : {&mean, &std_dev})
            *list = torch ? "torch.tensor([" + *list + "])" + (channels ? ".view(-1, 1, 1)" : "") : "[" + *list + "]";
    } else if (scale.norm_statistics == "same" || (scale.norm_statistics == "training" && scale.norm_measured)) {
        mean = number(scale.norm_mean);
        std_dev = number(NormalizeDivisor(scale.norm_std));
    } else {
        note += std::string(": put its mean and std here") +
                (channels ? ", a pair for each channel" : scale.norm_per_column ? ", a pair for each column" : "") +
                "; a run measures them on the training rows";
    }
    if (scale.norm_measured) note += ": as the trained model measured them";
    return indent + values + " = (" + values + " - " + mean + ") / " + std_dev + "  " + note + "\n";
}

const MLNode* GraphCodeExporter::FindExportOptimizerNode() const {
    if (selected_optimizer_) return FindNodeById(selected_optimizer_->node_id);
    for (const auto& node : nodes_) {
        switch (node.type) {
            case NodeType::SGD: case NodeType::Adam: case NodeType::AdamW:
            case NodeType::RMSprop: case NodeType::Adagrad: case NodeType::NAdam:
                return &node;
            default:
                break;
        }
    }
    return nullptr;
}

// The scheduler node fed by the export optimizer's State output (TOFIX140
// A3), or nullptr. The compiler trains the same one.
const MLNode* GraphCodeExporter::FindExportSchedulerNode() const {
    const MLNode* optimizer = FindExportOptimizerNode();
    if (!optimizer) return nullptr;
    for (const auto& link : links_) {
        if (link.from_node != optimizer->id) continue;
        for (const auto& node : nodes_) {
            if (node.id != link.to_node) continue;
            switch (node.type) {
                case NodeType::StepLR: case NodeType::CosineAnnealing: case NodeType::ReduceOnPlateau:
                case NodeType::ExponentialLR: case NodeType::WarmupScheduler:
                    return &node;
                default:
                    break;
            }
        }
    }
    return nullptr;
}

// Training recipe in PyTorch terms, read from the first optimizer node
// (tofix112): optimizer + hyperparameters, AdamW no-decay groups, per-update
// warmup/decay LambdaLR matching WarmupDecayLR, and global-norm clipping.
std::string GraphCodeExporter::PyTorchOptimizerSetup() const {
    const MLNode* node = FindExportOptimizerNode();
    if (!node) {
        return "    optimizer = optim.Adam(model.parameters(), lr=0.001)  # no optimizer node in the graph\n\n";
    }
    const std::string lr = selected_optimizer_ ? nlohmann::json(selected_optimizer_->rate).dump()
                                               : GetParamOrAliases(*node, {"learning_rate", "lr"}, "0.001");
    const std::string betas = "(" + GetParamOrDefault(*node, "beta1", "0.9") + ", " +
                              GetParamOrDefault(*node, "beta2", "0.999") + ")";
    const std::string eps = GetParamOrDefault(*node, "epsilon", "1e-8");
    std::string code;
    std::string params = "model.parameters()";
    // weight_decay_exclude: the tensors that skip decay go in their own parameter group.
    const auto decay_groups = [&](const std::string& decay) {
        const std::string exclude = GetParamOrDefault(*node, "weight_decay_exclude", "none");
        const std::string groups =
            "[{'params': decay, 'weight_decay': " + decay + "}, {'params': no_decay, 'weight_decay': 0.0}]";
        const char* const decay_line =
            "    decay = [p for p in model.parameters() if all(p is not q for q in no_decay)]\n";
        if (exclude == "none") {
            // A Paired Embeddings' own (Module::GetNoDecayNames), whatever is
            // excluded; they are 1-D, so the groups below hold them too.
            std::string own;
            for (const std::string& layer : PairedLayers()) own += (own.empty() ? "*model." : ", *model.") + layer + ".parameters()";
            if (own.empty() || std::strtod(decay.c_str(), nullptr) == 0.0) return;
            code += "    # The learned scale (and bias) of the scores takes no weight decay: it is a setting, not a weight\n";
            code += "    no_decay = [" + own + "]\n";
            code += decay_line;
            params = groups;
            return;
        }
        code += "    # weight_decay_exclude=" + exclude + ": 1-D tensors (biases, norm scales)";
        code += exclude == "norms_biases_embeddings" ? " and embedding tables skip decay\n" : " skip decay\n";
        if (exclude == "norms_biases_embeddings")
            code += "    embedding_ids = {id(m.weight) for m in model.modules() if isinstance(m, (nn.Embedding, LearnedPositionalEncoding))}\n";
        // A looped block's step embedding is an embedding table too (TOFIX124 E7).
        if (exclude == "norms_biases_embeddings" && HasRepeatedDecoder())
            code += "    embedding_ids |= {id(m.step_embedding) for m in model.modules() if isinstance(m, RepeatedDecoderBlock) and m.step_embedding is not None}\n";
        code += "    no_decay = [p for p in model.parameters() if p.ndim < 2";
        code += exclude == "norms_biases_embeddings" ? " or id(p) in embedding_ids]\n" : "]\n";
        code += decay_line;
        params = groups;
    };
    if (selected_optimizer_) {
        decay_groups(nlohmann::json(selected_optimizer_->options.value("weight_decay", 0.0)).dump());
        code += "    optimizer = optim." + selected_optimizer_->name + "(" + params + ", lr=" + lr +
                ", **" + selected_optimizer_->options.dump() + ")\n";
    } else switch (node->type) {
        case NodeType::SGD:
            decay_groups(GetParamOrDefault(*node, "weight_decay", "0"));
            code += "    optimizer = optim.SGD(" + params + ", lr=" + lr + ", momentum=" +
                    GetParamOrDefault(*node, "momentum", "0.9") + ", weight_decay=" +
                    GetParamOrDefault(*node, "weight_decay", "0") +
                    (GetParamOrDefault(*node, "nesterov", "false") == "true" ? ", nesterov=True" : "") + ")\n";
            break;
        case NodeType::AdamW: {
            const std::string decay = GetParamOrDefault(*node, "weight_decay", "0.01");
            decay_groups(decay);
            code += "    optimizer = optim.AdamW(" + params + ", lr=" + lr + ", betas=" + betas + ", eps=" + eps +
                    ", weight_decay=" + decay + ")\n";
            break;
        }
        case NodeType::RMSprop:
            code += "    optimizer = optim.RMSprop(" + params + ", lr=" + lr + ", alpha=" +
                    GetParamOrDefault(*node, "alpha", "0.99") + ", eps=" + eps + ", momentum=" +
                    GetParamOrDefault(*node, "momentum", "0.0") + ")\n";
            break;
        case NodeType::Adagrad:
            code += "    optimizer = optim.Adagrad(" + params + ", lr=" + lr + ", eps=" +
                    GetParamOrDefault(*node, "epsilon", "1e-10") + ")\n";
            break;
        case NodeType::NAdam:
            code += "    optimizer = optim.NAdam(" + params + ", lr=" + lr + ", betas=" + betas + ", eps=" + eps + ")\n";
            break;
        default:
            code += "    optimizer = optim.Adam(" + params + ", lr=" + lr + ", betas=" + betas + ", eps=" + eps + ")\n";
            break;
    }
    const std::string schedule = GetParamOrDefault(*node, "lr_schedule", "none");
    if (schedule != "none") {
        code += "    # lr_schedule=" + schedule + " per optimizer update\n";
        code += "    total_updates = 1000  # TODO: epochs * ceil(batches_per_epoch / grad_accum_steps)\n";
        code += "    warmup_ratio = " + nlohmann::json(warmup_ratio_).dump() + "\n";
    }
    if (schedule == "one_cycle") {
        code += "    if warmup_ratio * total_updates == 1.0:\n";
        code += "        # A single rising update starts at the peak. OneCycleLR would divide by zero.\n";
        code += "        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates - 1, eta_min=" +
                lr + " / 250000)\n";
        code += "    else:\n";
        code += "        scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=" + lr +
                ", total_steps=total_updates, pct_start=warmup_ratio, cycle_momentum=False)\n";
    } else if (schedule != "none") {
        const std::string decay = schedule == "warmup_linear" ? "linear"
                                : schedule == "warmup_constant" ? "constant" : "cosine";
        code += "    whole, fraction = divmod(warmup_ratio * total_updates, 1)\n";
        code += "    warmup = int(whole) + (fraction >= 0.5)  # CyxWiz rounds a half update up\n";
        code += "    min_ratio = " + nlohmann::json(min_lr_ratio_).dump() + "\n";
        code += "    def lr_factor(done):  # done = completed updates; returns the factor for the next one\n";
        code += "        u = min(max(done + 1, 1), total_updates)\n";
        code += "        if u <= warmup:\n";
        code += "            return u / warmup\n";
        if (decay == "constant") {
            code += "        return 1.0\n";
        } else {
            code += "        p = (u - warmup) / max(1, total_updates - warmup)\n";
            code += decay == "linear"
                ? "        return min_ratio + (1 - min_ratio) * (1 - p)\n"
                : "        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))\n";
        }
        code += "    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_factor)\n";
    } else if (const MLNode* scheduler = FindExportSchedulerNode()) {
        const auto param = [scheduler](const char* key, const char* fallback) {
            return GetParamOrDefault(*scheduler, key, fallback);
        };
        code += "    # Scheduler node: stepped once per epoch\n";
        switch (scheduler->type) {
            case NodeType::StepLR:
                code += "    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=" + param("step_size", "10") +
                        ", gamma=" + param("gamma", "0.1") + ")\n";
                break;
            case NodeType::CosineAnnealing:
                code += "    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=" + param("T_max", "100") +
                        ", eta_min=" + param("eta_min", "0.0") + ")\n";
                break;
            case NodeType::ReduceOnPlateau:
                code += "    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=" +
                        param("factor", "0.1") + ", patience=" + param("patience", "10") + ", threshold=" +
                        param("threshold", "0.0001") + ", threshold_mode='abs', min_lr=" + param("min_lr", "0.0") +
                        ")\n";
                break;
            case NodeType::ExponentialLR:
                code += "    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=" + param("gamma", "0.95") +
                        ")\n";
                break;
            default:
                code += "    scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=" +
                        param("start_factor", "0.1") + ", end_factor=1.0, total_iters=" +
                        param("warmup_epochs", "5") + ")\n";
                break;
        }
    }
    return code + "\n";
}

// The regularization node feeding the export optimizer's Loss input
// (TOFIX140 A4) as a loss term; the compiler trains the same one.
std::string GraphCodeExporter::PyTorchPenaltyLines() const {
    const MLNode* optimizer = FindExportOptimizerNode();
    if (!optimizer) return {};
    for (const auto& link : links_) {
        if (link.to_node != optimizer->id) continue;
        for (const auto& node : nodes_) {
            if (node.id != link.from_node) continue;
            const std::string lambda = GetParamOrDefault(node, "lambda", "0.01");
            // Without the scale and the bias of a Paired Embeddings, as with
            // weight decay.
            std::string without;
            for (const std::string& layer : PairedLayers())
                without += (without.empty() ? " if not" : " and not") + (" name.startswith('" + layer + ".')");
            const std::string over = without.empty() ? " for p in model.parameters())"
                                                     : " for name, p in model.named_parameters()" + without + ")";
            const std::string l1 = "sum(p.abs().sum()" + over;
            const std::string l2 = "sum(p.pow(2).sum()" + over;
            switch (node.type) {
                case NodeType::L1Regularization:
                    return "    #         loss = loss + " + lambda + " * " + l1 + "  # L1 Regularization node\n";
                case NodeType::L2Regularization:
                    return "    #         loss = loss + " + lambda + " * " + l2 + "  # L2 Regularization node\n";
                case NodeType::ElasticNet: {
                    const std::string ratio = GetParamOrDefault(node, "l1_ratio", "0.5");
                    return "    #         loss = loss + " + lambda + " * (" + ratio + " * " + l1 + " + (1 - " +
                           ratio + ") * " + l2 + ")  # Elastic Net node\n";
                }
                default:
                    break;
            }
        }
    }
    return {};
}

std::string GraphCodeExporter::PyTorchStepLines() const {
    const MLNode* node = FindExportOptimizerNode();
    std::string code;
    if (node) {
        const std::string clip = GetParamOrDefault(*node, "grad_clip_norm", "0");
        if (std::strtod(clip.c_str(), nullptr) > 0.0) {
            code += "    #         torch.nn.utils.clip_grad_norm_(model.parameters(), " + clip + ")\n";
        }
    }
    code += "    #         optimizer.step()\n";
    // PairedEmbeddings::SetParameters holds it.
    for (const std::string& layer : PairedLayers())
        code += "    #         with torch.no_grad():\n    #             model." + layer + ".log_scale.clamp_(max=math.log(" +
                PyNumber(PairedEmbeddings::kMostScale) + "))  # the scale of the scores never goes above it\n";
    if (node && GetParamOrDefault(*node, "lr_schedule", "none") != "none") {
        code += "    #         scheduler.step()\n";
    } else if (const MLNode* scheduler = FindExportSchedulerNode()) {
        code += scheduler->type == NodeType::ReduceOnPlateau
            ? "    #     scheduler.step(val_loss)  # after validating the epoch\n"
            : "    #     scheduler.step()  # after each epoch\n";
    }
    return code;
}

std::string GraphCodeExporter::GenerateTensorFlowCode(const std::vector<int>& sorted_ids) {
    // An RL graph: Stable-Baselines3 (PyTorch) is the code
    if (IsRLGraph(sorted_ids)) {
        return "# RL graphs generate Stable-Baselines3 (PyTorch) code.\n\n" + GenerateRLCode(sorted_ids);
    }
    if (const auto error = FindPyTorchOnlyLayerRefusal(sorted_ids, "TensorFlow")) {
        return BlockedCodegenConfiguration("TensorFlow", *error);
    }
    if (const auto error = FindExportRefusal(CodeFramework::TensorFlow)) {
        return BlockedCodegenConfiguration("TensorFlow", *error);
    }
    if (const auto error = FindUnsupportedSequentialLayerError(sorted_ids)) {
        return BlockedCodegenConfiguration("TensorFlow", *error);
    }
    if (const auto error = FindSequenceSectionRefusal(sorted_ids)) {
        return BlockedCodegenConfiguration("TensorFlow", *error);
    }
    if (const auto error = FindDenseActivationConfigurationError(sorted_ids)) {
        return BlockedCodegenConfiguration("TensorFlow", *error);
    }
    if (const auto error = FindBranchError(sorted_ids, "TensorFlow")) {
        return BlockedCodegenConfiguration("TensorFlow", *error);
    }

    for (int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (node && (node->type == NodeType::TransformerEncoder ||
                     IsDecoderBlockNode(node->type) ||
                     node->type == NodeType::PositionalEncoding)) {
            error_ = "TensorFlow: " + EffectiveNodeName(*node) +
                     ": Transformer and positional encoding export requires PyTorch or PyCyxWiz.";
            return "# TensorFlow export is blocked for the current CyxWiz "
                   "Transformer/PositionalEncoding runtime contract.\n"
                   "raise NotImplementedError('Use PyTorch or PyCyxWiz export "
                   "for this graph; TensorFlow parity is not yet proven.')\n";
        }
        if (node && node->type == NodeType::LayerNorm &&
            !GetParamOrDefault(*node, "normalized_shape", "").empty()) {
            error_ = "TensorFlow: " + EffectiveNodeName(*node) +
                     ": LayerNorm with an explicit normalized_shape requires PyTorch or PyCyxWiz.";
            return "# TensorFlow export is blocked for explicit Studio "
                   "LayerNorm normalized_shape.\n"
                   "raise NotImplementedError('TensorFlow LayerNormalization "
                   "selects axes but does not preserve the configured Studio "
                   "shape-size contract.')\n";
        }
    }

    std::string code;

    // Header
    code += "# Auto-generated TensorFlow model from CyxWiz Node Editor\n";
    code += "# Generated at: " + StampText() + "\n\n";
    code += "import tensorflow as tf\n";
    code += csv_.settings.empty() ? "from tensorflow.keras import layers, models, optimizers\n\n"
                                  : "from tensorflow.keras import layers\nimport csv\nimport numpy as np\n\n";

    // Model class using tf.keras
    code += "class GeneratedModel(tf.keras.Model):\n";
    code += "    def __init__(self):\n";
    code += "        super(GeneratedModel, self).__init__()\n";

    // Generate layer definitions
    int layer_idx = 0;
    for (int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (!node) continue;

        // Skip Output nodes in __init__
        if (node->type == NodeType::Output ||
            node->type == NodeType::SequenceTagOutput) {
            continue;
        }

        if (node->type == NodeType::PluginCustom) {
            code += cyxwiz::SimulationNodeCodeComment(*node, "tensorflow", "        ");
            continue;
        }
        std::string layer_code = NodeTypeToTensorFlowLayer(*node, layer_idx);
        if (!layer_code.empty()) {
            code += "        self.layer" + std::to_string(layer_idx) + " = " + layer_code + "\n";
            layer_idx++;
        }
    }

    code += "\n";

    // Call method (forward pass in TensorFlow)
    code += "    def call(self, x, training=False):\n";
    layer_idx = 0;
    for (int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (!node) continue;

        const auto activation = BuildActivationCodegen(
            ActivationCodegenTarget::TensorFlow,
            node->type,
            node->parameters,
            "x");
        if (activation.handled) {
            code += "        x = " + activation.expression + "\n";
            continue;
        }

        switch (node->type) {

            case NodeType::Dense:
            case NodeType::PReLU:
                code += "        x = self.layer" + std::to_string(layer_idx++) + "(x)\n";
                break;

            case NodeType::Dropout:
            case NodeType::BatchNorm:
            case NodeType::LayerNorm:
                code += "        x = self.layer" +
                        std::to_string(layer_idx++) +
                        "(x, training=training)\n";
                break;

            case NodeType::Flatten:
                code += "        x = tf.keras.layers.Flatten()(x)\n";
                break;

            case NodeType::Output:
            case NodeType::SequenceTagOutput:
                code += "        # Output layer\n";
                break;

            default:
                break;
        }
    }
    code += "        return x\n\n";
    if (!csv_.settings.empty()) return code + csv_export::Script(csv_, CodeFramework::TensorFlow);
    if (IsActivationOnlyGraph()) return code;

    // Training code
    code += "# Training setup\n";
    code += "if __name__ == '__main__':\n";
    code += "    # Create model\n";
    code += "    model = GeneratedModel()\n";
    code += "    model.build(input_shape=(None, 784))  # Adjust input shape as needed\n";
    code += "    model.summary()\n\n";

    code += "    # Compile model\n";
    code += UnexportedLossNote(ExportLosses(), "    ");
    code += "    model.compile(\n";
    if (selected_optimizer_)
        code += "        optimizer=tf.keras.optimizers." + selected_optimizer_->name + "(learning_rate=" +
                nlohmann::json(selected_optimizer_->rate).dump() + ", **" + selected_optimizer_->options.dump() + "),\n";
    else
        code += "        optimizer='adam',\n";
    // The model ends in raw scores, as the Engine trains it: a last Softmax
    // before the cross-entropy is left out, the loss applies it (TOFIX242 2.7b).
    code += "        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),\n";
    if (const std::string weight = OneLossWeight(); !weight.empty())
        code += "        loss_weights=[" + weight + "],  # the loss node's Weight\n";
    code += "        metrics=['accuracy']\n";
    code += "    )\n\n";

    code += "    # TODO: Add your training data here\n";
    code += "    # Example training:\n";
    code += NormalizeLine("    # ", "x_train", false);
    code += std::string("    # model.fit(x_train, ") + (LearnsData() ? "x_train" : "y_train") +
            ", epochs=10, batch_size=32, validation_split=0.2)\n";

    return code;
}

std::string GraphCodeExporter::GenerateKerasCode(const std::vector<int>& sorted_ids) {
    // An RL graph: Stable-Baselines3 (PyTorch) is the code
    if (IsRLGraph(sorted_ids)) {
        return "# RL graphs generate Stable-Baselines3 (PyTorch) code.\n\n" + GenerateRLCode(sorted_ids);
    }
    if (const auto error = FindPyTorchOnlyLayerRefusal(sorted_ids, "Keras")) {
        return BlockedCodegenConfiguration("Keras", *error);
    }
    if (const auto error = FindExportRefusal(CodeFramework::Keras)) {
        return BlockedCodegenConfiguration("Keras", *error);
    }
    if (const auto error = FindUnsupportedSequentialLayerError(sorted_ids)) {
        return BlockedCodegenConfiguration("Keras", *error);
    }
    if (const auto error = FindSequenceSectionRefusal(sorted_ids)) {
        return BlockedCodegenConfiguration("Keras", *error);
    }
    if (const auto error = FindDenseActivationConfigurationError(sorted_ids)) {
        return BlockedCodegenConfiguration("Keras", *error);
    }
    if (const auto error = FindBranchError(sorted_ids, "Keras")) {
        return BlockedCodegenConfiguration("Keras", *error);
    }

    for (int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (node && (node->type == NodeType::TransformerEncoder ||
                     IsDecoderBlockNode(node->type) ||
                     node->type == NodeType::PositionalEncoding)) {
            error_ = "Keras: " + EffectiveNodeName(*node) +
                     ": Transformer and positional encoding export requires PyTorch or PyCyxWiz.";
            return "# Keras export is blocked for the current CyxWiz "
                   "Transformer/PositionalEncoding runtime contract.\n"
                   "raise NotImplementedError('Use PyTorch or PyCyxWiz export "
                   "for this graph; Keras parity is not yet proven.')\n";
        }
        if (node && node->type == NodeType::LayerNorm &&
            !GetParamOrDefault(*node, "normalized_shape", "").empty()) {
            error_ = "Keras: " + EffectiveNodeName(*node) +
                     ": LayerNorm with an explicit normalized_shape requires PyTorch or PyCyxWiz.";
            return "# Keras export is blocked for explicit Studio LayerNorm "
                   "normalized_shape.\n"
                   "raise NotImplementedError('Keras LayerNormalization "
                   "selects axes but does not preserve the configured Studio "
                   "shape-size contract.')\n";
        }
    }

    std::string code;

    // Header
    code += "# Auto-generated Keras model from CyxWiz Node Editor\n";
    code += "# Generated at: " + StampText() + "\n\n";
    code += "import tensorflow as tf\n";
    code += "from tensorflow import keras\n";
    code += "from tensorflow.keras import layers\n\n";
    if (!csv_.settings.empty()) code += "import csv\nimport numpy as np\n\n";

    // Sequential model approach
    code += "# Build model using Sequential API\n";
    code += "model = keras.Sequential([\n";

    bool first_layer = true;
    std::string simulation_comments;  // after the layer list, outside it
    for (int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (!node) continue;

        // Output nodes are markers, as in the other exports: no layer (the
        // model's last layer gives the scores the loss reads).
        if (node->type == NodeType::Output || node->type == NodeType::SequenceTagOutput) continue;

        if (node->type == NodeType::PluginCustom) {
            simulation_comments += cyxwiz::SimulationNodeCodeComment(*node, "keras", "");
            continue;
        }

        std::string layer_code = NodeTypeToKerasLayer(*node);
        if (!layer_code.empty()) {
            if (!first_layer) {
                code += ",\n";
            }
            code += "    " + layer_code;
            first_layer = false;
        }
    }

    code += "\n])\n\n";
    if (!simulation_comments.empty()) code += simulation_comments + "\n";
    if (!csv_.settings.empty()) return code + csv_export::Script(csv_, CodeFramework::Keras);
    if (IsActivationOnlyGraph()) return code;

    // Model summary and compilation
    code += "# Model configuration\n";
    code += "model.build(input_shape=(None, 784))  # Adjust input shape as needed\n";
    code += "model.summary()\n\n";

    code += "# Compile model\n";
    code += UnexportedLossNote(ExportLosses(), "");
    code += "model.compile(\n";
    if (selected_optimizer_)
        code += "    optimizer=keras.optimizers." + selected_optimizer_->name + "(learning_rate=" +
                nlohmann::json(selected_optimizer_->rate).dump() + ", **" + selected_optimizer_->options.dump() + "),\n";
    else
        code += "    optimizer='adam',\n";
    code += "    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),\n";
    if (const std::string weight = OneLossWeight(); !weight.empty())
        code += "    loss_weights=[" + weight + "],  # the loss node's Weight\n";
    code += "    metrics=['accuracy']\n";
    code += ")\n\n";

    code += "# TODO: Add your training data here\n";
    code += "# Example training:\n";
    code += NormalizeLine("# ", "x_train", false);
    code += "# history = model.fit(\n";
    code += LearnsData() ? "#     x_train, x_train,\n" : "#     x_train, y_train,\n";
    code += "#     epochs=10,\n";
    code += "#     batch_size=32,\n";
    code += "#     validation_split=0.2\n";
    code += "# )\n";

    return code;
}

std::string GraphCodeExporter::GeneratePyCyxWizCode(const std::vector<int>& sorted_ids,
                                                   const TrainingConfiguration* bert) {
    // Check if this is an RL graph
    if (IsRLGraph(sorted_ids)) {
        return GenerateRLCode(sorted_ids);
    }
    std::string sequence;
    bool selection_only = false;
    if (sorted_ids.size() >= 2 && !named_source_ && !clean_loss_ && rows_as_steps_.empty()) {
        std::vector<const MLNode*> order;
        for (int id : sorted_ids) {
            if (const auto* node = FindNodeById(id)) order.push_back(node);
        }
        try {
            if (bert)
                sequence = sequence_export::BertSettings(order, links_, *bert);
            else if (order.size() == sorted_ids.size())
                sequence = sequence_export::Settings(order, links_, counted_classes_, audio_batch_, audio_sources_, selection_only);
        } catch (const std::invalid_argument& error) {
            return BlockedCodegenConfiguration("PyCyxWiz", error.what());
        }
    }
    if (sequence.empty()) {
        if (const auto error = FindPyTorchOnlyLayerRefusal(sorted_ids, "PyCyxWiz"))
            return BlockedCodegenConfiguration("PyCyxWiz", *error);
        // The generic emitter has no time-distributed projection. Falling
        // through used to return the input token IDs as the model output.
        for (int id : sorted_ids) {
            const auto* node = FindNodeById(id);
            if (node && node->type == NodeType::TimeDistributed)
                return BlockedCodegenConfiguration("PyCyxWiz", EffectiveNodeName(*node) +
                    ": TimeDistributed requires a supported sequence classifier");
        }
    }
    if (const auto error = FindExportRefusal(CodeFramework::PyCyxWiz)) {
        return BlockedCodegenConfiguration("PyCyxWiz", *error);
    }
    if (const auto error = FindUnsupportedSequentialLayerError(sorted_ids)) {
        return BlockedCodegenConfiguration("PyCyxWiz", *error);
    }
    if (const auto error = FindSequenceSectionRefusal(sorted_ids)) {
        return BlockedCodegenConfiguration("PyCyxWiz", *error);
    }
    if (const auto error = FindDenseActivationConfigurationError(sorted_ids)) {
        return BlockedCodegenConfiguration("PyCyxWiz", *error);
    }

    for (int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (node && node->type == NodeType::BatchNorm) {
            error_ = "PyCyxWiz: " + EffectiveNodeName(*node) +
                     ": The binding supports spatial BatchNorm2D only. Use PyTorch for BatchNorm1D.";
            return "# PyCyxWiz export is blocked for Studio BatchNorm1D.\n"
                   "raise NotImplementedError('The current cx.BatchNorm binding "
                   "is spatial BatchNorm2D; use Engine, PyTorch, or TensorFlow "
                   "until a BatchNorm1D module binding owns this contract.')\n";
        }
        if (node && node->type == NodeType::LayerNorm &&
            GetParamOrDefault(*node, "normalized_shape", "AUTO") == "AUTO" && InferredInputWidth(*node).empty()) {
            error_ = "PyCyxWiz: " + EffectiveNodeName(*node) +
                     ": Set normalized_shape explicitly for LayerNorm.";
            return "# PyCyxWiz export is blocked for automatic Studio "
                   "LayerNorm shape.\n"
                   "raise NotImplementedError('Set normalized_shape explicitly "
                   "or use Engine/PyTorch; PyCyxWiz has no lazy LayerNorm "
                   "constructor and the width comes from the data.')\n";
        }
    }

    std::string code;

    // Header
    code += "# Auto-generated PyCyxWiz model from CyxWiz Node Editor\n";
    code += "# Generated at: " + StampText() + "\n\n";
    code += "import pycyxwiz as cx\n";
    if (!csv_.settings.empty()) code += "import csv\n";
    code += "import numpy as np\n\n";

    if (!csv_.settings.empty()) return code + csv_export::Script(csv_, CodeFramework::PyCyxWiz);
    if (!sequence.empty()) {
        code += sequence + code_export::kPrepareDevice;
        if (audio_batch_) {
            code += code_export::kPythonPartition;
            code += sequence_export::kAudioPartitions;
        }
        code += sequence_export::kModel;
        if (!selection_only) code += sequence_export::kTrain;
        if (audio_batch_) code += sequence_export::kAudio;
        return code + sequence_export::kMain;
    }

    // Model class using pycyxwiz
    code += code_export::kPrepareDevice;
    code += "class GeneratedModel:\n";
    code += "    def __init__(self):\n";
    code += "        _prepare_device()\n";

    // Generate layer definitions
    int layer_idx = 0;
    for (int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (!node) continue;

        // Skip Output nodes in __init__
        if (node->type == NodeType::Output ||
            node->type == NodeType::SequenceTagOutput) {
            continue;
        }

        if (node->type == NodeType::PluginCustom) {
            code += cyxwiz::SimulationNodeCodeComment(*node, "pycyxwiz", "        ");
            continue;
        }
        std::string layer_code = NodeTypeToPyCyxWizLayer(*node);
        if (!layer_code.empty()) {
            code += "        self.layer" + std::to_string(layer_idx) + " = " + layer_code + "\n";
            layer_idx++;
        }
    }

    if (layer_idx == 0) code += "        pass\n";
    const bool functional_model = layer_idx == 0 && IsActivationOnlyGraph();
    code += "\n";

    // Forward method
    code += "    def forward(self, x, training=False):\n";
    layer_idx = 0;
    std::map<int, std::string> node_outputs;
    std::map<int, std::string> pin_outputs;
    std::string last_expr = "x";

    auto node_var = [](int node_id) {
        return "v" + std::to_string(node_id);
    };

    auto input_expr = [&](const MLNode& node, size_t input_index) {
        if (input_index >= node.inputs.size()) {
            return last_expr;
        }

        if (const auto* link = FeedingLink(node.id, node.inputs[input_index].id)) {
            auto pin_it = pin_outputs.find(link->from_pin);
            if (pin_it != pin_outputs.end()) return pin_it->second;
            auto it = node_outputs.find(link->from_node);
            return it != node_outputs.end() ? it->second : std::string("x");
        }

        return last_expr;
    };

    auto all_input_exprs = [&](const MLNode& node) {
        std::vector<std::string> inputs;
        for (size_t i = 0; i < node.inputs.size(); ++i) {
            const auto range = input_links_.equal_range({node.id, node.inputs[i].id});
            for (auto it = range.first; it != range.second; ++it) {
                const auto& link = *it->second;
                auto pin_it = pin_outputs.find(link.from_pin);
                if (pin_it != pin_outputs.end()) {
                    inputs.push_back(pin_it->second);
                    continue;
                }
                const auto source = node_outputs.find(link.from_node);
                inputs.push_back(source != node_outputs.end() ? source->second : "x");
            }
        }
        if (inputs.empty()) {
            inputs.push_back(last_expr);
        }
        return inputs;
    };

    auto python_list = [](const std::vector<std::string>& values) {
        std::string out = "[";
        for (size_t i = 0; i < values.size(); ++i) {
            if (i > 0) out += ", ";
            out += values[i];
        }
        out += "]";
        return out;
    };

    // Graph axes count only sample dimensions. The bound Tensor methods
    // include the batch. A negative axis must never reach back into it.
    const auto sample_axis = [](const std::string& input, int dim) {
        if (dim >= 0) return std::to_string(static_cast<long long>(dim) + 1);
        return "range(1, len(" + input + ".shape()))[" + std::to_string(dim) + "]";
    };
    bool has_index_select = false;

    for (int node_id : sorted_ids) {
        const MLNode* node = FindNodeById(node_id);
        if (!node) continue;

        std::string out = node_var(node->id);
        auto record_output = [&](const std::string& expr) {
            node_outputs[node->id] = expr;
            for (const auto& pin : node->outputs) {
                pin_outputs[pin.id] = expr;
            }
            last_expr = expr;
        };

        const auto activation = BuildActivationCodegen(
            ActivationCodegenTarget::PyCyxWiz,
            node->type,
            node->parameters,
            input_expr(*node, 0));
        if (activation.handled) {
            code += "        " + out + " = " + activation.expression + "\n";
            record_output(out);
            continue;
        }

        switch (node->type) {

            case NodeType::Dense:
            case NodeType::PReLU: {
                const std::string layer = "self.layer" + std::to_string(layer_idx++);
                const std::string input = input_expr(*node, 0);
                if (node->type == NodeType::Dense && InferredInputWidth(*node).empty()) {
                    // A data-dependent width becomes known on the first batch.
                    code += "        if " + layer + " is None:\n";
                    code += "            " + layer + " = cx.Dense(in_features=" + input +
                            ".shape()[-1], out_features=" + GetParamOrDefault(*node, "units", "64") + ")\n";
                }
                code += "        " + out + " = " + layer + ".forward(" + input + ")\n";
                record_output(out);
                break;
            }

            case NodeType::Dropout:
                code += "        " + out + " = cx.dropout(" +
                        input_expr(*node, 0) + ", p=" +
                        GetParamOrDefault(*node, "rate", "0.5") + ", training=training)\n";
                record_output(out);
                break;

            case NodeType::Flatten:
                code += "        " + out + " = " + input_expr(*node, 0) + ".flatten()\n";
                record_output(out);
                break;

            case NodeType::Reshape:
            case NodeType::View: {
                std::string shape = CsvToPythonListLiteral(GetParamOrDefault(*node, "shape", "-1"), "-1");
                code += "        " + out + " = " + input_expr(*node, 0) + ".view(" + shape + ")\n";
                record_output(out);
                break;
            }

            case NodeType::Permute: {
                std::string dims = CsvToPythonListLiteral(GetParamOrDefault(*node, "dims", "0,2,1"), "0,2,1");
                code += "        " + out + " = " + input_expr(*node, 0) + ".permute(" + dims + ")\n";
                record_output(out);
                break;
            }

            case NodeType::Squeeze: {
                int dim = -1;
                if (!sequence_parameter::ParseInteger(GetParamOrDefault(*node, "dim", "-1"), dim))
                    return BlockedCodegenConfiguration("PyCyxWiz", EffectiveNodeName(*node) + ": Squeeze dim must be an integer");
                const auto input = input_expr(*node, 0);
                if (dim == -1) {
                    // Squeeze all singleton sample axes, retaining a scalar as [batch, 1].
                    code += "        " + out + " = " + input + ".view(" + input + ".shape()[:1] + ([n for n in " +
                            input + ".shape()[1:] if n != 1] or [1]))\n";
                } else {
                    code += "        " + out + " = " + input + ".squeeze(" + sample_axis(input, dim) + ")\n";
                    code += "        if len(" + out + ".shape()) == 1:\n            " + out + " = " + out + ".unsqueeze(1)\n";
                }
                record_output(out);
                break;
            }

            case NodeType::Unsqueeze: {
                std::string dim = GetParamOrDefault(*node, "dim", "0");
                code += "        " + out + " = " + input_expr(*node, 0) + ".unsqueeze(" + dim + ")\n";
                record_output(out);
                break;
            }

            case NodeType::Split: {
                // Output 1 = the first split_size entries, Output 2 = the rest;
                // without the setting, 1, as the compiler reads it.
                std::string split_size = GetParamOrDefault(*node, "split_size", "1");
                std::string dim = GetParamOrDefault(*node, "dim", "1");
                const std::string source = input_expr(*node, 0);
                code += "        " + out + " = " + source + ".split([" + split_size + ", " + source +
                        ".shape()[" + dim + "] - " + split_size + "], " + dim + ")\n";
                node_outputs[node->id] = out + "[0]";
                for (size_t i = 0; i < node->outputs.size(); ++i) {
                    pin_outputs[node->outputs[i].id] = out + "[" + std::to_string(i) + "]";
                }
                last_expr = out + "[0]";
                break;
            }

            case NodeType::Concatenate: {
                std::string dim = GetParamOrDefault(*node, "dim", "1");
                code += "        " + out + " = cx.Tensor.cat(" + python_list(all_input_exprs(*node)) + ", " + dim + ")\n";
                record_output(out);
                break;
            }

            case NodeType::Add: {
                auto inputs = all_input_exprs(*node);
                code += "        " + out + " = " + inputs[0];
                for (size_t i = 1; i < inputs.size(); ++i) {
                    code += " + " + inputs[i];
                }
                code += "\n";
                record_output(out);
                break;
            }

            case NodeType::Multiply: {
                auto inputs = all_input_exprs(*node);
                code += "        " + out + " = " + inputs[0];
                for (size_t i = 1; i < inputs.size(); ++i) {
                    code += " * " + inputs[i];
                }
                code += "\n";
                record_output(out);
                break;
            }

            case NodeType::Average: {
                auto inputs = all_input_exprs(*node);
                code += "        " + out + " = (" + inputs[0];
                for (size_t i = 1; i < inputs.size(); ++i) {
                    code += " + " + inputs[i];
                }
                code += ") / " + std::to_string(inputs.size()) + ".0\n";
                record_output(out);
                break;
            }

            case NodeType::TensorSum:
            case NodeType::TensorMean:
            case NodeType::TensorMax:
            case NodeType::TensorMin:
            case NodeType::TensorProd:
            case NodeType::TensorVar:
            case NodeType::TensorStd: {
                std::string method;
                switch (node->type) {
                    case NodeType::TensorSum: method = "sum"; break;
                    case NodeType::TensorMean: method = "mean"; break;
                    case NodeType::TensorMax: method = "max"; break;
                    case NodeType::TensorMin: method = "min"; break;
                    case NodeType::TensorProd: method = "prod"; break;
                    case NodeType::TensorVar: method = "var"; break;
                    case NodeType::TensorStd: method = "std"; break;
                    default: break;
                }

                std::string dim = GetParamOrDefault(*node, "dim", "-1");
                std::string keepdim = PythonBoolLiteral(GetParamOrDefault(*node, "keepdim", "false"));
                code += "        " + out + " = " + input_expr(*node, 0) + "." + method + "(";
                if (dim == "-1") {
                    code += "keepdim=" + keepdim;
                } else {
                    code += dim + ", keepdim=" + keepdim;
                }
                code += ")\n";
                record_output(out);
                break;
            }

            case NodeType::TensorBroadcastTo:
            case NodeType::TensorExpand: {
                std::string shape = CsvToPythonListLiteral(GetParamOrDefault(*node, "shape", "-1"), "-1");
                std::string method = node->type == NodeType::TensorBroadcastTo ? "broadcast_to" : "expand";
                code += "        " + out + " = " + input_expr(*node, 0) + "." + method + "(" + shape + ")\n";
                record_output(out);
                break;
            }

            case NodeType::TensorIndexSelect: {
                TensorIndexSelection selection;
                try {
                    selection = ParseTensorIndexSelection(node->parameters);
                } catch (const std::invalid_argument& error) {
                    return BlockedCodegenConfiguration("PyCyxWiz", EffectiveNodeName(*node) + ": " + error.what());
                }
                const auto input = input_expr(*node, 0);
                std::vector<std::string> indices;
                for (int index : selection.indices) indices.push_back(std::to_string(index));
                code += "        " + out + " = " + input + ".index_select(" + sample_axis(input, selection.dim) +
                        ", " + python_list(indices) + ")\n";
                has_index_select = true;
                record_output(out);
                break;
            }

            case NodeType::TensorPow: {
                std::string exponent = GetParamOrDefault(*node, "exponent", "2.0");
                code += "        " + out + " = " + input_expr(*node, 0) + ".pow(" + exponent + ")\n";
                record_output(out);
                break;
            }

            case NodeType::TensorSqrt:
            case NodeType::TensorExp:
            case NodeType::TensorLog:
            case NodeType::TensorAbs:
            case NodeType::TensorSign: {
                std::string method;
                switch (node->type) {
                    case NodeType::TensorSqrt: method = "sqrt"; break;
                    case NodeType::TensorExp: method = "exp"; break;
                    case NodeType::TensorLog: method = "log"; break;
                    case NodeType::TensorAbs: method = "abs"; break;
                    case NodeType::TensorSign: method = "sign"; break;
                    default: break;
                }
                code += "        " + out + " = " + input_expr(*node, 0) + "." + method + "()\n";
                record_output(out);
                break;
            }

            case NodeType::TensorClip: {
                std::string min_value = GetParamOrDefault(*node, "min", "0.0");
                std::string max_value = GetParamOrDefault(*node, "max", "1.0");
                code += "        " + out + " = " + input_expr(*node, 0) + ".clip(" + min_value + ", " + max_value + ")\n";
                record_output(out);
                break;
            }

            case NodeType::TensorDot:
            case NodeType::TensorBatchMatMul: {
                auto inputs = all_input_exprs(*node);
                std::string rhs = inputs.size() > 1 ? inputs[1] : input_expr(*node, 0);
                std::string method = node->type == NodeType::TensorDot ? "dot" : "batch_matmul";
                code += "        " + out + " = " + input_expr(*node, 0) + "." + method + "(" + rhs + ")\n";
                record_output(out);
                break;
            }

            case NodeType::TensorCompare: {
                auto inputs = all_input_exprs(*node);
                std::string rhs = inputs.size() > 1
                    ? inputs[1]
                    : GetParamOrDefault(*node, "scalar", "0.0");
                std::string op = GetParamOrDefault(*node, "op", ">");
                code += "        " + out + " = " + input_expr(*node, 0) + " " + op + " " + rhs + "\n";
                record_output(out);
                break;
            }

            case NodeType::TensorLogicalMask: {
                auto inputs = all_input_exprs(*node);
                std::string op = GetParamOrDefault(*node, "op", "not");
                if ((op == "and" || op == "or") && inputs.size() > 1) {
                    const std::string py_op = op == "and" ? " & " : " | ";
                    code += "        " + out + " = (" + input_expr(*node, 0) + ")" + py_op + "(" + inputs[1] + ")\n";
                } else {
                    code += "        " + out + " = ~" + input_expr(*node, 0) + "\n";
                }
                record_output(out);
                break;
            }

            case NodeType::MultiHeadAttention:
            case NodeType::TransformerEncoder:
            case NodeType::CyxTransformerDecoder:
            case NodeType::TransformerDecoder:
            case NodeType::PositionalEncoding:
            case NodeType::LayerNorm:
            case NodeType::Embedding: {
                code += "        " + out + " = self.layer" +
                        std::to_string(layer_idx++) + ".forward(" +
                        input_expr(*node, 0) + ")\n";
                record_output(out);
                break;
            }

            // cx.LSTM / GRU / RNN return every step [batch, steps, hidden *
            // directions]; the Engine hands the next layer the final step
            // unless the layer returns sequences: one direction's last step,
            // or the forward direction at the last step joined with the
            // reverse direction at the first (PyTorch's h_n join).
            case NodeType::LSTM:
            case NodeType::GRU:
            case NodeType::RNN: {
                code += "        " + out + " = self.layer" + std::to_string(layer_idx++) + ".forward(" +
                        input_expr(*node, 0) + ")\n";
                if (PythonBoolLiteral(GetParamOrDefault(*node, "return_sequences", "false")) != "True") {
                    const std::string steps = out + ".shape()[1]";
                    if (PythonBoolLiteral(GetParamOrDefault(*node, "bidirectional", "false")) == "True") {
                        const std::string hidden = GetParamOrDefault(*node, "hidden_size", "256");
                        code += "        " + out + " = cx.Tensor.cat([" + out + ".slice(2, 0, " + hidden + ").slice(1, " +
                                steps + " - 1, " + steps + ").squeeze(1), " + out + ".slice(2, " + hidden + ", 2 * " +
                                hidden + ").slice(1, 0, 1).squeeze(1)], 1)  # return_sequences=false: forward "
                                "after the last step, reverse after the first\n";
                    } else {
                        code += "        " + out + " = " + out + ".slice(1, " + steps + " - 1, " + steps +
                                ").squeeze(1)  # return_sequences=false: the last time step\n";
                    }
                }
                record_output(out);
                break;
            }

            case NodeType::Output:
            case NodeType::SequenceTagOutput:
                last_expr = input_expr(*node, 0);
                break;

            default:
                break;
        }
    }
    code += "        return " + last_expr + "\n\n";
    if (functional_model) return code;
    if (has_index_select)
        return code + UnexportedLossNote(ExportLosses(), "", /*placeholder=*/false) +
               "# Forward only. Use Studio to train graphs with TensorIndexSelect.\n";
    if (std::any_of(nodes_.begin(), nodes_.end(), [](const MLNode& n) { return IsRecurrentLayer(n.type); })) {
        // The generic layer-by-layer model has no Sequential optimizer state.
        return code + UnexportedLossNote(ExportLosses(), "", /*placeholder=*/false) +
               "# Forward only. Use Studio to train this recurrent graph.\n";
    }

    code += "    def train(self, x_train, y_train, epochs=10, learning_rate=0.001):\n";
    code += "        \"\"\"Training loop using CyxWiz backend\"\"\"\n";
    code += "        optimizer = cx.Adam(learning_rate=learning_rate)\n";
    code += UnexportedLossNote(ExportLosses(), "        ");
    code += "        loss_fn = cx.CrossEntropyLoss()\n\n";
    code += "        for epoch in range(epochs):\n";
    code += "            # Forward pass\n";
    code += "            predictions = self.forward(x_train, training=True)\n";
    const std::string weight = OneLossWeight();
    code += "            loss = " + (weight.empty() ? std::string() : weight + " * ") + "loss_fn(predictions, y_train)\n\n";
    code += "            # Backward pass\n";
    code += "            loss.backward()\n";
    code += "            optimizer.step()\n";
    code += "            optimizer.zero_grad()\n\n";
    code += "            print(f'Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}')\n\n";

    // Training setup
    code += "# Training setup\n";
    code += "if __name__ == '__main__':\n";

    code += "    # Create model\n";
    code += "    model = GeneratedModel()\n";
    code += "    print('Using device', cx.Device.get_current_device().get_info().name)\n\n";

    code += "    # TODO: Load your training data here\n";
    code += NormalizeLine("    # ", "your_data", false);
    code += "    # x_train = cx.Tensor(your_data)\n";
    code += LearnsData() ? "    # y_train = x_train  # the loss compares the model with its own input\n"
                         : "    # y_train = cx.Tensor(your_labels)\n";
    code += "    # model.train(x_train, y_train, epochs=10)\n";

    return code;
}

// What a node reads, from its first input back through the layers that keep
// the sample's layout (activations, normalization, Dropout, Identity, merges)
// to one that sets it: a convolution or pool (a feature map), an Embedding,
// a sequence-returning recurrent layer, attention or a transformer layer (a
// sequence), or a Data Input / Reshape shape (three entries a feature map,
// two a sequence).
GraphCodeExporter::InputLayout GraphCodeExporter::LayoutRead(const MLNode& node) const {
    if (const auto steps = steps_layers_.find(node.id); steps != steps_layers_.end() && steps->second.path.steps)
        return InputLayout::Sequence;
    const MLNode* at = &node;
    for (size_t guard = 0; guard < nodes_.size(); ++guard) {
        if (at->inputs.empty()) return InputLayout::Unknown;
        const NodeLink* feeding = nullptr;
        for (const auto& link : links_)
            if (link.to_node == at->id && link.to_pin == at->inputs.front().id) feeding = &link;
        const MLNode* source = feeding ? FindNodeById(feeding->from_node) : nullptr;
        if (!source) return InputLayout::Unknown;
        // Pictures: a pin of the Data Loader that reads them, or a step on them.
        if (IsPictureStepNode(source->type) ||
            std::any_of(named_inputs_.begin(), named_inputs_.end(), [&](const ExportNamedInput& input) {
                return input.pin_id == feeding->from_pin && input.type == kPictureType;
            }))
            return InputLayout::FeatureMap;
        // A Squeeze-Excitation reads a feature map or a sequence, and keeps it.
        if (spatial::IsSpatialLayer(source->type) && !KeepsLayout(source->type)) return InputLayout::FeatureMap;
        switch (source->type) {
            case NodeType::Embedding:
            case NodeType::MultiHeadAttention:
            case NodeType::TransformerEncoder:
            case NodeType::CyxTransformerDecoder:
            case NodeType::TransformerDecoder:
            case NodeType::PositionalEncoding:
            case NodeType::TimeDistributed:
            case NodeType::LengthRegulator:  // [batch, frames, features]
            case NodeType::DurationAverage:  // [batch, characters, 1]
            case NodeType::ApplyMask:        // [batch, samples, 1]
                return InputLayout::Sequence;
            case NodeType::LSTM:
            case NodeType::GRU:
            case NodeType::RNN:
                return PythonBoolLiteral(GetParamOrDefault(*source, "return_sequences", "false")) == "True"
                           ? InputLayout::Sequence
                           : InputLayout::Unknown;
            case NodeType::Spectrogram:
            case NodeType::MelSpectrogram:
            case NodeType::MFCC:
            case NodeType::KaldiFilterbank:
            case NodeType::Chroma:
                return InputLayout::Sequence;  // [batch, frames, bins]
            case NodeType::Reshape:
            case NodeType::View:
            case NodeType::DataInput: {
                const auto shape = source->parameters.find("shape");
                if (shape == source->parameters.end()) return InputLayout::Unknown;
                const auto commas = std::count(shape->second.begin(), shape->second.end(), ',');
                return commas == 2 ? InputLayout::FeatureMap : commas == 1 ? InputLayout::Sequence : InputLayout::Unknown;
            }
            default:
                break;
        }
        if (!KeepsLayout(source->type)) return InputLayout::Unknown;
        at = source;
    }
    return InputLayout::Unknown;
}

bool GraphCodeExporter::ReadsFeatureMap(const MLNode& node) const {
    return LayoutRead(node) == InputLayout::FeatureMap;
}

std::string GraphCodeExporter::InferredInputWidth(const MLNode& node, size_t input, size_t depth) const {
    if (depth > nodes_.size()) return {};
    if (const auto steps = steps_layers_.find(node.id);
        input == 0 && steps != steps_layers_.end() && !steps->second.width.empty())
        return steps->second.width;
    const MLNode* at = &node;
    for (size_t guard = 0; guard < nodes_.size(); ++guard) {
        const size_t pin = at == &node ? input : 0;
        if (at->inputs.size() <= pin) return {};
        const MLNode* source = nullptr;
        for (const auto& link : links_)
            if (link.to_node == at->id && link.to_pin == at->inputs[pin].id) source = FindNodeById(link.from_node);
        if (!source) return {};
        const auto param = [source](std::initializer_list<const char*> keys) {
            return GetParamOrAliases(*source, keys, "");
        };
        // The writers' own defaults where a setting is empty, so the width
        // matches the layer they write.
        const auto or_default = [](const std::string& value, const char* fallback) {
            return value.empty() ? std::string(fallback) : value;
        };
        switch (source->type) {
            case NodeType::DataInput:
            case NodeType::Reshape:
            case NodeType::View: {
                // Rows [features] or a sequence [steps, features]: the last
                // entry. An image's channels move first in the export: none.
                std::string shape = param({"shape"});
                shape.erase(std::remove_if(shape.begin(), shape.end(),
                                           [](char c) { return c == '[' || c == ']' || c == ' '; }),
                            shape.end());
                if (shape.empty() || std::count(shape.begin(), shape.end(), ',') > 1) return {};
                const std::string last = shape.substr(shape.find_last_of(',') + 1);
                return std::atoi(last.c_str()) > 0 ? last : std::string{};
            }
            case NodeType::Embedding:
                return or_default(param({"embedding_dim"}), "512");
            case NodeType::LSTM:
            case NodeType::GRU:
            case NodeType::RNN: {
                const std::string hidden = or_default(param({"hidden_size"}), "256");
                return PythonBoolLiteral(param({"bidirectional"})) == "True"
                           ? std::to_string(2 * std::atoi(hidden.c_str()))
                           : hidden;
            }
            case NodeType::Conv1D:
                return or_default(param({"filters"}), "32");
            case NodeType::Dense:
                return or_default(param({"units"}), "64");
            case NodeType::TimeDistributed:
                return or_default(param({"units", "out_features"}), "128");
            case NodeType::MultiHeadAttention:
                return param({"embed_dim", "d_model"});
            case NodeType::TransformerEncoder:
            case NodeType::CyxTransformerDecoder:
            case NodeType::TransformerDecoder:
                return param({"d_model", "embed_dim"});
            case NodeType::PositionalEncoding: {
                const std::string width = param({"d_model", "embed_dim"});
                if (!width.empty()) return width;
                break;  // it keeps the width it is given
            }
            case NodeType::LayerNorm: {
                // A set shape's last entry; "AUTO" keeps the width it is given.
                const std::string shape = param({"normalized_shape"});
                if (!shape.empty() && shape != "AUTO") return TrimCopy(shape.substr(shape.find_last_of(',') + 1));
                break;
            }
            case NodeType::Spectrogram:
            case NodeType::MelSpectrogram:
            case NodeType::MFCC:
            case NodeType::KaldiFilterbank:
            case NodeType::Chroma: {
                // [batch, frames, bins]: the width the Engine computes.
                AudioPreprocessingConfig feature;
                if (!ReadAudioFeatureNode(*source, feature).empty()) return {};
                return std::to_string(AudioFeatureBins(feature));
            }
            case NodeType::DurationAverage:
            case NodeType::ApplyMask:
                return "1";  // one value per character; one per sample
            case NodeType::Add: {
                // Inputs of one rank broadcast where one of them is 1, as in
                // PyTorch: a width of 1 (a gate per step) meets the other's.
                const std::string first = InferredInputWidth(*source, 0, depth + 1);
                if (first != "1") return first;
                for (size_t other = 1; other < source->inputs.size(); ++other) {
                    const std::string given = InferredInputWidth(*source, other, depth + 1);
                    if (!given.empty() && given != "1") return given;
                }
                return first;
            }
            case NodeType::BatchNorm:
            case NodeType::DataSplit:
            case NodeType::DataLoader:         // groups examples, preserving feature width
            case NodeType::Normalize:          // scales each value: the width it is given
            case NodeType::AudioAugmentation:  // gain, echo, noise and masks keep the shape
            case NodeType::VoiceActivity:      // shorter recordings, the same values
            case NodeType::EvenLevel:          // louder or softer
            case NodeType::LengthRegulator:    // its Encodings' vectors, repeated
            case NodeType::MaxPool1D:          // fewer steps of the same channels
            case NodeType::AvgPool1D:
            case NodeType::SqueezeExcitation:  // each channel times its gate
                break;
            default:
                if (!spatial::IsShapePreservingLayer(source->type)) return {};
                break;
        }
        at = source;
    }
    return {};
}

std::string GraphCodeExporter::RecurrentInputSize(const MLNode& node) const {
    if (const auto rows = rows_as_steps_.find(node.id); rows != rows_as_steps_.end()) return std::to_string(rows->second);
    const std::string inferred = InferredInputWidth(node);
    if (!inferred.empty()) return inferred;
    const std::string own = GetParamOrDefault(node, "input_size", "");
    return own.empty() || own == "0" ? "512" : own;
}

std::string GraphCodeExporter::NodeTypeToPythonLayer(const MLNode& node) {
    std::string code;

    if (BuildActivationCodegen(
            ActivationCodegenTarget::PyTorch,
            node.type,
            node.parameters).handled) {
        return code;
    }

    switch (node.type) {
        case NodeType::TimeDistributed: {
            // Per-token Dense head; nn.Linear acts on the last axis of [batch, seq, features].
            const std::string units = GetParamOrAliases(node, {"units", "out_features"}, "128");
            if (PythonBoolLiteral(GetParamOrDefault(node, "tie_embedding", "false")) == "True") {
                std::string width = "AUTO";
                for (const auto& other : nodes_) {
                    if (other.type == NodeType::Embedding) {
                        width = GetParamOrDefault(other, "embedding_dim", "512");
                        break;
                    }
                }
                code = "nn.Linear(" + width + ", " + units + ", bias=False)";
            } else {
                code = "nn.LazyLinear(" + units + ")";
            }
            break;
        }

        case NodeType::Dense: {
            std::string units = "64";
            auto it = node.parameters.find("units");
            if (it != node.parameters.end()) {
                units = it->second;
            }
            // The input width is read on the first forward pass (as the
            // TimeDistributed head does); a fixed guess broke every export.
            code = "nn.LazyLinear(out_features=" + units + ")";
            break;
        }

        // The node's own settings; padding as the Engine resolves it ("same"
        // is (k - 1) / 2 a side at any stride, "valid" 0, a number itself).
        case NodeType::Conv2D: {
            const std::string kernel = GetParamOrDefault(node, "kernel_size", "3");
            const std::string padding = GetParamOrDefault(node, "padding", "same");
            const int k = std::atoi(kernel.c_str());
            const std::string pad = padding == "same" ? std::to_string((k - 1) / 2) : padding == "valid" ? "0" : padding;
            code = "nn.LazyConv2d(out_channels=" + GetParamOrDefault(node, "filters", "32") + ", kernel_size=" + kernel +
                   ", stride=" + GetParamOrDefault(node, "stride", "1") + ", padding=" + pad +
                   ", bias=" + PythonBoolLiteral(GetParamOrDefault(node, "use_bias", "true")) + ")";
            break;
        }

        // The Conv1D section's windows, sized as the Engine sizes them
        // (spatial::ResolveGeometry: "same" padding is dilation (k - 1) / 2);
        // the input channels are read on the first forward pass.
        case NodeType::Conv1D:
        case NodeType::MaxPool1D:
        case NodeType::AvgPool1D: {
            spatial::Geometry g;
            try {
                g = spatial::ResolveGeometry(node.type, node.parameters, 0);
            } catch (const std::invalid_argument&) {
                break;  // refused before this, with the reason
            }
            const std::string window = "kernel_size=" + std::to_string(g.kernel) + ", stride=" +
                                       std::to_string(g.stride) + ", padding=" + std::to_string(g.padding);
            if (node.type == NodeType::Conv1D)
                code = "nn.LazyConv1d(out_channels=" + std::to_string(g.channels_out) + ", " + window + ", dilation=" +
                       std::to_string(g.dilation) + ", groups=" + std::to_string(g.groups) +
                       ", bias=" + std::string(g.use_bias ? "True" : "False") + ")";
            else
                code = std::string(node.type == NodeType::MaxPool1D ? "nn.MaxPool1d(" : "nn.AvgPool1d(") + window + ")";
            break;
        }

        // A pool sized as the Engine sizes it (the stride is the window when
        // not set, "same" / "valid" padding resolved); an invalid one is
        // refused before this (FindUnsupportedSequentialLayerError).
        case NodeType::MaxPool2D:
        case NodeType::AvgPool2D: {
            spatial::Geometry g;
            try {
                g = spatial::ResolveGeometry(node.type, node.parameters, 0);
            } catch (const std::invalid_argument&) {
                break;
            }
            code = std::string(node.type == NodeType::MaxPool2D ? "nn.MaxPool2d" : "nn.AvgPool2d") +
                   "(kernel_size=" + std::to_string(g.kernel) + ", stride=" + std::to_string(g.stride) +
                   ", padding=" + std::to_string(g.padding) + ")";
            break;
        }

        case NodeType::AdaptiveAvgPool:
            try {
                code = "nn.AdaptiveAvgPool2d(output_size=" + std::to_string(spatial::AdaptiveOutputSize(node.parameters)) +
                       ")";
            } catch (const std::invalid_argument&) {  // refused before this, with the reason
            }
            break;

        // On a feature map: one value per channel, as [batch, channels] rows
        // (the Engine's GlobalAvgPool2D). On a sequence the forward takes the
        // mean / max over time instead, with no module.
        case NodeType::GlobalAvgPool:
        case NodeType::GlobalMaxPool:
            if (ReadsFeatureMap(node) && !GivesMeanAndStd(node.type, node.parameters))
                code = std::string("nn.Sequential(") +
                       (node.type == NodeType::GlobalAvgPool ? "nn.AdaptiveAvgPool2d(1)" : "nn.AdaptiveMaxPool2d(1)") +
                       ", nn.Flatten())";
            break;

        case NodeType::BatchNorm:
            code = std::string(ReadsFeatureMap(node) ? "nn.LazyBatchNorm2d(eps=" : "nn.LazyBatchNorm1d(eps=") +
                   GetParamOrAliases(node, {"eps", "epsilon"}, "1e-5") +
                   ", momentum=" +
                   GetParamOrDefault(node, "momentum", "0.1") + ")";
            break;

        case NodeType::Dropout: {
            // The generated forward uses functional dropout so training mode
            // and the exact Studio rate remain explicit without consuming a
            // layer index.
            code = "";
            break;
        }

        case NodeType::LayerNorm: {
            // AUTO: the width the graph gives it, else read on the first forward pass.
            std::string shape = GetParamOrDefault(node, "normalized_shape", "AUTO");
            if (shape == "AUTO") shape = InferredInputWidth(node);
            const std::string settings = "eps=" + GetParamOrAliases(node, {"eps", "epsilon"}, "1e-5") +
                                         ", elementwise_affine=" +
                                         PythonBoolLiteral(GetParamOrDefault(node, "elementwise_affine", "true")) + ")";
            code = shape.empty() ? "LazyLayerNorm(" + settings
                                 : "nn.LayerNorm(normalized_shape=" + CsvToPythonListLiteral(shape, shape) + ", " +
                                       settings;
            break;
        }

        case NodeType::Embedding: {
            std::string num_embeddings = "10000";
            std::string embedding_dim = "512";
            auto it = node.parameters.find("num_embeddings");
            if (it != node.parameters.end()) num_embeddings = it->second;
            it = node.parameters.find("embedding_dim");
            if (it != node.parameters.end()) embedding_dim = it->second;
            code = "nn.Embedding(num_embeddings=" + num_embeddings + ", embedding_dim=" + embedding_dim + ")";
            break;
        }

        // ===== Transformer Layers =====
        case NodeType::TransformerEncoder: {
            const std::string d_model = GetParamOrAliases(
                node, {"d_model", "embed_dim"}, "512");
            const std::string nhead = GetParamOrAliases(
                node, {"num_heads", "nhead"}, "8");
            const std::string dim_feedforward = GetParamOrAliases(
                node, {"dim_feedforward", "ff_dim", "d_ff"}, "2048");
            const std::string dropout = GetParamOrAliases(
                node, {"dropout", "dropout_rate"}, "0.1");
            const std::string norm_first = PythonBoolLiteral(
                GetParamOrDefault(node, "norm_first", "false"));
            code = "configure_ffn_dropout(nn.TransformerEncoderLayer(d_model=" + d_model + ", nhead=" + nhead +
                   ", dim_feedforward=" + dim_feedforward + ", dropout=" + dropout +
                   ", batch_first=True, norm_first=" + norm_first + "), " +
                   GetParamOrDefault(node, "ffn_dropout", "0.0") + ")";
            break;
        }

        case NodeType::CyxTransformerDecoder:
        case NodeType::TransformerDecoder: {
            const std::string d_model = GetParamOrAliases(
                node, {"d_model", "embed_dim"}, "512");
            const std::string nhead = GetParamOrAliases(
                node, {"num_heads", "nhead"}, "8");
            const std::string dim_feedforward = GetParamOrAliases(
                node, {"dim_feedforward", "ff_dim", "d_ff"}, "2048");
            const std::string dropout = GetParamOrAliases(
                node, {"dropout", "dropout_rate"}, "0.1");
            const std::string norm_first = PythonBoolLiteral(
                GetParamOrDefault(node, "norm_first", "false"));
            const std::string norm_type = GetParamOrDefault(node, "norm_type", "layer_norm");
            const std::string norm_eps = GetParamOrDefault(node, "norm_eps", "0.00001");
            const std::string ffn_type = GetParamOrDefault(node, "ffn_type", "mlp");
            const std::string ffn_activation = GetParamOrDefault(node, "ffn_activation", "relu");
            const std::string ffn_bias = PythonBoolLiteral(GetParamOrDefault(node, "ffn_bias", "true"));
            const std::string position_encoding = GetParamOrDefault(node, "position_encoding", "external");
            const std::string rope_base = GetParamOrDefault(node, "rope_base", "10000");
            const std::string attention_bias = PythonBoolLiteral(GetParamOrDefault(node, "attention_bias", "true"));
            const std::string qk_norm = PythonBoolLiteral(GetParamOrDefault(node, "qk_norm", "false"));
            const std::string rope_fraction = GetParamOrDefault(node, "rope_fraction", "1.0");
            const std::string block_layout = GetParamOrDefault(node, "block_layout", "sequential");
            const std::string sandwich_norm = PythonBoolLiteral(GetParamOrDefault(node, "sandwich_norm", "false"));
            const std::string residual_init_scale = GetParamOrDefault(node, "residual_init_scale", "1.0");
            const std::string attn_logit_softcap = GetParamOrDefault(node, "attn_logit_softcap", "0");
            const std::string sliding_window = GetParamOrDefault(node, "sliding_window", "0");
            const std::string num_kv_heads = GetParamOrDefault(node, "num_kv_heads", "0");
            const auto is_one = [](const std::string& v) { return std::strtod(v.c_str(), nullptr) == 1.0; };
            const auto is_zero = [](const std::string& v) { return std::strtod(v.c_str(), nullptr) == 0.0; };
            const bool classic = norm_type == "layer_norm" && ffn_type == "mlp" &&
                                 ffn_activation == "relu" && ffn_bias == "True" &&
                                 position_encoding == "external" &&
                                 attention_bias == "True" && qk_norm == "False" &&
                                 is_one(rope_fraction) && block_layout == "sequential" &&
                                 sandwich_norm == "False" && is_one(residual_init_scale) &&
                                 is_zero(attn_logit_softcap) && is_zero(sliding_window) && is_zero(num_kv_heads) &&
                                 (norm_eps == "0.00001" || norm_eps == "1e-5" || norm_eps == "1e-05");
            if (classic) {
                code = "CausalTransformerDecoderBlock(d_model=" + d_model + ", nhead=" + nhead +
                       ", dim_feedforward=" + dim_feedforward + ", dropout=" + dropout +
                       ", norm_first=" + norm_first + ", ffn_dropout=" +
                       GetParamOrDefault(node, "ffn_dropout", "0.0") + ")";
            } else {
                code = "ConfigurableCausalDecoderBlock(d_model=" + d_model + ", nhead=" + nhead +
                       ", dim_feedforward=" + dim_feedforward + ", dropout=" + dropout +
                       ", norm_first=" + norm_first + ", ffn_dropout=" +
                       GetParamOrDefault(node, "ffn_dropout", "0.0") + ", norm_type='" + norm_type +
                       "', norm_eps=" + norm_eps + ", ffn_type='" + ffn_type + "', ffn_activation='" +
                       ffn_activation + "', ffn_bias=" + ffn_bias + ", position_encoding='" +
                       position_encoding + "', rope_base=" + rope_base + ", attention_bias=" +
                       attention_bias + ", qk_norm=" + qk_norm + ", rope_fraction=" + rope_fraction +
                       ", block_layout='" + block_layout + "', sandwich_norm=" + sandwich_norm +
                       ", residual_init_scale=" + residual_init_scale + ", attn_logit_softcap=" +
                       attn_logit_softcap + ", sliding_window=" + sliding_window +
                       ", num_kv_heads=" + num_kv_heads + ")";
            }
            if (node.type == NodeType::CyxTransformerDecoder) {
                const std::string repeat = GetParamOrDefault(node, "repeat", "1");
                if (std::strtol(repeat.c_str(), nullptr, 10) > 1) {
                    code = "RepeatedDecoderBlock(" + code + ", repeat=" + repeat + ", step_signal='" +
                           GetParamOrDefault(node, "step_signal", "none") + "', d_model=" + d_model + ")";
                }
            }
            break;
        }

        case NodeType::PositionalEncoding: {
            const std::string d_model = GetParamOrAliases(
                node, {"d_model", "embed_dim"}, "512");
            const std::string max_len = GetParamOrAliases(
                node, {"max_sequence_length", "max_len", "max_length", "max_seq_len"}, "5000");
            code = GetParamOrDefault(node, "encoding_type", "sinusoidal") == "learned"
                ? "LearnedPositionalEncoding(d_model=" + d_model + ", max_len=" + max_len + ")"
                : "PositionalEncoding(d_model=" + d_model + ", max_len=" + max_len + ")";
            break;
        }

        // ===== RNN Layers =====
        case NodeType::LSTM:
        case NodeType::GRU:
            code = std::string(node.type == NodeType::LSTM ? "nn.LSTM" : "nn.GRU") +
                   "(input_size=" + RecurrentInputSize(node) +
                   ", hidden_size=" + GetParamOrDefault(node, "hidden_size", "256") +
                   ", num_layers=" + GetParamOrDefault(node, "num_layers", "1") +
                   ", batch_first=True, bidirectional=" +
                   PythonBoolLiteral(GetParamOrDefault(node, "bidirectional", "false")) +
                   ", dropout=" + GetParamOrDefault(node, "dropout", "0.0") + ")";
            break;

        case NodeType::RNN:
            code = "nn.RNN(input_size=" + RecurrentInputSize(node) +
                   ", hidden_size=" + GetParamOrDefault(node, "hidden_size", "256") +
                   ", num_layers=" + GetParamOrDefault(node, "num_layers", "1") +
                   ", nonlinearity='" + RecurrentNonlinearity(node) + "', batch_first=True, bidirectional=" +
                   PythonBoolLiteral(GetParamOrDefault(node, "bidirectional", "false")) +
                   ", dropout=" + GetParamOrDefault(node, "dropout", "0.0") + ")";
            break;

        case NodeType::PReLU: {
            const auto prelu = cyxwiz::ReadPReLUConfiguration(node.parameters);
            code = "nn.PReLU(num_parameters=" + std::to_string(prelu.slopes) +
                   ", init=" + gui::ActivationCodegenFloat(prelu.initial) + ")";
            break;
        }

        // The helper modules written before the model (TOFIX251 251.16 /
        // 251.16a / 251.20b); the forward gives them their inputs and lengths.
        case NodeType::LengthRegulator:
            code = "LengthRegulator(predicted_form='" + GetParamOrDefault(node, "predicted_form", "log1p") +
                   "', duration_scale=" + GetParamOrDefault(node, "duration_scale", "1.0") + ")";
            break;
        case NodeType::MonotonicAlignment:
            code = "MonotonicAlignment()";
            break;
        case NodeType::DurationAverage:
            code = "DurationAverage()";
            break;
        case NodeType::ApplyMask: {
            // Its frames are the Spectrogram's its mask was made from.
            const MLNode* feature = MaskFeatureNodeOf(node, nodes_, links_);
            AudioPreprocessingConfig read;
            if (feature) ReadAudioFeatureNode(*feature, read);
            ApplyMaskSettings settings;
            ReadApplyMask(node.parameters, settings);
            const auto& frames = read.spec;
            code = "ApplyMask(n_fft=" + std::to_string(frames.n_fft) + ", win_length=" + std::to_string(frames.WinLength()) +
                   ", hop_length=" + std::to_string(frames.HopLength()) + ", window='" +
                   kAudioWindowWords[static_cast<size_t>(frames.window)] + "', center=" + (frames.center ? "True" : "False") +
                   ", pad_mode='" + kAudioPadWords[static_cast<size_t>(frames.pad_mode)] + "', complex_mask=" +
                   (settings.kind == ApplyMaskModule::MaskKind::Complex ? "True" : "False") + ")";
            break;
        }

        // The classes above (TOFIX251 251.21e); FindLayerSettingError has read
        // their settings.
        case NodeType::AttentivePool: {
            const AttentivePoolSettings settings = ResolveAttentivePool(node.parameters);
            code = "AttentivePool(attention_size=" + std::to_string(settings.attention_size) +
                   ", context=" + (settings.context ? "True" : "False") + ")";
            break;
        }
        case NodeType::CosineDense: {
            const CosineDenseSettings settings = ResolveCosineDense(node.parameters);
            const auto counted = counted_classes_.find(node.id);
            code = "CosineDense(classes=" +
                   (settings.counted ? std::to_string(counted == counted_classes_.end() ? 0 : counted->second)
                                     : std::to_string(settings.classes)) +
                   ", scale=" + PyNumber(settings.scale) + ")" + (settings.counted ? "  # one for each Train class" : "");
            break;
        }
        case NodeType::PairedEmbeddings: {
            PairedEmbeddingsSettings settings;
            ReadPairedEmbeddings(node.parameters, settings);
            code = "PairedEmbeddings(start_scale=" + PyNumber(settings.start_scale) +
                   (settings.form == MatchingPairsForm::Sigmoid ? ", start_bias=" + PyNumber(settings.start_bias)
                                                                : std::string()) +
                   ")";
            break;
        }
        case NodeType::SqueezeExcitation: {
            const spatial::SqueezeExcitationSettings settings = spatial::ResolveSqueezeExcitation(1, node.parameters);
            code = "SqueezeExcitation(" +
                   (settings.exact_width ? "squeeze=" + std::to_string(settings.squeeze)
                                         : "reduction=" + std::to_string(settings.reduction)) +
                   ", activation='" + settings.inner_activation + "', gate='" + settings.gate +
                   "', bias=" + (settings.use_bias ? "True" : "False") + ")";
            break;
        }

        default:
            // Activation functions and others don't need layers in __init__
            code = "";
            break;
    }

    return code;
}

std::string GraphCodeExporter::NodeTypeToTensorFlowLayer(const MLNode& node, int /*layer_idx*/) {
    std::string code;

    if (BuildActivationCodegen(
            ActivationCodegenTarget::TensorFlow,
            node.type,
            node.parameters).handled) {
        return code;
    }

    switch (node.type) {
        case NodeType::Dense: {
            std::string units = "64";
            auto it = node.parameters.find("units");
            if (it != node.parameters.end()) {
                units = it->second;
            }
            code = "layers.Dense(" + units + ")";
            break;
        }

        case NodeType::Conv2D:
            code = "layers.Conv2D(32, kernel_size=3)";
            break;

        case NodeType::MaxPool2D:
            code = "layers.MaxPool2D(pool_size=2)";
            break;

        case NodeType::BatchNorm:
            code = "layers.BatchNormalization(epsilon=" +
                   GetParamOrAliases(node, {"eps", "epsilon"}, "1e-5") +
                   ", momentum=(1.0 - " +
                   GetParamOrDefault(node, "momentum", "0.1") + "))";
            break;

        case NodeType::Dropout:
            // Reuse the layer and its RNG state across calls, including traced training.
            code = "layers.Dropout(" + GetParamOrDefault(node, "rate", "0.5") + ")";
            break;

        case NodeType::MultiHeadAttention: {
            const std::string embed_dim = GetParamOrAliases(
                node, {"embed_dim", "d_model"}, "512");
            const std::string num_heads = GetParamOrAliases(
                node, {"num_heads", "heads"}, "8");
            const std::string dropout = GetParamOrAliases(
                node, {"dropout", "dropout_rate"}, "0.0");
            const std::string use_bias = PythonBoolLiteral(
                GetParamOrDefault(node, "use_bias", "true"));
            code = "layers.MultiHeadAttention(key_dim=" + embed_dim + "//" + num_heads +
                   ", num_heads=" + num_heads + ", dropout=" + dropout +
                   ", use_bias=" + use_bias + ")";
            break;
        }

        case NodeType::LayerNorm: {
            code = "layers.LayerNormalization(epsilon=" +
                   GetParamOrAliases(node, {"eps", "epsilon"}, "1e-5") +
                   ", center=" + PythonBoolLiteral(GetParamOrDefault(
                       node, "elementwise_affine", "true")) +
                   ", scale=" + PythonBoolLiteral(GetParamOrDefault(
                       node, "elementwise_affine", "true")) + ")";
            break;
        }

        case NodeType::Embedding: {
            std::string num_embeddings = "10000";
            std::string embedding_dim = "512";
            auto it = node.parameters.find("num_embeddings");
            if (it != node.parameters.end()) num_embeddings = it->second;
            it = node.parameters.find("embedding_dim");
            if (it != node.parameters.end()) embedding_dim = it->second;
            code = "layers.Embedding(input_dim=" + num_embeddings + ", output_dim=" + embedding_dim + ")";
            break;
        }

        case NodeType::PReLU: {
            // One shared slope shares the alpha over every non-batch axis.
            const auto prelu = cyxwiz::ReadPReLUConfiguration(node.parameters);
            const std::string init = gui::ActivationCodegenFloat(prelu.initial);
            code = prelu.slopes == 1
                ? "layers.PReLU(alpha_initializer=tf.keras.initializers.Constant(" + init + "), shared_axes=[1])"
                : "layers.PReLU(alpha_initializer=tf.keras.initializers.Constant(" + init + "))";
            break;
        }

        default:
            // Activation functions and others don't need layers in __init__
            code = "";
            break;
    }

    return code;
}

std::string GraphCodeExporter::NodeTypeToKerasLayer(const MLNode& node) {
    std::string code;

    const auto activation = BuildActivationCodegen(
        ActivationCodegenTarget::Keras,
        node.type,
        node.parameters);
    if (activation.handled) {
        return activation.expression;
    }

    switch (node.type) {
        case NodeType::Dense: {
            std::string units = "64";
            auto it = node.parameters.find("units");
            if (it != node.parameters.end()) {
                units = it->second;
            }
            code = "layers.Dense(" + units + ")";
            break;
        }

        case NodeType::Conv2D:
            code = "layers.Conv2D(32, kernel_size=3)";
            break;

        case NodeType::MaxPool2D:
            code = "layers.MaxPool2D(pool_size=2)";
            break;

        case NodeType::Flatten:
            code = "layers.Flatten()";
            break;

        case NodeType::Dropout:
            code = "layers.Dropout(" +
                   GetParamOrDefault(node, "rate", "0.5") + ")";
            break;

        case NodeType::BatchNorm:
            code = "layers.BatchNormalization(epsilon=" +
                   GetParamOrAliases(node, {"eps", "epsilon"}, "1e-5") +
                   ", momentum=(1.0 - " +
                   GetParamOrDefault(node, "momentum", "0.1") + "))";
            break;

        case NodeType::MultiHeadAttention: {
            const std::string embed_dim = GetParamOrAliases(
                node, {"embed_dim", "d_model"}, "512");
            const std::string num_heads = GetParamOrAliases(
                node, {"num_heads", "heads"}, "8");
            const std::string dropout = GetParamOrAliases(
                node, {"dropout", "dropout_rate"}, "0.0");
            const std::string use_bias = PythonBoolLiteral(
                GetParamOrDefault(node, "use_bias", "true"));
            code = "layers.MultiHeadAttention(key_dim=" + embed_dim + "//" + num_heads +
                   ", num_heads=" + num_heads + ", dropout=" + dropout +
                   ", use_bias=" + use_bias + ")";
            break;
        }

        case NodeType::LayerNorm: {
            const std::string affine = PythonBoolLiteral(
                GetParamOrDefault(node, "elementwise_affine", "true"));
            code = "layers.LayerNormalization(epsilon=" +
                   GetParamOrAliases(node, {"eps", "epsilon"}, "1e-5") +
                   ", center=" + affine + ", scale=" + affine + ")";
            break;
        }

        case NodeType::Embedding: {
            std::string num_embeddings = "10000";
            std::string embedding_dim = "512";
            auto it = node.parameters.find("num_embeddings");
            if (it != node.parameters.end()) num_embeddings = it->second;
            it = node.parameters.find("embedding_dim");
            if (it != node.parameters.end()) embedding_dim = it->second;
            code = "layers.Embedding(input_dim=" + num_embeddings + ", output_dim=" + embedding_dim + ")";
            break;
        }

        case NodeType::PReLU: {
            // One shared slope shares the alpha over every non-batch axis.
            const auto prelu = cyxwiz::ReadPReLUConfiguration(node.parameters);
            const std::string init = gui::ActivationCodegenFloat(prelu.initial);
            code = prelu.slopes == 1
                ? "layers.PReLU(alpha_initializer=keras.initializers.Constant(" + init + "), shared_axes=[1])"
                : "layers.PReLU(alpha_initializer=keras.initializers.Constant(" + init + "))";
            break;
        }

        default:
            code = "";
            break;
    }

    return code;
}

std::string GraphCodeExporter::NodeTypeToPyCyxWizLayer(const MLNode& node) {
    std::string code;

    if (BuildActivationCodegen(
            ActivationCodegenTarget::PyCyxWiz,
            node.type,
            node.parameters).handled) {
        return code;
    }

    switch (node.type) {
        case NodeType::Dense: {
            const std::string width = InferredInputWidth(node);
            code = width.empty() ? "None" : "cx.Dense(in_features=" + width +
                   ", out_features=" + GetParamOrDefault(node, "units", "64") + ")";
            break;
        }

        case NodeType::Conv2D:
            code = "cx.Conv2D(in_channels=1, out_channels=32, kernel_size=3)";
            break;

        case NodeType::MaxPool2D:
            code = "cx.MaxPool2D(kernel_size=2)";
            break;

        case NodeType::BatchNorm:
            code = "cx.BatchNorm()";
            break;

        case NodeType::Dropout:
            // Generated forward uses cx.dropout with the exact Studio rate.
            code = "";
            break;

        // ===== Attention & Transformer Layers =====
        case NodeType::MultiHeadAttention: {
            const std::string embed_dim = GetParamOrAliases(
                node, {"embed_dim", "d_model"}, "512");
            const std::string num_heads = GetParamOrAliases(
                node, {"num_heads", "heads"}, "8");
            const std::string dropout = GetParamOrAliases(
                node, {"dropout", "dropout_rate"}, "0.0");
            const std::string use_bias = PythonBoolLiteral(
                GetParamOrDefault(node, "use_bias", "true"));
            code = "cx.AttentionModule(embed_dim=" + embed_dim +
                   ", num_heads=" + num_heads + ", dropout=" + dropout +
                   ", use_bias=" + use_bias +
                   ", causal=" + PythonBoolLiteral(GetParamOrDefault(node, "causal", "false")) +
                   ", qk_norm=" + PythonBoolLiteral(GetParamOrDefault(node, "qk_norm", "false")) +
                   ", position_encoding='" + GetParamOrDefault(node, "position_encoding", "none") +
                   "', rope_base=" + GetParamOrDefault(node, "rope_base", "10000") +
                   ", rope_fraction=" + GetParamOrDefault(node, "rope_fraction", "1.0") +
                   ", num_kv_heads=" + GetParamOrDefault(node, "num_kv_heads", "0") +
                   ", sliding_window=" + GetParamOrDefault(node, "sliding_window", "0") +
                   ", logit_softcap=" + GetParamOrDefault(node, "attn_logit_softcap", "0") + ")";
            break;
        }

        case NodeType::TransformerEncoder: {
            const std::string d_model = GetParamOrAliases(
                node, {"d_model", "embed_dim"}, "512");
            const std::string num_heads = GetParamOrAliases(
                node, {"num_heads", "nhead"}, "8");
            const std::string ff_dim = GetParamOrAliases(
                node, {"dim_feedforward", "ff_dim", "d_ff"}, "2048");
            const std::string dropout = GetParamOrAliases(
                node, {"dropout", "dropout_rate"}, "0.1");
            const std::string norm_first = PythonBoolLiteral(
                GetParamOrDefault(node, "norm_first", "false"));
            code = "cx.TransformerEncoderLayer(d_model=" + d_model +
                   ", nhead=" + num_heads + ", dim_feedforward=" + ff_dim +
                   ", dropout=" + dropout + ", norm_first=" + norm_first + ", ffn_dropout=" +
                   GetParamOrDefault(node, "ffn_dropout", "0.0") + ")";
            break;
        }

        case NodeType::CyxTransformerDecoder:
        case NodeType::TransformerDecoder: {
            const std::string d_model = GetParamOrAliases(
                node, {"d_model", "embed_dim"}, "512");
            const std::string num_heads = GetParamOrAliases(
                node, {"num_heads", "nhead"}, "8");
            const std::string ff_dim = GetParamOrAliases(
                node, {"dim_feedforward", "ff_dim", "d_ff"}, "2048");
            const std::string dropout = GetParamOrAliases(
                node, {"dropout", "dropout_rate"}, "0.1");
            const std::string norm_first = PythonBoolLiteral(
                GetParamOrDefault(node, "norm_first", "false"));
            code = "cx.TransformerDecoderLayer(d_model=" + d_model +
                   ", nhead=" + num_heads + ", dim_feedforward=" + ff_dim +
                   ", dropout=" + dropout + ", norm_first=" + norm_first + ", ffn_dropout=" +
                   GetParamOrDefault(node, "ffn_dropout", "0.0") +
                   ", norm_type='" + GetParamOrDefault(node, "norm_type", "layer_norm") +
                   "', norm_eps=" + GetParamOrDefault(node, "norm_eps", "0.00001") +
                   ", ffn_type='" + GetParamOrDefault(node, "ffn_type", "mlp") +
                   "', ffn_activation='" + GetParamOrDefault(node, "ffn_activation", "relu") +
                   "', ffn_bias=" + PythonBoolLiteral(GetParamOrDefault(node, "ffn_bias", "true")) +
                   ", position_encoding='" + GetParamOrDefault(node, "position_encoding", "external") +
                   "', rope_base=" + GetParamOrDefault(node, "rope_base", "10000") +
                   ", attention_bias=" + PythonBoolLiteral(GetParamOrDefault(node, "attention_bias", "true")) +
                   ", qk_norm=" + PythonBoolLiteral(GetParamOrDefault(node, "qk_norm", "false")) +
                   ", rope_fraction=" + GetParamOrDefault(node, "rope_fraction", "1.0") +
                   ", block_layout='" + GetParamOrDefault(node, "block_layout", "sequential") +
                   "', sandwich_norm=" + PythonBoolLiteral(GetParamOrDefault(node, "sandwich_norm", "false")) +
                   ", residual_init_scale=" + GetParamOrDefault(node, "residual_init_scale", "1.0") +
                   ", attn_logit_softcap=" + GetParamOrDefault(node, "attn_logit_softcap", "0") +
                   ", sliding_window=" + GetParamOrDefault(node, "sliding_window", "0") +
                   ", num_kv_heads=" + GetParamOrDefault(node, "num_kv_heads", "0");
            // Cyx Transformer Decoder (TOFIX124): only when not default, so
            // other exports keep their text.
            if (node.type == NodeType::CyxTransformerDecoder &&
                std::strtol(GetParamOrDefault(node, "repeat", "1").c_str(), nullptr, 10) > 1) {
                code += ", repeat=" + GetParamOrDefault(node, "repeat", "1") + ", step_signal='" +
                        GetParamOrDefault(node, "step_signal", "none") + "'";
            }
            code += ")";
            break;
        }

        // ===== Normalization Layers =====
        case NodeType::LayerNorm: {
            // AUTO: the width the graph gives it (the export refuses before
            // reaching here when the data gives it).
            std::string normalized_shape = GetParamOrDefault(node, "normalized_shape", "AUTO");
            if (normalized_shape == "AUTO") normalized_shape = InferredInputWidth(node);
            code = "cx.LayerNorm(normalized_shape=" + CsvToPythonListLiteral(normalized_shape, normalized_shape) +
                   ", eps=" +
                   GetParamOrAliases(node, {"eps", "epsilon"}, "1e-5") +
                   ", elementwise_affine=" + PythonBoolLiteral(
                       GetParamOrDefault(node, "elementwise_affine", "true")) +
                   ")";
            break;
        }

        case NodeType::GroupNorm: {
            std::string num_groups = "32";
            std::string num_channels = "256";
            std::string eps = "1e-5";
            std::string affine = "true";
            auto it = node.parameters.find("num_groups");
            if (it != node.parameters.end()) num_groups = it->second;
            it = node.parameters.find("num_channels");
            if (it != node.parameters.end()) num_channels = it->second;
            it = node.parameters.find("eps");
            if (it != node.parameters.end()) eps = it->second;
            it = node.parameters.find("affine");
            if (it != node.parameters.end()) affine = it->second;
            code = "cx.GroupNorm(num_groups=" + num_groups +
                   ", num_channels=" + num_channels +
                   ", eps=" + eps + ", affine=" +
                   (affine == "true" ? "True" : "False") + ")";
            break;
        }

        case NodeType::InstanceNorm: {
            std::string num_features = "64";
            std::string eps = "1e-5";
            std::string affine = "false";
            auto it = node.parameters.find("num_features");
            if (it != node.parameters.end()) num_features = it->second;
            it = node.parameters.find("eps");
            if (it != node.parameters.end()) eps = it->second;
            it = node.parameters.find("affine");
            if (it != node.parameters.end()) affine = it->second;
            code = "cx.InstanceNorm2D(num_features=" + num_features +
                   ", eps=" + eps + ", affine=" +
                   (affine == "true" ? "True" : "False") + ")";
            break;
        }

        // ===== Embedding Layer =====
        case NodeType::Embedding: {
            std::string num_embeddings = "10000";
            std::string embedding_dim = "512";
            auto it = node.parameters.find("num_embeddings");
            if (it != node.parameters.end()) num_embeddings = it->second;
            it = node.parameters.find("embedding_dim");
            if (it != node.parameters.end()) embedding_dim = it->second;
            code = "cx.Embedding(num_embeddings=" + num_embeddings + ", embedding_dim=" + embedding_dim + ")";
            break;
        }

        case NodeType::PositionalEncoding: {
            const std::string d_model = GetParamOrAliases(
                node, {"d_model", "embed_dim"}, "512");
            const std::string max_len = GetParamOrAliases(
                node, {"max_sequence_length", "max_len", "max_length", "max_seq_len"}, "5000");
            code = std::string(GetParamOrDefault(node, "encoding_type", "sinusoidal") == "learned"
                                   ? "cx.LearnedPositionalEmbedding(d_model="
                                   : "cx.PositionalEncoding(d_model=") + d_model +
                   ", max_sequence_length=" + max_len + ")";
            break;
        }

        // ===== Recurrent Layers =====
        case NodeType::LSTM:
            code = "cx.LSTM(input_size=" + RecurrentInputSize(node) +
                   ", hidden_size=" + GetParamOrDefault(node, "hidden_size", "256") +
                   ", num_layers=" + GetParamOrDefault(node, "num_layers", "1") +
                   ", bidirectional=" + PythonBoolLiteral(GetParamOrDefault(node, "bidirectional", "false")) +
                   ", dropout=" + GetParamOrDefault(node, "dropout", "0.0") + ")";
            break;

        case NodeType::GRU:
            code = "cx.GRU(input_size=" + RecurrentInputSize(node) +
                   ", hidden_size=" + GetParamOrDefault(node, "hidden_size", "256") +
                   ", num_layers=" + GetParamOrDefault(node, "num_layers", "1") +
                   ", batch_first=True, bidirectional=" +
                   PythonBoolLiteral(GetParamOrDefault(node, "bidirectional", "false")) +
                   ", dropout=" + GetParamOrDefault(node, "dropout", "0.0") + ")";
            break;

        case NodeType::RNN:
            code = "cx.RNN(input_size=" + RecurrentInputSize(node) +
                   ", hidden_size=" + GetParamOrDefault(node, "hidden_size", "256") +
                   ", num_layers=" + GetParamOrDefault(node, "num_layers", "1") +
                   ", batch_first=True, bidirectional=" +
                   PythonBoolLiteral(GetParamOrDefault(node, "bidirectional", "false")) + ", nonlinearity='" +
                   RecurrentNonlinearity(node) + "', dropout=" + GetParamOrDefault(node, "dropout", "0.0") + ")";
            break;

        // Tensor shape/merge ops are emitted directly in forward(). They
        // are tensor methods/operators, not layer objects.
        case NodeType::Flatten:
        case NodeType::Reshape:
        case NodeType::View:
        case NodeType::Permute:
        case NodeType::Squeeze:
        case NodeType::Unsqueeze:
        case NodeType::Split:
        case NodeType::Concatenate:
        case NodeType::Add:
        case NodeType::Multiply:
        case NodeType::Average:
        case NodeType::TensorSum:
        case NodeType::TensorMean:
        case NodeType::TensorMax:
        case NodeType::TensorMin:
        case NodeType::TensorProd:
        case NodeType::TensorVar:
        case NodeType::TensorStd:
        case NodeType::TensorBroadcastTo:
        case NodeType::TensorExpand:
        case NodeType::TensorPow:
        case NodeType::TensorSqrt:
        case NodeType::TensorExp:
        case NodeType::TensorLog:
        case NodeType::TensorAbs:
        case NodeType::TensorSign:
        case NodeType::TensorClip:
        case NodeType::TensorDot:
        case NodeType::TensorBatchMatMul:
        case NodeType::TensorCompare:
        case NodeType::TensorLogicalMask:
        case NodeType::TensorIndexSelect:
            code = "";
            break;

        case NodeType::PReLU: {
            const auto prelu = cyxwiz::ReadPReLUConfiguration(node.parameters);
            code = "cx.PReLU(num_parameters=" + std::to_string(prelu.slopes) +
                   ", init=" + gui::ActivationCodegenFloat(prelu.initial) + ")";
            break;
        }

        default:
            // Other node types handled in forward pass or not yet implemented
            code = "";
            break;
    }

    return code;
}

std::vector<int> GraphCodeExporter::TopologicalSort() {
    std::vector<int> result;
    std::map<int, int> in_degree;
    std::map<int, std::vector<int>> adj_list;

    // Initialize in-degree for all nodes
    for (const auto& node : nodes_) {
        in_degree[node.id] = 0;
        adj_list[node.id] = {};
    }

    // Build adjacency list and calculate in-degrees
    for (const auto& link : links_) {
        adj_list[link.from_node].push_back(link.to_node);
        in_degree[link.to_node]++;
    }

    // Find all nodes with in-degree 0 (starting nodes)
    result.reserve(nodes_.size());
    for (const auto& [node_id, degree] : in_degree) {
        if (degree == 0) {
            result.push_back(node_id);
        }
    }

    // The result doubles as a FIFO without repeatedly shifting its remaining IDs.
    for (size_t next = 0; next < result.size(); ++next) {
        const int current = result[next];

        // Reduce in-degree for neighbors
        for (int neighbor : adj_list[current]) {
            in_degree[neighbor]--;
            if (in_degree[neighbor] == 0) {
                result.push_back(neighbor);
            }
        }
    }

    // Check if all nodes were processed (no cycles)
    if (result.size() != nodes_.size()) {
        spdlog::error("Graph has cycles - cannot generate code");
        return {};
    }

    return result;
}

static GraphCodeExport ExportImpl(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                  CodeFramework framework, const CodeExportOptions& options, std::string& error) {
    // A Mel to Audio node only runs in Speak, and an Audio Augmentation's
    // recordings are no input of the model: the code is that of the graph
    // without them, and says so.
    const std::unordered_set<int> recordings = RecordingsInputIds(nodes, links);
    std::string left_out;
    for (const auto& node : nodes) {
        if (node.type == NodeType::MelToAudio)
            left_out += "# Mel to Audio '" + OnOneLine(node.name) + "' is left out: it turns the Mel into sound in Speak "
                        "only and takes no part in training.\n";
    }
    const auto audio_note = AudioStepsNote(nodes, links);
    if (left_out.empty() && audio_note.empty()) return GraphCodeExporter(nodes, links, options, error).Export(framework);

    // Validate the recording pins against the original graph. The linear
    // model below sees just the row links, so it cannot infer these roles.
    sequence_export::AudioSources sources;
    if (framework == CodeFramework::PyCyxWiz) {
        const auto refuse = [&](const std::string& why) {
            error = "PyCyxWiz: Audio Augmentation: " + why;
            GraphCodeExport blocked;
            blocked.code = BlockedCodegenScript("PyCyxWiz", error);
            return blocked;
        };
        for (const auto& input : RecordingsLinks(nodes, links)) {
            if (!recordings.count(input.from->id) || input.from->outputs.empty() ||
                GetParamOrDefault(*input.from, "file_category", "") != "audio")
                return refuse("Wire a separate audio Data Input directly to " + input.pin->name);
            if (sources.augmentation >= 0 && sources.augmentation != input.to->id)
                return refuse("Use a single Audio Augmentation node");
            sources.augmentation = input.to->id;
            bool& wired = input.pin->name == kRoomsPin ? sources.rooms : sources.noise;
            if (wired) return refuse("Connect just one Data Input to " + input.pin->name);
            wired = true;
            const auto edge = std::find_if(links.begin(), links.end(), [&](const auto& link) {
                return link.to_node == input.to->id && link.to_pin == input.pin->id;
            });
            if (edge == links.end() || edge->from_pin != input.from->outputs.front().id)
                return refuse("Connect the audio dataset output to " + input.pin->name);
            const auto name = DatasetNameFromNode(*input.from);
            if (!name.empty() && std::any_of(nodes.begin(), nodes.end(), [&](const auto& n) {
                    return n.type == NodeType::DataInput && !recordings.count(n.id) && DatasetNameFromNode(n) == name;
                })) return refuse("Keep the main dataset separate from " + input.pin->name);
        }
    }

    // Only an export that omits audio steps needs a filtered copy.
    std::vector<MLNode> written;
    std::unordered_set<int> kept;
    written.reserve(nodes.size());
    for (const auto& node : nodes) {
        if (node.type == NodeType::MelToAudio || recordings.count(node.id)) continue;
        written.push_back(node);
        kept.insert(node.id);
    }
    std::vector<NodeLink> written_links;
    for (const auto& link : LinksOfRows(nodes, links))
        if (kept.count(link.to_node)) written_links.push_back(link);
    GraphCodeExporter exporter(written, written_links, options, error);
    exporter.SetAudioSources(sources);
    GraphCodeExport out = exporter.Export(framework);
    if (!exporter.ExportsAudioBatch()) left_out += audio_note;
    if (!out.code.empty()) out.code = left_out + out.code;
    return out;
}

GraphCodeExport ExportGraphCode(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                CodeFramework framework, const CodeExportOptions& options) {
    std::string error;
    return ExportImpl(nodes, links, framework, options, error);
}

std::string ExportGraphCodeChecked(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                   CodeFramework framework, std::string& error, const CodeExportOptions& options) {
    error.clear();
    try {
        auto result = ExportImpl(nodes, links, framework, options, error);
        if (!error.empty()) return {};
        if (result.code.empty()) error = "No code generated for the selected framework.";
        return std::move(result.code);
    } catch (const std::exception& e) {
        error = e.what();
        return {};
    }
}

}  // namespace cyxwiz
