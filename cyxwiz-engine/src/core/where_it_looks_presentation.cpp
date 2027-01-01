#include "where_it_looks_presentation.h"
#include "studio_recording.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace cyxwiz::where_it_looks {

namespace {

constexpr const char* kTimes = " \xC3\x97 ";  // " × "

std::string Fixed(double value, int digits) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.*f", digits, value);
    return buffer;
}

}  // namespace

void Calculation::Start(const std::string& key) {
    cancel.store(false);
    computing = true;
    stopped = false;
    selection = key;
    result_key.clear();
    error.clear();
}

bool Calculation::Finish(bool cancelled, const std::string& failure) {
    computing = false;
    stopped = cancelled || cancel.load();
    if (!stopped) error = failure;
    if (stopped || !error.empty()) return false;
    result_key = selection;
    return true;
}

InputRoute ResolveInput(const std::vector<size_t>& shape, const RecordedNode* first,
                        const TrainingConfiguration& config) {
    if (!first || first->id < 0 || first->type < 0)
        return {{}, {}, "Input identity unavailable. Open the graph that created this recording."};
    const bool tokens = first->type == static_cast<int>(gui::NodeType::Embedding);
    const auto layer = std::find_if(config.layers.begin(), config.layers.end(),
        [&](const auto& l) { return l.node_id == first->id; });
    if (layer != config.layers.end() && (layer->type == gui::NodeType::Embedding) != tokens)
        return {{}, {}, "The compiled input differs from the recorded layer. Reopen the matching graph."};
    auto kind = occlusion::KindOf(shape, tokens);
    if (!kind || (tokens && *kind != occlusion::InputKind::Tokens))
        return {{}, {}, "This input shape is not supported. Select an image, a vector or token IDs."};
    if (!tokens) return {kind, {}, {}};
    if (!config.token_padding || config.token_padding->pad_id < 0 || config.token_padding->pad_id > 16777216)
        return {{}, {}, "Padding rule unavailable. Reopen the matching graph with its tokenizer and pad ID."};
    return {kind, static_cast<float>(config.token_padding->pad_id), {}};
}

std::string ScoreText(double value, layer_view::OutputRule rule, bool change) {
    if (!std::isfinite(value)) return "Unavailable";
    const bool percent = rule != layer_view::OutputRule::Value && rule != layer_view::OutputRule::Unknown;
    // Near a saturated probability, two decimals can make the largest
    // measured change look like negative zero. Preserve small differences.
    const double shown = value == 0.0 ? 0.0 : value * (percent ? 100.0 : 1.0);
    const int digits = percent ? 2 : 4;
    const bool tiny = shown != 0.0 && std::abs(shown) < (percent ? 0.005 : 0.00005);
    const bool saturated = percent && !change && shown > 99.995 && shown < 100.0;
    std::string number;
    if (tiny) {
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "%.3g", shown);
        number = buffer;
    } else {
        number = Fixed(shown, saturated ? 6 : digits);
    }
    return std::string(change && value > 0 ? "+" : "") + number +
           (percent ? (change ? " pp" : "%") : "");
}

std::vector<float> PositionScale(const std::vector<double>& values, const std::vector<float>& inputs,
                                 std::optional<float> pad, bool magnitude) {
    if (values.size() != inputs.size()) return {};
    if (!pad) return magnitude ? ScaledSize(values) : Scaled(values);
    auto visible = values;
    for (size_t i = 0; i < inputs.size(); ++i)
        if (inputs[i] == *pad) visible[i] = 0;
    return magnitude ? ScaledSize(visible) : Scaled(visible);
}

std::vector<std::string> OutputNames(layer_view::OutputRule rule, size_t outputs,
                                     const std::vector<std::string>& class_names) {
    using layer_view::OutputRule;
    const bool one_logit = outputs == 1 && (rule == OutputRule::Sigmoid || rule == OutputRule::Probability);
    const size_t count = one_logit ? 2 : outputs;
    std::vector<std::string> names;
    for (size_t i = 0; i < count; ++i) {
        if (rule == OutputRule::Value || rule == OutputRule::Unknown)
            names.push_back("output " + std::to_string(i));
        else
            names.push_back(layer_view::ClassName(static_cast<int>(i), class_names));
    }
    return names;
}

std::vector<Target> Targets(const std::vector<std::string>& names, int predicted, int truth) {
    std::vector<Target> targets;
    const auto valid = [&](int i) { return i >= 0 && static_cast<size_t>(i) < names.size(); };
    if (valid(predicted))
        targets.push_back({predicted, "Predicted: " + names[predicted], "The class the model picked for this sample"});
    if (valid(truth) && truth != predicted)
        targets.push_back({truth, "True: " + names[truth], "The sample's label"});
    for (size_t i = 0; i < names.size(); ++i) {
        const int index = static_cast<int>(i);
        if ((valid(predicted) && index == predicted) || (valid(truth) && index == truth)) continue;
        targets.push_back({index, names[i], "Another output of the model"});
    }
    return targets;
}

std::string CoverText(const occlusion::Plan& plan, const std::string& fill_source) {
    switch (plan.kind) {
        case occlusion::InputKind::Image:
            return "Patch " + std::to_string(plan.patch) + kTimes + std::to_string(plan.patch) + " px, every " +
                   std::to_string(plan.step) + " px, filled with " + fill_source;
        case occlusion::InputKind::Tokens:
            return "Each token in turn, replaced by " + fill_source + "; padding is left out";
        case occlusion::InputKind::Features:
            return "Each feature in turn, replaced by " + fill_source;
    }
    return {};
}

std::string PassesText(const occlusion::Plan& plan, size_t pieces, size_t chunk) {
    std::string text = std::to_string(pieces) + " replacement" + (pieces == 1 ? "" : "s");
    if (plan.kind == occlusion::InputKind::Image) {
        const auto [rows, columns] = occlusion::PatchGrid(plan);
        text += " (" + std::to_string(rows) + kTimes + std::to_string(columns) + " patch positions)";
    } else {
        text += plan.kind == occlusion::InputKind::Tokens ? ", one per token" : ", one per feature";
    }
    return text + ", " + std::to_string(std::min(pieces, chunk)) + " at a time on the device, and one on the "
                  "unchanged input.";
}

std::vector<float> Scaled(const std::vector<double>& change) {
    double top = 0.0;
    for (double v : change)
        if (std::isfinite(v)) top = std::max(top, std::fabs(v));
    std::vector<float> scaled;
    scaled.reserve(change.size());
    for (double v : change) scaled.push_back(top > 0.0 && std::isfinite(v) ? static_cast<float>(v / top) : 0.0f);
    return scaled;
}

std::string PieceText(const occlusion::Plan& plan, const occlusion::Piece& piece,
                      const std::vector<std::string>& piece_names) {
    if (plan.kind == occlusion::InputKind::Image) {
        return "rows " + std::to_string(piece.row) + "-" + std::to_string(piece.row + piece.rows - 1) + ", columns " +
               std::to_string(piece.column) + "-" + std::to_string(piece.column + piece.columns - 1);
    }
    if (piece.position < piece_names.size() && !piece_names[piece.position].empty())
        return plan.kind == occlusion::InputKind::Tokens ? "\"" + piece_names[piece.position] + "\""
                                                         : piece_names[piece.position];
    return (plan.kind == occlusion::InputKind::Tokens ? "the token at " : "feature ") + std::to_string(piece.position);
}

std::string Headline(const occlusion::Plan& plan, const std::vector<occlusion::Piece>& pieces,
                     const occlusion::Result& result, const std::string& target_name,
                     const std::vector<std::string>& piece_names, layer_view::OutputRule rule) {
    if (result.change.empty() || pieces.size() != result.change.size()) return "No complete result.";
    const auto lowest = std::min_element(result.change.begin(), result.change.end());
    if (*lowest >= 0.0) return "No single replacement lowered the chosen score.";
    const auto& piece = pieces[lowest - result.change.begin()];
    const std::string verb = plan.kind == occlusion::InputKind::Image ? "Covering " : "Replacing ";
    return verb + PieceText(plan, piece, piece_names) + " lowers the " + target_name + " score most. " +
           ScoreText(result.baseline, rule, false) + " to " + ScoreText(result.baseline + *lowest, rule, false) +
           " (" + ScoreText(*lowest, rule, true) + ").";
}

const std::string& InspectorHint() {
    static const std::string hint =
        "Occlusion covers one piece of the input at a time and runs the model again: where covering a piece lowers "
        "the picked class's score most, the model relies on that piece. Hover the map for each piece's change. A "
        "Local Debug run's model has its starting weights; capture a training run to see where a trained model "
        "looks.";
    return hint;
}

std::string SaliencyOfText(layer_view::OutputRule rule, size_t outputs, int target, const std::string& target_name) {
    using layer_view::OutputRule;
    if (outputs == 1 && rule == OutputRule::Sigmoid)
        return target == 0 ? "minus the logit: " + target_name + " rises as the logit falls"
                           : "the logit (the output before the sigmoid)";
    if (outputs == 1 && rule == OutputRule::Probability)
        return target == 0 ? "minus the output: " + target_name + " rises as it falls" : "the output probability";
    switch (rule) {
        case OutputRule::Softmax:
            return "the " + target_name + " logit (the score before the softmax, which does not saturate)";
        case OutputRule::Sigmoid:
            return "the " + target_name + " logit (the output before its sigmoid)";
        case OutputRule::Probability:
        case OutputRule::Probabilities:
            return "the " + target_name + " probability";
        default:
            return target_name;
    }
}

const std::string& SaliencyPassesText() {
    static const std::string text = "One forward and one backward pass on the device.";
    return text;
}

std::vector<float> ScaledSize(const std::vector<double>& size) {
    double top = 0.0;
    for (double v : size)
        if (std::isfinite(v)) top = std::max(top, std::fabs(v));
    std::vector<float> scaled;
    scaled.reserve(size.size());
    for (double v : size) scaled.push_back(top > 0.0 && std::isfinite(v) ? static_cast<float>(std::fabs(v) / top) : 0.0f);
    return scaled;
}

std::string SaliencyValueText(double value, bool times_input) {
    if (!times_input) return Fixed(value, 3);
    if (std::fabs(value) < 0.0005) return "0.000";
    return (value > 0 ? "+" : "") + Fixed(value, 3);
}

std::string SaliencyHeadline(occlusion::InputKind kind, const saliency::Result& result, bool times_input,
                             const std::vector<size_t>& considered, const std::string& target_name,
                             const std::vector<std::string>& piece_names) {
    const auto& values = times_input ? result.times_input : result.size;
    std::vector<size_t> order;
    if (considered.empty()) {
        for (size_t i = 0; i < values.size(); ++i) order.push_back(i);
    } else {
        for (size_t i : considered)
            if (i < values.size()) order.push_back(i);
    }
    const auto strength = [&](size_t i) { return std::isfinite(values[i]) ? std::fabs(values[i]) : 0.0; };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return strength(a) > strength(b); });
    if (order.empty() || strength(order[0]) == 0.0) return "No element moves the " + target_name + " score.";
    const auto name = [&](size_t i) {
        if (kind == occlusion::InputKind::Image && result.columns > 0)
            return "the pixel at row " + std::to_string(i / result.columns) + ", column " +
                   std::to_string(i % result.columns);
        occlusion::Plan plan;
        plan.kind = kind;
        occlusion::Piece piece;
        piece.position = i;
        return PieceText(plan, piece, piece_names);
    };
    if (times_input) {
        const double v = values[order[0]];
        const std::string what = name(order[0]);
        return (kind == occlusion::InputKind::Image ? "T" + what.substr(1) : what) +
               (v > 0 ? " pushes the " + target_name + " score up most (" : " pulls the " + target_name +
                                                                              " score down most (") +
               SaliencyValueText(v, true) + ").";
    }
    if (kind == occlusion::InputKind::Image) return "Most sensitive: " + name(order[0]) + ".";
    std::string text = "Most sensitive: " + name(order[0]);
    if (order.size() > 1 && strength(order[1]) > 0.0) text += ", then " + name(order[1]);
    return text + ".";
}

const std::string& SaliencyInspectorHint() {
    static const std::string hint =
        "Saliency is the gradient of the picked score with respect to the input: how much the score moves for a "
        "tiny change of each pixel, token or feature, from one forward and one backward pass. Occlusion answers a "
        "different question (what happens when a whole piece is removed); the two often agree but need not. A "
        "Local Debug run's model has its starting weights; capture a training run to see a trained model.";
    return hint;
}

}  // namespace cyxwiz::where_it_looks
