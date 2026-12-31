// The layers and the loss of a speaker model: AttentivePoolModule,
// CosineDenseModule, SequenceSqueezeExcitationModule (cyxwiz/sequential.h) and
// AngularMarginLoss (cyxwiz/losses/classification.h), against PyTorch:
// fixtures/speaker_layers_pytorch.json from
// computation_truth/reference/generate_speaker_layer_fixtures.py, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND selects.
//
// The reference is each formula in torch, on each row alone, in float64, with
// autograd's gradients. The Engine gets the rows as one padded batch with NaN
// behind each row's steps, batch first and time first; every row's output, the
// gradient of the input (0 behind a row's steps) and of every weight must be the
// reference's. The pool with and without its context, a row of one step and of
// none, one channel, one step, scores in the hundreds; a zero vector and one
// under the length floor in the cosine layer; the margin's straight line and
// cosines of 1 and -1; the three together in a model.
//
// Then what must hold whatever the oracle: lengths that are all T change
// nothing, lengths serve one forward, the sequence's squeeze-excitation without
// lengths is the image's, a margin of 0 is CrossEntropyLoss, a frozen layer
// gives no gradients; and slopes measured by moving the input and the weights,
// on batches larger than the fixture's. Then every refusal.
//
// Tolerances: ten times torch's own float32 rounding on the case (the fixture's
// noise), and at least 1e-5.

#include "sound_tensors.h"

#include <cyxwiz/losses/classification.h>
#include <cyxwiz/model_cost.h>
#include <cyxwiz/sequential.h>

#include <limits>
#include <map>

using namespace cyxwiz::test::audio_oracle;
using cyxwiz::ActivationType;
using cyxwiz::AngularMarginLoss;
using cyxwiz::AttentivePoolModule;
using cyxwiz::CosineDenseLayer;
using cyxwiz::CosineDenseModule;
using cyxwiz::CrossEntropyLoss;
using cyxwiz::DataType;
using cyxwiz::Reduction;
using cyxwiz::SequenceLengthReader;
using cyxwiz::SequenceSqueezeExcitationModule;
using cyxwiz::SequenceTimeAxis;
using cyxwiz::SqueezeExcitationModule;
using cyxwiz::SqueezeExcitationOptions;
using cyxwiz::Tensor;

namespace {

using Parameters = std::map<std::string, Tensor>;
using Shapes = std::map<std::string, Shape>;

double Tolerance(const json& r) {
    double noise = 0.0;
    for (const auto& [what, value] : r.at("noise").items()) noise = std::max(noise, value.get<double>());
    return std::max(1e-5, 10.0 * noise);
}

size_t Count(const Shape& shape) {
    size_t count = 1;
    for (const size_t d : shape) count *= d;
    return count;
}

// A batch's rows: their lengths, and the values each row's steps hold.
struct Batch {
    size_t rows = 0, steps = 0, channels = 0;
    std::vector<int> lengths;  // empty: every step is real
    SequenceTimeAxis axis = SequenceTimeAxis::BatchFirst;

    bool TimeFirst() const { return axis == SequenceTimeAxis::TimeFirst; }
    Shape InputShape() const { return TimeFirst() ? Shape{steps, channels, rows} : Shape{rows, steps, channels}; }
    size_t Own(size_t row) const { return lengths.empty() ? steps : static_cast<size_t>(lengths[row]); }

    // [rows, steps, channels] cut into each row's own steps.
    std::vector<std::vector<float>> Rows(const std::vector<float>& all) const {
        std::vector<std::vector<float>> out;
        for (size_t row = 0; row < rows; ++row) {
            const auto first = all.begin() + static_cast<std::ptrdiff_t>(row * steps * channels);
            out.emplace_back(first, first + static_cast<std::ptrdiff_t>(Own(row) * channels));
        }
        return out;
    }
    // [rows, steps, channels] as the module takes it, NaN behind each row's steps.
    Tensor Input(const std::vector<float>& all) const {
        return FloatTensor(InputShape(), Turned(Padded(Rows(all), steps * channels), true));
    }
    // What the module gave for its input, as [rows, steps, channels].
    std::vector<float> BatchFirst(const Tensor& t) const { return Turned(HostOf(t), false); }

private:
    std::vector<float> Turned(const std::vector<float>& from, bool to_time_first) const {
        if (!TimeFirst()) return from;
        std::vector<float> out(from.size());
        for (size_t n = 0; n < rows; ++n)
            for (size_t t = 0; t < steps; ++t)
                for (size_t c = 0; c < channels; ++c) {
                    const size_t batch_first = (n * steps + t) * channels + c, time_first = (t * channels + c) * rows + n;
                    out[to_time_first ? time_first : batch_first] = from[to_time_first ? batch_first : time_first];
                }
        return out;
    }
};

Batch BatchOf(const json& c, SequenceTimeAxis axis) {
    Batch b{c.at("batch"), c.at("steps"), c.at("channels"), {}, axis};
    if (!c.at("lengths").is_null()) b.lengths = c.at("lengths").get<std::vector<int>>();
    return b;
}

void GiveLengths(SequenceLengthReader& module, const Batch& b) {
    module.SetSequenceLengths(b.lengths.empty() ? nullptr : LengthsOf(b.lengths, b.steps));
}

const char* Named(SequenceTimeAxis axis) { return axis == SequenceTimeAxis::TimeFirst ? ", time first" : ""; }

Parameters FromFixture(const json& leaves, const Shapes& shapes) {
    Parameters out;
    for (const auto& [name, shape] : shapes) out.emplace(name, FloatTensor(shape, Floats(leaves.at(name))));
    return out;
}

Shapes PoolShapes(size_t channels, size_t attention, bool context) {
    return {{"attention_weight", {attention, context ? 3 * channels : channels}},
            {"attention_bias", {attention}},
            {"score_weight", {channels, attention}},
            {"score_bias", {channels}}};
}

// Every weight's gradient; score_bias has none to learn from and gets exactly 0.
void CompareGradients(const std::string& name, const Parameters& actual, const json& expected, const Shapes& shapes,
                      double tolerance) {
    Expect(actual.size() == shapes.size(), name + ": a gradient for every weight");
    for (const auto& [weight, shape] : shapes) {
        const auto found = actual.find(weight);
        if (found == actual.end() || found->second.Shape() != shape) {
            Expect(false, name + ": no gradient of the weight's shape for " + weight);
        } else if (weight == "score_bias") {
            Expect(HostOf(found->second) == std::vector<float>(Count(shape), 0.0f), name + ": d score_bias is 0");
        } else {
            Within(name + ": d " + weight, Worst(HostOf(found->second), Floats(expected.at(weight))), tolerance);
        }
    }
}

void CheckPool(const json& c, SequenceTimeAxis axis) {
    const std::string name = c.at("name").get<std::string>() + Named(axis);
    const Batch b = BatchOf(c, axis);
    const size_t attention = c.at("attention"), width = 2 * b.channels;
    const bool context = c.at("context");
    const Shapes shapes = PoolShapes(b.channels, attention, context);
    const double tolerance = Tolerance(c);
    AttentivePoolModule module(b.channels, attention, context, axis);
    module.SetParameters(FromFixture(c.at("leaves"), shapes));
    GiveLengths(module, b);
    const Tensor out = module.Forward(b.Input(Floats(c.at("leaves").at("x"))));
    Expect(out.Shape() == Shape{b.rows, width}, name + ": the means and the stds of each row");
    const std::vector<float> values = HostOf(out);
    CompareClips(name, values, Cut(Floats(c.at("output")), std::vector<size_t>(b.rows, width)), tolerance);
    for (size_t row = 0; row < b.rows; ++row) {
        if (b.Own(row) > 0) continue;
        const auto first = values.begin() + static_cast<std::ptrdiff_t>(row * width);
        Expect(std::all_of(first, first + static_cast<std::ptrdiff_t>(width), [](float v) { return v == 0.0f; }),
               name + ": a row with no step gives 0");
    }
    const Tensor back = module.Backward(FloatTensor({b.rows, width}, Floats(c.at("upstream"))));
    Expect(back.Shape() == b.InputShape(), name + ": the gradient has the input's shape");
    CompareClips(name + ": d x", b.BatchFirst(back), b.Rows(Floats(c.at("gradient").at("x"))), tolerance);
    CompareGradients(name, module.GetGradients(), c.at("gradient"), shapes, tolerance);
}

void CheckCosine(const json& c) {
    const std::string name = "cosine dense, " + c.at("name").get<std::string>();
    const Shape shape = c.at("shape").get<Shape>();
    const size_t features = shape.back(), classes = c.at("classes"), rows = Count(shape) / features;
    const double tolerance = Tolerance(c);
    Shape out_shape = shape;
    out_shape.back() = classes;
    CosineDenseModule module(features, classes, c.at("scale"));
    module.SetParameters(FromFixture(c.at("leaves"), {{"weight", {classes, features}}}));
    const Tensor out = module.Forward(FloatTensor(shape, Floats(c.at("leaves").at("x"))));
    Expect(out.Shape() == out_shape, name + ": the input's shape with the classes last");
    CompareClips(name, HostOf(out), Cut(Floats(c.at("output")), std::vector<size_t>(rows, classes)), tolerance);
    const Tensor back = module.Backward(FloatTensor(out_shape, Floats(c.at("upstream"))));
    Expect(back.Shape() == shape, name + ": the gradient has the input's shape");
    // Row by row and class by class: a vector under the floor has a gradient a
    // million times the others'.
    CompareClips(name + ": d x", HostOf(back), Cut(Floats(c.at("gradient").at("x")), std::vector<size_t>(rows, features)),
                 tolerance);
    CompareClips(name + ": d weight", HostOf(module.GetGradients().at("weight")),
                 Cut(Floats(c.at("gradient").at("weight")), std::vector<size_t>(classes, features)), tolerance);
}

// One feature: a cosine is 1 or -1, and nothing moves it.
void CheckOneFeature() {
    CosineDenseModule module(1, 2, 30.0f);
    module.SetParameters({{"weight", FloatTensor({2, 1}, {0.7f, -0.002f})}});
    const Tensor out = module.Forward(FloatTensor({3, 1}, {5.0f, -0.1f, 0.0f}));
    Within("one feature: the scale with a sign, 0 for a zero row",
           Worst(HostOf(out), {30.0f, -30.0f, -30.0f, 30.0f, 0.0f, 0.0f}), 1e-6);
    const std::vector<float> back = HostOf(module.Backward(FloatTensor({3, 2}, {1.0f, 0.5f, -1.0f, 2.0f, 0.0f, 0.0f})));
    Expect(std::all_of(back.begin(), back.end(), [](float v) { return std::fabs(v) < 1e-3f; }),
           "one feature: no gradient along the row");
}

void CheckSqueeze(const json& c, SequenceTimeAxis axis) {
    const std::string name = "squeeze-excitation, " + c.at("name").get<std::string>() + Named(axis);
    const Batch b = BatchOf(c, axis);
    const size_t squeeze = c.at("squeeze");
    const bool hard = c.at("hard");
    const double tolerance = Tolerance(c);
    Shapes shapes = {{"reduce_weight", {squeeze, b.channels}}, {"expand_weight", {b.channels, squeeze}}};
    if (!hard) {
        shapes.emplace("reduce_bias", Shape{squeeze});
        shapes.emplace("expand_bias", Shape{b.channels});
    }
    const SqueezeExcitationOptions options =
        hard ? SqueezeExcitationOptions{ActivationType::Hardswish, ActivationType::Hardsigmoid, false}
             : SqueezeExcitationOptions{};
    SequenceSqueezeExcitationModule module(b.channels, squeeze, options, axis);
    module.SetParameters(FromFixture(c.at("leaves"), shapes));
    GiveLengths(module, b);
    const Tensor out = module.Forward(b.Input(Floats(c.at("leaves").at("x"))));
    Expect(out.Shape() == b.InputShape(), name + ": the output has the input's shape");
    CompareClips(name, b.BatchFirst(out), b.Rows(Floats(c.at("output"))), tolerance);
    // The gradient the next layer sends for the padded steps is not read.
    const Tensor back = module.Backward(b.Input(Floats(c.at("upstream"))));
    CompareClips(name + ": d x", b.BatchFirst(back), b.Rows(Floats(c.at("gradient").at("x"))), tolerance);
    CompareGradients(name, module.GetGradients(), c.at("gradient"), shapes, tolerance);
}

Tensor Ids(const Shape& shape, const std::vector<int64_t>& ids) { return Tensor(shape, ids.data(), DataType::Int64); }

void CheckMargin(const json& c) {
    const std::string name = "margin, " + c.at("name").get<std::string>();
    const Shape shape = c.at("shape").get<Shape>();
    const Shape positions(shape.begin(), shape.end() - 1);
    const std::vector<int64_t> targets = c.at("targets").get<std::vector<int64_t>>();
    std::vector<int32_t> narrow;
    for (const int64_t t : targets) narrow.push_back(static_cast<int32_t>(t));
    const Tensor scores = FloatTensor(shape, Floats(c.at("scores")));
    for (const auto& [key, reduction] : std::map<std::string, Reduction>{
             {"none", Reduction::None}, {"mean", Reduction::Mean}, {"sum", Reduction::Sum}}) {
        const json& r = c.at(key);
        AngularMarginLoss loss(c.at("scale"), c.at("margin"), reduction);
        const Tensor ids = Ids(positions, targets);
        const Tensor value = loss.Forward(scores, ids);
        Expect(value.Shape() == (reduction == Reduction::None ? positions : Shape{1}), name + ", " + key + ": shape");
        Within(name + ", " + key, Worst(HostOf(value), Floats(r.at("output"))), Tolerance(r));
        const Tensor back = loss.Backward(scores, ids);
        Expect(back.Shape() == shape, name + ", " + key + ": the gradient has the scores' shape");
        Within(name + ", " + key + ": d scores", Worst(HostOf(back), Floats(r.at("gradient").at("x"))), Tolerance(r));
        const Tensor other_type(positions, narrow.data(), DataType::Int32);
        Expect(HostOf(loss.Forward(scores, other_type)) == HostOf(value), name + ", " + key + ": Int32 ids");
        Expect(HostOf(loss.Backward(scores, other_type)) == HostOf(back), name + ", " + key + ": Int32 gradients");
        const float counted = static_cast<float>(std::count_if(targets.begin(), targets.end(), [](int64_t t) { return t >= 0; }));
        const Tensor* denominator = loss.GetLastMeanReductionDenominator();
        Expect(reduction == Reduction::Mean ? denominator && HostOf(*denominator) == std::vector<float>{counted}
                                            : denominator == nullptr,
               name + ", " + key + ": the rows the mean is over");
    }
}

std::vector<float> Scaled(std::vector<float> values, float by) {
    for (float& v : values) v *= by;
    return values;
}

// Adding a common offset to logits must leave both the loss and its
// derivative unchanged. At 1e8, a Float32 cannot represent 1e8 + log(2).
void CheckCrossEntropyState() {
    const auto logits = FloatTensor({1, 2}, {0.f, 0.f});
    const auto other = FloatTensor({1, 2}, {2.f, 0.f});
    const auto target = FloatTensor({1, 2}, {1.f, 0.f});
    CrossEntropyLoss dense(Reduction::Mean);
    (void)dense.Forward(logits, target);
    const float p = 1.f / (1.f + std::exp(2.f));
    const auto changed = HostOf(dense.Backward(other, target));
    Expect(std::abs(changed[0] + p) < 1e-6f && std::abs(changed[1] - p) < 1e-6f,
           "a matching shape cannot reuse another batch's probabilities");

    const auto labels = Ids({1}, {1});
    const float cells[] = {0.f, 2.f, 0.f, 0.f};
    const af::array rows(2, 2, cells);
    const auto first = Tensor::FromSemanticArray(rows.row(0), {1, 2});
    const auto second = Tensor::FromSemanticArray(rows.row(1), {1, 2});
    (void)dense.Forward(first, labels);
    const auto from_view = HostOf(dense.Backward(second, labels));
    Expect(std::abs(from_view[0] - (1.f - p)) < 1e-6f && std::abs(from_view[1] + 1.f - p) < 1e-6f,
           "two slices of the same allocation have different logit caches");

    CrossEntropyLoss weighted(Reduction::Mean, -100, {1.f, 2.f});
    (void)weighted.Forward(logits, labels);
    bool refused = false;
    try {
        (void)weighted.Backward(logits, Ids({1}, {(int64_t{1} << 32) + 1}));
    } catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("4294967297") != std::string::npos;
    }
    Expect(refused, "weighted backward validates the actual Int64 labels before narrowing");

    const auto extremes = FloatTensor({1, 2}, {3.e38f, -3.e38f});
    const auto best = Ids({1}, {0});
    Expect(HostOf(weighted.Forward(extremes, best)).at(0) == 0.f,
           "an unweighted term with log probability minus infinity contributes zero");

    CrossEntropyLoss narrower(Reduction::Mean, -100, {}, 0.2f);
    const auto last_class = Ids({1}, {3});
    (void)narrower.Forward(FloatTensor({1, 4}, {0.f, 0.f, 0.f, 0.f}), last_class);
    refused = false;
    try {
        (void)narrower.Backward(logits, last_class);
    } catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("target class 3") != std::string::npos;
    }
    Expect(refused, "a smaller head revalidates the same target buffer");

    const auto padded = FloatTensor({2, 2}, {0.f, 0.f, std::numeric_limits<float>::quiet_NaN(), 0.f});
    const auto ids = Ids({2}, {1, 0});
    for (bool general : {false, true}) {
        CrossEntropyLoss masked(Reduction::Mean, 0, {}, general ? 0.2f : 0.f);
        const auto value = HostOf(masked.Forward(padded, ids));
        const auto gradient = HostOf(masked.Backward(padded, ids));
        Expect(std::abs(value[0] - std::log(2.f)) < 1e-6f, "an ignored row contributes zero loss");
        Expect(gradient[2] == 0.f && gradient[3] == 0.f, "an ignored row contributes zero gradient");
    }

    CrossEntropyLoss smoothed(Reduction::Mean, -100, {}, 0.1f);
    const auto scores = FloatTensor({2, 1024}, std::vector<float>(2048, 0.f));
    const auto indices = Ids({2}, {1023, -100});
    Expect(std::abs(HostOf(smoothed.Forward(scores, indices))[0] - std::log(1024.f)) < 2e-5f,
           "smoothed wide classification loss");
    const auto dx = HostOf(smoothed.Backward(scores, indices));
    Expect(std::abs(dx[1023] + 0.9f * (1.f - 1.f / 1024.f)) < 1e-5f && dx.back() == 0.f,
           "wide one-hot targets preserve the class and ignore positions");
}

void CheckCrossEntropyOffsets() {
    const auto ids = Ids({3}, {0, -100, 1});
    for (float offset : {1e8f, -1e8f}) {
        const auto logits = FloatTensor({3, 2}, std::vector<float>(6, offset));
        for (const Reduction reduction : {Reduction::Mean, Reduction::Sum}) {
            CrossEntropyLoss loss(reduction);
            const float count = reduction == Reduction::Mean ? 1.0f : 2.0f;
            const float value = HostOf(loss.Forward(logits, ids)).at(0);
            Expect(std::abs(value - count * std::log(2.0f)) < 1e-5f, "cross entropy retains the log denominator");
            const auto gradient = HostOf(loss.Backward(logits, ids));
            const auto expected = Scaled({-0.25f, 0.25f, 0, 0, 0.25f, -0.25f}, count);
            Expect(gradient.size() == expected.size(), "class-index gradient shape");
            for (size_t i = 0; i < expected.size(); ++i)
                Expect(std::abs(gradient[i] - expected[i]) < 1e-6f, "shifted class-index gradient or ignore mask");
        }
    }
    CrossEntropyLoss loss(Reduction::Mean);
    const auto logits = FloatTensor({1, 2}, {1.f, 2.f});
    const auto invalid = Ids({1}, {16777217});
    for (bool backward : {false, true}) {
        bool exact = false;
        try {
            if (backward) loss.Backward(logits, invalid);
            else loss.Forward(logits, invalid);
        } catch (const std::exception& error) {
            exact = std::string(error.what()).find("16777217") != std::string::npos;
        }
        Expect(exact, "a bad class index keeps its integer precision even without a preceding forward");
    }
}

// What holds between the margin loss and cross entropy, and at the ends of the cosine.
void CheckMarginRules() {
    std::cout << "Margin 0, a growing margin, and the ends of the cosine\n";
    const size_t rows = 40, classes = 17;
    const Tensor scores = FloatTensor({rows, classes}, Scaled(Drawn(rows * classes, 11), 30.0f));
    std::vector<int64_t> targets(rows);
    for (size_t i = 0; i < rows; ++i) targets[i] = i % 9 == 4 ? -100 : static_cast<int64_t>((i * 7) % classes);
    const Tensor ids = Ids({rows}, targets);
    for (const Reduction reduction : {Reduction::Mean, Reduction::Sum}) {
        const std::string name = reduction == Reduction::Mean ? "margin 0, mean" : "margin 0, sum";
        AngularMarginLoss loss(30.0f, 0.0f, reduction);
        CrossEntropyLoss plain(reduction);
        Expect(HostOf(loss.Forward(scores, ids)) == HostOf(plain.Forward(scores, ids)), name + " is cross entropy, bit for bit");
        Expect(HostOf(loss.Backward(scores, ids)) == HostOf(plain.Backward(scores, ids)),
               name + ": the gradient is cross entropy's, bit for bit");
    }
    AngularMarginLoss grown(30.0f, 0.0f), made(30.0f, 0.3f);
    const float before = HostOf(grown.Forward(scores, ids)).at(0);
    grown.SetMargin(0.3f);
    Expect(HostOf(grown.Forward(scores, ids)) == HostOf(made.Forward(scores, ids)) &&
               HostOf(grown.Backward(scores, ids)) == HostOf(made.Backward(scores, ids)),
           "a margin set later is a margin given at the start");
    Expect(HostOf(grown.Forward(scores, ids)).at(0) > before, "a margin makes the loss larger");

    // At, and by rounding just past, the ends: nothing infinite.
    const float past = std::nextafter(30.0f, 31.0f), before_end = std::nextafter(30.0f, 29.0f);
    const Tensor ends = FloatTensor({6, 2}, {30.0f, 1.0f, past, 1.0f, before_end, 1.0f, -30.0f, 1.0f, -past, 1.0f, -before_end, 1.0f});
    AngularMarginLoss each(30.0f, 0.5f, Reduction::None);
    const Tensor first = Ids({6}, std::vector<int64_t>(6, 0));
    std::vector<float> all = HostOf(each.Forward(ends, first));
    const std::vector<float> slopes = HostOf(each.Backward(ends, first));
    all.insert(all.end(), slopes.begin(), slopes.end());
    Expect(std::all_of(all.begin(), all.end(), [](float v) { return std::isfinite(v); }),
           "a cosine of 1 or -1 has a finite loss and gradient");
}

void CheckWideMargin(size_t steps, size_t classes) {
    constexpr float margin = 0.3f;
    std::vector<int64_t> labels(2 * steps);
    for (size_t i = 0; i < labels.size(); ++i) labels[i] = static_cast<int64_t>((i * 821) % classes);
    labels[1] = static_cast<int64_t>(classes - 1);
    labels[2] = -100;
    const double valid = static_cast<double>(labels.size() - 1);
    std::vector<float> input(labels.size() * classes, 0.f);
    for (size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] >= 0) input[i * classes + labels[i]] = 5.f;
    }
    const Tensor scores = FloatTensor({2, steps, classes}, input);
    const Tensor ids = Ids({2, steps}, labels);
    AngularMarginLoss loss(10.f, margin);
    const double c = std::cos(static_cast<double>(margin)), s = std::sin(static_cast<double>(margin));
    const double moved = 5. * (c - std::sqrt(3.) * s);
    const double denominator = std::exp(moved) + static_cast<double>(classes - 1);
    const double target = (std::exp(moved) / denominator - 1.) * (c + s / std::sqrt(3.)) / valid;
    const auto value = HostOf(loss.Forward(scores, ids));
    const auto gradient = HostOf(loss.Backward(scores, ids));
    Expect(std::abs(value.at(0) - (std::log(denominator) - moved)) < 2e-5, "wide angular margin mean");
    double worst = 0.;
    for (size_t i = 0; i < gradient.size(); ++i) {
        const auto id = labels[i / classes];
        const double want = id < 0 ? 0. : static_cast<size_t>(id) == i % classes ? target : 1. / (valid * denominator);
        if (!std::isfinite(gradient[i])) { worst = 1.; break; }
        worst = std::max(worst, std::abs(gradient[i] - want) / std::max(1e-8, std::abs(want)));
    }
    Expect(gradient.size() == input.size() && worst < 2e-5, "wide angular margin every derivative and ignored row");
    Expect(HostOf(scores) == input, "wide angular margin does not mutate predictions");
}

void CheckMarginRange() {
    // The sine at cosine 1/2 is sqrt(3)/2. The binary loss and its
    // derivative are known even when a Float32 squared scale is zero or Inf.
    constexpr float margin = 0.3f;
    const double cos_m = std::cos(static_cast<double>(margin));
    const double sin_m = std::sin(static_cast<double>(margin));
    const double slope = cos_m + sin_m / std::sqrt(3.0);
    const Tensor target = Ids({1}, {0});
    for (const float scale : {1e-25f, 1e20f}) {
        AngularMarginLoss loss(scale, margin);
        const Tensor scores = FloatTensor({1, 2}, {0.5f * scale, 0.75f * scale});
        const double gap = scale * (0.75 - 0.5 * cos_m + 0.5 * std::sqrt(3.0) * sin_m);
        const double expected = gap + std::log1p(std::exp(-gap));
        const double p = 1.0 / (1.0 + std::exp(-gap));
        const auto value = HostOf(loss.Forward(scores, target));
        const auto gradient = HostOf(loss.Backward(scores, target));
        Expect(std::abs(value.at(0) / expected - 1.0) < 2e-5, "margin loss survives extreme scales");
        Expect(std::abs(gradient.at(0) + p * slope) < 2e-5 && std::abs(gradient.at(1) - p) < 2e-5,
               "margin derivative survives extreme scales");
    }
    const float largest = (std::numeric_limits<float>::max)();
    AngularMarginLoss line(largest, 1.0f);
    const Tensor ends = FloatTensor({1, 2}, {-largest, -largest});
    const auto line_value = HostOf(line.Forward(ends, target));
    Expect(std::abs(line_value.at(0) / largest - std::sin(1.0)) < 2e-5,
           "a representable gap survives an unrepresentable straight-line score");
    Expect(HostOf(line.Backward(ends, target)) == std::vector<float>{-1.f, 1.f},
           "the straight-line segment has unit slope at extreme scale");

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const Tensor padded = FloatTensor({1, 2, 2}, {0.f, 0.f, nan, nan});
    const Tensor ids = Ids({1, 2}, {1, 0});
    AngularMarginLoss masked(10.f, margin, Reduction::None, 0);
    const auto values = HostOf(masked.Forward(padded, ids));
    const auto gradients = HostOf(masked.Backward(padded, ids));
    Expect(std::isfinite(values.at(0)) && values.at(1) == 0.f &&
               gradients.at(2) == 0.f && gradients.at(3) == 0.f,
           "an in-range ignored class masks nonfinite sequence padding");
}

// The pool, the cosine layer and the margin loss as a model, and a frozen pool.
void CheckChain(const json& c) {
    std::cout << "The three together\n";
    const Batch b = BatchOf(c, SequenceTimeAxis::BatchFirst);
    const size_t attention = c.at("attention"), classes = c.at("classes");
    const double tolerance = Tolerance(c);
    const Shapes pool_shapes = PoolShapes(b.channels, attention, true);
    const Shapes cosine_shapes = {{"weight", {classes, 2 * b.channels}}};
    cyxwiz::SequentialModel model;
    model.Add<AttentivePoolModule>(b.channels, attention);
    model.Add<CosineDenseModule>(2 * b.channels, classes, c.at("scale").get<float>());
    model.GetModule(0)->SetParameters(FromFixture(c.at("leaves"), pool_shapes));
    model.GetModule(1)->SetParameters(FromFixture(c.at("leaves"), cosine_shapes));
    AngularMarginLoss loss(c.at("scale"), c.at("margin"));
    const Tensor ids = Ids({b.rows}, c.at("targets").get<std::vector<int64_t>>());
    const Tensor x = b.Input(Floats(c.at("leaves").at("x")));
    const auto run = [&] {
        GiveLengths(dynamic_cast<SequenceLengthReader&>(*model.GetModule(0)), b);
        const Tensor scores = model.Forward(x);
        Within("chain: loss", Worst(HostOf(loss.Forward(scores, ids)), Floats(c.at("output"))), tolerance);
        return model.Backward(loss.Backward(scores, ids));
    };
    CompareClips("chain: d x", b.BatchFirst(run()), b.Rows(Floats(c.at("gradient").at("x"))), tolerance);
    CompareGradients("chain", model.GetModule(0)->GetGradients(), c.at("gradient"), pool_shapes, tolerance);
    CompareGradients("chain", model.GetModule(1)->GetGradients(), c.at("gradient"), cosine_shapes, tolerance);
    Expect(model.GetGradients().size() == 5 && model.GetTrainableParameters().size() == 5,
           "chain: five weights to train");
    model.FreezeLayer(0);
    run();
    const Parameters left = model.GetGradients();
    Expect(left.size() == 1 && left.count("layer1.weight") == 1 && model.GetTrainableParameters().size() == 1 &&
               model.GetParameters().size() == 5,
           "chain: a frozen pool keeps its weights and gives no gradients");
}

// Everything a forward and a backward leave.
std::vector<std::vector<float>> Results(cyxwiz::Module& module, const Batch& b, const std::vector<float>& x) {
    std::vector<std::vector<float>> out;
    const Tensor y = module.Forward(b.Input(x));
    out.push_back(HostOf(y));
    out.push_back(HostOf(module.Backward(FloatTensor(y.Shape(), Drawn(y.NumElements(), 77)))));
    for (const auto& [name, gradient] : module.GetGradients()) out.push_back(HostOf(gradient));
    return out;
}

// Lengths that are all T are no lengths, and lengths serve one forward.
template <typename M>
void CheckLengthRules(const std::string& name, M& module, SequenceTimeAxis axis) {
    const Batch b{3, 6, 4, {}, axis};
    const std::vector<float> x = Drawn(b.rows * b.steps * b.channels, 21);
    const auto none = Results(module, b, x);
    module.SetSequenceLengths(LengthsOf({6, 6, 6}, 6));
    const auto all = Results(module, b, x);
    // OpenCL's compiler may round the two kernels apart.
    const double apart = af::getActiveBackend() == AF_BACKEND_OPENCL ? 1e-6 : 0.0;
    double worst = 0.0;
    for (size_t i = 0; i < none.size(); ++i) worst = std::max(worst, Worst(all[i], none[i]));
    Within(name + ": lengths all T", worst, apart);
    module.SetSequenceLengths(LengthsOf({6, 2, 1}, 6));
    const auto padded = Results(module, b, x);
    Expect(padded[0] != none[0], name + ": shorter rows give something else");
    Expect(Results(module, b, x) == none, name + ": the lengths served one forward");
}

// The slope along a direction, measured on the outputs and from the gradients.
template <typename M>
void CheckSlope(const std::string& name, M& module, const Batch& b) {
    const std::vector<float> x = Drawn(b.rows * b.steps * b.channels, 31);
    const std::vector<float> x_way = Drawn(x.size(), 32);
    const Parameters start = module.GetParameters();
    Parameters ways;
    uint32_t seed = 40;
    for (const auto& [weight, value] : start)
        ways.emplace(weight, FloatTensor(value.Shape(), Drawn(value.NumElements(), seed++)));
    std::vector<float> upstream;
    const auto at = [&](float by) {
        Parameters moved;
        for (const auto& [weight, value] : start) {
            std::vector<float> v = HostOf(value);
            const std::vector<float> way = HostOf(ways.at(weight));
            for (size_t i = 0; i < v.size(); ++i) v[i] += by * way[i];
            moved.emplace(weight, FloatTensor(value.Shape(), v));
        }
        module.SetParameters(moved);
        std::vector<float> v = x;
        for (size_t i = 0; i < v.size(); ++i) v[i] += by * x_way[i];
        GiveLengths(module, b);
        const Tensor y = module.Forward(b.Input(v));
        if (upstream.empty()) upstream = Drawn(y.NumElements(), 33);
        return y;
    };
    const float step = 1e-2f;
    const double ahead = Dot(HostOf(at(step)), upstream), behind = Dot(HostOf(at(-step)), upstream);
    const Tensor y = at(0.0f);
    double slope = Dot(b.BatchFirst(module.Backward(FloatTensor(y.Shape(), upstream))), x_way);
    for (const auto& [weight, gradient] : module.GetGradients()) slope += Dot(HostOf(gradient), HostOf(ways.at(weight)));
    const double measured = (ahead - behind) / (2.0 * step);
    std::printf("  %-52s %.5f, measured %.5f\n", name.c_str(), slope, measured);
    Expect(std::fabs(slope - measured) <= 5e-3 * std::max(1.0, std::fabs(measured)), name + ": the slope is another");
}

void CheckRules() {
    std::cout << "Lengths, slopes and the image form\n";
    const Batch wide{6, 40, 16, {40, 3, 17, 1, 0, 28}, SequenceTimeAxis::BatchFirst};
    // Swish has no corner for the measured slope to fall on.
    const SqueezeExcitationOptions smooth{ActivationType::Swish, ActivationType::Sigmoid, true};
    for (const auto axis : {SequenceTimeAxis::BatchFirst, SequenceTimeAxis::TimeFirst}) {
        Batch b = wide;
        b.axis = axis;
        for (const bool context : {true, false}) {
            const std::string name = std::string("pool, ") + (context ? "context" : "plain") + Named(axis);
            AttentivePoolModule small(4, 3, context, axis), large(16, 8, context, axis);
            CheckLengthRules(name, small, axis);
            CheckSlope(name + ": slope", large, b);
        }
        SequenceSqueezeExcitationModule small(4, 2, {}, axis), large(16, 4, smooth, axis);
        CheckLengthRules(std::string("squeeze-excitation") + Named(axis), small, axis);
        CheckSlope(std::string("squeeze-excitation: slope") + Named(axis), large, b);
    }

    // A sequence of no lengths is an image of width 1.
    const Batch b{3, 7, 5, {}, SequenceTimeAxis::TimeFirst};
    SequenceSqueezeExcitationModule sequence(b.channels, 2, {}, b.axis);
    SqueezeExcitationModule image(b.channels, 2);
    image.SetParameters(sequence.GetParameters());
    const Shape map = {b.steps, 1, b.channels, b.rows};
    const std::vector<float> x = Drawn(Count(map), 51), g = Drawn(Count(map), 52);
    const Tensor of_sequence = sequence.Forward(FloatTensor(b.InputShape(), x));
    Within("squeeze-excitation, as an image", Worst(HostOf(of_sequence), HostOf(image.Forward(FloatTensor(map, x)))), 1e-6);
    Within("squeeze-excitation, as an image: d x",
           Worst(HostOf(sequence.Backward(FloatTensor(b.InputShape(), g))), HostOf(image.Backward(FloatTensor(map, g)))), 1e-6);
    // The model counts the modules that take a batch's lengths by this cast.
    Expect(dynamic_cast<SequenceLengthReader*>(static_cast<cyxwiz::Module*>(&image)) == nullptr,
           "the image form takes no lengths");
}

// Made as Dense's weights: within Xavier's bound, the biases 0.
void CheckMade() {
    const auto within = [](const Tensor& weight, size_t in, size_t out) {
        const std::vector<float> v = HostOf(weight);
        const float bound = static_cast<float>(std::sqrt(6.0 / static_cast<double>(in + out)));
        const float largest = std::fabs(*std::max_element(v.begin(), v.end(), [](float a, float b) { return std::fabs(a) < std::fabs(b); }));
        return weight.Shape() == Shape{out, in} && largest <= bound && largest > 0.5f * bound;
    };
    Parameters pool = AttentivePoolModule(10, 6).GetParameters();
    Expect(pool.size() == 4 && within(pool.at("attention_weight"), 30, 6) && within(pool.at("score_weight"), 6, 10) &&
               HostOf(pool.at("attention_bias")) == std::vector<float>(6, 0.0f) &&
               HostOf(pool.at("score_bias")) == std::vector<float>(10, 0.0f),
           "the pool's weights are made as Dense's");
    Parameters cosine = CosineDenseModule(12, 7).GetParameters();
    Expect(cosine.size() == 1 && within(cosine.at("weight"), 12, 7), "the cosine layer's weight is made as Dense's");
}

void CheckCost(const json& cases) {
    for (const json& c : cases) {
        const size_t steps = c.at("steps"), channels = c.at("channels");
        const AttentivePoolModule module(channels, c.at("attention"), c.at("context"));
        const auto cost = cyxwiz::CountMultiplyAdds(cyxwiz::ModuleCostInput(module, {steps, channels}, {2 * channels}));
        std::cout << "  multiply-adds: " << cost.formula << '\n';
        Expect(cost.counted && cost.value == c.at("multiply_adds").get<long long>(), "the pool's multiply-adds");
    }
    const CosineDenseModule cosine(12, 7);
    Expect(cyxwiz::CountMultiplyAdds(cyxwiz::ModuleCostInput(cosine, {12}, {7})).value == 84, "the cosine layer's multiply-adds");
}

// The call must throw std::runtime_error (the losses' own refusals) whose message holds `says`.
void RefusedInUse(const std::string& what, const std::string& says, const std::function<void()>& call) {
    std::string message = "NOT refused";
    try {
        call();
    } catch (const std::runtime_error& e) {
        message = e.what();
    }
    std::printf("  %-44s %s\n", what.c_str(), message.c_str());
    Expect(message.find(says) != std::string::npos, what + " is not refused by name: " + message);
}

void CheckRefusals() {
    std::cout << "Refusals\n";
    const auto call = [](auto what) {
        return [what]() -> af::array {
            what();
            return af::array();
        };
    };
    const auto zeros = [](const Shape& shape) { return FloatTensor(shape, std::vector<float>(Count(shape), 0.0f)); };
    const float infinite = std::numeric_limits<float>::infinity();
    Refused("a pool of no channels", "channels must be at least 1", call([] { AttentivePoolModule m(0); }));
    Refused("an attention of width 0", "attention_size must be at least 1", call([] { AttentivePoolModule m(4, 0); }));
    Refused("a pool epsilon of 0", "std_epsilon must be a finite value above 0",
            call([] { AttentivePoolModule m(4, 2, true, SequenceTimeAxis::BatchFirst, 0.0f); }));
    Refused("another number of channels", "[N,T,C] input with no empty axis and C = 4",
            call([=] { AttentivePoolModule(4, 2).Forward(zeros({2, 3, 5})); }));
    Refused("time first, another number of channels", "[T,C,N] input with no empty axis and C = 4", call([=] {
        AttentivePoolModule(4, 2, true, SequenceTimeAxis::TimeFirst).Forward(zeros({4, 3, 2}));
    }));
    Refused("lengths of another batch", "the lengths are for 3 rows of 5 steps", call([=] {
        AttentivePoolModule m(4, 2);
        m.SetSequenceLengths(LengthsOf({5, 2, 1}, 5));
        m.Forward(zeros({2, 5, 4}));
    }));
    Refused("a weight of another shape", "attention_weight must be Float32 with the shape",
            call([=] { AttentivePoolModule(4, 2).SetParameters({{"attention_weight", zeros({2, 4})}}); }));
    Refused("a cosine layer of no classes", "classes must be at least 1", call([] { CosineDenseModule m(4, 0); }));
    Refused("a cosine layer of scale 0", "scale must be a finite value above 0", call([] { CosineDenseModule m(4, 2, 0.0f); }));
    Refused("a cosine layer of infinite scale", "scale must be a finite value above 0",
            call([=] { CosineDenseModule m(4, 2, infinite); }));
    Refused("another number of features", "[batch, 4] or [batch, steps, 4]",
            call([=] { CosineDenseModule(4, 2).Forward(zeros({3, 5})); }));
    Refused("a sequence of other channels", "[N,T,C] with C = 4",
            call([=] { SequenceSqueezeExcitationModule(4, 2).Forward(zeros({2, 3, 5})); }));
    Refused("a margin loss of scale 0", "scale must be a finite value above 0", call([] { AngularMarginLoss loss(0.0f); }));
    Refused("a margin loss of infinite scale", "scale must be a finite value above 0",
            call([=] { AngularMarginLoss loss(infinite); }));
    Refused("a margin loss of NaN scale", "scale must be a finite value above 0",
            call([] { AngularMarginLoss loss(std::numeric_limits<float>::quiet_NaN()); }));
    Refused("a margin below 0", "margin must be at least 0 and below pi/2", call([] { AngularMarginLoss loss(30.0f, -0.1f); }));
    Refused("a margin of pi/2", "margin must be at least 0 and below pi/2",
            call([] { AngularMarginLoss(30.0f).SetMargin(1.5707964f); }));
    Refused("a margin that is not a number", "margin must be at least 0 and below pi/2",
            call([] { AngularMarginLoss(30.0f).SetMargin(std::numeric_limits<float>::quiet_NaN()); }));
    RefusedInUse("a class that is not there", "target class 3 is outside the 3 classes",
                 [=] { AngularMarginLoss().Forward(zeros({2, 3}), Ids({2}, {0, 3})); });
    RefusedInUse("class ids in Float32", "class-index targets must be Int32 or Int64",
                 [=] { AngularMarginLoss().Forward(zeros({2, 3}), zeros({2})); });
    RefusedInUse("scores of a larger scale", "a prediction is beyond the scale 10", [] {
        AngularMarginLoss(10.0f).Forward(FloatTensor({1, 2}, {12.0f, 3.0f}), Ids({1}, {0}));
    });
    const Tensor valid = zeros({1, 2});
    const Tensor first = Ids({1}, {0});
    for (const bool backward : {false, true}) {
        const std::string step = backward ? "backward" : "forward";
        AngularMarginLoss loss(10.f, backward ? 0.0f : 0.3f);
        const auto run = [&](const Tensor& scores, const Tensor& labels) {
            if (backward) loss.Backward(scores, labels);
            else loss.Forward(scores, labels);
        };
        // Both wide IDs would wrap to acceptable values when cast to Int32.
        for (const int64_t bad : {-1LL, 4294967297LL, 4294967196LL}) {
            RefusedInUse(step + " with invalid margin ID", "target class " + std::to_string(bad),
                         [&] { run(valid, Ids({1}, {bad})); });
        }
        RefusedInUse(step + " with NaN scores", "nonfinite", [&] {
            run(FloatTensor({1, 2}, {0.f, std::numeric_limits<float>::quiet_NaN()}), first);
        });
        RefusedInUse(step + " with out-of-range scores", "beyond the scale", [&] {
            run(FloatTensor({1, 2}, {-12.f, 0.f}), first);
        });
        AngularMarginLoss high((std::numeric_limits<float>::max)());
        const Tensor invalid = FloatTensor({1, 2}, {0.f, infinite});
        RefusedInUse(step + " with infinity at large scale", "nonfinite", [&] {
            if (backward) high.Backward(invalid, first);
            else high.Forward(invalid, first);
        });
    }
    AngularMarginLoss changed;
    (void)changed.Forward(valid, first);
    RefusedInUse("changed target after margin forward", "target class 2",
                 [&] { changed.Backward(valid, Ids({1}, {2})); });
}

}  // namespace

int main() {
    return Main("test_oracle_speaker_layers", CYXWIZ_SPEAKER_LAYERS_FIXTURE, [](const json& fixture) {
        const auto axes = {SequenceTimeAxis::BatchFirst, SequenceTimeAxis::TimeFirst};
        std::cout << "Attentive pool\n";
        for (const json& c : fixture.at("attentive_pool"))
            for (const auto axis : axes) CheckPool(c, axis);
        std::cout << "Cosine dense\n";
        for (const json& c : fixture.at("cosine_dense")) CheckCosine(c);
        CheckOneFeature();
        std::cout << "Squeeze-excitation over time\n";
        for (const json& c : fixture.at("squeeze"))
            for (const auto axis : axes) CheckSqueeze(c, axis);
        std::cout << "Angular margin\n";
        for (const json& c : fixture.at("margin")) CheckMargin(c);
        CheckMarginRules();
        CheckMarginRange();
        CheckWideMargin(3, 12289);   // partial sum tail, small GPU path
        CheckWideMargin(16, 32768);  // joint threshold, every device
        CheckCrossEntropyState();
        CheckCrossEntropyOffsets();
        CheckChain(fixture.at("chain"));
        CheckRules();
        CheckMade();
        CheckCost(fixture.at("cost"));
        CheckRefusals();
    });
}
