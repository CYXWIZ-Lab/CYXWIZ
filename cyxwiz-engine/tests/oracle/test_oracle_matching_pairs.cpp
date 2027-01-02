// Two encoders that learn matching pairs: PairedEmbeddings
// (cyxwiz/layers/paired_embeddings.h) and MatchingPairsLoss
// (cyxwiz/losses/matching_pairs.h), against PyTorch:
// fixtures/matching_pairs_pytorch.json from
// computation_truth/reference/generate_matching_pairs_fixtures.py, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND selects.
//
// The reference is torch's normalize, cross_entropy and logsigmoid in float64,
// with autograd's gradients. For the Softmax and the Sigmoid form: the layer's
// output, each row's loss, their mean and sum, and the gradients of both inputs,
// the scale and the bias, through the two together and of the loss alone. Rows
// of the same item, a batch of one row, of one item, rows of zeros and below the
// length floor, scores of 100 and -100, and a scale held at 100 over steps of
// SGD.
//
// Then what must hold whatever the oracle: which rows are the same item (all
// their numbers and their length, in Int32 and Int64, short rows and long ones,
// what is behind a row not read), a guess costs ln N, a scale
// that is not a number stays one, the weights' names, a slope measured by moving
// inputs and weights, no copy to the host. Then every refusal.
//
// Tolerances: ten times torch's own float32 rounding on the case (the fixture's
// noise), and at least 1e-5.

#include "sound_tensors.h"

#include "algorithms/arrayfire_backend_utils.h"

#include <cyxwiz/layers/paired_embeddings.h>
#include <cyxwiz/optimizers/sgd.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <memory>
#include <random>

using namespace cyxwiz::test::audio_oracle;
using cyxwiz::DataType;
using cyxwiz::MatchingPairsForm;
using cyxwiz::MatchingPairsLoss;
using cyxwiz::PairedEmbeddings;
using cyxwiz::Reduction;
using cyxwiz::SequenceLengths;
using cyxwiz::Tensor;

namespace {

constexpr MatchingPairsForm kForms[] = {MatchingPairsForm::Softmax, MatchingPairsForm::Sigmoid};

std::string Named(MatchingPairsForm form) { return form == MatchingPairsForm::Softmax ? "softmax" : "sigmoid"; }

double Tolerance(const json& c) {
    double noise = 0.0;
    for (const auto& [what, value] : c.at("noise").items()) noise = std::max(noise, value.get<double>());
    return std::max(1e-5, 10.0 * noise);
}

Tensor Ids(const Shape& shape, const std::vector<int64_t>& ids) { return Tensor(shape, ids.data(), DataType::Int64); }

Tensor OneToEach(size_t rows) {
    std::vector<int64_t> ids(rows);
    for (size_t i = 0; i < rows; ++i) ids[i] = static_cast<int64_t>(i);
    return Ids({rows}, ids);
}

float Only(const Tensor& t) { return HostOf(t).at(0); }

// The error of a [rows, ...] result, by row where the case says so.
void CompareRows(const std::string& name, const std::vector<float>& actual, const json& expected, const json& c) {
    const std::vector<float> values = Floats(expected);
    const size_t rows = c.at("by_row").get<bool>() ? c.at("rows").get<size_t>() : 1;
    CompareClips(name, actual, Cut(values, std::vector<size_t>(rows, values.size() / rows)), Tolerance(c));
}

void CheckCase(const json& c, MatchingPairsForm form) {
    const std::string name = Named(form) + ", " + c.at("name").get<std::string>();
    const size_t rows = c.at("rows"), numbers = c.at("numbers");
    const double tolerance = Tolerance(c);
    const json& leaves = c.at("leaves");
    const json& gradient = c.at("gradient");
    const Shape pairs_shape{rows, 2, numbers + (form == MatchingPairsForm::Sigmoid ? 1 : 0)};
    const Tensor items = Ids({rows}, c.at("items").get<std::vector<int64_t>>());

    PairedEmbeddings layer(form, 1.0f);
    std::map<std::string, Tensor> weights;
    for (const auto& [weight, value] : layer.GetParameters()) weights.emplace(weight, FloatTensor({1}, Floats(leaves.at(weight))));
    layer.SetParameters(weights);
    const Tensor pairs = layer.ForwardInputs(
        {FloatTensor({rows, numbers}, Floats(leaves.at("a"))), FloatTensor({rows, numbers}, Floats(leaves.at("b")))});
    Expect(pairs.Shape() == pairs_shape, name + ": two sides for each row");
    CompareRows(name + ": output", HostOf(pairs), c.at("output"), c);

    MatchingPairsLoss mean(form);
    const Tensor loss = mean.Forward(pairs, items);
    Expect(loss.Shape() == Shape{1}, name + ": one loss");
    Within(name + ": loss", Worst(HostOf(loss), Floats(c.at("loss"))), tolerance);
    const std::vector<Tensor> back = layer.BackwardInputs(mean.Backward(pairs, items));
    Expect(back.size() == 2 && back[0].Shape() == Shape{rows, numbers} && back[1].Shape() == back[0].Shape(),
           name + ": a gradient for each input");
    CompareRows(name + ": d a", HostOf(back.at(0)), gradient.at("a"), c);
    CompareRows(name + ": d b", HostOf(back.at(1)), gradient.at("b"), c);
    const std::map<std::string, Tensor> of_weights = layer.GetGradients();
    Expect(of_weights.size() == weights.size(), name + ": a gradient for each weight");
    for (const auto& [weight, value] : of_weights)
        Within(name + ": d " + weight, Worst(HostOf(value), Floats(gradient.at(weight))), tolerance);

    // The loss alone, on the reference's own output.
    const Tensor given = FloatTensor(pairs_shape, Floats(c.at("output")));
    const std::vector<float> slope = HostOf(mean.Backward(given, items));
    CompareRows(name + ": d pairs", slope, gradient.at("pairs"), c);
    MatchingPairsLoss each(form, Reduction::None), sum(form, Reduction::Sum);
    const Tensor of_rows = each.Forward(given, items);
    Expect(of_rows.Shape() == Shape{rows}, name + ": none: a loss for each row");
    Within(name + ": none", Worst(HostOf(of_rows), Floats(c.at("loss_of_rows"))), tolerance);
    const float count = static_cast<float>(rows);
    Within(name + ": sum", Worst(HostOf(sum.Forward(given, items)), {Floats(c.at("loss")).at(0) * count}), tolerance);
    std::vector<float> scaled = slope;
    for (float& v : scaled) v *= count;
    Within(name + ": sum: d pairs", Worst(HostOf(sum.Backward(given, items)), scaled), 1e-6);
    Expect(HostOf(each.Backward(given, items)) == HostOf(sum.Backward(given, items)), name + ": none: the sum's gradient");
}

// log_scale given above ln 100, then the optimizer's steps: held at 100 where
// they push it up, let go where they pull it down.
void CheckSteps(const json& c, MatchingPairsForm form) {
    const std::string name = Named(form) + ", the scale " + c.at("name").get<std::string>();
    const size_t rows = c.at("rows"), numbers = c.at("numbers");
    const std::vector<Tensor> inputs = {FloatTensor({rows, numbers}, Floats(c.at("leaves").at("a"))),
                                        FloatTensor({rows, numbers}, Floats(c.at("leaves").at("b")))};
    cyxwiz::SequentialModel model;
    model.Add<PairedEmbeddings>(form, 1.0f, -10.0f);
    model.SetParameters({{"layer0.log_scale", FloatTensor({1}, {c.at("given_log_scale").get<float>()})}});
    cyxwiz::SGDOptimizer optimizer(c.at("rate").get<double>());
    MatchingPairsLoss loss(form);
    const Tensor items = OneToEach(rows);
    std::vector<float> losses, scales, biases, wanted_losses, wanted_scales, wanted_biases;
    for (const json& step : c.at("steps")) {
        const std::vector<float> wanted = Floats(step);
        wanted_losses.push_back(wanted.at(0));
        wanted_scales.push_back(wanted.at(1));
        if (wanted.size() > 2) wanted_biases.push_back(wanted.at(2));
        const auto weights = model.GetParameters();
        scales.push_back(Only(weights.at("layer0.log_scale")));
        if (weights.count("layer0.bias")) biases.push_back(Only(weights.at("layer0.bias")));
        const Tensor pairs = model.GetModule(0)->ForwardInputs(inputs);
        losses.push_back(Only(loss.Forward(pairs, items)));
        model.GetModule(0)->BackwardInputs(loss.Backward(pairs, items));
        model.UpdateParameters(&optimizer);
    }
    const double tolerance = Tolerance(c);
    Within(name + ": log_scale", Worst(scales, wanted_scales), tolerance);
    if (form == MatchingPairsForm::Sigmoid) Within(name + ": bias", Worst(biases, wanted_biases), tolerance);
    Within(name + ": loss", Worst(losses, wanted_losses), tolerance);
}

// Random sides of `rows` rows, as the layer gives them.
Tensor SomePairs(size_t rows, uint32_t seed) {
    PairedEmbeddings layer(MatchingPairsForm::Softmax, 10.0f);
    return layer.ForwardInputs({FloatTensor({rows, 8}, Drawn(rows * 8, seed)), FloatTensor({rows, 8}, Drawn(rows * 8, seed + 1))});
}

// Each row's loss and the gradient: what the rule for the same item decides.
std::vector<std::vector<float>> Results(const Tensor& pairs, const Tensor& items,
                                        std::shared_ptr<const SequenceLengths> lengths = nullptr) {
    std::vector<std::vector<float>> out;
    for (const MatchingPairsForm form : kForms) {
        MatchingPairsLoss loss(form, Reduction::None);
        loss.SetSequenceLengths(lengths);
        out.push_back(HostOf(loss.Forward(pairs, items)));
        out.push_back(HostOf(loss.Backward(pairs, items)));
    }
    return out;
}

void CheckSameItem() {
    std::cout << "Which rows are the same item\n";
    const Tensor pairs = SomePairs(6, 61);
    const auto of_ids = [&](const std::vector<int64_t>& ids) { return Results(pairs, Ids({6}, ids)); };
    const auto apart = of_ids({0, 1, 2, 3, 4, 5}), first_two = of_ids({4, 4, 2, 9, 0, 1});
    Expect(apart != first_two, "a row of the same item is left out");

    const std::vector<int32_t> narrow = {4, 4, 2, 9, 0, 1};
    Expect(Results(pairs, Tensor({6}, narrow.data(), DataType::Int32)) == first_two, "Int32 numbers");
    Expect(Results(pairs, Ids({6, 1}, {4, 4, 2, 9, 0, 1})) == first_two, "one number per row, [N, 1]");
    // Neither float32 nor 32 bits hold the difference.
    const int64_t large = int64_t{1} << 40;
    Expect(of_ids({large, large + 1, 2, 3, 4, 5}) == apart, "large numbers one apart are two items");
    Expect(of_ids({large, 0, 2, 3, 4, 5}) == apart, "a large number and its lower half are two items");

    const Tensor texts = Ids({6, 3}, {7, 8, 9, 7, 8, 9, 7, 8, 5, 6, 8, 9, 7, 0, 9, 9, 8, 7});
    Expect(Results(pairs, texts) == first_two, "rows of three numbers are the same only when all three are");

    // Rows 0 and 1 hold the same two numbers and other things behind them; row 2
    // is one number longer, row 3 one shorter, and what the padding holds equals
    // what the other row has there.
    const Tensor padded = Ids({6, 3}, {7, 8, 1, 7, 8, 2, 7, 8, 0, 7, 8, 1, 5, 5, 5, 5, 6, 5});
    Expect(Results(pairs, padded, LengthsOf({2, 2, 3, 1, 3, 3}, 3)) == first_two,
           "a row's own numbers and its length decide, not what is behind it");
    MatchingPairsLoss cleared(MatchingPairsForm::Softmax, Reduction::None);
    cleared.SetSequenceLengths(LengthsOf({2, 2, 3, 1, 3, 3}, 3));
    Expect(HostOf(cleared.Forward(pairs, padded)) == first_two[0] && HostOf(cleared.Forward(pairs, padded)) == first_two[0],
           "the lengths stay until others are set");
    cleared.SetSequenceLengths(nullptr);
    // Whole rows now: 0 and 3 hold the same three numbers, 0 and 1 do not.
    Expect(HostOf(cleared.Forward(pairs, padded)) == of_ids({0, 1, 2, 0, 4, 5})[0], "null clears the lengths");

    // Texts of a few words: many share most of them, or hold the same ones in
    // another order. A map of the whole rows says which are the same.
    {
        const size_t rows = 160, width = 5;
        std::vector<int64_t> words(rows * width), group(rows);
        std::map<std::vector<int64_t>, int64_t> seen;
        std::mt19937 random(12);
        for (size_t row = 0; row < rows; ++row) {
            int64_t* own = words.data() + row * width;
            if (row % 2) {
                std::copy_n(own - width, width, own);
                if (row % 4 == 1) std::swap(own[random() % width], own[random() % width]);
            } else {
                for (size_t i = 0; i < width; ++i) own[i] = static_cast<int64_t>(random() % 3) - 1;
            }
            group[row] = seen.emplace(std::vector<int64_t>(own, own + width), static_cast<int64_t>(seen.size())).first->second;
        }
        const Tensor many = SomePairs(rows, 91);
        Expect(seen.size() > 40 && seen.size() < rows - 40, "the texts repeat and differ");
        Expect(Results(many, Ids({rows, width}, words)) == Results(many, Ids({rows}, group)),
               "texts of a few words, some in another order");
    }

    // Long rows.
    for (const auto& [rows, width] : std::vector<std::pair<size_t, size_t>>{{96, 600}, {16, 300000}}) {
        std::vector<int64_t> group(rows), all(rows * width);
        for (size_t row = 0; row < rows; ++row) {
            group[row] = static_cast<int64_t>(row % (rows - 3));  // the last three repeat the first three
            for (size_t i = 0; i < width; ++i) all[row * width + i] = static_cast<int64_t>(i % 50);
            all[row * width + (row % 2 ? width - 1 : 0)] = 100 + group[row];  // told apart by one number
        }
        // Rows of one group differ in no number: row and group are even or odd together.
        const size_t last = rows - 3;
        for (size_t row = last; row < rows; ++row)
            std::copy_n(all.begin() + static_cast<std::ptrdiff_t>((row - last) * width), width,
                        all.begin() + static_cast<std::ptrdiff_t>(row * width));
        const Tensor many = SomePairs(rows, 71);
        Expect(Results(many, Ids({rows, width}, all)) == Results(many, Ids({rows}, group)),
               std::to_string(rows) + " rows of " + std::to_string(width) + " numbers");
    }
}

void CheckLayerRules() {
    std::cout << "The scale, the weights and a guess\n";
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const MatchingPairsForm form : kForms) {
        const std::string name = Named(form);
        const bool bias = form == MatchingPairsForm::Sigmoid;
        PairedEmbeddings layer(form, 14.0f, -4.0f);
        const auto start = layer.GetParameters();
        Expect(start.size() == (bias ? 2u : 1u) && start.at("log_scale").Shape() == Shape{1} &&
                   std::fabs(Only(start.at("log_scale")) - std::log(14.0f)) < 1e-6f &&
                   (!bias || HostOf(start.at("bias")) == std::vector<float>{-4.0f}),
               name + ": the start values, the scale as its logarithm");
        Expect(layer.GetNoDecayNames() ==
                       (bias ? std::vector<std::string>{"log_scale", "bias"} : std::vector<std::string>{"log_scale"}) &&
                   layer.GetStateNames().empty() && layer.HasParameters() && layer.InputCount() == 2,
               name + ": weights that train and are never decayed");
        layer.SetParameters({{"log_scale", FloatTensor({1}, {2.5f})}});
        Expect(HostOf(layer.GetParameters().at("log_scale")) == std::vector<float>{2.5f}, name + ": a scale below 100 stays");
        layer.SetParameters({{"log_scale", FloatTensor({1}, {60.0f})}});
        Expect(std::fabs(Only(layer.GetParameters().at("log_scale")) - std::log(100.0f)) < 1e-6f, name + ": a scale above 100 is 100");
        layer.SetParameters({{"log_scale", FloatTensor({1}, {nan})}});
        Expect(std::isnan(Only(layer.GetParameters().at("log_scale"))), name + ": a scale that is not a number stays visible");
    }
    Expect(cyxwiz::LinearModule(3, 2).GetNoDecayNames().empty(), "other layers name no weight");

    // Every row the same numbers: the model guesses.
    PairedEmbeddings layer(MatchingPairsForm::Softmax, 14.0f);
    const Tensor alike = FloatTensor({64, 4}, std::vector<float>(256, 0.5f));
    const Tensor pairs = layer.ForwardInputs({alike, alike});
    Within("a guess among 64 rows costs ln 64", Worst(HostOf(MatchingPairsLoss().Forward(pairs, OneToEach(64))), {std::log(64.0f)}), 1e-6);
}

// The slope along a direction, measured on the loss and from the gradients, on a
// batch larger than the fixture's.
void CheckSlope() {
    const size_t rows = 80, numbers = 48;
    std::vector<int64_t> group(rows);
    for (size_t i = 0; i < rows; ++i) group[i] = static_cast<int64_t>(i % 61);
    const Tensor items = Ids({rows}, group);
    const std::vector<float> a = Drawn(rows * numbers, 81), b = Drawn(rows * numbers, 82);
    const std::vector<float> a_way = Drawn(a.size(), 83), b_way = Drawn(b.size(), 84);
    const float scale_way = 0.7f, bias_way = -0.9f, step = 1e-2f;
    for (const MatchingPairsForm form : kForms) {
        PairedEmbeddings layer(form, 1.0f);
        MatchingPairsLoss loss(form);
        const auto moved = [&](std::vector<float> v, const std::vector<float>& way, float by) {
            for (size_t i = 0; i < v.size(); ++i) v[i] += by * way[i];
            return FloatTensor({rows, numbers}, v);
        };
        const auto at = [&](float by) {
            layer.SetParameters({{"log_scale", FloatTensor({1}, {2.0f + by * scale_way})},
                                 {"bias", FloatTensor({1}, {-3.0f + by * bias_way})}});
            return layer.ForwardInputs({moved(a, a_way, by), moved(b, b_way, by)});
        };
        const double ahead = Only(loss.Forward(at(step), items)), behind = Only(loss.Forward(at(-step), items));
        const std::vector<Tensor> back = layer.BackwardInputs(loss.Backward(at(0.0f), items));
        const auto of_weights = layer.GetGradients();
        double slope = Dot(HostOf(back[0]), a_way) + Dot(HostOf(back[1]), b_way) +
                       static_cast<double>(Only(of_weights.at("log_scale"))) * scale_way;
        if (of_weights.count("bias")) slope += static_cast<double>(Only(of_weights.at("bias"))) * bias_way;
        const double measured = (ahead - behind) / (2.0 * step);
        std::printf("  %-52s %.5f, measured %.5f\n", (Named(form) + ": slope").c_str(), slope, measured);
        Expect(std::fabs(slope - measured) <= 5e-3 * std::max(1.0, std::fabs(measured)), Named(form) + ": the slope is another");
    }
}

// Backward takes Forward's scores for the batch Forward was given, and for no other.
void CheckKeptScores() {
    std::cout << "What Backward keeps of Forward\n";
    const Tensor pairs = SomePairs(6, 71), others = SomePairs(6, 75);
    const Tensor items = OneToEach(6), repeated = Ids({6}, {4, 4, 2, 9, 0, 1});
    const Tensor texts = Ids({6, 2}, {7, 8, 7, 9, 5, 5, 6, 5, 4, 5, 3, 5});
    const auto lengths = LengthsOf({1, 1, 2, 2, 2, 2}, 2);  // rows 0 and 1 are the same text now
    for (const MatchingPairsForm form : kForms) {
        const auto alone = [form](const Tensor& of, const Tensor& which) {
            return HostOf(MatchingPairsLoss(form).Backward(of, which));
        };
        MatchingPairsLoss loss(form);
        const auto after_forward = [&](const Tensor& of, const Tensor& which) {
            loss.Forward(pairs, items);
            return HostOf(loss.Backward(of, which));
        };
        Expect(after_forward(pairs, items) == alone(pairs, items), Named(form) + ": the same batch, the same gradient");
        Expect(after_forward(others, items) == alone(others, items) && alone(others, items) != alone(pairs, items),
               Named(form) + ": other predictions are scored anew");
        Expect(after_forward(pairs, repeated) == alone(pairs, repeated) && alone(pairs, repeated) != alone(pairs, items),
               Named(form) + ": other items are compared anew");
        loss.SetSequenceLengths(lengths);
        loss.Forward(pairs, texts);
        const std::vector<float> with_lengths = HostOf(loss.Backward(pairs, texts));
        loss.Forward(pairs, texts);
        loss.SetSequenceLengths(nullptr);
        Expect(HostOf(loss.Backward(pairs, texts)) == alone(pairs, texts) && alone(pairs, texts) != with_lengths,
               Named(form) + ": other lengths are compared anew");
    }
    // To read, not a check: how long a PC takes depends on what else it does.
    const size_t rows = 1024, numbers = 256, length = 64;
    const Tensor large = FloatTensor({rows, 2, numbers}, Drawn(rows * 2 * numbers, 79));
    const Tensor long_texts = Ids({rows, length}, std::vector<int64_t>(rows * length, 1));
    MatchingPairsLoss loss;
    double after = 1e9, alone = 1e9;
    for (int turn = 0; turn < 4; ++turn)
        for (const bool forward : {true, false}) {
            if (forward) loss.Forward(large, long_texts);
            af::sync();
            const auto start = std::chrono::steady_clock::now();
            loss.Backward(large, long_texts);
            af::sync();
            double& best = forward ? after : alone;
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
    std::printf("  Backward of 1,024 texts of 64 numbers: %.1f ms after Forward, %.1f ms alone\n", after, alone);
}

int host_copies = 0;

void CheckNoHostCopy() {
    const size_t rows = 12;
    const Tensor a = FloatTensor({rows, 8}, Drawn(rows * 8, 91)), b = FloatTensor({rows, 8}, Drawn(rows * 8, 92));
    const Tensor items = Ids({rows, 2}, std::vector<int64_t>(rows * 2, 1));
    const auto lengths = LengthsOf(std::vector<int>(rows, 2), 2);
    for (const MatchingPairsForm form : kForms) {
        PairedEmbeddings layer(form, 10.0f);
        MatchingPairsLoss loss(form);
        loss.SetSequenceLengths(lengths);
        host_copies = 0;
        {
            const cyxwiz::ScopedArrayFireHostSyncObserver observer(
                [](const cyxwiz::ArrayFireHostSyncEvent&) { ++host_copies; });
            const Tensor pairs = layer.ForwardInputs({a, b});
            const Tensor value = loss.Forward(pairs, items);
            layer.BackwardInputs(loss.Backward(pairs, items));
            layer.SetParameters(layer.GetGradients());
            Expect(host_copies == 0, Named(form) + ": a step copies nothing to the host");
            HostOf(value);
            Expect(host_copies == 1, Named(form) + ": reading the loss is seen as a copy to the host");
        }
    }
}

void CheckRefusals() {
    std::cout << "Refusals\n";
    const auto call = [](auto what) {
        return [what]() -> af::array {
            what();
            return af::array();
        };
    };
    const auto zeros = [](const Shape& shape) {
        size_t count = 1;
        for (const size_t d : shape) count *= d;
        return FloatTensor(shape, std::vector<float>(count, 0.0f));
    };
    const auto softmax = MatchingPairsForm::Softmax, sigmoid = MatchingPairsForm::Sigmoid;
    const float infinite = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const std::string scale = "the start scale must be above 0 and at most 100";
    Refused("a start scale of 0", scale, call([=] { PairedEmbeddings m(softmax, 0.0f); }));
    Refused("a start scale of 101", scale, call([=] { PairedEmbeddings m(softmax, 101.0f); }));
    Refused("a start scale that is not a number", scale, call([=] { PairedEmbeddings m(sigmoid, nan); }));
    Refused("an infinite start bias", "the start bias must be a finite number",
            call([=] { PairedEmbeddings m(sigmoid, 10.0f, infinite); }));
    Refused("one input", "needs its two inputs, A and B", call([=] { PairedEmbeddings(softmax, 10.0f).Forward(zeros({2, 3})); }));
    Refused("a backward for one input", "returns one gradient per input",
            call([=] { PairedEmbeddings(softmax, 10.0f).Backward(zeros({2, 2, 3})); }));
    Refused("three inputs", "takes 2 inputs (A, B), got 3",
            call([=] { PairedEmbeddings(softmax, 10.0f).ForwardInputs({zeros({2, 3}), zeros({2, 3}), zeros({2, 3})}); }));
    Refused("two sizes", "got [2, 3] and [2, 4]; end both encoders with a Dense layer of the same size",
            call([=] { PairedEmbeddings(softmax, 10.0f).ForwardInputs({zeros({2, 3}), zeros({2, 4})}); }));
    Refused("steps left in the inputs", "both must be float32 [batch, numbers] of one size",
            call([=] { PairedEmbeddings(softmax, 10.0f).ForwardInputs({zeros({2, 5, 3}), zeros({2, 5, 3})}); }));
    Refused("a gradient of the other form's shape", "output gradient must be float32 [2, 2, 4], got [2, 2, 3]", call([=] {
        PairedEmbeddings m(sigmoid, 10.0f);
        m.ForwardInputs({zeros({2, 3}), zeros({2, 3})});
        m.BackwardInputs(zeros({2, 2, 3}));
    }));
    Refused("a log_scale of two values", "log_scale must be float32 [1], got [2]",
            call([=] { PairedEmbeddings(softmax, 10.0f).SetParameters({{"log_scale", zeros({2})}}); }));
    Refused("a layer other than Paired Embeddings", "reads the output of a Paired Embeddings layer",
            call([=] { MatchingPairsLoss().Forward(zeros({2, 3}), OneToEach(2)); }));
    Refused("items in Float32", "must be whole numbers (Int32 or Int64)",
            call([=] { MatchingPairsLoss().Forward(zeros({2, 2, 3}), zeros({2})); }));
    Refused("items of another batch", "for 2 rows, got [3]",
            call([=] { MatchingPairsLoss().Backward(zeros({2, 2, 3}), OneToEach(3)); }));
    Refused("lengths of another width", "the lengths are for 2 rows of 5 numbers, and the rows to compare are [2, 3]", call([=] {
        MatchingPairsLoss loss;
        loss.SetSequenceLengths(LengthsOf({5, 1}, 5));
        loss.Forward(zeros({2, 2, 3}), Ids({2, 3}, {1, 2, 3, 4, 5, 6}));
    }));
}

}  // namespace

int main() {
    return Main("test_oracle_matching_pairs", CYXWIZ_MATCHING_PAIRS_FIXTURE, [](const json& fixture) {
        for (const MatchingPairsForm form : kForms) {
            std::cout << "Against torch, " << Named(form) << '\n';
            for (const json& c : fixture.at(Named(form)).at("cases")) CheckCase(c, form);
            for (const json& c : fixture.at(Named(form)).at("steps")) CheckSteps(c, form);
        }
        CheckSameItem();
        CheckLayerRules();
        CheckSlope();
        CheckKeptScores();
        CheckNoHostCopy();
        CheckRefusals();
    });
}
