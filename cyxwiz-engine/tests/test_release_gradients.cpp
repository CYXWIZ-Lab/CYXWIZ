// Module::ReleaseGradients and SequentialModel::BackwardGivingGradients, for
// every built-in module with parameters: after a release a module holds no
// gradient, and its next backward gives the same ones, bit for bit; a backward
// that hands the gradients over gives what GetGradients gives, a module at a
// time from the last, and leaves none behind, a frozen module's neither.
#include "layer_family_graph_test_util.h"

#include "../src/core/executable_model.h"
#include "../src/core/guarded_extension_module.h"
#include "../src/core/model_builder.h"
#include "../src/core/training_pass.h"
#include "algorithms/arrayfire_backend_utils.h"

#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace cyxwiz;
using namespace test::layer_families;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

constexpr size_t kRows = 3;

using Gradients = std::map<std::string, Tensor>;
using Values = std::map<std::string, std::vector<float>>;

Tensor RandomTensor(const std::vector<size_t>& shape, unsigned seed) {
    std::mt19937 generator(seed);
    Tensor tensor(shape);
    float* values = tensor.MutableData<float>();
    for (size_t i = 0; i < tensor.NumElements(); ++i)
        values[i] = static_cast<float>(generator() % 2001) / 1000.0f - 1.0f;
    return tensor;
}

// Ids below 10, as the batchers hand them out (float32)
Tensor RandomIds(const std::vector<size_t>& shape) {
    std::mt19937 generator(3);
    Tensor tensor(shape);
    float* values = tensor.MutableData<float>();
    for (size_t i = 0; i < tensor.NumElements(); ++i) values[i] = static_cast<float>(generator() % 10);
    return tensor;
}

Values ValuesOf(const Gradients& gradients) {
    Values values;
    for (const auto& [name, tensor] : gradients) {
        const float* data = tensor.Shape().empty() ? nullptr : tensor.ReadData<float>();
        values[name] = data ? std::vector<float>(data, data + tensor.NumElements()) : std::vector<float>();
    }
    return values;
}

// Some layers give zeros for a gradient they do not have.
void CheckNoneLeft(const Gradients& gradients, const std::string& what) {
    for (const auto& [name, values] : ValuesOf(gradients))
        Check(std::all_of(values.begin(), values.end(), [](float v) { return v == 0.0f; }), what + ": '" + name + "' is still held");
}

// A module or a model: `pass` is a forward and a backward from the same input,
// random draws and output gradient each time.
struct Subject {
    std::function<void()> pass;
    std::function<Gradients()> gradients;
    std::function<void()> release;
};

Values CheckRelease(const std::string& name, const Subject& subject) {
    subject.pass();
    const Values first = ValuesOf(subject.gradients());
    Check(!first.empty(), name + ": has gradients");
    for (const auto& [parameter, values] : first) {
        if (parameter.find("score_bias") != std::string::npos) continue;  // exactly 0 (AttentivePoolLayer)
        Check(std::any_of(values.begin(), values.end(), [](float v) { return v != 0.0f; }) &&
                  std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
              name + ": '" + parameter + "' has a gradient to compare");
    }
    subject.pass();
    Check(ValuesOf(subject.gradients()) == first, name + ": the same pass gives the same gradients");
    subject.release();
    CheckNoneLeft(subject.gradients(), name + " after a release");
    subject.release();  // nothing to let go of is no error
    subject.pass();
    Check(ValuesOf(subject.gradients()) == first, name + ": a release changes no later gradient");
    return first;
}

std::set<std::string> checked;  // the modules' names, without their sizes

void CheckModel(const std::string& name, SequentialModel& model, const std::function<Tensor()>& forward) {
    SeedCurrentArrayFireRandomEngine(7);
    const Tensor output_gradient = RandomTensor(forward().Shape(), 5);
    const auto seeded_forward = [&] {
        SeedCurrentArrayFireRandomEngine(7);
        forward();
    };
    Subject subject;
    subject.pass = [&] {
        seeded_forward();
        model.Backward(output_gradient);
    };
    subject.gradients = [&] { return model.GetGradients(); };
    subject.release = [&] {
        for (size_t i = 0; i < model.Size(); ++i) model.GetModule(i)->ReleaseGradients();
    };
    const Values expected = CheckRelease(name, subject);

    Gradients given;
    std::vector<size_t> order;
    seeded_forward();
    model.BackwardGivingGradients(output_gradient, [&](Gradients&& gradients) {
        Check(!gradients.empty(), name + ": only gradients are handed over");
        const std::string& key = gradients.begin()->first;
        const std::string module = key.substr(0, key.find('.') + 1);
        order.push_back(static_cast<size_t>(std::stoul(key.substr(5))));
        for (auto& [parameter, tensor] : gradients) {
            Check(parameter.rfind(module, 0) == 0, name + ": one module's gradients at a time");
            Check(given.emplace(parameter, std::move(tensor)).second, name + ": '" + parameter + "' is handed over once");
        }
    });
    Check(std::is_sorted(order.rbegin(), order.rend()), name + ": the last module's gradients come first");
    Check(ValuesOf(given) == expected, name + ": the gradients handed over are GetGradients' own");
    for (size_t i = 0; i < model.Size(); ++i) {
        Module& module = *model.GetModule(i);
        CheckNoneLeft(module.GetGradients(), name + ", " + module.GetName() + " after it handed them over");
        if (module.HasParameters()) checked.insert(module.GetName().substr(0, module.GetName().find('(')));
    }
    std::printf("  %s: %zu gradients\n", name.c_str(), expected.size());
}

void CheckGraph(const std::string& name, const TrainingConfiguration& config) {
    BuiltExecutableModel built = BuildExecutableFromConfig(config);
    Check(built.ok(), name + " builds: " + built.error_message);
    if (!built.ok()) return;
    built.model->SetTraining(true);
    SequentialModel& model = *built.model->AsSequentialModel();
    for (size_t i = 0; i < model.Size(); ++i) {
        // A squeeze's ReLU that lets nothing through has no gradient
        auto parameters = model.GetModule(i)->GetParameters();
        const auto bias = parameters.find("reduce_bias");
        if (bias == parameters.end()) continue;
        bias->second = Tensor::Ones(bias->second.Shape());
        model.GetModule(i)->SetParameters(parameters);
    }
    std::vector<size_t> shape{kRows};
    shape.insert(shape.end(), config.input_shape.begin(), config.input_shape.end());
    Batch batch;
    batch.data = config.layers.front().type == T::Embedding ? RandomIds(shape) : RandomTensor(shape, 1);
    batch.size = kRows;
    CheckModel(name, model, [&] { return ForwardRows(*built.model, config, batch); });
}

void CheckDirect(const std::string& name, SequentialModel& model, const Tensor& input) {
    model.SetTraining(true);
    CheckModel(name, model, [&] { return model.Forward(input); });
}

// An extension's module in the Engine's guard. It counts its releases.
class CountedLinear final : public LinearModule {
public:
    explicit CountedLinear(int& releases) : LinearModule(4, 2), releases_(releases) {}
    void ReleaseGradients() override {
        ++releases_;
        LinearModule::ReleaseGradients();
    }

private:
    int& releases_;
};

}  // namespace

int main() {
    const QuietModelBuildScope quiet;
    spdlog::set_level(spdlog::level::err);
    try {
        for (const auto& [name, config] : LayerFamilies()) CheckGraph(name, config);
        for (const auto& [name, type] : {std::pair{"a GRU both ways", T::GRU}, std::pair{"an RNN both ways", T::RNN}})
            CheckGraph(name, Chain("[12, 8]", {{type, {{"hidden_size", "5"}, {"num_layers", "2"}, {"bidirectional", "true"},
                                                       {"return_sequences", "false"}}},
                                               {T::Dense, {{"units", "2"}}}}));

        // What no chain of layers makes
        {
            SequentialModel model;
            model.Add<BatchNormModule>(4);
            CheckDirect("a batch norm of rows", model, RandomTensor({kRows, 4}, 1));
        }
        {
            SequentialModel model;
            model.Add<Conv3DModule>(size_t{4}, size_t{4}, size_t{4}, size_t{2}, size_t{3}, 3);
            CheckDirect("a 3D convolution", model, RandomTensor({kRows, 2 * 4 * 4 * 4}, 1));
        }
        {
            SequentialModel model;
            model.Add<SequenceFeatureFusionModule>(size_t{10}, size_t{4}, size_t{10}, size_t{3});
            CheckDirect("two embeddings side by side", model, RandomIds({kRows, 6, 2}));
        }
        {
            // The projection adds to the table's gradient; the Embedding gives it
            SequentialModel model;
            auto embedding = std::make_unique<EmbeddingModule>(20, 8);
            auto head = std::make_unique<TiedOutputProjectionModule>(*embedding, true);
            model.AddModule(std::move(embedding));
            model.Add<TimeDistributedDenseModule>(size_t{8}, size_t{8});
            model.AddModule(std::move(head));
            CheckDirect("a projection on its Embedding's table", model, RandomIds({kRows, 6}));
        }
        {
            CrossAttentionModule module(8, 2);
            module.SetTraining(true);
            const std::vector<Tensor> inputs{RandomTensor({kRows, 5, 8}, 1), RandomTensor({kRows, 7, 8}, 2), RandomTensor({kRows, 7, 8}, 3)};
            const Tensor gradient = RandomTensor({kRows, 5, 8}, 4);
            CheckRelease("a cross attention", {[&] {
                                                   module.ForwardInputs(inputs);
                                                   module.BackwardInputs(gradient);
                                               },
                                               [&] { return module.GetGradients(); }, [&] { module.ReleaseGradients(); }});
            checked.insert("CrossAttention");
        }
        {
            int releases = 0;
            SequentialModel model;
            model.AddModule(std::make_unique<GuardedExtensionModule>(std::make_unique<CountedLinear>(releases), "Custom", "test.linear",
                                                                     std::vector<size_t>{2}, nullptr));
            CheckDirect("an extension's module", model, RandomTensor({kRows, 4}, 1));
            Check(releases == 3, "the guard passes each release on (" + std::to_string(releases) + ")");
        }

        for (const char* module :
             {"AttentivePool", "BatchNorm", "BatchNorm2D", "BiGRU", "BiLSTM", "BiRNN", "Conv1D", "Conv2D", "Conv3D", "ConvTranspose2D",
              "CosineDense", "CrossAttention", "CyxTransformerDecoder", "DepthwiseConv2D", "Embedding", "GRU", "GroupNorm",
              "InstanceNorm2D", "LSTM", "LayerNorm", "LearnedPositionalEmbedding", "Linear", "LinearAttention", "MultiHeadAttention",
              "PReLU", "RMSNorm", "RNN", "SequenceBatchNorm", "SequenceFeatureFusion", "SequenceSqueezeExcitation", "SqueezeExcitation",
              "TiedOutputProjection", "TimeDistributedDense", "TransformerDecoder", "TransformerEncoder"})
            Check(checked.count(module) == 1, std::string("no check here has a ") + module);
    } catch (const std::exception& e) {
        std::printf("FAIL: the test threw: %s\n", e.what());
        return 1;
    }
    if (failures > 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("released gradients: every check passed, %zu kinds of module\n", checked.size());
    return 0;
}
