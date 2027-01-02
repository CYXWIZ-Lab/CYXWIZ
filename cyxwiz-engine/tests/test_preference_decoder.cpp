// Isolated decoder integration check for the Engine preference step.
// Weights, tokenized comparisons and independent logits stay outside the tree.
#include "core/preference_step.h"
#include "core/optimizer_step.h"
#include "core/training_checkpoint.h"
#include <cyxwiz/layers/normalization.h>
#include <cyxwiz/layers/transformer.h>
#include <cyxwiz/losses/classification.h>
#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/sequential.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace cyxwiz;
using Params = std::map<std::string, Tensor>;
using Ids = std::vector<int64_t>;
namespace fs = std::filesystem;
void Check(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

// NI exposes RMSNorm inside each block. Adapt the same backend layer for
// the final normalization, without replacing any training computations.
class FinalNorm final : public Module {
    RMSNormLayer norm_;

public:
    explicit FinalNorm(int width) : norm_(width) {}
    Tensor Forward(const Tensor& x) override { return norm_.Forward(x); }
    Tensor Backward(const Tensor& g) override { return norm_.Backward(g); }
    Params GetParameters() override { return {{"gamma", norm_.GetParameters().at("gamma")}}; }
    Params GetGradients() override { return {{"gamma", norm_.GetParameters().at("grad_gamma")}}; }
    void SetParameters(const Params& p) override { norm_.SetParameters(p); }
    bool HasParameters() const override { return true; }
    std::string GetName() const override { return "RMSNorm"; }
};

struct Decoder {
    int width, hidden, layers, heads, kv, vocab, context;
    std::unique_ptr<IExecutableModel> Make() const {
        auto m = std::make_shared<SequentialModel>();
        m->Add<EmbeddingModule>(vocab, width);
        TransformerBlockOptions opt;
        opt.norm_type = TransformerNormType::RMSNorm;
        opt.ffn_type = TransformerFeedForwardType::Gated;
        Check(TransformerFfnActivationFromName("silu", opt.ffn_activation), "SiLU");
        opt.position_encoding = TransformerPositionEncoding::Rope;
        opt.attention_bias = opt.ffn_bias = false;
        opt.num_kv_heads = kv;
        for (int i = 0; i < layers; ++i)
            m->Add<TransformerDecoderModule>(width, heads, hidden, 0.0f, true, 0.0f, opt);
        m->Add<FinalNorm>(width);
        m->Add<TiedOutputProjectionModule>(*static_cast<EmbeddingModule*>(m->GetModule(0)));
        return std::make_unique<SequentialExecutableModel>(m);
    }
};

struct Pair {
    Ids prompt, chosen, rejected;
};

Batch Windows(const Pair& pair, size_t context, int eos) {
    const auto& q = pair.prompt;
    Check(!q.empty() && !pair.chosen.empty() && !pair.rejected.empty(), "missing turn");
    const size_t n = q.size() + std::max(pair.chosen.size(), pair.rejected.size()) - 1;
    Check(n <= context && pair.chosen != pair.rejected, "invalid pair");
    Batch batch;
    batch.size = 1;
    auto side = [&](const Ids& answer, Tensor& input, Tensor& target) {
        Check(answer.size() >= 2 && answer.back() == eos, "missing answer or EOS");
        Ids data = q, labels(q.size() - 1, -100);
        data.insert(data.end(), answer.begin(), answer.end() - 1);
        labels.insert(labels.end(), answer.begin(), answer.end());
        data.resize(n, eos);
        labels.resize(n, -100);
        input = Tensor({1, n}, data.data(), DataType::Int64);
        target = Tensor({1, n}, labels.data(), DataType::Int64);
    };
    side(pair.chosen, batch.data, batch.labels);
    side(pair.rejected, batch.paired_data, batch.paired_labels);
    return batch;
}

void CheckMalformed(const Pair& valid, size_t context, int eos) {
    auto reject = [&](const Pair& pair, size_t limit) {
        try {
            (void)Windows(pair, limit, eos);
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("accepted malformed answer pair");
    };
    reject({valid.prompt, valid.chosen, {}}, context);
    reject({valid.prompt, valid.chosen, valid.chosen}, context);
    reject(valid, valid.prompt.size());
    auto missing_eos = valid;
    missing_eos.rejected.back() = eos == 0 ? 1 : 0;
    reject(missing_eos, context);
}

float Delta(const Tensor& a, const Tensor& b) {
    Check(a.Shape() == b.Shape(), "tensor shape changed");
    auto x = a.ReadData<float>();
    auto y = b.ReadData<float>();
    float diff = 0;
    for (size_t i = 0; i < a.NumElements(); ++i) {
        Check(std::isfinite(x[i]) && std::isfinite(y[i]), "nonfinite tensor");
        diff = std::max(diff, std::abs(x[i] - y[i]));
    }
    return diff;
}

void Equal(const Params& a, const Params& b) {
    Check(a.size() == b.size(), "parameter count changed");
    for (const auto& [name, p] : a) Check(Delta(p, b.at(name)) == 0, "changed: " + name);
}

void Supervise(IExecutableModel& model, Optimizer& optimizer, const Batch& batch) {
    model.SetTraining(true);
    const Tensor logits = model.Forward(batch.data);
    auto sums = SequenceTargetLogProbSums(logits, batch.labels);
    const float count = sums.counts.ReadData<float>()[0];
    Check(count > 0, "no response tokens");
    float factor = -1.0f / count;
    model.Backward(ScaledTokenLogProbGradient(logits, batch.labels, Tensor({1}, &factor, DataType::Float32)));
    auto gradients = model.GetGradients();
    ApplyOptimizerStep(model, optimizer, gradients, OptimizerStepSettings{});
}

constexpr float beta = 0.1f;
float Update(IExecutableModel& policy, IExecutableModel& reference, Optimizer& opt, const Batch& batch) {
    policy.SetTraining(true);
    auto r = RunPreferenceBatch(policy, reference, batch, beta, -100, true);
    const float loss = r.loss.ReadData<float>()[0];
    Check(std::isfinite(loss), "nonfinite preference loss");
    const auto p = policy.GetParameters();
    Check(r.gradients.size() == p.size(), "gradient coverage");
    for (const auto& [name, t] : p)
        Check(r.gradients.at(name).Shape() == t.Shape(), "gradient shape: " + name);
    ApplyOptimizerStep(policy, opt, r.gradients, OptimizerStepSettings{});
    return loss;
}

float Evaluate(IExecutableModel& policy, IExecutableModel& reference, const std::vector<Batch>& batches,
               const std::string& label, bool baseline = false) {
    policy.SetTraining(false);
    double sum = 0, margin = 0;
    size_t positive = 0;
    for (const auto& batch : batches) {
        auto r = RunPreferenceBatch(policy, reference, batch, beta, -100, false);
        const float m = r.margins.ReadData<float>()[0];
        const float loss = r.loss.ReadData<float>()[0];
        Check(std::isfinite(m) && std::isfinite(loss), "nonfinite score");
        if (baseline)
            Check(std::abs(m) < 1e-5f && std::abs(loss - std::log(2.0f)) < 1e-5f, "reference mismatch");
        margin += m;
        positive += m > 0;
        sum += loss;
    }
    const double count = static_cast<double>(batches.size());
    std::cout << label << " pairs=" << batches.size() << " loss=" << sum / count
              << " margin=" << margin / count << " improved=" << positive << std::endl;
    return static_cast<float>(sum / count);
}

void Save(const fs::path& folder, IExecutableModel& model, Optimizer& opt, int steps, bool resume) {
    TrainingCheckpointState s;
    s.identity.run_id = resume ? "preference-decoder" : "supervised-decoder";
    auto& r = s.runtime;
    r.completed_epoch = 1;
    r.optimizer_step_count = steps;
    r.plan.epochs = 2;
    r.plan.batch_size = 1;
    r.plan.optimizer = "SGD";
    r.plan.learning_rate = opt.GetLearningRate();
    r.plan.loss = resume ? "PreferencePairLoss" : "CrossEntropy";
    s.identity.loss_type = r.plan.loss;
    s.identity.optimizer_type = r.plan.optimizer;
    r.plan.loss_parameters["ignore_index"] = "-100";
    if (resume) r.plan.loss_parameters["beta"] = std::to_string(beta);
    std::string device;
    switch (af::getActiveBackend()) {
        case AF_BACKEND_CPU:
            device = "cpu";
            break;
        case AF_BACKEND_CUDA:
            device = "cuda";
            break;
        case AF_BACKEND_OPENCL:
            device = "opencl";
            break;
        case AF_BACKEND_ONEAPI:
            device = "oneapi";
            break;
        default:
            throw std::runtime_error("unknown backend");
    }
    r.plan.execution_device = device + ":" + std::to_string(af::getDevice());
    std::string error;
    if (!SaveTrainingCheckpoint(folder, resume ? CheckpointKind::Resume : CheckpointKind::Best, model, opt, s,
                                error))
        throw std::runtime_error("save: " + error);
}

void Generate(IExecutableModel& policy, const Pair& pair, int eos, const char* stage) {
    policy.SetTraining(false);
    auto ids = pair.prompt;
    std::cout << "generation " << stage;
    for (int i = 0; i < 12; ++i) {
        auto logits = policy.Forward(Tensor({1, ids.size()}, ids.data(), DataType::Int64));
        const auto v = logits.Shape().at(2);
        auto row = logits.ReadData<float>() + (ids.size() - 1) * v;
        auto choice = std::max_element(row, row + v) - row;
        std::cout << " " << choice;
        if (choice == eos) break;
        ids.push_back(choice);
    }
    std::cout << std::endl;
}

void ReadFloats(std::ifstream& in, std::vector<float>& values) {
    in.read(reinterpret_cast<char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float)));
    Check(in.good(), "truncated fixture");
    for (float v : values) Check(std::isfinite(v), "invalid fixture");
}

void Run(const fs::path& inputs, const fs::path& run) {
    std::ifstream info(inputs / "config.txt");
    std::ifstream weights(inputs / "weights.bin", std::ios::binary);
    Decoder d{};
    int eos = 0, ntrain = 0, ntest = 0;
    info >> d.width >> d.hidden >> d.layers >> d.heads >> d.kv >> d.vocab >> d.context >> eos >> ntrain >>
        ntest;
    Check(info && d.width > 0 && d.width <= 512 && d.hidden > 0 && d.hidden <= 2048 && d.layers > 0 &&
              d.layers <= 12 && d.heads > 0 && d.kv > 0 && d.width % d.heads == 0 && d.heads % d.kv == 0 &&
              d.vocab > 2 && d.vocab <= 65536 && d.context > 0 && d.context <= 2048 && eos >= 0 &&
              eos < d.vocab && ntrain >= 2 && ntest >= 1 && ntrain <= 256 && ntest <= 256,
          "fixture settings");
    // Bound allocations before constructing anything from the external fixture.
    const int64_t count_bound = static_cast<int64_t>(d.vocab) * d.width +
                                static_cast<int64_t>(d.layers) * d.width * (4 * d.width + 3 * d.hidden + 2) +
                                d.width;
    Check(count_bound <= 2000000 && static_cast<int64_t>(d.context) * d.vocab <= 2000000 &&
              static_cast<int64_t>(d.context) * d.context * d.heads <= 4000000 && d.width / d.heads % 2 == 0,
          "fixture exceeds small decoder limits");
    auto model = d.Make();
    auto params = model->GetParameters();
    size_t total = 0;
    for (auto& [key, t] : params) {
        std::string name;
        size_t count = 0;
        info >> name >> count;
        Check(info && name == key && count == t.NumElements(),
              "expected " + key + " (" + std::to_string(t.NumElements()) + "), got " + name);
        std::vector<float> values(count);
        ReadFloats(weights, values);
        t = Tensor(t.Shape(), values.data(), DataType::Float32);
        total += count;
    }
    model->SetParameters(params);
    Equal(params, model->GetParameters());
    std::cout << "parameters=" << total << " tensors=" << params.size() << std::endl;
    params.clear();
    std::vector<Batch> train, test;
    std::vector<Ids> prompts;
    Pair held;
    auto ids = [&]() {
        size_t len = 0;
        info >> len;
        Check(info && len > 0 && len <= static_cast<size_t>(d.context), "invalid length");
        Ids v(len);
        for (auto& id : v) {
            info >> id;
            Check(info && id >= 0 && id < d.vocab, "invalid token");
        }
        return v;
    };
    for (int i = 0; i < ntrain + ntest; ++i) {
        Pair p{ids(), ids(), ids()};
        Check(std::find(prompts.begin(), prompts.end(), p.prompt) == prompts.end(), "duplicate prompt");
        prompts.push_back(p.prompt);
        (i < ntrain ? train : test).push_back(Windows(p, d.context, eos));
        if (i == ntrain) held = p;
    }
    CheckMalformed(held, d.context, eos);
    const auto n = held.prompt.size();
    Check(n + 12 <= static_cast<size_t>(d.context), "generation exceeds context");
    std::vector<float> gold(n * d.vocab);
    ReadFloats(weights, gold);
    Check(weights.peek() == EOF, "unexpected fixture bytes");
    model->SetTraining(false);
    Tensor x({1, n}, held.prompt.data(), DataType::Int64);
    auto predicted = model->Forward(x);
    Tensor oracle({1, n, static_cast<size_t>(d.vocab)}, gold.data(), DataType::Float32);
    const float drift = Delta(oracle, predicted);
    std::cout << "oracle logits=" << gold.size() << " max_abs=" << drift << std::endl;
    Check(drift < 0.002f, "imported logits disagree with independent reference");
    for (auto& t : {test[0].data, test[0].paired_data}) {
        auto y = model->Forward(t);
        const auto* ptr = y.ReadData<float>();
        for (size_t j = 0; j < gold.size(); ++j) Check(std::abs(ptr[j] - gold[j]) < 0.002f, "causal leak");
    }
    Check(fs::create_directory(run), "supply a fresh output directory");
    SGDOptimizer sft(0.0001);
    auto pretrained = DeepCopyTensors(model->GetParameters());
    for (const auto& batch : train) Supervise(*model, sft, batch);
    for (const auto& [name, p] : model->GetParameters())
        Check(Delta(p, pretrained.at(name)) > 0, "missing supervised update: " + name);
    pretrained.clear();
    Save(run / "sft", *model, sft, ntrain, false);
    std::string error;
    auto checkpoint = OpenCheckpoint(run / "sft", error);
    auto ref = d.Make();
    if (!checkpoint || !checkpoint->LoadModel(*ref, error)) throw std::runtime_error("reference: " + error);
    ref->SetTraining(false);
    const auto frozen = DeepCopyTensors(ref->GetParameters());
    Equal(frozen, model->GetParameters());
    Generate(*model, held, eos, "sft");
    Evaluate(*model, *ref, train, "train before", true);
    float initial = Evaluate(*model, *ref, test, "held-out before", true);
    Check(std::abs(initial - std::log(2.0f)) < 1e-5f, "initial loss");
    // The probe is discarded. No probe optimizer state or policy update enters the multi-prompt run.
    constexpr double lr = 0.00005;
    SGDOptimizer probe(lr);
    for (int i = 0; i < 5; ++i) Update(*model, *ref, probe, train.front());
    Check(Evaluate(*model, *ref, {train.front()}, "single pair") < initial - 0.01f,
          "single pair did not improve");
    model = d.Make();
    if (!checkpoint->LoadModel(*model, error)) throw std::runtime_error(error);
    Equal(frozen, model->GetParameters());
    SGDOptimizer opt(lr, 0.5);
    for (const auto& batch : train) Update(*model, *ref, opt, batch);
    Check(Evaluate(*model, *ref, train, "train") < initial, "training loss did not fall");
    Evaluate(*model, *ref, test, "held-out after");
    Generate(*model, held, eos, "dpo");
    size_t changed = 0;
    for (const auto& [name, p] : model->GetParameters()) changed += Delta(p, frozen.at(name)) > 0;
    std::cout << "updated tensors=" << changed << "/" << frozen.size() << std::endl;
    Check(changed == frozen.size(), "incomplete update");
    Save(run / "dpo", *model, opt, ntrain, true);
    auto view = OpenCheckpoint(run / "dpo", error);
    auto resumed = d.Make();
    SGDOptimizer restored(lr, 0.5);
    TrainingCheckpointState state;
    if (!view || !view->LoadTrainingState(*resumed, restored, state, error))
        throw std::runtime_error("load resume: " + error);
    Equal(model->GetParameters(), resumed->GetParameters());
    Check(state.runtime.optimizer_step_count == ntrain, "wrong step");
    float expected = Update(*model, *ref, opt, train[0]);
    float actual = Update(*resumed, *ref, restored, train[0]);
    Check(expected == actual, "resumed loss changed");
    Equal(model->GetParameters(), resumed->GetParameters());
    Equal(frozen, ref->GetParameters());
    std::cout << "PASS frozen reference, checkpoint and next optimizer step" << std::endl;
}
}  // namespace

int main(int argc, char** argv) try {
    Check(argc == 3, "expected fixture directory and new output directory");
    Run(argv[1], argv[2]);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
