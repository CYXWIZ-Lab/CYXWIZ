// Opt-in graph/executor qualification on an externally tokenized causal decoder.
// See prepare_preference_decoder.py --graph. No network access or test model adapter.
#include "core/route_qualification_service.h"
#include "oracle/training_oracle_test.h"
#include "core/debug_run_paths.h"
#include "core/graph_compiler.h"
#include "core/model_builder.h"
#include "core/sequence_batcher.h"
#include "core/training_checkpoint.h"
#include "core/training_executor.h"
#include "core/graph_compiler_dataset_hooks.h"
#include <iterator>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace cyxwiz;
namespace fs = std::filesystem;
using Ids = std::vector<int64_t>;
using Args = std::map<std::string, std::string>;
using Node = gui::NodeType;
using Pin = gui::PinType;

void Require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Layout {
    int width, hidden, layers, heads, kv, vocab, context, eos;
    int train, other, validation, steps;
};

// Exercise the same compiler as Train. In particular no layer, loss or loader
// fields are filled into the resulting TrainingConfiguration by the test.
TrainingConfiguration Compile(const Layout& d, const fs::path& initial, bool preference,
                              bool resume = false) {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    auto add = [&](Node type, const std::string& name, const Args& params) {
        const int id = static_cast<int>(nodes.size()) + 1;
        auto& n = nodes.emplace_back();
        n.id = id;
        n.type = type;
        n.name = name;
        n.parameters.insert(params.begin(), params.end());
        return id;
    };
    auto pin = [&](int id, bool input, int port, Pin type, const std::string& name) {
        auto& n = nodes.at(id - 1);
        auto& p = (input ? n.inputs : n.outputs).emplace_back();
        p.id = id * 10 + port;
        p.type = type;
        p.name = name;
        p.is_input = input;
        p.is_required = input;
        return p.id;
    };
    auto link = [&](int from, int to) {
        auto& l = links.emplace_back();
        l.id = static_cast<int>(links.size());
        l.from_node = from / 10;
        l.from_pin = from;
        l.to_node = to / 10;
        l.to_pin = to;
    };
    using std::to_string;
    int data = add(Node::DataInput, "Token windows",
                   {{"dataset_name", "preference_windows"},
                    {"data_loaded", "true"},
                    {"file_category", "tabular"},
                    {"token_column", "token_ids"},
                    {"create_causal_lm_targets", "true"},
                    {"max_sequence_length", to_string(d.steps)}});
    int prev = pin(data, false, 1, Pin::Tensor, "Data");
    int labels = pin(data, false, 2, Pin::Labels, "Labels");
    auto layer = [&](Node type, const std::string& name, const Args& params) {
        int id = add(type, name, params);
        link(prev, pin(id, true, 1, Pin::Tensor, "Input"));
        prev = pin(id, false, 2, Pin::Tensor, "Output");
    };
    layer(Node::DataLoader, "Batches",
          {{"create_causal_lm_targets", "true"},
           {"batch_size", "7"},
           {"epochs", "1"},
           {"seed", "97"},
           {"model_seed", "52"},
           {"shuffle", "false"},
           {"drop_last", "false"},
           {"log_interval", "1"},
           {"initialize_from_checkpoint", resume ? "" : initial.string()}});
    layer(Node::Embedding, "Tokens",
          {{"num_embeddings", to_string(d.vocab)},
           {"embedding_dim", to_string(d.width)},
           {"padding_idx", "-1"}});
    for (int i = 0; i < d.layers; ++i)
        layer(Node::TransformerDecoder, "Block " + to_string(i + 1),
              {{"d_model", to_string(d.width)},
               {"num_heads", to_string(d.heads)},
               {"num_kv_heads", to_string(d.kv)},
               {"dim_feedforward", to_string(d.hidden)},
               {"dropout", "0"},
               {"ffn_dropout", "0"},
               {"norm_first", "true"},
               {"norm_type", "rms_norm"},
               {"ffn_type", "gated"},
               {"ffn_activation", "silu"},
               {"ffn_bias", "false"},
               {"position_encoding", "rope"},
               {"attention_bias", "false"}});
    layer(Node::LayerNorm, "Final norm",
          {{"norm_type", "rms_norm"}, {"normalized_shape", to_string(d.width)}, {"eps", "1e-5"}});
    layer(Node::TimeDistributed, "Tied projection",
          {{"units", to_string(d.vocab)}, {"tie_embedding", "true"}});
    auto out = add(Node::Output, "Logits", {{"num_classes", to_string(d.vocab)}});
    link(prev, pin(out, true, 1, Pin::Tensor, "Input"));
    Args settings{{"ignore_index", "-100"}, {"reduction", "mean"}};
    if (preference) {
        settings["beta"] = "0.1";
        // A fresh run names the reference. Resume must recover the same
        // verified weights even if the graph no longer supplies the path.
        if (!resume) settings["reference_checkpoint"] = initial.string();
    }
    auto loss = add(preference ? Node::PreferencePairLoss : Node::CrossEntropyLoss, "Loss", settings);
    link(prev, pin(loss, true, 1, Pin::Tensor, "Predictions"));
    link(labels, pin(loss, true, 2, Pin::Labels, "Targets"));
    auto optimizer = add(Node::SGD, "Optimizer",
                         {{"learning_rate", preference ? "0.00005" : "0.0001"}, {"momentum", "0.5"}});
    link(pin(optimizer, false, 1, Pin::Optimizer, "Optimizer"),
         pin(loss, true, 3, Pin::Optimizer, "Optimizer"));
    auto c = GraphCompiler().Compile(nodes, links);
    Require(c.is_valid, "compile: " + c.error_message);
    Require(c.layers.size() == static_cast<size_t>(d.layers + 3) && c.sequence_batch.enabled &&
                c.sequence_batch.create_causal_lm_targets &&
                c.sequence_batch.max_sequence_length == d.steps &&
                c.loss_type == (preference ? Node::PreferencePairLoss : Node::CrossEntropyLoss) &&
                c.initialize_from_checkpoint == (resume ? "" : initial.string()) &&
                c.optimizer_type == Node::SGD && c.sequence_batch.target_ignore_index == -100 &&
                c.batch_size == 7 && !c.drop_last && !c.shuffle && c.epochs == 1,
            "compiler lost graph settings");
    std::cout << "CHECK compiled layers=" << c.layers.size() << " preference=" << preference
              << " lr=" << c.learning_rate << std::endl;
    return c;
}

struct Fixture {
    Layout d{};
    std::vector<SequenceSample> rows;
    std::vector<std::string> vocabulary;
    explicit Fixture(const fs::path& inputs, const fs::path& seed) {
        std::ifstream info(inputs / "config.txt");
        std::ifstream binary(inputs / "weights.bin", std::ios::binary);
        info >> d.width >> d.hidden >> d.layers >> d.heads >> d.kv >> d.vocab >> d.context >> d.eos >>
            d.train >> d.other >> d.validation >> d.steps;
        Require(info && d.width > 0 && d.width <= 512 && d.hidden > 0 && d.hidden <= 2048 && d.layers > 0 &&
                    d.layers <= 12 && d.heads > 0 && d.kv > 0 && d.width % d.heads == 0 &&
                    d.heads % d.kv == 0 && (d.width / d.heads) % 2 == 0 && d.vocab >= 3 && d.vocab <= 65536 &&
                    d.context > 0 && d.context <= 2048 && d.eos > 0 && d.eos < d.vocab && d.train >= 16 &&
                    d.train <= 1024 && d.other > d.validation && d.other <= 1024 && d.validation > 0 &&
                    d.steps >= 2 && d.steps <= d.context &&
                    int64_t(d.vocab) * d.width +
                            int64_t(d.layers) * d.width * (4 * d.width + 3 * d.hidden + 2) + d.width <=
                        2000000 &&
                    int64_t(d.steps) * d.vocab <= 2000000 && int64_t(d.steps) * d.steps * d.heads <= 4000000,
                "fixture header");
        auto tokens = inputs / "vocabulary.json";
        Require(fs::file_size(tokens) < 8 * 1024 * 1024, "oversized vocabulary");
        vocabulary = nlohmann::json::parse(std::ifstream(tokens)).get<std::vector<std::string>>();
        Require(vocabulary.size() == static_cast<size_t>(d.vocab) &&
                    std::set<std::string>(vocabulary.begin(), vocabulary.end()).size() == vocabulary.size(),
                "vocabulary mismatch");
        auto config = Compile(d, {}, false);
        auto built = BuildExecutableFromConfig(config);
        Require(built.ok() && built.optimizer, "decoder build: " + built.error_message);
        auto& model = *built.model;
        auto values = [&](size_t n) {
            std::vector<float> v(n);
            binary.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
            Require(binary && std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); }),
                    "invalid weights or logits");
            return v;
        };
        auto params = model.GetParameters();
        for (auto& [name, t] : params) {
            std::string key;
            size_t n = 0;
            info >> key >> n;
            Require(info && key == name && n == t.NumElements(),
                    "weight mismatch: expected " + name + ", got " + key);
            auto v = values(n);
            t = Tensor(t.Shape(), v.data(), DataType::Float32);
        }
        model.SetParameters(params);
        model.SetTraining(false);
        std::set<Ids> prompts;
        auto read = [&]() {
            size_t n = 0;
            info >> n;
            Require(info && n > 0 && n <= static_cast<size_t>(d.steps), "invalid sequence length");
            Ids ids(n);
            for (auto& id : ids) {
                info >> id;
                Require(info && id > 0 && id < d.vocab, "out of vocabulary or padding in input");
            }
            return ids;
        };
        Ids probe;
        for (int i = 0; i < d.train + d.other; ++i) {
            auto q = read(), a = read(), b = read();
            Require(prompts.insert(q).second, "duplicate prompt across the fixture");
            Require(a != b && a.size() >= 2 && b.size() >= 2 && a.back() == d.eos && b.back() == d.eos &&
                        q.size() + std::max(a.size(), b.size()) <= static_cast<size_t>(d.steps),
                    "invalid pair");
            if (i == d.train) probe = q;
            auto& row = rows.emplace_back();
            row.row = i;
            auto side = [&](const Ids& answer, Ids& ids, std::vector<uint8_t>& mask) {
                ids = q;
                ids.insert(ids.end(), answer.begin(), answer.end());
                mask.assign(q.size() - 1, 0);
                mask.insert(mask.end(), answer.size(), 1);
            };
            side(a, row.word_ids, row.target_mask);
            side(b, row.rejected_word_ids, row.rejected_target_mask);
        }
        const auto gold = values(probe.size() * d.vocab);
        Require(binary.peek() == EOF && (info >> std::ws).eof(), "unexpected fixture data");
        auto y = model.Forward(Tensor({1, probe.size()}, probe.data(), DataType::Int64));
        Require(y.Shape() == std::vector<size_t>({1, probe.size(), static_cast<size_t>(d.vocab)}),
                "unexpected logits");
        auto p = y.ReadData<float>();
        float drift = 0;
        for (size_t i = 0; i < gold.size(); ++i) {
            Require(std::isfinite(p[i]), "nonfinite decoder");
            drift = std::max(drift, std::abs(p[i] - gold[i]));
        }
        std::cout << "CHECK oracle max_abs=" << drift << " tensors=" << params.size() << std::endl;
        Require(drift < 0.002f, "compiled model does not reproduce pretrained logits");
        TrainingCheckpointState state;
        state.identity.run_id = "pretrained";
        std::string error;
        if (!SaveTrainingCheckpoint(seed, CheckpointKind::Best, model, *built.optimizer, state, error))
            throw std::runtime_error(error);
    }
    RunBatchers Batches(const TrainingConfiguration& c, bool preference) const {
        SequenceBatcherConfig cfg;
        cfg.create_causal_lm_targets = c.sequence_batch.create_causal_lm_targets;
        cfg.target_ignore_index = c.sequence_batch.target_ignore_index;
        cfg.max_sequence_length = c.sequence_batch.max_sequence_length;
        cfg.batch_size = c.batch_size;
        cfg.shuffle = c.shuffle;
        cfg.drop_last = c.drop_last;
        cfg.seed = static_cast<uint32_t>(c.dataloader_seed);
        auto samples = rows;
        for (size_t i = 0; i < samples.size(); ++i) {
            if (!preference) {
                samples[i].rejected_word_ids.clear();
                samples[i].rejected_target_mask.clear();
            }
            if (i < static_cast<size_t>(d.train))
                cfg.train_indices.push_back(i);
            else if (i < static_cast<size_t>(d.train + d.validation))
                cfg.val_indices.push_back(i);
            else if (preference)
                cfg.test_indices.push_back(i);
        }
        return RunBatchers::Sequence(std::make_unique<SequenceBatcher>(std::move(samples), std::move(cfg)),
                                     vocabulary);
    }
};

struct Outcome {
    fs::path checkpoint;
    TrainingMetrics metrics;
};

Outcome Train(const Fixture& f, const fs::path& folder, const fs::path& initial, bool preference,
              bool interrupt = false, const fs::path& resume = {}) {
    auto config = Compile(f.d, initial, preference, !resume.empty());
    auto batches = f.Batches(config, preference);
    TrainingExecutor executor(config, std::move(batches));
    executor.SetRunFolder(folder);
    RunIdentity identity;
    identity.run_id = folder.filename().string();
    executor.EnableResumeCheckpoints(identity, 3);
    if (!resume.empty()) executor.SetResumeFrom(resume);
    executor.Train(config.epochs, config.batch_size, [&](int, int batch, int total, float, float) {
        if (interrupt && batch == std::min(3, total - 1)) executor.StopWithCheckpoint();
    });
    const auto m = executor.GetMetrics();
    auto name = folder.filename().string();
    std::cout << "RESULT " << name << " status=" << m.terminal_status << " updates=" << m.optimizer_step_count
              << " samples=" << m.train_sample_count << "," << m.val_sample_count << ","
              << m.test_sample_count << " loss=" << m.train_loss << "," << m.val_loss << "," << m.test_loss
              << " margin=" << m.train_margin << "," << m.val_margin << "," << m.test_margin
              << " positive=" << m.train_reward_accuracy << "," << m.val_reward_accuracy << ","
              << m.test_reward_accuracy << std::endl;
    Require(m.terminal_status == (interrupt ? "cancelled" : "completed"), name + ": " + m.terminal_reason);
    const auto latest = FindRunCheckpoint(folder, RunCheckpoint::LatestResume);
    Require(latest.has_value(), name + ": missing checkpoint");
    const int expected = (f.d.train + config.batch_size - 1) / config.batch_size;
    {
        std::string error;
        const auto view = OpenCheckpoint(*latest, error);
        Require(view.has_value(), "checkpoint: " + error);
        const std::string expected_loss = preference ? "PreferencePairLoss" : "CrossEntropy";
        Require(view->Runtime().plan.loss == expected_loss && view->Identity().loss_type == expected_loss,
                "checkpoint names the wrong training loss");
        if (preference) {
            const auto reference = OpenCheckpoint(initial, error);
            const auto& params = view->Runtime().plan.loss_parameters;
            Require(reference && !reference->ModelPayloadDigest().empty() &&
                        params.at("reference_model_sha256") == reference->ModelPayloadDigest() &&
                        params.at("reference_checkpoint") == initial.string(),
                    "the checkpoint must preserve its frozen reference");
        }
    }
    if (interrupt)
        Require(m.optimizer_step_count == std::min(3, expected - 1), "did not interrupt mid-epoch");
    else {
        Require(m.train_sample_count == static_cast<size_t>(f.d.train) &&
                    m.val_sample_count == static_cast<size_t>(f.d.validation) &&
                    m.test_sample_count == static_cast<size_t>(preference ? f.d.other - f.d.validation : 0),
                "split counts");
        Require(m.optimizer_step_count == expected, "unexpected optimizer count");
        Require(std::isfinite(m.train_loss) && std::isfinite(m.val_loss), "nonfinite training metric");
        if (preference) {
            Require(m.margin_history.size() == 1 && m.val_margin_history.size() == 1 &&
                        m.reward_accuracy_history.size() == 1 && m.val_reward_accuracy_history.size() == 1 &&
                        m.preference_metrics && m.has_test_metrics && std::isfinite(m.test_loss) &&
                        std::isfinite(m.test_margin) && std::isfinite(m.test_reward_accuracy),
                    "missing preference metrics");
        }
    }
    return {*latest, m};
}

bool SamePayload(const fs::path& a, const fs::path& b, const fs::path& part) {
    std::ifstream left(a / part, std::ios::binary), right(b / part, std::ios::binary);
    Require(
        left && right && fs::file_size(a / part) > 0 && fs::file_size(a / part) == fs::file_size(b / part),
        "payload size: " + part.string());
    using It = std::istreambuf_iterator<char>;
    return std::equal(It(left), It(), It(right), It());
}

void Run(const fs::path& inputs, const fs::path& work) {
    Require(fs::create_directory(work), "provide a new run directory");
    const ScopedDebugRunRootOverrideForTesting debug_root(work / "debug_runs");
    GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string& name) { return name == "preference_windows"; };
    SetGraphCompilerDatasetHooks(std::move(hooks));
    const auto seed = work / "pretrained";
    const Fixture f(inputs, seed);
    const auto sft = Train(f, work / "sft", seed, false);
    const auto reference = sft.checkpoint;
    const auto full = Train(f, work / "straight", reference, true);
    const auto partial = Train(f, work / "split", reference, true, true);
    const auto continued = Train(f, work / "split", reference, true, false, partial.checkpoint);
    const fs::path weights = "model/parameters.bin";
    const auto best_sft = FindRunCheckpoint(work / "sft", RunCheckpoint::Best);
    Require(best_sft && SamePayload(*best_sft, reference, weights),
            "SFT reference differs from its saved copy");
    Require(!SamePayload(seed, reference, weights), "SFT made no update");
    Require(!SamePayload(reference, full.checkpoint, weights), "DPO made no update");
    Require(SamePayload(full.checkpoint, continued.checkpoint, weights), "resumed weights differ");
    Require(SamePayload(full.checkpoint, continued.checkpoint, "optimizer/state.bin"),
            "resumed optimizer differs");
    const auto& x = full.metrics;
    const auto& y = continued.metrics;
    Require(x.loss_history == y.loss_history && x.val_loss_history == y.val_loss_history &&
                x.margin_history == y.margin_history && x.val_margin_history == y.val_margin_history &&
                x.reward_accuracy_history == y.reward_accuracy_history &&
                x.val_reward_accuracy_history == y.val_reward_accuracy_history &&
                x.test_loss == y.test_loss && x.test_margin == y.test_margin &&
                x.test_reward_accuracy == y.test_reward_accuracy,
            "resumed metrics differ");
    std::string error;
    if (!OpenCheckpoint(reference, error)) throw std::runtime_error("reference: " + error);
    const auto device_error = cyxwiz::test::TrainingDeviceProblem();
    Require(device_error.empty(), device_error);
    std::cout << "PASS graph, executor, interrupted continuation and evaluation" << std::endl;
}
}  // namespace

int main(int argc, char** argv) try {
    Require(argc == 3, "usage: test_preference_graph FIXTURE NEW_RUN_DIRECTORY");
    // PinTrainingDevice installs synthetic qualification evidence. Unlike the
    // editor, this would let an unverified oneAPI JIT abort the host at the
    // first Philox draw. Exercise the real probe before installing the fixture.
    const auto requested = cyxwiz::test::TrainingTestDevice();
    if (requested.type == cyxwiz::DeviceType::ONEAPI) {
#ifdef CYXWIZ_PREFERENCE_ROUTE_PROBE
        cyxwiz::RouteProbeInvocation probe;
        probe.executable = CYXWIZ_PREFERENCE_ROUTE_PROBE;
        probe.type = requested.type;
        probe.device_id = requested.id;
        probe.operation = "randu,randu_scaled";
        probe.timeout = std::chrono::seconds(90);
        const auto result = cyxwiz::RunIsolatedRouteProbe(probe, {});
        if (result.status != cyxwiz::RouteProbeStatus::Passed)
            throw std::runtime_error("oneAPI random initialization failed on device " +
                                     std::to_string(requested.id) + " in the isolated route probe at " +
                                     result.last_probe_stage + " (exit " + std::to_string(result.exit_code) +
                                     "). " + result.infrastructure_error +
                                     " Verify this device in Preferences before training.");
#else
        throw std::runtime_error("oneAPI training requires the isolated route probe in this build");
#endif
    }
    if (!cyxwiz::test::BeginTrainingOracleTest("test_preference_graph")) return 1;
    Run(std::filesystem::absolute(argv[1]), std::filesystem::absolute(argv[2]));
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << std::endl;
    return 1;
}
