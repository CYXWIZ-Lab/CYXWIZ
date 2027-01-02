#include "../src/core/data_parts.h"
#include "../src/core/graph_executable_model.h"
#include "../src/core/backward_history.h"
#include "../src/core/studio_recording.h"
#include "../src/core/studio_health.h"
#include "../src/core/studio_live_pins.h"
#include "../src/core/studio_pin_presentation.h"
#include "../src/core/debug_run_paths.h"
#include <chrono>
#include "../src/core/layer_capture.h"
#include "../src/core/model_builder.h"
#include "../src/core/training_pass.h"

#include <cyxwiz/memory_manager.h>
#include <cyxwiz/tensor.h>

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <arrayfire.h>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void CheckNear(float actual, float expected, float tolerance, const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        std::cerr << "FAIL: " << message
                  << " actual=" << actual
                  << " expected=" << expected
                  << "\n";
        std::exit(1);
    }
}

cyxwiz::Tensor MakeTensor(const std::vector<float>& values) {
    return cyxwiz::Tensor({1, values.size()},
                          values.data(),
                          cyxwiz::DataType::Float32);
}

cyxwiz::Tensor MakeVector(const std::vector<float>& values) {
    return cyxwiz::Tensor({values.size()},
                          values.data(),
                          cyxwiz::DataType::Float32);
}

cyxwiz::Tensor MakeMatrix(size_t rows, size_t cols, const std::vector<float>& values) {
    Check(values.size() == rows * cols, "MakeMatrix value count must match shape");
    return cyxwiz::Tensor({rows, cols},
                          values.data(),
                          cyxwiz::DataType::Float32);
}

cyxwiz::CompiledLayer TensorAbsLayer() {
    cyxwiz::CompiledLayer layer;
    layer.type = gui::NodeType::TensorAbs;
    layer.node_id = 2;
    layer.name = "Tensor Abs";
    layer.input_shape = {3};
    layer.output_shape = {3};
    return layer;
}

cyxwiz::CompiledLayer TensorPowLayer() {
    cyxwiz::CompiledLayer layer;
    layer.type = gui::NodeType::TensorPow;
    layer.node_id = 3;
    layer.name = "Tensor Pow";
    layer.parameters["exponent"] = "2";
    layer.input_shape = {3};
    layer.output_shape = {3};
    return layer;
}

cyxwiz::CompiledGraphNode PlanNode(gui::NodeType type, int id, const std::string& name) {
    cyxwiz::CompiledGraphNode node;
    node.type = type;
    node.node_id = id;
    node.name = name;
    return node;
}

cyxwiz::CompiledGraphNode PlanNode(gui::NodeType type,
                                   int id,
                                   const std::string& name,
                                   std::map<std::string, std::string> parameters) {
    cyxwiz::CompiledGraphNode node = PlanNode(type, id, name);
    node.parameters = std::move(parameters);
    return node;
}

cyxwiz::CompiledGraphEdge PlanEdge(int from_node,
                                   int from_pin,
                                   int to_node,
                                   int to_pin) {
    cyxwiz::CompiledGraphEdge edge;
    edge.from_node_id = from_node;
    edge.from_pin_id = from_pin;
    edge.to_node_id = to_node;
    edge.to_pin_id = to_pin;
    return edge;
}

cyxwiz::CompiledGraphPlan LinearPlan() {
    cyxwiz::CompiledGraphPlan plan;
    plan.available = true;
    plan.data_node_id = 1;
    plan.data_pin_id = 101;
    plan.label_pin_id = 102;
    plan.heads = {{4, 401, 402, 403}};
    plan.optimizer_node_id = 5;
    plan.nodes = {
        PlanNode(gui::NodeType::DataInput, 1, "Data"),
        PlanNode(gui::NodeType::TensorAbs, 2, "Tensor Abs"),
        PlanNode(gui::NodeType::TensorPow, 3, "Tensor Pow"),
        PlanNode(gui::NodeType::MSELoss, 4, "Loss"),
        PlanNode(gui::NodeType::SGD, 5, "SGD"),
    };
    plan.edges = {
        PlanEdge(1, 101, 2, 201),
        PlanEdge(2, 202, 3, 301),
        PlanEdge(3, 302, 4, 401),
        PlanEdge(1, 102, 4, 402),
        PlanEdge(4, 403, 5, 501),
    };
    return plan;
}

cyxwiz::CompiledGraphPlan MergePlan(gui::NodeType merge_type) {
    cyxwiz::CompiledGraphPlan plan;
    plan.available = true;
    plan.data_node_id = 1;
    plan.data_pin_id = 101;
    plan.label_pin_id = 102;
    plan.heads = {{4, 401, 402, 403}};
    plan.optimizer_node_id = 5;
    plan.nodes = {
        PlanNode(gui::NodeType::DataInput, 1, "Data"),
        merge_type == gui::NodeType::Concatenate
            ? PlanNode(merge_type, 2, "Merge", {{"dim", "1"}})
            : merge_type == gui::NodeType::TensorCompare
                ? PlanNode(merge_type, 2, "Merge", {{"op", "=="}})
            : merge_type == gui::NodeType::TensorLogicalMask
                ? PlanNode(merge_type, 2, "Merge", {{"op", "and"}})
            : PlanNode(merge_type, 2, "Merge"),
        PlanNode(gui::NodeType::MSELoss, 4, "Loss"),
        PlanNode(gui::NodeType::SGD, 5, "SGD"),
    };
    plan.edges = {
        PlanEdge(1, 101, 2, 201),
        PlanEdge(1, 101, 2, 202),
        PlanEdge(2, 203, 4, 401),
        PlanEdge(1, 102, 4, 402),
        PlanEdge(4, 403, 5, 501),
    };
    return plan;
}

cyxwiz::CompiledGraphPlan IndependentMergePlan(gui::NodeType merge_type) {
    cyxwiz::CompiledGraphPlan plan;
    plan.available = true;
    plan.data_node_id = 1;
    plan.data_pin_id = 101;
    plan.label_pin_id = 102;
    plan.heads = {{4, 401, 402, 403}};
    plan.optimizer_node_id = 5;
    plan.nodes = {
        PlanNode(gui::NodeType::DataInput, 1, "Data"),
        PlanNode(gui::NodeType::TensorAbs, 2, "Tensor Abs"),
        PlanNode(gui::NodeType::TensorPow, 3, "Tensor Pow", {{"exponent", "2"}}),
        merge_type == gui::NodeType::Concatenate
            ? PlanNode(merge_type, 6, "Merge", {{"dim", "1"}})
            : PlanNode(merge_type, 6, "Merge"),
        PlanNode(gui::NodeType::MSELoss, 4, "Loss"),
        PlanNode(gui::NodeType::SGD, 5, "SGD"),
    };
    plan.edges = {
        PlanEdge(1, 101, 2, 201),
        PlanEdge(1, 101, 3, 301),
        PlanEdge(2, 202, 6, 601),
        PlanEdge(3, 302, 6, 602),
        PlanEdge(6, 603, 4, 401),
        PlanEdge(1, 102, 4, 402),
        PlanEdge(4, 403, 5, 501),
    };
    return plan;
}

cyxwiz::CompiledGraphPlan DotPlan() {
    cyxwiz::CompiledGraphPlan plan;
    plan.available = true;
    plan.data_node_id = 1;
    plan.data_pin_id = 101;
    plan.label_pin_id = 102;
    plan.heads = {{4, 401, 402, 403}};
    plan.optimizer_node_id = 5;
    plan.nodes = {
        PlanNode(gui::NodeType::DataInput, 1, "Data"),
        PlanNode(gui::NodeType::TensorDot, 2, "Dot"),
        PlanNode(gui::NodeType::MSELoss, 4, "Loss"),
        PlanNode(gui::NodeType::SGD, 5, "SGD"),
    };
    plan.edges = {
        PlanEdge(1, 101, 2, 201),
        PlanEdge(1, 101, 2, 202),
        PlanEdge(2, 203, 4, 401),
        PlanEdge(1, 102, 4, 402),
        PlanEdge(4, 403, 5, 501),
    };
    return plan;
}

cyxwiz::TrainingConfiguration LinearConfig() {
    cyxwiz::TrainingConfiguration config;
    config.input_size = 3;
    config.output_size = 3;
    config.input_shape = {3};
    config.layers.push_back(TensorAbsLayer());
    config.layers.push_back(TensorPowLayer());
    config.loss_type = gui::NodeType::MSELoss;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.01f;
    config.graph_plan = LinearPlan();
    return config;
}

cyxwiz::TrainingConfiguration MergeConfig(gui::NodeType merge_type) {
    cyxwiz::TrainingConfiguration config;
    config.input_size = 3;
    config.output_size = 3;
    config.input_shape = {3};
    config.loss_type = gui::NodeType::MSELoss;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.01f;
    config.graph_plan = MergePlan(merge_type);
    config.graph_op_node_ids = {2};
    return config;
}

cyxwiz::TrainingConfiguration IndependentMergeConfig(gui::NodeType merge_type) {
    cyxwiz::TrainingConfiguration config;
    config.input_size = 3;
    config.output_size = merge_type == gui::NodeType::Concatenate ? 6 : 3;
    config.input_shape = {3};
    config.layers.push_back(TensorAbsLayer());
    config.layers.push_back(TensorPowLayer());
    config.loss_type = gui::NodeType::MSELoss;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.01f;
    config.graph_plan = IndependentMergePlan(merge_type);
    config.graph_op_node_ids = {6};
    return config;
}

cyxwiz::TrainingConfiguration DotConfig() {
    cyxwiz::TrainingConfiguration config;
    config.input_size = 3;
    config.output_size = 1;
    config.input_shape = {3};
    config.loss_type = gui::NodeType::MSELoss;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.01f;
    config.graph_plan = DotPlan();
    config.graph_op_node_ids = {2};
    return config;
}

void CheckTensorNear(const cyxwiz::Tensor& actual,
                     const cyxwiz::Tensor& expected,
                     const std::string& message);

void CheckMergeOp(gui::NodeType merge_type,
                  const std::vector<float>& expected_output,
                  const std::vector<float>& expected_data_grad,
                  const std::string& name) {
    cyxwiz::BuiltExecutableModel built =
        cyxwiz::BuildExecutableFromConfig(MergeConfig(merge_type));
    Check(built.ok(), name + " graph executable should build through executable config");
    auto* graph =
        dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr, name + " executable builder should return GraphExecutableModel");
    Check(graph->GraphOpNodeIds() == std::vector<int>({2}),
          name + " should preserve graph op node ids");

    cyxwiz::Tensor output = graph->Forward(MakeTensor({2.0f, 3.0f, 4.0f}));
    for (size_t col = 0; col < expected_output.size(); ++col) {
        CheckNear(output.At(0, col), expected_output[col], 1e-4f,
                  name + " forward");
    }

    const cyxwiz::Tensor* cached = graph->FindCachedTensor(2, 203);
    Check(cached != nullptr, name + " should cache merge output");
    CheckTensorNear(*cached, output, name + " cached output should match");

    cyxwiz::Tensor backward = graph->Backward(cyxwiz::Tensor::Ones({1, 3}));
    for (size_t col = 0; col < expected_data_grad.size(); ++col) {
        CheckNear(backward.At(0, col), expected_data_grad[col], 1e-4f,
                  name + " backward");
    }
}

void CheckRepeatedDecoderCapture() {
    auto config = LinearConfig();
    config.input_size = config.output_size = 4;
    config.input_shape = {3, 4};
    cyxwiz::CompiledLayer decoder;
    decoder.node_id = 2;
    decoder.name = "Cyx Transformer Decoder";
    decoder.type = gui::NodeType::CyxTransformerDecoder;
    decoder.input_shape = decoder.output_shape = config.input_shape;
    decoder.parameters = {{"d_model", "4"}, {"num_heads", "2"}, {"dim_feedforward", "8"},
                          {"dropout", "0"}, {"ffn_dropout", "0"}, {"repeat", "3"}, {"step_signal", "none"}};
    config.layers = {decoder};
    auto& plan = config.graph_plan;
    plan.nodes[1] = PlanNode(decoder.type, decoder.node_id, decoder.name);
    plan.nodes.erase(plan.nodes.begin() + 2);
    plan.edges = {PlanEdge(1, 101, 2, 201), PlanEdge(2, 202, 4, 401),
                  PlanEdge(1, 102, 4, 402), PlanEdge(4, 403, 5, 501)};
    auto repeated = cyxwiz::BuildExecutableFromConfig(config);
    Check(repeated.ok(), "build repeated decoder: " + repeated.error_message);
    config.layers.front().parameters["repeat"] = "1";
    auto single = cyxwiz::BuildExecutableFromConfig(config);
    Check(single.ok(), "build one-pass decoder: " + single.error_message);
    single.model->SetParameters(repeated.model->GetParameters());
    single.model->SetTraining(false);
    repeated.model->SetTraining(true);

    const float values[] = {1, 0, -1, 2, 0, 2, 3, -1, 1, -2, 0, 1};
    const cyxwiz::Tensor input({1, 3, 4}, values, cyxwiz::DataType::Float32);
    auto expected = input;
    for (int pass = 0; pass < 3; ++pass) expected = single.model->Forward(expected);

    // Shared passes are internal to one computation on the canvas.
    cyxwiz::LayerCapture capture({}, repeated.module_provenance);
    auto output = capture.Forward(*repeated.model, input);
    repeated.model->Backward(input);
    capture.RecordModuleTensors(*repeated.model);
    Check(capture.Layers().size() == 1, "one captured decoder for three internal passes");
    const auto& layer = capture.Layers().front();
    using Role = cyxwiz::CapturedTensorRole;
    const auto* result = layer.Find(Role::Output);
    Check(layer.node_id == decoder.node_id && layer.Find(Role::Input) && result &&
          layer.Find(Role::Parameter) && layer.Find(Role::Gradient), "decoder boundaries, weights and gradients");
    Check(output.Shape() == input.Shape() && result->tensor.Shape() == input.Shape() &&
          expected.Shape() == input.Shape(), "decoder preserves the sequence shape");
    const float* actual = result->tensor.ReadData<float>();
    const float* reference = expected.ReadData<float>();
    for (size_t i = 0; i < 12; ++i) {
        Check(std::isfinite(actual[i]) && std::isfinite(reference[i]), "finite decoder output");
        CheckNear(actual[i], reference[i], 1e-4f, "captured output follows three shared passes");
    }
}

void CheckSharedAttentionPins() {
    using namespace cyxwiz;
    TrainingConfiguration cfg;
    cfg.multi_input_layer_node_ids = {2};
    cfg.layers.resize(1);
    cfg.layers.front().node_id = 2;
    auto& plan = cfg.graph_plan;
    plan = MergePlan(gui::NodeType::CrossAttention);
    auto& attention = plan.nodes[1];
    attention.input_pin_ids = {201, 202, 204};
    plan.edges.push_back(PlanEdge(1, 101, 2, 204));
    auto layers = std::make_unique<SequentialModel>();
    layers->Add<CrossAttentionModule>(4, 2, 0.f, true);
    layers->GetModule(0)->Freeze();
    GraphExecutableModel graph(std::move(layers), plan, {2});
    LiveMarker marker;
    marker.graph.nodes = {{2, int(gui::NodeType::CrossAttention), "Attention",
                           {{0,201,0},{0,202,0},{0,204,0},{1,203,0}}}};
    marker.graph.nodes[0].pin_names = {{201,"Query"}, {202,"Key"}, {204,"Value"}};
    marker.watches = studio_pins::Targets(cfg, marker.graph);
    Check(marker.watches.size() == 5 && marker.watches[3].pin == 202 &&
          studio_pins::Title(marker.graph, marker.watches[3]).find("Key") != std::string::npos,
          "shared attention pin order and names");
    StudioLiveDebug live(marker);
    live.Bind("frozen-attention", {{0,0,2,"Attention",gui::NodeType::CrossAttention}}, &cfg);
    const float data[] = {1,2,3,4, 2,1,0,1, 3,1,4,-1};
    const Tensor x({1,3,4}, data);
    const auto dy = Tensor::Ones({1,3,4});
    graph.Forward(x);
    const auto expected = graph.Backward(dy);
    live.BeginBatch(0,1,false);
    {
        LivePinScope scope(graph, live, 1, 1);
        graph.Forward(x);
        live.EndPass();
        const auto dx = graph.Backward(dy);
        live.EndPass(true);
        Check(af::max<float>(af::abs(dx.GetRowMajorFlatArray() - expected.GetRowMajorFlatArray())) < 1e-5f &&
              af::max<float>(af::abs(dx.GetRowMajorFlatArray())) > 0.f, "nonzero frozen return agrees with baseline");
    }
    const auto result = live.Read();
    for (const auto& p : result.pins)
        Check(p.status == PinStatus::NoMatch && p.call == 1, "all shared-source pins observed independently");
    std::cout << "Frozen cross attention, Query, Key, Value and baseline gradient passed\n";
}

void CheckLivePinRoutes(bool profile) {
    using namespace cyxwiz;
    TrainingConfiguration cfg;
    auto& plan = cfg.graph_plan;
    plan = MergePlan(gui::NodeType::Add);
    auto split = PlanNode(gui::NodeType::Split, 6, "Split", {{"dim", "1"}, {"split_size", "1"}});
    split.output_pin_ids = {612, 611};
    auto unused = split;
    unused.node_id = 7;
    unused.output_pin_ids = {712, 711};
    plan.nodes.insert(plan.nodes.begin()+1, {split, unused});
    plan.edges[0] = PlanEdge(6, 612, 2, 201);
    plan.edges[1] = PlanEdge(6, 612, 2, 202);
    plan.edges.push_back(PlanEdge(1, 101, 6, 610));
    plan.edges.push_back(PlanEdge(6, 611, 7, 710));
    cfg.graph_op_node_ids = {6, 7, 2};
    GraphExecutableModel graph(std::make_unique<SequentialModel>(), plan, {}, cfg.graph_op_node_ids);
    LiveMarker marker;
    marker.graph.project = "routing";
    marker.graph.revision = 7;
    marker.graph.nodes = {
        {6, int(gui::NodeType::Split), "Split", {{0,610,1},{1,612,1},{1,611,1}}},
        {7, int(gui::NodeType::Split), "Unused", {{0,710,1},{1,712,1},{1,711,1}}},
        {2, int(gui::NodeType::Add), "Add", {{0,201,1},{0,202,1},{1,203,1}}}
    };
    marker.graph.nodes[0].pin_names[612] = "First";
    const auto targets = studio_pins::Targets(cfg, marker.graph);
    Check(targets.size() == 14 && targets[0].pin == 612 && targets[2].pin == 611,
          "ordered outputs, both arrival and return targets");
    marker.watches = {{6,kGraphWatch,false,{2},611}, {6,kGraphWatch,true,{2},611},
                      {7,kGraphWatch,true,{2},712}, {2,kGraphWatch,true,{2},202,true},
                      {6,kGraphWatch,true,{2},610,true}, {6,kGraphWatch,true,{2},612},
                      {2,kGraphWatch,true,{2},202,true,2}};
    auto edited = StudioRecording::Decode(marker.graph.Encode());
    Check(edited.Find(6) && edited.Find(6)->pin_names.at(612) == "First", "round trip pin name");
    ++edited.revision;
    Check(!MatchStudioGraph(marker.graph, edited, 6).allowed &&
          studio_pins::Rebound(marker, edited, targets).has_value(), "edited requires explicit compatible rebind");
    edited.project = "other";
    Check(!studio_pins::Rebound(marker, edited, targets), "project boundary");
    edited.project = marker.graph.project;
    edited.nodes[0].pins.pop_back();
    Check(!studio_pins::Rebound(marker, edited, targets), "removed pin blocks rebind");
    StudioLiveDebug live(marker);
    live.Bind("graph", {}, &cfg);
    Check(live.Armed() && live.PinMode(), "graph ops bind without modules");
    const auto x = MakeTensor({3, 5, 7});
    const auto nonzero = MakeTensor({3});
    const auto zero = MakeTensor({0});
    for (int i = 0; i < 2; ++i) {
        live.BeginBatch(i, 1, false);
        {
            LivePinScope scope(graph, live, 1, i+1);
            CheckTensorNear(graph.Forward(x), MakeTensor({6}), "shared input added twice");
            live.EndPass();
            const auto gradient = graph.Backward(i ? zero : nonzero);
            live.EndPass(true);
            CheckTensorNear(gradient, MakeTensor({i ? 0.f : 6.f, 0, 0}), "observed sum preserves true math");
        }
        const auto view = live.Read();
        Check(!graph.History() && !view.paused && view.calls.empty(), "restore observers");
        Check(view.pins[0].status == PinStatus::NoMatch && view.pins[1].status == PinStatus::ZeroFill &&
              view.pins[2].status == PinStatus::Skipped && view.pins[3].status == PinStatus::NoMatch &&
              view.pins[4].status == PinStatus::NoMatch && view.pins[5].status == PinStatus::NoMatch &&
              view.pins[6].status == PinStatus::Unobserved, "distinguish observed zero, fill, skipped and missing call");
    }
    {
        // Monitor the first Split output under the live pin observer. Its two
        // downstream edges both contribute to the same incoming derivative.
        health::History plan_health;
        plan_health.revision = marker.graph.revision;
        for (const auto kind : {health::Kind::Shift, health::Kind::Gradient}) {
            auto& series = plan_health.streams.emplace_back();
            series.target = {kind, 6, 612, 1, kGraphWatch, "Split"};
            series.rule = health::Defaults(kind);
            series.rule.enabled = true;
        }
        health::Session watch(plan_health);
        watch.Bind("split", {}, marker.graph);
        Batch batch;
        batch.size = 1;
        batch.row_ids = {53};
        TrainingStepInput step;
        step.batch = &batch;
        step.size = 1;
        live.BeginBatch(2, 1, false);
        {
            auto observer = watch.Observe(graph, step, 1, 3, false, false);
            LivePinScope scope(graph, live, 1, 3);
            CheckTensorNear(graph.Forward(x), MakeTensor({6}), "health preserves Split forward");
            live.EndPass();
            CheckTensorNear(graph.Backward(nonzero), MakeTensor({6,0,0}), "health preserves branch sum");
            live.EndPass(true);
        }
        uint64_t version = 0;
        auto h = watch.Read(version);
        Check(!graph.History() && h && h->streams[0].points.size() == 1 &&
              h->streams[0].points[0].stats[0] == 3 && h->streams[1].points[0].raw == 6,
              "health uses ordered Split pin, summed arrival and restores observers");
    }
    if (profile) {
        // Use the same preallocated inputs, device and topology. Verify the
        // final gradient outside the timing window on every alternating pair.
        const auto expected = MakeTensor({6,0,0});
        const auto run = [&](bool observe) {
            Tensor result;
            af::sync();
            const auto start = std::chrono::steady_clock::now();
            for (int batch = 0; batch < 32; ++batch) {
                std::optional<LivePinScope> pins;
                if (observe) {
                    live.BeginBatch(batch,1,false);
                    pins.emplace(graph, live, 1, batch+1);
                }
                graph.Forward(x);
                if (observe) live.EndPass();
                result = graph.Backward(nonzero);
                if (observe) live.EndPass(true);
            }
            af::sync();
            const auto end = std::chrono::steady_clock::now();
            CheckTensorNear(result, expected, "profile preserves gradient");
            return std::chrono::duration<double,std::milli>(end-start).count();
        };
        run(false);
        run(true);
        for (int i = 0; i < 5; ++i) {
            double elapsed[2];
            elapsed[i%2] = run(i%2 != 0);
            elapsed[1-i%2] = run(i%2 == 0);
            std::cout << "Pin profile 32 passes off " << elapsed[0] << " on " << elapsed[1] << " ms\n";
        }
    }
    live.Unsupported("Sparse CSR");
    Check(!live.Armed() && live.Read().pins[0].status == PinStatus::Unsupported, "sparse has no skip verdict");
    std::cout << "Pin routes, repeated source, skips, zero fill and rebind passed, backend "
              << int(af::getActiveBackend()) << "\n";
}

void CheckSplitCapture() {
    auto plan = MergePlan(gui::NodeType::Concatenate);
    auto split = PlanNode(gui::NodeType::Split, 6, "Partition", {{"dim", "1"}, {"split_size", "1"}});
    split.output_pin_ids = {612, 611};
    plan.nodes.insert(plan.nodes.begin() + 1, split);
    plan.edges[0] = PlanEdge(6, 612, 2, 201);
    plan.edges[1] = PlanEdge(6, 611, 2, 202);
    plan.edges.push_back(PlanEdge(1, 101, 6, 610));
    cyxwiz::GraphExecutableModel graph(std::make_unique<cyxwiz::SequentialModel>(), std::move(plan), {}, {6, 2});
    const auto input = MakeTensor({3.f, 5.f, 7.f});
    cyxwiz::LayerCapture capture({}, std::vector<cyxwiz::BuiltModuleProvenance>{});
    CheckTensorNear(capture.Forward(graph, input), input, "split followed by concat");
    Check(capture.Layers().size() == 2, "both computations captured without modules");
    const auto& call = capture.Layers().at(0);
    Check(call.ports.size() == 3 && call.ports[1].pin_id == 612 && call.ports[2].pin_id == 611,
          "preserve declared output pin order");
    const auto* first = call.Find(cyxwiz::CapturedTensorRole::Output);
    const auto* second = call.Find(cyxwiz::CapturedTensorRole::Output, "output 2");
    Check(first && second, "individual outputs available");
    CheckTensorNear(first->tensor, MakeTensor({3.f}), "first split pin");
    CheckTensorNear(second->tensor, MakeTensor({5.f, 7.f}), "second split pin");
    cyxwiz::LayerCaptureOptions options;
    options.byte_budget = 0;
    cyxwiz::LayerCapture limited(options, std::vector<cyxwiz::BuiltModuleProvenance>{});
    CheckTensorNear(limited.Forward(graph, input), input, "budget has no effect on execution");
    Check(limited.BytesHeld() == 0 && limited.SkippedTensors() == 6 &&
          !limited.Layers().front().ports.back().unavailable.empty(), "budget omissions are explained per pin");

    namespace bh = cyxwiz::backward_history;
    const auto root = std::filesystem::temp_directory_path() /
        ("pin-order-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    cyxwiz::ScopedDebugRunRootOverrideForTesting store(root);
    auto config = LinearConfig();
    auto built = cyxwiz::BuildSequentialFromConfig(config);
    Check(built.loss != nullptr, "history loss");
    cyxwiz::RunObjective objective(config, *built.loss, nullptr);
    cyxwiz::StudioRecording frozen;
    frozen.nodes = {{6, int(gui::NodeType::Split), "Partition"}, {2, int(gui::NodeType::Concatenate), "Merge"}};
    const std::vector<cyxwiz::BuiltModuleProvenance> modules;
    bh::Pass sample;
    sample.run = "split";
    sample.batch = sample.epoch = 1;
    {
        bh::Recorder recorder(graph, modules, objective, frozen, sample);
        graph.Forward(input);
        CheckTensorNear(graph.Backward(input), input, "history preserves backward values");
        recorder.Finish();
    }
    Check(!graph.History(), "restore prior recording state");
    const auto saved = bh::Load(sample.run, 1);
    Check(saved && saved->events.size() >= 6, "record both graph operations");
    const auto& events = saved->events;
    Check(events[0].node == 2 && !events[0].input && events[1].source == 6 &&
          events[1].output == 612 && events[2].output == 611, "real return order and edge identity");
    Check(events[3].node == 6 && events[3].pin == 612 && events[4].pin == 611 &&
          events[5].input && events[5].values == std::vector<float>({3,5,7}), "split rejoins true pin gradients");
    Check(bh::MapIndex(*saved, 4, 5, 0) == 1 && bh::MapIndex(*saved, 5, 4, 2) == 1 &&
          bh::MapIndex(*saved, 0, 2, 1) == 0 && !bh::MapIndex(*saved, 0, 1, 1), "slice navigation both ways");
    Check(bh::MapIndex(*saved, 5, 2, 2) == 1 && bh::MapIndex(*saved, 2, 5, 1) == 2 &&
          bh::MapIndex(*saved, 0, 4, 2) == 1 && !bh::MapIndex(*saved, 0, 3, 2),
          "follow a wire plus a slice in either direction");
    auto ambiguous = *saved;
    ambiguous.events.push_back(events[4]);
    Check(!bh::MapIndex(ambiguous, 5, 2, 2) && !bh::MapIndex(ambiguous, 2, 4, 1),
          "a duplicate producer cannot be guessed");
    const std::vector<cyxwiz::BuiltModuleProvenance> wrapped = {
        {0, 0, 77, "wrapped", gui::NodeType::ReLU}, {0, 1, 77, "wrapped", gui::NodeType::ReLU}};
    sample.run = "wrapped";
    {
        bh::Recorder recorder(graph, wrapped, objective, frozen, sample);
        const auto tensor = cyxwiz::Tensor::Ones({32,16});
        for (size_t module = 2; module-- > 0;) {
            recorder.Sequential(module, false, tensor);
            recorder.Sequential(module, true, tensor);
        }
        recorder.Finish();
    }
    const auto layer = bh::Load(sample.run, 1);
    Check(layer && layer->events.size() == 2 && !layer->events[0].input && layer->events[1].input &&
          bh::MapIndex(*layer, 0, 1, 127) == 127 && bh::MapIndex(*layer, 1, 0, 127) == 127,
          "wrapped layer exposes only its two canvas boundaries and retains the selected element");
    cyxwiz::BuiltModuleProvenance embedding{0, 0, 78, "Embedding 10k x N", gui::NodeType::Embedding};
    embedding.configured_parameters = {{"num_embeddings", "3072"}, {"embedding_dim", "24"}};
    const std::vector<cyxwiz::BuiltModuleProvenance> text_modules{embedding};
    sample.run = "embedding";
    {
        bh::Recorder recorder(graph, text_modules, objective, frozen, sample);
        recorder.Sequential(0, false, cyxwiz::Tensor::Ones({2,4,24}));
        recorder.Sequential(0, true, cyxwiz::Tensor::Ones({2,4}));
        recorder.Finish();
    }
    const auto text = bh::Load(sample.run, 1);
    Check(text && text->events.size() == 2 && text->events[0].name == "Embedding 3072 x 24" &&
          text->events[1].name == text->events[0].name && text->events[1].values.empty() &&
          text->events[1].note == "No derivative", "embedding dimensions and integer token boundary");
    std::filesystem::remove_all(root);
}

void CheckRepeatedPinOrder() {
    auto duplicate = MergePlan(gui::NodeType::Add);
    duplicate.nodes.push_back(duplicate.nodes.at(1));
    bool rejected = false;
    try {
        cyxwiz::GraphExecutableModel invalid(std::make_unique<cyxwiz::SequentialModel>(),
                                              std::move(duplicate), {}, {2});
    } catch (const std::invalid_argument& e) {
        rejected = std::string(e.what()).find("duplicate node id") != std::string::npos;
    }
    Check(rejected, "duplicate nodes cannot share a routing entry");

    auto config = IndependentMergeConfig(gui::NodeType::Concatenate);
    // The links arrive in reverse order and the middle input is optional.
    config.graph_plan.nodes.at(3).input_pin_ids = {601, 699, 602};
    std::swap(config.graph_plan.edges.at(2), config.graph_plan.edges.at(3));
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), "independent Concatenate with an unused pin should build");
    auto* graph = dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr, "pin order fixture should use graph execution");
    for (float x : {2.0f, 5.0f}) {
        auto batch = MakeTensor({x, 3.0f, 4.0f});
        auto plain = graph->Forward(batch);
        cyxwiz::LayerCapture capture({}, built.module_provenance);
        auto output = capture.Forward(*graph, batch);
        CheckTensorNear(output, plain, "capture leaves concatenation unchanged");
        const auto& concat = capture.Layers().back();
        Check(!concat.HasModule() && concat.ports.size() == 3 && concat.ports[0].pin_id == 601 &&
              concat.ports[1].pin_id == 602 && concat.ports[2].output, "capture uses connected pin order");
        CheckTensorNear(concat.Find(cyxwiz::CapturedTensorRole::Output)->tensor, plain, "actual merge output");
        Check(graph->ExchangeCaptureObserver(nullptr) == nullptr, "capture observer is scoped to the forward pass");
        CheckTensorNear(output, MakeTensor({x, 3.0f, 4.0f, x * x, 9.0f, 16.0f}),
                        "concatenate uses connected pin order on every batch");
        auto grad = graph->Backward(MakeTensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}));
        CheckTensorNear(grad, MakeTensor({1.0f + 8.0f * x, 32.0f, 51.0f}),
                        "asymmetric gradients return to the same branches");
    }
    Check(graph->Plan().edges.at(2).to_pin_id == 602, "execution leaves saved link order intact");
}

void CheckConcatOp() {
    cyxwiz::BuiltExecutableModel built =
        cyxwiz::BuildExecutableFromConfig(MergeConfig(gui::NodeType::Concatenate));
    Check(built.ok(), "Concatenate graph executable should build through executable config");
    auto* graph =
        dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr, "Concatenate builder should return GraphExecutableModel");
    Check(graph->GraphOpNodeIds() == std::vector<int>({2}),
          "Concatenate should preserve graph op node ids");

    cyxwiz::Tensor output = graph->Forward(MakeTensor({2.0f, 3.0f, 4.0f}));
    Check(output.Shape() == std::vector<size_t>({1, 6}),
          "Concatenate forward should concatenate along feature dimension");
    const std::vector<float> expected_output = {2.0f, 3.0f, 4.0f,
                                                2.0f, 3.0f, 4.0f};
    for (size_t col = 0; col < expected_output.size(); ++col) {
        CheckNear(output.At(0, col), expected_output[col], 1e-4f,
                  "Concatenate forward");
    }

    const cyxwiz::Tensor* cached = graph->FindCachedTensor(2, 203);
    Check(cached != nullptr, "Concatenate should cache output");
    CheckTensorNear(*cached, output, "Concatenate cached output should match");

    cyxwiz::Tensor backward = graph->Backward(cyxwiz::Tensor::Ones({1, 6}));
    Check(backward.Shape() == std::vector<size_t>({1, 3}),
          "Concatenate backward should return original input shape");
    for (size_t col = 0; col < 3; ++col) {
        CheckNear(backward.At(0, col), 2.0f, 1e-4f,
                  "Concatenate backward should accumulate split gradients");
    }
}

void CheckMergeOpArrayFireResidency(gui::NodeType merge_type,
                                    const std::vector<float>& expected_output,
                                    const std::string& name) {
    cyxwiz::BuiltExecutableModel built =
        cyxwiz::BuildExecutableFromConfig(MergeConfig(merge_type));
    Check(built.ok(), name + " ArrayFire graph executable should build");
    auto* graph =
        dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr, name + " ArrayFire builder should return GraphExecutableModel");

    cyxwiz::Tensor host_input = MakeTensor({2.0f, 3.0f, 4.0f});
    cyxwiz::Tensor device_input =
        cyxwiz::Tensor::FromArrayRowMajor2D(host_input.GetArrayRowMajor2D());

    const size_t before_host_bytes = cyxwiz::MemoryManager::GetAllocatedBytes();
    cyxwiz::Tensor output = graph->Forward(device_input);

    Check(output.Shape() == std::vector<size_t>({1, expected_output.size()}),
          name + " ArrayFire graph output shape should match");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_host_bytes,
          name + " ArrayFire graph forward should not materialize host output");

    af::array output_device = output.GetArrayRowMajor2D();
    Check(output_device.dims(0) == 1,
          name + " ArrayFire graph output should preserve device rows");
    Check(output_device.dims(1) == static_cast<dim_t>(expected_output.size()),
          name + " ArrayFire graph output should preserve device columns");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_host_bytes,
          name + " ArrayFire graph output device access should not materialize host data");

    const cyxwiz::Tensor* cached = graph->FindCachedTensor(2, 203);
    Check(cached != nullptr, name + " ArrayFire graph should cache output");
    af::array cached_device = cached->GetArrayRowMajor2D();
    Check(cached_device.dims(0) == 1,
          name + " ArrayFire cached output should preserve device rows");
    Check(cached_device.dims(1) == static_cast<dim_t>(expected_output.size()),
          name + " ArrayFire cached output should preserve device columns");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_host_bytes,
          name + " ArrayFire cached device access should not materialize host data");

    for (size_t col = 0; col < expected_output.size(); ++col) {
        CheckNear(output.At(0, col), expected_output[col], 1e-4f,
                  name + " ArrayFire graph forward");
    }
}

void CheckGraphFanInArrayFireResidency() {
    CheckMergeOpArrayFireResidency(gui::NodeType::Add,
                                   {4.0f, 6.0f, 8.0f},
                                   "Add");
    CheckMergeOpArrayFireResidency(gui::NodeType::Multiply,
                                   {4.0f, 9.0f, 16.0f},
                                   "Multiply");
    CheckMergeOpArrayFireResidency(gui::NodeType::Average,
                                   {2.0f, 3.0f, 4.0f},
                                   "Average");
    CheckMergeOpArrayFireResidency(gui::NodeType::Concatenate,
                                   {2.0f, 3.0f, 4.0f,
                                    2.0f, 3.0f, 4.0f},
                                   "Concatenate");
}

void CheckMergeBackwardArrayFireResidency(gui::NodeType merge_type,
                                          const std::vector<float>& grad_values,
                                          const std::vector<float>& expected_grad,
                                          const std::string& name) {
    cyxwiz::BuiltExecutableModel built =
        cyxwiz::BuildExecutableFromConfig(MergeConfig(merge_type));
    Check(built.ok(), name + " ArrayFire backward graph executable should build");
    auto* graph =
        dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr,
          name + " ArrayFire backward builder should return GraphExecutableModel");

    cyxwiz::Tensor host_input = MakeTensor({2.0f, 3.0f, 4.0f});
    cyxwiz::Tensor device_input =
        cyxwiz::Tensor::FromArrayRowMajor2D(host_input.GetArrayRowMajor2D());
    cyxwiz::Tensor host_grad = MakeTensor(grad_values);
    cyxwiz::Tensor device_grad =
        cyxwiz::Tensor::FromArrayRowMajor2D(host_grad.GetArrayRowMajor2D());

    (void)graph->Forward(device_input);

    const size_t before_host_bytes = cyxwiz::MemoryManager::GetAllocatedBytes();
    cyxwiz::Tensor backward = graph->Backward(device_grad);

    Check(backward.Shape() == std::vector<size_t>({1, expected_grad.size()}),
          name + " ArrayFire backward output shape should match input shape");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_host_bytes,
          name + " ArrayFire backward should not materialize host output");

    af::array backward_device = backward.GetArrayRowMajor2D();
    Check(backward_device.dims(0) == 1,
          name + " ArrayFire backward output should preserve device rows");
    Check(backward_device.dims(1) == static_cast<dim_t>(expected_grad.size()),
          name + " ArrayFire backward output should preserve device columns");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_host_bytes,
          name + " ArrayFire backward device access should not materialize host data");

    for (size_t col = 0; col < expected_grad.size(); ++col) {
        CheckNear(backward.At(0, col), expected_grad[col], 1e-4f,
                  name + " ArrayFire backward");
    }
}

void CheckGraphFanInBackwardArrayFireResidency() {
    CheckMergeBackwardArrayFireResidency(gui::NodeType::Add,
                                         {1.0f, 1.0f, 1.0f},
                                         {2.0f, 2.0f, 2.0f},
                                         "Add");
    CheckMergeBackwardArrayFireResidency(gui::NodeType::Multiply,
                                         {1.0f, 1.0f, 1.0f},
                                         {4.0f, 6.0f, 8.0f},
                                         "Multiply");
    CheckMergeBackwardArrayFireResidency(gui::NodeType::Average,
                                         {1.0f, 1.0f, 1.0f},
                                         {1.0f, 1.0f, 1.0f},
                                         "Average");
    CheckMergeBackwardArrayFireResidency(gui::NodeType::Concatenate,
                                         {1.0f, 1.0f, 1.0f,
                                          1.0f, 1.0f, 1.0f},
                                         {2.0f, 2.0f, 2.0f},
                                         "Concatenate");
}

void CheckIndependentMergeArrayFireResidency(gui::NodeType merge_type,
                                             const std::vector<float>& grad_values,
                                             const std::vector<float>& expected_output,
                                             const std::vector<float>& expected_grad,
                                             const std::string& name) {
    cyxwiz::BuiltExecutableModel built =
        cyxwiz::BuildExecutableFromConfig(IndependentMergeConfig(merge_type));
    Check(built.ok(), name + " independent ArrayFire graph executable should build");
    auto* graph =
        dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr,
          name + " independent ArrayFire builder should return GraphExecutableModel");

    cyxwiz::Tensor host_input = MakeTensor({2.0f, 3.0f, 4.0f});
    cyxwiz::Tensor device_input =
        cyxwiz::Tensor::FromArrayRowMajor2D(host_input.GetArrayRowMajor2D());
    cyxwiz::Tensor host_grad = MakeTensor(grad_values);
    cyxwiz::Tensor device_grad =
        cyxwiz::Tensor::FromArrayRowMajor2D(host_grad.GetArrayRowMajor2D());

    const size_t before_forward_host_bytes = cyxwiz::MemoryManager::GetAllocatedBytes();
    cyxwiz::Tensor output = graph->Forward(device_input);

    Check(output.Shape() == std::vector<size_t>({1, expected_output.size()}),
          name + " independent ArrayFire output shape should match");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_forward_host_bytes,
          name + " independent ArrayFire forward should not materialize host output");

    af::array output_device = output.GetArrayRowMajor2D();
    Check(output_device.dims(0) == 1,
          name + " independent ArrayFire output should preserve device rows");
    Check(output_device.dims(1) == static_cast<dim_t>(expected_output.size()),
          name + " independent ArrayFire output should preserve device columns");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_forward_host_bytes,
          name + " independent ArrayFire device access should not materialize host data");

    const cyxwiz::Tensor* cached = graph->FindCachedTensor(6, 603);
    Check(cached != nullptr, name + " independent ArrayFire graph should cache output");
    af::array cached_device = cached->GetArrayRowMajor2D();
    Check(cached_device.dims(0) == 1,
          name + " independent ArrayFire cached output should preserve device rows");
    Check(cached_device.dims(1) == static_cast<dim_t>(expected_output.size()),
          name + " independent ArrayFire cached output should preserve device columns");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_forward_host_bytes,
          name + " independent ArrayFire cached access should not materialize host data");

    const size_t before_backward_host_bytes = cyxwiz::MemoryManager::GetAllocatedBytes();
    cyxwiz::Tensor backward = graph->Backward(device_grad);

    Check(backward.Shape() == std::vector<size_t>({1, expected_grad.size()}),
          name + " independent ArrayFire backward shape should match input shape");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_backward_host_bytes,
          name + " independent ArrayFire backward should not materialize host output");

    af::array backward_device = backward.GetArrayRowMajor2D();
    Check(backward_device.dims(0) == 1,
          name + " independent ArrayFire backward should preserve device rows");
    Check(backward_device.dims(1) == static_cast<dim_t>(expected_grad.size()),
          name + " independent ArrayFire backward should preserve device columns");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_backward_host_bytes,
          name + " independent ArrayFire backward access should not materialize host data");

    for (size_t col = 0; col < expected_output.size(); ++col) {
        CheckNear(output.At(0, col), expected_output[col], 1e-4f,
                  name + " independent ArrayFire forward");
    }
    for (size_t col = 0; col < expected_grad.size(); ++col) {
        CheckNear(backward.At(0, col), expected_grad[col], 1e-4f,
                  name + " independent ArrayFire backward");
    }
}

void CheckIndependentGraphFanInArrayFireResidency() {
    CheckIndependentMergeArrayFireResidency(gui::NodeType::Add,
                                            {1.0f, 1.0f, 1.0f},
                                            {6.0f, 12.0f, 20.0f},
                                            {5.0f, 7.0f, 9.0f},
                                            "Add");
    CheckIndependentMergeArrayFireResidency(gui::NodeType::Multiply,
                                            {1.0f, 1.0f, 1.0f},
                                            {8.0f, 27.0f, 64.0f},
                                            {12.0f, 27.0f, 48.0f},
                                            "Multiply");
    CheckIndependentMergeArrayFireResidency(gui::NodeType::Average,
                                            {1.0f, 1.0f, 1.0f},
                                            {3.0f, 6.0f, 10.0f},
                                            {2.5f, 3.5f, 4.5f},
                                            "Average");
    CheckIndependentMergeArrayFireResidency(gui::NodeType::Concatenate,
                                            {1.0f, 1.0f, 1.0f,
                                             1.0f, 1.0f, 1.0f},
                                            {2.0f, 3.0f, 4.0f,
                                             4.0f, 9.0f, 16.0f},
                                            {5.0f, 7.0f, 9.0f},
                                            "Concatenate");
}

void CheckMaskOpArrayFireResidency(gui::NodeType mask_type,
                                   const std::vector<float>& input_values,
                                   const std::vector<float>& expected_output,
                                   const std::string& name) {
    cyxwiz::BuiltExecutableModel built =
        cyxwiz::BuildExecutableFromConfig(MergeConfig(mask_type));
    Check(built.ok(), name + " ArrayFire graph executable should build");
    auto* graph =
        dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr, name + " ArrayFire builder should return GraphExecutableModel");

    cyxwiz::Tensor host_input = MakeTensor(input_values);
    cyxwiz::Tensor device_input =
        cyxwiz::Tensor::FromArrayRowMajor2D(host_input.GetArrayRowMajor2D());

    const size_t before_host_bytes = cyxwiz::MemoryManager::GetAllocatedBytes();
    cyxwiz::Tensor output = graph->Forward(device_input);

    Check(output.Shape() == std::vector<size_t>({1, expected_output.size()}),
          name + " ArrayFire graph output shape should match");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_host_bytes,
          name + " ArrayFire graph forward should not materialize host output");

    af::array output_device = output.GetArrayRowMajor2D();
    Check(output_device.dims(0) == 1,
          name + " ArrayFire graph output should preserve device rows");
    Check(output_device.dims(1) == static_cast<dim_t>(expected_output.size()),
          name + " ArrayFire graph output should preserve device columns");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_host_bytes,
          name + " ArrayFire graph output device access should not materialize host data");

    const cyxwiz::Tensor* cached = graph->FindCachedTensor(2, 203);
    Check(cached != nullptr, name + " ArrayFire graph should cache output");
    af::array cached_device = cached->GetArrayRowMajor2D();
    Check(cached_device.dims(0) == 1,
          name + " ArrayFire cached output should preserve device rows");
    Check(cached_device.dims(1) == static_cast<dim_t>(expected_output.size()),
          name + " ArrayFire cached output should preserve device columns");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_host_bytes,
          name + " ArrayFire cached device access should not materialize host data");

    for (size_t col = 0; col < expected_output.size(); ++col) {
        CheckNear(output.At(0, col), expected_output[col], 1e-4f,
                  name + " ArrayFire graph forward");
    }
}

void CheckGraphMaskArrayFireResidency() {
    CheckMaskOpArrayFireResidency(gui::NodeType::TensorCompare,
                                  {0.0f, 2.0f, -1.0f},
                                  {1.0f, 1.0f, 1.0f},
                                  "TensorCompare");
    CheckMaskOpArrayFireResidency(gui::NodeType::TensorLogicalMask,
                                  {0.0f, 2.0f, -1.0f},
                                  {0.0f, 1.0f, 1.0f},
                                  "TensorLogicalMask");
}

void CheckBinaryMaskOp(gui::NodeType mask_type,
                       const std::vector<float>& input_values,
                       const std::vector<float>& expected_output,
                       const std::string& name) {
    cyxwiz::BuiltExecutableModel built =
        cyxwiz::BuildExecutableFromConfig(MergeConfig(mask_type));
    Check(built.ok(), name + " graph executable should build through executable config");
    auto* graph =
        dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr, name + " builder should return GraphExecutableModel");

    cyxwiz::Tensor output = graph->Forward(MakeTensor(input_values));
    Check(output.Shape() == std::vector<size_t>({1, expected_output.size()}),
          name + " forward should preserve broadcast output shape");
    for (size_t col = 0; col < expected_output.size(); ++col) {
        CheckNear(output.At(0, col), expected_output[col], 1e-4f,
                  name + " forward");
    }

    cyxwiz::Tensor backward =
        graph->Backward(cyxwiz::Tensor::Ones({1, expected_output.size()}));
    Check(backward.Shape() == std::vector<size_t>({1, input_values.size()}),
          name + " backward should return input shape");
    for (size_t col = 0; col < input_values.size(); ++col) {
        CheckNear(backward.At(0, col), 0.0f, 1e-4f,
                  name + " backward should be zero for masks");
    }
}

void CheckDotOp() {
    cyxwiz::BuiltExecutableModel built =
        cyxwiz::BuildExecutableFromConfig(DotConfig());
    Check(built.ok(), "TensorDot graph executable should build through executable config");
    auto* graph =
        dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr, "TensorDot builder should return GraphExecutableModel");
    Check(graph->GraphOpNodeIds() == std::vector<int>({2}),
          "TensorDot should preserve graph op node ids");

    cyxwiz::Tensor output = graph->Forward(MakeVector({2.0f, 3.0f, 4.0f}));
    Check(output.Shape() == std::vector<size_t>({1}),
          "TensorDot forward should produce scalar tensor");
    CheckNear(output.At(0), 29.0f, 1e-4f,
              "TensorDot forward should compute inner product");

    const cyxwiz::Tensor* cached = graph->FindCachedTensor(2, 203);
    Check(cached != nullptr, "TensorDot should cache output");
    Check(cached->Shape() == std::vector<size_t>({1}),
          "TensorDot cached output should be scalar");
    CheckNear(cached->At(0), 29.0f, 1e-4f,
              "TensorDot cached output should match");

    cyxwiz::Tensor backward = graph->Backward(cyxwiz::Tensor::Ones({1}));
    Check(backward.Shape() == std::vector<size_t>({3}),
          "TensorDot backward should return input vector shape");
    const std::vector<float> expected_grad = {4.0f, 6.0f, 8.0f};
    for (size_t i = 0; i < expected_grad.size(); ++i) {
        CheckNear(backward.At(i), expected_grad[i], 1e-4f,
                  "TensorDot backward should accumulate both shared inputs");
    }

    cyxwiz::Tensor batch_output =
        graph->Forward(MakeMatrix(2, 3, {1.0f, 2.0f, 3.0f,
                                         4.0f, 5.0f, 6.0f}));
    Check(batch_output.Shape() == std::vector<size_t>({2, 1}),
          "TensorDot 2D forward should produce one dot per batch row");
    CheckNear(batch_output.At(0, 0), 14.0f, 1e-4f,
              "TensorDot 2D forward first row");
    CheckNear(batch_output.At(1, 0), 77.0f, 1e-4f,
              "TensorDot 2D forward second row");

    cyxwiz::Tensor batch_backward = graph->Backward(cyxwiz::Tensor::Ones({2, 1}));
    Check(batch_backward.Shape() == std::vector<size_t>({2, 3}),
          "TensorDot 2D backward should return input batch shape");
    const std::vector<float> expected_batch_grad = {
        2.0f, 4.0f, 6.0f,
        8.0f, 10.0f, 12.0f,
    };
    for (size_t row = 0; row < 2; ++row) {
        for (size_t col = 0; col < 3; ++col) {
            CheckNear(batch_backward.At(row, col),
                      expected_batch_grad[row * 3 + col],
                      1e-4f,
                      "TensorDot 2D backward should accumulate shared inputs");
        }
    }
}

void CheckDotOpArrayFireResidency() {
    cyxwiz::BuiltExecutableModel built =
        cyxwiz::BuildExecutableFromConfig(DotConfig());
    Check(built.ok(), "TensorDot ArrayFire graph executable should build");
    auto* graph =
        dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr, "TensorDot ArrayFire builder should return GraphExecutableModel");

    cyxwiz::Tensor host_input =
        MakeMatrix(2, 3, {1.0f, 2.0f, 3.0f,
                          4.0f, 5.0f, 6.0f});
    cyxwiz::Tensor device_input =
        cyxwiz::Tensor::FromArrayRowMajor2D(host_input.GetArrayRowMajor2D());

    const size_t before_host_bytes = cyxwiz::MemoryManager::GetAllocatedBytes();
    cyxwiz::Tensor output = graph->Forward(device_input);

    Check(output.Shape() == std::vector<size_t>({2, 1}),
          "TensorDot ArrayFire graph forward should produce row-wise output");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_host_bytes,
          "TensorDot ArrayFire graph forward should not materialize host output");

    af::array output_device = output.GetArrayRowMajor2D();
    Check(output_device.dims(0) == 2,
          "TensorDot ArrayFire graph output should preserve device rows");
    Check(output_device.dims(1) == 1,
          "TensorDot ArrayFire graph output should preserve device columns");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_host_bytes,
          "TensorDot ArrayFire graph output device access should not materialize host data");

    const cyxwiz::Tensor* cached = graph->FindCachedTensor(2, 203);
    Check(cached != nullptr, "TensorDot ArrayFire graph should cache output");
    af::array cached_device = cached->GetArrayRowMajor2D();
    Check(cached_device.dims(0) == 2,
          "TensorDot ArrayFire cached output should preserve device rows");
    Check(cached_device.dims(1) == 1,
          "TensorDot ArrayFire cached output should preserve device columns");
    Check(cyxwiz::MemoryManager::GetAllocatedBytes() == before_host_bytes,
          "TensorDot ArrayFire cached device access should not materialize host data");

    const float* out = output.Data<float>();
    CheckNear(out[0], 14.0f, 1e-4f,
              "TensorDot ArrayFire graph forward first row");
    CheckNear(out[1], 77.0f, 1e-4f,
              "TensorDot ArrayFire graph forward second row");
}

void CheckTensorNear(const cyxwiz::Tensor& actual,
                     const cyxwiz::Tensor& expected,
                     const std::string& message) {
    Check(actual.Shape() == expected.Shape(), message + " shape mismatch");
    const auto shape = actual.Shape();
    Check(shape.size() == 2, message + " expected 2D tensor");
    for (size_t col = 0; col < shape[1]; ++col) {
        CheckNear(actual.At(0, col), expected.At(0, col), 1e-4f, message);
    }
}

// A batch whose values are in host memory is copied once per forward, however
// many pins it leaves by: the data node's pins and a data step that hands it
// on share that one copy (each pin held its own before, so each reader also
// sent its own copy to the device).
void CheckBatchIsCachedOnce() {
    cyxwiz::TrainingConfiguration config = MergeConfig(gui::NodeType::Add);
    // In run order: the data step sits between the data node and the merge
    config.graph_plan.nodes.insert(config.graph_plan.nodes.begin() + 1,
                                   PlanNode(gui::NodeType::DataLoader, 7, "Loader"));
    config.graph_plan.edges = {
        PlanEdge(1, 101, 7, 701),  // the batch into a data step
        PlanEdge(7, 702, 2, 201),  // which hands it on to the merge
        PlanEdge(1, 103, 2, 202),  // and straight from another pin of the data node
        PlanEdge(2, 203, 4, 401),
        PlanEdge(1, 102, 4, 402),
        PlanEdge(4, 403, 5, 501),
    };
    cyxwiz::BuiltExecutableModel built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), "a graph whose batch leaves by three pins should build");
    auto* graph = dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr, "the three-pin graph should be a GraphExecutableModel");

    const cyxwiz::Tensor input = MakeTensor({2.0f, 3.0f, 4.0f});
    const size_t before_host_bytes = cyxwiz::MemoryManager::GetAllocatedBytes();
    const cyxwiz::Tensor output = graph->Forward(input);
    const size_t copied = cyxwiz::MemoryManager::GetAllocatedBytes() - before_host_bytes;
    Check(copied == input.NumBytes(),
          "a host batch is copied once per forward, not once per pin (copied " + std::to_string(copied) +
              " bytes of a " + std::to_string(input.NumBytes()) + " byte batch)");

    const cyxwiz::Tensor* at_data_pin = graph->FindCachedTensor(1, 101);
    Check(at_data_pin != nullptr && graph->FindCachedTensor(1, 103) == at_data_pin,
          "the data node's pins share one batch");
    Check(graph->FindCachedTensor(7, 702) == at_data_pin, "a data step hands the same batch on");
    for (size_t col = 0; col < 3; ++col) {
        CheckNear(output.At(0, col), 2.0f * input.At(0, col), 1e-4f, "the shared batch adds to itself");
    }
}


// ---- A source with named parts (TOFIX251 251.13: the named forward) --------

cyxwiz::CompiledFieldPin FieldPin(const char* name, int pin, cyxwiz::FieldRole role, bool padded,
                                  cyxwiz::DataType dtype) {
    cyxwiz::CompiledFieldPin field;
    field.name = name;
    const std::string part = name;
    field.type = part == "text" ? cyxwiz::kTextType : part == "speaker" ? cyxwiz::kCategoryType : part == "audio" ? cyxwiz::kSoundType : cyxwiz::kNumberListType;
    field.pin_id = pin;
    field.role = role;
    field.lengths_padded = padded;
    field.dtype = dtype;
    return field;
}

// The Data Input of recordings and texts (1): Dataset pin 11, text 12, speaker 13,
// audio 14, durations 15, in pin order. A plan from the data node to `loss`
// (4, predictions on pin 41, targets on 42) and SGD (5); the speaker is the
// loss's targets.
cyxwiz::TrainingConfiguration PairedConfig(gui::NodeType loss) {
    cyxwiz::TrainingConfiguration config;
    config.loss_type = loss;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.01f;
    config.fields = {FieldPin("text", 12, cyxwiz::FieldRole::Input, false, cyxwiz::DataType::Float32),
                     FieldPin("speaker", 13, cyxwiz::FieldRole::Target, false, cyxwiz::DataType::Int64),
                     FieldPin("audio", 14, cyxwiz::FieldRole::Input, false, cyxwiz::DataType::Float32),
                     FieldPin("durations", 15, cyxwiz::FieldRole::Unwired, true, cyxwiz::DataType::Int32)};
    auto& plan = config.graph_plan;
    plan.available = true;
    plan.data_node_id = 1;
    plan.heads = {{4, 41, 42, 43}};
    plan.optimizer_node_id = 5;
    plan.field_pins = config.fields;
    plan.field_node_id = 1;
    return config;
}

// text -> Tensor Abs (2), audio -> Tensor Pow (3), both into Add (6) -> MSE.
cyxwiz::TrainingConfiguration TwoPinConfig() {
    cyxwiz::TrainingConfiguration config = PairedConfig(gui::NodeType::MSELoss);
    config.input_size = 3;
    config.output_size = 3;
    config.input_shape = {3};
    config.layers = {TensorAbsLayer(), TensorPowLayer()};
    config.graph_op_node_ids = {6};
    config.graph_plan.nodes = {
        PlanNode(gui::NodeType::DataInput, 1, "Data Input"),
        PlanNode(gui::NodeType::TensorAbs, 2, "Tensor Abs"),
        PlanNode(gui::NodeType::TensorPow, 3, "Tensor Pow", {{"exponent", "2"}}),
        PlanNode(gui::NodeType::Add, 6, "Add"),
        PlanNode(gui::NodeType::MSELoss, 4, "Loss"),
        PlanNode(gui::NodeType::SGD, 5, "SGD"),
    };
    config.graph_plan.edges = {
        PlanEdge(1, 12, 2, 21), PlanEdge(1, 14, 3, 31), PlanEdge(2, 22, 6, 61), PlanEdge(3, 32, 6, 62),
        PlanEdge(6, 63, 4, 41), PlanEdge(1, 13, 4, 42), PlanEdge(4, 43, 5, 51),
    };
    return config;
}

cyxwiz::Tensor Ints64(const std::vector<int64_t>& values, std::vector<size_t> shape) {
    return cyxwiz::Tensor(std::move(shape), values.data(), cyxwiz::DataType::Int64);
}

cyxwiz::Tensor Ints32(const std::vector<int32_t>& values, std::vector<size_t> shape) {
    return cyxwiz::Tensor(std::move(shape), values.data(), cyxwiz::DataType::Int32);
}

// One row, its parts in another order than the pins' (text, speaker,
// durations, audio), so a part is found by its name.
cyxwiz::Batch PairedBatch() {
    cyxwiz::Batch batch;
    batch.size = 1;
    batch.fields = {{"text", MakeTensor({-2.0f, 3.0f, -4.0f}), cyxwiz::Tensor()},
                    {"speaker", Ints64({2}, {1}), cyxwiz::Tensor()},
                    {"durations", Ints32({4, 1, 0}, {1, 3}), Ints32({2}, {1})},
                    {"audio", MakeTensor({1.5f, -2.0f, 0.5f}), cyxwiz::Tensor()}};
    // Labels a run without named parts would read: never the targets here.
    batch.labels = MakeTensor({9.0f, 9.0f, 9.0f});
    return batch;
}

std::string ThrownBy(const std::function<void()>& run) {
    try {
        run();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

bool Says(const std::string& text, const std::string& words) { return text.find(words) != std::string::npos; }

// Each input part on its own pin: the text's branch reads the text, the
// audio's the audio; the Dataset pin and the target part carry nothing.
void CheckEachPinGetsItsPart() {
    cyxwiz::BuiltExecutableModel built = cyxwiz::BuildExecutableFromConfig(TwoPinConfig());
    Check(built.ok(), "a graph on two named pins builds: " + built.error_message);
    auto* graph = dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr, "a source with named parts builds a GraphExecutableModel");

    const cyxwiz::Batch batch = PairedBatch();
    const cyxwiz::Tensor output = graph->ForwardFields(batch);
    const cyxwiz::Tensor* text_branch = graph->FindCachedTensor(2, 22);
    const cyxwiz::Tensor* audio_branch = graph->FindCachedTensor(3, 32);
    Check(text_branch && audio_branch, "both branches ran");
    const std::vector<float> abs_text = {2.0f, 3.0f, 4.0f}, audio_squared = {2.25f, 4.0f, 0.25f};
    for (size_t col = 0; col < 3; ++col) {
        CheckNear(text_branch->At(0, col), abs_text[col], 1e-4f, "the text pin's branch reads the text");
        CheckNear(audio_branch->At(0, col), audio_squared[col], 1e-4f,
                  "the audio pin's branch reads the audio, not the text");
        CheckNear(output.At(0, col), abs_text[col] + audio_squared[col], 1e-4f, "the two branches add");
    }
    Check(graph->FindCachedTensor(1, 11) == nullptr && graph->FindCachedTensor(1, 13) == nullptr &&
              graph->FindCachedTensor(1, 15) == nullptr,
          "the Dataset pin, the target part and an unwired part carry nothing into the model");

    // A part the model reads that the batch lacks: refused by name.
    cyxwiz::Batch no_audio = batch;
    no_audio.fields.pop_back();
    const std::string missing = ThrownBy([&] { graph->ForwardFields(no_audio); });
    Check(Says(missing, "no 'audio' part") && Says(missing, "audio pin"),
          "a missing input part is refused by name (" + missing + ")");

    // One tensor would reach every pin: a forward outside the run's batches
    // is refused, naming the parts.
    const std::string one_tensor = ThrownBy([&] { graph->Forward(MakeTensor({1.0f, 2.0f, 3.0f})); });
    Check(Says(one_tensor, "(text, audio)"), "Forward with one tensor is refused naming the parts (" + one_tensor + ")");

    // A model of one input refuses a batch with named parts in its words.
    cyxwiz::BuiltExecutableModel stack = cyxwiz::BuildExecutableFromConfig(LinearConfig());
    Check(stack.ok() && stack.model->AsSequentialModel() != nullptr, "a layer stack builds");
    const std::string refused = ThrownBy([&] { stack.model->ForwardFields(batch); });
    Check(refused == "this model takes one input; the batch has named parts",
          "the default named forward refuses in its words (" + refused + ")");
    std::cout << "  each named part reaches its own pin\n";
}

// The parts on a Data Loader's pins (7: text 72, speaker 73, audio 74,
// durations 75), after a Data Split (8) from the Data Input (1, Dataset pin
// 11), as a table's pins give them (TOFIX251 251.13b): text -> Tensor
// Abs (2), audio -> Tensor Pow (3), of another width, joined by Concatenate
// (6) -> MSE; the speaker is the loss's targets.
cyxwiz::TrainingConfiguration LoaderPinConfig() {
    cyxwiz::TrainingConfiguration config = PairedConfig(gui::NodeType::MSELoss);
    config.fields = {FieldPin("text", 72, cyxwiz::FieldRole::Input, false, cyxwiz::DataType::Float32),
                     FieldPin("speaker", 73, cyxwiz::FieldRole::Target, false, cyxwiz::DataType::Int64),
                     FieldPin("audio", 74, cyxwiz::FieldRole::Input, false, cyxwiz::DataType::Float32),
                     FieldPin("durations", 75, cyxwiz::FieldRole::Unwired, true, cyxwiz::DataType::Int32)};
    config.field_node_id = 7;
    auto& plan = config.graph_plan;
    plan.field_pins = config.fields;
    plan.field_node_id = 7;
    config.input_size = 3;
    config.output_size = 5;
    config.input_shape = {3};
    cyxwiz::CompiledLayer pow = TensorPowLayer();
    pow.input_shape = {2};
    pow.output_shape = {2};
    config.layers = {TensorAbsLayer(), pow};
    config.graph_op_node_ids = {6};
    plan.nodes = {
        PlanNode(gui::NodeType::DataInput, 1, "Data Input"),
        PlanNode(gui::NodeType::DataSplit, 8, "Data Split"),
        PlanNode(gui::NodeType::DataLoader, 7, "Data Loader"),
        PlanNode(gui::NodeType::TensorAbs, 2, "Tensor Abs"),
        PlanNode(gui::NodeType::TensorPow, 3, "Tensor Pow", {{"exponent", "2"}}),
        PlanNode(gui::NodeType::Concatenate, 6, "Join", {{"dim", "1"}}),
        PlanNode(gui::NodeType::MSELoss, 4, "Loss"),
        PlanNode(gui::NodeType::SGD, 5, "SGD"),
    };
    plan.edges = {
        PlanEdge(1, 11, 8, 81), PlanEdge(8, 82, 7, 71), PlanEdge(7, 72, 2, 21), PlanEdge(7, 74, 3, 31),
        PlanEdge(2, 22, 6, 61), PlanEdge(3, 32, 6, 62), PlanEdge(6, 63, 4, 41), PlanEdge(7, 73, 4, 42),
        PlanEdge(4, 43, 5, 51),
    };
    return config;
}

cyxwiz::Batch LoaderPinBatch() {
    cyxwiz::Batch batch;
    batch.size = 1;
    batch.fields = {{"text", MakeTensor({-2.0f, 3.0f, -4.0f}), cyxwiz::Tensor()},
                    {"speaker", Ints64({2}, {1}), cyxwiz::Tensor()},
                    {"audio", MakeTensor({1.5f, -2.0f}), cyxwiz::Tensor()}};
    return batch;
}

// The parts are given on the field node's pins, and the data steps before it
// (the Data Split) hand nothing on there: the layers read the parts.
void CheckDataStepKeepsParts() {
    cyxwiz::BuiltExecutableModel built = cyxwiz::BuildExecutableFromConfig(LoaderPinConfig());
    Check(built.ok(), "a graph on a Data Loader's named pins builds: " + built.error_message);
    auto* graph = dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr, "parts on a Data Loader build a GraphExecutableModel");
    cyxwiz::Tensor output;
    const std::string thrown = ThrownBy([&] { output = graph->ForwardFields(LoaderPinBatch()); });
    Check(thrown.empty(), "the forward reads the parts on the Data Loader's pins (" + thrown + ")");
    const cyxwiz::Tensor* text = graph->FindCachedTensor(7, 72);
    const cyxwiz::Tensor* audio = graph->FindCachedTensor(7, 74);
    Check(text && audio && text->Shape() == std::vector<size_t>({1, 3}) &&
              audio->Shape() == std::vector<size_t>({1, 2}),
          "the text and the audio stay on their own pins of the Data Loader");
    CheckNear(text->At(0, 2), -4.0f, 0.0f, "the text pin holds the text");
    CheckNear(audio->At(0, 1), -2.0f, 0.0f, "the audio pin holds the audio");
    Check(graph->FindCachedTensor(1, 11) == nullptr && graph->FindCachedTensor(8, 82) == nullptr,
          "the Data Input and the Data Split carry nothing");
    const std::vector<float> expected = {2.0f, 3.0f, 4.0f, 2.25f, 4.0f};
    Check(output.Shape() == std::vector<size_t>({1, 5}), "the two branches join into 5 values");
    for (size_t col = 0; col < expected.size(); ++col)
        CheckNear(output.At(0, col), expected[col], 1e-4f, "|text| then audio squared");
    std::cout << "  a data step before the parts keeps them\n";
}

// The backward stops at the field node: the text's and the audio's
// gradients (3 and 2 values) are not summed there, and nothing reaches the
// Data Split or the Data Input.
void CheckBackwardStopsAtFieldNode() {
    cyxwiz::BuiltExecutableModel built = cyxwiz::BuildExecutableFromConfig(LoaderPinConfig());
    Check(built.ok(), "a graph on a Data Loader's named pins builds: " + built.error_message);
    auto* graph = dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(graph != nullptr, "parts on a Data Loader build a GraphExecutableModel");
    graph->ForwardFields(LoaderPinBatch());
    cyxwiz::Tensor input_grad;
    const std::string thrown =
        ThrownBy([&] { input_grad = graph->Backward(MakeTensor({1.0f, 1.0f, 1.0f, 1.0f, 1.0f})); });
    Check(thrown.empty(), "the backward runs on parts of two widths (" + thrown + ")");
    Check(input_grad.Shape() == std::vector<size_t>({1, 5}), "with nothing at the source, zeros of the gradient's shape");
    for (size_t col = 0; col < 5; ++col)
        CheckNear(input_grad.At(0, col), 0.0f, 0.0f, "no part's gradient reaches the Data Input");

    // A plan that names parts and no node carrying them is refused.
    cyxwiz::TrainingConfiguration lost = LoaderPinConfig();
    lost.graph_plan.field_node_id = -1;
    const std::string refused = ThrownBy([&] { cyxwiz::BuildExecutableFromConfig(lost); });
    Check(Says(refused, "no node that carries them"), "named parts without their node are refused (" + refused + ")");
    std::cout << "  the backward stops at the node that carries the parts\n";
}

// text -> Embedding (2) -> Transformer Encoder (3), the text padded: the
// encoder's output at the real tokens does not depend on the padding after
// them, because the step gives the encoder the text's lengths.
void CheckPaddingIsMaskedPerPart() {
    cyxwiz::TrainingConfiguration config = PairedConfig(gui::NodeType::MSELoss);
    config.fields[0] = FieldPin("text", 12, cyxwiz::FieldRole::Input, true, cyxwiz::DataType::Int64);
    config.fields[2].role = cyxwiz::FieldRole::Unwired;
    config.graph_plan.field_pins = config.fields;
    config.input_shape = {3};
    config.output_size = 4;
    cyxwiz::CompiledLayer embedding;
    embedding.type = gui::NodeType::Embedding;
    embedding.node_id = 2;
    embedding.name = "Text Embedding";
    embedding.parameters = {{"num_embeddings", "10"}, {"embedding_dim", "4"}};
    embedding.input_shape = {3};
    embedding.output_shape = {3, 4};
    cyxwiz::CompiledLayer encoder;
    encoder.type = gui::NodeType::TransformerEncoder;
    encoder.node_id = 3;
    encoder.name = "Text Encoder";
    encoder.parameters = {{"d_model", "4"}, {"num_heads", "2"}, {"dim_feedforward", "8"}, {"dropout", "0"}};
    encoder.input_shape = {3, 4};
    encoder.output_shape = {3, 4};
    config.layers = {embedding, encoder};
    config.graph_plan.nodes = {
        PlanNode(gui::NodeType::DataInput, 1, "Data Input"),
        PlanNode(gui::NodeType::Embedding, 2, "Text Embedding"),
        PlanNode(gui::NodeType::TransformerEncoder, 3, "Text Encoder"),
        PlanNode(gui::NodeType::MSELoss, 4, "Loss"),
        PlanNode(gui::NodeType::SGD, 5, "SGD"),
    };
    config.graph_plan.edges = {PlanEdge(1, 12, 2, 21), PlanEdge(2, 22, 3, 31), PlanEdge(3, 32, 4, 41),
                               PlanEdge(1, 13, 4, 42), PlanEdge(4, 43, 5, 51)};
    cyxwiz::BuiltExecutableModel built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), "text -> Embedding -> Transformer Encoder builds: " + built.error_message);
    Check(built.model->ReadsSequenceLengths(), "the encoder reads the text's lengths");
    built.model->SetTraining(false);

    const auto encoded = [&](size_t pads) {
        std::vector<int64_t> ids = {1, 2, 3};
        ids.resize(3 + pads, 0);
        cyxwiz::Batch batch;
        batch.size = 1;
        batch.fields = {{"text", Ints64(ids, {1, ids.size()}), Ints32({3}, {1})},
                        {"speaker", Ints64({0}, {1}), cyxwiz::Tensor()}};
        cyxwiz::TrainingStepInput step;
        step.batch = &batch;
        step.size = 1;
        const cyxwiz::Tensor out = cyxwiz::ForwardStep(*built.model, config, step);
        Check(out.Shape() == std::vector<size_t>({1, 3 + pads, 4}), "the encoder gives a row per token");
        const float* values = out.ReadData<float>();
        return std::vector<float>(values, values + 3 * 4);
    };
    const std::vector<float> unpadded = encoded(0), padded = encoded(9);
    for (size_t i = 0; i < unpadded.size(); ++i)
        CheckNear(padded[i], unpadded[i], 1e-4f, "the encoder's output at the real tokens ignores 9 pad tokens");

    // A forward given no lengths cannot run a model that reads them.
    cyxwiz::Batch batch;
    batch.size = 1;
    batch.fields = {{"text", Ints64({1, 2, 3}, {1, 3}), Ints32({3}, {1})}};
    const std::string none = ThrownBy([&] { built.model->ForwardFields(batch); });
    Check(Says(none, "given none"), "a named forward without lengths is refused (" + none + ")");
    std::cout << "  each padded part's lengths reach the layers it feeds\n";
}

class OnePairedBatch final : public cyxwiz::IBatcher {
public:
    explicit OnePairedBatch(cyxwiz::Batch batch) : batch_(std::move(batch)) {}
    cyxwiz::Batch GetNextBatch() override {
        if (done_) return cyxwiz::Batch{};
        done_ = true;
        return batch_;
    }
    void Reset() override { done_ = false; }
    bool IsEpochComplete() const override { return done_; }
    size_t GetNumBatches() const override { return 1; }
    size_t GetNumSamples() const override { return batch_.size; }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}

private:
    cyxwiz::Batch batch_;
    bool done_ = false;
};

// The step's targets are the part bound to the loss's targets: as it is for
// a classification loss, cast to Float32 for a regression loss; with its
// lengths when it has them.
void CheckTargetsAreTheBoundPart() {
    {
        cyxwiz::TrainingConfiguration config = PairedConfig(gui::NodeType::CrossEntropyLoss);
        OnePairedBatch rows(PairedBatch());
        cyxwiz::TrainingPassBatches batches(rows, config);
        cyxwiz::TrainingStepInput step;
        Check(batches.Next(step), "the pass gives its batch");
        const cyxwiz::BatchField* speaker = step.batch->FindField("speaker");
        Check(step.targets == &speaker->values,
              "a classification loss's targets are the speaker part, not the labels or the first part");
        Check(step.targets->GetDataType() == cyxwiz::DataType::Int64 && step.targets->ReadData<int64_t>()[0] == 2,
              "the speaker ids stay integers");
        Check(step.target_lengths == nullptr, "the speaker part has no lengths");
    }
    {
        cyxwiz::TrainingConfiguration config = PairedConfig(gui::NodeType::MSELoss);
        OnePairedBatch rows(PairedBatch());
        cyxwiz::TrainingPassBatches batches(rows, config);
        cyxwiz::TrainingStepInput step;
        Check(batches.Next(step), "the pass gives its batch");
        Check(step.targets && step.targets->GetDataType() == cyxwiz::DataType::Float32 &&
                  step.targets->Shape() == std::vector<size_t>({1}),
              "an integer part to a regression loss arrives as Float32, in its shape");
        CheckNear(step.targets->ReadData<float>()[0], 2.0f, 0.0f, "the cast keeps the speaker's value");
    }
    {
        // The durations bound to the targets: its lengths come with it.
        cyxwiz::TrainingConfiguration config = PairedConfig(gui::NodeType::MSELoss);
        config.fields[1].role = cyxwiz::FieldRole::Unwired;
        config.fields[3].role = cyxwiz::FieldRole::Target;
        OnePairedBatch rows(PairedBatch());
        cyxwiz::TrainingPassBatches batches(rows, config);
        cyxwiz::TrainingStepInput step;
        Check(batches.Next(step), "the pass gives its batch");
        const cyxwiz::BatchField* durations = step.batch->FindField("durations");
        Check(step.target_lengths && step.target_lengths->Batch() == 1 && step.target_lengths->MaxLength() == 3 &&
                  step.target_lengths->Lengths().ReadData<int32_t>()[0] ==
                      durations->lengths.ReadData<int32_t>()[0],
              "target_lengths are the target part's lengths, over its steps");
        const float* values = step.targets->ReadData<float>();
        Check(step.targets->Shape() == std::vector<size_t>({1, 3}) && values[0] == 4.0f && values[1] == 1.0f &&
                  values[2] == 0.0f,
              "the durations arrive as Float32 with their values");
    }
    {
        // A run without named parts reads its labels as before.
        cyxwiz::Batch batch;
        batch.size = 1;
        batch.data = MakeTensor({1.0f, 2.0f, 3.0f});
        batch.labels = MakeTensor({4.0f, 5.0f, 6.0f});
        OnePairedBatch rows(batch);
        cyxwiz::TrainingPassBatches batches(rows, LinearConfig());
        cyxwiz::TrainingStepInput step;
        Check(batches.Next(step) && step.targets == &step.batch->labels && step.target_lengths == nullptr,
              "a one-input run's targets are its labels");
    }
    std::cout << "  the step's targets are the bound part\n";
}

// A step's error names its batch and the batch's parts, once.
void CheckStepErrorNamesTheBatch() {
    // audio -> Dense (2) of 7 inputs: the audio has 40 bins per frame.
    cyxwiz::TrainingConfiguration config = PairedConfig(gui::NodeType::MSELoss);
    config.fields[0].role = cyxwiz::FieldRole::Unwired;
    config.graph_plan.field_pins = config.fields;
    config.input_shape = {7};
    config.output_size = 2;
    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.node_id = 2;
    dense.name = "Dense";
    dense.parameters = {{"units", "2"}};
    dense.input_shape = {7};
    dense.output_shape = {2};
    config.layers = {dense};
    config.graph_plan.nodes = {
        PlanNode(gui::NodeType::DataInput, 1, "Data Input"),
        PlanNode(gui::NodeType::Dense, 2, "Dense"),
        PlanNode(gui::NodeType::MSELoss, 4, "Loss"),
        PlanNode(gui::NodeType::SGD, 5, "SGD"),
    };
    config.graph_plan.edges = {PlanEdge(1, 14, 2, 21), PlanEdge(2, 22, 4, 41), PlanEdge(1, 13, 4, 42),
                               PlanEdge(4, 43, 5, 51)};
    cyxwiz::BuiltExecutableModel built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), "audio -> Dense builds: " + built.error_message);

    cyxwiz::Batch batch;
    batch.size = 4;
    const std::vector<float> audio(4 * 5 * 40, 0.25f);
    batch.fields = {{"speaker", Ints64({0, 1, 0, 1}, {4}), cyxwiz::Tensor()},
                    {"audio", cyxwiz::Tensor(std::vector<size_t>{4, 5, 40}, audio.data()), Ints32({5, 5, 3, 2}, {4})}};
    cyxwiz::TrainingStepInput step;
    step.batch = &batch;
    step.size = 4;
    // As RunTrainingEpoch and Evaluate wrap a step.
    const auto step_once = [&] {
        try {
            cyxwiz::ForwardStep(*built.model, config, step);
        } catch (...) {
            cyxwiz::RethrowNamingBatch("Batch 3 of epoch 1", batch);
        }
    };
    const std::string named = ThrownBy(step_once);
    Check(Says(named, "Batch 3 of epoch 1 (speaker Int64 [4], audio Float32 [4, ") && Says(named, "Linear"),
          "the error names the batch, its parts' shapes and the layer (" + named + ")");
    // Wrapped again by an outer step: named once.
    const std::string twice = ThrownBy([&] {
        try {
            step_once();
        } catch (...) {
            cyxwiz::RethrowNamingBatch("Batch 9 of epoch 9", batch);
        }
    });
    Check(twice == named, "an error that names its batch is not named again (" + twice + ")");

    // A batch of one input: its data and labels.
    cyxwiz::Batch rows;
    rows.size = 32;
    rows.data = cyxwiz::Tensor(std::vector<size_t>{32, 98, 40});
    rows.labels = cyxwiz::Tensor(std::vector<size_t>{32}, cyxwiz::DataType::Int64);
    Check(cyxwiz::BatchShapesText(rows) == "data Float32 [32, 98, 40], labels Int64 [32]",
          "a one-input batch reads 'data Float32 [32, 98, 40], labels Int64 [32]' (" +
              cyxwiz::BatchShapesText(rows) + ")");
    std::cout << "  a step's error names its batch\n";
}

// A default Tensor counts one element (an empty product): it holds no values.
void CheckDefaultTensorHoldsNoValues() {
    const cyxwiz::Tensor none;
    Check(none.NumElements() == 1, "a default Tensor counts one element, so a count of 0 does not find it");
    Check(!cyxwiz::TensorHasValues(none), "a default Tensor holds no values");
    Check(cyxwiz::TensorHasValues(MakeTensor({1.0f})), "a tensor of one value holds values");
    std::cout << "  a default tensor is not data\n";
}
} // namespace

int main(int argc, char** argv) {
    CheckLivePinRoutes(argc == 2 && std::string(argv[1]) == "--pin-profile");
    CheckSharedAttentionPins();
    cyxwiz::TrainingConfiguration config = LinearConfig();

    cyxwiz::BuiltModel sequential = cyxwiz::BuildSequentialFromConfig(config);
    cyxwiz::BuiltExecutableModel graph = cyxwiz::BuildGraphExecutableFromConfig(config);

    Check(sequential.ok(), "sequential model should build");
    Check(graph.ok(), "linear graph executable should build");
    Check(graph.model->AsSequentialModel() == nullptr,
          "graph executable should not expose itself as a sequential model");

    const auto* graph_model =
        dynamic_cast<cyxwiz::GraphExecutableModel*>(graph.model.get());
    Check(graph_model != nullptr, "builder should return GraphExecutableModel");
    Check(graph_model->LayerNodeIds() == std::vector<int>({2, 3}),
          "graph executable should preserve layer node ids");

    cyxwiz::Tensor input = MakeTensor({-2.0f, 3.0f, -4.0f});
    cyxwiz::Tensor sequential_output = sequential.model->Forward(input);
    cyxwiz::Tensor graph_output = graph.model->Forward(input);
    CheckTensorNear(graph_output, sequential_output,
                    "graph forward should match sequential forward");
    CheckNear(graph_output.At(0, 0), 4.0f, 1e-4f,
              "graph forward should execute TensorAbs -> TensorPow");
    CheckNear(graph_output.At(0, 2), 16.0f, 1e-4f,
              "graph forward should preserve final value");

    const cyxwiz::Tensor* data_cached = graph_model->FindCachedTensor(1, 101);
    Check(data_cached != nullptr, "graph executable should cache data output pin");
    CheckNear(data_cached->At(0, 0), -2.0f, 1e-4f,
              "data cache should preserve original input");

    const cyxwiz::Tensor* abs_cached = graph_model->FindCachedTensor(2, 202);
    Check(abs_cached != nullptr, "graph executable should cache first layer output pin");
    CheckNear(abs_cached->At(0, 0), 2.0f, 1e-4f,
              "first layer cache should hold TensorAbs output");

    const cyxwiz::Tensor* pow_cached = graph_model->FindCachedTensor(3, 302);
    Check(pow_cached != nullptr, "graph executable should cache second layer output pin");
    CheckNear(pow_cached->At(0, 2), 16.0f, 1e-4f,
              "second layer cache should hold TensorPow output");

    const cyxwiz::Tensor* prediction_cached = graph_model->FindCachedTensor(4, 401);
    Check(prediction_cached != nullptr,
          "graph executable should cache loss prediction input pin");
    CheckTensorNear(*prediction_cached, graph_output,
                    "prediction input cache should match model output");

    cyxwiz::Tensor grad = cyxwiz::Tensor::Ones({1, 3});
    cyxwiz::Tensor sequential_backward = sequential.model->Backward(grad);
    cyxwiz::Tensor graph_backward = graph.model->Backward(grad);
    CheckTensorNear(graph_backward, sequential_backward,
                    "graph backward should match sequential backward");

    config.graph_plan.edges.push_back(PlanEdge(1, 101, 3, 301));
    cyxwiz::BuiltExecutableModel rejected =
        cyxwiz::BuildGraphExecutableFromConfig(config);
    Check(!rejected.ok(), "fan-in graph plan should remain rejected");

    config = LinearConfig();
    config.graph_plan.nodes.erase(config.graph_plan.nodes.begin() + 2);
    rejected = cyxwiz::BuildGraphExecutableFromConfig(config);
    Check(!rejected.ok(), "graph plan missing a layer node should be rejected");

    CheckMergeOp(gui::NodeType::Add,
                 {4.0f, 6.0f, 8.0f},
                 {2.0f, 2.0f, 2.0f},
                 "Add");
    CheckMergeOp(gui::NodeType::Multiply,
                 {4.0f, 9.0f, 16.0f},
                 {4.0f, 6.0f, 8.0f},
                 "Multiply");
    CheckMergeOp(gui::NodeType::Average,
                 {2.0f, 3.0f, 4.0f},
                 {1.0f, 1.0f, 1.0f},
                 "Average");
    CheckConcatOp();
    CheckSplitCapture();
    CheckRepeatedDecoderCapture();
    CheckRepeatedPinOrder();
    CheckBinaryMaskOp(gui::NodeType::TensorCompare,
                      {0.0f, 2.0f, -1.0f},
                      {1.0f, 1.0f, 1.0f},
                      "TensorCompare");
    CheckBinaryMaskOp(gui::NodeType::TensorLogicalMask,
                      {0.0f, 2.0f, -1.0f},
                      {0.0f, 1.0f, 1.0f},
                      "TensorLogicalMask");
    CheckGraphFanInArrayFireResidency();
    CheckGraphFanInBackwardArrayFireResidency();
    CheckIndependentGraphFanInArrayFireResidency();
    CheckGraphMaskArrayFireResidency();
    CheckDotOp();
    CheckDotOpArrayFireResidency();
    CheckBatchIsCachedOnce();

    // A source with named parts (TOFIX251 251.13)
    std::cout << "Named parts\n";
    CheckEachPinGetsItsPart();
    CheckDataStepKeepsParts();
    CheckBackwardStopsAtFieldNode();
    CheckPaddingIsMaskedPerPart();
    CheckTargetsAreTheBoundPart();
    CheckStepErrorNamesTheBatch();
    CheckDefaultTensorHoldsNoValues();

    std::cout << "Graph executable model parity passed\n";
    return 0;
}
