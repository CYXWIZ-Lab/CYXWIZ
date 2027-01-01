#include "../src/core/model_builder.h"

#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <arrayfire.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void CheckShape(const cyxwiz::Tensor& tensor,
                const std::vector<size_t>& expected,
                const std::string& message) {
    Check(tensor.Shape() == expected, message);
}

void CheckNear(float actual, float expected, float tolerance, const std::string& message) {
    if (!std::isfinite(actual) || std::fabs(actual - expected) > tolerance) {
        std::cerr << "FAIL: " << message
                  << " actual=" << actual
                  << " expected=" << expected
                  << "\n";
        std::exit(1);
    }
}

cyxwiz::Tensor MakeTensor(const std::vector<size_t>& shape,
                          const std::vector<float>& values) {
    size_t elements = 1;
    for (size_t dim : shape) {
        elements *= dim;
    }
    Check(elements == values.size(), "MakeTensor value count must match shape");
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

cyxwiz::Tensor MakeRangeTensor(const std::vector<size_t>& shape) {
    size_t elements = 1;
    for (size_t dim : shape) {
        elements *= dim;
    }

    std::vector<float> values(elements);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(i);
    }
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

void CheckUnaryModule(cyxwiz::TensorUnaryOp op,
                      const std::vector<float>& input_values,
                      const std::vector<float>& expected_output,
                      const std::vector<float>& expected_backward,
                      const std::string& name,
                      float scalar = 0.0f,
                      float scalar2 = 0.0f) {
    cyxwiz::Tensor input = MakeTensor({1, input_values.size()}, input_values);
    cyxwiz::TensorUnaryModule module(op, scalar, scalar2);

    cyxwiz::Tensor output = module.Forward(input);
    CheckShape(output, {1, input_values.size()}, name + " forward should preserve shape");
    for (size_t i = 0; i < expected_output.size(); ++i) {
        CheckNear(output.At(0, i), expected_output[i], 1e-4f,
                  name + " forward value mismatch");
    }

    cyxwiz::Tensor grad = cyxwiz::Tensor::Ones({1, input_values.size()});
    cyxwiz::Tensor backward = module.Backward(grad);
    CheckShape(backward, {1, input_values.size()}, name + " backward should preserve shape");
    for (size_t i = 0; i < expected_backward.size(); ++i) {
        CheckNear(backward.At(0, i), expected_backward[i], 1e-4f,
                  name + " backward value mismatch");
    }
}

void CheckMaskModule(cyxwiz::TensorMaskOp op,
                     const std::vector<float>& input_values,
                     const std::vector<float>& expected_output,
                     const std::string& name,
                     float scalar = 0.0f) {
    cyxwiz::Tensor input = MakeTensor({1, input_values.size()}, input_values);
    cyxwiz::TensorMaskModule module(op, scalar);

    cyxwiz::Tensor output = module.Forward(input);
    CheckShape(output, {1, input_values.size()}, name + " forward should preserve shape");
    for (size_t i = 0; i < expected_output.size(); ++i) {
        CheckNear(output.At(0, i), expected_output[i], 1e-4f,
                  name + " forward value mismatch");
    }

    cyxwiz::Tensor backward = module.Backward(cyxwiz::Tensor::Ones({1, input_values.size()}));
    CheckShape(backward, {1, input_values.size()}, name + " backward should preserve shape");
    for (size_t i = 0; i < expected_output.size(); ++i) {
        CheckNear(backward.At(0, i), 0.0f, 1e-4f,
                  name + " backward should be zero");
    }
}

void CheckReductionModule(cyxwiz::TensorReductionOp op,
                          int dim,
                          bool keepdim,
                          const std::vector<size_t>& expected_shape,
                          const std::vector<float>& expected_output,
                          const std::vector<float>& expected_backward,
                          const std::string& name) {
    cyxwiz::Tensor input = MakeRangeTensor({2, 2, 3});
    cyxwiz::TensorReductionModule module(op, dim, keepdim);

    cyxwiz::Tensor output = module.Forward(input);
    CheckShape(output, expected_shape, name + " forward shape mismatch");
    for (size_t i = 0; i < expected_output.size(); ++i) {
        CheckNear(output.At(i), expected_output[i], 1e-4f,
                  name + " forward value mismatch");
    }

    cyxwiz::Tensor grad = cyxwiz::Tensor::Ones(expected_shape);
    cyxwiz::Tensor backward = module.Backward(grad);
    CheckShape(backward, {2, 2, 3}, name + " backward shape mismatch");
    for (size_t i = 0; i < expected_backward.size(); ++i) {
        CheckNear(backward.At(i), expected_backward[i], 1e-4f,
                  name + " backward value mismatch");
    }
}

void CheckIndexSelection() {
    cyxwiz::TrainingConfiguration config;
    config.input_size = 6;
    config.output_size = 2;
    config.loss_type = gui::NodeType::MSELoss;
    config.optimizer_type = gui::NodeType::Adam;
    auto& select = config.layers.emplace_back();
    select.type = gui::NodeType::TensorIndexSelect;
    select.node_id = 1;
    select.name = "Select";
    select.input_shape = {2, 3};
    select.output_shape = {1, 3};
    const auto reject = [&](const std::string& dim, const std::string& indices) {
        select.parameters = {{"dim", dim}, {"indices", indices}};
        const auto built = cyxwiz::BuildSequentialFromConfig(config);
        Check(!built.ok() && built.error_message.find("TensorIndexSelect") != std::string::npos,
              "TensorIndexSelect should reject dim=" + dim + ", indices=" + indices + ": " + built.error_message);
    };
    for (const auto* dim : {"0oops", "0.1", "1e0", "nan", "2147483648", "-2147483648", "-3", "2"})
        reject(dim, "0");
    for (const auto* indices : {"", "[]", "0x", "0.9", "0 1", "0,,1", "0,", "[0", "[0][1]", "2147483648",
                                "-2147483648", "-3", "2"})
        reject("0", indices);

    // Building just the selector allocates no input tensor. Even an extent
    // that would narrow to the legal value 1 must fail before the cast.
    constexpr size_t limit = (std::numeric_limits<int>::max)();
    select.input_shape = {limit, 3};
    select.parameters = {{"indices", "-2147483647"}};
    Check(cyxwiz::BuildSequentialFromConfig(config).ok(), "the first negative index at INT_MAX is legal");
    select.input_shape = {limit + 1, 3};
    reject("0", "-1");
    if constexpr (sizeof(size_t) > sizeof(unsigned int)) {
        select.input_shape = {2 * limit + 3, 3};
        reject("0", "0");
    }

    select.input_shape = {2, 3};
    select.parameters = {{"dim", " -2 "}, {"indices", " [ -1 ] "}};
    auto built = cyxwiz::BuildSequentialFromConfig(config);
    Check(built.ok(), "a signed sample axis and index should build: " + built.error_message);
    const auto output = built.model->Forward(MakeRangeTensor({2, 2, 3}));
    CheckShape(output, {2, 1, 3}, "indexing the last step preserves both rows");
    Check(output.At(0) == 3.0f && output.At(5) == 11.0f, "the last step is selected independently per row");

    select.input_shape = {6};
    select.output_shape = {2};
    select.parameters = {{"indices", "[+00, -1]"}};
    auto& dense = config.layers.emplace_back();
    dense.type = gui::NodeType::Dense;
    dense.name = "Head";
    dense.node_id = 2;
    dense.units = 2;
    dense.input_shape = {2};
    dense.output_shape = {2};
    auto head = cyxwiz::BuildSequentialFromConfig(config);
    Check(head.ok(), "a Dense reading two selected features should build: " + head.error_message);
    CheckShape(head.model->Forward(MakeRangeTensor({2, 6})), {2, 2}, "Dense reads just the two selected features");
}

void CheckSelectionGradients(const char* path) {
    using namespace cyxwiz;
    nlohmann::json trace = nlohmann::json::array();
    auto check = [&](std::vector<size_t> shape, int dim, std::vector<int> indices) {
        const size_t axis = static_cast<size_t>(dim < 0 ? static_cast<int>(shape.size()) + dim : dim + 1);
        auto out_shape = shape;
        out_shape[axis] = indices.size();
        TensorShapeModule module(TensorShapeOp::IndexSelect, {}, dim, indices);
        auto x = Tensor::FromRowMajorFlatArray(MakeRangeTensor(shape).GetRowMajorFlatArray(), shape);
        auto dy = Tensor::FromRowMajorFlatArray(MakeRangeTensor(out_shape).GetRowMajorFlatArray() * 0.25f - 3.5f,
                                                 out_shape);
        const Tensor y = module.Forward(x);
        const Tensor dx = module.Backward(dy);
        CheckShape(y, out_shape, "selection output shape");
        CheckShape(dx, shape, "selection gradient shape");
        Check(!x.HasCurrentHostData() && !y.HasCurrentHostData() && !dy.HasCurrentHostData() &&
              !dx.HasCurrentHostData(), "IndexSelect must keep data and gradients on ArrayFire");

        size_t stride = 1;
        for (size_t i = axis + 1; i < shape.size(); ++i) stride *= shape[i];
        std::vector<float> expected(x.NumElements(), 0.f);
        for (size_t i = 0; i < y.NumElements(); ++i) {
            int index = indices[(i / stride) % indices.size()];
            if (index < 0) index += static_cast<int>(shape[axis]);
            const size_t at = (i / stride / indices.size() * shape[axis] + static_cast<size_t>(index)) * stride
                              + i % stride;
            Check(y.At(i) == x.At(at), "selection must preserve row-major slices");
            expected[at] += dy.At(i);
        }
        for (size_t i = 0; i < expected.size(); ++i)
            Check(dx.At(i) == expected[i], "gradient must sum every contribution at each selected position");
        if (path) {
            auto values = [](const Tensor& t) {
                const auto* p = t.ReadData<float>();
                return std::vector<float>(p, p + t.NumElements());
            };
            trace.push_back({{"shape", shape}, {"dim", dim}, {"indices", indices},
                             {"x", values(x)}, {"y", values(y)}, {"dy", values(dy)}, {"dx", values(dx)}});
        }
    };
    check({2, 8, 32}, 0, {0});
    check({1, 3, 5}, -1, {3, 0, -2, -1});
    check({2, 4, 3}, 0, {2, 0, -2, 1, 0});
    check({3, 1}, 0, {0, -1, 0});
    check({1, 4}, 0, {-1, 0, 1});
    check({2, 3, 4, 5}, 1, {3, 1, -1});
    check({2, 3, 4, 5}, 2, {4, 1, 2, 1});
    check({2, 2, 3, 4, 2}, 1, {0, 1, -3});
    if (path) {
        std::ofstream out(path);
        out << trace;
        out.close();
        Check(out.good(), "unable to write selection trace");
    }

    auto reject = [](auto attempt, const char* reason) {
        try { attempt(); } catch (const std::exception&) { return; }
        Check(false, reason);
    };
    TensorShapeModule select(TensorShapeOp::IndexSelect, {}, 0, {2, 0});
    const auto input = MakeRangeTensor({2, 3});
    const auto grad = MakeRangeTensor({2, 2});
    reject([&] { select.Backward(grad); }, "selection backward requires a forward pass");
    select.Forward(input);
    reject([&] { select.Backward(MakeRangeTensor({1, 4})); }, "selection gradient axes must match");
    reject([&] { select.Forward(grad); }, "an invalid index must fail");
    reject([&] { select.Backward(grad); }, "a failed selection must clear the old gradient route");
    select.Forward(input);
    CheckShape(select.Backward(grad), {2, 3}, "selection should recover on a new valid batch");
    reject([&] { select.Backward(Tensor::Ones({2, 2}, DataType::Int32)); },
           "integer labels must not be treated as differentiable gradients");
    const size_t too_large = static_cast<size_t>(std::numeric_limits<int>::max()) + 1;
    reject([&] { select.Forward(Tensor(std::vector<size_t>{0, too_large})); },
           "check the selected extent before narrowing");

    if (af::isDoubleAvailable(af::getDevice())) {
        // Scalar At/Set used to lose the low bit before adding the negative alias.
        TensorShapeModule precise(TensorShapeOp::IndexSelect, {}, 0, {1, 0, -2});
        const double values[] = {16777217., 0.5, -16777216.};
        const Tensor data({1, 3}, values, DataType::Float64);
        precise.Forward(data);
        const auto dx = precise.Backward(data);
        Check(dx.GetDataType() == DataType::Float64 && dx.ReadData<double>()[1] == 1.,
              "Float64 selection gradients must not round through Float32");
    }

    ReshapeModule reshape({3});
    reshape.Forward(input);
    reject([&] { reshape.Backward(MakeRangeTensor({1, 6})); }, "reshape gradient must preserve the batch");
    reject([&] { reshape.Forward(grad); }, "invalid reshape should fail");
    reject([&] { reshape.Backward(grad); }, "a failed reshape must clear the old gradient route");
}

void BenchmarkSelection() {
    using namespace cyxwiz;
    using Clock = std::chrono::steady_clock;
    const Tensor x = MakeRangeTensor({16, 64, 128});
    x.GetSemanticArray().eval();
    auto measure = [&](const char* mode, std::vector<int> indices) {
        TensorShapeModule module(TensorShapeOp::IndexSelect, {}, 0, indices);
        const std::vector<size_t> shape{16, indices.size(), 128};
        const auto values = af::constant(1.f, 16, static_cast<dim_t>(indices.size()), 128);
        values.eval();
        double first = 0;
        std::vector<double> timings;
        Tensor dx;
        for (int i = 0; i < 14; ++i) {
            const Tensor dy = Tensor::FromSemanticArray(values, shape);
            af::sync();
            const auto start = Clock::now();
            const auto y = module.Forward(x);
            dx = module.Backward(dy);
            af::sync();
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            CheckShape(y, shape, "benchmark selection shape");
            if (i == 0) first = ms;
            if (i >= 3) timings.push_back(ms);
        }
        std::sort(timings.begin(), timings.end());
        std::cout << nlohmann::json{{"mode", mode}, {"shape", x.Shape()}, {"indices", indices},
                                    {"first_ms", first}, {"median_ms", timings[timings.size() / 2]},
                                    {"host_gradient", dx.HasCurrentHostData()}} << '\n';
        Check(af::sum<float>(dx.GetSemanticArray()) == static_cast<float>(16 * indices.size() * 128),
              "benchmark must preserve the total gradient");
    };
    measure("first", {0});
    measure("unique", {4, 0, 8, 12, 3, 7, 11, 19});
    measure("repeated", {4, 0, 8, 12, 4, 7, 8, 19});
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--bench-select") {
        BenchmarkSelection();
        return 0;
    }
    Check(argc == 1 || (argc == 3 && std::string(argv[1]) == "--dump-select"),
          "usage: test_tensor_reshape_runtime_contract [--dump-select trace.json | --bench-select]");
    CheckSelectionGradients(argc == 3 ? argv[2] : nullptr);
    CheckIndexSelection();
    {
        cyxwiz::Tensor input = MakeRangeTensor({2, 6});
        cyxwiz::ReshapeModule reshape({2, 3});

        cyxwiz::Tensor output = reshape.Forward(input);
        CheckShape(output, {2, 2, 3}, "ReshapeModule should preserve batch dimension");
        Check(output.At(1, 1, 2) == 11.0f, "ReshapeModule should preserve row-major values");

        cyxwiz::Tensor grad = MakeRangeTensor({2, 2, 3});
        cyxwiz::Tensor backward = reshape.Backward(grad);
        CheckShape(backward, {2, 6}, "ReshapeModule backward should restore original shape");
        Check(backward.At(11) == 11.0f, "ReshapeModule backward should preserve values");
    }

    {
        cyxwiz::Tensor input = MakeRangeTensor({2, 2, 3});
        cyxwiz::PermuteModule permute({1, 0});

        cyxwiz::Tensor output = permute.Forward(input);
        CheckShape(output, {2, 3, 2}, "PermuteModule should preserve batch dimension");
        Check(output.At(0, 2, 1) == input.At(0, 1, 2),
              "PermuteModule should reorder sample dimensions");

        cyxwiz::Tensor backward = permute.Backward(output);
        CheckShape(backward, {2, 2, 3}, "PermuteModule backward should invert shape");
        Check(backward.At(1, 1, 2) == input.At(1, 1, 2),
              "PermuteModule backward should invert data order");
    }

    {
        cyxwiz::Tensor input = MakeRangeTensor({2, 1, 3});
        cyxwiz::TensorShapeModule broadcast(cyxwiz::TensorShapeOp::BroadcastTo,
                                            {2, 3});

        cyxwiz::Tensor output = broadcast.Forward(input);
        CheckShape(output, {2, 2, 3}, "TensorBroadcastTo forward shape mismatch");
        CheckNear(output.At(0, 1, 2), input.At(0, 0, 2), 1e-4f,
                  "TensorBroadcastTo should repeat along expanded sample axes");

        cyxwiz::Tensor backward = broadcast.Backward(cyxwiz::Tensor::Ones({2, 2, 3}));
        CheckShape(backward, {2, 1, 3}, "TensorBroadcastTo backward shape mismatch");
        for (size_t i = 0; i < backward.NumElements(); ++i) {
            CheckNear(backward.At(i), 2.0f, 1e-4f,
                      "TensorBroadcastTo backward should sum expanded gradients");
        }

        cyxwiz::TensorShapeModule expand(cyxwiz::TensorShapeOp::Expand, {2, 3});
        cyxwiz::Tensor expanded = expand.Forward(input);
        CheckShape(expanded, {2, 2, 3}, "TensorExpand forward shape mismatch");
        cyxwiz::Tensor expand_backward = expand.Backward(cyxwiz::Tensor::Ones({2, 2, 3}));
        CheckShape(expand_backward, {2, 1, 3}, "TensorExpand backward shape mismatch");
        CheckNear(expand_backward.At(5), 2.0f, 1e-4f,
                  "TensorExpand backward should sum expanded gradients");

        cyxwiz::Tensor select_input = MakeRangeTensor({2, 3});
        cyxwiz::TensorShapeModule select(cyxwiz::TensorShapeOp::IndexSelect,
                                         {},
                                         0,
                                         {2, 0, 2});
        cyxwiz::Tensor selected = select.Forward(select_input);
        CheckShape(selected, {2, 3}, "TensorIndexSelect forward shape mismatch");
        CheckNear(selected.At(0, 0), 2.0f, 1e-4f,
                  "TensorIndexSelect should gather selected sample values");
        CheckNear(selected.At(1, 2), 5.0f, 1e-4f,
                  "TensorIndexSelect should gather duplicate selected values");

        cyxwiz::Tensor select_backward = select.Backward(cyxwiz::Tensor::Ones({2, 3}));
        CheckShape(select_backward, {2, 3}, "TensorIndexSelect backward shape mismatch");
        CheckNear(select_backward.At(0, 0), 1.0f, 1e-4f,
                  "TensorIndexSelect backward should scatter selected gradients");
        CheckNear(select_backward.At(0, 1), 0.0f, 1e-4f,
                  "TensorIndexSelect backward should leave unselected values at zero");
        CheckNear(select_backward.At(0, 2), 2.0f, 1e-4f,
                  "TensorIndexSelect backward should accumulate duplicate indices");
    }

    {
        CheckUnaryModule(cyxwiz::TensorUnaryOp::Abs,
                         {-2.0f, 0.0f, 3.0f},
                         {2.0f, 0.0f, 3.0f},
                         {-1.0f, 0.0f, 1.0f},
                         "TensorAbs");

        CheckUnaryModule(cyxwiz::TensorUnaryOp::Exp,
                         {0.0f, 1.0f},
                         {1.0f, std::exp(1.0f)},
                         {1.0f, std::exp(1.0f)},
                         "TensorExp");

        CheckUnaryModule(cyxwiz::TensorUnaryOp::Log,
                         {1.0f, std::exp(1.0f)},
                         {0.0f, 1.0f},
                         {1.0f, 1.0f / std::exp(1.0f)},
                         "TensorLog");

        CheckUnaryModule(cyxwiz::TensorUnaryOp::Sqrt,
                         {1.0f, 4.0f},
                         {1.0f, 2.0f},
                         {0.5f, 0.25f},
                         "TensorSqrt");

        CheckUnaryModule(cyxwiz::TensorUnaryOp::Sign,
                         {-2.0f, 0.0f, 3.0f},
                         {-1.0f, 0.0f, 1.0f},
                         {0.0f, 0.0f, 0.0f},
                         "TensorSign");

        CheckUnaryModule(cyxwiz::TensorUnaryOp::Pow,
                         {2.0f, 3.0f},
                         {8.0f, 27.0f},
                         {12.0f, 27.0f},
                         "TensorPow",
                         3.0f);

        CheckUnaryModule(cyxwiz::TensorUnaryOp::Clip,
                         {-1.0f, 0.5f, 2.0f},
                         {0.0f, 0.5f, 1.0f},
                         {0.0f, 1.0f, 0.0f},
                         "TensorClip",
                         0.0f,
                         1.0f);

        CheckMaskModule(cyxwiz::TensorMaskOp::CompareGreater,
                        {-1.0f, 0.0f, 2.0f},
                        {0.0f, 0.0f, 1.0f},
                        "TensorCompareGreater",
                        0.5f);

        CheckMaskModule(cyxwiz::TensorMaskOp::CompareEqual,
                        {-1.0f, 0.0f, 2.0f},
                        {0.0f, 1.0f, 0.0f},
                        "TensorCompareEqual",
                        0.0f);

        CheckMaskModule(cyxwiz::TensorMaskOp::LogicalNot,
                        {0.0f, 1.0f, -2.0f},
                        {1.0f, 0.0f, 0.0f},
                        "TensorLogicalNot");
    }

    {
        CheckReductionModule(cyxwiz::TensorReductionOp::Sum,
                             -1,
                             false,
                             {2, 1},
                             {15.0f, 51.0f},
                             {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                              1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
                             "TensorSumAll");

        CheckReductionModule(cyxwiz::TensorReductionOp::Mean,
                             -1,
                             false,
                             {2, 1},
                             {2.5f, 8.5f},
                             {1.0f / 6.0f, 1.0f / 6.0f, 1.0f / 6.0f,
                              1.0f / 6.0f, 1.0f / 6.0f, 1.0f / 6.0f,
                              1.0f / 6.0f, 1.0f / 6.0f, 1.0f / 6.0f,
                              1.0f / 6.0f, 1.0f / 6.0f, 1.0f / 6.0f},
                             "TensorMeanAll");

        CheckReductionModule(cyxwiz::TensorReductionOp::Max,
                             -1,
                             false,
                             {2, 1},
                             {5.0f, 11.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                              0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f},
                             "TensorMaxAll");

        CheckReductionModule(cyxwiz::TensorReductionOp::Min,
                             -1,
                             false,
                             {2, 1},
                             {0.0f, 6.0f},
                             {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                              1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                             "TensorMinAll");

        CheckReductionModule(cyxwiz::TensorReductionOp::Sum,
                             1,
                             false,
                             {2, 2},
                             {3.0f, 12.0f, 21.0f, 30.0f},
                             {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                              1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
                             "TensorSumDim");

        CheckReductionModule(cyxwiz::TensorReductionOp::Max,
                             1,
                             false,
                             {2, 2},
                             {2.0f, 5.0f, 8.0f, 11.0f},
                             {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f,
                              0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f},
                             "TensorMaxDim");

        CheckReductionModule(cyxwiz::TensorReductionOp::Prod,
                             -1,
                             false,
                             {2, 1},
                             {0.0f, 332640.0f},
                             {120.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                              55440.0f, 47520.0f, 41580.0f, 36960.0f,
                              33264.0f, 30240.0f},
                             "TensorProdAll");

        CheckReductionModule(cyxwiz::TensorReductionOp::Var,
                             -1,
                             false,
                             {2, 1},
                             {2.9166667f, 2.9166667f},
                             {-0.8333333f, -0.5f, -0.1666667f,
                              0.1666667f, 0.5f, 0.8333333f,
                              -0.8333333f, -0.5f, -0.1666667f,
                              0.1666667f, 0.5f, 0.8333333f},
                             "TensorVarAll");

        CheckReductionModule(cyxwiz::TensorReductionOp::Std,
                             -1,
                             false,
                             {2, 1},
                             {1.7078252f, 1.7078252f},
                             {-0.2439750f, -0.1463850f, -0.0487950f,
                              0.0487950f, 0.1463850f, 0.2439750f,
                              -0.2439750f, -0.1463850f, -0.0487950f,
                              0.0487950f, 0.1463850f, 0.2439750f},
                             "TensorStdAll");

        cyxwiz::Tensor tied = MakeTensor({1, 4}, {2.0f, 2.0f, 1.0f, 0.0f});
        cyxwiz::TensorReductionModule tied_max(cyxwiz::TensorReductionOp::Max,
                                               -1,
                                               false);
        cyxwiz::Tensor tied_output = tied_max.Forward(tied);
        CheckShape(tied_output, {1, 1}, "TensorMax tied forward shape mismatch");
        CheckNear(tied_output.At(0), 2.0f, 1e-4f,
                  "TensorMax tied forward value mismatch");
        cyxwiz::Tensor tied_backward = tied_max.Backward(cyxwiz::Tensor::Ones({1, 1}));
        CheckShape(tied_backward, {1, 4}, "TensorMax tied backward shape mismatch");
        CheckNear(tied_backward.At(0), 0.5f, 1e-4f,
                  "TensorMax tied backward first value mismatch");
        CheckNear(tied_backward.At(1), 0.5f, 1e-4f,
                  "TensorMax tied backward second value mismatch");
        CheckNear(tied_backward.At(2), 0.0f, 1e-4f,
                  "TensorMax tied backward non-max value mismatch");
        CheckNear(tied_backward.At(3), 0.0f, 1e-4f,
                  "TensorMax tied backward non-max value mismatch");
    }

    {
        cyxwiz::TrainingConfiguration config;
        config.input_size = 6;
        config.output_size = 6;
        config.loss_type = gui::NodeType::MSELoss;
        config.optimizer_type = gui::NodeType::Adam;

        cyxwiz::CompiledLayer reshape;
        reshape.type = gui::NodeType::Reshape;
        reshape.node_id = 1;
        reshape.name = "Reshape";
        reshape.input_shape = {6};
        reshape.output_shape = {1, 6};

        cyxwiz::CompiledLayer squeeze;
        squeeze.type = gui::NodeType::Squeeze;
        squeeze.node_id = 2;
        squeeze.name = "Squeeze";
        squeeze.input_shape = {1, 6};
        squeeze.output_shape = {6};

        cyxwiz::CompiledLayer unsqueeze;
        unsqueeze.type = gui::NodeType::Unsqueeze;
        unsqueeze.node_id = 3;
        unsqueeze.name = "Unsqueeze";
        unsqueeze.input_shape = {6};
        unsqueeze.output_shape = {6, 1};

        cyxwiz::CompiledLayer permute;
        permute.type = gui::NodeType::Permute;
        permute.node_id = 4;
        permute.name = "Permute";
        permute.input_shape = {6, 1};
        permute.output_shape = {1, 6};
        permute.dims = {1, 0};

        cyxwiz::CompiledLayer view;
        view.type = gui::NodeType::View;
        view.node_id = 5;
        view.name = "View";
        view.input_shape = {1, 6};
        view.output_shape = {3, 2};

        cyxwiz::CompiledLayer broadcast;
        broadcast.type = gui::NodeType::TensorBroadcastTo;
        broadcast.node_id = 6;
        broadcast.name = "TensorBroadcastTo";
        broadcast.input_shape = {3, 2};
        broadcast.output_shape = {1, 3, 2};
        broadcast.parameters = {{"shape", "1,3,2"}};

        cyxwiz::CompiledLayer expand;
        expand.type = gui::NodeType::TensorExpand;
        expand.node_id = 7;
        expand.name = "TensorExpand";
        expand.input_shape = {1, 3, 2};
        expand.output_shape = {2, 3, 2};
        expand.parameters = {{"shape", "2,3,2"}};

        cyxwiz::CompiledLayer index_select;
        index_select.type = gui::NodeType::TensorIndexSelect;
        index_select.node_id = 8;
        index_select.name = "TensorIndexSelect";
        index_select.input_shape = {2, 3, 2};
        index_select.output_shape = {2, 3, 2};
        index_select.parameters = {{"dim", "0"}, {"indices", "1,0"}};

        cyxwiz::CompiledLayer abs;
        abs.type = gui::NodeType::TensorAbs;
        abs.node_id = 9;
        abs.name = "TensorAbs";
        abs.input_shape = {2, 3, 2};
        abs.output_shape = {2, 3, 2};

        cyxwiz::CompiledLayer exp;
        exp.type = gui::NodeType::TensorExp;
        exp.node_id = 10;
        exp.name = "TensorExp";
        exp.input_shape = {2, 3, 2};
        exp.output_shape = {2, 3, 2};

        cyxwiz::CompiledLayer log;
        log.type = gui::NodeType::TensorLog;
        log.node_id = 11;
        log.name = "TensorLog";
        log.input_shape = {2, 3, 2};
        log.output_shape = {2, 3, 2};

        cyxwiz::CompiledLayer sqrt;
        sqrt.type = gui::NodeType::TensorSqrt;
        sqrt.node_id = 12;
        sqrt.name = "TensorSqrt";
        sqrt.input_shape = {2, 3, 2};
        sqrt.output_shape = {2, 3, 2};

        cyxwiz::CompiledLayer pow;
        pow.type = gui::NodeType::TensorPow;
        pow.node_id = 13;
        pow.name = "TensorPow";
        pow.input_shape = {2, 3, 2};
        pow.output_shape = {2, 3, 2};
        pow.parameters = {{"exponent", "2.0"}};

        cyxwiz::CompiledLayer clip;
        clip.type = gui::NodeType::TensorClip;
        clip.node_id = 14;
        clip.name = "TensorClip";
        clip.input_shape = {2, 3, 2};
        clip.output_shape = {2, 3, 2};
        clip.parameters = {{"min", "0.0"}, {"max", "10.0"}};

        cyxwiz::CompiledLayer sign;
        sign.type = gui::NodeType::TensorSign;
        sign.node_id = 15;
        sign.name = "TensorSign";
        sign.input_shape = {2, 3, 2};
        sign.output_shape = {2, 3, 2};

        cyxwiz::CompiledLayer compare;
        compare.type = gui::NodeType::TensorCompare;
        compare.node_id = 16;
        compare.name = "TensorCompare";
        compare.input_shape = {2, 3, 2};
        compare.output_shape = {2, 3, 2};
        compare.parameters = {{"op", ">"}, {"scalar", "0.5"}};

        cyxwiz::CompiledLayer logical_not;
        logical_not.type = gui::NodeType::TensorLogicalMask;
        logical_not.node_id = 17;
        logical_not.name = "TensorLogicalMask";
        logical_not.input_shape = {2, 3, 2};
        logical_not.output_shape = {2, 3, 2};
        logical_not.parameters = {{"op", "not"}};

        cyxwiz::CompiledLayer max;
        max.type = gui::NodeType::TensorMax;
        max.node_id = 18;
        max.name = "TensorMax";
        max.input_shape = {2, 3, 2};
        max.output_shape = {1};
        max.parameters = {{"dim", "-1"}, {"keepdim", "false"}};

        cyxwiz::CompiledLayer min;
        min.type = gui::NodeType::TensorMin;
        min.node_id = 19;
        min.name = "TensorMin";
        min.input_shape = {1};
        min.output_shape = {1};
        min.parameters = {{"dim", "-1"}, {"keepdim", "false"}};

        cyxwiz::CompiledLayer mean;
        mean.type = gui::NodeType::TensorMean;
        mean.node_id = 20;
        mean.name = "TensorMean";
        mean.input_shape = {1};
        mean.output_shape = {1};
        mean.parameters = {{"dim", "-1"}, {"keepdim", "false"}};

        cyxwiz::CompiledLayer sum;
        sum.type = gui::NodeType::TensorSum;
        sum.node_id = 21;
        sum.name = "TensorSum";
        sum.input_shape = {1};
        sum.output_shape = {1};
        sum.parameters = {{"dim", "-1"}, {"keepdim", "false"}};

        cyxwiz::CompiledLayer prod;
        prod.type = gui::NodeType::TensorProd;
        prod.node_id = 22;
        prod.name = "TensorProd";
        prod.input_shape = {1};
        prod.output_shape = {1};
        prod.parameters = {{"dim", "-1"}, {"keepdim", "false"}};

        cyxwiz::CompiledLayer var;
        var.type = gui::NodeType::TensorVar;
        var.node_id = 23;
        var.name = "TensorVar";
        var.input_shape = {1};
        var.output_shape = {1};
        var.parameters = {{"dim", "-1"}, {"keepdim", "false"}};

        cyxwiz::CompiledLayer std;
        std.type = gui::NodeType::TensorStd;
        std.node_id = 24;
        std.name = "TensorStd";
        std.input_shape = {1};
        std.output_shape = {1};
        std.parameters = {{"dim", "-1"}, {"keepdim", "false"}};

        config.layers = {
            reshape, squeeze, unsqueeze, permute, view,
            broadcast, expand, index_select,
            abs, exp, log, sqrt, pow, clip, sign,
            compare, logical_not, max, min,
            mean, sum, prod, var, std
        };

        cyxwiz::BuiltModel built = cyxwiz::BuildSequentialFromConfig(config);
        Check(built.ok(), "BuildSequentialFromConfig should build bounded tensor op modules");

        cyxwiz::Tensor input = MakeTensor({2, 6}, {
            1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
            7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f
        });
        cyxwiz::Tensor output = built.model->Forward(input);
        CheckShape(output, {2, 1}, "Sequential tensor op forward shape mismatch");
        CheckNear(output.At(1, 0), 0.0f, 1e-4f,
                  "Sequential tensor ops should transform and reduce values");

        cyxwiz::Tensor grad = MakeRangeTensor({2, 1});
        cyxwiz::Tensor backward = built.model->Backward(grad);
        CheckShape(backward, {2, 6}, "Sequential tensor op backward shape mismatch");
        Check(std::isfinite(backward.At(11)),
              "Sequential tensor backward should produce finite gradients");
    }

    {
        // A Flatten whose input shape the compiler lost (its "output" is then
        // the empty product, 1): the Dense after it keeps the running width.
        cyxwiz::TrainingConfiguration config;
        config.input_size = 6;
        config.output_size = 3;
        config.loss_type = gui::NodeType::MSELoss;
        config.optimizer_type = gui::NodeType::Adam;
        cyxwiz::CompiledLayer flatten;
        flatten.type = gui::NodeType::Flatten;
        flatten.node_id = 1;
        flatten.name = "Flatten";
        flatten.output_shape = {1};
        cyxwiz::CompiledLayer dense;
        dense.type = gui::NodeType::Dense;
        dense.node_id = 2;
        dense.name = "Dense";
        dense.units = 3;
        config.layers = {flatten, dense};
        cyxwiz::BuiltModel built = cyxwiz::BuildSequentialFromConfig(config);
        Check(built.ok(), "a Flatten with no known input shape still builds: " + built.error_message);
        size_t weights = 0;
        for (const auto& [name, tensor] : built.model->GetParameters()) weights += tensor.NumElements();
        Check(weights == 3 * 6 + 3, "the Dense after it reads the running width, 6 (got " + std::to_string(weights) +
                                         " parameters, 3 x 6 + 3 expected)");
    }

    {
        // A layer type the builder has no module for fails the build: built
        // without it, the layers after it would read the wrong weights.
        cyxwiz::TrainingConfiguration config;
        config.input_size = 6;
        config.output_size = 3;
        config.loss_type = gui::NodeType::MSELoss;
        config.optimizer_type = gui::NodeType::Adam;
        cyxwiz::CompiledLayer unknown;
        unknown.type = gui::NodeType::SQLQuery;
        unknown.node_id = 1;
        unknown.name = "Query";
        cyxwiz::CompiledLayer dense;
        dense.type = gui::NodeType::Dense;
        dense.node_id = 2;
        dense.name = "Dense";
        dense.units = 3;
        config.layers = {unknown, dense};
        cyxwiz::BuiltModel built = cyxwiz::BuildSequentialFromConfig(config);
        Check(!built.ok(), "a layer type with no model module must fail the build");
        Check(built.error_message.find("'Query'") != std::string::npos &&
                  built.error_message.find("has no model module") != std::string::npos,
              "the build error names the layer: " + built.error_message);
    }

    std::cout << "Tensor runtime contract passed\n";
    return 0;
}
