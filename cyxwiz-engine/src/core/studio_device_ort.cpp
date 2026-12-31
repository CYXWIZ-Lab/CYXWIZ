// This process must never link the engine's ONNX exporter. Some runtime
// distributions use a different copy of the very same Protobuf descriptors.
#include "studio_device_exchange.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <onnxruntime_cxx_api.h>
#include <vector>

namespace {
using namespace cyxwiz::device_compare::ipc;
using Clock = std::chrono::steady_clock;
int Evaluate(Ort::Env& env, Buffer& buffer) {
    auto* header = buffer.Take<Job>();
    const auto [length, rows, features, count, times] = *header;
    if (!count || count > 128 || !rows || rows > 4096 || !features || features > 1048576 / rows)
        return 2;
    auto* bytes = buffer.Take<char>(length);
    auto* root = buffer.Take<float>(rows * features);
    std::vector<std::string> labels;
    std::vector<const char*> names;
    std::vector<uint32_t> columns;
    std::vector<float*> dest;
    for (uint32_t i = 0; i < count; ++i) {
        const auto out = *buffer.Take<Output>();
        if (!out.cols || out.cols > 1048576 / rows)
            return 2;
        labels.push_back(Name(out.node, out.pin));
        columns.push_back(out.cols);
        dest.push_back(buffer.Take<float>(rows * out.cols));
    }
    for (auto& s : labels)
        names.push_back(s.c_str());

    Ort::SessionOptions opt;
    opt.SetIntraOpNumThreads(1);
    opt.SetInterOpNumThreads(1);
    opt.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    opt.DisableCpuMemArena();
    Ort::Session session(env, bytes, length, opt);
    if (session.GetInputCount() != 1 || session.GetOutputCount() != count)
        return 3;
    const int64_t shape[] = {rows, features};
    const char* input = "prepared";
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(memory, root, size_t(rows) * features, shape, 2);
    for (int trial = -1; trial < 3; ++trial) {
        const auto start = Clock::now();
        auto values = session.Run(Ort::RunOptions{nullptr}, &input, &tensor, 1, names.data(), names.size());
        for (size_t j = 0; j < count; ++j) {
            auto info = values[j].GetTensorTypeAndShapeInfo();
            if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                info.GetShape() != std::vector<int64_t>{rows, columns[j]})
                return 3;
            auto* data = values[j].GetTensorData<float>();
            const size_t n = rows * columns[j];
            if (trial == 0)
                std::copy_n(data, n, dest[j]);
            if (trial > 0)
                for (size_t k = 0; k < n; ++k)
                    if (data[k] != dest[j][k] && !(std::isnan(data[k]) && std::isnan(dest[j][k])))
                        return 4;
        }
        if (trial >= 0)
            header->times[trial] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3)
        return 2;
    const size_t size = std::stoul(argv[2]);
    Exchange region(argv[1], size, false);
    if (!region.Data())
        return 2;
    Buffer buffer(region.Data(), size);
    auto batch = *buffer.Take<Batch>();
    if (batch.version != 1 || !batch.jobs || batch.jobs > 129)
        return 2;
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "Studio comparison");
    for (uint32_t i = 0; i < batch.jobs; ++i) {
        if (int error = Evaluate(env, buffer))
            return error;
    }
    return buffer.Size() == size ? 0 : 2;
} catch (...) {
    return 5;
}
