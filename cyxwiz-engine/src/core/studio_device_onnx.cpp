#include "studio_device_onnx.h"
#include <stdexcept>

#ifdef CYXWIZ_STUDIO_ONNX
#include "child_process.h"
#include "studio_device_exchange.h"
#include "user_folders.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <onnx/onnx_pb.h>
#include <random>
#include <sstream>
#include <thread>

namespace cyxwiz::device_compare {
namespace {
using Clock = std::chrono::steady_clock;
using std::to_string;
void Check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
std::string Name(const Boundary& c) { return ipc::Name(c.node, c.pin); }
void Shape(onnx::ValueInfoProto* v, const std::string& name, size_t n, size_t features) {
    v->set_name(name);
    auto* type = v->mutable_type()->mutable_tensor_type();
    type->set_elem_type(onnx::TensorProto::FLOAT);
    for (auto d : {n, features})
        type->mutable_shape()->add_dim()->set_dim_value(int64_t(d));
}
void Parameter(onnx::GraphProto& graph, const std::string& key, const std::vector<float>& data, size_t rows,
               size_t cols = 0) {
    auto* t = graph.add_initializer();
    t->set_name(key);
    t->set_data_type(onnx::TensorProto::FLOAT);
    t->add_dims(int64_t(rows));
    if (cols)
        t->add_dims(int64_t(cols));
    t->set_raw_data(data.data(), data.size() * sizeof(float));
}
// Fuse only explicit Dense -> ReLU pairs with no side consumer of the Dense
// output. Never claim that an optimized or output-only artifact exposes hidden
// activations.
void Map(Result& r, Route route) {
    auto& calls = r.calls;
    for (auto& c : calls) {
        c.operation = c.relu ? "Relu" : "Gemm";
        if (route == Route::Outputs && !c.terminal)
            c.operation = "Target unavailable";
        else
            c.target = Name(c);
    }
    if (route != Route::Fused)
        return;
    bool any = false;
    for (size_t i = 0; i < calls.size(); ++i) {
        auto& c = calls[i];
        if (!c.relu || c.parent < 0 || calls[c.parent].relu)
            continue;
        if (std::count_if(calls.begin(), calls.end(), [&](const auto& v) { return v.parent == c.parent; }) !=
            1)
            continue;
        auto& dense = calls[c.parent];
        dense.target.clear();
        dense.operation = "Inside group with #" + to_string(c.node);
        c.operation = "FusedGemm";
        c.group = c.parent;
        any = true;
    }
    Check(any, "No unshared Dense and ReLU pair can be fused. Choose ONNX mapped.");
}
struct Graph {
    std::string bytes;
    const std::vector<float>* input;
    std::vector<size_t> outputs;
};
Graph Build(Result& r, const std::vector<Input>& data, Route route, const std::atomic_bool& cancel,
            int isolated = -1) {
    Check(!cancel, "Comparison cancelled.");
    onnx::ModelProto artifact;
    artifact.set_ir_version(8);
    artifact.set_producer_name("CyxWiz Studio fixed evaluation");
    artifact.add_opset_import()->set_version(17);
    if (route == Route::Fused) {
        auto* ext = artifact.add_opset_import();
        ext->set_domain("com.microsoft");
        ext->set_version(1);
    }
    auto& graph = *artifact.mutable_graph();
    graph.set_name(isolated >= 0 ? "isolated_call" : "recorded_graph");
    std::vector<size_t> outputs;
    const size_t first = isolated < 0 ? 0 : size_t(isolated);
    const size_t end = isolated < 0 ? r.calls.size() : first + 1;
    const auto& root = data[first].x;
    const auto rows = r.calls[first].rows;
    Shape(graph.add_input(), "prepared", rows, root.size() / rows);
    for (size_t i = first; i < end; ++i) {
        const auto& c = r.calls[i];
        if (route == Route::Fused && c.target.empty())
            continue;
        const size_t op = c.Fused() ? size_t(c.group) : i;
        const auto& layer = r.calls[op];
        const auto& in = data[op];
        auto* node = graph.add_node();
        const auto name = Name(c);
        node->set_name(name);
        node->set_op_type(c.Fused() ? "FusedGemm" : layer.relu ? "Relu" : "Gemm");
        node->add_input(isolated >= 0 || layer.parent < 0 ? "prepared" : Name(r.calls[layer.parent]));
        if (!layer.relu) {
            Parameter(graph, name + "_W", in.weights, c.cols, in.x.size() / rows);
            Parameter(graph, name + "_B", in.bias, c.cols);
            node->add_input(name + "_W");
            node->add_input(name + "_B");
            auto* attr = node->add_attribute();
            attr->set_name("transB");
            attr->set_type(onnx::AttributeProto::INT);
            attr->set_i(1);
        }
        if (c.Fused()) {
            node->set_domain("com.microsoft");
            auto* attr = node->add_attribute();
            attr->set_name("activation");
            attr->set_type(onnx::AttributeProto::STRING);
            attr->set_s("Relu");
        }
        node->add_output(name);
        if (!c.target.empty()) {
            Shape(graph.add_output(), name, rows, c.cols);
            outputs.push_back(i);
        }
    }
    std::string bytes;
    Check(!outputs.empty() && artifact.SerializeToString(&bytes),
          "Could not serialize the mapped ONNX graph.");
    if (isolated < 0) {
        // A short display fingerprint of the exact bytes used by this session.
        uint64_t tag = 14695981039346656037ull;
        for (unsigned char b : bytes)
            tag = (tag ^ b) * 1099511628211ull;
        std::ostringstream id;
        id << std::hex << tag;
        r.target.artifact = id.str() + "  " + to_string(bytes.size()) + " B";
    }
    return {std::move(bytes), &root, std::move(outputs)};
}

// Size first, then populate one contiguous region. Keep the host-side output
// addresses rather than trusting dimensions or offsets returned by the child.
struct Readback {
    ipc::Job* full = nullptr;
    std::vector<std::pair<std::vector<float>*, float*>> values;
};
size_t Pack(Result& r, const std::vector<Graph>& graphs, Readback& readback,
            unsigned char* memory = nullptr) {
    ipc::Buffer buffer(memory);
    if (auto* batch = buffer.Take<ipc::Batch>())
        *batch = {1, uint32_t(graphs.size())};
    for (size_t i = 0; i < graphs.size(); ++i) {
        const auto& g = graphs[i];
        const auto rows = r.calls[g.outputs.front()].rows;
        if (auto* job = buffer.Take<ipc::Job>()) {
            *job = {uint32_t(g.bytes.size()),
                    uint32_t(rows),
                    uint32_t(g.input->size() / rows),
                    uint32_t(g.outputs.size()),
                    {}};
            if (!i)
                readback.full = job;
        }
        if (auto* bytes = buffer.Take<char>(g.bytes.size()))
            std::memcpy(bytes, g.bytes.data(), g.bytes.size());
        if (auto* input = buffer.Take<float>(g.input->size()))
            std::copy(g.input->begin(), g.input->end(), input);
        for (auto index : g.outputs) {
            auto& c = r.calls[index];
            if (auto* desc = buffer.Take<ipc::Output>())
                *desc = {c.node, c.pin, uint32_t(c.cols)};
            if (auto* out = buffer.Take<float>(c.a.size())) {
                auto& dest = i ? c.isolated : c.b;
                dest.resize(c.a.size());
                readback.values.emplace_back(&dest, out);
            }
        }
    }
    return buffer.Size();
}

std::filesystem::path Helper() {
    auto dir = core::ExecutableDirectory();
    if (dir.empty())
        return {};
#ifdef _WIN32
    return dir / "cyxwiz-studio-ort.exe";
#else
    return dir / "cyxwiz-studio-ort";
#endif
}
} // namespace

bool HasOnnx() {
    static const bool available = [] {
        std::error_code ec;
        return std::filesystem::is_regular_file(Helper(), ec);
    }();
    return available;
}
void ExportAndRun(Result& r, const std::vector<Input>& data, Route route, const std::atomic_bool& cancel) {
    Map(r, route);
    r.target.name = std::string(RouteName(route)) + "  CPU  opset 17";
    std::vector<Graph> graphs;
    graphs.push_back(Build(r, data, route, cancel));
    if (route == Route::Mapped)
        for (int i = 0; i < int(data.size()); ++i)
            graphs.push_back(Build(r, data, route, cancel, i));

    Readback readback;
    const size_t bytes = Pack(r, graphs, readback);
    std::random_device random;
    std::string key;
    for (int i = 0; i < 24; ++i)
        key += "0123456789abcdef"[random() & 15];
    ipc::Exchange region(key, bytes, true);
    Check(region.Data() != nullptr, "Could not reserve shared memory for the comparison.");
    Pack(r, graphs, readback, region.Data());
    graphs.clear();
    r.target.exchange_bytes = bytes;
    core::ChildProgramStart start;
    start.program = Helper();
    start.working_directory = start.program.parent_path();
    start.arguments = {key, to_string(bytes)};
    std::string reason;
    Check(!cancel, "Comparison cancelled.");
    auto child = core::ChildProgram::Start(start, reason);
    Check(bool(child), "The ONNX comparison helper could not start. Check the installation.");
    auto deadline = Clock::now() + std::chrono::seconds(60);
    while (child->Running()) {
        Check(!cancel, "Comparison cancelled.");
        Check(Clock::now() < deadline, "ONNX comparison timed out. Try a single recorded call.");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const int code = child->ExitCode();
    Check(code != 4, "ONNX produced unstable repeats. No numerical conclusion.");
    Check(code != 3, "ONNX output dimensions or type changed.");
    Check(!code, "ONNX Runtime could not verify the graph. Check the installed "
                 "runtime and selected calls.");
    r.target.ms = readback.full->times;
    for (auto& [dest, src] : readback.values)
        std::copy_n(src, dest->size(), dest->data());
}
} // namespace cyxwiz::device_compare
#else
namespace cyxwiz::device_compare {
bool HasOnnx() { return false; }
void ExportAndRun(Result&, const std::vector<Input>&, Route, const std::atomic_bool&) {
    throw std::runtime_error("ONNX export and ONNX Runtime are required for this comparison.");
}
} // namespace cyxwiz::device_compare
#endif
