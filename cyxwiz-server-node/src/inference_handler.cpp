// inference_handler.cpp - gRPC InferenceService implementation
#include "inference_handler.h"
#include "core/grpc_listen.h"
#include "deployment_manager.h"
#include "model_tensors.h"
#include <spdlog/spdlog.h>
#include <cyxwiz/tensor.h>
#include <chrono>
#include <limits>
#include <optional>

namespace cyxwiz::servernode {

namespace {

struct WireType {
    protocol::DataType wire;
    cyxwiz::DataType type;
    size_t bytes;
};
constexpr WireType kTypes[] = {
    {protocol::DATA_TYPE_FLOAT32, cyxwiz::DataType::Float32, 4}, {protocol::DATA_TYPE_FLOAT64, cyxwiz::DataType::Float64, 8},
    {protocol::DATA_TYPE_INT32, cyxwiz::DataType::Int32, 4},     {protocol::DATA_TYPE_INT64, cyxwiz::DataType::Int64, 8},
    {protocol::DATA_TYPE_UINT8, cyxwiz::DataType::UInt8, 1},
};

// Without a type they are float32, as before there was one. Empty: the numbers and the shape do not fit.
std::optional<cyxwiz::Tensor> TensorFromProto(const protocol::TensorData& proto) {
    const auto wire = proto.dtype() == protocol::DATA_TYPE_UNKNOWN ? protocol::DATA_TYPE_FLOAT32 : proto.dtype();
    for (const auto& known : kTypes) {
        if (known.wire != wire) continue;
        std::vector<size_t> shape;
        size_t left = proto.data().size() / known.bytes;
        if (left == 0 || proto.data().size() % known.bytes != 0) return std::nullopt;
        for (const auto size : proto.shape()) {
            if (size <= 0 || left % static_cast<size_t>(size) != 0) return std::nullopt;
            shape.push_back(static_cast<size_t>(size));
            left /= static_cast<size_t>(size);
        }
        if (left != 1) return std::nullopt;
        return cyxwiz::Tensor(shape, proto.data().data(), known.type);
    }
    return std::nullopt;
}

void TensorToProto(const cyxwiz::Tensor& tensor, const std::string& name, protocol::TensorData* proto) {
    proto->set_name(name);
    for (const size_t dim : tensor.Shape()) proto->add_shape(static_cast<int64_t>(dim));
    for (const auto& known : kTypes) {
        if (known.type != tensor.GetDataType()) continue;
        proto->set_dtype(known.wire);
        proto->set_data(tensor.ReadData(), tensor.NumElements() * known.bytes);
    }
}

void SpecToProto(const TensorSpec& spec, protocol::TensorInfo* info) {
    info->set_name(spec.name);
    for (const auto dim : spec.shape) info->add_shape(dim);
    if (const auto type = TypeNamed(spec.dtype)) {
        for (const auto& known : kTypes) {
            if (known.type == *type) info->set_dtype(known.wire);
        }
    }
}

template <class Response>
grpc::Status Refuse(Response* response, const std::string& problem) {
    response->set_status(protocol::STATUS_FAILED);
    response->mutable_error()->set_message(problem);
    return grpc::Status::OK;
}

}  // namespace

grpc::Status InferenceServiceImpl::Infer(
    grpc::ServerContext* /*context*/,
    const protocol::InferRequest* request,
    protocol::InferResponse* response) {

    const auto start = std::chrono::steady_clock::now();
    Tensors inputs;
    for (const auto& given : request->inputs()) {
        const std::string name = given.name().empty() ? "input" : given.name();
        auto tensor = TensorFromProto(given);
        if (!tensor) return Refuse(response, "The bytes of the input \"" + name + "\" do not fit its shape and type.");
        inputs.insert_or_assign(name, std::move(*tensor));
    }

    const auto answer = models_.Run(request->deployment_id(), std::move(inputs));
    response->set_latency_ms(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    if (!answer.Given()) return Refuse(response, answer.problem);
    for (const auto& [name, tensor] : answer.outputs) {
        // The first output is there twice, once under one name for all models
        if (name != "output" || answer.outputs.size() == 1) TensorToProto(tensor, name, response->add_outputs());
    }
    response->set_status(protocol::STATUS_SUCCESS);
    return grpc::Status::OK;
}

grpc::Status InferenceServiceImpl::GetModelInfo(
    grpc::ServerContext* /*context*/,
    const protocol::GetModelInfoRequest* request,
    protocol::GetModelInfoResponse* response) {

    for (const auto& info : models_.List()) {
        if (info.model.id != request->deployment_id() && info.model.name != request->deployment_id()) continue;
        if (info.state != ModelState::Answers) {
            return Refuse(response, info.state == ModelState::Loading ? "This model still loads."
                                                                      : "This model could not be loaded: " + info.problem);
        }
        for (const auto& spec : info.inputs) SpecToProto(spec, response->add_input_specs());
        for (const auto& spec : info.outputs) SpecToProto(spec, response->add_output_specs());
        response->set_status(protocol::STATUS_SUCCESS);
        return grpc::Status::OK;
    }
    return Refuse(response, "No model \"" + request->deployment_id() + "\" is served here.");
}

bool InferenceServer::Start() {
    if (server_) return true;
    service_ = std::make_unique<InferenceServiceImpl>(models_);
    grpc::ServerBuilder builder;
    core::ListenExclusively(builder, address_, grpc::InsecureServerCredentials(), &port_);
    builder.RegisterService(service_.get());
    // As the HTTP API, which has no limit of its own: a picture is more than the usual 4 MB
    builder.SetMaxReceiveMessageSize(std::numeric_limits<int>::max());
    server_ = builder.BuildAndStart();
    if (!server_) spdlog::error("The inference service cannot listen on {}", address_);
    return server_ != nullptr;
}

void InferenceServer::Stop() {
    if (!server_) return;
    server_->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(2));  // an idle connection can stay open
    server_.reset();
    service_.reset();
}

} // namespace cyxwiz::servernode
