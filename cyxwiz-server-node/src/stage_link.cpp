// gRPC first: it brings in the Windows socket headers, which need macros that
// headers included further down remove.
#include <grpcpp/grpcpp.h>

#include "stage_link.h"

namespace cyxwiz::servernode {

namespace pb = cyxwiz::protocol;

namespace {

// The Engine's tensor types on the wire: float32 and int32 only.
bool DataTypeOf(int wire, DataType& type) {
    switch (wire) {
        case pb::DATA_TYPE_FLOAT32: type = DataType::Float32; return true;
        case pb::DATA_TYPE_INT32: type = DataType::Int32; return true;
        default: return false;
    }
}

}  // namespace

void PutTensor(const StageTensorBytes& tensor, pb::StageTensor& wire) {
    wire.set_type(tensor.type == DataType::Int32 ? pb::DATA_TYPE_INT32 : pb::DATA_TYPE_FLOAT32);
    for (const size_t dimension : tensor.shape) wire.add_shape(dimension);
}

std::string TensorFrom(const pb::StageTensor& wire, uint64_t max_bytes, DataType& type, std::vector<size_t>& shape,
                       uint64_t& bytes) {
    if (!DataTypeOf(wire.type(), type)) return "a tensor that is neither float32 nor int32";
    if (wire.shape_size() == 0 || wire.shape_size() > 8) return "a tensor with no shape, or more than 8 dimensions";
    uint64_t count = 1;
    shape.clear();
    for (const uint64_t dimension : wire.shape()) {
        if (dimension == 0 || count > max_bytes / 4 / dimension) return "a tensor larger than a step carries";
        count *= dimension;
        shape.push_back(static_cast<size_t>(dimension));
    }
    bytes = count * 4;
    return {};
}

}  // namespace cyxwiz::servernode
