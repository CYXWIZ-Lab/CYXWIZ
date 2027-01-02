#pragma once

// A pipeline stage's link to its group's coordinator (StageLink in
// training_group.proto): how a step's tensors travel over it.

#include "core/pipeline_stage_session.h"

#include <training_group.pb.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz::servernode {

// The most one step of a pipeline job carries in one tensor message.
inline constexpr uint64_t kMaxStepBytes = 256ull << 20;

// A tensor's header: its type and shape.
void PutTensor(const StageTensorBytes& tensor, protocol::StageTensor& wire);

// A tensor header from the network: its type, and its shape when every
// dimension is above 0 and the whole fits in `max_bytes`; else why not.
std::string TensorFrom(const protocol::StageTensor& wire, uint64_t max_bytes, DataType& type, std::vector<size_t>& shape,
                       uint64_t& bytes);

}  // namespace cyxwiz::servernode
