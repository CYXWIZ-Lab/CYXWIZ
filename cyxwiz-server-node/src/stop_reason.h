#pragma once

#include "core/training_failure.h"

#include <string>

namespace cyxwiz::servernode {

// Why a job is stopped, for whoever looks at it later. No text: it is not.
struct StopReason {
    cyxwiz::TrainingFailureKind kind = cyxwiz::TrainingFailureKind::Cancelled;
    std::string text;
};

}  // namespace cyxwiz::servernode
