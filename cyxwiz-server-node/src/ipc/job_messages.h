// job_messages.h - The node's state and its jobs in the messages between the
// daemon and its window, terminal and commands.
#pragma once

#include "core/node_jobs.h"
#include "core/node_status.h"

#include "daemon.pb.h"

namespace cyxwiz::servernode::ipc {

void FillJobInfo(const core::NodeJob& job, cyxwiz::daemon::JobInfo& message);
core::NodeJob ReadJobInfo(const cyxwiz::daemon::JobInfo& message);
core::NodeStatus ReadNodeStatus(const cyxwiz::daemon::NodeStatus& message);

}  // namespace cyxwiz::servernode::ipc
