// job_messages.h - The node's jobs in the messages between the daemon and its
// window, terminal and commands.
#pragma once

#include "core/node_jobs.h"

#include "daemon.pb.h"

namespace cyxwiz::servernode::ipc {

// With the loss of every epoch only where someone looks at the job: 200 ended
// jobs in a list do not need it.
void FillJobInfo(const core::NodeJob& job, bool with_curve, cyxwiz::daemon::JobInfo& message);
core::NodeJob ReadJobInfo(const cyxwiz::daemon::JobInfo& message);

}  // namespace cyxwiz::servernode::ipc
