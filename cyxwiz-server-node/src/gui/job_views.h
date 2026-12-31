// job_views.h - a job that runs, as a card, and jobs that ended, as rows: the same on
// the overview and on the page of all jobs.
#pragma once

#include "core/node_window_presentation.h"

#include <functional>

namespace cyxwiz::servernode::gui {

// Its card, open for more; end it with EndCard (gui/look.h)
void BeginJobCard(const core::JobNow& job, int index);
// `job_of` is asked for the rows in sight only: a node keeps hundreds. `lead_somewhere`: a row
// can be pressed, and true says that one was.
bool EndedJobRows(int count, const std::function<core::EndedJob(int)>& job_of, bool lead_somewhere);

}  // namespace cyxwiz::servernode::gui
