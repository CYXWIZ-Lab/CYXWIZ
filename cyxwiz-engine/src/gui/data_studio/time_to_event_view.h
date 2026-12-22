#pragma once

// Data Studio > Explore > Time to event (TOFIX269 269.3, approved mockup
// "Explore time to event view"). Pick the time column, the event column
// (1 = the event happened, 0 = censored) and a column to compare groups by;
// Kaplan-Meier curves per group with censored rows ticked, the log-rank test,
// the number at risk under the plot and each group's median time to event and
// share without the event at chosen times. Worked out in the background
// (core/time_to_event_explore); the numbers show on hover.

#include "explore_tab.h"
#include "../../core/time_to_event_explore.h"
#include "../plot/column_picker.h"

#include <memory>
#include <string>

namespace cyxwiz {

class TimeToEventView {
public:
    void Render(const ExploreContext& context);
    bool IsRunning() const { return job_.Running(); }

private:
    void RenderControls(const ExploreContext& context, const DatasetProfile& profile);
    void RenderSummary(const tte::TimeToEventAnswer& a);
    void RenderPlot(const tte::TimeToEventAnswer& a);
    void RenderAtRisk(const tte::TimeToEventAnswer& a);
    void RenderGroups(const tte::TimeToEventAnswer& a);

    std::shared_ptr<const DatasetProfile> seen_;
    std::string seen_dataset_;
    tte::TimeToEventRequest request_;
    bool defaults_read_ = false;
    bool censor_ticks_ = true;
    double times_[tte::kMaxSurvivalTimes] = {};  // S(t) at these times; 0: the default ones
    plot::ColumnPicker picker_;
    ExploreJob<tte::TimeToEventAnswer> job_;
};

}  // namespace cyxwiz
