#pragma once
#include "../../core/language_rollout.h"

namespace cyxwiz {
class GrpoPanel {
public:
    GrpoPanel(rollout::Request request, rollout::Result batch);
    ~GrpoPanel();
    bool Render();

private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace cyxwiz