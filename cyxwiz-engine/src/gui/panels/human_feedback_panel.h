#pragma once

#include <memory>

namespace cyxwiz {

class HumanFeedbackPanel {
public:
    HumanFeedbackPanel();
    ~HumanFeedbackPanel();
    void Render();

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace cyxwiz
