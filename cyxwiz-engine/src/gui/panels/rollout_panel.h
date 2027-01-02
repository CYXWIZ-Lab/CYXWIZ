#pragma once
#include <memory>
namespace cyxwiz {
class RolloutPanel {
public:
    RolloutPanel();
    ~RolloutPanel();
    void Render();
    bool InTrainer() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace cyxwiz
