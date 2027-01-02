#pragma once
#include "../../core/language_rollout.h"

namespace cyxwiz {
class LanguagePpoPanel {
  public:
    LanguagePpoPanel(rollout::Request request, rollout::Result batch);
    ~LanguagePpoPanel();
    bool Render();

  private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace cyxwiz
