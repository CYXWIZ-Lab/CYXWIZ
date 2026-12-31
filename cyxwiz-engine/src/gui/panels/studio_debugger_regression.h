#pragma once
#include "../../core/studio_regression.h"
#include <functional>
namespace cyxwiz::regression {
struct View : std::enable_shared_from_this<View> {
    Choices choices;
    std::optional<Definition> test;
    std::optional<Report> report;
    std::shared_ptr<std::atomic_bool> stop;
    int choice = 0, mode = 0, result = 0;
    bool reviewed = false, expanded = false;
    std::string message, preview;
    ~View();
    void Close();
    void Open(bool saved);
    void Invalidate();
    bool Draw(const std::string& run, const std::function<controlled::Recipe()>& recipe);

  private:
    void Contents();
    void Execute(const std::string&, const std::function<controlled::Recipe()>&);
    void Inspect();
};
} // namespace cyxwiz::regression
