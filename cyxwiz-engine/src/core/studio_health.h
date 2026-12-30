#pragma once
#include "studio_health_presentation.h"
#include <memory>

namespace cyxwiz {
class IExecutableModel;
class Tensor;
struct BuiltModuleProvenance;
struct TrainingStepInput;
struct StudioRecording;

namespace health {
// Reductions run on the training worker, never on the rendering thread.
Point Reduce(const Tensor &tensor, Kind kind, double scale);
class Session {
public:
  explicit Session(History plan);
  ~Session();
  void Bind(const std::string &run,
            const std::vector<BuiltModuleProvenance> &modules,
            const StudioRecording &graph);
  // Install under live watches. Restore all previous observers on every exit.
  struct Scope;
  std::shared_ptr<Scope> Observe(IExecutableModel &model,
                                 const TrainingStepInput &step, int epoch,
                                 int batch, bool spatial, bool pairs) noexcept;
  void Finish() noexcept;
  std::shared_ptr<const History> Read(uint64_t &version) const;

private:
  struct State;
  std::unique_ptr<State> state_;
};
History Load(const std::string &run, uint64_t revision);
} // namespace health
} // namespace cyxwiz
