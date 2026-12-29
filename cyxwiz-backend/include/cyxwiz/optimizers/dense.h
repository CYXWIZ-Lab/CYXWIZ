// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "optimizer_base.h"
#include <vector>

namespace cyxwiz {

// One description supplies the SDK defaults and the graph editor's fields.
struct DenseOptimizerField {
    const char* key;
    const char* label;
    const char* initial;
    const char* help;
};

struct DenseOptimizerSpec {
    const char* name;
    const char* description;
    const char* rate;
    std::vector<DenseOptimizerField> fields;
};

using DenseOptions = std::map<std::string, double>;

CYXWIZ_API const DenseOptimizerSpec& GetDenseOptimizerSpec(OptimizerType type);
CYXWIZ_API DenseOptions ResolveDenseOptions(OptimizerType type, double learning_rate,
                                           const DenseOptions& overrides = {});

// The tensor history and update counts are per parameter. Missing gradients
// do not advance the corresponding moments or bias corrections.
class CYXWIZ_API DenseOptimizer final : public Optimizer {
public:
    DenseOptimizer(OptimizerType type, double learning_rate, const DenseOptions& options = {});
    void Step(std::map<std::string, Tensor>& parameters,
              const std::map<std::string, Tensor>& gradients) override;
    void ZeroGrad() override {}
    bool ExportState(OptimizerState& state, std::string& error) const override;
    bool ImportState(const OptimizerState& state, std::string& error) override;
    size_t StateTensorsPerParameter() const override;
    const DenseOptions& Options() const { return options_; }

private:
    struct History {
        int updates = 0;
        Tensor first;
        Tensor second;
    };
    void Update(Tensor& parameter, const Tensor& gradient, History& history, bool decays) const;

    OptimizerType type_;
    DenseOptions options_;
    std::map<std::string, History> history_;
};

}  // namespace cyxwiz
