// Focused seams for optional services that are not part of the legacy
// DatasetHandle lifecycle contract. Any accidental preprocessing use fails
// loudly instead of turning this target into a second full engine link.

#include "../src/core/annotation_manager.h"
#include "../src/core/data_registry.h"
#include "../src/preprocessing/normalization_transform.h"
#include "../src/preprocessing/scaling_transform.h"
#include "../src/preprocessing/statistics_calculator.h"

#include <stdexcept>

namespace cyxwiz {

DataRegistry& DataRegistry::Instance() {
    static DataRegistry instance;
    return instance;
}

AnnotationManager& DataRegistry::GetAnnotationManager() {
    if (!annotation_manager_) {
        annotation_manager_ = std::make_unique<AnnotationManager>();
    }
    return *annotation_manager_;
}

const AnnotationManager& DataRegistry::GetAnnotationManager() const {
    if (!annotation_manager_) {
        annotation_manager_ = std::make_unique<AnnotationManager>();
    }
    return *annotation_manager_;
}

bool AnnotationManager::HasAnnotationSet(const std::string&) const {
    return false;
}

std::vector<float> AnnotationManager::GetSegmentationMask(
    const std::string&,
    size_t,
    int,
    int) const {
    return {};
}

NormalizationTransform::NormalizationTransform(
    const NormalizationConfig& config)
    : config_(config) {}

void NormalizationTransform::Initialize(const DatasetStatistics&) {
    throw std::logic_error(
        "legacy lifecycle harness does not enable normalization");
}

Tensor NormalizationTransform::Apply(const Tensor&) {
    throw std::logic_error(
        "legacy lifecycle harness does not enable normalization");
}

ScalingTransform::ScalingTransform(const ScalingConfig& config)
    : config_(config) {}

void ScalingTransform::Initialize(const DatasetStatistics&) {
    throw std::logic_error(
        "legacy lifecycle harness does not enable scaling");
}

Tensor ScalingTransform::Apply(const Tensor&) {
    throw std::logic_error(
        "legacy lifecycle harness does not enable scaling");
}

} // namespace cyxwiz
