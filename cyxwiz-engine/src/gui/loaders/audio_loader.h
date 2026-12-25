#pragma once

#include "data_loader.h"

namespace cyxwiz::loaders {

// Handles FileCategory::Audio. The layouts, picked by
// ApplyContext::audio_labeled_subdirs:
//   true  — folder/<class>/*.wav (ClassSubdirs in the dialog)
//   false — folder/*.wav + CSV with filename + label columns; with
//           audio_unlabeled, every recording under the folder and no labels
// The audio is decoded per batch at training time and its features made by the
// graph's feature node (AudioDatasetBatcher); this loader makes the manifest
// (LoadAudioManifest: every recording checked once, the unusable ones counted)
// and reports a layout that cannot load.
class AudioLoader : public DataLoader {
public:
    FileCategory Category() const override { return FileCategory::Audio; }
    const char* CategoryName() const override { return "Audio"; }
    int BackendTag() const override { return 4; }
    bool IsLazyLoaded() const override { return true; }

    bool ValidateApplyContext(const ApplyContext& ctx,
                              std::string& err) const override;
    uint64_t LaunchAsyncLoad(const ApplyContext& ctx,
                             std::shared_ptr<AsyncLoadState> state) override;

    bool IsRegistered(const std::string& name) const override;
    void Unregister(const std::string& name) override;

    bool RestoreFromRegistry(const std::string& name,
                             const gui::MLNode& node,
                             RestoreState& out) const override;
    CompletedLoadDescription DescribeCompletedLoad(
        const AsyncLoadState& state) const override;

    cyxwiz::PreprocessingDomain Domain(
        const std::string& file_category) const override;
    bool LabelsFromStructure() const override { return true; }

    std::vector<ParamSchema> NodeParams() const override;
    SyntheticBatch MakeSynthetic(
        const cyxwiz::TrainingConfiguration& config,
        uint32_t seed) const override;
};

}  // namespace cyxwiz::loaders
