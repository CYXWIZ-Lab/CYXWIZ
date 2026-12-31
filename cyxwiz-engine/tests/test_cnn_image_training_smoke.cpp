// A CNN trained on real images through the Engine's training path
// (TOFIX140 A1/A1b): the cats/dogs graph is compiled like the Studio does,
// then trained with the objects ImageTrainingRecipe builds -
// an ImageDatasetBatcher on an image folder with class subfolders (default
// D:/tmp/gui129/catdog_small, or argv[1]) and a TrainingExecutor - and the
// loss per epoch is printed. Not a ctest entry: the images live outside the repo.
//
//   test_cnn_image_training_smoke [folder] [epochs] [augment|mixup|quality]
//   augment: Resize 72 -> Random Crop 64 -> Horizontal Flip -> Color Jitter ->
//   Normalize in front of the CNN (image transforms on the device, TOFIX140);
//   mixup: the same with Advanced Augment mixup on every training batch.
//   quality: a Quality Analyzer (default checks) in front of Resize 64: the
//   images are analyzed on the device first and training leaves the rejects out.
//   (CYXWIZ_TEST_ARRAYFIRE_BACKEND / CYXWIZ_OPENCL_TEST_DEVICE pick the device)
#include "../src/core/data_registry.h"
#include "../src/core/smoke_run_executor.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/image_pipeline_preview.h"
#include "role_transform_test_util.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/image_dataset_batcher.h"
#include "../src/core/image_quality_analysis.h"
#include "../src/core/training_executor.h"
#include "../src/gui/loaders/data_loader.h"
#include "computation_truth/test_device_selection.h"
#include "route_qualification_test_fixture.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

// Graph-only: no file loaders.
namespace cyxwiz::loaders {
DataLoader* GetByCategory(FileCategory) { return nullptr; }
DataLoader* GetByRegisteredDataset(const std::string&) { return nullptr; }
FileCategory FileCategoryFromString(const std::string& text) {
    return text == "image" ? FileCategory::Image : FileCategory::Tabular;
}
}  // namespace cyxwiz::loaders

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

gui::NodePin Pin(int id, gui::PinType type, const std::string& name, bool is_input) {
    gui::NodePin pin;
    pin.id = id;
    pin.type = type;
    pin.name = name;
    pin.is_input = is_input;
    return pin;
}

gui::MLNode Layer(int id, gui::NodeType type, const std::string& name,
                  std::map<std::string, std::string> parameters = {}) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = name;
    node.inputs = {Pin(id * 100 + 1, gui::PinType::Tensor, "Input", true)};
    node.outputs = {Pin(id * 100 + 2, gui::PinType::Tensor, "Output", false)};
    node.parameters = std::move(parameters);
    return node;
}

gui::NodeLink Link(int id, int from_node, int from_pin, int to_node, int to_pin) {
    gui::NodeLink link;
    link.id = id;
    link.from_node = from_node;
    link.from_pin = from_pin;
    link.to_node = to_node;
    link.to_pin = to_pin;
    return link;
}

}  // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    const fs::path folder = argc > 1 ? fs::path(argv[1]) : fs::path("D:/tmp/gui129/catdog_small");
    const int epochs = argc > 2 ? std::atoi(argv[2]) : 8;
    const bool mixup = argc > 3 && std::string(argv[3]) == "mixup";
    const bool augment = mixup || (argc > 3 && std::string(argv[3]) == "augment");
    const bool quality = argc > 3 && std::string(argv[3]) == "quality";
    if (!fs::is_directory(folder)) {
        std::cout << "image folder not found (" << folder.string() << "); skipped\n";
        return 0;
    }
    Check(cyxwiz::test::SelectTestDeviceFromEnvironment(), "requested device");
    // A verified device route, as Preferences > Devices > Verify records it.
    cyxwiz::test::InstallQualifiedRouteSnapshot();

    // The image folder: one subfolder per class.
    cyxwiz::DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = folder.string();
    entry.layout = 0;
    for (const auto& dir : fs::directory_iterator(folder)) {
        if (!dir.is_directory()) continue;
        entry.class_names.push_back(dir.path().filename().string());
        for (const auto& file : fs::directory_iterator(dir.path())) {
            if (file.is_regular_file()) ++entry.num_images;
        }
    }
    entry.num_classes = entry.class_names.size();
    Check(entry.num_classes == 2 && entry.num_images > 0, "two class folders with images");

    if (quality) {
        // What the Quality Analyzer dialog's Analyze does.
        cyxwiz::DataRegistry::Instance().RegisterImageDataset("catdog_smoke", entry);
        const auto analysis = cyxwiz::AnalyzeImageQuality(entry, 64, 64, nullptr, nullptr);
        Check(analysis.has_value(), "the images are analyzed");
        std::string error;
        Check(cyxwiz::SaveImageQualityAnalysis(*analysis, &error), "analysis saved: " + error);
        const auto verdict = cyxwiz::JudgeImageQualityAnalysis(*analysis, cyxwiz::image::ImageQualityChecks{});
        std::cout << "quality: " << analysis->files.size() << " images in " << analysis->seconds << " s on "
                  << analysis->device << "; " << verdict.rejected << " rejected (blurry " << verdict.blurry
                  << ", low contrast " << verdict.low_contrast << ", dark " << verdict.dark << ", bright "
                  << verdict.bright << ", duplicates " << verdict.duplicates << ", " << verdict.multiple
                  << " fail more than one)";
        for (size_t c = 0; c < analysis->class_names.size(); ++c) {
            std::cout << "; " << analysis->class_names[c] << " " << verdict.class_rejected[c] << " / "
                      << verdict.class_total[c];
        }
        std::cout << "\n";
    }

    // The graph: the CNN of test_cnn_graph_training (the image batcher scales pixels).
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.preprocessing_domain = [](const std::string& c) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (c == "image") return cyxwiz::PreprocessingDomain::Image;
        return std::nullopt;
    };
    hooks.labels_from_structure = [](const std::string& c) -> std::optional<bool> {
        if (c == "image") return true;
        return std::nullopt;
    };
    hooks.is_dataset_registered = [](const std::string&) { return false; };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);

    gui::MLNode data;
    data.id = 1;
    data.type = gui::NodeType::DataInput;
    data.name = "Cats and dogs";
    data.outputs = {Pin(102, gui::PinType::Tensor, "Data", false), Pin(103, gui::PinType::Labels, "Labels", false)};
    data.parameters = {{"dataset_name", "catdog_smoke"}, {"file_category", "image"},
                       {"folder_path", folder.string()}, {"image_layout", "0"}};
    std::vector<gui::MLNode> nodes = {
        data,
        augment ? Layer(2, gui::NodeType::Resize, "Resize 72", {{"width", "72"}, {"height", "72"}, {"mode", "exact"}})
                : Layer(2, gui::NodeType::Resize, "Resize 64", {{"width", "64"}, {"height", "64"}, {"mode", "exact"}}),
        Layer(4, gui::NodeType::Conv2D, "Conv 16", {{"filters", "16"}, {"kernel_size", "3"}, {"padding", "same"}}),
        Layer(5, gui::NodeType::ReLU, "ReLU"),
        Layer(6, gui::NodeType::MaxPool2D, "Pool", {{"pool_size", "2"}, {"stride", "2"}}),
        Layer(7, gui::NodeType::Conv2D, "Conv 32", {{"filters", "32"}, {"kernel_size", "3"}, {"padding", "same"}}),
        Layer(8, gui::NodeType::ReLU, "ReLU 2"),
        Layer(9, gui::NodeType::MaxPool2D, "Pool 2", {{"pool_size", "2"}, {"stride", "2"}}),
        Layer(10, gui::NodeType::Flatten, "Flatten"),
        Layer(11, gui::NodeType::Dense, "Dense 2", {{"units", "2"}}),
    };
    gui::MLNode loss;
    loss.id = 12;
    loss.type = gui::NodeType::CrossEntropyLoss;
    loss.name = "Cross entropy";
    loss.inputs = {Pin(1201, gui::PinType::Tensor, "Predictions", true), Pin(1202, gui::PinType::Labels, "Targets", true)};
    loss.outputs = {Pin(1203, gui::PinType::Loss, "Loss", false)};
    gui::MLNode adam;
    adam.id = 13;
    adam.type = gui::NodeType::Adam;
    adam.name = "Adam";
    adam.inputs = {Pin(1301, gui::PinType::Loss, "Loss", true)};
    adam.parameters = {{"learning_rate", "0.001"}};
    nodes.push_back(loss);
    nodes.push_back(adam);
    std::vector<gui::NodeLink> links;
    int link_id = 1;
    if (quality) {
        nodes.push_back(Layer(3, gui::NodeType::QualityAnalyzer, "Quality"));
        links.push_back(Link(link_id++, 1, 102, 3, 301));
        links.push_back(Link(link_id++, 3, 302, 2, 201));
    } else {
        links.push_back(Link(link_id++, 1, 102, 2, 201));
    }
    if (augment) {
        // Resize 72 -> Random Crop 64 -> Horizontal Flip -> Color Jitter -> Normalize -> Conv 16.
        nodes.push_back(Layer(20, gui::NodeType::RandomCrop, "Random Crop 64", {{"width", "64"}, {"height", "64"}}));
        nodes.push_back(Layer(21, gui::NodeType::HorizontalFlip, "Flip", {{"probability", "0.5"}}));
        nodes.push_back(Layer(22, gui::NodeType::ColorJitter, "Jitter", {{"brightness", "0.2"}, {"contrast", "0.2"},
                                                                         {"saturation", "0.2"}, {"hue", "0.05"}}));
        nodes.push_back(Layer(23, gui::NodeType::AdvancedAugment, "Mix",
                              {{"method", mixup ? "mixup" : "cutout"}, {"probability", mixup ? "1" : "0"}}));
        nodes.push_back(Layer(24, gui::NodeType::Normalize, "Normalize", {{"mean", "0.5"}, {"std", "0.5"}}));
        links.push_back(Link(link_id++, 2, 202, 20, 2001));
        for (int id = 20; id < 24; ++id) links.push_back(Link(link_id++, id, id * 100 + 2, id + 1, (id + 1) * 100 + 1));
        links.push_back(Link(link_id++, 24, 2402, 4, 401));
    } else {
        links.push_back(Link(link_id++, 2, 202, 4, 401));
    }
    for (int id = 4; id < 11; ++id) links.push_back(Link(link_id++, id, id * 100 + 2, id + 1, (id + 1) * 100 + 1));
    links.push_back(Link(link_id++, 11, 1102, 12, 1201));
    links.push_back(Link(link_id++, 1, 103, 12, 1202));
    links.push_back(Link(link_id++, 12, 1203, 13, 1301));

    auto config = cyxwiz::GraphCompiler{}.Compile(nodes, links, true);
    for (const auto& issue : config.issues) {
        if (issue.level == cyxwiz::IssueLevel::Error)
            std::cerr << "  error: " << issue.node_name << ": " << issue.message << "\n";
    }
    Check(config.is_valid, "the CNN graph compiles");
    if (augment) {
        Check(config.image_augmentation.ops.size() == (mixup ? 3u : 4u) &&
                  config.input_shape == std::vector<size_t>({64, 64, 3}),
              "three image transforms; the CNN sees 64 x 64 crops");
    }
    config.epochs = epochs;
    config.early_stopping_patience = 0;  // Fixed-length run: verify one report per epoch.
    config.batch_size = 32;

    if (!augment && !quality) {
        cyxwiz::DataRegistry::Instance().RegisterImageDataset(config.dataset_name, entry);
        cyxwiz::SmokeRunExecutor smoke;
        cyxwiz::SmokeRunOptions options;
        options.pipeline_only = true;
        const auto prepared = smoke.Run(config, nodes, links, "data-only", 100, options);
        Check(prepared.success && prepared.batches_seen == 1 && prepared.traces.size() == 1 &&
              prepared.traces.front().phase == "DataPipeline.BatchInput", "data-only check: " + prepared.summary);
        const auto result = smoke.Run(config, nodes, links, "image-check", 33);
        const auto available = static_cast<int>(result.train_samples);
        Check(result.success && result.samples_seen == std::min(available, 64) &&
              result.batches_seen == (available > 32 ? 2 : 1), "bounded image step: " + result.summary);
        Check(result.train_samples == prepared.train_samples, "same Train split for both checks");
        Check(result.images.size() == std::min<size_t>(32, result.train_samples) &&
              result.images.front().probabilities.size() == entry.num_classes &&
              !result.images.front().source.empty(), "inspect real first-batch predictions");
        Check(result.traces.front().payload.at("validation_samples").get<size_t>() +
              result.traces.front().payload.at("test_samples").get<size_t>() +
              result.train_samples == entry.num_images, "image partition counts");
        const auto root = fs::temp_directory_path() /
            ("cyxwiz-gallery-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        {
            cyxwiz::ScopedDebugRunRootOverrideForTesting isolated(root);
            const auto run_folder = cyxwiz::GetDebugRunStoreRoot() / "image-check";
            fs::create_directories(run_folder);
            cyxwiz::SmokeRunResult saved;
            Check(!saved.LoadGallery("image-check") && !result.SaveGallery("../outside"), "old run and invalid ID");
            Check(result.SaveGallery("image-check") && saved.LoadGallery("image-check"), "reload the first batch");
            Check(saved.images.size() == result.images.size() && saved.classes == result.classes, "all gallery rows");
            for (size_t i = 0; i < saved.images.size(); ++i) {
                const auto& before = result.images[i];
                const auto& after = saved.images[i];
                Check(after.source == fs::path(before.source).filename().string() && before.preview && after.preview &&
                      before.preview->rgba == after.preview->rgba && before.preview->width == after.preview->width &&
                      before.preview->height == after.preview->height && after.preview->width <= 180 &&
                      after.preview->height <= 180 && before.row == after.row && before.label == after.label &&
                      before.predicted == after.predicted && before.probabilities == after.probabilities,
                      "saved preview pixels and class scores match the captured row");
            }
            const auto file = run_folder / "first-batch.cbor";
            fs::resize_file(file, fs::file_size(file) / 2);
            cyxwiz::SmokeRunResult incomplete;
            Check(!incomplete.LoadGallery("image-check") && incomplete.images.empty(), "reject an incomplete gallery");
        }
        fs::remove_all(root);
        options.should_stop = [] { return true; };
        const auto stopped = smoke.Run(config, nodes, links, "stop", 1, options);
        Check(stopped.stopped && !stopped.success && !stopped.batches_seen, "stop before reading data");
    }

    // What ImageTrainingRecipe builds: the images decoded
    // once (or opened from the cache), then the batcher on them.
    const auto transforms = cyxwiz::SplitFixedImageTransforms(config.image_augmentation, config.image_cv_steps);
    const auto prepared = cyxwiz::PrepareImageSet(
        entry, cyxwiz::PreparedImageSpecFrom(config.image_preprocessing), transforms.fixed);
    Check(prepared.set != nullptr, "the images are prepared: " + prepared.error);
    std::cout << "prepared " << prepared.set->Count() << " images "
              << (prepared.from_cache ? "from the cache" : "in " + std::to_string(prepared.seconds) + " s") << "\n";
    auto batcher = std::make_unique<cyxwiz::ImageDatasetBatcher>(
        prepared.set, config.batch_size,
        cyxwiz::SampleSplitSettings{config.train_ratio, config.val_ratio, config.test_ratio, config.stratified,
                                   static_cast<uint32_t>(config.split_seed)},
        config.shuffle,
        static_cast<uint32_t>(config.dataloader_seed));
    batcher->SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    batcher->SetDropLast(config.drop_last);
    batcher->SetImageTransforms(transforms.per_batch);
    batcher->ExcludeFiles(config.image_excluded_files);
    if (quality) {
        Check(!config.image_excluded_files.empty(), "the compile hands the rejected files to the batcher");
        std::cout << "quality: training on " << batcher->GetNumSamples() << " + " << batcher->SamplesIn(cyxwiz::BatcherPhase::Val)
                  << " images\n";
    }
    Check(batcher->GetNumSamples() > 0, "the batcher sees the images");
    // The run's role transform, as the image recipe sets it.
    batcher->SetRoleTransform(cyxwiz::BuildRoleTransform(config, nullptr));
    // One image batcher serves Train and Val by switching its phase.
    cyxwiz::RoleBatchers batchers;
    batchers.train = std::shared_ptr<cyxwiz::IBatcher>(std::move(batcher));
    batchers.dev = batchers.train;
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Roles(std::move(batchers)));

    std::mutex mutex;
    std::vector<std::pair<float, float>> per_epoch;  // loss, accuracy
    std::atomic<bool> complete{false};
    const auto start = std::chrono::steady_clock::now();
    executor.Train(
        epochs, config.batch_size, nullptr,
        [&](int epoch, float train_loss, float train_acc, float val_loss, float val_acc, float epoch_time) {
            std::lock_guard<std::mutex> lock(mutex);
            per_epoch.emplace_back(train_loss, train_acc);
            std::cout << "  epoch " << epoch << ": loss " << train_loss << ", accuracy " << train_acc
                      << " | val loss " << val_loss << ", val accuracy " << val_acc << " (" << epoch_time
                      << " s)" << std::endl;
        },
        [&](const cyxwiz::TrainingMetrics&) { complete.store(true); });
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    std::lock_guard<std::mutex> lock(mutex);
    Check(complete.load(), "training completes");
    Check(static_cast<int>(per_epoch.size()) == epochs, "one report per epoch");
    std::cout << "trained " << epochs << " epochs on " << entry.num_images << " images in " << seconds
              << " s; loss " << per_epoch.front().first << " -> " << per_epoch.back().first << "\n";
    Check(per_epoch.back().first < per_epoch.front().first, "the loss falls");
    return 0;
}
