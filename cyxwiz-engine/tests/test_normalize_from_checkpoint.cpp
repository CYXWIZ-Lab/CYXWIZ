// Normalize from the training rows (TOFIX253 Part B) kept with the
// checkpoint: a resume, a warm start and a checkpoint loaded for testing take
// the checkpoint's measured values and never measure the rows again. The
// checkpoint's values are moved (mean + 1000) before each reader opens it: a
// reader that measured its own would not show the move.

#include "support/moons_mlp_fixture.h"

#include "../src/core/fitted_step.h"
#include "../src/core/model_input_normalization.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/sha256_digest.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_manager.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

bool Near(double a, double b) { return std::fabs(a - b) <= 1e-3 * std::max(1.0, std::fabs(b)); }

json ReadJson(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    return json::parse(in);
}

// A copy of the checkpoint with its preparation.json edited, the manifest's
// digest of it updated (a reader checks every payload against it).
template <typename Edit>
fs::path WithPreparation(const fs::path& checkpoint, const fs::path& to, Edit edit) {
    fs::remove_all(to);
    fs::create_directories(to.parent_path());
    fs::copy(checkpoint, to, fs::copy_options::recursive);
    json preparation = ReadJson(to / "preparation.json");
    edit(preparation);
    std::ofstream(to / "preparation.json", std::ios::binary | std::ios::trunc) << preparation.dump(2);
    json manifest = ReadJson(to / "manifest.json");
    for (auto& payload : manifest.at("payloads")) {
        if (payload.at("relative_path") != "preparation.json") continue;
        std::string digest, error;
        if (!cyxwiz::Sha256File(to / "preparation.json", digest, error)) throw std::runtime_error(error);
        payload["sha256"] = digest;
        payload["byte_size"] = fs::file_size(to / "preparation.json");
    }
    std::ofstream(to / "manifest.json", std::ios::binary | std::ios::trunc) << manifest.dump(2);
    return to;
}

const cyxwiz::FittedStep* NormalizeStep(const std::vector<cyxwiz::FittedStep>& steps, size_t* count = nullptr) {
    size_t found = 0;
    const cyxwiz::FittedStep* step = nullptr;
    for (const auto& s : steps)
        if (s.kind == cyxwiz::kNormalizeTrainingStatistics) {
            ++found;
            step = &s;
        }
    if (count) *count = found;
    return step;
}

// The Normalize mean the batchers scaled by, as the checkpoint records it:
// written from the Train batcher's role transform, so it moves only when the
// restored values reached the batchers. NaN when the checkpoint has none.
double TransformMean(const fs::path& checkpoint) {
    std::string error;
    const auto view = cyxwiz::OpenCheckpoint(checkpoint, error);
    if (!view || !view->Preparation().role_transform || !view->Preparation().role_transform->normalize)
        return std::nan("");
    return view->Preparation().role_transform->norm_mean;
}

struct Run {
    cyxwiz::TrainingMetrics metrics;
    cyxwiz::TrainingConfiguration config;
};

Run Train(cyxwiz::TrainingConfiguration config, const std::shared_ptr<cyxwiz::ArrowDataset>& dataset, int epochs,
          const std::function<void(cyxwiz::TrainingExecutor&)>& prepare = {}) {
    config.epochs = epochs;
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    if (prepare) prepare(executor);
    executor.Train(epochs, config.batch_size, nullptr, nullptr, nullptr);
    return {executor.GetMetrics(), executor.GetConfig()};
}

cyxwiz::RunIdentity Identity() {
    cyxwiz::RunIdentity identity;
    identity.run_id = "normalize-from-checkpoint";
    identity.graph_json = "{}";
    identity.dataset_manifest_json = "{}";
    return identity;
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_normalize_from_checkpoint")) return 1;
    cyxwiz::test::PinTrainingDevice();
    const fs::path root = fs::temp_directory_path() / "cyxwiz_normalize_from_checkpoint";
    fs::remove_all(root);
    fs::create_directories(root);
    // Far from 0: unscaled rows would be values the model never trained on.
    const auto dataset = cyxwiz::test::MoonsDataset(200, 3, 50.0);
    const auto config = cyxwiz::test::MoonsMlpConfig(dataset->GetName());

    std::cout << "the run keeps Normalize's measured values with its checkpoints\n";
    fs::path checkpoint;
    const Run trained = Train(config, dataset, 2, [&](cyxwiz::TrainingExecutor& run) {
        run.SetRunFolder(root / "run");
        run.EnableResumeCheckpoints(Identity(), 10);
        run.SetResumeCheckpointCallback([&](const fs::path& path, int epoch, int) {
            if (epoch == 2) checkpoint = path;
        });
    });
    size_t kept_count = 0;
    const cyxwiz::FittedStep* kept = NormalizeStep(trained.config.fitted_steps, &kept_count);
    Check(trained.metrics.terminal_status == "completed" && trained.config.preprocessing.norm_measured &&
              kept_count == 1 && !checkpoint.empty(),
          "a run measures once and keeps one Normalize step: " + trained.metrics.terminal_reason);
    if (!kept || checkpoint.empty()) {
        std::cout << failures << " failure(s)\n";
        return 1;
    }
    const double measured_mean = trained.config.preprocessing.norm_mean;
    const double measured_std = trained.config.preprocessing.norm_std;
    Check(std::fabs(measured_mean - 50.0) < 2.0, "measured on the rows, about 50: " + std::to_string(measured_mean));
    {
        std::string error;
        const auto view = cyxwiz::OpenCheckpoint(checkpoint, error);
        const cyxwiz::FittedStep* in_checkpoint = view ? NormalizeStep(view->Preparation().fitted_steps) : nullptr;
        Check(in_checkpoint && in_checkpoint->state == kept->state && in_checkpoint->fitted_on == kept->fitted_on,
              "the checkpoint keeps the values, number for number " + error);
    }

    // The checkpoint's mean moved by 1000: a reader that takes it shows it.
    const fs::path moved = WithPreparation(checkpoint, root / "moved" / checkpoint.filename(), [](json& preparation) {
        for (auto& step : preparation.at("fitted_steps"))
            if (step.at("kind") == cyxwiz::kNormalizeTrainingStatistics)
                step["state"]["mean"][0] = step["state"]["mean"][0].get<double>() + 1000.0;
    });
    const double moved_mean = measured_mean + 1000.0;

    std::cout << "a resume takes the checkpoint's values\n";
    fs::path resumed_checkpoint;
    const Run resumed = Train(config, dataset, 3, [&](cyxwiz::TrainingExecutor& run) {
        run.SetRunFolder(root / "resumed");
        run.SetResumeFrom(moved);
        run.EnableResumeCheckpoints(Identity(), 10);
        run.SetResumeCheckpointCallback([&](const fs::path& path, int, int) { resumed_checkpoint = path; });
    });
    size_t resumed_count = 0;
    const cyxwiz::FittedStep* resumed_step = NormalizeStep(resumed.config.fitted_steps, &resumed_count);
    Check(resumed.metrics.terminal_status == "completed" && Near(resumed.config.preprocessing.norm_mean, moved_mean) &&
              Near(resumed.config.preprocessing.norm_std, measured_std),
          "the resumed run scales by the checkpoint's mean " + std::to_string(resumed.config.preprocessing.norm_mean) +
              ", not one it measured: " + resumed.metrics.terminal_reason);
    Check(resumed_count == 1 && resumed_step && Near(resumed_step->state.at("mean").front(), moved_mean),
          "and keeps that one step for its own checkpoints");
    Check(!resumed_checkpoint.empty() && Near(TransformMean(resumed_checkpoint), moved_mean),
          "the batchers scaled by it: the resumed run's checkpoint records mean " +
              std::to_string(TransformMean(resumed_checkpoint)));

    std::cout << "a warm start takes the checkpoint's values\n";
    auto warm_config = config;
    warm_config.initialize_from_checkpoint = moved.string();
    fs::path warm_checkpoint;
    const Run warm = Train(warm_config, dataset, 1, [&](cyxwiz::TrainingExecutor& run) {
        run.SetRunFolder(root / "warm");
        run.EnableResumeCheckpoints(Identity(), 10);
        run.SetResumeCheckpointCallback([&](const fs::path& path, int, int) { warm_checkpoint = path; });
    });
    Check(warm.metrics.terminal_status == "completed" && Near(warm.config.preprocessing.norm_mean, moved_mean),
          "the warm-started run scales by the checkpoint's mean " +
              std::to_string(warm.config.preprocessing.norm_mean) + ": " + warm.metrics.terminal_reason);
    Check(!warm_checkpoint.empty() && Near(TransformMean(warm_checkpoint), moved_mean),
          "the batchers scaled by it: the warm-started run's checkpoint records mean " +
              std::to_string(TransformMean(warm_checkpoint)));

    std::cout << "a checkpoint without the values is refused, never measured again\n";
    const fs::path bare = WithPreparation(checkpoint, root / "bare" / checkpoint.filename(), [](json& preparation) {
        preparation["fitted_steps"] = json::array();
    });
    const Run bare_resume = Train(config, dataset, 3, [&](cyxwiz::TrainingExecutor& run) {
        run.SetRunFolder(root / "bare_resumed");
        run.SetResumeFrom(bare);
        run.EnableResumeCheckpoints(Identity(), 10);
    });
    Check(bare_resume.metrics.terminal_status == "failed" &&
              Has(bare_resume.metrics.terminal_reason, "train from the start"),
          "a resume without them stops: " + bare_resume.metrics.terminal_reason);
    auto bare_warm_config = config;
    bare_warm_config.initialize_from_checkpoint = bare.string();
    const Run bare_warm = Train(bare_warm_config, dataset, 1);
    Check(bare_warm.metrics.terminal_status == "failed" && Has(bare_warm.metrics.terminal_reason, "train from the start"),
          "a warm start without them stops: " + bare_warm.metrics.terminal_reason);

    std::cout << "a checkpoint loaded for testing takes the checkpoint's values\n";
    // The fixture's configuration is what the compiler would make from the
    // graph; loading a checkpoint asks for a compiled one.
    auto load_config = config;
    load_config.is_valid = true;
    const cyxwiz::CheckpointModel loaded = cyxwiz::BuildModelFromCheckpoint(load_config, dataset, moved.string(), {});
    Check(loaded.error_message.empty() && loaded.model && loaded.prepared.preprocessing.norm_measured &&
              Near(loaded.prepared.preprocessing.norm_mean, moved_mean),
          "the loaded model's Normalize is the checkpoint's mean " +
              std::to_string(loaded.prepared.preprocessing.norm_mean) + " " + loaded.error_message);
    const cyxwiz::CheckpointModel loaded_bare = cyxwiz::BuildModelFromCheckpoint(load_config, dataset, bare.string(), {});
    Check(loaded_bare.error_message.empty() && loaded_bare.model &&
              !loaded_bare.prepared.preprocessing.norm_measured &&
              !cyxwiz::ModelInputNormalizationRefusal(loaded_bare.prepared.preprocessing).empty(),
          "without them the loaded model has no measured values, and scoring rows refuses it " +
              loaded_bare.error_message);

    std::error_code ec;
    fs::remove_all(root, ec);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
