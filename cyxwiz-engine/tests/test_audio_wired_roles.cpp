// An audio Validation / Test dataset wired to the Data Split, as training and
// Run Test read it (TOFIX242 2.4a L3): its classes must be the training
// dataset's, in the same order, or the model's outputs would not line up.
// Training refused other classes; Run Test once read them as the training
// classes and scored them (cat = 0, dog = 1 against the model's 1, 2).

#include "oracle/oracle_test.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/data_registry.h"
#include "../src/core/media_training_recipe.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void WriteLe16(std::ofstream& out, uint16_t value) {
    out.put(static_cast<char>(value & 0xff));
    out.put(static_cast<char>((value >> 8) & 0xff));
}

void WriteLe32(std::ofstream& out, uint32_t value) {
    WriteLe16(out, static_cast<uint16_t>(value & 0xffff));
    WriteLe16(out, static_cast<uint16_t>(value >> 16));
}

// A 16-bit mono WAV of 128 samples at 8 kHz, a square-ish wave per offset.
void WriteClip(const fs::path& path, int offset) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    Check(out.good(), "failed to create WAV fixture " + path.string());
    constexpr uint32_t sample_rate = 8000;
    constexpr uint32_t samples = 128;
    out.write("RIFF", 4);
    WriteLe32(out, 36 + samples * 2);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    WriteLe32(out, 16);
    WriteLe16(out, 1);  // PCM
    WriteLe16(out, 1);  // mono
    WriteLe32(out, sample_rate);
    WriteLe32(out, sample_rate * 2);
    WriteLe16(out, 2);
    WriteLe16(out, 16);
    out.write("data", 4);
    WriteLe32(out, samples * 2);
    for (uint32_t i = 0; i < samples; ++i)
        WriteLe16(out, static_cast<uint16_t>(static_cast<int16_t>((static_cast<int>((i + offset) % 8) - 4) * 2500)));
}

// A class-per-folder set, two clips per class.
cyxwiz::DataRegistry::AudioDatasetEntry WriteSet(const fs::path& root, const std::vector<std::string>& classes) {
    int offset = 0;
    for (const auto& name : classes)
        for (int clip = 0; clip < 2; ++clip) WriteClip(root / name / (name + std::to_string(clip) + ".wav"), offset++);
    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = root.string();
    entry.labeled_subdirs = true;
    entry.target_sr = 8000;
    entry.max_duration = 0.016f;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_audio_wired_roles")) return 1;
    const fs::path root = fs::temp_directory_path() / "cyxwiz_audio_wired_roles";
    std::error_code ignored;
    fs::remove_all(root, ignored);

    auto& registry = cyxwiz::DataRegistry::Instance();
    const auto training = WriteSet(root / "train", {"bird", "cat", "dog"});
    registry.RegisterAudioDataset("audio_train", training);
    registry.RegisterAudioDataset("audio_other", WriteSet(root / "other", {"cat", "dog"}));
    registry.RegisterAudioDataset("audio_same", WriteSet(root / "same", {"bird", "cat", "dog"}));

    cyxwiz::TrainingConfiguration config;
    config.dataset_name = "audio_train";
    config.output_size = 3;
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    config.num_workers = 0;
    config.audio_preprocessing.has_feature_node = true;
    config.audio_preprocessing.feature_type = cyxwiz::AudioFeatureType::Spectrogram;
    config.audio_preprocessing.spec.n_fft = 16;
    config.audio_preprocessing.spec.hop_length = 8;
    const auto wired_test = [&](const std::string& name) {
        cyxwiz::TrainingConfiguration wired = config;
        wired.dataset_roles.test = {name, "label", 7, true};
        return wired;
    };

    const cyxwiz::TrainingRecipe recipe = cyxwiz::AudioTrainingRecipe(training);
    Check(static_cast<bool>(recipe) && static_cast<bool>(recipe.make_test), "the audio recipe has a Run Test role");

    // Training refuses a wired Test set of other classes, naming it.
    std::string training_error;
    auto executor = recipe.make(wired_test("audio_other"), 2, training_error);
    Check(executor == nullptr && training_error.find("audio_other") != std::string::npos &&
              training_error.find("other classes") != std::string::npos,
          "training refuses a Test set of other classes (got '" + training_error + "')");

    // Run Test refuses it with the same reason.
    std::string test_error;
    try {
        auto other = wired_test("audio_other");
        (void)recipe.make_test(other, 2, nullptr, {});
    } catch (const std::runtime_error& error) {
        test_error = error.what();
    }
    Check(!test_error.empty(), "Run Test refuses a Test set whose classes are not the training classes (it tested it)");
    Check(test_error == training_error,
          "Run Test gives training's reason (got '" + test_error + "', training '" + training_error + "')");

    // A wired Test set of the training classes is read whole by Run Test.
    auto same = wired_test("audio_same");
    const cyxwiz::TestRoleBatcher role = recipe.make_test(same, 2, nullptr, {});
    Check(role.rows != nullptr && role.rows->GetNumSamples() == 6,
          "Run Test reads a Test set of the training classes whole");
    Check(role.class_names == training.class_names, "Run Test names the training classes");

    // A set loaded at another rate, whatever its frame count: the model would
    // read other frequencies in the same columns. Both refuse it, saying how to
    // load it.
    auto slower = WriteSet(root / "slower", {"bird", "cat", "dog"});
    slower.target_sr = 4000;
    slower.max_duration = 0.032f;
    cyxwiz::LoadAudioManifest(slower);
    registry.RegisterAudioDataset("audio_slower", slower);
    std::string rate_training, rate_test;
    (void)recipe.make(wired_test("audio_slower"), 2, rate_training);
    try {
        auto wired = wired_test("audio_slower");
        (void)recipe.make_test(wired, 2, nullptr, {});
    } catch (const std::runtime_error& error) {
        rate_test = error.what();
    }
    Check(rate_training.find("'audio_slower' (wired as test) gives clips of 128 samples at 4000 Hz") != std::string::npos &&
              rate_training.find("load it with the same sample rate and length") != std::string::npos,
          "training refuses a Test set at another rate (got '" + rate_training + "')");
    Check(rate_test == rate_training, "and Run Test alike (got '" + rate_test + "')");
    registry.UnregisterAudioDataset("audio_slower");

    // A Test set that is not a loaded audio dataset: one reason for both.
    std::string missing_training, missing_test;
    (void)recipe.make(wired_test("audio_missing"), 2, missing_training);
    try {
        auto missing = wired_test("audio_missing");
        (void)recipe.make_test(missing, 2, nullptr, {});
    } catch (const std::runtime_error& error) {
        missing_test = error.what();
    }
    Check(!missing_training.empty() && missing_test == missing_training,
          "an unloaded Test set is refused alike (training '" + missing_training + "', Run Test '" + missing_test +
              "')");

    registry.UnregisterAudioDataset("audio_train");
    registry.UnregisterAudioDataset("audio_other");
    registry.UnregisterAudioDataset("audio_same");
    fs::remove_all(root, ignored);
    std::cout << "Audio wired roles passed\n";
    return 0;
}
