// Audio data-path benchmark (TOFIX251 251.8).
//
// How long does an audio Data Input take to reach the model? Loads a folder
// of recordings (class folders), then times with the training batcher
// (AudioDatasetBatcher) on a Mel Spectrogram:
//   manifest: listing and checking the recordings (kept after the first run);
//   prepare:  the prepared audio set made or opened (decode and features once);
//   open:     the set's file opened and checked again, cold (its pages dropped
//             from the page cache first; Linux) and warm;
//   epoch N:  one pass of GetNextBatch over every clip, synchronised on the
//             device, in clips per second, with the set on the device when it
//             fits the budget ("on_device"; a GPU only: on ArrayFire's CPU
//             backend every pass reads the file, the faster way there);
//   file epoch N: the same passes with the set read from the file: the data
//             budget set to nothing, which bounds ArrayFire's CPU backend
//             only (a GPU keeps a quarter of its memory; "on_device" says
//             where each pass read).
// Peak resident memory is the process's so far (Linux and macOS): the
// preparation's on a first run, then the resident epochs'. For each path's
// own peak, run again on the kept set, once plain and once with --from-file
// (only the file epochs).
//
//   cyxwiz-bench-audio-data --folder DIR [--cache DIR] [--rate HZ] [--seconds S]
//                           [--batch B] [--epochs E] [--mode head|centre|random|whole]
//                           [--from-file]
//
// --cache DIR is the project folder whose cache/audio keeps the manifest and
// the prepared set: run twice with the same one for a first and a second run.
// CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda|opencl|cpu picks the device. Prints one
// JSON line per measurement.

#include "core/audio_dataset_batcher.h"
#include "core/audio_manifest.h"
#include "core/data_budget.h"
#include "core/project_cache_dir.h"
#include "role_transform_test_util.h"
#include "computation_truth/test_device_selection.h"

#include <arrayfire.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/resource.h>
#endif
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

double Seconds(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

// Peak resident memory in MB, or -1 where it is not measured.
double PeakMegabytes() {
#if defined(__linux__)
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return static_cast<double>(usage.ru_maxrss) / 1024.0;  // KB
#elif defined(__APPLE__)
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return static_cast<double>(usage.ru_maxrss) / 1048576.0;  // bytes
#else
    return -1.0;
#endif
}

// Drops the file's pages from the page cache (Linux; elsewhere false: the
// "cold" open is then warm).
bool DropFromPageCache(const std::filesystem::path& path) {
#if defined(__linux__)
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    ::fdatasync(fd);
    const bool dropped = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0;
    ::close(fd);
    return dropped;
#else
    (void)path;
    return false;
#endif
}

void Print(nlohmann::json line) {
    line["peak_mb"] = PeakMegabytes();
    std::cout << line.dump() << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
    std::string folder, cache, mode = "head";
    int rate = 16000, batch = 64, epochs = 2;
    float seconds = 1.0f;
    bool from_file_only = false;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (key == "--from-file") {
            from_file_only = true;
            --i;
            continue;
        }
        if (i + 1 >= argc) break;
        const std::string value = argv[i + 1];
        if (key == "--folder") folder = value;
        else if (key == "--cache") cache = value;
        else if (key == "--rate") rate = std::atoi(value.c_str());
        else if (key == "--seconds") seconds = static_cast<float>(std::atof(value.c_str()));
        else if (key == "--batch") batch = std::atoi(value.c_str());
        else if (key == "--epochs") epochs = std::atoi(value.c_str());
        else if (key == "--mode") mode = value;
    }
    if (folder.empty()) {
        std::cerr << "usage: cyxwiz-bench-audio-data --folder DIR [--cache DIR] [--rate HZ] [--seconds S] [--batch B] "
                     "[--epochs E] [--mode head|centre|random|whole] [--from-file]\n";
        return 2;
    }
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) {
        std::cerr << "the requested device could not be activated\n";
        return 1;
    }
    if (!cache.empty()) cyxwiz::SetProjectCacheRoot(cache);

    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = folder;
    entry.labeled_subdirs = true;
    entry.target_sr = rate;
    entry.max_duration = seconds;
    entry.clip_mode = mode == "centre"   ? cyxwiz::AudioClipMode::Centre
                      : mode == "random" ? cyxwiz::AudioClipMode::Random
                      : mode == "whole"  ? cyxwiz::AudioClipMode::Whole
                                         : cyxwiz::AudioClipMode::Head;
    auto started = std::chrono::steady_clock::now();
    cyxwiz::LoadAudioManifest(entry);
    Print({{"step", "manifest"}, {"seconds", Seconds(started)}, {"recordings", entry.num_samples}});

    cyxwiz::AudioPreprocessingConfig features;
    features.has_feature_node = true;
    features.feature_type = cyxwiz::AudioFeatureType::MelSpectrogram;
    features.spec.n_fft = 400;
    features.spec.hop_length = 160;
    features.spec.n_mels = 64;
    const cyxwiz::SampleSplitSettings all_train{1.0f, 0.0f, 0.0f, false, 7};
    std::filesystem::path set_path;
    std::string set_key;
    {
        cyxwiz::AudioDatasetBatcher batcher(entry, features, batch, all_train, true, 7);
        started = std::chrono::steady_clock::now();
        batcher.PrepareData();
        Print({{"step", "prepare"}, {"seconds", Seconds(started)}, {"decoded", batcher.DecodedRecordings()},
               {"set_mb", static_cast<double>(batcher.PreparedSet()->TotalValues()) * 4.0 / 1048576.0}});
        set_path = batcher.PreparedSet()->Path();
        set_key = batcher.PreparedSet()->Key();
    }

    // Opening the set again (a second run's start): every record batch's
    // checksum and layout checked. The set above is closed, so its pages can go.
    for (const bool cold : {true, false}) {
        const bool dropped = cold && DropFromPageCache(set_path);
        started = std::chrono::steady_clock::now();
        std::string why;
        const auto set = cyxwiz::PreparedAudioSet::Open(set_path, set_key, entry.manifest->rows.size(), &why);
        Print({{"step", "open"}, {"cache", cold ? (dropped ? "cold" : "cold not available") : "warm"},
               {"seconds", Seconds(started)}, {"opened", set != nullptr}, {"error", why}});
    }

    auto run_epochs = [&](const char* step) {
        cyxwiz::AudioDatasetBatcher batcher(entry, features, batch, all_train, true, 7);
        batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        batcher.PrepareData();
        for (int epoch = 1; epoch <= epochs; ++epoch) {
            batcher.SetPhase(cyxwiz::BatcherPhase::Train);
            batcher.Reset();
            started = std::chrono::steady_clock::now();
            size_t clips = 0;
            while (!batcher.IsEpochComplete()) {
                const auto next = batcher.GetNextBatch();
                if (next.size == 0) break;
                clips += next.size;
            }
            af::sync();
            const double took = Seconds(started);
            Print({{"step", step}, {"epoch", epoch}, {"seconds", took}, {"clips", clips},
                   {"clips_per_second", static_cast<double>(clips) / took}, {"on_device", batcher.SetOnDevice()}});
        }
    };
    if (!from_file_only) run_epochs("epoch");
    // The data budget set to nothing: on the CPU every batch is read from the file.
    cyxwiz::SetDataBudgetBytes(1);
    run_epochs("file epoch");
    cyxwiz::SetDataBudgetBytes(0);
    return 0;
}
