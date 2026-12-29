// Audio from files to the batch's waveforms: decoding against scipy.io.wavfile
// (fixtures/audio_decode_scipy.json, generate_audio_dsp_fixtures.py), only the
// frames a clip's length needs whatever a header claims, every type
// audio_formats.h marks as read written and decoded, names outside ASCII, how a
// labels CSV names its files, the waveform batch against torchaudio's resample
// (fixtures/audio_resample_torchaudio.json) with its one recorded upload, and
// the decoding thread pool. Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND
// asks for.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "audio_file_test_util.h"
#include "oracle/oracle_test.h"
#include "role_transform_test_util.h"

#include "../src/core/audio_clip_list.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_formats.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/path_text.h"
#include "../src/core/training_trace_collector.h"
#include "../src/core/waveform_batch.h"
#include "../src/core/worker_pool.h"
#include "../src/gui/data_input_capabilities.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/audio_crop.h>
#include <cyxwiz/audio_processing.h>

#include <nlohmann/json.hpp>
#include <sndfile.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
// after windows.h
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;
using cyxwiz::AudioData;
using cyxwiz::AudioProcessing;
using cyxwiz::test::ClaimFrames;
using cyxwiz::test::kFlac;
using cyxwiz::test::kWav;
using cyxwiz::test::Tone;
using cyxwiz::test::WriteAudio;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++failures;
}

std::string ThrownBy(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

json Fixture(const char* name) {
    std::ifstream in(fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine/tests/computation_truth/fixtures" / name);
    if (!in) throw std::runtime_error(std::string("cannot open fixture ") + name);
    return json::parse(in);
}

// The most memory the process has had, in bytes.
uint64_t PeakMemory() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters));
    return counters.PeakPagefileUsage;
#else
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return static_cast<uint64_t>(usage.ru_maxrss) * 1024;
#endif
}

cyxwiz::DataRegistry::AudioDatasetEntry Entry(const fs::path& folder, int rate, float seconds, const fs::path& csv = {}) {
    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = folder;
    entry.labeled_subdirs = csv.empty();
    entry.csv_path = csv;
    entry.target_sr = rate;
    entry.max_duration = seconds;
    return entry;
}

cyxwiz::DataRegistry::AudioDatasetEntry Loaded(const fs::path& folder, int rate, float seconds) {
    auto entry = Entry(folder, rate, seconds);
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

size_t UsableClips(const cyxwiz::AudioClipList& list) {
    return static_cast<size_t>(std::count_if(list.clips.begin(), list.clips.end(),
                                             [](const cyxwiz::AudioClip& clip) { return clip.unusable.empty(); }));
}

cyxwiz::AudioPreprocessingConfig SmallSpectrogram() {
    cyxwiz::AudioPreprocessingConfig config;
    config.has_feature_node = true;
    config.feature_type = cyxwiz::AudioFeatureType::Spectrogram;
    config.spec.n_fft = 64;
    config.spec.hop_length = 32;
    return config;
}

const cyxwiz::SampleSplitSettings kAllTrain{1.0f, 0.0f, 0.0f, false, 23};

void TestDecodeAgainstScipy(const fs::path& root) {
    std::cout << "decoding vs scipy.io.wavfile\n";
    const json fixture = Fixture("audio_decode_scipy.json");
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>(), hex = c.at("wav_hex").get<std::string>();
        const fs::path file = root / (name + ".wav");
        {
            std::ofstream out(file, std::ios::binary);
            for (size_t i = 0; i < hex.size(); i += 2) out.put(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
        }
        const auto expected = c.at("mono").get<std::vector<float>>();
        const AudioData read = AudioProcessing::ReadAudio(file);
        double worst = read.samples.size() == expected.size() ? 0.0 : 1.0;
        for (size_t i = 0; i < std::min(read.samples.size(), expected.size()); ++i)
            worst = std::max(worst, std::fabs(static_cast<double>(read.samples[i]) - expected[i]));
        Check(read.valid && read.sample_rate == c.at("rate").get<int>() && worst <= 1e-7,
              name + ": " + std::to_string(read.samples.size()) + " samples, worst difference " + std::to_string(worst));
        // A part of it: the same samples.
        const AudioData part = AudioProcessing::ReadAudio(file, 120, 50);
        Check(part.valid && part.samples == std::vector<float>(read.samples.begin() + 120, read.samples.begin() + 170),
              name + ": 50 frames from frame 120 are those of the whole file");
    }
    const auto boundary = root / "boundary.wav";
    WriteAudio(boundary, kWav, 16000, Tone(65539, 440.0, 16000));
    const auto whole = AudioProcessing::ReadAudio(boundary);
    const auto prefix = AudioProcessing::ReadAudio(boundary, 0, 65536);
    const auto tail = AudioProcessing::ReadAudio(boundary, 65534, 48000);
    Check(whole.valid && whole.samples.size() == 65539 && prefix.valid && prefix.samples.size() == 65536 &&
              std::equal(prefix.samples.begin(), prefix.samples.end(), whole.samples.begin()) &&
              tail.valid && tail.samples == std::vector<float>(whole.samples.end() - 5, whole.samples.end()),
          "mono reads across 65536 frames and a short tail match the complete clip");
    const AudioData past = AudioProcessing::ReadAudio(root / "pcm16_mono.wav", 5000, 10);
    Check(!past.valid && Has(past.error_message, "5000"), "a start past the end is refused (" + past.error_message + ")");
    const AudioData gone = AudioProcessing::ReadAudio(root / "gone.wav");
    Check(!gone.valid && Has(gone.error_message, "gone.wav"), "a missing file is refused (" + gone.error_message + ")");
}

void TestHeaderClaims(const fs::path& root) {
    std::cout << "a header's frame count is not trusted with memory\n";
    const fs::path file = root / "claims.flac";
    const std::vector<float> tone = Tone(8000, 440.0, 8000);
    WriteAudio(file, kFlac, 8000, tone);
    for (const uint64_t frames : {uint64_t{1} << 28, (uint64_t{1} << 36) - 1}) {
        ClaimFrames(file, frames);
        const uint64_t before = PeakMemory();
        const AudioData part = AudioProcessing::ReadAudio(file, 0, 4000, 8000);
        const AudioData whole = AudioProcessing::ReadAudio(file);
        const double grew = static_cast<double>(PeakMemory() - before) / 1048576.0;
        Check(part.valid && part.samples.size() == 4000 && whole.samples.size() == 8000 && grew < 16.0,
              "a header claiming " + std::to_string(frames) + " frames: " + std::to_string(part.samples.size()) + " and " +
                  std::to_string(whole.samples.size()) + " read, peak memory grew " + std::to_string(grew) + " MB");
    }
    // Through a batch at another rate: the clip's 0.25 s at 16 kHz needs 2007 of
    // the file's frames at 8 kHz.
    const AudioData needed = AudioProcessing::ReadAudio(file, 0, 4000, 16000);
    Check(static_cast<int64_t>(needed.samples.size()) == cyxwiz::audio::ResampleInputLength(4000, 8000, 16000),
          "4000 samples at 16 kHz read " + std::to_string(needed.samples.size()) + " frames at 8 kHz");
}

void TestCompressedWindows(const fs::path& root) {
    // Use a nonperiodic signal. An incorrect seek can look right on a tone.
    std::vector<float> data(272017);
    uint32_t state = 65;
    for (auto& v : data) {
        state = 1664525u * state + 1013904223u;
        v = (static_cast<float>(state >> 16) - 32768.0f) / 65536.0f;
    }
    for (const auto format : {kFlac, SF_FORMAT_OGG | SF_FORMAT_VORBIS, SF_FORMAT_OGG | SF_FORMAT_OPUS,
                              SF_FORMAT_MPEG | SF_FORMAT_MPEG_LAYER_III}) {
        const auto file = root / ("window_" + std::to_string(format));
        const int rate = (format & SF_FORMAT_SUBMASK) == SF_FORMAT_OPUS ? 48000 : 16000;
        SF_INFO info{};
        info.format = format;
        info.samplerate = rate;
        info.channels = 1;
        if (!sf_format_check(&info)) continue;
        WriteAudio(file, format, rate, data);
        const auto whole = AudioProcessing::ReadAudio(file);
        const auto n = static_cast<int64_t>(whole.samples.size());
        Check(whole.valid && n > 1601, "compressed window fixture " + std::to_string(format));
        if (!whole.valid || n <= 1601) continue;
        for (const auto first : {n / 2, n - 239}) {
            const auto part = AudioProcessing::ReadAudio(file, first, 1601, rate);
            const auto count = std::min<int64_t>(1601, n - first);
            Check(part.valid && static_cast<int64_t>(part.samples.size()) == count &&
                      std::equal(part.samples.begin(), part.samples.end(), whole.samples.begin() + first),
                  std::to_string(format) + " matches a sequential decode from " + std::to_string(first));
        }
        for (const bool random : {false, true}) {
            namespace training = cyxwiz::audio::training;
            training::SourceRange range;
            const training::CropRequest request{rate, 1601, random, 41, 13};
            const auto crop = training::ReadCrop(file, request, range);
            const auto first = training::CropStart(n - 1601, random, 41, 13);
            Check(crop.valid && range.frames == n && range.first == first && range.skip == 0 &&
                      range.count == 1601 && crop.samples.size() == 1601 &&
                      std::equal(crop.samples.begin(), crop.samples.end(), whole.samples.begin() + first),
                  std::to_string(format) + (random ? " random" : " centre") + " crop matches sequential decode");
        }
        // Mixed lengths, repeated and nested intervals, and a different output
        // rate ratio. A cached frame count must give the same row order.
        namespace training = cyxwiz::audio::training;
        const std::vector<training::CropRequest> requests{
            {16000, 1601, true, 41, 13}, {rate, 3, false, 0, 0}, {rate, 40001, false, 0, 0},
            {16000, 1601, true, 41, 13}, {rate, 1, true, 3, 778}, {8000, 117, true, 19, 35},
            {rate, static_cast<int>(n), false, 0, 1}, {rate, 99, false, 0, 2}};
        std::shared_ptr<const training::VorbisSeekIndex> index;
        training::ReadCachedCrops(file, requests, 0, 1, index);
        Check(!index, "no index beyond the metadata budget");
        const training::CropRequest middle{rate, 16001, false, 0, 0};
        training::ReadCachedCrops(file, {middle}, 0, 65536, index);
        if (index) {
            Check(format == (SF_FORMAT_OGG | SF_FORMAT_VORBIS) && index->frames == n && index->rate == rate,
                  "index only for verified Vorbis");
            const auto compare = [&](const training::CropRequest& draw) {
                bool sought = false;
                const auto values = training::ReadCachedCrops(file, {draw}, n, 65536, index, &sought);
                const auto expected = draw.Range(n, rate);
                const auto& [range, clip] = values.at(0);
                Check(clip.valid && range.first == expected.first && range.skip == expected.skip &&
                          static_cast<int64_t>(clip.samples.size()) == expected.count &&
                          std::equal(clip.samples.begin(), clip.samples.end(), whole.samples.begin() + range.first),
                      "indexed crop agrees with sequential audio through the last sample");
                return sought;
            };
            const bool verified = compare(middle);
            std::cout << "Centre Vorbis crop used verified seek: " << verified << '\n';
            training::CropRequest tail{rate, 239, true, 41, 0};
            while (tail.row < 100000 && tail.Range(n, rate).first < n - 512) ++tail.row;
            Check(tail.row < 100000, "found near-EOF Vorbis draw");
            compare(tail);
            compare({8000, 2175, true, 213, 9});
            // Reject a mismatch in the last block even if all earlier blocks
            // were good. No provisional samples may survive the retry.
            auto stale = std::make_shared<training::VorbisSeekIndex>(*index);
            const auto window = middle.Range(n, rate);
            stale->blocks.at(static_cast<size_t>((window.first + window.count - 1) / 4096))[0] ^= 1;
            index = stale;
            Check(!compare(middle), "mismatched Vorbis block forces sequential replay");
        }
        for (const auto verified : {int64_t{0}, n}) {
            const auto crops = training::ReadCrops(file, requests, verified);
            bool exact = crops.size() == requests.size();
            for (size_t i = 0; exact && i < requests.size(); ++i) {
                const auto expected = requests[i].Range(n, rate);
                const auto& [range, audio] = crops[i];
                exact = audio.valid && audio.sample_rate == rate && range.frames == n &&
                        range.first == expected.first && range.count == expected.count && range.skip == expected.skip &&
                        static_cast<int64_t>(audio.samples.size()) == range.count &&
                        std::equal(audio.samples.begin(), audio.samples.end(), whole.samples.begin() + range.first);
            }
            Check(exact, std::to_string(format) + " grouped crops in row order, known frames " +
                         std::to_string(verified));
        }
        Check(!AudioProcessing::ReadAudio(file, n + 1, 1, rate).valid, "reject a read past the last frame");
    }
}

void TestFormats(const fs::path& root) {
    std::cout << "one table of audio types\n";
    const auto format_of = [](std::string_view ext) {
        if (ext == ".wav") return kWav;
        if (ext == ".flac") return kFlac;
        if (ext == ".ogg" || ext == ".oga") return SF_FORMAT_OGG | SF_FORMAT_VORBIS;
        if (ext == ".opus") return SF_FORMAT_OGG | SF_FORMAT_OPUS;
        if (ext == ".aiff" || ext == ".aif") return SF_FORMAT_AIFF | SF_FORMAT_PCM_16;
        if (ext == ".mp3") return SF_FORMAT_MPEG | SF_FORMAT_MPEG_LAYER_III;
        return 0;
    };
    const fs::path folder = root / "formats";
    std::ofstream csv(root / "formats.csv");
    csv << "file,label\n";
    size_t read = 0;
    for (const auto& format : cyxwiz::audio_formats::kFormats) {
        const std::string ext(format.extension);
        const fs::path file = folder / "all" / ("clip_" + ext.substr(1) + ext);
        if (!format.read) {
            std::ofstream(file) << "not decoded";
            continue;
        }
        ++read;
        WriteAudio(file, format_of(format.extension), 48000, Tone(48000, 1000.0, 48000));
        csv << "all/clip_" << ext.substr(1) << ext << ",x\n";
        const AudioData clip = AudioProcessing::ReadAudio(file);
        const cyxwiz::AudioFileFacts facts = AudioProcessing::CheckAudio(file);
        double power = 0.0;
        for (const float v : clip.samples) power += static_cast<double>(v) * v;
        const double rms = clip.samples.empty() ? 0.0 : std::sqrt(power / static_cast<double>(clip.samples.size()));
        Check(clip.valid && std::fabs(rms - 0.4 / std::sqrt(2.0)) < 0.02 && clip.samples.size() >= 47000,
              ext + " is decoded: " + std::to_string(clip.samples.size()) + " samples, RMS " + std::to_string(rms) + " " +
                  clip.error_message);
        Check(facts.valid && facts.frames == static_cast<int64_t>(clip.samples.size()) && facts.sample_rate == 48000 &&
                  facts.channels == 1 && std::fabs(facts.rms - rms) < 1e-6,
              ext + " passes the whole-file check with those frames and that level " + facts.error_message);
    }
    csv.close();
    const auto by_folder = cyxwiz::ListAudioClips(Entry(folder, 48000, 1.0f));
    const auto by_csv = cyxwiz::ListAudioClips(Entry(folder, 48000, 1.0f, root / "formats.csv"));
    Check(UsableClips(by_folder) == read && UsableClips(by_csv) == read &&
              by_folder.clips.size() == cyxwiz::audio_formats::kFormats.size(),
          "class folders and a labels CSV list the same " + std::to_string(read) + " files (" +
              std::to_string(UsableClips(by_folder)) + ", " + std::to_string(UsableClips(by_csv)) +
              "); the types that are not read are listed as unusable");
    const auto scan = gui::data_input::ScanFolder(cyxwiz::PathText(folder));
    Check(scan.kind == gui::data_input::FolderKind::Audio &&
              scan.files == static_cast<int>(cyxwiz::audio_formats::kFormats.size()),
          "the dialog's folder scan counts every audio type (" + std::to_string(scan.files) + ")");
    Check(cyxwiz::audio_formats::ReadFormatsText() == "WAV, FLAC, OGG, Opus, AIFF and MP3",
          "the help text names the types read: " + cyxwiz::audio_formats::ReadFormatsText());
}

void TestUnicodeNames(const fs::path& root) {
    std::cout << "names outside ASCII\n";
    const fs::path folder = root / fs::path(u8"\u97f3\u58f0\u30c7\u30fc\u30bf");
    const std::vector<float> tone = Tone(2000, 440.0, 8000);
    WriteAudio(folder / fs::path(u8"donn\u00e9es") / fs::path(u8"\u00e9t\u00e9.wav"), kWav, 8000, tone);
    WriteAudio(folder / fs::path(u8"\u65e5\u672c\u8a9e") / fs::path(u8"\u4e00.wav"), kWav, 8000, tone);
    const auto list = cyxwiz::ListAudioClips(Entry(folder, 8000, 0.25f));
    const std::vector<std::string> classes = {cyxwiz::PathText(fs::path(u8"donn\u00e9es")), cyxwiz::PathText(fs::path(u8"\u65e5\u672c\u8a9e"))};
    Check(list.clips.size() == 2 && list.class_names == classes, "a Japanese folder's classes are listed in UTF-8");
    cyxwiz::AudioDatasetBatcher batcher(Loaded(folder, 8000, 0.25f), SmallSpectrogram(), 2, kAllTrain, false, 1);
    batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    Check(batcher.GetNextBatch().size == 2, "both clips reach a batch");
    Check(batcher.SourceSampleName(1) == cyxwiz::PathText(fs::path(u8"\u4e00.wav")), "a clip's name is UTF-8");
    {
        std::ofstream csv(root / "unicode.csv", std::ios::binary);
        csv << "\xEF\xBB\xBF" << "file,label\n" << cyxwiz::PathText(fs::path(u8"donn\u00e9es/\u00e9t\u00e9.wav")) << ",x\n"
            << cyxwiz::PathText(fs::path(u8"\u4e00")) << ",y\n";
    }
    const auto by_csv = cyxwiz::ListAudioClips(Entry(folder, 8000, 0.25f, root / "unicode.csv"));
    Check(UsableClips(by_csv) == 2, "a UTF-8 labels CSV names them, by path and by bare name");
    // The GUI's folder field and file dialogs give UTF-8 text.
    Check(cyxwiz::PathFromText(cyxwiz::PathText(folder)) == folder &&
              gui::data_input::ScanFolder(cyxwiz::PathText(folder)).files == 2,
          "the folder as UTF-8 text opens it");
}

void TestCsvNames(const fs::path& root) {
    std::cout << "which file a labels CSV row means\n";
    const fs::path folder = root / "csv";
    WriteAudio(folder / "0001.wav", kWav, 8000, Tone(2000, 300.0, 8000));
    WriteAudio(folder / "speakerA" / "0001.wav", kWav, 8000, Tone(2000, 700.0, 8000));
    WriteAudio(folder / "speakerB" / "0001.wav", kWav, 8000, Tone(2000, 1500.0, 8000));
    WriteAudio(folder / "speakerB" / "0002.wav", kWav, 8000, Tone(2000, 900.0, 8000));
    WriteAudio(folder / "speakerB" / "0003.wav", kWav, 8000, Tone(2000, 900.0, 8000));
    WriteAudio(folder / "speakerB" / "0003.flac", kFlac, 8000, Tone(2000, 900.0, 8000));
    WriteAudio(folder / "speakerA" / "0004.wav", kWav, 8000, Tone(2000, 1100.0, 8000));
    const auto list = [&](const std::string& rows, const std::string& name_column = {}) {
        const fs::path csv = root / "rows.csv";
        std::ofstream(csv) << "file,label\n" << rows;
        auto entry = Entry(folder, 8000, 0.25f, csv);
        entry.filename_col = name_column;
        return cyxwiz::ListAudioClips(entry);
    };
    const auto named = list("speakerA/0001.wav,x\nspeakerB/0001.wav,y\n0001.wav,x\nspeakerB/0002,y\n0004,x\nmissing.wav,x\n");
    const std::vector<fs::path> expected = {folder / "speakerA/0001.wav", folder / "speakerB/0001.wav", folder / "0001.wav",
                                            folder / "speakerB/0002.wav", folder / "speakerA/0004.wav"};
    bool same = UsableClips(named) == expected.size();  // missing.wav is the sixth row, unusable
    for (size_t i = 0; same && i < expected.size(); ++i) same = fs::equivalent(named.clips[i].path, expected[i]);
    Check(same, "rows resolve relative to the folder first, then without the extension, then by a name one file has");
    for (const auto& [row, first, second] :
         {std::tuple{"speakerB/0003,x\n", "speakerB/0003.wav", "speakerB/0003.flac"}, {"0003,x\n", "speakerB/0003.flac", "speakerB/0003.wav"}}) {
        const std::string why = ThrownBy([&, r = row] { list(r); });
        Check(Has(why, first) && Has(why, second), std::string("an ambiguous name is refused with both files: ") + why);
    }
    // A file listed twice (TOFIX251 251.10d audit 3), by any of its names:
    // with the same label the later row is unusable, saying where the first
    // is (the data counts show it); with another label the CSV is refused,
    // with up to three examples. Fail-first: both rows were clips, and could
    // land in Train and in Test.
    const auto twice = list("speakerA/0001.wav,x\nspeakerB/0002.wav,y\nspeakerA/0001,x\n0004,x\nspeakerA/0004.wav,x\n");
    Check(twice.clips.size() == 5 && UsableClips(twice) == 3 &&
              twice.clips[2].unusable == "listed again on line 4; its first row (line 2) is used" &&
              Has(twice.clips[4].unusable, "listed again on line 6; its first row (line 5)"),
          "a file listed again with the same label is one clip; the later row is unusable, saying why (" +
              (twice.clips.size() > 2 ? twice.clips[2].unusable : std::string()) + ")");
    const std::string relabelled = ThrownBy([&] {
        list("speakerA/0001.wav,x\nspeakerA/0001,y\nspeakerB/0002,x\nspeakerB/0002.wav,y\nspeakerA/0004.wav,x\n"
             "0004,z\nspeakerB/0001.wav,x\nspeakerB/0001,y\n");
    });
    Check(Has(relabelled, "4 row(s) give a file another value than its first row") &&
              Has(relabelled, "'speakerA/0001.wav' (label on line 2: x, on line 3: y)") &&
              Has(relabelled, "'speakerA/0004.wav' (label on line 6: x, on line 7: z)") && !Has(relabelled, "line 9"),
          "a file listed again with another label is refused, with three examples: " + relabelled);
    fs::remove(folder / "0001.wav");
    const std::string why = ThrownBy([&] { list("0001.wav,x\n"); });
    Check(Has(why, "speakerA/0001.wav") && Has(why, "speakerB/0001.wav"), "a bare name in two folders is refused: " + why);
    const std::string column = ThrownBy([&] { list("speakerA/0001.wav,x\n", "clip"); });
    Check(Has(column, "'clip'") && Has(column, "file, label"), "a named column that is not there is refused: " + column);
}

void TestWaveformBatch() {
    std::cout << "the waveform batch vs torchaudio.functional.resample\n";
    const json fixture = Fixture("audio_resample_torchaudio.json");
    // A clip of each rate to 16 kHz, one already at it, and a short one.
    std::vector<AudioData> clips;
    std::vector<std::vector<float>> expected;
    const auto add = [&](int rate, std::vector<float> samples, std::vector<float> out) {
        AudioData clip;
        clip.samples = std::move(samples);
        clip.num_samples = clip.samples.size();
        clip.sample_rate = rate;
        clip.valid = true;
        clips.push_back(std::move(clip));
        expected.push_back(std::move(out));
    };
    for (const auto& c : fixture.at("cases")) {
        if (c.at("new_rate").get<int>() != 16000) continue;
        const auto input = c.at("input").get<std::vector<float>>(), out = c.at("out").get<std::vector<float>>();
        const size_t n = c.at("samples").get<size_t>(), m = c.at("out_samples").get<size_t>();
        for (size_t s = 0; s < input.size() / n; ++s)
            add(c.at("orig_rate").get<int>(), {input.begin() + s * n, input.begin() + (s + 1) * n},
                {out.begin() + s * m, out.begin() + (s + 1) * m});
    }
    const std::vector<float> tone = Tone(900, 500.0, 16000);
    add(16000, tone, tone);
    constexpr int64_t kSamples = 850;  // longer than the 800 of the resampled clips, shorter than the tone
    std::vector<int64_t> rows;
    for (size_t i = 0; i < clips.size(); ++i) rows.push_back(static_cast<int64_t>(i) * 7);

    auto& trace = cyxwiz::TrainingTraceCollector::Instance();
    trace.StartRun("audio ingress");
    const cyxwiz::WaveformBatch batch = cyxwiz::MakeWaveformBatch("test", clips, rows, 16000, kSamples);
    uint64_t uploads = 0, bytes = 0;
    for (const auto& group : trace.Snapshot().host_upload_groups) {
        uploads += group.event_count;
        bytes += group.bytes;
    }
    trace.FinishRun("completed");
    Check(uploads == 1, "a batch of " + std::to_string(clips.size()) + " clips at four rates is one upload (" +
                            std::to_string(uploads) + ", " + std::to_string(bytes) + " bytes)");
    Check(batch.waveform.Shape() == std::vector<size_t>({clips.size(), kSamples}) && batch.sample_rate == 16000 &&
              batch.row_ids == rows && batch.lengths.GetDataType() == cyxwiz::DataType::Int32,
          "waveforms [clips, samples], Int32 lengths, the rate and the rows");
    const float* values = batch.waveform.ReadData<float>();
    const int32_t* lengths = batch.lengths.ReadData<int32_t>();
    double worst = 0.0, largest = 0.0, after = 0.0;
    bool lengths_right = true;
    for (size_t i = 0; i < clips.size(); ++i) {
        const size_t length = std::min<size_t>(expected[i].size(), kSamples);
        lengths_right = lengths_right && lengths[i] == static_cast<int32_t>(length);
        for (size_t t = 0; t < static_cast<size_t>(kSamples); ++t) {
            const double v = values[i * kSamples + t];
            if (t < length) {
                worst = std::max(worst, std::fabs(v - expected[i][t]));
                largest = std::max(largest, std::fabs(static_cast<double>(expected[i][t])));
            } else {
                after = std::max(after, std::fabs(v));
            }
        }
    }
    std::printf("  waveforms: error %.3e (tolerance 1e-04), after each clip's end %.1e\n", worst / largest, after);
    Check(worst / largest <= 1e-4 && lengths_right && after == 0.0,
          "each clip is torchaudio's at its own length, zeros after it");

    const cyxwiz::WaveformBatch plain = cyxwiz::MakeWaveformBatch("test", {clips.back(), clips.back()}, {0, 1}, 16000, 1000);
    const float* p = plain.waveform.ReadData<float>();
    Check(std::equal(tone.begin(), tone.end(), p + 1000) && p[1999] == 0.0f && plain.lengths.ReadData<int32_t>()[1] == 900,
          "clips at the batch's rate are their samples, padded with zeros");

    // Reject before allocating the host staging area or narrowing an offset.
    for (const bool offset : {false, true}) {
        bool refused = false;
        try {
            const auto length = offset ? 2 : int64_t{1} << 30;
            const auto skip = offset ? int64_t{1} << 31 : 0;
            (void)cyxwiz::MakeWaveformBatch("test", {clips.back(), clips.back()}, {0, 1}, 16000, length, {0, skip});
        } catch (const std::overflow_error&) {
            refused = true;
        }
        Check(refused, offset ? "reject an oversized offset" : "reject an oversized waveform batch");
    }
}

void TestWorkerPool() {
    std::cout << "kept threads\n";
    cyxwiz::WorkerPool pool(4);
    std::mutex mutex;
    std::set<std::thread::id> threads;
    std::atomic<int> sum{0};
    for (int run = 0; run < 50; ++run)
        pool.Run(32, [&](size_t i) {
            sum += static_cast<int>(i);
            const std::lock_guard<std::mutex> lock(mutex);
            threads.insert(std::this_thread::get_id());
        });
    Check(sum == 50 * 31 * 16 && threads.size() <= 4 && threads.count(std::this_thread::get_id()) == 0,
          "50 runs of 32 items on " + std::to_string(threads.size()) + " threads");
    const std::string thrown = ThrownBy([&] {
        pool.Run(32, [](size_t i) {
            if (i == 7) throw std::runtime_error("item 7");
        });
    });
    Check(thrown == "item 7", "an item's exception reaches the caller (" + thrown + ")");
    int again = 0;
    pool.Run(1, [&](size_t) { ++again; });
    pool.Run(0, [&](size_t) { ++again; });
    Check(again == 1, "the pool runs on after it");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_audio_ingress")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_audio_ingress_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    try {
        TestDecodeAgainstScipy(root);
        TestHeaderClaims(root);
        TestFormats(root);
        TestCompressedWindows(root);
        TestUnicodeNames(root);
        TestCsvNames(root);
        TestWaveformBatch();
        TestWorkerPool();
    } catch (const std::exception& e) {
        std::cout << std::flush;
        std::cerr << "FAIL: " << e.what() << '\n';
        ++failures;
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + " checks\n" : std::string("all checks passed\n"));
    return failures ? 1 : 0;
}
