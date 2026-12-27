#pragma once

// The recordings and texts a graph's paired speech Data Input names, loaded and
// registered as its Apply does (AudioLoader), for the programs that run a graph
// file without the window.

#include "../src/core/audio_input_presentation.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_model.h"
#include "../src/core/path_text.h"

#include <filesystem>
#include <string>

namespace cyxwiz::test {

// `node` is marked loaded. A relative file path starts at `base`, or at the
// working folder without one.
inline DataRegistry::AudioDatasetEntry LoadPairedRecordings(::gui::MLNode& node, const std::filesystem::path& base = {}) {
    auto& p = node.parameters;
    p["data_loaded"] = p["configured"] = "true";
    const auto text = [&p](const char* key) {
        const auto it = p.find(key);
        return it == p.end() ? std::string() : it->second;
    };
    const auto settings = audio_input_view::ReadPairedSpeechSettings(p);
    DataRegistry::AudioDatasetEntry entry;
    entry.paired = true;
    entry.labeled_subdirs = false;
    entry.csv_path = base / PathFromText(text("file_path"));
    entry.folder_path = entry.csv_path.parent_path();
    entry.filename_col = settings.audio_column;
    entry.text_col = settings.text_column;
    entry.speaker_col = settings.speaker_column;
    entry.group_col = settings.group_column;
    entry.durations_col = settings.durations_column;
    entry.durations_mode = settings.durations;
    entry.durations_count = settings.durations_count;
    entry.lowercase = settings.lowercase;
    entry.delimiter = settings.delimiter;
    entry.has_header = settings.has_header;
    entry.quote = settings.quote;
    entry.clip_mode = AudioClipMode::Whole;
    if (!text("sample_rate").empty()) entry.target_sr = std::stoi(text("sample_rate"));
    LoadAudioManifest(entry);
    DataRegistry::Instance().RegisterAudioDataset(text("dataset_name"), entry);
    return entry;
}

}  // namespace cyxwiz::test
