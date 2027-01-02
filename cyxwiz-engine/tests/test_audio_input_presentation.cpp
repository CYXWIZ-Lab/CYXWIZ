// What the audio screens say (mockup M1): the Data Input's format table, set
// summary, clip mode text and frames; Normalize's statistics and their state;
// the "What it does" rows of the feature nodes and Normalize; what a Sound
// column of a table becomes, and a graph saved before a table had one.
// Pure strings, no device.

#include "paired_speech_graph_test_util.h"
#include "../src/core/audio_input_presentation.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/normalize_from_training.h"
#include "../src/gui/node_editor.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace view = cyxwiz::audio_input_view;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

const view::FormatChip* Chip(const std::vector<view::FormatChip>& chips, const std::string& name) {
    for (const auto& chip : chips)
        if (chip.name == name) return &chip;
    return nullptr;
}

cyxwiz::AudioPreprocessingConfig Mel() {
    cyxwiz::AudioPreprocessingConfig mel;
    mel.has_feature_node = true;
    mel.feature_type = cyxwiz::AudioFeatureType::MelSpectrogram;
    mel.spec.n_fft = 512;
    mel.spec.hop_length = 256;
    mel.spec.n_mels = 40;
    mel.spec.scale = cyxwiz::audio::FeatureScale::Decibel;
    return mel;
}

void TestFormats() {
    std::cout << "the format table\n";
    const auto chips = view::FormatChips({"0/a.wav", "0/b.WAV", "1/c.mp3", "1/d.m4a", "notes.txt"});
    const auto* wav = Chip(chips, "WAV");
    const auto* mp3 = Chip(chips, "MP3");
    const auto* flac = Chip(chips, "FLAC");
    const auto* m4a = Chip(chips, "M4A");
    Check(wav && wav->read && wav->files == 2 && Has(wav->text, "2 files"), "WAV counts its files, any case: " + (wav ? wav->text : ""));
    Check(mp3 && mp3->read && mp3->text.find("not read") == std::string::npos, "MP3 is read (the decoder reads it)");
    Check(flac && flac->read && flac->files == 0 && flac->text == "FLAC", "a type read but absent shows its name alone");
    Check(m4a && !m4a->read && Has(m4a->text, "M4A: not read") && Has(m4a->text, "1 file"),
          "a type not read shows when the folder has it: " + (m4a ? m4a->text : ""));
    Check(!Chip(view::FormatChips({}), "M4A"), "and only then");
}

void TestClipViews() {
    std::cout << "the clip options\n";
    view::SetFacts facts;
    facts.seconds = {0.19, 0.5, 0.8, 1.31, 1.2, 0.4};
    facts.classes = 10;
    facts.sample_rate = 8000;
    const std::string summary = view::SummaryText(facts);
    Check(Has(summary, "6 clips") && Has(summary, "10 classes") && Has(summary, "8000 Hz mono") &&
              Has(summary, "0.19 to 1.31 s") && Has(summary, "4.4 s in all"),
          "the summary: " + summary);
    const auto mel = Mel();
    const auto head = view::MakeClipView(cyxwiz::AudioClipMode::Head, 1.0, 8000, &facts, &mel);
    Check(head.shows_length && Has(head.length_note, "2 of 6 clips are longer") &&
              Has(head.mode_text, "cut at 1.0 s") && Has(head.mode_text, "2 of 6 clips are longer than 1.0 s"),
          "Head: the cap, and the clips that lose their end: " + head.mode_text);
    // 8000 samples, centred, hop 256: 1 + 8000 / 256 = 32 frames.
    Check(head.frame_text == "Mel Spectrogram (n_fft 512, hop 256): 32 frames x 40 mel bins for every clip.",
          "the frames at the cap: " + head.frame_text);
    const auto centre = view::MakeClipView(cyxwiz::AudioClipMode::Centre, 1.0, 8000, &facts, &mel);
    Check(Has(centre.mode_text, "around its middle") && Has(centre.mode_text, "padded with silence after its end"),
          "Centre pads a shorter clip after its end, as the batcher does: " + centre.mode_text);
    const auto random = view::MakeClipView(cyxwiz::AudioClipMode::Random, 1.0, 8000, &facts, &mel);
    Check(Has(random.mode_text, "drawn again each epoch") && Has(random.mode_text, "Validation and Test: the middle"),
          "Random: Train only, replayed on resume");
    const auto whole = view::MakeClipView(cyxwiz::AudioClipMode::Whole, 1.0, 8000, &facts, &mel);
    // 0.19 s = 1520 samples: 1 + 1520 / 256 = 6; 1.31 s = 10480: 1 + 40 = 41.
    Check(!whole.shows_length && Has(whole.mode_text, "(0.19 to 1.31 s)") && Has(whole.mode_text, "LSTM, GRU and RNN layers stop") &&
              whole.frame_text == "Mel Spectrogram (n_fft 512, hop 256): 6 to 41 frames x 40 mel bins, each clip's own.",
          "Whole clip: no cap, which layers read the lengths, each clip's frames: " + whole.frame_text);
    const auto unloaded = view::MakeClipView(cyxwiz::AudioClipMode::Head, 1.0, 8000, nullptr, nullptr);
    Check(unloaded.length_note == "seconds" && unloaded.frame_text.empty() &&
              unloaded.mode_text.find("longer than") == std::string::npos,
          "before the set is loaded, and with a feature node whose settings are wrong: no counts, no frames");
    // No feature node: the model reads the raw waveform, and the card says so.
    const cyxwiz::AudioPreprocessingConfig none;
    const auto raw_head = view::MakeClipView(cyxwiz::AudioClipMode::Head, 1.0, 8000, &facts, &none);
    Check(raw_head.frame_text == "No feature node: the model reads the raw waveform, 8000 samples x 1 value for every clip.",
          "the raw waveform at the cap: " + raw_head.frame_text);
    const auto raw_whole = view::MakeClipView(cyxwiz::AudioClipMode::Whole, 1.0, 8000, &facts, &none);
    Check(raw_whole.frame_text ==
              "No feature node: the model reads the raw waveform, 1520 to 10480 samples x 1 value, each clip's own.",
          "the raw waveform, whole clips: " + raw_whole.frame_text);
    const auto raw_unloaded = view::MakeClipView(cyxwiz::AudioClipMode::Whole, 1.0, 8000, nullptr, &none);
    Check(Has(raw_unloaded.frame_text, "as many samples as each clip has"),
          "the raw waveform before the set is loaded: " + raw_unloaded.frame_text);
    const auto tiny = view::MakeClipView(cyxwiz::AudioClipMode::Head, 0.01, 8000, &facts, &mel);
    Check(Has(tiny.frame_text, "too short for n_fft 512"), "a cap too short for the node says so: " + tiny.frame_text);
}

// The Data Input tells "no feature node" (the raw waveform) from "a feature
// node whose settings are wrong": the card must not call a mistyped Mel
// Spectrogram the raw waveform.
void TestFeatureAfterInput() {
    std::cout << "the feature node after the input\n";
    gui::MLNode input;
    input.id = 1;
    input.type = gui::NodeType::DataInput;
    gui::MLNode split;
    split.id = 2;
    split.type = gui::NodeType::DataSplit;
    gui::MLNode mel;
    mel.id = 3;
    mel.type = gui::NodeType::MelSpectrogram;
    mel.parameters = {{"n_fft", "512"}, {"hop_length", "256"}, {"n_mels", "40"}, {"scale", "db"}};
    gui::MLNode conv;
    conv.id = 4;
    conv.type = gui::NodeType::Conv1D;
    const std::vector<gui::NodeLink> through_mel = {{1, 1, 0, 2, 0}, {2, 2, 0, 3, 0}, {3, 3, 0, 4, 0}};
    const std::vector<gui::NodeLink> straight = {{1, 1, 0, 2, 0}, {2, 2, 0, 4, 0}};
    cyxwiz::AudioPreprocessingConfig feature;
    Check(view::FindFeatureAfterInput({input, split, mel, conv}, through_mel, 1, feature) ==
                  view::FeatureAfterInput::Feature &&
              feature.feature_type == cyxwiz::AudioFeatureType::MelSpectrogram && feature.spec.n_mels == 40,
          "a Mel Spectrogram after the Data Split is the input's feature node");
    int found_id = 0;
    view::FindFeatureAfterInput({input, split, mel, conv}, through_mel, 1, feature, &found_id);
    Check(found_id == 3, "the feature node's id, for Show on canvas: " + std::to_string(found_id));
    cyxwiz::AudioPreprocessingConfig none;
    Check(view::FindFeatureAfterInput({input, split, mel, conv}, straight, 1, none, &found_id) ==
                  view::FeatureAfterInput::None &&
              !none.has_feature_node && found_id == -1,
          "no feature node on the path: the raw waveform, no id");
    gui::MLNode wrong = mel;
    wrong.parameters["n_fft"] = "0";
    cyxwiz::AudioPreprocessingConfig bad;
    Check(view::FindFeatureAfterInput({input, split, wrong, conv}, through_mel, 1, bad) ==
              view::FeatureAfterInput::Invalid,
          "a feature node whose settings are wrong is not taken for the raw waveform");

    const std::vector<gui::MLNode> graph = {input, split, mel, conv};
    const std::string key = view::FeatureNodeKey(graph, view::FeatureAfterInput::Feature, 3);
    Check(key == view::FeatureNodeKey(graph, view::FeatureAfterInput::Feature, 3), "the same node: the same key");
    gui::MLNode hop = mel;
    hop.parameters["hop_length"] = "128";
    Check(view::FeatureNodeKey({input, split, hop, conv}, view::FeatureAfterInput::Feature, 3) != key,
          "a parameter of the feature node changed: another key");
    gui::MLNode added = mel;
    added.parameters["deltas"] = "delta";
    Check(view::FeatureNodeKey({input, split, added, conv}, view::FeatureAfterInput::Feature, 3) != key,
          "a parameter added: another key");
    Check(view::FeatureNodeKey(graph, view::FeatureAfterInput::Invalid, 3) != key, "found otherwise: another key");
    Check(view::FeatureNodeKey(graph, view::FeatureAfterInput::None, -1) !=
              view::FeatureNodeKey(graph, view::FeatureAfterInput::Feature, 3),
          "no feature node: another key");
}

// Normalize on the raw waveform (no feature node): per clip says samples.
void TestWaveformNormalize() {
    std::cout << "Normalize on the raw waveform\n";
    gui::MLNode norm;
    norm.id = 5;
    norm.type = gui::NodeType::Normalize;
    norm.parameters = {{"statistics", "per_clip"}};
    cyxwiz::TrainingConfiguration compiled;
    compiled.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    compiled.audio_preprocessing.has_feature_node = false;
    std::string computes;
    for (const auto& row : view::WhatItDoes(norm, &compiled))
        if (row.label == "Computes") computes = row.value;
    Check(Has(computes, "each clip's own mean and std over its real samples") &&
              Has(computes, "the padding after each clip's own samples is 0") && !Has(computes, "frames"),
          "per clip on the raw waveform: " + computes);
    Check(Has(view::StatisticsChoices()[0].hint, "not for the raw waveform") &&
              Has(view::StatisticsChoices()[1].hint, "the raw waveform too"),
          "the choices say which statistics the raw waveform takes");
}

void TestNormalize() {
    std::cout << "Normalize's statistics\n";
    const auto& choices = view::StatisticsChoices();
    Check(choices.size() == 6 && choices[0].word == "per_bin" && choices[1].word == "per_clip" && choices[2].word == "same",
          "the audio choices first, as M1 lists them");
    Check(choices.back().word == "training" && choices.back().label == "From the training rows" &&
              Has(choices.back().hint, "not for audio"),
          "From the training rows can be chosen, and says it is not for audio");
    const std::string measured = view::StatisticsState("training", nullptr, 0);
    Check(Has(measured, "Measured at the start of every run on the Train part only") && !Has(measured, "typed") &&
              Has(measured, cyxwiz::kNormalizeTrainingNotForAudio),
          "From the training rows says it is measured, not typed: " + measured);
    Check(Has(view::ScalingFacts("training"), "measured at each run's start") &&
              !Has(view::ScalingFacts("training"), "typed"),
          "the Data Input's scaling line for it: " + view::ScalingFacts("training"));
    ::gui::MLNode from_rows;
    from_rows.type = ::gui::NodeType::Normalize;
    from_rows.parameters = {{"statistics", "training"}};
    const auto computes_of = [&from_rows](const cyxwiz::TrainingConfiguration* compiled) {
        for (const auto& row : view::WhatItDoes(from_rows, compiled))
            if (row.label == "Computes") return row.value;
        return std::string();
    };
    cyxwiz::TrainingConfiguration table;
    table.preprocessing_domain = cyxwiz::PreprocessingDomain::Tabular;
    Check(Has(computes_of(&table), "measured at the start of every run on the Train part only") &&
              !Has(computes_of(&table), "typed"),
          "What it does, on a table: " + computes_of(&table));
    cyxwiz::TrainingConfiguration clips;
    clips.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    clips.audio_preprocessing.has_feature_node = true;
    Check(Has(computes_of(&clips), "Compile refuses it") && Has(computes_of(&clips), "is not for audio") &&
              !Has(computes_of(&clips), "padding after each clip's own frames is 0"),
          "What it does, on audio: " + computes_of(&clips));
    Check(Has(view::StatisticsState("per_bin", nullptr, 40), "Not fitted yet") &&
              Has(view::StatisticsState("per_bin", nullptr, 40), "40 means and 40 standard deviations") &&
              Has(view::StatisticsState("per_bin", nullptr, 40), "its middle window"),
          "per bin before training: " + view::StatisticsState("per_bin", nullptr, 40));
    cyxwiz::AudioBinStatistics statistics;
    statistics.mean.assign(40, 0.0);
    statistics.std.assign(40, 1.0);
    statistics.frames = 5120;
    const auto step = cyxwiz::AudioBinStatisticsStep(statistics, "Normalize", 320);
    const std::string fitted = view::StatisticsState("per_bin", &step, 40);
    cyxwiz::TrainingConfiguration trained;
    trained.fitted_steps = {step};
    Check(view::NormalizeState("per_bin", "Normalize", &trained, 40) == fitted, "uses this node's statistics");
    Check(Has(view::NormalizeState("per_bin", "Renamed", &trained, 40), "Not fitted yet"),
          "renaming a node drops the old fit immediately");
    trained.fitted_steps = {cyxwiz::AudioBinStatisticsStep(statistics, "Normalize", 18)};
    Check(Has(view::NormalizeState("per_bin", "Normalize", &trained, 40), "18 Train clips"),
          "replacing the model refreshes a same-name fit");
    Check(Has(view::NormalizeState("per_bin", "Normalize", nullptr, 40), "Not fitted yet"),
          "clearing the model drops its fit");
    Check(Has(fitted, "Fitted on 320 Train clips over 5120 real frames: 40 means"), "per bin after: " + fitted);
    Check(Has(view::StatisticsState("per_clip", nullptr, 0), "Nothing is fitted or kept"), "per clip keeps nothing");
    Check(Has(view::StatisticsState("imagenet", nullptr, 0), "Not for audio features"), "image statistics say so");
    Check(view::ScalingFacts("per_bin") == "per bin, fitted on the Train clips", "the Data Input's Scaling row");
}

void TestPitchWords() {
    const auto computes = [](const std::map<std::string, std::string>& settings) {
        gui::MLNode pitch;
        pitch.id = 9;
        pitch.type = gui::NodeType::Pitch;
        pitch.parameters = settings;
        const auto rows = view::WhatItDoes(pitch, nullptr);
        return rows.empty() ? std::string() : rows.front().value;
    };
    const std::string own = computes({}), whole = computes({{"fmin", "80"}, {"fmax", "400"}, {"normalization", "whole_set"}});
    Check(own.find("from 65 to 600 Hz") != std::string::npos && own.find("each speaker's own mean") != std::string::npos,
          "Pitch says its range and its scale: " + own);
    Check(whole.find("from 80 to 400 Hz") != std::string::npos && whole.find("the whole set") != std::string::npos,
          "and those that were set: " + whole);
    Check(computes({{"normalization", "loud"}}).empty(), "a setting that is wrong gets no words of what it does");
}

void TestWhatItDoes() {
    TestPitchWords();
    std::cout << "what it does\n";
    gui::MLNode mel;
    mel.id = 4;
    mel.type = gui::NodeType::MelSpectrogram;
    mel.parameters = {{"n_fft", "512"}, {"hop_length", "256"}, {"n_mels", "40"}, {"scale", "db"}};
    const auto rows = view::WhatItDoes(mel, nullptr);
    const auto value = [&](const std::vector<view::Row>& r, const std::string& label) {
        for (const auto& row : r)
            if (row.label == label) return row.value;
        return std::string();
    };
    Check(rows.size() == 5 && Has(value(rows, "Computes"), "40 HTK mel bands") &&
              Has(value(rows, "Computes"), "80 dB below the clip's peak") && Has(value(rows, "Gives"), "[frames x 40]"),
          "a Mel Spectrogram: " + value(rows, "Computes"));
    Check(Has(value(rows, "Runs in"), "Not in a pipeline run or a code export"),
          "it says where it does not run: " + value(rows, "Runs in"));
    Check(Has(value(rows, "Matches"), "torchaudio MelSpectrogram and its scale"), "its oracle: " + value(rows, "Matches"));
    cyxwiz::TrainingConfiguration compiled;
    compiled.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    compiled.audio_preprocessing = Mel();
    compiled.audio_preprocessing.feature_node_id = 4;
    compiled.audio_preprocessing.clip_samples = 8000;
    compiled.audio_preprocessing.spec.sample_rate = 8000;
    const auto with = view::WhatItDoes(mel, &compiled);
    Check(Has(value(with, "Gives"), "1.0 s clips: 32 frames") && Has(value(with, "Computes"), "to 4000 Hz"),
          "with the compiled graph, the frames and the band edge: " + value(with, "Gives"));
    Check(Has(value(rows, "Runs on"), "once when training starts") && Has(value(rows, "Runs on"), "Random (Train)") &&
              Has(value(with, "Runs on"), "once when training starts, kept in the project's prepared audio set") &&
              !Has(value(with, "Runs on"), "every batch"),
          "computed once into the prepared audio set: " + value(with, "Runs on"));
    compiled.audio_preprocessing.clip_mode = cyxwiz::AudioClipMode::Random;
    Check(Has(value(view::WhatItDoes(mel, &compiled), "Runs on"), "on every batch, from the recordings kept whole"),
          "a Random window: on every batch from the kept recordings");
    compiled.audio_preprocessing.clip_mode = cyxwiz::AudioClipMode::Whole;
    Check(Has(value(view::WhatItDoes(mel, &compiled), "Gives"), "Whole clips: up to 32 frames"), "whole clips");

    gui::MLNode mfcc;
    mfcc.type = gui::NodeType::MFCC;
    mfcc.parameters = {{"n_mfcc", "13"}, {"n_mels", "128"}};
    Check(Has(value(view::WhatItDoes(mfcc, nullptr), "Computes"), "keeping 13 coefficients"), "an MFCC");

    gui::MLNode normalize;
    normalize.type = gui::NodeType::Normalize;
    normalize.parameters = {{"statistics", "per_bin"}};
    const auto norm = view::WhatItDoes(normalize, nullptr);
    Check(Has(value(norm, "Computes"), "fitted on the Train clips' real frames") &&
              Has(value(norm, "Computes"), "padding after each clip's own frames is 0") &&
              Has(value(norm, "Matches"), "masked"),
          "Normalize per bin: " + value(norm, "Computes"));
    // The Audio Augmentation: what it draws, where each step runs, Train only,
    // and what a mask's 0 is.
    gui::MLNode augment;
    augment.type = gui::NodeType::AudioAugmentation;
    const auto aug = view::WhatItDoes(augment, nullptr);
    Check(aug.size() == 4 && Has(value(aug, "Computes"), "gain -6 to 6 dB (p 0.5)") &&
              Has(value(aug, "Computes"), "a resumed run draws the same"),
          "the Audio Augmentation computes: " + value(aug, "Computes"));
    Check(Has(value(aug, "Runs on"), "the steps before the masks, in that order, on each batch's waveforms, before the feature node") &&
              Has(value(aug, "Runs on"), "the mean after a per-clip or per-bin Normalize") &&
              Has(value(aug, "Runs on"), "0 is a loud value for dB, log or MFCC features"),
          "where it runs, and what a mask's 0 is: " + value(aug, "Runs on"));
    Check(Has(value(aug, "Runs in"), "Train only. Validation, Test, Run Test") && Has(value(aug, "Matches"), "torchaudio gain"),
          "Train only, and its oracle: " + value(aug, "Runs in"));
    augment.parameters = {{"gain_probability", "0"}, {"noise_probability", "0"}};
    const std::string masks_only = value(view::WhatItDoes(augment, nullptr), "Runs on");
    Check(!Has(masks_only, "waveforms") && Has(masks_only, "the prepared audio set keeps the features"),
          "masks alone run on the kept features: " + masks_only);
    augment.parameters = {{"gain_probability", "0"}, {"noise_probability", "0"}, {"freq_mask_probability", "0"},
                          {"time_mask_probability", "0"}};
    Check(Has(value(view::WhatItDoes(augment, nullptr), "Runs on"), "nothing: every probability is 0"), "every probability 0");
    augment.parameters = {{"gain_probability", "2"}};
    Check(view::WhatItDoes(augment, nullptr).empty(), "a setting out of range shows no rows (the setting says why)");

    // Global Avg / Max Pool (TOFIX251 251.10a): what it pools, and whether it
    // reads each row's length, from the compiled graph.
    gui::MLNode pool;
    pool.id = 7;
    pool.type = gui::NodeType::GlobalAvgPool;
    pool.parameters = {{"statistics", "mean_std"}};
    Check(Has(value(view::WhatItDoes(pool, nullptr), "Sequence lengths"), "Known when the graph compiles"),
          "a pool before the graph compiles: its lengths are known then");
    cyxwiz::TrainingConfiguration frames;
    frames.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    frames.audio_preprocessing = Mel();
    frames.audio_preprocessing.clip_mode = cyxwiz::AudioClipMode::Whole;
    frames.input_shape = {20, 13};
    cyxwiz::CompiledLayer pooled;
    pooled.node_id = 7;
    pooled.type = gui::NodeType::GlobalAvgPool;
    pooled.parameters = pool.parameters;
    pooled.input_shape = {20, 13};
    pooled.output_shape = {26};
    frames.layers = {pooled};
    const auto pool_rows = view::WhatItDoes(pool, &frames);
    Check(Has(value(pool_rows, "Computes"), "over the sequence's steps") &&
              Has(value(pool_rows, "Computes"), "sqrt(variance + 1e-5)") &&
              Has(value(pool_rows, "Gives"), "[26] per sample: the means, then the stds") &&
              Has(value(pool_rows, "Sequence lengths"), "Read: each row is pooled over its own steps (each clip's own frames)") &&
              Has(value(pool_rows, "Matches"), "var(unbiased=False) + 1e-5"),
          "mean + std over whole clips: " + value(pool_rows, "Sequence lengths"));
    frames.audio_preprocessing.clip_mode = cyxwiz::AudioClipMode::Head;
    Check(Has(value(view::WhatItDoes(pool, &frames), "Sequence lengths"), "Not needed: every row has the same steps"),
          "clips of one length: the lengths are not needed");
    // Before the recordings are loaded nothing has a shape, and the clip mode is
    // not known: the row says so. Fail-first: "Not needed: every row has the
    // same steps" on a Whole clip graph.
    cyxwiz::TrainingConfiguration unloaded = frames;
    unloaded.input_shape.clear();
    unloaded.layers[0].input_shape.clear();
    unloaded.layers[0].output_shape.clear();
    const std::string before = value(view::WhatItDoes(pool, &unloaded), "Sequence lengths");
    Check(Has(before, "Known when the Data Input is loaded") && !Has(before, "Not needed"),
          "recordings not loaded: the lengths are known then: " + before);
    cyxwiz::TrainingConfiguration image;
    image.preprocessing_domain = cyxwiz::PreprocessingDomain::Image;
    image.input_shape = {8, 8, 3};
    cyxwiz::CompiledLayer conv;
    conv.node_id = 6;
    conv.type = gui::NodeType::Conv2D;
    cyxwiz::CompiledLayer map_pool;
    map_pool.node_id = 8;
    map_pool.type = gui::NodeType::GlobalMaxPool;
    map_pool.input_shape = {8, 8, 4};
    map_pool.output_shape = {4};
    image.layers = {conv, map_pool};
    gui::MLNode max_pool;
    max_pool.id = 8;
    max_pool.type = gui::NodeType::GlobalMaxPool;
    const auto map_rows = view::WhatItDoes(max_pool, &image);
    Check(Has(value(map_rows, "Sequence lengths"), "Not used: a feature map has no steps") &&
              Has(value(map_rows, "Computes"), "maximum over the feature map's height and width"),
          "a pool on a feature map: " + value(map_rows, "Computes"));

    // The Conv1D section on whole clips (TOFIX251 251.10b): Conv1D, Max Pool
    // 1D and the closing pool say they read each clip's own frames. Before,
    // the close said Conv1D did not carry the lengths.
    cyxwiz::TrainingConfiguration section = frames;
    section.audio_preprocessing.clip_mode = cyxwiz::AudioClipMode::Whole;
    cyxwiz::CompiledLayer conv1d;
    conv1d.node_id = 11;
    conv1d.type = gui::NodeType::Conv1D;
    conv1d.parameters = {{"filters", "8"}, {"kernel_size", "3"}, {"dilation", "2"}, {"padding", "same"}};
    conv1d.input_shape = {20, 13};
    conv1d.output_shape = {20, 8};
    cyxwiz::CompiledLayer pool1d;
    pool1d.node_id = 12;
    pool1d.type = gui::NodeType::MaxPool1D;
    pool1d.parameters = {{"pool_size", "2"}, {"stride", "2"}};
    pool1d.input_shape = {20, 8};
    pool1d.output_shape = {10, 8};
    cyxwiz::CompiledLayer close;
    close.node_id = 13;
    close.type = gui::NodeType::GlobalMaxPool;
    close.input_shape = {10, 8};
    close.output_shape = {8};
    section.layers = {conv1d, pool1d, close};
    gui::MLNode conv_node;
    conv_node.id = 11;
    conv_node.type = gui::NodeType::Conv1D;
    conv_node.parameters = conv1d.parameters;
    gui::MLNode pool_node;
    pool_node.id = 12;
    pool_node.type = gui::NodeType::MaxPool1D;
    gui::MLNode close_node;
    close_node.id = 13;
    close_node.type = gui::NodeType::GlobalMaxPool;
    const auto conv_rows = view::WhatItDoes(conv_node, &section);
    const auto pool1d_rows = view::WhatItDoes(pool_node, &section);
    const auto close_rows = view::WhatItDoes(close_node, &section);
    Check(Has(value(conv_rows, "Sequence lengths"), "Read: each row reads its own steps only (each clip's own frames") &&
              Has(value(conv_rows, "Gives"), "[20, 8] per sample") && Has(value(conv_rows, "Matches"), "torch.nn.Conv1d"),
          "Conv1D on whole clips reads each clip's frames: " + value(conv_rows, "Sequence lengths"));
    Check(Has(value(pool1d_rows, "Sequence lengths"), "the padding is read as -inf") &&
              Has(value(pool1d_rows, "Computes"), "first step holding it"),
          "Max Pool 1D on whole clips: " + value(pool1d_rows, "Sequence lengths"));
    Check(Has(value(close_rows, "Sequence lengths"), "Read: each row is pooled over its own steps after the section's") &&
              Has(value(close_rows, "Computes"), "over the Conv1D section's output") &&
              Has(value(close_rows, "Matches"), "x.max(dim=2).values"),
          "the section's close on whole clips: " + value(close_rows, "Sequence lengths"));

    // A Batch Norm inside the section (TOFIX251 251.10d): its rows say it
    // reads each clip's own steps; outside the section, and before the graph
    // compiles, it has none (what it does there has no steps to speak of).
    cyxwiz::CompiledLayer norm_layer;
    norm_layer.node_id = 14;
    norm_layer.type = gui::NodeType::BatchNorm;
    norm_layer.input_shape = {20, 8};
    norm_layer.output_shape = {20, 8};
    cyxwiz::TrainingConfiguration normed = section;
    normed.layers = {conv1d, norm_layer, pool1d, close};
    gui::MLNode norm_node;
    norm_node.id = 14;
    norm_node.type = gui::NodeType::BatchNorm;
    const auto norm_rows = view::WhatItDoes(norm_node, &normed);
    Check(Has(value(norm_rows, "Computes"), "each row's real steps (the padding left out)") &&
              Has(value(norm_rows, "Sequence lengths"), "Read: each clip's own frames") &&
              Has(value(norm_rows, "Gives"), "[20, 8] per sample") &&
              Has(value(norm_rows, "Matches"), "torch.nn.BatchNorm1d on [N, C, L]") &&
              Has(value(norm_rows, "Matches"), "where PyTorch raises"),
          "a Batch Norm in the section on whole clips: " + value(norm_rows, "Sequence lengths"));
    cyxwiz::TrainingConfiguration outside = section;
    norm_layer.input_shape = {8};
    norm_layer.output_shape = {8};
    outside.layers = {conv1d, pool1d, close, norm_layer};
    Check(view::WhatItDoes(norm_node, &outside).empty() && view::WhatItDoes(norm_node, nullptr).empty(),
          "a Batch Norm outside the section, or before the graph compiles, has no rows");

    gui::MLNode dense;
    dense.type = gui::NodeType::Dense;
    Check(view::WhatItDoes(dense, nullptr).empty(), "another node has no rows");
}

// --- A Sound column of a table --------------------------------------------

// Each pin of a Data Loader has its own way on: the sounds of one reach their own
// feature node, never the other's.
void TestFeatureAfterPin() {
    std::cout << "the feature node after a pin\n";
    gui::MLNode loader, mel, other, dense;
    loader.id = 1;
    loader.type = gui::NodeType::DataLoader;
    mel.id = 2;
    mel.type = gui::NodeType::MelSpectrogram;
    mel.parameters = {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "40"}, {"scale", "db"}};
    other.id = 3;
    other.type = gui::NodeType::Spectrogram;
    dense.id = 4;
    dense.type = gui::NodeType::Dense;
    const std::vector<gui::MLNode> nodes = {loader, mel, other, dense};
    const std::vector<gui::NodeLink> links = {{1, 1, 10, 2, 0}, {2, 1, 11, 3, 0}, {3, 1, 12, 4, 0}};
    cyxwiz::AudioPreprocessingConfig feature;
    int id = 0;
    Check(view::FindFeatureAfterPin(nodes, links, 1, 11, feature, &id) == view::FeatureAfterInput::Feature && id == 3 &&
              feature.feature_type == cyxwiz::AudioFeatureType::Spectrogram,
          "the second pin reaches the Spectrogram on its own wire");
    cyxwiz::AudioPreprocessingConfig mel_of;
    Check(view::FindFeatureAfterPin(nodes, links, 1, 10, mel_of, &id) == view::FeatureAfterInput::Feature && id == 2, "the first one the Mel Spectrogram");
    const auto made = view::SoundBecomes(view::FeatureAfterInput::Feature, mel_of, id);
    Check(made.words == "Mel Spectrogram: 40 mel bins, n_fft 256, hop 128, dB" && made.node == 2 && made.warning.empty(), "a Sound column says what it becomes: " + made.words);
    Check(Has(made.frames, "as many frames as each clip has"), "and what a recording gives: " + made.frames);
    cyxwiz::AudioPreprocessingConfig none;
    Check(view::FindFeatureAfterPin(nodes, links, 1, 12, none, &id) == view::FeatureAfterInput::None && id == -1, "a pin without a feature node after it finds none");
    Check(view::SoundBecomes(view::FeatureAfterInput::None, none, -1).node == -1 && view::SoundBecomes(view::FeatureAfterInput::None, none, -1).can_add, "its card can then add one");
    Check(!view::SoundWithoutPin().can_add && Has(view::SoundWithoutPin().words, "no pin of the Data Loader gives it"), "a column no pin gives has nowhere to put one");
    const auto invalid = view::SoundBecomes(view::FeatureAfterInput::Invalid, none, 2);
    Check(invalid.node == 2 && Has(invalid.warning, "not valid"), "one with wrong settings is to be opened: " + invalid.warning);
}

std::filesystem::path Written(const std::string& name, const std::string& text) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path, std::ios::binary) << text;
    return path;
}

// A graph saved with the recordings and texts of a file as one use of it: the
// same columns of a table.
void TestRecordingsAsTable() {
    std::cout << "recordings with their texts, saved before, as a table\n";
    using cyxwiz::ColumnReadings;
    using Types = std::map<std::string, std::string>;
    const auto named = Written("cyxwiz_recordings_named.csv", "file,text,speaker,durations,notes\na.wav,one,low,1 2 3,x\nb.wav,two,high,2 2 2,y\n");
    const view::Parameters before = {{"file_category", "paired_speech"}, {"audio_durations", "column"}, {"audio_durations_unit", "frames"},
                                     {"audio_durations_hop", "256"},     {"audio_durations_rate", "22050"}, {"audio_lowercase", "false"},
                                     {"sample_rate", "8000"},            {"delimiter", ""}};
    Check(view::IsPairedSpeech(before) && !view::IsPairedSpeech({{"file_category", "tabular"}}), "such a node is told by its category");
    const auto table = view::ReadRecordingsAsTable(before, named);
    Check(table.problem.empty() && table.delimiter == ',' && table.has_header && std::string(table.Format()) == "csv", "the file is read as it was: " + table.problem);
    Check(table.columns.types == Types{{"file", "sound"}, {"text", "text"}, {"speaker", "category"}, {"durations", "number_list"}}, "its columns have their types");
    Check(table.columns.roles.empty() && table.columns.loaded == std::vector<std::string>{"file", "text", "speaker", "durations"}, "a column it did not read stays in the file");
    Check(table.columns.readings == ColumnReadings{{"file", {{"sample_rate", "8000"}}},
                                                   {"text", {{"lower_case", "false"}}},
                                                   {"durations", {{"counted_in", "frames"}, {"hop", "256"}, {"rate", "22050"}}}},
          "and the settings it was read with: " + cyxwiz::ColumnReadingText(table.columns.readings));

    // The durations were found while training: the column was not read.
    const auto align = view::ReadRecordingsAsTable({{"file_category", "paired_speech"}}, named);
    Check(align.columns.loaded == std::vector<std::string>{"file", "text", "speaker"} && align.columns.roles.empty() && !align.columns.types.count("durations"), "durations nobody read stay there too");
    Check(align.columns.readings == ColumnReadings{{"file", {{"sample_rate", "16000"}}}}, "a node that saved no sample rate had 16000 Hz, and lower case is how a text is read");

    // A group of its own is the column's use; of one that a pin reads too it is the split's setting.
    const auto grouped = view::ReadRecordingsAsTable({{"file_category", "paired_speech"}, {"audio_group_col", "notes"}}, named);
    Check(grouped.columns.roles.at("notes") == "group" && grouped.columns.Loads("notes") && grouped.group.empty(), "a group column is used as Group");
    const auto both = view::ReadRecordingsAsTable({{"file_category", "paired_speech"}, {"audio_group_col", "speaker"}}, named);
    Check(both.columns.types.at("speaker") == "category" && !both.columns.roles.count("speaker") && both.group == "speaker",
          "a speaker column that was the group too stays an input, and the Data Split keeps its rows together");

    // Columns without names have others in a table.
    const auto plain = Written("cyxwiz_recordings_plain.csv", "a-1|He said, \"one\".|He said one.\nb-2|Two, then.|Two then.\n");
    const auto pipes = view::ReadRecordingsAsTable({{"file_category", "paired_speech"}, {"delimiter", "|"}, {"has_header", "false"}, {"quote_char", ""},
                                                    {"audio_filename_col", "column 1"}, {"audio_text_col", "column 3"}},
                                                   plain);
    Check(pipes.delimiter == '|' && !pipes.has_header && pipes.quote == '\0' && pipes.columns.types == Types{{"f0", "sound"}, {"f2", "text"}} &&
              pipes.columns.loaded == std::vector<std::string>{"f0", "f2"} && pipes.renamed.at("column 3") == "f2",
          "a file without a header gives the columns a table's names");
    const auto tabs = Written("cyxwiz_recordings_tabs.csv", "file\ttext\na.wav\tone\n");
    Check(std::string(view::ReadRecordingsAsTable({{"file_category", "paired_speech"}}, tabs).Format()) == "tsv", "a file that found its own tabs is a TSV");

    const auto gone = view::ReadRecordingsAsTable(before, named.parent_path() / "cyxwiz_recordings_gone.csv");
    Check(!gone.problem.empty() && gone.columns == cyxwiz::data_columns_view::SavedColumns{}, "a file that is not there is said, and nothing is made up: " + gone.problem);

    view::Parameters after = before;
    after["file_category"] = "tabular";
    after["has_header"] = "true";
    view::EraseRecordingKeys(after);
    Check(after == view::Parameters{{"file_category", "tabular"}, {"has_header", "true"}, {"delimiter", ""}}, "the keys only recordings had go");
    for (const auto& path : {named, plain, tabs}) std::filesystem::remove(path);
}

}  // namespace

// A Mel to Audio node's rows (approved mockup M2), after a compile.
void TestMelToAudio() {
    std::cout << "a Mel to Audio node\n";
    namespace paired = cyxwiz::test::paired_graph;
    const auto rows = [](const std::string& from, const std::map<std::string, std::string>& mel_params, bool compile,
                         bool loaded) {
        auto speech = paired::SpeechFramesGraph(16, 24);
        paired::Graph& g = speech.g;
        for (const auto& [key, value] : mel_params) g.Node(speech.mel).parameters[key] = value;
        const int sound = g.Add(gui::NodeType::MelToAudio, "Speech");
        for (const int id : {speech.frames_head, speech.regulator, speech.mel, g.loader})
            if (g.Node(id).name == from) g.Link(id, sound);
        cyxwiz::TrainingConfiguration config = cyxwiz::GraphCompiler{}.Compile(
            g.nodes, g.links, true, cyxwiz::GraphCompiler::Purpose::ModelImport);
        if (loaded) {  // what the recordings give
            config.audio_preprocessing.spec.sample_rate = 8000;
            config.audio_preprocessing.clip_samples = 1950;
        }
        std::map<std::string, std::string> values;
        for (const auto& row : view::WhatItDoes(g.Node(sound), compile ? &config : nullptr, &g.nodes))
            values[row.label] = row.value;
        return values;
    };
    const auto is = [](const std::map<std::string, std::string>& values, const std::string& label,
                       const std::string& expected) {
        const auto found = values.find(label);
        const std::string value = found == values.end() ? "(no row)" : found->second;
        Check(value == expected, label + ": " + value);
    };
    const std::string dot = " \xC2\xB7 ", mel = "24 bins" + dot + "n_fft 256" + dot + "hop 128" + dot;
    const auto good = rows("Frames head", {}, true, true);
    is(good, "Reads", "'Frames head', 24 values a frame");
    is(good, "Mel settings", mel + "8000 Hz" + dot + "dB, from the node 'Mel'");
    is(good, "Undoes first", "dB, back to power. A Normalize node too, when the graph has one");
    is(good, "Gives", "One sound per text, 8000 Hz: 128 samples a frame");
    is(good, "Runs in", "Speak only");
    is(good, "In training", "Does nothing: no loss reads it, so results and speed stay the same");
    is(rows("Regulator", {}, true, true), "Reads", "'Regulator', 16 values a frame");
    is(rows("Mel", {}, true, true), "Reads", "'Mel', the recording's own");
    is(rows("Loader", {}, true, true), "Reads", "'Loader', not made by the model");
    is(rows("", {}, true, true), "Reads", "Nothing yet");
    const auto unloaded = rows("Frames head", {}, true, false);
    is(unloaded, "Mel settings", mel + "dB, from the node 'Mel'");
    is(unloaded, "Gives", "One sound per text: 128 samples a frame");
    const auto linear = rows("Frames head", {{"scale", "linear"}}, true, true);
    is(linear, "Undoes first", "Nothing: the Mel is linear. A Normalize node too, when the graph has one");
    const auto before = rows("Frames head", {}, false, false);
    is(before, "Reads", "Known when the graph compiles");
    is(before, "Mel settings", "Known when the graph compiles");
}

// Two encoders that learn matching pairs (TOFIX222): what each side is made
// from, the form the loss takes, and the task a batch is.
void TestMatchingPairs() {
    namespace paired = cyxwiz::test::paired_graph;
    paired::InstallPairedSpeechSet("matching pairs", 160);
    const auto value = [](const std::vector<view::Row>& rows, const std::string& label) {
        for (const auto& row : rows)
            if (row.label == label) return row.value;
        return std::string("(no row)");
    };
    const auto is = [&](const std::vector<view::Row>& rows, const std::string& label, const std::string& wanted) {
        Check(value(rows, label) == wanted, label + ": " + value(rows, label));
    };
    auto m = paired::MatchingPairsGraph({{"form", "softmax"}}, {{"batch_size", "64"}});
    const auto softmax = paired::Compile(m.g);
    const auto layer = view::WhatItDoes(m.g.Node(m.pairs), &softmax, &m.g.nodes, &m.g.links);
    is(layer, "Computes", "Each row of A and of B at length 1. The score of two rows is the scale times the cosine of the "
                          "angle between them.");
    is(layer, "Sides", "A is made from the text, B from the audio.");
    is(layer, "Learned", "The scale, from its start value on. The scale never goes above 100.");
    const auto rows = view::WhatItDoes(m.g.Node(m.g.loss), &softmax, &m.g.nodes, &m.g.links);
    is(rows, "Form", "Softmax, from Pairs #" + std::to_string(m.pairs) + ". Change it there.");
    is(rows, "Batch", "Each row is compared with the 63 other rows of its batch. A larger batch is a harder and better "
                      "task; use the largest that fits the card.");
    is(rows, "Guessing", "A model that guesses has a loss of 4.16 (ln 64).");
    is(rows, "Same item", "Rows whose text is the same are left out of each other's wrong answers.");

    m.g.Node(m.pairs).parameters["form"] = "sigmoid";
    const auto sigmoid = paired::Compile(m.g);
    is(view::WhatItDoes(m.g.Node(m.pairs), &sigmoid, &m.g.nodes, &m.g.links), "Learned",
       "The scale and the bias, from their start values on. The scale never goes above 100.");
    const auto pairwise = view::WhatItDoes(m.g.Node(m.g.loss), &sigmoid, &m.g.nodes, &m.g.links);
    is(pairwise, "Form", "Sigmoid, from Pairs #" + std::to_string(m.pairs) + ". Change it there.");
    is(pairwise, "Guessing", "(no row)");

    // Not compiled yet, and a loss with nothing before it.
    is(view::WhatItDoes(m.g.Node(m.pairs), nullptr, &m.g.nodes, &m.g.links), "Sides", "(no row)");
    is(view::WhatItDoes(m.g.Node(m.g.loss), nullptr, &m.g.nodes, &m.g.links), "Batch", "(no row)");
    m.g.links.clear();
    is(view::WhatItDoes(m.g.Node(m.g.loss), nullptr, &m.g.nodes, &m.g.links), "Form",
       "The Paired Embeddings' before it: none is wired yet.");
}

int main() {
    TestFormats();
    TestClipViews();
    TestFeatureAfterInput();
    TestWaveformNormalize();
    TestNormalize();
    TestWhatItDoes();
    try {
        TestMelToAudio();
        TestFeatureAfterPin();
        TestRecordingsAsTable();
        TestMatchingPairs();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        ++failures;
    }
    if (failures > 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Audio input presentation passed\n";
    return 0;
}
