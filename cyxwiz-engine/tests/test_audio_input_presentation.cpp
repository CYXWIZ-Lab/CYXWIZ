// What the audio screens say (mockup M1): the Data Input's format table, set
// summary, clip mode text and frames; Normalize's statistics and their state;
// the "What it does" rows of the feature nodes and Normalize; the paired speech
// use (mockup M2): saved settings, column pickers, checks, speakers, parts, and
// its named pins (the Output pins card, the canvas labels, a Properties row
// per pin with what it is wired to and which layers read its lengths).
// Pure strings, no device.

#include "paired_speech_graph_test_util.h"
#include "../src/core/data_parts.h"
#include "../src/core/audio_input_presentation.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/sample_split.h"
#include "../src/gui/node_editor.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace view = cyxwiz::audio_input_view;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++failures;
}

const std::string kRecordingPins = cyxwiz::PinsText(cyxwiz::RecordingPins(cyxwiz::test::paired_graph::kColumns));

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

// --- Paired speech ------------------------------------------------------

// The settings a node saves are the ones it reads back: the dialog that opens
// again, and Train loading a reopened project without opening it.
void TestPairedSettings() {
    std::cout << "paired speech: saved settings\n";
    const view::PairedSpeechSettings fresh = view::ReadPairedSpeechSettings({});
    Check(fresh == view::PairedSpeechSettings{} && fresh.delimiter == '\0' && fresh.has_header && fresh.quote == '"' &&
              fresh.lowercase && fresh.durations == cyxwiz::AudioDurationsMode::Align,
          "no keys: the file's own delimiter, a header, double quotes, lower case, aligned durations");

    view::PairedSpeechSettings s;
    s.audio_column = "column 1";
    s.text_column = "column 3";
    s.speaker_column = "voice";
    s.group_column = "voice";
    s.durations_column = "frames";
    s.durations = cyxwiz::AudioDurationsMode::Column;
    s.durations_count = {cyxwiz::AudioDurationsUnit::Frames, 300, 24000};
    s.lowercase = false;
    s.delimiter = '\t';
    s.has_header = false;
    s.quote = '\0';
    view::Parameters params = {{"file_category", "audio"}, {"audio_clip_mode", "head"}};
    view::WritePairedSpeechSettings(s, params);
    Check(view::IsPairedSpeech(params) && params.at("file_category") == "paired_speech",
          "saved as paired speech: " + params.at("file_category"));
    Check(params.at("audio_clip_mode") == "whole", "read whole: " + params.at("audio_clip_mode"));
    Check(view::ReadPairedSpeechSettings(params) == s, "every setting read back as written");
    Check(params.at("delimiter") == "\t" && params.at("quote_char").empty() && params.at("has_header") == "false" &&
              params.at("audio_durations") == "column" && params.at("audio_lowercase") == "false",
          "the keys hold the delimiter, no quote, no header, the durations' way and the case");

    Check(params.at("audio_durations_unit") == "frames" && params.at("audio_durations_hop") == "300" &&
              params.at("audio_durations_rate") == "24000",
          "what the durations count, with their hop and rate");
    auto bad = params;
    bad["audio_durations_hop"] = "0";
    bad["audio_durations_rate"] = "fast";
    bad["audio_durations_unit"] = "beats";
    const auto kept = view::ReadPairedSpeechSettings(bad).durations_count;
    Check(kept.unit == cyxwiz::AudioDurationsUnit::MelFrames && kept.hop == 256 && kept.rate == 22050,
          "a unit, hop or rate that is not one keeps the default");
    for (int unit = 0; unit < 4; ++unit) {
        view::PairedSpeechSettings each;
        each.durations_count.unit = static_cast<cyxwiz::AudioDurationsUnit>(unit);
        view::Parameters saved;
        view::WritePairedSpeechSettings(each, saved);
        Check(view::ReadPairedSpeechSettings(saved) == each && saved.at("audio_durations_hop").empty() == (unit != 1),
              std::string("counted in ") + view::kPairedCountedInLabels[unit] + ": read back as written");
    }

    view::PairedSpeechSettings own;
    own.text_column = "sentence";
    view::Parameters again;
    view::WritePairedSpeechSettings(own, again);
    Check(again.at("delimiter").empty() && view::ReadPairedSpeechSettings(again).delimiter == '\0' &&
              view::ReadPairedSpeechSettings(again) == own,
          "the file's own delimiter is saved empty and read back as the file's own");
    Check(view::ReadPairedSpeechSettings({{"delimiter", "\\t"}}).delimiter == '\t' &&
              view::ReadPairedSpeechSettings({{"delimiter", "|"}}).delimiter == '|',
          "a tab saved as \\t is a tab; a pipe is a pipe");
    Check(!view::IsPairedSpeech({{"file_category", "audio"}}) && !view::IsPairedSpeech({}), "an audio folder is not paired");
    for (const auto& key : view::PairedSpeechOnlyKeys())
        Check(again.count(key) == 1, "written, and erased when the node is used another way: " + key);

    bool delimiters = true;
    for (int i = 0; i < 5; ++i) delimiters = delimiters && view::PairedDelimiterIndex(view::PairedDelimiterAt(i)) == i;
    Check(delimiters && view::PairedDelimiterAt(0) == '\0' && view::PairedDelimiterAt(4) == '|',
          "the delimiter choices: From the file, comma, tab, semicolon, pipe");
}

const view::PairedColumnRow& RowOf(const std::vector<view::PairedColumnRow>& rows, cyxwiz::PairedSpeechRole role) {
    for (const auto& row : rows)
        if (row.role == role) return row;
    throw std::runtime_error("no row");
}

void TestPairedColumns() {
    std::cout << "paired speech: column pickers\n";
    using R = cyxwiz::PairedSpeechRole;
    cyxwiz::PairedSpeechHead named;
    named.delimiter = ',';
    named.columns = {"Path", "Transcription", "Speaker_ID", "notes"};
    named.rows = {{"wavs/0.wav", "zero", "ann", ""}};
    view::PairedSpeechSettings s;
    auto rows = view::PairedColumnRows(named, s);
    Check(rows.size() == 5, "audio, text, speaker, group and durations");
    Check(RowOf(rows, R::Audio).shown == "Path (by its name)" && RowOf(rows, R::Audio).tone == view::Tone::Ok,
          "the audio found by its name: " + RowOf(rows, R::Audio).shown);
    Check(RowOf(rows, R::Text).shown == "Transcription (by its name)" && RowOf(rows, R::Speaker).tone == view::Tone::Ok,
          "the text and the speaker found by their names");
    Check(RowOf(rows, R::Group).shown == "None" && Has(RowOf(rows, R::Group).note, "stay in one part"),
          "no group unless picked: " + RowOf(rows, R::Group).note);
    Check(RowOf(rows, R::Durations).tone == view::Tone::Warning && Has(RowOf(rows, R::Durations).note, "named durations"),
          "no durations column: said, as a warning");
    const auto& choices = RowOf(rows, R::Text).choices;
    Check(choices.size() == 5 && choices[0].value.empty() && choices[0].label == "Find by name" &&
              choices[2].value == "Transcription" && choices[2].label == "Transcription",
          "the file's own columns, after Find by name");
    Check(RowOf(rows, R::Group).choices[0].label == "None", "the group's first choice is None");

    s.text_column = "sentence";
    s.group_column = "Speaker_ID";
    rows = view::PairedColumnRows(named, s);
    Check(RowOf(rows, R::Text).tone == view::Tone::Error &&
              RowOf(rows, R::Text).note == "'sentence' is not a column of this file." && RowOf(rows, R::Text).shown == "sentence",
          "a saved column the file no longer has: said, and kept: " + RowOf(rows, R::Text).note);
    Check(RowOf(rows, R::Group).shown == "Speaker_ID" && RowOf(rows, R::Group).tone == view::Tone::Plain,
          "a picked group shown");

    cyxwiz::PairedSpeechHead bare;
    bare.delimiter = ',';
    bare.columns = {"x", "y"};
    rows = view::PairedColumnRows(bare, {});
    Check(RowOf(rows, R::Text).tone == view::Tone::Warning && Has(RowOf(rows, R::Text).note, "pick the column of the transcripts"),
          "no text column by name: pick one");
    Check(RowOf(rows, R::Audio).shown == "x (the first column)", "the audio falls back to the first column: " + RowOf(rows, R::Audio).shown);
    Check(Has(RowOf(rows, R::Speaker).note, "one voice"), "no speaker: one voice");

    // Without a header: column N, with the first row's cell as the help.
    cyxwiz::PairedSpeechHead lj;
    lj.delimiter = '|';
    lj.columns = {"column 1", "column 2", "column 3"};
    lj.rows = {{"LJ001-0001", "Printing, in the only sense", "printing, in the only sense"}};
    view::PairedSpeechSettings no_header;
    no_header.has_header = false;
    no_header.text_column = "column 3";
    rows = view::PairedColumnRows(lj, no_header);
    Check(RowOf(rows, R::Text).choices[1].label == "column 1 \xC2\xB7 LJ001-0001" &&
              RowOf(rows, R::Text).note == "first row: 'printing, in the only sense'",
          "no header: each column with its first cell; the picked one's first cell: " + RowOf(rows, R::Text).note);
    Check(Has(RowOf(rows, R::Text).choices[2].label, "...") || RowOf(rows, R::Text).choices[2].label.size() < 60,
          "a long cell is cut in the picker");
    Check(Has(RowOf(rows, R::Text).note, "first row") && RowOf(rows, R::Text).tone == view::Tone::Plain,
          "a picked column in the file: no warning");

    cyxwiz::PairedSpeechHead broken;
    broken.error = "The file is UTF-16 text: save the file as UTF-8";
    rows = view::PairedColumnRows(broken, s);
    Check(RowOf(rows, R::Text).note.empty(), "a file that cannot be read: its own error says why, not each picker");
}

void TestLjSpeechHint() {
    std::cout << "paired speech: LJSpeech's file is named, not switched\n";
    // Its first line has more commas than pipes: the file's own delimiter reads commas.
    cyxwiz::PairedSpeechHead read;
    read.first_line = "LJ001-0001|Printing, in the \"only\" sense, concerned,|printing, in the only sense, concerned,";
    read.delimiter = ',';
    read.columns = {"LJ001-0001|Printing", "in the \"only\" sense", "concerned", "|printing", "in the only sense",
                    "concerned", ""};
    const std::string hint = view::PairedLjSpeechHint(read, {});
    Check(Has(hint, "LJSpeech") && Has(hint, "no header line") && Has(hint, "column 3"),
          "the hint, though the commas outnumber the pipes: " + hint);
    Check(view::PairedLjSpeechColumns(read, {}) == 3, "its three columns");
    const auto taken = view::WithLjSpeechSettings({}, view::PairedLjSpeechColumns(read, {}));
    Check(taken.delimiter == '|' && !taken.has_header && taken.quote == '\0' && taken.audio_column == "column 1" &&
              taken.text_column == "column 3",
          "taken: pipe, no header, no quote, the audio in column 1, the text in column 3");
    Check(view::PairedLjSpeechHint(read, taken).empty(), "once taken: no hint");
    cyxwiz::PairedSpeechHead two = read;
    two.first_line = "LJ001-0001|Printing, in the only sense";
    Check(Has(view::PairedLjSpeechHint(two, {}), "column 2"), "two cells: the text in column 2");
    cyxwiz::PairedSpeechHead comma = read;
    comma.first_line = "file,text,speaker";
    Check(view::PairedLjSpeechHint(comma, {}).empty(), "a comma file: no hint");
    cyxwiz::PairedSpeechHead named = read;
    named.first_line = "file|text|normalized_text";
    Check(view::PairedLjSpeechHint(named, {}).empty(), "a pipe file whose header names the text: no hint");
    cyxwiz::PairedSpeechHead wide = read;
    wide.first_line = "a|b|c|d|e";
    Check(view::PairedLjSpeechHint(wide, {}).empty(), "five pipe cells: not LJSpeech's shape");
    cyxwiz::PairedSpeechHead spaced = read;
    spaced.first_line = "some words|more words";
    Check(view::PairedLjSpeechHint(spaced, {}).empty(), "a first cell with spaces is not an id: no hint");
    cyxwiz::PairedSpeechHead broken = read;
    broken.error = "The file is empty";
    Check(view::PairedLjSpeechHint(broken, {}).empty(), "a file that cannot be read: no hint");
}

void TestPairedDurations() {
    std::cout << "paired speech: durations say what each way gives; Align that a Monotonic Alignment node finds "
                 "them\n";
    view::PairedSpeechSettings s;
    const std::string align = view::PairedDurationsText(s);
    Check(align == "Align: a Monotonic Alignment node in the graph finds each character's frames while training; "
                   "nothing is read from the file, and the Data Loader's durations pin gives nothing in this mode.",
          "Align: a Monotonic Alignment node finds them, and the durations pin gives nothing: " + align);
    s.durations = cyxwiz::AudioDurationsMode::Column;
    s.durations_column = "frames";
    const std::string column = view::PairedDurationsText(s);
    Check(Has(column, "'frames'") && Has(column, "within 2") && !Has(column, "aligner") && !Has(column, "cannot"),
          "From a column: the column and the tolerance, nothing it cannot do: " + column);
    using Unit = cyxwiz::AudioDurationsUnit;
    const auto text = [&s](Unit unit) {
        s.durations_count.unit = unit;
        return view::PairedDurationsText(s);
    };
    Check(Has(text(Unit::Frames), "counted at another hop or sample rate. The Engine converts them") &&
              Has(text(Unit::Seconds), "such as 0.081. Use 3 decimals or more") &&
              Has(text(Unit::Milliseconds), "such as 81. The Engine converts them") &&
              !Has(text(Unit::MelFrames), "converts"),
          "each unit says what a number is: " + text(Unit::Seconds));
    Check(view::FrameLengthText(256, 22050) == "11.61 ms" && view::FrameLengthText(0, 22050) == "-",
          "a frame's length: " + view::FrameLengthText(256, 22050));
}

cyxwiz::AudioManifestRow SpeechRow(const std::string& path, const std::string& text, const std::string& speaker,
                                   double seconds, const std::string& unusable = {}) {
    cyxwiz::AudioManifestRow row;
    row.path = path;
    row.text = text;
    row.speaker = speaker;
    row.sample_rate = 8000;
    row.frames = static_cast<int64_t>(seconds * 8000.0);
    row.unusable = unusable;
    return row;
}

cyxwiz::AudioManifest SpeechSet() {
    cyxwiz::AudioManifest m;
    m.paired = true;
    for (int i = 0; i < 20; ++i)
        m.rows.push_back(SpeechRow("wavs/" + std::to_string(i) + ".wav", i % 2 ? "Zero" : "zones", i % 4 < 2 ? "ann" : "ben",
                                   0.5));
    m.rows.push_back(SpeechRow("wavs/gone.wav", "", "", 0, "line 22: the file is not in the paired speech file's folder"));
    m.rows.push_back(SpeechRow("wavs/x.wav", "", "", 0, "line 23: the row gives no text"));
    m.rows.push_back(SpeechRow("line 24 of the paired speech file", "", "", 0, "line 24: it has 2 fields, the header 3"));
    m.rows.push_back(SpeechRow("wavs/bad.wav", "", "", 0, "the file has no audio stream"));
    m.rows.push_back(SpeechRow("wavs/0.wav", "", "", 0, "listed again on line 26; its first row (line 2) is used"));
    return m;
}

void TestPairedChecks() {
    std::cout << "paired speech: the checks after Apply\n";
    const cyxwiz::AudioManifest m = SpeechSet();
    view::PairedSpeechSettings s;
    s.speaker_column = "speaker";
    const view::PairedChecks checks = view::MakePairedChecks(m, s);
    Check(checks.headline == "Checked: 20 of 25 rows usable", "the headline: " + checks.headline);
    const auto value = [&](const std::string& label) -> std::string {
        for (const auto& row : checks.rows)
            if (row.label == label) return row.value;
        return "(none)";
    };
    Check(value("Rows") == "25" && value("Usable") == "20", "rows and usable");
    Check(value("Missing or unreadable audio") == "2", "a missing file and one that does not decode: " + value("Missing or unreadable audio"));
    Check(value("Empty text") == "1" && value("Rows that cannot be read") == "1" && value("Listed again") == "1",
          "empty text, a row of the wrong fields, a file listed again");
    Check(value("No speaker") == "0" && value("No group") == "(none)", "a speaker column: its check; no group: none");
    Check(value("Durations") == "aligned in the Engine; none read", "aligned: no durations read");
    bool example = false;
    for (const auto& row : checks.rows)
        example = example || (row.label == "Missing or unreadable audio" && row.tone == view::Tone::Warning &&
                               Has(row.example, "wavs/gone.wav") && Has(row.example, "line 22"));
    Check(example, "the first row a check left out, with its line");
    Check(Has(checks.note, "Audit") && Has(checks.note, "line number"), "the note: " + checks.note);
    s.durations = cyxwiz::AudioDurationsMode::Column;
    Check(view::MakePairedChecks(m, s).rows.size() == checks.rows.size(), "From a column: the durations count instead");
    const auto column = view::MakePairedChecks(m, s);
    Check(std::any_of(column.rows.begin(), column.rows.end(),
                      [](const view::CheckRow& r) { return r.label == "Durations that cannot be read" && r.value == "0"; }),
          "the row counts the durations left out, not those that add up");
}

// The durations column against the Mel's frames, at Apply (TOFIX251 251.16b).
void TestPairedDurationsView() {
    std::cout << "paired speech: the durations against the Mel frames after Apply\n";
    using Unit = cyxwiz::AudioDurationsUnit;
    cyxwiz::AudioManifest m;
    m.paired = true;
    // 8000 samples: 63 frames of 128 at 8000 Hz; 87 frames of 256 at 22050 Hz.
    m.rows = {SpeechRow("a.wav", "abc", "", 1.0), SpeechRow("b.wav", "de", "", 1.0),
              SpeechRow("gone.wav", "", "", 0, "line 4: the row gives no text"), SpeechRow("c.wav", "fgh", "", 1.016)};
    m.rows[0].durations = {40, 30, 17};
    m.rows[1].durations = {50, 37};
    m.rows[3].durations = {60, 1, 26};  // 64 frames: moved by 1; the second character has 0
    for (size_t i = 0; i < m.rows.size(); ++i) m.rows[i].line = i + 2;
    cyxwiz::AudioPreprocessingConfig mel;
    mel.has_feature_node = true;
    mel.feature_type = cyxwiz::AudioFeatureType::MelSpectrogram;
    mel.spec.n_fft = 256;
    mel.spec.hop_length = 128;
    view::PairedSpeechSettings s;
    Check(view::MakePairedDurationsView(m, s, view::FeatureAfterInput::Feature, mel, 8000, 8).checks.empty(),
          "aligned: no durations are checked");
    s.durations = cyxwiz::AudioDurationsMode::Column;
    const auto off = view::MakePairedDurationsView(m, s, view::FeatureAfterInput::Feature, mel, 8000, 8);
    Check(off.checks.size() == 3 && off.checks[0].label == "Durations add up to the recording" && off.checks[0].value == "0 of 3" &&
              off.checks[0].tone == view::Tone::Error,
          "read as Mel frames, no row adds up");
    Check(off.refused == "3 recordings are more than 2 frames off, so training will not start. Line 2 adds up to 87 frames "
                         "for a recording of 63.",
          "what training would refuse: " + off.refused);
    Check(off.suggested && *off.suggested == cyxwiz::AudioDurationsCount{Unit::Frames, 256, 22050} &&
              off.hint == "Every row adds up at 256 samples and 22050 Hz (11.61 ms a frame)." && off.use_hint == "Use 256 at 22050",
          "the hint: " + off.hint);
    Check(off.rows.rows.size() == 3 && off.rows.rows[0] == std::vector<std::string>{"abc", "40 30 17", "-", "87 / 63, off"},
          "a row that is off shows both numbers and no frames");
    s.durations_count = *off.suggested;
    const auto read = view::MakePairedDurationsView(m, s, view::FeatureAfterInput::Feature, mel, 8000, 8);
    Check(read.checks[0].value == "3 of 3" && read.checks[0].tone == view::Tone::Ok && read.checks[1].value == "1" &&
              read.checks[2].value == "1" && read.refused.empty() && !read.suggested,
          "taken: every row adds up, 1 moved, 1 character with 0 frames");
    Check(read.rows.rows[0] == std::vector<std::string>{"abc", "40 30 17", "29 22 12", "63 / 63"} &&
              read.rows.rows[2] == std::vector<std::string>{"fgh", "60 1 26", "44 0 20", "64 / 64 (moved 1)"},
          "the frames the model reads: " + read.rows.rows[2][2] + ", " + read.rows.rows[2][3]);
    Check(view::MakePairedDurationsView(m, s, view::FeatureAfterInput::Feature, mel, 8000, 1).rows.rows.size() == 1,
          "as many rows as asked for");
    const auto unknown = view::MakePairedDurationsView(m, s, view::FeatureAfterInput::None, mel, 8000, 8);
    Check(unknown.checks.size() == 1 && Has(unknown.checks[0].value, "Mel Spectrogram") && unknown.refused.empty() &&
              unknown.rows.rows.empty(),
          "no feature node: the check says what is missing");
}

void TestPairedFacts() {
    std::cout << "paired speech: facts, vocabulary, speakers, parts\n";
    const cyxwiz::AudioManifest m = SpeechSet();
    Check(view::PairedFactsText(m, 8000) ==
              "20 utterances \xC2\xB7 2 speakers \xC2\xB7 10.0 s of audio \xC2\xB7 8000 Hz mono",
          "facts: " + view::PairedFactsText(m, 8000));
    // "zero", "zones": z e r o n s, 6 characters; the case kept: Z also.
    const std::string lower = view::PairedVocabularyText(m, true);
    Check(Has(lower, "6 characters, plus padding, unknown, start and end") && Has(lower, "texts of 4 to 5 characters") &&
              Has(lower, "fitted on the Train rows when training starts"),
          "vocabulary: " + lower);
    Check(Has(view::PairedVocabularyText(m, false), "7 characters"), "case kept: Z and z are two");
    // e, o, z 20 times each, then n, r, s 10 times; ties by their bytes.
    Check(view::PairedCharactersText(m, true) == "By count: e o z n r s",
          "the characters by count, as the fit orders them: " + view::PairedCharactersText(m, true));

    const auto speakers = view::PairedSpeakers(m);
    Check(speakers.size() == 2 && speakers[0].name == "ann" && speakers[0].count == "10 \xC2\xB7 5.0 s",
          "speakers in name order, rows and seconds: " + (speakers.empty() ? std::string() : speakers[0].count));
    Check(Has(view::PairedSpeakersNote(2), "each speaker of the Train rows gets an id, from 0") &&
              Has(view::PairedSpeakersNote(0), "one voice"),
          "the speakers note");

    cyxwiz::SampleSplitSettings split;  // 80 / 10 / 10, seed 42
    const std::string parts = view::PairedPartsText(m, split, true);
    Check(Has(parts, "Train 16 rows, 2 speakers") && Has(parts, "Validation 2 rows") && Has(parts, "Test 2 rows"),
          "the parts: " + parts);
    cyxwiz::AudioManifest odd = m;
    odd.rows[19].text = "\xC3\xA9t\xC3\xA9";
    odd.rows[19].speaker = "cy";
    odd.group_column = "speaker";
    odd.group_names = {"ann", "ben", "cy"};
    for (size_t i = 0; i < 20; ++i)
        odd.rows[i].group = odd.rows[i].speaker == "ann" ? 0 : odd.rows[i].speaker == "ben" ? 1 : 2;
    // Unshuffled, groups by their first row: ann fills Train, cy goes to
    // Validation, and Train gives its smaller group (ben) to the empty Test.
    split.shuffle = false;
    const std::string grouped = view::PairedPartsText(odd, split, true);
    Check(Has(grouped, "Train 10 rows, 1 speaker \xC2\xB7 Validation 1 row, 1 speaker \xC2\xB7 Test 9 rows, 1 speaker"),
          "the speaker as the group: whole voices per part: " + grouped);
    Check(Has(grouped, "Validation has 1 speaker and 2 characters the Train rows do not have; Test has 1 speaker the "
                       "Train rows do not have.") &&
              Has(grouped, "read as unknown"),
          "the voices and characters only outside Train, named: " + grouped);
}

void TestPairedMelAndRows() {
    std::cout << "paired speech: Mel targets and first rows\n";
    const cyxwiz::AudioManifest m = SpeechSet();
    const auto none = view::PairedMelTargets(view::FeatureAfterInput::None, {}, &m, 8000);
    Check(Has(none.warning, "No Mel Spectrogram") && none.made_by.empty(), "no Mel node: said");
    const auto mel = view::PairedMelTargets(view::FeatureAfterInput::Feature, Mel(), &m, 8000);
    Check(mel.warning.empty() && Has(mel.made_by, "Made by the Mel Spectrogram node \xC2\xB7 40 mel bins") &&
              Has(mel.frames, "each clip's own"),
          "a Mel node: its settings and frames: " + mel.made_by + " / " + mel.frames);
    auto mfcc = Mel();
    mfcc.feature_type = cyxwiz::AudioFeatureType::MFCC;
    Check(Has(view::PairedMelTargets(view::FeatureAfterInput::Feature, mfcc, &m, 8000).warning, "Mel frames"),
          "an MFCC node: not the targets");

    const auto after = view::PairedFirstRows({}, {}, &m, 30);
    Check(after.columns == std::vector<std::string>{"file", "text", "speaker", "length"} && after.rows.size() == 25 &&
              after.rows[0][3] == "0.5 s" && Has(after.rows[20][3], "left out: line 22"),
          "after Apply: file, text, speaker, length; a left-out row says why");
    cyxwiz::PairedSpeechHead head;
    head.columns = {"file", "text"};
    head.rows = {{"a.wav", "hi"}, {"b.wav", "yo"}, {"c.wav", "no"}};
    const auto before = view::PairedFirstRows(head, {}, nullptr, 2);
    Check(before.columns == std::vector<std::string>{"file", "text"} && before.rows.size() == 2 && before.rows[1][1] == "yo",
          "before Apply: the found columns of the file's first rows");
}

void TestPairedLoadedSet() {
    std::cout << "paired speech: the loaded set is shown with what it was read with\n";
    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.paired = true;
    entry.csv_path = std::filesystem::path("speech") / "metadata.csv";
    entry.filename_col = "column 1";
    entry.text_col = "column 3";
    entry.speaker_col = "who";
    entry.group_col = "session";
    entry.durations_col = "frames";
    entry.durations_mode = cyxwiz::AudioDurationsMode::Column;
    entry.lowercase = false;
    entry.delimiter = '|';
    entry.has_header = false;
    entry.quote = '\0';
    entry.target_sr = 22050;
    const view::PairedLoadedSet loaded = view::PairedSettingsOf(entry);
    auto counted = entry;
    counted.durations_count = {cyxwiz::AudioDurationsUnit::Frames, 300, 24000};
    Check(view::PairedSettingsOf(counted).settings.durations_count == counted.durations_count,
          "a loaded set shows what its durations were read as");
    const auto& s = loaded.settings;
    Check(loaded.file == "speech/metadata.csv" || loaded.file == "speech\\metadata.csv", "the file: " + loaded.file);
    Check(loaded.sample_rate == 22050, "the rate it was read at");
    Check(s.audio_column == "column 1" && s.text_column == "column 3" && s.speaker_column == "who" &&
              s.group_column == "session" && s.durations_column == "frames",
          "the columns it was read with, the group's too");
    Check(s.durations == cyxwiz::AudioDurationsMode::Column && !s.lowercase && s.delimiter == '|' && !s.has_header &&
              s.quote == '\0',
          "durations, case, delimiter, header and quotes as read");

    Check(view::PairedReadAgainText(loaded, loaded).empty(), "nothing changed: no line");
    const auto changed = [&](auto change) {
        view::PairedLoadedSet now = loaded;
        change(now);
        return view::PairedReadAgainText(loaded, now);
    };
    Check(changed([](view::PairedLoadedSet& n) { n.file = "speech/other.csv"; }) == view::kPairedReadAgain,
          "another file: Apply reads the rows again");
    Check(changed([](view::PairedLoadedSet& n) { n.file = "speech/./metadata.csv"; }).empty(),
          "the same file written another way: no line");
    Check(!changed([](view::PairedLoadedSet& n) { n.settings.audio_column = "column 2"; }).empty(), "audio column");
    Check(!changed([](view::PairedLoadedSet& n) { n.settings.text_column = "column 2"; }).empty(), "text column");
    Check(!changed([](view::PairedLoadedSet& n) { n.settings.speaker_column.clear(); }).empty(), "speaker column");
    Check(!changed([](view::PairedLoadedSet& n) { n.settings.group_column = "who"; }).empty(),
          "a group picked after Apply: the No group count was not read");
    Check(!changed([](view::PairedLoadedSet& n) { n.settings.durations = cyxwiz::AudioDurationsMode::Align; }).empty(),
          "durations mode");
    Check(!changed([](view::PairedLoadedSet& n) { n.settings.durations_column = "durations"; }).empty(),
          "the durations column, read from a column");
    Check(!changed([](view::PairedLoadedSet& n) { n.settings.durations_count.unit = cyxwiz::AudioDurationsUnit::Seconds; }).empty(),
          "what the durations count");
    Check(changed([](view::PairedLoadedSet& n) { n.settings.durations_count.hop = 300; }).empty() &&
              s.durations_count == entry.durations_count,
          "a hop that Mel frames do not read: no line");
    Check(!changed([](view::PairedLoadedSet& n) { n.settings.lowercase = true; }).empty(),
          "lower case: the set keeps it for the vocabulary");
    Check(!changed([](view::PairedLoadedSet& n) { n.settings.delimiter = '\0'; }).empty(), "delimiter");
    Check(!changed([](view::PairedLoadedSet& n) { n.settings.has_header = true; }).empty(), "header");
    Check(!changed([](view::PairedLoadedSet& n) { n.settings.quote = '"'; }).empty(), "quotes");
    Check(!changed([](view::PairedLoadedSet& n) { n.sample_rate = 16000; }).empty(), "sample rate");

    view::PairedLoadedSet aligned = loaded;
    aligned.settings.durations = cyxwiz::AudioDurationsMode::Align;
    view::PairedLoadedSet aligned_now = aligned;
    aligned_now.settings.durations_column = "other";
    Check(view::PairedReadAgainText(aligned, aligned_now).empty(),
          "aligned in the Engine: a durations column picked is not read, no line");

    // Loaded under Align, From a column chosen after: the checks the screen shows
    // come from the loaded set's settings, which read no durations.
    cyxwiz::AudioManifest manifest;
    manifest.rows.resize(2);
    for (size_t i = 0; i < manifest.rows.size(); ++i) {
        manifest.rows[i].path = "a" + std::to_string(i) + ".wav";
        manifest.rows[i].text = "zero";
        manifest.rows[i].frames = 8000;
        manifest.rows[i].sample_rate = 8000;
    }
    view::PairedChecks shown = view::MakePairedChecks(manifest, aligned.settings);
    const auto durations = std::find_if(shown.rows.begin(), shown.rows.end(),
                                        [](const view::CheckRow& r) { return r.label == "Durations"; });
    Check(durations != shown.rows.end() && durations->value == "aligned in the Engine; none read",
          "the loaded set's durations row says none were read");
}

// A paired speech graph's pins (TOFIX251 251.13; on the Data Loader since
// 251.13b): the Data Loader's rows, one per part pin, give its contract (by
// the settings of the Data Input upstream), what it is wired to and the
// layers that read its lengths (commit 7, mockup M2), and a layer's
// "Sequence lengths" row names the pin they come from. The compiled form is
// written out: the Data Input (1) gives Dataset (pin 11) to the Data Loader
// (8), which gives text (12), speaker (13, the loss's target), audio (14),
// durations (15, unwired); text -> Embedding (2) -> Text LSTM (3) -> Text
// pool (4); audio -> Mel (5, a data step) -> Audio pool (6); speaker -> Loss
// (7).
void TestPairedPinRows() {
    std::cout << "paired speech: a row per pin\n";
    cyxwiz::TrainingConfiguration compiled;
    compiled.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    compiled.audio_preprocessing = Mel();
    compiled.audio_preprocessing.clip_mode = cyxwiz::AudioClipMode::Whole;
    compiled.input_shape = {20, 40};
    compiled.data_source_node_id = 1;
    compiled.field_node_id = 8;
    const auto part = [](const char* name, int pin, cyxwiz::FieldRole role, bool padded) {
        cyxwiz::CompiledFieldPin field;
        field.name = name;
        for (const auto& pin_of : cyxwiz::RecordingPins({}))
            if (pin_of.name == name) field.type = pin_of.type;
        field.pin_id = pin;
        field.role = role;
        field.lengths_padded = padded;
        return field;
    };
    compiled.fields = {part("text", 12, cyxwiz::FieldRole::Input, true),
                       part("speaker", 13, cyxwiz::FieldRole::Target, false),
                       part("audio", 14, cyxwiz::FieldRole::Input, true),
                       part("durations", 15, cyxwiz::FieldRole::Unwired, true)};
    auto& plan = compiled.graph_plan;
    plan.available = true;
    plan.data_node_id = 1;
    plan.field_pins = compiled.fields;
    plan.field_node_id = 8;
    const auto plan_node = [](int id, gui::NodeType type, std::vector<int> in, std::vector<int> out) {
        cyxwiz::CompiledGraphNode node;
        node.node_id = id;
        node.type = type;
        node.input_pin_ids = std::move(in);
        node.output_pin_ids = std::move(out);
        return node;
    };
    plan.nodes = {plan_node(1, gui::NodeType::DataInput, {}, {11}),
                  plan_node(8, gui::NodeType::DataLoader, {81}, {12, 13, 14, 15}),
                  plan_node(2, gui::NodeType::Embedding, {21}, {25}), plan_node(3, gui::NodeType::LSTM, {31}, {35}),
                  plan_node(4, gui::NodeType::GlobalAvgPool, {41}, {45}),
                  plan_node(5, gui::NodeType::MelSpectrogram, {51}, {55}),
                  plan_node(6, gui::NodeType::GlobalAvgPool, {61}, {65})};
    plan.edges = {{1, 11, 8, 81}, {8, 12, 2, 21}, {2, 25, 3, 31}, {3, 35, 4, 41}, {8, 14, 5, 51}, {5, 55, 6, 61}};
    const auto layer = [](int id, gui::NodeType type, const char* name, std::vector<size_t> in, std::vector<size_t> out,
                          std::map<std::string, std::string> parameters = {}) {
        cyxwiz::CompiledLayer compiled_layer;
        compiled_layer.node_id = id;
        compiled_layer.type = type;
        compiled_layer.name = name;
        compiled_layer.input_shape = std::move(in);
        compiled_layer.output_shape = std::move(out);
        compiled_layer.parameters = std::move(parameters);
        return compiled_layer;
    };
    compiled.layers = {layer(2, gui::NodeType::Embedding, "Text embedding", {11}, {11, 8}),
                       layer(3, gui::NodeType::LSTM, "Text LSTM", {11, 8}, {11, 8}, {{"return_sequences", "true"}}),
                       layer(4, gui::NodeType::GlobalAvgPool, "Text pool", {11, 8}, {8}),
                       layer(6, gui::NodeType::GlobalAvgPool, "Audio pool", {20, 40}, {40})};
    const auto value = [](const std::vector<view::Row>& rows, const std::string& label) {
        for (const auto& row : rows)
            if (row.label == label) return row.value;
        return std::string("(no row)");
    };
    gui::MLNode text_pool;
    text_pool.id = 4;
    text_pool.type = gui::NodeType::GlobalAvgPool;
    gui::MLNode audio_pool = text_pool;
    audio_pool.id = 6;
    const std::string text_read = value(view::WhatItDoes(text_pool, &compiled), "Sequence lengths");
    const std::string audio_read = value(view::WhatItDoes(audio_pool, &compiled), "Sequence lengths");
    Check(Has(text_read, "Read: each row is pooled over its own steps (each row up to its text length)"),
          "the text's pool names the text pin: " + text_read);
    Check(Has(audio_read, "Read: each row is pooled over its own steps (each row up to its audio length)"),
          "the audio's pool names the audio pin: " + audio_read);

    gui::MLNode speech;
    speech.id = 1;
    speech.type = gui::NodeType::DataInput;
    speech.name = "Speech";
    speech.parameters = {{"file_category", "paired_speech"}};
    gui::NodePin dataset;
    dataset.id = 11;
    dataset.name = "Dataset";
    speech.outputs.push_back(dataset);
    gui::MLNode loader;
    loader.id = 8;
    loader.type = gui::NodeType::DataLoader;
    loader.name = "Loader";
    loader.parameters = {{cyxwiz::kPinsParameter, kRecordingPins}};
    gui::NodePin partitions;
    partitions.id = 81;
    partitions.name = "Partitions";
    partitions.is_input = true;
    loader.inputs.push_back(partitions);
    int pin_id = 12;
    for (const char* name : {"text", "speaker", "audio", "durations"}) {
        gui::NodePin pin;
        pin.id = pin_id++;
        pin.name = name;
        loader.outputs.push_back(pin);
    }
    const auto canvas_node = [](int id, gui::NodeType type, const char* name) {
        gui::MLNode node;
        node.id = id;
        node.type = type;
        node.name = name;
        return node;
    };
    std::vector<gui::MLNode> nodes = {speech, loader,
                                      canvas_node(2, gui::NodeType::Embedding, "Text embedding"),
                                      canvas_node(3, gui::NodeType::LSTM, "Text LSTM"),
                                      canvas_node(4, gui::NodeType::GlobalAvgPool, "Text pool"),
                                      canvas_node(5, gui::NodeType::MelSpectrogram, "Mel"),
                                      canvas_node(6, gui::NodeType::GlobalAvgPool, "Audio pool"),
                                      canvas_node(7, gui::NodeType::CrossEntropyLoss, "Loss")};
    const std::vector<gui::NodeLink> links = {{1, 8, 12, 2, 21}, {2, 8, 14, 5, 51}, {3, 8, 13, 7, 72},
                                              {4, 1, 11, 8, 81}};
    {
        // One Parts row (where the parts leave), no row per part.
        const auto source_rows = view::WhatItDoes(speech, &compiled, &nodes, &links);
        Check(source_rows.size() == 1 && source_rows[0].label == "Parts" &&
                  source_rows[0].value == "text, speaker, audio and durations leave by 'Loader' (#8)",
              "the Data Input gives no row per part: its parts leave by the Data Loader (" +
                  std::to_string(source_rows.size()) + " rows" +
                  (source_rows.empty() ? std::string() : ": " + source_rows[0].value) + ")");
    }
    const auto rows = view::WhatItDoes(loader, &compiled, &nodes, &links);
    Check(rows.size() == 4 && rows[0].label == "text" && rows[1].label == "speaker" && rows[2].label == "audio" &&
              rows[3].label == "durations",
          "one row per named pin, in pin order, labelled by the pin: " + std::to_string(rows.size()) + " rows");
    Check(value(rows, "text") == "Int64 [batch, tokens] + lengths \xC2\xB7 wired to Text embedding (#2) \xC2\xB7 its "
                                  "lengths read by Text LSTM (#3) and Text pool (#4)",
          "the text: its contract, where it is wired, the layers that read its lengths and only those: " +
              value(rows, "text"));
    Check(value(rows, "speaker") == "Int64 [batch] \xC2\xB7 wired to Loss (#7) \xC2\xB7 feeds the loss's targets",
          "the speaker: no lengths, and it feeds the loss's targets: " + value(rows, "speaker"));
    Check(value(rows, "audio") == "Float32 [batch, frames, bins] + lengths, from the Mel node after it \xC2\xB7 wired to Mel (#5) "
                                   "\xC2\xB7 its lengths read by Audio pool (#6)",
          "the audio names its pool: " + value(rows, "audio"));
    Check(value(rows, "durations") ==
              "Int32 [batch, tokens] \xC2\xB7 nothing in Align mode \xC2\xB7 not wired",
          "an unwired pin says so, and nothing about its lengths: " + value(rows, "durations"));
    compiled.fields[2].role = cyxwiz::FieldRole::Target;
    Check(Has(value(view::WhatItDoes(loader, &compiled, &nodes, &links), "audio"), "Mel (#5) \xC2\xB7 feeds the loss's "
                                                                                    "targets"),
          "a pin bound to the loss's targets says so");
    compiled.fields[2].role = cyxwiz::FieldRole::Input;
    compiled.layers[1].parameters["return_sequences"] = "false";
    Check(Has(value(view::WhatItDoes(loader, &compiled, &nodes, &links), "text"), "its lengths read by Text LSTM (#3)") &&
              !Has(value(view::WhatItDoes(loader, &compiled, &nodes, &links), "text"), "Text pool"),
          "an LSTM giving its last step reads the lengths and passes none on: the pool is not listed");
    compiled.layers[1].type = gui::NodeType::Dense;
    Check(Has(value(view::WhatItDoes(loader, &compiled, &nodes, &links), "text"),
              "its lengths read by no layer: the padding after each row's text is read as values"),
          "no layer reads the text's lengths: the row says the padding is read: " +
              value(view::WhatItDoes(loader, &compiled, &nodes, &links), "text"));
    const auto unknown = view::WhatItDoes(loader, nullptr, &nodes, &links);
    Check(value(unknown, "text") == "Int64 [batch, tokens] + lengths \xC2\xB7 wired to Text embedding (#2) \xC2\xB7 its "
                                    "lengths: known when the graph compiles" &&
              !Has(value(unknown, "durations"), "known when"),
          "before the graph compiles a wired pin's readers are known later; an unwired one claims nothing: " +
              value(unknown, "text"));
    gui::MLNode other = loader;
    other.id = 9;
    auto to_both = links;
    to_both.push_back({5, 1, 11, 9, 81});
    Check(Has(value(view::WhatItDoes(other, &compiled, &nodes, &to_both), "audio"), "known when the graph compiles"),
          "another Data Loader than the compiled one claims nothing");
    Check(view::WhatItDoes(loader, nullptr).empty(), "without the canvas nothing says what its pins read");
    nodes[0].parameters["audio_durations"] = "column";
    Check(Has(value(view::WhatItDoes(loader, &compiled, &nodes, &links), "durations"), "from the column"),
          "the contracts follow the Data Input upstream's settings: " +
              value(view::WhatItDoes(loader, &compiled, &nodes, &links), "durations"));
}

// The dialog's Output pins card (mockup M2): the four lines as M2 has them,
// the durations' source by the chosen way, where the pins are.
void TestPairedOutputPins() {
    std::cout << "paired speech: the Output pins card\n";
    view::PairedSpeechSettings s;
    const auto align = view::PairedOutputPins(s);
    std::vector<std::string> lines;
    for (const auto& pin : align.pins) lines.push_back(pin.line);
    Check(lines == std::vector<std::string>{"text \xC2\xB7 Int64 [batch, tokens] + lengths",
                                            "speaker \xC2\xB7 Int64 [batch]",
                                            "audio \xC2\xB7 Float32 [batch, frames, bins] + lengths, from the Mel node after it",
                                            "durations \xC2\xB7 Int32 [batch, tokens] \xC2\xB7 nothing in Align mode"},
          "Align: M2's four lines, in pin order");
    Check(align.pins.size() == 4 && align.pins[3].tone == view::PinLabelTone::Disabled &&
              align.pins[0].tone == view::PinLabelTone::Text && align.pins[1].tone == view::PinLabelTone::Text &&
              align.pins[2].tone == view::PinLabelTone::Text,
          "Align: only the durations in the disabled text colour");
    Check(align.pins[3].hover_note == "Align: a Monotonic Alignment node in the graph finds each character's frames "
                                      "while training; this pin gives nothing in this mode.",
          "Align: the durations' hover says a Monotonic Alignment node finds them: " + align.pins[3].hover_note);
    Check(align.where == "On the right edge of the Data Loader this set reaches (through a Data Split, or linked "
                         "straight), in this order.",
          "where the pins are: " + align.where);
    Check(!align.pins[1].lengths && align.pins[0].lengths && align.pins[2].lengths && align.pins[3].lengths,
          "every pin but the speaker carries lengths");
    s.durations = cyxwiz::AudioDurationsMode::Column;
    s.durations_column = "frames";
    const auto column = view::PairedOutputPins(s);
    Check(column.pins[3].line == "durations \xC2\xB7 Int32 [batch, tokens] \xC2\xB7 from the column" &&
              column.pins[3].tone == view::PinLabelTone::Text && column.pins[3].hover_note == "From the column 'frames'.",
          "From a column: M2's line, the theme's text colour, the column in the hover: " + column.pins[3].line);
    Check(column.pins[0].line == lines[0] && column.pins[2].line == lines[2], "the other lines do not change with it");
    // From the dialog, which knows the canvas: the Data Loaders it reaches, by name.
    const std::vector<std::string> one = {"Loader"};
    Check(view::PairedOutputPins(s, &one).where ==
              "On the right edge of 'Loader', the Data Loader this set reaches, in this order.",
          "one Data Loader reached: named: " + view::PairedOutputPins(s, &one).where);
    const std::vector<std::string> two = {"Loader", "Loader 2"};
    Check(view::PairedOutputPins(s, &two).where ==
              "On the right edge of 'Loader' and 'Loader 2', the Data Loaders this set reaches, in this order.",
          "two reached: both named: " + view::PairedOutputPins(s, &two).where);
    const std::vector<std::string> none;
    Check(view::PairedOutputPins(s, &none).where ==
              "On the right edge of the Data Loader this set reaches (through a Data Split, or linked straight), in "
              "this order. None is linked yet.",
          "none reached: none is linked yet: " + view::PairedOutputPins(s, &none).where);
}

// A paired speech Data Input's "What it does": one row, Parts, naming the
// Data Loader its parts leave by; none linked: how to link one; a Data
// Loader that still gives Data and Labels: how it gives the parts. Without
// the canvas, and for a Data Input of another kind: no row.
void TestPartsRow() {
    std::cout << "paired speech: the Data Input's Parts row\n";
    gui::MLNode speech;
    speech.id = 1;
    speech.name = "Speech";
    speech.type = gui::NodeType::DataInput;
    speech.parameters = {{"file_category", "paired_speech"}};
    gui::MLNode split;
    split.id = 2;
    split.name = "Split";
    split.type = gui::NodeType::DataSplit;
    gui::MLNode loader;
    loader.id = 3;
    loader.name = "Loader";
    loader.type = gui::NodeType::DataLoader;
    loader.parameters = {{cyxwiz::kPinsParameter, kRecordingPins}};
    int next_pin = 32;
    gui::BuildDataLoaderOutputs(loader, next_pin);
    std::vector<gui::MLNode> nodes = {speech, split, loader};
    std::vector<gui::NodeLink> links = {{1, 1, 11, 2, 21}, {2, 2, 22, 3, 31}};
    const auto value = [&]() {
        const auto rows = view::WhatItDoes(nodes[0], nullptr, &nodes, &links);
        std::string text;
        for (const auto& row : rows) text += row.label + ": " + row.value + "; ";
        return text;
    };
    Check(value() == "Parts: text, speaker, audio and durations leave by 'Loader' (#3); ",
          "the Data Loader the parts leave by, named: " + value());
    nodes[2].parameters.clear();
    Check(value() == "Parts: 'Loader' (#3) gives Data and Labels: unwire them, and it gives a pin for each column; ",
          "a Data Loader that still gives Data and Labels: " + value());
    links.pop_back();
    Check(value() == "Parts: text, speaker, audio and durations leave by the Data Loader it reaches: none is linked "
                     "yet; link a Data Split, then a Data Loader; ",
          "none linked: how to link one: " + value());
    Check(view::WhatItDoes(nodes[0], nullptr).empty(), "without the canvas: no row");
    nodes[0].parameters["file_category"] = "audio";
    links.push_back({2, 2, 22, 3, 31});
    Check(value().empty(), "a Data Input of another kind: no row: " + value());
}

// The canvas labels the part pins of a Data Loader that gives them, the
// durations disabled while the paired Data Input upstream is in Align mode;
// with no Data Input upstream, plain, the hover saying where the setting is.
// Another Data Loader: its pins' names. The Data Input and any other node: none.
void TestCanvasPinLabels() {
    std::cout << "paired speech: the canvas pin labels\n";
    gui::MLNode speech;
    speech.id = 1;
    speech.type = gui::NodeType::DataInput;
    speech.parameters = {{"file_category", "paired_speech"}};
    speech.outputs.push_back({});
    speech.outputs.back().id = 11;
    speech.outputs.back().name = "Dataset";
    gui::MLNode loader;
    loader.id = 2;
    loader.type = gui::NodeType::DataLoader;
    loader.parameters = {{cyxwiz::kPinsParameter, kRecordingPins}};
    loader.inputs.push_back({});
    loader.inputs.back().id = 21;
    int pin_id = 22;
    for (const char* name : {"text", "speaker", "audio", "durations"}) {
        gui::NodePin pin;
        pin.id = pin_id++;
        pin.name = name;
        loader.outputs.push_back(pin);
    }
    std::vector<gui::MLNode> nodes = {speech, loader};
    const std::vector<gui::NodeLink> links = {{1, 1, 11, 2, 21}};
    const auto labels = view::CanvasPinLabels(loader, nodes, links);
    std::string texts;
    for (const auto& label : labels) texts += (texts.empty() ? "" : ", ") + label.text;
    Check(texts == "text, speaker, audio, durations", "each part pin labelled, in pin order: " + texts);
    Check(labels.size() == 4 && labels[3].tone == view::PinLabelTone::Disabled &&
              labels[0].tone == view::PinLabelTone::Text && labels[1].tone == view::PinLabelTone::Text &&
              Has(labels[3].hover_note, "this pin gives nothing in this mode") &&
              labels[0].hover_note.empty() && labels[1].hover_note.empty(),
          "Align upstream: the durations label in the disabled colour with its hover note; the others in the text "
          "colour");
    nodes[0].parameters["audio_durations"] = "column";
    const auto column = view::CanvasPinLabels(loader, nodes, links);
    Check(column.size() == 4 && column[3].tone == view::PinLabelTone::Text, "From a column: the durations as the rest");
    const auto alone = view::CanvasPinLabels(loader, nodes, {});
    Check(alone.size() == 4 && alone[3].text == "durations" && alone[3].tone == view::PinLabelTone::Text && alone[3].hover_note.empty(),
          "no Data Input upstream: the pins' names, plain");
    Check(view::CanvasPinLabels(speech, nodes, links).empty(), "the Data Input: no labels");
    gui::MLNode plain = loader;
    plain.parameters.clear();
    plain.outputs.resize(2);
    plain.outputs[0].name = "Data";
    plain.outputs[1].name = "Labels";
    const auto two = view::CanvasPinLabels(plain, nodes, links);
    Check(two.size() == 2 && two[0].text == "Data" && two[1].text == "Labels" && two[0].hover_note.empty() &&
              two[1].tone == view::PinLabelTone::Text,
          "a Data Loader that gives Data and Labels: their names");
    gui::MLNode dense;
    dense.type = gui::NodeType::Dense;
    dense.outputs.push_back({});
    Check(view::CanvasPinLabels(dense, nodes, links).empty(), "another node: no labels");
}

void TestPairedHovers() {
    std::cout << "paired speech: a hover on every field\n";
    bool all = true;
    for (int f = 0; f <= static_cast<int>(view::PairedField::FirstRows); ++f)
        all = all && std::string(view::PairedHover(static_cast<view::PairedField>(f))).size() > 20;
    Check(all, "every field has its sentence");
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
        TestPairedSettings();
        TestPairedColumns();
        TestLjSpeechHint();
        TestPairedDurations();
        TestPairedDurationsView();
        TestPairedChecks();
        TestPairedFacts();
        TestPairedMelAndRows();
        TestPairedHovers();
        TestPairedPinRows();
        TestPartsRow();
        TestPairedOutputPins();
        TestCanvasPinLabels();
        TestPairedLoadedSet();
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
