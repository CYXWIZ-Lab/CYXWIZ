// What the audio screens say (mockup M1): the Data Input's format table, set
// summary, clip mode text and frames; Normalize's statistics and their state;
// the "What it does" rows of the feature nodes and Normalize. Pure strings, no
// device.

#include "../src/core/audio_input_presentation.h"
#include "../src/core/normalize_from_training.h"
#include "../src/gui/node_editor.h"

#include <cstdio>
#include <iostream>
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
    cyxwiz::AudioPreprocessingConfig none;
    Check(view::FindFeatureAfterInput({input, split, mel, conv}, straight, 1, none) == view::FeatureAfterInput::None &&
              !none.has_feature_node,
          "no feature node on the path: the raw waveform");
    gui::MLNode wrong = mel;
    wrong.parameters["n_fft"] = "0";
    cyxwiz::AudioPreprocessingConfig bad;
    Check(view::FindFeatureAfterInput({input, split, wrong, conv}, through_mel, 1, bad) ==
              view::FeatureAfterInput::Invalid,
          "a feature node whose settings are wrong is not taken for the raw waveform");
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

void TestWhatItDoes() {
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
    Check(Has(value(aug, "Runs on"), "gain then noise on each batch's waveforms, before the feature node") &&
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

}  // namespace

int main() {
    TestFormats();
    TestClipViews();
    TestFeatureAfterInput();
    TestWaveformNormalize();
    TestNormalize();
    TestWhatItDoes();
    if (failures > 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Audio input presentation passed\n";
    return 0;
}
