// A graph that takes noise out of recordings, at Compile (TOFIX251 251.21d): it
// compiles with the batch's three parts on the pins the sounds leave by, the
// mask's frames from its Spectrogram and the run judged by the SI-SDR gain; and
// each graph such a run could not learn from is refused, or warned about, in its
// words on its node. Then the parts its exported forward takes.
#include "noise_removal_graph_test_util.h"

#include "../src/core/code_export.h"
#include "../src/core/noise_removal.h"
#include "../src/core/run_measure.h"
#include "../src/core/sequence_length_readers.h"
#include "../src/core/sound_gain.h"

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

using namespace cyxwiz::test::noise_graph;
using cyxwiz::IssueLevel;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cout << "  FAIL: " << message << "\n";
    }
}

std::string IssuesOf(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues)
        if (issue.level != IssueLevel::Info) text += "\n      [" + issue.node_name + "] " + issue.message;
    return text;
}

bool Says(const cyxwiz::TrainingConfiguration& config, IssueLevel level, const std::string& node,
          const std::string& words) {
    return std::any_of(config.issues.begin(), config.issues.end(), [&](const auto& issue) {
        return issue.level == level && issue.node_name == node && issue.message == words;
    });
}

void Refuses(const Graph& g, const std::string& node, const std::string& words) {
    const auto config = Compile(g);
    Check(!config.is_valid && Says(config, IssueLevel::Error, node, words),
          "refused on '" + node + "': " + words + IssuesOf(config));
}

// It still compiles, and says so.
void Warns(const Graph& g, const std::string& node, const std::string& words) {
    const auto config = Compile(g);
    Check(!config.HasErrors() && Says(config, IssueLevel::Warning, node, words),
          "a warning on '" + node + "': " + words + IssuesOf(config));
}

const cyxwiz::CompiledLayer* LayerOf(const cyxwiz::TrainingConfiguration& config, int node_id) {
    const auto found = std::find_if(config.layers.begin(), config.layers.end(),
                                    [node_id](const cyxwiz::CompiledLayer& l) { return l.node_id == node_id; });
    return found == config.layers.end() ? nullptr : &*found;
}

std::string Held(const cyxwiz::CompiledLayer* layer, const char* name) {
    if (!layer) return "(no layer)";
    const auto found = layer->parameters.find(name);
    return found == layer->parameters.end() ? "(none)" : found->second;
}

void CheckCompiles() {
    std::cout << "the noise removal graph\n";
    NoiseRemoval n = NoiseRemovalGraph();
    const auto config = Compile(n.g);
    Check(config.is_valid && IssuesOf(config).empty(), "it compiles, with nothing to say:" + IssuesOf(config));
    Check(cyxwiz::UsesSoundTargets(config) && config.fields.size() == 3 && config.audio_preprocessing.reads_waves,
          "its batches are three parts, from the waves");
    const auto part = [&](const char* name, int node, cyxwiz::FieldRole role, bool padded) {
        const auto* field = config.FieldNamed(name);
        Check(field && field->pin_id == n.g.Node(node).outputs.front().id && field->role == role &&
                  field->lengths_padded == padded,
              std::string("the part '") + name + "' leaves by the pin of '" + n.g.Node(node).name + "'");
    };
    part("audio", n.spectrogram, cyxwiz::FieldRole::Input, false);
    part("sound", n.augment, cyxwiz::FieldRole::Input, true);
    part("clean", n.loader, cyxwiz::FieldRole::Target, true);
    Check(config.losses.size() == 2 && config.losses[0].target_part == "clean" && config.losses[1].target_part == "clean" &&
              config.losses[0].weight == 1.0f && config.losses[1].weight == 0.5f,
          "both losses read the one prediction against the clean clips");
    const cyxwiz::CompiledLayer* mask = LayerOf(config, n.mask);
    Check(Held(mask, "n_fft") == "128" && Held(mask, "win_length") == "128" && Held(mask, "hop_length") == "32" &&
              Held(mask, "window") == "hann" && Held(mask, "center") == "true" && Held(mask, "sound_gradient") == "false",
          "the mask's frames are the Spectrogram's, and the batch's own sound gets no gradient");
    Check(mask && mask->output_shape == std::vector<size_t>{kSamples, 1}, "it gives a clip as long as the sound's");
    const auto measure = cyxwiz::RunMeasureOf(config);
    Check(measure && measure->key == cyxwiz::kSiSdrGainKey && measure->task == "noise_removal",
          "the run is judged by the SI-SDR gain");

    // Whole clips: each has its own length, and so have its frames.
    InstallRecordings(static_cast<int64_t>(kSamples), 900);
    const auto whole = Compile(n.g);
    Check(whole.is_valid && whole.FieldNamed("audio") && whole.FieldNamed("audio")->lengths_padded,
          "whole recordings: the features carry each clip's own frames too" + IssuesOf(whole));
    InstallRecordings();

    // No layer reads the sound when a loss trains the model's output itself:
    // the SI-SDR gain still does.
    NoiseRemoval raw = NoiseRemovalGraph();
    Remove(raw.g, raw.mask);
    Remove(raw.g, raw.stft);
    const int l1 = raw.g.Add(T::L1Loss, "L1");
    const int samples = raw.g.Add(T::TimeDistributed, "Samples", {{"units", "1"}});
    raw.g.Link(raw.gru, samples);
    for (const int loss : {raw.si_sdr, l1}) raw.g.Link(samples, loss, 0, 0);
    raw.g.Link(raw.loader, l1, 0, 1);
    raw.g.Link(l1, raw.adam);
    const auto direct = Compile(raw.g);
    Check(direct.FieldNamed("sound") && direct.FieldNamed("sound")->role == cyxwiz::FieldRole::Unwired,
          "without an Apply Mask the noisy sound is no input of the model" + IssuesOf(direct));

    // Nor where the model reads the samples: a Normalize scales them for it,
    // and the gain needs the sound as it is.
    const NoiseRemoval waves = WaveformGraph();
    const auto wave = Compile(waves.g);
    const auto* read = wave.FieldNamed("audio");
    const auto* sound = wave.FieldNamed("sound");
    Check(wave.is_valid && read && read->role == cyxwiz::FieldRole::Input && sound &&
              sound->role == cyxwiz::FieldRole::Unwired &&
              sound->pin_id == waves.g.Node(waves.augment).outputs.front().id && wave.FieldNamed("clean"),
          "a model of the samples: the noisy sound is a part beside what the model reads" + IssuesOf(wave));

    // A second mask cleans what the first gave, and teaches it.
    NoiseRemoval twice = NoiseRemovalGraph();
    const int second = twice.g.Add(T::ApplyMask, "Second mask");
    twice.g.Link(twice.sigmoid, second, 0, 0);
    twice.g.Link(twice.mask, second, 0, 1);
    for (const int loss : {twice.si_sdr, twice.stft}) Rewire(twice.g, loss, 0, second);
    const auto chained = Compile(twice.g);
    Check(!chained.HasErrors() && Held(LayerOf(chained, twice.mask), "sound_gradient") == "false" &&
              Held(LayerOf(chained, second), "sound_gradient") == "true",
          "a second Apply Mask on the first one's sound, which learns through it" + IssuesOf(chained));

    // A Voice Activity cuts both sounds: the clean clips are what leaves it.
    NoiseRemoval trimmed = NoiseRemovalGraph();
    const int trim = trimmed.g.Add(T::VoiceActivity, "Trim");
    trimmed.g.Link(trimmed.loader, trim);
    Rewire(trimmed.g, trimmed.augment, 0, trim);
    Refuses(trimmed.g, "SI-SDR",
            "'SI-SDR' must compare with the clips as they enter 'Noise': its Targets come from 'Loader', and 'Trim' feeds "
            "the Audio pin there. Wire Targets from 'Trim'");
    for (const int loss : {trimmed.si_sdr, trimmed.stft}) Rewire(trimmed.g, loss, 1, trim);
    const auto cut = Compile(trimmed.g);
    Check(!cut.HasErrors() && cut.FieldNamed("clean") && cut.FieldNamed("clean")->node_id == trim,
          "after a Voice Activity the clean clips leave by it" + IssuesOf(cut));
}

void CheckWiring() {
    std::cout << "what the pins are wired to\n";
    NoiseRemoval n = NoiseRemovalGraph();
    Rewire(n.g, n.si_sdr, 1, n.augment);
    Refuses(n.g, "SI-SDR",
            "'SI-SDR' takes its Targets from 'Noise', the sound the model hears: nothing adds noise between them. Wire "
            "Targets from 'Loader', which feeds its Audio pin");

    n = NoiseRemovalGraph();
    Remove(n.g, n.augment);
    n.g.Link(n.loader, n.spectrogram);
    n.g.Link(n.loader, n.mask, 0, 1);
    Refuses(n.g, "SI-SDR",
            "'SI-SDR' compares the model with the clips themselves, and the model hears the same clips: nothing adds noise "
            "between them. Put an Audio Augmentation with noise after 'Loader', and let the model read its output");

    n = NoiseRemovalGraph();
    Rewire(n.g, n.si_sdr, 1, n.loader, 1);
    Refuses(n.g, "SI-SDR",
            "'SI-SDR' compares the prediction with clean clips, and its Targets come from 'Loader', which gives no sound: "
            "wire them from what feeds the Audio Augmentation's Audio pin");

    Graph speech = cyxwiz::test::paired_graph::PairedBase({}, "speech", {}, {}, T::SISDRLoss);
    const int text = speech.Add(T::Embedding, "Text", {{"num_embeddings", "64"}, {"embedding_dim", "8"}});
    const int head = speech.Add(T::TimeDistributed, "Head", {{"units", "1"}});
    speech.Field("text", text);
    speech.Link(text, head);
    speech.Link(head, speech.loss, 0, 0);
    speech.Field("audio", speech.loss, 1);
    Refuses(speech, "Loss",
            "'Loss' compares the prediction with clean clips, and its Targets come from 'Loader', which gives paired "
            "speech: open the recordings as Audio, and wire Targets from what feeds an Audio Augmentation's Audio pin");

    n = NoiseRemovalGraph();
    Rewire(n.g, n.mask, 1, n.loader);
    Refuses(n.g, "Cleaned sound",
            "'Cleaned sound' cleans the sound the model heard, and its Sound comes from 'Loader': wire it from 'Noise''s "
            "output");

    // Other losses: one that reads labels alone, and one beside the clean clips.
    n = NoiseRemovalGraph();
    Remove(n.g, n.si_sdr);
    Remove(n.g, n.stft);
    const int distance = n.g.Add(T::MSELoss, "Distance");
    n.g.Link(n.mask, distance, 0, 0);
    n.g.Link(n.loader, distance, 1, 1);
    n.g.Link(distance, n.adam);
    Refuses(n.g, "Cleaned sound",
            "'Cleaned sound' gives sound, and no loss compares it with the clean clips: wire it to the Prediction of an "
            "SI-SDR Loss or a Multi-Resolution STFT Loss, and that loss's Targets from what feeds the Audio "
            "Augmentation's Audio pin");
    Rewire(n.g, distance, 1, n.loader);
    const auto plain = Compile(n.g);
    Check(!plain.HasErrors() && cyxwiz::UsesSoundTargets(plain) && plain.losses.front().target_part == "clean",
          "an MSE Loss compares sounds too, when its Targets are the clips" + IssuesOf(plain));
    n.g.Node(distance).parameters["reduction"] = "none";
    Refuses(n.g, "Distance", "Reduction none gives a value per sample; training needs one number: choose mean or sum");

    n = NoiseRemovalGraph();
    const int scores = n.g.Add(T::TimeDistributed, "Scores", {{"units", "3"}});
    const int classes = n.g.Add(T::CrossEntropyLoss, "Class");
    n.g.Link(n.gru, scores);
    n.g.Link(scores, classes, 0, 0);
    n.g.Link(n.loader, classes, 1, 1);
    n.g.Link(classes, n.adam);
    Refuses(n.g, "Class",
            "'Class' reads the labels, and 'SI-SDR' the clean clips: a run trains on one of them. Remove one, or give each "
            "a graph of its own");
}

void CheckMask() {
    std::cout << "the mask\n";
    NoiseRemoval n = NoiseRemovalGraph();
    Remove(n.g, n.spectrogram);
    Remove(n.g, n.scale);
    n.g.Link(n.augment, n.gru);
    Refuses(n.g, "Cleaned sound",
            "'Cleaned sound' puts its mask on the frequencies of a Spectrogram, and none leads to its Mask pin: read the "
            "noisy sound with a Spectrogram, and make the mask from it");

    n = NoiseRemovalGraph();
    Remove(n.g, n.spectrogram);
    const int mel = n.g.Add(T::MelSpectrogram, "Mel", {{"n_fft", "128"}, {"hop_length", "32"}, {"n_mels", "12"}});
    n.g.Link(n.augment, mel);
    n.g.Link(mel, n.scale);
    Refuses(n.g, "Cleaned sound",
            "'Cleaned sound' puts its mask on the frequencies of a Spectrogram, and the model reads 'Mel', whose values are "
            "no frequencies to put it on: use a Spectrogram there");

    Refuses(NoiseRemovalGraph({}, {{"deltas", "delta"}}).g, "Cleaned sound",
            "'Cleaned sound' puts its mask on the frequencies of 'Spectrum', and the deltas it adds are no frequencies: set "
            "Deltas there to None");

    n = NoiseRemovalGraph();
    n.g.Node(n.mask).parameters["mask"] = "soft";
    Refuses(n.g, "Cleaned sound", "'Cleaned sound': mask must be magnitude or complex, not 'soft'");

    // Frames that do not overlap cannot come back; frames that overlap by half
    // come back, badly at the end.
    Refuses(NoiseRemovalGraph({}, {{"hop_length", "128"}}).g, "Cleaned sound",
            "'Cleaned sound' cannot turn the frames of 'Spectrum' back into sound: the windows add up to 0 at some samples "
            "(n_fft 128, win_length 128, hop_length 128), which cannot come back; use a smaller hop");
    Warns(NoiseRemovalGraph({}, {{"hop_length", "64"}}).g, "Spectrum",
          "'Spectrum' has a hop of 64 for a window of 128, and 'Cleaned sound' turns its frames back into sound: with a hop "
          "of half the window or more, a small error of the mask grows large in a clip's last samples. Set Hop length to a "
          "quarter of the window, 32");

    n = NoiseRemovalGraph();
    Remove(n.g, n.head);
    const int flat = n.g.Add(T::Flatten, "Flat");
    const int row = n.g.Add(T::Dense, "One row", {{"units", "65"}});
    n.g.Link(n.gru, flat);
    n.g.Link(flat, row);
    n.g.Link(row, n.sigmoid);
    Refuses(n.g, "Cleaned sound",
            "'Cleaned sound' needs a row of 65 values for each frame of 'Spectrum', and 'Sigmoid' gives [65] a clip: keep the "
            "frames (an LSTM or GRU that returns its sequences, then a Time Distributed layer and not a Dense)");

    n = NoiseRemovalGraph();
    n.g.Node(n.head).parameters["units"] = "64";
    Refuses(n.g, "Cleaned sound",
            "'Cleaned sound' needs 65 values a frame, one for each frequency of 'Spectrum' (N FFT 128), and 'Sigmoid' gives "
            "64: set the units of the last layer before it to 65");
    n.g.Node(n.head).parameters["units"] = "65";
    n.g.Node(n.mask).parameters["mask"] = "complex";
    Refuses(n.g, "Cleaned sound",
            "'Cleaned sound' needs 130 values a frame, two for each frequency of 'Spectrum' (N FFT 128), and 'Sigmoid' gives "
            "65: set the units of the last layer before it to 130");
    n.g.Node(n.head).parameters["units"] = "130";
    const auto complex = Compile(n.g);
    Check(!complex.HasErrors(), "a Complex mask of 130 values a frame compiles" + IssuesOf(complex));

    // A window that drops the frames at the ends, and one that keeps them all.
    for (const bool same : {false, true}) {
        n = NoiseRemovalGraph();
        const int conv = n.g.Add(T::Conv1D, "Conv", {{"filters", "8"}, {"kernel_size", "3"}, {"stride", "1"},
                                                     {"padding", same ? "same" : "valid"}});
        n.g.Link(n.scale, conv);
        Rewire(n.g, n.gru, 0, conv);
        const auto config = Compile(n.g);
        const std::string start = "'Cleaned sound' needs one row of the mask for each frame of 'Spectrum', and ";
        const std::string end = ": use padding 'same' and stride 1 in the layers before it";
        const bool refused = std::any_of(config.issues.begin(), config.issues.end(), [&](const auto& issue) {
            return issue.level == IssueLevel::Error && issue.node_id == n.mask && issue.message.starts_with(start) &&
                   issue.message.ends_with(end);
        });
        Check(refused == !same && config.HasErrors() == !same,
              std::string("a Conv1D with padding ") + (same ? "same keeps" : "valid changes") + " the frames" +
                  IssuesOf(config));
    }
}

void CheckLossSettings() {
    std::cout << "the losses' settings\n";
    const auto stft = [](const Params& settings) {
        NoiseRemoval n = NoiseRemovalGraph();
        for (const auto& [name, value] : settings) n.g.Node(n.stft).parameters[name] = value;
        return n.g;
    };
    Refuses(stft({{"short_hop_ms", "20"}}), "STFT", "'STFT': short_hop_ms must be above 0 and at most short_window_ms, not '20'");
    Refuses(stft({{"convergence_weight", "0"}, {"magnitude_weight", "0"}}), "STFT",
            "'STFT': magnitude_weight must be above 0 when convergence_weight is 0 (there is nothing to learn from "
            "otherwise), not '0'");
    Refuses(stft({{"short_window_ms", "0.1"}, {"short_hop_ms", "0.1"}}), "STFT",
            "'STFT': short_window_ms is less than 2 samples at 8000 Hz: make it longer");
    NoiseRemoval n = NoiseRemovalGraph();
    n.g.Node(n.si_sdr).parameters["zero_mean"] = "maybe";
    Refuses(n.g, "SI-SDR", "'SI-SDR': zero_mean must be true or false, not 'maybe'");

    // 50 ms at 8000 Hz: 400 samples, an FFT of 512, half of it mirrored.
    n = NoiseRemovalGraph();
    InstallRecordings(200);
    Refuses(n.g, "STFT",
            "'STFT': its Long window needs clips of more than 256 samples, and the clips have 200: make that window "
            "shorter, or the clips longer");
    InstallRecordings(static_cast<int64_t>(kSamples), 250);
    Refuses(n.g, "STFT",
            "'STFT': its Long window needs clips of more than 256 samples, and the shortest recording has 250: make that "
            "window shorter, or take the shortest recordings out");
    InstallRecordings();

    // SI-SDR alone lets the level drift; any other loss on the sound holds it.
    Remove(n.g, n.stft);
    const std::string drifts = "'SI-SDR' does not see how loud the prediction is, and no other loss does, so the level can "
                               "drift: add a Multi-Resolution STFT Loss, or an L1 Loss with a small Weight, on the same "
                               "prediction";
    Warns(n.g, "SI-SDR", drifts);
    const int l1 = n.g.Add(T::L1Loss, "L1", {{"loss_weight", "0.1"}});
    n.g.Link(n.mask, l1, 0, 0);
    n.g.Link(n.loader, l1, 0, 1);
    n.g.Link(l1, n.adam);
    const auto held = Compile(n.g);
    Check(!held.HasErrors() && !Says(held, IssueLevel::Warning, "SI-SDR", drifts),
          "an L1 Loss on the same prediction holds it" + IssuesOf(held));
}

void CheckAugmentation() {
    std::cout << "what the Audio Augmentation adds\n";
    const std::string nothing = "'Noise' adds no noise and no room, so the model hears the clean clips and has nothing to "
                                "take out: ";
    Refuses(NoiseRemovalGraph({{"noise_probability", "0"}}).g, "Noise",
            nothing + "wire a Data Input with noise recordings to its Noise pin, or give Gaussian noise or Room a "
                      "probability above 0");
    Refuses(NoiseRemovalGraph({{"noise_probability", "0"}, {"recorded_noise_probability", "0"}}).g, "Noise",
            nothing + "give its Gaussian noise, Recorded noise or Room a probability above 0");
    const auto rooms = Compile(NoiseRemovalGraph({{"noise_probability", "0"}, {"rooms", "made"}}).g);
    Check(!rooms.HasErrors(), "a room's echo alone is something to take out" + IssuesOf(rooms));

    NoiseRemoval n = NoiseRemovalGraph({{"applies_to", "train"}});
    const auto only_train = [](const std::string& parts) {
        return "'Noise' changes the Train clips only, so " + parts + " would hear clean recordings, with nothing to take "
               "out: set its Applies to setting to Train, Validation and Test";
    };
    Refuses(n.g, "Noise", only_train("Validation and Test"));
    n.g.Node(n.split).parameters["val_ratio"] = "0";
    n.g.Node(n.split).parameters["train_ratio"] = "0.75";
    Refuses(n.g, "Noise", only_train("Test"));
    n.g.Node(n.split).parameters["test_ratio"] = "0";
    n.g.Node(n.split).parameters["train_ratio"] = "1";
    const auto alone = Compile(n.g);
    Check(!Says(alone, IssueLevel::Error, "Noise", only_train("Validation")) &&
              !Says(alone, IssueLevel::Error, "Noise", only_train("Test")),
          "with neither part, Train alone is enough" + IssuesOf(alone));

    Warns(NoiseRemovalGraph({{"freq_mask_probability", "0.5"}}).g, "Noise",
          "'Noise' also masks frequencies and frames, which hides from the model what it has to clean: set the "
          "probabilities of its Frequency masks and Time masks to 0");
}

// The parts the exported forward takes, and the refusal of the other frameworks;
// the text itself: test_code_export.
void CheckExport() {
    std::cout << "code export\n";
    const NoiseRemoval n = NoiseRemovalGraph();
    const auto config = Compile(n.g);
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    options.output_activation_left_out_node_id = config.output_activation_left_out_node_id;
    cyxwiz::AddSequenceLengthsToExport(config, options);
    Check(options.named_inputs.size() == 2 && options.named_inputs[0].name == "audio" &&
              options.named_inputs[1].name == "sound" &&
              options.named_inputs[1].slot_reader_nodes == std::vector<int>{n.mask} &&
              options.padded_targets == std::vector<std::string>{"clean"},
          "the export's parts: the features, and the sound whose lengths the Apply Mask reads");
    const std::string code = cyxwiz::ExportGraphCode(n.g.nodes, n.g.links, cyxwiz::CodeFramework::PyTorch, options).code;
    Check(code.find("    def forward(self, audio, sound, sound_lengths=None):\n") != std::string::npos &&
              code.find("MultiResolutionStftLoss(sample_rate=8000, ") != std::string::npos,
          "PyTorch: both are arguments of the forward, and the loss's windows are at the recordings' rate");
}

}  // namespace

int main() {
    std::cout << "test_noise_removal_compile\n";
    InstallRecordings();
    try {
        CheckCompiles();
        CheckWiring();
        CheckMask();
        CheckLossSettings();
        CheckAugmentation();
        CheckExport();
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
