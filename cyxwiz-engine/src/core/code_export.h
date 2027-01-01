#pragma once

// The Python code a graph exports to: PyTorch, TensorFlow, Keras or PyCyxWiz
// (TOFIX228 1.5a, moved out of the Node Editor). GUI-free: it reads the
// graph's nodes and links only, so the Studio toolbar (Generate, Save as .py),
// the --export-code command and the training oracle all get the same text.
// An RL graph exports Stable-Baselines3 PPO for PyTorch and PyCyxWiz.

#include "graph_model.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct GraphPreprocessingConfig;

enum class CodeFramework {
    PyTorch,
    TensorFlow,
    Keras,
    PyCyxWiz
};

// A part of a source with named parts that the model reads (a paired speech
// Data Loader's pin bound as an input, TOFIX251 251.13, 251.13b): the forward takes it
// as an argument named after the pin. Its padded rows' lengths reach the
// layers in `packed_layer_nodes`: counted from its ids when it has a pad id
// (the text: `text != 0`), else given beside it, `<name>_lengths=None`
// (the audio's frames, as whole audio clips give theirs).
// The layers in `slot_reader_nodes` read its lengths on one of their inputs
// (TOFIX251 251.16 / 251.16a / 251.20b: a Length Regulator and a Duration
// Average their text's, a Monotonic Alignment its text's and its audio's), so
// they are written for them too. A Pitch node's two outputs are parts of the
// batch too ("pitch", "voiced"): the forward takes what the Engine measured.
struct ExportNamedInput {
    std::string name;
    std::string type{};  // of data (data_types.h); empty: a part no pin of a Data Loader gives
    int pin_id = -1;     // the Data Loader's output pin, or a Pitch node's
    std::optional<int64_t> pad_id;
    std::vector<int> packed_layer_nodes{};
    std::vector<int> slot_reader_nodes{};
};

// The names of a Data Loader's pins as a script can write them, in their order:
// letters, digits and '_', no word of the language or of the script, each once.
std::vector<std::string> ExportPartNames(const std::vector<std::string>& pins);

// Lengths a layer makes (TOFIX251 251.16, design tofix251_s16 section 28): a
// Length Regulator's frames, each row's sum of its durations. The forward
// writes them after the regulator's line, and the layers in `reader_nodes`
// (the ones only those frames reach) read them as a part's readers read the
// part's. `frames_part`: the part its frames match (the audio).
struct ExportMadeLengths {
    int maker_node = -1;
    std::string frames_part;
    std::vector<int> reader_nodes;
};

struct CodeExportOptions {
    // "# Generated at: <local time>" in the header; false writes
    // "(not stamped)", so the same graph always gives the same text.
    bool timestamp = true;
    // RL graphs: the folder of the loaded plugin that provides an environment
    // ("mujoco" -> its plugin folder); empty or unset when none is loaded.
    std::function<std::string(const std::string& provider)> plugin_dir;
    // Token rows padded at the end with this id, whose recurrent layers in
    // `packed_layer_nodes` read each row's length (TOFIX242 2.5f;
    // sequence_length_readers.h fills both from a compiled run): the PyTorch
    // forward counts the lengths from the ids and packs the rows for those
    // layers (pack_padded_sequence), as the Engine trains them. Unset: none.
    std::optional<int64_t> token_pad_id;
    std::vector<int> packed_layer_nodes;
    // Rows that carry their lengths with the batch (whole audio clips, padded
    // to the batch's longest, TOFIX251 251.10a): with no token_pad_id the
    // forward takes them, forward(self, x, lengths=None) (None: every step is
    // real), and packs the layers in `packed_layer_nodes` with them (a global
    // pool over each row's own steps, a recurrent layer's packed rows).
    bool lengths_argument = false;
    // A graph on a Data Loader's named pins (TOFIX251 251.13, 251.13b): the parts the
    // model reads, in pin order, each with the layers that read its lengths
    // (sequence_length_readers.h fills them from a compiled run; the three
    // options above then stay unset). Empty for such a graph: the export
    // compiles it once to find them. PyTorch writes it; TensorFlow, Keras and
    // PyCyxWiz refuse it by name.
    std::vector<ExportNamedInput> named_inputs;
    // The lengths each Length Regulator of such a graph makes (TOFIX251
    // 251.16), filled with named_inputs; empty for a graph without one.
    std::vector<ExportMadeLengths> made_lengths;
    // The padded parts that are the targets of losses that read each row's
    // length (TOFIX251 251.14: "audio", "durations"), in the losses' order
    // (251.15: a graph may have several); empty for none. The export writes
    // such a criterion with reduction='none', a masked_loss helper over each
    // row's real steps, and the example loop unpacks the part and its
    // lengths after the inputs. Filled with named_inputs.
    std::vector<std::string> padded_targets;
    // The activation the compiler leaves out of the trained model
    // (TrainingConfiguration::output_activation_left_out_node_id, -1 for
    // none), from a compile the caller already ran. Unset: the export
    // compiles the graph once to find it.
    std::optional<int> output_activation_left_out_node_id;
    // What the trained model in use reads its data by, null without one: where
    // it measured this graph's Normalize, the code has the mean and std it keeps.
    const GraphPreprocessingConfig* trained_preprocessing = nullptr;
};

// A PyTorch module of the exported GeneratedModel and the node it comes
// from: `self.layer3 = nn.Linear(...)` is {node id, "layer3"}.
struct ExportedModule {
    int node_id = 0;
    std::string name;
};

struct GraphCodeExport {
    // Empty when the graph has no nodes or a cycle. A graph the export cannot
    // write gives a script that raises ValueError with the reason.
    std::string code;
    std::vector<ExportedModule> modules;  // PyTorch only, in model order
};

GraphCodeExport ExportGraphCode(const std::vector<::gui::MLNode>& nodes, const std::vector<::gui::NodeLink>& links,
                                CodeFramework framework, const CodeExportOptions& options = {});

// The local time now in strftime `format` (the export header, the toolbar's
// result line).
std::string LocalClockText(const char* format);

}  // namespace cyxwiz
