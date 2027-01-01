// Level 2 of the oracle harness (TOFIX228 1.5b): a whole model trained for a
// few steps by the Engine, against PyTorch running the Engine's own PyTorch
// export of the same graph.
//
// For each zoo model:
//   1. the graph's PyTorch export (core/code_export, unstamped) must equal the
//      committed one in fixtures/train_trajectory/<model>.py: the fixture was
//      made from that text, so a changed export needs a new fixture;
//   2. the generator (reference/generate_train_trajectory_fixtures.py) ran
//      that export, wrote its starting weights as a PyTorch state-dict
//      (<model>_init.pth) and recorded every step: the epoch's running loss
//      and every parameter and buffer;
//   3. here the graph's parameter nodes take the export's module names
//      (self.layer3 -> node "layer3"), the run starts from the state-dict the
//      way a user's run does (initialize_from_weights_file: weight file
//      reader, matcher, PyTorch-to-Engine layouts), trains through the
//      TrainingExecutor on the fixture's rows in order, and after each step
//      its parameters are compared with the fixture's, put in the Engine's
//      layouts by the same matcher.
//
// The model on a paired speech Data Loader's named pins (speech_named_inputs)
// is trained the same way from its parts, its padded durations target
// through the masked loss; its first step (output, loss, every gradient) is
// held to torch's before the trajectory. The model with two losses on one
// encoder (speech_two_heads, TOFIX251 251.15) is trained the same way: its
// first step holds both outputs, each loss and every gradient of the
// weighted backward to torch's. A Length Regulator model
// (speech_length_regulator, TOFIX251 251.16) and a Monotonic Alignment model
// (speech_aligner, 251.16a) train 20 steps each, a voice model with Conv1D
// blocks (speech_conv_voice, 251.20a) 6 and the aligner's with the recordings'
// pitch (speech_pitch, 251.20b) 20, held to 1e-4 (their first
// step to 1e-5); the aligner's durations, a target the model makes, are
// held exactly at every step, and each search's closest decision is kept
// past a score bound so rounding cannot pick another path. A model that takes
// noise out of recordings (noise_removal, 251.21d) trains 20 steps on two
// losses that compare sounds, held in the same way. Two models of two encoders
// that learn matching pairs (matching_pairs_softmax, matching_pairs_sigmoid,
// TOFIX222) train 20 steps each on a text and a recording of every row, texts
// that repeat in a batch and a smaller last batch among them.
//
//   test_oracle_train                      compare with the committed fixture
//   test_oracle_train --profile-first-batch  time the first MLP and its negative control
//   test_oracle_train --write-exports DIR  write each model's export and spec
//                                          (then run the generator)
#include "training_oracle_test.h"
#include "train_oracle_support.h"
#include "../noise_removal_graph_test_util.h"
#include "../paired_speech_graph_test_util.h"
#include "../../src/core/arrow_dataset.h"
#include "../../src/core/code_export.h"
#include "../../src/core/compute_path_record.h"
#include "../../src/core/debug_run_paths.h"
#include "../../src/core/graph_compiler.h"
#include "../../src/core/graph_compiler_dataset_hooks.h"
#include "../../src/core/graph_node_factory.h"
#include "../../src/core/loss_node_types.h"
#include "../../src/core/noise_removal.h"
#include "../../src/core/paired_speech_text.h"
#include "../../src/core/sequence_batcher.h"
#include "../../src/core/sequence_length_readers.h"
#include "../../src/core/sha256_digest.h"
#include "../../src/core/split_partitioning.h"
#include "../../src/core/training_executor.h"
#include "../../src/core/training_trace_collector.h"
#include "../../src/core/training_pass.h"
#include "../../src/core/weight_match.h"
#include "../../src/core/weight_start.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

using cyxwiz::test::Compare;
using cyxwiz::test::Difference;
using cyxwiz::test::ExpectedInEngineLayout;
using cyxwiz::test::ReadText;
using cyxwiz::test::Sha256Text;

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

fs::path FixtureDir() {
    return fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures" /
           "train_trajectory";
}

// ---------------------------------------------------------------- the zoo --

struct ZooModel : cyxwiz::test::TrainGraph {
    std::string name;
    std::string summary;
    std::vector<size_t> input_shape;  // one row, as the Data node gives it
    bool image_rows = false;          // rows are [H, W, C] images; torch takes them [C, H, W]
    int token_ids = 0;                // > 0: rows are token ids below it (torch takes them as integers)
    // "classification" (an integer label per row), "regression", "own_input" (no
    // label: the model learns the rows it reads), or "token_classification" (a
    // label per token; the Engine trains it through the sequence batcher, padded
    // positions carry the ignore index)
    std::string task;
    int classes = 0;                  // classification
    // Rows are token ids padded at the end with 0, a Text Tokenizer's table:
    // the Engine reads each row's length, the export packs them (TOFIX242 2.5f).
    bool token_padding = false;
    // Rows are a Time Series Window's, one channel's steps after another's,
    // with its target `y` and the partition its split writes.
    bool window_rows = false;
    // The generator picks the rows PyTorch itself trains alike on when its
    // start is moved by rounding (rounding_nudge.py): a maximum or a ReLU next
    // to a tie falls either way.
    bool held_rows = false;
    int rows = 0;
    int batch_size = 0;
};

using cyxwiz::test::GraphBuilder;
using gui::NodeType;

ZooModel With(GraphBuilder& g, ZooModel model) {
    static_cast<cyxwiz::test::TrainGraph&>(model) = g.Take();
    return model;
}

// MLP + BatchNorm 1D + Dropout, SGD with momentum, Nesterov, weight decay and
// clipping. Dropout's rate is 0: torch's and the Engine's masks come from
// different generators, so a trajectory with a live mask cannot match (the
// mask itself is level 1's, test_transformer_dropout).
ZooModel MlpBatchNorm() {
    GraphBuilder g;
    const int data = g.Data({12});
    const int last = g.Chain(data, {g.Add(NodeType::Dense, "Hidden", {{"units", "16"}}),
                                    g.Add(NodeType::BatchNorm, "Norm"),
                                    g.Add(NodeType::ReLU, "ReLU"),
                                    g.Add(NodeType::Dropout, "Dropout", {{"rate", "0.0"}}),
                                    g.Add(NodeType::Dense, "Head", {{"units", "4"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    const int sgd = g.Add(NodeType::SGD, "SGD",
                          {{"learning_rate", "0.05"}, {"momentum", "0.9"}, {"nesterov", "true"},
                           {"weight_decay", "0.01"}, {"grad_clip_norm", "1.0"}});
    g.Finish(data, last, loss, sgd);
    ZooModel model;
    model.name = "mlp_batchnorm";
    model.summary = "Dense 16, BatchNorm, ReLU, Dropout 0, Dense 4; cross-entropy; SGD momentum Nesterov decay clip";
    model.input_shape = {12};
    model.task = "classification";
    model.classes = 4;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// Dense 8, ReLU, Dense 3 and a Softmax before cross-entropy (TOFIX242 2.7b,
// G1): Cross Entropy applies softmax itself, so the Engine leaves the last
// Softmax out of the trained model, and the export leaves it out too. Before,
// the export trained a double softmax (another model) from the same graph.
ZooModel MlpSoftmaxHead() {
    GraphBuilder g;
    const int data = g.Data({6});
    const int last = g.Chain(data, {g.Add(NodeType::Dense, "Hidden", {{"units", "8"}}),
                                    g.Add(NodeType::ReLU, "ReLU"),
                                    g.Add(NodeType::Dense, "Head", {{"units", "3"}}),
                                    g.Add(NodeType::Softmax, "Softmax")});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    const int sgd = g.Add(NodeType::SGD, "SGD", {{"learning_rate", "0.1"}, {"momentum", "0.9"}});
    g.Finish(data, last, loss, sgd);
    ZooModel model;
    model.name = "mlp_softmax_head";
    model.summary = "Dense 8, ReLU, Dense 3, Softmax (left out: the loss applies it); cross-entropy; SGD momentum";
    model.input_shape = {6};
    model.task = "classification";
    model.classes = 3;
    model.rows = 30;
    model.batch_size = 6;
    return With(g, model);
}

// 18 values reshaped to 6 steps of 3, a GRU over them, its last state to one
// output; mean squared error; Adam with a linear warm-up per update.
ZooModel GruRegressor() {
    GraphBuilder g;
    const int data = g.Data({18});
    const int last = g.Chain(data, {g.Add(NodeType::Reshape, "Steps", {{"shape", "6,3"}}),
                                    g.Add(NodeType::GRU, "Recurrent",
                                          {{"input_size", "3"}, {"hidden_size", "5"}, {"return_sequences", "false"}}),
                                    g.Add(NodeType::Dense, "Head", {{"units", "1"}})});
    const int loss = g.Add(NodeType::MSELoss, "Loss");
    const int adam = g.Add(NodeType::Adam, "Adam",
                           {{"learning_rate", "0.01"}, {"lr_schedule", "warmup_linear"}, {"warmup_ratio", "0.4"},
                            {"min_lr_ratio", "0.1"}});
    g.Finish(data, last, loss, adam);
    ZooModel model;
    model.name = "gru_regressor";
    model.summary = "Reshape 6 x 3, GRU 5 (last state), Dense 1; mean squared error; Adam, linear warm-up per update";
    model.input_shape = {18};
    model.task = "regression";
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// 48 values reshaped to 6 positions of width 8, one transformer encoder block, flattened to a
// 3-class head; cross-entropy; AdamW with warm-up and cosine decay, clipping.
// Its dropouts are 0 (masks: see MlpBatchNorm).
ZooModel TransformerClassifier() {
    GraphBuilder g;
    const int data = g.Data({48});
    const int last = g.Chain(data, {g.Add(NodeType::Reshape, "Positions", {{"shape", "6,8"}}),
                                    g.Add(NodeType::TransformerEncoder, "Encoder",
                                          {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"},
                                           {"dropout", "0.0"}, {"ffn_dropout", "0.0"}}),
                                    g.Add(NodeType::Flatten, "Flatten"),
                                    g.Add(NodeType::Dense, "Head", {{"units", "3"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    const int adamw = g.Add(NodeType::AdamW, "AdamW",
                            {{"learning_rate", "0.003"}, {"weight_decay", "0.05"}, {"lr_schedule", "warmup_cosine"},
                             {"warmup_ratio", "0.4"}, {"min_lr_ratio", "0.1"}, {"grad_clip_norm", "0.5"}});
    g.Finish(data, last, loss, adamw);
    ZooModel model;
    model.name = "transformer_classifier";
    model.summary = "Reshape 6 x 8, transformer encoder (d 8, 2 heads, ff 16), Flatten, Dense 3; cross-entropy; AdamW, "
                    "warm-up + cosine per update, clip";
    model.input_shape = {48};
    model.task = "classification";
    model.classes = 3;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// A residual block on 6 x 5 images of 2 channels (each row is height,
// width, channel, the Engine's image rows; torch gets them channels first, as
// image data reaches a torch model), a stem convolution, two convolution + BatchNorm
// stages added back to the stem's output, Flatten, Dense 3; cross-entropy;
// RMSprop with momentum and clipping.
ZooModel ResNetBlock() {
    GraphBuilder g;
    const int data = g.Data({6, 5, 2});
    // A convolution feeding a BatchNorm has no bias, as in ResNet: the norm
    // takes the mean of it, so no gradient reaches it and only rounding noise
    // (scaled up by RMSprop) would move it, and the norm's running mean with it.
    const auto conv = [&](const std::string& name, bool bias) {
        return g.Add(NodeType::Conv2D, name, {{"filters", "4"}, {"kernel_size", "3"}, {"padding", "same"},
                                              {"use_bias", bias ? "true" : "false"}});
    };
    const int stem = g.Chain(data, {conv("Stem", true), g.Add(NodeType::ReLU, "StemReLU")});
    const int branch = g.Chain(stem, {conv("ConvA", false), g.Add(NodeType::BatchNorm, "NormA"),
                                      g.Add(NodeType::ReLU, "ReLUA"), conv("ConvB", false),
                                      g.Add(NodeType::BatchNorm, "NormB")});
    const int add = g.Add(NodeType::Add, "Residual");
    g.Connect(branch, add, 0, 0);
    g.Connect(stem, add, 0, 1);
    const int last = g.Chain(add, {g.Add(NodeType::ReLU, "OutReLU"), g.Add(NodeType::Flatten, "Flatten"),
                                   g.Add(NodeType::Dense, "Head", {{"units", "3"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    const int rmsprop = g.Add(NodeType::RMSprop, "RMSprop",
                              {{"learning_rate", "0.01"}, {"alpha", "0.99"}, {"momentum", "0.9"},
                               {"grad_clip_norm", "2.0"}});
    g.Finish(data, last, loss, rmsprop);
    ZooModel model;
    model.name = "resnet_block";
    model.summary = "6 x 5 x 2 images, Conv 4 + ReLU, [Conv 4 no bias, BN, ReLU, Conv 4 no bias, BN] + skip, ReLU, "
                    "Flatten, Dense 3; "
                    "cross-entropy; RMSprop momentum clip";
    model.input_shape = {6, 5, 2};
    model.image_rows = true;
    model.task = "classification";
    model.classes = 3;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// Token ids (8 per row, a vocabulary of 20; torch gets them as integers, as
// text reaches a torch embedding), an embedding, a bidirectional LSTM whose
// last time step goes to a 3-class head; cross-entropy; Adam with clipping.
ZooModel BiLstmClassifier() {
    GraphBuilder g;
    const int data = g.Data({8});
    const int last = g.Chain(data, {g.Add(NodeType::Embedding, "Tokens", {{"num_embeddings", "20"}, {"embedding_dim", "6"}}),
                                    g.Add(NodeType::LSTM, "Recurrent",
                                          {{"input_size", "6"}, {"hidden_size", "5"}, {"bidirectional", "true"},
                                           {"return_sequences", "false"}}),
                                    g.Add(NodeType::Dense, "Head", {{"units", "3"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    const int adam = g.Add(NodeType::Adam, "Adam", {{"learning_rate", "0.01"}, {"grad_clip_norm", "1.0"}});
    g.Finish(data, last, loss, adam);
    ZooModel model;
    model.name = "bilstm_classifier";
    model.summary = "Embedding 20 x 6, bidirectional LSTM 5 (last step), Dense 3; cross-entropy; Adam clip";
    model.input_shape = {8};
    model.token_ids = 20;
    model.task = "classification";
    model.classes = 3;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// A per-token tagger: token ids (up to 8 per row, the rest padding: token 0,
// label -100), an embedding, a bidirectional LSTM over every step, a Dense
// head per token; cross-entropy over the real tokens; Adam with clipping. The
// Engine reads the rows through its sequence batcher, as a token-tagging
// dataset trains.
ZooModel BiLstmTagger() {
    GraphBuilder g;
    const int data = g.Data({8});
    const int last = g.Chain(data, {g.Add(NodeType::Embedding, "Tokens", {{"num_embeddings", "20"}, {"embedding_dim", "6"}}),
                                    g.Add(NodeType::LSTM, "Recurrent",
                                          {{"input_size", "6"}, {"hidden_size", "5"}, {"bidirectional", "true"},
                                           {"return_sequences", "true"}}),
                                    g.Add(NodeType::TimeDistributed, "Tags", {{"units", "4"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss", {{"ignore_index", "-100"}});
    const int adam = g.Add(NodeType::Adam, "Adam", {{"learning_rate", "0.01"}, {"grad_clip_norm", "1.0"}});
    g.Finish(data, last, loss, adam);
    ZooModel model;
    model.name = "bilstm_tagger";
    model.summary = "Embedding 20 x 6, bidirectional LSTM 5 (every step), Dense 4 per token; token cross-entropy "
                    "(padding ignored); Adam clip";
    model.input_shape = {8};
    model.token_ids = 20;
    model.task = "token_classification";
    model.classes = 4;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// Token rows padded at the end (lengths 1 to 8, one row of pads only), an
// embedding, an LSTM whose last real step goes to a 3-class head; the Engine
// reads each row's length from the Text Tokenizer's pad id, torch packs the
// rows (pack_padded_sequence); cross-entropy; Adam with clipping.
ZooModel LstmTextPadded() {
    GraphBuilder g;
    const int data = g.Data({8});
    const int last = g.Chain(data, {g.Add(NodeType::Embedding, "Tokens", {{"num_embeddings", "20"}, {"embedding_dim", "6"}}),
                                    g.Add(NodeType::LSTM, "Recurrent",
                                          {{"input_size", "6"}, {"hidden_size", "5"}, {"return_sequences", "false"}}),
                                    g.Add(NodeType::Dense, "Head", {{"units", "3"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    const int adam = g.Add(NodeType::Adam, "Adam", {{"learning_rate", "0.01"}, {"grad_clip_norm", "1.0"}});
    g.Finish(data, last, loss, adam);
    ZooModel model;
    model.name = "lstm_text_padded";
    model.summary = "padded token rows (pad 0, lengths 1-8, one row of pads), Embedding 20 x 6, LSTM 5 (last real "
                    "step), Dense 3; cross-entropy; Adam clip";
    model.input_shape = {8};
    model.token_ids = 20;
    model.token_padding = true;
    model.task = "classification";
    model.classes = 3;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// Padded token rows as above through an embedding and a transformer encoder
// (d 8, 2 heads, ff 16): the padded keys get no attention (PyTorch's
// src_key_padding_mask), padded queries are computed as torch's standard
// path does; Flatten, Dense 3; cross-entropy; SGD with momentum and clipping.
ZooModel TransformerTextPadded() {
    GraphBuilder g;
    const int data = g.Data({8});
    const int last = g.Chain(data, {g.Add(NodeType::Embedding, "Tokens", {{"num_embeddings", "20"}, {"embedding_dim", "8"}}),
                                    g.Add(NodeType::TransformerEncoder, "Encoder",
                                          {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"},
                                           {"dropout", "0.0"}, {"ffn_dropout", "0.0"}}),
                                    g.Add(NodeType::Flatten, "Flatten"),
                                    g.Add(NodeType::Dense, "Head", {{"units", "3"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    // SGD: the key bias's gradient is 0 in exact arithmetic (a softmax
    // ignores a constant per query), and Adam would scale its rounding noise
    // up to full steps.
    const int sgd = g.Add(NodeType::SGD, "SGD",
                          {{"learning_rate", "0.1"}, {"momentum", "0.9"}, {"grad_clip_norm", "1.0"}});
    g.Finish(data, last, loss, sgd);
    ZooModel model;
    model.name = "transformer_text_padded";
    model.summary = "padded token rows (pad 0, lengths 1-8, one row of pads), Embedding 20 x 8, transformer encoder "
                    "(d 8, 2 heads, ff 16; padded keys hidden), Flatten, Dense 3; cross-entropy; SGD momentum clip";
    model.input_shape = {8};
    model.token_ids = 20;
    model.token_padding = true;
    model.task = "classification";
    model.classes = 3;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// The same rows through a (non-causal) Multi-Head Attention: padded keys
// hidden (PyTorch's key_padding_mask).
ZooModel MhaTextPadded() {
    GraphBuilder g;
    const int data = g.Data({8});
    const int last = g.Chain(data, {g.Add(NodeType::Embedding, "Tokens", {{"num_embeddings", "20"}, {"embedding_dim", "8"}}),
                                    g.Add(NodeType::MultiHeadAttention, "Attention",
                                          {{"embed_dim", "8"}, {"num_heads", "2"}, {"dropout", "0.0"}}),
                                    g.Add(NodeType::Flatten, "Flatten"),
                                    g.Add(NodeType::Dense, "Head", {{"units", "3"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    // SGD: the key bias's gradient is 0 in exact arithmetic (a softmax
    // ignores a constant per query), and Adam would scale its rounding noise
    // up to full steps.
    const int sgd = g.Add(NodeType::SGD, "SGD",
                          {{"learning_rate", "0.1"}, {"momentum", "0.9"}, {"grad_clip_norm", "1.0"}});
    g.Finish(data, last, loss, sgd);
    ZooModel model;
    model.name = "mha_text_padded";
    model.summary = "padded token rows (pad 0, lengths 1-8, one row of pads), Embedding 20 x 8, multi-head attention "
                    "(8, 2 heads; padded keys hidden), Flatten, Dense 3; cross-entropy; SGD momentum clip";
    model.input_shape = {8};
    model.token_ids = 20;
    model.token_padding = true;
    model.task = "classification";
    model.classes = 3;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// Padded token rows as above, pooled over each row's own tokens (TOFIX251
// 251.10a): Global Avg Pool with mean + std (statistics pooling: the means,
// then the population stds, sqrt(var + 1e-5); the Dense reads 2 x 6) or
// Global Max Pool (a pad never wins; the gradient to the first maximum, as
// torch.max(dim)). The export pools the same masked steps.
ZooModel PooledTextPadded(bool statistics) {
    GraphBuilder g;
    const int data = g.Data({8});
    const int last = g.Chain(
        data, {g.Add(NodeType::Embedding, "Tokens", {{"num_embeddings", "20"}, {"embedding_dim", "6"}}),
               statistics ? g.Add(NodeType::GlobalAvgPool, "Pool", {{"statistics", "mean_std"}})
                          : g.Add(NodeType::GlobalMaxPool, "Pool"),
               g.Add(NodeType::Dense, "Head", {{"units", "3"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    const int adam = g.Add(NodeType::Adam, "Adam", {{"learning_rate", "0.01"}, {"grad_clip_norm", "1.0"}});
    g.Finish(data, last, loss, adam);
    ZooModel model;
    model.name = statistics ? "stats_pool_text_padded" : "max_pool_text_padded";
    model.summary = std::string("padded token rows (pad 0, lengths 1-8, one row of pads), Embedding 20 x 6, ") +
                    (statistics ? "Global Avg Pool mean + std over each row's tokens, Dense 3 (reads 12)"
                                : "Global Max Pool over each row's tokens, Dense 3") +
                    "; cross-entropy; Adam clip";
    model.input_shape = {8};
    model.token_ids = 20;
    model.token_padding = true;
    model.task = "classification";
    model.classes = 3;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// A Conv1D section on table rows, no lengths (TOFIX251 251.10b): 12 values
// as one channel, Conv1D 4 (kernel 3, dilation 2, valid: 8 steps), ReLU, Avg
// Pool 1D 2 (4 steps), Conv1D 4 (kernel 3, groups 2, same), Max Pool 1D 2
// (2 steps; ReLU's zeros tie, the first step takes the gradient), Flatten
// (8, channel-major as torch's), Dense 3.
ZooModel Conv1DRows() {
    GraphBuilder g;
    const int data = g.Data({12});
    const int last = g.Chain(
        data, {g.Add(NodeType::Conv1D, "Dilated", {{"filters", "4"}, {"kernel_size", "3"}, {"dilation", "2"},
                                                   {"padding", "valid"}}),
               g.Add(NodeType::ReLU, "ReLU"),
               g.Add(NodeType::AvgPool1D, "Average", {{"pool_size", "2"}, {"stride", "2"}}),
               g.Add(NodeType::Conv1D, "Grouped", {{"filters", "4"}, {"kernel_size", "3"}, {"groups", "2"},
                                                   {"padding", "same"}}),
               g.Add(NodeType::ReLU, "ReLU 2"),
               g.Add(NodeType::MaxPool1D, "Max", {{"pool_size", "2"}, {"stride", "2"}}),
               g.Add(NodeType::Flatten, "Flatten"),
               g.Add(NodeType::Dense, "Head", {{"units", "3"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    const int sgd = g.Add(NodeType::SGD, "SGD", {{"learning_rate", "0.05"}, {"momentum", "0.9"}});
    g.Finish(data, last, loss, sgd);
    ZooModel model;
    model.name = "conv1d_rows";
    model.summary = "rows as one channel of 12 steps: Conv1D 4 (k3, dilation 2), ReLU, Avg Pool 1D 2, Conv1D 4 (k3, "
                    "groups 2, same), ReLU, Max Pool 1D 2, Flatten 8, Dense 3; cross-entropy; SGD momentum";
    model.input_shape = {12};
    model.task = "classification";
    model.classes = 3;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// Padded token rows through a Conv1D section (TOFIX251 251.10b): Embedding
// 20 x 6, Conv1D 8 (kernel 3, dilation 2, groups 2, same), ReLU, Max Pool 1D
// 3 (stride 2, padding 1), Avg Pool 1D 3 (stride 1, padding 1), Global Avg
// Pool mean + std over each row's own steps, Dense 3 (reads 16). Each window
// reads each row's own steps; the export masks the padding before each window
// and carries the rows' lengths through them.
ZooModel Conv1DTextPadded() {
    GraphBuilder g;
    const int data = g.Data({8});
    const int last = g.Chain(
        data, {g.Add(NodeType::Embedding, "Tokens", {{"num_embeddings", "20"}, {"embedding_dim", "6"}}),
               g.Add(NodeType::Conv1D, "Conv", {{"filters", "8"}, {"kernel_size", "3"}, {"dilation", "2"},
                                                {"groups", "2"}, {"padding", "same"}}),
               g.Add(NodeType::ReLU, "ReLU"),
               g.Add(NodeType::MaxPool1D, "Max", {{"pool_size", "3"}, {"stride", "2"}, {"padding", "1"}}),
               g.Add(NodeType::AvgPool1D, "Average", {{"pool_size", "3"}, {"stride", "1"}, {"padding", "1"}}),
               g.Add(NodeType::GlobalAvgPool, "Pool", {{"statistics", "mean_std"}}),
               g.Add(NodeType::Dense, "Head", {{"units", "3"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    const int adam = g.Add(NodeType::Adam, "Adam", {{"learning_rate", "0.01"}, {"grad_clip_norm", "1.0"}});
    g.Finish(data, last, loss, adam);
    ZooModel model;
    model.name = "conv1d_text_padded";
    model.summary = "padded token rows (pad 0, lengths 1-8, one row of pads), Embedding 20 x 6, Conv1D 8 (k3, "
                    "dilation 2, groups 2, same), ReLU, Max Pool 1D 3 s2 p1, Avg Pool 1D 3 s1 p1, Global Avg Pool "
                    "mean + std over each row's own steps, Dense 3 (reads 16); cross-entropy; Adam clip";
    model.input_shape = {8};
    model.token_ids = 20;
    model.token_padding = true;
    model.task = "classification";
    model.classes = 3;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// Padded token rows through a Conv1D section with Batch Norm (TOFIX251
// 251.10d): Embedding 20 x 6, Conv1D 6 (kernel 3, same), Batch Norm, ReLU,
// Max Pool 1D 2, Conv1D 6 (kernel 3, same), Batch Norm, ReLU, Global Avg Pool
// (mean over each row's own steps), Dense 3. Each Batch Norm normalises each
// channel over the batch's real steps only and keeps torch's running
// estimates over them; the export gathers the real steps for BatchNorm1d and
// puts them back. SGD, not Adam: a Batch Norm takes the mean of the Conv1D's
// bias, so only rounding moves that bias, and Adam scales the rounding up to
// whole steps, which the running means then follow. PyTorch differs from
// itself by 9e-3 there (float32 against float64) and by 2e-7 elsewhere.
ZooModel Conv1DBatchNormTextPadded() {
    GraphBuilder g;
    const int data = g.Data({8});
    const int last = g.Chain(
        data, {g.Add(NodeType::Embedding, "Tokens", {{"num_embeddings", "20"}, {"embedding_dim", "6"}}),
               g.Add(NodeType::Conv1D, "Conv", {{"filters", "6"}, {"kernel_size", "3"}, {"padding", "same"}}),
               g.Add(NodeType::BatchNorm, "Norm"),
               g.Add(NodeType::ReLU, "ReLU"),
               g.Add(NodeType::MaxPool1D, "Max", {{"pool_size", "2"}, {"stride", "2"}}),
               g.Add(NodeType::Conv1D, "Conv 2", {{"filters", "6"}, {"kernel_size", "3"}, {"padding", "same"}}),
               g.Add(NodeType::BatchNorm, "Norm 2", {{"momentum", "0.3"}}),
               g.Add(NodeType::ReLU, "ReLU 2"),
               g.Add(NodeType::GlobalAvgPool, "Pool", {{"statistics", "mean"}}),
               g.Add(NodeType::Dense, "Head", {{"units", "3"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    const int sgd = g.Add(NodeType::SGD, "SGD", {{"learning_rate", "0.05"}, {"momentum", "0.9"}});
    g.Finish(data, last, loss, sgd);
    ZooModel model;
    model.name = "conv1d_bn_text_padded";
    model.summary = "padded token rows (pad 0, lengths 1-8, one row of pads), Embedding 20 x 6, Conv1D 6 (k3, same), "
                    "Batch Norm over the real steps, ReLU, Max Pool 1D 2, Conv1D 6 (k3, same), Batch Norm (momentum "
                    "0.3), ReLU, Global Avg Pool over each row's own steps, Dense 3; cross-entropy; SGD momentum";
    model.input_shape = {8};
    model.token_ids = 20;
    model.token_padding = true;
    model.task = "classification";
    model.classes = 3;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// A Time Series Window's node and its Data Loader after `g`'s Data Input:
// `steps` past values of three columns, one value to forecast. The loader
// feeds the model and gives the loss its target.
struct WindowSource {
    int data = -1, loader = -1;
};

WindowSource Windows(GraphBuilder& g, int steps) {
    WindowSource source;
    source.data = g.Add(NodeType::DataInput, "Series",
                        {{"file_category", "timeseries"}, {"dataset_name", "oracle_train"}, {"label_column", ""}});
    source.loader = g.Chain(source.data, {g.Add(NodeType::TimeSeriesWindow, "Window",
                                                {{"value_col", "value"}, {"feature_cols", "second,third"},
                                                 {"input_width", std::to_string(steps)}, {"label_width", "1"}}),
                                          g.Add(NodeType::DataLoader, "Loader")});
    return source;
}

// A chain on a Time Series Window's rows: 5 steps of 3 columns, an LSTM 4
// (last step), Dense 1; mean squared error; SGD momentum. A row holds the 5
// steps of one column after another's: the model turns it into [5, 3] steps
// before the LSTM, and so must the export (it handed the LSTM the plain row).
ZooModel LstmWindows() {
    GraphBuilder g;
    const WindowSource source = Windows(g, 5);
    const int last = g.Chain(source.loader, {g.Add(NodeType::LSTM, "Recurrent", {{"hidden_size", "4"}}),
                                             g.Add(NodeType::Dense, "Head", {{"units", "1"}})});
    const int loss = g.Add(NodeType::MSELoss, "Loss");
    const int sgd = g.Add(NodeType::SGD, "SGD", {{"learning_rate", "0.1"}, {"momentum", "0.9"}});
    g.Finish(source.loader, last, loss, sgd);
    ZooModel model;
    model.name = "lstm_windows";
    model.summary = "a Time Series Window's rows (5 steps of 3 columns, a column after another), LSTM 4 on the steps "
                    "(last step), Dense 1; mean squared error; SGD momentum";
    model.input_shape = {15};
    model.window_rows = true;
    model.task = "regression";
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// `last` -> Dense 3, cross-entropy, SGD with momentum (Adam would scale the
// rounding of a gradient that is 0 up to whole steps), on padded token rows of
// up to `width` tokens.
ZooModel PaddedTokenModel(GraphBuilder& g, int data, int last, size_t width, const std::string& name,
                          const std::string& summary) {
    last = g.Chain(last, {g.Add(NodeType::Dense, "Head", {{"units", "3"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss");
    const int sgd = g.Add(NodeType::SGD, "SGD", {{"learning_rate", "0.05"}, {"momentum", "0.9"}});
    g.Finish(data, last, loss, sgd);
    ZooModel model;
    model.name = name;
    model.summary = "padded token rows (pad 0, lengths 1-" + std::to_string(width) + ", one row of pads), " + summary +
                    ", Dense 3; cross-entropy; SGD momentum";
    model.input_shape = {width};
    model.token_ids = 20;
    model.token_padding = true;
    model.held_rows = true;
    model.task = "classification";
    model.classes = 3;
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// 1-D layers in graphs that branch and in chains that form no Conv1D section
// (TOFIX251 251.20a). Every one has rows shorter than a kernel: such a row
// keeps no step, and the layers after give what the Engine gives.

int TokenVectors(GraphBuilder& g, int data, int width) {
    return g.Chain(data, {g.Add(NodeType::Embedding, "Tokens",
                                {{"num_embeddings", "20"}, {"embedding_dim", std::to_string(width)}})});
}

int Conv(GraphBuilder& g, const std::string& name, int filters, int kernel, int stride, const std::string& padding) {
    return g.Add(NodeType::Conv1D, name, {{"filters", std::to_string(filters)}, {"kernel_size", std::to_string(kernel)},
                                          {"stride", std::to_string(stride)}, {"padding", padding}});
}

// Kernels 3, 4 and 5 over one embedding, each branch with its own lengths.
ZooModel TextCnnBranches() {
    GraphBuilder g;
    const int data = g.Data({8});
    const int tokens = TokenVectors(g, data, 6);
    const int joined = g.Add(NodeType::Concatenate, "Joined", {{"dim", "1"}});
    size_t input = 0;
    for (const int kernel : {3, 4, 5}) {
        const std::string k = " " + std::to_string(kernel);
        const int pool = g.Chain(tokens, {Conv(g, "Conv" + k, 4, kernel, 1, kernel == 3 ? "same" : "valid"),
                                          g.Add(NodeType::ReLU, "ReLU" + k),
                                          g.Add(NodeType::GlobalMaxPool, "Pool" + k)});
        g.Connect(pool, joined, 0, input++);
    }
    return PaddedTokenModel(g, data, joined, 8, "text_cnn_branches",
                            "Embedding 20 x 6, three branches (Conv1D 4 of kernel 3 same, 4 valid and 5 valid, ReLU, "
                            "Global Max Pool over each row's own steps), Concatenate");
}

// Two paths that halve the steps by one rule, a Batch Norm over the real ones.
ZooModel Conv1DResidual() {
    GraphBuilder g;
    const int data = g.Data({8});
    const int tokens = TokenVectors(g, data, 6);
    const int norm = g.Chain(tokens, {Conv(g, "Half", 6, 2, 2, "valid"), g.Add(NodeType::BatchNorm, "Norm")});
    const int skip = g.Chain(tokens, {g.Add(NodeType::MaxPool1D, "Skip", {{"pool_size", "2"}, {"stride", "2"}})});
    const int sum = g.Add(NodeType::Add, "Sum");
    g.Connect(norm, sum, 0, 0);
    g.Connect(skip, sum, 0, 1);
    const int last = g.Chain(sum, {g.Add(NodeType::ReLU, "ReLU"), Conv(g, "Conv", 6, 3, 1, "same"),
                                   g.Add(NodeType::BatchNorm, "Norm 2"),
                                   g.Add(NodeType::GlobalAvgPool, "Pool", {{"statistics", "mean"}})});
    return PaddedTokenModel(g, data, last, 8, "conv1d_residual",
                            "Embedding 20 x 6, Conv1D 6 (k2 s2) and Batch Norm beside Max Pool 1D 2 s2, Add, ReLU, "
                            "Conv1D 6 (k3, same), Batch Norm, Global Avg Pool, each over the rows' own steps");
}

// Flatten on two branches: channel by channel, 0 after each row's own steps.
ZooModel Conv1DFlattenBranches() {
    GraphBuilder g;
    const int data = g.Data({8});
    const int tokens = TokenVectors(g, data, 6);
    const int joined = g.Add(NodeType::Concatenate, "Joined", {{"dim", "1"}});
    g.Connect(g.Chain(tokens, {Conv(g, "Conv", 4, 3, 1, "same"), g.Add(NodeType::Tanh, "Tanh"),
                               g.Add(NodeType::Flatten, "Flatten")}),
              joined, 0, 0);
    g.Connect(g.Chain(tokens, {g.Add(NodeType::AvgPool1D, "Average", {{"pool_size", "2"}, {"stride", "2"}}),
                               g.Add(NodeType::Flatten, "Flatten 2")}),
              joined, 0, 1);
    return PaddedTokenModel(g, data, joined, 8, "conv1d_flatten_branches",
                            "Embedding 20 x 6, Conv1D 4 (k3, same), Tanh and Flatten beside Avg Pool 1D 2 s2 and "
                            "Flatten, Concatenate (32 + 24)");
}

// A chain: rows of fewer than 5 tokens reach the LSTM with no step.
ZooModel Conv1DLstm() {
    GraphBuilder g;
    const int data = g.Data({12});
    const int last = g.Chain(TokenVectors(g, data, 6), {Conv(g, "Conv", 6, 5, 2, "valid"),
                                                        g.Add(NodeType::LSTM, "Recurrent", {{"hidden_size", "5"}})});
    return PaddedTokenModel(g, data, last, 12, "conv1d_lstm",
                            "Embedding 20 x 6, Conv1D 6 (k5 s2, valid), LSTM 5 (last step; a row with no step gives 0)");
}

// The same rows through both attention layers: a row with no step attends to
// nothing.
ZooModel Conv1DAttention() {
    GraphBuilder g;
    const int data = g.Data({12});
    const int conv = g.Chain(TokenVectors(g, data, 6), {Conv(g, "Conv", 8, 5, 2, "valid")});
    const int encoder = g.Add(NodeType::TransformerEncoder, "Encoder",
                              {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}, {"dropout", "0.0"},
                               {"ffn_dropout", "0.0"}});
    const int attention =
        g.Add(NodeType::MultiHeadAttention, "Attention", {{"embed_dim", "8"}, {"num_heads", "2"}, {"dropout", "0.0"}});
    const int sum = g.Add(NodeType::Add, "Sum");
    g.Chain(conv, {encoder});
    g.Chain(conv, {attention});
    g.Connect(encoder, sum, 0, 0);
    g.Connect(attention, sum, 0, 1);
    const int last = g.Chain(sum, {g.Add(NodeType::LayerNorm, "Norm"),
                                   g.Add(NodeType::GlobalAvgPool, "Pool", {{"statistics", "mean_std"}})});
    return PaddedTokenModel(g, data, last, 12, "conv1d_attention",
                            "Embedding 20 x 6, Conv1D 8 (k5 s2, valid), a transformer encoder (d 8, 2 heads, ff 16) "
                            "beside multi-head attention (8, 2 heads), Add, Layer Norm, Global Avg Pool mean + std");
}

// 1-D layers after and between layers on steps, in a chain.
ZooModel EncoderConv1DRecurrent() {
    GraphBuilder g;
    const int data = g.Data({8});
    const int last = g.Chain(
        TokenVectors(g, data, 8),
        {g.Add(NodeType::TransformerEncoder, "Encoder",
               {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}, {"dropout", "0.0"}, {"ffn_dropout", "0.0"}}),
         Conv(g, "Conv", 6, 3, 1, "same"), g.Add(NodeType::LayerNorm, "Norm"),
         g.Add(NodeType::GRU, "Recurrent",
               {{"hidden_size", "4"}, {"bidirectional", "true"}, {"return_sequences", "true"}}),
         g.Add(NodeType::MaxPool1D, "Max", {{"pool_size", "2"}, {"stride", "2"}}),
         g.Add(NodeType::LSTM, "Recurrent 2", {{"hidden_size", "5"}})});
    return PaddedTokenModel(g, data, last, 8, "encoder_conv1d_recurrent",
                            "Embedding 20 x 8, transformer encoder (d 8, 2 heads, ff 16), Conv1D 6 (k3, same), Layer "
                            "Norm, bidirectional GRU 4 (every step), Max Pool 1D 2 s2, LSTM 5 (last step)");
}

// One Time Series Window's rows read as steps by three branches and as plain
// rows by a fourth.
ZooModel WindowBranches() {
    GraphBuilder g;
    const WindowSource source = Windows(g, 6);
    const int joined = g.Add(NodeType::Concatenate, "Joined", {{"dim", "1"}});
    g.Connect(g.Chain(source.loader, {g.Add(NodeType::LSTM, "Long", {{"hidden_size", "4"}})}), joined, 0, 0);
    g.Connect(g.Chain(source.loader, {g.Add(NodeType::GRU, "Gated", {{"hidden_size", "3"}})}), joined, 0, 1);
    g.Connect(g.Chain(source.loader, {Conv(g, "Conv", 4, 3, 1, "valid"), g.Add(NodeType::Tanh, "Tanh"),
                                      g.Add(NodeType::GlobalAvgPool, "Pool", {{"statistics", "mean"}})}),
              joined, 0, 2);
    const int with_rows = g.Add(NodeType::Concatenate, "With rows", {{"dim", "1"}});
    g.Connect(joined, with_rows, 0, 0);
    g.Connect(g.Chain(source.loader, {g.Add(NodeType::Dense, "Rows", {{"units", "2"}})}), with_rows, 0, 1);
    const int last = g.Chain(with_rows, {g.Add(NodeType::Dense, "Head", {{"units", "1"}})});
    const int loss = g.Add(NodeType::MSELoss, "Loss");
    const int sgd = g.Add(NodeType::SGD, "SGD", {{"learning_rate", "0.05"}, {"momentum", "0.9"}});
    g.Finish(source.loader, last, loss, sgd);
    ZooModel model;
    model.name = "window_branches";
    model.summary = "a Time Series Window's rows (6 steps of 3 columns, a column after another) read as steps by LSTM 4 "
                    "(last step), GRU 3 (last step) and Conv1D 4 (k3, valid) with Tanh and Global Avg Pool, and as "
                    "plain rows by Dense 2; Concatenate, Dense 1; mean squared error; SGD momentum";
    model.input_shape = {18};
    model.window_rows = true;
    model.task = "regression";
    model.rows = 40;
    model.batch_size = 8;
    return With(g, model);
}

// The model's Data on the loss's Targets too: no label anywhere (TOFIX222).
ZooModel LearnsItsRows(GraphBuilder& g, const std::vector<size_t>& shape, const std::vector<int>& layers) {
    const int loader = g.Chain(g.Data(shape), {g.Add(NodeType::DataLoader, "Loader")});
    const int loss = g.Add(NodeType::MSELoss, "Loss"), adam = g.Add(NodeType::Adam, "Adam", {{"learning_rate", "0.02"}});
    g.Connect(g.Chain(loader, layers), loss, 0, 0);
    g.Connect(loader, loss, 0, 1);
    g.Connect(loss, adam);
    ZooModel model;
    model.input_shape = shape;
    model.task = "own_input";
    model.rows = 40;
    model.batch_size = 8;
    model = With(g, model);
    for (gui::MLNode& node : model.nodes)
        if (node.type == NodeType::DataInput) node.outputs.resize(1);  // no label to give
    return model;
}
ZooModel OwnRows() {
    GraphBuilder g;
    const auto dense = [&g](const std::string& name, const char* units) { return g.Add(NodeType::Dense, name, {{"units", units}}); };
    const std::vector<int> layers = {dense("Wide", "7"), g.Add(NodeType::Tanh, "Tanh"), dense("Narrow", "2"), dense("Out", "5")};
    ZooModel model = LearnsItsRows(g, {5}, layers);
    model.name = "own_rows";
    model.summary = "rows of 5 numbers, Dense 7 + Tanh, Dense 2, Dense 5; mean squared error against the rows themselves; Adam";
    return model;
}
// Height, width and channels all differ: a value compared with another's is seen.
ZooModel OwnPictures() {
    GraphBuilder g;
    const auto conv = [&g](const std::string& name, const char* filters) {
        return g.Add(NodeType::Conv2D, name, {{"filters", filters}, {"kernel_size", "3"}, {"padding", "same"}});
    };
    const std::vector<int> layers = {conv("Look", "4"), g.Add(NodeType::Tanh, "Tanh"), conv("Narrow", "1"), conv("Draw", "3")};
    ZooModel model = LearnsItsRows(g, {4, 5, 3}, layers);
    model.name = "own_pictures";
    model.summary = "4 x 5 x 3 images, Conv 4 + Tanh, Conv 1, Conv 3; mean squared error against the images themselves; Adam";
    model.image_rows = true;
    return model;
}

std::vector<ZooModel> Zoo() {
    return {MlpBatchNorm(),          GruRegressor(),          TransformerClassifier(),  ResNetBlock(),
            BiLstmClassifier(),      BiLstmTagger(),          LstmTextPadded(),         TransformerTextPadded(),
            MhaTextPadded(),         MlpSoftmaxHead(),        PooledTextPadded(true),   PooledTextPadded(false),
            Conv1DRows(),            Conv1DTextPadded(),        Conv1DBatchNormTextPadded(), LstmWindows(),
            TextCnnBranches(),       Conv1DResidual(),        Conv1DFlattenBranches(),  Conv1DLstm(),
            Conv1DAttention(),       EncoderConv1DRecurrent(), WindowBranches(),
            OwnRows(),               OwnPictures()};
}

// The run's token contract, as the Engine's data gives it: a token-tagging
// dataset trains through the sequence batcher; a padded token table carries
// the Text Tokenizer's pad id.
void ApplyTokenContract(const ZooModel& model, cyxwiz::TrainingConfiguration& config) {
    if (model.task == "token_classification") {
        config.sequence_batch.enabled = true;
        config.sequence_batch.ignore_index = -100;
        config.sequence_batch.max_sequence_length = static_cast<int>(model.input_shape.at(0));
        config.sequence_batch.word_pad_id = 0;
        config.loss_params["ignore_index"] = "-100";
    }
    if (model.token_padding) config.token_padding = cyxwiz::TokenPadding{0};
}

// ------------------------------------------------------------- the export --

// The export the Studio writes for the run: padded token rows are packed for
// the layers that read their lengths.
cyxwiz::GraphCodeExport Export(const ZooModel& model) {
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    cyxwiz::GraphCompiler compiler;
    cyxwiz::TrainingConfiguration config = compiler.Compile(model.nodes, model.links, true);
    ApplyTokenContract(model, config);
    options.output_activation_left_out_node_id = config.output_activation_left_out_node_id;
    cyxwiz::AddSequenceLengthsToExport(config, options);
    return cyxwiz::ExportGraphCode(model.nodes, model.links, cyxwiz::CodeFramework::PyTorch, options);
}

json Spec(const ZooModel& model, const cyxwiz::GraphCodeExport& exported) {
    json modules = json::array();
    for (const auto& module : exported.modules) {
        for (const auto& node : model.nodes)
            if (node.id == module.node_id) modules.push_back({{"node", node.name}, {"module", module.name}});
    }
    json spec = {{"model", model.name},     {"summary", model.summary}, {"input_shape", model.input_shape},
            {"image_rows", model.image_rows},  {"token_ids", model.token_ids},
            {"task", model.task},      {"classes", model.classes}, {"rows", model.rows},
            {"batch_size", model.batch_size}, {"modules", modules}};
    if (model.token_padding) spec["token_padding"] = true;
    if (model.window_rows) spec["window_rows"] = true;
    if (model.held_rows) spec["held_rows"] = true;
    return spec;
}

// ------------------------------------------------------ named pins --

// A graph on a paired speech Data Loader's named pins (TOFIX251 251.13) with a
// padded target (251.14, design section 12): text -> Embedding 12 x 8 ->
// Transformer Encoder (d 8, 2 heads, ff 16; the text's lengths), plus
// speaker -> Embedding 3 x 8 -> Unsqueeze (a size-1 token axis), added to
// every token; a per-token head (Time Distributed, 1 unit); MSE Loss on the
// durations pin with Targets log(1 + target), over each row's real tokens;
// Adam clip. The audio pin goes to a Mel Spectrogram whose output stays
// unlinked: the model does not read it, and its frames are the ones the
// durations are counted in. Its export takes forward(self, text, speaker)
// and the loop unpacks the durations and their lengths. The generator holds that export
// against a model written from torch's own modules (the output and every
// gradient within 1e-5, the masked loss too) and records its first step and
// its trajectory; the Engine trains the same graph from the same weights.
const char* const kNamedInputsModel = "speech_named_inputs";

cyxwiz::test::paired_graph::Graph NamedInputsGraph() {
    namespace paired = cyxwiz::test::paired_graph;
    paired::Graph g = paired::PairedBase({{"audio_durations", "column"}}, "speech", {}, {}, NodeType::MSELoss);
    g.Node(g.loss).parameters[cyxwiz::kLossTargetsParameter] = cyxwiz::kLossTargetsLog1p;
    for (auto& node : g.nodes)
        if (node.type == NodeType::Adam) {
            node.parameters["learning_rate"] = "0.01";
            node.parameters["grad_clip_norm"] = "1.0";
        }
    const int text = g.Add(NodeType::Embedding, "Text embedding", {{"num_embeddings", "12"}, {"embedding_dim", "8"}});
    const int encoder = g.Add(NodeType::TransformerEncoder, "Text encoder",
                              {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}, {"dropout", "0.0"},
                               {"ffn_dropout", "0.0"}});
    const int speaker = g.Add(NodeType::Embedding, "Speaker embedding", {{"num_embeddings", "3"}, {"embedding_dim", "8"}});
    const int per_token = g.Add(NodeType::Unsqueeze, "Speaker per token", {{"dim", "0"}});
    const int with_speaker = g.Add(NodeType::Add, "With speaker");
    const int head = g.Add(NodeType::TimeDistributed, "Duration head", {{"units", "1"}});
    g.Field("text", text);
    g.Link(text, encoder);
    g.Field("speaker", speaker);
    g.Link(speaker, per_token);
    g.Link(encoder, with_speaker, 0, 0);
    g.Link(per_token, with_speaker, 0, 1);
    g.Link(with_speaker, head);
    g.Link(head, g.loss, 0, 0);
    g.Field("durations", g.loss, 1);
    // Last, so the other nodes keep their ids and the export its v<id> names.
    g.Field("audio", g.Add(NodeType::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}}));
    return g;
}

// The export the Studio writes for it: one compile, its parts and their
// lengths (AddSequenceLengthsToExport).
cyxwiz::GraphCodeExport NamedInputsExport(const cyxwiz::test::paired_graph::Graph& g) {
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    cyxwiz::GraphCompiler compiler;
    const cyxwiz::TrainingConfiguration config =
        compiler.Compile(g.nodes, g.links, /*allow_unloaded_data=*/true, cyxwiz::GraphCompiler::Purpose::ModelImport);
    options.output_activation_left_out_node_id = config.output_activation_left_out_node_id;
    cyxwiz::AddSequenceLengthsToExport(config, options);
    return cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, options);
}

// The generator's spec: the parts in pin order (text padded with 0 to 7
// tokens, one speaker id per row), the target (durations 1 to 5 on each real
// token of the text, 0 after; log(1 + target), the mean over the real
// tokens), the rows and the modules.
json NamedInputsSpec(const cyxwiz::test::paired_graph::Graph& g, const cyxwiz::GraphCodeExport& exported) {
    json modules = json::array();
    for (const auto& module : exported.modules)
        for (const auto& node : g.nodes)
            if (node.id == module.node_id) modules.push_back({{"node", node.name}, {"module", module.name}});
    return {{"model", kNamedInputsModel},
            {"summary", "a paired speech Data Loader's named pins: text (pad 0, lengths 1-7) -> Embedding 12 x 8, "
                        "transformer encoder (d 8, 2 heads, ff 16; the text's pad keys hidden); speaker -> Embedding "
                        "3 x 8 -> Unsqueeze, added to every token; a per-token head (1 unit); MSE on the padded "
                        "durations (1-5, log(1 + target)), the mean over the real tokens; Adam clip"},
            {"parts", json::array({{{"name", "text"}, {"kind", "tokens"}, {"ids", 12}, {"steps", 7}},
                                   {{"name", "speaker"}, {"kind", "ids"}, {"ids", 3}}})},
            {"target", {{"name", "durations"}, {"kind", "durations"}, {"of", "text"}, {"top", 5}, {"log1p", true},
                        {"reduction", "mean"}}},
            {"task", "regression"},
            {"rows", 40},
            {"batch_size", 8},
            {"modules", modules}};
}

// Two losses on one encoder (TOFIX251 251.15, design section 23 row 5): text
// -> Embedding 12 x 8 -> Transformer Encoder (as above), shared by a per-token
// head (1 unit) with MSE Loss on the durations pin (Targets log(1 + target),
// weight 0.1, the mean over each row's real tokens) and a Global Avg Pool
// over the text's real tokens -> Dense 3 with Cross Entropy on the speaker
// pin (weight 1); Adam clip. The audio pin goes to an unlinked Mel, as above.
// Its export's forward(self, text) returns both predictions and the loop sums
// each loss times its weight; the generator holds it against torch's own
// model and records the first step and the trajectory.
const char* const kTwoHeadsModel = "speech_two_heads";

cyxwiz::test::paired_graph::Graph TwoHeadsGraph() {
    namespace paired = cyxwiz::test::paired_graph;
    paired::Graph g = paired::PairedBase({{"audio_durations", "column"}}, "speech", {}, {}, NodeType::MSELoss);
    g.Node(g.loss).parameters[cyxwiz::kLossTargetsParameter] = cyxwiz::kLossTargetsLog1p;
    g.Node(g.loss).parameters[cyxwiz::kLossWeightParameter] = "0.1";
    int adam = -1;
    for (auto& node : g.nodes)
        if (node.type == NodeType::Adam) {
            node.parameters["learning_rate"] = "0.01";
            node.parameters["grad_clip_norm"] = "1.0";
            adam = node.id;
        }
    const int text = g.Add(NodeType::Embedding, "Text embedding", {{"num_embeddings", "12"}, {"embedding_dim", "8"}});
    const int encoder = g.Add(NodeType::TransformerEncoder, "Text encoder",
                              {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}, {"dropout", "0.0"},
                               {"ffn_dropout", "0.0"}});
    const int head = g.Add(NodeType::TimeDistributed, "Duration head", {{"units", "1"}});
    const int pool = g.Add(NodeType::GlobalAvgPool, "Text pool");
    const int scores = g.Add(NodeType::Dense, "Speaker scores", {{"units", "3"}});
    const int speaker_loss = g.Add(NodeType::CrossEntropyLoss, "Speaker loss");
    g.Field("text", text);
    g.Link(text, encoder);
    g.Link(encoder, head);
    g.Link(head, g.loss, 0, 0);
    g.Field("durations", g.loss, 1);
    g.Link(encoder, pool);
    g.Link(pool, scores);
    g.Link(scores, speaker_loss, 0, 0);
    g.Field("speaker", speaker_loss, 1);
    g.Link(speaker_loss, adam);
    // Last, so the other nodes keep their ids and the export its v<id> names.
    g.Field("audio", g.Add(NodeType::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}}));
    return g;
}

// The generator's spec: the text in pin order, the durations target (as
// above, with its weight) and the speaker as the class target, with its.
json TwoHeadsSpec(const cyxwiz::test::paired_graph::Graph& g, const cyxwiz::GraphCodeExport& exported) {
    json modules = json::array();
    for (const auto& module : exported.modules)
        for (const auto& node : g.nodes)
            if (node.id == module.node_id) modules.push_back({{"node", node.name}, {"module", module.name}});
    return {{"model", kTwoHeadsModel},
            {"summary", "a paired speech Data Loader's named pins, two losses on one encoder: text (pad 0, lengths "
                        "1-7) -> Embedding 12 x 8, transformer encoder (d 8, 2 heads, ff 16; the text's pad keys "
                        "hidden); a per-token head (1 unit), MSE on the padded durations (1-5, log(1 + target)), the "
                        "mean over the real tokens, weight 0.1; the mean over the real tokens -> Dense 3, Cross "
                        "Entropy on the speaker, weight 1; Adam clip"},
            {"parts", json::array({{{"name", "text"}, {"kind", "tokens"}, {"ids", 12}, {"steps", 7}}})},
            {"target", {{"name", "durations"}, {"kind", "durations"}, {"of", "text"}, {"top", 5}, {"log1p", true},
                        {"reduction", "mean"}, {"weight", 0.1}}},
            {"class_target", {{"name", "speaker"}, {"ids", 3}, {"weight", 1.0}}},
            {"task", "several_losses"},
            {"rows", 40},
            {"batch_size", 8},
            {"modules", modules}};
}

// The Length Regulator trained (TOFIX251 251.16 commit 5, design tofix251_s16
// sections 10 and 28): text -> Embedding 12 x 8 -> Transformer Encoder (as
// above) -> a per-token duration head (1 unit) with MSE Loss on the
// durations pin (Targets log(1 + target), weight 0.1); the encodings -> a
// Length Regulator (Durations from the durations pin, Predicted from the
// duration head) -> a Transformer Encoder over the frames (it reads the
// frames' lengths the regulator makes) -> a per-frame head (12 units) -> the
// base's L1 Loss on the audio through a Mel Spectrogram (12 bands); Adam
// clip. Its export writes the regulator as a helper module and the frame
// encoder's key padding from the made lengths; the generator holds it
// against torch's own model (repeat_interleave) and records 20 steps.
const char* const kLengthRegulatorModel = "speech_length_regulator";

cyxwiz::test::paired_graph::Graph LengthRegulatorGraph() {
    namespace paired = cyxwiz::test::paired_graph;
    paired::Graph g = paired::PairedBase({{"audio_durations", "column"}}, "speech", {}, {}, NodeType::L1Loss);
    int adam = -1;
    for (auto& node : g.nodes)
        if (node.type == NodeType::Adam) {
            node.parameters["learning_rate"] = "0.01";
            node.parameters["grad_clip_norm"] = "1.0";
            adam = node.id;
        }
    const paired::Params encoder_params = {{"d_model", "8"},   {"num_heads", "2"},     {"dim_feedforward", "16"},
                                           {"dropout", "0.0"}, {"ffn_dropout", "0.0"}};
    const int text = g.Add(NodeType::Embedding, "Text embedding", {{"num_embeddings", "12"}, {"embedding_dim", "8"}});
    const int encoder = g.Add(NodeType::TransformerEncoder, "Text encoder", encoder_params);
    const int head = g.Add(NodeType::TimeDistributed, "Duration head", {{"units", "1"}});
    const int duration_loss =
        g.Add(NodeType::MSELoss, "Duration loss",
              {{cyxwiz::kLossTargetsParameter, cyxwiz::kLossTargetsLog1p}, {cyxwiz::kLossWeightParameter, "0.1"}});
    const int regulator = g.Add(NodeType::LengthRegulator, "Regulator");
    const int frame_encoder = g.Add(NodeType::TransformerEncoder, "Frame encoder", encoder_params);
    const int frames_head = g.Add(NodeType::TimeDistributed, "Frames head", {{"units", "12"}});
    g.Field("text", text);
    g.Link(text, encoder);
    g.Link(encoder, head);
    g.Link(head, duration_loss, 0, 0);
    g.Field("durations", duration_loss, 1);
    g.Link(duration_loss, adam);
    g.Link(encoder, regulator, 0, 0);
    g.Field("durations", regulator, 1);
    g.Link(head, regulator, 0, 2);
    g.Link(regulator, frame_encoder);
    g.Link(frame_encoder, frames_head);
    g.Link(frames_head, g.loss, 0, 0);
    // Last, so the other nodes keep their ids and the export its v<id> names.
    const int mel = g.Add(NodeType::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}});
    g.Field("audio", mel);
    g.Link(mel, g.loss, 0, 1);
    return g;
}

// The Monotonic Alignment trained (TOFIX251 251.16a commit 5, design
// tofix251_s16 sections 19 and 28): the aligner graph (paired_speech_graph
// _test_util.h, AlignerGraph) with 4 Mel bands, Adam clip. Its export writes
// the alignment search as a helper module under no gradient, returns the
// durations it finds after the predictions, and the loop trains the duration
// head on them; the generator holds the search against one written apart in
// float64 at every step (each step's smallest decision margin recorded) and
// records 20 steps.
const char* const kAlignerModel = "speech_aligner";

// No decision of the search may be nearer a tie than this: a change of every
// mean up to 1e-3 (ten times the run's tolerance) moved none of the
// fixture's decisions by more than 0.061 when it was made, so a rounding
// difference between the Engine and torch cannot pick another path.
constexpr double kAlignmentScoreBound = 0.1;

cyxwiz::test::paired_graph::Graph AlignerTrainingGraph() {
    cyxwiz::test::paired_graph::Graph g = cyxwiz::test::paired_graph::AlignerGraph(4).g;
    for (auto& node : g.nodes)
        if (node.type == NodeType::Adam) {
            node.parameters["learning_rate"] = "0.01";
            node.parameters["grad_clip_norm"] = "1.0";
        }
    return g;
}

// The voice graph (TOFIX251 251.20a; paired_speech_graph_test_util.h,
// VoiceGraph): the speaker on every character, a Transformer Encoder and a
// residual Conv1D block on the characters and on the frames, a Conv1D duration
// head, the aligner. Its export masks each Conv1D by the characters' lengths
// or by the frames' lengths the regulator makes; the generator holds it in
// float64 against torch's own modules run on each recording alone. SGD, as
// for the models on steps above.
const char* const kVoiceModel = "speech_conv_voice";

cyxwiz::test::paired_graph::Graph VoiceTrainingGraph() {
    cyxwiz::test::paired_graph::Graph g = cyxwiz::test::paired_graph::VoiceGraph(12).g;
    for (auto& node : g.nodes)
        if (node.type == NodeType::Adam) {
            node.type = NodeType::SGD;
            node.parameters = {{"learning_rate", "0.05"}, {"momentum", "0.9"}};
        }
    return g;
}

// The recordings' pitch (TOFIX251 251.20b): the aligner graph with 4 Mel
// bands and AddPitch (paired_speech_graph_test_util.h): each character's mean
// pitch over its voiced frames through a Conv1D onto the characters the decoder
// repeats, and the target of a pitch head's loss (weight 0.1). Its export takes
// `pitch` and `voiced` as two more arguments, writes the Duration Average as a
// helper module under no gradient and returns its values after the aligner's
// durations. SGD, as for the voice.
const char* const kPitchModel = "speech_pitch";

cyxwiz::test::paired_graph::Graph PitchTrainingGraph() {
    cyxwiz::test::paired_graph::Aligner a = cyxwiz::test::paired_graph::AlignerGraph(4);
    cyxwiz::test::paired_graph::AddPitch(a.g, a.decoder);
    for (auto& node : a.g.nodes)
        if (node.type == NodeType::Adam) {
            node.type = NodeType::SGD;
            node.parameters = {{"learning_rate", "0.05"}, {"momentum", "0.9"}};
        }
    return a.g;
}

// Two encoders that learn matching pairs (TOFIX222): the graph of
// paired_speech_graph_test_util.h, MatchingPairsGraph, with an Embedding of 24, a
// model for each form of the loss. AdamW excludes nothing from its weight decay,
// so the learned scale and bias stay out of it by the layer's own rule. The
// Softmax model starts at the usual scale of CLIP, 1 / 0.07. The Sigmoid model
// starts at a scale of 99, and at a bias so low that a larger scale always helps:
// the scale reaches 100 and is held there.
const char* const kSoftmaxPairsModel = "matching_pairs_softmax";
const char* const kSigmoidPairsModel = "matching_pairs_sigmoid";

cyxwiz::test::paired_graph::Graph PairsTrainingGraph(const std::string& name) {
    auto m = cyxwiz::test::paired_graph::MatchingPairsGraph(
        name == kSigmoidPairsModel ? cyxwiz::test::paired_graph::Params{{"form", "sigmoid"}, {"start_scale", "99"}, {"start_bias", "-100"}}
                                   : cyxwiz::test::paired_graph::Params{{"form", "softmax"}, {"start_scale", "14.285714"}},
        {{"batch_size", "8"}});
    m.g.Node(m.embedding).parameters["num_embeddings"] = "24";
    m.g.Node(m.adam).type = NodeType::AdamW;
    m.g.Node(m.adam).parameters = {{"learning_rate", "0.01"}, {"weight_decay", "0.01"}, {"weight_decay_exclude", "none"}};
    return m.g;
}

// The audio GRU's width is the Mel's 12 bands, which Compile knows only from a
// loaded set. The run reads the fixture's rows, not these.
void InstallPairsRecordings() { cyxwiz::test::paired_graph::InstallPairedSpeechSet("matching pairs"); }

// Noise taken out of whole recordings (TOFIX251 251.21d): the graph of
// noise_removal_graph_test_util.h at a small FFT, its loader's `clean` part the
// targets of both losses. The batches hold the features scaled, so the graph
// has no Normalize to fit. Its export takes the features and the noisy sound,
// each with its lengths.
const char* const kNoiseRemovalModel = "noise_removal";

cyxwiz::test::paired_graph::Graph NoiseRemovalTrainingGraph() {
    namespace noisy = cyxwiz::test::noise_graph;
    noisy::NoiseRemoval n = noisy::NoiseRemovalGraph({}, {{"n_fft", "32"}, {"win_length", "32"}, {"hop_length", "8"}});
    n.g.Node(n.gru).parameters["hidden_size"] = "4";
    n.g.Node(n.head).parameters["units"] = "17";
    noisy::Rewire(n.g, n.gru, 0, n.spectrogram);
    noisy::Remove(n.g, n.scale);
    return n.g;
}

// The recordings its Compile reads: whole ones of 270 to 320 samples at 8000 Hz.
void InstallNoiseRemovalRecordings() { cyxwiz::test::noise_graph::InstallRecordings(320, 270); }

// Its spec: the generator makes the recordings, the noise and the features.
json NoiseRemovalSpec(const cyxwiz::test::paired_graph::Graph& g, const cyxwiz::GraphCodeExport& exported) {
    json modules = json::array();
    for (const auto& module : exported.modules)
        for (const auto& node : g.nodes)
            if (node.id == module.node_id) modules.push_back({{"node", node.name}, {"module", module.name}});
    return {{"model", kNoiseRemovalModel},
            {"summary",
             "noise taken out of whole recordings at 8000 Hz (270 to 320 samples, padded to the batch's longest): the "
             "noisy sound's log spectrum (n_fft 32, hop 8, 17 frequencies) -> GRU 4 over each recording's own frames -> "
             "a per-frame head (17 units) -> Sigmoid, the mask an Apply Mask puts on the noisy sound's spectrum and "
             "turns back to sound; SI-SDR Loss, weight 1, and Multi-Resolution STFT Loss (10 / 25 / 50 ms), weight 0.5, "
             "both on that sound against the clean one, the mean over the recordings; Adam; 20 steps over 8 "
             "recordings"},
            {"modules", modules},
            {"task", "several_losses"},
            {"rows", 40},
            {"batch_size", 2},
            {"steps", 20},
            {"tolerance", {{"atol", 1e-4}, {"rtol", 1e-4}}},
            {"step_one", {{"tolerance", 1e-5}, {"gradient_tolerance", 1e-4}}},
            {"sound_parts",
             {{"recordings", 8},
              {"shortest", 270},
              {"samples", 320},
              {"sample_rate", 8000},
              {"snr_db", 3.0},
              {"n_fft", 32},
              {"hop", 8},
              {"windows_ms", json::array({{10, 2}, {25, 5}, {50, 10}})}}},
            {"losses", json::array({{{"name", "head1"}, {"weight", 1.0}}, {{"name", "head2"}, {"weight", 0.5}}})}};
}

// The generator's spec for the others (the rows are made there: the text with
// no id twice in a row, the audio's features from templates of the
// characters, each recording as many frames as its durations sum to, padded
// to its batch's longest), each run's steps and its tolerance.
json SpeechPartsSpec(const std::string& name, const cyxwiz::test::paired_graph::Graph& g,
                     const cyxwiz::GraphCodeExport& exported) {
    json modules = json::array();
    for (const auto& module : exported.modules)
        for (const auto& node : g.nodes)
            if (node.id == module.node_id) modules.push_back({{"node", node.name}, {"module", module.name}});
    json spec = {{"model", name},
                 {"modules", modules},
                 {"task", "several_losses"},
                 {"rows", 80},
                 {"batch_size", 4},
                 {"steps", 20},
                 {"tolerance", {{"atol", 1e-4}, {"rtol", 1e-4}}}};
    if (name == kLengthRegulatorModel) {
        spec["summary"] =
            "a Length Regulator on a paired speech Data Loader's named pins: text (pad 0, lengths 1-7) -> Embedding "
            "12 x 8, transformer encoder (d 8, 2 heads, ff 16; the text's pad keys hidden); a per-token duration head "
            "(1 unit), MSE on the padded durations (1-4, log(1 + target)), weight 0.1; the encodings repeated by the "
            "durations pin (the duration head as Predicted), a transformer encoder over the frames (keys past each "
            "row's made length hidden), a per-frame head (12 units), L1 on the audio's 12 Mel bands (each recording "
            "as many frames as its durations sum to, padded to the batch's longest), the mean over the real frames; "
            "Adam clip; 20 steps";
        spec["speech_parts"] = {{"data_seed", 0},
                                {"text", {{"ids", 12}, {"steps", 7}}},
                                {"durations_top", 4},
                                {"audio", {{"bins", 12}, {"scale", 1.0}, {"noise", 0.3}}}};
        spec["losses"] = json::array({{{"name", "audio"}, {"weight", 1.0}}, {{"name", "durations"}, {"weight", 0.1}}});
    } else if (name == kVoiceModel) {
        spec["summary"] =
            "a voice model with Conv1D blocks on a paired speech Data Loader's named pins: text (pad 0, lengths 1-5) -> "
            "Embedding 64 x 8 plus the speaker's Embedding 3 x 8; a transformer encoder (d 8, 2 heads, ff 16) and a "
            "block (Conv1D 8 k3 same, ReLU, Conv1D 8 k3 same, Add, Layer Norm) on the characters; the aligner on a "
            "means head (12 units) and the audio's 12 Mel bands finds each character's frames; the means repeated by "
            "them, MSE on the audio; the characters repeated by them, a second encoder and a block of kernel 5, a "
            "per-frame head (12 units), L1 on the audio; Conv1D 6 k3 same, ReLU, Layer Norm and a per-token duration "
            "head, MSE on the found durations (log(1 + target)), weight 0.1; every loss the mean over its real "
            "elements; SGD momentum; 6 steps";
        spec["rows"] = 24;
        spec["steps"] = 6;
        spec["speech_parts"] = {{"data_seed", 0},
                                {"text", {{"ids", 12}, {"steps", 5}}},
                                {"speakers", 3},
                                {"durations_top", 3},
                                {"audio", {{"bins", 12}, {"scale", 1.0}, {"noise", 0.3}}},
                                {"aligner", true},
                                {"score_bound", kAlignmentScoreBound},
                                {"held_rows", true}};
        spec["losses"] = json::array({{{"name", "audio"}, {"weight", 1.0}},
                                      {{"name", "prior"}, {"weight", 1.0}},
                                      {{"name", "aligned_durations"}, {"weight", 0.1}}});
    } else if (name == kPitchModel) {
        spec["summary"] =
            "the recordings' pitch on a paired speech Data Loader's named pins: the speech_aligner model (text of 1-5 "
            "characters -> Embedding 64 x 8, a means head, the aligner on 4 Mel bands, a duration head) with a "
            "Duration Average: each character's mean of the pitch part over its voiced frames, 0 without one, through "
            "Conv1D 8 k3 same onto the embeddings the decoder repeats, and the target of a per-token pitch head, MSE, "
            "weight 0.1; the other three losses weight 1; every loss the mean over its real elements; SGD momentum; 20 "
            "steps";
        spec["speech_parts"] = {{"data_seed", 0},
                                {"text", {{"ids", 12}, {"steps", 5}}},
                                {"durations_top", 3},
                                {"audio", {{"bins", 4}, {"scale", 3.0}, {"noise", 0.3}}},
                                {"pitch", {{"voiced", 0.6}, {"scale", 1.0}}},
                                {"aligner", true},
                                {"score_bound", kAlignmentScoreBound},
                                {"held_rows", true}};
        spec["losses"] = json::array({{{"name", "audio"}, {"weight", 1.0}},
                                      {{"name", "prior"}, {"weight", 1.0}},
                                      {{"name", "aligned_durations"}, {"weight", 1.0}},
                                      {{"name", "average_pitch"}, {"weight", 0.1}}});
    } else if (name == kSoftmaxPairsModel || name == kSigmoidPairsModel) {
        const bool sigmoid = name == kSigmoidPairsModel;
        spec["summary"] =
            "two encoders that learn matching pairs on a paired speech Data Loader's named pins: text (pad 0, lengths "
            "1-5) -> Embedding 24 x 8 -> GRU 8 over each row's own characters -> Dense 6; the recording's 12 Mel bands "
            "-> GRU 8 over its own frames -> Dense 6; Paired Embeddings (" +
            std::string(sigmoid ? "Sigmoid, from a scale of 99 and a bias of -100: the scale is held at 100"
                                : "Softmax, from a scale of 14.29") +
            ") -> Matching Pairs Loss, the rows with the same text left out; AdamW, weight decay 0.01 on every weight but "
            "the layer's own; batches of 8, texts that repeat in the first and in the last ones, the last of " +
            std::string(sigmoid ? "3 rows" : "1 row") + "; 20 steps";
        spec["task"] = "matching_pairs";
        spec["batch_size"] = 8;
        spec["rows"] = 19 * 8 + (sigmoid ? 3 : 1);
        // In the first batches and in the last ones: the Sigmoid model's bias keeps
        // every wrong pair far below 0 at first, and one more costs nothing there.
        json repeated = json::array({{3, 0}, {6, 0}, {21, 17}, {131, 128}, {140, 136}, {147, 144}});
        if (sigmoid) repeated.push_back({154, 152});
        // The limits of the models beside these, held on the CPU, CUDA and
        // OpenCL (GTX 1050 Ti) when they were written. The first step: at most
        // 2e-6 in the Softmax model and 8e-6 in the Sigmoid model, whose numbers
        // reach 100 (that is two float32 steps of the number it is on, -42.06).
        // The 20 steps: at most 0.003 (Softmax) and 0.008 (Sigmoid) of the 1e-4
        // below. PyTorch's own run moves by 0.09 of it when its start is moved by
        // rounding, and a decayed scale by more than ten times it.
        spec["step_one"] = {{"tolerance", 1e-5}, {"gradient_tolerance", 1e-4}};
        spec["speech_parts"] = {{"data_seed", 0},
                                {"text", {{"ids", 12}, {"steps", 5}}},
                                {"repeated_texts", repeated},
                                {"durations_top", 2},
                                {"audio", {{"bins", 12}, {"scale", 1.0}, {"noise", 0.3}}},
                                {"pairs", {{"form", sigmoid ? "sigmoid" : "softmax"}, {"steps_at_100", sigmoid ? 10 : 0}}},
                                {"held_rows", true}};
        spec["losses"] = json::array({{{"name", "text"}, {"weight", 1.0}}});
    } else {
        spec["summary"] =
            "a Monotonic Alignment on a paired speech Data Loader's named pins: text (pad 0, lengths 1-5) -> "
            "Embedding 64 x 8 -> a per-token means head (4 units); the aligner on the means and the audio's 4 Mel "
            "bands (each recording as many frames as hidden durations 1-3 sum to, padded to the batch's longest) "
            "finds each character's frames; the means repeated by them, MSE on the audio; the embeddings repeated by "
            "them (a per-token duration head as Predicted), a per-frame head (4 units), L1 on the audio; MSE of the "
            "duration head on the found durations (log(1 + target)); every loss the mean over its real elements, "
            "weight 1; Adam clip; 20 steps";
        spec["speech_parts"] = {{"data_seed", 10},
                                {"text", {{"ids", 12}, {"steps", 5}}},
                                {"durations_top", 3},
                                {"audio", {{"bins", 4}, {"scale", 3.0}, {"noise", 0.3}}},
                                {"aligner", true},
                                {"score_bound", kAlignmentScoreBound}};
        spec["losses"] = json::array({{{"name", "audio"}, {"weight", 1.0}},
                                      {{"name", "prior"}, {"weight", 1.0}},
                                      {{"name", "aligned_durations"}, {"weight", 1.0}}});
    }
    return spec;
}

// The export of a graph on named pins against the committed one, and the
// generator's check of it against torch's own model.
void CheckNamedExport(const json& fixture, const std::string& name,
                      const cyxwiz::test::paired_graph::Graph& graph) {
    std::cout << name << ": the export of a graph on named pins\n";
    const auto exported = NamedInputsExport(graph);
    const std::string committed = ReadText(FixtureDir() / (name + ".py"));
    Check(!committed.empty(), name + ": the committed export is readable");
    Check(exported.code == committed,
          name + ": the Engine's PyTorch export is the committed one (if the export changed: "
                 "test_oracle_train --write-exports, then the generator)");
    const auto it = std::find_if(fixture.at("models").begin(), fixture.at("models").end(),
                                 [&](const json& c) { return c.at("name") == name; });
    Check(it != fixture.at("models").end(), name + ": the fixture has it");
    if (it == fixture.at("models").end()) return;
    Check(it->at("export_sha256") == Sha256Text(committed), name + ": the fixture was made from the committed export");
    const json& reference = it->at("reference");
    const double tolerance = reference.at("tolerance").get<double>();
    // The speech-parts models record no loss here: their masked losses are
    // held by the training trajectory (step one within 1e-5), so the message
    // names only what this check compares.
    const bool loss_recorded = reference.contains("loss_max_abs");
    // A model that gives sound: a gradient's distance over its parameter's
    // largest value.
    const bool relative = reference.contains("gradient_tolerance");
    Check(tolerance <= 1e-5 && reference.at("output_max_abs").get<double>() <= tolerance &&
              (relative ? reference.at("gradient_max_relative").get<double>() <=
                              (std::min)(1e-4, reference.at("gradient_tolerance").get<double>())
                        : reference.at("gradient_max_abs").get<double>() <= tolerance) &&
              (!loss_recorded || reference.at("loss_max_abs").get<double>() <= tolerance),
          name + (loss_recorded ? ": the export's output, gradients and loss are torch's own model's within "
                                : ": the export's output and gradients are torch's own model's within ") +
              std::to_string(tolerance) + (relative ? " (the gradients within 0.0001 of their largest)" : ""));
}

int WriteExports(const fs::path& dir) {
    fs::create_directories(dir);
    for (const ZooModel& model : Zoo()) {
        const auto exported = Export(model);
        std::ofstream(dir / (model.name + ".py"), std::ios::binary) << exported.code;
        std::ofstream(dir / (model.name + ".json"), std::ios::binary) << Spec(model, exported).dump(2) << "\n";
        std::cout << "wrote " << (dir / (model.name + ".py")).string() << "\n";
    }
    const auto named = NamedInputsGraph();
    const auto exported = NamedInputsExport(named);
    const std::string name = kNamedInputsModel;
    std::ofstream(dir / (name + ".py"), std::ios::binary) << exported.code;
    std::ofstream(dir / (name + ".json"), std::ios::binary) << NamedInputsSpec(named, exported).dump(2) << "\n";
    std::cout << "wrote " << (dir / (name + ".py")).string() << "\n";
    const auto two = TwoHeadsGraph();
    const auto two_exported = NamedInputsExport(two);
    const std::string two_name = kTwoHeadsModel;
    std::ofstream(dir / (two_name + ".py"), std::ios::binary) << two_exported.code;
    std::ofstream(dir / (two_name + ".json"), std::ios::binary) << TwoHeadsSpec(two, two_exported).dump(2) << "\n";
    std::cout << "wrote " << (dir / (two_name + ".py")).string() << "\n";
    const auto write_speech = [&dir](const std::string& speech_name, const cyxwiz::test::paired_graph::Graph& graph) {
        const auto speech_exported = NamedInputsExport(graph);
        std::ofstream(dir / (speech_name + ".py"), std::ios::binary) << speech_exported.code;
        std::ofstream(dir / (speech_name + ".json"), std::ios::binary)
            << SpeechPartsSpec(speech_name, graph, speech_exported).dump(2) << "\n";
        std::cout << "wrote " << (dir / (speech_name + ".py")).string() << "\n";
    };
    write_speech(kLengthRegulatorModel, LengthRegulatorGraph());
    write_speech(kAlignerModel, AlignerTrainingGraph());
    write_speech(kVoiceModel, VoiceTrainingGraph());
    write_speech(kPitchModel, PitchTrainingGraph());
    InstallPairsRecordings();
    for (const char* pairs : {kSoftmaxPairsModel, kSigmoidPairsModel}) write_speech(pairs, PairsTrainingGraph(pairs));
    InstallNoiseRemovalRecordings();
    const auto noisy = NoiseRemovalTrainingGraph();
    const auto noisy_exported = NamedInputsExport(noisy);
    const std::string noisy_name = kNoiseRemovalModel;
    std::ofstream(dir / (noisy_name + ".py"), std::ios::binary) << noisy_exported.code;
    std::ofstream(dir / (noisy_name + ".json"), std::ios::binary)
        << NoiseRemovalSpec(noisy, noisy_exported).dump(2) << "\n";
    std::cout << "wrote " << (dir / (noisy_name + ".py")).string() << "\n";
    return 0;
}

// ------------------------------------------------------------ the Engine --

std::shared_ptr<arrow::Array> FloatColumn(const std::vector<float>& values) {
    arrow::FloatBuilder builder;
    (void)builder.AppendValues(values);
    std::shared_ptr<arrow::Array> array;
    (void)builder.Finish(&array);
    return array;
}

std::shared_ptr<arrow::Array> IntColumn(const std::vector<int64_t>& values) {
    arrow::Int64Builder builder;
    (void)builder.AppendValues(values);
    std::shared_ptr<arrow::Array> array;
    (void)builder.Finish(&array);
    return array;
}

// The fixture's rows as a table: one float column per input value, then "label"
// where the rows have one.
std::shared_ptr<cyxwiz::ArrowDataset> Rows(const json& c) {
    const auto x = c.at("x").at("values").get<std::vector<float>>();
    const size_t rows = c.at("rows").get<size_t>();
    const size_t width = x.size() / rows;
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    for (size_t f = 0; f < width; ++f) {
        std::vector<float> column(rows);
        for (size_t r = 0; r < rows; ++r) column[r] = x[r * width + f];
        // A padded token table's columns are the Text Tokenizer's
        const bool tokens = c.value("token_padding", false);
        fields.push_back(arrow::field((tokens ? "tok_" : "x") + std::to_string(f), arrow::float32()));
        columns.push_back(FloatColumn(column));
    }
    if (c.at("task") == "classification") {
        fields.push_back(arrow::field("label", arrow::int64()));
        columns.push_back(IntColumn(c.at("y").get<std::vector<int64_t>>()));
    } else if (c.contains("y")) {
        const bool windows = c.value("window_rows", false);
        fields.push_back(arrow::field(windows ? "y" : "label", arrow::float32()));
        columns.push_back(FloatColumn(c.at("y").get<std::vector<float>>()));
        if (windows) {  // every row the split gave to Train
            arrow::Int8Builder parts;
            std::shared_ptr<arrow::Array> train;
            (void)parts.AppendValues(std::vector<int8_t>(rows, 0));
            (void)parts.Finish(&train);
            fields.push_back(arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8()));
            columns.push_back(train);
        }
    }
    auto table = arrow::Table::Make(arrow::schema(fields), columns, static_cast<int64_t>(rows));
    return std::make_shared<cyxwiz::ArrowDataset>(std::move(table), "oracle_train");
}

// A token-tagging fixture's rows as the sequence batcher's samples: each row's
// tokens up to its first padded position (label -100), in order, unshuffled.
std::unique_ptr<cyxwiz::IBatcher> TokenRows(const json& c, int batch_size) {
    const auto x = c.at("x").at("values").get<std::vector<float>>();
    const auto y = c.at("y").get<std::vector<std::vector<int64_t>>>();
    const size_t width = x.size() / y.size();
    std::vector<cyxwiz::SequenceSample> samples;
    for (size_t r = 0; r < y.size(); ++r) {
        cyxwiz::SequenceSample sample;
        for (size_t t = 0; t < width && y[r][t] != -100; ++t) {
            sample.word_ids.push_back(static_cast<int64_t>(x[r * width + t]));
            sample.tag_ids.push_back(y[r][t]);
        }
        samples.push_back(std::move(sample));
    }
    cyxwiz::SequenceBatcherConfig batcher;
    batcher.batch_size = static_cast<size_t>(batch_size);
    batcher.max_sequence_length = width;
    batcher.shuffle = false;
    batcher.word_pad_id = 0;
    batcher.tag_ignore_index = -100;
    return std::make_unique<cyxwiz::SequenceBatcher>(std::move(samples), batcher);
}

// A named-parts fixture's rows as the recordings batcher hands them out
// (recordings_batcher.cpp): the text Int64 [B, steps] padded with 0 and its
// lengths, the speaker Int64 [B], the durations Int32 [B, steps] padded with
// 0 and the text's lengths; in order, Train only. Every batch keeps the
// fixture's width (the recordings batcher pads to the batch's longest row; the
// encoder and the loss read the same real tokens either way, and the output
// keeps torch's shape).
class NamedPartsBatches final : public cyxwiz::IBatcher {
public:
    NamedPartsBatches(const json& c, size_t batch_size)
        : text_(c.at("parts").at(cyxwiz::kSpeechTextField).at("values").get<std::vector<float>>()),
          speaker_(c.at("parts").at(cyxwiz::kSpeechSpeakerField).at("values").get<std::vector<float>>()),
          durations_(c.at("target").at("values").at("values").get<std::vector<float>>()),
          lengths_(c.at("target").at("lengths").get<std::vector<int32_t>>()),
          batch_size_(batch_size),
          steps_(lengths_.empty() ? 0 : text_.size() / lengths_.size()) {}

    cyxwiz::Batch GetNextBatch() override {
        const size_t first = next_ * batch_size_;
        if (first >= lengths_.size()) {
            ended_ = true;
            return cyxwiz::Batch{};
        }
        ++next_;
        const size_t n = (std::min)(batch_size_, lengths_.size() - first);
        std::vector<int64_t> text(n * steps_), speaker(n);
        std::vector<int32_t> durations(n * steps_);
        const std::vector<int32_t> lengths(lengths_.begin() + first, lengths_.begin() + first + n);
        for (size_t i = 0; i < n * steps_; ++i) {
            text[i] = static_cast<int64_t>(text_[first * steps_ + i]);
            durations[i] = static_cast<int32_t>(durations_[first * steps_ + i]);
        }
        for (size_t r = 0; r < n; ++r) speaker[r] = static_cast<int64_t>(speaker_[first + r]);
        const cyxwiz::Tensor row_lengths(std::vector<size_t>{n}, lengths.data(), cyxwiz::DataType::Int32);
        cyxwiz::Batch batch;
        batch.fields = {
            {cyxwiz::kSpeechTextField, cyxwiz::Tensor(std::vector<size_t>{n, steps_}, text.data(), cyxwiz::DataType::Int64),
             row_lengths},
            {cyxwiz::kSpeechSpeakerField, cyxwiz::Tensor(std::vector<size_t>{n}, speaker.data(), cyxwiz::DataType::Int64),
             cyxwiz::Tensor()},
            {cyxwiz::kSpeechDurationsField,
             cyxwiz::Tensor(std::vector<size_t>{n, steps_}, durations.data(), cyxwiz::DataType::Int32), row_lengths}};
        for (size_t r = 0; r < n; ++r) batch.row_ids.push_back(static_cast<int64_t>(first + r));
        batch.size = n;
        batch.last = first + n == lengths_.size();
        return batch;
    }
    void Reset() override {
        next_ = 0;
        ended_ = false;
    }
    bool IsEpochComplete() const override { return ended_; }
    size_t GetNumBatches() const override { return (lengths_.size() + batch_size_ - 1) / batch_size_; }
    size_t GetNumSamples() const override { return lengths_.size(); }
    bool HasPhase(cyxwiz::BatcherPhase phase) const override { return phase == cyxwiz::BatcherPhase::Train; }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}

private:
    std::vector<float> text_, speaker_, durations_;
    std::vector<int32_t> lengths_;
    size_t batch_size_ = 1;
    size_t steps_ = 0;
    size_t next_ = 0;
    bool ended_ = false;
};

// A speech-parts fixture's rows (speech_length_regulator, speech_aligner,
// speech_conv_voice, speech_pitch) as
// the recordings batcher hands them out: the text Int64 [B, steps] padded with 0
// and its lengths; the durations Int32 [B, steps] with the text's lengths,
// where the fixture has them; the audio's features Float32 [B, frames, bins]
// padded with 0 to the batch's longest recording (the recordings batcher's
// padding: a Length Regulator's frame count is that width) and each
// recording's frames; the pitch and voiced Float32 [B, frames, 1] on the same
// frames, where the fixture has them; in order, Train only.
class SpeechPartsBatches final : public cyxwiz::IBatcher {
public:
    SpeechPartsBatches(const json& c, size_t batch_size)
        : text_(c.at("speech_parts").at(cyxwiz::kSpeechTextField).at("values").get<std::vector<float>>()),
          audio_(c.at("speech_parts").at(cyxwiz::kSpeechAudioField).at("values").get<std::vector<float>>()),
          text_lengths_(c.at("part_lengths").at(cyxwiz::kSpeechTextField).get<std::vector<int32_t>>()),
          audio_lengths_(c.at("part_lengths").at(cyxwiz::kSpeechAudioField).get<std::vector<int32_t>>()),
          batch_size_(batch_size) {
        const auto& parts = c.at("speech_parts");
        if (parts.contains(cyxwiz::kSpeechDurationsField))
            durations_ = parts.at(cyxwiz::kSpeechDurationsField).at("values").get<std::vector<float>>();
        if (parts.contains(cyxwiz::kSpeechSpeakerField))
            speaker_ = parts.at(cyxwiz::kSpeechSpeakerField).at("values").get<std::vector<float>>();
        for (const char* part : {cyxwiz::kSpeechPitchField, cyxwiz::kSpeechVoicedField})
            if (parts.contains(part)) frame_parts_.emplace_back(part, parts.at(part).at("values").get<std::vector<float>>());
        const auto shape = parts.at(cyxwiz::kSpeechAudioField).at("shape").get<std::vector<size_t>>();
        steps_ = text_lengths_.empty() ? 0 : text_.size() / text_lengths_.size();
        frames_ = shape.size() == 3 ? shape[1] : 0;
        bins_ = shape.size() == 3 ? shape[2] : 0;
    }

    cyxwiz::Batch GetNextBatch() override {
        const size_t first = next_ * batch_size_;
        if (first >= text_lengths_.size()) {
            ended_ = true;
            return cyxwiz::Batch{};
        }
        ++next_;
        const size_t n = (std::min)(batch_size_, text_lengths_.size() - first);
        const std::vector<int32_t> lengths(text_lengths_.begin() + first, text_lengths_.begin() + first + n);
        const std::vector<int32_t> frames(audio_lengths_.begin() + first, audio_lengths_.begin() + first + n);
        const size_t width = static_cast<size_t>(*std::max_element(frames.begin(), frames.end()));
        std::vector<int64_t> text(n * steps_);
        std::vector<int32_t> durations(n * steps_);
        for (size_t i = 0; i < n * steps_; ++i) {
            text[i] = static_cast<int64_t>(text_[first * steps_ + i]);
            if (!durations_.empty()) durations[i] = static_cast<int32_t>(durations_[first * steps_ + i]);
        }
        std::vector<float> audio(n * width * bins_);
        for (size_t r = 0; r < n; ++r)
            for (size_t f = 0; f < width; ++f)
                for (size_t k = 0; k < bins_; ++k)
                    audio[(r * width + f) * bins_ + k] = audio_[((first + r) * frames_ + f) * bins_ + k];
        const cyxwiz::Tensor text_lengths(std::vector<size_t>{n}, lengths.data(), cyxwiz::DataType::Int32);
        cyxwiz::Batch batch;
        batch.fields.push_back(
            {cyxwiz::kSpeechTextField,
             cyxwiz::Tensor(std::vector<size_t>{n, steps_}, text.data(), cyxwiz::DataType::Int64), text_lengths});
        batch.fields.push_back({cyxwiz::kSpeechAudioField,
                                cyxwiz::Tensor(std::vector<size_t>{n, width, bins_}, audio.data(), cyxwiz::DataType::Float32),
                                cyxwiz::Tensor(std::vector<size_t>{n}, frames.data(), cyxwiz::DataType::Int32)});
        if (!speaker_.empty()) {
            std::vector<int64_t> speaker(n);
            for (size_t r = 0; r < n; ++r) speaker[r] = static_cast<int64_t>(speaker_[first + r]);
            batch.fields.push_back({cyxwiz::kSpeechSpeakerField,
                                    cyxwiz::Tensor(std::vector<size_t>{n}, speaker.data(), cyxwiz::DataType::Int64),
                                    cyxwiz::Tensor()});
        }
        if (!durations_.empty())
            batch.fields.push_back(
                {cyxwiz::kSpeechDurationsField,
                 cyxwiz::Tensor(std::vector<size_t>{n, steps_}, durations.data(), cyxwiz::DataType::Int32), text_lengths});
        for (const auto& [part, values] : frame_parts_) {
            std::vector<float> cut(n * width);
            for (size_t r = 0; r < n; ++r)
                std::copy_n(values.begin() + (first + r) * frames_, width, cut.begin() + r * width);
            batch.fields.push_back({part, cyxwiz::Tensor(std::vector<size_t>{n, width, 1}, cut.data(), cyxwiz::DataType::Float32),
                                    cyxwiz::Tensor(std::vector<size_t>{n}, frames.data(), cyxwiz::DataType::Int32)});
        }
        for (size_t r = 0; r < n; ++r) batch.row_ids.push_back(static_cast<int64_t>(first + r));
        batch.size = n;
        batch.last = first + n == text_lengths_.size();
        return batch;
    }
    void Reset() override {
        next_ = 0;
        ended_ = false;
    }
    bool IsEpochComplete() const override { return ended_; }
    size_t GetNumBatches() const override { return (text_lengths_.size() + batch_size_ - 1) / batch_size_; }
    size_t GetNumSamples() const override { return text_lengths_.size(); }
    bool HasPhase(cyxwiz::BatcherPhase phase) const override { return phase == cyxwiz::BatcherPhase::Train; }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}

private:
    std::vector<float> text_, audio_, durations_, speaker_;
    std::vector<std::pair<std::string, std::vector<float>>> frame_parts_;  // a value per frame: pitch, voiced
    std::vector<int32_t> text_lengths_, audio_lengths_;
    size_t batch_size_ = 1;
    size_t steps_ = 0, frames_ = 0, bins_ = 0;
    size_t next_ = 0;
    bool ended_ = false;
};

// The sound_parts fixture's batches (noise_removal), as the audio batcher hands
// them out: the noisy recordings' features [B, frames, bins], the noisy sounds
// and the clean ones [B, samples, 1], each padded with 0 to the batch's longest
// recording, with each one's own frames or samples; the recordings in order,
// from the first again after the last, for the fixture's steps; Train only.
class SoundPartsBatches final : public cyxwiz::IBatcher {
public:
    SoundPartsBatches(const json& c, size_t batch_size) : batch_size_(batch_size), steps_(c.at("steps").size()) {
        for (const char* name : {cyxwiz::kSpeechAudioField, cyxwiz::kSoundPart, cyxwiz::kCleanPart}) {
            const json& given = c.at("sound_parts").at(name);
            Part part{name, given.at("shape").back().get<size_t>(), given.at("values").get<std::vector<float>>(),
                      c.at("part_lengths").at(name).get<std::vector<int32_t>>(), {0}};
            for (const int32_t length : part.lengths)
                part.starts.push_back(part.starts.back() + static_cast<size_t>(length) * part.width);
            parts_.push_back(std::move(part));
        }
    }

    cyxwiz::Batch GetNextBatch() override {
        cyxwiz::Batch batch;
        if (next_ >= steps_) {
            ended_ = true;
            return batch;
        }
        const size_t recordings = parts_.front().lengths.size(), first = next_++ * batch_size_;
        for (const Part& part : parts_) {
            std::vector<int32_t> lengths;
            for (size_t r = 0; r < batch_size_; ++r) lengths.push_back(part.lengths[(first + r) % recordings]);
            const size_t longest = static_cast<size_t>(*std::max_element(lengths.begin(), lengths.end()));
            std::vector<float> values(batch_size_ * longest * part.width, 0.0f);
            for (size_t r = 0; r < batch_size_; ++r) {
                const size_t row = (first + r) % recordings;
                std::copy(part.values.begin() + part.starts[row], part.values.begin() + part.starts[row + 1],
                          values.begin() + r * longest * part.width);
            }
            batch.fields.push_back(
                {part.name,
                 cyxwiz::Tensor(std::vector<size_t>{batch_size_, longest, part.width}, values.data(),
                                cyxwiz::DataType::Float32),
                 cyxwiz::Tensor(std::vector<size_t>{batch_size_}, lengths.data(), cyxwiz::DataType::Int32)});
        }
        for (size_t r = 0; r < batch_size_; ++r) batch.row_ids.push_back(static_cast<int64_t>((first + r) % recordings));
        batch.size = batch_size_;
        batch.last = next_ == steps_;
        return batch;
    }
    void Reset() override {
        next_ = 0;
        ended_ = false;
    }
    bool IsEpochComplete() const override { return ended_; }
    size_t GetNumBatches() const override { return steps_; }
    size_t GetNumSamples() const override { return steps_ * batch_size_; }
    bool HasPhase(cyxwiz::BatcherPhase phase) const override { return phase == cyxwiz::BatcherPhase::Train; }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}

private:
    struct Part {
        std::string name;
        size_t width = 1;
        std::vector<float> values;      // the recordings one after another
        std::vector<int32_t> lengths;   // each one's frames or samples
        std::vector<size_t> starts;     // where each begins in `values`
    };
    std::vector<Part> parts_;
    size_t batch_size_ = 1, steps_ = 0, next_ = 0;
    bool ended_ = false;
};

// The batches of a fixture whose batches hold parts by name.
std::shared_ptr<cyxwiz::IBatcher> PartsBatches(const json& c, size_t batch_size) {
    if (c.contains("sound_parts")) return std::make_shared<SoundPartsBatches>(c, batch_size);
    return std::make_shared<SpeechPartsBatches>(c, batch_size);
}

std::vector<std::string> TagNames(const json& c) {
    std::vector<std::string> names;
    for (int k = 0; k < c.at("classes").get<int>(); ++k) names.push_back("tag" + std::to_string(k));
    return names;
}

std::unique_ptr<cyxwiz::TrainingExecutor> MakeExecutor(const cyxwiz::TrainingConfiguration& config, const json& c,
                                                       int batch_size) {
    if (c.contains("speech_parts") || c.contains("sound_parts")) {
        auto parts = PartsBatches(c, static_cast<size_t>(batch_size));
        return std::make_unique<cyxwiz::TrainingExecutor>(
            config, cyxwiz::RunBatchers::RolesFrom([parts](const cyxwiz::TrainingConfiguration&, int) {
                cyxwiz::RoleBatchers roles;
                roles.train = parts;
                return roles;
            }));
    }
    if (c.contains("parts")) {
        auto parts = std::make_shared<NamedPartsBatches>(c, static_cast<size_t>(batch_size));
        return std::make_unique<cyxwiz::TrainingExecutor>(
            config, cyxwiz::RunBatchers::RolesFrom([parts](const cyxwiz::TrainingConfiguration&, int) {
                cyxwiz::RoleBatchers roles;
                roles.train = parts;
                return roles;
            }));
    }
    if (c.at("task") == "token_classification")
        return std::make_unique<cyxwiz::TrainingExecutor>(config, cyxwiz::RunBatchers::Sequence(TokenRows(c, batch_size), TagNames(c)));
    return std::make_unique<cyxwiz::TrainingExecutor>(config, cyxwiz::RunBatchers::Table(Rows(c), c.contains("y") ? "label" : ""));
}

struct Trajectory {
    std::string status, reason, layout_problem;
    size_t steps = 0;   // steps compared
    size_t values = 0;  // values compared, over every step
    Difference worst;
};

// One epoch over the fixture's rows; after each step the running loss and
// every parameter against the fixture's step, and `each_step` (when given)
// with the model and the fixture's step.
using StepCheck = std::function<void(const cyxwiz::IExecutableModel&, const json& expected, const std::string& at)>;

Trajectory Train(const cyxwiz::TrainingConfiguration& config, const json& c, int batch_size, double atol,
                 double rtol, double noise_atol, bool print, const StepCheck& each_step = nullptr) {
    const json& steps = c.at("steps");
    cyxwiz::test::PinTrainingDevice();
    const auto made = MakeExecutor(config, c, batch_size);
    cyxwiz::TrainingExecutor& executor = *made;
    Trajectory out;
    std::map<std::string, std::vector<float>> noise;  // Engine key -> 1 where only noise moves the element
    bool noise_ready = false;
    executor.Train(1, batch_size, [&](int, int, int, float loss, float) {
        if (out.steps >= steps.size()) return;
        const json& expected = steps.at(out.steps);
        const std::string at = "step " + std::to_string(out.steps + 1);
        Difference here;
        Compare({loss}, {expected.at("running_loss").get<float>()}, atol, rtol, at + " running loss", here);
        if (cyxwiz::IExecutableModel* built = executor.GetExecutableModel()) {
            // CYXWIZ_ORACLE_TRAIN_KEYS=1: the model's parameter keys and the
            // matcher's slots, once (to see how the two name a layer).
            if (out.steps == 0 && std::getenv("CYXWIZ_ORACLE_TRAIN_KEYS")) {
                for (const auto& [key, tensor] : built->GetParameters())
                    std::cout << "      model key " << key << " " << cyxwiz::weight_match::ShapeText(tensor.Shape()) << "\n";
                for (const auto& slot : cyxwiz::WeightSlots(*built, executor.GetModuleProvenance()))
                    std::cout << "      slot " << slot.node_name << " prefix " << slot.key_prefix << "\n";
            }
            if (!noise_ready) {
                // A whole file for the matcher (it loads a layer only when
                // every tensor of it is there): the mask, zeros elsewhere.
                json full = json::object();
                const json none = json::object();
                const json& masked = c.contains("noise_mask") ? c.at("noise_mask") : none;
                for (const auto& [name, tensor] : expected.at("parameters").items()) {
                    if (masked.contains(name)) {
                        full[name] = masked.at(name);
                    } else {
                        full[name] = {{"shape", tensor.at("shape")},
                                      {"values", std::vector<float>(tensor.at("values").size(), 0.0f)}};
                    }
                }
                std::string ignored;
                noise = ExpectedInEngineLayout(full, *built, executor.GetModuleProvenance(), ignored);
                noise_ready = true;
            }
            if (each_step) each_step(*built, expected, at);
            std::string problem;
            const auto want =
                ExpectedInEngineLayout(expected.at("parameters"), *built, executor.GetModuleProvenance(), problem);
            if (!problem.empty() && out.layout_problem.empty()) out.layout_problem = problem;
            const auto have = built->GetParameters();
            for (const auto& [key, values] : want) {
                const auto it = have.find(key);
                if (it == have.end()) {
                    here.excess = 1e30;
                    here.where = at + ": the model has no " + key;
                    continue;
                }
                const float* data = it->second.ReadData<float>();
                // Elements no gradient reaches (an attention key bias, a bias
                // a BatchNorm takes the mean of): rounding noise, scaled up by
                // Adam / RMSprop, is all that moves them, on either side; they
                // are held to the fixture's absolute noise bound.
                const auto mask = noise.find(key);
                Compare(std::vector<float>(data, data + it->second.NumElements()), values, atol, rtol, at + " " + key,
                        here, mask == noise.end() ? nullptr : &mask->second, noise_atol);
                out.values += values.size();
            }
        }
        if (print)
            std::cout << "    " << at << ": loss " << loss << " (torch " << expected.at("running_loss").get<float>()
                      << "), worst " << here.excess << " tolerances at " << here.where << "\n";
        if (here.excess > out.worst.excess) out.worst = here;
        ++out.steps;
    });
    const auto metrics = executor.GetMetrics();
    out.status = metrics.terminal_status;
    out.reason = metrics.terminal_reason;
    return out;
}

// The compute path standard end to end, through the training executor: a
// model graph with a provider layer (the GRU) trained for the fixture's rows
// under each policy level.
//  - Strict + path, with the device's provider: the run completes and its
//    record says it kept to the expected path.
//  - Strict + path, providers turned off: where the registry of record expects
//    a shipped provider for the layer (CUDA), the run is refused before it
//    starts, in plain words; elsewhere it runs.
//  - Strict, providers turned off: the run completes and its record names the
//    deviation (with no call counts: a training recurrent layer asks no
//    provider when none serves its backward, so nothing is dispatched).
// The model's plain Adam and its Dense head are provider parts on CUDA too
// (the joint Adam step, shipped; the Dense chain, experimental): the refusal
// names the Adam step with the layer, and the record names all three.
// On a device whose expected path is ArrayFire (the CPU) all three complete
// on it. Where the expected provider is not in this build or on this machine
// the provider cases are not checked, and say so; CYXWIZ_EXPECT_PATH=registry
// makes that a failure.
void CheckComputePathEndToEnd(const cyxwiz::TrainingConfiguration& config, const json& c, int batch_size) {
    using cyxwiz::ExecutionPolicy;
    // The GRU layer as the compiled graph names it
    std::string layer = "GRU";
    std::string head = "Dense";
    for (const auto& compiled : config.layers) {
        if (compiled.type == NodeType::GRU) layer = compiled.name;
        if (compiled.type == NodeType::Dense) head = compiled.name;
    }
    const cyxwiz::test::RequestedTestDevice device = cyxwiz::test::TrainingTestDevice();
    const cyxwiz::DeclaredComputePath* expected =
        cyxwiz::FindDeclaredComputePath(cyxwiz::GpuOperationFamily::Recurrent, device.type);
    const bool provider_expected = expected && cyxwiz::ComputePathRunsOnProvider(*expected);
    const bool provider_required = provider_expected && expected->status == cyxwiz::ComputePathStatus::Shipped;
    const bool provider_here = !cyxwiz::NeuralProviderRegistry::Instance().ListServing({device.type, device.id}).empty();
    const char* expect_path = std::getenv("CYXWIZ_EXPECT_PATH");
    const bool registry_required = expect_path && std::string(expect_path) == "registry";
    std::cout << "compute path end to end: " << cyxwiz::ExecutionDeviceSelectionBackendName(device.type) << ", expected "
              << (expected ? cyxwiz::DeclaredComputePathName(*expected) : "arrayfire") << "\n";
    // The case checks the provider's path. The fixture's GRU (hidden 5) is
    // under the OpenCL provider's retention floor (hidden 16), where the
    // provider leaves the layer to ArrayFire by design and the record says
    // so with the floor's reason; the floor is lifted for the case, as the
    // provider parity tests do (a build without the OpenCL provider has no
    // floor).
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
    struct RetentionFloorLift {
        size_t previous = cyxwiz::OpenclProviderRetentionFloorHidden();
        RetentionFloorLift() { cyxwiz::SetOpenclProviderRetentionFloorForTesting(0); }
        ~RetentionFloorLift() { cyxwiz::SetOpenclProviderRetentionFloorForTesting(previous); }
    } floor_lift;
#endif

    // One epoch over the fixture's rows under `policy`; the run's last metrics
    const auto run = [&](ExecutionPolicy policy, bool providers_off) {
        cyxwiz::test::PinTrainingDevice();
        cyxwiz::ClearSessionExecutionPolicy();
        cyxwiz::SetSessionExecutionPolicy(policy);
        cyxwiz::SetNeuralProvidersDisabledForTesting(providers_off);
        cyxwiz::TrainingMetrics metrics;
        try {
            const auto made = MakeExecutor(config, c, batch_size);
            made->Train(1, batch_size, [](int, int, int, float, float) {});
            metrics = made->GetMetrics();
        } catch (const std::exception& e) {
            metrics.terminal_status = "failed";
            metrics.terminal_reason = e.what();
        }
        cyxwiz::SetNeuralProvidersDisabledForTesting(false);
        cyxwiz::test::PinTrainingDevice();  // back to the test's Strict policy
        return metrics;
    };
    const std::string off = "Neural providers turned off. Unset CYXWIZ_DISABLE_NEURAL_PROVIDERS and start again to use them.";

    // Shipped or experimental: a build without the provider (OpenCL's is not
    // released) cannot keep to its path, and says so in the record.
    if (provider_expected && !provider_here) {
        const cyxwiz::NeuralProviderAbsence absence =
            cyxwiz::WhyNoNeuralProviderServes({device.type, device.id}, cyxwiz::NeuralOp::GruForward);
        Check(!registry_required, std::string("CYXWIZ_EXPECT_PATH=registry, but the provider the registry of record "
                                              "expects for this device is absent: ") + absence.Sentence());
        std::cout << "    with the provider: not checked, " << expected->provider_id << " cannot be asked here ("
                  << absence.Sentence() << ")\n";
    } else {
        const cyxwiz::TrainingMetrics with = run(ExecutionPolicy::StrictPath, false);
        std::cout << "    Strict + path: " << with.terminal_status << "; " << with.compute_path << "\n";
        Check(with.terminal_status == "completed",
              "Strict + path with the device's provider: the run completes (" + with.terminal_reason + ")");
        Check(!with.compute_path_off_expected && with.compute_path.find("Compute path as expected on ") == 0,
              "and its record says it kept to the expected path: " + with.compute_path);
        if (provider_required)
            Check(with.compute_path.find(" on the NVIDIA provider.") != std::string::npos &&
                      with.compute_path.find(layer) != std::string::npos,
                  "naming the layer on its provider: " + with.compute_path);
    }

    const cyxwiz::TrainingMetrics refused = run(ExecutionPolicy::StrictPath, true);
    std::cout << "    Strict + path, providers off: " << refused.terminal_status << "; " << refused.terminal_reason << "\n";
    if (provider_required) {
        Check(refused.terminal_status == "failed" &&
                  refused.terminal_reason ==
                      "The run was refused before it started (policy Strict + path): The recurrent layer " + layer +
                          " and the Adam step should run on the NVIDIA provider on CUDA, but would run on ArrayFire: " +
                          off,
              "Strict + path with providers off is refused before it starts, in plain words: " + refused.terminal_reason);
        Check(refused.current_epoch == 0 && refused.loss_history.empty(), "and trains nothing");
    } else {
        Check(refused.terminal_status == "completed",
              "where no shipped provider is expected, Strict + path runs with providers off (" + refused.terminal_reason + ")");
    }

    const cyxwiz::TrainingMetrics strict = run(ExecutionPolicy::Strict, true);
    std::cout << "    Strict, providers off: " << strict.terminal_status << "; " << strict.compute_path << "\n";
    Check(strict.terminal_status == "completed", "Strict with providers off runs (" + strict.terminal_reason + ")");
    if (provider_required) {
        Check(strict.compute_path_off_expected &&
                  strict.compute_path ==
                      "Compute path off the expected path on CUDA (3 of 3 provider parts): " + layer +
                          ": expected the NVIDIA provider, planned ArrayFire, ran ArrayFire: " + off + " " + head +
                          ": expected the NVIDIA provider (experimental), planned ArrayFire, ran ArrayFire: " + off +
                          " Adam: expected the NVIDIA provider, planned ArrayFire, ran ArrayFire (0 provider calls, "
                          "not served): " + off,
              "and its record names the deviation: " + strict.compute_path);
    } else if (!provider_expected) {
        Check(!strict.compute_path_off_expected, "on its expected ArrayFire path: " + strict.compute_path);
    }
}

// Take the snapshot inside the first batch callback, before later samples
// accumulate. Loss and metrics have timings but no timed stage events.
StepCheck ProfileFirstBatch(const char* run) {
    return [run](const cyxwiz::IExecutableModel&, const json&, const std::string& at) {
        if (at != "step 1") return;
        const auto trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
        json stages = json::object();
        for (const auto& entry : trace.stage_timings) stages[entry.stage] = entry.total_ms;
        Check(stages.contains("Forward") && stages.contains("Backward") && stages.contains("UpdateParameters"),
              "first batch has stage timings");
        std::cout << "First batch " << run << " ms " << stages.dump() << std::endl;
    };
}

void RunModel(const ZooModel& model, const json& c, const json& tolerance, bool profile = false) {
    std::cout << model.name << ": " << model.summary << "\n";
    const auto exported = Export(model);
    const fs::path committed = FixtureDir() / (model.name + ".py");
    const std::string committed_text = ReadText(committed);
    Check(!committed_text.empty(), model.name + ": the committed export is readable (" + committed.string() + ")");
    Check(exported.code == committed_text,
          model.name + ": the Engine's PyTorch export is the committed one (if the export changed: "
                       "test_oracle_train --write-exports, then the generator)");
    Check(c.at("export_sha256") == Sha256Text(committed_text),
          model.name + ": the fixture was made from the committed export");

    // Parameter nodes take the export's module names: the state-dict's keys.
    const cyxwiz::test::TrainGraph named = cyxwiz::test::NamedAfterModules(model, exported);

    cyxwiz::GraphCompiler compiler;
    cyxwiz::TrainingConfiguration config = compiler.Compile(named.nodes, named.links, true);
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error) std::cout << "    compile: " << issue.message << "\n";
    Check(config.is_valid, model.name + ": the graph compiles");
    if (!config.is_valid) return;
    for (const auto& layer : config.layers) {
        std::cout << "    layer " << layer.name << ": " << cyxwiz::weight_match::ShapeText(layer.input_shape) << " -> "
                  << cyxwiz::weight_match::ShapeText(layer.output_shape);
        for (const char* key : {"input_size", "hidden_size", "units"})
            if (const auto it = layer.parameters.find(key); it != layer.parameters.end())
                std::cout << " " << key << "=" << it->second;
        std::cout << "\n";
    }

    const fs::path work = fs::temp_directory_path() / ("cyxwiz_oracle_train_" + model.name);
    fs::remove_all(work);
    fs::create_directories(work);
    config.dataset_name = "oracle_train";
    config.batch_size = model.batch_size;
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    config.shuffle = false;
    config.num_workers = 0;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.log_interval = 1;
    config.checkpoint_dir = (work / "checkpoints").string();
    config.initialize_from_weights_file = (FixtureDir() / c.at("init_weights").get<std::string>()).string();
    ApplyTokenContract(model, config);

    const double atol = tolerance.at("atol").get<double>();
    const double rtol = tolerance.at("rtol").get<double>();
    const double noise_atol = tolerance.at("noise_atol").get<double>();
    const Trajectory run = Train(config, c, model.batch_size, atol, rtol, noise_atol, true,
                                  profile ? ProfileFirstBatch("reference") : StepCheck{});
    const size_t steps = c.at("steps").size();
    Check(run.status == "completed", model.name + ": the run completes (" + run.status + ": " + run.reason + ")");
    Check(run.layout_problem.empty(), model.name + ": every layer takes the fixture's values: " + run.layout_problem);
    Check(run.steps == steps && run.values > 0,
          model.name + ": " + std::to_string(run.steps) + " of " + std::to_string(steps) + " steps compared, " +
              std::to_string(run.values) + " values");
    Check(run.worst.excess <= 1.0, model.name + ": every step within tolerance (worst " +
                                       std::to_string(run.worst.excess) + " tolerances, " +
                                       std::to_string(run.worst.abs) + " at " + run.worst.where + ")");

    // The comparison can fail: the same run with the learning rate x 1.1
    // must miss by more than ten tolerances.
    cyxwiz::TrainingConfiguration mutated = config;
    mutated.learning_rate *= 1.1f;
    const Trajectory miss = Train(mutated, c, model.batch_size, atol, rtol, noise_atol, false,
                                   profile ? ProfileFirstBatch("control") : StepCheck{});
    Check(miss.worst.excess > 10.0, model.name + ": learning rate x 1.1 misses (" +
                                        std::to_string(miss.worst.excess) + " tolerances at " + miss.worst.where + ")");
    // The model with a provider layer also runs the compute path standard end to end
    if (model.name == "gru_regressor") CheckComputePathEndToEnd(config, c, model.batch_size);
    fs::remove_all(work);
}

// The named-pins model's first step, from the fixture's starting weights,
// through the step's own functions (TrainingPassBatches, ForwardStep,
// StepLossForward, BackwardStep): the output, the masked loss and every
// parameter's gradient, before clipping and the optimizer, within the
// reference's tolerance (1e-5).
void CheckNamedInputsStepOne(const cyxwiz::TrainingConfiguration& config, const json& c) {
    const std::string name = kNamedInputsModel;
    cyxwiz::test::PinTrainingDevice();
    cyxwiz::BuiltExecutableModel built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok() && built.loss != nullptr, name + ": the model builds (" + built.error_message + ")");
    if (!built.ok() || !built.loss) return;
    cyxwiz::weight_match::Report report;
    std::string error;
    const bool started = cyxwiz::StartFromWeightsFile(FixtureDir() / c.at("init_weights").get<std::string>(),
                                                      *built.model, built.module_provenance, report, error);
    Check(started && report.fresh == 0, name + ": every layer starts from the fixture's weights (" + error +
                                            report.Summary() + ")");
    if (!started) return;
    built.model->SetTraining(true);
    NamedPartsBatches batcher(c, static_cast<size_t>(config.batch_size));
    cyxwiz::TrainingPassBatches batches(batcher, config);
    cyxwiz::TrainingStepInput step;
    Check(batches.Next(step) && step.target_lengths != nullptr,
          name + ": the first batch, its durations target with the text's lengths");
    if (!step.batch || !step.target_lengths) return;

    const json& expected = c.at("step_one");
    const double tolerance = c.at("reference").at("tolerance").get<double>();
    const auto values = [](const cyxwiz::Tensor& tensor) {
        const float* data = tensor.ReadData<float>();
        return std::vector<float>(data, data + tensor.NumElements());
    };
    Difference worst;
    const cyxwiz::Tensor output = cyxwiz::ForwardStep(*built.model, config, step);
    Check(output.Shape() == expected.at("output").at("shape").get<std::vector<size_t>>(),
          name + ": step one's output has torch's shape (" + cyxwiz::weight_match::ShapeText(output.Shape()) + ")");
    Compare(values(output), expected.at("output").at("values").get<std::vector<float>>(), tolerance, 0.0,
            "step one output", worst);
    const cyxwiz::Tensor loss = cyxwiz::StepLossForward(*built.loss, output, step);
    Compare(values(loss), {expected.at("loss").get<float>()}, tolerance, 0.0, "step one loss", worst);
    cyxwiz::BackwardStep(*built.model, *built.loss, output, step);
    std::string problem;
    const auto want = ExpectedInEngineLayout(expected.at("gradients"), *built.model, built.module_provenance, problem);
    const auto have = built.model->GetGradients();
    size_t compared = 0;
    for (const auto& [key, wanted] : want) {
        const auto it = have.find(key);
        if (it == have.end()) {
            worst.excess = 1e30;
            worst.where = "step one: the model has no gradient " + key;
            continue;
        }
        Compare(values(it->second), wanted, tolerance, 0.0, "step one gradient " + key, worst);
        ++compared;
    }
    Check(problem.empty() && compared == have.size() && compared > 0,
          name + ": every parameter's gradient compared (" + std::to_string(compared) + " of " +
              std::to_string(have.size()) + ") " + problem);
    Check(worst.excess <= 1.0, name + ": step one's output, masked loss and gradients are torch's within " +
                                   std::to_string(tolerance) + " (worst " + std::to_string(worst.abs) + " at " +
                                   worst.where + ")");
}

// The two-heads model's first step (TOFIX251 251.15) from the fixture's
// starting weights, through the objective the run trains with (RunObjective,
// ObjectivePass): both outputs, each loss and every parameter's gradient of
// the weighted backward, before clipping and the optimizer, within the
// reference's tolerance (1e-5).
void CheckTwoHeadsStepOne(const cyxwiz::TrainingConfiguration& config, const json& c) {
    const std::string name = kTwoHeadsModel;
    cyxwiz::test::PinTrainingDevice();
    cyxwiz::BuiltExecutableModel built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok() && built.loss != nullptr, name + ": the model builds (" + built.error_message + ")");
    if (!built.ok() || !built.loss) return;
    cyxwiz::weight_match::Report report;
    std::string error;
    const bool started = cyxwiz::StartFromWeightsFile(FixtureDir() / c.at("init_weights").get<std::string>(),
                                                      *built.model, built.module_provenance, report, error);
    Check(started && report.fresh == 0, name + ": every layer starts from the fixture's weights (" + error +
                                            report.Summary() + ")");
    if (!started) return;
    built.model->SetTraining(true);
    NamedPartsBatches batcher(c, static_cast<size_t>(config.batch_size));
    cyxwiz::TrainingPassBatches batches(batcher, config);
    cyxwiz::TrainingStepInput step;
    Check(batches.Next(step) && step.target_lengths != nullptr && step.more_targets.size() == 1,
          name + ": the first batch, its durations target with the text's lengths and the speaker target");
    if (!step.batch || !step.target_lengths || step.more_targets.size() != 1) return;

    const json& expected = c.at("step_one");
    const double tolerance = c.at("reference").at("tolerance").get<double>();
    const auto values = [](const cyxwiz::Tensor& tensor) {
        const float* data = tensor.ReadData<float>();
        return std::vector<float>(data, data + tensor.NumElements());
    };
    Difference worst;
    const cyxwiz::RunObjective objective(config, *built.loss, nullptr);
    const cyxwiz::Tensor output = cyxwiz::ForwardStep(*built.model, config, step);
    const std::vector<cyxwiz::Tensor> predictions = objective.Predictions(*built.model, output);
    Check(objective.Count() == 2 && predictions.size() == 2, name + ": two losses, a prediction each");
    if (predictions.size() != 2) return;
    for (size_t i = 0; i < predictions.size(); ++i) {
        const json& want = expected.at("outputs").at(i);
        Check(predictions[i].Shape() == want.at("shape").get<std::vector<size_t>>(),
              name + ": step one's output " + std::to_string(i + 1) + " has torch's shape (" +
                  cyxwiz::weight_match::ShapeText(predictions[i].Shape()) + ")");
        Compare(values(predictions[i]), want.at("values").get<std::vector<float>>(), tolerance, 0.0,
                "step one output " + std::to_string(i + 1), worst);
    }
    cyxwiz::ObjectivePass pass(objective, {}, false);
    const std::vector<cyxwiz::Tensor> losses = pass.Forward(predictions, step);
    for (size_t i = 0; i < losses.size(); ++i)
        Compare(values(losses[i]), {expected.at("losses").at(i).get<float>()}, tolerance, 0.0,
                "step one loss " + std::to_string(i + 1), worst);
    objective.Backward(*built.model, predictions, step);
    std::string problem;
    const auto want = ExpectedInEngineLayout(expected.at("gradients"), *built.model, built.module_provenance, problem);
    const auto have = built.model->GetGradients();
    size_t compared = 0;
    for (const auto& [key, wanted] : want) {
        const auto it = have.find(key);
        if (it == have.end()) {
            worst.excess = 1e30;
            worst.where = "step one: the model has no gradient " + key;
            continue;
        }
        Compare(values(it->second), wanted, tolerance, 0.0, "step one gradient " + key, worst);
        ++compared;
    }
    Check(problem.empty() && compared == have.size() && compared > 0,
          name + ": every parameter's gradient compared (" + std::to_string(compared) + " of " +
              std::to_string(have.size()) + ") " + problem);
    Check(worst.excess <= 1.0, name + ": step one's outputs, each loss and the weighted backward's gradients are "
                                      "torch's within " + std::to_string(tolerance) + " (worst " +
                                      std::to_string(worst.abs) + " at " + worst.where + ")");
}

// The named-pins model trained by the Engine (TOFIX251 251.14): the graph
// compiled as the Studio compiles it, its parameter nodes named after the
// export's modules, started from the fixture's state-dict, then one epoch
// over the fixture's parts in order: after each step the running loss (each
// batch weighed by its real tokens) and every parameter against torch's.
void CheckNamedTraining(const json& fixture, const std::string& name, cyxwiz::test::paired_graph::Graph g) {
    std::cout << name << ": trained by the Engine from its named pins\n";
    const auto it = std::find_if(fixture.at("models").begin(), fixture.at("models").end(),
                                 [&](const json& c) { return c.at("name") == name; });
    if (it == fixture.at("models").end()) return;  // CheckNamedInputsExport says so
    const json& c = *it;
    const bool two_heads = c.contains("losses");
    const auto exported = NamedInputsExport(g);
    for (const auto& module : exported.modules)
        for (auto& node : g.nodes)
            if (node.id == module.node_id) node.name = module.name;
    cyxwiz::TrainingConfiguration config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
    Check(config.is_valid && !config.HasErrors() && !config.losses.empty() &&
              config.losses.front().target_part == cyxwiz::kSpeechDurationsField,
          name + ": the graph compiles, the durations its target: " + cyxwiz::test::paired_graph::ErrorsOf(config));
    Check(!two_heads || (config.losses.size() == 2 && config.losses[1].target_part == cyxwiz::kSpeechSpeakerField &&
                         config.losses[0].weight == 0.1f && config.losses[1].weight == 1.0f),
          name + ": two losses, the speaker the second's target, weights 0.1 and 1");
    if (!config.is_valid || config.HasErrors()) return;

    const fs::path work = fs::temp_directory_path() / ("cyxwiz_oracle_train_" + name);
    fs::remove_all(work);
    fs::create_directories(work);
    const int batch_size = c.at("batch_size").get<int>();
    config.batch_size = batch_size;
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    config.shuffle = false;
    config.num_workers = 0;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.log_interval = 1;
    config.checkpoint_dir = (work / "checkpoints").string();
    config.initialize_from_weights_file = (FixtureDir() / c.at("init_weights").get<std::string>()).string();

    if (two_heads)
        CheckTwoHeadsStepOne(config, c);
    else
        CheckNamedInputsStepOne(config, c);

    const json& tolerance = fixture.at("tolerance");
    const double atol = tolerance.at("atol").get<double>();
    const double rtol = tolerance.at("rtol").get<double>();
    // The attention's key bias: no gradient reaches it (a softmax ignores a
    // constant per query), so only rounding noise moves it, and Adam scales
    // that noise up to steps of about its learning rate, in a direction the
    // noise picks on each side (the padded transformer cases take SGD for
    // this). Over the run the two sides stay within 2 x rate x steps.
    const size_t steps = c.at("steps").size();
    const double noise_atol = std::max(tolerance.at("noise_atol").get<double>(),
                                       2.0 * static_cast<double>(config.learning_rate) * static_cast<double>(steps));
    const Trajectory run = Train(config, c, batch_size, atol, rtol, noise_atol, true);
    Check(run.status == "completed", name + ": the run completes (" + run.status + ": " + run.reason + ")");
    Check(run.layout_problem.empty(), name + ": every layer takes the fixture's values: " + run.layout_problem);
    Check(run.steps == steps && run.values > 0, name + ": " + std::to_string(run.steps) + " of " +
                                                    std::to_string(steps) + " steps compared, " +
                                                    std::to_string(run.values) + " values");
    Check(run.worst.excess <= 1.0, name + ": every step within tolerance (worst " + std::to_string(run.worst.excess) +
                                       " tolerances, " + std::to_string(run.worst.abs) + " at " + run.worst.where +
                                       ")");
    cyxwiz::TrainingConfiguration mutated = config;
    mutated.learning_rate *= 1.1f;
    const Trajectory miss = Train(mutated, c, batch_size, atol, rtol, noise_atol, false);
    Check(miss.worst.excess > 10.0, name + ": learning rate x 1.1 misses (" + std::to_string(miss.worst.excess) +
                                        " tolerances at " + miss.worst.where + ")");
    fs::remove_all(work);
}

// A tensor's values as floats: the Monotonic Alignment's durations are Int32.
std::vector<float> NumbersOf(const cyxwiz::Tensor& tensor) {
    std::vector<float> out(tensor.NumElements());
    if (tensor.GetDataType() == cyxwiz::DataType::Int32) {
        const int32_t* data = tensor.ReadData<int32_t>();
        for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(data[i]);
    } else if (tensor.GetDataType() == cyxwiz::DataType::Int64) {
        const int64_t* data = tensor.ReadData<int64_t>();
        for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(data[i]);
    } else {
        const float* data = tensor.ReadData<float>();
        out.assign(data, data + out.size());
    }
    return out;
}

// The Monotonic Alignment node of `g` (and its Durations pin), or -1s.
std::pair<int, int> AlignerOf(const cyxwiz::test::paired_graph::Graph& g) {
    for (const auto& node : g.nodes)
        if (node.type == NodeType::MonotonicAlignment && !node.outputs.empty()) return {node.id, node.outputs[0].id};
    return {-1, -1};
}

// The durations the model's aligner made in its last forward against a
// fixture's record of them: exactly (an integer per character).
bool SameDurations(const cyxwiz::IExecutableModel& model, std::pair<int, int> aligner, const json& expected) {
    const cyxwiz::Tensor made = model.OutputOf(aligner.first, aligner.second);
    return made.Shape() == expected.at("shape").get<std::vector<size_t>>() &&
           NumbersOf(made) == expected.at("values").get<std::vector<float>>();
}

// A speech-parts model's first step (TOFIX251 251.16 / 251.16a) from the
// fixture's starting weights, through the objective the run trains with
// (RunObjective, ObjectivePass; a made target read after the forward,
// TrainingPassBatches::ReadMadeTargets): every output, each loss and every
// parameter's gradient of the weighted backward, before clipping and the
// optimizer, within the reference's tolerance (1e-5; each gradient within its
// gradient_tolerance of the parameter's largest where it has one: a loss in dB
// has large ones); with an aligner, the durations it found exactly.
void CheckSpeechPartsStepOne(const std::string& name, const cyxwiz::TrainingConfiguration& config, const json& c,
                             std::pair<int, int> aligner) {
    cyxwiz::test::PinTrainingDevice();
    cyxwiz::BuiltExecutableModel built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok() && built.loss != nullptr, name + ": the model builds (" + built.error_message + ")");
    if (!built.ok() || !built.loss) return;
    cyxwiz::weight_match::Report report;
    std::string error;
    const bool started = cyxwiz::StartFromWeightsFile(FixtureDir() / c.at("init_weights").get<std::string>(),
                                                      *built.model, built.module_provenance, report, error);
    Check(started && report.fresh == 0, name + ": every layer starts from the fixture's weights (" + error +
                                            report.Summary() + ")");
    if (!started) return;
    built.model->SetTraining(true);
    const auto batcher = PartsBatches(c, static_cast<size_t>(config.batch_size));
    cyxwiz::TrainingPassBatches batches(*batcher, config);
    cyxwiz::TrainingStepInput step;
    const size_t losses_count = c.at("losses").size();
    Check(batches.Next(step) && step.more_targets.size() + 1 == losses_count,
          name + ": the first batch, a target for each of its " + std::to_string(losses_count) + " losses");
    if (!step.batch || step.more_targets.size() + 1 != losses_count) return;

    const json& expected = c.at("step_one");
    const double tolerance = c.at("reference").at("tolerance").get<double>();
    Difference worst;
    const cyxwiz::RunObjective objective(config, *built.loss, nullptr);
    const cyxwiz::Tensor output = cyxwiz::ForwardStep(*built.model, config, step);
    batches.ReadMadeTargets(*built.model, step);
    if (aligner.first >= 0)
        Check(SameDurations(*built.model, aligner, expected.at("aligned_durations")),
              name + ": step one's aligner finds torch's durations, every one");
    const std::vector<cyxwiz::Tensor> predictions = objective.Predictions(*built.model, output);
    Check(objective.Count() == losses_count && predictions.size() == losses_count,
          name + ": " + std::to_string(losses_count) + " losses, a prediction each");
    if (predictions.size() != losses_count) return;
    for (size_t i = 0; i < predictions.size(); ++i) {
        const json& want = expected.at("outputs").at(i);
        Check(predictions[i].Shape() == want.at("shape").get<std::vector<size_t>>(),
              name + ": step one's output " + std::to_string(i + 1) + " has torch's shape (" +
                  cyxwiz::weight_match::ShapeText(predictions[i].Shape()) + ")");
        Compare(NumbersOf(predictions[i]), want.at("values").get<std::vector<float>>(), tolerance, 0.0,
                "step one output " + std::to_string(i + 1), worst);
    }
    cyxwiz::ObjectivePass pass(objective, {}, false);
    const std::vector<cyxwiz::Tensor> losses = pass.Forward(predictions, step);
    for (size_t i = 0; i < losses.size(); ++i)
        Compare(NumbersOf(losses[i]), {expected.at("losses").at(i).get<float>()}, tolerance, 0.0,
                "step one loss " + std::to_string(i + 1), worst);
    objective.Backward(*built.model, predictions, step);
    std::string problem;
    const auto want = ExpectedInEngineLayout(expected.at("gradients"), *built.model, built.module_provenance, problem);
    const auto have = built.model->GetGradients();
    size_t compared = 0;
    for (const auto& [key, wanted] : want) {
        const auto it = have.find(key);
        if (it == have.end()) {
            worst.excess = 1e30;
            worst.where = "step one: the model has no gradient " + key;
            continue;
        }
        double held_to = tolerance;
        if (c.at("reference").contains("gradient_tolerance")) {
            double largest = 0.0;
            for (const float value : wanted) largest = (std::max)(largest, std::fabs(static_cast<double>(value)));
            held_to = c.at("reference").at("gradient_tolerance").get<double>() * largest;
        }
        Compare(NumbersOf(it->second), wanted, held_to, 0.0, "step one gradient " + key, worst);
        ++compared;
    }
    Check(problem.empty() && compared == have.size() && compared > 0,
          name + ": every parameter's gradient compared (" + std::to_string(compared) + " of " +
              std::to_string(have.size()) + ") " + problem);
    Check(worst.excess <= 1.0, name + ": step one's outputs, each loss and the weighted backward's gradients are "
                                      "torch's within " + std::to_string(tolerance) + " (worst " +
                                      std::to_string(worst.abs) + " at " + worst.where + ")");
}

// A speech-parts model trained by the Engine (TOFIX251 251.16 commit 5,
// 251.16a commit 5): compiled as the Studio compiles it, its parameter nodes
// named after the export's modules, started from the fixture's state-dict,
// then the fixture's steps over its parts in order: after each step the
// running loss and every parameter against torch's within the model's own
// tolerance (1e-4 over 20 steps) and, with an aligner, the durations it
// found exactly, each step's closest decision past the score bound.
void CheckSpeechPartsTraining(const json& fixture, const std::string& name, cyxwiz::test::paired_graph::Graph g) {
    std::cout << name << ": trained by the Engine from its named pins\n";
    const auto it = std::find_if(fixture.at("models").begin(), fixture.at("models").end(),
                                 [&](const json& c) { return c.at("name") == name; });
    if (it == fixture.at("models").end()) return;  // CheckNamedExport says so
    const json& c = *it;
    const auto exported = NamedInputsExport(g);
    for (const auto& module : exported.modules)
        for (auto& node : g.nodes)
            if (node.id == module.node_id) node.name = module.name;
    const std::pair<int, int> aligner = AlignerOf(g);
    cyxwiz::TrainingConfiguration config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
    const json& losses = c.at("losses");
    bool weights = config.losses.size() == losses.size();
    for (size_t i = 0; weights && i < losses.size(); ++i)
        weights = config.losses[i].weight == losses[i].at("weight").get<float>();
    Check(config.is_valid && !config.HasErrors() && weights,
          name + ": the graph compiles, " + std::to_string(losses.size()) + " losses with the fixture's weights: " +
              cyxwiz::test::paired_graph::ErrorsOf(config));
    if (aligner.first >= 0)
        Check(std::any_of(config.losses.begin(), config.losses.end(),
                          [&](const cyxwiz::CompiledLoss& loss) { return loss.target_made_by.node_id == aligner.first; }),
              name + ": a loss trains on the durations the aligner makes");
    if (!config.is_valid || config.HasErrors()) return;

    const fs::path work = fs::temp_directory_path() / ("cyxwiz_oracle_train_" + name);
    fs::remove_all(work);
    fs::create_directories(work);
    const int batch_size = c.at("batch_size").get<int>();
    config.batch_size = batch_size;
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    config.shuffle = false;
    config.num_workers = 0;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.log_interval = 1;
    config.checkpoint_dir = (work / "checkpoints").string();
    config.initialize_from_weights_file = (FixtureDir() / c.at("init_weights").get<std::string>()).string();

    CheckSpeechPartsStepOne(name, config, c, aligner);

    const json& steps = c.at("steps");
    if (aligner.first >= 0) {
        double closest = c.at("step_one").at("decision_margin").get<double>();
        for (const json& step : steps) closest = (std::min)(closest, step.at("decision_margin").get<double>());
        Check(closest > kAlignmentScoreBound,
              name + ": every decision of the fixture's alignment searches is more than the score bound " +
                  std::to_string(kAlignmentScoreBound) + " from a tie (closest " + std::to_string(closest) + ")");
    }
    const double atol = c.at("tolerance").at("atol").get<double>();
    const double rtol = c.at("tolerance").at("rtol").get<double>();
    // The attention's key bias: only rounding noise moves it (see
    // CheckNamedTraining).
    const double noise_atol =
        std::max(fixture.at("tolerance").at("noise_atol").get<double>(),
                 2.0 * static_cast<double>(config.learning_rate) * static_cast<double>(steps.size()));
    size_t durations_checked = 0, durations_differ = 0;
    std::string first_differ;
    const StepCheck durations = [&](const cyxwiz::IExecutableModel& model, const json& expected,
                                    const std::string& at) {
        ++durations_checked;
        if (SameDurations(model, aligner, expected.at("aligned_durations"))) return;
        if (durations_differ++ == 0) first_differ = at;
    };
    const Trajectory run = Train(config, c, batch_size, atol, rtol, noise_atol, true,
                                 aligner.first >= 0 ? durations : StepCheck{});
    Check(run.status == "completed", name + ": the run completes (" + run.status + ": " + run.reason + ")");
    Check(run.layout_problem.empty(), name + ": every layer takes the fixture's values: " + run.layout_problem);
    Check(run.steps == steps.size() && run.values > 0,
          name + ": " + std::to_string(run.steps) + " of " + std::to_string(steps.size()) + " steps compared, " +
              std::to_string(run.values) + " values");
    Check(run.worst.excess <= 1.0, name + ": every step within tolerance (worst " + std::to_string(run.worst.excess) +
                                       " tolerances, " + std::to_string(run.worst.abs) + " at " + run.worst.where +
                                       ")");
    if (aligner.first >= 0)
        Check(durations_checked == steps.size() && durations_differ == 0,
              name + ": the aligner finds torch's durations at every step (" + std::to_string(durations_checked) +
                  " steps checked, " + std::to_string(durations_differ) + " differ" +
                  (first_differ.empty() ? std::string() : ", the first at " + first_differ) + ")");
    cyxwiz::TrainingConfiguration mutated = config;
    mutated.learning_rate *= 1.1f;
    const Trajectory miss = Train(mutated, c, batch_size, atol, rtol, noise_atol, false);
    Check(miss.worst.excess > 10.0, name + ": learning rate x 1.1 misses (" + std::to_string(miss.worst.excess) +
                                        " tolerances at " + miss.worst.where + ")");
    fs::remove_all(work);
}

// What the Studio's loader tells the compiler about a dataset: a paired speech
// set is audio (the Mel node is on its graphs' training path).
void RegisterDatasetHooks() {
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return false; };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> {
        return category == "paired_speech";
    };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "timeseries") return cyxwiz::PreprocessingDomain::TimeSeries;
        if (category == "paired_speech") return cyxwiz::PreprocessingDomain::Audio;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
}

}  // namespace

int main(int argc, char** argv) {
    RegisterDatasetHooks();
    if (argc == 3 && std::string(argv[1]) == "--write-exports") return WriteExports(argv[2]);
    const bool profile = argc == 2 && std::string(argv[1]) == "--profile-first-batch";
    const auto start = std::chrono::steady_clock::now();
    if (!cyxwiz::test::BeginTrainingOracleTest("test_oracle_train")) return 1;
    if (profile) {
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        // The device switch activates before main. This measures only the
        // oracle's repeat activation and training route setup.
        std::cout << "Oracle device reactivation ms " << elapsed.count() << std::endl;
    }
    try {
        const fs::path debug_root = fs::temp_directory_path() / "cyxwiz_oracle_train_debug";
        const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_override(debug_root);

        std::ifstream in(FixtureDir().parent_path() / "train_trajectory_pytorch.json");
        Check(in.good(), "train_trajectory_pytorch.json is readable");
        if (!in.good()) return 1;
        const json fixture = json::parse(in);
        std::cout << "fixture: torch " << fixture.at("torch_version").get<std::string>() << "\n";
        if (profile) {
            const auto model = MlpBatchNorm();
            const auto& models = fixture.at("models");
            const auto it = std::find_if(models.begin(), models.end(),
                                         [&](const json& c) { return c.at("name") == model.name; });
            Check(it != models.end(), "first-batch fixture exists");
            if (it != models.end()) RunModel(model, *it, fixture.at("tolerance"), true);
            const auto problem = cyxwiz::test::TrainingDeviceProblem();
            Check(problem.empty(), "every run on the requested device: " + problem);
            return g_failures == 0 ? 0 : 1;
        }
        for (const ZooModel& model : Zoo()) {
            const auto it = std::find_if(fixture.at("models").begin(), fixture.at("models").end(),
                                         [&](const json& c) { return c.at("name") == model.name; });
            Check(it != fixture.at("models").end(), model.name + ": the fixture has it");
            if (it != fixture.at("models").end()) RunModel(model, *it, fixture.at("tolerance"));
        }
        CheckNamedExport(fixture, kNamedInputsModel, NamedInputsGraph());
        CheckNamedTraining(fixture, kNamedInputsModel, NamedInputsGraph());
        CheckNamedExport(fixture, kTwoHeadsModel, TwoHeadsGraph());
        CheckNamedTraining(fixture, kTwoHeadsModel, TwoHeadsGraph());
        CheckNamedExport(fixture, kLengthRegulatorModel, LengthRegulatorGraph());
        CheckSpeechPartsTraining(fixture, kLengthRegulatorModel, LengthRegulatorGraph());
        CheckNamedExport(fixture, kAlignerModel, AlignerTrainingGraph());
        CheckSpeechPartsTraining(fixture, kAlignerModel, AlignerTrainingGraph());
        CheckNamedExport(fixture, kVoiceModel, VoiceTrainingGraph());
        CheckSpeechPartsTraining(fixture, kVoiceModel, VoiceTrainingGraph());
        CheckNamedExport(fixture, kPitchModel, PitchTrainingGraph());
        CheckSpeechPartsTraining(fixture, kPitchModel, PitchTrainingGraph());
        // Last: the loaded recordings that Compile reads stand in for every audio set after them.
        InstallPairsRecordings();
        for (const char* pairs : {kSoftmaxPairsModel, kSigmoidPairsModel}) {
            CheckNamedExport(fixture, pairs, PairsTrainingGraph(pairs));
            CheckSpeechPartsTraining(fixture, pairs, PairsTrainingGraph(pairs));
        }
        InstallNoiseRemovalRecordings();
        CheckNamedExport(fixture, kNoiseRemovalModel, NoiseRemovalTrainingGraph());
        CheckSpeechPartsTraining(fixture, kNoiseRemovalModel, NoiseRemovalTrainingGraph());
        const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
        Check(device_problem.empty(), "every run on the requested device: " + device_problem);
    } catch (const std::exception& e) {
        Check(false, std::string("exception: ") + e.what());
    }
    std::cout << (g_failures == 0 ? "PASS" : "FAIL") << " (" << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
}
