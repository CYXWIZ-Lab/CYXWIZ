#pragma once

// A debug run's model, kept so it can be asked again (TOFIX202, for the
// Studio Debugger's TOFIX178 6.3 views: occlusion, saliency, top images).
// Rebuilt from the run's frozen configuration with the weights its layer
// capture held, which are the weights the run's forward used (captured
// before the optimizer step). The same path serves a live Local Debug run,
// a saved run and a training snapshot. Runs in eval mode on the device.

#include "executable_model.h"
#include "graph_compiler.h"
#include "layer_capture.h"

#include <cyxwiz/device.h>
#include <cyxwiz/tensor.h>

#include <memory>
#include <mutex>
#include <string>

namespace cyxwiz {

class DebugModelSession {
public:
    // nullptr with `error` set when the model cannot be built, is not the
    // run's (a captured layer is another node in it), or the capture lacks a
    // layer's weights (capture "What" without parameters, or tensors past the
    // capture budget).
    static std::unique_ptr<DebugModelSession> FromCapture(const TrainingConfiguration& config,
                                                          const LayerCapture& capture, std::string* error);

    // Call once at worker entry, before slicing input or running the model.
    // A session can outlive its builder thread and serve several pool threads.
    void BindWorker() const;

    // The model's output for `input`, in the capture's layout (the
    // capture's first layer input; any number of samples), in eval mode.
    // Images are [H, W, C, N] for every model: a Flatten-first model gets
    // them batch first here, and an image gradient comes back as [H, W, C, N]
    // (TOFIX207).
    Tensor Forward(const Tensor& input);

    // d(sum of output x target_weights) / d input, in eval mode.
    // `target_weights` has the output's shape: a one-hot class, a token's
    // logit, a weighting of several outputs. Throws when the shapes differ.
    Tensor InputGradient(const Tensor& input, const Tensor& target_weights);

    // One layer's output for `input` and d(sum of output x target_weights)
    // / d(that output), in eval mode (TOFIX204): what an input gradient
    // cannot give, such as a token's gradient at the Embedding output.
    // `module_index` is the layer's index in the model
    // (BuiltModuleProvenance::module_index, CapturedLayer::module_index).
    // Throws when the shapes differ or the layer is not on the path to the
    // output.
    struct LayerGradient {
        Tensor output;
        Tensor gradient;
    };
    LayerGradient LayerOutputGradient(const Tensor& input, const Tensor& target_weights, size_t module_index);

    // One layer's output for `input` (any number of items), from a forward
    // pass only, in eval mode (Top images, TOFIX178 6.3e). Throws when the
    // layer is not on the path to the output.
    Tensor LayerOutput(const Tensor& input, size_t module_index);

    // Padded token rows (TOFIX242 2.5i): a forward reads each row's length
    // from its ids, as training reads it. While a hold lives, every forward
    // reads `item`'s length (one row) for each of its rows instead, so a token
    // Where it looks sets to the pad id stays inside its sentence rather than
    // ending it. Nothing is held for a model that reads no lengths.
    class SequenceLengthsHold {
    public:
        explicit SequenceLengthsHold(DebugModelSession* session = nullptr) : session_(session) {}
        SequenceLengthsHold(SequenceLengthsHold&& other) noexcept : session_(other.session_) { other.session_ = nullptr; }
        SequenceLengthsHold(const SequenceLengthsHold&) = delete;
        SequenceLengthsHold& operator=(const SequenceLengthsHold&) = delete;
        SequenceLengthsHold& operator=(SequenceLengthsHold&&) = delete;
        ~SequenceLengthsHold();

    private:
        DebugModelSession* session_;
    };
    [[nodiscard]] SequenceLengthsHold HoldSequenceLengths(const Tensor& item);

private:
    DebugModelSession(std::unique_ptr<IExecutableModel> model, bool images_batch_first,
                      ProcessDeviceSelection device);
    const ProcessDeviceSelection device_;

    // The model's own layout for a debugger tensor, and the debugger's for a
    // model tensor (TOFIX207).
    Tensor ToModel(const Tensor& tensor) const;
    Tensor FromModel(const Tensor& tensor) const;

    // Before a forward of `input` (the model's layout): the held lengths, one
    // per row, when a hold lives.
    void GiveHeldLengths(const Tensor& input);

    std::unique_ptr<IExecutableModel> model_;
    bool images_batch_first_ = false;
    std::shared_ptr<const SequenceLengths> held_lengths_;  // one row's, while held
    // Views compute on workers (Where it looks, Top images): one call at a
    // time, since a call sets the model's observers and caches.
    std::recursive_mutex mutex_;
};

}  // namespace cyxwiz
