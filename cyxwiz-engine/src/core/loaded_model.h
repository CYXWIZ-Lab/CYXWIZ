#pragma once

// What every model read back from its checkpoint folder alone has in common,
// without its data and without a canvas (speak_model.h): the load tells its
// stages and can be stopped, the stored graph compiles by itself, and the model
// stays on the device it was loaded on.
//
// Errors are std::runtime_error with what to change.

#include <cyxwiz/device.h>

#include <functional>
#include <string>

namespace cyxwiz {

struct TrainingConfiguration;

// True: stop. Asked between the stages and between the pieces of a run.
using ModelCancel = std::function<bool()>;
// The stage in words, and its step `step` of `steps` (0 of 1 for a stage of
// one piece).
using ModelProgress = std::function<void(const std::string& stage, int step, int steps)>;

// Ends a load that was stopped: "Loading was cancelled".
void RequireLoadGoesOn(const ModelCancel& cancel);

// Compiles the graph a checkpoint holds, without the data sets it names (a set
// of the same name in this Engine is another run's). False with why, to follow
// "This model cannot ...: ".
bool CompileStoredGraph(const std::string& graph_json, TrainingConfiguration& config, std::string& why);

// The device a model lives on: its weights are used and freed there, whatever
// the thread was on before.
class ModelDevice {
public:
    // The selected device, made this thread's; with none selected, the one the
    // thread is on.
    static ModelDevice Selected();
    // Makes it this thread's. Refused when it is there no longer.
    void Activate() const;
    // For the model's destructor: a device that is gone took its memory with it.
    void ActivateToFree() const noexcept;

private:
    ProcessDeviceSelection device_;
};

}  // namespace cyxwiz
