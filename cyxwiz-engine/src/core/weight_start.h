#pragma once

// Starting a built model from a published weight file: the model's layers as
// the matcher wants them, and the load itself. Used by the training run and
// by the Data Loader dialog's report.

#include "executable_model.h"
#include "model_builder.h"
#include "weight_match.h"

#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

// Every module of the model that holds parameters, with its node's name. The
// second takes each module's parameters by name and shape instead of the
// model, for one that is not built whole (model_memory_estimate.h).
std::vector<weight_match::LayerSlot> WeightSlots(IExecutableModel& model,
                                                 const std::vector<BuiltModuleProvenance>& provenance);
using ModuleParameterShapes = std::map<size_t, std::vector<std::pair<std::string, std::vector<size_t>>>>;
std::vector<weight_match::LayerSlot> WeightSlots(const ModuleParameterShapes& parameters,
                                                 const std::vector<BuiltModuleProvenance>& provenance);
struct ModelLayers;
ModuleParameterShapes ParameterShapes(const ModelLayers& layers);

// Reads the file, matches it to the model and sets the weights of the layers
// that matched. False with the reason when the file cannot be read or no
// layer matched; the model is then untouched, unless the file stopped being
// readable part way: its weights are read a layer at a time. `report` says what
// happened to every layer either way.
bool StartFromWeightsFile(const std::filesystem::path& path, IExecutableModel& model,
                          const std::vector<BuiltModuleProvenance>& provenance, weight_match::Report& report,
                          std::string& error);

}  // namespace cyxwiz
