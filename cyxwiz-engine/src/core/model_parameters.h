#pragma once

// A built model's parameters, a layer at a time. GetParameters copies every
// value of the model, which for a language model is its whole size again.

#include "executable_model.h"

#include <arrayfire.h>
#include <cyxwiz/sequential.h>

#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {

// A weight read from a file, on the device alone: made from host values it would
// be held twice, there and here, for as long as the model lives.
inline Tensor OnTheDeviceAlone(const Tensor& host) {
    const auto& shape = host.Shape();
    if (host.GetDataType() != DataType::Float32 || shape.empty() || shape.size() > 4) return host;
    return Tensor::FromSemanticArray(host.GetSemanticArray(), shape);
}

class ModelParameters {
public:
    struct Figures {
        std::vector<size_t> shape;
        DataType type = DataType::Float32;
        size_t elements = 0;
        size_t bytes = 0;
    };

    // The model must outlive this and keep its layers
    explicit ModelParameters(SequentialModel& model)
        : ModelParameters([&model](size_t layer) { return model.GetModule(layer); }) {}
    explicit ModelParameters(IExecutableModel& model)
        : ModelParameters([&model](size_t layer) { return model.LayerModule(layer); }) {}

    // Every parameter under the name GetParameters gives it ("layer7.weight")
    const std::map<std::string, Figures>& All() const { return all_; }

    // Its value now. The layer read last is kept, so reading in the order of
    // All() copies each layer once; the reference holds until the next Read.
    const Tensor& Read(const std::string& name) {
        const size_t dot = name.find('.');
        if (!all_.count(name)) throw std::runtime_error("the model has no parameter " + name);
        const size_t layer = std::stoul(name.substr(kLayer.size(), dot - kLayer.size()));
        if (layer != held_layer_) {
            held_.clear();
            held_ = module_(layer)->GetParameters();
            held_layer_ = layer;
        }
        return held_.at(name.substr(dot + 1));
    }

private:
    inline static const std::string kLayer = "layer";

    explicit ModelParameters(std::function<Module*(size_t)> module) : module_(std::move(module)) {
        for (size_t layer = 0; Module* const at = module_(layer); ++layer) {
            if (!at->HasParameters()) continue;
            for (const auto& [key, tensor] : at->GetParameters())
                all_[kLayer + std::to_string(layer) + "." + key] = {tensor.Shape(), tensor.GetDataType(),
                                                                    tensor.NumElements(), tensor.NumBytes()};
        }
    }

    std::function<Module*(size_t)> module_;
    std::map<std::string, Figures> all_;
    std::map<std::string, Tensor> held_;
    size_t held_layer_ = (std::numeric_limits<size_t>::max)();
};

}  // namespace cyxwiz
