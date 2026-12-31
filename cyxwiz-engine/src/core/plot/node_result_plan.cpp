#include "node_result_plan.h"

#include "../data_studio_presentation.h"
#include "../pipeline_runtime_capabilities.h"
#include "../pipeline_type_names.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <deque>
#include <map>
#include <set>

namespace cyxwiz::plot {

namespace {

const gui::MLNode* Find(const std::vector<gui::MLNode>& nodes, int id) {
    for (const auto& n : nodes)
        if (n.id == id) return &n;
    return nullptr;
}

int PinIndex(const std::vector<gui::NodePin>& pins, int pin_id) {
    for (size_t i = 0; i < pins.size(); ++i)
        if (pins[i].id == pin_id) return static_cast<int>(i);
    return -1;
}

// The first node feeding `node_id` (its first connected input).
int FirstInput(int node_id, const std::vector<gui::NodeLink>& links) {
    for (const auto& l : links)
        if (l.to_node == node_id) return l.from_node;
    return -1;
}

std::string Param(const gui::MLNode& n, const char* key) {
    const auto it = n.parameters.find(key);
    return it == n.parameters.end() ? std::string() : it->second;
}

// The node whose rows reach `node_id` (its first input), and which of its
// outputs they leave (a split's Test rows are its third output, not its first).
struct RowsFrom {
    int node = -1;
    int pin = -1;
};
RowsFrom RowsInput(int node_id, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    const gui::MLNode* n = Find(nodes, node_id);
    if (!n || n->inputs.empty()) return {};
    for (const auto& l : links)
        if (l.to_node == node_id && l.to_pin == n->inputs.front().id) {
            const gui::MLNode* from = Find(nodes, l.from_node);
            return {l.from_node, from ? PinIndex(from->outputs, l.from_pin) : -1};
        }
    return {};
}

bool HasStatePin(const std::vector<gui::NodePin>& pins) {
    for (const auto& pin : pins)
        if (pin.type == gui::PinType::State) return true;
    return false;
}

// The node whose State output reaches `node`'s State input (-1: none linked).
int StateSource(const gui::MLNode& node, const std::vector<gui::NodeLink>& links) {
    for (const auto& pin : node.inputs) {
        if (pin.type != gui::PinType::State) continue;
        for (const auto& l : links)
            if (l.to_node == node.id && l.to_pin == pin.id) return l.from_node;
    }
    return -1;
}

// A loss node: it gives a Loss output (a built-in or an extension loss).
bool IsLoss(const gui::MLNode& n) {
    if (n.type >= gui::NodeType::MSELoss && n.type <= gui::NodeType::NLLLoss) return true;
    for (const auto& pin : n.outputs)
        if (pin.type == gui::PinType::Loss) return true;
    return false;
}

// The network's output layer: the node whose output is a loss's first input
// (the predictions), else the node linked into the Output node; -1 when
// neither is linked.
int OutputLayer(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    for (const auto& l : links) {
        const gui::MLNode* to = Find(nodes, l.to_node);
        if (to && IsLoss(*to) && !to->inputs.empty() && l.to_pin == to->inputs.front().id) return l.from_node;
    }
    for (const auto& l : links) {
        const gui::MLNode* to = Find(nodes, l.to_node);
        if (to && to->type == gui::NodeType::Output) return l.from_node;
    }
    return -1;
}

// Whether `from` reaches a loss going down the links.
bool ReachesLoss(int from, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    std::set<int> seen;
    std::deque<int> queue{from};
    while (!queue.empty()) {
        const int id = queue.front();
        queue.pop_front();
        if (!seen.insert(id).second) continue;
        const gui::MLNode* n = Find(nodes, id);
        if (n && id != from && IsLoss(*n)) return true;
        for (const auto& l : links)
            if (l.from_node == id) queue.push_back(l.to_node);
    }
    return false;
}

// Steps a network's rows pass through without their values changing: the
// Data Input, a split (it marks each row's part), the Data Loader (batches)
// and Normalize (the model's own, applied to every grid point).
bool KeepsColumnValues(gui::NodeType type) {
    return type == gui::NodeType::DataInput || type == gui::NodeType::DataSplit ||
           type == gui::NodeType::TimeSeriesSplit || type == gui::NodeType::DataLoader ||
           type == gui::NodeType::Normalize;
}

// A Data Input of images (a folder, or a file listing them).
bool IsImageInput(const gui::MLNode& n) {
    return n.type == gui::NodeType::DataInput && Param(n, "file_category") == "image";
}

bool Runnable(const gui::MLNode& n, std::string* why) {
    // A Data Input with no file cannot be read (the run would fail with a
    // validation code): say what to do instead. A folder (images, sounds) is
    // no table the data run can read: a loaded one is read through the list
    // of its files (the lane's loaded check comes first), so before it loads
    // the plot says to load it.
    if (n.type == gui::NodeType::DataInput) {
        const std::string file = Param(n, "file_path");
        const std::string folder = Param(n, "folder_path");
        if (file.empty() && folder.empty()) {
            *why = n.name + " has no data yet: open it, choose a file or folder and Apply.";
            return false;
        }
        if (file.empty()) {
            const std::string category = Param(n, "file_category");
            *why = category == "image"
                       ? n.name + " is an image folder: open it and Apply, and the plot reads its list of images "
                                  "(file, class, size)."
                   : category == "audio"
                       ? n.name + " is a folder of recordings: open it and Apply, and the plot reads its list of recordings "
                                  "(file, class, length, level)."
                       : n.name + " is a folder of files: plots read tables, and a folder has none to plot.";
            return false;
        }
    }
    if (n.type == gui::NodeType::Subgraph) {
        *why = n.name + " is a Preparation Recipe; recipes cannot be plotted from inside yet.";
        return false;
    }
    const PipelineRuntimeSupport support = ResolvePipelineRuntimeSupport(n.type);
    if (support.pipeline_executor_supported && PipelineTypeName(n.type) != "Unknown") return true;
    *why = n.name + " runs only inside training, so its output cannot be plotted yet.";
    return false;
}

std::string Hex(size_t h) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016zx", h);
    return buf;
}

// Everything above `from` (and `from`), nearest first (breadth-first upstream).
std::vector<int> Upstream(int from, const std::vector<gui::NodeLink>& links) {
    std::vector<int> order;
    std::set<int> seen;
    std::deque<int> queue{from};
    while (!queue.empty()) {
        const int id = queue.front();
        queue.pop_front();
        if (!seen.insert(id).second) continue;
        order.push_back(id);
        for (const auto& l : links)
            if (l.to_node == id && !seen.count(l.from_node)) queue.push_back(l.from_node);
    }
    return order;
}

}  // namespace

NetworkOutput PlanNetworkOutput(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, int from) {
    NetworkOutput out;
    out.layer_id = OutputLayer(nodes, links);
    if (const gui::MLNode* from_node = Find(nodes, from); from_node && from_node->type != gui::NodeType::Output)
        out.layer_id = from;  // a Plot on a layer linked into the Output node names that layer
    const gui::MLNode* layer = Find(nodes, out.layer_id);
    if (!layer) {
        out.layer_id = -1;
        return out;
    }
    out.layer_name = layer->name;
    const std::vector<int> order = Upstream(from >= 0 ? from : out.layer_id, links);
    for (int id : order)
        if (const gui::MLNode* n = Find(nodes, id); n && IsImageInput(*n)) out.image_data = true;
    // The data steps that ran before training, rows first (`order` is nearest first).
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const gui::MLNode* n = Find(nodes, *it);
        std::string unused;
        if (n && !KeepsColumnValues(n->type) && Runnable(*n, &unused)) out.prepared_by.push_back(n->name);
    }
    return out;
}

const char* const kCanvasBoundaryChangedRefusal =
    "The graph on the canvas changed after this model was trained: train it again, then put the plot on the canvas.";

CanvasBoundaryPlot DecideCanvasBoundaryPlot(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                            const std::string& model_fingerprint, const std::string& graph_fingerprint,
                                            const std::vector<int>& plot_pending_after) {
    CanvasBoundaryPlot d;
    if (model_fingerprint.empty() || model_fingerprint != graph_fingerprint) {
        d.message = kCanvasBoundaryChangedRefusal;
        return d;
    }
    const NetworkOutput output = PlanNetworkOutput(nodes, links);
    if (output.layer_id < 0) {
        d.message = "The graph on the canvas has no network output (a layer linked into a loss or into Output) to put a "
                    "Plot on.";
        return d;
    }
    d.layer_id = output.layer_id;
    d.layer_name = output.layer_name;
    for (const auto& link : links) {
        // The layer itself, or an Output node: a Plot on either draws the layer.
        const gui::MLNode* from = Find(nodes, link.from_node);
        if (link.from_node != output.layer_id && !(from && from->type == gui::NodeType::Output)) continue;
        const auto plot = std::find_if(nodes.begin(), nodes.end(), [&](const gui::MLNode& n) {
            return n.id == link.to_node && n.type == gui::NodeType::Plot;
        });
        if (plot == nodes.end()) continue;
        d.action = CanvasBoundaryPlot::Action::Reuse;
        d.plot_id = plot->id;
        d.plot_name = plot->name;
        d.message = "The Plot node \"" + plot->name + "\" already reads \"" + output.layer_name +
                    "\": it is selected on the canvas.";
        return d;
    }
    // Asked a moment ago (a second click before the canvas drew): not twice.
    if (std::find(plot_pending_after.begin(), plot_pending_after.end(), output.layer_id) != plot_pending_after.end()) {
        d.action = CanvasBoundaryPlot::Action::Pending;
        d.message = "A Plot node reading \"" + output.layer_name + "\" is being added: it is selected on the canvas in a moment.";
        return d;
    }
    d.action = CanvasBoundaryPlot::Action::Add;
    return d;
}

NodeResultPlan PlanNodeResult(int plot_node_id, const std::vector<gui::MLNode>& nodes,
                              const std::vector<gui::NodeLink>& links,
                              const std::function<bool(const std::string&)>& dataset_loaded) {
    NodeResultPlan plan;
    plan.feeder_id = FirstInput(plot_node_id, links);
    const gui::MLNode* feeder = Find(nodes, plan.feeder_id);
    if (!feeder) {
        plan.state = NodeResultPlan::State::NotConnected;
        plan.feeder_id = -1;
        return plan;
    }
    plan.feeder_name = feeder->name;
    for (const auto& l : links)
        if (l.to_node == plot_node_id && l.from_node == feeder->id) {
            plan.feeder_pin = PinIndex(feeder->outputs, l.from_pin);
            break;
        }
    plan.model = plan.feeder_pin >= 0 && feeder->outputs[static_cast<size_t>(plan.feeder_pin)].type == gui::PinType::Parameters;

    // Everything above the plot, nearest first (breadth-first upstream).
    std::vector<int> order = Upstream(feeder->id, links);
    std::set<int> seen(order.begin(), order.end());

    // A model's test: a Classic Model Predictor running it on other rows
    // (decision boundary, TOFIX134 slice S1). Its closure runs too, after
    // the model's own (so a node above the model still decides below).
    if (plan.model) {
        plan.model_target = Param(*feeder, "target_col");
        for (const auto& l : links) {
            if (l.from_node != feeder->id || PinIndex(feeder->outputs, l.from_pin) != plan.feeder_pin) continue;
            const gui::MLNode* predictor = Find(nodes, l.to_node);
            if (!predictor || predictor->type != gui::NodeType::ClassicModelPredictor || PinIndex(predictor->inputs, l.to_pin) != 1)
                continue;
            std::vector<int> extra;
            std::set<int> extra_seen = seen;
            std::deque<int> up{predictor->id};
            bool runnable = true;
            while (!up.empty() && runnable) {
                const int id = up.front();
                up.pop_front();
                if (!extra_seen.insert(id).second) continue;
                extra.push_back(id);
                const gui::MLNode* n = Find(nodes, id);
                std::string why;
                runnable = n && Runnable(*n, &why);
                for (const auto& in : links)
                    if (in.to_node == id && !extra_seen.count(in.from_node)) up.push_back(in.from_node);
            }
            if (!runnable) continue;
            plan.test_id = predictor->id;
            plan.test_name = predictor->name;
            plan.test_prediction = Param(*predictor, "prediction_col");
            if (plan.test_prediction.empty()) plan.test_prediction = "prediction";
            for (int id : extra) {
                seen.insert(id);
                order.push_back(id);
            }
            break;
        }
        for (int id : order)
            if (const gui::MLNode* n = Find(nodes, id); n && IsImageInput(*n)) plan.image_data = true;

        // The steps that fit on the trainer's rows (a State output), rows first.
        std::set<int> walked;
        bool adjacent = true;
        for (RowsFrom at = RowsInput(feeder->id, nodes, links); at.node >= 0 && walked.insert(at.node).second;
             at = RowsInput(at.node, nodes, links)) {
            const gui::MLNode* n = Find(nodes, at.node);
            if (!n) break;
            if (!HasStatePin(n->outputs)) {
                if (plan.model_raw_id < 0) {
                    plan.model_raw_id = at.node;
                    plan.model_raw_pin = at.pin;
                }
                continue;
            }
            if (plan.model_raw_id >= 0) adjacent = false;
            plan.model_steps.insert(plan.model_steps.begin(), {n->id, n->type, n->name, n->parameters});
        }
        plan.model_steps_adjacent = adjacent;
        if (!adjacent) {
            plan.model_raw_id = -1;
            plan.model_raw_pin = -1;
        }
        // The test's raw rows: the predictor must read its rows through
        // Transform Only copies of exactly those steps (each copy's State from
        // its step, in the same order), right above it, and the rows reaching
        // the first copy must be raw (no fitted step). Anything else (a Select
        // Columns between the copy and the predictor, a missing copy) leaves
        // them unknown: the plot then shows the values the model sees.
        if (plan.test_id >= 0 && !plan.model_steps.empty() && adjacent) {
            walked.clear();
            std::vector<int> fitted_by;  // the step each copy reads its State from, nearest the predictor first
            RowsFrom at = RowsInput(plan.test_id, nodes, links);
            while (at.node >= 0 && walked.insert(at.node).second) {
                const gui::MLNode* n = Find(nodes, at.node);
                if (!n || !HasStatePin(n->inputs)) break;
                fitted_by.push_back(StateSource(*n, links));
                at = RowsInput(at.node, nodes, links);
            }
            bool copies = fitted_by.size() == plan.model_steps.size();
            for (size_t i = 0; copies && i < fitted_by.size(); ++i)
                copies = fitted_by[i] == plan.model_steps[plan.model_steps.size() - 1 - i].id;
            const gui::MLNode* raw = Find(nodes, at.node);
            if (copies && raw && !HasStatePin(raw->inputs) && !HasStatePin(raw->outputs)) {
                plan.test_raw_id = at.node;
                plan.test_raw_pin = at.pin;
            }
        }
    }

    // Fingerprint of the closure: types, names, parameters and links.
    std::string key;
    std::vector<int> sorted(order.begin(), order.end());
    std::sort(sorted.begin(), sorted.end());
    for (int id : sorted) {
        const gui::MLNode* n = Find(nodes, id);
        if (!n) continue;
        key += std::to_string(id) + "|" + std::to_string(static_cast<int>(n->type)) + "|" + n->name + "|";
        std::map<std::string, std::string> params(n->parameters.begin(), n->parameters.end());
        for (const auto& [k, v] : params) key += k + "=" + v + ";";
        key += "\n";
    }
    std::vector<std::string> link_keys;
    for (const auto& l : links)
        if (seen.count(l.from_node) && seen.count(l.to_node))
            link_keys.push_back(std::to_string(l.from_node) + ">" + std::to_string(l.to_node) + ":" +
                                std::to_string(l.from_pin) + ":" + std::to_string(l.to_pin));
    std::sort(link_keys.begin(), link_keys.end());
    for (const auto& lk : link_keys) key += lk + "\n";
    key += "out " + std::to_string(plan.feeder_pin) + "\n";  // the trainer's table or its model
    plan.fingerprint = Hex(std::hash<std::string>{}(key));

    // A network (decision boundary slice S2, D1): its output layer or Output
    // node draws the active model; a middle layer is refused, naming the
    // output layer.
    // A layer: a node that reads tensors and runs only inside training (a
    // Data Loader reads a dataset; a Data Input, an image step or a split are
    // not layers). A Dashboard reads tables only.
    if (const gui::MLNode* target = Find(nodes, plot_node_id); target && target->type == gui::NodeType::Plot) {
        std::string why;
        bool tensor_input = false;
        for (const auto& pin : feeder->inputs) tensor_input = tensor_input || pin.type == gui::PinType::Tensor;
        const bool layer = !plan.model && tensor_input && feeder->type != gui::NodeType::DataInput &&
                           !studio::IsImageStepType(feeder->type) && !Runnable(*feeder, &why);
        bool linked_to_end = feeder->type == gui::NodeType::Output;
        if (layer && !linked_to_end) {
            for (const auto& l : links) {
                if (l.from_node != feeder->id) continue;
                const gui::MLNode* to = Find(nodes, l.to_node);
                if (!to) continue;
                if (to->type == gui::NodeType::Output ||
                    (IsLoss(*to) && !to->inputs.empty() && l.to_pin == to->inputs.front().id))
                    linked_to_end = true;
            }
        }
        if (linked_to_end) {
            plan.state = NodeResultPlan::State::TrainedModel;
            const NetworkOutput output = PlanNetworkOutput(nodes, links, feeder->id);
            plan.image_data = output.image_data;
            plan.trained_prepared_by = output.prepared_by;
            return plan;
        }
        if (layer && ReachesLoss(feeder->id, nodes, links)) {
            plan.state = NodeResultPlan::State::Unavailable;
            const gui::MLNode* last = Find(nodes, OutputLayer(nodes, links));
            plan.reason = feeder->name + " is a middle layer: a decision boundary is drawn for the network's output" +
                          (last ? ", " + last->name : std::string()) + ". To see how " + feeder->name +
                          " places the rows, link it into a Projector.";
            if (last) {
                plan.alternative_id = last->id;
                plan.alternative_name = last->name;
                plan.alternative_is_output = true;
            }
            return plan;
        }
    }

    // Images (TOFIX137): the image Data Input itself shows its images; an
    // image step of its graph shows what it does to them. A Dashboard reads
    // tables only.
    const gui::MLNode* plot_node = Find(nodes, plot_node_id);
    const bool dashboard = plot_node && plot_node->type == gui::NodeType::Dashboard;
    const gui::MLNode* image_input = nullptr;
    if (!dashboard && IsImageInput(*feeder)) {
        image_input = feeder;
    } else if (!dashboard && studio::IsImageStepType(feeder->type)) {
        for (int id : order)
            if (const gui::MLNode* n = Find(nodes, id); n && IsImageInput(*n)) {
                image_input = n;
                break;
            }
    }
    if (image_input) {
        plan.state = NodeResultPlan::State::Images;
        plan.images_gallery = image_input == feeder;
        plan.image_input_id = image_input->id;
        plan.image_input_name = image_input->name;
        const std::string dataset = Param(*image_input, "dataset_name");
        plan.images_loaded = !dataset.empty() && dataset_loaded && dataset_loaded(dataset);
        if (plan.images_loaded) plan.dataset_name = dataset;
        else if (Param(*image_input, "folder_path").empty() && Param(*image_input, "file_path").empty())
            plan.reason = image_input->name + " has no images yet: open it, choose the image folder and Apply.";
        else
            plan.reason = image_input->name + " is not loaded: open it and Apply, then Refresh.";
        return plan;
    }

    // A loaded Data Input is read as it is (no run).
    if (feeder->type == gui::NodeType::DataInput) {
        auto it = feeder->parameters.find("dataset_name");
        if (it != feeder->parameters.end() && !it->second.empty() && dataset_loaded && dataset_loaded(it->second)) {
            plan.state = NodeResultPlan::State::Loaded;
            plan.dataset_name = it->second;
            return plan;
        }
    }

    // The nearest node above that cannot run decides.
    for (int id : order) {
        const gui::MLNode* n = Find(nodes, id);
        std::string why;
        if (n && !Runnable(*n, &why)) {
            plan.state = NodeResultPlan::State::Unavailable;
            plan.reason = why;
            plan.alternative_id = FirstInput(id, links);
            if (const gui::MLNode* alt = Find(nodes, plan.alternative_id)) plan.alternative_name = alt->name;
            else plan.alternative_id = -1;
            return plan;
        }
    }

    // A sparse vectorizer: its Data Input runs alone; the materializer does the rest.
    if (feeder->type == gui::NodeType::CountVectorizer || feeder->type == gui::NodeType::TFIDFVectorizer) {
        auto format = feeder->parameters.find("output_format");
        std::string f = format == feeder->parameters.end() ? std::string() : format->second;
        for (char& c : f) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (f == "sparse") {
            plan.sparse = true;
            plan.closure_ids = sorted;
            for (int id : order) {
                const gui::MLNode* n = Find(nodes, id);
                if (n && n->type == gui::NodeType::DataInput) {
                    plan.source_input_id = id;
                    break;
                }
            }
            if (plan.source_input_id < 0) {
                plan.state = NodeResultPlan::State::Unavailable;
                plan.reason = feeder->name + " needs a Data Input above it.";
                return plan;
            }
            const gui::MLNode* input = Find(nodes, plan.source_input_id);
            auto ds = input->parameters.find("dataset_name");
            if (ds != input->parameters.end() && !ds->second.empty() && dataset_loaded && dataset_loaded(ds->second))
                plan.dataset_name = ds->second;
            nlohmann::json ij;
            ij["nodes"] = nlohmann::json::array();
            nlohmann::json nj;
            nj["id"] = input->id;
            nj["type"] = PipelineTypeName(input->type);
            nj["name"] = input->name;
            nj["parameters"] = nlohmann::json::object();
            for (const auto& [k, v] : input->parameters) nj["parameters"][k] = v;
            ij["nodes"].push_back(std::move(nj));
            ij["links"] = nlohmann::json::array();
            plan.input_pipeline_json = ij.dump();
            plan.state = NodeResultPlan::State::Run;
            plan.run_node_count = static_cast<int>(sorted.size());
            return plan;
        }
    }

    // Run only the closure: its nodes and the links between them.
    nlohmann::json j;
    j["nodes"] = nlohmann::json::array();
    for (int id : sorted) {
        const gui::MLNode* n = Find(nodes, id);
        nlohmann::json nj;
        nj["id"] = n->id;
        nj["type"] = PipelineTypeName(n->type);
        nj["name"] = n->name;
        nj["parameters"] = nlohmann::json::object();
        for (const auto& [k, v] : n->parameters) nj["parameters"][k] = v;
        j["nodes"].push_back(std::move(nj));
    }
    j["links"] = nlohmann::json::array();
    for (const auto& l : links) {
        if (!seen.count(l.from_node) || !seen.count(l.to_node)) continue;
        const gui::MLNode* from = Find(nodes, l.from_node);
        const gui::MLNode* to = Find(nodes, l.to_node);
        const int from_pin = PinIndex(from->outputs, l.from_pin), to_pin = PinIndex(to->inputs, l.to_pin);
        if (from_pin < 0 || to_pin < 0) continue;
        j["links"].push_back({{"start_node", l.from_node},
                              {"end_node", l.to_node},
                              {"start_pin_index", from_pin},
                              {"end_pin_index", to_pin}});
    }
    plan.state = NodeResultPlan::State::Run;
    plan.pipeline_json = j.dump();
    plan.run_node_count = static_cast<int>(sorted.size());
    return plan;
}

}  // namespace cyxwiz::plot
