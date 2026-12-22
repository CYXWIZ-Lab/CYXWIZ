#include "training_input_preparation.h"
#include "training_input_graph.h"
#include "held_training_input.h"

// The executor-dependent half (TOFIX178 S0-f2): the graph as the executor
// reads it, and a run of the steps above a node.

#include "arrow_dataset.h"
#include "data_registry.h"
#include "pipeline_executor.h"
#include "pipeline_runtime_capabilities.h"
#include "pipeline_type_names.h"
#include "prepared_data_cache.h"
#include "sparse_feature_dataset.h"

#include <spdlog/spdlog.h>

#include <set>

namespace cyxwiz {

using namespace training_input;

namespace {

// The preparation path uses the full graph's partition policy, even when
// only a slice runs. Supplied sources join the slice without extra edges.
bool WritePipeline(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                   const NodeIndex& index, const std::optional<TrainingSplitPolicy>& policy,
                   nlohmann::json& pipeline_json, std::string& error, const std::set<int>* slice = nullptr) {
    error.clear();
    nlohmann::json::array_t steps, wires;
    steps.reserve(slice ? slice->size() : nodes.size());
    if (!slice) wires.reserve(links.size());
    const bool supplied = slice && policy && policy->Supplies() && slice->count(policy->training_input);
    for (const auto& node : nodes) {
        if (IsVisualizationNode(node.type)) continue;
        if (slice) {
            const bool extra = supplied && (node.id == policy->validation_input || node.id == policy->test_input);
            if (!slice->count(node.id) && !extra) continue;
            if (IsTrainingOnlyNode(node.type)) {
                error = "Training-only node " + std::to_string(node.id) + " cannot run as a preparation step";
                return false;
            }
        }
        nlohmann::json step;
        step["id"] = node.id;
        step["type"] = PipelineTypeName(node.type);
        step["name"] = node.name;
        step["parameters"] = node.parameters;
        steps.push_back(std::move(step));
    }
    const auto append = [&](const gui::MLNode& from, const gui::MLNode& to, int output, int input) {
        nlohmann::json wire;
        wire["start_node"] = from.id;
        wire["end_node"] = to.id;
        wire["start_pin_index"] = output;
        wire["end_pin_index"] = input;
        wires.push_back(std::move(wire));
    };
    if (!index.VisitLinks(links, append, error, slice)) return false;

    // Preserve the caller's lineage fields. A previous graph's partition
    // policy must never survive a successful rewrite without a split.
    pipeline_json["nodes"] = std::move(steps);
    pipeline_json["links"] = std::move(wires);
    if (policy) pipeline_json["training_split"] = TrainingSplitPolicyJson(*policy);
    else pipeline_json.erase("training_split");
    return true;
}

}  // namespace

bool PipelineJsonFromGraph(const std::vector<gui::MLNode>& nodes,
                           const std::vector<gui::NodeLink>& links,
                           nlohmann::json& pipeline_json,
                           std::string& error) {
    return WritePipeline(nodes, links, NodeIndex(nodes), TrainingSplitPolicyOf(nodes, links), pipeline_json, error);
}

PreparedStepResult PrepareStepResult(const std::vector<gui::MLNode>& nodes,
                             const std::vector<gui::NodeLink>& links,
                             int node,
                             DataRegistry& registry,
                             const StepRunRoots& roots,
                             const MaterializationCacheConfig& cache_config,
                             const std::function<bool()>& cancelled,
                             const std::function<void(float, const std::string&)>& progress,
                             PipelineExecutor* keep_owner) {
    PreparedStepResult out;
    const NodeIndex index(nodes);
    const gui::MLNode* target = index.Find(node);
    if (!target) {
        out.error = "the step is not in the graph";
        return out;
    }
    const std::set<int> slice = Upstream(links, node);
    const gui::MLNode* source = nullptr;
    for (const int id : slice)
        if (const gui::MLNode* n = index.Find(id); n && IsSource(*n)) source = n;

    const PreparedDataKey key = ComputePreparedDataKey(nodes, links, node, registry, roots.project);
    // What the training table is made from, as the run starts (for Compile's
    // look at its columns, held_training_input.h).
    const TrainingInputRunStart run_start =
        node == TrainingInputFeeder(nodes, links) ? TrainingInputRunStartOf(nodes, links) : TrainingInputRunStart{};
    // A Data Input, or a path the pipeline run cannot make (images): its data
    // unchanged, as training reads it.
    if (IsSource(*target) || !key.table_path) {
        out.dataset = source ? DatasetName(*source) : std::string();
        out.ok = !out.dataset.empty();
        if (!out.ok) out.error = "no Data Input feeds '" + target->name + "'";
        else if (!IsSource(*target)) spdlog::info("Steps before '{}' left to training: {}", target->name, key.reason);
        return out;
    }

    if (ProbePreparedData(cache_config, key)) {
        if (progress) progress(0.1f, "Loading the prepared data from disk");
        std::string error;
        if (const auto loaded =
                LoadPreparedData(cache_config, key, registry, "prepared_" + key.key.substr(0, 16), &error)) {
            out.ok = true;
            out.from_disk = true;
            out.dataset = *loaded;
            KeepTrainingInputTable(run_start, out.dataset);
            return out;
        }
        spdlog::warn("The prepared data on disk could not be used ({}); running the steps", error);
    }

    // The steps before `node` (training-only nodes never are), in a run of
    // their own, with the graph's split (the Split is not in the run): the
    // steps learn from its Train rows, and the supplied Validation / Test
    // inputs run too, so the steps transform their rows (TOFIX178 S0-g4).
    const auto policy = TrainingSplitPolicyOf(nodes, links);
    nlohmann::json pipeline_json;
    if (!WritePipeline(nodes, links, index, policy, pipeline_json, out.error, &slice)) return out;

    PipelineExecutor executor;
    executor.SetArtifactRoot(roots.artifacts);
    executor.SetExportRoot(roots.exports);
    executor.SetIngestionCacheRoot(roots.ingestion_cache);
    executor.SetProjectRoot(roots.project);
    executor.SetProgressCallback([&executor, &cancelled, &progress](float value, const std::string& message) {
        if (cancelled && cancelled()) executor.RequestCancel();
        if (progress) progress(value, message);
    });
    const bool ran = executor.ExecutePipeline(pipeline_json.dump());
    out.ran = true;
    if (cancelled && cancelled()) {
        out.cancelled = true;
        executor.ReleaseAll();
        return out;
    }
    const auto result = executor.NodeResults().find(node);
    if (!ran || result == executor.NodeResults().end() || result->second.empty()) {
        out.error = executor.GetLastError().empty() ? "'" + target->name + "' gave no result" : executor.GetLastError();
        executor.ReleaseAll();
        return out;
    }
    out.ok = true;
    out.dataset = result->second;
    KeepTrainingInputTable(run_start, out.dataset);

    if (key.cacheable) {
        std::string error;
        const bool kept = SavePreparedResult(cache_config, key, registry, out.dataset, &error);
        if (kept) spdlog::info("'{}' is kept on disk for the next session", out.dataset);
        else spdlog::debug("'{}' not kept on disk: {}", out.dataset, error);
    }
    // The other steps' results go now; the result stays (with its owner).
    if (keep_owner) keep_owner->AdoptOwnership(executor);
    else executor.ReleaseAll({out.dataset});
    return out;
}

}  // namespace cyxwiz
