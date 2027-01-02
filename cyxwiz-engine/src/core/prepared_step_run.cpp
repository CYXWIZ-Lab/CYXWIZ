#include "training_input_preparation.h"
#include "training_input_graph.h"
#include "held_training_input.h"

// The executor-dependent half (TOFIX178 S0-f2): the graph as the executor
// reads it, and a run of the steps above a node.

#include "arrow_dataset.h"
#include "data_registry.h"
#include "dataset_catalog.h"
#include "pipeline_executor.h"
#include "pipeline_runtime_capabilities.h"
#include "pipeline_type_names.h"
#include "prepared_data_cache.h"
#include "sparse_feature_dataset.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <limits>
#include <map>
#include <set>
#include <utility>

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
        if (IsOutsideTheModel(node.type)) continue;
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

// The graph under node ids of its own, all above its highest id, so a run
// with another split registers its tables (named by node id) under names no
// canvas result has. Each call takes the next block of ids.
struct OwnIds {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    int offset = 0;
};

OwnIds WithOwnIds(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    static std::atomic<int> runs{0};
    int highest = 0;
    for (const auto& n : nodes) highest = std::max(highest, n.id);
    const int block = highest + 1;
    const int turn = 1 + runs.fetch_add(1) % 1000;
    OwnIds own;
    own.offset = block <= std::numeric_limits<int>::max() / 1002 ? block * turn : block;
    own.nodes = nodes;
    own.links = links;
    for (auto& n : own.nodes) n.id += own.offset;
    for (auto& link : own.links) {
        link.from_node += own.offset;
        link.to_node += own.offset;
    }
    return own;
}

// How a run of the steps up to a node ended.
struct StepRun {
    int offset = 0;       // its node ids are the graph's plus this
    bool ran = false;     // the pipeline run started
    bool cancelled = false;
    std::string dataset;  // the node's result, when there is one
    std::string error;    // why there is none ("" when cancelled)
    std::map<int, PipelineNodeRunFacts> observations;  // what each step ran, when asked for
};

// The steps up to `target` (training-only nodes never are) run on `executor`:
// as the graph's own, or with `scratch` under node ids of their own and with
// every file they write below that folder (StepRunOverride). Without a result
// what the run registered is released here.
StepRun RunSteps(PipelineExecutor& executor, const std::vector<gui::MLNode>& nodes,
                 const std::vector<gui::NodeLink>& links, const gui::MLNode& target,
                 std::optional<TrainingSplitPolicy> policy, const std::filesystem::path* scratch,
                 const StepRunRoots& roots, const std::function<bool()>& cancelled,
                 const std::function<void(float, const std::string&)>& progress, bool capture_steps = false) {
    StepRun run;
    OwnIds own;
    if (scratch) {
        own = WithOwnIds(nodes, links);
        run.offset = own.offset;
        if (policy) {
            for (int* id : {&policy->training_input, &policy->validation_input, &policy->test_input})
                if (*id >= 0) *id += own.offset;
        }
    }
    const std::vector<gui::MLNode>& run_nodes = scratch ? own.nodes : nodes;
    const std::vector<gui::NodeLink>& run_links = scratch ? own.links : links;
    const int run_node = target.id + run.offset;
    const std::set<int> slice = Upstream(run_links, run_node);
    nlohmann::json pipeline_json;
    if (!WritePipeline(run_nodes, run_links, NodeIndex(run_nodes), policy, pipeline_json, run.error, &slice))
        return run;

    executor.SetArtifactRoot(scratch ? (*scratch / "artifacts").string() : roots.artifacts);
    executor.SetExportRoot(scratch ? (*scratch / "exports").string() : roots.exports);
    executor.KeepWritesUnderRoots(scratch != nullptr);
    executor.SetIngestionCacheRoot(roots.ingestion_cache);
    executor.SetProjectRoot(roots.project);
    executor.SetProgressCallback([&executor, &cancelled, &progress](float value, const std::string& message) {
        if (cancelled && cancelled()) executor.RequestCancel();
        if (progress) progress(value, message);
    });
    const bool finished = executor.ExecutePipeline(pipeline_json.dump());
    executor.SetProgressCallback({});  // the executor outlives what it refers to
    run.ran = true;
    if (capture_steps) run.observations = executor.GetNodeRunFacts();
    if (cancelled && cancelled()) {
        run.cancelled = true;
        executor.ReleaseAll();
        return run;
    }
    const auto result = executor.NodeResults().find(run_node);
    if (!finished || result == executor.NodeResults().end() || result->second.empty()) {
        run.error = executor.GetLastError().empty() ? "'" + target.name + "' gave no result" : executor.GetLastError();
        executor.ReleaseAll();
        return run;
    }
    run.dataset = result->second;
    return run;
}

// What each step of a finished run ran and made, read before the run is
// released. False with `error` when a table is not in memory.
bool ReadSteps(PipelineExecutor& executor, const NodeIndex& index, const StepRun& run, StepRunCapture& out,
               std::string& error) {
    const auto facts = executor.GetNodeRunFacts();
    std::vector<std::pair<const gui::MLNode*, const PipelineNodeRunFacts*>> ran;
    for (const auto& [id, step_facts] : facts)
        if (const gui::MLNode* step = index.Find(id - run.offset)) ran.emplace_back(step, &step_facts);
    // The Data Inputs, then the steps as they finished: each one after the
    // steps it read.
    std::sort(ran.begin(), ran.end(), [](const auto& a, const auto& b) {
        return std::pair(!IsSource(*a.first), a.second->completion_id) <
               std::pair(!IsSource(*b.first), b.second->completion_id);
    });

    auto& registry = DataRegistry::Instance();
    // Dataset -> the step it is from and its output pin. The first one keeps
    // it: a Data Output hands on the table it was given.
    std::map<std::string, std::pair<int, int>> made_by;
    for (const auto& [step, step_facts] : ran) {
        const int run_id = step->id + run.offset;
        const std::string dataset = executor.ResultAsRead(run_id);
        if (registry.GetParquetBackedDataset(dataset)) {
            error = "'" + step->name + "' keeps its table on disk, and this run hands its tables back in memory. Raise "
                    "Data budget (MB) in Preferences > General, or use fewer rows.";
            return false;
        }
        CapturedStep captured;
        captured.node = step->id;
        if (const auto table = registry.GetArrowDataset(dataset)) captured.table = table->GetArrowTable();
        captured.fitted_state = step_facts->fitted_state;
        // A step that fits values lists their file here as well: no model.
        if (const auto model = executor.ModelArtifacts().find(run_id);
            model != executor.ModelArtifacts().end() && model->second != step_facts->fitted_state)
            captured.model_file = model->second;
        captured.outcome = step_facts->outcome;
        if (step_facts->sql) {
            captured.sql = step_facts->sql->sql;
            for (const auto& [name, read] : step_facts->sql->inputs) {
                const auto maker = made_by.find(read);
                if (maker == made_by.end()) {
                    error = "the query of '" + step->name + "' reads '" + name + "', a table none of the steps made";
                    return false;
                }
                captured.sql_inputs.push_back({name, maker->second.first, maker->second.second});
            }
        }
        made_by.emplace(dataset, std::pair(step->id, 0));
        for (const auto& [pin, pin_dataset] : step_facts->pin_outputs)
            made_by.emplace(pin_dataset, std::pair(step->id, pin));
        out.steps.push_back(std::move(captured));
    }
    return true;
}

// The names in the data registry now.
std::set<std::string> RegisteredNames() {
    std::set<std::string> names;
    for (const auto& item : DataRegistry::Instance().CatalogItems()) names.insert(item.name);
    return names;
}

// Releases what a run left behind: a step that fails after it registered its
// table leaves it with no owner, and a Data Output keeps the one it hands on.
// Theirs are the names new since `before` with one of the run's own node ids
// in them ("ds_fillmissing_1003", "ds_operator_..._1003_pin2").
void RemoveLeftTables(const std::set<std::string>& before, const std::vector<gui::MLNode>& nodes, int offset) {
    const auto is_of_run = [&](const std::string& name) {
        for (const auto& node : nodes) {
            const std::string id = "_" + std::to_string(node.id + offset);
            for (size_t at = name.find(id); at != std::string::npos; at = name.find(id, at + 1)) {
                const size_t end = at + id.size();
                if (end == name.size() || !std::isdigit(static_cast<unsigned char>(name[end]))) return true;
            }
        }
        return false;
    };
    for (const auto& name : RegisteredNames())
        if (!before.count(name) && is_of_run(name)) DataRegistry::Instance().UnregisterTabularDataset(name);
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
                             PipelineExecutor* keep_owner,
                             const StepRunOverride* run_override, bool capture_steps) {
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

    // A run with another split neither reads nor writes the cache.
    if (!run_override && ProbePreparedData(cache_config, key)) {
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

    // With the graph's split (the Split is not in the run): the steps learn
    // from its Train rows, and the supplied Validation / Test inputs run too,
    // so the steps transform their rows (TOFIX178 S0-g4). Or with another one.
    const std::optional<TrainingSplitPolicy> policy =
        run_override ? std::optional<TrainingSplitPolicy>(run_override->policy) : TrainingSplitPolicyOf(nodes, links);
    PipelineExecutor executor;
    const StepRun run = RunSteps(executor, nodes, links, *target, policy,
                                 run_override ? &run_override->scratch : nullptr, roots, cancelled, progress, capture_steps);
    out.ran = run.ran;
    out.observations = run.observations;
    out.cancelled = run.cancelled;
    out.error = run.error;
    if (run.dataset.empty()) return out;
    out.ok = true;
    out.dataset = run.dataset;
    for (const auto& [id, facts] : executor.GetNodeRunFacts())
        if (!facts.outcome.empty()) out.outcomes[id - run.offset] = facts.outcome;
    if (run_override) {
        if (keep_owner) keep_owner->AdoptOwnership(executor);
        else executor.ReleaseAll({out.dataset});
        return out;
    }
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

bool CaptureStepRun(const std::vector<gui::MLNode>& nodes,
                    const std::vector<gui::NodeLink>& links,
                    int node,
                    const std::optional<TrainingSplitPolicy>& policy,
                    const StepRunRoots& roots,
                    const std::filesystem::path& scratch,
                    const std::function<bool()>& cancelled,
                    StepRunCapture& out,
                    std::string& error) {
    out = {};
    error.clear();
    const NodeIndex index(nodes);
    const gui::MLNode* target = index.Find(node);
    if (!target) {
        error = "the step is not in the graph";
        return false;
    }
    const std::set<std::string> before = RegisteredNames();
    PipelineExecutor executor;
    const StepRun run = RunSteps(executor, nodes, links, *target, policy, &scratch, roots, cancelled, {});
    if (run.cancelled) error = "the run was cancelled";
    else if (run.dataset.empty()) error = run.error;
    else ReadSteps(executor, index, run, out, error);
    executor.ReleaseAll();
    RemoveLeftTables(before, nodes, run.offset);

    const auto last = std::find_if(out.steps.begin(), out.steps.end(),
                                   [node](const CapturedStep& step) { return step.node == node; });
    if (last != out.steps.end()) out.table = last->table;
    if (error.empty() && !out.table) error = "'" + target->name + "' gives no table";
    if (error.empty()) return true;
    out = {};
    return false;
}

}  // namespace cyxwiz
