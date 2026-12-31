// What a pipeline run registers is released when its nodes leave the graph
// (TOFIX160 P2): a node's own results go, a name another kept node uses
// stays, a Save output the user named stays, and ReleaseAll leaves only that.
#include "core/data_registry.h"
#include "core/data_budget.h"
#include "core/pipeline_executor.h"
#include "core/fitted_state_path.h"
#include "core/preprocessing_state.h"

#include <arrow/memory_pool.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

std::string JsonEscapePath(const std::string& path) {
    std::string escaped;
    for (char c : path) escaped += (c == '\\') ? "\\\\" : std::string(1, c);
    return escaped;
}

bool Held(const std::string& name) {
    return cyxwiz::DataRegistry::Instance().GetArrowDataset(name) != nullptr ||
           cyxwiz::DataRegistry::Instance().GetParquetBackedDataset(name) != nullptr;
}

}  // namespace

int main() try {
    namespace fs = std::filesystem;
    const fs::path work_dir = fs::temp_directory_path() /
        ("cyxwiz_run_release_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Check(fs::create_directory(work_dir), "fixture workspace must be unique");
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{cyxwiz::FittedStateIoPath(work_dir)};
#ifdef _WIN32
    // Both the directory and the unique staging file can exceed MAX_PATH.
    auto deep = work_dir;
    while (deep.native().size() < 270) deep /= "nested-preprocessing-artifacts";
    const auto artifact = (deep / "scale.cyxstate.json").string();
    cyxwiz::FittedPreprocessingState fitted;
    fitted.operator_name = "StandardScaler";
    fitted.fit_rows = 3;
    fitted.input_schema_fingerprint = "fixture";
    fitted.features.push_back({"value", "double", {{"mean", 2.0}}, {}});
    std::string io_error;
    if (!cyxwiz::SaveFittedPreprocessingState(artifact, fitted, io_error))
        throw std::runtime_error("deep save: " + io_error);
    cyxwiz::FittedPreprocessingState reloaded_state;
    if (!cyxwiz::LoadFittedPreprocessingState(artifact, fitted.operator_name, reloaded_state, io_error))
        throw std::runtime_error("deep load: " + io_error);
    Check(reloaded_state.features.at(0).numeric_values.at("mean") == 2.0, "deep fitted state must round trip");
    Check(!cyxwiz::SaveFittedPreprocessingState(artifact, fitted, io_error),
          "deep fitted state must not be overwritten");
    while (deep != work_dir) {
        fs::remove_all(cyxwiz::FittedStateIoPath(deep));
        deep = deep.parent_path();
    }
#endif
    const fs::path csv_path = work_dir / "input.csv";
    const fs::path parquet_path = work_dir / "converted.parquet";
    {
        std::ofstream csv(csv_path, std::ios::binary);
        csv << "id,value,label\n1,1.5,a\n2,2.5,b\n3,3.5,a\n";
    }

    // Data Input -> Data Convert -> Save (named by the user).
    const std::string graph_json =
        R"({"nodes":[)"
        R"({"id":1,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":2,"type":"DataConvert","name":"Convert","parameters":{)"
        R"("output_path":")" + JsonEscapePath(parquet_path.string()) +
        R"(","output_format":"parquet","overwrite":"true"}},)"
        R"({"id":3,"type":"SaveDataset","name":"Save","parameters":{"name":"kept_output"}})"
        R"(],"links":[{"start_node":1,"end_node":2},{"start_node":2,"end_node":3}]})";

    cyxwiz::PipelineExecutor executor;
    executor.SetIngestionCacheRoot((work_dir / "ingestion").string());
    Check(executor.ExecutePipeline(graph_json), "the pipeline runs: " + executor.GetLastError());
    Check(Held("ds_datainput_1"), "the run registered its copy of the input");
    Check(Held("ds_dataconvert_2"), "the run registered the convert step's output");
    Check(Held("kept_output"), "the run registered the Save output");

    // The convert step leaves the graph: its output goes, the rest stays.
    executor.ReleaseNodes({2});
    Check(!Held("ds_dataconvert_2"), "a released node's output is unregistered");
    Check(Held("ds_datainput_1"), "a kept node's result stays");
    Check(Held("kept_output"), "the Save output stays");
    Check(executor.NodeResults().count(2) == 0, "the released node's result is forgotten");

    // Releasing a node twice, or one never run, does nothing.
    executor.ReleaseNodes({2, 99});
    Check(Held("ds_datainput_1"), "releasing an unknown node touches nothing");

    // The graph is cleared: everything it registered goes, except what the user named.
    executor.ReleaseAll();
    Check(!Held("ds_datainput_1"), "ReleaseAll unregisters the input copy");
    Check(Held("kept_output"), "ReleaseAll keeps the user-named Save output");
    Check(executor.NodeResults().empty(), "ReleaseAll forgets every result");

    // A second run registers again (nothing stale left behind).
    Check(executor.ExecutePipeline(graph_json), "the pipeline runs again: " + executor.GetLastError());
    Check(Held("ds_datainput_1") && Held("ds_dataconvert_2"), "the second run registers its names again");

    cyxwiz::DataRegistry::Instance().ClearAllTabularDatasets();

    // Lifecycle (TOFIX160 P8): graph A loads and runs, graph B replaces it,
    // the project closes - the registry and Arrow's memory pool come back to
    // where they started.
    auto& registry = cyxwiz::DataRegistry::Instance();
    arrow::MemoryPool* pool = arrow::default_memory_pool();
    const int64_t baseline = pool->bytes_allocated();
    const fs::path big_csv = work_dir / "big.csv";
    {
        std::ofstream csv(big_csv, std::ios::binary);
        csv << "id,value,label\n";
        for (int i = 0; i < 100000; ++i) csv << i << ',' << (i * 0.5) << ",row" << (i % 97) << '\n';
    }
    const std::string graph_b =
        R"({"nodes":[{"id":1,"type":"DataInput","name":"Big","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(big_csv.string()) +
        R"(","type":"csv","has_header":"true"}}],"links":[]})";
    {
        cyxwiz::PipelineExecutor graph_a_run;
        graph_a_run.SetIngestionCacheRoot((work_dir / "ingestion").string());
        Check(graph_a_run.ExecutePipeline(graph_json), "graph A runs: " + graph_a_run.GetLastError());
        // Graph B replaces A on the canvas: A's run data goes (the editor's ReleaseAll).
        graph_a_run.ReleaseAll();
        Check(!Held("ds_datainput_1") && !Held("ds_dataconvert_2"), "graph A's run data is released");
    }
    {
        cyxwiz::PipelineExecutor graph_b_run;
        graph_b_run.SetIngestionCacheRoot((work_dir / "ingestion").string());
        Check(graph_b_run.ExecutePipeline(graph_b), "graph B runs: " + graph_b_run.GetLastError());
        Check(Held("ds_datainput_1"), "graph B's input is held");
        const auto loaded = registry.LoadedData();
        Check(loaded.memory_bytes > 1000000, "graph B's 100,000 rows are held in memory");
        Check(pool->bytes_allocated() > baseline + 1000000, "Arrow's pool holds them");
        // The project closes.
        registry.ClearAllTabularDatasets();
        graph_b_run.ReleaseAll();
    }
    Check(registry.LoadedData().entries.empty(), "nothing is held after the project closes");
    Check(pool->bytes_allocated() <= baseline + 256 * 1024,
          "Arrow's pool is back near its baseline (" + std::to_string(pool->bytes_allocated() - baseline) +
              " bytes over)");

    // Two executors ran the same graph (a run started while one ran): the
    // older one's release keeps the names the current one owns.
    {
        cyxwiz::PipelineExecutor older, current;
        older.SetIngestionCacheRoot((work_dir / "ingestion").string());
        current.SetIngestionCacheRoot((work_dir / "ingestion").string());
        Check(older.ExecutePipeline(graph_json), "older run: " + older.GetLastError());
        Check(current.ExecutePipeline(graph_json), "current run: " + current.GetLastError());
        const auto owned = current.OwnedNames();
        Check(owned.count("ds_datainput_1") && owned.count("ds_dataconvert_2"), "the current executor owns its names");
        Check(!owned.count("kept_output"), "a Save output is not owned for release");
        older.ReleaseAll(owned);
        Check(Held("ds_datainput_1") && Held("ds_dataconvert_2"), "the older release keeps the current run's names");
        current.ReleaseAll();
        Check(!Held("ds_datainput_1") && !Held("ds_dataconvert_2"), "the current release then frees them");
        registry.ClearAllTabularDatasets();
    }

    // A one-shot run (a plot's data) hands its names to an executor that
    // outlives it; deleting the node then frees them (its run copy stayed).
    {
        cyxwiz::PipelineExecutor owner;
        {
            cyxwiz::PipelineExecutor one_shot;
            one_shot.SetIngestionCacheRoot((work_dir / "ingestion").string());
            // Export passes through the convert result but is never cached.
            auto graph = nlohmann::json::parse(graph_json);
            graph["nodes"].push_back({{"id", 4}, {"type", "ExportCSV"}, {"name", "Export"},
                                      {"parameters", {{"file_path", (work_dir / "export.csv").string()}}}});
            graph["links"].push_back({{"start_node", 2}, {"end_node", 4}});
            Check(one_shot.ExecutePipeline(graph.dump()), "one-shot run: " + one_shot.GetLastError());
            owner.AdoptOwnership(one_shot);
            Check(one_shot.OwnedNames().empty(), "the one-shot run owns nothing after handing over");
            Check(one_shot.NodeResults().at(4) == "ds_dataconvert_2", "uncached export shares its input result");
            one_shot.ReleaseAll();
            Check(one_shot.NodeResults().empty() && one_shot.NodePinResults().empty(),
                  "a reset after handoff forgets uncached results too");
        }
        Check(Held("ds_datainput_1") && Held("ds_dataconvert_2"), "its names outlive the one-shot executor");
        const auto adopted = owner.OwnedNames();
        Check(adopted.count("ds_datainput_1") && adopted.count("ds_dataconvert_2") && !adopted.count("kept_output"),
              "the owner holds the run's names, not the Save output");
        owner.ReleaseNodes({1, 3, 99});
        Check(Held("kept_output"), "bulk release preserves a named Save output");
        Check(!Held("ds_datainput_1"), "releasing the deleted input frees its run copy");
        Check(Held("ds_dataconvert_2"), "another node's result stays");
        owner.ReleaseNodes({2});
        Check(Held("ds_dataconvert_2"), "the surviving export still owns the pass-through table");
        owner.ReleaseAll();
        Check(!Held("ds_dataconvert_2") && Held("kept_output"), "ReleaseAll frees the rest, the Save output stays");
        registry.ClearAllTabularDatasets();
    }

    // TOFIX260 R3: Data Output writes a file and passes the SQL result through.
    // Only Save publishes a separate registry entry that survives graph changes.
    for (bool adopt : {false, true}) {
        auto graph = nlohmann::json::parse(R"({
            "nodes":[
                {"id":1,"type":"DataInput","name":"Source","parameters":{"source_type":"file","type":"csv","has_header":"true"}},
                {"id":18,"type":"SaveDataset","name":"Save","parameters":{"name":"saved_view"}}
            ],
            "links":[{"start_node":12,"end_node":18}]
        })");
        graph["nodes"][0]["parameters"]["file_path"] = csv_path.string();
        for (int id : {12, 14, 16}) {
            graph["nodes"].push_back({{"id", id}, {"type", "SQLQuery"}, {"name", "View " + std::to_string(id)},
                                      {"parameters", {{"sql_contract_version", "1"}, {"input_alias", "input"},
                                                      {"query", "SELECT * FROM input"}}}});
            graph["nodes"].push_back({{"id", id + 1}, {"type", "DataOutput"}, {"name", "Export " + std::to_string(id)},
                                      {"parameters", {{"format", "parquet"}}}});
            graph["links"].push_back({{"start_node", id == 12 ? 1 : 12}, {"end_node", id}});
            graph["links"].push_back({{"start_node", id}, {"end_node", id + 1}});
        }
        const auto exports = work_dir / (adopt ? "adopted" : "direct");
        fs::create_directory(exports);
        cyxwiz::PipelineExecutor run;
        run.SetIngestionCacheRoot((work_dir / "ingestion").string());
        run.SetExportRoot(exports.string());
        if (!run.ExecutePipeline(graph.dump())) throw std::runtime_error("SQL export run: " + run.GetLastError());
        for (int id : {12, 14, 16}) {
            const auto name = "ds_sql_" + std::to_string(id);
            Check(Held(name) && run.NodeResults().at(id + 1) == name, "Data Output passes through " + name);
        }
        if (adopt) {
            cyxwiz::PipelineExecutor owner;
            owner.AdoptOwnership(run);
            run.ReleaseAll();
            owner.ReleaseNodes({12});
            Check(Held("ds_sql_12"), "a surviving Data Output still uses the SQL result");
            owner.ReleaseNodes({13});
            Check(!Held("ds_sql_12"), "removing the last Data Output releases its adopted SQL result");
            owner.ReleaseAll({"ds_sql_14"});
        } else {
            run.ReleaseAll();
        }
        Check(!Held("ds_sql_12") && !Held("ds_sql_16"), "graph replacement releases exported SQL results");
        Check(Held("ds_sql_14") == adopt, "only an explicit keep preserves an exported SQL result");
        Check(Held("saved_view"), "graph replacement preserves a named Save result");
        for (int id : {12, 14, 16})
            Check(fs::file_size(exports / ("ds_sql_" + std::to_string(id) + ".parquet")) > 0,
                  "graph replacement preserves each exported file");
        registry.ClearAllTabularDatasets();
    }

    // Training reads the canvas run's result while it is current (TOFIX178
    // S0-d): Data Input -> Standard Scaler -> Min-Max Scaler.
    {
        const auto graph = [&](const std::string& with_mean, const std::string& max) {
            return std::string(R"({"nodes":[)"
                               R"({"id":11,"type":"DataInput","name":"Input","parameters":{)"
                               R"("source_type":"file","file_path":")") + JsonEscapePath(csv_path.string()) +
                   R"(","type":"csv","has_header":"true"}},)"
                   R"({"id":12,"type":"StandardScaler","name":"Scale","parameters":{"columns":"value","with_mean":")" +
                   with_mean + R"(","with_std":"true"}},)"
                   R"({"id":13,"type":"MinMaxScaler","name":"Range","parameters":{"columns":"value","min":"0","max":")" +
                   max + R"("}}],"links":[{"start_node":11,"end_node":12},{"start_node":12,"end_node":13}]})";
        };
        cyxwiz::PipelineExecutor canvas;
        canvas.SetIngestionCacheRoot((work_dir / "ingestion").string());
        Check(!canvas.CurrentNodeResult(graph("true", "1"), 12), "nothing is current before a run");
        Check(canvas.ExecutePipeline(graph("true", "1")), "the canvas run: " + canvas.GetLastError());
        const std::string scaled = canvas.NodeResults().at(12);
        const auto current = canvas.CurrentNodeResult(graph("true", "1"), 12);
        Check(current && *current == scaled, "an unchanged step's result is current: " + scaled);
        const auto downstream_edit = canvas.CurrentNodeResult(graph("true", "2"), 12);
        Check(downstream_edit && *downstream_edit == scaled, "an edit after the step keeps it current");
        Check(!canvas.CurrentNodeResult(graph("false", "1"), 12), "an edit of the step makes it stale");
        Check(!canvas.CurrentNodeResult(graph("false", "1"), 13), "an edit before a step makes it stale");
        auto rewired = graph("true", "1");
        const std::string end = R"("end_node":12)";
        rewired.insert(rewired.find(end) + end.size(), R"(,"end_pin_index":1)");
        Check(!canvas.CurrentNodeResult(rewired, 12), "a different destination pin makes the result stale");
        Check(!canvas.CurrentNodeResult(rewired, 13), "a changed pin invalidates descendants");
        auto reverse = nlohmann::json::parse(graph("true", "1"));
        auto& list = reverse.at("nodes");
        list.at(0).swap(list.at(2));
        Check(canvas.CurrentNodeResult(reverse.dump(), 13).has_value(), "storage order preserves the cache");
        reverse.at("nodes").at(2).at("parameters")["has_header"] = "false";
        Check(!canvas.CurrentNodeResult(reverse.dump(), 13), "propagate changes through a reverse-ordered chain");
        auto merged = graph("true", "1");
        const std::string boundary = R"(true","with_std":"true)";
        merged.replace(merged.find(boundary), boundary.size(), "truewith_stdtrue");
        Check(!canvas.CurrentNodeResult(merged, 12), "parameter field boundaries matter to the cache");
        auto duplicate = graph("true", "1");
        duplicate.replace(duplicate.find(R"("id":13)"), 7, R"("id":12)");
        Check(!canvas.CurrentNodeResult(duplicate, 12), "ambiguous duplicate IDs cannot select cached output");
        Check(canvas.CurrentNodeResult(graph("true", "1"), 12) == scaled, "probing edits keeps the old result");
        Check(Held(scaled), "asking ran nothing and released nothing");
        cyxwiz::DataRegistry::Instance().UnloadDataset(scaled);
        Check(!canvas.CurrentNodeResult(graph("true", "1"), 12), "an unloaded result is not current");
        canvas.ReleaseAll();
        registry.ClearAllTabularDatasets();
    }

    // Run step submits only the ancestors of the selected step. The next
    // full run must notice the change even though the edited step is clean.
    {
        auto graph = nlohmann::json::parse(R"({
            "nodes":[
                {"id":44,"type":"SQLQuery","name":"Loose","parameters":{"sql_contract_version":"1","input_alias":"input","query":"SELECT * FROM input"}},
                {"id":43,"type":"SQLQuery","name":"Beta","parameters":{"sql_contract_version":"1","input_alias":"input","query":"SELECT * FROM input ORDER BY id"}},
                {"id":42,"type":"SQLQuery","name":"Alpha","parameters":{"sql_contract_version":"1","input_alias":"input","query":"SELECT * FROM input WHERE id >= 3"}},
                {"id":41,"type":"DataInput","name":"Source","parameters":{"source_type":"file","type":"csv","has_header":"true"}}
            ],
            "links":[{"start_node":41,"end_node":42},{"start_node":42,"end_node":43},{"start_node":43,"end_node":44}]
        })");
        graph["nodes"][3]["parameters"]["file_path"] = csv_path.string();
        cyxwiz::PipelineExecutor partial_run;
        partial_run.SetIngestionCacheRoot((work_dir / "partial").string());
        Check(partial_run.ExecutePipeline(graph.dump()), "full run before editing Alpha");
        Check(partial_run.GetNodeRunFacts().at(44).rows == 1, "one original row");
        graph["nodes"][2]["parameters"]["query"] = "SELECT * FROM input WHERE id >= 2";
        auto partial = graph;
        partial["nodes"].erase(0);
        partial["nodes"].erase(0);
        partial["links"].erase(2);
        partial["links"].erase(1);
        Check(partial_run.ExecutePipeline(partial.dump()), "run the edited Alpha only");
        Check(partial_run.GetNodeRunFacts().at(42).rows == 2, "two edited rows");
        Check(partial_run.CurrentNodeResult(graph.dump(), 42).has_value(), "partial result is current");
        const bool beta_stale = !partial_run.CurrentNodeResult(graph.dump(), 43);
        const bool loose_stale = !partial_run.CurrentNodeResult(graph.dump(), 44);
        Check(partial_run.ExecutePipeline(graph.dump()), "full run after a partial run");
        const auto facts = partial_run.GetNodeRunFacts();
        Check(facts.at(43).rows == 2 && facts.at(44).rows == 2, "both descendants must use the two edited rows");
        Check(beta_stale && loose_stale, "a partial run invalidates both downstream lookups");
        Check(partial_run.ExecutePipeline(partial.dump()) && partial_run.CurrentNodeResult(graph.dump(), 44),
              "an unchanged partial run keeps the full result current");
        partial_run.ReleaseAll();
        registry.ClearAllTabularDatasets();
    }

    // Two branches feed a pinned join. Refreshing only the right branch
    // must invalidate the join and its consumer, never its left sibling.
    {
        auto graph = nlohmann::json::parse(R"({
            "nodes":[
                {"id":55,"type":"SQLQuery","name":"After","parameters":{"sql_contract_version":"1","input_alias":"input","query":"SELECT * FROM input"}},
                {"id":54,"type":"SQLQuery","name":"Join","parameters":{"sql_contract_version":"1","input_aliases":"lhs,rhs","query":"SELECT l.id FROM lhs l JOIN rhs r ON l.id = r.id"}},
                {"id":53,"type":"SQLQuery","name":"Right","parameters":{"sql_contract_version":"1","input_alias":"input","query":"SELECT id FROM input WHERE id > 1"}},
                {"id":52,"type":"SQLQuery","name":"Left","parameters":{"sql_contract_version":"1","input_alias":"input","query":"SELECT id FROM input"}},
                {"id":51,"type":"DataInput","name":"Source","parameters":{"source_type":"file","type":"csv","has_header":"true"}}
            ],
            "links":[{"start_node":51,"end_node":53},{"start_node":51,"end_node":52},
                     {"start_node":53,"end_node":54,"start_pin_index":0,"end_pin_index":1},
                     {"start_node":52,"end_node":54,"start_pin_index":0,"end_pin_index":0},
                     {"start_node":54,"end_node":55}]
        })");
        graph["nodes"][4]["parameters"]["file_path"] = csv_path.string();
        cyxwiz::PipelineExecutor branches;
        branches.SetIngestionCacheRoot((work_dir / "join").string());
        Check(branches.ExecutePipeline(graph.dump()), "run both branches");
        auto shown = branches.GetNodeRunFacts();
        const auto left = shown.at(52).completion_id;
        const auto joined = shown.at(54).completion_id;
        Check(shown.at(55).rows == 2, "join returns the two matching rows");
        const auto run_right = [&](const char* sql) {
            graph["nodes"][2]["parameters"]["query"] = sql;
            const nlohmann::json partial{
                {"nodes", nlohmann::json::array({graph["nodes"][2], graph["nodes"][4]})},
                {"links", nlohmann::json::array({graph["links"][0]})}};
            const bool ok = branches.ExecutePipeline(partial.dump());
            branches.SyncNodeRunFacts(shown);
            return ok;
        };
        Check(run_right("SELECT id FROM input WHERE id > 2"), "refresh only the second join input");
        Check(shown.at(52).completion_id == left && !shown.at(52).stale && !shown.at(53).stale,
              "sibling remains current and the changed branch is fresh");
        Check(shown.at(54).completion_id == joined && shown.at(54).stale && shown.at(55).stale,
              "old join and descendant need a new run even with unchanged completion IDs");
        Check(!branches.CurrentNodeResult(graph.dump(), 55) && branches.CurrentNodeResult(graph.dump(), 52),
              "result lookup matches the indicators");
        Check(branches.ExecutePipeline(graph.dump()), "refresh the join and its consumer");
        branches.SyncNodeRunFacts(shown);
        Check(!shown.at(54).stale && !shown.at(55).stale && shown.at(55).rows == 1 &&
                  shown.at(54).completion_id != joined && shown.at(52).completion_id == left,
              "updated join replaces stale results without recomputing its sibling");
        Check(run_right("SELECT id FROM input WHERE id > 2") && !shown.at(55).stale,
              "an unchanged branch leaves the join current");
        Check(!run_right("SELECT missing_column FROM input") && shown.at(54).stale && shown.at(55).stale &&
                  !shown.at(53).error.empty() && !shown.at(52).stale,
              "failed partial run must not leave an earlier success current downstream");
        branches.ReleaseAll();
        registry.ClearAllTabularDatasets();
    }

    // The runtime memory guard (TOFIX178 S0-e2): a step during which the
    // process grows by the safe budget stops with the numbers. The probe
    // reports 1 TB of growth after the step starts.
    {
        const std::string scale =
            R"({"nodes":[{"id":21,"type":"DataInput","name":"Input","parameters":{)"
            R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
            R"(","type":"csv","has_header":"true"}},)"
            R"({"id":22,"type":"StandardScaler","name":"Scale","parameters":{"columns":"value"}}],)"
            R"("links":[{"start_node":21,"end_node":22}]})";
        cyxwiz::PipelineExecutor guarded;
        guarded.SetIngestionCacheRoot((work_dir / "ingestion_guard").string());
        int reads = 0;
        guarded.SetProcessMemoryProbe([&reads] {
            cyxwiz::ProcessMemorySnapshot snapshot;
            snapshot.detected = true;
            snapshot.resident_bytes = (1ULL << 30) + (reads++ == 0 ? 0 : (1ULL << 40));
            return snapshot;
        });
        const bool ran = guarded.ExecutePipeline(scale);
        const std::string error = guarded.GetLastError();
        Check(!ran && error.find("the memory guard stopped 'Scale'") != std::string::npos,
              "the guard stops the step with its reason: " + error);
        Check(error.find("Sample Rows") != std::string::npos, "the reason says what to do");
        guarded.ReleaseAll();
        cyxwiz::PipelineExecutor unguarded;
        unguarded.SetIngestionCacheRoot((work_dir / "ingestion_guard").string());
        Check(unguarded.ExecutePipeline(scale), "the same step runs when memory stays: " + unguarded.GetLastError());
        unguarded.ReleaseAll();
        registry.ClearAllTabularDatasets();
    }

    // Unload from memory frees a dataset from every map (TOFIX160 P6).
    const auto table = cyxwiz::DataRegistry::Instance().LoadCSVToArrow(big_csv.string(), "unload_me");
    Check(table != nullptr && Held("unload_me"), "a dataset is loaded to unload");
    registry.UnloadDataset("unload_me");
    Check(!Held("unload_me"), "UnloadDataset removes an Arrow dataset");

    std::cout << "test_pipeline_run_release: all checks passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
