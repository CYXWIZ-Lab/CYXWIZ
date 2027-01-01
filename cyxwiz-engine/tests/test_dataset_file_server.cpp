// Remote jobs ship whole dataset files (TOFIX118 P2): the Engine's
// DatasetFileServer plans a job from its graph, serves the training inputs in
// ordered SHA-256-checked chunks (resumable), keeps a supplied Test input on
// the Engine, and the node side binds the received file into the graph and
// trains it with RunGraphTrainingJob.
#include "../src/core/arrow_dataset.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_training_job.h"
#include "../src/core/sha256_digest.h"
#include "../src/network/dataset_file_server.h"
#include "causal_lm_token_window_fixture.h"
#include "paired_speech_graph_test_util.h"
#include "route_qualification_test_fixture.h"

#include <nlohmann/json.hpp>

#include <arrow/api.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef STATUS_ERROR
#undef STATUS_ERROR
#endif

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

bool Contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

struct WorkDirectory {
    fs::path path;

    WorkDirectory() {
        const auto temporary = fs::absolute(fs::temp_directory_path());
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int attempt = 0; attempt < 32; ++attempt) {
            path = temporary /
                   ("cyxwiz_dataset_file_server_" + std::to_string(stamp) + "_" + std::to_string(attempt));
            if (fs::create_directory(path)) return;
        }
        throw std::runtime_error("could not create an isolated dataset file server fixture");
    }
    WorkDirectory(const WorkDirectory&) = delete;
    WorkDirectory& operator=(const WorkDirectory&) = delete;

    ~WorkDirectory() {
        std::error_code ec;
        fs::remove_all(path, ec);  // Only the directory created exclusively by this instance.
    }
};

const std::string kTrain = "tiny_causal_lm_tokens";
const std::string kTest = "tiny_causal_lm_heldout";

// The token-window graph with a supplied Test input on Data Split's third pin.
nlohmann::json GraphWithTestInput(const fs::path& root) {
    nlohmann::json graph = cyxwiz::test::LoadTokenWindowGraph(root);
    nlohmann::json test_input;
    for (const auto& node : graph["nodes"]) {
        if (node.value("id", 0) == 1) test_input = node;
    }
    test_input["id"] = 21;
    test_input["name"] = "Held-out tokens";
    test_input["parameters"]["dataset_name"] = kTest;
    graph["nodes"].push_back(test_input);
    graph["links"].push_back({{"id", 41}, {"from_node", 21}, {"from_pin", 0}, {"from_pin_index", 0},
                              {"to_node", 3}, {"to_pin", 0}, {"to_pin_index", 2}, {"link_type", 0}});
    return graph;
}

struct Received {
    std::vector<cyxwiz::protocol::DatasetFileChunk> chunks;
    std::string bytes;
};

Received Request(network::DatasetFileServer& server, const std::string& job, const std::string& dataset,
                 int64_t offset = 0, size_t chunk_bytes = 256) {
    cyxwiz::protocol::DatasetFileRequest request;
    request.set_job_id(job);
    request.set_dataset_name(dataset);
    request.set_offset(offset);
    request.set_request_id(7);
    Received received;
    server.HandleRequest(
        request,
        [&received](const cyxwiz::protocol::DatasetFileChunk& chunk) {
            received.chunks.push_back(chunk);
            received.bytes += chunk.data();
            return true;
        },
        chunk_bytes);
    return received;
}

void CheckErrorCallback(network::DatasetFileServer& server, const std::string& job,
                        const std::string& dataset, int code) {
    cyxwiz::protocol::DatasetFileRequest request;
    request.set_job_id(job);
    request.set_dataset_name(dataset);
    request.set_request_id(23);

    std::promise<bool> observed;
    auto ready = observed.get_future();
    std::thread probe;
    int calls = 0;
    bool verified = false;
    const bool accept = code != 1004;
    const bool sent = server.HandleRequest(request, [&](const cyxwiz::protocol::DatasetFileChunk& chunk) {
        if (++calls != 1) return false;
        // Prove the lock is available before reentering on this thread. On a
        // regression, return first so the blocked probe can finish and join.
        probe = std::thread([&] { observed.set_value(server.HasJob(job)); });
        if (ready.wait_for(std::chrono::seconds(2)) != std::future_status::ready) return false;
        const bool present = server.HasJob(job);
        if (code == 1004) server.UnregisterJob(job);
        verified = ready.get() == present && present == (code != 1001) &&
                   chunk.status() == cyxwiz::protocol::STATUS_ERROR && chunk.error().code() == code &&
                   chunk.request_id() == 23 && chunk.dataset_name() == dataset && chunk.last() &&
                   chunk.data().empty() && !chunk.error().message().empty();
        return accept;
    });
    if (probe.joinable()) probe.join();
    Check(calls == 1 && verified && sent == accept,
          "error " + std::to_string(code) + " allows job lookup and preserves the send result");
}

void CheckDistinctExports(const fs::path& root, const fs::path& work,
                          std::map<std::string, std::shared_ptr<cyxwiz::ArrowDataset>>& loaded) {
    // Fixed-width scalar tables have equal serialized lengths and different
    // values, catching replacement with an old hash even when file sizes match.
    const auto scalar_dataset = [](int32_t value, const std::string& name) {
        arrow::Int32Builder builder;
        if (!builder.Append(value).ok()) throw std::runtime_error("build scalar export fixture");
        std::shared_ptr<arrow::Array> values;
        if (!builder.Finish(&values).ok()) throw std::runtime_error("finish scalar export fixture");
        auto table = arrow::Table::Make(arrow::schema({arrow::field("value", arrow::int32())}), {values});
        return std::make_shared<cyxwiz::ArrowDataset>(table, name);
    };
    const std::vector<std::shared_ptr<cyxwiz::ArrowDataset>> datasets{
        loaded.at(kTrain), loaded.at(kTest),
        scalar_dataset(17, "first_scalar"), scalar_dataset(29, "second_scalar")};
    std::vector<std::string> expected_bytes, expected_sha;
    for (size_t i = 0; i < datasets.size(); ++i) {
        const fs::path expected = work / ("expected_" + std::to_string(i) + ".arrow");
        if (!datasets[i]->ExportFeather(expected.string())) {
            Check(false, "could not export the expected dataset fixture");
            return;
        }
        std::string digest, error;
        if (!cyxwiz::Sha256File(expected, digest, error)) {
            Check(false, "could not hash the expected dataset fixture: " + error);
            return;
        }
        expected_bytes.push_back(cyxwiz::test::ReadText(expected));
        expected_sha.push_back(std::move(digest));
    }
    Check(expected_bytes[0].size() != expected_bytes[1].size(), "different-size export fixtures");
    Check(expected_bytes[2].size() == expected_bytes[3].size() && expected_bytes[2] != expected_bytes[3],
          "equal-size export fixtures contain different bytes");

    const std::string long_name(260, 'x');
    const std::vector<std::pair<std::string, std::string>> names{
        {"a.b", "a b"}, {"x.y", "x y"}, {"Train", "train"},
        {"audio/clip", "audio\\clip"}, {"CON", "con"}, {long_name + ".a", long_name + " a"}};
    for (size_t case_index = 0; case_index < names.size(); ++case_index) {
        const auto& [first, second] = names[case_index];
        const size_t fixture = case_index == 0 ? 0 : 2;
        loaded[first] = datasets[fixture];
        loaded[second] = datasets[fixture + 1];
        auto graph = GraphWithTestInput(root);
        nlohmann::json validation;
        for (auto& node : graph["nodes"]) {
            if (node.value("id", 0) != 1) continue;
            node["parameters"]["dataset_name"] = first;
            validation = node;
        }
        validation["id"] = 20;
        validation["parameters"]["dataset_name"] = second;
        graph["nodes"].push_back(validation);
        graph["links"].push_back({{"id", 40}, {"from_node", 20}, {"from_pin", 0}, {"from_pin_index", 0},
                                  {"to_node", 3}, {"to_pin", 0}, {"to_pin_index", 1}, {"link_type", 0}});
        const auto cache = work / ("distinct_exports_" + std::to_string(case_index));
        network::DatasetFileServer server;
        std::string error;
        const bool registered = server.RegisterJob("distinct_exports", graph.dump(), cache, error);
        Check(registered, "distinct dataset names register: " + error);
        if (!registered) return;
        auto check_request = [&](const std::string& name, size_t expected_index, int64_t offset) {
            const Received received = Request(server, "distinct_exports", name, offset);
            bool valid = !received.chunks.empty();
            int64_t position = offset;
            for (size_t i = 0; i < received.chunks.size(); ++i) {
                const auto& chunk = received.chunks[i];
                valid = valid && chunk.status() == cyxwiz::protocol::STATUS_SUCCESS &&
                        chunk.dataset_name() == name && chunk.request_id() == 7 && chunk.format() == "arrow_ipc" &&
                        chunk.offset() == position && chunk.last() == (i + 1 == received.chunks.size()) &&
                        chunk.total_size() == static_cast<int64_t>(expected_bytes[expected_index].size()) &&
                        chunk.sha256() == expected_sha[expected_index];
                position += static_cast<int64_t>(chunk.data().size());
            }
            Check(valid && received.bytes == expected_bytes[expected_index].substr(static_cast<size_t>(offset)),
                  "case " + std::to_string(case_index) + ": original name, bytes and hash survive offset " +
                      std::to_string(offset));
        };
        for (int round = 0; round < 2; ++round) {
            check_request(first, fixture, 0);
            check_request(second, fixture + 1, 0);
            check_request(first, fixture, 64);
            check_request(second, fixture + 1, 64);
        }
        size_t exports = 0;
        for (const auto& entry : fs::directory_iterator(cache)) {
            if (entry.is_regular_file() && entry.path().extension() == ".arrow") ++exports;
        }
        Check(exports == 2, "distinct names have two export files on this filesystem");
        server.UnregisterJob("distinct_exports");
        Check(!fs::exists(cache), "both distinct exports removed on unregister");
        loaded.erase(first);
        loaded.erase(second);
    }
}

}  // namespace

int main() {
    const fs::path root = CYXWIZ_SOURCE_ROOT;
    const WorkDirectory fixture;
    const fs::path& work = fixture.path;
    const fs::path parquet = work / "tokens.parquet";
    const fs::path heldout = work / "heldout.parquet";
    if (!cyxwiz::test::WriteTokenWindows(root, parquet, 0, 8) ||
        !cyxwiz::test::WriteTokenWindows(root, heldout, 8, 2)) {
        std::cerr << "could not write the Parquet fixture\n";
        return EXIT_FAILURE;
    }
    cyxwiz::test::InstallQualifiedRouteSnapshot();

    // The Engine registry, as the catalog the graph compiler reads.
    std::map<std::string, std::shared_ptr<cyxwiz::ArrowDataset>> loaded;
    loaded[kTrain] = cyxwiz::ArrowDataset::FromParquet(parquet.string(), kTrain);
    loaded[kTest] = cyxwiz::ArrowDataset::FromParquet(heldout.string(), kTest);
    cyxwiz::GraphDatasetCatalog catalog;
    catalog.arrow_dataset = [&loaded](const std::string& name) -> std::shared_ptr<cyxwiz::ArrowDataset> {
        const auto it = loaded.find(name);
        return it == loaded.end() ? nullptr : it->second;
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);

    const std::string graph = GraphWithTestInput(root).dump();

    std::cout << "plans the job from its graph\n";
    {
        cyxwiz::GraphJobDatasetPlan plan;
        std::string error;
        Check(cyxwiz::PlanGraphJobDatasets(graph, plan, error), "plan ok " + error);
        Check(plan.ship == std::vector<std::string>{kTrain}, "ships only the training input");
        Check(plan.kept_private == std::vector<std::string>{kTest}, "Test input stays on the Engine");

        nlohmann::json with_scaler = GraphWithTestInput(root);
        with_scaler["nodes"].push_back({{"id", 90}, {"type", static_cast<int>(gui::NodeType::StandardScaler)},
                                        {"name", "Scale"}, {"parameters", nlohmann::json::object()}});
        Check(!cyxwiz::PlanGraphJobDatasets(with_scaler.dump(), plan, error) &&
                  Contains(error, "data preparation step"),
              "graph with a preparation step refused: " + error);
    }

    std::cout << "refuses files that the rows name\n";
    {
        namespace columns = cyxwiz::test::paired_graph;
        columns::Graph sounds = columns::AlignerGraph().g, texts = columns::PairedBase();
        texts.Field("text", texts.Add(columns::T::Embedding, "Characters", {{"num_embeddings", "64"}, {"embedding_dim", "8"}}));
        cyxwiz::GraphJobDatasetPlan plan;
        std::string error;
        const auto refuses = [&](const std::string& word) {
            error.clear();
            return !cyxwiz::PlanGraphJobDatasets(columns::SavedGraphJson(sounds), plan, error) &&
                   error == "The pin 'audio' of 'Loader' reads files that the rows name (" + word +
                                "), and a remote node gets the table without them. Train it on this computer.";
        };
        const bool refused_sounds = refuses("Sound");
        Check(refused_sounds, "a pin of sounds: " + error);
        std::string& pins = sounds.Node(sounds.loader).parameters["pins"];
        pins.replace(pins.find("sound("), 6, "picture(");
        const bool refused_pictures = refuses("Picture");
        Check(refused_pictures, "a pin of pictures: " + error);
        error.clear();
        const bool planned = cyxwiz::PlanGraphJobDatasets(columns::SavedGraphJson(texts), plan, error);
        Check(planned && plan.ship == std::vector<std::string>{"speech"}, "a table whose files no node reads is sent: " + error);
    }

    std::cout << "refuses a graph that names a file besides its datasets\n";
    {
        const auto plans_with = [&](gui::NodeType type, const char* key, const char* value, std::string& error) {
            nlohmann::json g = GraphWithTestInput(root);
            nlohmann::json parameters = nlohmann::json::object();
            if (*key) parameters[key] = value;
            bool set = false;
            for (auto& node : g["nodes"]) {
                if (node.value("type", -1) != static_cast<int>(type)) continue;
                node["parameters"].update(parameters);
                set = true;
            }
            if (!set) {
                g["nodes"].push_back({{"id", 90}, {"type", static_cast<int>(type)}, {"name", "Extra"},
                                      {"parameters", parameters}});
            }
            cyxwiz::GraphJobDatasetPlan plan;
            error.clear();
            return cyxwiz::PlanGraphJobDatasets(g.dump(), plan, error);
        };
        std::string error;
        for (const auto& [type, key] : {std::pair{gui::NodeType::Embedding, "weights_file"},
                                        std::pair{gui::NodeType::Embedding, "embedding_weights_file"},
                                        std::pair{gui::NodeType::DataLoader, "initialize_from_weights_file"},
                                        std::pair{gui::NodeType::DataLoader, "initialize_from_checkpoint"},
                                        std::pair{gui::NodeType::PreferencePairLoss, "reference_checkpoint"},
                                        std::pair{gui::NodeType::Dense, "some_new_path"}}) {
            const bool refused = !plans_with(type, key, "C:/Users/owner/secret.bin", error);
            Check(refused && Contains(error, key) && Contains(error, "gets only the datasets"),
                  std::string(key) + " refused: " + error);
            Check(plans_with(type, key, "", error), std::string(key) + " left empty is fine " + error);
        }
        const bool output_refused = !plans_with(gui::NodeType::EmbeddingOutput, "", "", error);
        Check(output_refused && Contains(error, "Embedding Output"), "an output file refused: " + error);
        Check(plans_with(gui::NodeType::DataLoader, "checkpoint_dir", "checkpoints", error),
              "a checkpoint folder is fine, the node uses its own " + error);
        Check(plans_with(gui::NodeType::Embedding, "output_weights_file", "C:/Users/owner/start.npy", error),
              "a file that only the Embedding's window writes is fine " + error);
    }

    std::cout << "resolves each Data Input's file against the project root\n";
    {
        nlohmann::json g = GraphWithTestInput(root);
        for (auto& node : g["nodes"]) {
            if (node.value("id", 0) == 1) node["parameters"]["file_path"] = "datasets/tokens.parquet";
            if (node.value("id", 0) == 21) {
                node["parameters"].erase("file_path");
                node["parameters"]["cloud_file_id"] = "2f1c7f8e";
            }
        }
        const auto files = cyxwiz::DataInputFiles(
            g.dump(), (std::filesystem::current_path().root_path() / "projects" / "demo").string());
        Check(files.size() == 1 && files.count(kTrain) == 1, "one file for the one input with a path");
        const std::string resolved = files.count(kTrain) ? files.at(kTrain) : std::string();
        Check(Contains(resolved, "projects") && Contains(resolved, "demo") && Contains(resolved, "tokens.parquet") &&
                  std::filesystem::path(resolved).is_absolute(),
              "relative path resolved against the root: " + resolved);
    }

    std::cout << "plans CyxCloud inputs apart from shipped ones\n";
    {
        auto cloud_graph = [&](const std::string& file_name, const std::string& dataset_id) {
            nlohmann::json g = GraphWithTestInput(root);
            for (auto& node : g["nodes"]) {
                if (node.value("id", 0) != 1) continue;
                node["parameters"]["cloud_dataset_id"] = dataset_id;
                node["parameters"]["cloud_file_id"] = "2f1c7f8e-7d3a-4b4e-9c2d-1a2b3c4d5e6f";
                node["parameters"]["cloud_file_name"] = file_name;
                node["parameters"]["cloud_size_bytes"] = "4096";
            }
            return g;
        };
        cyxwiz::GraphJobDatasetPlan plan;
        std::string error;
        Check(cyxwiz::PlanGraphJobDatasets(cloud_graph("tokens.parquet", "dataset-a").dump(), plan, error),
              "cloud plan ok " + error);
        Check(plan.ship.empty(), "nothing shipped for a cloud input");
        Check(plan.cloud.size() == 1 && plan.cloud[0].dataset_name == kTrain && plan.cloud[0].dataset_id == "dataset-a" &&
                  plan.cloud[0].file_id == "2f1c7f8e-7d3a-4b4e-9c2d-1a2b3c4d5e6f" &&
                  plan.cloud[0].file_name == "tokens.parquet" && plan.cloud[0].size_bytes == 4096,
              "the cloud entry carries dataset, file, name and size");
        Check(plan.kept_private == std::vector<std::string>{kTest}, "the Test input still stays on the Engine");
        // (the outcome first, so the printed reason is this call's)
        const bool csv_refused = !cyxwiz::PlanGraphJobDatasets(cloud_graph("tokens.csv", "dataset-a").dump(), plan, error);
        Check(csv_refused && Contains(error, "Arrow IPC or Parquet"),
              "a cloud file the node cannot train from is refused: " + error);
        const bool no_dataset = !cyxwiz::PlanGraphJobDatasets(cloud_graph("tokens.parquet", "").dump(), plan, error);
        Check(no_dataset && Contains(error, "cloud_dataset_id"), "a cloud file without its dataset is refused: " + error);
        Check(cyxwiz::CloudDatasetFileFormatKnown("x.FEATHER") && cyxwiz::CloudDatasetFileFormatKnown("x.arrow") &&
                  !cyxwiz::CloudDatasetFileFormatKnown("x.json") && !cyxwiz::CloudDatasetFileFormatKnown(""),
              "known formats");

        // The file server has nothing to export for a cloud-only graph and
        // must not demand a loaded dataset for it.
        network::DatasetFileServer cloud_server;
        const bool registered = cloud_server.RegisterJob("job_cloud", cloud_graph("tokens.parquet", "dataset-a").dump(),
                                                         work / "engine_cache" / "job_cloud", error);
        Check(registered, "cloud-only job registers without a loaded dataset: " + error);
        cloud_server.UnregisterJob("job_cloud");
    }

    network::DatasetFileServer server;
    const fs::path cache = work / "engine_cache" / "job_1";

    std::cout << "refuses a job whose dataset is not loaded\n";
    {
        nlohmann::json other = GraphWithTestInput(root);
        for (auto& node : other["nodes"]) {
            if (node.value("id", 0) == 1) node["parameters"]["dataset_name"] = "not_loaded";
        }
        std::string error;
        Check(!server.RegisterJob("job_x", other.dump(), cache, error) && Contains(error, "not loaded"),
              "missing dataset refused: " + error);
    }

    std::cout << "refuses a job whose dataset is empty\n";
    {
        // What an Apply that read nothing used to leave in the registry (E3 2026-10-08).
        auto empty_table = arrow::Table::MakeEmpty(loaded[kTrain]->GetArrowTable()->schema()).ValueOrDie();
        loaded["empty_tokens"] = std::make_shared<cyxwiz::ArrowDataset>(empty_table, "empty_tokens");
        nlohmann::json other = GraphWithTestInput(root);
        for (auto& node : other["nodes"]) {
            if (node.value("id", 0) == 1) node["parameters"]["dataset_name"] = "empty_tokens";
        }
        std::string error;
        const bool registered = server.RegisterJob("job_e", other.dump(), cache, error);
        Check(!registered && Contains(error, "empty (0 rows)"), "empty dataset refused: " + error);
        loaded.erase("empty_tokens");
    }

    std::cout << "error callbacks can query and unregister jobs\n";
    std::string error;
    Check(server.RegisterJob("callback", graph, work / "callback", error), "callback fixture registration");
    CheckErrorCallback(server, "unknown", kTrain, 1001);
    CheckErrorCallback(server, "callback", kTest, 1002);
    CheckErrorCallback(server, "callback", "outside_graph", 1003);
    auto unloaded = loaded.extract(kTrain);  // Preparation fails after successful registration.
    CheckErrorCallback(server, "callback", kTrain, 1004);
    loaded.insert(std::move(unloaded));
    Check(!server.HasJob("callback"), "failed preparation callback unregistered the job");

    Check(server.RegisterJob("job_1", graph, cache, error), "job registered " + error);

    std::cout << "sends the training input in ordered, hashed chunks\n";
    std::string shipped_sha;
    fs::path received_file = work / "node_cache" / (kTrain + ".arrow");
    {
        const Received received = Request(server, "job_1", kTrain);
        Check(received.chunks.size() > 1, "several chunks (" + std::to_string(received.chunks.size()) + ")");
        bool ordered = true;
        int64_t expected_offset = 0;
        for (size_t i = 0; i < received.chunks.size(); ++i) {
            const auto& chunk = received.chunks[i];
            ordered = ordered && chunk.status() == cyxwiz::protocol::STATUS_SUCCESS &&
                      chunk.offset() == expected_offset && chunk.request_id() == 7 &&
                      chunk.last() == (i + 1 == received.chunks.size()) && chunk.format() == "arrow_ipc";
            expected_offset += static_cast<int64_t>(chunk.data().size());
        }
        Check(ordered, "chunks in order, last flag on the final one");
        const auto& first = received.chunks.front();
        Check(first.total_size() == static_cast<int64_t>(received.bytes.size()), "total size matches");
        cyxwiz::Sha256Hasher hasher;
        std::string digest;
        Check(hasher.Update(received.bytes, error) && hasher.Finish(digest, error) && digest == first.sha256(),
              "SHA-256 of the received bytes matches");
        shipped_sha = digest;

        fs::create_directories(received_file.parent_path());
        std::ofstream(received_file, std::ios::binary) << received.bytes;
        auto reopened = cyxwiz::ArrowDataset::FromFile(received_file.string(), kTrain);
        Check(reopened && reopened->GetNumRows() == loaded[kTrain]->GetNumRows(), "received file has the rows");
        const auto metadata = reopened ? reopened->GetArrowTable()->schema()->metadata() : nullptr;
        Check(metadata && metadata->Contains("cyxwiz.token_windows.vocabulary"),
              "token-window schema metadata survives");
    }

    std::cout << "resumes from an offset\n";
    {
        const Received full = Request(server, "job_1", kTrain);
        const Received tail = Request(server, "job_1", kTrain, 700);
        Check(!tail.chunks.empty() && tail.chunks.front().offset() == 700 && full.bytes.substr(700) == tail.bytes,
              "tail from offset 700 equals the file's tail");
        Check(tail.chunks.front().sha256() == shipped_sha, "resume carries the same whole-file hash");
    }

    std::cout << "refuses what must not be sent\n";
    {
        const Received test = Request(server, "job_1", kTest);
        Check(test.chunks.size() == 1 && test.chunks[0].status() != cyxwiz::protocol::STATUS_SUCCESS &&
                  Contains(test.chunks[0].error().message(), "stays on the Engine"),
              "Test input refused");
        const Received other = Request(server, "job_1", "some_other_dataset");
        Check(other.chunks.size() == 1 && Contains(other.chunks[0].error().message(), "not an input"),
              "dataset outside the graph refused");
        const Received unknown = Request(server, "job_unknown", kTrain);
        Check(unknown.chunks.size() == 1 && Contains(unknown.chunks[0].error().message(), "no datasets registered"),
              "unknown job refused");
    }

    std::cout << "distinct names keep their own exports across repeated and resumed requests\n";
    CheckDistinctExports(root, work, loaded);

    std::cout << "node side: binds the received file and trains\n";
    {
        cyxwiz::SetGraphDatasetCatalog({});  // the node has no Engine registry
        std::string bound;
        Check(cyxwiz::BindGraphJobDatasets(graph, {{kTrain, received_file.string()}}, {{kTrain, "ab12"}}, {kTest}, bound,
                                           error),
              "bound " + error);
        const auto bound_json = nlohmann::json::parse(bound);
        bool test_node_gone = true, test_link_gone = true, path_set = false;
        for (const auto& node : bound_json["nodes"]) {
            if (node.value("id", 0) == 21) test_node_gone = false;
            if (node.value("id", 0) == 1) {
                // The file's verified SHA-256 rides with it: a resume compares
                // it, not the fetched file's modification time.
                path_set = node["parameters"].value("file_path", std::string()) == received_file.string() &&
                           node["parameters"].value("file_type", std::string()) == "arrow" &&
                           node["parameters"].value("file_sha256", std::string()) == "ab12";
            }
        }
        for (const auto& link : bound_json["links"]) {
            if (link.value("from_node", 0) == 21) test_link_gone = false;
        }
        Check(test_node_gone && test_link_gone, "Test input and its link removed");
        Check(path_set, "training input reads the received file, with its SHA-256");
        std::string unbound_error;
        Check(!cyxwiz::BindGraphJobDatasets(graph, {}, {}, {kTest}, bound, unbound_error) &&
                  Contains(unbound_error, "no local file"),
              "an input without a file is refused");

        cyxwiz::GraphTrainingJobRequest request;
        request.graph_json = bound_json.dump();
        request.epochs_override = 1;
        request.checkpoint_dir_override = (work / "checkpoints").string();
        const auto result = cyxwiz::RunGraphTrainingJob(request);
        Check(result.ok, "trained from the shipped file" + (result.error.empty() ? "" : " (" + result.error + ")"));
    }

    std::cout << "unregister deletes the export\n";
    {
        Check(fs::exists(cache) && !fs::is_empty(cache), "export exists while registered");
        server.UnregisterJob("job_1");
        Check(!fs::exists(cache) && !server.HasJob("job_1"), "export deleted");
    }

    if (g_failures > 0) {
        std::cout << g_failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "dataset file server test passed\n";
    return EXIT_SUCCESS;
}
