#include "hub_sent_files.h"

#include "data_input_parameters.h"
#include "graph_document.h"
#include "graph_training_job.h"
#include "hub_origin.h"
#include "path_text.h"
#include "portable_name.h"
#include "project_data_path.h"

#include <algorithm>
#include <filesystem>
#include <iterator>
#include <set>
#include <utility>

namespace cyxwiz {

std::vector<SentFile> DownloadedJobFiles(const std::string& graph_json, const std::string& project_root,
                                         const RegisteredSource& source_of) {
    std::vector<SentFile> files;
    GraphJobDatasetPlan plan;
    GraphDocument graph;
    std::string error;
    // Such a graph is refused with its reason when the job starts
    if (!PlanGraphJobDatasets(graph_json, plan, error) || !ParseGraphDocument(graph_json, graph, error)) return files;
    const std::set<std::string> sent(plan.ship.begin(), plan.ship.end());
    for (const auto& node : graph.nodes) {
        if (node.type != gui::NodeType::DataInput) continue;
        const auto setting = [&node](const char* key) {
            const auto found = node.parameters.find(key);
            return found == node.parameters.end() ? std::string() : found->second;
        };
        const auto dataset = setting("dataset_name");
        if (!sent.contains(dataset)) continue;

        // The loaded table is what is sent, and the node's path can be another
        // file's: after an Undo, or an Apply that failed. That path comes next,
        // for a plugin's table that was loaded from a file of its cache.
        std::vector<std::filesystem::path> places;
        if (const auto source = source_of(dataset); source && !source->empty()) places.push_back(PathFromText(*source));
        auto path = setting("file_path");
        if (path.empty()) path = setting("folder_path");
        if (!path.empty()) places.push_back(PathFromText(ResolveProjectDataPath(path, project_root)));
        if (places.empty()) continue;

        SentFile file;
        for (const auto& place : places) {
            file.name = PathText(place.has_filename() ? place.filename() : place.parent_path().filename());
            auto downloaded = hub::OriginOf(place);
            if (!downloaded) continue;
            file.provider = std::move(downloaded->provider);
            file.id = std::move(downloaded->id);
            file.path = std::move(downloaded->local);
            file.license = std::move(downloaded->license);
            break;
        }
        if (file.provider.empty()) {
            // Anybody can have written the graph: what names no source is none.
            // The question does not show the version, so a wrong one does not
            // take it away.
            const auto source =
                hub::SavedSource(setting(data_input_origin::kProviderKey), setting(data_input_origin::kIdKey), {});
            if (!source) continue;
            file.provider = hub::ProviderId(source->From());
            file.id = source->id;
            file.path = setting(data_input_origin::kFileKey);
            if (file.path.ends_with('/')) file.path.pop_back();  // a folder's
            if (MakeSafePath(file.path).problem != PathProblem::None) file.path.clear();  // the list had no such file
        }
        if (std::find(files.begin(), files.end(), file) == files.end()) files.push_back(std::move(file));
    }
    return files;
}

std::vector<SentFile> FilesNotAllowed(const std::vector<SentFile>& files, const std::vector<SentFile>& allowed) {
    std::vector<SentFile> left;
    std::copy_if(files.begin(), files.end(), std::back_inserter(left), [&allowed](const SentFile& file) {
        return std::find(allowed.begin(), allowed.end(), file) == allowed.end();
    });
    return left;
}

}  // namespace cyxwiz
