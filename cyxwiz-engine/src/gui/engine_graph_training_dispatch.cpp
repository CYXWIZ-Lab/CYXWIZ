#include "engine_graph_training_dispatch.h"

#include "../core/data_registry.h"
#include "../core/media_training_recipe.h"
#include "../core/run_resolver.h"
#include "../core/studio_restart.h"
#include "../core/sparse_feature_dataset.h"
#include "../core/training_manager.h"

#include <spdlog/spdlog.h>

#include <optional>
#include <stdexcept>
#include <utility>

namespace gui {

cyxwiz::TrainingRecipe GraphTrainingRecipe(cyxwiz::DataRegistry& registry,
                                           const cyxwiz::TrainingConfiguration& config, bool bind_sources,
                                           const std::string& image_manifest) {
    cyxwiz::RunDatasets data;
    data.arrow = [&registry](const std::string& name) { return registry.GetArrowDataset(name); };
    data.parquet = [&registry](const std::string& name) { return registry.GetParquetBackedDataset(name); };
    data.sparse = [&registry](const std::string& name) { return registry.GetSparseFeatureDataset(name); };
    // Images before audio before text, as the dataset catalog ranks a name
    // that has more than one kind of entry.
    data.media = [&registry, bind_sources, &image_manifest](const cyxwiz::TrainingConfiguration& run,
                             const std::string& name) -> std::optional<cyxwiz::TrainingRecipe> {
        if (auto image = registry.CopyImageDatasetEntry(name)) {
            spdlog::info("GraphTrainingRecipe: image training: dataset={}, {} images, {} classes", name,
                         image->num_images, image->num_classes);
            return cyxwiz::ImageTrainingRecipe(std::move(*image), bind_sources ? &run : nullptr, image_manifest);
        }
        if (const auto audio = registry.CopyAudioDatasetEntry(name)) {
            spdlog::info("GraphTrainingRecipe: audio training: dataset={}, {} samples, {} classes, feature_type={}",
                         name, audio->num_samples, audio->num_classes,
                         static_cast<int>(run.audio_preprocessing.feature_type));
            return cyxwiz::AudioTrainingRecipe(*audio, bind_sources ? &run : nullptr);
        }
        // Raw text also keeps its table under the same name; it trains only
        // through a tokenized (or vectorized) table.
        if (registry.IsTextDataset(name)) {
            return cyxwiz::FailedTrainingRecipe("text dataset '" + name +
                                                "' cannot train as raw text. Add a Text Tokenizer (or TF-IDF / Count "
                                                "Vectorizer) node; text trains through its tokenized table.");
        }
        return std::nullopt;
    };
    auto recipe = cyxwiz::ResolveRun(config, data, bind_sources);

    // A name in none of those stores may still be an older registered dataset
    // (the pre-Arrow DatasetHandle map). Training no longer reads those
    // (TOFIX242 2.3d, Q10: refused, the path deleted): it names the fix
    // instead of the generic "not loaded". A sequence graph's refusal and raw
    // text's stay as they are.
    const std::string& dataset_name = config.dataset_name;
    if (!recipe && !config.sequence_batch.enabled && !registry.IsTextDataset(dataset_name) &&
        registry.HasDataset(dataset_name)) {
        return cyxwiz::FailedTrainingRecipe("dataset '" + dataset_name +
                                            "' was registered without a Data Input, and training reads only data a "
                                            "Data Input loaded; load its file through a Data Input and Apply it");
    }
    return recipe;
}

void BindRestartReaders(cyxwiz::StudioRestart& restart, const cyxwiz::PreparedDataKey& key,
                        const cyxwiz::MaterializationCacheConfig& cache, const std::string& canvas) {
    auto& registry = cyxwiz::DataRegistry::Instance();
    auto& config = restart.config;
    if (!key.table_path || key.steps == 0 || (!key.sparse && !config.sequence_batch.enabled)) {
        restart.recipe = GraphTrainingRecipe(registry, config, true, restart.image_manifest);
    } else {
        const auto name = canvas.empty() ? "prepared_" + key.key.substr(0, 16) : canvas;
        cyxwiz::PreparedReaders readers;
        if (!canvas.empty()) {
            readers.table = registry.GetArrowDataset(canvas);
            readers.stream = registry.GetParquetBackedDataset(canvas);
        }
        auto sparse = canvas.empty() ? std::shared_ptr<const cyxwiz::SparseFeatureDataset>{}
                                     : registry.GetSparseFeatureDataset(canvas);
        if (!sparse && !readers.table && !readers.stream) {
            auto data = cyxwiz::ReadPreparedData(cache, key, name, &restart.error);
            if (!data) return;
            readers = std::move(*data);
            sparse = readers.sparse;
        }
        if (key.sparse != bool(sparse) || (!sparse && !readers.table && !readers.stream)) {
            restart.error = "The prepared data has a different reader.";
            return;
        }
        auto& train = config.dataset_roles.train;
        train.dataset_name = config.dataset_name = sparse ? sparse->GetName() : name;
        if (sparse) {
            train.label_column = config.target.primary_column = sparse->GetLabelName();
            config.input_size = static_cast<size_t>(sparse->GetNumFeatures());
            config.input_shape = {config.input_size};
        }
        const auto& effective = config.dataset_name;
        cyxwiz::RunDatasets data;
        data.arrow = [effective, table = readers.table, &registry](const std::string& id) {
            return id == effective ? table : registry.GetArrowDataset(id);
        };
        data.parquet = [effective, stream = readers.stream, &registry](const std::string& id) {
            return id == effective ? stream : registry.GetParquetBackedDataset(id);
        };
        data.sparse = [effective, sparse, &registry](const std::string& id) {
            return id == effective ? sparse : registry.GetSparseFeatureDataset(id);
        };
        restart.recipe = cyxwiz::ResolveRun(config, data, true);
        for (auto& source : restart.recipe.replay_inputs)
            if (source.role == "train") source.name = key.source_dataset_name;
    }
    if (!restart.recipe) restart.error = restart.recipe.error;
}

GraphTrainingDispatch MakeEngineGraphTrainingDispatch(cyxwiz::DataRegistry& registry, cyxwiz::TrainingManager& tm) {
    return [&registry, &tm](
        cyxwiz::TrainingConfiguration dispatch_config,
        int epochs,
        int batch_size,
        std::weak_ptr<cyxwiz::TrainingPlotPanel> plot_panel,
        std::function<void(bool)> callback) {
        // The launcher wrote the dataset name and label into the configuration.
        const auto recipe = GraphTrainingRecipe(registry, dispatch_config, true);
        // A refusal says why (an older registered dataset, data not loaded):
        // the launcher shows a dispatch's error on the Dashboard instead of
        // its generic "could not start" (TOFIX242 2.3d).
        if (!recipe) throw std::runtime_error(recipe.error);
        return tm.StartTrainingRecipe(recipe, std::move(dispatch_config), epochs, batch_size, plot_panel,
                                      std::move(callback));
    };
}

}  // namespace gui
