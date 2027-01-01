#include "run_resolver.h"

#include "arrow_dataset.h"
#include "parquet_backed_dataset.h"
#include "sequence_arrow_batcher.h"
#include "sparse_feature_dataset.h"
#include "training_batcher_setup.h"

#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>

#include <utility>
#include <vector>

namespace cyxwiz {

namespace {

// A lookup's answer. An unset lookup knows no dataset, and no dataset has an
// empty name (a role that is not supplied).
template <typename T>
std::shared_ptr<T> Find(const std::function<std::shared_ptr<T>(const std::string&)>& lookup,
                        const std::string& name) {
    if (!lookup || name.empty()) return nullptr;
    return lookup(name);
}

TrainingRecipe NotLoaded(const std::string& what, const std::string& name) {
    return FailedTrainingRecipe(what + " '" + name + "' is not loaded; Apply its Data Input first");
}

// Token / tag windows. The training set is a table in memory, or a file kept
// on disk that streams a row group at a time; a supplied Validation or Test
// role is a dataset of its own, in memory or on disk.
TrainingRecipe SequenceRecipe(const TrainingConfiguration& config, const RunDatasets& data, const std::string& name,
                              bool bind_sources) {
    const auto train_memory = Find(data.arrow, name);
    const auto train_file = train_memory ? nullptr : Find(data.parquet, name);
    if (!train_memory && !train_file) return NotLoaded("dataset", name);

    // A supplied role's windows: its table in memory, else its file on disk.
    const auto dev = Find(data.arrow, config.dataset_roles.dev.dataset_name);
    const auto test = Find(data.arrow, config.dataset_roles.test.dataset_name);
    const auto source_of = [&data](const DatasetSourceRef& role, const std::shared_ptr<ArrowDataset>& memory) {
        SequenceWindowSource source;
        if (memory) source.table = memory->GetArrowTable();
        else source.file = Find(data.parquet, role.dataset_name);
        return source;
    };
    const auto& roles = config.dataset_roles;
    const SequenceWindowSource dev_source = source_of(roles.dev, dev);
    const SequenceWindowSource test_source = source_of(roles.test, test);
    if (roles.dev.IsSupplied() && dev_source.Empty()) {
        return NotLoaded("the supplied validation dataset", roles.dev.dataset_name);
    }
    if (roles.test.IsSupplied() && test_source.Empty()) {
        return NotLoaded("the supplied test dataset", roles.test.dataset_name);
    }

    // The builder for a table in memory reads every role from memory; only
    // the one that streams the training file takes each role from where it is.
    const bool on_disk = train_file != nullptr;
    if (!on_disk && ((roles.dev.IsSupplied() && !dev) || (roles.test.IsSupplied() && !test))) {
        return FailedTrainingRecipe("a supplied role is kept on disk, so the training set must be too: raise the "
                                    "data budget or keep all of them in memory");
    }
    SequenceWindowSource train_source;
    train_source.file = train_file;

    // The batches are built for each run's batch size.
    auto recipe = SequenceTrainingRecipe(
        [on_disk, train_source, train_memory, dev, test, dev_source, test_source, name](
            TrainingConfiguration& run, int batch_size, std::unique_ptr<IBatcher>& batcher,
            std::vector<std::string>& id_to_label, std::string& error) {
            auto sequence = on_disk
                ? BuildSequenceBatcherFromWindowSources(train_source, run, batch_size, dev_source, test_source)
                : BuildSequenceBatcherFromArrowDataset(train_memory, run, batch_size, dev, test);
            if (!sequence.success()) {
                error = "sequence batcher materialization failed: " + sequence.error_message;
                return false;
            }
            ApplySequenceBatcherBuildResultToTrainingConfig(sequence, run);
            spdlog::info("ResolveRun: sequence training from '{}' ({} samples, {} labels, seq_len={}, "
                         "token_vocab={})", name, sequence.sample_count, sequence.id_to_label.size(),
                         sequence.sequence_length, sequence.token_vocabulary_size);
            batcher = std::move(sequence.batcher);
            id_to_label = std::move(sequence.id_to_label);
            return true;
        },
        // Run Test's windows: the same sources, read in the test phase; the
        // model's frozen vocabulary stays in the configuration.
        [on_disk, train_source, train_memory, dev, test, dev_source, test_source](
            TrainingConfiguration& run, int batch_size, const TrainedRun*, const std::function<bool()>&) {
            auto sequence = on_disk
                ? BuildSequenceBatcherFromWindowSources(train_source, run, batch_size, dev_source, test_source)
                : BuildSequenceBatcherFromArrowDataset(train_memory, run, batch_size, dev, test);
            return SequenceTestRole(std::move(sequence), /*whole=*/false);
        });
    if (bind_sources && config.loss_type != gui::NodeType::PreferencePairLoss && !config.HasFields() &&
        !roles.dev.joined_to_training && !roles.test.joined_to_training) {
        const auto& w = config.sequence_batch;
        recipe.replay_sequence = nlohmann::json::array({
            w.token_column, w.pos_column, w.tag_column, w.target_column, w.sentence_id_column,
            w.batch_first, w.create_causal_lm_targets, w.max_sequence_length, w.word_pad_id,
            w.pos_pad_id, w.ignore_index, w.target_ignore_index, w.tokenizer_config_json,
            w.tokenizer_vocabulary_artifact, w.expected_token_vocabulary
        }).dump();
        const auto bind = [&](const std::string& key, const char* role, const std::string& label,
                              const auto& table, const auto& file) {
            recipe.replay_inputs.push_back({key, role, label, table, file, {}, {}, "sequence"});
        };
        bind(name, "train", roles.train.label_column, train_memory, train_file);
        if (roles.dev.IsSupplied()) bind(roles.dev.dataset_name, "validation", roles.dev.label_column, dev, dev_source.file);
        if (roles.test.IsSupplied()) bind(roles.test.dataset_name, "test", roles.test.label_column, test, test_source.file);
    }
    return recipe;
}

// A supplied Validation or Test dataset: one batcher per role, each from
// memory, from its file or from its sparse set. The roles' datasets are
// looked up when the run is made, so a search's later trials read what is
// loaded then.
TrainingRecipe SuppliedRolesRecipe(const RunDatasets& data, const std::string& name, const std::string& label) {
    return ResolvedBatchersTrainingRecipe(
        [data, name, label](TrainingConfiguration& run, int batch_size, RoleBatchers& batchers,
                            std::string& error) {
            auto& roles = run.dataset_roles;
            if (!roles.train.IsSupplied()) {
                roles.train.dataset_name = name;
                roles.train.label_column = label;
            }
            ResolvedTabularDatasets datasets;
            const auto fill = [&data](const std::string& role, std::shared_ptr<ArrowDataset>& memory,
                                      std::shared_ptr<ParquetBackedDataset>& file,
                                      std::shared_ptr<const SparseFeatureDataset>& sparse) {
                memory = Find(data.arrow, role);
                file = Find(data.parquet, role);
                sparse = Find(data.sparse, role);
            };
            fill(roles.train.dataset_name, datasets.train_arrow, datasets.train_parquet, datasets.train_sparse);
            fill(roles.dev.dataset_name, datasets.dev_arrow, datasets.dev_parquet, datasets.dev_sparse);
            fill(roles.test.dataset_name, datasets.test_arrow, datasets.test_parquet, datasets.test_sparse);
            auto built = BuildResolvedTabularTrainingBatchers(run, datasets, batch_size);
            if (!built.ok()) {
                error = "could not build resolved partitions: " + built.error_message;
                return false;
            }
            batchers = TakeRoleBatchers(std::move(built.batchers));
            return true;
        },
        "Training Model (Resolved Roles)", "Training from resolved dataset roles");
}

// A sparse feature set (TF-IDF / Count Vectorizer output kept as CSR): its
// own batchers. Looked up again when the run is made, as the roles are.
TrainingRecipe SparseRecipe(const RunDatasets& data, const std::string& name) {
    return ResolvedBatchersTrainingRecipe(
        [sparse = data.sparse, name](TrainingConfiguration& run, int batch_size, RoleBatchers& batchers,
                                     std::string& error) {
            auto sparse_dataset = Find(sparse, name);
            if (!sparse_dataset) {
                error = "the sparse dataset '" + name + "' is no longer loaded";
                return false;
            }
            if (!run.dataset_roles.train.IsSupplied()) {
                run.dataset_roles.train.dataset_name = name;
                run.dataset_roles.train.label_column = sparse_dataset->GetLabelName();
            }
            spdlog::info("ResolveRun: sparse CSR training: dataset={}, batch_size={}, features={}, label={}", name,
                         batch_size, sparse_dataset->GetNumFeatures(), sparse_dataset->GetLabelName());
            ResolvedTabularDatasets datasets;
            datasets.train_sparse = std::move(sparse_dataset);
            auto built = BuildResolvedTabularTrainingBatchers(run, datasets, batch_size);
            if (!built.ok()) {
                error = "could not build sparse partitions: " + built.error_message;
                return false;
            }
            batchers = TakeRoleBatchers(std::move(built.batchers));
            return true;
        },
        "Training Model (Resolved Roles)", "Training from resolved dataset roles");
}

}  // namespace

TrainingRecipe ResolveRun(const TrainingConfiguration& config, const RunDatasets& data, bool bind_sources) {
    const std::string& name = config.dataset_name;
    const std::string& label = config.dataset_roles.train.label_column;
    if (name.empty()) return FailedTrainingRecipe("the run names no training dataset");

    if (config.sequence_batch.enabled) return SequenceRecipe(config, data, name, bind_sources);

    // Images, audio and text come before the tables: a text dataset also keeps
    // its raw table under the same name, and an image or audio recipe reads
    // its supplied Validation / Test datasets itself.
    if (data.media) {
        if (auto media = data.media(config, name)) return std::move(*media);
    }
    // A graph on named parts reads the media recipe's batcher, of paired
    // speech (TOFIX251 251.13) or of a noise removal's sounds (251.21d); no
    // table is read in its place. (The Server Node refuses such a set when it
    // plans the job.)
    if (config.HasFields() && !config.loader_pins.OfTable())
        return NotLoaded(UsesSoundTargets(config) ? "the audio set" : "the paired speech set", name);

    const auto sparse = Find(data.sparse, name);
    const auto memory = Find(data.arrow, name);
    const auto file = Find(data.parquet, name);
    if (!sparse && !memory && !file) return NotLoaded("dataset", name);

    // A table whose Data Loader gives its rows by pins with names. Compile says
    // the first two of these on their nodes.
    if (config.HasFields()) {
        if (config.dataset_roles.dev.IsSupplied() || config.dataset_roles.test.IsSupplied())
            return FailedTrainingRecipe("a Validation or Test Dataset of its own is not read by pins with names yet: unwire it "
                                        "from the Data Split, whose ratios give the Validation and Test rows");
        if (!memory)
            return FailedTrainingRecipe("pins with names read a table in memory, and '" + name + "' is " +
                                        (sparse ? "a sparse set" : "read from the disk: raise the data budget in Preferences"));
    }

    if (config.dataset_roles.dev.IsSupplied() || config.dataset_roles.test.IsSupplied()) {
        const auto& roles=config.dataset_roles;
        if (!bind_sources || roles.dev.joined_to_training || roles.test.joined_to_training)
            return SuppliedRolesRecipe(data, name, label);
        // Freeze the exact role handles for this run and its private replay.
        std::vector<TrainingRecipe::ReplayInput> inputs;
        const auto bind=[&](const std::string& key,const char* role,const std::string& column) {
            if (key.empty()) return true;
            if (auto csr = Find(data.sparse, key)) {
                if (!sparse) return false;
                inputs.push_back({key, role, column, {}, {}, std::move(csr), {}, "sparse"});
                return true;
            }
            if (sparse) return false;
            auto table=Find(data.arrow,key);
            auto stream=table?nullptr:Find(data.parquet,key);
            if (!table && !stream) return false;
            inputs.push_back({key,role,column,std::move(table),std::move(stream)});
            return true;
        };
        if (!bind(roles.train.IsSupplied()?roles.train.dataset_name:name,"train",label) ||
            !bind(roles.dev.dataset_name,"validation",roles.dev.label_column) ||
            !bind(roles.test.dataset_name,"test",roles.test.label_column))
            return SuppliedRolesRecipe(data,name,label);
        RunDatasets fixed;
        fixed.arrow=[inputs](const std::string& key) -> std::shared_ptr<ArrowDataset> {
            for (const auto& input:inputs) if (input.name==key) return input.table;
            return {};
        };
        fixed.parquet=[inputs](const std::string& key) -> std::shared_ptr<ParquetBackedDataset> {
            for (const auto& input:inputs) if (input.name==key) return input.stream;
            return {};
        };
        fixed.sparse=[inputs](const std::string& key) -> std::shared_ptr<const SparseFeatureDataset> {
            for (const auto& input:inputs) if (input.name==key) return input.sparse;
            return {};
        };
        auto recipe=SuppliedRolesRecipe(fixed,name,label);
        recipe.replay_inputs=std::move(inputs);
        return recipe;
    }
    if (sparse) {
        if (!bind_sources) return SparseRecipe(data, name);
        RunDatasets fixed;
        fixed.sparse = [sparse, name](const std::string& key) { return key == name ? sparse : nullptr; };
        auto recipe = SparseRecipe(fixed, name);
        recipe.replay_inputs.push_back({name, "train", sparse->GetLabelName(), {}, {}, sparse, {}, "sparse"});
        return recipe;
    }
    // In memory first: a table that fits is loaded there.
    if (memory) {
        spdlog::info("ResolveRun: Arrow training: dataset={}, label={}", name, label);
        return ArrowTrainingRecipe(memory, label);
    }
    spdlog::info("ResolveRun: Parquet-backed training: dataset={}, label={}, {:.1f} MB on disk", name, label,
                 static_cast<double>(file->GetFileSizeBytes()) / (1024.0 * 1024.0));
    return ParquetTrainingRecipe(file, label);
}

}  // namespace cyxwiz
