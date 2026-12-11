#include "neural_boundary_source.h"

#include "../active_model_use.h"
#include "../arrow_number.h"
#include "../graph_compiler_dataset_hooks.h"
#include "../model_input_normalization.h"
#include "../model_row_prediction.h"
#include "../parquet_arrow_batcher.h"
#include "../test_predictions_table.h"
#include "../training_batcher_setup.h"

#include <arrow/api.h>

#include <algorithm>
#include <cmath>
#include <exception>

namespace cyxwiz::plot {

namespace {

const char* const kNotAvailable = "Decision boundary not available for this model: ";

bool IsBinaryLoss(gui::NodeType loss) {
    return loss == gui::NodeType::BCELoss || loss == gui::NodeType::BCEWithLogits;
}

// "network 2-16-16-2" for a stack of Dense layers, else "network, N layers".
std::string NetworkWords(const TrainingConfiguration& t) {
    std::string widths = std::to_string(t.input_size);
    bool dense = !t.layers.empty();
    size_t weighted = 0;
    for (const auto& layer : t.layers) {
        if (layer.type == gui::NodeType::Dense) {
            widths += "-" + std::to_string(layer.units);
            ++weighted;
        } else if (layer.type != gui::NodeType::ReLU && layer.type != gui::NodeType::LeakyReLU &&
                   layer.type != gui::NodeType::Tanh && layer.type != gui::NodeType::Sigmoid &&
                   layer.type != gui::NodeType::GELU && layer.type != gui::NodeType::Dropout &&
                   layer.type != gui::NodeType::Softmax) {
            dense = false;
        }
    }
    if (dense && weighted > 0) return "network " + widths;
    return "network, " + std::to_string(t.layers.size()) + " layers";
}

// The class of each row from a batch's labels: class indices, one value per
// row (rounded), or one-hot rows (the largest).
std::vector<int> BatchClasses(const Tensor& labels, size_t rows) {
    std::vector<int> out(rows, -1);
    if (rows == 0 || labels.NumElements() == 0) return out;
    const size_t width = labels.NumElements() / rows;
    if (labels.GetDataType() == DataType::Int32) {
        const int32_t* v = labels.ReadData<int32_t>();
        for (size_t r = 0; r < rows; ++r) out[r] = v[r * width];
        return out;
    }
    if (labels.GetDataType() != DataType::Float32) return out;
    const float* v = labels.ReadData<float>();
    for (size_t r = 0; r < rows; ++r) {
        const float* row = v + r * width;
        if (width == 1) {
            out[r] = std::isfinite(row[0]) ? static_cast<int>(std::lround(row[0])) : -1;
        } else {
            out[r] = static_cast<int>(std::max_element(row, row + width) - row);
        }
    }
    return out;
}

// Rows `items` of the batcher's source, raw (the batcher's Normalize is off),
// in chunks; false with `problem` "stopped" when `stop` says to end.
bool ReadItems(IBatcher& batcher, const std::vector<size_t>& items, size_t features, BoundaryRows& out,
               std::string& problem, const std::function<bool()>& stop) {
    constexpr size_t kChunk = 4096;
    for (size_t start = 0; start < items.size(); start += kChunk) {
        if (stop && stop()) {
            problem = "stopped";
            return false;
        }
        const std::vector<size_t> chunk(items.begin() + static_cast<std::ptrdiff_t>(start),
                                        items.begin() + static_cast<std::ptrdiff_t>(std::min(items.size(), start + kChunk)));
        std::optional<Batch> batch;
        try {
            batch = batcher.GetSourceSamples(chunk);
        } catch (const std::exception& e) {
            problem = e.what();
            return false;
        }
        if (!batch || batch->size != chunk.size() || batch->data.NumElements() != chunk.size() * features) {
            problem = "the rows could not be read";
            return false;
        }
        const float* x = batch->data.ReadData<float>();
        const std::vector<int> classes = BatchClasses(batch->labels, chunk.size());
        for (size_t r = 0; r < chunk.size(); ++r) {
            std::vector<double> row(features);
            bool ok = true;
            for (size_t f = 0; f < features && ok; ++f) {
                row[f] = x[r * features + f];
                ok = std::isfinite(row[f]);
            }
            if (!ok) continue;
            out.x.push_back(std::move(row));
            out.truth.push_back(classes[r]);
            out.row.push_back(chunk[r] + 1);
        }
    }
    return true;
}

// `count` of `items` spread evenly (all of them when there are fewer).
std::vector<size_t> EvenSample(const std::vector<size_t>& items, size_t count) {
    if (items.size() <= count) return items;
    std::vector<size_t> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) out.push_back(items[i * items.size() / count]);
    return out;
}

// The batchers over a table, its Normalize off (the rows are read raw; the
// model's Normalize is applied with the model).
struct RowReader {
    TrainingBatcherSet set;
    IBatcher* train = nullptr;
    std::vector<std::string> features;
};

bool OpenRows(const TrainingConfiguration& trained, const std::string& dataset, const std::string& label,
              RowReader& reader, std::string& problem) {
    TrainingConfiguration raw = trained;
    raw.preprocessing.has_normalization = false;
    raw.preprocessing.norm_measured = false;
    raw.balance_classes = false;
    raw.num_workers = 0;
    try {
        if (auto arrow = GraphArrowDataset(dataset)) {
            reader.set = BuildArrowTrainingBatchers(raw, arrow, label, 256);
            if (reader.set.arrow_train) {
                reader.train = reader.set.arrow_train.get();
                reader.features = reader.set.arrow_train->FeatureColumnNames();
            }
        } else if (auto parquet = GraphParquetDataset(dataset)) {
            reader.set = BuildParquetTrainingBatchers(raw, parquet, label, 256);
            if (reader.set.parquet_train) {
                reader.train = reader.set.parquet_train.get();
                reader.features = reader.set.parquet_train->FeatureColumnNames();
            }
        } else {
            problem = "The rows the model was trained on (" + dataset +
                      ") are not loaded: open its Data Input, then Refresh.";
            return false;
        }
    } catch (const std::exception& e) {
        problem = std::string("The rows the model was trained on could not be read: ") + e.what();
        return false;
    }
    if (!reader.train) {
        problem = "The rows the model was trained on could not be read.";
        return false;
    }
    return true;
}

std::string MetadataValue(const arrow::Table& table, const char* key) {
    const auto metadata = table.schema()->metadata();
    if (!metadata) return {};
    const int at = metadata->FindKey(key);
    return at >= 0 ? metadata->value(at) : std::string();
}

}  // namespace

std::string NeuralBoundaryRefusal(const TrainingConfiguration& t, size_t features, bool sparse_rows) {
    const std::string no = kNotAvailable;
    if (t.preprocessing_domain == PreprocessingDomain::Image || t.input_shape.size() == 3)
        return no + "it reads images, and an image model has no two features to draw a boundary over. To see how it "
                    "places the images, link the layer into a Projector.";
    if (t.metric_learning_graph.detected)
        return no + "it learns distances between rows (metric learning), not classes. To see how it places the "
                    "rows, link the layer into a Projector.";
    if (UsesContinuousTargetMetrics(t))
        return no + "it predicts numbers (a regressor), not classes, so there is no line between classes to draw.";
    const bool tokens = !t.layers.empty() && t.layers.front().type == gui::NodeType::Embedding;
    if (t.sequence_batch.enabled || t.is_time_series || tokens || t.preprocessing_domain == PreprocessingDomain::Text ||
        t.preprocessing_domain == PreprocessingDomain::Audio || t.input_shape.size() > 1)
        return no + "it reads sequences (text, tokens, audio or time windows), not one row of features.";
    if (!t.multi_input_layer_node_ids.empty())
        return no + "it takes several inputs; a boundary is drawn for a model that reads one row of features.";
    if (sparse_rows)
        return no + "it reads sparse rows (thousands of word counts); two of them say nothing about how it decides.";
    if (features < 2)
        return no + "it reads " + (features == 1 ? std::string("one feature") : std::string("no features")) +
               ", and a boundary needs two.";
    return {};
}

BoundaryModel NeuralBoundaryModel(std::shared_ptr<IExecutableModel> model, const TrainingConfiguration& trained,
                                  std::vector<std::string> features, std::vector<std::string> classes,
                                  std::string name) {
    BoundaryModel m;
    m.name = std::move(name);
    m.kind = NetworkWords(trained);
    m.features = std::move(features);
    m.classes = std::move(classes);
    m.has_probabilities = true;
    m.how_to_test = "run Test on this model (Run Test above the plot, or Train > Test > Run Test).";
    const size_t d = m.features.size();
    m.predict = [model = std::move(model), trained, d](const BoundaryMatrix& rows, std::vector<int>& labels,
                                                       BoundaryMatrix& probabilities, std::string& error) {
        // One forward pass for the rows given: the boundary hands them over a
        // chunk at a time (PredictRows, decision_boundary.cpp).
        labels.clear();
        probabilities.clear();
        const size_t n = rows.size();
        if (n == 0) return true;
        labels.reserve(n);
        probabilities.reserve(n);
        try {
            std::vector<float> flat(n * d);
            for (size_t r = 0; r < n; ++r)
                for (size_t f = 0; f < d; ++f) flat[r * d + f] = static_cast<float>(rows[r][f]);
            const Tensor outputs = ModelOutputsForRows(*model, trained, Tensor({n, d}, flat.data()));
            RowPredictions p = ClassesFromOutputs(trained, outputs);
            for (size_t r = 0; r < n; ++r) {
                labels.push_back(p.classes[r]);
                probabilities.emplace_back(p.probabilities[r].begin(), p.probabilities[r].end());
            }
        } catch (const std::exception& e) {
            error = e.what();
            return false;
        }
        return true;
    };
    return m;
}

TrainedBoundary LoadTrainedBoundary(const TrainedBoundaryRequest& r, const std::function<bool()>& stop) {
    TrainedBoundary out;
    // Asked between the steps: a closed window does not wait for the rows.
    const auto stopped = [&]() {
        if (!stop || !stop()) return false;
        out = TrainedBoundary{};
        out.problem = "Stopped before the boundary was drawn.";
        return true;
    };
    if (!r.model) {
        out.problem = "No model is trained yet: train the graph, then the boundary is drawn.";
        return out;
    }
    const bool sparse = !r.dataset.empty() && GraphSparseDataset(r.dataset) != nullptr;
    out.problem = NeuralBoundaryRefusal(r.trained, r.trained.input_size, sparse);
    if (!out.problem.empty()) return out;
    out.problem = ModelInputNormalizationRefusal(r.trained.preprocessing);
    if (!out.problem.empty()) return out;

    std::string busy;
    auto claim = ActiveModelUse::TryClaim("The decision boundary", r.training_active, r.testing_active, &busy);
    if (!claim) {
        out.problem = busy + ": the boundary is drawn when it has finished (Refresh).";
        out.busy = true;
        return out;
    }
    // A worker starts on ArrayFire's default backend; the weights live on the model's.
    if (r.model_device) {
        const auto activation = Device(r.model_device->type, r.model_device->device_id).ActivateExact(false);
        if (!activation.success) {
            out.problem = "Could not switch to the device that holds the model: " + activation.message;
            return out;
        }
    }

    if (stopped()) return out;
    RowReader fit_reader;
    if (!OpenRows(r.trained, r.dataset, r.label, fit_reader, out.problem)) return out;
    if (stopped()) return out;
    if (fit_reader.features.size() != r.trained.input_size) {
        out.problem = "The table " + r.dataset + " no longer has the " + std::to_string(r.trained.input_size) +
                      " columns the model was trained on: train it again.";
        return out;
    }
    const size_t d = fit_reader.features.size();

    // The training rows: the Train part, an even sample of a big one.
    const auto train_items = fit_reader.train->TrainSourceItems();
    if (!train_items || train_items->empty()) {
        out.problem = "The training rows of " + r.dataset + " could not be found.";
        return out;
    }
    const std::vector<size_t> fit_items = EvenSample(*train_items, kNeuralBoundaryRows);
    std::string why;
    if (!ReadItems(*fit_reader.train, fit_items, d, out.fit, why, stop)) {
        if (stopped()) return out;
        out.problem = "The training rows of " + r.dataset + ": " + why;
        return out;
    }
    out.fit.total = train_items->size();
    out.fit.sampled_from = train_items->size() > fit_items.size() ? train_items->size() : 0;

    // The test rows: the last Run Test of this model (the same serial).
    if (r.test_predictions && r.model_serial != 0 && TestPredictionsModelSerial(*r.test_predictions) == r.model_serial) {
        const arrow::Table& table = *r.test_predictions;
        const std::vector<double> ids = ArrowNumbers(table.GetColumnByName("row_id"));
        const std::vector<double> truth = ArrowNumbers(table.GetColumnByName("true_class"));
        const std::string source = MetadataValue(table, kTestPredictionsSourceKey);
        if (!ids.empty() && ids.size() == truth.size() && !source.empty()) {
            RowReader test_reader;
            RowReader* reader = &fit_reader;
            bool ok = true;
            if (source != r.dataset) {
                ok = !stopped() && OpenRows(r.trained, source, r.label, test_reader, why) &&
                     test_reader.features == fit_reader.features;
                reader = &test_reader;
            }
            if (ok) {
                // Each test row's place in the tested table (row_id, from 0).
                // One that is missing, not a whole number, negative or past
                // the table cannot be found: it is left out and counted.
                const size_t rows_in_table = reader->train->SourceSampleCount();
                std::vector<size_t> readable;  // positions in `ids`
                readable.reserve(ids.size());
                for (size_t i = 0; i < ids.size(); ++i) {
                    const double id = ids[i];
                    if (std::isfinite(id) && id >= 0.0 && id == std::floor(id) && id < 9007199254740992.0 &&
                        (rows_in_table == 0 || static_cast<size_t>(id) < rows_in_table))
                        readable.push_back(i);
                }
                const std::vector<size_t> picked = EvenSample(readable, kNeuralBoundaryRows);
                std::vector<size_t> items;
                items.reserve(picked.size());
                for (const size_t i : picked) items.push_back(static_cast<size_t>(ids[i]));
                BoundaryRows test;
                if (ReadItems(*reader->train, items, d, test, why, stop)) {
                    // The class the test read for each row (as Run Test counted it).
                    std::vector<int> truth_of(items.size());
                    for (size_t i = 0; i < picked.size(); ++i) {
                        const double t = truth[picked[i]];
                        truth_of[i] = std::isfinite(t) && t >= 0.0 && t < 2147483647.0 ? static_cast<int>(t) : -1;
                    }
                    size_t k = 0;
                    for (size_t i = 0; i < items.size() && k < test.row.size(); ++i)
                        if (test.row[k] == items[i] + 1) test.truth[k++] = truth_of[i];
                    test.total = ids.size();
                    test.sampled_from = readable.size() > picked.size() ? readable.size() : 0;
                    test.left_out = ids.size() - readable.size();
                    out.test = std::move(test);
                }
            }
        }
    }

    // Nothing is predicted for a closed window.
    if (stopped()) return out;
    // The classes: the label's names, else the class numbers.
    std::vector<std::string> classes = fit_reader.set.label_classes;
    if (classes.empty()) {
        const size_t k = IsBinaryLoss(r.trained.loss_type) && r.trained.output_size <= 1 ? 2 : r.trained.output_size;
        for (size_t c = 0; c < k; ++c) classes.push_back(std::to_string(c));
    }
    out.model = NeuralBoundaryModel(r.model, r.trained, fit_reader.features, std::move(classes), r.model_node);
    out.hold = std::move(claim);
    out.problem.clear();
    return out;
}

}  // namespace cyxwiz::plot
