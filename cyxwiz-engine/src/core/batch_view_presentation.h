#pragma once

// A batch as the model gets it, on a screen (TOFIX222): a column a pin, the
// value, text, picture or sound of each row, how much of the batch is filler,
// and the pins' shapes. The rows come from the batchers a run reads
// (batch_preview_source.h), on a worker: BatchPreview runs a source there and
// holds what has come. No ImGui, no batcher.

#include "data_types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace cyxwiz::batch_view {

// The rows of a batch that are shown; the others are only counted.
inline constexpr size_t kShownRows = 8;

// What one row of a pin holds, for a person.
struct Cell {
    std::string text;            // the value, the text, or the file's name
    std::filesystem::path file;  // of a picture or a sound
};

// One pin's part of a batch, copied off the batch.
struct Part {
    std::string name;
    std::string shape;  // "Float32 [32, 412, 40]"
    TypeOfData::Preview preview = TypeOfData::Preview::Value;
    // Every row's own steps, and the steps they were filled up to. Empty: the
    // rows have one size.
    std::vector<int32_t> lengths;
    size_t steps = 0;
    size_t values_a_step = 1;
    std::vector<Cell> cells;  // of the first kShownRows rows, or of none (BatchPreviewSource::Read)
};

struct PreviewBatch {
    size_t number = 0;   // from 0
    size_t batches = 0;  // in the epoch
    size_t rows = 0;
    std::vector<int64_t> row_ids;  // the data's row of each shown one
    std::vector<Part> parts;
};

// The part whose filler costs the most: the largest of those that are filled
// up. Null: no part is.
const Part* FilledPart(const PreviewBatch& batch);

// How much of what was read is filler, by the batches' FilledPart.
struct Filler {
    double filler = 0.0, all = 0.0;
    size_t batches = 0;
    void Add(const PreviewBatch& batch);
    double Share() const { return all > 0.0 ? filler / all : 0.0; }
};

// The batches of a Data Loader's first epoch, in the order a run reads them.
// Every call blocks and is made from one thread at a time, not the UI's.
class BatchPreviewSource {
public:
    using Stopped = std::function<bool()>;
    virtual ~BatchPreviewSource() = default;
    // Makes ready to read. False with `why`: what is wrong and what to do; or
    // with an empty one when `stopped` ended it.
    virtual bool Open(const Stopped& stopped, std::string& why) = 0;
    // Batch `number` of the epoch; without `cells` only its lengths and shapes.
    virtual bool Read(size_t number, bool cells, PreviewBatch& batch, const Stopped& stopped, std::string& why) = 0;
};

// Runs a source on a worker. The screen asks for a batch and draws the last one
// that came; when nothing is asked for, the rest of the epoch is read for its
// filler. Destroying it, or Close, stops the work without waiting for it.
class BatchPreview {
public:
    using Make = std::function<std::unique_ptr<BatchPreviewSource>()>;
    BatchPreview() = default;
    ~BatchPreview() { Close(); }
    BatchPreview(const BatchPreview&) = delete;
    BatchPreview& operator=(const BatchPreview&) = delete;

    void Open(Make make, size_t number = 0);  // `make` is called on the worker
    void Go(size_t number);
    void Close();
    bool IsOpen() const { return run_ != nullptr; }

    struct State {
        bool reading = false;                       // a batch that was asked for has not come yet
        std::shared_ptr<const PreviewBatch> batch;  // the last one that came
        std::string problem;                        // why the one asked for did not
        Filler whole;                               // of the epoch's batches read for it so far
        bool whole_done = false;
    };
    State Now() const;

private:
    struct Run;
    static void Work(Run& run, const BatchPreviewSource::Stopped& stopped);
    void Start();
    std::shared_ptr<Run> run_;
};

struct ColumnView {
    std::string name, shape;
    TypeOfData::Preview preview = TypeOfData::Preview::Value;
    size_t part = 0;
};
struct CellView {
    std::string text;
    std::filesystem::path file;
    // Of a part that is filled up: this row's own steps, and what part of the
    // batch's they are; the rest is filler.
    int32_t length = -1;
    float real = 1.0f;
};
struct RowView {
    int64_t row = -1;
    std::vector<CellView> cells;
};
struct Tile {
    std::string label, value, note;
};
struct BatchView {
    std::string title;  // "Batch 1 of 9, training, 32 rows"
    bool previous = false, next = false;
    std::vector<ColumnView> columns;
    std::vector<RowView> rows;
    std::string more;   // "The first 8 rows of 32."
    std::vector<Tile> tiles;
    std::string note;
};
BatchView BuildBatchView(const PreviewBatch& batch, const Filler& whole, bool whole_done);

}  // namespace cyxwiz::batch_view
