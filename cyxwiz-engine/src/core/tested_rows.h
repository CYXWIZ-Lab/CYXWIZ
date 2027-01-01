#pragma once

// The rows of a finished test, read again for Results > Test > Errors
// (TOFIX222). A test of a model whose answer is a row of numbers or a picture
// keeps each row's error, and of wide rows nothing more. A page of them is read
// again when it is shown: exactly those rows, through the test's own batcher
// (the trained run's fitted steps, no random ones) and the model that was
// tested, as the jobs beside Train and Test run it (active_model_use.h). A row
// that no longer gives the error the test kept is named, never shown.

#include "active_model_use.h"
#include "row_errors_presentation.h"
#include "training_recipe.h"

#include <cyxwiz/device.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

// Some rows read again, in the order they were asked for.
struct RowsReadAgain {
    struct Row {
        std::string problem;  // why it is not shown; empty: it is as the test saw it
        row_errors::RowPictures pictures;              // of a picture
        std::vector<row_errors::Difference> furthest;  // of a row of numbers: at most TestingMetrics::kMaxKeptRowValues
    };
    std::vector<Row> rows;
    row_errors::RowForm form;  // as the test's, with the picture's size
    size_t width = 0;          // the values of a row
    std::string error;         // why none was read
    bool busy = false;         // another job took the model meanwhile: none was read, ask again
    bool ok() const { return error.empty(); }
};

class TestedRows {
public:
    struct ModelInUse {
        std::shared_ptr<IExecutableModel> model;
        uint64_t serial = 0;  // ActiveModelInfo::serial
    };
    // What a page is read with at that moment.
    struct Sources {
        std::function<TrainingRecipe(const TrainingConfiguration&)> recipe;  // the data the graph names, as it is loaded now
        std::function<ModelInUse()> model;
        std::function<std::string()> busy;  // ActiveModelBusy
        std::function<std::shared_ptr<ActiveModelUse>()> claim;
    };
    // The test as it starts: its configuration, the run that trained the model,
    // and the model's serial and device.
    TestedRows(TrainingConfiguration config, std::optional<TrainedRun> trained, int batch_size, uint64_t model_serial,
               std::optional<ProcessDeviceSelection> device, Sources sources);

    // `build` for the test itself, noting what its rows hold as it opens them.
    static TestRoleBuilder Noting(std::shared_ptr<TestedRows> rows, TestRoleBuilder build);
    row_errors::RowForm Form() const;
    // Why no row can be read now, in words, asked before each page: another
    // model is in use, or Train, a test or another job has it. Empty: they can.
    std::string Waits() const;

    // On a worker. `rows`: their numbers in the test's data (TestingMetrics::
    // row_ids); `errors`: the ones the test kept. `stopped` is asked between the
    // steps; the error is then "Cancelled.".
    RowsReadAgain Read(const std::vector<int64_t>& rows, const std::vector<float>& errors, const std::function<bool()>& stopped);
    // Forgets the data it holds open between two pages. Any thread.
    void Close();

private:
    struct Opened {
        TrainingConfiguration config;  // as the role finished it
        std::shared_ptr<IBatcher> rows;
    };
    std::shared_ptr<IExecutableModel> Model() const;  // the tested one; null: another is in use
    std::shared_ptr<Opened> Open(const std::function<bool()>& stopped);
    void ReadSome(IExecutableModel& model, const Opened& opened, const std::vector<int64_t>& rows, const std::vector<float>& errors, size_t from, size_t to,
                  RowsReadAgain& out) const;

    const TrainingConfiguration config_;
    const std::optional<TrainedRun> trained_;
    const int batch_size_;
    const uint64_t model_serial_;
    const std::optional<ProcessDeviceSelection> device_;
    const Sources sources_;

    std::mutex reading_;                // one page at a time: a batcher serves one reader
    std::atomic<bool> has_model_ = false;  // a page of these rows is what the model is busy with
    mutable std::mutex mutex_;          // the three below
    row_errors::RowForm form_;
    std::shared_ptr<Opened> opened_;
    uint64_t closed_ = 0;  // times: what was being opened when it was closed is not kept
};

}  // namespace cyxwiz
