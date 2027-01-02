#include "tested_rows.h"

#include "input_as_answer.h"
#include "model_builder.h"
#include "normalize_divisor.h"
#include "part_reader.h"
#include "sequence_length_readers.h"
#include "studio_capture_device.h"
#include "test_executor.h"
#include "training_pass.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

constexpr const char* kStopped = "Cancelled.";  // ExploreJob's word for it
constexpr const char* kOtherModel = "The model in use is not the one of this test: run the test again.";

// The pin the loss's targets read, where the Data Loader lists its pins.
const DataPin* AnswerPin(const TrainingConfiguration& config, const std::string& part) {
    for (const DataPin& pin : config.loader_pins.pins)
        if (pin.name == part) return &pin;
    return nullptr;
}

row_errors::OwnUnits UnitsOf(const TrainingConfiguration& config, const CompiledLoss& loss, bool pictures) {
    row_errors::OwnUnits units;
    units.log1p = config.HasFields() && loss.continuous && LossTargetsLog1p(loss.params);
    const GraphPreprocessingConfig& steps = config.preprocessing;
    // A sound's Normalize may scale by bin or by clip: its rows stay as the loss saw them.
    if (!NormalizeScales(config, loss) || config.preprocessing_domain == PreprocessingDomain::Audio || config.loader_pins.SoundsOf(loss.target_part)) return units;
    const bool several = (pictures || steps.norm_per_column) && !steps.norm_channel_mean.empty() && steps.norm_channel_mean.size() == steps.norm_channel_std.size();
    units.mean = several ? std::vector<double>(steps.norm_channel_mean.begin(), steps.norm_channel_mean.end()) : std::vector<double>{steps.norm_mean};
    if (several)
        for (const float std_dev : steps.norm_channel_std) units.divisor.push_back(NormalizeDivisor(std_dev));
    else
        units.divisor = {NormalizeDivisor(steps.norm_std)};
    units.usual_spread = several && !pictures && !units.log1p;
    return units;
}

row_errors::RowForm FormOf(const TrainingConfiguration& config, const TrainedRun* trained, const IBatcher& rows) {
    const CompiledLoss loss = RunLosses(config).front();
    const DataPin* pin = config.HasFields() ? AnswerPin(config, loss.target_part) : nullptr;
    row_errors::RowForm form;
    form.known = true;
    form.pictures = pin ? pin->type == kPictureType : !config.HasFields() && config.preprocessing_domain == PreprocessingDomain::Image;
    form.units = UnitsOf(config, loss, form.pictures);
    if (form.pictures) return form;
    if (!config.HasFields()) {
        form.columns = rows.FeatureColumnNames();
    } else if (pin && pin->type == kNumbersType) {
        form.columns = pin->columns;
        // A pin of every number column: the ones the model learned.
        if (pin->from == DataPin::From::Together)
            if (const FittedStep* read = FindFittedStep(trained ? trained->config.fitted_steps : config.fitted_steps, kNumberColumns, pin->name))
                if (const auto names = read->text.find("columns"); names != read->text.end()) form.columns = names->second;
    }
    return form;
}

// Row after row on the host, whether the tensor has its rows first or, as
// pictures the model runs on, last.
std::vector<float> RowAfterRow(const Tensor& values, size_t rows, bool rows_last) {
    const float* read = values.ReadData<float>();
    const size_t count = values.NumElements(), width = count / rows;
    if (!rows_last) return {read, read + count};
    std::vector<float> out(count);
    for (size_t at = 0; at < width; ++at)
        for (size_t row = 0; row < rows; ++row) out[row * width + at] = *read++;
    return out;
}

double RootMeanSquare(const float* values, size_t count) {
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) sum += static_cast<double>(values[i]) * values[i];
    return std::sqrt(sum / static_cast<double>(std::max<size_t>(count, 1)));
}

}  // namespace

TestedRows::TestedRows(TrainingConfiguration config, std::optional<TrainedRun> trained, int batch_size, uint64_t model_serial,
                       std::optional<ProcessDeviceSelection> device, Sources sources)
    : config_(std::move(config)), trained_(std::move(trained)), batch_size_(std::max(batch_size, 1)), model_serial_(model_serial), device_(device),
      sources_(std::move(sources)) {}

TestRoleBuilder TestedRows::Noting(std::shared_ptr<TestedRows> rows, TestRoleBuilder build) {
    return [rows = std::move(rows), build = std::move(build)](TrainingConfiguration& config, int batch_size, const TrainedRun* trained,
                                                              const std::function<bool()>& stopped) {
        TestRoleBatcher role = build(config, batch_size, trained, stopped);
        if (role.rows && AnswersWithRows(config, RunLosses(config).front())) {
            row_errors::RowForm form = FormOf(config, trained, *role.rows);
            const std::lock_guard lock(rows->mutex_);
            rows->form_ = std::move(form);
        }
        return role;
    };
}

row_errors::RowForm TestedRows::Form() const {
    const std::lock_guard lock(mutex_);
    return form_;
}

std::shared_ptr<IExecutableModel> TestedRows::Model() const {
    ModelInUse in_use = sources_.model();
    return in_use.serial == model_serial_ ? std::move(in_use.model) : nullptr;
}

std::string TestedRows::Waits() const {
    if (!Model()) return kOtherModel;
    if (has_model_) return {};  // a page that was left: the next waits for it in Read
    const std::string busy = sources_.busy();
    return busy.empty() ? busy : busy + ": the rows are read when it has finished.";
}

void TestedRows::Close() {
    std::shared_ptr<Opened> opened;  // ends outside the lock
    const std::lock_guard lock(mutex_);
    opened = std::exchange(opened_, nullptr);
    ++closed_;
}

std::shared_ptr<TestedRows::Opened> TestedRows::Open(const std::function<bool()>& stopped) {
    uint64_t closed = 0;
    {
        const std::lock_guard lock(mutex_);
        if (opened_) return opened_;
        closed = closed_;
    }
    const TrainingRecipe recipe = sources_.recipe(config_);
    if (!recipe.make_test) throw std::runtime_error(recipe.error.empty() ? "the data has no test part" : recipe.error);
    // Its rows can lie on the device: whoever lets go of it last does so there.
    const std::shared_ptr<Opened> opened(new Opened, [device = device_](Opened* gone) {
        const DeviceOnThread there(device);
        delete gone;
    });
    opened->config = config_;
    opened->rows = recipe.make_test(opened->config, batch_size_, trained_ ? &*trained_ : nullptr, stopped).rows;
    if (!opened->rows) throw std::runtime_error("the data gives no rows");
    const std::lock_guard lock(mutex_);
    if (closed == closed_) opened_ = opened;
    return opened;
}

RowsReadAgain TestedRows::Read(const std::vector<int64_t>& rows, const std::vector<float>& errors, const std::function<bool()>& stopped) {
    const std::lock_guard one_at_a_time(reading_);
    RowsReadAgain out;
    const auto failed = [&out](std::string error, bool busy = false) {
        out.rows.clear();
        out.error = std::move(error);
        out.busy = busy;
        return std::move(out);
    };
    const auto is_stopped = [&stopped] { return stopped && stopped(); };
    try {
        if (is_stopped()) return failed(kStopped);
        // A worker starts on ArrayFire's default backend; the weights live on the
        // model's, and so must the rows.
        if (device_)
            if (const auto active = Device(device_->type, device_->device_id).ActivateExact(false); !active.success)
                return failed("The device that holds the model cannot be used: " + active.message);
        // Opening the data can take a while: Train may start meanwhile.
        const std::shared_ptr<Opened> opened = Open(is_stopped);
        if (is_stopped()) return failed(kStopped);

        const std::shared_ptr<ActiveModelUse> use = sources_.claim();
        if (!use) return failed({}, true);
        has_model_ = true;
        const std::shared_ptr<void> let_go(nullptr, [this](void*) { has_model_ = false; });
        const std::shared_ptr<IExecutableModel> model = Model();
        if (!model) return failed(kOtherModel);
        RouteSequenceLengths(*model, opened->config);
        GiveNodeEnds(*model, opened->config);
        model->SetTraining(false);
        out.form = Form();
        // No more rows at once than the test gave the model.
        const auto at_once = static_cast<size_t>(batch_size_);
        for (size_t from = 0; from < rows.size(); from += at_once) {
            if (is_stopped()) return failed(kStopped);
            const size_t to = std::min(rows.size(), from + at_once);
            try {
                ReadSome(*model, *opened, rows, errors, from, to, out);
            } catch (const std::exception&) {
                // One row that cannot be read hides no other.
                for (size_t row = from; row < to; ++row) {
                    out.rows.resize(row);
                    try {
                        ReadSome(*model, *opened, rows, errors, row, row + 1, out);
                    } catch (const std::exception& e) {
                        out.rows.resize(row);
                        out.rows.push_back({std::string("The row cannot be read again: ") + e.what(), {}, {}});
                    }
                }
            }
        }
        return out;
    } catch (const std::exception& e) {
        if (is_stopped()) return failed(kStopped);
        return failed(std::string("The rows cannot be read again: ") + e.what());
    }
}

void TestedRows::ReadSome(IExecutableModel& model, const Opened& opened, const std::vector<int64_t>& rows, const std::vector<float>& errors, size_t from,
                          size_t to, RowsReadAgain& out) const {
    const size_t count = to - from;
    const auto batch = opened.rows->GetSourceSamples(std::vector<size_t>(rows.begin() + static_cast<std::ptrdiff_t>(from), rows.begin() + static_cast<std::ptrdiff_t>(to)));
    if (!batch || batch->size != count) throw std::runtime_error("this data does not give its rows by their number");
    Tensor targets, in_units;
    const TrainingStepInput step = TrainingPassBatches::SampleStep(*batch, opened.config, targets);
    const Tensor predictions = ForwardStep(model, opened.config, step);
    if (!step.targets || predictions.Shape() != step.targets->Shape()) throw std::runtime_error("the model gives rows of another size than the data's");
    const Tensor& given = InTargetUnits(opened.config.loss_type, predictions, in_units);
    const Tensor again = RowErrors(step, given);
    const float* now = again.ReadData<float>();

    const bool rows_last = step.pictures && step.targets == step.pictures;
    const std::vector<float> truth = RowAfterRow(*step.targets, count, rows_last), model_gave = RowAfterRow(given, count, rows_last);
    out.width = truth.size() / count;
    if (out.form.pictures) {
        // A pin's pictures as the batch holds them; the Data's as the run knows them.
        const CompiledLoss loss = RunLosses(opened.config).front();
        const BatchField* part = opened.config.HasFields() ? batch->FindField(loss.target_part) : nullptr;
        std::vector<size_t> shape = part ? part->values.Shape() : opened.config.input_shape;
        if (part && !shape.empty()) shape.erase(shape.begin());
        if (shape.size() != 3 || shape[0] * shape[1] * shape[2] != out.width) throw std::runtime_error("the size of its pictures is not known");
        out.form.height = shape[0], out.form.width = shape[1], out.form.channels = shape[2];
    }
    for (size_t i = 0; i < count; ++i) {
        const float *row = truth.data() + i * out.width, *back = model_gave.data() + i * out.width;
        const float kept = errors[from + i];
        RowsReadAgain::Row read;
        if (!row_errors::SameError(kept, now[i], RootMeanSquare(row, out.width)))
            read.problem = "This row's error is " + row_errors::ErrorText(now[i]) + " now and was " + row_errors::ErrorText(kept) +
                           " in the test: its data changed since. Run the test again.";
        else if (out.form.pictures)
            read.pictures = row_errors::PicturesOf(row, back, out.form);
        else
            read.furthest = row_errors::FurthestOff(row, back, out.width, out.form.units, TestingMetrics::kMaxKeptRowValues);
        out.rows.push_back(std::move(read));
    }
}

}  // namespace cyxwiz
