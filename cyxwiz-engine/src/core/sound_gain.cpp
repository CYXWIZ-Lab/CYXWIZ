#include "sound_gain.h"

#include "algorithms/arrayfire_host_values.h"
#include "dataset_batcher.h"
#include "graph_compiler.h"
#include "noise_removal.h"
#include "paired_speech_text.h"

#include <cyxwiz/sequence_lengths.h>

#include <arrayfire.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace cyxwiz {

namespace {

const BatchField& Part(const Batch& batch, const char* name) {
    if (const BatchField* field = batch.FindField(name)) return *field;
    throw std::runtime_error(std::string("the SI-SDR gain reads the batch's '") + name + "' part, and the batch has " +
                             BatchShapesText(batch));
}

// A sound [clips, samples] or [clips, samples, 1] as (samples, clips).
af::array Waves(const Tensor& sound, dim_t samples, dim_t clips) {
    if (static_cast<dim_t>(sound.NumElements()) != samples * clips)
        throw std::runtime_error("the SI-SDR gain compares sounds of one length: " + std::to_string(sound.NumElements()) +
                                 " values for " + std::to_string(clips) + " clips of " + std::to_string(samples) +
                                 " samples");
    return af::moddims(sound.GetRowMajorFlatArray(), samples, clips);
}

std::string Clips(size_t count) { return std::to_string(count) + (count == 1 ? " clip" : " clips"); }

}  // namespace

RunMeasure SiSdrGainMeasure() {
    RunMeasure m;
    m.key = kSiSdrGainKey;
    m.name = "SI-SDR gain";
    m.task = "noise_removal";
    m.unit = "dB";
    m.decimals = 1;
    m.sign = true;
    m.chart_title = "SI-SDR gain (dB)";
    m.val_what = "SI-SDR gain on the validation clips";
    m.val_about = "how much closer to the clean clip the sound is after the model than before it (0 dB: the model did "
                  "nothing useful).";
    m.train_what = "SI-SDR gain on the training clips";
    m.train_about = "each clip measured as its batch trained.";
    m.test_about = "The gain is how much closer to the clean clip the sound is after the model than before it. 0 dB "
                   "means the model did nothing useful.";
    m.none_card = "no noisy clip";
    m.none_test = "no clip with noise to take out";
    m.none_header = "(no clip with noise to take out)";
    m.none_log = "none";
    return m;
}

bool SiSdrZeroMean(const TrainingConfiguration& config) {
    bool zero_mean = false;
    for (const CompiledLoss& loss : RunLosses(config))
        if (loss.type == gui::NodeType::SISDRLoss) {
            if (const std::string error = ReadSiSdrLoss(loss.params, zero_mean); !error.empty())
                throw std::invalid_argument("SI-SDR Loss: " + error);
            break;
        }
    return zero_mean;
}

std::optional<double> SiSdrOf(const std::vector<float>& sound, const std::vector<float>& clean, size_t samples,
                              bool zero_mean) {
    if (samples == 0 || samples > sound.size() || samples > clean.size())
        throw std::invalid_argument("SI-SDR over " + std::to_string(samples) + " samples of sounds of " +
                                    std::to_string(sound.size()) + " and " + std::to_string(clean.size()));
    SISDRLoss loss(zero_mean, 1e-8f, Reduction::None);
    // The clean sound's power as the loss reads it: at eps or below it counts
    // no clip.
    double sum = 0.0, squares = 0.0;
    for (size_t i = 0; i < samples; ++i) {
        sum += clean[i];
        squares += static_cast<double>(clean[i]) * clean[i];
    }
    if (zero_mean) squares -= sum * sum / static_cast<double>(samples);
    if (squares <= loss.Eps()) return std::nullopt;
    try {
        const std::vector<size_t> shape{1, samples, 1};
        const Tensor made = loss.Forward(Tensor(shape, sound.data()), Tensor(shape, clean.data()));
        return -DeviceToHostValues(made.GetRowMajorFlatArray(), "SI-SDR").at(0);
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("the SI-SDR", e));
    }
}

SoundGain::SoundGain(const TrainingConfiguration& config)
    : zero_mean_(SiSdrZeroMean(config)), loss_(zero_mean_, 1e-8f, Reduction::None) {}

void SoundGain::Add(const Tensor& prediction, const Batch& batch) {
    const BatchField& clean = Part(batch, kCleanPart);
    const BatchField& heard = Part(batch, batch.FindField(kSoundPart) ? kSoundPart : kSpeechAudioField);
    const auto& shape = clean.values.Shape();
    const auto clips = static_cast<dim_t>(shape.at(0)), samples = static_cast<dim_t>(shape.at(1));
    const auto lengths =
        clean.HasLengths() ? std::make_shared<const SequenceLengths>(clean.lengths, shape.at(1)) : nullptr;
    try {
        const af::array target = Waves(clean.values, samples, clips);
        const af::array added = Waves(heard.values, samples, clips) - target;
        // The clean clip's power as the loss reads it, and what was added to
        // it. A clip's samples end in zeros in both sounds.
        af::array power = af::sum(target * target, 0);
        if (zero_mean_) {
            const af::array own = lengths ? af::moddims(af::flat(lengths->Lengths().GetArray()).as(f32), 1, clips)
                                          : af::constant(static_cast<double>(samples), 1, clips, f32);
            const af::array total = af::sum(target, 0);
            power = power - total * total / af::max(own, 1.0);
        }
        const double eps = loss_.Eps();
        const af::array counted = af::flat((power > eps && af::sum(added * added, 0) > eps).as(f32));
        const af::array count = af::sum(counted);
        // -SI-SDR of each clip; a clip left out adds nothing to the sums.
        loss_.SetSequenceLengths(lengths);
        const auto mean_of = [&](const Tensor& sound) {
            const Tensor same = sound.Shape() == shape ? sound : sound.Reshape(shape);
            const af::array each = af::flat(loss_.Forward(same, clean.values).GetRowMajorFlatArray());
            return Tensor::FromRowMajorFlatArray(-af::sum(each * counted) / af::max(count, 1.0), {1});
        };
        const Tensor weight = Tensor::FromRowMajorFlatArray(count, {1});
        before_.AddLoss(mean_of(heard.values), &weight, 0.0f);
        after_.AddLoss(mean_of(prediction), &weight, 0.0f);
        before_.AddHostCounts(0, static_cast<uint64_t>(clips));
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("the SI-SDR gain", e));
    }
}

void SoundGain::Restore(const Totals& totals) {
    before_.Restore(totals[0]);
    after_.Restore(totals[1]);
}

SoundGain::Totals SoundGain::Read(std::string_view operation) {
    return {before_.Read(operation, operation), after_.Read(operation, operation)};
}

RunMeasureValue SoundGain::Value(std::string_view operation) {
    const auto [before, after] = Read(operation);
    const RunMeasure measure = SiSdrGainMeasure();
    RunMeasureValue out;
    const auto clips = static_cast<size_t>(before.weight_sum + 0.5);
    const size_t left_out = before.total > clips ? static_cast<size_t>(before.total) - clips : 0;
    const auto figure = [&out](const char* key, double value, const char* name, std::string text, const char* detail) {
        out.figures.push_back({key, value, name, std::move(text), detail});
    };
    if (clips > 0) {
        const double noisy = before.loss_sum / before.weight_sum, cleaned = after.loss_sum / after.weight_sum;
        out.value = cleaned - noisy;
        out.text = MeasureText(measure, *out.value);
        out.detail = "mean of " + Clips(clips) + (left_out > 0 ? ", " + std::to_string(left_out) + " left out" : "");
        RunMeasure level = measure;  // a level, not a gain: no plus
        level.sign = false;
        figure("before_db", noisy, "Before the model", MeasureText(level, noisy), "the noisy clips");
        figure("after_db", cleaned, "After the model", MeasureText(level, cleaned), "the cleaned clips");
    }
    figure("clips", static_cast<double>(clips), "", "", "");
    figure("clips_left_out", static_cast<double>(left_out), "", "", "");
    if (left_out > 0)
        out.note = measure.test_about + " " + Clips(left_out) + (left_out == 1 ? " is" : " are") +
                   " not in it: silent, or with nothing added to take out.";
    return out;
}

}  // namespace cyxwiz
