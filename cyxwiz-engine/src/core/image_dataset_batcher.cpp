#include "image_dataset_batcher.h"
#include "image_cv_steps.h"
#include "sample_transform_history.h"
#include <cyxwiz/training_trace.h>
#include <sstream>
#include "image_channel_stats.h"
#include <arrayfire.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <stdexcept>
#include <filesystem>
#include <string>
#include <unordered_set>
#include <utility>

namespace cyxwiz {

namespace {

// The copy budget's name for this batcher's uploads (batch_uploads.h).
constexpr const char* kUploader = "ImageDatasetBatcher";

// The images the split is made over: every one except `excluded` (a
// Quality node's rejects and the images the index found unreadable, as the
// compile counts), in set order. Files that fail to decode here are taken
// out of their part after the split (Split), so the parts stay the counted ones.
std::vector<size_t> UsableImages(const PreparedImageSet& images, const std::vector<std::string>& excluded) {
    const std::unordered_set<std::string> left_out(excluded.begin(), excluded.end());
    std::vector<size_t> kept;
    kept.reserve(images.Count());
    for (size_t i = 0; i < images.Count(); ++i)
        if (!left_out.count(images.Files()[i])) kept.push_back(i);
    return kept;
}

}  // namespace

ImageDatasetBatcher::ImageDatasetBatcher(
    std::shared_ptr<const PreparedImageSet> images,
    int batch_size,
    const SampleSplitSettings& split,
    bool shuffle,
    uint32_t shuffle_seed)
    : images_(std::move(images)), split_(split), order_(kUploader, batch_size, shuffle, shuffle_seed),
      rows_(images_, kUploader), changes_rng_(shuffle_seed ^ 0x9E3779B9u)
{
    if (batch_size <= 0) throw std::invalid_argument("ImageDatasetBatcher: batch size must be positive");
    if (!images_ || images_->Count() == 0) {
        spdlog::error("ImageDatasetBatcher: no prepared images");
        return;
    }
    if (!images_->Unreadable().empty())
        spdlog::warn("ImageDatasetBatcher: {} of {} images cannot be read and are left out (first: {})",
                     images_->Unreadable().size(), images_->Count(), images_->Unreadable().front());
    // Until ExcludeFiles hands the compile's list, the files that do not
    // decode are left out before the split (no index to follow).
    Split(UsableImages(*images_, images_->Unreadable()));
    Reset();
    spdlog::info("ImageDatasetBatcher: {} train / {} validation / {} test images at {}x{}, {} classes, "
                 "batch_size={}", SamplesIn(BatcherPhase::Train), SamplesIn(BatcherPhase::Val), SamplesIn(BatcherPhase::Test),
                 images_->Width(), images_->Height(), images_->ClassNames().size(), batch_size);
}

void ImageDatasetBatcher::Split(const std::vector<size_t>& usable) {
    auto parts = SplitSamples(usable, images_->Labels(), split_);
    // A file the index read but that does not decode (a truncated JPEG):
    // out of its own part, so the other images stay where the split put them.
    const std::unordered_set<std::string> broken(images_->Unreadable().begin(), images_->Unreadable().end());
    decode_failures_.clear();
    for (auto* part : {&parts.train, &parts.val, &parts.test}) {
        const auto end = std::remove_if(part->begin(), part->end(),
                                        [&](size_t i) {
                                            if (!broken.count(images_->Files()[i])) return false;
                                            decode_failures_.push_back(i);
                                            return true;
                                        });
        part->erase(end, part->end());
    }
    const size_t dropped = decode_failures_.size();
    if (dropped > 0)
        spdlog::warn("ImageDatasetBatcher: {} image(s) the index read cannot be decoded; left out of their part", dropped);
    order_.SetParts(std::move(parts));
}

void ImageDatasetBatcher::SetLoader(const RowOrderSettings& settings) {
    if (!images_) return;
    // Images of one size: as many rows as ever, whatever length was asked for.
    RowOrderSettings by_rows = settings;
    by_rows.loader.batch_by = LoaderSettings::CountBy::Rows;
    order_.SetLoader(by_rows, {images_->Labels(), {}, {}});
}

const std::vector<std::string>& ImageDatasetBatcher::Files() const {
    static const std::vector<std::string> none;
    return images_ ? images_->Files() : none;
}

std::function<std::string(int64_t)> ImageDatasetBatcher::RowFileLookup() const {
    return [files = images_ ? images_->SharedFiles() : nullptr](int64_t row) -> std::string {
        if (!files || row < 0 || static_cast<uint64_t>(row) >= files->size()) return {};
        return (*files)[static_cast<size_t>(row)];
    };
}

void ImageDatasetBatcher::ExcludeFiles(const std::vector<std::string>& files) {
    // An empty index exclusion list still matters when decoding found
    // unreadable files. Assign those rows first, then drop them in Split().
    if (!images_ || (files.empty() && images_->Unreadable().empty())) return;
    const auto kept = UsableImages(*images_, files);
    const size_t left_out = images_->Count() - kept.size();
    Split(kept);
    Reset();
    spdlog::info("ImageDatasetBatcher: {} of {} images left out before the split (a Quality node's or a Row Filter's, or unreadable in "
                 "the image index); split: {} train / {} "
                 "validation / {} test", left_out, images_->Count(), SamplesIn(BatcherPhase::Train),
                 SamplesIn(BatcherPhase::Val), SamplesIn(BatcherPhase::Test));
}

namespace {
// Created on the producing thread only for the scheduled capture prefix.
// Keep host-side draw metadata, never pixels or generated noise arrays.
class TraceImages final : public ImageTrace {
    backward_history::BatchReceipt& receipt_;
    const image::ImageAugmentation& plan_;
    ImageTrace* previous_;
    size_t total_;
    const uint32_t* rows_;
    bool training_;
    bool failed_ = false;

    static std::string Dimensions(image::ImageShape s) {
        return std::to_string(s.height)+" x "+std::to_string(s.width)+" x "+std::to_string(s.channels);
    }
    template<class Describe>
    void Append(const std::string& name, image::ImageShape before, image::ImageShape after, Describe describe) {
        if (failed_) return;
        ++receipt_.origin.stages;
        if (receipt_.steps.size()>=32) return;
        backward_history::TransformStep step;
        step.name=name.size()<=96 ? name : "Image operation (long description omitted)";
        step.before=Dimensions(before);
        step.after=Dimensions(after);
        for (size_t i=0; i<std::min<size_t>(total_,128); ++i) {
            auto text=describe(i);
            if (text.size()>512) text="Parameters exceed the recording limit.";
            step.decisions.push_back(std::move(text));
        }
        receipt_.steps.push_back(std::move(step));
    }
    void Fail() noexcept { failed_=true; receipt_.steps.clear(); receipt_.origin={}; }
public:
    TraceImages(backward_history::BatchReceipt& receipt, const image::ImageAugmentation& plan,
                const uint32_t* rows, size_t total, image::ImageShape shape, bool training, std::optional<uint32_t> seed) noexcept
        : receipt_(receipt), plan_(plan), previous_(ExchangeImageTrace(this)), total_(total), rows_(rows), training_(training) {
        try {
            receipt_.rows.assign(rows,rows+total);
            Append("Prepared image",shape,shape,[&](size_t i) {
                return "Index "+std::to_string(rows[i])+(training && seed?"   Epoch augmentation seed "+std::to_string(*seed):"");
            });
        } catch (...) { Fail(); }
    }
    ~TraceImages() { ExchangeImageTrace(previous_); }
    void OnOperation(const image::ImageOp& op, const image::ImageOpDraws& d,
                     const image::ImageShape& in, const image::ImageShape& out) noexcept override try {
        Append(ImageOpText(op),in,out,[&](size_t i) {
            // Validation draws centered coordinates for crops and no draw for training-only ops.
            const bool centered=!training_ && (op.kind==image::ImageOpKind::RandomCrop ||
                                                op.kind==image::ImageOpKind::RandomResizedCrop);
            if (!training_ && !centered && image::IsRandomImageOp(op.kind))
                return std::string("Skipped for validation");
            if (i<d.apply.size() && !d.apply[i]) return std::string("Skipped");
            if (i<d.box_height.size() && !d.box_height[i]) return std::string("Unchanged");
            std::ostringstream s;
            s << (centered?"Center crop":"Applied");
            if (i<d.top.size()) {
                s << "   x " << d.left.at(i) << "   y " << d.top[i];
                if (op.padding) s << "   padding " << op.padding;
                if (i<d.box_height.size()) s << "   box " << d.box_width.at(i) << " x " << d.box_height[i];
            }
            if (i<d.angle.size()) s << "   angle " << d.angle[i] << " degrees";
            if (op.kind==image::ImageOpKind::GaussianNoise && d.noise.empty())
                s << "   noise seed " << d.noise_seed;
            auto series=[&](const char* label,const auto& list) {
                if (i>=list.size() || list[i].empty()) return;
                s << "   " << label;
                size_t shown=0;
                for (auto value:list[i]) {
                    if (shown++==16) { s << " ..."; break; }
                    s << " " << value;
                }
            };
            series("Factors",d.factors);
            series("Order",d.order);
            series("Corners",d.corners);
            series("Weights",d.weights);
            return s.str();
        });
    } catch (...) { Fail(); }
    void OnMix(const image::BatchMixDraw& d, const image::ImageShape& shape) noexcept override try {
        const bool cut=plan_.mix==image::BatchMix::CutMix;
        Append(cut?"CutMix":"MixUp",shape,shape,[&](size_t i) {
            if (!d.apply) return std::string("Skipped");
            const size_t parent=(i+total_-1)%total_;
            std::ostringstream s;
            s << "Own share " << d.lambda << "   slot " << parent+1 << " (row " << rows_[parent]
              << ") share " << 1.f-d.lambda;
            if (cut) s << "   x " << d.left << "   y " << d.top << "   box " << d.width << " x " << d.height;
            return s.str();
        });
    } catch (...) { Fail(); }
    void Finish(image::ImageShape shape) noexcept try {
        if (plan_.normalize) Append("Normalize",shape,shape,[&](size_t) {
            std::ostringstream s;
            if (plan_.channel_mean.empty()) s << "Mean " << plan_.mean << "   std " << plan_.std_dev;
            else for (size_t j=0;j<std::min<size_t>(8,plan_.channel_mean.size());++j)
                s << "Channel " << j << " mean " << plan_.channel_mean[j] << " std " << plan_.channel_std.at(j) << "   ";
            return s.str();
        });
    } catch (...) { Fail(); }
};
} // namespace

Batch ImageDatasetBatcher::GetNextBatch() {
    if (!images_) return {};
    const std::span<const uint32_t> rows = order_.BatchRows();
    if (rows.empty()) return {};
    const bool train = order_.Phase() == BatcherPhase::Train;
    std::shared_ptr<backward_history::BatchReceipt> receipt;
    std::optional<TraceImages> trace;
    if (TakeTrace(rows.size())) {
        receipt=std::make_shared<backward_history::BatchReceipt>();
        receipt->origin={backward_history::ReaderKind::Image,order_.Place()};
        trace.emplace(*receipt,rows_.Plan(),rows.data(),rows.size(),rows_.Decoded(),train,changes_seed_);
    }
    Batch batch = AssembleBatch(rows, train);
    if (trace) trace->Finish(rows_.Shape());
    batch.trace=std::move(receipt);
    order_.Advance();
    batch.last = IsEpochComplete();
    return batch;
}

size_t ImageDatasetBatcher::SourceSampleCount() const {
    return images_ ? images_->Count() : 0;
}

std::optional<Batch> ImageDatasetBatcher::GetSourceSamples(const std::vector<size_t>& indices) {
    if (!images_ || indices.empty()) return std::nullopt;
    for (size_t index : indices) {
        if (index >= images_->Count())
            throw std::out_of_range("image " + std::to_string(index) + " is outside the " +
                                    std::to_string(images_->Count()) + " images");
    }
    return AssembleBatch(std::vector<uint32_t>(indices.begin(), indices.end()), /*train=*/false);
}

std::vector<int> ImageDatasetBatcher::ClassesOf(BatcherPhase phase) const {
    std::vector<int> classes;
    if (!images_) return classes;
    const auto& labels = images_->Labels();
    for (const size_t index : Part(phase))
        if (index < labels.size()) classes.push_back(labels[index]);
    return classes;
}

std::optional<TrainChannelMoments> ImageDatasetBatcher::MeasureTrainChannels() const {
    // The prepared pixels are what Normalize receives only when no image
    // step runs on each batch; otherwise it measures the batches themselves.
    if (!images_ || !rows_.Plan().ops.empty()) return std::nullopt;
    const ImageChannelStats stats = MeasureImageChannelStats(*images_, Part(BatcherPhase::Train));
    TrainChannelMoments moments;
    moments.mean = stats.mean;
    moments.std_dev = stats.std_dev;
    moments.items = stats.images;
    moments.total = SamplesIn(BatcherPhase::Train) + SamplesIn(BatcherPhase::Val) + SamplesIn(BatcherPhase::Test);
    return moments;
}

std::optional<BatcherPhase> ImageDatasetBatcher::SourceSamplePart(size_t index) const {
    for (BatcherPhase phase : {BatcherPhase::Train, BatcherPhase::Val, BatcherPhase::Test}) {
        const auto& part = Part(phase);
        if (std::find(part.begin(), part.end(), index) != part.end()) return phase;
    }
    return std::nullopt;
}

std::string ImageDatasetBatcher::SourceSampleName(size_t index) const {
    const auto& files = Files();
    return index < files.size() ? std::filesystem::path(files[index]).filename().string() : std::string();
}

// The images with these numbers as one batch: labels, the transforms (random
// ones on train batches only), the batch mix and Normalize on the device.
Batch ImageDatasetBatcher::AssembleBatch(std::span<const uint32_t> indices, bool train) {
    const size_t actual_size = indices.size();
    Batch batch;
    if (!targets_)
        throw std::runtime_error("ImageDatasetBatcher: the images' labels have no target form: the run's role "
                                 "transform was not set before the first batch");
    std::vector<int> classes(actual_size);
    for (size_t i = 0; i < actual_size; ++i) classes[i] = images_->Labels()[indices[i]];
    batch.labels = ItemTargets(*targets_, classes, kUploader);
    const bool onehot = targets_->form == TargetForm::OneHot;

    // The transforms, the batch mix (one-hot labels mixed alongside) and
    // Normalize on the device; the batch stays there for the model.
    rows_.KeepOnDevice();
    Tensor rows = rows_.Read(indices, train, changes_rng_, onehot ? &batch.labels : nullptr);
    if (read_ahead_) {
        af::array values = rows.GetRowMajorFlatArray();
        values.eval();
        rows = Tensor::FromRowMajorFlatArray(values, rows.Shape());
    }
    const image::ImageShape shape = rows_.Shape();
    batch.data = flatten_ ? rows : rows.Reshape({actual_size, shape.height, shape.width, shape.channels});

    // Image numbers in the prepared set (= rows of the dataset's index table):
    // test results name the files with them.
    batch.row_ids.assign(indices.begin(), indices.end());
    batch.size = actual_size;
    return batch;
}

void ImageDatasetBatcher::Reset() {
    TracePrefix(0);
    changes_seed_.reset();
    if (const auto seed = order_.Reset()) {
        changes_seed_ = ChangesSeed(*seed);
        changes_rng_.seed(*changes_seed_);
    }
}

void ImageDatasetBatcher::SetRoleTransform(const RoleTransform& transform) {
    targets_ = transform;
    rows_.SetNormalize(transform);
}

std::vector<std::string> ImageDatasetBatcher::ClassNames() const {
    if (!images_) return {};
    return RunClassNames(targets_ ? targets_->labels.get() : nullptr, images_->ClassNames());
}

void ImageDatasetBatcher::SetFlatten(bool flatten) {
    flatten_ = flatten;
}

} // namespace cyxwiz
