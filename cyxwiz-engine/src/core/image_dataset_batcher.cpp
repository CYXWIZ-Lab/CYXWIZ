#include "image_dataset_batcher.h"
#include "image_cv_steps.h"
#include "sample_transform_history.h"
#include <cyxwiz/training_trace.h>
#include <sstream>
#include "batch_uploads.h"
#include "device_data_budget.h"
#include "image_channel_stats.h"
#include "normalize_divisor.h"
#include "cyxwiz/portable_random.h"
#include <arrayfire.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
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

// uint8, one column of H * W * 3 bytes per image (the file's order, no transpose).
struct ImageDatasetBatcher::Resident {
    af::array images;
};

ImageDatasetBatcher::~ImageDatasetBatcher() = default;

ImageDatasetBatcher::ImageDatasetBatcher(
    std::shared_ptr<const PreparedImageSet> images,
    int batch_size,
    const SampleSplitSettings& split,
    bool shuffle,
    uint32_t shuffle_seed)
    : images_(std::move(images)), split_(split), batch_size_(batch_size),
      shuffle_(shuffle), augmentation_rng_(shuffle_seed ^ 0x9E3779B9u), rng_(shuffle_seed)
{
    if (batch_size_ <= 0) throw std::invalid_argument("ImageDatasetBatcher: batch size must be positive");
    if (!images_ || images_->Count() == 0) {
        spdlog::error("ImageDatasetBatcher: no prepared images");
        return;
    }
    decoded_shape_ = {images_->Height(), images_->Width(), images_->Channels()};
    sample_shape_ = decoded_shape_;
    if (!images_->Unreadable().empty())
        spdlog::warn("ImageDatasetBatcher: {} of {} images cannot be read and are left out (first: {})",
                     images_->Unreadable().size(), images_->Count(), images_->Unreadable().front());
    // Until ExcludeFiles hands the compile's list, the files that do not
    // decode are left out before the split (no index to follow).
    Split(UsableImages(*images_, images_->Unreadable()));
    Reset();
    spdlog::info("ImageDatasetBatcher: {} train / {} validation / {} test images at {}x{}, {} classes, "
                 "batch_size={}", train_indices_.size(), val_indices_.size(), test_indices_.size(), images_->Width(),
                 images_->Height(), images_->ClassNames().size(), batch_size_);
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
    train_indices_ = std::move(parts.train);
    val_indices_ = std::move(parts.val);
    test_indices_ = std::move(parts.test);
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

const std::vector<size_t>& ImageDatasetBatcher::Part(BatcherPhase phase) const {
    return phase == BatcherPhase::Val ? val_indices_ : phase == BatcherPhase::Test ? test_indices_ : train_indices_;
}

void ImageDatasetBatcher::ExcludeFiles(const std::vector<std::string>& files) {
    // An empty index exclusion list still matters when decoding found
    // unreadable files. Assign those rows first, then drop them in Split().
    if (!images_ || (files.empty() && images_->Unreadable().empty())) return;
    const auto kept = UsableImages(*images_, files);
    const size_t left_out = images_->Count() - kept.size();
    Split(kept);
    Reset();
    spdlog::info("ImageDatasetBatcher: {} of {} images left out before the split (a Quality node's, or unreadable in "
                 "the image index); split: {} train / {} "
                 "validation / {} test", left_out, images_->Count(), train_indices_.size(), val_indices_.size(),
                 test_indices_.size());
}

Tensor ImageDatasetBatcher::GatherRows(const size_t* indices, size_t n) {
    const size_t row_bytes = images_->RowBytes();
    constexpr auto max_pixels = (std::min)(static_cast<size_t>((std::numeric_limits<dim_t>::max)()),
                                           (std::numeric_limits<size_t>::max)() / sizeof(float));
    if (n == 0 || row_bytes == 0 || n > max_pixels / row_bytes)
        throw std::overflow_error("ImageDatasetBatcher: invalid or oversized Float32 pixel batch");
    if (!resident_tried_) {
        resident_tried_ = true;
        // ArrayFire's CPU backend reads the mapped file directly; a GPU keeps
        // the whole set when it fits the device budget.
        if (images_->Count() > (std::numeric_limits<uint64_t>::max)() / row_bytes)
            throw std::overflow_error("ImageDatasetBatcher: prepared image byte count overflow");
        const uint64_t bytes = static_cast<uint64_t>(images_->Count()) * row_bytes;
        const uint64_t budget = ResidentDataBudgetBytes();
        if (af::getActiveBackend() != AF_BACKEND_CPU && bytes <= budget &&
            bytes <= static_cast<uint64_t>((std::numeric_limits<dim_t>::max)()) &&
            images_->Count() <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            try {
                auto resident = std::make_unique<Resident>();
                resident->images = af::array(static_cast<dim_t>(row_bytes),
                                             static_cast<dim_t>(images_->Count()), images_->Row(0));
                resident->images.eval();
                RecordBatchUpload(kUploader, "images", BatchUploadReason::Resident, {images_->Count(), row_bytes},
                                  DataType::UInt8);
                resident_ = std::move(resident);
                resident_on_ = true;
                spdlog::info("ImageDatasetBatcher: {} images ({:.1f} MB) on the device for the run",
                             images_->Count(), bytes / 1048576.0);
            } catch (const std::exception& e) {
                resident_.reset();
                spdlog::warn("ImageDatasetBatcher: the images could not stay on the device ({}); each batch is "
                             "copied and uploaded", e.what());
            }
        } else if (af::getActiveBackend() != AF_BACKEND_CPU) {
            spdlog::info("ImageDatasetBatcher: {} images ({:.1f} MB) are over the device budget ({:.1f} MB); each "
                         "batch is copied and uploaded", images_->Count(), bytes / 1048576.0, budget / 1048576.0);
        }
    }

    // In-order runs (including previews at a nonzero offset) are already
    // contiguous in both the mapping and the resident column-major array.
    bool contiguous = true;
    for (size_t i = 1; i < n; ++i) {
        if (indices[i] != indices[i - 1] + 1) {
            contiguous = false;
            break;
        }
    }
    af::array rows;
    if (resident_on_) {
        if (contiguous) {
            rows = resident_->images(af::span, af::seq(static_cast<int>(indices[0]),
                                                      static_cast<int>(indices[n - 1])));
        } else {
            std::vector<int32_t> ids(n);
            for (size_t i = 0; i < n; ++i) ids[i] = static_cast<int32_t>(indices[i]);
            RecordBatchUpload(kUploader, "row positions", BatchUploadReason::Index, {n}, DataType::Int32);
            rows = af::lookup(resident_->images, af::array(static_cast<dim_t>(n), ids.data()), 1);
        }
    } else {
        const uint8_t* pixels = images_->Row(indices[0]);
        std::unique_ptr<uint8_t[]> gathered;
        if (!contiguous) {
            gathered = std::make_unique_for_overwrite<uint8_t[]>(n * row_bytes);
            for (size_t i = 0; i < n; ++i)
                std::memcpy(gathered.get() + i * row_bytes, images_->Row(indices[i]), row_bytes);
            pixels = gathered.get();
        }
        rows = af::array(static_cast<dim_t>(row_bytes), static_cast<dim_t>(n), pixels);
        RecordBatchUpload(kUploader, "images", BatchUploadReason::Batch, {n, row_bytes}, DataType::UInt8);
    }
    // One column per image is the row-major [n, H * W * 3] order.
    return Tensor::FromRowMajorFlatArray(af::flat(rows.as(f32) / 255.0f), {n, row_bytes});
}

namespace {
// Created on the producing thread only for the scheduled capture prefix.
// Keep host-side draw metadata, never pixels or generated noise arrays.
class TraceImages final : public ImageTrace {
    backward_history::BatchReceipt& receipt_;
    const image::ImageAugmentation& plan_;
    ImageTrace* previous_;
    size_t total_;
    const size_t* rows_;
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
                const size_t* rows, size_t total, image::ImageShape shape, bool training, std::optional<uint32_t> seed) noexcept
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
    if (!images_ || IsEpochComplete()) return {};
    const size_t actual_size = std::min(static_cast<size_t>(batch_size_), epoch_order_.size() - current_idx_);
    if (actual_size == 0) return {};
    std::shared_ptr<backward_history::BatchReceipt> receipt;
    std::optional<TraceImages> trace;
    if (TakeTrace(actual_size)) {
        receipt=std::make_shared<backward_history::BatchReceipt>();
        receipt->origin={backward_history::ReaderKind::Image,current_idx_};
        trace.emplace(*receipt,augmentation_,epoch_order_.data()+current_idx_,actual_size,decoded_shape_,
                      current_phase_==BatcherPhase::Train,augmentation_seed_);
    }
    Batch batch = AssembleBatch(epoch_order_.data() + current_idx_, actual_size,
                                current_phase_ == BatcherPhase::Train);
    if (trace) trace->Finish(sample_shape_);
    batch.trace=std::move(receipt);
    current_idx_ += actual_size;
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
    return AssembleBatch(indices.data(), indices.size(), /*train=*/false);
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
    if (!images_ || !augmentation_.ops.empty()) return std::nullopt;
    const ImageChannelStats stats = MeasureImageChannelStats(*images_, train_indices_);
    TrainChannelMoments moments;
    moments.mean = stats.mean;
    moments.std_dev = stats.std_dev;
    moments.items = stats.images;
    moments.total = train_indices_.size() + val_indices_.size() + test_indices_.size();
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
Batch ImageDatasetBatcher::AssembleBatch(const size_t* indices, size_t actual_size, bool train) {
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
    Tensor rows = GatherRows(indices, actual_size);
    if (!augmentation_.Empty()) {
        rows = augmentation_.Apply(rows, decoded_shape_, train, augmentation_rng_, onehot ? &batch.labels : nullptr);
    }
    batch.data = flatten_
        ? rows
        : rows.Reshape({actual_size, sample_shape_.height, sample_shape_.width, sample_shape_.channels});

    // Image numbers in the prepared set (= rows of the dataset's index table):
    // test results name the files with them.
    batch.row_ids.assign(indices, indices + actual_size);
    batch.size = actual_size;
    return batch;
}

void ImageDatasetBatcher::Reset() {
    TracePrefix(0);
    augmentation_seed_.reset();
    // The current phase's part; only train batches are shuffled.
    epoch_order_ = Part(current_phase_);
    if (current_phase_ == BatcherPhase::Train && pending_epoch_seed_) {
        rng_.seed(static_cast<std::mt19937::result_type>(*pending_epoch_seed_));
        augmentation_seed_=static_cast<uint32_t>(*pending_epoch_seed_ ^ 0x9E3779B97F4A7C15ull);
        augmentation_rng_.seed(*augmentation_seed_);
        pending_epoch_seed_.reset();
    }
    if (current_phase_ == BatcherPhase::Train && shuffle_) cyxwiz::portable::Shuffle(epoch_order_.begin(), epoch_order_.end(), rng_);
    current_idx_ = 0;
}

void ImageDatasetBatcher::SetPhase(BatcherPhase phase) {
    current_phase_ = phase;
    // Caller should Reset() afterwards; the training executor's Evaluate
    // does that.
}

bool ImageDatasetBatcher::IsEpochComplete() const {
    if (current_idx_ >= epoch_order_.size()) return true;
    return drop_last_ && batch_size_ > 0 &&
           current_phase_ == BatcherPhase::Train &&
           epoch_order_.size() - current_idx_ < static_cast<size_t>(batch_size_);
}

size_t ImageDatasetBatcher::GetNumBatches() const {
    if (batch_size_ <= 0) return 0;
    if (drop_last_ && current_phase_ == BatcherPhase::Train) {
        return epoch_order_.size() / static_cast<size_t>(batch_size_);
    }
    const auto width = static_cast<size_t>(batch_size_);
    return epoch_order_.size() / width + (epoch_order_.size() % width != 0);
}

size_t ImageDatasetBatcher::GetNumSamples() const {
    return Part(current_phase_).size();
}

void ImageDatasetBatcher::SetRoleTransform(const RoleTransform& transform) {
    targets_ = transform;
    augmentation_.normalize = transform.normalize;
    if (!transform.normalize) {
        augmentation_.channel_mean.clear();
        augmentation_.channel_std.clear();
        return;
    }
    augmentation_.mean = transform.norm_mean;
    augmentation_.std_dev = NormalizeDivisor(transform.norm_std);
    // One pair per channel (TOFIX178 1.4), or none: the transform's alone.
    augmentation_.channel_mean = transform.channel_mean;
    augmentation_.channel_std = transform.channel_std;
    for (float& s : augmentation_.channel_std) s = NormalizeDivisor(s);
}

std::vector<std::string> ImageDatasetBatcher::ClassNames() const {
    if (!images_) return {};
    return RunClassNames(targets_ ? targets_->labels.get() : nullptr, images_->ClassNames());
}

void ImageDatasetBatcher::SetImageTransforms(const image::ImageAugmentation& compiled) {
    augmentation_.ops = compiled.ops;
    augmentation_.mix = compiled.mix;
    augmentation_.mix_alpha = compiled.mix_alpha;
    augmentation_.mix_probability = compiled.mix_probability;
    sample_shape_ = augmentation_.ShapeAfter(decoded_shape_);
}

void ImageDatasetBatcher::SetFlatten(bool flatten) {
    flatten_ = flatten;
}

} // namespace cyxwiz
