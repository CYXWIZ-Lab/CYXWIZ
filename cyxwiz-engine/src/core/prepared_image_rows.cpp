#include "prepared_image_rows.h"

#include "batch_uploads.h"
#include "device_data_budget.h"
#include "normalize_divisor.h"
#include "role_transform.h"

#include <arrayfire.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cyxwiz {

// uint8, one column of H * W * C bytes per image (the file's order, no transpose).
struct ResidentImages {
    af::array images;
};

PreparedImageRows::PreparedImageRows(std::shared_ptr<const PreparedImageSet> images, const char* user) : user_(user) {
    SetImages(std::move(images));
}
PreparedImageRows::~PreparedImageRows() = default;

void PreparedImageRows::SetImages(std::shared_ptr<const PreparedImageSet> images) {
    images_ = std::move(images);
    resident_.reset();
    tried_ = false;
    if (images_) SetDecoded({images_->Height(), images_->Width(), images_->Channels()});
}

void PreparedImageRows::SetDecoded(const image::ImageShape& decoded) {
    decoded_ = decoded;
    shape_ = plan_.ShapeAfter(decoded_);
}

void PreparedImageRows::SetTransforms(const image::ImageAugmentation& per_batch) {
    plan_.ops = per_batch.ops;
    plan_.mix = per_batch.mix;
    plan_.mix_alpha = per_batch.mix_alpha;
    plan_.mix_probability = per_batch.mix_probability;
    shape_ = plan_.ShapeAfter(decoded_);
}

void PreparedImageRows::SetNormalize(const RoleTransform& transform) {
    plan_.normalize = transform.normalize;
    if (!transform.normalize) {
        plan_.channel_mean.clear();
        plan_.channel_std.clear();
        return;
    }
    plan_.mean = transform.norm_mean;
    plan_.std_dev = NormalizeDivisor(transform.norm_std);
    // One pair per channel (TOFIX178 1.4), or none: the transform's alone.
    plan_.channel_mean = transform.channel_mean;
    plan_.channel_std = transform.channel_std;
    for (float& s : plan_.channel_std) s = NormalizeDivisor(s);
}

// ArrayFire's CPU backend reads the mapped file directly; a GPU keeps the whole
// set when it fits the device budget.
void PreparedImageRows::KeepOnDevice() {
    if (std::exchange(tried_, true)) return;
    const af::Backend backend = af::getActiveBackend();
    if (backend == AF_BACKEND_CPU) return;
    static std::mutex mutex;
    static std::map<std::tuple<af::Backend, int, std::string>, std::weak_ptr<const ResidentImages>> sets;
    const std::lock_guard lock(mutex);
    std::erase_if(sets, [](const auto& set) { return set.second.expired(); });
    const int device = af::getDevice();
    std::weak_ptr<const ResidentImages>& kept = sets[{backend, device, images_->Key()}];
    if ((resident_ = kept.lock())) return;
    uint64_t others = 0;
    for (const auto& [at, set] : sets)
        if (const auto other = set.lock(); other && std::get<0>(at) == backend && std::get<1>(at) == device) others += other->images.bytes();
    const size_t row_bytes = images_->RowBytes();
    const uint64_t bytes = static_cast<uint64_t>(images_->Count()) * row_bytes;
    const uint64_t budget = ResidentDataBudgetBytes(), left = budget - std::min(budget, others);
    if (bytes > left || images_->Count() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        spdlog::info("{}: {} images ({:.1f} MB) are over what is left of the device budget ({:.1f} MB); each "
                     "batch is copied and uploaded", user_, images_->Count(), bytes / 1048576.0, left / 1048576.0);
        return;
    }
    try {
        auto resident = std::make_shared<ResidentImages>();
        resident->images = af::array(static_cast<dim_t>(row_bytes), static_cast<dim_t>(images_->Count()), images_->Row(0));
        resident->images.eval();
        RecordBatchUpload(user_, "images", BatchUploadReason::Resident, {images_->Count(), row_bytes}, DataType::UInt8);
        kept = resident_ = std::move(resident);
        spdlog::info("{}: {} images ({:.1f} MB) on the device for the run", user_, images_->Count(), bytes / 1048576.0);
    } catch (const std::exception& e) {
        spdlog::warn("{}: the images could not stay on the device ({}); each batch is copied and uploaded", user_, e.what());
    }
}

// uint8 gathered once into [n, H * W * C], then float in [0, 1] on the device.
Tensor PreparedImageRows::Gather(std::span<const uint32_t> rows) const {
    const size_t n = rows.size(), row_bytes = images_->RowBytes();
    constexpr size_t most = (std::min)(static_cast<size_t>((std::numeric_limits<dim_t>::max)()),
                                       (std::numeric_limits<size_t>::max)() / sizeof(float));
    if (n == 0 || row_bytes == 0 || n > most / row_bytes)
        throw std::overflow_error(std::string(user_) + ": invalid or oversized Float32 pixel batch");
    // Rows in the file's order (a preview, a Test part) lie together there and
    // on the device.
    const bool together = std::adjacent_find(rows.begin(), rows.end(), [](uint32_t a, uint32_t b) { return b != a + 1; }) == rows.end();
    af::array pixels;
    if (resident_ && together) {
        pixels = resident_->images(af::span, af::seq(static_cast<double>(rows.front()), static_cast<double>(rows.back())));
    } else if (resident_) {
        const std::vector<int32_t> ids(rows.begin(), rows.end());
        RecordBatchUpload(user_, "row positions", BatchUploadReason::Index, {n}, DataType::Int32);
        pixels = af::lookup(resident_->images, af::array(static_cast<dim_t>(n), ids.data()), 1);
    } else {
        std::unique_ptr<uint8_t[]> host;
        if (!together) {
            host = std::make_unique_for_overwrite<uint8_t[]>(n * row_bytes);
            for (size_t i = 0; i < n; ++i) std::memcpy(host.get() + i * row_bytes, images_->Row(rows[i]), row_bytes);
        }
        pixels = af::array(static_cast<dim_t>(row_bytes), static_cast<dim_t>(n), host ? host.get() : images_->Row(rows.front()));
        RecordBatchUpload(user_, "images", BatchUploadReason::Batch, {n, row_bytes}, DataType::UInt8);
    }
    // One column per image is the row-major [n, H * W * C] order.
    return Tensor::FromRowMajorFlatArray(af::flat(pixels.as(f32) / 255.0f), {n, row_bytes});
}

Tensor PreparedImageRows::Read(std::span<const uint32_t> rows, bool training, std::mt19937& draws, Tensor* labels) const {
    Tensor read = Gather(rows);
    return plan_.Empty() ? read : plan_.Apply(read, decoded_, training, draws, labels);
}

Tensor PreparedImageRows::ReadStepByStep(std::span<const uint32_t> rows, std::span<const uint32_t> batch) const {
    Tensor read = Gather(rows);
    image::ImageShape shape = decoded_;
    std::map<image::ImageOpKind, uint32_t> of_kind;
    std::vector<uint32_t> named(batch.begin(), batch.end());
    named.resize(batch.size() + 2);
    for (const image::ImageOp& op : plan_.ops) {
        named[batch.size()] = static_cast<uint32_t>(op.kind);
        named[batch.size() + 1] = of_kind[op.kind]++;
        std::seed_seq seed(named.begin(), named.end());
        std::mt19937 draws(seed);
        read = image::ApplyImageOp(op, image::DrawImageOp(op, shape, rows.size(), true, draws), shape, read);
        shape = image::ImageShapeAfter(op, shape);
    }
    if (!plan_.normalize) return read;
    image::ImageAugmentation scale;
    scale.normalize = true;
    scale.mean = plan_.mean;
    scale.std_dev = plan_.std_dev;
    scale.channel_mean = plan_.channel_mean;
    scale.channel_std = plan_.channel_std;
    std::mt19937 none;
    return scale.Apply(read, shape, true, none);
}

void PreparedImageRows::PassOver(size_t rows, std::mt19937& draws) const {
    image::ImageShape shape = decoded_;
    for (const image::ImageOp& op : plan_.ops) {
        (void)image::DrawImageOp(op, shape, rows, true, draws);
        shape = image::ImageShapeAfter(op, shape);
    }
}

}  // namespace cyxwiz
