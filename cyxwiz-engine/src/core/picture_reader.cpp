#include "picture_reader.h"

#include "data_types.h"
#include "graph_compiler.h"
#include "image_channel_stats.h"
#include "image_cv_steps.h"
#include "path_text.h"
#include "prepared_image_rows.h"
#include "prepared_image_set.h"
#include "split_row_order.h"
#include "table_part_reader.h"

#include <arrayfire.h>

#include <algorithm>
#include <array>
#include <compare>
#include <filesystem>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace cyxwiz {

namespace {

constexpr const char* kUser = "PictureReader";
constexpr uint32_t kNoPicture = std::numeric_limits<uint32_t>::max();

// The random steps of a pin of pictures, as words; empty when it has none.
std::string RandomSteps(const PictureSteps& steps) {
    image::ImageAugmentation random;
    std::copy_if(steps.changes.ops.begin(), steps.changes.ops.end(), std::back_inserter(random.ops),
                 [](const image::ImageOp& op) { return image::IsRandomImageOp(op.kind); });
    return random.ops.empty() ? std::string() : ImageChangesKey(random, {});
}

// Pins with the same random steps draw the same from one generator of the epoch.
// Where another pin has other ones, one generator would run apart after them.
bool AnotherPinDrawsOtherwise(const LoaderPins& pins, const PictureSteps& own) {
    const std::string mine = RandomSteps(own);
    return !mine.empty() && std::any_of(pins.pictures.begin(), pins.pictures.end(), [&](const auto& pin) {
        const std::string other = RandomSteps(pin.second);
        return !other.empty() && other != mine;
    });
}

// A file as the column names it, in the order of its letters, large and small alike.
struct NamedFile {
    std::string letters, file;
    uint32_t name = 0;
    auto operator<=>(const NamedFile&) const = default;
};

// "A.png" and "a.png" are one file where the disk says so, which only such names ask.
bool SameFile(const NamedFile& a, const NamedFile& b) {
    std::error_code unknown;
    return a.file == b.file || (a.letters == b.letters && std::filesystem::equivalent(PathFromText(a.file), PathFromText(b.file), unknown));
}

class PictureReader final : public TableReader {
public:
    explicit PictureReader(const PartSource& source) : TableReader(source), folder_(source.folder), pictures_(nullptr, kUser) {
        if (!IsText(Column())) RefuseStored(0, "Picture reads the names of picture files");
        if (!source.run) throw std::logic_error(Here() + "a picture is read for a run, which says its size");
        const PictureSteps* steps = source.run->loader_pins.PicturesOf(pin_.name);
        if (!steps || steps->size.target_width <= 0 || steps->size.target_height <= 0)
            throw std::runtime_error("Pin '" + pin_.name + "' gives pictures, and nothing says how large they are: put a Resize after the pin.");
        spec_ = PreparedImageSpecFrom(steps->size);
        steps_ = SplitFixedImageTransforms(steps->changes, steps->cv_steps);
        step_by_step_ = AnotherPinDrawsOtherwise(source.run->loader_pins, *steps);
        image::ImageAugmentation fixed = steps->changes;
        fixed.ops.resize(fixed.ops.size() - steps_.per_batch.ops.size());
        pictures_.SetDecoded(CompiledImageShape(fixed, steps->cv_steps, DecodedImageShape(steps->size)));
        pictures_.SetTransforms(steps_.per_batch);
        const image::ImageShape shape = pictures_.Shape();
        format_.row = {shape.height, shape.width, shape.channels};
        threads_ = source.run->num_workers;
    }

    bool Prepare(const PartPreparation& preparation) override {
        PreparedImageResult prepared;
        {
            ImageSetListing files;
            files.files = NumberThePictures(preparation);
            if (preparation.stopped && preparation.stopped()) return false;
            if (preparation.format_only || files.files.empty()) return true;
            files.labels.assign(files.files.size(), 0);
            prepared = PrepareImageSet(files, spec_, steps_.fixed, threads_, LogImageProgress(preparation.stopped));
        }
        if (preparation.stopped && preparation.stopped()) return false;
        if (!prepared.set) throw std::runtime_error(Here() + "its pictures could not be prepared: " + prepared.error);
        pictures_.SetImages(std::move(prepared.set));
        pictures_.KeepOnDevice();
        return true;
    }

    bool Draws() const override { return !steps_.per_batch.ops.empty(); }
    void PassOver(size_t rows, std::mt19937& draws) const override {
        if (!step_by_step_) pictures_.PassOver(rows, draws);
    }
    bool SetNormalize(const RoleTransform& transform) override {
        pictures_.SetNormalize(transform);
        return true;
    }
    std::optional<TrainChannelMoments> MeasureChannels(std::span<const size_t> rows) const override {
        // The prepared pixels are what Normalize receives only when no step runs
        // on each batch; otherwise the batches themselves are measured.
        if (Draws() || !pictures_.Images()) return std::nullopt;
        const std::vector<uint32_t> numbers = PicturesOf(rows);
        const ImageChannelStats stats = MeasureImageChannelStats(*pictures_.Images(), std::vector<size_t>(numbers.begin(), numbers.end()));
        return TrainChannelMoments{stats.mean, stats.std_dev, stats.images, rows.size()};
    }

    std::span<const uint32_t> Items() const override { return of_row_; }

    std::vector<uint32_t> RowsNotRead(std::string& why) const override {
        std::vector<uint32_t> rows;
        const PreparedImageSet* set = pictures_.Images();
        if (!set || set->Unreadable().empty()) return rows;
        // Both lists are in the files' order.
        std::vector<bool> lost(set->Count(), false);
        size_t next = 0;
        for (size_t i = 0; i < lost.size() && next < set->Unreadable().size(); ++i)
            if (set->Files()[i] == set->Unreadable()[next]) lost[i] = true, ++next;
        for (size_t row = 0; row < of_row_.size(); ++row)
            if (of_row_[row] != kNoPicture && lost[of_row_[row]]) rows.push_back(static_cast<uint32_t>(row));
        std::error_code error;
        const std::string& first = set->Files()[of_row_[rows.front()]];
        why = Here() + std::to_string(set->Unreadable().size()) + " of " + std::to_string(set->Count()) + " picture files cannot be read; the first " +
              (std::filesystem::exists(PathFromText(first), error) ? "is damaged or no picture: " : "is not there: ") + first;
        return rows;
    }

    std::string FilesRead() const override {
        const PreparedImageSet* set = pictures_.Images();
        return set ? ImageSetFingerprint({set->Files(), set->Labels(), {}}, "the pictures of the pin '" + pin_.name + "'") : std::string();
    }

    std::string FileOfRow(size_t row) const override {
        const PreparedImageSet* set = pictures_.Images();
        return set && row < of_row_.size() && of_row_[row] != kNoPicture ? set->Files()[of_row_[row]] : std::string();
    }

    void Write(const BatchRows&, std::span<const int32_t>, size_t, std::byte*, PartScratch&) const override {
        throw std::logic_error("Pin '" + pin_.name + "': pictures are made on the device");
    }

    bool WriteOnDevice(const BatchRows& batch, std::span<const int32_t>, size_t, Tensor& values) const override {
        if (!pictures_.Images()) throw std::logic_error(Here() + "its pictures were not prepared");
        std::mt19937 none;
        const std::array<uint32_t, 4> which = {ChangesSeed(batch.round), static_cast<uint32_t>(batch.round >> 32), static_cast<uint32_t>(batch.first),
                                               static_cast<uint32_t>(batch.first >> 32)};
        const Tensor rows = batch.draws && step_by_step_
                                ? pictures_.ReadStepByStep(PicturesOf(batch.rows), which)
                                : pictures_.Read(PicturesOf(batch.rows), batch.draws != nullptr, batch.draws ? *batch.draws : none);
        // Worked out where the batch is made, not when the model first reads it.
        af::array pixels = rows.GetRowMajorFlatArray();
        pixels.eval();
        values = Tensor::FromRowMajorFlatArray(pixels, {batch.rows.size(), format_.row[0], format_.row[1], format_.row[2]});
        return true;
    }

private:
    // Each row's picture, and the files of the different ones, each once however
    // its name is written and in an order of their own: tables and pins that name
    // the same files share a prepared set. Opens no file.
    std::vector<std::string> NumberThePictures(const PartPreparation& preparation) {
        std::unordered_map<std::string_view, uint32_t> numbers;
        std::vector<std::string_view> names;
        of_row_.assign(rows_, kNoPicture);
        ForEachText(Column(), preparation, [&](int64_t row, std::string_view cell) {
            if (!preparation.Uses(static_cast<size_t>(row))) return;
            const std::string_view name = TrimmedCell(cell);
            if (name.empty()) throw std::runtime_error(Here() + "row " + std::to_string(row) + " holds blanks and no name of a picture");
            const auto [at, added] = numbers.try_emplace(name, static_cast<uint32_t>(names.size()));
            if (added) names.push_back(at->first);
            of_row_[static_cast<size_t>(row)] = at->second;
        });
        const std::filesystem::path folder = PathFromText(folder_);
        std::vector<NamedFile> named(names.size());
        for (uint32_t i = 0; i < named.size(); ++i) {
            const std::filesystem::path file = PathFromText(std::string(names[i]));
            if (folder_.empty() && !file.is_absolute())
                throw std::runtime_error(Here() + "it names the picture '" + std::string(names[i].substr(0, 200)) +
                                         "', and the folder of the table's own file, where it is looked for, is not known. Write whole paths.");
            NamedFile& one = named[i];
            one.letters = one.file = PathText((folder / file).lexically_normal());
            for (char& c : one.letters) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
            one.name = i;
        }
        std::sort(named.begin(), named.end());
        std::vector<std::string> files;
        std::vector<uint32_t> file_of(named.size());
        const NamedFile* last = nullptr;
        for (const NamedFile& one : named) {
            if (!last || !SameFile(*last, one)) files.push_back(one.file), last = &one;
            file_of[one.name] = static_cast<uint32_t>(files.size() - 1);
        }
        for (uint32_t& picture : of_row_)
            if (picture != kNoPicture) picture = file_of[picture];
        return files;
    }

    template <typename Row>
    std::vector<uint32_t> PicturesOf(std::span<const Row> rows) const {
        std::vector<uint32_t> pictures(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            pictures[i] = of_row_[rows[i]];
            if (pictures[i] == kNoPicture) throw std::logic_error(Here() + "row " + std::to_string(rows[i]) + " is in no part of the run");
        }
        return pictures;
    }

    const std::string folder_;
    PreparedImageSpec spec_;
    ImageTransformSplit steps_;
    bool step_by_step_ = false;  // each random step draws on its own (AnotherPinDrawsOtherwise)
    int threads_ = 0;
    std::vector<uint32_t> of_row_;  // the picture of each row
    PreparedImageRows pictures_;
};

}  // namespace

std::unique_ptr<PartReader> MakePictureReader(const PartSource& source) { return std::make_unique<PictureReader>(source); }

}  // namespace cyxwiz
