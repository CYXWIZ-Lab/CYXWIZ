// A column whose cells name picture files, read by a Picture pin
// (core/picture_reader.h): the batches of a table with the files and classes of
// a set of pictures are that set's, bit for bit, in order, pixels and random
// changes, also when an epoch is gone on with; a file many rows name is read
// once; two Picture pins of a row are changed alike; what cannot be read leaves
// its rows out of their part; and what a picture is, is known without a file.

#include "data_column_test_util.h"
#include "media_set_test_util.h"
#include "oracle/oracle_test.h"

#include "core/image_dataset_batcher.h"
#include "core/missing_values.h"
#include "core/path_text.h"
#include "core/picture_reader.h"
#include "core/pins_batcher.h"
#include "core/project_cache_dir.h"

#include <array>
#include <filesystem>
#include <fstream>

using namespace cyxwiz;
using namespace data_columns_test;
namespace fs = std::filesystem;
using image::ImageOp;
using image::ImageOpKind;

namespace {

fs::path root;

// A picture of random looking pixels, different for each `seed`.
void WritePicture(const fs::path& path, int width, int height, int seed) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << width << " " << height << "\n255\n";
    uint32_t value = 2654435761u * static_cast<uint32_t>(seed + 1);
    for (int i = 0; i < width * height * 3; ++i) {
        value = value * 1664525u + 1013904223u;
        out.put(static_cast<char>(value >> 24));
    }
}

// A run that does this to the pictures of every pin in this file.
TrainingConfiguration Run(int side, std::vector<ImageOp> ops = {}) {
    TrainingConfiguration run;
    for (const char* pin : {"photo", "a", "b", "p"}) {
        PictureSteps& steps = run.loader_pins.pictures[pin];
        steps.size.target_width = steps.size.target_height = side;
        steps.changes.ops = ops;
    }
    run.image_preprocessing.target_width = run.image_preprocessing.target_height = side;
    run.image_augmentation.ops = std::move(ops);
    return run;
}

ImageOp Op(ImageOpKind kind, const std::function<void(ImageOp&)>& set = {}) {
    ImageOp op;
    op.kind = kind;
    if (set) set(op);
    return op;
}

PinsSource Source(const std::shared_ptr<arrow::Table>& table, const std::string& list, const TrainingConfiguration& run, const fs::path& folder = root,
                  const std::string& label = "") {
    std::vector<DataPin> pins;
    std::string error;
    if (!ParsePins(list, pins, error)) throw std::runtime_error(error);
    ColumnSettings settings;
    settings.label = label;
    const SetColumns set = TableColumns(*table->schema(), settings);
    PinsSource source;
    source.table = table;
    source.parts.assign(static_cast<size_t>(table->num_rows()), 0);
    source.order.batch_size = 4;
    source.order.shuffle = false;
    for (size_t i = 0; i < pins.size(); ++i) {
        PartSource part;
        part.pin = pins[i];
        part.table = table;
        part.columns = ColumnsOfPin(pins, i, set);
        part.folder = PathText(folder);
        part.run = &run;
        source.readers.push_back(MakePartReader(part));
    }
    return source;
}

std::vector<float> Floats(const Tensor& tensor) { return {tensor.Data<float>(), tensor.Data<float>() + tensor.NumElements()}; }

struct Read {
    std::vector<std::vector<int64_t>> rows;
    std::vector<std::vector<float>> pixels;
    std::vector<std::vector<size_t>> shapes;
    bool operator==(const Read&) const = default;
};

template <typename Pixels>
Read Pass(IBatcher& batcher, Pixels&& pixels) {
    Read read;
    while (!batcher.IsEpochComplete()) {
        const Batch batch = batcher.GetNextBatch();
        if (!batch.IsValid()) break;
        read.rows.push_back(batch.row_ids);
        read.pixels.push_back(Floats(pixels(batch)));
        read.shapes.push_back(pixels(batch).Shape());
    }
    return read;
}

// 23 pictures of four sizes in classes of 11, 8 and 4, as a set of pictures and
// as a table that names them.
struct Set {
    DataRegistry::ImageDatasetEntry entry;
    std::shared_ptr<arrow::Table> table;
};
Set WriteSet(const fs::path& folder) {
    const std::array<int, 3> of_class = {11, 8, 4};
    std::vector<std::optional<std::string>> files, classes;
    int row = 0;
    for (size_t c = 0; c < of_class.size(); ++c)
        for (int i = 0; i < of_class[c]; ++i, ++row) {
            const std::string name = std::string(1, static_cast<char>('a' + c)) + "/p" + std::to_string(10 + i) + ".ppm";
            WritePicture(folder / name, 9 + row % 4, 12 - row % 3, row);
            files.push_back(name);
            classes.push_back(std::string(1, static_cast<char>('a' + c)));
        }
    Set set;
    set.entry.folder_path = folder.string();
    set.entry.layout = 0;
    set.entry.num_images = static_cast<size_t>(row);
    set.entry.num_classes = 3;
    set.entry.class_names = {"a", "b", "c"};
    set.table = TableOf({{"file", InChunks(Texts(files), 5)}, {"class", Texts(classes)}});
    return set;
}

void TestSameAsASet() {
    const Set set = WriteSet(root / "set");
    const SampleSplitSettings split{0.6f, 0.2f, 0.2f, true, 5};
    const std::vector<ImageOp> random = {
        Op(ImageOpKind::CenterCrop, [](ImageOp& op) { op.height = op.width = 8; }),
        Op(ImageOpKind::RandomCrop, [](ImageOp& op) { op.height = 6, op.width = 7, op.padding = 1; }),
        Op(ImageOpKind::HorizontalFlip),
        Op(ImageOpKind::ColorJitter, [](ImageOp& op) { op.brightness = op.contrast = 0.3f; }),
        Op(ImageOpKind::GaussianNoise, [](ImageOp& op) { op.sigma = 0.1f, op.probability = 0.5f; }),
    };
    struct Case {
        const char* name;
        std::vector<ImageOp> ops;
        bool per_channel;
        std::function<void(RowOrderSettings&)> order;
    };
    const std::vector<Case> cases = {
        {"as they are", {}, false, {}},
        {"steps done once", {Op(ImageOpKind::CenterCrop, [](ImageOp& op) { op.height = op.width = 5; }), Op(ImageOpKind::Grayscale)}, false, {}},
        {"random steps", random, true, {}},
        {"random steps, classes evened out, each row twice", random, false, [](RowOrderSettings& order) { order.balance_mode = "oversample", order.loader.views_per_row = 2; }},
    };
    for (const Case& c : cases) {
        TrainingConfiguration run = Run(10, c.ops);
        const ImageTransformSplit steps = SplitFixedImageTransforms(run.image_augmentation, run.image_cv_steps);
        const auto images = PrepareImageSet(set.entry, PreparedImageSpecFrom(run.image_preprocessing), steps.fixed).set;
        if (!images) throw std::runtime_error("the set was not prepared");
        RowOrderSettings order;
        order.batch_size = 4;
        order.shuffle = true;
        order.seed = 17;
        if (c.order) c.order(order);
        RoleTransform transform = cyxwiz::test::ClassIndexTargets();
        transform.normalize = true;
        transform.norm_mean = 0.45f;
        transform.norm_std = 0.22f;
        if (c.per_channel) transform.channel_mean = {0.4f, 0.5f, 0.6f}, transform.channel_std = {0.2f, 0.25f, 0.3f};

        ImageDatasetBatcher pictures(images, 4, split, true, 17);
        pictures.SetRoleTransform(transform);
        pictures.SetImageTransforms(steps.per_batch);
        pictures.SetLoader(order);

        PinsSource source = Source(set.table, "photo: picture(file); class: category(class)", run, root / "set");
        source.parts.assign(23, -1);
        for (const auto& [phase, part] : {std::pair{BatcherPhase::Train, 0}, {BatcherPhase::Val, 1}, {BatcherPhase::Test, 2}})
            for (const size_t row : pictures.Part(phase)) source.parts[row] = static_cast<int8_t>(part);
        source.order = order;
        source.classes_pin = "class";
        source.normalized = "photo";
        source.column_names = {"file"};
        PinsBatcher pins(std::move(source));
        pins.SetRoleTransform(transform);

        bool same = true, classes = true;
        size_t batches = 0;
        const auto compare = [&](size_t skipped = 0) {
            if (skipped) pictures.SkipBatches(skipped), pins.SkipBatches(skipped);
            const Read of_set = Pass(pictures, [](const Batch& batch) -> const Tensor& { return batch.data; });
            const Read of_pin = Pass(pins, [](const Batch& batch) -> const Tensor& { return batch.fields[0].values; });
            same = same && of_set == of_pin && !of_set.rows.empty();
            batches += of_set.rows.size();
            return of_pin;
        };
        const auto begin = [&](uint64_t seed) { pictures.BeginEpoch(seed), pins.BeginEpoch(seed); };
        begin(1234);
        const Read first = compare();
        begin(99);
        const Read second = compare();
        begin(99);
        const Read resumed = compare(2);
        const auto whole = std::vector(second.pixels.begin() + 2, second.pixels.end());
        begin(1234);
        const Read again = compare();
        for (const BatcherPhase phase : {BatcherPhase::Val, BatcherPhase::Test}) {
            pictures.SetPhase(phase), pins.SetPhase(phase);
            pictures.Reset(), pins.Reset();
            compare();
        }
        pictures.SetPhase(BatcherPhase::Train), pins.SetPhase(BatcherPhase::Train);
        begin(1234);
        while (!pictures.IsEpochComplete()) {
            const Batch a = pictures.GetNextBatch(), b = pins.GetNextBatch();
            const int32_t* labels = a.labels.Data<int32_t>();
            for (size_t i = 0; i < a.size; ++i) classes = classes && labels[i] == b.fields[1].values.Data<int64_t>()[i];
        }
        const std::string name = std::string(c.name) + ": ";
        Check(same, name + "the " + std::to_string(batches) + " batches of a table are those of the set of pictures with its files, bit for bit");
        Check(first == again && first.rows != second.rows, name + "an epoch is its seed's, and the next one another");
        Check(resumed.pixels == whole, name + "an epoch gone on with in its middle has the pictures it would have had");
        Check(classes, name + "and the same classes");
        const auto of_set = pictures.MeasureTrainChannels(), of_pin = pins.MeasureTrainChannels();
        Check(of_set.has_value() == of_pin.has_value() && of_set.has_value() == steps.per_batch.ops.empty() &&
                  (!of_set || (of_set->mean == of_pin->mean && of_set->std_dev == of_pin->std_dev && of_set->items == of_pin->items)),
              name + "Normalize measures the same numbers of them");
    }
}

size_t PreparedSets(size_t count) {
    size_t found = 0;
    for (const auto& file : fs::directory_iterator(ProjectCacheDir("images")))
        if (const auto set = PreparedImageSet::Open(file.path())) found += set->Count() == count;
    return found;
}

void TestNamesAndItems() {
    // Three pictures, five captions each, the names written differently.
    std::vector<std::optional<std::string>> names, captions;
    for (int i = 0; i < 3; ++i) WritePicture(root / "few" / ("q" + std::to_string(i) + ".ppm"), 6, 6, 100 + i);
    for (int row = 0; row < 15; ++row) {
        names.push_back((row % 2 ? " few/q" : "few/q") + std::to_string(row % 3) + ".ppm ");
        captions.push_back("caption " + std::to_string(row));
    }
    const TrainingConfiguration run = Run(6);
    const auto table = TableOf({{"file", Texts(names)}, {"text", Texts(captions)}});
    PinsBatcher pins(Source(table, "photo: picture(file); text: text(text)", run));
    pins.PrepareFittedSteps({}, true);
    Check(PreparedSets(3) == 1 && PreparedSets(15) == 0, "five captions of a picture read one file");
    std::vector<int32_t> items;
    std::string error;
    Check(pins.ItemNumbersAtRows("photo", {4, 1, 0, 14, 2}, items, error) && items[0] == items[1] && items[3] == items[4] && items[0] != items[2] && items[2] != items[3],
          "rows of one picture are one item, by its file");
    const Batch batch = pins.GetNextBatch();
    const auto pixels = Floats(batch.fields[0].values);
    Check(batch.fields[0].values.Shape() == std::vector<size_t>{4, 6, 6, 3} && std::equal(pixels.begin(), pixels.begin() + 108, pixels.begin() + 324) && !std::equal(pixels.begin(), pixels.begin() + 108, pixels.begin() + 108),
          "a batch has each row's own picture, [rows, height, width, channels]");

    // Whole paths, other letters than English ones, no folder.
    const fs::path other = root / PathFromText("f\xC3\xA4r" "ben");
    WritePicture(other / PathFromText("gr\xC3\xBCn.ppm"), 6, 6, 5);
    WritePicture(other / "plain.ppm", 6, 6, 5);
    const auto whole = TableOf({{"file", Texts({PathText(other / PathFromText("gr\xC3\xBCn.ppm")), PathText(other / "plain.ppm")})}});
    PinsBatcher paths(Source(whole, "photo: picture(file)", run, {}));
    const Batch read = paths.GetNextBatch();
    const auto both = Floats(read.fields.at(0).values);
    Check(read.size == 2 && std::equal(both.begin(), both.begin() + 108, both.begin() + 108), "names with letters of other languages are read, and whole paths need no folder");
    PinsBatcher lost(Source(table, "photo: picture(file)", run, {}));
    const std::string words = Refusal([&] { lost.PrepareFittedSteps({}, true); });
    Check(Has(words, "'photo'") && Has(words, "'file'") && Has(words, "few/q0.ppm") && Has(words, "folder"), "a name beside a table whose place is not known is refused: " + words);

    const auto numbers = TableOf({{"file", Whole({1, 2})}});
    Check(Has(Refusal([&] { Source(numbers, "photo: picture(file)", run); }), "names of picture files"), "a column of numbers names no file");
    Check(Has(Refusal([&] { Source(table, "photo: picture(file)", Run(0)); }), "Resize"), "a run that gives no size is refused, with what to do");
}

void TestTwoPins() {
    const Set set = WriteSet(root / "two");
    const TrainingConfiguration run = Run(8, {Op(ImageOpKind::RandomCrop, [](ImageOp& op) { op.height = op.width = 5; }), Op(ImageOpKind::HorizontalFlip), Op(ImageOpKind::Rotate)});
    const auto table = TableOf({{"before", set.table->column(0)}, {"after", set.table->column(0)}, {"text", set.table->column(1)}});
    PinsSource source = Source(table, "a: picture(before); t: text(text); b: picture(after)", run, root / "two");
    source.order.shuffle = true;
    PinsBatcher pins(std::move(source));
    bool same = true, moved = false;
    std::vector<std::vector<float>> first;
    for (const uint64_t seed : {3, 4}) {
        pins.BeginEpoch(seed);
        for (size_t at = 0; !pins.IsEpochComplete(); ++at) {
            const Batch batch = pins.GetNextBatch();
            const auto a = Floats(batch.fields[0].values);
            same = same && a == Floats(batch.fields[2].values);
            if (seed == 3) first.push_back(a);
            else moved = moved || a != first[at];
        }
    }
    Check(same && moved, "two pictures of a row are cut, turned and flipped alike, and differently in the next epoch");
}

void TestNotRead() {
    const fs::path folder = root / "broken";
    for (int i = 0; i < 6; ++i) WritePicture(folder / (std::to_string(i) + ".ppm"), 6, 6, 50 + i);
    std::ofstream(folder / "bad.ppm", std::ios::binary) << "no picture";
    const auto table = TableOf({{"file", Texts({"0.ppm", "gone.ppm", "1.ppm", "bad.ppm", "2.ppm", "gone.ppm", "3.ppm", "4.ppm"})}, {"x", Reals({0, 1, 2, 3, 4, 5, 6, 7})}});
    const TrainingConfiguration run = Run(6);
    const auto source = [&](std::vector<int8_t> parts) {
        PinsSource made = Source(table, "photo: picture(file); x: numbers(x)", run, folder);
        made.parts = std::move(parts);
        return made;
    };
    PinsBatcher pins(source({0, 0, 0, 0, 0, 1, 1, 9}));
    pins.PrepareFittedSteps({}, true);
    Check(pins.Part(BatcherPhase::Train) == std::vector<size_t>{0, 2, 4} && pins.Part(BatcherPhase::Val) == std::vector<size_t>{6},
          "rows whose picture is missing or damaged leave their part, and the others stay where the split put them");
    const Batch batch = pins.GetNextBatch();
    Check(batch.size == 3 && Floats(batch.fields[1].values) == std::vector<float>{0, 2, 4}, "and no batch has them");
    std::string why;
    const std::vector<uint32_t> not_read = pins.Find("photo")->RowsNotRead(why);
    Check(not_read == std::vector<uint32_t>{1, 3, 5} && Has(why, "'photo'") && Has(why, "2 of 6") && Has(why, "not there") && Has(why, "gone.ppm"),
          "their number and the first file are said: " + why);
    Check(Has(Refusal([&] { pins.GetSourceSamples({3}); }), "cannot be read"), "such a row asked for alone is refused");
    PinsBatcher none(source({0, 1, 0, 1, 0, 9, 0, 0}));
    const std::string words = Refusal([&] { none.PrepareFittedSteps({}, true); });
    Check(Has(words, "Validation") && Has(words, "gone.ppm"), "a part with no picture left is refused: " + words);

    const auto empty = TableOf({{"file", Texts({"0.ppm", std::nullopt, ""})}});
    PinsBatcher missing(Source(empty, "photo: picture(file)", run, folder));
    size_t cells = 0;
    try {
        missing.PrepareFittedSteps({}, true);
    } catch (const MissingValuesError& e) {
        cells = e.Columns().size() == 1 ? e.Columns()[0].rows : 0;
    }
    Check(cells == 2, "an empty cell is a missing value like any other");
    PinsBatcher blank(Source(TableOf({{"file", Texts({"0.ppm", "  "})}}), "photo: picture(file)", run, folder));
    Check(Has(Refusal([&] { blank.PrepareFittedSteps({}, true); }), "row 1 holds blanks"), "and a cell of blanks is refused with its row");
    PinsBatcher one(Source(TableOf({{"file", Texts({"0.ppm"})}}), "photo: picture(file)", run, folder));
    Check(one.GetNextBatch().size == 1 && one.IsEpochComplete(), "a table of one row is one batch of it");
}

void TestFormatAlone() {
    // Files that are not there: Compile asks what a row is, and no disk.
    const TrainingConfiguration run = Run(20, {Op(ImageOpKind::CenterCrop, [](ImageOp& op) { op.height = 9, op.width = 12; }), Op(ImageOpKind::Grayscale)});
    const auto table = TableOf({{"file", Texts({"x/1.png", "x/2.png", "x/1.png"})}});
    PinsSource source = Source(table, "photo: picture(file)", run, "Z:/nowhere");
    PartPreparation preparation;
    preparation.format_only = true;
    PartReader& reader = *source.readers[0];
    Check(reader.Prepare(preparation) && reader.Format().row == std::vector<size_t>{9, 12, 1} && !reader.Format().steps, "what a picture is after the steps is known without reading one");
    const auto items = reader.Items();
    Check(std::vector<uint32_t>(items.begin(), items.end()) == std::vector<uint32_t>{0, 1, 0} && reader.FilesRead().empty(), "and so is which rows name the same one");
    std::string why;
    Check(reader.RowsNotRead(why).empty(), "a file that was not asked for is not said to be missing");
}

void TestFilesRead() {
    const fs::path folder = root / "changed";
    for (int i = 0; i < 3; ++i) WritePicture(folder / (std::to_string(i) + ".ppm"), 6, 6, i);
    const TrainingConfiguration run = Run(6);
    const auto table = TableOf({{"file", Texts({"2.ppm", "0.ppm", "1.ppm", "0.ppm"})}, {"x", Reals({1, 2, 3, 4})}});
    const auto files = [&](const std::string& list) {
        PinsBatcher pins(Source(table, list, run, folder));
        pins.PrepareFittedSteps({}, true);
        return pins.Find(list.substr(0, 1))->FilesRead();
    };
    const std::string before = files("p: picture(file)");
    Check(!before.empty() && before == files("p: picture(file)") && files("x: numbers(x)").empty(), "the files a pin reads are told by what a resume compares, and a table alone by nothing");
    WritePicture(folder / "1.ppm", 7, 6, 9);
    Check(files("p: picture(file)") != before, "and a picture that changed is seen");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_picture_reader")) return 1;
    root = fs::temp_directory_path() / "cyxwiz_test_picture_reader";
    fs::remove_all(root);
    SetProjectCacheRoot(root / "project");
    TypesOfData::Instance().SetReader(kPictureType, MakePictureReader);  // as the data registry does, which is not linked here
    try {
        TestSameAsASet();
        TestNamesAndItems();
        TestTwoPins();
        TestNotRead();
        TestFormatAlone();
        TestFilesRead();
    } catch (const std::exception& e) {
        Check(false, std::string("no exception: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
