// The Data Input dialog's data strip (TOFIX129 B-2), on the sentiment
// project's real numbers, and the hint for a file that is read wrong.
#include "core/data_input_presentation.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

using namespace cyxwiz::data_input_view;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

StripInput SentimentCsv() {
    StripInput in;
    in.source = "D:/data/sentiment analysis/sentiment_mental_health.csv";
    in.kind = "CSV table";
    in.file_size = 31457280;
    return in;
}

void CheckFormatting() {
    Check(FormatCount(52681) == "52,681" && FormatCount(7) == "7" && FormatCount(1000000) == "1,000,000",
          "counts group thousands");
    Check(FormatSize(31457280) == "30.0 MB" && FormatSize(512) == "512 B", "sizes: " + FormatSize(31457280));
    Check(FormatSeconds(4.567) == "4.57 s" && FormatSeconds(0.42) == "420 ms", "seconds");
}

void CheckNotLoaded() {
    const Strip s = BuildStrip(SentimentCsv());
    Check(s.title == "sentiment_mental_health.csv", "title: " + s.title);
    Check(s.tone == LoadTone::NotLoaded && s.state == "Not loaded" && s.detail == "CSV table", "not loaded");
    Check(s.facts.size() == 1 && s.facts[0].value == "30.0 MB" && s.facts[0].label == "on disk", "size on disk");
    Check(s.note == "Apply loads it.", "note: " + s.note);
    const Strip none = BuildStrip(StripInput{});
    Check(none.title == "No file or folder chosen" && none.note == "Choose a file or folder in Source.", "no source");
}

void CheckLoadingAndFailed() {
    StripInput in = SentimentCsv();
    in.loading = true;
    in.loading_message = "Reading sentiment_mental_health.csv";
    in.loading_seconds = 2.4;
    Strip s = BuildStrip(in);
    Check(s.tone == LoadTone::Loading && s.state == "Loading: Reading sentiment_mental_health.csv" &&
              s.detail == "2.40 s",
          "loading: " + s.state);
    in = SentimentCsv();
    in.failed = true;
    in.failure = "Error loading text: file not found";
    s = BuildStrip(in);
    Check(s.tone == LoadTone::Failed && s.state == "Not loaded" && s.detail == in.failure &&
              s.note == "Fix the source in Source, then Apply.",
          "failed");
}

void CheckLoaded() {
    StripInput in = SentimentCsv();
    in.loaded = true;
    in.dataset_name = "sentiment_mental_health";
    in.rows = 52681;
    in.cols = 1;
    in.classes = 7;
    in.backend = Backend::Text;
    in.bytes = 31876710;
    in.load_seconds = 2.92;
    Strip s = BuildStrip(in);
    Check(s.tone == LoadTone::Loaded && s.state == "Loaded in 2.92 s", "state: " + s.state);
    Check(s.detail == "as sentiment_mental_health (text)", "detail: " + s.detail);
    Check(s.facts.size() == 3 && s.facts[0].value == "52,681" && s.facts[0].label == "samples" &&
              s.facts[1].value == "7" && s.facts[1].label == "classes" && s.facts[2].label == "on disk",
          "facts: samples, classes, size");
    Check(s.note == "30.4 MB in memory" && !s.note_warns, "held: " + s.note);

    // A failed Apply over a loaded set: still loaded, and the note warns why.
    StripInput kept = in;
    kept.failed = true;
    kept.failure = WithKeptSet("no text column: pick the column of the transcripts");
    s = BuildStrip(kept);
    Check(s.tone == LoadTone::Loaded && s.note_warns &&
              s.note == "The last Apply failed: no text column: pick the column of the transcripts. The set loaded "
                        "before stays in use.",
          "a failed Apply keeps the loaded set and warns: " + s.note);
    Check(WithKeptSet("Give each file one row. ") == "Give each file one row. The set loaded before stays in use." &&
              WithKeptSet("") == "The set loaded before stays in use.",
          "the reason's own full stop is not doubled");

    // A time series names the column its rows are ordered by.
    StripInput series;
    series.source = "D:/tmp/sales.csv";
    series.kind = "CSV table";
    series.loaded = true;
    series.dataset_name = "sales";
    series.backend = Backend::ArrowMemory;
    series.time_column = "date";
    Check(BuildStrip(series).detail == "as sales (time series by date)", "time series detail");

    StripInput images;
    images.source = "D:/data/Cats_Dogs/cat_dog";
    images.loaded = true;
    images.dataset_name = "cat_dog";
    images.rows = 25000;
    images.cols = 1;
    images.classes = 2;
    images.backend = Backend::ImageFolder;
    images.load_seconds = 1.9;
    s = BuildStrip(images);
    Check(s.title == "cat_dog" && s.facts[0].value == "25,000" && s.facts[0].label == "images" &&
              s.note == "decoded once at the Resize size into cache/images when training starts",
          "images: " + s.note);

    // Recordings that cannot be used are counted beside the ones that are.
    StripInput audio;
    audio.source = "D:/data/spoken_digits";
    audio.loaded = true;
    audio.rows = 400;
    audio.classes = 10;
    audio.backend = Backend::AudioFolder;
    Check(BuildStrip(audio).facts.size() == 2 && BuildStrip(audio).note == "prepared once into cache/audio when training starts",
          "audio: clips and classes, " + BuildStrip(audio).note);
    audio.left_out = 2;
    s = BuildStrip(audio);
    Check(s.facts.size() == 3 && s.facts[0].value == "400" && s.facts[1].value == "2" &&
              s.facts[1].label == "left out (see Audit)",
          "audio: what is left out");

    // A table whose cells Apply reads: that it does, then how many rows are usable.
    StripInput table = SentimentCsv();
    table.loaded = true;
    table.rows = 360;
    table.cols = 4;
    table.backend = Backend::ArrowMemory;
    Check(BuildStrip(table).usable.empty(), "a table whose cells are not read says nothing of them");
    table.checking = true;
    table.usable = "9 of 9 rows usable";
    s = BuildStrip(table);
    Check(s.usable.empty() && s.note.find("are read now") != std::string::npos, "while its rows are read no count is shown: " + s.note);
    table.checking = false;
    table.usable = "358 of 360 rows usable";
    table.all_usable = false;
    s = BuildStrip(table);
    Check(s.usable == "358 of 360 rows usable" && !s.all_usable && s.facts[0].value == "360", "the usable rows are shown beside all of them");

    StripInput disk = SentimentCsv();
    disk.loaded = true;
    disk.rows = 5111808;
    disk.cols = 12;
    disk.backend = Backend::ParquetDisk;
    disk.bytes = 268435456;
    disk.audit_warnings = 2;
    s = BuildStrip(disk);
    Check(s.facts.size() == 4 && s.facts[1].value == "12" && s.facts[1].label == "columns" &&
              s.facts[3].value == "0 / 2",
          "a table on disk: rows, columns, size, audit");
    Check(s.note == "kept on disk (Parquet, 256.0 MB), read a row group at a time", "on disk: " + s.note);

    disk.failed = true;
    disk.failure = "Apply refused by dataset audit.";
    s = BuildStrip(disk);
    Check(s.tone == LoadTone::Loaded &&
              s.note == "The last Apply failed: Apply refused by dataset audit.",
          "a failed Apply over an earlier load keeps it and says so");
}

}  // namespace

void CheckCloudSource() {
    StripInput in;
    in.source = "simplewiki_20231101.parquet";
    in.kind = "Parquet table";
    in.file_size = 156885218;
    in.cloud = true;
    const std::string source = in.source;
    in.source = "\xE6\xB8\xAC\xE5\xAE\x9A a/b.parquet";  // as somebody wrote it
    Check(BuildStrip(in).title == in.source, "a CyxCloud name is text, no path");
    in.source = source;
    in.cloud_dataset = "berean-raw-v2";
    const Strip s = BuildStrip(in);
    Check(s.title == "simplewiki_20231101.parquet" && s.state == "Not loaded" && s.tone == LoadTone::NotLoaded,
          "cloud: not loaded");
    Check(s.detail == "CyxCloud \xC2\xB7 berean-raw-v2 \xC2\xB7 Parquet table", "cloud detail: " + s.detail);
    Check(s.facts.size() == 2 && s.facts[0].value == "149.6 MB" && s.facts[0].label == "in CyxCloud" &&
              s.facts[1].label == "local copy",
          "cloud facts");
    Check(s.note.find("without a copy here") != std::string::npos, "cloud note: " + s.note);
}

// A file that is read wrong says so by its first line.
void CheckFormatHints() {
    const TableFormat usual;
    const auto hint = HintOfFormat("LJ001-0001|Printing, in the only sense, differs \"from\" most arts.|Printing, in the only sense", usual);
    Check(hint && hint->format == TableFormat{'|', false, '\0'}, "a name and a text between pipes, with no names for them, are read so");
    Check(!HintOfFormat("LJ001-0001|Printing, in the only sense, differs from most arts.", hint->format), "nothing is said once it is read so");
    Check(!HintOfFormat("file,text,speaker,durations", usual), "a first line that names the columns is right as it is");
    Check(!HintOfFormat("text", usual), "one column needs no delimiter");

    const auto pipes = HintOfFormat("file|text|speaker", usual);
    Check(pipes && pipes->format == TableFormat{'|', true, '"'} && pipes->words.find("no comma but 2 pipes") != std::string::npos,
          "another delimiter is found: " + (pipes ? pipes->words : std::string("nothing")));
    const auto tabs = HintOfFormat("a\tb, c\td", TableFormat{';', true, '"'});
    Check(tabs && tabs->format.delimiter == '\t', "the one that is there most is taken");

    const auto named = HintOfFormat("\"wavs/0_a.wav\",zero", usual);
    Check(named && !named->format.has_header && named->format.delimiter == ',' && named->words.find("'wavs/0_a.wav'") != std::string::npos,
          "a first line that names a sound file is a row: " + (named ? named->words : std::string("nothing")));
    const auto both = HintOfFormat("faces/1.png;cat", usual);
    Check(both && both->format == TableFormat{';', false, '"'}, "so is one that names a picture, with its own delimiter");
    Check(!HintOfFormat("faces/1.png;cat", both->format), "a hint that is taken is gone");
    Check(!HintOfFormat("", usual), "an empty file says nothing");
}

// Files chosen on Kaggle or Hugging Face: nothing to apply until they are here
void CheckHubSource() {
    const std::string choose = "Choose the files to download. Nothing is downloaded before you press Download.";
    StripInput in;
    in.kind = "Table file";
    in.hub = "Kaggle";
    Strip s = BuildStrip(in);
    Check(s.title == "No file or folder chosen" && s.state == "Not loaded" && s.detail == "Kaggle" && s.note == choose,
          "hub: nothing chosen yet: " + s.detail + ", " + s.note);
    in.hub_downloading = true;
    s = BuildStrip(in);
    Check(s.note == "Files are being downloaded from Kaggle.", "hub: downloading: " + s.note);

    // A node that has a file keeps showing it
    in = SentimentCsv();
    in.hub = "Hugging Face";
    s = BuildStrip(in);
    Check(s.title == "sentiment_mental_health.csv" && s.detail == "CSV table" && s.note == choose,
          "hub: the node's own file stays shown: " + s.detail);
    in.loaded = true;
    Check(BuildStrip(in).tone == LoadTone::Loaded, "hub: a loaded set stays loaded");
}

int main() {
    CheckFormatting();
    CheckFormatHints();
    CheckNotLoaded();
    CheckLoadingAndFailed();
    CheckLoaded();
    CheckCloudSource();
    CheckHubSource();
    std::cout << "data input presentation: strip states, facts and holding. OK\n";
    return 0;
}
