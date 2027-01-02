// The start of a table's file (core/table_head.h): the names and stored types
// the load gives, and a part of the rows that does not grow with the file.

#include "data_column_test_util.h"

#include "core/arrow_dataset.h"
#include "core/data_parts.h"
#include "core/data_registry.h"
#include "core/path_text.h"
#include "core/table_head.h"

#include <arrow/io/file.h>
#include <arrow/ipc/writer.h>
#include <parquet/arrow/writer.h>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

using namespace cyxwiz;
using namespace data_columns_test;
namespace fs = std::filesystem;

namespace {

fs::path folder;

std::string Write(const std::string& name, const std::string& text) {
    std::ofstream(folder / name, std::ios::binary) << text;
    return (folder / name).string();
}

TableHeadSource Csv(const std::string& path) {
    TableHeadSource source;
    source.path = path;
    source.format = "csv";
    return source;
}

std::string Fields(const TableHead& head) {
    if (!head.table) return "refused: " + head.problem;
    std::string text;
    for (const auto& field : head.table->schema()->fields()) text += (text.empty() ? "" : ", ") + field->name() + " " + field->type()->ToString();
    return text;
}

void TestCsv() {
    TableHead head = ReadTableHead(Csv(Write("a.csv", "x,name,note\n1,ann,\"a\nb\"\n2,na,c\n")));
    Check(Fields(head) == "x int64, name string, note string" && head.Whole() && head.rows_in_all == 2, "a small CSV is read whole: " + Fields(head));
    const auto loaded = DataRegistry::Instance().LoadCSVToArrow((folder / "a.csv").string(), "table_head_test", true, ',', 0, 0, {"na"}, {}, '.', false, {}, '"');
    bool same = loaded && head.table && loaded->GetNumColumns() == head.table->num_columns();
    for (int i = 0; same && i < head.table->num_columns(); ++i) {
        const auto& a = *loaded->GetSchema()->field(i);
        const auto& b = *head.table->schema()->field(i);
        // The load packs whole numbers into the fewest bytes.
        same = a.name() == b.name() && (a.type()->Equals(*b.type()) || (arrow::is_integer(a.type()->id()) && arrow::is_integer(b.type()->id())));
    }
    Check(same, "with the names and types the load gives");
    DataRegistry::Instance().UnloadDataset("table_head_test");

    std::string problem;
    const std::string broken = Write("broken.csv", "x,name\n1,ann\n2,bo,more\n3,cy\n");
    const bool refused = !DataRegistry::Instance().LoadCSVToArrow(broken, "table_head_test", true, ',', 0, 0, {"na"}, {}, '.', false, {}, '"', {}, &problem);
    Check(refused && problem.find("Expected 2 columns, got 3") != std::string::npos && problem.find("CSV parse error") == std::string::npos, "a line with too many cells is named when the file cannot be loaded: " + problem);

    TableHeadSource source = Csv(Write("b.csv", "made by hand\n1;2,5\n3;4,5\n"));
    source.skip_rows = 1;
    source.has_header = false;
    source.delimiter = ';';
    source.decimal_point = ',';
    head = ReadTableHead(source);
    Check(Fields(head) == "f0 int64, f1 double", "its settings are the dialog's, and without a header the columns are named as the load names them: " + Fields(head));
    source.max_rows = 1;
    head = ReadTableHead(source);
    Check(head.table && head.table->num_rows() == 1 && head.Whole(), "a load that stops after a row is looked at up to there");

    source = Csv(Write("c.tsv", "a\tb\n1\tx\n"));
    source.format = "tsv";
    Check(Fields(ReadTableHead(source)) == "a int64, b string", "a TSV is split at its tabs");
    head = ReadTableHead(Csv(Write("only.csv", "a,b\n")));
    Check(head.table && head.table->num_columns() == 2 && head.table->num_rows() == 0, "a header alone has its columns: " + Fields(head));
    head = ReadTableHead(Csv(Write("empty.csv", "")));
    Check(!head.table && Has(head.problem, "mpty"), "an empty file is refused: " + head.problem);
    head = ReadTableHead(Csv((folder / "gone.csv").string()));
    Check(!head.table && Has(head.problem, "open"), "and one that is gone: " + head.problem);
    head = ReadTableHead(Csv(Write("odd.csv", "a,b\n1,2\n1,2,3\n")));
    Check(!head.table && Has(head.problem, "3"), "rows of another width are refused: " + head.problem);
}

// The texts of a column, a missing cell as "(none)".
std::string CellsSaid(const std::shared_ptr<arrow::Table>& table, const std::string& name) {
    const auto column = table ? table->GetColumnByName(name) : nullptr;
    if (!column) return "no column";
    if (column->type()->id() != arrow::Type::STRING) return "stored as " + column->type()->ToString();
    std::string text;
    for (const auto& chunk : column->chunks())
        for (int64_t i = 0; i < chunk->length(); ++i)
            text += (text.empty() ? "" : " ") + (chunk->IsNull(i) ? "(none)" : static_cast<const arrow::StringArray&>(*chunk).GetString(i));
    return text;
}

// A column whose type reads texts is loaded as it is written, by the look, the
// load in memory and the load to disk; the other columns as before.
void TestColumnsAsWritten() {
    TableHeadSource source = Csv(Write("written.csv", "said,also,code,n\nmu naf,NA,007,1\nnan,nan,010,\n,x,3,3\n?,y,4,nan\n"));
    source.missing_value_tokens = "?";
    TableHead head = ReadTableHead(source);
    Check(CellsSaid(head.table, "said") == "mu naf (none) (none) (none)" && CellsSaid(head.table, "code").starts_with("stored as int"),
          "a column without a chosen type loses the word nan and the zeros before a number: " + CellsSaid(head.table, "said") + "; " + CellsSaid(head.table, "code"));

    source.as_written = ColumnsAsWritten({{"column_types", R"({"code":"text","gone":"sound","n":"numbers","said":"text"})"}});
    Check(source.as_written == std::vector<std::string>{"code", "gone", "said"}, "the types that read texts are the ones loaded as written");
    Check(ColumnsAsWritten({}).empty() && ColumnsAsWritten({{"column_types", "text"}}).empty(), "no choices, and ones that cannot be read, name no column");
    const auto as_written = [](const std::shared_ptr<arrow::Table>& table) {
        const auto numbers = table ? table->GetColumnByName("n") : nullptr;
        return CellsSaid(table, "said") == "mu naf nan (none) (none)" && CellsSaid(table, "code") == "007 010 3 4" && CellsSaid(table, "also") == "(none) (none) x y" &&
               numbers && numbers->null_count() == 2;
    };
    head = ReadTableHead(source);
    Check(as_written(head.table), "a Text column keeps the word nan and its zeros, an empty cell and the Data Input's own words are missing: " +
                                      CellsSaid(head.table, "said") + "; " + CellsSaid(head.table, "code") + "; " + CellsSaid(head.table, "also"));

    auto& registry = DataRegistry::Instance();
    const auto load = [&](const std::string& name, bool on_disk, const std::vector<std::string>& written) {
        registry.LoadTabularCSV(source.path, name, true, ',', 0, 0, on_disk, {"?"}, {}, '.', false, {}, nullptr, PathText(folder / "cache"), '"', written);
        return registry.ReadTablePreview(name, 100);
    };
    Check(as_written(load("written_memory", false, source.as_written)) && as_written(load("written_disk", true, source.as_written)),
          "the load gives the same, in memory and on disk");
    const auto before = load("written_before", false, {}), again = load("written_again", false, source.as_written);
    Check(CellsSaid(before, "said") == "mu naf (none) (none) (none)" && as_written(again), "a file loaded both ways keeps the two apart, in the cache as well");
    for (const char* name : {"written_memory", "written_disk", "written_before", "written_again"}) registry.UnregisterTabularDataset(name);
}

// A load that stops after some rows finds its types in its first block, so the
// look does as well: a text further on is not in the data.
void TestCsvStoppedEarly() {
    std::string text = "x,note\n";
    for (int i = 0; i < 60000; ++i) text += (i == 40000 ? "none" : std::to_string(i)) + ",a note of some forty characters or so\n";
    TableHeadSource source = Csv(Write("late.csv", text));
    source.max_rows = 100;
    const auto loaded = DataRegistry::Instance().LoadCSVToArrow(source.path, "table_head_test", true, ',', 0, 100, {}, {}, '.', false, {}, '"');
    const std::string type = loaded ? loaded->GetSchema()->field(0)->type()->ToString() : "nothing";
    const TableHead head = ReadTableHead(source);
    Check(head.table && head.Whole() && head.table->num_rows() == 100 && (head.table->schema()->field(0)->type()->ToString() == "string") == (type == "string"),
          "100 rows of a CSV have the types the load of 100 rows gives: " + Fields(head) + ", loaded " + type);
    DataRegistry::Instance().UnloadDataset("table_head_test");
}

void TestLongCsv() {
    {
        std::ofstream out(folder / "long.csv", std::ios::binary);
        out << "x,y,name\n";
        std::string rows;
        for (int i = 0; i < 1000; ++i) rows += std::to_string(i) + ",0.5,some name of a row\n";
        for (int i = 0; i < 1600; ++i) out << rows;
    }
    const auto start = std::chrono::steady_clock::now();
    const TableHead head = ReadTableHead(Csv((folder / "long.csv").string()));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("the start of a CSV of %.0f MB: %.0f ms, %lld rows\n", static_cast<double>(fs::file_size(folder / "long.csv")) / 1048576.0, ms,
                head.table ? static_cast<long long>(head.table->num_rows()) : -1LL);
    Check(head.table && !head.Whole() && head.table->num_rows() > 1000 && head.table->num_rows() < 600000, "of a long CSV one block is read");
}

void TestParquetAndArrow() {
    std::vector<std::optional<int64_t>> ids;
    for (int i = 0; i < 100000; ++i) ids.push_back(i);
    const auto table = TableOf({{"id", Whole(ids)}, {"part", Whole(std::vector<std::optional<int64_t>>(ids.size(), 3))}});
    {
        const auto out = arrow::io::FileOutputStream::Open((folder / "t.parquet").string()).ValueOrDie();
        Must(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out, 10000));
        Must(out->Close());
    }
    TableHeadSource source;
    source.path = (folder / "t.parquet").string();
    source.format = "parquet";
    TableHead head = ReadTableHead(source);
    Check(head.table && head.rows_in_all == 100000 && head.table->num_rows() == 20000 && head.table->schema()->Equals(*table->schema()), "of a Parquet file 20,000 rows are read");
    const auto last = head.table ? head.table->column(0)->GetScalar(head.table->num_rows() - 1).ValueOrDie()->ToString() : "";
    Check(last.size() == 5 && last > "70000", "from all over the file: the last is row " + last);
    head = ReadParquetHead(source.path, 12);
    Check(head.table && head.table->num_rows() == 12, "or its first rows, as a preview asks for them");
    source.path = Write("bad.parquet", "not one");
    Check(!ReadTableHead(source).problem.empty(), "a file that is none is refused: " + ReadTableHead(source).problem);

    source.path = (folder / "t.arrow").string();
    source.format = "arrow";
    {
        const auto out = arrow::io::FileOutputStream::Open(source.path).ValueOrDie();
        const auto writer = arrow::ipc::MakeFileWriter(out, table->schema()).ValueOrDie();
        Must(writer->WriteTable(*table));
        Must(writer->Close());
        Must(out->Close());
    }
    head = ReadTableHead(source);
    Check(head.table && head.rows_in_all == 100000 && head.table->num_rows() == 20000, "and of an Arrow file: " + head.problem);
    head = {};
    Check(fs::remove(source.path), "which is not held open once the look is over");
    {
        const auto out = arrow::io::FileOutputStream::Open(source.path).ValueOrDie();
        const auto writer = arrow::ipc::MakeStreamWriter(out, table->schema()).ValueOrDie();
        Must(writer->WriteTable(*table));
        Must(writer->Close());
        Must(out->Close());
    }
    head = ReadTableHead(source);
    Check(head.table && head.rows_in_all == -1 && !head.Whole(), "a stream does not say how many rows it has");
}

// The file says where each text begins: one of the places is changed.
void TestDamagedArrow() {
    TableHeadSource source;
    source.path = (folder / "damaged.arrow").string();
    source.format = "arrow";
    {
        const auto table = TableOf({{"text", Texts({"aa", "bb", "cc"})}});
        const auto out = arrow::io::FileOutputStream::Open(source.path).ValueOrDie();
        const auto writer = arrow::ipc::MakeFileWriter(out, table->schema()).ValueOrDie();
        Must(writer->WriteTable(*table));
        Must(writer->Close());
        Must(out->Close());
    }
    std::string bytes;
    {
        std::ifstream in(source.path, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), {});
    }
    const int32_t places[] = {0, 2, 4, 6}, far = 1 << 30;
    const size_t at = bytes.find(std::string(reinterpret_cast<const char*>(places), sizeof(places)));
    Check(at != std::string::npos && ReadTableHead(source).table, "a whole file is read");
    if (at == std::string::npos) return;
    std::memcpy(bytes.data() + at + sizeof(far), &far, sizeof(far));
    source.path = Write("damaged_2.arrow", bytes);
    const TableHead head = ReadTableHead(source);
    Check(!head.table && Has(head.problem, "damaged"), "a damaged one is refused, and says so: " + head.problem);
}

void TestJson() {
    TableHeadSource source;
    source.path = Write("a.jsonl", "{\"a\": 1, \"b\": [1, 2]}\n{\"a\": 2, \"b\": []}\n");
    source.format = "json";
    TableHead head = ReadTableHead(source);
    Check(Fields(head) == "a int64, b list<item: int64>" && head.Whole(), "a JSON Lines file: " + Fields(head));
    std::string rows;
    for (int i = 0; i < 200000; ++i) rows += "{\"a\": " + std::to_string(i) + ", \"note\": \"some words\"}\n";
    source.path = Write("long.jsonl", rows);
    head = ReadTableHead(source);
    Check(head.table && !head.Whole() && head.table->num_rows() < 200000, "of a long one the first 4 MB, up to the end of a row: " + head.problem);
    source.path = Write("plain.json", "[{\"a\": 1}]");
    Check(Has(ReadTableHead(source).problem, "JSON Lines"), "plain JSON is refused in the user's words: " + ReadTableHead(source).problem);
    source.format = "zip_text";
    Check(!HasTableHead("zip_text") && Has(ReadTableHead(source).problem, "when it is applied"), "another file is read when it is applied");
}

}  // namespace

int main() {
    folder = fs::temp_directory_path() / "cyxwiz_table_head";
    fs::remove_all(folder);
    fs::create_directories(folder);
    try {
        TestCsv();
        TestColumnsAsWritten();
        TestCsvStoppedEarly();
        TestLongCsv();
        TestParquetAndArrow();
        TestDamagedArrow();
        TestJson();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(folder, ignored);
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
