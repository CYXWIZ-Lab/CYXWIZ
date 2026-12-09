// A plain text file read as a table of documents (TOFIX248): the cut matches
// the enwik8 example's script, bytes that are not UTF-8 stop or are replaced,
// and a ZIP's one file is read past the ZIP text input's 16 MiB member limit.

#include "core/plain_text_source.h"
#include "core/archive_text_source.h"

#include <archive.h>
#include <archive_entry.h>
#include <arrow/api.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << "\n";
    }
}

template <class F>
void Rejects(F f, const std::string& expected, const std::string& what) {
    try {
        f();
    } catch (const std::exception& e) {
        Check(std::string(e.what()).find(expected) != std::string::npos,
              what + ": message '" + e.what() + "' names '" + expected + "'");
        return;
    }
    Check(false, what + ": expected an error naming '" + expected + "'");
}

namespace fs = std::filesystem;

void WriteFile(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void WriteZip(const fs::path& path, const std::vector<std::pair<std::string, std::string>>& files) {
    std::unique_ptr<archive, decltype(&archive_write_free)> writer(archive_write_new(), archive_write_free);
    archive_write_set_format_zip(writer.get());
    archive_write_open_filename(writer.get(), path.string().c_str());
    for (const auto& [name, text] : files) {
        std::unique_ptr<archive_entry, decltype(&archive_entry_free)> entry(archive_entry_new(), archive_entry_free);
        archive_entry_set_pathname(entry.get(), name.c_str());
        archive_entry_set_filetype(entry.get(), AE_IFREG);
        archive_entry_set_perm(entry.get(), 0644);
        archive_entry_set_size(entry.get(), static_cast<la_int64_t>(text.size()));
        archive_write_header(writer.get(), entry.get());
        archive_write_data(writer.get(), text.data(), text.size());
    }
    archive_write_close(writer.get());
}

std::string Column(const std::shared_ptr<arrow::Table>& table, const char* name, int64_t row) {
    auto scalar = table->GetColumnByName(name)->GetScalar(row);
    return scalar.ok() ? (*scalar)->ToString() : "<error>";
}

// The enwik8 script's cut (prepare_enwik8.py), on code points.
std::vector<std::u32string> ScriptCut(const std::u32string& text, int64_t d) {
    std::vector<std::u32string> pieces;
    size_t start = 0;
    while (start < text.size()) {
        size_t end = (std::min)(start + static_cast<size_t>(d), text.size());
        if (end < text.size()) {
            size_t cut = std::u32string::npos;
            for (size_t i = end; i-- > start + static_cast<size_t>(d / 2);)
                if (text[i] == U'\n') { cut = i; break; }
            if (cut != std::u32string::npos) end = cut + 1;
        }
        pieces.push_back(text.substr(start, end - start));
        start = end;
    }
    return pieces;
}

std::string Utf8(const std::u32string& text) {
    std::string out;
    for (char32_t c : text) {
        if (c < 0x80) out += static_cast<char>(c);
        else if (c < 0x800) { out += static_cast<char>(0xC0 | (c >> 6)); out += static_cast<char>(0x80 | (c & 0x3F)); }
        else if (c < 0x10000) {
            out += static_cast<char>(0xE0 | (c >> 12));
            out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (c & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (c >> 18));
            out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (c & 0x3F));
        }
    }
    return out;
}

void TestCutMatchesTheScript() {
    std::mt19937 random(248);
    const char32_t alphabet[] = {U'a', U'b', U' ', U'\n', U'é', U'€', U'\U0001F600', U'x', U'\r'};
    for (int trial = 0; trial < 40; ++trial) {
        std::u32string text;
        const int length = 1 + static_cast<int>(random() % 5000);
        for (int i = 0; i < length; ++i) {
            // Mostly letters, line ends now and then, so cuts land both ways.
            const auto r = random() % 100;
            text += r < 3 ? U'\n' : alphabet[random() % (sizeof(alphabet) / sizeof(alphabet[0]))];
        }
        const int64_t d = 1 + static_cast<int64_t>(random() % 700);
        const auto expected = ScriptCut(text, d);
        cyxwiz::PlainTextOptions options;
        options.piece_chars = d;
        const auto result = cyxwiz::BuildPlainTextTable(Utf8(text), options);
        bool same = result.table->num_rows() == static_cast<int64_t>(expected.size());
        for (size_t i = 0; same && i < expected.size(); ++i)
            same = Column(result.table, "text", static_cast<int64_t>(i)) == Utf8(expected[i]);
        Check(same, "trial " + std::to_string(trial) + ": pieces equal the enwik8 script's (d=" +
                        std::to_string(d) + ", " + std::to_string(length) + " characters)");
    }
}

void TestTable() {
    cyxwiz::PlainTextOptions options;
    options.piece_chars = 10;
    options.split = "train";
    const std::string text = "line one\r\nline two\r\nthree\n";
    const auto result = cyxwiz::BuildPlainTextTable(text, options);
    const auto& table = result.table;
    Check(table->num_columns() == 3 && table->schema()->field(0)->name() == "document_id" &&
              table->schema()->field(1)->name() == "split" && table->schema()->field(2)->name() == "text",
          "columns document_id, split, text");
    Check(Column(table, "document_id", 0) == "doc000001" && Column(table, "document_id", 1) == "doc000002",
          "ids doc000001, doc000002 as the script wrote them");
    Check(Column(table, "split", 0) == "train", "every row carries the split label");
    Check(Column(table, "text", 0) == "line one\r\n", "a CRLF line end stays whole in its piece");
    std::string joined;
    for (int64_t r = 0; r < table->num_rows(); ++r) joined += Column(table, "text", r);
    Check(joined == text, "the pieces put together are the text, byte for byte");
    Check(result.summary.rows == table->num_rows() && result.summary.characters_total == 26,
          "summary rows and characters");
    Check(cyxwiz::PlainTextDocumentId(1234567) == "doc1234567", "ids past a million keep going");

    options.piece_chars = 0;
    Check(cyxwiz::BuildPlainTextTable(text, options).table->num_rows() == 1, "piece length 0: one row");

    options.piece_chars = 4;
    options.max_chars = 6;
    const auto first = cyxwiz::BuildPlainTextTable("\xC3\xA9\xC3\xA9\xC3\xA9\xC3\xA9xyz", options);
    Check(first.summary.characters_used == 6 && first.summary.characters_total == 7 &&
              first.summary.text_bytes == 10,
          "use the first 6 characters, counted as characters, not bytes");

    const auto bom = cyxwiz::BuildPlainTextTable("\xEF\xBB\xBFhello", {});
    Check(Column(bom.table, "text", 0) == "hello", "a byte order mark is skipped");

    const auto summary = cyxwiz::SummarizePlainTextBytes(text, [] {
        cyxwiz::PlainTextOptions o;
        o.piece_chars = 10;
        return o;
    }(), 2);
    Check(summary.rows == result.summary.rows && summary.first_texts.size() == 2 &&
              summary.first_texts[0] == "line one\r\n",
          "the summary makes the same cut as the table");
}

void TestInvalidBytes() {
    cyxwiz::PlainTextOptions stop;
    Rejects([&] { cyxwiz::BuildPlainTextTable("ok\xFFno", stop); }, "byte 2 is not UTF-8",
            "stop names the first bad byte");
    Rejects([&] { cyxwiz::BuildPlainTextTable(std::string("a\0b", 3), stop); }, "NUL",
            "a NUL byte says it is not a text file");
    Rejects([&] { cyxwiz::BuildPlainTextTable("", stop); }, "no text", "an empty file");
    Rejects([&] { cyxwiz::BuildPlainTextTable("\xEF\xBB\xBF", stop); }, "no text", "only a byte order mark");

    cyxwiz::PlainTextOptions replace;
    replace.replace_invalid = true;
    // Python's errors="replace": one U+FFFD per maximal invalid part.
    const auto r = cyxwiz::BuildPlainTextTable("a\xE2\x82" "b\xFF\xFE" "c\xED\xA0\x80" "d\xF0\x9F\x98", replace);
    Check(Column(r.table, "text", 0) ==
              "a\xEF\xBF\xBD" "b\xEF\xBF\xBD\xEF\xBF\xBD" "c\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD" "d\xEF\xBF\xBD",
          "replace: a cut sequence is one U+FFFD, each stray byte one, a surrogate three");
    Check(r.summary.replaced == 7, "replace counts what it replaced (" + std::to_string(r.summary.replaced) + ")");
    const auto valid = cyxwiz::BuildPlainTextTable("caf\xC3\xA9 \xF0\x9F\x98\x80", stop);
    Check(valid.summary.replaced == 0 && valid.summary.characters_total == 6, "valid UTF-8 passes untouched");
}

void TestOptions() {
    cyxwiz::PlainTextOptions options;
    std::string error;
    Check(cyxwiz::ReadPlainTextOptions({}, options, error) && options.piece_chars == 2000 &&
              options.split == "train" && !options.replace_invalid && options.max_chars == 0,
          "defaults: 2000 characters, train, stop, all of the text");
    Check(cyxwiz::ReadPlainTextOptions({{"text_max_chars", "5000000"}, {"text_piece_chars", "0"},
                                        {"text_split_label", "test"}, {"text_invalid_utf8", "replace"},
                                        {"archive_member", "enwik8"}},
                                       options, error) &&
              options.max_chars == 5000000 && options.piece_chars == 0 && options.split == "test" &&
              options.replace_invalid && options.zip_member == "enwik8",
          "settings are read");
    Check(!cyxwiz::ReadPlainTextOptions({{"text_piece_chars", "-1"}}, options, error) &&
              error.find("text_piece_chars") != std::string::npos,
          "a negative piece length is refused");
    Check(!cyxwiz::ReadPlainTextOptions({{"text_split_label", "training"}}, options, error) &&
              error.find("text_split_label") != std::string::npos,
          "an unknown split label is refused");
    Check(!cyxwiz::ReadPlainTextOptions({{"text_invalid_utf8", "skip"}}, options, error), "an unknown choice");
    std::map<std::string, std::string> written;
    cyxwiz::PlainTextOptions back;
    options = {};
    options.max_chars = 7;
    options.replace_invalid = true;
    cyxwiz::WritePlainTextOptions(options, written);
    Check(cyxwiz::ReadPlainTextOptions(written, back, error) && back.max_chars == 7 && back.replace_invalid,
          "written settings read back the same");
}

void TestFiles() {
    const auto dir = fs::temp_directory_path() / "cyxwiz_plain_text_test";
    fs::create_directories(dir);
    const auto txt = dir / "corpus.txt";
    WriteFile(txt, "alpha\nbeta\ngamma\n");
    cyxwiz::PlainTextOptions options;
    options.piece_chars = 6;
    auto loaded = cyxwiz::LoadPlainTextTable(txt, options);
    Check(loaded.table->num_rows() == 3 && Column(loaded.table, "text", 2) == "gamma\n", "a .txt file");
    Check(cyxwiz::LooksLikePlainText(txt) && !cyxwiz::IsZipFile(txt), "a .txt looks like text, not a ZIP");

    const auto binary = dir / "blob";
    WriteFile(binary, std::string("\x01\x00\x02", 3));
    Check(!cyxwiz::LooksLikePlainText(binary), "a file with NUL does not look like text");

    // One file past the ZIP text input's 16 MiB member limit.
    std::string big;
    big.reserve(17u << 20);
    while (big.size() < (17u << 20)) big += "the quick brown fox jumps over the lazy dog\n";
    const auto zip = dir / "big.zip";
    WriteZip(zip, {{"enwik_like", big}});
    Check(cyxwiz::IsZipFile(zip), "a ZIP by its signature");
    Check(cyxwiz::ListZipFileMembers(zip) == std::vector<std::string>{"enwik_like"}, "the ZIP's one file");
    options.piece_chars = 2000;
    loaded = cyxwiz::LoadPlainTextTable(zip, options);
    Check(loaded.summary.member == "enwik_like" && loaded.summary.text_bytes == big.size(),
          "the only file is read, past 16 MiB");
    Check(cyxwiz::SummarizePlainText(zip, options).rows == loaded.table->num_rows(),
          "the dialog's Result line counts the rows Train makes");

    const auto two = dir / "two.zip";
    WriteZip(two, {{"a.txt", "one"}, {"b.txt", "two"}});
    Rejects([&] { cyxwiz::LoadPlainTextTable(two, {}); }, "holds 2 files", "a ZIP of two files needs a choice");
    options.zip_member = "b.txt";
    Check(Column(cyxwiz::LoadPlainTextTable(two, options).table, "text", 0) == "two", "the chosen file is read");

    cyxwiz::PlainTextOptions tiny_limit;
    tiny_limit.max_text_bytes = 10;
    Rejects([&] { cyxwiz::LoadPlainTextTable(txt, tiny_limit); }, "one input may hold", "a text over the limit");
    Rejects([&] { cyxwiz::LoadPlainTextTable(zip, tiny_limit); }, "one input may hold", "a ZIP file over the limit");

    bool cancel = true;
    Rejects([&] { cyxwiz::LoadPlainTextTable(zip, {}, [&] { return cancel; }); }, "cancelled", "Cancel stops it");
    fs::remove_all(dir);
}

}  // namespace

int main() {
    try {
        TestCutMatchesTheScript();
        TestTable();
        TestInvalidBytes();
        TestOptions();
        TestFiles();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << "\n";
        return 1;
    }
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "plain text source: all checks passed\n";
    return 0;
}
