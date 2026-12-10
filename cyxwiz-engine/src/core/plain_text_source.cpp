#include "plain_text_source.h"

// Arrow before data_budget.h: that one includes <windows.h>, whose min/max
// macros break Arrow's headers where NOMINMAX is not set.
#include <arrow/api.h>

#include "archive_text_source.h"
#include "data_budget.h"
#include "gcc_diagnostics.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace cyxwiz {
namespace {

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error("Text file: " + message); }

void CheckCancel(const std::function<bool()>& cancelled) {
    if (cancelled && cancelled()) Fail("cancelled");
}

std::string WithCommas(uint64_t value) {
    std::string digits = std::to_string(value);
    for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<size_t>(i), ",");
    return digits;
}

bool ParseCount(const std::string& text, int64_t& value) {
    if (text.empty() || text.size() > 18) return false;
    for (char c : text)
        if (c < '0' || c > '9') return false;
    value = std::strtoll(text.c_str(), nullptr, 10);
    return true;
}

// The length of the valid UTF-8 sequence at p (n bytes left), or 0 with
// *bad set to the length of its maximal invalid part (at least 1), the unit
// Unicode (and Python's "replace") turns into one U+FFFD.
size_t Utf8At(const unsigned char* p, size_t n, size_t* bad) {
    const unsigned char b = p[0];
    if (b < 0x80) return 1;
    size_t need = 0;
    unsigned char lo = 0x80, hi = 0xBF;
    if (b >= 0xC2 && b <= 0xDF) need = 1;
    else if (b == 0xE0) { need = 2; lo = 0xA0; }
    else if ((b >= 0xE1 && b <= 0xEC) || b == 0xEE || b == 0xEF) need = 2;
    else if (b == 0xED) { need = 2; hi = 0x9F; }
    else if (b == 0xF0) { need = 3; lo = 0x90; }
    else if (b >= 0xF1 && b <= 0xF3) need = 3;
    else if (b == 0xF4) { need = 3; hi = 0x8F; }
    else { *bad = 1; return 0; }
    for (size_t k = 1; k <= need; ++k) {
        if (k >= n) { *bad = k; return 0; }
        const unsigned char c = p[k];
        if (c < (k == 1 ? lo : 0x80) || c > (k == 1 ? hi : 0xBF)) { *bad = k; return 0; }
    }
    return need + 1;
}

size_t LeadLength(unsigned char b) { return b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4; }

// Makes `text` valid UTF-8: drops a byte order mark, refuses NUL, and stops
// at (or replaces) bytes that are not UTF-8. Returns how many were replaced.
int64_t MakeValidUtf8(std::string& text, bool replace, const std::function<bool()>& cancelled) {
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB && static_cast<unsigned char>(text[2]) == 0xBF)
        text.erase(0, 3);
    const auto* data = reinterpret_cast<const unsigned char*>(text.data());
    const size_t size = text.size();
    std::string out;  // started at the first replacement only
    bool copying = false;
    int64_t replaced = 0;
    size_t i = 0, next_check = 1 << 20;
    while (i < size) {
        if (i >= next_check) {
            CheckCancel(cancelled);
            next_check = i + (1 << 20);
        }
        const unsigned char b = data[i];
        if (b == 0)
            Fail("byte " + WithCommas(i) + " is a NUL byte; this does not look like a text file");
        size_t bad = 0;
        const size_t length = b < 0x80 ? 1 : Utf8At(data + i, size - i, &bad);
        if (length) {
            if (copying) out.append(text, i, length);
            i += length;
            continue;
        }
        if (!replace)
            Fail("byte " + WithCommas(i) + " is not UTF-8. Choose Replace them under Bytes that are not "
                 "UTF-8, or save the file as UTF-8");
        if (!copying) {
            out.reserve(size + 16);
            out.assign(text, 0, i);
            copying = true;
        }
        out += "\xEF\xBF\xBD";
        ++replaced;
        i += bad;
    }
    if (copying) text.swap(out);
    return replaced;
}

int64_t CountCharacters(const std::string& text) {
    int64_t count = 0;
    for (unsigned char c : text) count += (c & 0xC0) != 0x80 ? 1 : 0;
    return count;
}

uint64_t TextByteLimit(const PlainTextOptions& options) {
    return options.max_text_bytes ? options.max_text_bytes : DataResultThresholdBytes();
}

void CheckSize(uint64_t bytes, uint64_t limit) {
    if (bytes > limit)
        Fail("the text is " + FormatDataBytes(bytes) + ", more than the " + FormatDataBytes(limit) +
             " one input may hold (a quarter of the data budget). Raise the data budget or use a smaller file");
}

std::string ReadBytes(const std::filesystem::path& path, const PlainTextOptions& options, std::string& member,
                      const std::function<bool()>& cancelled) {
    const uint64_t limit = TextByteLimit(options);
    if (IsZipFile(path)) {
        member = options.zip_member;
        if (member.empty()) {
            const auto files = ListZipFileMembers(path);
            if (files.size() != 1)
                Fail("the ZIP holds " + std::to_string(files.size()) +
                     " files; choose the one to read (File in the ZIP)");
            member = files.front();
        }
        ArchiveTextLimits limits;
        limits.archive_bytes = static_cast<size_t>(limit);
        limits.member_bytes = static_cast<size_t>(limit);
        limits.total_text_bytes = static_cast<size_t>(limit);
        try {
            return ReadZipMemberBytes(path, member, limits, cancelled);
        } catch (const std::runtime_error& e) {
            const std::string what = e.what();
            if (what.find("byte limit") != std::string::npos)
                Fail("'" + member + "' in the ZIP holds more than the " + FormatDataBytes(limit) +
                     " one input may hold (a quarter of the data budget). Raise the data budget or use a "
                     "smaller file");
            if (what.find("cancelled") != std::string::npos) Fail("cancelled");
            Fail(what.substr(what.find(": ") == std::string::npos ? 0 : what.find(": ") + 2));
        }
    }
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) Fail("cannot read " + path.filename().string() + ": " + ec.message());
    CheckSize(size, limit);
    std::ifstream file(path, std::ios::binary);
    if (!file) Fail("cannot open " + path.filename().string());
    std::string bytes(static_cast<size_t>(size), '\0');
    size_t done = 0;
    while (done < bytes.size()) {
        CheckCancel(cancelled);
        const size_t chunk = (std::min)(bytes.size() - done, static_cast<size_t>(8 << 20));
        file.read(bytes.data() + done, static_cast<std::streamsize>(chunk));
        if (file.gcount() <= 0) break;
        done += static_cast<size_t>(file.gcount());
    }
    bytes.resize(done);
    return bytes;
}

// Cuts the text: the first max_chars characters, in pieces of piece_chars,
// each ending after the last line end in its second half (as the enwik8
// example's script did). on_piece(index from 1, text).
template <typename OnPiece>
PlainTextSummary Cut(std::string& text, const PlainTextOptions& options, OnPiece on_piece,
                     const std::function<bool()>& cancelled) {
    PlainTextSummary summary;
    summary.replaced = MakeValidUtf8(text, options.replace_invalid, cancelled);
    summary.characters_total = CountCharacters(text);
    if (summary.characters_total == 0) Fail("there is no text in it");
    size_t used_end = text.size();
    if (options.max_chars > 0 && options.max_chars < summary.characters_total) {
        size_t p = 0;
        for (int64_t c = 0; c < options.max_chars; ++c) p += LeadLength(static_cast<unsigned char>(text[p]));
        used_end = p;
    }
    summary.characters_used = options.max_chars > 0 ? (std::min)(options.max_chars, summary.characters_total)
                                                    : summary.characters_total;
    summary.text_bytes = used_end;
    const int64_t d = options.piece_chars;
    size_t start = 0;
    while (start < used_end) {
        if ((summary.rows & 1023) == 0) CheckCancel(cancelled);
        size_t end = used_end;
        if (d > 0) {
            size_t p = start, last_line_end = std::string::npos;
            int64_t c = 0;
            while (p < used_end && c < d) {
                const unsigned char b = static_cast<unsigned char>(text[p]);
                if (b == '\n' && c >= d / 2) last_line_end = p;
                p += LeadLength(b);
                ++c;
            }
            end = p;
            if (p < used_end && last_line_end != std::string::npos) end = last_line_end + 1;
        }
        ++summary.rows;
        on_piece(summary.rows, std::string_view(text).substr(start, end - start));
        start = end;
    }
    return summary;
}

std::string ShortText(std::string_view text, size_t limit) {
    if (text.size() <= limit) return std::string(text);
    size_t end = limit;
    while (end > 0 && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) --end;
    return std::string(text.substr(0, end));
}

// Arrow's builders inlined here: GCC -Warray-bounds false positive (TOFIX187).
CYXWIZ_GCC_IGNORE_BEGIN("-Warray-bounds")
template <typename TextBuilder>
PlainTextTable BuildTable(std::string& text, const PlainTextOptions& options,
                          const std::shared_ptr<arrow::DataType>& text_type, const std::function<bool()>& cancelled) {
    arrow::StringBuilder ids, splits;
    TextBuilder texts;
    const auto ok = [](const arrow::Status& status) {
        if (!status.ok()) Fail(status.ToString());
    };
    PlainTextTable result;
    std::vector<std::string> first;
    result.summary = Cut(text, options, [&](int64_t index, std::string_view piece) {
        ok(ids.Append(PlainTextDocumentId(index)));
        ok(splits.Append(options.split));
        ok(texts.Append(piece));
        if (index <= 3) first.push_back(ShortText(piece, 200));
    }, cancelled);
    std::shared_ptr<arrow::Array> id_array, split_array, text_array;
    ok(ids.Finish(&id_array));
    ok(splits.Finish(&split_array));
    ok(texts.Finish(&text_array));
    auto schema = arrow::schema({arrow::field("document_id", arrow::utf8(), false),
                                 arrow::field("split", arrow::utf8(), false),
                                 arrow::field("text", text_type, false)});
    result.table = arrow::Table::Make(schema, {id_array, split_array, text_array});
    const auto valid = result.table->ValidateFull();
    if (!valid.ok()) Fail(valid.ToString());
    result.summary.first_texts = std::move(first);
    return result;
}
CYXWIZ_GCC_IGNORE_END

bool ValidSplit(const std::string& split) {
    for (const char* label : PlainTextSplitLabels())
        if (split == label) return true;
    return false;
}

}  // namespace

const std::vector<const char*>& PlainTextParameterKeys() {
    static const std::vector<const char*> keys = {"text_max_chars", "text_piece_chars", "text_split_label",
                                                  "text_invalid_utf8"};
    return keys;
}

const std::vector<const char*>& PlainTextSplitLabels() {
    static const std::vector<const char*> labels = {"train", "validation", "dev", "test", "inference"};
    return labels;
}

bool ReadPlainTextOptions(const std::map<std::string, std::string>& parameters, PlainTextOptions& options,
                          std::string& error) {
    const auto value = [&](const char* key) {
        const auto it = parameters.find(key);
        return it == parameters.end() ? std::string() : it->second;
    };
    PlainTextOptions read;
    if (const auto text = value("text_max_chars"); !text.empty() && !ParseCount(text, read.max_chars)) {
        error = "Data Input text_max_chars must be a whole number, 0 or more (0 = all of the text)";
        return false;
    }
    if (const auto text = value("text_piece_chars"); !text.empty() && !ParseCount(text, read.piece_chars)) {
        error = "Data Input text_piece_chars must be a whole number, 0 or more (0 = one row)";
        return false;
    }
    if (const auto split = value("text_split_label"); !split.empty()) read.split = split;
    if (!ValidSplit(read.split)) {
        error = "Data Input text_split_label must be train, validation, dev, test or inference";
        return false;
    }
    const auto invalid = value("text_invalid_utf8");
    if (!invalid.empty() && invalid != "stop" && invalid != "replace") {
        error = "Data Input text_invalid_utf8 must be stop or replace";
        return false;
    }
    read.replace_invalid = invalid == "replace";
    read.zip_member = value("archive_member");
    options = read;
    error.clear();
    return true;
}

void WritePlainTextOptions(const PlainTextOptions& options, std::map<std::string, std::string>& parameters) {
    parameters["text_max_chars"] = std::to_string(options.max_chars);
    parameters["text_piece_chars"] = std::to_string(options.piece_chars);
    parameters["text_split_label"] = options.split;
    parameters["text_invalid_utf8"] = options.replace_invalid ? "replace" : "stop";
    parameters["archive_member"] = options.zip_member;
}

std::string PlainTextDocumentId(int64_t index) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "doc%06lld", static_cast<long long>(index));
    return buffer;
}

PlainTextTable BuildPlainTextTable(std::string bytes, const PlainTextOptions& options,
                                   const std::function<bool()>& cancelled) {
    if (!ValidSplit(options.split)) Fail("unknown split label '" + options.split + "'");
    if (options.max_chars < 0 || options.piece_chars < 0) Fail("lengths must be 0 or more");
    // A string column holds up to 2 GiB; larger text needs the large type.
    if (bytes.size() < static_cast<size_t>(INT32_MAX))
        return BuildTable<arrow::StringBuilder>(bytes, options, arrow::utf8(), cancelled);
    return BuildTable<arrow::LargeStringBuilder>(bytes, options, arrow::large_utf8(), cancelled);
}

PlainTextSummary SummarizePlainTextBytes(std::string bytes, const PlainTextOptions& options, size_t sample_rows,
                                         const std::function<bool()>& cancelled) {
    if (options.max_chars < 0 || options.piece_chars < 0) Fail("lengths must be 0 or more");
    std::vector<std::string> first;
    auto summary = Cut(bytes, options, [&](int64_t index, std::string_view piece) {
        if (static_cast<size_t>(index) <= sample_rows) first.push_back(ShortText(piece, 200));
    }, cancelled);
    summary.first_texts = std::move(first);
    return summary;
}

PlainTextTable LoadPlainTextTable(const std::filesystem::path& path, const PlainTextOptions& options,
                                  const std::function<bool()>& cancelled) {
    std::string member;
    auto result = BuildPlainTextTable(ReadBytes(path, options, member, cancelled), options, cancelled);
    result.summary.member = member;
    return result;
}

PlainTextSummary SummarizePlainText(const std::filesystem::path& path, const PlainTextOptions& options,
                                    size_t sample_rows, const std::function<bool()>& cancelled) {
    std::string member;
    auto summary = SummarizePlainTextBytes(ReadBytes(path, options, member, cancelled), options, sample_rows,
                                           cancelled);
    summary.member = member;
    return summary;
}

bool IsZipFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    char signature[4] = {};
    return file.read(signature, 4) && signature[0] == 'P' && signature[1] == 'K' &&
           ((signature[2] == 3 && signature[3] == 4) || (signature[2] == 5 && signature[3] == 6));
}

bool LooksLikePlainText(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    std::array<char, 65536> buffer{};
    file.read(buffer.data(), buffer.size());
    const auto count = static_cast<size_t>(file.gcount());
    if (count == 0) return false;
    const bool more = count == buffer.size();
    const auto* data = reinterpret_cast<const unsigned char*>(buffer.data());
    size_t i = 0;
    while (i < count) {
        if (data[i] == 0) return false;
        size_t bad = 0;
        const size_t length = data[i] < 0x80 ? 1 : Utf8At(data + i, count - i, &bad);
        if (!length) return more && i + bad >= count;  // a sequence cut by the 64 KiB window
        i += length;
    }
    return true;
}

}  // namespace cyxwiz
