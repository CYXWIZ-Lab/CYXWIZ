#include "data_input_preview.h"
#include "data_input_capabilities.h"
#include "../core/data_input_parameters.h"
#include "../core/data_preview_labels.h"
#include "../core/project_data_path.h"
#include "../core/data_input_formats.h"
#include "../core/csv_ingestion_options.h"
#include "loaders/text_csv_preflight.h"
#include <algorithm>
#include <fstream>
#include <map>
#include <utility>

namespace gui::data_input {

bool IsDelimitedPreviewSource(const std::string& path, int detected_type) {
    const int effective_type = detected_type == 0
        ? DetectFileTypeForPath(path, nullptr) : detected_type;
    const auto* format = cyxwiz::data_input::FindFormat(effective_type);
    return format && format->preview == cyxwiz::data_input::SourcePreview::Delimited;
}

bool MatchesAppliedTabularPreview(
    const std::map<std::string, std::string>& parameters,
    const TabularPreviewSource& source,
    const std::string& project_root) {
    std::string format;
    std::string error;
    if (!cyxwiz::ResolveDataInputFormatAliases(parameters, format, error)) {
        return false;
    }
    const int applied_type = format == "auto"
        ? DetectFileTypeForPath(source.path, nullptr)
        : FileTypeFromParam(format, -1);
    const int current_type = source.detected_type == 0
        ? DetectFileTypeForPath(source.path, nullptr) : source.detected_type;
    if (applied_type <= 0 || applied_type != current_type) return false;
    if (!cyxwiz::data_input::IsExecutable(FileTypeParam(applied_type))) return false;

    const auto matches = [&parameters](const char* key, const std::string& value) {
        const auto it = parameters.find(key);
        return it != parameters.end() && it->second == value;
    };
    const auto path_it = parameters.find("file_path");
    const auto quote_it = parameters.find("quote_char");
    const char applied_quote = cyxwiz::QuoteCharFromParameter(
        quote_it == parameters.end() ? nullptr : &quote_it->second);
    return path_it != parameters.end() && applied_quote == source.quote_char &&
        cyxwiz::ResolveProjectDataPath(path_it->second, project_root) == source.path &&
        matches("has_header", source.has_header ? "true" : "false") &&
        matches("delimiter", source.delimiter) &&
        matches("decimal_point", std::string(1, source.decimal_point)) &&
        matches("missing_value_tokens", source.missing_value_tokens) &&
        matches("skip_rows", std::to_string(source.skip_rows)) &&
        matches("max_rows", std::to_string(source.max_rows));
}

PreviewTable LoadDelimitedPreview(
    const std::string& path,
    bool has_header,
    char delimiter,
    int detected_type,
    int skip_rows,
    int max_lines,
    char quote_char) {
    PreviewTable table;
    if (path.empty()) {
        return table;
    }

    if (!IsDelimitedPreviewSource(path, detected_type)) {
        const auto* format = detected_type == 0
            ? cyxwiz::data_input::DetectFormat(path)
            : cyxwiz::data_input::FindFormat(detected_type);
        if (format && !format->executable) {
            table.error = cyxwiz::data_input::UnsupportedReason(
                format->name, cyxwiz::data_input::kHdf5BuildAvailable);
            return table;
        }
        table.error = "Apply this source first, then refresh Preview to browse the loaded dataset. "
                      "Only CSV/TSV supports a pre-load source sample.";
        return table;
    }

    std::ifstream file(path);
    if (!file.is_open()) {
        table.error = "Cannot open file";
        return table;
    }

    char delim = delimiter;
    if (delim == '\0') {
        delim = ',';
    }
    if (detected_type == 2 ||
        (detected_type == 0 && DetectFileTypeForPath(path, nullptr) == 2)) {
        delim = '\t';
    }

    if (file.peek() == 0xEF) {
        char bom[3] = {};
        file.read(bom, 3);
        if (!(bom[1] == '\xBB' && bom[2] == '\xBF')) file.seekg(0);
    }

    std::string line;
    const int rows_to_skip = std::max(0, skip_rows);
    int rows_skipped = 0;
    while (rows_skipped < rows_to_skip && std::getline(file, line)) {
        ++rows_skipped;
    }
    if (rows_skipped < rows_to_skip ||
        (rows_to_skip > 0 &&
         file.peek() == std::ifstream::traits_type::eof())) {
        table.error = "No tabular rows remain after skipping " +
            std::to_string(rows_to_skip) + " source rows";
        return table;
    }

    int line_count = 0;
    while (line_count < max_lines) {
        std::vector<std::string> cells;
        std::string error;
        if (!cyxwiz::loaders::ReadTextCsvRow(file, delim, cells, error, quote_char)) {
            if (!error.empty()) {
                table.error = "Preview row " + std::to_string(line_count + 1) + ": " + error;
            }
            break;
        }
        if (cells.size() == 1 && cells.front().empty()) continue;
        if (line_count > 0 && cells.size() != table.columns.size()) {
            table.error = "Preview row " + std::to_string(line_count + 1) +
                " has a different field count from the header; check delimiter and quoting";
            break;
        }

        if (line_count == 0 && has_header) {
            table.columns = std::move(cells);
        } else {
            if (!has_header && line_count == 0) {
                table.columns.reserve(cells.size());
                // The names the load gives them, which the node's settings hold.
                for (std::size_t i = 0; i < cells.size(); ++i) table.columns.push_back("f" + std::to_string(i));
            }
            table.rows.push_back(std::move(cells));
        }
        ++line_count;
    }

    return table;
}

LabelDistribution ComputeLabelDistribution(
    const std::vector<std::string>& columns,
    const std::vector<std::vector<std::string>>& rows,
    const std::string& label_column) {
    LabelDistribution distribution;
    if (label_column.empty() || columns.empty()) {
        return distribution;
    }

    distribution.column = label_column;
    int label_idx = -1;
    for (int i = 0; i < static_cast<int>(columns.size()); ++i) {
        if (columns[i] == label_column) {
            if (label_idx >= 0) {
                distribution.error = "Label column is ambiguous. Give each column a unique name.";
                return distribution;
            }
            label_idx = i;
        }
    }
    if (label_idx < 0) {
        distribution.error = "Label column is missing";
        return distribution;
    }

    std::map<std::string, std::size_t> counts;
    std::size_t empty_count = 0;
    for (const auto& row : rows) {
        if (label_idx >= static_cast<int>(row.size())) {
            continue;
        }
        const auto& value = row[label_idx];
        if (value.empty()) {
            ++empty_count;
        } else {
            ++counts[value];
        }
        distribution.total++;
    }

    distribution.values = cyxwiz::SortedPreviewLabelCounts(std::move(counts), empty_count, "(empty)");
    return distribution;
}

} // namespace gui::data_input
