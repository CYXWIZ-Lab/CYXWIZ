// The Table Viewer's Export and Copy (TOFIX148): CSV / TSV quoting, exact
// numbers, empty cells, JSON types and escaping, a subset of rows in order.

#include "../src/data/data_table.h"
#include "../src/data/table_text_export.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

using namespace cyxwiz;

namespace {
void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

void CheckCellEdits() {
    DataTable t;
    t.SetHeaders({"value", "unit"});
    t.AddRow({std::monostate{}, std::string("kg")});
    Check(!t.SetCellFromString(1, 0, "1") && !t.SetCellFromString(0, 2, "1"), "invalid coordinates rejected");
    for (const char* text : {"12kg", "2.5e3 units", "1e", "1e9999", "9223372036854775809"}) {
        Check(t.SetCellFromString(0, 0, text) && t.GetCell(0, 0) == DataTable::CellValue{std::string(text)},
              std::string("edit keeps the full text of ") + text);
    }
    Check(t.SetCellFromString(0, 1, "12kg"), "edit unit");
    t.AddRow({std::monostate{}, std::string("m")});
    Check(t.SetCellFromString(1, 0, "-42") && t.GetCell(1, 0) == DataTable::CellValue{int64_t{-42}}, "integer");
    Check(t.SetCellFromString(1, 1, "2.5e3") && t.GetCell(1, 1) == DataTable::CellValue{2500.0}, "exponent");
    t.AddRow({int64_t{3}, std::string("3 rows")});
    Check(t.SetCellFromString(2, 0, "") && std::holds_alternative<std::monostate>(t.GetCell(2, 0)), "empty cell");

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto file = std::filesystem::temp_directory_path() / ("cyxwiz-table-edit-" + std::to_string(stamp));
    for (bool csv : {true, false}) {
        DataTable loaded;
        const auto path = file.string() + (csv ? ".csv" : ".tsv");
        const bool ok = csv ? t.SaveToCSV(path) && loaded.LoadFromCSV(path)
                            : t.SaveToTXT(path) && loaded.LoadFromTXT(path);
        std::filesystem::remove(path);
        Check(ok && loaded.GetRowCount() == t.GetRowCount(), "reopen saved edits");
        for (size_t r = 0; r < t.GetRowCount(); ++r)
            Check(loaded.GetRow(r) == t.GetRow(r), "edited values and types survive save and reload");
    }
}

void CheckJsonKeys() {
    DataTable t;
    t.SetHeaders({"", "column 1", "price", "price", "price (2)", "price", ""});
    t.AddRow({int64_t{1}, int64_t{2}, int64_t{3}, int64_t{4}, int64_t{5}, int64_t{6}, int64_t{7}});
    t.AddRow({int64_t{8}, int64_t{9}, int64_t{10}, std::monostate{}, int64_t{12}, int64_t{13}, int64_t{14}});
    const auto rows = nlohmann::json::parse(TableText(t, {1, 0}, TableTextFormat::Json));
    Check(rows.size() == 2 && rows[0].size() == 7 && rows[1].size() == 7, "all JSON columns survive");
    Check(rows[1]["column 1 (2)"] == 1 && rows[1]["column 1"] == 2 && rows[1]["column 7"] == 7,
          "blank names respect later literal column names");
    Check(rows[1]["price"] == 3 && rows[1]["price (3)"] == 4 && rows[1]["price (2)"] == 5 &&
              rows[1]["price (4)"] == 6 && rows[0]["price (3)"].is_null() && rows[0]["price (4)"] == 13,
          "duplicate names skip reserved suffixes and keep the same keys across rows");
    Check(TableText(t, {0}, TableTextFormat::Csv) == ",column 1,price,price,price (2),price,\n1,2,3,4,5,6,7\n",
          "JSON keys leave source headers unchanged");
}
}  // namespace

int main() {
    CheckCellEdits();
    CheckJsonKeys();
    DataTable t;
    t.SetName("notes");
    t.SetHeaders({"id", "price", "note"});
    t.AddRow({int64_t{1}, 106.4, std::string("plain")});
    t.AddRow({int64_t{2}, 0.1, std::string("a, \"quoted\"\nline")});
    t.AddRow({int64_t{3}, std::monostate{}, std::string("tab\there")});

    const std::string csv = TableText(t, {0, 1, 2}, TableTextFormat::Csv);
    Check(csv == "id,price,note\n1,106.4,plain\n2,0.1,\"a, \"\"quoted\"\"\nline\"\n3,,tab\there\n", "CSV: " + csv);

    const std::string tsv = TableText(t, {2, 0}, TableTextFormat::Tsv, false);
    Check(tsv == "3\t\t\"tab\there\"\n1\t106.4\tplain\n", "TSV, chosen rows in order, no header: " + tsv);

    const auto json = nlohmann::json::parse(TableText(t, {1, 2}, TableTextFormat::Json));
    Check(json.size() == 2 && json[0]["id"] == 2 && json[0]["price"] == 0.1, "JSON numbers stay numbers");
    Check(json[0]["note"] == "a, \"quoted\"\nline", "JSON text is escaped and comes back whole");
    Check(json[1]["price"].is_null(), "an empty cell is null in JSON");

    const auto subset = TableRows(t, {2, 0});
    Check(subset->GetRowCount() == 2 && subset->GetHeaders() == t.GetHeaders(), "subset: rows and columns");
    Check(std::get<int64_t>(subset->GetCell(0, 0)) == 3 && std::get<int64_t>(subset->GetCell(1, 0)) == 1,
          "subset keeps the given order");

    std::cout << "table text export: CSV / TSV quoting, exact numbers, empty cells, JSON, row subsets. OK\n";
    return 0;
}
