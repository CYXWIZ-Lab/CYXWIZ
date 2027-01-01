#include "table_package.h"

#include "../gui/graph_file.h"
#include "combine_predictions.h"
#include "csv_ingestion_options.h"
#include "csv_records.h"
#include "data_input_formats.h"
#include "data_parts.h"
#include "data_registry.h"
#include "data_studio_publish.h"
#include "dataset_lineage.h"
#include "fitted_model_step.h"
#include "fitted_state_link.h"
#include "fitted_state_path.h"
#include "graph_document.h"
#include "graph_run_identity.h"
#include "loss_node_types.h"
#include "node_executors/model_artifact_json_io.h"
#include "node_executors/part_scores.h"
#include "node_executors/tree_classification_utils.h"
#include "parameter_visibility.h"
#include "path_text.h"
#include "pipeline_runtime_capabilities.h"
#include "pipeline_type_names.h"
#include "process_id.h"
#include "project_data_path.h"
#include "scratch_folder.h"
#include "sha256_digest.h"
#include "split_partitioning.h"
#include "sql_step_contract.h"
#include "sql_transform.h"
#include "table_match.h"
#include "training_input_graph.h"
#include "training_input_preparation.h"
#include "user_folders.h"

#include <arrow/api.h>
#include <duckdb.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>

namespace cyxwiz {

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using namespace training_input;

// The versions the package's results are compared with the Engine's on
// (oracle-cpu.yml installs the same). DuckDB's is the linked library's.
// PyArrow 21.0.0 is not usable: on Windows its fill_null writes the fill value
// into another row than the missing one (measured: 63 of 720 arrays wrong);
// 22.0.0 does not. The package's program checks the installed one as it starts.
constexpr const char* kPyArrowVersion = "22.0.0";
constexpr const char* kNumpyVersion = "2.2.6";

std::string Quoted(const std::string& name) { return "'" + name + "'"; }

// "'Clean' (SQL Query)".
std::string Named(const gui::MLNode& node) { return Quoted(node.name) + " (" + FittingNodeKind(node.type) + ")"; }

std::string Joined(const std::vector<std::string>& words, const char* separator = ", ") {
    std::string text;
    for (const auto& word : words) text += (text.empty() ? "" : separator) + word;
    return text;
}

const std::string* Setting(const gui::MLNode& node, const char* key) {
    const auto it = node.parameters.find(key);
    return it == node.parameters.end() ? nullptr : &it->second;
}

std::string Word(const gui::MLNode& node, const char* key) {
    const std::string* value = Setting(node, key);
    return value ? ToLowerAscii(TrimAscii(*value)) : std::string();
}

const PackageStepRule* RuleOf(gui::NodeType type) {
    for (const auto& rule : PackageStepRules())
        if (rule.type == type) return &rule;
    return nullptr;
}

std::string KindOf(gui::NodeType type) {
    const PackageStepRule* rule = RuleOf(type);
    return rule ? rule->kind : "";
}

// Whether the step learns from the Train rows, so it must see the rows' marks:
// values it is given, or fills in as they are typed, are learned from none.
bool Learns(const gui::MLNode& node) {
    if (!PipelineStepLearnsFromTrainRows(node.type) || IsTransformOnly(node.parameters)) return false;
    return node.type != gui::NodeType::FillMissingValues || Word(node, "strategy") != "constant";
}

// ---- The text of a query ------------------------------------------------------

bool IsNameCharacter(char c) {
    const auto byte = static_cast<unsigned char>(c);
    return byte >= 0x80 || std::isalnum(byte) != 0 || c == '_';
}

struct CodeWord {
    size_t at = 0;
    std::string text;
};

// `sql` with what is no code (quoted text and names, comments) as spaces:
// every other character keeps its place. `names` gets the quoted names, each
// at its first letter.
std::string CodeOf(const std::string& sql, std::vector<CodeWord>* names = nullptr) {
    std::string code = sql;
    const size_t n = sql.size();
    size_t i = 0;
    while (i < n) {
        const char c = sql[i];
        size_t end = i;
        if (c == '\'' || c == '"') {
            // Only E'...' reads a backslash as an escape.
            const bool escapes = c == '\'' && i > 0 && (sql[i - 1] == 'e' || sql[i - 1] == 'E') &&
                                 (i == 1 || !IsNameCharacter(sql[i - 2]));
            end = i + 1;
            while (end < n) {
                if (escapes && sql[end] == '\\') {
                    end += 2;
                } else if (sql[end] != c) {
                    ++end;
                } else if (end + 1 < n && sql[end + 1] == c) {
                    end += 2;  // a doubled quote is one of the text
                } else {
                    break;
                }
            }
            ++end;
        } else if (sql.compare(i, 2, "--") == 0) {
            end = sql.find('\n', i);
        } else if (sql.compare(i, 2, "/*") == 0) {
            int depth = 0;  // comments nest
            do {
                const bool opens = sql.compare(end, 2, "/*") == 0;
                const bool closes = !opens && sql.compare(end, 2, "*/") == 0;
                depth += opens ? 1 : closes ? -1 : 0;
                end += opens || closes ? 2 : 1;
            } while (depth > 0 && end < n);
        } else if (c == '$' && (i == 0 || !IsNameCharacter(sql[i - 1]))) {
            size_t close = i + 1;
            while (close < n && IsNameCharacter(sql[close])) ++close;
            if (close < n && sql[close] == '$') {  // $$text$$ or $tag$text$tag$
                const std::string tag = sql.substr(i, close - i + 1);
                const size_t last = sql.find(tag, close + 1);
                end = last == std::string::npos ? n : last + tag.size();
            }
        }
        end = std::min(end, n);
        if (end == i) {
            ++i;
            continue;
        }
        if (names && c == '"' && end - i >= 2) names->push_back({i + 1, sql.substr(i + 1, end - i - 2)});
        code.replace(i, end - i, end - i, ' ');
        i = end;
    }
    return code;
}

std::vector<CodeWord> WordsOf(const std::string& code) {
    std::vector<CodeWord> words;
    for (size_t i = 0; i < code.size();) {
        if (!IsNameCharacter(code[i])) {
            ++i;
            continue;
        }
        size_t end = i;
        while (end < code.size() && IsNameCharacter(code[end])) ++end;
        words.push_back({i, code.substr(i, end - i)});
        i = end;
    }
    return words;
}

// The words and signs of a query in small letters, a quoted name in its quotes.
std::vector<std::string> TokensOf(const std::string& sql) {
    std::vector<CodeWord> names;
    const std::string code = CodeOf(sql, &names);
    std::vector<std::string> tokens;
    auto name = names.begin();
    for (size_t i = 0; i < code.size();) {
        if (name != names.end() && name->at == i + 1) {
            tokens.push_back('"' + ToLowerAscii(name->text) + '"');
            i += name->text.size() + 2;
            ++name;
            continue;
        }
        size_t end = i + 1;
        if (IsNameCharacter(code[i])) {
            while (end < code.size() && IsNameCharacter(code[end])) ++end;
            tokens.push_back(ToLowerAscii(code.substr(i, end - i)));
        } else if (!std::isspace(static_cast<unsigned char>(code[i]))) {
            tokens.emplace_back(1, code[i]);
        }
        i = end;
    }
    return tokens;
}

// The words after which a list of a query (its columns, its tables) is over.
bool BeginsAClause(const std::string& token) {
    static const std::set<std::string> words = {"from",   "where", "group",     "having", "order",  "limit",
                                                "offset", "union", "intersect", "except", "window", "qualify"};
    return words.count(token) > 0;
}

// What stands at the start of a text of SQL: a query, a list of select items
// or an expression.
enum class SqlText { Query, SelectItems, Expression };

// Whether SQL does more with the rows' marks than hand them on. New rows all
// have one mark, so what it decides by them is another answer there. The marks
// may be a column of a select list, or one the rows are grouped or divided by
// (GROUP BY, PARTITION BY, DISTINCT ON); they may be left out by EXCLUDE, and
// an item that becomes the marks' column again (... AS __partition__) may use
// them freely. An ORDER BY can pick rows by them (LIMIT, a window).
bool DecidesByMarks(const std::string& sql, SqlText begins) {
    const std::string marks = kSplitPartitionColumn, quoted_marks = '"' + marks + '"';
    const std::vector<std::string> tokens = TokensOf(sql);
    const auto is_marks = [&](size_t i) { return tokens[i] == marks || tokens[i] == quoted_marks; };

    // One for each open bracket: the list it is in, and where that list's item
    // begins. `uses`: the marks no item has cleared.
    enum class List { None, Select, Groups, Exclude };
    struct Level {
        List list = List::None;
        size_t item = 0;
        bool distinct_on = false;
    };
    std::vector<Level> levels(1);
    if (begins == SqlText::SelectItems) levels.back().list = List::Select;
    std::vector<size_t> uses;
    const auto end_item = [&](size_t end) {
        Level& level = levels.back();
        const size_t begin = std::exchange(level.item, end + 1);
        if (end <= begin || !is_marks(end - 1)) return;
        size_t name = end - 1;  // with the table it is of: t.__partition__
        while (name >= begin + 2 && tokens[name - 1] == ".") name -= 2;
        const bool alone = name == begin && level.list != List::None;
        const bool named = level.list == List::Select && end - begin > 2 && tokens[end - 2] == "as";
        if (alone || named) uses.erase(std::lower_bound(uses.begin(), uses.end(), begin), uses.end());
    };
    for (size_t i = 0; i < tokens.size(); ++i) {
        const std::string& token = tokens[i];
        const std::string before = i > 0 ? tokens[i - 1] : std::string();
        if (is_marks(i)) {
            if (levels.back().list != List::Exclude && before != "exclude") uses.push_back(i);
        } else if (token == "(" || token == "[" || token == "{") {
            Level inner;
            inner.item = i + 1;
            inner.distinct_on = before == "on" && i > 1 && tokens[i - 2] == "distinct";
            inner.list = before == "exclude" ? List::Exclude : inner.distinct_on ? List::Groups : List::None;
            levels.push_back(inner);
        } else if (token == ")" || token == "]" || token == "}") {
            end_item(i);
            const bool distinct_on = levels.back().distinct_on;
            if (levels.size() > 1) levels.pop_back();
            if (distinct_on) levels.back().item = i + 1;  // the select list begins after it
        } else if (token == ",") {
            end_item(i);
        } else if (token == "select" || token == "by") {
            end_item(i);
            levels.back().list = token == "select" ? List::Select : before == "order" ? List::None : List::Groups;
        } else if (BeginsAClause(token) && !(token == "from" && before == "distinct") &&  // IS DISTINCT FROM
                   !(token == "group" && before == "within")) {                           // WITHIN GROUP (...)
            end_item(i);
            levels.back().list = List::None;
        } else if ((token == "distinct" || token == "all") && before == "select") {
            levels.back().item = i + 1;
        }
    }
    end_item(tokens.size());
    return !uses.empty();
}

// A NATURAL join is on every column two tables share, and names none of them.
bool JoinsNaturally(const std::vector<std::string>& tokens) {
    static const std::set<std::string> joins = {"join", "inner", "left", "right", "full", "semi", "anti"};
    for (size_t i = 0; i + 1 < tokens.size(); ++i)
        if (tokens[i] == "natural" && joins.count(tokens[i + 1])) return true;
    return false;
}

// The place of each bracket's other one; the number of tokens for every word.
std::vector<size_t> BracketPairs(const std::vector<std::string>& tokens) {
    std::vector<size_t> other(tokens.size(), tokens.size());
    std::vector<size_t> open;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == "(" || tokens[i] == "[" || tokens[i] == "{") {
            open.push_back(i);
        } else if ((tokens[i] == ")" || tokens[i] == "]" || tokens[i] == "}") && !open.empty()) {
            other[i] = open.back();
            other[open.back()] = i;
            open.pop_back();
        }
    }
    return other;
}

// Whether a query names a table's columns by their place, in a list after its
// alias: FROM input t(a, b), (SELECT ...) AS t(a, b), WITH t(a, b) AS (...).
// The marks go by another name then, which DecidesByMarks does not know. A
// list that names what VALUES or a function made is none of these.
bool NamesColumnsByPlace(const std::vector<std::string>& tokens) {
    const std::vector<size_t> other = BracketPairs(tokens);
    // "" past the end, and before the first one, whose place wraps round.
    const auto at = [&](size_t i) { return i < tokens.size() ? tokens[i] : std::string(); };
    const auto is_name = [&](size_t i) {
        const std::string token = at(i);
        return !token.empty() && (token.front() == '"' || IsNameCharacter(token.front()));
    };
    // A table of a FROM stands after these.
    const auto leads_to_table = [&](size_t i) {
        static const std::set<std::string> words = {"from", "join", "lateral", ",", "("};
        return words.count(at(i)) > 0;
    };
    // The bracket is of a function that stands where a table does: range(5).
    const auto calls = [&](size_t open) {
        return is_name(open - 1) && !leads_to_table(open - 1) && (leads_to_table(open - 2) || at(open - 2) == ".");
    };
    const auto only_values = [&](size_t open) {
        if (at(open + 1) != "values") return false;
        for (size_t i = open; i < other[open]; ++i)
            if (tokens[i] == "union" || tokens[i] == "intersect" || tokens[i] == "except") return false;
        return true;
    };
    // The brackets of the rows VALUES lists, in order; the last place is for a
    // bracket without its other one.
    std::vector<bool> is_row(tokens.size() + 1);
    // Whether what ends at `end` has a table's columns.
    const auto is_table = [&](size_t end) {
        if (at(end) != ")") return true;
        const size_t open = other[end];
        return !is_row[open] && !only_values(open) && !calls(open);
    };

    // One for each open bracket, by what is read there: the tables of a FROM,
    // what they are joined on, a call with a FROM of its own (EXTRACT(year
    // FROM ...)), or anything else.
    enum class Part { Other, Tables, Condition, Call };
    static const std::set<std::string> with_from = {"extract", "substring", "trim", "overlay"};
    static const std::set<std::string> no_alias = {"pivot", "unpivot", "nulls"};  // UNPIVOT INCLUDE NULLS (...)
    std::vector<Part> parts = {Part::Other};
    for (size_t i = 0; i < tokens.size(); ++i) {
        const std::string& token = tokens[i];
        const std::string before = at(i - 1);
        Part& part = parts.back();
        if (token == "(" || token == "[" || token == "{") {
            Part inner = with_from.count(before) ? Part::Call : Part::Other;
            is_row[i] = token == "(" && (before == "values" || (before == "," && at(i - 2) == ")" && is_row[other[i - 2]]));
            if (token == "(" && part == Part::Tables && !is_row[i]) {
                if (leads_to_table(i - 1)) {
                    inner = Part::Tables;  // a join in brackets, or a query, which its SELECT tells
                } else if (is_name(i - 1) && !calls(i) && !no_alias.count(before)) {
                    // An alias in single quotes is no token: AS 't'(a, b).
                    size_t named = before != "as" && at(i - 2) == "as" ? i - 3 : i - 2;
                    if (at(named) == "ordinality" && at(named - 1) == "with") named -= 2;  // range(5) WITH ORDINALITY
                    if (is_table(named)) return true;
                }
            }
            parts.push_back(inner);
        } else if (token == ")" || token == "]" || token == "}") {
            if (parts.size() > 1) parts.pop_back();
            if (token != ")" || parts.back() != Part::Other) continue;
            // A list after the name of a WITH: t(a, b) AS (...), or
            // t(a, b) USING KEY (a) AS (...), whose second bracket is no list.
            if (at(i + 1) == "using" && at(i + 2) == "key") return true;
            const bool is_key = at(other[i] - 1) == "key" && at(other[i] - 2) == "using";
            size_t body = i + 2;
            if (at(body) == "not") ++body;
            if (at(body) == "materialized") ++body;
            if (at(i + 1) == "as" && !is_key && at(body) == "(" && !only_values(body)) return true;
        } else if (part == Part::Call || before == ".") {
            continue;
        } else if (token == "from" ? before != "distinct" : token == "join") {  // not IS DISTINCT FROM
            part = Part::Tables;
        } else if (token == "select" || (token == "with" && before == "(") || (token != "from" && BeginsAClause(token))) {
            part = Part::Other;
        } else if (part == Part::Tables && (token == "on" || token == "using")) {
            part = Part::Condition;
        } else if (part == Part::Condition && token == ",") {
            part = Part::Tables;
        }
    }
    return false;
}

// EXCEPT and INTERSECT compare the rows of two queries, every column of them.
// A query comes after them; after a star the word would be a list of columns
// to leave out, which this DuckDB only takes as EXCLUDE.
bool ComparesWholeRows(const std::vector<std::string>& tokens) {
    static const std::set<std::string> queries = {"select", "from",        "values",       "table",  "with",
                                                  "pivot",  "pivot_wider", "pivot_longer", "unpivot"};
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] != "except" && tokens[i] != "intersect") continue;
        size_t next = i + 1;
        if (next < tokens.size() && (tokens[next] == "all" || tokens[next] == "distinct")) ++next;
        while (next < tokens.size() && tokens[next] == "(") ++next;
        if (next < tokens.size() && queries.count(tokens[next])) return true;
    }
    return false;
}

// Whether a query calls one of `functions`.
bool CallsOneOf(const std::vector<std::string>& tokens, const std::set<std::string>& functions) {
    for (size_t i = 0; i + 1 < tokens.size(); ++i)
        if (functions.count(tokens[i]) && tokens[i + 1] == "(") return true;
    return false;
}

// COLUMNS('regular expression'), COLUMNS(* EXCLUDE (id)), l.COLUMNS([...]).
bool TakesColumnsByPattern(const std::vector<std::string>& tokens) { return CallsOneOf(tokens, {"columns"}); }

// query('SELECT ...') and query_table('input') read what a text names, which
// is no code here.
bool ReadsWhatATextNames(const std::vector<std::string>& tokens) {
    return CallsOneOf(tokens, {"query", "\"query\"", "query_table", "\"query_table\""});
}

// #11 is the eleventh column of the tables of the FROM.
bool TakesAColumnByPlace(const std::vector<std::string>& tokens) {
    for (size_t i = 0; i + 1 < tokens.size(); ++i)
        if (tokens[i] == "#" && std::isdigit(static_cast<unsigned char>(tokens[i + 1].front()))) return true;
    return false;
}

// The functions of the linked DuckDB that make one value from several rows.
const std::set<std::string>& AggregateFunctions() {
    static const std::set<std::string> functions = [] {
        SqlTransform query;
        query.AllowAnyTypes();
        const auto read = query.Run("SELECT DISTINCT function_name FROM duckdb_functions() WHERE function_type = 'aggregate'", {});
        if (!read.ok) throw std::runtime_error(read.error);
        // DuckDB writes these as macros over its aggregates.
        std::set<std::string> names = {"geomean", "geometric_mean", "wavg", "weighted_avg"};
        for (int64_t row = 0; row < read.table->num_rows(); ++row)
            if (const auto name = read.table->column(0)->GetScalar(row); name.ok()) names.insert((*name)->ToString());
        return names;
    }();
    return functions;
}

// Whether a query's answer for a row depends on the rows beside it: it sums or
// groups them, or looks at them in a window.
bool WorksOverSeveralRows(const std::string& sql) {
    const std::vector<std::string> tokens = TokensOf(sql);
    for (size_t i = 0; i + 1 < tokens.size(); ++i) {
        if (tokens[i] == ")" && tokens[i + 1] == "over") return true;
        if (tokens[i] == "group" && tokens[i + 1] == "by") return true;
        if (tokens[i + 1] == "(" && AggregateFunctions().count(tokens[i])) return true;
    }
    return false;
}

// The query with table `from` named `to`, whether it is written in quotes or
// not.
std::string WithTableNamed(const std::string& sql, const std::string& from, const std::string& to) {
    std::vector<CodeWord> words;
    for (CodeWord& word : WordsOf(CodeOf(sql, &words))) words.push_back(std::move(word));
    std::sort(words.begin(), words.end(), [](const CodeWord& a, const CodeWord& b) { return a.at < b.at; });
    std::string out;
    size_t copied = 0;
    for (const CodeWord& word : words) {
        if (word.text != from) continue;
        out.append(sql, copied, word.at - copied);
        out += to;
        copied = word.at + from.size();
    }
    return out.append(sql, copied, std::string::npos);
}

// The call that opens at `open` has one argument.
bool OneArgument(const std::string& code, size_t open) {
    int depth = 0;
    for (size_t i = open; i < code.size(); ++i) {
        const char c = code[i];
        if (c == '(' || c == '[' || c == '{') ++depth;
        else if ((c == ')' || c == ']' || c == '}') && --depth == 0) return true;
        else if (c == ',' && depth == 1) return false;
    }
    return true;
}

// The part of a query whose answer is another one at each run (the time,
// chance), as the refusal names it; "" when there is none.
std::string ChangingPart(const std::string& sql) {
    static const std::set<std::string> calls = {
        "random", "setseed", "uuid", "gen_random_uuid", "uuidv4", "uuidv7", "reservoir_quantile", "now", "today",
        "get_current_timestamp", "get_current_time", "current_localtime", "current_localtimestamp", "transaction_timestamp",
        "txid_current", "nextval", "currval"};
    static const std::set<std::string> values = {"current_date", "current_time", "current_timestamp", "localtime",
                                                 "localtimestamp"};
    constexpr const char* kSpaces = " \t\r\n";
    const std::string code = CodeOf(sql);
    const std::vector<CodeWord> words = WordsOf(code);
    for (size_t i = 0; i < words.size(); ++i) {
        const std::string word = ToLowerAscii(words[i].text);
        const size_t next = code.find_first_not_of(kSpaces, words[i].at + word.size());
        const bool called = next != std::string::npos && code[next] == '(';
        if (called && calls.count(word)) return word + "()";
        // The age up to today; with two times it is the time between them.
        if (called && word == "age" && OneArgument(code, next)) return "age() of one time";
        const size_t before = words[i].at == 0 ? std::string::npos : code.find_last_not_of(kSpaces, words[i].at - 1);
        const bool a_column = before != std::string::npos && code[before] == '.';
        if (!a_column && values.count(word)) return word;
        if (word == "tablesample") return "TABLESAMPLE";
        // Not a join's USING (sample), whose column has that name.
        if (word == "using" && !called && i + 1 < words.size() && ToLowerAscii(words[i + 1].text) == "sample")
            return "USING SAMPLE";
    }
    return "";
}

// ---- The Data Inputs ------------------------------------------------------------

// The file a Data Input reads and how, by the rules of the pipeline's run
// (PipelineExecutor::ExecuteDataInput).
struct SourceFile {
    std::string path;
    std::string format;          // "csv", "parquet", ...
    bool auto_detected = false;  // the node names no format
    long long row_limit = 0;     // above 0: the first rows of a CSV or TSV file it reads, and no more (max_rows)
    std::string sha256;          // "" until it is asked for
};

bool ReadSourceFile(const gui::MLNode& source, const std::string& project_root, SourceFile& file, std::string& error) {
    if (!ResolveDataInputFormatAliases(source.parameters, file.format, error)) return false;
    const std::string* path = Setting(source, "file_path");
    file.path = path ? ResolveProjectDataPath(*path, project_root) : std::string();
    file.auto_detected = file.format == "auto";
    file.format = data_input::ResolveFormat(file.format, file.path);
    return true;
}

bool IsDelimited(const SourceFile& file) { return file.format == "csv" || file.format == "tsv"; }

// Why new rows for this Data Input cannot be read, "" when they can: then
// `file` is the one it reads.
std::string SourceRefusal(const gui::MLNode& source, const std::string& project_root, SourceFile& file) {
    if (const std::string kind = Word(source, "file_category"); !kind.empty() && kind != "tabular")
        return "it reads '" + kind + "' data, and a package reads tables";
    if (const std::string from = Word(source, "source_type"); !from.empty() && from != "file")
        return "it reads from '" + from + "', and a package reads files";
    if (std::string error; !ReadSourceFile(source, project_root, file, error)) return error;
    if (file.path.empty()) return "it names no file";
    if (file.format == "auto") return "its file's name does not say how it is read: choose CSV, TSV or Parquet as its format";
    if (!IsDelimited(file) && file.format != "parquet")
        return "its file is read as '" + file.format + "', and a package reads CSV, TSV and Parquet files";
    int skipped = 0;
    if (std::string error; IsDelimited(file) &&
                           (!ParseIntParam(source.parameters, "skip_rows", skipped, source.name, error) || skipped < 0))
        return "it skips " + Quoted(*Setting(source, "skip_rows")) + " rows at the start of its file (skip_rows), and that "
               "must be a whole number from 0 up";
    const std::string* limit = IsDelimited(file) ? Setting(source, "max_rows") : nullptr;
    if (limit && !limit->empty() && !csv::ParseInt(*limit, file.row_limit))
        return "it reads " + Quoted(*limit) + " rows of its file at most (max_rows), and that must be a whole number, 0 for "
               "every row";
    return "";
}

// How a CSV file of new rows is read: as the training file was, or with the
// defaults when that one was a Parquet file.
json CsvSettings(const gui::MLNode& source, const SourceFile& file) {
    const auto given = [&](const char* key) -> const std::string* {
        const std::string* value = IsDelimited(file) ? Setting(source, key) : nullptr;
        return value && !value->empty() ? value : nullptr;
    };
    const std::string* delimiter = given("delimiter");
    const std::string* skip_rows = given("skip_rows");
    const std::string* decimal = given("decimal_point");
    const bool unset_header = !given("has_header");
    const char decimal_point = decimal ? decimal->front() : '.';
    const char quote = QuoteCharFromParameter(IsDelimited(file) ? Setting(source, "quote_char") : nullptr);
    // An empty list is a choice: the words Arrow knows are missing, no other.
    const std::string* missing = IsDelimited(file) ? Setting(source, "missing_value_tokens") : nullptr;
    const auto convert = MakeTabularCsvConvertOptions(
        missing ? ParseMissingValueTokens(*missing) : DefaultTabularMissingValueTokens(), decimal_point, ColumnsAsWritten(source.parameters));

    json settings;
    settings["delimiter"] = std::string(1, delimiter ? delimiter->front() : file.format == "tsv" ? '\t' : ',');
    settings["quote"] = quote == '\0' ? std::string() : std::string(1, quote);
    settings["header"] = unset_header ? !IsDelimited(file) || file.auto_detected : Word(source, "has_header") == "true";
    settings["decimal"] = std::string(1, decimal_point);
    settings["skip_rows"] = skip_rows ? std::stoi(*skip_rows) : 0;
    settings["missing"] = convert.null_values;
    if (!convert.as_written.empty()) {
        settings["as_written"] = convert.as_written;
        settings["missing_as_written"] = convert.own_missing;
    }
    return settings;
}

// ---- The tables --------------------------------------------------------------------

bool IsMarked(const arrow::Table& table) { return table.schema()->GetFieldIndex(kSplitPartitionColumn) >= 0; }

// The package's programs hold a column of this type as the Engine does.
bool CanCarry(const arrow::DataType& type) {
    switch (type.id()) {
        case arrow::Type::NA:
        case arrow::Type::BOOL:
        case arrow::Type::INT8:
        case arrow::Type::INT16:
        case arrow::Type::INT32:
        case arrow::Type::INT64:
        case arrow::Type::UINT8:
        case arrow::Type::UINT16:
        case arrow::Type::UINT32:
        case arrow::Type::UINT64:
        case arrow::Type::FLOAT:
        case arrow::Type::DOUBLE:
        case arrow::Type::STRING:
        case arrow::Type::LARGE_STRING:
        case arrow::Type::DATE32:
        case arrow::Type::TIME32:
        case arrow::Type::TIME64:
            return true;
        case arrow::Type::TIMESTAMP:
            return static_cast<const arrow::TimestampType&>(type).timezone().empty();
        default:
            return false;
    }
}

// [[name, type], ...]; `marks_too`: with the marks' column.
json ColumnsOf(const arrow::Table& table, bool marks_too) {
    json columns = json::array();
    for (const auto& field : table.schema()->fields())
        if (marks_too || field->name() != kSplitPartitionColumn)
            columns.push_back(json::array({field->name(), field->type()->ToString()}));
    return columns;
}

// The names the queries read the table's columns by, when DuckDB renames some
// (a join's two "id" become "id" and "id_1"); empty when it keeps them all.
std::vector<std::string> NamesInQueries(const std::shared_ptr<arrow::Table>& table) {
    std::set<std::string> seen;
    bool repeats = false;
    for (const auto& name : table->ColumnNames()) repeats = !seen.insert(ToLowerAscii(name)).second || repeats;
    if (!repeats) return {};
    SqlTransform first_row;
    first_row.AllowAnyTypes();
    const auto read = first_row.Run(std::string("SELECT * FROM ") + kSqlDefaultInputAlias,
                                    {SqlTransformInput{kSqlDefaultInputAlias, table->Slice(0, 1)}});
    if (!read.ok) throw std::runtime_error(read.error);
    return read.table->ColumnNames();
}

// ---- The chain ------------------------------------------------------------------------

// The Data Inputs and the steps the last table is made from, each one after
// those it reads. Steps are taken in the order of the inputs' pins, not in the
// order they happened to finish, so the same graph gives the same plan.
class Chain {
public:
    Chain(const GraphDocument& graph, const StepRunCapture& run) : graph_(graph) {
        for (const auto& step : run.steps) ran_.emplace(step.node, &step);
    }

    // The step whose table the Data Split is given; -1 when `refusals` say why
    // there is none.
    int Walk(int feeder, std::vector<std::string>& refusals) {
        const int last = Handed(feeder, 0, feeder, refusals);
        if (last >= 0) Visit(last, refusals);
        return last;
    }

    const std::vector<int>& Sources() const { return sources_; }
    const std::vector<int>& Steps() const { return steps_; }
    const gui::MLNode& Node(int id) const { return *FindNode(graph_.nodes, id); }
    const CapturedStep& Ran(int id) const { return *ran_.at(id); }
    // What a step reads: the table's name in its query ("" for a model step)
    // and the step or the Data Input that made it.
    const std::vector<std::pair<std::string, int>>& InputsOf(int step) const {
        static const std::vector<std::pair<std::string, int>> none;
        const auto it = inputs_.find(step);
        return it == inputs_.end() ? none : it->second;
    }
    bool Holds(int id) const { return visited_.count(id) > 0; }

    // The step that left out the marks `id`'s table lacks: the first one with
    // a marked input.
    int LostMarksAt(int id) const {
        const auto& inputs = InputsOf(id);
        for (const auto& [name, from] : inputs)
            if (IsMarked(*Ran(from).table)) return id;
        return inputs.empty() ? id : LostMarksAt(inputs.front().second);
    }

private:
    // The step whose table output `pin` of `id` is: a step the package leaves
    // out hands on the one it is given.
    int Handed(int id, int pin, int reader, std::vector<std::string>& refusals) const {
        for (size_t turn = 0; turn <= graph_.nodes.size(); ++turn) {
            const gui::MLNode& node = Node(id);
            if (pin > 0) {
                const std::string output = static_cast<size_t>(pin) < node.outputs.size()
                    ? node.outputs[static_cast<size_t>(pin)].name : std::to_string(pin);
                refusals.push_back(Named(Node(reader)) + " reads the " + output + " output of " + Quoted(node.name) +
                                   ", and a package hands on each step's rows only");
                return -1;
            }
            if (IsSource(node) || KindOf(node.type) != "skip") return id;
            const auto fed = FedBy(node);
            if (!fed) break;
            std::tie(id, pin) = *fed;
        }
        refusals.push_back(Named(Node(id)) + " is given no table");
        return -1;
    }

    // What the node's first input is wired to: a node and its output's place.
    std::optional<std::pair<int, int>> FedBy(const gui::MLNode& node) const {
        for (const auto& link : graph_.links) {
            if (link.to_node != node.id || PinIndex(node.inputs, link.to_pin) != 0) continue;
            if (const gui::MLNode* from = FindNode(graph_.nodes, link.from_node))
                return std::pair(from->id, PinIndex(from->outputs, link.from_pin));
        }
        return std::nullopt;
    }

    void Visit(int id, std::vector<std::string>& refusals) {
        if (!visited_.insert(id).second) return;
        const gui::MLNode& node = Node(id);
        if (IsSource(node)) {
            sources_.push_back(id);
            return;
        }
        std::vector<CapturedStep::SqlInput> reads = Ran(id).sql_inputs;
        if (KindOf(node.type) != "sql")
            if (const auto fed = FedBy(node)) reads = {{"", fed->first, fed->second}};
        for (const auto& read : reads) {
            const int from = Handed(read.node, read.pin, id, refusals);
            if (from < 0) continue;
            Visit(from, refusals);
            inputs_[id].emplace_back(read.name, from);
        }
        steps_.push_back(id);
    }

    const GraphDocument& graph_;
    std::map<int, const CapturedStep*> ran_;
    std::set<int> visited_;
    std::vector<int> sources_, steps_;
    std::map<int, std::vector<std::pair<std::string, int>>> inputs_;
};

// ---- The graphs ---------------------------------------------------------------------------

struct PackageGraph;

// A table the package makes or reads already, for a Data Input that needs no
// file of new rows: the one `graph` hands on, or what its Data Input `input`
// reads.
struct HeldTable {
    const PackageGraph* graph = nullptr;
    std::optional<int> input;
};

// A graph whose steps go into the package: the one that is exported, or an
// earlier one that wrote a file a Data Input reads.
struct PackageGraph {
    GraphDocument graph;
    fs::path file;             // its .cyxgraph file
    std::string project_root;  // where its relative data paths start
    std::string prefix;        // of its steps' ids in the plan: "", "g1." for an earlier one
    int feeder = -1;           // the node whose table it hands on
    int last = -1;             // the step that table is from, once it ran
    std::map<int, SourceFile> files;  // what its Data Inputs read, by their ids
    std::map<int, HeldTable> held;    // the Data Inputs that need no file of new rows
    StepRunCapture run;
    std::optional<Chain> chain;
    std::map<int, std::vector<std::string>> features;  // what its model steps read, by their ids and as their files name them

    // An earlier graph's:
    std::string wrote;       // the file a later graph reads
    DatasetLineage lineage;  // how it was written
    bool same_order = true;  // its steps give the file's rows in the file's order
};

std::string FileName(const std::string& path) { return Quoted(PathText(PathFromText(path).filename())); }

std::string GraphName(const PackageGraph& from) { return Quoted(PathText(from.file.filename())); }

// " of 'prepare.cyxgraph'" after a step of an earlier graph.
std::string Of(const PackageGraph& from) { return from.prefix.empty() ? std::string() : " of " + GraphName(from); }

// A step's id in the plan: the graph's node id, after the prefix of an earlier
// graph ("n3", "g1.n3").
std::string PlanId(const PackageGraph& from, int node) { return from.prefix + "n" + std::to_string(node); }

// The loader refuses a graph with subgraphs and advises to expand them, which
// does not help here: the Engine saves an expanded one as a subgraph too.
constexpr const char* kNoSubgraphs =
    "the graph has a subgraph or a Preparation Recipe, and a package does not take graphs with those yet, collapsed or "
    "expanded: the steps must stand in the graph itself";

bool HoldsSubgraphs(const fs::path& graph) {
    std::ifstream in(graph, std::ios::binary);
    return HasSubgraphs(json::parse(in, nullptr, /*allow_exceptions=*/false));
}

// Relative data paths are looked up from this graph's folder while it stands.
class SearchFrom {
public:
    explicit SearchFrom(const fs::path& graph) : before_(GraphDataSearchDirectory()) {
        SetGraphDataSearchDirectoryFromGraphFile(graph.string());
    }
    ~SearchFrom() { GraphDataSearchDirectory() = before_; }
    SearchFrom(const SearchFrom&) = delete;
    SearchFrom& operator=(const SearchFrom&) = delete;

private:
    std::string before_;
};

// The settings of a step the package holds as a query that a person wrote SQL
// in.
std::vector<std::pair<const std::string*, SqlText>> WrittenSql(const gui::MLNode& node) {
    const std::pair<const char*, SqlText> settings[] = {{kSqlQueryParameter, SqlText::Query},
                                                        {"condition", SqlText::Expression},
                                                        {"formula", SqlText::Expression},
                                                        {"aggregations", SqlText::SelectItems}};
    std::vector<std::pair<const std::string*, SqlText>> written;
    for (const auto& [key, begins] : settings)
        if (const std::string* sql = Setting(node, key)) written.emplace_back(sql, begins);
    return written;
}

// Why the steps `from` hands its table on from cannot go into a package, as far
// as it shows before anything runs. Finds the files its Data Inputs read.
std::vector<std::string> RefusalsOnThePath(PackageGraph& from) {
    std::vector<std::string> refusals;
    const std::set<int> path = Upstream(from.graph.links, from.feeder);
    for (const auto& node : from.graph.nodes) {
        if (!path.count(node.id)) continue;
        if (IsSource(node)) {
            SourceFile file;
            if (const std::string why = SourceRefusal(node, from.project_root, file); !why.empty())
                refusals.push_back(Named(node) + ": " + why);
            else
                from.files.emplace(node.id, std::move(file));
            continue;
        }
        const PackageStepRule* rule = RuleOf(node.type);
        if (!rule || !*rule->kind) {
            // Every step the pipeline runs has a rule (test_table_package).
            refusals.push_back(Named(node) + " cannot be exported: " +
                               (rule ? rule->reason : "the data pipeline does not run it: take it off the path to the Data Split"));
            continue;
        }
        // The step that fits them is none the package holds, so nothing here
        // would see which rows it learned from.
        if (StateInputLinked(node, from.graph.links))
            refusals.push_back(Named(node) + " takes its fitted values from another step, and a package cannot tell which "
                               "rows those were learned from: set its Mode to Fit + Transform");
        if (std::string(rule->kind) != "sql") continue;
        bool by_marks = node.type == gui::NodeType::JoinTables &&
                        (Word(node, "left_on") == kSplitPartitionColumn || Word(node, "right_on") == kSplitPartitionColumn);
        for (const auto& [sql, begins] : WrittenSql(node)) {
            if (const std::string part = ChangingPart(*sql); !part.empty())
                refusals.push_back(Named(node) + " uses " + part + ", which gives another answer at each run");
            by_marks = by_marks || DecidesByMarks(*sql, begins);
        }
        if (by_marks)
            refusals.push_back(Named(node) + " decides by " + kSplitPartitionColumn + ", the rows' Train, Validation and Test "
                               "marks: new rows are all marked as test rows, so it would give them another answer than the "
                               "Engine. Hand the marks on in the select list only, and write a value that was worked out from "
                               "the Train rows into the step, or let a step that learns it (a Missing Value, a scaler) keep it");
    }
    return refusals;
}

// ---- The graphs before the exported one -----------------------------------------------------

constexpr const char* kBeginAtTheFile = "; --stop-at-table begins at the files the exported graph reads instead";

// An earlier graph's reasons, each with the graph and the file it wrote.
void AddReasons(const PackageGraph& from, const std::vector<std::string>& reasons, std::vector<std::string>& refusals) {
    for (const auto& reason : reasons)
        refusals.push_back(GraphName(from) + ", which wrote " + FileName(from.wrote) + ": " + reason + kBeginAtTheFile);
}

// Whether two Data Inputs read one file one way, so one file of new rows serves
// both.
bool ReadAlike(const PackageGraph& a, int a_id, const PackageGraph& b, int b_id) {
    const SourceFile &a_file = a.files.at(a_id), &b_file = b.files.at(b_id);
    std::error_code ec;
    if (a_file.format != b_file.format || !fs::equivalent(PathFromText(a_file.path), PathFromText(b_file.path), ec)) return false;
    const gui::MLNode &a_node = *FindNode(a.graph.nodes, a_id), &b_node = *FindNode(b.graph.nodes, b_id);
    for (const char* key : {"selected_columns", "columns"}) {
        const std::string *a_value = Setting(a_node, key), *b_value = Setting(b_node, key);
        if ((a_value ? *a_value : std::string()) != (b_value ? *b_value : std::string())) return false;
    }
    return CsvSettings(a_node, a_file) == CsvSettings(b_node, b_file);
}

// The graphs that wrote the files the exported one reads, and the files those
// read, back to the raw ones: the lineage beside a file names the graph and the
// step it is from (PipelineExecutor::WriteExportLineage).
class EarlierGraphs {
public:
    explicit EarlierGraphs(const TablePackageRequest& request)
        : project_root_(request.project_root), stop_(request.stop_at_table) {}

    // Each one after those whose files it reads.
    const std::vector<std::unique_ptr<PackageGraph>>& All() const { return graphs_; }

    // Finds where the rows of `reader`'s Data Inputs come from: a file of new
    // rows, a Data Input of another graph that reads the same file, or an
    // earlier graph, which is followed in turn.
    void Follow(PackageGraph& reader, std::vector<std::string>& refusals) {
        std::vector<int> raw;
        for (const auto& [id, file] : reader.files) {
            if (stop_ || !HasLineage(file.path)) raw.push_back(id);
            else if (const PackageGraph* writer = WriterOf(file.path, reader.project_root, refusals))
                reader.held.emplace(id, HeldTable{writer, std::nullopt});
        }
        for (const int id : raw) {
            const std::string name = FindNode(reader.graph.nodes, id)->name;
            const auto given = inputs_.try_emplace(name, HeldTable{&reader, id});
            if (given.second) continue;
            const HeldTable& other = given.first->second;
            std::string where;
            if (other.graph != &reader) {
                if (ReadAlike(*other.graph, *other.input, reader, id)) {
                    reader.held.emplace(id, other);
                    continue;
                }
                where = ", one in " + GraphName(*other.graph) + " and one in " + GraphName(reader) +
                        ", and they do not read one file the same way";
            } else if (!reader.wrote.empty()) {
                where = " in " + GraphName(reader);
            }
            refusals.push_back("two Data Inputs are named " + Quoted(name) + where +
                               ": give each its own name, new rows are given by it");
        }
    }

private:
    static bool HasLineage(const std::string& file) {
        std::error_code ec;
        return fs::is_regular_file(PathFromText(file), ec) && fs::is_regular_file(LineagePathFor(file), ec);
    }

    // The graph that wrote `file`, followed back to raw files itself; null when
    // `refusals` say why it cannot be. `project_root`: the reader's.
    const PackageGraph* WriterOf(const std::string& file, const std::string& project_root, std::vector<std::string>& refusals) {
        const fs::path path = PathFromText(file), place = fs::canonical(path);
        const std::string name = FileName(file);
        const auto refused = [&](const std::string& why) -> const PackageGraph* {
            refusals.push_back(why + kBeginAtTheFile);
            return nullptr;
        };
        if (following_.count(place))
            return refused(name + " is made from itself, a graph reads it and writes it again, so no raw file begins the chain: "
                                  "write the result to a file of another name");
        const auto known = writers_.try_emplace(place, nullptr);
        if (!known.second) return known.first->second;

        auto made = std::make_unique<PackageGraph>();
        made->wrote = file;
        const DatasetLineage& lineage = made->lineage;
        std::string why, digest;
        if (!ReadLineage(file, made->lineage, why))
            return refused("what made " + name + " cannot be told (" + why + "): run the graph that wrote it again");
        if (lineage.graph.empty() || lineage.steps.empty())
            return refused(name + " was written by a graph that had not been saved: save that graph and run it again");
        made->file = PathFromText(ResolveProjectDataPath(lineage.graph, project_root));
        if (!Sha256File(path, digest, why)) throw std::runtime_error(why);
        if (digest != lineage.output.sha256)
            return refused(name + " was changed after " + GraphName(*made) + " wrote it: run that graph again");
        if (std::error_code ec; !fs::is_regular_file(made->file, ec))
            return refused("the graph that wrote " + name + " is not at " + Quoted(PathText(made->file)) + ": put it back there");
        if (!gui::ReadGraphFile(made->file, made->graph, why))
            return refused(GraphName(*made) + ", which wrote " + name +
                           (HoldsSubgraphs(made->file) ? std::string(": ") + kNoSubgraphs : ", cannot be read (" + why + ")"));
        const LineageStep& last = lineage.steps.back();
        const gui::MLNode* step = FindNode(made->graph.nodes, last.id);
        if (!step || PipelineTypeName(step->type) != last.type)
            return refused(GraphName(*made) + " no longer has the step " + Quoted(last.name) + " that " + name +
                           " is from: run that graph again");
        made->feeder = last.id;
        made->project_root = project_root_.empty() ? made->file.parent_path().string() : project_root_;

        const SearchFrom its_folder(made->file);
        following_.insert(place);
        std::vector<std::string> reasons = RefusalsOnThePath(*made);
        AddLearnedBySplit(*made, reasons);
        CompareInputs(*made, reasons);
        AddReasons(*made, reasons, refusals);
        Follow(*made, refusals);
        following_.erase(place);

        made->prefix = "g" + std::to_string(graphs_.size() + 1) + ".";
        graphs_.push_back(std::move(made));
        known.first->second = graphs_.back().get();
        return known.first->second;
    }

    // A run marks the rows by the graph's own Data Split, and a step that
    // learns then learned from its Train rows. The run here marks none.
    static void AddLearnedBySplit(const PackageGraph& made, std::vector<std::string>& reasons) {
        if (!TrainingSplitPolicyOf(made.graph.nodes, made.graph.links)) return;
        const std::set<int> path = Upstream(made.graph.links, made.feeder);
        for (const auto& node : made.graph.nodes)
            if (path.count(node.id) && Learns(node))
                reasons.push_back(Named(node) + " learned from the Train rows of that graph's own Data Split, and a package "
                                  "cannot tell which those were: take the Data Split out of that graph and run it again");
    }

    // The files an earlier graph reads against those it read when it wrote its
    // own.
    void CompareInputs(PackageGraph& made, std::vector<std::string>& reasons) const {
        std::map<int, std::string> digests;  // by the Data Input's id; "" for a large file, which a run does not hash
        auto read = made.lineage.inputs.begin();
        for (const auto& step : made.lineage.steps) {
            const auto path = step.parameters.find("file_path");
            if (step.type != "DataInput" || path == step.parameters.end() || path->second.empty()) continue;
            if (read == made.lineage.inputs.end()) break;
            digests[step.id] = (read++)->sha256;
        }
        for (auto& [id, file] : made.files) {
            const fs::path path = PathFromText(file.path);
            if (std::error_code ec; !fs::is_regular_file(path, ec)) {
                reasons.push_back("its file " + Quoted(PathText(path)) + " is not there: put it back");
                continue;
            }
            if (following_.count(fs::canonical(path))) continue;  // a loop, which Follow says
            if (std::string why; !Sha256File(path, file.sha256, why)) throw std::runtime_error(why);
            if (const std::string& then = digests[id]; !then.empty() && then != file.sha256)
                reasons.push_back(FileName(file.path) + ", which it reads, was changed since: run that graph again");
        }
    }

    std::string project_root_;
    bool stop_;
    std::vector<std::unique_ptr<PackageGraph>> graphs_;
    std::map<fs::path, const PackageGraph*> writers_;  // by the file; null when it is refused
    std::set<fs::path> following_;                     // the files whose graphs are being followed
    std::map<std::string, HeldTable> inputs_;          // the Data Inputs that need a file of new rows, by name
};

// The Data Inputs that read only the first rows of their file, which the
// package reads to its end. The one file of a graph that stands alone is the
// table being scored, and every row of that is wanted. Beside another file, or
// after another graph, nothing tells the rows to score from the ones they are
// looked up in: each limit is refused then.
void AddRowLimits(const PackageGraph& model, const EarlierGraphs& earlier, std::vector<std::string>& refusals) {
    const auto limits = [](const PackageGraph& from) {
        std::vector<std::string> found;
        for (const auto& [id, file] : from.files)
            if (file.row_limit > 0)
                found.push_back(Named(*FindNode(from.graph.nodes, id)) + " reads only the first " + std::to_string(file.row_limit) +
                                " rows of its file (Limit dataset rows, max_rows), and a package reads every row of the files it "
                                "is given: turn that limit off (0 is every row), or take the wanted rows with a Row Filter or an "
                                "SQL Query");
        return found;
    };
    const std::set<int> path = Upstream(model.graph.links, model.feeder);
    const bool one_input = std::count_if(model.graph.nodes.begin(), model.graph.nodes.end(), [&](const gui::MLNode& node) {
                               return IsSource(node) && path.count(node.id) > 0;
                           }) == 1;
    if (one_input && earlier.All().empty()) return;
    for (const auto& from : earlier.All()) AddReasons(*from, limits(*from), refusals);
    for (const auto& limit : limits(model)) refusals.push_back(limit + (one_input ? kBeginAtTheFile : ""));
}

// ---- What a graph must be ---------------------------------------------------------------

// Every reason the graph cannot be exported that shows before anything runs.
std::vector<std::string> RefusalsBeforeTheRun(PackageGraph& model, const std::optional<FittedModelStep>& answer,
                                              EarlierGraphs& earlier) {
    const GraphDocument& graph = model.graph;
    const auto gives_loss = [](const gui::MLNode& node) {
        return IsBuiltInLossNodeType(node.type) ||
               std::any_of(node.outputs.begin(), node.outputs.end(),
                           [](const gui::NodePin& pin) { return pin.type == gui::PinType::Loss; });
    };
    for (const auto& node : graph.nodes)
        if (gives_loss(node))
            return {"the graph trains a network (" + Named(node) + "): a table package holds data steps and the models "
                    "they fit. Export a trained network with File > Export Model"};

    std::vector<std::string> refusals;
    if (!FindTrainingSplit(graph.nodes, graph.links)) {
        const auto series = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const gui::MLNode& node) {
            return node.type == gui::NodeType::TimeSeriesWindow || node.type == gui::NodeType::TimeSeriesSplit;
        });
        refusals.push_back(series != graph.nodes.end()
            ? Named(*series) + " makes the graph a time series, which a package cannot hold"
            : std::string("the graph has no Data Split: a package holds the steps before it, fitted on its Train rows"));
    } else if (model.feeder < 0) {
        refusals.push_back("nothing is wired to the Data Split's training rows");
    } else if (!answer) {
        refusals.push_back("no model step comes before the Data Split, so the graph gives no answer to export");
    } else if (!answer->refusal.empty()) {
        refusals.push_back("the graph gives no one answer a package can hold: " + answer->refusal);
    }
    if (model.feeder < 0) return refusals;

    const std::vector<std::string> on_the_path = RefusalsOnThePath(model);
    refusals.insert(refusals.end(), on_the_path.begin(), on_the_path.end());
    earlier.Follow(model, refusals);
    AddRowLimits(model, earlier, refusals);
    return refusals;
}

// The columns of the run's tables that a package cannot hold.
std::vector<std::string> ColumnRefusals(const Chain& chain) {
    std::vector<std::string> refusals;
    for (const auto* ids : {&chain.Sources(), &chain.Steps()}) {
        for (const int id : *ids) {
            std::set<std::string> names;
            for (const auto& field : chain.Ran(id).table->schema()->fields()) {
                if (!CanCarry(*field->type()))
                    refusals.push_back("column " + Quoted(field->name()) + " of " + Named(chain.Node(id)) + " holds " +
                                       field->type()->ToString() + " values, which a package cannot hold");
                if (!names.insert(field->name()).second && IsSource(chain.Node(id)))
                    refusals.push_back(Named(chain.Node(id)) + " has two columns named " + Quoted(field->name()));
            }
        }
    }
    return refusals;
}

// The node of a model file whose split or answer is no number: JSON has no
// infinity, and the Engine writes null for one. Null when there is none.
const json* NodeWithoutNumber(const json& part) {
    if (part.is_object())
        for (const char* number : {"threshold", "value"})
            if (const auto held = part.find(number); held != part.end() && held->is_null()) return &part;
    if (part.is_structured())
        for (const auto& inner : part)
            if (const json* node = NodeWithoutNumber(inner)) return node;
    return nullptr;
}

// Reads the files of the models the steps fitted, once: the features each one
// names go into `from`, and a model whose file lost a number is refused.
std::vector<std::string> ModelRefusals(PackageGraph& from) {
    std::vector<std::string> refusals;
    for (const int id : from.chain->Steps()) {
        const gui::MLNode& step = from.chain->Node(id);
        if (const std::string kind = KindOf(step.type); kind != "cox" && kind != "trees") continue;
        const std::string& kept = from.chain->Ran(id).model_file;
        if (kept.empty()) continue;  // StepOf says so, after every other reason
        json file;
        if (std::string error; !artifact_json::ReadJsonFile(kept, file, &error))
            throw std::runtime_error(Quoted(step.name) + " kept no model that can be read: " + error);
        const json& model = file.at("model");
        const auto& features = from.features[id] = model.at("feature_names").get<std::vector<std::string>>();
        const json* node = NodeWithoutNumber(model);
        if (!node) continue;
        const int feature = node->value("feature_index", -1);
        const bool splits = feature >= 0 && feature < static_cast<int>(features.size());
        refusals.push_back(Named(step) + " learned from an infinite value, and its model file has no number for " +
                           (splits ? "a split of " + Quoted(features[static_cast<size_t>(feature)]) : std::string("an answer")) +
                           ": replace the infinite values in the training rows, or make them missing");
    }
    return refusals;
}

// What the run's tables show against the graph: a query that can decide by the
// marks of a table it reads without naming them, marks a step left out, an
// answer a later step dropped, columns the package cannot hold.
std::vector<std::string> RefusalsAfterTheRun(const Chain& chain, int last, const FittedModelStep& answer) {
    std::vector<std::string> refusals;
    for (const int id : chain.Steps()) {
        const gui::MLNode& node = chain.Node(id);
        const auto& inputs = chain.InputsOf(id);
        const bool marked = std::any_of(inputs.begin(), inputs.end(), [&](const auto& input) {
            return IsMarked(*chain.Ran(input.second).table);
        });
        if (!marked || KindOf(node.type) != "sql") continue;
        for (const auto& [sql, begins] : WrittenSql(node))
            for (const auto& use : HiddenUsesOfMarks(*sql)) refusals.push_back(Named(node) + " " + use);
    }
    std::vector<std::pair<int, std::string>> need_marks;  // a step, and who reads its rows' marks
    for (const int id : chain.Steps())
        if (Learns(chain.Node(id))) need_marks.emplace_back(id, Quoted(chain.Node(id).name));
    need_marks.emplace_back(last, "the Data Split");
    std::set<int> told;
    for (const auto& [id, reader] : need_marks) {
        if (IsMarked(*chain.Ran(id).table)) continue;
        const int at = chain.LostMarksAt(id);
        if (!told.insert(at).second) continue;
        const gui::MLNode& node = chain.Node(at);
        const std::string marks = kSplitPartitionColumn;
        if (IsSource(node)) {
            refusals.push_back("the rows of " + Named(node) + " could not be marked as Train, Validation and Test rows: "
                               "fix the column the Data Split keeps the shares of, or turn its Stratified off");
            continue;
        }
        const bool joins = node.type == gui::NodeType::JoinTables;
        refusals.push_back(Named(node) +
                           (joins ? " joins two tables that each have Train, Validation and Test marks, and "
                                  : " leaves out the rows' Train, Validation and Test marks, and ") +
                           reader + " needs one mark for each row. " +
                           (joins ? "Join them in a SQL step that selects " + marks + " from one of them"
                            : node.type == gui::NodeType::SQLQuery
                                ? "Add " + marks + " to the columns its query selects"
                                : std::string("Prepare its table in a graph of its own that writes it to a file, and read "
                                              "that file here with a Data Input")));
    }
    if (chain.Ran(last).table->schema()->GetFieldIndex(answer.risk_column) < 0)
        refusals.push_back("the table the Data Split is given has no column " + Quoted(answer.risk_column) +
                           ", the answer of " + Quoted(answer.name) + ": a step after it leaves it out");
    const std::vector<std::string> of_columns = ColumnRefusals(chain);
    refusals.insert(refusals.end(), of_columns.begin(), of_columns.end());
    return refusals;
}

// ---- The files ------------------------------------------------------------------------------

// A text file with line feeds alone, so a package is the same bytes wherever
// it is written.
std::string ReadText(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("the Engine's file " + Quoted(PathText(path)) + " cannot be read");
    std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    return text;
}

void WriteText(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    out.close();
    if (!out) throw std::runtime_error(Quoted(PathText(path)) + " cannot be written");
}

// Moves a folder to its own name. Windows refuses that for a moment while
// another program (a virus scanner, an indexer) reads a file just written.
void MoveIntoPlace(const fs::path& from, const fs::path& to) {
    std::error_code ec;
    fs::rename(from, to, ec);
    for (int turn = 0; turn < 20 && ec == std::errc::permission_denied; ++turn) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        fs::rename(from, to, ec);
    }
    if (ec) throw std::runtime_error("the package cannot be moved to " + Quoted(PathText(to)) + ": " + ec.message());
}

// `text` with each {{name}} replaced by its value.
std::string Filled(const std::string& text, const std::map<std::string, std::string>& values) {
    std::string out;
    size_t copied = 0;
    for (size_t open = text.find("{{"); open != std::string::npos; open = text.find("{{", copied)) {
        const size_t close = text.find("}}", open);
        if (close == std::string::npos) break;
        out.append(text, copied, open - copied);
        out += values.at(text.substr(open + 2, close - open - 2));
        copied = close + 2;
    }
    return out.append(text, copied, std::string::npos);
}

std::string InCode(const std::string& word) { return "`" + word + "`"; }

// What the README says of one Data Input's new rows.
std::string DescribeInput(const json& source) {
    std::vector<std::string> needed, optional;
    const auto& answers = source.at("answer");
    for (const auto& column : source.at("columns")) {
        const std::string name = column.at(0).get<std::string>();
        const bool answer = std::find(answers.begin(), answers.end(), json(name)) != answers.end();
        (answer ? optional : needed).push_back(InCode(name));
    }
    const auto& settings = source.at("csv");
    const std::string delimiter = settings.at("delimiter").get<std::string>();
    std::string text = "### " + source.at("name").get<std::string>() + "\n\nTrained on " +
                       InCode(source.at("file").get<std::string>()) + ".\n\n- Columns it must have: " + Joined(needed) + ".\n";
    if (!optional.empty()) text += "- Columns it may come without (the answer): " + Joined(optional) + ".\n";
    return text + "- A CSV file is read with the delimiter " + (delimiter == "\t" ? std::string("tab") : InCode(delimiter)) +
           ", the decimal point " + InCode(settings.at("decimal").get<std::string>()) + " and " +
           (settings.at("header").get<bool>() ? "column names in its first row" : "no column names (they are f0, f1, ...)") + ".\n";
}

std::string LinkedDuckDBVersion() {
    std::string version = duckdb_library_version();
    if (!version.empty() && version.front() == 'v') version.erase(0, 1);
    return version;
}

fs::path ToolsFolder() { return core::ExecutableDirectory() / "python_tools" / "table_package"; }

// ---- The runs ------------------------------------------------------------------------------

// Runs the steps the table `from` hands on is made from, their files under
// `scratch`. False with the error; `refusals`: what a package cannot take over.
bool RunSteps(PackageGraph& from, const std::optional<TrainingSplitPolicy>& policy, const fs::path& scratch,
              const std::function<bool()>& cancelled, std::vector<std::string>& refusals, std::string& error) {
    StepRunRoots roots;
    roots.project = from.project_root;
    roots.ingestion_cache = (scratch / "ingestion").string();
    if (!CaptureStepRun(from.graph.nodes, from.graph.links, from.feeder, policy, roots, scratch, cancelled, from.run, error))
        return false;
    from.chain.emplace(from.graph, from.run);
    from.last = from.chain->Walk(from.feeder, refusals);
    return true;
}

// The file an earlier graph wrote against the table its steps give now. That
// table is written as the Engine wrote the file and both are read back, so what
// a CSV file does not keep (a 32-bit number, the zeros of "007") is no
// difference.
TableMatch MatchWithFile(const PackageGraph& from, const fs::path& scratch, const std::function<bool()>& cancelled) {
    const bool parquet = from.lineage.format == "parquet";
    fs::create_directories(scratch);
    const std::string again = (scratch / (parquet ? "again.parquet" : "again.csv")).string();
    auto& registry = DataRegistry::Instance();
    TabularExport written;
    registry.RegisterArrowTable(from.run.table, again);  // its name is this run's own, as the path is
    const bool ok = parquet ? registry.ExportTableParquet(again, again, &written) : registry.ExportTableCSV(again, again, &written);
    registry.UnregisterTabularDataset(again);
    if (!ok) throw std::runtime_error("the table of " + GraphName(from) + " could not be written, to compare it with its file");
    TableMatch match;
    match.same_order = written.sha256 == from.lineage.output.sha256;
    if (match.same_order) return match;

    const auto read = [&](const std::string& file) {
        gui::MLNode input{};
        input.id = 1;
        input.type = gui::NodeType::DataInput;
        input.name = "Table";
        input.parameters = {{"file_path", file}, {"file_type", parquet ? "parquet" : "csv"}, {"has_header", "true"}};
        StepRunRoots roots;
        roots.ingestion_cache = (scratch / "ingestion").string();
        StepRunCapture run;
        std::string error;
        if (!CaptureStepRun({input}, {}, input.id, std::nullopt, roots, scratch / "read", cancelled, run, error))
            throw std::runtime_error(FileName(file) + " could not be compared: " + error);
        return run.table;
    };
    return MatchTables(read(from.wrote), read(again));
}

// The output of an earlier graph's last step that its file was written from,
// when that is not the step's rows (a Cox Model's Coefficients); "" otherwise.
// The lineage names the step alone: the node that writes a file of that name
// tells the output.
std::string OtherOutputWritten(const PackageGraph& from) {
    const gui::MLNode& step = from.chain->Node(from.feeder);
    std::string output;
    for (const auto& link : from.graph.links) {
        const gui::MLNode* writer = link.from_node == step.id ? FindNode(from.graph.nodes, link.to_node) : nullptr;
        if (!writer || !studio::IsOutputNode(writer->type)) continue;
        const std::string writes = studio::OutputPath(writer->type, writer->parameters, from.project_root, "");
        if (PathFromText(writes).filename() != PathFromText(from.wrote).filename()) continue;
        const int pin = PinIndex(step.outputs, link.from_pin);
        if (pin <= 0) return "";
        output = step.outputs[static_cast<size_t>(pin)].name;
    }
    return output;
}

// Runs an earlier graph again, and refuses it when it gives another table than
// the file it wrote holds. False with the error.
bool RunAgain(PackageGraph& from, const fs::path& scratch, const std::function<bool()>& cancelled,
              std::vector<std::string>& refusals, std::string& error) {
    std::vector<std::string> reasons;
    {
        const SearchFrom its_folder(from.file);
        if (!RunSteps(from, std::nullopt, scratch, cancelled, reasons, error)) {
            error = GraphName(from) + ", which wrote " + FileName(from.wrote) + ", did not run again: " + error;
            return false;
        }
    }
    if (reasons.empty()) {
        reasons = ColumnRefusals(*from.chain);
        const std::vector<std::string> of_models = ModelRefusals(from);
        reasons.insert(reasons.end(), of_models.begin(), of_models.end());
    }
    if (reasons.empty()) {
        const TableMatch match = MatchWithFile(from, scratch, cancelled);
        from.same_order = match.same_order;
        if (const std::string output = match.difference.empty() ? std::string() : OtherOutputWritten(from); !output.empty())
            reasons.push_back("that file holds the " + output + " output of " + Named(from.chain->Node(from.feeder)) +
                              ", and a package follows each step's rows only. Copy the file to another name, without the "
                              ".lineage.json beside it, and let the Data Input read the copy: it is a file of its own then, "
                              "which you give with the new rows");
        else if (!match.difference.empty())
            reasons.push_back("its steps give another table now (" + match.difference + "): run that graph again");
    }
    AddReasons(from, reasons, refusals);
    return true;
}

// ---- The package --------------------------------------------------------------------------------

// The names the queries read a Data Input's columns by, when DuckDB renames
// some. `read` holds the columns already; the marks, the last one, are left out.
void AddReadAs(const std::shared_ptr<arrow::Table>& table, json& read) {
    auto names = NamesInQueries(table);
    if (names.empty()) return;
    names.resize(read["columns"].size());
    read["read_as"] = names;
}

json SourceOf(const PackageGraph& from, int id, const std::set<std::string>& answers) {
    const gui::MLNode& node = from.chain->Node(id);
    const auto& table = from.chain->Ran(id).table;
    const SourceFile& file = from.files.at(id);
    const fs::path path = PathFromText(file.path);
    std::string digest = file.sha256, error;
    if (digest.empty() && !Sha256File(path, digest, error)) throw std::runtime_error(error);

    json source;
    source["id"] = PlanId(from, id);
    source["name"] = node.name;
    source["file"] = PathText(path.filename());
    source["sha256"] = digest;
    source["marks"] = IsMarked(*table);
    source["csv"] = CsvSettings(node, file);
    source["columns"] = ColumnsOf(*table, /*marks_too=*/false);
    source["answer"] = json::array();
    for (const auto& name : table->ColumnNames())
        if (answers.count(name)) source["answer"].push_back(name);
    AddReadAs(table, source);
    return source;
}

// A Data Input that needs no file of new rows, as a step: it reads a table the
// package has. One an earlier graph wrote to a CSV file goes through text
// again, which is what the model learned from.
json ReadOf(const PackageGraph& from, int id) {
    const gui::MLNode& node = from.chain->Node(id);
    const auto& table = from.chain->Ran(id).table;
    const HeldTable& held = from.held.at(id);
    const SourceFile& file = from.files.at(id);
    json step;
    step["id"] = PlanId(from, id);
    step["node"] = node.name;
    step["kind"] = "read";
    step["input"] = PlanId(*held.graph, held.input ? *held.input : held.graph->last);
    step["marks"] = IsMarked(*table);
    if (!held.input && IsDelimited(file)) step["csv"] = CsvSettings(node, file);
    step["columns"] = ColumnsOf(*table, /*marks_too=*/false);
    AddReadAs(table, step);
    return step;
}

// The step as the plan holds it; the file it fitted goes to `folder`.
json StepOf(const PackageGraph& graph, int id, const fs::path& folder) {
    const Chain& chain = *graph.chain;
    const gui::MLNode& node = chain.Node(id);
    const CapturedStep& ran = chain.Ran(id);
    const std::string kind = KindOf(node.type);
    // A copy of the file as the Engine wrote it, named by the step.
    const auto kept = [&](const std::string& fitted) {
        if (fitted.empty()) throw std::runtime_error(Quoted(node.name) + " kept no file of what it fitted");
        const std::string file = "model/" + PlanId(graph, id) + "_" + kind + ".json";
        fs::create_directories(folder / "model");
        fs::copy_file(FittedStateIoPath(fitted), folder / file);
        return file;
    };
    json step;
    step["id"] = PlanId(graph, id);
    step["node"] = node.name;
    step["kind"] = kind;
    if (const auto names = NamesInQueries(ran.table); !names.empty()) step["read_as"] = names;
    if (kind != "sql") {
        const int from = chain.InputsOf(id).front().second;
        step["input"] = PlanId(graph, from);
        if (kind == "scale") {
            step["state"] = kept(ran.fitted_state);
        } else if (kind == "rename") {
            const auto before = chain.Ran(from).table->ColumnNames();
            const auto after = ran.table->ColumnNames();
            step["names"] = json::object();
            for (size_t i = 0; i < before.size(); ++i)
                if (before[i] != after.at(i)) step["names"][before[i]] = after[i];
        } else {
            step["model"] = kept(ran.model_file);
            // The step adds its answer after the columns it was given.
            step["column"] = ran.table->schema()->fields().back()->name();
        }
        return step;
    }
    if (ran.sql.empty()) throw std::runtime_error(Quoted(node.name) + " ran no query");
    std::string sql = ran.sql;
    step["inputs"] = json::object();
    for (const auto& [name, from] : chain.InputsOf(id)) {
        std::string table = name;
        if (node.type != gui::NodeType::SQLQuery) {
            // The run named the table after its own node id, another one at
            // each run; a SQL step's names are the user's.
            table.erase(table.find_last_not_of("0123456789") + 1);
            table += std::to_string(id);
            sql = WithTableNamed(sql, name, table);
        }
        step["inputs"][table] = PlanId(graph, from);
    }
    step["sql"] = sql;
    step["columns"] = ColumnsOf(*ran.table, /*marks_too=*/true);
    if (node.type == gui::NodeType::CombinePredictions) {
        const CombinePredictionsChoices blend = ReadCombinePredictionsChoices(node.parameters);
        if (blend.method == "rank_average") {
            // Its answer for a row depends on the other rows: the programs say so.
            step["whole_table"] = true;
            step["column"] = blend.output_col;
            if (const std::string* group = Setting(node, "group_col"); group && !TrimAscii(*group).empty())
                step["group"] = TrimAscii(*group);
        }
    } else if (WorksOverSeveralRows(ran.sql)) {
        step["several_rows"] = true;  // the programs say so too
    }
    return step;
}

using PackageGraphs = std::vector<const PackageGraph*>;  // each one after those it reads from, the exported one last

// ---- The answer columns ---------------------------------------------------------------------------

// The place of a column in a table, the first one's when several have its name;
// -1 when none has.
int ColumnAt(const arrow::Table& table, const std::string& name) {
    const std::vector<int> places = table.schema()->GetAllFieldIndices(name);
    return places.empty() ? -1 : places.front();
}

template <typename T>
T Checked(arrow::Result<T> made) {
    if (!made.ok()) throw std::runtime_error(made.status().ToString());
    return std::move(made).ValueUnsafe();
}

// The table with column `name` empty.
std::shared_ptr<arrow::Table> WithoutValues(const std::shared_ptr<arrow::Table>& table, const std::string& name) {
    const int place = ColumnAt(*table, name);
    const auto type = table->field(place)->type();
    const auto empty = std::make_shared<arrow::ChunkedArray>(Checked(arrow::MakeArrayOfNull(type, table->num_rows())));
    return Checked(table->SetColumn(place, arrow::field(name, type), empty));
}

// A Data Input of one of the package's graphs that reads a file of new rows.
using InputPlace = std::pair<const PackageGraph*, int>;

// Where the columns of the run's tables come from: a table of another input can
// have a column of the same name, and a step can make one afresh.
class ColumnOrigins {
public:
    // The input that column `name` of the table of `id` is from, handed on by
    // the steps between or worked out from it under its own name. None when a
    // step makes it, or makes it from two inputs.
    std::optional<InputPlace> Of(const PackageGraph& from, int id, const std::string& name) {
        const auto known = origins_.try_emplace(std::tuple(&from, id, name));
        if (known.second) known.first->second = Find(from, id, name);
        return known.first->second;
    }

private:
    std::optional<InputPlace> Find(const PackageGraph& from, int id, const std::string& name) {
        const Chain& chain = *from.chain;
        const int place = ColumnAt(*chain.Ran(id).table, name);
        if (place < 0) return std::nullopt;
        if (IsSource(chain.Node(id))) {
            const auto held = from.held.find(id);
            if (held == from.held.end()) return InputPlace(&from, id);
            const PackageGraph& other = *held->second.graph;
            return Of(other, held->second.input.value_or(other.last), name);
        }
        std::vector<int> have_it;
        for (const auto& [read_as, made_by] : chain.InputsOf(id))
            if (ColumnAt(*chain.Ran(made_by).table, name) >= 0) have_it.push_back(made_by);
        if (have_it.empty()) return std::nullopt;
        const std::string kind = KindOf(chain.Node(id).type);
        if (kind == "rename" && ColumnAt(*chain.Ran(have_it.front()).table, name) != place) return std::nullopt;
        if (kind == "sql" && (have_it.size() > 1 || Mentions(chain.Ran(id).sql, name))) {
            const std::optional<int> made_from = MadeFrom(chain, id, name);
            return made_from ? Of(from, *made_from, name) : std::nullopt;
        }
        return Of(from, have_it.front(), name);
    }

    static bool Mentions(const std::string& sql, const std::string& name) {
        const std::string word = ToLowerAscii(name), quoted = '"' + word + '"';
        const std::vector<std::string> tokens = TokensOf(sql);
        return std::any_of(tokens.begin(), tokens.end(),
                           [&](const std::string& token) { return token == word || token == quoted; });
    }

    // The table whose column `name` a query makes its own from: the query runs
    // again with that column empty in one table at a time. The one whose values
    // it hands on leaves it empty; else the only one that changes it.
    static std::optional<int> MadeFrom(const Chain& chain, int id, const std::string& name) {
        const CapturedStep& ran = chain.Ran(id);
        const auto alone = [&](const std::shared_ptr<arrow::Table>& table) {
            return Checked(table->SelectColumns({ColumnAt(*table, name)}));
        };
        const auto& inputs = chain.InputsOf(id);
        std::set<int> handed_on, changed;
        for (size_t emptied = 0; emptied < inputs.size(); ++emptied) {
            const int made_by = inputs[emptied].second;
            if (ColumnAt(*chain.Ran(made_by).table, name) < 0) continue;
            std::vector<SqlTransformInput> tables;
            for (const auto& [read_as, step] : inputs) tables.push_back(SqlTransformInput{read_as, chain.Ran(step).table});
            tables[emptied].table = WithoutValues(tables[emptied].table, name);
            SqlTransform query;
            query.AllowAnyTypes();
            const auto again = query.Run(ran.sql, tables);
            if (!again.ok) continue;
            const auto made = alone(again.table);
            if (made->num_rows() > 0 && made->column(0)->null_count() == made->num_rows()) handed_on.insert(made_by);
            else if (!MatchTables(alone(ran.table), made).difference.empty()) changed.insert(made_by);
        }
        const std::set<int>& from = handed_on.empty() ? changed : handed_on;
        return from.size() == 1 ? std::optional<int>(*from.begin()) : std::nullopt;
    }

    std::map<std::tuple<const PackageGraph*, int, std::string>, std::optional<InputPlace>> origins_;
};

// The columns new rows may come without, by the input they are read by.
using AnswerColumns = std::map<InputPlace, std::set<std::string>>;

// The answer columns: what the model steps learn, in the input it comes from,
// but for one that a model of the package also reads as a feature; and the ones
// the user names, in the inputs that hold what is learned, or in every input
// when none of those has a column of that name. `made`: the learned ones that a
// step makes.
AnswerColumns AnswersOf(const PackageGraphs& graphs, const std::vector<std::string>& named, ColumnOrigins& origins,
                        std::set<std::string>& made) {
    std::set<std::string> features;
    for (const PackageGraph* from : graphs)
        for (const auto& [id, names] : from->features) features.insert(names.begin(), names.end());

    AnswerColumns learned;
    for (const PackageGraph* from : graphs) {
        for (const auto& [id, names] : from->features) {
            const gui::MLNode& node = from->chain->Node(id);
            // The parameters the step reads: a tree that learns numbers may still
            // hold the Event column of an earlier choice.
            const auto parameters = ShownParameters(node.type, node.parameters);
            for (const char* key : {"target_col", "event_column"}) {
                const auto setting = parameters.find(key);
                const std::string name = setting == parameters.end() ? std::string() : TrimAscii(setting->second);
                if (name.empty() || features.count(name)) continue;
                if (const auto place = origins.Of(*from, from->chain->InputsOf(id).front().second, name))
                    learned[*place].insert(name);
                else
                    made.insert(name);
            }
        }
    }

    AnswerColumns answers = learned;
    for (const auto& name : named) {
        std::vector<InputPlace> have_it, beside_learned;
        for (const PackageGraph* from : graphs) {
            for (const int id : from->chain->Sources()) {
                if (from->held.count(id) || ColumnAt(*from->chain->Ran(id).table, name) < 0) continue;
                have_it.emplace_back(from, id);
                if (learned.count(have_it.back())) beside_learned.push_back(have_it.back());
            }
        }
        for (const auto& place : beside_learned.empty() ? have_it : beside_learned) answers[place].insert(name);
    }
    return answers;
}

// The chain in lines: of each graph the Data Inputs, the steps, then what is
// left out.
std::vector<std::string> DescribeChain(const PackageGraphs& graphs) {
    std::vector<std::string> lines;
    for (const PackageGraph* from : graphs) {
        const Chain& chain = *from->chain;
        const std::string of = Of(*from);
        for (const int id : chain.Sources()) {
            std::string reads;
            if (const auto held = from->held.find(id); held == from->held.end()) {
                const auto& table = *chain.Ran(id).table;
                reads = std::to_string(table.num_columns() - (IsMarked(table) ? 1 : 0)) + " columns";
            } else {
                const PackageGraph& other = *held->second.graph;
                const std::optional<int>& input = held->second.input;
                reads = (input ? "the rows of " : "reads " + FileName(from->files.at(id).path) + ", the table of ") +
                        Quoted(other.chain->Node(input ? *input : other.last).name) + Of(other);
            }
            lines.push_back(Named(chain.Node(id)) + of + ": " + reads);
        }
        for (const int id : chain.Steps()) {
            std::vector<std::string> read;
            for (const auto& [name, made_by] : chain.InputsOf(id)) read.push_back(Quoted(chain.Node(made_by).name));
            lines.push_back(Named(chain.Node(id)) + of + ": reads " + Joined(read));
        }
        const std::set<int> path = Upstream(from->graph.links, from->feeder);
        const gui::MLNode* split = from == graphs.back() ? FindTrainingSplit(from->graph.nodes, from->graph.links) : nullptr;
        for (const auto& node : from->graph.nodes) {
            if (chain.Holds(node.id) || (!path.count(node.id) && &node != split)) continue;
            const PackageStepRule* rule = RuleOf(node.type);
            lines.push_back(Named(node) + of + ": left out, " +
                            (rule && std::string(rule->kind) == "skip" ? rule->reason : "no step of the package reads its rows"));
        }
    }
    return lines;
}

// What the fit said, and what to know about the answer.
std::vector<std::string> DescribeOutcomes(const PackageGraphs& graphs) {
    std::vector<std::string> lines;
    for (const PackageGraph* from : graphs) {
        const bool earlier = from != graphs.back();
        for (const int id : from->chain->Steps()) {
            const gui::MLNode& node = from->chain->Node(id);
            if (std::string line = from->chain->Ran(id).outcome; !line.empty()) {
                // A console may not show the middle dot between the parts.
                const std::string dot = kOutcomeSeparator;
                for (size_t at = line.find(dot); at != std::string::npos; at = line.find(dot, at))
                    line.replace(at, dot.size(), "; ");
                lines.push_back(Quoted(node.name) + Of(*from) + ": " + line);
            }
            if (earlier && Learns(node))
                lines.push_back(Quoted(node.name) + Of(*from) + " learned from every row it was given, the test rows of " +
                                GraphName(*graphs.back()) + " too: the score on those rows can be better than on new ones");
        }
        if (earlier && !from->same_order)
            lines.push_back("The rows of " + FileName(from->wrote) + " come in another order when " + GraphName(*from) +
                            " runs again: a later step that counts on their order can give another answer. A Sorter at the "
                            "end of that graph keeps one order");
    }
    return lines;
}

TablePackageResult Export(const TablePackageRequest& request, const std::function<bool()>& cancelled) {
    TablePackageResult result;
    fs::path out = request.out.lexically_normal();
    if (!out.has_filename()) out = out.parent_path();  // a name that ends in a separator
    if (out.empty()) throw std::runtime_error("the package needs a folder to be written to");
    if (fs::exists(out) && !(fs::is_directory(out) && fs::is_empty(out)))
        throw std::runtime_error(Quoted(PathText(out)) + " is there already: name a new or an empty folder");

    PackageGraph model;
    model.file = request.graph;
    if (std::string why; !gui::ReadGraphFile(request.graph, model.graph, why)) {
        if (HoldsSubgraphs(request.graph)) result.refusals.push_back(kNoSubgraphs);
        else result.error = Quoted(PathText(request.graph)) + ": " + why;
        return result;
    }
    const GraphDocument& graph = model.graph;
    model.project_root = request.project_root.empty() ? request.graph.parent_path().string() : request.project_root;
    model.feeder = TrainingInputFeeder(graph.nodes, graph.links);
    const std::optional<FittedModelStep> answer = FittedModelStepOf(graph.nodes, graph.links);
    EarlierGraphs earlier(request);
    result.refusals = RefusalsBeforeTheRun(model, answer, earlier);
    if (!result.refusals.empty()) return result;

    std::optional<TrainingSplitPolicy> policy = TrainingSplitPolicyOf(graph.nodes, graph.links, /*in_order_too=*/true);
    if (!policy) {
        result.refusals.push_back("the Data Split has a Validation or a Test input of its own, and its training rows are "
                                  "made from several Data Inputs: the rows cannot be marked. Take that input off");
        return result;
    }
    policy->all_rows = request.fit == PackageFit::AllRows;
    const RemoveAfter scratch{NewFoldsScratch("table_package_")};
    PackageGraphs graphs;
    for (const auto& from : earlier.All()) {
        if (!RunAgain(*from, scratch.path / ("g" + std::to_string(graphs.size() + 1)), cancelled, result.refusals, result.error))
            return result;
        graphs.push_back(from.get());
    }
    if (!result.refusals.empty()) return result;
    if (!RunSteps(model, policy, scratch.path / "model", cancelled, result.refusals, result.error)) return result;
    graphs.push_back(&model);
    if (!result.refusals.empty()) return result;

    const Chain& chain = *model.chain;
    result.refusals = RefusalsAfterTheRun(chain, model.last, *answer);
    const std::vector<std::string> of_models = ModelRefusals(model);
    result.refusals.insert(result.refusals.end(), of_models.begin(), of_models.end());
    std::set<std::string> source_columns;  // of the files of new rows
    for (const PackageGraph* from : graphs)
        for (const int id : from->chain->Sources())
            if (!from->held.count(id))
                for (const auto& name : from->chain->Ran(id).table->ColumnNames()) source_columns.insert(name);
    for (const auto& name : request.answer_columns)
        if (!source_columns.count(name))
            result.refusals.push_back("the answer column " + Quoted(name) + " is a column of no Data Input");
    if (!result.refusals.empty()) return result;
    result.steps = DescribeChain(graphs);
    if (request.before_writing) request.before_writing(result.steps);

    // Beside the folder it is for, and moved there when it is whole.
    fs::path unfinished = out;
    unfinished += ".partial_" + std::to_string(ThisProcessId());
    const RemoveAfter remove_unfinished{unfinished};
    fs::remove_all(unfinished);
    fs::create_directories(unfinished);

    ColumnOrigins origins;
    std::set<std::string> made;  // learned, and no column of a file of new rows
    const AnswerColumns answers = AnswersOf(graphs, request.answer_columns, origins, made);
    const auto answers_of = [&](const InputPlace& place) {
        const auto held = answers.find(place);
        return held == answers.end() ? std::set<std::string>() : held->second;
    };

    const std::string duckdb_version = LinkedDuckDBVersion();
    // A blend learns nothing: the rows are those of a model behind it.
    const std::vector<int8_t> marks = PartitionValues(chain.Ran(answer->members.front().node).table);
    const auto learned = std::count(marks.begin(), marks.end(), int8_t{0});
    const bool all_rows = request.fit == PackageFit::AllRows;
    json plan;
    plan["format"] = "cyxwiz_table_package";
    plan["version"] = 1;
    plan["duckdb"] = duckdb_version;
    plan["graph"]["file"] = PathText(request.graph.filename());
    plan["graph"]["fingerprint"] = TrainingGraphFingerprint(graph.nodes, graph.links);
    plan["fit"]["on"] = all_rows ? "all rows" : "train rows";
    plan["fit"]["rows"] = learned;
    plan["sources"] = json::array();
    plan["steps"] = json::array();
    for (const PackageGraph* from : graphs) {
        for (const int id : from->chain->Sources()) {
            if (from->held.count(id)) plan["steps"].push_back(ReadOf(*from, id));
            else plan["sources"].push_back(SourceOf(*from, id, answers_of({from, id})));
        }
        for (const int id : from->chain->Steps()) plan["steps"].push_back(StepOf(*from, id, unfinished));
        if (from == &model) continue;
        json before;
        before["file"] = PathText(from->file.filename());
        before["fingerprint"] = TrainingGraphFingerprint(from->graph.nodes, from->graph.links);
        before["prefix"] = from->prefix;
        before["wrote"] = PathText(PathFromText(from->wrote).filename());
        plan["earlier_graphs"].push_back(before);
    }
    plan["output"]["step"] = PlanId(model, model.last);
    plan["output"]["prediction"] = answer->risk_column;
    // The answer columns that reach the last table: empty when the new rows
    // come without them. One of the same name that a step makes is a result.
    // Only an answer's name is followed back: that can run each query again.
    std::set<std::string> answer_names;
    for (const auto& [place, names] : answers) answer_names.insert(names.begin(), names.end());
    plan["output"]["answer"] = json::array();
    for (const auto& name : chain.Ran(model.last).table->ColumnNames()) {
        if (!answer_names.count(name)) continue;
        if (const auto place = origins.Of(model, model.last, name); place && answers_of(*place).count(name))
            plan["output"]["answer"].push_back(name);
    }

    result.fit = std::string(all_rows ? "every row but the Data Split's test rows" : "the Train rows") + ", " +
                 std::to_string(learned) + " of " + std::to_string(marks.size());
    result.outcomes = DescribeOutcomes(graphs);
    for (const auto& name : made)
        result.outcomes.push_back(Quoted(name) + " is learned, and a step before the model makes it. If new rows come "
                                  "without the columns it is made from, name those as answer columns");

    std::string inputs, command = "python predict.py";
    size_t number = 0;
    for (const auto& source : plan["sources"]) {
        inputs += (inputs.empty() ? "" : "\n") + DescribeInput(source);
        const std::string rows =
            plan["sources"].size() == 1 ? "new_rows.csv" : "new_rows_" + std::to_string(++number) + ".csv";
        command += " --input \"" + source["name"].get<std::string>() + "=" + rows + "\"";
    }
    std::string ranks;  // what the README says of steps whose answer for a row depends on the others
    for (const auto& step : plan["steps"])
        if (step.contains("whole_table"))
            ranks += "\n\n" + InCode(step["column"].get<std::string>()) + " ranks each row among the rows you score together" +
                     (step.contains("group") ? ", inside its " + InCode(step["group"].get<std::string>()) : std::string()) +
                     ". Score all\nrows you want to compare in one file.";
    std::vector<std::string> together;
    for (const auto& step : plan["steps"])
        if (step.contains("several_rows")) together.push_back(Quoted(step["node"].get<std::string>()));
    if (!together.empty())
        ranks += "\n\nSteps that work over several rows at a time (a sum, a group, a window): " + Joined(together) +
                 ".\nThey see the rows you score together and no others. Score all rows that belong\ntogether in one file.";
    const auto listed = [](const std::vector<std::string>& lines) {
        return lines.empty() ? std::string("- None.") : "- " + Joined(lines, "\n- ");
    };
    const fs::path tools = ToolsFolder();
    WriteText(unfinished / "plan.json", plan.dump(2) + "\n");
    WriteText(unfinished / "README.md", Filled(ReadText(tools / "README.in.md"),
                                               {{"graph", plan["graph"]["file"].get<std::string>()},
                                                {"fit", result.fit},
                                                {"steps", listed(result.steps)},
                                                {"outcomes", listed(result.outcomes)},
                                                {"inputs", inputs},
                                                {"command", command + " --output predictions.csv"},
                                                {"prediction", answer->risk_column},
                                                {"ranks", ranks},
                                                {"duckdb", duckdb_version}}));
    WriteText(unfinished / "requirements.txt", "duckdb==" + duckdb_version + "\npyarrow==" + kPyArrowVersion +
                                                   "\nnumpy==" + kNumpyVersion + "\n");
    for (const char* file : {"predict.py", "prepare.py", "LICENSE"}) WriteText(unfinished / file, ReadText(tools / file));

    fs::remove(out);  // an empty folder, or nothing
    MoveIntoPlace(unfinished, out);
    result.ok = true;
    return result;
}

}  // namespace

std::vector<std::string> HiddenUsesOfMarks(const std::string& sql) {
    // What is said before the marks, and after them.
    struct Form {
        bool (*found)(const std::vector<std::string>& tokens);
        const char* why;
        const char* instead;
    };
    static constexpr Form forms[] = {
        {JoinsNaturally, "has a NATURAL join, which joins on every column the two tables share, and they can share ",
         ": new rows are all marked as test rows, so other rows could match than in the Engine. Join with USING or ON and "
         "name the key columns"},
        {NamesColumnsByPlace, "names a table's columns in a list after its alias, as in t(a, b), which can give ",
         " another name, and a package cannot tell then whether the query decides by them. Name the columns with AS in the "
         "SELECT that makes the table"},
        {ComparesWholeRows, "uses EXCEPT or INTERSECT, which compare whole rows, and those can hold ",
         ": new rows are all marked as test rows, so rows that differ in the Engine could be the same in the package. "
         "Compare the key columns instead: with a join, or with NOT IN or EXISTS in the WHERE"},
        {TakesColumnsByPattern, "takes columns by a pattern or a list with COLUMNS(...), which can take in ",
         ", and a package cannot tell then whether the query decides by them. Name the columns instead"},
        {TakesAColumnByPlace, "takes a column by its place, as in #1, which can be the column of ",
         ", and a package cannot tell then whether the query decides by them. Name the column instead"},
        {ReadsWhatATextNames, "reads a query or a table that a text names, with query(...) or query_table(...), and a package "
                              "does not look into that text, which can decide by ",
         ". Write the query, or the table's name, in the step itself"},
    };
    const std::vector<std::string> tokens = TokensOf(sql);
    std::vector<std::string> uses;
    for (const Form& form : forms)
        if (form.found(tokens))
            uses.push_back(std::string(form.why) + "the rows' Train, Validation and Test marks (" + kSplitPartitionColumn + ")" +
                           form.instead);
    return uses;
}

const std::vector<PackageStepRule>& PackageStepRules() {
    using gui::NodeType;
    constexpr const char* kWrites = "it writes the table it is given";
    static const std::vector<PackageStepRule> held = {
        {NodeType::DataInput, "source", ""},
        {NodeType::SQLQuery, "sql", ""},
        {NodeType::FilterRows, "sql", ""},
        {NodeType::SelectColumns, "sql", ""},
        {NodeType::RemoveDuplicateRows, "sql", ""},
        {NodeType::FillMissingValues, "sql", ""},
        {NodeType::SortRows, "sql", ""},
        {NodeType::JoinTables, "sql", ""},
        {NodeType::GroupByAggregate, "sql", ""},
        {NodeType::MathFormula, "sql", ""},
        {NodeType::CombinePredictions, "sql", ""},
        {NodeType::RenameColumns, "rename", ""},
        {NodeType::StandardScaler, "scale", ""},
        {NodeType::MinMaxScaler, "scale", ""},
        {NodeType::RobustScaler, "scale", ""},
        {NodeType::MaxAbsScaler, "scale", ""},
        {NodeType::CoxModel, "cox", ""},
        {NodeType::GradientBoostingClassifier, "trees", ""},
        {NodeType::DecisionTreeClassifier, "trees", ""},
        {NodeType::RandomForestClassifier, "trees", ""},
        {NodeType::DataSplit, "skip", "it divides the rows for the fit"},
        {NodeType::CrossValidationNode, "skip", "it keeps a cross-validation's settings"},
        {NodeType::RowCountCheck, "skip", "it checks the training rows"},
        {NodeType::DataOutput, "skip", kWrites},
        {NodeType::ExportCSV, "skip", kWrites},
        {NodeType::ExportParquet, "skip", kWrites},
        {NodeType::ExportJSON, "skip", kWrites},
        {NodeType::ExportExcel, "skip", kWrites},
        {NodeType::ExportSQL, "skip", kWrites},
    };
    // Why a step is refused and what to do about it, and the types it is true of.
    static const std::pair<const char*, std::vector<NodeType>> refused[] = {
        // Rows it could hold, written another way.
        {"a package has no translation of it: write it as an SQL Query",
         {NodeType::LogTransform, NodeType::PolynomialFeaturesNode, NodeType::RuleEngine, NodeType::UnitConverter,
          NodeType::StringManipulation, NodeType::RowAppender, NodeType::Unpivot}},
        {"a package has no translation of it: write its weighted sums as an SQL Query", {NodeType::LinearProjection}},
        {"it reads the rows before each row, and a package has no translation of that: write it as an SQL Query with a window "
         "(lag, sum or avg with OVER)",
         {NodeType::TimeSeriesSegment, NodeType::TimeSeriesFeatures, NodeType::TimeSeriesLag, NodeType::Differencing}},
        {"its bins follow the rows it is given, so new rows would get other bins: write the edges of the bins as a CASE in an "
         "SQL Query",
         {NodeType::BinningNode}},
        {"it numbers the values it finds in the rows it is given, so new rows could get other numbers: write the numbers as a "
         "CASE in an SQL Query",
         {NodeType::LabelEncoder, NodeType::OrdinalEncoder}},
        {"it goes by the places of the rows in their table, and a new row stands in another place: go by the values of a column, "
         "in a Row Filter or an SQL Query",
         {NodeType::SampleRows, NodeType::TableCropper, NodeType::CellUpdater}},
        {"it sets two tables side by side by the places of their rows, and new rows can stand in another order: join them by a "
         "key column with a Joiner",
         {NodeType::ColumnAppender}},
        {"it takes the column names from a row, and a file of new rows need not hold that row: write the names into the first "
         "line of the file, where the Data Input reads them",
         {NodeType::RowToColumnNames}},
        // What it learned has no translation.
        {"a package has no translation of the curve it learns: use a Standard, MinMax, Robust or Max-Abs Scaler",
         {NodeType::QuantileTransform, NodeType::PowerTransform}},
        {"a package has no translation of the means it learns: write each value's mean as a CASE in an SQL Query",
         {NodeType::TargetEncoder}},
        {"a package has no translation of the bounds it learns: write the bounds into an SQL Query", {NodeType::OutlierDetector}},
        {"a package holds Cox Models and trees and no other model: fit a Gradient Boosting in its place, which learns a class or "
         "a number",
         {NodeType::LinearRegressionNode, NodeType::PolynomialRegressionNode, NodeType::RegressionModelPredictor,
          NodeType::NaiveBayesClassifier, NodeType::KNNClassifier, NodeType::LogisticRegressionNode, NodeType::SVMClassifier,
          NodeType::SVMRegressor}},
        {"it applies a model from a file or another step, and a package holds the models its own steps fit: put the step that "
         "fits the model in its place",
         {NodeType::TreeModelPredictor, NodeType::ClassicModelPredictor}},
        {"it works out its answer from all the rows it is given together, so new rows alone would get other answers: take it off "
         "the path to the Data Split",
         {NodeType::KMeansCluster, NodeType::DBSCANCluster, NodeType::HierarchicalCluster, NodeType::GMMCluster,
          NodeType::TSNENode, NodeType::UMAPNode}},
        // Columns another program must make for the new rows.
        {"a package has no translation of it: run it in a graph of its own and export the graph that reads its file with "
         "--stop-at-table (new rows then need the columns it makes)",
         {NodeType::PCANode, NodeType::TruncatedSVD, NodeType::Whitening, NodeType::TFIDFVectorizer, NodeType::CountVectorizer,
          NodeType::SentimentAnalyzer, NodeType::WordEmbeddings, NodeType::TextCleanNode, NodeType::Convolution1D,
          NodeType::FilterDesigner, NodeType::WaveletTransform, NodeType::TimeSeriesDecomposition}},
        {"it runs an extension's own code, which a package does not carry: run it in a graph of its own and export the graph "
         "that reads its file with --stop-at-table (new rows then need the columns it makes)",
         {NodeType::PluginCustom}},
        // No step before a model that scores rows one file at a time.
        {"it continues one series past its end, and new rows are no part of that series: take it off the path to the Data Split",
         {NodeType::ARIMAForecaster, NodeType::ExponentialSmoothing}},
        {"it cuts a series into windows for a network, and a package holds no network: write the earlier values as columns with "
         "an SQL Query (lag with OVER)",
         {NodeType::TimeSeriesWindow}},
        {"it divides a series by time, and a package's models learn from the parts of a Data Split: use a Data Split in its place",
         {NodeType::TimeSeriesSplit}},
        {"it prepares text for a network, and a package holds no network: take it off the path to the Data Split",
         {NodeType::TextTokenizer, NodeType::TokenVocabulary, NodeType::POSVocabulary, NodeType::NERTagVocabulary,
          NodeType::NERSequenceBuilder}},
        {"it gives a table of results in place of the rows: take it off the path to the Data Split, and write what the model "
         "needs from it as an SQL Query",
         {NodeType::LinearSolve, NodeType::PortfolioWeights, NodeType::FFTNode, NodeType::IFFTNode, NodeType::HypothesisTest,
          NodeType::ACFNode, NodeType::PACFNode, NodeType::StationarityTest, NodeType::SeasonalityDetector,
          NodeType::SeasonalNaive, NodeType::CalculatorNode, NodeType::JSONPathExtractor, NodeType::RegexTester,
          NodeType::CellExtractor, NodeType::DataProfiler, NodeType::DataValidator, NodeType::ValueCounts,
          NodeType::DescribeStats, NodeType::CorrelationMatrix, NodeType::RegressionMetricsNode,
          NodeType::ClassificationMetricsNode, NodeType::TestEvaluationNode, NodeType::ConfusionMatrixNode,
          NodeType::ROCCurveNode, NodeType::PRCurveNode}},
        {"it changes no row, so a package needs none of it: take it out, and wire what comes before it to what comes after it",
         {NodeType::Identity, NodeType::DeployToNodeEditorNode, NodeType::LearningCurvesNode}},
        {"a package reads its files as Data Inputs do: read the file with a Data Input",
         {NodeType::CSVFile, NodeType::ParquetFile, NodeType::DataConvert}},
    };
    static const std::vector<PackageStepRule> rules = [] {
        std::vector<PackageStepRule> all = held;
        for (const auto& [reason, types] : refused)
            for (const NodeType type : types) all.push_back({type, "", reason});
        return all;
    }();
    return rules;
}

TablePackageResult ExportTablePackage(const TablePackageRequest& request, const std::function<bool()>& cancelled) {
    try {
        return Export(request, cancelled);
    } catch (const std::exception& e) {
        TablePackageResult failed;
        failed.error = e.what();
        return failed;
    }
}

}  // namespace cyxwiz
