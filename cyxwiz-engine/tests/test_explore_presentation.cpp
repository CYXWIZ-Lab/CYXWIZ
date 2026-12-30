// Data Studio Explore tabs' words (TOFIX129 D1): counts, shares, the
// missing-value advice tiers, the Query tab's SQL and the Keep rows step
// "Drop these rows in Prepare" adds.

#include "../src/core/explore_presentation.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

using namespace cyxwiz;
namespace ev = cyxwiz::explore_view;

namespace {
void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}
}  // namespace

int main() {
    Check(ev::Number(2408) == "2,408" && ev::Number(7) == "7", "thousands");
    Check(ev::Count(333, "complete row", "complete rows") == "333 complete rows", "plural");
    Check(ev::Count(1, "row", "rows") == "1 row", "singular");
    Check(ev::Share(19, 2408) == "0.8%" && ev::Share(11, 344) == "3.2%" && ev::Share(0, 0) == "0%", "shares");

    // The old window's tiers: below 5, 20, 50, then 50 or more.
    Check(ev::MissingAdvice(0).empty(), "nothing missing: no advice");
    Check(ev::MissingAdvice(3.2).front().find("dropping them") != std::string::npos, "under 5%: drop or fill");
    Check(ev::MissingAdvice(12).front().find("similar rows") != std::string::npos, "under 20%: fill from similar rows");
    Check(ev::MissingAdvice(30).front().find("Much is missing") != std::string::npos, "under 50%: indicator, model");
    Check(ev::MissingAdvice(50).front().find("More than half") != std::string::npos, "50% and more: drop the column");
    Check(ev::GeneralMissingAdvice().size() == 4, "general recommendations kept");

    Check(ev::MissingRule(0).find("No column has texts") != std::string::npos, "rule without texts");
    Check(ev::MissingRule(2).find("in 2 columns") != std::string::npos, "rule with texts");
    Check(ev::MissingRule(0).find("NaN") != std::string::npos && ev::MissingRule(2).find("NaN") != std::string::npos, "the rule names NaN");

    Check(ev::MissingRowsSql("Penguins", "sex", {}, false) == "SELECT *\nFROM \"Penguins\"\nWHERE \"sex\" IS NULL", "rows SQL");
    Check(ev::MissingRowsSql("t", "a\"b", {"N/A", "it's"}, false) ==
              "SELECT *\nFROM \"t\"\nWHERE \"a\"\"b\" IS NULL OR CAST(\"a\"\"b\" AS VARCHAR) IN ('N/A', 'it''s')",
          "quoted names and texts");
    Check(ev::MissingRowsSql("t", "x", {}, true) == "SELECT *\nFROM \"t\"\nWHERE \"x\" IS NULL OR isnan(\"x\")", "rows SQL lists NaN");

    Check(ev::Figure(4201.754) == "4202" && ev::Figure(0.18772859) == "0.1877" && ev::Figure(2700) == "2700", "figures");
    Check(ev::Figure(15021.6) == "15022" && ev::Figure(43.9219) == "43.92", "plain digits under a million");
    Check(ev::Figure(1437000) == "1.437e+06" && ev::Figure(-0.4719) == "-0.4719" && ev::Figure(NAN).empty(), "large, negative, NaN");
    Check(ev::OutlierRowsSql("Penguins", "body_mass_g", 2597.5, 5805.75, false) ==
              "SELECT *\nFROM \"Penguins\"\nWHERE \"body_mass_g\" < 2597.5 OR \"body_mass_g\" > 5805.75",
          "outlier rows SQL: " + ev::OutlierRowsSql("Penguins", "body_mass_g", 2597.5, 5805.75, false));
    Check(ev::OutlierRowsSql("t", "x", 1, 2, true) == "SELECT *\nFROM \"t\"\nWHERE (\"x\" < 1 OR \"x\" > 2) AND NOT isnan(\"x\")",
          "outlier rows SQL leaves NaN out: " + ev::OutlierRowsSql("t", "x", 1, 2, true));

    Check(std::string(ev::CorrelationStrength(0.87)) == "very strong" && std::string(ev::CorrelationStrength(-0.47)) == "moderate" &&
              std::string(ev::CorrelationStrength(0.1)) == "none" && std::string(ev::CorrelationStrength(NAN)) == "unknown",
          "strength words");
    Check(ev::CorrelationSentence(0.8712) == "very strong positive: when one is larger, so is the other.", "positive sentence");
    Check(ev::CorrelationSentence(-0.5839).rfind("moderate negative", 0) == 0, "negative sentence");
    Check(ev::CorrelationCsv({"a", "b,c"}, {1.0, -0.5, -0.5, 1.0}) == "column,a,\"b,c\"\na,1.000000,-0.500000\n\"b,c\",-0.500000,1.000000\n",
          "CSV: " + ev::CorrelationCsv({"a", "b,c"}, {1.0, -0.5, -0.5, 1.0}));
    Check(ev::CorrelationCsv({"a", "k"}, {1.0, NAN, NAN, 1.0}) == "column,a,k\na,1.000000,\nk,,1.000000\n", "NaN is an empty cell");

    Check(std::string(ev::SkewWords(0.47)) == "longer right tail" && std::string(ev::SkewWords(-0.14)) == "about symmetric" &&
              std::string(ev::SkewWords(-0.9)) == "longer left tail",
          "skew words");
    Check(std::string(ev::FigureHint("SEM")).find("sqrt(count)") != std::string::npos && std::string(ev::FigureHint("nope")).empty(), "hints");
    Check(ev::Csv({{"figure", "value"}, {"Mode", "3800 (12 times)"}, {"a,b", "say \"hi\""}}) ==
              "figure,value\nMode,3800 (12 times)\n\"a,b\",\"say \"\"hi\"\"\"\n",
          "CSV rows");

    // Drop these rows: a guided Keep rows step whose SQL keeps the rows with a value.
    guided::GuidedStep plain = ev::KeepRowsWithValue("sex", {}, false);
    Check(plain.ops.size() == 1 && plain.ops[0].type == "keep_rows", "one Keep rows operation");
    guided::Context context;
    context.inputs = {"input"};
    context.columns["input"] = {"species", "sex"};
    const guided::Generated g = guided::GenerateSql(plain, context);
    Check(g.ok && g.sql.find("\"sex\" IS NOT NULL") != std::string::npos, "keeps rows where sex is not empty: " + g.sql);
    Check(g.sql.find("NOT IN") == std::string::npos, "no list without texts or NaN: " + g.sql);
    const guided::Generated t = guided::GenerateSql(ev::KeepRowsWithValue("sex", {"N/A", "-"}, false), context);
    Check(t.ok && t.sql.find("NOT IN ('N/A', '-')") != std::string::npos, "and is not one of the missing texts: " + t.sql);
    const guided::Generated n = guided::GenerateSql(ev::KeepRowsWithValue("sex", {"N/A"}, true), context);
    Check(n.ok && n.sql.find("NOT IN ('N/A', 'nan', '-nan')") != std::string::npos, "and is not NaN: " + n.sql);

    // Step and branch words (TOFIX129 D7a): a step feeds training, a branch does not.
    Check(ev::StepTip("K-Means", "a cluster_id column") ==
              "Puts the K-Means node after the data in use, as a step on the way to training: the rest of the graph and training get a cluster_id column.",
          "step tip: " + ev::StepTip("K-Means", "a cluster_id column"));
    Check(ev::StepTip("Differencing", "").find("training read its result.") != std::string::npos, "step tip without a gift");
    Check(ev::BranchTip("Hypothesis Test") ==
              "Adds the Hypothesis Test node as a branch reading the data in use: it shows and keeps the result with the graph; training does not read it.",
          "branch tip: " + ev::BranchTip("Hypothesis Test"));
    Check(std::string(ev::StepAddedNote()) == "Training reads its result." && std::string(ev::BranchAddedNote()) == "Training does not read a branch.",
          "added notes");

    std::cout << "explore presentation: counts, advice tiers, rule line, rows SQL, Keep rows step, step and branch words. OK\n";
    return 0;
}
