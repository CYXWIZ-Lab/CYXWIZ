#include "core/preference_presentation.h"

#include <iostream>
#include <limits>

int main() {
    using namespace cyxwiz::preference;
    int failed = 0;
    auto check = [&](bool ok, const char* name) {
        if (!ok) { std::cerr << "FAIL " << name << '\n'; ++failed; }
    };
    check(UniqueTokenizer(3, {{1, 2}, {2, 3}, {3, 2}, {8, 9}}, {8, 1}) == 1, "connected tokenizer");
    check(UniqueTokenizer(3, {{1, 3}, {2, 3}}, {2, 1}) == -1, "ambiguous tokenizer");
    check(UniqueTokenizer(3, {{1, 2}}, {1}) == -1, "disconnected tokenizer");
    check(LogitMiB(7, 96, 512) == 1.3125 && LogitMiB(1, 0, 512) == 0, "dense logits");
    Columns c{"prompt", "document", "split", "", "chosen", "rejected"};
    check(!ColumnError(true, c), "pair");
    check(ColumnError(false, c), "wrong output mode");
    for (auto invalid : {c.text, c.document, c.split, c.chosen}) {
        c.rejected = invalid;
        check(ColumnError(true, c), "duplicate rejected");
    }
    c.rejected = "";
    check(!ColumnError(true, c), "single response");
    c.chosen = "";
    check(!ColumnError(true, c), "ordinary windows");
    c.rejected = "other";
    check(ColumnError(true, c), "no chosen");
    c.chosen = "chosen";
    c.label = "class";
    check(ColumnError(true, c), "classification label");
    const auto summary = Describe({48, 0.688303, 0.099785, 2900.0 / 48, 35.51});
    check(summary.loss == "0.68830" && summary.gains == "60.4%" && summary.tokens == "35.51%", "units");
    check(Describe({}).margin == "No data", "missing");
    Split empty;
    empty.margin = std::numeric_limits<double>::quiet_NaN();
    empty.gains_percent = 0;
    check(Describe(empty).margin == "No data" && Describe(empty).gains == "0.0%", "zero vs unmeasured");
    if (!failed) std::cout << "PASS preference presentation\n";
    return failed ? 1 : 0;
}
