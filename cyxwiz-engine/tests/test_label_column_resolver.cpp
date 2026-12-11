#include "../src/core/label_column_resolver.h"

#include <arrow/api.h>

#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

} // namespace

int main() {
    // The names the Data Input dialog offers as the label ("looks like the
    // label", Use it), whatever their case. Only an offer: nothing resolves a
    // label by its name (the resolvers that did are gone).
    for (const char* name : {"label", "Label", "LABELS", "class", "Class", "target", "TARGET", "y", "Y"})
        Check(cyxwiz::LooksLikeLabelColumnName(name), std::string(name) + " looks like a label");
    for (const char* name : {"tok_0", "text", "not_label", "category", "digit", "price", ""})
        Check(!cyxwiz::LooksLikeLabelColumnName(name), std::string("'") + name + "' does not look like a label");

    auto tabular_schema = arrow::schema({
        arrow::field("class", arrow::utf8()),
        arrow::field("sensor_a", arrow::float64()),
        arrow::field("sensor_b", arrow::int64()),
        arrow::field("comment", arrow::utf8()),
        arrow::field("__partition__", arrow::int8()),
    });
    Check(cyxwiz::ColumnNamesOf(*tabular_schema) == "class, sensor_a, sensor_b, comment, __partition__",
          "a refusal lists the table's columns: " + cyxwiz::ColumnNamesOf(*tabular_schema));
    const int tabular_label = tabular_schema->GetFieldIndex("class");
    // No label (-1): every numeric column is a feature.
    Check(cyxwiz::CountNumericBatchFeatureColumns(tabular_schema, -1) == 2,
          "with no label every numeric column is a feature");
    Check(cyxwiz::CountNumericBatchFeatureColumns(
              tabular_schema, tabular_label) == 2,
          "feature width should match numeric batch columns while excluding label and internal columns");
    // Column roles keep columns out (TOFIX129 D7a G1): a numeric ID is not a
    // feature; a name not in the schema, the label or a text column changes nothing.
    Check(cyxwiz::CountNumericBatchFeatureColumns(tabular_schema, tabular_label, {}, {"sensor_b"}) == 1,
          "an excluded numeric column leaves the feature width");
    Check(cyxwiz::CountNumericBatchFeatureColumns(tabular_schema, tabular_label, {}, {"class", "comment", "nope"}) == 2,
          "excluding the label, a text column or an unknown name changes nothing");

    std::cout << "Label column resolver tests passed\n";
    return 0;
}
