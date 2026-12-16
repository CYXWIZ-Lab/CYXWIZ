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
    // No label: every numeric column is a feature.
    Check(cyxwiz::NumericBatchFeatureColumnNames(tabular_schema, {}).size() == 2,
          "with no label every numeric column is a feature");
    Check(cyxwiz::NumericBatchFeatureColumnNames(
              tabular_schema, {tabular_label}).size() == 2,
          "feature width should match numeric batch columns while excluding label and internal columns");
    // Column roles keep columns out (TOFIX129 D7a G1): a numeric ID is not a
    // feature; a name not in the schema, the label or a text column changes nothing.
    Check(cyxwiz::NumericBatchFeatureColumnNames(tabular_schema, {tabular_label}, {}, {"sensor_b"}).size() == 1,
          "an excluded numeric column leaves the feature width");
    Check(cyxwiz::NumericBatchFeatureColumnNames(tabular_schema, {tabular_label}) ==
              std::vector<std::string>({"sensor_a", "sensor_b"}),
          "the model's inputs by name, in schema order");
    Check(cyxwiz::NumericBatchFeatureColumns(tabular_schema, {tabular_label}) == std::vector<int>({1, 2}),
          "the batchers read the same columns by position");
    Check(cyxwiz::NumericBatchFeatureColumnNames(tabular_schema, {tabular_label}, {}, {"class", "comment", "nope"}).size() == 2,
          "excluding the label, a text column or an unknown name changes nothing");
    // Every label of a continuous target of width 2 (y, y_1) and a named
    // partition column stay out, as the batchers keep them out.
    auto targets_schema = arrow::schema({
        arrow::field("x1", arrow::float64()), arrow::field("y", arrow::float64()),
        arrow::field("fold", arrow::int8()), arrow::field("x2", arrow::float32()),
        arrow::field("y_1", arrow::float64()), arrow::field("id", arrow::int64()),
    });
    Check(cyxwiz::NumericBatchFeatureColumnNames(targets_schema, {1, 4}, "fold", {"id"}) ==
              std::vector<std::string>({"x1", "x2"}),
          "two labels, a named partition column and a role-excluded id: x1, x2");
    Check(cyxwiz::NumericBatchFeatureColumnNames(targets_schema, {1}) ==
              std::vector<std::string>({"x1", "fold", "x2", "y_1", "id"}),
          "without them each is read as a feature");

    std::cout << "Label column resolver tests passed\n";
    return 0;
}
