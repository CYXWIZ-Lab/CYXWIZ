// The Data Loader's settings beyond batch size, shuffle and balancing
// (core/loader_settings.h): a saved graph without them reads as off, a value
// that is not one is refused by its name, and two that cannot both hold are
// told apart.

#include "core/loader_settings.h"
#include "core/node_metadata_registry.h"

#include <cstdio>
#include <map>
#include <string>

using cyxwiz::LoaderSettings;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

LoaderSettings Read(const std::map<std::string, std::string>& parameters, std::string& error) {
    return cyxwiz::ReadLoaderSettings(parameters, error);
}

void TestAbsentIsOff() {
    std::string error = "left from before";
    const LoaderSettings settings = Read({{"batch_size", "32"}, {"shuffle", "true"}}, error);
    Check(error.empty(), "a graph saved without the settings is not refused");
    Check(settings == LoaderSettings{}, "and reads as every setting off");
    Check(!settings.ChangesBatches(), "so its batches are the ones it had");
    Check(settings.ValidationBatchSize(32) == 32, "Validation reads batch_size rows when nothing else is set");
}

void TestValues() {
    std::string error;
    const LoaderSettings settings = Read({{"rows_to_use", "share"}, {"rows_share", "0.25"}, {"similar_lengths", "true"},
                                          {"weight_column", "importance"}, {"rows_per_class", "4"}, {"views_per_row", "2"},
                                          {"batch_by", "length"}, {"batch_length", "60.5"}, {"batches_per_epoch", "100"},
                                          {"validation_batch_size", "128"}, {"stop_after_steps", "5000"},
                                          {"stop_after_minutes", "30"}}, error);
    Check(error.empty(), "every setting is read: " + error);
    Check(settings.rows == LoaderSettings::Rows::Share && settings.rows_share == 0.25, "a share of the rows");
    Check(settings.similar_lengths && settings.weight_column == "importance", "similar lengths and the weight column");
    Check(settings.rows_per_class == 4 && settings.views_per_row == 2, "rows per class and views of a row");
    Check(settings.batch_by == LoaderSettings::CountBy::Length && settings.batch_length == 60.5, "batches by length");
    Check(settings.batches_per_epoch == 100 && settings.ValidationBatchSize(32) == 128, "batches an epoch, and to validate");
    Check(settings.stop_after_steps == 5000 && settings.stop_after_minutes == 30, "where the run stops");
    Check(settings.ChangesBatches(), "these change the batches");
    Check(!Read({{"stop_after_steps", "10"}, {"validation_batch_size", "64"}}, error).ChangesBatches(),
          "where a run stops does not");
}

void TestRefusals() {
    const std::map<std::string, std::string> wrong = {
        {"rows_to_use", "some"}, {"rows_share", "0"}, {"similar_lengths", "yes"}, {"rows_per_class", "-1"},
        {"views_per_row", "0"}, {"batch_by", "seconds"}, {"batch_length", "-2"}, {"batches_per_epoch", "ten"},
        {"validation_batch_size", "100001"}, {"stop_after_steps", "1.5"}, {"stop_after_minutes", "525601"}};
    for (const auto& [key, value] : wrong) {
        std::string error;
        Read({{key, value}}, error);
        Check(error.rfind(cyxwiz::LoaderSettingName(key) + " must be ", 0) == 0 && cyxwiz::LoaderSettingName(key) != key, key + " = " + value + " is refused by its name: " + error);
    }
    std::string error;
    Read({{"rows_share", "1.01"}}, error);
    Check(!error.empty(), "a share above 1 is refused");
}

void TestConflicts() {
    LoaderSettings settings;
    Check(cyxwiz::LoaderSettingsConflict(settings, true, 32).empty(), "balancing alone is fine");
    settings.weight_column = "importance";
    Check(!cyxwiz::LoaderSettingsConflict(settings, true, 32).empty(), "balancing with a weight column is refused");
    Check(cyxwiz::LoaderSettingsConflict(settings, false, 32).empty(), "a weight column alone is fine");
    settings.rows_per_class = 4;
    Check(!cyxwiz::LoaderSettingsConflict(settings, false, 32).empty(), "rows per class with a weight column is refused");
    settings.weight_column.clear();
    Check(cyxwiz::LoaderSettingsConflict(settings, false, 8).empty(), "a batch of 8 holds two classes of 4");
    Check(!cyxwiz::LoaderSettingsConflict(settings, false, 7).empty(), "a batch of 7 does not");
    settings.batch_by = LoaderSettings::CountBy::Length;
    settings.batch_length = 10.0;
    Check(!cyxwiz::LoaderSettingsConflict(settings, false, 32).empty(), "rows per class cannot count by length");
    settings.rows_per_class = 0;
    Check(cyxwiz::LoaderSettingsConflict(settings, false, 32).empty(), "a batch by length with a length is fine");
    settings.batch_length = 0.0;
    Check(!cyxwiz::LoaderSettingsConflict(settings, false, 32).empty(), "and without one is refused");
}

// The node declares each setting once, and its default for a new node reads
// back as the setting off, but for similar lengths (off in a saved graph).
void TestDeclared() {
    auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
    if (!registry.IsInitialized()) registry.Initialize();
    const auto* metadata = registry.GetMetadata(::gui::NodeType::DataLoader);
    Check(metadata != nullptr, "the Data Loader is declared");
    if (!metadata) return;
    std::map<std::string, std::string> defaults;
    std::map<std::string, std::string> absent;
    for (const auto& parameter : metadata->parameters) {
        Check(defaults.emplace(parameter.name, parameter.default_value).second, parameter.name + " is declared once");
        if (!parameter.absent_value.empty()) absent[parameter.name] = parameter.absent_value;
    }
    std::string error;
    LoaderSettings settings = Read(defaults, error);
    Check(error.empty(), "the defaults of a new node are read: " + error);
    Check(settings.similar_lengths, "a new node keeps similar lengths together");
    settings.similar_lengths = false;
    Check(settings == LoaderSettings{}, "and has every other setting off");
    Check(absent == std::map<std::string, std::string>{{"prefetch_factor", "0"}, {"similar_lengths", "false"}},
          "Properties shows what a graph saved without a setting does: no batches ahead, lengths as they come");
}

}  // namespace

int main() {
    TestAbsentIsOff();
    TestValues();
    TestRefusals();
    TestConflicts();
    TestDeclared();
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
