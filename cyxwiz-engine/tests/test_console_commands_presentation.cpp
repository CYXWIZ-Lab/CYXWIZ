#include "../src/core/console_commands_presentation.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

// Excerpts of the real command help (runtime_console_commands.cpp).
std::vector<cyxwiz::commands::CommandSource> Sources() {
    return {
        {"help", "help [command]", "Show command help",
         "Usage:\n  help\n  help <command>\nExamples:\n  help show\n  help filter"},
        {"clear", "clear", "Clear this Console view",
         "Clears only the visible Console transcript.\nExample:\n  clear"},
        {"pip", "pip <arguments>", "Run project-environment pip asynchronously",
         "Runs pip only from the active project's virtual environment.\n"
         "Examples:\n  pip list\n  pip show numpy"},
        {"show", "show logs|errors|code|codes|training|device|backend|run|materialization ...",
         "Query bounded runtime diagnostics",
         "Log queries are read-only.\nForms:\n"
         "  show logs last <n>\n  show logs errors\n  show logs warnings\n"
         "  show logs where <filter>\n  show logs grep <text>\n"
         "  show training current|last|trace\n"
         "  show device active|available|queued\n"
         "  show device route <backend>:<id>\n"
         "  show backend support-bundle [1-100]\n"
         "  show backend packs  Installed GPU packs and their state\n"
         "Examples:\n  show logs last 50\n  show device active"},
    };
}

size_t Find(const std::vector<cyxwiz::commands::CommandForm>& forms, const std::string& form) {
    for (size_t i = 0; i < forms.size(); ++i)
        if (forms[i].form == form) return i;
    return forms.size();
}

void TestForms() {
    using namespace cyxwiz::commands;
    const auto forms = BuildCommandForms(Sources());
    Check(Find(forms, "help") < forms.size() && Find(forms, "help <command>") < forms.size(),
          "help forms from Usage:");
    Check(Find(forms, "clear") < forms.size(), "usage line when no forms listed");
    Check(Find(forms, "pip <arguments>") < forms.size(), "pip usage");
    Check(Find(forms, "show logs last <n>") < forms.size(), "show forms from Forms:");
    Check(Find(forms, "show training last") < forms.size() &&
              Find(forms, "show training trace") < forms.size(),
          "alternatives expanded");
    Check(Find(forms, "show device queued") < forms.size(), "device alternatives");
    Check(Find(forms, "show logs last 50") == forms.size(), "examples are not forms");
    Check(Find(forms, "show logs|errors|code|codes|training|device|backend|run|materialization ...") ==
              forms.size(),
          "summary usage skipped when forms exist");
    const auto& last = forms[Find(forms, "show logs last <n>")];
    Check(last.insert_text == "show logs last " && !last.complete, "insert up to placeholder");
    Check(last.description == "Newest n events (1-1000)", "known form description");
    const auto& errors = forms[Find(forms, "show logs errors")];
    Check(errors.complete && errors.insert_text == "show logs errors", "complete form");
    Check(forms[Find(forms, "show backend packs")].description ==
              "Installed GPU packs and their state",
          "description written beside the form wins");
    const auto& bundle = forms[Find(forms, "show backend support-bundle [1-100]")];
    Check(bundle.insert_text == "show backend support-bundle ", "optional placeholder");
    Check(forms[Find(forms, "show device route <backend>:<id>")].description ==
              "Query bounded runtime diagnostics",
          "fallback description");
}

void TestMatching() {
    using namespace cyxwiz::commands;
    const auto forms = BuildCommandForms(Sources());
    const auto matches = MatchForms(forms, "show logs w");
    Check(matches.size() == 2 && forms[matches[0]].form == "show logs warnings" &&
              forms[matches[1]].form == "show logs where <filter>",
          "prefix matches in order");
    Check(MatchForms(forms, "").empty(), "empty input matches nothing");
    Check(MatchForms(forms, "SHOW LOGS L").size() == 1, "case-insensitive");
    Check(MatchForms(forms, "show logs errors").empty(), "complete input closes the list");
    Check(MatchForms(forms, "show logs where level>=warn").empty(), "past placeholder");
    const auto usage = UsageFormFor(forms, "show logs where level>=warn");
    Check(usage && forms[*usage].form == "show logs where <filter>", "usage for typed form");
    const auto name_usage = UsageFormFor(forms, "show nonsense");
    Check(name_usage && forms[*name_usage].command == "show", "usage by command name");
    Check(!UsageFormFor(forms, "frobnicate"), "unknown command");
    Check(CommandName("  Show logs") == "show", "command name");
}

void TestOutput() {
    using namespace cyxwiz::commands;
    cyxwiz::RuntimeLogEvent event;
    event.source = "plugin.mujoco";
    event.primary_error_code = "CW-S-0501";
    event.run_id = "train-1";
    event.backend = "arrayfire_oneapi";
    event.device_id = 0;
    event.details = {{"probe_stage", "metadata"}};
    Check(EventFieldsLine(event) ==
              "source plugin.mujoco \xC2\xB7 code CW-S-0501 \xC2\xB7 run train-1 \xC2\xB7 backend arrayfire_oneapi "
              "\xC2\xB7 device 0 \xC2\xB7 probe_stage metadata",
          "fields line");
    Check(EventFieldsLine(cyxwiz::RuntimeLogEvent{}).empty(), "no fields");
    const auto json = FindJsonPayload(
        "Generation sample: point=epoch epoch=4 prompt=1 sample=1 "
        "{\"prompt\":\"q {x}\",\"new_token_ids\":[4,5],\"stop_reason\":\"eos\"}");
    Check(json && json->before == "Generation sample: point=epoch epoch=4 prompt=1 sample=1" &&
              json->entries == 3 && json->pretty.find("\n  \"new_token_ids\": [4, 5],\n") != std::string::npos,
          "json payload found after its text");
    Check(!FindJsonPayload("Loaded {3} nodes").has_value(), "braces that are not JSON");
    Check(!FindJsonPayload("plain message").has_value(), "no payload");
    const auto summary =
        PrettySummary("Logs: matched=167 showing=5 scanned=167 retained=167 evicted=0");
    Check(summary && *summary ==
                         "Matched 167 \xC2\xB7 showing 5 \xC2\xB7 scanned 167 \xC2\xB7 "
                         "retained 167 \xC2\xB7 evicted 0",
          "summary");
    Check(!PrettySummary("Active device: x").has_value(), "not a summary");
}

void TestStatus() {
    using namespace cyxwiz::commands;
    auto status = BuildBlockStatus(false, true, false, 0.012, 5);
    Check(status.kind == BlockStatus::Kind::Ok && status.text == "done \xC2\xB7 5 rows \xC2\xB7 12 ms",
          "done with rows and duration: " + status.text);
    status = BuildBlockStatus(false, true, false, -1.0, 1);
    Check(status.text == "done \xC2\xB7 1 row", "one row, duration not measured");
    status = BuildBlockStatus(false, true, false, -1.0, 0);
    Check(status.text == "done", "plain success");
    status = BuildBlockStatus(false, false, false, 0.001, 0);
    Check(status.kind == BlockStatus::Kind::Error && status.text == "error", "error");
    status = BuildBlockStatus(false, false, false, 0.001, 0, true);
    Check(status.kind == BlockStatus::Kind::Error && status.text == "unknown command", "unknown");
    status = BuildBlockStatus(true, true, false, 12.4, 0);
    Check(status.kind == BlockStatus::Kind::Running && status.text == "running \xC2\xB7 12 s",
          "running");
    status = BuildBlockStatus(false, false, true, 0, 0);
    Check(status.kind == BlockStatus::Kind::Cancelled, "cancelled");
    Check(FormatElapsed(125) == "2 min 05 s" && FormatElapsed(0.84) == "0.8 s", "elapsed");
    Check(FormatDuration(0.0004) == "<1 ms" && FormatDuration(0.0123) == "12 ms" &&
              FormatDuration(2.5) == "2.5 s",
          "duration");
}

void TestUnknownHint() {
    using namespace cyxwiz::commands;
    const auto forms = BuildCommandForms(Sources());
    auto hint = HintForUnknownCommand(forms, "logs tail");
    Check(hint.missing == "logs", "the word not known");
    Check(hint.suggestion == "show logs last <n>" && hint.suggestion_insert == "show logs last " &&
              hint.help_command == "help show",
          "a word the forms share picks the first shortest form: " + hint.suggestion);
    hint = HintForUnknownCommand(forms, "hlep");
    Check(hint.suggestion == "help" && hint.help_command == "help help", "a misspelling: " + hint.suggestion);
    hint = HintForUnknownCommand(forms, "device active");
    Check(hint.suggestion == "show device active", "two shared words beat one: " + hint.suggestion);
    hint = HintForUnknownCommand(forms, "frobnicate");
    Check(hint.suggestion.empty() && hint.help_command == "help", "nothing close");
    Check(IsUnknownCommandLine("Unknown command: logs") && !IsUnknownCommandLine("Usage: show"),
          "the service's unknown line");
}

void TestEventTable() {
    using namespace cyxwiz::commands;
    cyxwiz::RuntimeLogEvent a;
    a.source = "cyxwiz";
    a.run_id = "train-1";
    cyxwiz::RuntimeLogEvent b;
    b.source = "cyxwiz";
    b.primary_error_code = "CW-D-0412";
    cyxwiz::RuntimeLogEvent c;
    c.source = "plugin.x";
    c.run_id = "train-2";
    auto columns = ColumnsForEvents({&a, &b});
    Check(columns.run && columns.code && !columns.source, "run and code columns, no source");
    columns = ColumnsForEvents({&c});
    Check(columns.source && !columns.code, "a plugin source makes the column");
    Check(SharedRunId({&a, &b}) == "train-1", "rows without a run do not break the shared run");
    Check(SharedRunId({&a, &c}).empty(), "two runs share none");
    Check(SharedRunId({&b}).empty(), "no run at all");
    Check(FilterWithRun("", "train-1") == "run = \"train-1\"", "run alone");
    Check(FilterWithRun(" level >= warn ", "train-1") == "(level >= warn) and run = \"train-1\"",
          "run joined to a filter: " + FilterWithRun(" level >= warn ", "train-1"));
}

}  // namespace

int main() {
    TestForms();
    TestMatching();
    TestOutput();
    TestStatus();
    TestUnknownHint();
    TestEventTable();
    if (failures) {
        std::cerr << failures << " console commands presentation check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "Console commands presentation tests passed\n";
    return EXIT_SUCCESS;
}
