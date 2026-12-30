#include "generation_preview_presentation.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <map>
#include <regex>
#include <iomanip>
#include <sstream>
#include <string_view>
#include <tuple>

namespace cyxwiz {
namespace {

GenerationPreviewCheckKind CheckKindFromName(const std::string& name) {
    for (auto kind : {GenerationPreviewCheckKind::Contains, GenerationPreviewCheckKind::NotContains,
                      GenerationPreviewCheckKind::Regex, GenerationPreviewCheckKind::EndsWithStop})
        if (name == GenerationPreviewCheckKindName(kind)) return kind;
    return GenerationPreviewCheckKind::None;
}

std::vector<std::string> Words(const std::string& text) {
    std::vector<std::string> words;
    std::string word;
    for (unsigned char c : text) {
        if (std::isalnum(c) || c == '\'' || c >= 0x80) {
            word.push_back(static_cast<char>(c < 0x80 ? std::tolower(c) : c));
        } else if (!word.empty()) {
            words.push_back(std::move(word));
            word.clear();
        }
    }
    if (!word.empty()) words.push_back(std::move(word));
    return words;
}

std::string OneDecimal(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.1f", value);
    return buffer;
}

std::string Shown(const std::string& text) {
    std::string shown;
    for (char c : text) {
        if (c == '\n') shown += "\\n";
        else if (c == '\r') shown += "\\r";
        else if (c == '\t') shown += "\\t";
        else shown.push_back(c);
    }
    return shown;
}

std::string WithThousands(long long value) {
    std::string digits = std::to_string(value);
    for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<size_t>(i), ",");
    return digits;
}

int PointOrder(const std::string& point) { return point == "baseline" ? 0 : 1; }

std::string ReportStem(const std::string& point, int epoch, long long step) {
    if (point == "baseline" || point == "try" || point == "chat") return point;
    if (point == "step") return "step_" + std::to_string(step);
    return "epoch_" + std::to_string(epoch);
}

int PassNumber(const GenerationPreviewReport& report) {
    const auto stem = report.file.stem().u8string();
    const std::string name(stem.begin(), stem.end());
    const auto prefix = ReportStem(report.point, report.epoch, report.step) + "_";
    if (name.compare(0, prefix.size(), prefix) != 0) return 1;
    int pass = 0;
    const auto* end = name.data() + name.size();
    const auto parsed = std::from_chars(name.data() + prefix.size(), end, pass);
    return parsed.ec == std::errc{} && parsed.ptr == end && pass >= 2 ? pass : 1;
}

}  // namespace

std::optional<GenerationPreviewReport> LoadGenerationPreviewReport(const std::filesystem::path& path,
                                                                   std::string& error) {
    nlohmann::json document;
    try {
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            error = "cannot open " + path.string();
            return std::nullopt;
        }
        input >> document;
    } catch (const std::exception& exception) {
        error = path.filename().string() + " is not valid JSON (" + exception.what() + ")";
        return std::nullopt;
    }
    if (!document.is_object() || !document.contains("schema")) {
        error = path.filename().string() + " was written by an older Engine";
        return std::nullopt;
    }
    if (!document.at("schema").is_number_integer() || document.at("schema") != kGenerationPreviewReportSchema) {
        error = path.filename().string() + " has an unsupported report schema";
        return std::nullopt;
    }
    if (!document.contains("samples") || !document.at("samples").is_array()) {
        error = path.filename().string() + " has no samples array";
        return std::nullopt;
    }
    try {
        GenerationPreviewReport report;
        report.file = path;
        report.run_id = document.value("run_id", "");
        report.point = document.value("point", "epoch");
        report.epoch = document.value("epoch", 0);
        report.total_epochs = document.value("total_epochs", 0);
        report.step = document.value("step", 0LL);
        report.pass_number = PassNumber(report);
        report.weights = document.value("weights", "current");
        report.mode = document.value("mode", "continuation");
        report.chat_template = document.value("template", "");
        report.decoding = document.value("decoding", "greedy");
        report.temperature = document.value("temperature", 0.0f);
        report.top_k = document.value("top_k", 0);
        report.top_p = document.value("top_p", 1.0f);
        report.seed = document.value("seed", 0u);
        report.repetition_penalty = document.value("repetition_penalty", 1.0f);
        report.min_p = document.value("min_p", 0.0f);
        report.num_beams = document.value("num_beams", 1);
        report.length_penalty = document.value("length_penalty", 1.0f);
        report.frequency_penalty = document.value("frequency_penalty", 0.0f);
        report.presence_penalty = document.value("presence_penalty", 0.0f);
        report.no_repeat_ngram = document.value("no_repeat_ngram", 0);
        report.max_new_tokens = document.value("max_new_tokens", 0);
        report.context = document.value("context", 0);
        if (document.contains("stop_texts") && document.at("stop_texts").is_array())
            for (const auto& stop : document.at("stop_texts"))
                if (stop.is_string()) report.stop_texts.push_back(stop.get<std::string>());
        report.elapsed_ms = document.value("elapsed_ms", 0.0);
        report.cancelled = document.value("cancelled", false);
        if (document.contains("validation_loss") && document.at("validation_loss").is_number())
            report.validation_loss = document.at("validation_loss").get<double>();
        // value() would copy every sample including the two token arrays.
        const auto& samples = document.at("samples");
        report.samples.reserve(samples.size());
        for (const auto& item : samples) {
            GenerationPreviewSample sample;
            sample.prompt_index = item.value("prompt_index", 0);
            sample.sample_index = item.value("sample_index", 0);
            sample.prompt = item.value("prompt", "");
            sample.rendered_prompt = item.value("rendered_prompt", sample.prompt);
            sample.text = item.value("text", "");
            sample.stop_reason = item.value("stop_reason", "");
            sample.stop_text = item.value("stop_text", "");
            if (item.contains("prompt_token_ids") && item.at("prompt_token_ids").is_array())
                sample.prompt_tokens = static_cast<int>(item.at("prompt_token_ids").size());
            if (item.contains("new_token_ids") && item.at("new_token_ids").is_array())
                sample.new_tokens = static_cast<int>(item.at("new_token_ids").size());
            if (item.contains("check") && item.at("check").is_object()) {
                sample.check.kind = CheckKindFromName(item.at("check").value("kind", ""));
                sample.check.value = item.at("check").value("value", "");
            }
            sample.check_result = EvaluateGenerationPreviewCheck(sample.check, sample.text, sample.stop_reason);
            sample.repeated_phrase = DetectRepeatedPhrase(sample.text);
            report.samples.push_back(std::move(sample));
        }
        return report;
    } catch (const std::exception& exception) {
        error = path.filename().string() + " has an unexpected shape (" + exception.what() + ")";
        return std::nullopt;
    }
}

std::vector<GenerationPreviewReport> LoadGenerationPreviewReports(const std::filesystem::path& directory,
                                                                  std::vector<std::string>* skipped) {
    std::vector<GenerationPreviewReport> reports;
    ReloadGenerationPreviewReports({}, GenerationPreviewFolderStamp(directory), reports, skipped);
    return reports;
}

void ReloadGenerationPreviewReports(const GenerationPreviewFiles& previous, const GenerationPreviewFiles& current,
                                    std::vector<GenerationPreviewReport>& reports, std::vector<std::string>* skipped) {
    // Drop removed and superseded samples before parsing their replacements.
    // Keep the existing sample storage for unchanged reports.
    const auto find_file = [](const GenerationPreviewFiles& files, const auto& path) {
        return std::lower_bound(files.begin(), files.end(), path,
                                [](const auto& entry, const auto& key) { return entry.first < key; });
    };
    std::vector<bool> retained(current.size());
    reports.erase(std::remove_if(reports.begin(), reports.end(), [&](const auto& report) {
        const auto& path = report.file.native();
        const auto before = find_file(previous, path);
        const auto now = find_file(current, path);
        if (before == previous.end() || now == current.end() || now->first != path || *before != *now) return true;
        retained[static_cast<size_t>(now - current.begin())] = true;
        return false;
    }), reports.end());
    reports.reserve(current.size());
    for (size_t i = 0; i < current.size(); ++i) {
        if (retained[i]) continue;
        const std::filesystem::path path(current[i].first);
        std::string error;
        if (auto report = LoadGenerationPreviewReport(path, error)) {
            reports.push_back(std::move(*report));
        } else if (skipped) {
            skipped->push_back(error);
        }
    }
    std::sort(reports.begin(), reports.end(), [](const auto& a, const auto& b) {
        // Repeated passes in this directory use the same stem, then _2, _3, ... _10.
        // Compare length before spelling so the newest retry remains last.
        const auto key = [](const GenerationPreviewReport& r) {
            return std::make_tuple(PointOrder(r.point), r.epoch, r.step, r.file.native().size());
        };
        const auto left = key(a), right = key(b);
        return left == right ? a.file.native() < b.file.native() : left < right;
    });
}

std::vector<GenerationPreviewPair> CompareGenerationSamples(const GenerationPreviewReport& left,
                                                           const GenerationPreviewReport& right) {
    // A cancelled pass can be shorter on either side. A resumed run may
    // reuse a prompt number with different text. Keep those rows separate.
    using Key = std::tuple<int, int, std::string_view>;
    std::map<Key, GenerationPreviewPair> pairs;
    for (size_t i = 0; i < left.samples.size(); ++i) {
        const auto& s = left.samples[i];
        pairs[{s.prompt_index, s.sample_index, s.prompt}].left = i;
    }
    for (size_t i = 0; i < right.samples.size(); ++i) {
        const auto& s = right.samples[i];
        pairs[{s.prompt_index, s.sample_index, s.prompt}].right = i;
    }
    std::vector<GenerationPreviewPair> rows;
    rows.reserve(pairs.size());
    for (const auto& entry : pairs) rows.push_back(entry.second);
    return rows;
}

std::vector<GenerationPromptHistory> GenerationPromptHistories(const std::vector<GenerationPreviewReport>& reports) {
    std::map<std::pair<int, std::string_view>, size_t> index;
    std::vector<GenerationPromptHistory> histories;
    for (size_t r = 0; r < reports.size(); ++r) {
        const auto& samples = reports[r].samples;
        for (size_t i = 0; i < samples.size(); ++i) {
            const auto& s = samples[i];
            const auto [it, added] = index.try_emplace({s.prompt_index, s.prompt}, histories.size());
            if (added) histories.push_back({s.prompt_index, s.prompt, {}});
            histories[it->second].positions.emplace_back(r, i);
        }
    }
    return histories;
}

std::vector<GenerationPreviewRun> FindGenerationPreviewRuns(const std::filesystem::path& checkpoints_root) {
    namespace fs = std::filesystem;
    std::vector<GenerationPreviewRun> runs;
    std::error_code ec;
    if (checkpoints_root.empty() || !fs::is_directory(checkpoints_root, ec)) return runs;
    for (fs::recursive_directory_iterator it(checkpoints_root, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
        if (!it->is_directory(ec) || it->path().filename() != "generation_previews") continue;
        it.disable_recursion_pending();
        GenerationPreviewRun run;
        run.folder = it->path();
        run.run_id = it->path().parent_path().filename().string();
        run.graph = it->path().parent_path().parent_path().filename().string();
        std::error_code inner;
        for (fs::directory_iterator f(it->path(), inner), stop; !inner && f != stop; f.increment(inner)) {
            std::error_code status_error;
            if (f->path().extension() != ".json" || !f->is_regular_file(status_error)) continue;
            const auto time = f->last_write_time(status_error);
            // File times can predate the platform's file clock epoch.
            if (run.files == 0 || time > run.time) run.time = time;
            ++run.files;
        }
        if (run.files > 0) runs.push_back(std::move(run));
    }
    std::sort(runs.begin(), runs.end(), [](const auto& a, const auto& b) { return a.time > b.time; });
    return runs;
}

GenerationPreviewFiles GenerationPreviewFolderStamp(const std::filesystem::path& folder) {
    namespace fs = std::filesystem;
    std::error_code ec;
    GenerationPreviewFiles files;
    for (fs::directory_iterator f(folder, ec), stop; !ec && f != stop; f.increment(ec)) {
        std::error_code inner;
        if (f->path().extension() != ".json" || !f->is_regular_file(inner)) continue;
        const auto time = f->last_write_time(inner);
        if (inner) continue;
        const auto bytes = f->file_size(inner);
        if (!inner) files.emplace_back(f->path().native(), std::make_pair(time, bytes));
    }
    std::sort(files.begin(), files.end());
    return files;
}

bool ExportGenerationPreviewSamples(const std::vector<GenerationPreviewReport>& reports,
                                    const std::filesystem::path& path, std::string& error) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        error = "cannot write " + path.string();
        return false;
    }
    for (const auto& report : reports) {
        for (const auto& sample : report.samples) {
            nlohmann::json line = {{"run_id", report.run_id}, {"point", report.point}, {"epoch", report.epoch},
                                   {"step", report.step}, {"pass_number", report.pass_number},
                                   {"cancelled", report.cancelled}, {"weights", report.weights},
                                   {"prompt_index", sample.prompt_index}, {"sample_index", sample.sample_index},
                                   {"prompt", sample.prompt}, {"rendered_prompt", sample.rendered_prompt},
                                   {"output", sample.text}, {"stop_reason", sample.stop_reason},
                                   {"new_tokens", sample.new_tokens}};
            if (!sample.stop_text.empty()) line["stop_text"] = sample.stop_text;
            if (report.validation_loss) line["validation_loss"] = *report.validation_loss;
            if (sample.check.kind != GenerationPreviewCheckKind::None) {
                line["check"] = {{"kind", GenerationPreviewCheckKindName(sample.check.kind)},
                                 {"value", sample.check.value},
                                 {"passed", sample.check_result == GenerationPreviewCheckResult::Passed}};
            }
            output << line.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
        }
    }
    if (!output) {
        error = "writing " + path.string() + " failed";
        return false;
    }
    return true;
}

std::filesystem::path GenerationPreviewReportPath(const std::filesystem::path& directory, const std::string& point,
                                                  int epoch, long long step) {
    const auto stem = ReportStem(point, epoch, step);
    auto path = directory / (stem + ".json");
    std::error_code ec;
    for (int n = 2; std::filesystem::exists(path, ec); ++n) path = directory / (stem + "_" + std::to_string(n) + ".json");
    return path;
}

GenerationPreviewCheckResult EvaluateGenerationPreviewCheck(const GenerationPreviewCheck& check,
                                                            const std::string& text,
                                                            const std::string& stop_reason) {
    using Result = GenerationPreviewCheckResult;
    switch (check.kind) {
        case GenerationPreviewCheckKind::None:
            return Result::NotSet;
        case GenerationPreviewCheckKind::Contains:
            return text.find(check.value) != std::string::npos ? Result::Passed : Result::Failed;
        case GenerationPreviewCheckKind::NotContains:
            return text.find(check.value) == std::string::npos ? Result::Passed : Result::Failed;
        case GenerationPreviewCheckKind::Regex:
            try {
                return std::regex_search(text, std::regex(check.value)) ? Result::Passed : Result::Failed;
            } catch (const std::regex_error&) {
                return Result::Failed;
            }
        case GenerationPreviewCheckKind::EndsWithStop:
            return stop_reason == "eos" || stop_reason == "stop_text" ? Result::Passed : Result::Failed;
    }
    return Result::NotSet;
}

std::string DetectRepeatedPhrase(const std::string& text) {
    const auto words = Words(text);
    for (size_t n = 8; n >= 3; --n) {
        if (words.size() < n * 2) continue;
        const int needed = n >= 4 ? 2 : 3;
        std::map<std::string, std::pair<int, size_t>> seen;  // phrase -> (count, next free start)
        std::string best;
        int best_count = 0;
        for (size_t start = 0; start + n <= words.size(); ++start) {
            std::string phrase = words[start];
            for (size_t k = 1; k < n; ++k) phrase += " " + words[start + k];
            auto& [count, next_free] = seen[phrase];
            if (count > 0 && start < next_free) continue;  // Overlapping repeat.
            ++count;
            next_free = start + n;
            if (count >= needed && count > best_count) {
                best = phrase;
                best_count = count;
            }
        }
        if (!best.empty()) return best;
    }
    return {};
}

GenerationPreviewSummary SummarizeGenerationPreview(const GenerationPreviewReport& report) {
    GenerationPreviewSummary summary;
    for (const auto& sample : report.samples) {
        ++summary.samples;
        if (sample.check_result != GenerationPreviewCheckResult::NotSet) {
            ++summary.checks;
            if (sample.check_result == GenerationPreviewCheckResult::Passed) ++summary.checks_passed;
        }
        if (sample.stop_reason == "eos" || sample.stop_reason == "stop_text") ++summary.stopped_by_itself;
        if (!sample.repeated_phrase.empty()) ++summary.repeating;
    }
    return summary;
}

static std::string PointDescription(const GenerationPreviewReport& report) {
    if (report.point == "baseline") return "Before training";
    if (report.point == "try") return "Try: epoch " + std::to_string(report.epoch) + " " + report.weights + " weights";
    if (report.point == "chat")
        return report.epoch > 0 ? "Chat: epoch " + std::to_string(report.epoch) + " " + report.weights + " weights"
                                : "Chat";
    if (report.point == "step")
        return "Step " + WithThousands(report.step) + " (epoch " + std::to_string(report.epoch + 1) + ")";
    if (report.total_epochs > 0)
        return "Epoch " + std::to_string(report.epoch) + " of " + std::to_string(report.total_epochs);
    return "Epoch " + std::to_string(report.epoch);
}

std::string GenerationPreviewPointLabel(const GenerationPreviewReport& report) {
    auto label = PointDescription(report);
    if (report.pass_number > 1) label += " · pass " + std::to_string(report.pass_number);
    if (report.cancelled) label += " · cancelled";
    return label;
}

std::string GenerationPreviewStopLabel(const GenerationPreviewSample& sample, int max_new_tokens) {
    const std::string tokens = std::to_string(sample.new_tokens) + " tokens";
    if (sample.stop_reason == "eos") return "Stopped by itself · " + tokens;
    if (sample.stop_reason == "stop_text") return "Stopped at \"" + Shown(sample.stop_text) + "\" · " + tokens;
    if (sample.stop_reason == "max_tokens") return "Hit the " + std::to_string(max_new_tokens) + "-token limit";
    if (sample.stop_reason == "user_cancel") return "Cancelled · " + tokens;
    return "Failed";
}

std::string GenerationPreviewCheckLabel(const GenerationPreviewSample& sample) {
    if (sample.check_result == GenerationPreviewCheckResult::NotSet) return {};
    if (sample.check_result == GenerationPreviewCheckResult::Passed) return "Check passed";
    switch (sample.check.kind) {
        case GenerationPreviewCheckKind::Contains: return "No \"" + sample.check.value + "\"";
        case GenerationPreviewCheckKind::NotContains: return "Has \"" + sample.check.value + "\"";
        case GenerationPreviewCheckKind::Regex: return "Pattern not found";
        case GenerationPreviewCheckKind::EndsWithStop: return "Did not stop by itself";
        default: return "Check failed";
    }
}

std::string GenerationPreviewHowLine(const GenerationPreviewReport& report) {
    std::string line = report.mode == "chat" ? "chat" : "continuation";
    if (report.mode == "chat" && !report.chat_template.empty()) {
        for (auto value : {GenerationPreviewTemplate::RoleLines, GenerationPreviewTemplate::ChatML,
                           GenerationPreviewTemplate::Llama3})
            if (report.chat_template == GenerationPreviewTemplateName(value)) {
                std::string label = GenerationPreviewTemplateLabel(value);
                label[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(label[0])));
                line += " (" + label + ")";
            }
    }
    if (report.decoding == "sampling") {
        std::ostringstream sampling;
        sampling << " · sampling t=" << report.temperature;
        if (report.top_k > 0) sampling << " k=" << report.top_k;
        if (report.top_p < 1.0f) sampling << " p=" << report.top_p;
        if (report.min_p > 0.0f) sampling << " min-p=" << report.min_p;
        sampling << " seed " << report.seed;
        line += sampling.str();
    } else if (report.decoding == "beam") {
        line += " · beam search " + std::to_string(report.num_beams) + " beams";
    } else {
        line += " · greedy";
    }
    if (report.repetition_penalty > 1.0f) {
        std::ostringstream penalty;
        penalty << " · repetition penalty " << report.repetition_penalty;
        line += penalty.str();
    }
    line += " · up to " + std::to_string(report.max_new_tokens) + " new tokens · " +
            (report.weights == "best" ? "best weights" : "current weights");
    return line;
}

std::vector<std::string> GenerationPreviewLogLines(const GenerationPreviewReport& report) {
    std::vector<std::string> lines;
    std::string point = report.point == "baseline" ? "before training"
                        : report.point == "try"    ? "try with epoch " + std::to_string(report.epoch) + " " +
                                                         report.weights + " weights"
                        : report.point == "chat"   ? std::string("chat")
                        : report.point == "step"   ? "step " + WithThousands(report.step)
                                                   : "epoch " + std::to_string(report.epoch) +
                                                         (report.total_epochs > 0 ? "/" + std::to_string(report.total_epochs) : "");
    size_t prompts = 0;
    for (const auto& sample : report.samples) prompts = std::max(prompts, static_cast<size_t>(sample.prompt_index + 1));
    lines.push_back("Generation · " + point + " · " + GenerationPreviewHowLine(report) + " · " +
                    std::to_string(prompts) + (prompts == 1 ? " prompt" : " prompts") + " · " +
                    OneDecimal(report.elapsed_ms / 1000.0) + " s" + (report.cancelled ? " · cancelled" : ""));
    bool several = false;
    for (const auto& sample : report.samples) several = several || sample.sample_index > 0;
    for (const auto& sample : report.samples) {
        std::string line = "  " + std::to_string(sample.prompt_index + 1);
        if (several) line += "." + std::to_string(sample.sample_index + 1);
        if (sample.stop_reason == "max_tokens") line += "  limit " + std::to_string(report.max_new_tokens);
        else if (sample.stop_reason == "eos") line += "  stopped " + std::to_string(sample.new_tokens);
        else if (sample.stop_reason == "stop_text") line += "  stopped at \"" + Shown(sample.stop_text) + "\"";
        else if (sample.stop_reason == "user_cancel") line += "  cancelled";
        else if (sample.stop_reason == "error") line += "  failed";
        else line += "  " + sample.stop_reason;
        if (!sample.repeated_phrase.empty()) line += " · repeats";
        if (sample.check_result == GenerationPreviewCheckResult::Passed) line += " · check passed";
        if (sample.check_result == GenerationPreviewCheckResult::Failed) line += " · check failed";
        line += "  \"" + GenerationPreviewExcerpt(sample.text, 70) + "\"";
        lines.push_back(std::move(line));
    }
    const auto summary = SummarizeGenerationPreview(report);
    std::string tail = "  ";
    if (summary.checks > 0)
        tail += "checks " + std::to_string(summary.checks_passed) + "/" + std::to_string(summary.checks) + " · ";
    tail += "stopped by itself " + std::to_string(summary.stopped_by_itself) + "/" + std::to_string(summary.samples) +
            " · repeating " + std::to_string(summary.repeating) + "/" + std::to_string(summary.samples);
    if (!report.file.empty()) tail += " · saved " + report.file.parent_path().filename().string() + "/" +
                                      report.file.filename().string();
    lines.push_back(std::move(tail));
    return lines;
}

std::string GenerationPreviewExcerpt(const std::string& text, size_t max_chars) {
    std::string out;
    size_t chars = 0;
    bool cut = false;
    bool space = false;
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        const size_t length = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            space = !out.empty();
            ++i;
            continue;
        }
        if (chars + (space ? 1 : 0) >= max_chars) {
            cut = true;
            break;
        }
        if (space) {
            out.push_back(' ');
            ++chars;
            space = false;
        }
        out.append(text, i, std::min(length, text.size() - i));
        ++chars;
        i += length;
    }
    if (cut) out += "...";  // ASCII: the Console font has no U+2026
    return out;
}

std::string GenerationPreviewDecodingText(const GenerationPreviewReport& report) {
    const auto number = [](float value) {
        std::ostringstream out;
        out << std::fixed << std::setprecision(value == static_cast<int>(value) ? 1 : 2) << value;
        return out.str();
    };
    std::string text;
    if (report.decoding == "sampling") {
        text = "sampling, temperature " + number(report.temperature);
        if (report.top_k > 0) text += ", top-k " + std::to_string(report.top_k);
        if (report.top_p < 1.0f) text += ", top-p " + number(report.top_p);
        if (report.min_p > 0.0f) text += ", min-p " + number(report.min_p);
        text += ", seed " + std::to_string(report.seed);
    } else if (report.decoding == "beam") {
        text = "beam search, " + std::to_string(report.num_beams) + " beams, length penalty " +
               number(report.length_penalty);
    } else {
        text = "greedy";
    }
    if (report.repetition_penalty > 1.0f) text += ", repetition penalty " + number(report.repetition_penalty);
    if (report.frequency_penalty > 0.0f) text += ", frequency penalty " + number(report.frequency_penalty);
    if (report.presence_penalty > 0.0f) text += ", presence penalty " + number(report.presence_penalty);
    if (report.no_repeat_ngram > 0) text += ", no repeated " + std::to_string(report.no_repeat_ngram) + "-grams";
    return text;
}

namespace {

std::string Trimmed(float value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << value;
    std::string text = out.str();
    while (!text.empty() && text.back() == '0') text.pop_back();
    if (!text.empty() && text.back() == '.') text.pop_back();
    return text.empty() ? "0" : text;
}

std::string Quoted(const std::string& text) { return "\"" + Shown(text) + "\""; }

std::string Lowered(const std::string& text) {
    std::string out = text;
    for (auto& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

int PromptCount(const GenerationPreviewReport& report) {
    int prompts = 0;
    for (const auto& s : report.samples) prompts = std::max(prompts, s.prompt_index + 1);
    return prompts;
}

int SamplesPerPrompt(const GenerationPreviewReport& report) {
    int per = 0;
    for (const auto& s : report.samples) per = std::max(per, s.sample_index + 1);
    return per;
}

std::string PointPhrase(const GenerationPreviewReport& report) {
    if (report.point == "baseline") return "Before training, with the untrained weights,";
    const std::string weights = report.weights == "best" ? "with the best weights so far," : "with the weights at that moment,";
    if (report.point == "step")
        return "After step " + WithThousands(report.step) + " (epoch " + std::to_string(report.epoch + 1) + "), " + weights;
    if (report.point == "try")
        return "From the checkpoint of epoch " + std::to_string(report.epoch) + " (" + report.weights + " weights),";
    if (report.point == "chat") return "In the chat view,";
    if (report.total_epochs > 0)
        return "After epoch " + std::to_string(report.epoch) + " of " + std::to_string(report.total_epochs) + ", " + weights;
    return "After epoch " + std::to_string(report.epoch) + ", " + weights;
}

std::string LowerPointLabel(const GenerationPreviewReport& report) {
    std::string label = GenerationPreviewPointLabel(report);
    if (!label.empty()) label[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(label[0])));
    return label;
}

}  // namespace

std::string GenerationPreviewHowSentence(const GenerationPreviewReport& report) {
    std::string s = PointPhrase(report) + " the model wrote up to " + std::to_string(report.max_new_tokens) +
                    " new tokens for each of " + std::to_string(PromptCount(report)) +
                    (PromptCount(report) == 1 ? " prompt" : " prompts");
    if (SamplesPerPrompt(report) > 1) s += ", " + std::to_string(SamplesPerPrompt(report)) + " times each";
    if (report.decoding == "sampling") {
        s += ", sampling at temperature " + Trimmed(report.temperature);
        if (report.top_k > 0) s += " from the " + std::to_string(report.top_k) + " most likely tokens";
        if (report.top_p < 1.0f) s += std::string(report.top_k > 0 ? " within" : " from") + " the top-p mass " + Trimmed(report.top_p);
        if (report.min_p > 0.0f) s += ", min-p " + Trimmed(report.min_p);
        s += " (seed " + std::to_string(report.seed) + ")";
    } else if (report.decoding == "beam") {
        s += ", by beam search with " + std::to_string(report.num_beams) + " beams";
    } else {
        s += ", taking the most likely token each time (greedy)";
    }
    std::vector<std::string> penalties;
    if (report.repetition_penalty > 1.0f) penalties.push_back("a repetition penalty of " + Trimmed(report.repetition_penalty));
    if (report.frequency_penalty > 0.0f) penalties.push_back("a frequency penalty of " + Trimmed(report.frequency_penalty));
    if (report.presence_penalty > 0.0f) penalties.push_back("a presence penalty of " + Trimmed(report.presence_penalty));
    if (report.no_repeat_ngram > 0) penalties.push_back("no repeated " + std::to_string(report.no_repeat_ngram) + "-grams");
    if (!penalties.empty()) {
        s += ", with ";
        for (size_t i = 0; i < penalties.size(); ++i)
            s += (i == 0 ? "" : i + 1 == penalties.size() ? " and " : ", ") + penalties[i];
    }
    s += ".";
    s += " It stopped at the end token";
    if (!report.stop_texts.empty()) {
        s += " or at ";
        for (size_t i = 0; i < report.stop_texts.size(); ++i)
            s += (i == 0 ? "" : i + 1 == report.stop_texts.size() ? " or " : ", ") + Quoted(report.stop_texts[i]);
    }
    s += ".";
    if (report.context > 0) s += " The prompt and the text together fit in " + std::to_string(report.context) + " tokens.";
    if (report.elapsed_ms > 0) s += " This took " + OneDecimal(report.elapsed_ms / 1000.0) + " s.";
    return s;
}

std::string GenerationPreviewReproduceNote(const GenerationPreviewReport& report) {
    if (report.decoding == "sampling")
        return "The same seed gives the same text on the served model, so a sample here can be reproduced "
               "with the generate route.";
    if (report.decoding == "beam") return "Beam search is deterministic: the served model gives the same text for the same prompt.";
    return "Greedy decoding is deterministic: the served model gives the same text for the same prompt.";
}

std::string GenerationPreviewEndMark(const GenerationPreviewSample& sample, int max_new_tokens) {
    // Square brackets: the fixed-width font has no angle quotation marks.
    const std::string open = "[";
    const std::string close = "]";
    if (sample.stop_reason == "eos") return open + "end" + close;
    if (sample.stop_reason == "stop_text") return open + "stopped at " + Quoted(sample.stop_text) + close;
    if (sample.stop_reason == "max_tokens") return open + "cut at " + std::to_string(max_new_tokens) + " tokens" + close;
    if (sample.stop_reason == "user_cancel") return open + "cancelled" + close;
    return open + "failed" + close;
}

int CountPhrase(const std::string& text, const std::string& phrase) {
    if (phrase.empty()) return 0;
    const std::string haystack = Lowered(text);
    const std::string needle = Lowered(phrase);
    int count = 0;
    for (size_t at = haystack.find(needle); at != std::string::npos; at = haystack.find(needle, at + needle.size()))
        ++count;
    return count;
}

std::vector<GenerationPreviewVerdictLine> GenerationPreviewVerdict(const GenerationPreviewSample& sample,
                                                                   const GenerationPreviewReport& report) {
    using Tone = GenerationPreviewVerdictLine::Tone;
    std::vector<GenerationPreviewVerdictLine> lines;
    const std::string after = " after " + std::to_string(sample.new_tokens) + (sample.new_tokens == 1 ? " token" : " tokens");
    const bool cut = sample.stop_reason == "max_tokens";
    if (sample.stop_reason == "eos") lines.push_back({Tone::Good, "Stopped by itself" + after});
    else if (sample.stop_reason == "stop_text") lines.push_back({Tone::Good, "Stopped at " + Quoted(sample.stop_text) + after});
    else if (cut) lines.push_back({Tone::Caution, "Cut at the " + std::to_string(report.max_new_tokens) + "-token budget"});
    else if (sample.stop_reason == "user_cancel") lines.push_back({Tone::Muted, "Cancelled" + after});
    else lines.push_back({Tone::Bad, "Failed"});

    const bool repeats = !sample.repeated_phrase.empty();
    if (repeats) {
        const int times = std::max(2, CountPhrase(sample.text, sample.repeated_phrase));
        lines.push_back({Tone::Caution, "Repeats " + Quoted(sample.repeated_phrase) + " " + std::to_string(times) + " times"});
    }

    if (sample.check_result != GenerationPreviewCheckResult::NotSet) {
        const bool passed = sample.check_result == GenerationPreviewCheckResult::Passed;
        std::string why;
        switch (sample.check.kind) {
            case GenerationPreviewCheckKind::Contains:
                why = passed ? "the sample contains " + Quoted(sample.check.value) : "no " + Quoted(sample.check.value) + " in the sample";
                break;
            case GenerationPreviewCheckKind::NotContains:
                why = passed ? "the sample avoids " + Quoted(sample.check.value) : Quoted(sample.check.value) + " appears in the sample";
                break;
            case GenerationPreviewCheckKind::Regex:
                why = std::string("the pattern ") + sample.check.value + (passed ? " matched" : " did not match");
                break;
            case GenerationPreviewCheckKind::EndsWithStop:
                why = passed ? "it stopped by itself" : "it ran to the budget";
                break;
            default:
                why = passed ? "" : "";
        }
        lines.push_back({passed ? Tone::Good : Tone::Bad,
                         std::string(passed ? "Check passed" : "Check failed") + (why.empty() ? "" : ": " + why)});
    }

    const bool sampling = report.decoding == "sampling";
    if (cut && repeats && sampling)
        lines.push_back({Tone::Muted, "Repeating until the budget under sampling points to the model, not to the decoding."});
    else if (cut && repeats)
        lines.push_back({Tone::Muted, "Repeating until the budget under greedy decoding can be a decoding matter: "
                                      "sampling or a repetition penalty on the served model tells."});
    else if (cut)
        lines.push_back({Tone::Muted, "The budget ended it; a larger budget would show whether it stops by itself."});
    else if (sample.stop_reason == "eos" && sample.text.empty())
        lines.push_back({Tone::Muted, "The model stopped at once: an empty answer."});
    return lines;
}

std::vector<GenerationPreviewTile> GenerationPreviewTiles(const std::vector<GenerationPreviewReport>& reports,
                                                          size_t index) {
    std::vector<GenerationPreviewTile> tiles;
    if (index >= reports.size()) return tiles;
    const auto& report = reports[index];
    const auto summary = SummarizeGenerationPreview(report);
    const GenerationPreviewReport* base = index > 0 && reports[0].point == "baseline" ? &reports[0] : nullptr;
    const GenerationPreviewReport* previous = index > 0 ? &reports[index - 1] : nullptr;
    const std::string of = "of " + std::to_string(summary.samples);

    {
        GenerationPreviewTile tile{"Stopped by themselves", std::to_string(summary.stopped_by_itself), of, ""};
        if (summary.samples == 0) tile.note = "No samples in this pass.";
        else if (summary.stopped_by_itself == summary.samples) tile.note = "Every sample ended before the budget.";
        else if (summary.stopped_by_itself == 0) tile.note = "No sample ended before the budget.";
        else tile.note = "The other " + std::to_string(summary.samples - summary.stopped_by_itself) + " ran to the budget.";
        if (base) {
            const auto b = SummarizeGenerationPreview(*base);
            tile.note += " The base model: " + std::to_string(b.stopped_by_itself) + " of " + std::to_string(b.samples) + ".";
        }
        tiles.push_back(tile);
    }
    {
        GenerationPreviewTile tile{"Checks passed", "", "", ""};
        if (summary.checks == 0) {
            tile.value = "none";
            tile.unit = "set";
            tile.note = "Set a check per prompt on the Data Loader's Generation tab to score the samples.";
        } else {
            tile.value = std::to_string(summary.checks_passed);
            tile.unit = "of " + std::to_string(summary.checks);
            std::vector<std::string> kinds;
            const auto add = [&kinds](const std::string& kind) {
                if (std::find(kinds.begin(), kinds.end(), kind) == kinds.end()) kinds.push_back(kind);
            };
            for (const auto& s : report.samples) {
                switch (s.check.kind) {
                    case GenerationPreviewCheckKind::Contains: add("contains its expected text"); break;
                    case GenerationPreviewCheckKind::NotContains: add("avoids its unwanted text"); break;
                    case GenerationPreviewCheckKind::Regex: add("matches its pattern"); break;
                    case GenerationPreviewCheckKind::EndsWithStop: add("stops by itself"); break;
                    default: break;
                }
            }
            tile.note = "A check passes when the sample ";
            for (size_t i = 0; i < kinds.size(); ++i)
                tile.note += (i == 0 ? "" : i + 1 == kinds.size() ? " or " : ", ") + kinds[i];
            tile.note += ".";
            if (previous) {
                const auto p = SummarizeGenerationPreview(*previous);
                if (p.checks > 0)
                    tile.note += " " + GenerationPreviewPointLabel(*previous) + ": " + std::to_string(p.checks_passed) +
                                 " of " + std::to_string(p.checks) + ".";
            }
        }
        tiles.push_back(tile);
    }
    {
        GenerationPreviewTile tile{"Repeating", std::to_string(summary.repeating), of, ""};
        if (summary.repeating == 0) {
            tile.note = "No sample repeats a phrase of three words or more.";
        } else {
            for (const auto& s : report.samples) {
                if (s.repeated_phrase.empty()) continue;
                const int times = std::max(2, CountPhrase(s.text, s.repeated_phrase));
                tile.note = (summary.repeating == 1 ? "One sample" : "Sample " + std::to_string(s.prompt_index + 1) +
                                                                        "." + std::to_string(s.sample_index + 1)) +
                            " repeats " + Quoted(s.repeated_phrase) + " " + std::to_string(times) + " times.";
                break;
            }
            tile.note += report.decoding == "sampling"
                             ? " Repetition under sampling points to a weak model, not to decoding."
                             : " Under greedy decoding a repetition penalty may be enough; sampling tells.";
        }
        tiles.push_back(tile);
    }
    {
        GenerationPreviewTile tile{"Validation loss", "", "", ""};
        if (!report.validation_loss) {
            tile.value = "not run";
            tile.note = report.point == "baseline" ? "The base model was not validated." : "This pass had no validation.";
        } else {
            char buffer[32];
            std::snprintf(buffer, sizeof(buffer), "%.4f", *report.validation_loss);
            tile.value = buffer;
            tile.unit = "per token";
            tile.note = "Mean loss per token on the validation split at this point.";
            if (previous && previous->validation_loss) {
                std::snprintf(buffer, sizeof(buffer), "%.4f", *previous->validation_loss);
                tile.note += std::string(*report.validation_loss <= *previous->validation_loss ? " Down from " : " Up from ") +
                             buffer + " " + LowerPointLabel(*previous) + ".";
            }
        }
        tiles.push_back(tile);
    }
    return tiles;
}

std::string GenerationPreviewMarkdown(const std::vector<GenerationPreviewReport>& reports, size_t index) {
    if (index >= reports.size()) return {};
    const auto& report = reports[index];
    std::string md = "# Generation previews \xC2\xB7 " + GenerationPreviewPointLabel(report) + " \xC2\xB7 " + report.run_id + "\n\n";
    md += GenerationPreviewHowSentence(report) + " " + GenerationPreviewReproduceNote(report) + "\n\n";
    for (const auto& tile : GenerationPreviewTiles(reports, index))
        md += "- **" + tile.label + "**: " + tile.value + (tile.unit.empty() ? "" : " " + tile.unit) + ". " + tile.note + "\n";
    int last_prompt = -1;
    for (const auto& s : report.samples) {
        if (s.prompt_index != last_prompt) {
            last_prompt = s.prompt_index;
            md += "\n## Prompt " + std::to_string(s.prompt_index + 1) + "\n\n```text\n" + s.rendered_prompt + "\n```\n";
        }
        md += "\n### Sample " + std::to_string(s.sample_index + 1) + "\n\n```text\n" + s.text +
              GenerationPreviewEndMark(s, report.max_new_tokens) + "\n```\n\n";
        for (const auto& line : GenerationPreviewVerdict(s, report)) md += "- " + line.text + "\n";
    }
    return md;
}

}  // namespace cyxwiz
