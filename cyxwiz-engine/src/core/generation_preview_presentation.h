#pragma once

#include "training_generation_preview_settings.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

// One presentation model for generation previews (TOFIX159 A1): the Training
// Dashboard's Generations view, Data Studio Results and the Console block all
// read the run's reports through it, so they agree on wording. Pure: no ImGui.

enum class GenerationPreviewCheckResult { NotSet, Passed, Failed };

struct GenerationPreviewSample {
    int prompt_index = 0;  // From 0.
    int sample_index = 0;  // From 0; above 0 only when sampling several per prompt.
    std::string prompt;            // As entered (the user message in chat mode).
    std::string rendered_prompt;   // As the model saw it.
    std::string text;              // Generated text, a matched stop text cut off.
    std::string stop_reason;       // max_tokens | eos | stop_text | user_cancel | error
    std::string stop_text;         // The stop text that matched.
    int prompt_tokens = 0;
    int new_tokens = 0;
    GenerationPreviewCheck check;
    GenerationPreviewCheckResult check_result = GenerationPreviewCheckResult::NotSet;
    std::string repeated_phrase;   // Empty when no phrase repeats.
};

// One generation pass: before training, after an epoch, or after a step.
struct GenerationPreviewReport {
    std::string run_id;
    std::string point;        // baseline | epoch | step | try (Generation tab's Try now) | chat (LM Generation)
    int epoch = 0;            // Completed epochs at this point.
    int total_epochs = 0;
    long long step = 0;       // Completed optimizer steps at this point.
    std::string weights;      // current | best
    std::string mode;         // continuation | chat
    std::string chat_template;
    std::string decoding;     // greedy | sampling
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    unsigned seed = 0;
    float repetition_penalty = 1.0f;
    float min_p = 0.0f;
    int num_beams = 1;
    float length_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    int no_repeat_ngram = 0;
    int max_new_tokens = 0;
    int context = 0;
    std::vector<std::string> stop_texts;
    double elapsed_ms = 0.0;
    bool cancelled = false;
    std::optional<double> validation_loss;  // Of the epoch, when the run had validation.
    std::vector<GenerationPreviewSample> samples;
    std::filesystem::path file;
    int pass_number = 1;  // The writer's retry suffix, independent of the other files still present.
};

// Positions refer to the supplied reports. Rebuild after a reload.
struct GenerationPreviewPair {
    std::optional<size_t> left, right;
};
std::vector<GenerationPreviewPair> CompareGenerationSamples(const GenerationPreviewReport& left,
                                                           const GenerationPreviewReport& right);

struct GenerationPromptHistory {
    int prompt_index;
    std::string prompt;
    std::vector<std::pair<size_t, size_t>> positions;  // (report, sample) in time order
};
std::vector<GenerationPromptHistory> GenerationPromptHistories(const std::vector<GenerationPreviewReport>& reports);

constexpr int kGenerationPreviewReportSchema = 2;

// Reads one report file. Returns nullopt with `error` set when the file is not a
// schema 2 report (for example one written before TOFIX159).
std::optional<GenerationPreviewReport> LoadGenerationPreviewReport(
    const std::filesystem::path& path, std::string& error);
// The run's reports, in order: baseline, then by epoch and step.
std::vector<GenerationPreviewReport> LoadGenerationPreviewReports(
    const std::filesystem::path& directory, std::vector<std::string>* skipped = nullptr);

// A training run that wrote reports: <checkpoints>/<graph>/<run>/generation_previews.
struct GenerationPreviewRun {
    std::string run_id;   // "train-1791984271862"
    std::string graph;    // the checkpoint folder it belongs to ("sft_v2_768_d256_L6")
    std::filesystem::path folder;
    size_t files = 0;     // report files (any schema)
    std::filesystem::file_time_type time{};  // the newest report
};
// Every run under `checkpoints_root` with report files, newest first.
std::vector<GenerationPreviewRun> FindGenerationPreviewRuns(const std::filesystem::path& checkpoints_root);

// Changes when a report is added or rewritten (for a live view to reload).
// Sorted by native path spelling. Avoid decomposing paths for each comparison.
using GenerationPreviewFiles = std::vector<std::pair<std::filesystem::path::string_type,
                                                     std::pair<std::filesystem::file_time_type, std::uintmax_t>>>;
GenerationPreviewFiles GenerationPreviewFolderStamp(const std::filesystem::path& folder);

// Reuse successfully parsed reports with unchanged file metadata. Retry skipped files.
void ReloadGenerationPreviewReports(const GenerationPreviewFiles& previous, const GenerationPreviewFiles& current,
                                    std::vector<GenerationPreviewReport>& reports, std::vector<std::string>* skipped);

// Every sample of `reports` as one JSON object per line (point, pass_number, epoch, step,
// prompt, output, stop reason, check). Returns false with `error` set.
bool ExportGenerationPreviewSamples(const std::vector<GenerationPreviewReport>& reports,
                                    const std::filesystem::path& path, std::string& error);

// "baseline.json", "epoch_4.json", "step_1200.json"; a second pass at the same
// point (a resumed run) gets "_2", "_3", ... before ".json".
std::filesystem::path GenerationPreviewReportPath(const std::filesystem::path& directory,
                                                  const std::string& point, int epoch, long long step);

GenerationPreviewCheckResult EvaluateGenerationPreviewCheck(const GenerationPreviewCheck& check,
                                                            const std::string& text,
                                                            const std::string& stop_reason);

// The longest phrase of 3 to 8 words that the text repeats (4+ words twice, or
// 3 words three times), lower case; "" when nothing repeats.
std::string DetectRepeatedPhrase(const std::string& text);

struct GenerationPreviewSummary {
    int samples = 0;
    int checks = 0;
    int checks_passed = 0;
    int stopped_by_itself = 0;  // eos or a stop text
    int repeating = 0;
};
GenerationPreviewSummary SummarizeGenerationPreview(const GenerationPreviewReport& report);

// Words for the views and the log.
std::string GenerationPreviewPointLabel(const GenerationPreviewReport& report);   // "Epoch 4 of 4"
std::string GenerationPreviewStopLabel(const GenerationPreviewSample& sample, int max_new_tokens);
std::string GenerationPreviewCheckLabel(const GenerationPreviewSample& sample);
std::string GenerationPreviewHowLine(const GenerationPreviewReport& report);
// "sampling, temperature 0.8, top-k 40, seed 7, repetition penalty 1.1",
// "beam search, 4 beams, length penalty 1.0", "greedy".
std::string GenerationPreviewDecodingText(const GenerationPreviewReport& report);

// The Console block at Info: a header, one line per sample, a summary.
std::vector<std::string> GenerationPreviewLogLines(const GenerationPreviewReport& report);

// The first `max_chars` characters of `text` on one line (UTF-8 safe), with
// "..." when cut.
std::string GenerationPreviewExcerpt(const std::string& text, size_t max_chars);

// ---- Words a reader can act on (the Generations view, 2026-12-16) -----------

// One sentence on how the pass was made: "After epoch 1 of 3, with the
// weights at that moment, the model wrote up to 64 new tokens for each of 3
// prompts, 3 times each, sampling at temperature 0.8 from the 40 most likely
// tokens (seed 7). It stopped at the end token or at "END"."
std::string GenerationPreviewHowSentence(const GenerationPreviewReport& report);
// Whether and how a sample can be reproduced on the served model.
std::string GenerationPreviewReproduceNote(const GenerationPreviewReport& report);

// "[end]", "[stopped at "END"]", "[cut at 64 tokens]", "[cancelled]", "[failed]".
std::string GenerationPreviewEndMark(const GenerationPreviewSample& sample, int max_new_tokens);

// How many times `phrase` occurs in `text`, letter case ignored.
int CountPhrase(const std::string& text, const std::string& phrase);

// A sample's verdict in words: how it stopped, whether it repeats and how
// often, whether it passed its check and why, and one muted reading of what
// that means for the run.
struct GenerationPreviewVerdictLine {
    enum class Tone { Good, Caution, Bad, Muted } tone = Tone::Muted;
    std::string text;
};
std::vector<GenerationPreviewVerdictLine> GenerationPreviewVerdict(const GenerationPreviewSample& sample,
                                                                   const GenerationPreviewReport& report);

// The four tiles of a pass and what each number means for this run; the notes
// compare with the pass before and with the base model (the first report when
// it is the baseline).
struct GenerationPreviewTile {
    std::string label;  // "Stopped by themselves"
    std::string value;  // "9"
    std::string unit;   // "of 9"
    std::string note;   // "Every sample ended before the budget. The base model: 0 of 9."
};
std::vector<GenerationPreviewTile> GenerationPreviewTiles(const std::vector<GenerationPreviewReport>& reports,
                                                          size_t index);

// The pass as Markdown: the sentence, the tiles, each prompt with its samples
// verbatim and their verdicts.
std::string GenerationPreviewMarkdown(const std::vector<GenerationPreviewReport>& reports, size_t index);

}  // namespace cyxwiz
