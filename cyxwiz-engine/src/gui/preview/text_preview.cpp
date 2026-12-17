#include "text_preview.h"
#include "../python_language.h"
#include "../ui_tokens.h"
#include <imgui.h>
#include <spdlog/spdlog.h>
#include <filesystem>
#include <algorithm>

namespace gui {

TextPreviewRenderer::TextPreviewRenderer() {
    editor_.SetReadOnly(true);
    editor_.SetShowWhitespaces(false);
}

TextPreviewRenderer::~TextPreviewRenderer() = default;

void TextPreviewRenderer::SetContent(const std::string& content, SyntaxLanguage lang) {
    if (is_initialized_ && content == current_content_ && lang == current_lang_) return;

    current_content_ = content;
    current_lang_ = lang;
    use_syntax_ = (lang != SyntaxLanguage::None);

    line_starts_.clear();
    if (use_syntax_) {
        ApplyLanguage(lang);
        editor_.SetText(content);
    } else {
        // Match getline: keep blank lines, without inventing a row after a
        // final newline. Offsets stay valid until the next SetContent.
        for (std::size_t pos = 0; pos < current_content_.size();) {
            line_starts_.push_back(pos);
            const auto end = current_content_.find('\n', pos);
            if (end == std::string::npos) break;
            pos = end + 1;
        }
    }

    is_initialized_ = true;
}

void TextPreviewRenderer::SetContentFromLines(const std::vector<std::string>& lines) {
    std::string content;
    for (const auto& line : lines) {
        content += line + "\n";
    }
    SetContent(content, SyntaxLanguage::None);
}

void TextPreviewRenderer::Render() {
    if (!is_initialized_) {
        ImGui::TextWrapped("No content loaded.");
        return;
    }

    if (use_syntax_) {
        // Render with TextEditor (syntax highlighted)
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        editor_.Render("##TextPreview", ImGui::GetContentRegionAvail());
        ImGui::PopStyleVar();
    } else {
        RenderPlainText();
    }
}

void TextPreviewRenderer::RenderPlainText() {
    const cyxwiz::ui::Tokens& t = cyxwiz::ui::CurrentTokens();
    if (line_starts_.empty()) {
        ImGui::TextColored(t.text_dim, "(empty)");
        return;
    }

    // Status line
    ImGui::TextColored(t.text_dim, "%zu lines", line_starts_.size());
    ImGui::Separator();

    ImGui::BeginChild("##PlainTextContent", ImVec2(0, 0), false);

    // Calculate line number width
    int digits = 1;
    size_t n = line_starts_.size();
    while (n >= 10) { digits++; n /= 10; }
    float line_num_width = ImGui::CalcTextSize("0").x * (digits + 2);

    // Use clipper for performance with large files
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(line_starts_.size()));

    while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; i++) {
            // Line number (dimmed)
            ImGui::PushStyleColor(ImGuiCol_Text, t.text_dim);
            ImGui::Text("%*d", digits, i + 1);
            ImGui::PopStyleColor();

            ImGui::SameLine(line_num_width);

            // Separator line
            ImGui::PushStyleColor(ImGuiCol_Text, t.text_faint);
            ImGui::Text("|");
            ImGui::PopStyleColor();

            ImGui::SameLine(line_num_width + ImGui::CalcTextSize("| ").x);

            // Content
            const auto index = static_cast<size_t>(i);
            const auto first = line_starts_[index];
            auto end = index + 1 < line_starts_.size() ? line_starts_[index + 1] - 1 : current_content_.size();
            if (end > first && current_content_[end - 1] == '\n') --end;
            if (end > first && current_content_[end - 1] == '\r') --end;
            ImGui::TextUnformatted(current_content_.data() + first, current_content_.data() + end);
        }
    }

    ImGui::EndChild();
}

SyntaxLanguage TextPreviewRenderer::DetectLanguage(const std::string& filepath) {
    std::string ext = std::filesystem::path(filepath).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

    if (ext == ".py" || ext == ".pyw" || ext == ".pyx")
        return SyntaxLanguage::Python;
    if (ext == ".cpp" || ext == ".c" || ext == ".h" || ext == ".hpp" || ext == ".cc" || ext == ".cxx" ||
        ext == ".java" || ext == ".cs" || ext == ".js" || ext == ".ts" || ext == ".jsx" || ext == ".tsx" ||
        ext == ".rs" || ext == ".go")
        return SyntaxLanguage::Cpp;  // C-family syntax
    if (ext == ".xml" || ext == ".html" || ext == ".htm" || ext == ".svg" || ext == ".xhtml")
        return SyntaxLanguage::XML;
    if (ext == ".yaml" || ext == ".yml" || ext == ".toml")
        return SyntaxLanguage::YAML;
    if (ext == ".json" || ext == ".geojson")
        return SyntaxLanguage::JSON;
    if (ext == ".css" || ext == ".scss")
        return SyntaxLanguage::CSS;
    if (ext == ".sql")
        return SyntaxLanguage::SQL;
    if (ext == ".sh" || ext == ".bash" || ext == ".bat" || ext == ".ps1" || ext == ".cmake")
        return SyntaxLanguage::Shell;
    if (ext == ".md" || ext == ".markdown")
        return SyntaxLanguage::Markdown;
    if (ext == ".ini" || ext == ".cfg" || ext == ".conf")
        return SyntaxLanguage::INI;

    return SyntaxLanguage::None;
}

const char* TextPreviewRenderer::GetLanguageName(SyntaxLanguage lang) {
    switch (lang) {
        case SyntaxLanguage::Python:   return "Python";
        case SyntaxLanguage::Cpp:      return "C/C++";
        case SyntaxLanguage::XML:      return "XML/HTML";
        case SyntaxLanguage::YAML:     return "YAML";
        case SyntaxLanguage::JSON:     return "JSON";
        case SyntaxLanguage::CSS:      return "CSS";
        case SyntaxLanguage::SQL:      return "SQL";
        case SyntaxLanguage::Shell:    return "Shell";
        case SyntaxLanguage::HTML:     return "HTML";
        case SyntaxLanguage::Markdown: return "Markdown";
        case SyntaxLanguage::INI:      return "INI";
        default:                       return "Plain Text";
    }
}

void TextPreviewRenderer::ApplyLanguage(SyntaxLanguage lang) {
    switch (lang) {
        case SyntaxLanguage::Python:
            editor_.SetLanguageDefinition(CreatePythonLanguage());
            break;
        case SyntaxLanguage::Cpp:
            editor_.SetLanguageDefinition(CreateCppLanguage());
            break;
        case SyntaxLanguage::XML:
        case SyntaxLanguage::HTML:
            editor_.SetLanguageDefinition(CreateXMLLanguage());
            break;
        case SyntaxLanguage::YAML:
        case SyntaxLanguage::INI:
            editor_.SetLanguageDefinition(CreateYAMLLanguage());
            break;
        case SyntaxLanguage::JSON:
            editor_.SetLanguageDefinition(CreateJSONLanguage());
            break;
        case SyntaxLanguage::SQL:
            editor_.SetLanguageDefinition(CreateSQLLanguage());
            break;
        case SyntaxLanguage::Shell:
            editor_.SetLanguageDefinition(CreateShellLanguage());
            break;
        default:
            editor_.SetLanguageDefinition(TextEditor::LanguageDefinition::C());
            break;
    }
}

TextEditor::LanguageDefinition TextPreviewRenderer::CreatePythonLanguage() {
    return ::cyxwiz::PythonLanguage();
}

TextEditor::LanguageDefinition TextPreviewRenderer::CreateCppLanguage() {
    return TextEditor::LanguageDefinition::CPlusPlus();
}

TextEditor::LanguageDefinition TextPreviewRenderer::CreateXMLLanguage() {
    static TextEditor::LanguageDefinition lang;
    static bool inited = false;
    if (!inited) {
        lang.mName = "XML";
        lang.mCaseSensitive = true;
        lang.mCommentStart = "<!--";
        lang.mCommentEnd = "-->";
        lang.mSingleLineComment = "";

        static const char* const keywords[] = {
            "xml", "version", "encoding", "xmlns", "xsi", "type", "name",
            "id", "class", "style", "src", "href", "alt", "title"
        };
        for (auto& k : keywords) lang.mKeywords.insert(k);
        inited = true;
    }
    return lang;
}

TextEditor::LanguageDefinition TextPreviewRenderer::CreateYAMLLanguage() {
    static TextEditor::LanguageDefinition lang;
    static bool inited = false;
    if (!inited) {
        lang.mName = "YAML";
        lang.mCaseSensitive = true;
        lang.mSingleLineComment = "#";

        static const char* const keywords[] = {
            "true", "false", "null", "yes", "no", "on", "off"
        };
        for (auto& k : keywords) lang.mKeywords.insert(k);
        inited = true;
    }
    return lang;
}

TextEditor::LanguageDefinition TextPreviewRenderer::CreateJSONLanguage() {
    static TextEditor::LanguageDefinition lang;
    static bool inited = false;
    if (!inited) {
        lang.mName = "JSON";
        lang.mCaseSensitive = true;
        lang.mSingleLineComment = "";

        static const char* const keywords[] = {
            "true", "false", "null"
        };
        for (auto& k : keywords) lang.mKeywords.insert(k);
        inited = true;
    }
    return lang;
}

TextEditor::LanguageDefinition TextPreviewRenderer::CreateShellLanguage() {
    static TextEditor::LanguageDefinition lang;
    static bool inited = false;
    if (!inited) {
        lang.mName = "Shell";
        lang.mCaseSensitive = true;
        lang.mSingleLineComment = "#";

        static const char* const keywords[] = {
            "if", "then", "else", "elif", "fi", "case", "esac", "for", "while", "do",
            "done", "in", "function", "return", "exit", "export", "source", "local",
            "echo", "read", "set", "unset", "shift", "eval", "exec", "cd", "pwd", "ls"
        };
        for (auto& k : keywords) lang.mKeywords.insert(k);
        inited = true;
    }
    return lang;
}

TextEditor::LanguageDefinition TextPreviewRenderer::CreateSQLLanguage() {
    return TextEditor::LanguageDefinition::SQL();
}

} // namespace gui
