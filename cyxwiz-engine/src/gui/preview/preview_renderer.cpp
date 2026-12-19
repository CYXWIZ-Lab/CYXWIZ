#include "preview_renderer.h"
#include "text_preview.h"
#include "json_tree.h"
#include "table_preview.h"
#include "image_preview.h"
#include "markdown_preview.h"
#include "hex_preview.h"
#include "hdf5_preview.h"
#include "../ui_tokens.h"
#include "../../core/image_formats.h"
#include <imgui.h>
#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <cctype>

namespace fs = std::filesystem;

namespace gui {

PreviewRenderer::PreviewRenderer() = default;

PreviewRenderer::~PreviewRenderer() = default;

PreviewContentType PreviewRenderer::DetectFileType(const std::string& filepath) {
    if (filepath.empty()) return PreviewContentType::Unknown;

    std::string ext = fs::path(filepath).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });

    // Images
    if (cyxwiz::image_formats::IsImageExtension(ext)) return PreviewContentType::Image;

    // CSV/TSV
    if (ext == ".csv" || ext == ".tsv")
        return PreviewContentType::TableCSV;

    // JSON
    if (ext == ".json" || ext == ".geojson")
        return PreviewContentType::JSONTree;

    // Markdown
    if (ext == ".md" || ext == ".markdown")
        return PreviewContentType::Markdown;

    // Syntax-highlighted text
    if (ext == ".py" || ext == ".pyw" || ext == ".pyx" ||
        ext == ".cpp" || ext == ".c" || ext == ".h" || ext == ".hpp" || ext == ".cc" || ext == ".cxx" ||
        ext == ".xml" || ext == ".html" || ext == ".htm" || ext == ".svg" ||
        ext == ".yaml" || ext == ".yml" ||
        ext == ".css" || ext == ".scss" ||
        ext == ".sql" ||
        ext == ".sh" || ext == ".bash" || ext == ".bat" || ext == ".ps1" ||
        ext == ".js" || ext == ".ts" || ext == ".jsx" || ext == ".tsx" ||
        ext == ".java" || ext == ".cs" || ext == ".rs" || ext == ".go" ||
        ext == ".rb" || ext == ".lua" || ext == ".r" || ext == ".m" ||
        ext == ".toml" || ext == ".cmake")
        return PreviewContentType::SyntaxText;

    // Plain text
    if (ext == ".txt" || ext == ".log" || ext == ".cfg" || ext == ".conf" ||
        ext == ".ini" || ext == ".env" || ext == ".gitignore" || ext == ".dockerfile" ||
        ext == ".proto" || ext == ".diff" || ext == ".patch" || ext == ".rst" ||
        ext == "" /* no extension */)
        return PreviewContentType::PlainText;

    // HDF5 files (tree view with dataset info)
    if (ext == ".h5" || ext == ".hdf5" || ext == ".hdf")
        return PreviewContentType::HDF5;

    // Binary/unknown -> hex dump
    return PreviewContentType::HexDump;
}

const char* PreviewRenderer::GetTypeName(PreviewContentType type) {
    switch (type) {
        case PreviewContentType::Image:          return "Image";
        case PreviewContentType::TableCSV:       return "Table (CSV)";
        case PreviewContentType::JSONTree:       return "JSON";
        case PreviewContentType::PlainText:      return "Plain Text";
        case PreviewContentType::SyntaxText:     return "Source Code";
        case PreviewContentType::Markdown:       return "Markdown";
        case PreviewContentType::HexDump:        return "Binary";
        case PreviewContentType::HDF5:           return "HDF5";
        default:                                 return "Unknown";
    }
}

void PreviewRenderer::RenderHDF5Preview(const std::string& filepath) {
    if (filepath.empty()) return;
    if (!hdf5_renderer_) hdf5_renderer_ = std::make_unique<HDF5PreviewRenderer>();
    hdf5_renderer_->LoadFile(filepath);
    hdf5_renderer_->Render();
}

void PreviewRenderer::Invalidate() {
    content_loaded_ = false;
    load_error_.clear();
    file_size_ = 0;
    image_renderer_.reset();
    table_renderer_.reset();
    text_renderer_.reset();
    json_renderer_.reset();
    markdown_renderer_.reset();
    hex_renderer_.reset();
    hdf5_renderer_.reset();
}

void PreviewRenderer::SetFilePath(const std::string& path) {
    if (path == current_path_) return;
    Invalidate();
    current_path_ = path;
    current_type_ = DetectFileType(path);
}

// Decode once per file revision. Structured and binary readers own their I/O,
// so only text-based formats need the bounded source buffer.
void PreviewRenderer::LoadFileContent(const std::string& filepath) {
    std::error_code ec;
    file_size_ = fs::file_size(filepath, ec);
    if (ec) {
        load_error_ = "Cannot preview file: " + ec.message();
        return;
    }
    switch (current_type_) {
        case PreviewContentType::Image:
            image_renderer_ = std::make_unique<ImagePreviewRenderer>();
            return;
        case PreviewContentType::TableCSV:
            table_renderer_ = std::make_unique<TablePreviewRenderer>();
            {
                auto ext = fs::path(filepath).extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(),
                               [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                table_renderer_->LoadFromFile(filepath, ext == ".tsv" ? '\t' : ',');
            }
            return;
        case PreviewContentType::HexDump:
            hex_renderer_ = std::make_unique<HexPreviewRenderer>();
            hex_renderer_->LoadFile(filepath);
            return;
        case PreviewContentType::HDF5:
            hdf5_renderer_ = std::make_unique<HDF5PreviewRenderer>();
            hdf5_renderer_->LoadFile(filepath);
            return;
        default: break;
    }

    std::ifstream file(filepath, std::ios::binary);
    if (!file) {
        load_error_ = "Cannot open the file for preview.";
        return;
    }
    const auto limit = std::min<std::uintmax_t>(file_size_, 2 * 1024 * 1024);
    std::string content(static_cast<size_t>(limit), '\0');
    file.read(content.data(), static_cast<std::streamsize>(limit));
    content.resize(static_cast<size_t>(file.gcount()));
    if (file_size_ > limit)
        content += "\n\n--- Truncated (showing first 2 MB of " +
                   std::to_string(file_size_ / 1024 / 1024) + " MB) ---";
    switch (current_type_) {
        case PreviewContentType::JSONTree:
            json_renderer_ = std::make_unique<JSONTreeRenderer>();
            json_renderer_->SetContent(content);
            break;
        case PreviewContentType::Markdown:
            markdown_renderer_ = std::make_unique<MarkdownPreviewRenderer>();
            markdown_renderer_->SetContent(content);
            break;
        default:
            text_renderer_ = std::make_unique<TextPreviewRenderer>();
            text_renderer_->SetContent(content, current_type_ == PreviewContentType::SyntaxText
                ? TextPreviewRenderer::DetectLanguage(filepath) : SyntaxLanguage::None);
            break;
    }
}

void PreviewRenderer::RenderFilePreview(const std::string& filepath) {
    SetFilePath(filepath);
    if (!content_loaded_) {
        try {
            LoadFileContent(filepath);
        } catch (const fs::filesystem_error& e) {
            load_error_ = e.what();
        }
        content_loaded_ = true;
    }
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::TextColored(t.accent_text, "%s", fs::path(filepath).filename().string().c_str());
    ImGui::SameLine();
    ImGui::TextColored(t.text_dim, "(%s)", GetTypeName(current_type_));
    if (!load_error_.empty()) {
        ImGui::TextWrapped("%s", load_error_.c_str());
        return;
    }
    ImGui::SameLine();
    if (file_size_ < 1024)
        ImGui::TextColored(t.text_dim, "- %llu B", static_cast<unsigned long long>(file_size_));
    else if (file_size_ < 1024 * 1024)
        ImGui::TextColored(t.text_dim, "- %.1f KB", file_size_ / 1024.0);
    else
        ImGui::TextColored(t.text_dim, "- %.1f MB", file_size_ / (1024.0 * 1024.0));
    ImGui::Separator();

    switch (current_type_) {
        case PreviewContentType::Image: image_renderer_->RenderFile(filepath); break;
        case PreviewContentType::TableCSV: table_renderer_->Render(); break;
        case PreviewContentType::JSONTree: json_renderer_->Render(); break;
        case PreviewContentType::Markdown: markdown_renderer_->Render(); break;
        case PreviewContentType::SyntaxText:
        case PreviewContentType::PlainText: text_renderer_->Render(); break;
        case PreviewContentType::HexDump: hex_renderer_->Render(); break;
        case PreviewContentType::HDF5: hdf5_renderer_->Render(); break;
        default: ImGui::TextWrapped("No preview available for this file type."); break;
    }
}

} // namespace gui
