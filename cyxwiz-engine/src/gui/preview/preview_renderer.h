#pragma once

#include <cstdint>
#include <string>
#include <memory>

namespace gui {

// Content type for preview dispatch
enum class PreviewContentType {
    Unknown,
    // Raw file types
    Image,          // PNG, JPG, BMP, etc.
    TableCSV,       // CSV/TSV with headers
    JSONTree,       // JSON file (tree view)
    PlainText,      // .txt, .log, .cfg with line numbers
    SyntaxText,     // .py, .cpp, .xml, .yaml - syntax highlighted
    Markdown,       // .md - rendered formatted
    HexDump,        // Binary/unknown files
    HDF5            // HDF5 files (.h5, .hdf5) - tree view
};

// Forward declarations for sub-renderers
class TextPreviewRenderer;
class JSONTreeRenderer;
class TablePreviewRenderer;
class ImagePreviewRenderer;
class MarkdownPreviewRenderer;
class HexPreviewRenderer;
class HDF5PreviewRenderer;

/**
 * Central preview dispatcher
 * Auto-detects content type and routes to appropriate sub-renderer
 */
class PreviewRenderer {
public:
    PreviewRenderer();
    ~PreviewRenderer();

    // For raw files (from Asset Browser)
    void RenderFilePreview(const std::string& filepath);

    // Content type detection
    static PreviewContentType DetectFileType(const std::string& filepath);

    // Get human-readable type name
    static const char* GetTypeName(PreviewContentType type);

    // Render HDF5 file directly (for loaded HDF5 datasets)
    void RenderHDF5Preview(const std::string& filepath);

    // State for file preview
    void SetFilePath(const std::string& path);
    void Invalidate();  // Call before drawing a changed file at the same path.
    const std::string& GetCurrentPath() const { return current_path_; }

private:
    // Sub-renderers
    std::unique_ptr<TextPreviewRenderer> text_renderer_;
    std::unique_ptr<JSONTreeRenderer> json_renderer_;
    std::unique_ptr<TablePreviewRenderer> table_renderer_;
    std::unique_ptr<ImagePreviewRenderer> image_renderer_;
    std::unique_ptr<MarkdownPreviewRenderer> markdown_renderer_;
    std::unique_ptr<HexPreviewRenderer> hex_renderer_;
    std::unique_ptr<HDF5PreviewRenderer> hdf5_renderer_;

    // File cache
    std::string current_path_;
    PreviewContentType current_type_ = PreviewContentType::Unknown;
    std::string load_error_;
    std::uintmax_t file_size_ = 0;
    bool content_loaded_ = false;

    void LoadFileContent(const std::string& filepath);
};

} // namespace gui
