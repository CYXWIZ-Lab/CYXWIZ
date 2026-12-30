// texture.cpp - images for ImGui (TOFIX139 P7).
#include "gui/texture.h"

#include "core/user_folders.h"

#include <glad/glad.h>
#include <spdlog/spdlog.h>
#include <stb_image.h>

#include <filesystem>
#include <system_error>
#include <vector>

namespace cyxwiz::servernode::gui {

namespace {

// Where node resources may be: beside the executable, where the build and
// the install put them; in a macOS bundle's Resources; then the working
// folder.
std::vector<std::filesystem::path> ResourceDirs() {
    std::vector<std::filesystem::path> dirs;
    if (const auto programs = cyxwiz::core::ExecutableDirectory(); !programs.empty()) {
        dirs.push_back(programs / "resources");
#ifdef __APPLE__
        dirs.push_back(programs.parent_path() / "Resources");
#endif
    }
    std::error_code cwd_error;
    const auto cwd = std::filesystem::current_path(cwd_error);
    if (!cwd_error) dirs.push_back(cwd / "resources");
    return dirs;
}

}  // namespace

bool LoadTexture(const std::string& path, Texture& out) {
    int width = 0, height = 0, channels = 0;
    unsigned char* pixels = stbi_load(path.c_str(), &width, &height, &channels, 4);
    if (!pixels) {
        spdlog::warn("Could not load image {}: {}", path, stbi_failure_reason());
        return false;
    }
    GLuint id = 0;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);  // shown much smaller than it is
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    glGenerateMipmap(GL_TEXTURE_2D);
    out.id = id;
    out.width = width;
    out.height = height;
    stbi_image_free(pixels);
    spdlog::info("Loaded image {} ({}x{})", path, width, height);
    return true;
}

std::string FindResourceFile(const std::string& file_name) {
    for (const auto& dir : ResourceDirs()) {
        const auto path = dir / file_name;
        std::error_code ec;
        if (std::filesystem::exists(path, ec)) {
            // UTF-8, never the Windows code page: the executable's folder may
            // hold any character (a user folder under C:\Users).
            const auto utf8 = path.u8string();
            return std::string(utf8.begin(), utf8.end());
        }
    }
    return {};
}

}  // namespace cyxwiz::servernode::gui
