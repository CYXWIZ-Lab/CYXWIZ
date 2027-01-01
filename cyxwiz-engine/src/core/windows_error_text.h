#pragma once

// What Windows says of an error, as UTF-8. std::system_category().message()
// gives the words in the system's code page, which the log and the GUI cannot
// show on a Windows whose language has letters outside ASCII.

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <string>

namespace cyxwiz {

// In the user's language, without an end of line; empty for a code Windows has
// no words for. Some messages name a file as "%1", and keep it: no one here
// knows the file.
inline std::string WindowsErrorText(DWORD code) {
    wchar_t* text = nullptr;
    const DWORD size = FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0,
        reinterpret_cast<wchar_t*>(&text), 0, nullptr);
    std::string message;
    if (size > 0) {
        const int bytes = WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(size), nullptr, 0, nullptr, nullptr);
        message.resize(static_cast<size_t>(bytes));
        WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(size), message.data(), bytes, nullptr, nullptr);
    }
    if (text) LocalFree(text);
    while (!message.empty() && (message.back() == '\n' || message.back() == '\r' || message.back() == ' '))
        message.pop_back();
    return message;
}

}  // namespace cyxwiz

#endif
