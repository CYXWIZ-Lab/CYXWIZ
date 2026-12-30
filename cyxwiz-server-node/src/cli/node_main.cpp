// cyxwiz-node - see node_commands.h
#include "cli/node_commands.h"
#include "core/user_folders.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <csignal>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <termios.h>
#include <unistd.h>
#endif

namespace {

std::atomic<bool> g_interrupted{false};
void OnInterrupt(int) { g_interrupted = true; }

// What a person types; nothing when the input is no terminal: a password does
// not belong in a file or on a command line.
std::optional<std::string> Ask(const std::string& question, bool hidden) {
#ifdef _WIN32
    const HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    if (!GetConsoleMode(input, &mode)) return std::nullopt;
    std::cerr << question << std::flush;
    if (hidden) SetConsoleMode(input, mode & ~static_cast<DWORD>(ENABLE_ECHO_INPUT));
    wchar_t text[512];
    DWORD length = 0;
    const bool read = ReadConsoleW(input, text, 511, &length, nullptr);
    if (hidden) {
        SetConsoleMode(input, mode);
        std::cerr << "\n";
    }
    if (read && length == 0) g_interrupted = true;  // Ctrl+C ends the reading before its handler ran
    if (!read || g_interrupted) return std::nullopt;
    while (length > 0 && (text[length - 1] == L'\n' || text[length - 1] == L'\r')) --length;
    const int bytes = WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(length), nullptr, 0, nullptr, nullptr);
    std::string answer(static_cast<size_t>(bytes), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(length), answer.data(), bytes, nullptr, nullptr);
    SecureZeroMemory(text, sizeof(text));
    return answer;
#else
    if (!isatty(STDIN_FILENO)) return std::nullopt;
    std::cerr << question << std::flush;
    termios before{};
    tcgetattr(STDIN_FILENO, &before);
    if (hidden) {
        termios quiet = before;
        quiet.c_lflag &= ~static_cast<tcflag_t>(ECHO);
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &quiet);
    }
    std::string answer;
    const bool read = static_cast<bool>(std::getline(std::cin, answer));
    if (hidden) {
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &before);
        std::cerr << "\n";
    }
    if (!read || g_interrupted) return std::nullopt;
    return answer;
#endif
}

}  // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** wide) {
    std::signal(SIGINT, OnInterrupt);
    // Device names and messages are UTF-8. The console keeps its own setting afterwards.
    const UINT before = GetConsoleOutputCP();
    SetConsoleOutputCP(CP_UTF8);
    std::vector<std::string> arguments;
    for (int i = 1; i < argc; ++i) {
        const int bytes = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr);
        std::string argument(static_cast<size_t>(bytes > 0 ? bytes - 1 : 0), '\0');
        WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, argument.data(), bytes, nullptr, nullptr);
        arguments.push_back(std::move(argument));
    }
#else
int main(int argc, char** argv) {
    const std::vector<std::string> arguments(argv + 1, argv + argc);
    // Without SA_RESTART, so that a question for the password ends too
    struct sigaction interrupt {};
    interrupt.sa_handler = OnInterrupt;
    sigaction(SIGINT, &interrupt, nullptr);
#endif
    spdlog::set_level(spdlog::level::off);  // it says what it has to say itself
    const auto start_with_computer = cyxwiz::servernode::core::StartOfThisSystem();
    int result = cyxwiz::servernode::cli::Run(arguments, {std::cout, std::cerr, Ask, [] { return g_interrupted.load(); },
                                                          start_with_computer.get(), cyxwiz::core::ExecutableDirectory()});
    // Written now: left to the end of the process, Windows lost it once in some
    // hundred runs. What cannot be written, to a full disk say, is not done.
    if (!std::cout.flush() && result == cyxwiz::servernode::cli::kDone) result = cyxwiz::servernode::cli::kRefused;
#ifdef _WIN32
    if (before != 0) SetConsoleOutputCP(before);
#endif
    return result;
}
