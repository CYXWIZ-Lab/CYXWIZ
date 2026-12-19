// The program test_plugin_programs starts through a plugin: no libraries, so
// it runs from any folder.
//   report <text>  prints its argument and CYXWIZ_TEST_PROGRAM, writes
//                  written_here.txt in its working folder, exits with 5
//   wait           runs until a file named go is in its working folder

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "report") {
        const char* value = std::getenv("CYXWIZ_TEST_PROGRAM");
        std::cout << (argc > 2 ? argv[2] : "") << "\n" << (value ? value : "") << "\n";
        std::ofstream("written_here.txt") << "here";
        return 5;
    }
    if (mode == "wait") {
        for (int i = 0; i < 6000 && !std::filesystem::exists("go"); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return 0;
    }
    return 1;
}
