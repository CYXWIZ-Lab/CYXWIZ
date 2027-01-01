#pragma once

#include "module_file.h"

#include <string>

// What holds for every file, also for one this computer cannot run.
void TestAbiAndInfo(const ModuleFile& file, const std::string& level);
void TestRanks();
// A file this computer cannot run refuses everything else.
void TestNotUsable(const ModuleFile& file);

// The rest is for a file this computer can run.
void TestInterface(const ModuleFile& file);
void TestWords(const ModuleFile& file);
void TestDamagedPlans(const ModuleFile& file);
void TestNumbersInPlans(const ModuleFile& file);
void TestSmallNumbersInPlans(const ModuleFile& file);
void TestSizesTogether(const ModuleFile& file);
void TestOptions(const ModuleFile& file);
void TestWeights(const ModuleFile& file);
void TestNext(const ModuleFile& file);
void TestCancel(const ModuleFile& file);
void TestNotFinite(const ModuleFile& file);
void TestCases(const ModuleFile& file, const std::string& folder);
void TestActivations(const ModuleFile& file);
void TestRandomPlans(const ModuleFile& file);
void TestLongText(const ModuleFile& file);
void TestTwoAtOnce(const ModuleFile& file, const std::string& folder);
void TestCountersAndSizes(const ModuleFile& file, const std::string& folder);
void TestNothingTakenInNext(const ModuleFile& file);
void TestNoMemory(const ModuleFile& file);
void TestLibraryEnds(const std::string& level);
// Run as a program of its own by TestLibraryEnds(): makes the library inside end it. Never returns 0.
int EndInLibrary(const ModuleFile& file, bool with_log);
void TestCreateAndDestroy(const ModuleFile& file);
