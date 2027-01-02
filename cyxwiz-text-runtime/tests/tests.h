#pragma once

#include "module_file.h"

#include <cstdint>
#include <string>

// Bytes this process has taken for itself; 0 where it cannot be told.
uint64_t ProcessBytes();

// What holds for every file, also for one this computer cannot run.
// `part` and `level` are what it must say of itself.
void TestAbiAndInfo(const ModuleFile& file, const std::string& part, const std::string& level);
void TestRanks();
void TestLibraryRules();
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
void TestLargeMeans(const ModuleFile& file);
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

// Only for the file for graphics cards, on the card of g_target.
void TestWhichCard(const ModuleFile& file);
void TestCardMemory(const ModuleFile& file);
void TestCardTooSmall(const ModuleFile& file);
void TestHeldBesideCard(const ModuleFile& file);
void TestFullCard(const ModuleFile& file);
void TestAllTakenWhenReady(const ModuleFile& file);
void TestWideHeads(const ModuleFile& file);
void TestClearIsShort(const ModuleFile& file);
void TestLongParts(const ModuleFile& file);
// On every card of the computer.
void TestCardsInTurn(const ModuleFile& file);
// For each of the cards, where a test is for one.
void TestOnesOwnPrograms(uint32_t cards);
// Each run as a program of its own by TestOnesOwnPrograms(). Give what the program ends with.
int FailInDriver(const ModuleFile& file);
int ComputeIn32Bits(const ModuleFile& file);
int TakeSmallPieces(const ModuleFile& file);
int TakeOfSmallCard(const ModuleFile& file);
int GiveNoCardMemory(const ModuleFile& file);
int LoseCard(const ModuleFile& file);
int RefuseJob(const ModuleFile& file);
int FailToBuild(const ModuleFile& file);
int ShareLittle(const ModuleFile& file);
int SendThroughMemory(const ModuleFile& file);
