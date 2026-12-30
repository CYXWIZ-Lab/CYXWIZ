#pragma once

// Two encoders that learn which rows of two parts belong together (TOFIX222;
// CLIP, SigLIP). A Paired Embeddings ends both encoders and holds the learned
// scale; a Matching Pairs Loss scores every row of A with every row of B of the
// batch. What the two nodes are set to and what each side is made of: Compile,
// the model builder and Properties read them through these.

#include "compiled_graph_plan.h"
#include "paired_speech_text.h"

#include <cyxwiz/losses/matching_pairs.h>

#include <array>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz {

// The part Same item takes: rows with the same one are the same item.
inline constexpr const char* kSameItemPart = kSpeechTextField;

// The layer's, in MatchingPairsForm's order. Compile gives the loss's compiled
// parameters the form of the layer before it.
inline constexpr const char* kPairFormParameter = "form";
inline constexpr std::array<const char*, 2> kPairFormWords{"softmax", "sigmoid"};
inline constexpr const char* kPairStartScaleParameter = "start_scale";
inline constexpr const char* kPairStartBiasParameter = "start_bias";

// The defaults, SigLIP's: they found more of the partners than Softmax did, in
// each of three runs on 5,024 recordings (examples/cyxgraph/matching_pairs).
struct PairedEmbeddingsSettings {
    MatchingPairsForm form = MatchingPairsForm::Sigmoid;
    float start_scale = 10.0f;
    float start_bias = -10.0f;  // Sigmoid only
};
// Empty, or the parameter that cannot be used and why.
std::string ReadPairedEmbeddings(const std::map<std::string, std::string>& parameters,
                                 PairedEmbeddingsSettings& settings);

// The Data Loader's parts that A and B of a Paired Embeddings are made from, in
// the Data Loader's pin order: through layers the two share as well, and an
// audio's pitch is made from the audio.
std::array<std::vector<std::string>, 2> PairSideParts(const CompiledGraphPlan& plan, int paired_embeddings_id);
// "the text and the audio"; "text and audio" with an empty article.
std::string PartsText(const std::vector<std::string>& parts, const std::string& article = "the ");
// What A and B of the run's Paired Embeddings are called: the parts they are
// made from ("text", "audio"), or "A" and "B" when those are not known or the
// same for both.
std::array<std::string, 2> PairSideNames(const CompiledGraphPlan& plan);

}  // namespace cyxwiz
