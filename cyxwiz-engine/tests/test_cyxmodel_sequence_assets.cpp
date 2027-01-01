#include "../src/core/formats/cyxmodel_format.h"
#include "../src/core/sequence_inference_response.h"
#include "../src/core/sequence_model_input.h"
#include "computation_truth/test_device_selection.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void WriteTextFile(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary);
    Check(file.is_open(), "could not create " + path.string());
    file << text;
}

std::vector<int64_t> TensorToInt64Vector(const cyxwiz::Tensor& tensor) {
    std::vector<int64_t> values(tensor.NumElements());
    const int64_t* data = tensor.Data<int64_t>();
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = data[i];
    }
    return values;
}

template <class Run>
void Refused(const std::string& reason, Run run) {
    try {
        run();
    } catch (const std::invalid_argument& error) {
        Check(std::string(error.what()).find(reason) != std::string::npos,
              "unexpected sequence input diagnostic: " + std::string(error.what()));
        return;
    }
    Check(false, "sequence request should have refused " + reason);
}

void CheckRequestRows() {
    using cyxwiz::SequenceRequestInput;
    const cyxwiz::SequenceInputLayout plain{};
    const cyxwiz::SequenceInputLayout fused{true};
    const std::vector<int64_t> words{2, 3, 4, 5, 6, 7};
    const std::vector<int64_t> pos{8, 9, 10, 11, 12, 13};
    const std::vector<int64_t> mask{1, 0, 0, 1, 1, 0};
    Refused("word_ids", [&] { SequenceRequestInput(words, {}, {}, 1, 3, 0, 0, plain); });
    Refused("word_ids", [&] { SequenceRequestInput({2}, {}, {}, 2, 3, 0, 0, plain); });
    Refused("pos_ids", [&] { SequenceRequestInput(words, {8}, mask, 2, 3, 0, 0, fused); });
    Refused("pos_ids", [&] { SequenceRequestInput(words, {8}, {}, 2, 3, 0, 0, plain); });
    Refused("attention_mask", [&] { SequenceRequestInput(words, {}, {1}, 2, 3, 0, 0, plain); });
    Refused("attention_mask", [&] { SequenceRequestInput({2}, {}, {1, 0}, 1, 1, 0, 0, plain); });
    Refused("attention_mask", [&] { SequenceRequestInput({2}, {3}, {-1}, 1, 1, 0, 0, fused); });
    Refused("attention_mask", [&] { SequenceRequestInput({2}, {}, {2}, 1, 1, 0, 0, plain); });
    Refused("shape", [] { SequenceRequestInput({}, {}, {}, 0, 1, 0, 0, {}); });
    Refused("shape", [] { SequenceRequestInput({}, {}, {}, 1, 0, 0, 0, {}); });
    constexpr auto limit = (std::numeric_limits<size_t>::max)();
    Refused("shape", [=] { SequenceRequestInput({2}, {}, {}, limit, 2, 0, 0, plain); });
    Refused("shape", [=] { SequenceRequestInput({2}, {3}, {}, limit / (2 * sizeof(int64_t)) + 1, 1, 0, 0, fused); });
    const auto pad = [](int64_t id) { return id == 99; };
    Refused("width", [&] { cyxwiz::FirstRowPaddedInside(words, 0, pad); });
    Refused("width", [&] { cyxwiz::FirstRowPaddedInside(words, 4, pad); });
    Refused("width", [&] {
        const size_t too_wide = static_cast<size_t>((std::numeric_limits<int32_t>::max)()) + 1;
        cyxwiz::FirstRowPaddedInside(std::vector<int64_t>{}, too_wide, pad);
    });
    Refused("attention_mask", [&] { cyxwiz::FirstRowPaddedInside(words, 3, pad, {1, 2, 0, 1, 1, 1}); });

    const auto packed = SequenceRequestInput(words, pos, mask, 2, 3, 99, 98, fused);
    const auto changed = SequenceRequestInput({2, 0, 0, 5, 6, 0}, {8, 0, 0, 11, 12, 0}, mask, 2, 3, 99, 98, fused);
    const auto expected = cyxwiz::PackWordPosIds({2, 99, 99, 5, 6, 99}, {8, 98, 98, 11, 12, 98});
    Check(packed.Shape() == std::vector<size_t>({2, 3, 2}) && TensorToInt64Vector(packed) == expected &&
              TensorToInt64Vector(changed) == expected,
          "masked word and POS values cannot change the training-order tensor");
    Check(TensorToInt64Vector(SequenceRequestInput({0}, {}, {1}, 1, 1, 99, 98, plain)) == std::vector<int64_t>({0}),
          "a single visible token with ID zero survives");
    Check(TensorToInt64Vector(SequenceRequestInput(words, pos, {}, 2, 3, 99, 98, plain)) == words,
          "a later full request uses the original words without the previous mask");

    cyxwiz::SequentialModel tagger;
    tagger.Add<cyxwiz::SequenceFeatureFusionModule>(6, 2, 4, 3, 0, 0);
    const auto layout = cyxwiz::SequenceInputLayoutOf(tagger);
    Refused("word_ids", [&] { SequenceRequestInput({6}, {1}, {}, 1, 1, 0, 0, layout); });
    Refused("pos_ids", [&] { SequenceRequestInput({5}, {4}, {}, 1, 1, 0, 0, layout); });
    Refused("pos_ids", [&] { SequenceRequestInput({5}, {-1}, {}, 1, 1, 0, 0, layout); });
    const auto last = SequenceRequestInput({5, 6}, {3, -1}, {1, 0}, 1, 2, 0, 0, layout);
    Check(TensorToInt64Vector(last) == std::vector<int64_t>({5, 3, 0, 0}),
          "validate visible ids against separate embedding tables after masking");
}

} // namespace

int main() {
    Check(cyxwiz::test::SelectTestDeviceFromEnvironment(), "requested test device");
    CheckRequestRows();
    namespace fs = std::filesystem;

    const fs::path root =
        fs::temp_directory_path() / "cyxwiz_cyxmodel_sequence_assets_test";
    const fs::path package_path = root / "sequence_model.cyxmodel";
    const fs::path token_vocab = root / "token_vocab.txt";
    const fs::path pos_vocab = root / "pos_vocab.txt";
    const fs::path tag_vocab = root / "tag_vocab.txt";

    fs::remove_all(root);
    fs::create_directories(root);

    WriteTextFile(token_vocab, "[PAD]\n[UNK]\nLondon\n");
    WriteTextFile(pos_vocab, "[PAD]\n[UNK]\nNNP\n");
    WriteTextFile(tag_vocab, "[PAD]\n[UNK]\nO\nB-geo\n");

    cyxwiz::ModelManifest manifest;
    manifest.model_name = "NER smoke model";
    manifest.model_type = "SequenceTagger";
    manifest.has_graph = true;
    manifest.has_sequence = true;
    manifest.has_sequence_token_vocabulary = true;
    manifest.has_sequence_pos_vocabulary = true;
    manifest.has_sequence_tag_vocabulary = true;
    manifest.sequence_batch_first = true;
    manifest.token_pad_id = 0;
    manifest.sequence_length_readers = {true, false};
    manifest.sequence_create_causal_lm_targets = false;
    manifest.sequence_max_sequence_length = 96;
    manifest.sequence_word_pad_id = 0;
    manifest.sequence_pos_pad_id = 0;
    manifest.sequence_tag_ignore_index = -100;
    manifest.sequence_target_ignore_index = -100;
    manifest.sequence_token_vocabulary_path = "sequence/token_vocab.txt";
    manifest.sequence_pos_vocabulary_path = "sequence/pos_vocab.txt";
    manifest.sequence_tag_vocabulary_path = "sequence/tag_vocab.txt";

    cyxwiz::ExportOptions options;
    options.include_graph = true;
    options.include_sequence_assets = true;
    options.sequence_token_vocabulary_path = token_vocab.string();
    options.sequence_pos_vocabulary_path = pos_vocab.string();
    options.sequence_tag_vocabulary_path = tag_vocab.string();

    cyxwiz::TrainingConfig config;
    config.dataset_name = "ner_sequence_smoke";
    config.input_shape = {96};
    config.num_classes = 4;

    cyxwiz::formats::CyxModelFormat format;
    const bool created = format.Create(
        package_path.string(),
        manifest,
        "{\"nodes\":[]}",
        config,
        nullptr,
        {},
        {},
        nullptr,
        options);
    Check(created, "failed to create cyxmodel: " + format.GetLastError());

    const cyxwiz::ProbeResult probe = format.Probe(package_path.string());
    Check(probe.valid, "probe should be valid: " + probe.error_message);
    Check(probe.has_sequence, "probe should report sequence content");
    Check(probe.has_sequence_token_vocabulary,
          "probe should report token vocabulary");
    Check(probe.has_sequence_pos_vocabulary,
          "probe should report POS vocabulary");
    Check(probe.has_sequence_tag_vocabulary,
          "probe should report tag vocabulary");
    Check(probe.sequence_max_sequence_length == 96,
          "probe should preserve max sequence length");
    Check(probe.sequence_tag_ignore_index == -100,
          "probe should preserve tag ignore index");
    Check(probe.token_pad_id == std::optional<int64_t>{0} &&
              probe.sequence_length_readers == std::vector<bool>({true, false}),
          "probe should preserve the lengths contract (the token pad id and the reading modules)");
    {
        // A package saved before the lengths contract: none, so the server
        // serves it without lengths, as it trained.
        nlohmann::json older = cyxwiz::formats::CyxModelFormat::ManifestToJson(manifest);
        older["content"].erase("token_pad_id");
        older["content"].erase("sequence_length_readers");
        older["content"]["sequence_create_attention_mask"] = true;
        const auto read = cyxwiz::formats::CyxModelFormat::JsonToManifest(older);
        Check(!read.token_pad_id && read.sequence_length_readers.empty(),
              "an older package has no lengths contract (its extra key is ignored)");
    }
    Check(probe.sequence_token_vocabulary_path == "sequence/token_vocab.txt",
          "probe should preserve token vocab package path");
    Check(probe.sequence_pos_vocabulary_path == "sequence/pos_vocab.txt",
          "probe should preserve POS vocab package path");
    Check(probe.sequence_tag_vocabulary_path == "sequence/tag_vocab.txt",
          "probe should preserve tag vocab package path");

    std::string token_text;
    std::string pos_text;
    std::string tag_text;
    const bool extracted = format.ExtractSequenceVocabularyAssets(
        package_path.string(), token_text, pos_text, tag_text);
    Check(extracted,
          "failed to extract sequence vocabularies: " + format.GetLastError());
    Check(token_text == "[PAD]\n[UNK]\nLondon\n",
          "token vocabulary text did not round-trip");
    Check(pos_text == "[PAD]\n[UNK]\nNNP\n",
          "POS vocabulary text did not round-trip");
    Check(tag_text == "[PAD]\n[UNK]\nO\nB-geo\n",
          "tag vocabulary text did not round-trip");

    const std::vector<int64_t> predicted_data = {
        2, 3, 0, 0,
        3, 2, 2, 0,
    };
    const cyxwiz::Tensor predicted_ids(
        {2, 4}, predicted_data.data(), cyxwiz::DataType::Int64);
    const std::vector<std::string> labels = {"[PAD]", "[UNK]", "O", "B-geo"};
    const auto decoded = cyxwiz::DecodeSequenceTagIdsForInference(
        predicted_ids, labels, {2, 3});
    Check(decoded.tag_ids.size() == 2, "decode should preserve batch rows");
    Check(decoded.effective_lengths == std::vector<size_t>({2, 3}),
          "decode should preserve clipped effective lengths");
    Check(decoded.tag_ids[0] == std::vector<int64_t>({2, 3}),
          "decode should trim first padded row");
    Check(decoded.tag_ids[1] == std::vector<int64_t>({3, 2, 2}),
          "decode should trim second padded row");
    Check(decoded.tag_labels[0] == std::vector<std::string>({"O", "B-geo"}),
          "decode should map first row IDs to labels");
    Check(decoded.tag_labels[1] ==
              std::vector<std::string>({"B-geo", "O", "O"}),
          "decode should map second row IDs to labels");

    // A real time-major tensor. Class scores stay in their original order.
    std::vector<float> scores(4 * 2 * 4, -1.0f);
    for (size_t t = 0; t < 4; ++t)
        for (size_t b = 0; b < 2; ++b)
            scores[(t * 2 + b) * 4 + predicted_data[b * 4 + t]] = 1.0f;
    const cyxwiz::Tensor time_logits({4, 2, 4}, scores.data(), cyxwiz::DataType::Float32);
    const bool layout = cyxwiz::SequenceLogitsBatchFirst(time_logits.Shape(), 2, true);
    const auto time_ids = cyxwiz::ArgmaxSequenceTagLogits(time_logits);
    const auto time_decoded = cyxwiz::DecodeSequenceTagIdsForInference(time_ids, labels, {2, 3}, layout);
    Check(!layout && time_decoded.tag_ids == decoded.tag_ids && time_decoded.tag_labels == decoded.tag_labels &&
              time_decoded.effective_lengths == decoded.effective_lengths,
          "time-major reduction preserves row IDs, labels and lengths");
    Check(!cyxwiz::SequenceLogitsBatchFirst({2, 2, 4}, 2, false) &&
              cyxwiz::SequenceLogitsBatchFirst({2, 2, 4}, 2, true),
          "equal axes respect package metadata");
    for (const auto& bad : std::vector<std::vector<size_t>>{{3, 4, 5}, {2, 0, 4}, {2, 3, 0}}) {
        bool refused = false;
        try {
            (void)cyxwiz::SequenceLogitsBatchFirst(bad, 2, true);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        Check(refused, "reject empty or unmatched tag axes");
    }

    bool mismatched_lengths_failed = false;
    try {
        (void)cyxwiz::DecodeSequenceTagIdsForInference(
            predicted_ids, labels, {1});
    } catch (const std::exception& e) {
        mismatched_lengths_failed =
            std::string(e.what()).find("sequence_lengths") != std::string::npos;
    }
    Check(mismatched_lengths_failed,
          "decode should reject sequence length count mismatches");

    bool declared_missing_tag_failed = false;
    try {
        cyxwiz::RequireDeclaredSequenceTagVocabulary(true, {});
    } catch (const std::exception& e) {
        declared_missing_tag_failed =
            std::string(e.what()).find("declared but missing or empty") !=
            std::string::npos;
    }
    Check(declared_missing_tag_failed,
          "declared sequence tag vocabulary should fail when missing");
    cyxwiz::RequireDeclaredSequenceTagVocabulary(true, labels);
    cyxwiz::RequireDeclaredSequenceTagVocabulary(false, {});

    cyxwiz::SequentialModel fusion_model;
    fusion_model.Add<cyxwiz::SequenceFeatureFusionModule>(8, 3, 5, 2, 0, 0);
    const auto fusion_layout = cyxwiz::SequenceInputLayoutOf(fusion_model);
    Check(fusion_layout.fusion && fusion_layout.word_count == 8 && fusion_layout.pos_count == 5,
          "fusion detector should recognize sequence feature fusion module");

    cyxwiz::SequentialModel word_only_model;
    word_only_model.Add<cyxwiz::EmbeddingModule>(8, 3, 0);
    const auto word_layout = cyxwiz::SequenceInputLayoutOf(word_only_model);
    Check(!word_layout.fusion && word_layout.word_count == 8,
          "fusion detector should leave word-only sequence models unchanged");

    const std::vector<int64_t> word_ids = {2, 3, 0, 4};
    const std::vector<int64_t> pos_ids = {1, 2, 0, 3};
    const std::vector<int64_t> no_mask;
    const cyxwiz::Tensor packed =
        cyxwiz::SequenceRequestInput(word_ids, pos_ids, no_mask, 2, 2, 0, 0, fusion_layout);
    Check(packed.Shape() == std::vector<size_t>({2, 2, 2}),
          "packed sequence inference input should be [batch, seq, 2]");
    Check(TensorToInt64Vector(packed) == std::vector<int64_t>({2, 1, 3, 2, 0, 0, 4, 3}),
          "packed sequence inference input should interleave word/POS ids");

    const std::vector<int64_t> mask_data = {1, 0, 0, 1};
    const cyxwiz::Tensor masked_words =
        cyxwiz::SequenceRequestInput(word_ids, pos_ids, mask_data, 2, 2, 99, 0, {});
    Check(masked_words.Shape() == std::vector<size_t>({2, 2}) &&
              TensorToInt64Vector(masked_words) == std::vector<int64_t>({2, 99, 99, 4}),
          "sequence attention mask should normalize word-only padded tokens");

    const cyxwiz::Tensor masked_packed =
        cyxwiz::SequenceRequestInput(word_ids, pos_ids, mask_data, 2, 2, 9, 7, {true});
    Check(masked_packed.Shape() == std::vector<size_t>({2, 2, 2}),
          "masked fused sequence input should keep [batch, seq, 2] shape");
    Check(TensorToInt64Vector(masked_packed) ==
              std::vector<int64_t>({2, 1, 9, 7, 9, 7, 4, 3}),
          "sequence attention mask should normalize word/POS padded tokens");

    const auto pad = [](int64_t id) { return id == 0; };
    const std::vector<int64_t> two_rows = {1, 2, 0, 7, 0, 8};
    Check(cyxwiz::FirstRowPaddedInside(two_rows, 3, pad, {1, 1, 0, 1, 1, 1}) == "row 1",
          "an all-visible mask cannot hide a token after a pad ID");
    Check(cyxwiz::FirstRowPaddedInside(two_rows, 3, pad) == "row 1",
          "a token after a pad ID is rejected without a mask");
    Check(cyxwiz::FirstRowPaddedInside(two_rows, 3, pad, {1, 1, 0, 1, 0, 0}).empty(),
          "masked suffix IDs are replaced before the model reads them");
    Check(cyxwiz::FirstRowPaddedInside(two_rows, 3, pad, {1, 0, 1, 1, 0, 0}) == "row 0",
          "a mask cannot restart even on a pad ID");
    Check(cyxwiz::FirstRowPaddedInside(two_rows, 3, [](int64_t id) { return id == 9; },
                                       {1, 1, 1, 1, 1, 1}).empty(),
          "zero is a valid token when the model uses a different pad ID");

    bool missing_pos_failed = false;
    try {
        (void)cyxwiz::SequenceRequestInput(word_ids, {}, no_mask, 2, 2, 0, 0, fusion_layout);
    } catch (const std::exception& e) {
        missing_pos_failed = std::string(e.what()).find("POS ids") != std::string::npos;
    }
    Check(missing_pos_failed,
          "packed sequence inference input should require POS ids");

    fs::remove_all(root);
    std::cout << "CyxModel sequence asset packaging test passed\n";
    return 0;
}
