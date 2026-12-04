#include <catch2/catch_test_macros.hpp>

#include "../../cyxwiz-engine/src/core/sequence_batcher.h"

#include <cstdint>
#include <vector>

namespace {

std::vector<int64_t> TensorToInt64Vector(const cyxwiz::Tensor& tensor) {
    std::vector<int64_t> values(tensor.NumElements());
    const int64_t* data = tensor.Data<int64_t>();
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = data[i];
    }
    return values;
}

} // namespace

TEST_CASE("SequenceBatcher builds causal LM shifted targets",
          "[sequence_batcher][language_model]") {
    cyxwiz::SequenceBatcherConfig config;
    config.batch_size = 1;
    config.max_sequence_length = 3;
    config.create_causal_lm_targets = true;
    config.word_pad_id = 0;
    config.target_ignore_index = -100;

    cyxwiz::SequenceBatcher batcher({{{10, 11, 12, 13}, {}, {}}}, config);
    const cyxwiz::Batch batch = batcher.GetNextBatch();

    REQUIRE(batch.IsValid());
    REQUIRE(batch.data.Shape() == std::vector<size_t>{1, 3});
    REQUIRE(batch.labels.Shape() == std::vector<size_t>{1, 3});
    REQUIRE(TensorToInt64Vector(batch.data) == std::vector<int64_t>{10, 11, 12});
    REQUIRE(TensorToInt64Vector(batch.labels) == std::vector<int64_t>{11, 12, 13});
}

TEST_CASE("SequenceBatcher causal LM targets ignore missing and padded tokens",
          "[sequence_batcher][language_model]") {
    cyxwiz::SequenceBatcherConfig config;
    config.batch_size = 2;
    config.max_sequence_length = 4;
    config.create_causal_lm_targets = true;
    config.word_pad_id = 0;
    config.target_ignore_index = -100;

    cyxwiz::SequenceBatcher batcher({
        {{7, 8}, {}, {}},
        {{4, 0, 5}, {}, {}}
    }, config);
    const cyxwiz::Batch batch = batcher.GetNextBatch();

    REQUIRE(batch.size == 2);
    REQUIRE(batch.data.Shape() == std::vector<size_t>{2, 4});
    REQUIRE(TensorToInt64Vector(batch.data) == std::vector<int64_t>{
        7, 8, 0, 0,
        4, 0, 5, 0
    });
    REQUIRE(TensorToInt64Vector(batch.labels) == std::vector<int64_t>{
        8, -100, -100, -100,
        -100, -100, -100, -100
    });
}

TEST_CASE("SequenceBatcher preserves token-tagging batches by default",
          "[sequence_batcher][ner]") {
    cyxwiz::SequenceBatcherConfig config;
    config.batch_size = 1;
    config.max_sequence_length = 3;
    config.create_causal_lm_targets = false;
    config.tag_ignore_index = -100;

    cyxwiz::SequenceBatcher batcher({{{1, 2}, {}, {5, 6}}}, config);
    const cyxwiz::Batch batch = batcher.GetNextBatch();

    REQUIRE(batch.IsValid());
    REQUIRE(TensorToInt64Vector(batch.data) == std::vector<int64_t>{1, 2, 0});
    REQUIRE(TensorToInt64Vector(batch.labels) == std::vector<int64_t>{5, 6, -100});
}

TEST_CASE("SequenceBatcher packs word and POS ids for word + POS fusion",
          "[sequence_batcher][ner]") {
    cyxwiz::SequenceBatcherConfig config;
    config.batch_size = 2;
    config.max_sequence_length = 3;
    config.pack_pos_ids = true;
    config.word_pad_id = 0;
    config.pos_pad_id = 9;

    // POS past a sentence's words keeps the pad id (the real tokens only)
    cyxwiz::SequenceBatcher batcher({{{1, 2}, {3, 4, 5}, {5, 6}}, {{7, 8, 6}, {1, 2, 3}, {0, 1, 2}}}, config);
    const cyxwiz::Batch batch = batcher.GetNextBatch();

    REQUIRE(batch.data.Shape() == std::vector<size_t>{2, 3, 2});
    REQUIRE(batch.data.GetDataType() == cyxwiz::DataType::Int64);
    REQUIRE(TensorToInt64Vector(batch.data) == std::vector<int64_t>{1, 3, 2, 4, 0, 9, 7, 1, 8, 2, 6, 3});
    REQUIRE(TensorToInt64Vector(batch.labels) == std::vector<int64_t>{5, 6, -100, 0, 1, 2});

    cyxwiz::SequenceBatcher no_pos({{{1, 2}, {}, {5, 6}}}, config);
    REQUIRE_THROWS(no_pos.GetNextBatch());
}
