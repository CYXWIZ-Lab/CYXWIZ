#pragma once

#include "sequence_batcher.h"
#include <cyxwiz/tokenizer.h>
#include <arrow/api.h>
#include <arrow/util/key_value_metadata.h>
#include <charconv>
#include <sstream>

namespace cyxwiz {
// The source schema is fixed across Parquet row groups and Arrow slices.
// The builder checks vocabulary and context once, including all external roles.
// Keep the per-row bounds, token, supervision and mask checks on every group.
inline bool AppendTokenWindowRows(const std::shared_ptr<arrow::Table>& table, int token_column, int context,
                                  size_t vocabulary_size, int64_t pad_id, std::vector<SequenceSample>& samples,
                                  std::string& error, int64_t first_row) {
    auto fail=[&](const std::string& message) { error="Token windows: "+message; return false; };
    if(!table || token_column<0 || token_column>=table->num_columns() ||
       table->column(token_column)->type()->id()!=arrow::Type::LIST)
        return fail("token_ids must be list<int64>");
    auto metadata=table->schema()->metadata();
    if(!metadata) return fail("missing schema metadata; use Parquet/Arrow with the saved schema");
    auto column=table->column(token_column);
    auto type=std::static_pointer_cast<arrow::ListType>(column->type());
    if(type->value_type()->id()!=arrow::Type::INT64) return fail("token_ids must be list<int64>");
    const auto start_col=table->GetColumnByName("__token_start");
    const auto end_col=table->GetColumnByName("__token_end");
    const auto valid_col=table->GetColumnByName("__valid_targets");
    // Supervised windows (TextTokenizer target_text_col) carry a per-target mask;
    // the metadata and the column must agree so a mask is never silently dropped.
    const auto mode=metadata->Get("cyxwiz.token_windows.supervision");
    const auto supervision=mode.ok()?*mode:std::string{};
    if(!supervision.empty() && supervision!="response_only" && supervision!="preference_pairs")
        return fail("unsupported supervision '"+supervision+"'");
    const bool paired=supervision=="preference_pairs";
    const auto mask_col=table->GetColumnByName("__target_mask");
    if((!supervision.empty())!=(mask_col!=nullptr)) return fail("supervision metadata and __target_mask column disagree");
    // A partial rejected half must not silently become a response-only sample.
    // Count matches because GetColumnByName treats duplicate names as absent.
    for(const auto* name: {"rejected_token_ids", "__rejected_target_mask", "__rejected_valid_targets"}) {
        if(table->schema()->GetAllFieldIndices(name).size()!=(paired ? 1u : 0u))
            return fail(std::string("supervision metadata requires ") +
                        (paired ? "exactly one " : "no ") + name + " column");
    }
    const auto rejected_col=table->GetColumnByName("rejected_token_ids");
    const auto rejected_mask_col=table->GetColumnByName("__rejected_target_mask");
    const auto rejected_valid_col=table->GetColumnByName("__rejected_valid_targets");
    if(paired && (rejected_col->type()->id()!=arrow::Type::LIST ||
        std::static_pointer_cast<arrow::ListType>(rejected_col->type())->value_type()->id()!=arrow::Type::INT64 ||
        rejected_mask_col->type()->id()!=arrow::Type::LIST ||
        std::static_pointer_cast<arrow::ListType>(rejected_mask_col->type())->value_type()->id()!=arrow::Type::INT8 ||
        rejected_valid_col->type()->id()!=arrow::Type::INT64))
        return fail("rejected_token_ids must be list<int64>, __rejected_target_mask list<int8>, __rejected_valid_targets int64");
    if(mask_col && (mask_col->type()->id()!=arrow::Type::LIST ||
        std::static_pointer_cast<arrow::ListType>(mask_col->type())->value_type()->id()!=arrow::Type::INT8))
        return fail("__target_mask must be list<int8>");
    if(!start_col || !end_col || !valid_col || start_col->type()->id()!=arrow::Type::INT64 ||
       end_col->type()->id()!=arrow::Type::INT64 || valid_col->type()->id()!=arrow::Type::INT64)
        return fail("missing int64 window bounds/target counts");
    if(samples.empty()) samples.reserve(static_cast<size_t>(table->num_rows()));
    for(int64_t row=0;row<table->num_rows();++row) {
        const auto item=column->GetScalar(row);
        const auto start=start_col->GetScalar(row), end=end_col->GetScalar(row), valid=valid_col->GetScalar(row);
        if(!item.ok() || !start.ok() || !end.ok() || !valid.ok() || !(*item)->is_valid ||
            !(*start)->is_valid || !(*end)->is_valid || !(*valid)->is_valid) return fail("null or unreadable window");
        const auto list=std::static_pointer_cast<arrow::ListScalar>(*item);
        const auto ids=std::static_pointer_cast<arrow::Int64Array>(list->value);
        const int64_t begin=std::static_pointer_cast<arrow::Int64Scalar>(*start)->value;
        const int64_t finish=std::static_pointer_cast<arrow::Int64Scalar>(*end)->value;
        const int64_t targets=std::static_pointer_cast<arrow::Int64Scalar>(*valid)->value;
        if(ids->length()<2 || ids->length()>static_cast<int64_t>(context)+1 || begin<0 || finish<begin ||
            finish-begin!=ids->length() || (!mask_col && targets!=ids->length()-1)) return fail("invalid window length, offsets or target count");
        SequenceSample sample;
        if(mask_col) {
            const auto cell=mask_col->GetScalar(row);
            if(!cell.ok() || !(*cell)->is_valid) return fail("null or unreadable target mask");
            const auto bits=std::static_pointer_cast<arrow::Int8Array>(std::static_pointer_cast<arrow::ListScalar>(*cell)->value);
            if(bits->length()!=ids->length()-1) return fail("target mask length differs from the window's target count");
            int64_t supervised=0;
            sample.target_mask.reserve(static_cast<size_t>(bits->length()));
            for(int64_t i=0;i<bits->length();++i) {
                if(bits->IsNull(i) || (bits->Value(i)!=0 && bits->Value(i)!=1)) return fail("target mask values must be 0 or 1");
                supervised+=bits->Value(i);
                sample.target_mask.push_back(static_cast<uint8_t>(bits->Value(i)));
            }
            if(supervised==0 || supervised!=targets) return fail("supervised target count differs from __valid_targets or is zero");
        }
        sample.word_ids.reserve(static_cast<size_t>(ids->length()));
        for(int64_t i=0;i<ids->length();++i) {
            const int64_t id=ids->Value(i);
            if(ids->IsNull(i) || id<0 || static_cast<uint64_t>(id)>=vocabulary_size || id==pad_id)
                return fail("invalid, null or padded token ID in an unpadded window");
            sample.word_ids.push_back(id);
        }
        if(paired) {
            const auto cell=rejected_col->GetScalar(row), mask=rejected_mask_col->GetScalar(row), count=rejected_valid_col->GetScalar(row);
            if(!cell.ok() || !mask.ok() || !count.ok() || !(*cell)->is_valid || !(*mask)->is_valid || !(*count)->is_valid)
                return fail("null or unreadable rejected window");
            const auto other=std::static_pointer_cast<arrow::Int64Array>(std::static_pointer_cast<arrow::ListScalar>(*cell)->value);
            const auto bits=std::static_pointer_cast<arrow::Int8Array>(std::static_pointer_cast<arrow::ListScalar>(*mask)->value);
            const int64_t expected=std::static_pointer_cast<arrow::Int64Scalar>(*count)->value;
            if(other->length()<2 || other->length()>static_cast<int64_t>(context)+1 || bits->length()!=other->length()-1)
                return fail("invalid rejected window length or mask length");
            sample.rejected_target_mask.reserve(static_cast<size_t>(bits->length()));
            sample.rejected_word_ids.reserve(static_cast<size_t>(other->length()));
            int64_t supervised=0;
            for(int64_t i=0;i<bits->length();++i) {
                if(bits->IsNull(i) || (bits->Value(i)!=0 && bits->Value(i)!=1)) return fail("rejected target mask values must be 0 or 1");
                supervised+=bits->Value(i);
                sample.rejected_target_mask.push_back(static_cast<uint8_t>(bits->Value(i)));
            }
            if(supervised==0 || supervised!=expected) return fail("rejected target count differs from __rejected_valid_targets or is zero");
            for(int64_t i=0;i<other->length();++i) {
                const int64_t id=other->Value(i);
                if(other->IsNull(i) || id<0 || static_cast<uint64_t>(id)>=vocabulary_size || id==pad_id)
                    return fail("invalid, null or padded token ID in a rejected window");
                sample.rejected_word_ids.push_back(id);
            }
        }
        sample.row = first_row + row;
        samples.push_back(std::move(sample));
    }
    if(table->num_rows()==0) return fail("no supervised windows");
    return true;
}

// Typed host ingress only. Target shifting and mask construction remain in
// SequenceBatcher; integer IDs must never be fitted as string vocabulary items.
// Each window's SequenceSample::row is first_row + its row in `table` (a row
// group read alone passes the group's first row in its file).
inline bool ReadTokenWindowSamples(const std::shared_ptr<arrow::Table>& table,
                                  int token_column, int configured_context,
                                  std::vector<SequenceSample>& samples,
                                  Vocabulary& vocabulary, int& context,
                                  std::string& error, int64_t first_row = 0) {
    auto fail=[&](const std::string& message) { error="Token windows: "+message; return false; };
    if(!table) return fail("could not read token-window table or Parquet row group");
    auto metadata=table->schema()->metadata();
    if(!metadata) return fail("missing schema metadata; use Parquet/Arrow with the saved schema");
    auto get=[&](const char* key)->std::string { auto value=metadata->Get(key); return value.ok()?*value:std::string{}; };
    if(get("cyxwiz.token_windows.version")!="1") return fail("unsupported or missing window version");
    const auto length=get("cyxwiz.token_windows.context");
    auto parsed=std::from_chars(length.data(),length.data()+length.size(),context);
    if(parsed.ec!=std::errc{} || parsed.ptr!=length.data()+length.size() || context<1)
        return fail("invalid context metadata");
    if(configured_context>0 && configured_context!=context) return fail("configured context differs from exported windows; rebuild windows explicitly");
    std::istringstream artifact(get("cyxwiz.token_windows.vocabulary"));
    if(!vocabulary.LoadFromStream(artifact)) return fail("invalid or missing vocabulary artifact");
    const auto strategy=get("cyxwiz.token_windows.tokenizer_type");
    if(strategy!="0" && strategy!="1" && strategy!="2" && strategy!="3" && strategy!="4" && strategy!="5" && strategy!="6") return fail("invalid tokenizer strategy");
    if((strategy=="3")!=vocabulary.IsByteBPE()) return fail("tokenizer strategy/artifact mismatch");
    if(strategy=="4" && vocabulary.IsByteBPE()) return fail("tokenizer strategy/artifact mismatch");
    if(vocabulary.PadIndex()<0 || static_cast<size_t>(vocabulary.PadIndex())>=vocabulary.Size()) return fail("invalid PAD ID");
    return AppendTokenWindowRows(table, token_column, context, vocabulary.Size(), vocabulary.PadIndex(),
                                 samples, error, first_row);
}
} // namespace cyxwiz
